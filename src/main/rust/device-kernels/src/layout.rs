use crate::{elementwise::fma, linear_index};
use core::arch::asm;

#[inline(always)]
pub(crate) fn tensor_index(dimensions: &[i32]) -> Option<isize> {
    let mut total = 1_i64;
    for &dimension in dimensions {
        total *= i64::from(dimension);
        if dimension <= 0 || total > i64::from(i32::MAX) {
            return None;
        }
    }
    let i = linear_index();
    (i < total).then_some(i as isize)
}

#[inline(always)]
unsafe fn transpose(src: *const f32, dst: *mut f32, batches: i32, rows: i32, columns: i32) {
    if let Some(i) = tensor_index(&[batches, rows, columns]) {
        let (rows, columns) = (rows as isize, columns as isize);
        let batch = i / (rows * columns);
        let row = (i / columns) % rows;
        let column = i % columns;
        *dst.offset((batch * columns + column) * rows + row) = *src.offset(i);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn transpose_2d_last_kernel(
    src: *const f32,
    dst: *mut f32,
    batches: i32,
    rows: i32,
    columns: i32,
) {
    transpose(src, dst, batches, rows, columns);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn transpose_last2_3d_kernel(
    src: *const f32,
    dst: *mut f32,
    batches: i32,
    rows: i32,
    columns: i32,
) {
    transpose(src, dst, batches, rows, columns);
}

#[inline(always)]
unsafe fn apply_mask(src: *const f32, mask: *const f32, dst: *mut f32, batches: i32, seq: i32) {
    if let Some(i) = tensor_index(&[batches, seq, seq]) {
        let seq = seq as isize;
        *dst.offset(i) = *src.offset(i) + *mask.offset(i % (seq * seq));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn apply_causal_mask_3d_kernel(
    src: *const f32,
    mask: *const f32,
    dst: *mut f32,
    batches: i32,
    seq: i32,
) {
    apply_mask(src, mask, dst, batches, seq);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn add_mask_inplace_kernel(
    scores: *mut f32,
    mask: *const f32,
    batches: i32,
    seq: i32,
) {
    apply_mask(scores, mask, scores, batches, seq);
}

#[inline(always)]
fn head_index(i: u32, seq: u32, heads: u32, head_width: u32, width: u32) -> usize {
    // All products and indices fit in i32 after the launch's tensor-size guard.
    let token = i / width;
    let channel = i - token * width;
    let batch = token / seq;
    let position = token - batch * seq;
    let head = channel / head_width;
    let within_head = channel - head * head_width;
    (((batch * heads + head) * seq + position) * head_width + within_head) as usize
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn split_heads_kernel(
    src: *const f32,
    dst: *mut f32,
    batches: i32,
    seq: i32,
    width: i32,
    heads: i32,
) {
    if heads > 0 && width > 0 && width % heads == 0 {
        if let Some(i) = tensor_index(&[batches, seq, width]) {
            let j = head_index(
                i as u32,
                seq as u32,
                heads as u32,
                (width / heads) as u32,
                width as u32,
            );
            *dst.add(j) = *src.offset(i);
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn concat_heads_kernel(
    src: *const f32,
    dst: *mut f32,
    batches: i32,
    heads: i32,
    seq: i32,
    head_width: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, heads, head_width]) {
        let width = heads as u32 * head_width as u32;
        let j = head_index(i as u32, seq as u32, heads as u32, head_width as u32, width);
        *dst.offset(i) = *src.add(j);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn kv_heads4d_to_cache_kernel(
    src: *const f32,
    dst: *mut f32,
    heads: i32,
    seq: i32,
    capacity: i32,
    head_width: i32,
) {
    if let Some(i) = tensor_index(&[heads, seq, head_width]) {
        let stride = seq as isize * head_width as isize;
        let cache_stride = capacity as isize * head_width as isize;
        *dst.offset((i / stride) * cache_stride + i % stride) = *src.offset(i);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn add_position_embedding_broadcast_kernel(
    dst: *mut f32,
    positions: *const f32,
    first_row: i32,
    batches: i32,
    seq: i32,
    width: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, width]) {
        let stride = seq as isize * width as isize;
        *dst.offset(i) += *positions.offset(first_row as isize * width as isize + i % stride);
    }
}

#[inline(always)]
unsafe fn token_id(value: f32) -> i32 {
    let id;
    asm!("cvt.rzi.s32.f32 {id}, {value};",
        id = out(reg32) id, value = in(reg32) value, options(nomem, nostack, pure));
    id
}

#[inline(always)]
unsafe fn token_forward(
    tokens: *const f32,
    weights: *const f32,
    out: *mut f32,
    batches: i32,
    seq: i32,
    width: i32,
    vocab: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, width]) {
        let width = width as isize;
        let token = token_id(*tokens.offset(i / width));
        *out.offset(i) = if (0..vocab).contains(&token) {
            *weights.offset(token as isize * width + i % width)
        } else {
            0.0
        };
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn embedding_token_fwd_kernel(
    tokens: *const f32,
    weights: *const f32,
    out: *mut f32,
    batches: i32,
    seq: i32,
    width: i32,
    vocab: i32,
) {
    token_forward(tokens, weights, out, batches, seq, width, vocab);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn embedding_token_fwd_kernel_fp16(
    tokens: *const f32,
    weights: *const f32,
    out: *mut f32,
    batches: i32,
    seq: i32,
    width: i32,
    vocab: i32,
) {
    token_forward(tokens, weights, out, batches, seq, width, vocab);
}

#[inline(always)]
unsafe fn add_gradient(dst: *mut f32, gradient: f32) {
    asm!("red.global.add.f32 [{dst}], {gradient};",
        dst = in(reg64) dst, gradient = in(reg32) gradient, options(nostack));
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn embedding_token_bwd_kernel(
    tokens: *const f32,
    upstream: *const f32,
    weights: *mut f32,
    batches: i32,
    seq: i32,
    width: i32,
    vocab: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, width]) {
        let width = width as isize;
        let token = token_id(*tokens.offset(i / width));
        if (0..vocab).contains(&token) {
            add_gradient(
                weights.offset(token as isize * width + i % width),
                *upstream.offset(i),
            );
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn embedding_position_bwd_kernel(
    upstream: *const f32,
    weights: *mut f32,
    batches: i32,
    seq: i32,
    width: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, width]) {
        add_gradient(
            weights.offset(i % (seq as isize * width as isize)),
            *upstream.offset(i),
        );
    }
}

// 10000^(2 * pair / 64), rounded to f32 as in the CUDA RoPE formula.
static ROPE_WIDTH_64_POWERS: [u32; 32] = [
    0x3f800000, 0x3faab0d5, 0x3fe39ea9, 0x4017c496, 0x404a62c2, 0x4086f161, 0x40b3f300, 0x40eff755,
    0x41200000, 0x41555d0a, 0x418e432a, 0x41bdb5bc, 0x41fcfb72, 0x4228adb9, 0x4260efc0, 0x4295fa95,
    0x42c80000, 0x43055a26, 0x4331d3f4, 0x436d232b, 0x439e1d27, 0x43d2d927, 0x440c95d8, 0x443b793b,
    0x447a0000, 0x44a6b0b0, 0x44de48f1, 0x451435fb, 0x4545a471, 0x4583c7b8, 0x45afbb4e, 0x45ea5789,
];

#[inline(never)]
fn rope_generic(position: i32, pair: i32, width: i32) -> (f32, f32) {
    let theta = position as f32 / libm::powf(10000.0, 2.0 * pair as f32 / width as f32);
    (libm::cosf(theta), libm::sinf(theta))
}

#[inline(always)]
fn rope_width_64(position: i32, pair: usize) -> (f32, f32) {
    // pair is the remainder of division by 32 on this path.
    let denominator = f32::from_bits(unsafe { *ROPE_WIDTH_64_POWERS.get_unchecked(pair) });
    let theta = position as f32 / denominator;
    // Reduce to approximately [-π, π], compensating for the low bits of 2π.
    let turns: f32;
    unsafe {
        asm!("cvt.rni.f32.f32 {turns}, {scaled};",
            turns = out(reg32) turns,
            scaled = in(reg32) theta * (1.0 / core::f32::consts::TAU),
            options(nomem, nostack, pure));
    }
    let angle = fma(
        turns,
        1.7484555e-7,
        fma(-turns, core::f32::consts::TAU, theta),
    );
    let cosine;
    let sine;
    unsafe {
        asm!("cos.approx.f32 {cosine}, {angle};", "sin.approx.f32 {sine}, {angle};",
            cosine = out(reg32) cosine, sine = out(reg32) sine, angle = in(reg32) angle,
            options(nomem, nostack, pure));
    }
    (cosine, sine)
}

#[inline(always)]
unsafe fn rotate<const BACKWARD: bool>(
    src: *const f32,
    dst: *mut f32,
    batches: i32,
    heads: i32,
    seq: i32,
    width: i32,
    positions: *const i32,
    position_count: i32,
    position_base: i32,
) {
    let pairs = width / 2;
    if let Some(i) = tensor_index(&[batches, heads, seq, pairs]) {
        // The tensor index guard bounds the pair index to i32. Keep divisions
        // in that width, but use wide offsets for the interleaved tensor.
        let i = i as i32;
        let row = i / pairs;
        let pair = i % pairs;
        let token = row % seq;
        let index = row as isize * width as isize + 2 * pair as isize;
        let position = if !positions.is_null() && token < position_count {
            *positions.offset(token as isize)
        } else {
            token.wrapping_add(position_base)
        };
        let (cosine, sine) = if width == 64 && position.unsigned_abs() <= 2048 {
            rope_width_64(position, pair as usize)
        } else {
            rope_generic(position, pair, width)
        };
        let left = *src.offset(index);
        let right = *src.offset(index + 1);
        if BACKWARD {
            *dst.offset(index) += fma(left, cosine, right * sine);
            *dst.offset(index + 1) += fma(-left, sine, right * cosine);
        } else {
            *dst.offset(index) = fma(left, cosine, -right * sine);
            *dst.offset(index + 1) = fma(left, sine, right * cosine);
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rope_4d_kernel(
    src: *const f32,
    dst: *mut f32,
    batches: i32,
    heads: i32,
    seq: i32,
    width: i32,
    positions: *const i32,
    position_count: i32,
    position_base: i32,
) {
    rotate::<false>(
        src,
        dst,
        batches,
        heads,
        seq,
        width,
        positions,
        position_count,
        position_base,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rope_4d_bwd_kernel(
    src: *const f32,
    dst: *mut f32,
    batches: i32,
    heads: i32,
    seq: i32,
    width: i32,
    positions: *const i32,
    position_count: i32,
    position_base: i32,
) {
    rotate::<true>(
        src,
        dst,
        batches,
        heads,
        seq,
        width,
        positions,
        position_count,
        position_base,
    );
}

// FP16 input/output paths for attention heads with 64 channels.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn split_heads_cast_half64_kernel(
    src: *const f32,
    dst: *mut u16,
    batches: i32,
    seq: i32,
    heads: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, heads, 64]) {
        let j = head_index(i as u32, seq as u32, heads as u32, 64, heads as u32 * 64);
        *dst.add(j) = crate::write_half(*src.offset(i));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn concat_heads_half64_kernel(
    src: *const u16,
    dst: *mut u16,
    batches: i32,
    seq: i32,
    heads: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, heads, 64]) {
        let j = head_index(i as u32, seq as u32, heads as u32, 64, heads as u32 * 64);
        *dst.offset(i) = *src.add(j);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rope_concat_heads_half64_kernel(
    src: *const u16,
    dst: *mut u16,
    batches: i32,
    seq: i32,
    heads: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, heads, 32]) {
        let i = i as u32;
        let j = head_index(i, seq as u32, heads as u32, 32, heads as u32 * 32) * 2;
        let dst = dst.add(i as usize * 2);
        let pair = (i % 32) as usize;
        let position = (i / (heads as u32 * 32) % seq as u32) as i32;
        let (cosine, sine) = if position <= 2048 {
            rope_width_64(position, pair)
        } else {
            rope_generic(position, pair as i32, 64)
        };
        let left = crate::read_half(*src.add(j));
        let right = crate::read_half(*src.add(j + 1));
        *dst = crate::write_half(0.0 + fma(left, cosine, right * sine));
        *dst.add(1) = crate::write_half(0.0 + fma(-left, sine, right * cosine));
    }
}

// Planar FP32 Q/K -> head-layout FP16 with RoPE applied in FP32. d_head is 64.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn split_rope_half64_kernel(
    src: *const f32,
    dst: *mut u16,
    batches: i32,
    seq: i32,
    heads: i32,
    position_base: i32,
) {
    if let Some(i) = tensor_index(&[batches, seq, heads, 32]) {
        let i = i as u32;
        let pair = (i % 32) as usize;
        let heads = heads as u32;
        let seq = seq as u32;
        let within_heads = i / 32;
        let head = within_heads % heads;
        let token = within_heads / heads;
        let position = token % seq;
        let batch = token / seq;
        let left = *src.offset((i as isize) * 2);
        let right = *src.offset((i as isize) * 2 + 1);
        let absolute = (position as i32).wrapping_add(position_base);
        let (cosine, sine) = if absolute.unsigned_abs() <= 2048 {
            rope_width_64(absolute, pair)
        } else {
            rope_generic(absolute, pair as i32, 64)
        };
        let out = dst.add((((batch * heads + head) * seq + position) * 64 + (pair as u32) * 2) as usize);
        *out = crate::write_half(fma(left, cosine, -right * sine));
        *out.add(1) = crate::write_half(fma(left, sine, right * cosine));
    }
}
