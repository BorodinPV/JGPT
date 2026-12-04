use crate::{
    elementwise::fma,
    linear_index,
    reduction::{barrier, block_x, shared_base, shared_load, shared_store, thread_x},
};
use core::arch::asm;

const HEAD: usize = 16;
const TC_TILE: isize = 64;
type Row = [f32; HEAD];

#[inline(always)]
fn threads() -> isize {
    let count: u32;
    unsafe {
        asm!("mov.u32 {count}, %ntid.x;", count = out(reg32) count, options(nomem, nostack, pure));
    }
    count as isize
}

#[inline(always)]
fn tile_coordinates(sequence: isize, tile: isize) -> (isize, isize) {
    let tiles = (sequence + tile - 1) / tile;
    let block = block_x() as isize;
    (block / tiles, block % tiles * tile)
}

#[inline(always)]
fn fast_exp(value: f32) -> f32 {
    let result;
    unsafe {
        asm!("ex2.approx.ftz.f32 {result}, {value};",
            result = out(reg32) result, value = in(reg32) value * core::f32::consts::LOG2_E,
            options(nomem, nostack, pure));
    }
    result
}

#[inline(always)]
fn fast_log(value: f32) -> f32 {
    let log2: f32;
    unsafe {
        asm!("lg2.approx.ftz.f32 {log2}, {value};",
            log2 = out(reg32) log2, value = in(reg32) value, options(nomem, nostack, pure));
    }
    log2 * core::f32::consts::LN_2
}

#[inline(always)]
unsafe fn load_row(address: *const f32, row: isize) -> Row {
    address.cast::<Row>().offset(row).read()
}

#[inline(always)]
unsafe fn store_row(address: *mut f32, row: isize, values: Row) {
    address.cast::<Row>().offset(row).write(values);
}

#[inline(always)]
fn dot(left: &Row, right: &Row) -> f32 {
    let mut result = 0.0;
    for d in 0..HEAD {
        result = fma(left[d], right[d], result);
    }
    result
}

#[inline(always)]
fn mul_add_row(factor: f32, input: &Row, output: &mut Row) {
    for d in 0..HEAD {
        output[d] = fma(factor, input[d], output[d]);
    }
}

#[inline(always)]
fn store_tile_value<const HALF: bool>(base: u32, i: isize, x: f32) {
    if HALF {
        let address = base + (i as u32) * 2;
        unsafe {
            asm!(
                "{{ .reg .b16 half; cvt.rn.f16.f32 half, {x}; st.shared.b16 [{address}], half; }}",
                x = in(reg32) x, address = in(reg32) address, options(nostack),
            );
        }
    } else {
        shared_store(base, i, x);
    }
}

#[inline(always)]
fn load_tile_value<const HALF: bool>(base: u32, i: isize) -> f32 {
    if HALF {
        let address = base + (i as u32) * 2;
        let x;
        unsafe {
            asm!(
                "{{ .reg .b16 half; ld.shared.b16 half, [{address}]; cvt.f32.f16 {x}, half; }}",
                x = out(reg32) x, address = in(reg32) address, options(nostack, readonly),
            );
        }
        x
    } else {
        shared_load(base, i)
    }
}

#[inline(always)]
fn load_tile_row<const HALF: bool>(base: u32, row: isize) -> Row {
    let mut values = [0.0; HEAD];
    for (d, value) in values.iter_mut().enumerate() {
        *value = load_tile_value::<HALF>(base, row * HEAD as isize + d as isize);
    }
    values
}

#[inline(always)]
unsafe fn stage_tile<const HALF: bool>(
    base: u32,
    input: *const f32,
    start: isize,
    sequence: isize,
    tile: isize,
    tid: isize,
    block: isize,
) {
    let mut index = tid;
    while index < tile * HEAD as isize {
        let row = start + index / HEAD as isize;
        let x = if row < sequence {
            *input.offset(row * HEAD as isize + index % HEAD as isize)
        } else {
            0.0
        };
        store_tile_value::<HALF>(base, index, x);
        index += block;
    }
}

#[inline(always)]
unsafe fn tensor_core_scores(q: u32, k: u32, scores: u32, warp: isize) {
    let q = q + (warp * 16 * HEAD as isize * 2) as u32;
    for tile in 0..4 {
        let k = k + (tile * 16 * HEAD * 2) as u32;
        let scores = scores + (warp * 16 * TC_TILE * 4 + tile as isize * 16 * 4) as u32;
        asm!(
            "{{",
            ".reg .b32 a<8>, b<8>;",
            ".reg .f32 c<8>, z;",
            "mov.f32 z, 0f00000000;",
            "wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {{a0,a1,a2,a3,a4,a5,a6,a7}}, [{q}], 16;",
            "wmma.load.b.sync.aligned.col.m16n16k16.shared.f16 {{b0,b1,b2,b3,b4,b5,b6,b7}}, [{k}], 16;",
            "wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32",
            "    {{c0,c1,c2,c3,c4,c5,c6,c7}}, {{a0,a1,a2,a3,a4,a5,a6,a7}},",
            "    {{b0,b1,b2,b3,b4,b5,b6,b7}}, {{z,z,z,z,z,z,z,z}};",
            "wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [{scores}], {{c0,c1,c2,c3,c4,c5,c6,c7}}, 64;",
            "}}",
            q = in(reg32) q, k = in(reg32) k, scores = in(reg32) scores, options(nostack),
        );
    }
}

#[inline(always)]
unsafe fn forward<const HALF: bool>(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    output: *mut f32,
    lse: *mut f32,
    heads: i32,
    sequence: i32,
    scale: f32,
) {
    if sequence <= 0 {
        return;
    }
    let seq = sequence as isize;
    let block = threads();
    let tile = if HALF { TC_TILE } else { block };
    let (head, start) = tile_coordinates(seq, tile);
    if head >= heads as isize {
        return;
    }
    let tid = thread_x();
    let qi = start + tid;
    let active = tid < tile && qi < seq;
    let offset = head * seq * HEAD as isize;
    let (q, k, v, output) = (
        q.offset(offset),
        k.offset(offset),
        v.offset(offset),
        output.offset(offset),
    );

    let row_bytes = HEAD as u32 * if HALF { 2 } else { 4 };
    let tile_bytes = tile as u32 * row_bytes;
    let q_tile = shared_base();
    let k_tile = q_tile + tile_bytes;
    let v_tile = k_tile + tile_bytes;
    let scores = v_tile + tile_bytes;
    let query = if HALF {
        stage_tile::<true>(q_tile, q, start, seq, tile, tid, block);
        [0.0; HEAD]
    } else if active {
        load_row(q, qi)
    } else {
        [0.0; HEAD]
    };
    barrier();

    let mut out = [0.0; HEAD];
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0;
    for kv_start in (0..seq.min(start + tile)).step_by(tile as usize) {
        stage_tile::<HALF>(k_tile, k, kv_start, seq, tile, tid, block);
        stage_tile::<HALF>(v_tile, v, kv_start, seq, tile, tid, block);
        barrier();
        if HALF {
            tensor_core_scores(q_tile, k_tile, scores, tid / 32);
            barrier();
        }

        if active && qi >= kv_start {
            let score_index = |j| if HALF { tid * tile + j } else { j * tile + tid };
            let visible = (qi - kv_start + 1).clamp(0, tile);
            let mut local_max = f32::NEG_INFINITY;
            for j in 0..visible {
                let score = if HALF {
                    shared_load(scores, score_index(j)) * scale
                } else {
                    dot(&query, &load_tile_row::<false>(k_tile, j)) * scale
                };
                shared_store(scores, score_index(j), score);
                local_max = local_max.max(score);
            }
            let mut local_sum = 0.0;
            let mut weighted_values = [0.0; HEAD];
            for j in 0..visible {
                let p = fast_exp(shared_load(scores, score_index(j)) - local_max);
                local_sum += p;
                mul_add_row(p, &load_tile_row::<HALF>(v_tile, j), &mut weighted_values);
            }
            let new_max = max.max(local_max);
            let alpha = fast_exp(max - new_max);
            let beta = fast_exp(local_max - new_max);
            sum = fma(alpha, sum, beta * local_sum);
            for d in 0..HEAD {
                out[d] = fma(alpha, out[d], beta * weighted_values[d]);
            }
            max = new_max;
        }
        barrier();
    }

    if active {
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for x in &mut out {
            *x *= inv;
        }
        store_row(output, qi, out);
        *lse.offset(head * seq + qi) = max + fast_log(sum.max(1e-12));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn flash_attn_fwd_kernel(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    output: *mut f32,
    lse: *mut f32,
    heads: i32,
    sequence: i32,
    scale: f32,
) {
    forward::<false>(q, k, v, output, lse, heads, sequence, scale);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn flash_attn_fwd_kernel_tc(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    output: *mut f32,
    lse: *mut f32,
    heads: i32,
    sequence: i32,
    scale: f32,
) {
    forward::<true>(q, k, v, output, lse, heads, sequence, scale);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn flash_attn_compute_D_kernel(
    d_out: *const f32,
    output: *const f32,
    d: *mut f32,
    heads: i32,
    sequence: i32,
) {
    let row = linear_index() as isize;
    if row < heads as isize * sequence as isize {
        *d.offset(row) = dot(&load_row(d_out, row), &load_row(output, row));
    }
}

#[inline(always)]
unsafe fn backward<const HALF: bool, const DKDV: bool>(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    d_out: *const f32,
    lse: *const f32,
    d: *const f32,
    first_grad: *mut f32,
    second_grad: *mut f32,
    heads: i32,
    sequence: i32,
    scale: f32,
) {
    if sequence <= 0 {
        return;
    }
    let seq = sequence as isize;
    let tile = threads();
    let (head, start) = tile_coordinates(seq, tile);
    if head >= heads as isize {
        return;
    }
    let tid = thread_x();
    let row = start + tid;
    let base = head * seq * HEAD as isize;
    let (q, k, v, d_out) = (
        q.offset(base),
        k.offset(base),
        v.offset(base),
        d_out.offset(base),
    );
    let (lse, d) = (lse.offset(head * seq), d.offset(head * seq));
    let shared = shared_base();
    let tile_bytes = tile as u32 * HEAD as u32 * if HALF { 2 } else { 4 };
    // D uses the original FP32 d_out. Keep the same precision for dP and dV.
    let fp32_tile_bytes = tile as u32 * HEAD as u32 * 4;
    let fixed_a = shared;
    let fixed_b = shared + tile_bytes;
    let moving_a = fixed_b + if DKDV { tile_bytes } else { fp32_tile_bytes };
    let moving_b = moving_a + tile_bytes;
    let (input_a, input_b, other_a, other_b) = if DKDV {
        (k, v, q, d_out)
    } else {
        (q, d_out, k, v)
    };

    stage_tile::<HALF>(fixed_a, input_a, start, seq, tile, tid, tile);
    let b = if DKDV {
        stage_tile::<HALF>(fixed_b, input_b, start, seq, tile, tid, tile);
        barrier();
        load_tile_row::<HALF>(fixed_b, tid)
    } else {
        stage_tile::<false>(fixed_b, input_b, start, seq, tile, tid, tile);
        barrier();
        load_tile_row::<false>(fixed_b, tid)
    };
    let a = load_tile_row::<HALF>(fixed_a, tid);
    let mut grad_a = [0.0; HEAD];
    let mut grad_b = [0.0; HEAD];

    let (first_tile, end) = if DKDV {
        (start, seq)
    } else {
        (0, (start + tile).min(seq))
    };
    for tile_start in (first_tile..end).step_by(tile as usize) {
        stage_tile::<HALF>(moving_a, other_a, tile_start, seq, tile, tid, tile);
        if DKDV {
            stage_tile::<false>(moving_b, other_b, tile_start, seq, tile, tid, tile);
        } else {
            stage_tile::<HALF>(moving_b, other_b, tile_start, seq, tile, tid, tile);
        }
        barrier();
        if row < seq {
            for j in 0..tile.min(seq - tile_start) {
                let other = tile_start + j;
                let (qi, kj) = if DKDV { (other, row) } else { (row, other) };
                if qi < kj {
                    continue;
                }
                let other_a = load_tile_row::<HALF>(moving_a, j);
                let score = (if DKDV {
                    dot(&other_a, &a)
                } else {
                    dot(&a, &other_a)
                }) * scale;
                if score == f32::NEG_INFINITY {
                    continue;
                }
                let p = fast_exp(score - *lse.offset(qi));
                if p == 0.0 {
                    continue;
                }
                let other_b = if DKDV {
                    load_tile_row::<false>(moving_b, j)
                } else {
                    load_tile_row::<HALF>(moving_b, j)
                };
                let dp = if DKDV {
                    dot(&other_b, &b)
                } else {
                    dot(&b, &other_b)
                };
                let ds = p * (dp - *d.offset(qi)) * scale;
                mul_add_row(ds, &other_a, &mut grad_a);
                if DKDV {
                    mul_add_row(p, &other_b, &mut grad_b);
                }
            }
        }
        barrier();
    }

    if row < seq {
        let row = head * seq + row;
        store_row(first_grad, row, grad_a);
        if DKDV {
            store_row(second_grad, row, grad_b);
        }
    }
}

macro_rules! dkdv_kernel {
    ($name:ident, $half:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            d_out: *const f32,
            lse: *const f32,
            d: *const f32,
            dk: *mut f32,
            dv: *mut f32,
            heads: i32,
            sequence: i32,
            scale: f32,
        ) {
            backward::<$half, true>(q, k, v, d_out, lse, d, dk, dv, heads, sequence, scale);
        }
    };
}

macro_rules! dq_kernel {
    ($name:ident, $half:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            q: *const f32,
            k: *const f32,
            v: *const f32,
            d_out: *const f32,
            lse: *const f32,
            d: *const f32,
            dq: *mut f32,
            heads: i32,
            sequence: i32,
            scale: f32,
        ) {
            backward::<$half, false>(
                q,
                k,
                v,
                d_out,
                lse,
                d,
                dq,
                core::ptr::null_mut(),
                heads,
                sequence,
                scale,
            );
        }
    };
}

dkdv_kernel!(flash_attn_bwd_dkdv_kernel, false);
dkdv_kernel!(flash_attn_bwd_dkdv_kernel_fp16, true);
dq_kernel!(flash_attn_bwd_dq_kernel, false);
dq_kernel!(flash_attn_bwd_dq_kernel_fp16, true);
