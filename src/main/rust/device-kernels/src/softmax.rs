use crate::{
    elementwise::fma,
    linear_index,
    reduction::{
        block_reduce, block_x, shared_base, shared_load, shared_store, thread_x, ROW_BLOCK,
    },
};
use core::arch::asm;

#[inline(always)]
unsafe fn softmax_row(
    src: *const f32,
    dst: *mut f32,
    rows: i64,
    offset: i64,
    inner: i32,
    clamp: bool,
) {
    let row = offset + linear_index();
    if row >= rows {
        return;
    }
    let base = row as isize * inner as isize;
    let mut max = f32::NEG_INFINITY;
    for j in 0..inner as isize {
        max = max.max(*src.offset(base + j));
    }
    let mut sum = 0.0;
    for j in 0..inner as isize {
        let value = libm::expf(*src.offset(base + j) - max);
        *dst.offset(base + j) = value;
        sum += value;
    }
    let inv = 1.0 / if clamp { sum.max(1e-12) } else { sum };
    for j in 0..inner as isize {
        *dst.offset(base + j) *= inv;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn softmax_last_dim_kernel(
    src: *const f32,
    dst: *mut f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    softmax_row(src, dst, rows, offset, inner, false);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn softmax_last_dim_kernel_fp16(
    src: *const f32,
    dst: *mut f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    softmax_row(src, dst, rows, offset, inner, true);
}

#[inline(always)]
unsafe fn block_softmax<const MASKED: bool>(
    src: *const f32,
    dst: *mut f32,
    mask: *const f32,
    scale: f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    let row = offset + block_x();
    if row >= rows || inner <= 0 {
        return;
    }
    let inner = inner as isize;
    let base = row as isize * inner;
    let shared = shared_base();
    let tid = thread_x();
    let mask_base = (row as isize % inner) * inner;
    let mut max = f32::NEG_INFINITY;
    let mut j = tid;
    while j < inner {
        let mut v = *src.offset(base + j);
        if MASKED {
            let bias = if mask.is_null() {
                0.0
            } else {
                *mask.offset(mask_base + j)
            };
            v = if bias == f32::NEG_INFINITY {
                bias
            } else {
                fma(v, scale, bias)
            };
            shared_store(shared, 32 + j, v);
        }
        max = max.max(v);
        j += ROW_BLOCK;
    }
    max = block_reduce::<true>(max, tid, shared);
    let mut total = 0.0;
    j = tid;
    while j < inner {
        let value = if MASKED {
            shared_load(shared, 32 + j)
        } else {
            *src.offset(base + j)
        };
        if !MASKED || value != f32::NEG_INFINITY {
            total += libm::expf(value - max);
        }
        j += ROW_BLOCK;
    }
    let inv = 1.0 / block_reduce::<false>(total, tid, shared).max(1e-12);
    j = tid;
    while j < inner {
        let value = if MASKED {
            shared_load(shared, 32 + j)
        } else {
            *src.offset(base + j)
        };
        *dst.offset(base + j) = if MASKED && value == f32::NEG_INFINITY {
            0.0
        } else {
            libm::expf(value - max) * inv
        };
        j += ROW_BLOCK;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn softmax_last_dim_block_kernel(
    src: *const f32,
    dst: *mut f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    block_softmax::<false>(src, dst, core::ptr::null(), 1.0, rows, offset, inner);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn softmax_scaled_masked_block_kernel(
    src: *const f32,
    dst: *mut f32,
    mask: *const f32,
    scale: f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    block_softmax::<true>(src, dst, mask, scale, rows, offset, inner);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn softmax_scaled_masked_inplace_block_kernel(
    dst: *mut f32,
    mask: *const f32,
    scale: f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    block_softmax::<true>(dst, dst, mask, scale, rows, offset, inner);
}

#[inline(always)]
unsafe fn softmax_backward<const BLOCK: bool>(
    upstream: *const f32,
    p: *const f32,
    gradient: *mut f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    let row = offset + if BLOCK { block_x() } else { linear_index() };
    if row >= rows {
        return;
    }
    let base = row as isize * inner as isize;
    let tid = if BLOCK { thread_x() } else { 0 };
    let stride = if BLOCK { ROW_BLOCK } else { 1 };
    let mut dot = 0.0;
    let mut j = tid;
    while j < inner as isize {
        dot = fma(*p.offset(base + j), *upstream.offset(base + j), dot);
        j += stride;
    }
    if BLOCK {
        dot = block_reduce::<false>(dot, tid, shared_base());
    }
    j = tid;
    while j < inner as isize {
        let i = base + j;
        let dst = gradient.offset(i);
        *dst = fma(*p.offset(i), *upstream.offset(i) - dot, *dst);
        j += stride;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn softmax_last_dim_bwd_kernel(
    upstream: *const f32,
    p: *const f32,
    gradient: *mut f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    softmax_backward::<false>(upstream, p, gradient, rows, offset, inner);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn softmax_last_dim_bwd_block_kernel(
    upstream: *const f32,
    p: *const f32,
    gradient: *mut f32,
    rows: i64,
    offset: i64,
    inner: i32,
) {
    softmax_backward::<true>(upstream, p, gradient, rows, offset, inner);
}

#[inline(always)]
unsafe fn ce<const BLOCK: bool, const FLOAT_TARGET: bool, const CLAMP: bool>(
    logits: *const f32,
    targets: *const i32,
    gradient: *mut f32,
    scale: f32,
    loss: *mut f32,
    valid: *mut u32,
    rows: i32,
    vocab: i32,
) {
    let row = if BLOCK { block_x() } else { linear_index() } as isize;
    if row >= rows as isize {
        return;
    }
    let base = row * vocab as isize;
    let target = if FLOAT_TARGET {
        let value = *targets.cast::<f32>().offset(row);
        let converted;
        asm!("cvt.rzi.s32.f32 {converted}, {value};",
            converted = out(reg32) converted, value = in(reg32) value, options(nomem, nostack, pure));
        converted
    } else {
        *targets.offset(row)
    };
    let tid = if BLOCK { thread_x() } else { 0 };
    let stride = if BLOCK { ROW_BLOCK } else { 1 };
    if !(0..vocab).contains(&target) {
        if !gradient.is_null() {
            let mut j = tid;
            while j < vocab as isize {
                *gradient.offset(base + j) = 0.0;
                j += stride;
            }
        }
        return;
    }
    let mut max = f32::NEG_INFINITY;
    let mut j = tid;
    while j < vocab as isize {
        max = max.max(*logits.offset(base + j));
        j += stride;
    }
    let shared = if BLOCK { shared_base() } else { 0 };
    if BLOCK {
        max = block_reduce::<true>(max, tid, shared);
    }
    let mut sum = 0.0;
    j = tid;
    while j < vocab as isize {
        sum += libm::expf(*logits.offset(base + j) - max);
        j += stride;
    }
    if BLOCK {
        sum = block_reduce::<false>(sum, tid, shared);
    }
    if CLAMP {
        sum = sum.max(1e-12);
    }
    if tid == 0 {
        let row_loss = -(*logits.offset(base + target as isize) - max - libm::logf(sum));
        asm!("red.global.add.f32 [{loss}], {row_loss};", "red.global.add.u32 [{valid}], 1;",
            loss = in(reg64) loss, row_loss = in(reg32) row_loss, valid = in(reg64) valid, options(nostack));
    }
    if !gradient.is_null() {
        let inv = 1.0 / sum;
        j = tid;
        while j < vocab as isize {
            let p = libm::expf(*logits.offset(base + j) - max) * inv;
            let expected = if j == target as isize { 1.0 } else { 0.0 };
            *gradient.offset(base + j) = (p - expected) * scale;
            j += stride;
        }
    }
}

macro_rules! ce_kernel {
    ($name:ident, $target:ty, $block:literal, $float:literal, $clamp:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            logits: *const f32,
            targets: *const $target,
            gradient: *mut f32,
            scale: f32,
            loss: *mut f32,
            valid: *mut u32,
            rows: i32,
            vocab: i32,
        ) {
            ce::<$block, $float, $clamp>(
                logits,
                targets.cast(),
                gradient,
                scale,
                loss,
                valid,
                rows,
                vocab,
            );
        }
    };
}

ce_kernel!(
    cross_entropy_softmax_grad_loss_kernel,
    f32,
    false,
    true,
    false
);
ce_kernel!(
    cross_entropy_softmax_grad_loss_kernel_fp16,
    f32,
    false,
    true,
    true
);
ce_kernel!(
    cross_entropy_softmax_grad_loss_kernel_i32,
    i32,
    false,
    false,
    false
);
ce_kernel!(
    cross_entropy_softmax_grad_loss_kernel_fp16_i32,
    i32,
    false,
    false,
    true
);
ce_kernel!(
    cross_entropy_softmax_grad_loss_block_kernel,
    i32,
    true,
    false,
    true
);
ce_kernel!(
    cross_entropy_softmax_grad_loss_block_kernel_fp16,
    i32,
    true,
    false,
    true
);
