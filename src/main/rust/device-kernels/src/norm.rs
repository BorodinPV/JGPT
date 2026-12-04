use crate::{
    elementwise::fma,
    linear_index,
    reduction::{atomic_add_f32, block_reduce, block_x, shared_base, thread_x, ROW_BLOCK},
};
use core::arch::asm;

#[inline(always)]
fn layer_inverse_std(variance: f32) -> f32 {
    let inv: f32;
    unsafe {
        asm!("rsqrt.approx.f32 {inv}, {variance};",
            inv = out(reg32) inv, variance = in(reg32) variance, options(nomem, nostack, pure));
    }
    inv
}

#[inline(always)]
unsafe fn layer_stats(x: *const f32, width: isize, eps: f32) -> (f32, f32) {
    let mut mean = 0.0;
    for j in 0..width {
        mean += *x.offset(j);
    }
    mean /= width as f32;
    let mut variance = 0.0;
    for j in 0..width {
        let deviation = *x.offset(j) - mean;
        variance = fma(deviation, deviation, variance);
    }
    (mean, layer_inverse_std(variance / width as f32 + eps))
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn layer_norm_fwd_kernel(
    x: *const f32,
    gamma: *const f32,
    beta: *const f32,
    y: *mut f32,
    rows: i32,
    width: i32,
    eps: f32,
) {
    let row = linear_index() as isize;
    if row >= rows as isize {
        return;
    }
    let width = width as isize;
    let offset = row * width;
    let x = x.offset(offset);
    let y = y.offset(offset);
    let (mean, inv) = layer_stats(x, width, eps);
    for j in 0..width {
        let normalized = (*x.offset(j) - mean) * inv;
        *y.offset(j) = fma(normalized, *gamma.offset(j), *beta.offset(j));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn layer_norm_bwd_kernel(
    dy: *const f32,
    x: *const f32,
    gamma: *const f32,
    eps: f32,
    dx: *mut f32,
    d_gamma: *mut f32,
    d_beta: *mut f32,
    rows: i32,
    width: i32,
) {
    let row = linear_index() as isize;
    if row >= rows as isize {
        return;
    }
    let width = width as isize;
    let offset = row * width;
    let (x, dy, dx) = (x.offset(offset), dy.offset(offset), dx.offset(offset));
    let (mean, inv) = layer_stats(x, width, eps);
    let mut sum_dh = 0.0;
    let mut sum_dh_xh = 0.0;
    for j in 0..width {
        let xh = (*x.offset(j) - mean) * inv;
        let dh = *dy.offset(j) * *gamma.offset(j);
        sum_dh += dh;
        sum_dh_xh = fma(dh, xh, sum_dh_xh);
    }
    let mean_dh = sum_dh / width as f32;
    let mean_dh_xh = sum_dh_xh / width as f32;
    for j in 0..width {
        let xh = (*x.offset(j) - mean) * inv;
        let grad = *dy.offset(j);
        let dh = grad * *gamma.offset(j);
        atomic_add_f32(d_gamma.offset(j), grad * xh);
        atomic_add_f32(d_beta.offset(j), grad);
        let dst = dx.offset(j);
        *dst = fma(inv, fma(-xh, mean_dh_xh, dh - mean_dh), *dst);
    }
}

trait RmsInput: Copy {
    fn to_f32(self) -> f32;
}

impl RmsInput for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}

impl RmsInput for u16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        crate::read_half(self)
    }
}

#[inline(always)]
unsafe fn inverse_rms<T: RmsInput, const BLOCK: bool>(
    x: *const T,
    width: isize,
    eps: f32,
    start: isize,
    stride: isize,
) -> f32 {
    let mut square_sum = 0.0;
    let mut j = start;
    while j < width {
        let value = (*x.offset(j)).to_f32();
        square_sum = fma(value, value, square_sum);
        j += stride;
    }
    if BLOCK {
        square_sum = block_reduce::<false>(square_sum, start, shared_base());
    }
    let rms = libm::sqrtf(square_sum / width as f32 + eps);
    if rms > 0.0 && rms.is_finite() {
        1.0 / rms
    } else {
        0.0
    }
}

#[inline(always)]
unsafe fn rms_forward<const BLOCK: bool>(
    x: *const f32,
    gamma: *const f32,
    y: *mut f32,
    rows: i32,
    width: i32,
    eps: f32,
) {
    let row = if BLOCK { block_x() } else { linear_index() } as isize;
    if row >= rows as isize {
        return;
    }
    let width = width as isize;
    let offset = row * width;
    let x = x.offset(offset);
    let y = y.offset(offset);
    let start = if BLOCK { thread_x() } else { 0 };
    let stride = if BLOCK { ROW_BLOCK } else { 1 };
    let inv = inverse_rms::<_, BLOCK>(x, width, eps, start, stride);
    let mut j = start;
    while j < width {
        *y.offset(j) = *x.offset(j) * inv * *gamma.offset(j);
        j += stride;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rms_norm_fwd_kernel(
    x: *const f32,
    gamma: *const f32,
    y: *mut f32,
    rows: i32,
    width: i32,
    eps: f32,
) {
    rms_forward::<false>(x, gamma, y, rows, width, eps);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rms_norm_fwd_block_kernel(
    x: *const f32,
    gamma: *const f32,
    y: *mut f32,
    rows: i32,
    width: i32,
    eps: f32,
) {
    rms_forward::<true>(x, gamma, y, rows, width, eps);
}

#[inline(always)]
unsafe fn rms_backward<T: RmsInput, const BLOCK: bool, const OVERWRITE: bool>(
    dy: *const f32,
    x: *const T,
    gamma: *const f32,
    eps: f32,
    dx: *mut f32,
    d_gamma: *mut f32,
    residual: *const f32,
    rows: i32,
    width: i32,
    residual_after_norm: bool,
) {
    let row = if BLOCK { block_x() } else { linear_index() } as isize;
    if row >= rows as isize {
        return;
    }
    let width = width as isize;
    let offset = row * width;
    let (x, dy, dx) = (x.offset(offset), dy.offset(offset), dx.offset(offset));
    let start = if BLOCK { thread_x() } else { 0 };
    let stride = if BLOCK { ROW_BLOCK } else { 1 };
    let inv = inverse_rms::<_, BLOCK>(x, width, eps, start, stride);
    let mut dot = 0.0;
    let mut j = start;
    while j < width {
        dot = fma((*x.offset(j)).to_f32() * *gamma.offset(j), *dy.offset(j), dot);
        j += stride;
    }
    if BLOCK {
        dot = block_reduce::<false>(dot, start, shared_base());
    }
    let mean = dot / width as f32;
    j = start;
    while j < width {
        let xj = (*x.offset(j)).to_f32();
        let grad = *dy.offset(j);
        atomic_add_f32(d_gamma.offset(j), grad * xj * inv);
        let mut value = fma(-inv * inv * inv * xj, mean, inv * *gamma.offset(j) * grad);
        let dst = dx.offset(j);
        if OVERWRITE && residual_after_norm {
            // Norm1 formerly added the residual after accumulating into +0.
            *dst = (0.0 + value) + *residual.offset(offset + j);
        } else {
            if !residual.is_null() {
                value += *residual.offset(offset + j);
            }
            if OVERWRITE {
                *dst = 0.0 + value;
            } else {
                *dst += value;
            }
        }
        j += stride;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rms_norm_bwd_kernel(
    dy: *const f32,
    x: *const f32,
    gamma: *const f32,
    eps: f32,
    dx: *mut f32,
    d_gamma: *mut f32,
    residual: *const f32,
    rows: i32,
    width: i32,
) {
    rms_backward::<_, false, false>(dy, x, gamma, eps, dx, d_gamma, residual, rows, width, false);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rms_norm_bwd_block_kernel(
    dy: *const f32,
    x: *const f32,
    gamma: *const f32,
    eps: f32,
    dx: *mut f32,
    d_gamma: *mut f32,
    residual: *const f32,
    rows: i32,
    width: i32,
) {
    rms_backward::<_, true, false>(dy, x, gamma, eps, dx, d_gamma, residual, rows, width, false);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn rms_norm_bwd_half_residual_kernel(
    dy: *const f32,
    x: *const u16,
    gamma: *const f32,
    eps: f32,
    dx: *mut f32,
    d_gamma: *mut f32,
    residual: *const f32,
    rows: i32,
    width: i32,
    residual_after_norm: i32,
) {
    rms_backward::<_, true, true>(
        dy, x, gamma, eps, dx, d_gamma, residual, rows, width, residual_after_norm != 0,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn fused_rms_norm_matmul_kernel(
    x: *const f32,
    gamma: *const f32,
    weights: *const f32,
    logits: *mut f32,
    rows: i32,
    width: i32,
    vocab: i32,
    eps: f32,
) {
    let row = linear_index() as isize;
    if row >= rows as isize {
        return;
    }
    let (width, vocab) = (width as isize, vocab as isize);
    let x = x.offset(row * width);
    let inv = inverse_rms::<_, false>(x, width, eps, 0, 1);
    let logits = logits.offset(row * vocab);
    for token in 0..vocab {
        let mut sum = 0.0;
        for j in 0..width {
            let normalized = *x.offset(j) * inv * *gamma.offset(j);
            sum = fma(normalized, *weights.offset(j * vocab + token), sum);
        }
        *logits.offset(token) = sum;
    }
}
