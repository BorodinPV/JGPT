use crate::linear_index;
use core::arch::asm;

#[inline(always)]
pub(crate) fn fma(a: f32, b: f32, c: f32) -> f32 {
    let result;
    unsafe {
        asm!("fma.rn.f32 {result}, {a}, {b}, {c};",
            result = out(reg32) result, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c,
            options(nomem, nostack, pure));
    }
    result
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    if x >= 20.0 {
        1.0
    } else if x <= -20.0 {
        0.0
    } else {
        1.0 / (1.0 + libm::expf(-x))
    }
}

const GELU_FACTOR: f32 = 0.7978845608;
const GELU_CUBIC: f32 = 0.044715;

#[inline(always)]
fn gelu_tanh(x: f32) -> f32 {
    libm::tanhf(GELU_FACTOR * fma(GELU_CUBIC, x * x * x, x))
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gelu_kernel(src: *const f32, dst: *mut f32, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        let x = *src.offset(i);
        *dst.offset(i) = 0.5 * x * (1.0 + gelu_tanh(x));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sigmoid_kernel(src: *const f32, dst: *mut f32, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        *dst.offset(i) = sigmoid(*src.offset(i));
    }
}

#[inline(always)]
fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
    value ^ (value >> 31)
}

#[inline(always)]
fn step_seed(seed: u64, layer: i32, site: i32) -> u64 {
    let layer = (i64::from(layer) + 1) as u64;
    let site = (i64::from(site) + 1) as u64;
    mix64(seed ^ layer.wrapping_mul(0xC2B2AE3D27D4EB4F) ^ site.wrapping_mul(0x165667B19E3779F9))
}

#[inline(always)]
fn keep_scale(i: isize, p: f32, seed: u64) -> f32 {
    let hash = mix64(seed ^ (i as u64).wrapping_mul(0x9E3779B97F4A7C15));
    let uniform = (hash >> 40) as f32 * (1.0 / 16777216.0);
    if uniform >= p {
        1.0 / (1.0 - p)
    } else {
        0.0
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn dropout_kernel(
    src: *const f32,
    dst: *mut f32,
    n: i32,
    p: f32,
    seed: u64,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        *dst.offset(i) = *src.offset(i) * keep_scale(i, p, seed);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn dropout_kernel_from_step_seed(
    src: *const f32,
    dst: *mut f32,
    n: i32,
    p: f32,
    seed: *const u64,
    layer: i32,
    site: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        *dst.offset(i) = *src.offset(i) * keep_scale(i, p, step_seed(*seed, layer, site));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn residual_dropout_add_from_step_seed_kernel(
    dst: *mut f32,
    residual: *const f32,
    branch: *mut f32,
    n: i32,
    p: f32,
    seed: *const u64,
    layer: i32,
    site: i32,
    write_branch: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let branch = branch.offset(i);
        let scale = keep_scale(i, p, step_seed(*seed, layer, site));
        let dropped = *branch * scale;
        *dst.offset(i) = *residual.offset(i) + dropped;
        if write_branch != 0 {
            *branch = dropped;
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mul_kernel(a: *const f32, b: *const f32, out: *mut f32, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        *out.offset(i) = *a.offset(i) * *b.offset(i);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn mul_scalar_kernel(
    src: *const f32,
    dst: *mut f32,
    n: i32,
    scalar: f32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        *dst.offset(i) = *src.offset(i) * scalar;
    }
}

#[inline(always)]
unsafe fn scale_inplace(dst: *mut f32, n: i32, scalar: f32) {
    let i = linear_index() as isize;
    if i < n as isize {
        *dst.offset(i) *= scalar;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn scale_inplace_kernel(dst: *mut f32, n: i32, scalar: f32) {
    scale_inplace(dst, n, scalar);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn scale_inplace_kernel_extra(dst: *mut f32, n: i32, scalar: f32) {
    scale_inplace(dst, n, scalar);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sum_squares_kernel(src: *const f32, dst: *mut f32, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        let value = *src.offset(i);
        asm!("red.global.add.f32 [{dst}], {square};",
            dst = in(reg64) dst, square = in(reg32) value * value,
            options(nostack));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn float_to_double_kernel(src: *const f32, dst: *mut f64, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        *dst.offset(i) = f64::from(*src.offset(i));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn multiply_bwd_kernel(
    upstream: *const f32,
    a: *const f32,
    b: *const f32,
    da: *mut f32,
    db: *mut f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let grad = *upstream.offset(i);
        let da = da.offset(i);
        let db = db.offset(i);
        *da = fma(grad, *b.offset(i), *da);
        *db = fma(grad, *a.offset(i), *db);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn accumulate_add_kernel(acc: *mut f32, delta: *const f32, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        *acc.offset(i) += *delta.offset(i);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn accumulate_scaled_add_kernel(
    acc: *mut f32,
    delta: *const f32,
    scale: f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let acc = acc.offset(i);
        *acc = fma(*delta.offset(i), scale, *acc);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gelu_bwd_kernel(
    upstream: *const f32,
    input: *const f32,
    gradient: *mut f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let x = *input.offset(i);
        let t = gelu_tanh(x);
        let sech2 = fma(-t, t, 1.0);
        let dtanh = GELU_FACTOR * fma(3.0 * GELU_CUBIC * x, x, 1.0) * sech2;
        let derivative = fma(0.5 * x, dtanh, 0.5 * (1.0 + t));
        let gradient = gradient.offset(i);
        *gradient = fma(*upstream.offset(i), derivative, *gradient);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn swiglu_act_kernel(
    hidden: *const f32,
    gate: *const f32,
    activation: *mut f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let x = *gate.offset(i);
        *activation.offset(i) = *hidden.offset(i) * (x * sigmoid(x));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn swiglu_bwd_kernel(
    upstream: *const f32,
    hidden: *const f32,
    gate: *const f32,
    d_hidden: *mut f32,
    d_gate: *mut f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let x = *gate.offset(i);
        let s = sigmoid(x);
        let grad = *upstream.offset(i);
        let d_swish = grad * *hidden.offset(i);
        let d_hidden = d_hidden.offset(i);
        let d_gate = d_gate.offset(i);
        *d_hidden = fma(grad, x * s, *d_hidden);
        *d_gate += fma(d_swish * x * s, 1.0 - s, d_swish * s);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sigmoid_bwd_kernel(
    upstream: *const f32,
    input: *const f32,
    gradient: *mut f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let s = sigmoid(*input.offset(i));
        let gradient = gradient.offset(i);
        *gradient = fma(*upstream.offset(i) * s, 1.0 - s, *gradient);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn relu_bwd_kernel(
    upstream: *const f32,
    input: *const f32,
    gradient: *mut f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize && *input.offset(i) > 0.0 {
        *gradient.offset(i) += *upstream.offset(i);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn float_token_ids_to_int32_kernel(
    src: *const f32,
    dst: *mut i32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let value;
        asm!("cvt.rzi.s32.f32 {value}, {src};",
            value = out(reg32) value, src = in(reg32) *src.offset(i), options(nomem, nostack, pure));
        *dst.offset(i) = value;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn any_nonfinite_kernel(src: *const f32, flag: *mut u32, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize && !(*src.offset(i)).is_finite() {
        asm!("red.global.or.b32 [{flag}], 1;", flag = in(reg64) flag, options(nostack));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn swiglu_bwd_overwrite_half_kernel(
    upstream: *const f32,
    hidden: *const f32,
    gate: *const f32,
    d_hidden: *mut u16,
    d_gate: *mut u16,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        let x = *gate.offset(i);
        let s = sigmoid(x);
        let grad = *upstream.offset(i);
        let d_swish = grad * *hidden.offset(i);
        // Same accumulation from +0 as the FP32 overwrite-by-clear path.
        let dh = fma(grad, x * s, 0.0);
        let dg = 0.0 + fma(d_swish * x * s, 1.0 - s, d_swish * s);
        let half_h: u16;
        let half_g: u16;
        asm!(
            "cvt.rn.f16.f32 {half_h}, {dh};",
            "cvt.rn.f16.f32 {half_g}, {dg};",
            half_h = out(reg16) half_h, half_g = out(reg16) half_g,
            dh = in(reg32) dh, dg = in(reg32) dg,
            options(nomem, nostack, pure),
        );
        *d_hidden.offset(i) = half_h;
        *d_gate.offset(i) = half_g;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn swiglu_act_half_io_kernel(
    hidden: *const u16,
    gate: *const u16,
    activation: *mut u16,
    n: i32,
) {
    let i = linear_index() as usize;
    if i < n as usize {
        let x = crate::read_half(*gate.add(i));
        let h = crate::read_half(*hidden.add(i));
        *activation.add(i) = crate::write_half(h * (x * sigmoid(x)));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn swiglu_bwd_half_io_kernel(
    upstream: *const f32,
    hidden: *const u16,
    gate: *const u16,
    d_hidden: *mut u16,
    d_gate: *mut u16,
    n: i32,
) {
    let i = linear_index() as usize;
    if i < n as usize {
        let x = crate::read_half(*gate.add(i));
        let h = crate::read_half(*hidden.add(i));
        let s = sigmoid(x);
        let grad = *upstream.add(i);
        let d_swish = grad * h;
        *d_hidden.add(i) = crate::write_half(fma(grad, x * s, 0.0));
        *d_gate.add(i) = crate::write_half(0.0 + fma(d_swish * x * s, 1.0 - s, d_swish * s));
    }
}
