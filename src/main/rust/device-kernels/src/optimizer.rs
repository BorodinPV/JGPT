use crate::{
    elementwise::fma,
    linear_index,
    reduction::{block_x, thread_x},
};
use core::arch::asm;

struct AdamW {
    rate: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    inv_bias1: f32,
    inv_bias2: f32,
}

impl AdamW {
    #[inline(always)]
    unsafe fn step(&self, param: *mut f32, grad: f32, moment: *mut f32, variance: *mut f32) {
        let m = fma(self.beta1, *moment, (1.0 - self.beta1) * grad);
        let v = fma(self.beta2, *variance, (1.0 - self.beta2) * grad * grad);
        *moment = m;
        *variance = v;
        let normalized = (m * self.inv_bias1) / (libm::sqrtf(v * self.inv_bias2) + self.eps);
        let weight = *param;
        *param = fma(-self.rate, fma(self.decay, weight, normalized), weight);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn adamw_step_kernel(
    param: *mut f32,
    grad: *const f32,
    moment: *mut f32,
    variance: *mut f32,
    rate: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    inv_bias1: f32,
    inv_bias2: f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        AdamW {
            rate,
            beta1,
            beta2,
            eps,
            decay,
            inv_bias1,
            inv_bias2,
        }
        .step(
            param.offset(i),
            *grad.offset(i),
            moment.offset(i),
            variance.offset(i),
        );
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn adamw_step_kernel_segments(
    params: *const usize,
    grads: *const usize,
    moments: *const usize,
    variances: *const usize,
    lengths: *const i32,
    segments: i32,
    rate: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    inv_bias1: f32,
    inv_bias2: f32,
) {
    let segment = block_x() as isize;
    if segment >= segments as isize {
        return;
    }
    let n = *lengths.offset(segment) as isize;
    if n <= 0 {
        return;
    }
    let param = *params.offset(segment) as *mut f32;
    let grad = *grads.offset(segment) as *const f32;
    let moment = *moments.offset(segment) as *mut f32;
    let variance = *variances.offset(segment) as *mut f32;
    let threads: u32;
    asm!("mov.u32 {threads}, %ntid.x;", threads = out(reg32) threads, options(nomem, pure, nostack));
    let config = AdamW {
        rate,
        beta1,
        beta2,
        eps,
        decay,
        inv_bias1,
        inv_bias2,
    };
    let mut i = thread_x();
    while i < n {
        config.step(
            param.offset(i),
            *grad.offset(i),
            moment.offset(i),
            variance.offset(i),
        );
        i += threads as isize;
    }
}
