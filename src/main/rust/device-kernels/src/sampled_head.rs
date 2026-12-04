use crate::{elementwise::fma, layout::tensor_index, linear_index, reduction::atomic_add_f32};
use core::arch::asm;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn lm_head_candidate_logits_kernel(
    hidden: *const f32,
    weights: *const f32,
    ids: *const i32,
    logits: *mut f32,
    rows: i32,
    width: i32,
    vocab: i32,
    candidates: i32,
) {
    if let Some(i) = tensor_index(&[rows, candidates]) {
        let id = *ids.offset(i);
        if !(0..vocab).contains(&id) {
            *logits.offset(i) = f32::NEG_INFINITY;
            return;
        }
        let hidden = hidden.offset(i / candidates as isize * width as isize);
        let mut sum = 0.0;
        for d in 0..width as isize {
            sum = fma(
                *hidden.offset(d),
                *weights.offset(d * vocab as isize + id as isize),
                sum,
            );
        }
        *logits.offset(i) = sum;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_logits_by_ids_kernel(
    logits: *const f32,
    ids: *const i32,
    candidate_logits: *mut f32,
    rows: i32,
    vocab: i32,
    candidates: i32,
) {
    if let Some(i) = tensor_index(&[rows, candidates]) {
        let id = *ids.offset(i);
        *candidate_logits.offset(i) = if (0..vocab).contains(&id) {
            *logits.offset(i / candidates as isize * vocab as isize + id as isize)
        } else {
            f32::NEG_INFINITY
        };
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sampled_ce_first_slot_kernel(
    logits: *const f32,
    ids: *const i32,
    gradient: *mut f32,
    loss: *mut f32,
    valid: *mut u32,
    rows: i32,
    candidates: i32,
    scale: f32,
) {
    let row = linear_index() as isize;
    if row >= rows as isize || candidates <= 0 {
        return;
    }
    let candidates = candidates as isize;
    let base = row * candidates;
    let gradient = gradient.offset(base);
    if *ids.offset(base) < 0 {
        for j in 0..candidates {
            *gradient.offset(j) = 0.0;
        }
        return;
    }

    let logits = logits.offset(base);
    let mut max = *logits;
    for j in 1..candidates {
        let value = *logits.offset(j);
        if value > max {
            max = value;
        }
    }
    let mut sum = 0.0;
    for j in 0..candidates {
        sum += libm::expf(*logits.offset(j) - max);
    }
    let row_loss = if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for j in 0..candidates {
            let p = libm::expf(*logits.offset(j) - max) * inv;
            let g = if j == 0 { p - 1.0 } else { p };
            *gradient.offset(j) = g * scale;
        }
        (max - *logits) + libm::logf(sum)
    } else {
        for j in 0..candidates {
            *gradient.offset(j) = f32::NAN;
        }
        f32::NAN
    };
    atomic_add_f32(loss, row_loss);
    asm!("red.global.add.u32 [{valid}], 1;", valid = in(reg64) valid, options(nostack));
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sampled_lm_head_dhidden_kernel(
    ids: *const i32,
    gradient: *const f32,
    weights: *const f32,
    d_hidden: *mut f32,
    rows: i32,
    width: i32,
    vocab: i32,
    candidates: i32,
) {
    if let Some(i) = tensor_index(&[rows, width]) {
        let base = i / width as isize * candidates as isize;
        let column = i % width as isize * vocab as isize;
        let mut sum = 0.0;
        for j in 0..candidates as isize {
            let id = *ids.offset(base + j);
            if (0..vocab).contains(&id) {
                sum = fma(
                    *gradient.offset(base + j),
                    *weights.offset(column + id as isize),
                    sum,
                );
            }
        }
        *d_hidden.offset(i) = sum;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sampled_lm_head_dw_kernel(
    ids: *const i32,
    gradient: *const f32,
    hidden: *const f32,
    d_weights: *mut f32,
    rows: i32,
    width: i32,
    vocab: i32,
    candidates: i32,
) {
    if let Some(i) = tensor_index(&[rows, candidates]) {
        let id = *ids.offset(i);
        if !(0..vocab).contains(&id) {
            return;
        }
        let grad = *gradient.offset(i);
        if grad == 0.0 {
            return;
        }
        let hidden = hidden.offset(i / candidates as isize * width as isize);
        for d in 0..width as isize {
            let weight = d_weights.offset(d * vocab as isize + id as isize);
            atomic_add_f32(weight, *hidden.offset(d) * grad);
        }
    }
}
