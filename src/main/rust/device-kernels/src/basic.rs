use crate::linear_index;
use core::arch::asm;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn vec_add_kernel(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        *out.offset(i) = *a.offset(i) + *b.offset(i);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn vec_sub_kernel(
    a: *const f32,
    b: *const f32,
    out: *mut f32,
    n: i32,
) {
    let i = linear_index() as isize;
    if i < n as isize {
        *out.offset(i) = *a.offset(i) - *b.offset(i);
    }
}

#[inline(always)]
fn relu(value: f32) -> f32 {
    if value > 0.0 {
        value
    } else {
        0.0
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn relu_kernel(src: *const f32, dst: *mut f32, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        *dst.offset(i) = relu(*src.offset(i));
    }
}

#[inline(always)]
unsafe fn f32_to_f16(src: *const f32, dst: *mut u16, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        let half;
        asm!(
            "cvt.rn.f16.f32 {half}, {value};",
            half = out(reg16) half,
            value = in(reg32) *src.offset(i),
            options(nomem, nostack, pure),
        );
        *dst.offset(i) = half;
    }
}

#[inline(always)]
unsafe fn f16_to_f32(src: *const u16, dst: *mut f32, n: i32) {
    let i = linear_index() as isize;
    if i < n as isize {
        let value;
        asm!(
            "cvt.f32.f16 {value}, {half};",
            value = out(reg32) value,
            half = in(reg16) *src.offset(i),
            options(nomem, nostack, pure),
        );
        *dst.offset(i) = value;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn float_to_half_kernel(src: *const f32, dst: *mut u16, n: i32) {
    f32_to_f16(src, dst, n);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn half_to_float_kernel(src: *const u16, dst: *mut f32, n: i32) {
    f16_to_f32(src, dst, n);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn jgpt_f32_to_f16_kernel(src: *const f32, dst: *mut u16, n: i32) {
    f32_to_f16(src, dst, n);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn jgpt_f16_to_f32_kernel(src: *const u16, dst: *mut f32, n: i32) {
    f16_to_f32(src, dst, n);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn bias_relu_inplace_kernel(
    matrix: *mut f32,
    bias: *const f32,
    rows: i32,
    columns: i32,
) {
    let total = i64::from(rows) * i64::from(columns);
    let i = linear_index();
    if columns > 0 && total <= i64::from(i32::MAX) && i < total {
        let element = matrix.offset(i as isize);
        *element = relu(*element + *bias.offset((i % i64::from(columns)) as isize));
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn bias_add_inplace_kernel(
    matrix: *mut f32,
    bias: *const f32,
    rows: i32,
    columns: i32,
) {
    let total = i64::from(rows) * i64::from(columns);
    let i = linear_index();
    if columns > 0 && total <= i64::from(i32::MAX) && i < total {
        *matrix.offset(i as isize) += *bias.offset((i % i64::from(columns)) as isize);
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sum_columns_kernel(
    src: *const f32,
    dst: *mut f32,
    rows: i32,
    columns: i32,
    beta: f32,
) {
    let column = linear_index() as isize;
    if column < columns as isize {
        let mut sum = 0.0;
        for row in 0..rows {
            sum += *src.offset(row as isize * columns as isize + column);
        }
        let output = dst.offset(column);
        if beta == 0.0 {
            *output = sum;
            return;
        }
        let value;
        asm!(
            "fma.rn.f32 {value}, {beta}, {previous}, {sum};",
            value = out(reg32) value,
            beta = in(reg32) beta,
            previous = in(reg32) *output,
            sum = in(reg32) sum,
            options(nomem, nostack, pure),
        );
        *output = value;
    }
}
