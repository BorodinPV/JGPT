use crate::linear_index;

const TAPS: isize = 5;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn pack_windows(
    input: *const f32,
    active: *const u8,
    packed: *mut f32,
    frames: i32,
    width: i32,
    dilation: i32,
) {
    let i = linear_index() as isize;
    let frames = frames as isize;
    let width = width as isize;
    if width <= 0 || i >= frames * TAPS * width {
        return;
    }
    let time = i / (TAPS * width);
    let tap = (i / width) % TAPS;
    let source = time + (tap - TAPS / 2) * dilation as isize;
    *packed.offset(i) = if *active.offset(time) != 0
        && source >= 0
        && source < frames
        && *active.offset(source) != 0
    {
        *input.offset(source * width + i % width)
    } else {
        0.0
    };
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sum_input_gradient(
    packed: *const f32,
    active: *const u8,
    gradient: *mut f32,
    frames: i32,
    width: i32,
    dilation: i32,
) {
    let i = linear_index() as isize;
    let frames = frames as isize;
    let width = width as isize;
    if width <= 0 || i >= frames * width {
        return;
    }
    let source = i / width;
    let mut sum = 0.0;
    if *active.offset(source) != 0 {
        // Match the reference accumulation order, from the earliest output frame.
        for tap in (0..TAPS).rev() {
            let time = source - (tap - TAPS / 2) * dilation as isize;
            if time >= 0 && time < frames && *active.offset(time) != 0 {
                sum += *packed.offset((time * TAPS + tap) * width + i % width);
            }
        }
    }
    *gradient.offset(i) = sum;
}

#[inline(always)]
fn erf_and_decay(value: f32) -> (f64, f64) {
    let x = f64::from(value).abs() * 0.7071067811865475;
    let decay = libm::exp(-x * x);
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let polynomial = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736)
        * t)
        + 0.254829592)
        * t;
    ((1.0 - polynomial * decay).copysign(f64::from(value)), decay)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn finish_layer(
    output: *mut f32,
    preactivation: *mut f32,
    input: *const f32,
    bias: *const f32,
    active: *const u8,
    count: i32,
    width: i32,
) {
    let i = linear_index() as isize;
    let width = width as isize;
    if width <= 0 || i >= count as isize {
        return;
    }
    if *active.offset(i / width) == 0 {
        *output.offset(i) = 0.0;
        *preactivation.offset(i) = 0.0;
        return;
    }
    let value = *output.offset(i) + *bias.offset(i % width);
    let (erf, _) = erf_and_decay(value);
    let gelu = (0.5 * f64::from(value) * (1.0 + erf)) as f32;
    *preactivation.offset(i) = value;
    *output.offset(i) = *input.offset(i) + 0.5 * gelu;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gelu_gradient(
    upstream: *mut f32,
    pass: *const f32,
    preactivation: *const f32,
    active: *const u8,
    count: i32,
    width: i32,
) {
    let i = linear_index() as isize;
    let width = width as isize;
    if width <= 0 || i >= count as isize {
        return;
    }
    if *active.offset(i / width) == 0 {
        *upstream.offset(i) = 0.0;
        return;
    }
    let value = *preactivation.offset(i);
    let (erf, decay) = erf_and_decay(value);
    let derivative = (0.5 * (1.0 + erf) + f64::from(value) * decay * 0.3989422804014327) as f32;
    *upstream.offset(i) = 0.5 * *pass.offset(i) * derivative;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sum_bias(
    bias: *mut f32,
    upstream: *const f32,
    frames: i32,
    width: i32,
) {
    let channel = linear_index() as isize;
    if channel < width as isize {
        let mut sum = 0.0;
        for time in 0..frames as isize {
            sum += *upstream.offset(time * width as isize + channel);
        }
        *bias.offset(channel) = sum;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn add_residual_gradient(
    dx: *mut f32,
    pass: *const f32,
    active: *const u8,
    count: i32,
    width: i32,
) {
    let i = linear_index() as isize;
    if width > 0 && i < count as isize && *active.offset(i / width as isize) != 0 {
        *dx.offset(i) += *pass.offset(i);
    }
}
