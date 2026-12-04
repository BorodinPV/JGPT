use std::cell::RefCell;
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> c_int;
}

#[link(name = "cublas")]
unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut *mut c_void) -> c_int;
    fn cublasDestroy_v2(handle: *mut c_void) -> c_int;
    fn cublasSgemm_v2(
        handle: *mut c_void,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const c_void,
        lda: c_int,
        b: *const c_void,
        ldb: c_int,
        beta: *const f32,
        c: *mut c_void,
        ldc: c_int,
    ) -> c_int;
}

#[cfg(jgpt_rust_device_kernels)]
#[path = "../device-kernels/host/tts_launch.rs"]
mod tts_launch;
#[cfg(jgpt_rust_device_kernels)]
use tts_launch::*;

#[cfg(not(jgpt_rust_device_kernels))]
unsafe extern "C" {
    fn jgpt_pack_windows(
        input: *const c_void,
        active: *const c_void,
        packed: *mut c_void,
        frames: c_int,
        width: c_int,
        dilation: c_int,
    ) -> c_int;
    fn jgpt_sum_input_gradient(
        packed: *const c_void,
        active: *const c_void,
        gradient: *mut c_void,
        frames: c_int,
        width: c_int,
        dilation: c_int,
    ) -> c_int;
    fn jgpt_finish_layer(
        output: *mut c_void,
        preactivation: *mut c_void,
        input: *const c_void,
        bias: *const c_void,
        active: *const c_void,
        frames: c_int,
        width: c_int,
    ) -> c_int;
    fn jgpt_gelu_gradient(
        upstream: *mut c_void,
        bias: *mut c_void,
        pass: *const c_void,
        preactivation: *const c_void,
        active: *const c_void,
        frames: c_int,
        width: c_int,
    ) -> c_int;
    fn jgpt_add_residual_gradient(
        dx: *mut c_void,
        pass: *const c_void,
        active: *const c_void,
        frames: c_int,
        width: c_int,
    ) -> c_int;
}

#[derive(Default)]
struct Buffer {
    pointer: *mut c_void,
    capacity: usize,
}

impl Buffer {
    fn reserve(&mut self, len: usize) -> Result<(), c_int> {
        if len <= self.capacity {
            return Ok(());
        }
        let capacity = len.next_power_of_two();
        let mut pointer = null_mut();
        cuda(unsafe { cudaMalloc(&mut pointer, capacity * size_of::<f32>()) })?;
        *self = Self { pointer, capacity };
        Ok(())
    }

    fn upload<T>(&mut self, values: &[T]) -> Result<(), c_int> {
        self.reserve(size_of_val(values).div_ceil(size_of::<f32>()))?;
        cuda(unsafe { cudaMemcpy(self.pointer, values.as_ptr().cast(), size_of_val(values), 1) })
    }

    fn download(&self, values: &mut [f32]) -> Result<(), c_int> {
        cuda(unsafe {
            cudaMemcpy(
                values.as_mut_ptr().cast(),
                self.pointer,
                size_of_val(values),
                2,
            )
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            unsafe { cudaFree(self.pointer) };
        }
    }
}

struct Blas(*mut c_void);
impl Blas {
    fn new() -> Result<Self, c_int> {
        let mut handle = null_mut();
        blas(unsafe { cublasCreate_v2(&mut handle) })?;
        Ok(Self(handle))
    }
}
impl Drop for Blas {
    fn drop(&mut self) {
        unsafe { cublasDestroy_v2(self.0) };
    }
}

#[derive(Default)]
struct Layer {
    step: i64,
    shape: (usize, usize, usize),
    preactivation: Buffer,
    weights: Buffer,
    packed: Buffer,
    active: Buffer,
}

#[derive(Default)]
struct Workspace {
    handle: Option<Blas>,
    input: Buffer,
    upstream: Buffer,
    residual: Buffer,
    bias: Buffer,
    output: Buffer,
    input_gradient: Buffer,
    weight_gradient: Buffer,
    layers: [Layer; 6],
    uncached: Layer,
    dy: Vec<f32>,
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace::default());
}

fn cuda(status: c_int) -> Result<(), c_int> {
    if status == 0 {
        Ok(())
    } else {
        Err(1000 + status)
    }
}

fn blas(status: c_int) -> Result<(), c_int> {
    if status == 0 {
        Ok(())
    } else {
        Err(2000 + status)
    }
}

fn convolution(
    workspace: &mut Workspace,
    step: i64,
    layer: usize,
    frames: usize,
    width: usize,
    dilation: usize,
    active: &[u8],
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    upstream: &[f32],
    output: &mut [f32],
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
) -> Result<(), c_int> {
    const TAPS: usize = 5;
    let columns = width * TAPS;
    let Workspace {
        handle,
        input: x,
        upstream: g,
        residual,
        bias: device_bias,
        output: y,
        input_gradient: gx,
        weight_gradient: gw,
        layers,
        uncached,
        dy,
    } = workspace;
    if handle.is_none() {
        *handle = Some(Blas::new()?);
    }
    let handle = handle.as_ref().unwrap();
    let (f, c, k, d) = (
        frames as c_int,
        width as c_int,
        columns as c_int,
        dilation as c_int,
    );
    let cached = if step == 0 {
        uncached
    } else {
        &mut layers[layer]
    };
    let Layer {
        step: saved_step,
        shape: saved_shape,
        preactivation,
        weights: w,
        packed,
        active: device_mask,
    } = cached;
    if input.is_empty() {
        if *saved_step != step || *saved_shape != (frames, width, dilation) {
            return Err(-3);
        }
        // A saved forward pass is valid for one backward call only.
        *saved_step = 0;
        x.reserve(frames * width)?;
    } else {
        *saved_step = 0;
        x.upload(input)?;
        device_mask.upload(active)?;
        packed.reserve(frames * columns)?;
        cuda(unsafe {
            jgpt_pack_windows(x.pointer, device_mask.pointer, packed.pointer, f, c, d)
        })?;
        w.upload(weights)?;
    }
    if !output.is_empty() {
        y.reserve(output.len())?;
        // Row-major host arrays appear transposed to cuBLAS.
        blas(unsafe {
            cublasSgemm_v2(
                handle.0,
                1,
                0,
                c,
                f,
                k,
                &1.0,
                w.pointer,
                k,
                packed.pointer,
                k,
                &0.0,
                y.pointer,
                c,
            )
        })?;
        if !bias.is_empty() {
            device_bias.upload(bias)?;
            preactivation.reserve(frames * width)?;
            cuda(unsafe {
                jgpt_finish_layer(
                    y.pointer,
                    preactivation.pointer,
                    x.pointer,
                    device_bias.pointer,
                    device_mask.pointer,
                    f,
                    c,
                )
            })?;
        }
        y.download(output)?;
        *saved_step = step;
        *saved_shape = (frames, width, dilation);
    }
    if upstream.is_empty() {
        return Ok(());
    }

    if !db.is_empty() {
        residual.upload(upstream)?;
        g.reserve(frames * width)?;
        device_bias.reserve(width)?;
        cuda(unsafe {
            jgpt_gelu_gradient(
                g.pointer,
                device_bias.pointer,
                residual.pointer,
                preactivation.pointer,
                device_mask.pointer,
                f,
                c,
            )
        })?;
    } else {
        dy.resize(upstream.len(), 0.0);
        for (time, (source, target)) in upstream
            .chunks_exact(width)
            .zip(dy.chunks_exact_mut(width))
            .enumerate()
        {
            if active[time] == 0 {
                target.fill(0.0);
            } else {
                target.copy_from_slice(source);
            }
        }
        g.upload(dy)?;
    }
    gx.reserve(frames * columns)?;
    gw.reserve(dw.len())?;
    unsafe {
        // dX^T (packed) = W^T dY^T, dW^T = X^T dY.
        blas(cublasSgemm_v2(
            handle.0, 0, 0, k, f, c, &1.0, w.pointer, k, g.pointer, c, &0.0, gx.pointer, k,
        ))?;
        blas(cublasSgemm_v2(
            handle.0,
            0,
            1,
            k,
            c,
            f,
            &1.0,
            packed.pointer,
            k,
            g.pointer,
            c,
            &0.0,
            gw.pointer,
            k,
        ))?;
    }
    cuda(unsafe { jgpt_sum_input_gradient(gx.pointer, device_mask.pointer, x.pointer, f, c, d) })?;
    if !db.is_empty() {
        cuda(unsafe {
            jgpt_add_residual_gradient(x.pointer, residual.pointer, device_mask.pointer, f, c)
        })?;
        device_bias.download(db)?;
    }
    x.download(dx)?;
    gw.download(dw)?;
    Ok(())
}

// The JNI bridge validates every array length and passes distinct output buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn jgpt_tts_conv(
    step: i64,
    layer: c_int,
    frames: c_int,
    width: c_int,
    dilation: c_int,
    active: *const u8,
    input: *const f32,
    weights: *const f32,
    bias: *const f32,
    upstream: *const f32,
    output: *mut f32,
    dx: *mut f32,
    dw: *mut f32,
    db: *mut f32,
) -> c_int {
    use std::slice::{from_raw_parts, from_raw_parts_mut};
    let (f, w, d) = (frames as usize, width as usize, dilation as usize);
    unsafe {
        WORKSPACE
            .with(|workspace| {
                convolution(
                    &mut workspace.borrow_mut(),
                    step,
                    layer as usize,
                    f,
                    w,
                    d,
                    from_raw_parts(active, f),
                    if input.is_null() {
                        &[]
                    } else {
                        from_raw_parts(input, f * w)
                    },
                    if weights.is_null() {
                        &[]
                    } else {
                        from_raw_parts(weights, 5 * w * w)
                    },
                    if bias.is_null() {
                        &[]
                    } else {
                        from_raw_parts(bias, w)
                    },
                    if upstream.is_null() {
                        &[]
                    } else {
                        from_raw_parts(upstream, f * w)
                    },
                    if output.is_null() {
                        &mut []
                    } else {
                        from_raw_parts_mut(output, f * w)
                    },
                    if dx.is_null() {
                        &mut []
                    } else {
                        from_raw_parts_mut(dx, f * w)
                    },
                    if dw.is_null() {
                        &mut []
                    } else {
                        from_raw_parts_mut(dw, 5 * w * w)
                    },
                    if db.is_null() {
                        &mut []
                    } else {
                        from_raw_parts_mut(db, w)
                    },
                )
            })
            .err()
            .unwrap_or(0)
    }
}
