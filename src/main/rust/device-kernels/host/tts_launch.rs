use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::{from_mut, null_mut};

type Handle = *mut c_void;

#[link(name = "cuda")]
unsafe extern "C" {
    fn cuCtxGetCurrent(context: *mut Handle) -> c_int;
    fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> c_int;
    fn cuModuleUnload(module: Handle) -> c_int;
    fn cuModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char) -> c_int;
    fn cuLaunchKernel(
        function: Handle,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared: u32,
        stream: Handle,
        params: *mut Handle,
        extra: *mut Handle,
    ) -> c_int;
}

const KERNELS: &[&CStr] = &[
    c"pack_windows",
    c"sum_input_gradient",
    c"finish_layer",
    c"gelu_gradient",
    c"sum_bias",
    c"add_residual_gradient",
];

struct Module {
    context: Handle,
    module: Handle,
    functions: [Handle; KERNELS.len()],
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe { cuModuleUnload(self.module) };
    }
}

impl Module {
    unsafe fn load(context: Handle) -> Result<Self, c_int> {
        let image = include_bytes!(env!("JGPT_TTS_RUST_CUBIN"));
        let mut module = null_mut();
        let status = unsafe { cuModuleLoadData(&mut module, image.as_ptr().cast()) };
        if status != 0 {
            return Err(status);
        }
        let mut loaded = Self {
            context,
            module,
            functions: [null_mut(); KERNELS.len()],
        };
        for (slot, name) in loaded.functions.iter_mut().zip(KERNELS) {
            let status = unsafe { cuModuleGetFunction(slot, module, name.as_ptr()) };
            if status != 0 {
                return Err(status);
            }
        }
        Ok(loaded)
    }
}

thread_local! {
    static MODULES: RefCell<Vec<Module>> = const { RefCell::new(Vec::new()) };
}

unsafe fn launch(kernel: usize, count: u32, params: &mut [Handle]) -> c_int {
    let mut context = null_mut();
    let status = unsafe { cuCtxGetCurrent(&mut context) };
    if status != 0 {
        return status;
    }
    MODULES.with_borrow_mut(|modules| {
        let module = match modules.iter().find(|module| module.context == context) {
            Some(module) => module,
            None => match unsafe { Module::load(context) } {
                Ok(module) => {
                    let index = modules.len();
                    modules.push(module);
                    &modules[index]
                }
                Err(status) => return status,
            },
        };
        unsafe {
            cuLaunchKernel(
                module.functions[kernel],
                count.div_ceil(256),
                1,
                1,
                256,
                1,
                1,
                0,
                null_mut(),
                params.as_mut_ptr(),
                null_mut(),
            )
        }
    })
}

// Kernel parameters point to live host locals until cuLaunchKernel copies them.
macro_rules! launch_params {
    ($kernel:expr, $count:expr, $($arg:ident),+ $(,)?) => {{
        $(let mut $arg = $arg;)+
        unsafe { launch($kernel, $count as u32, &mut [$(from_mut(&mut $arg).cast()),+]) }
    }};
}

pub(super) unsafe fn jgpt_pack_windows(
    input: *const c_void,
    active: *const c_void,
    packed: Handle,
    frames: c_int,
    width: c_int,
    dilation: c_int,
) -> c_int {
    launch_params!(
        0,
        frames * 5 * width,
        input,
        active,
        packed,
        frames,
        width,
        dilation
    )
}

pub(super) unsafe fn jgpt_sum_input_gradient(
    packed: *const c_void,
    active: *const c_void,
    gradient: Handle,
    frames: c_int,
    width: c_int,
    dilation: c_int,
) -> c_int {
    launch_params!(
        1,
        frames * width,
        packed,
        active,
        gradient,
        frames,
        width,
        dilation
    )
}

pub(super) unsafe fn jgpt_finish_layer(
    output: Handle,
    preactivation: Handle,
    input: *const c_void,
    bias: *const c_void,
    active: *const c_void,
    frames: c_int,
    width: c_int,
) -> c_int {
    let count = frames * width;
    launch_params!(
        2,
        count,
        output,
        preactivation,
        input,
        bias,
        active,
        count,
        width
    )
}

pub(super) unsafe fn jgpt_gelu_gradient(
    upstream: Handle,
    bias: Handle,
    pass: *const c_void,
    preactivation: *const c_void,
    active: *const c_void,
    frames: c_int,
    width: c_int,
) -> c_int {
    let count = frames * width;
    let status = launch_params!(
        3,
        count,
        upstream,
        pass,
        preactivation,
        active,
        count,
        width
    );
    if status != 0 {
        return status;
    }
    launch_params!(4, width, bias, upstream, frames, width)
}

pub(super) unsafe fn jgpt_add_residual_gradient(
    dx: Handle,
    pass: *const c_void,
    active: *const c_void,
    frames: c_int,
    width: c_int,
) -> c_int {
    let count = frames * width;
    launch_params!(5, count, dx, pass, active, count, width)
}
