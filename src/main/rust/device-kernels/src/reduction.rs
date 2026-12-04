use core::arch::asm;

pub(crate) const ROW_BLOCK: isize = 256;

#[inline(always)]
pub(crate) fn block_x() -> i64 {
    let n: u32;
    unsafe {
        asm!("mov.u32 {n}, %ctaid.x;", n = out(reg32) n, options(nomem, pure, nostack));
    }
    i64::from(n)
}

#[inline(always)]
pub(crate) fn thread_x() -> isize {
    let n: u32;
    unsafe {
        asm!("mov.u32 {n}, %tid.x;", n = out(reg32) n, options(nomem, pure, nostack));
    }
    n as isize
}

#[inline(always)]
pub(crate) fn barrier() {
    unsafe {
        asm!("bar.sync 0;", options(nostack));
    }
}

// PTX declares the dynamic shared memory segment, whose size is supplied by the CUDA launcher.
core::arch::global_asm!(".extern .shared .align 32 .b8 jgpt_shared[];");

#[inline(always)]
pub(crate) fn shared_base() -> u32 {
    let address;
    unsafe {
        asm!("mov.u32 {address}, jgpt_shared;", address = out(reg32) address,
            options(nomem, pure, nostack));
    }
    address
}

#[inline(always)]
pub(crate) fn shared_store(base: u32, index: isize, value: f32) {
    let address = base + (index as u32) * 4;
    unsafe {
        asm!("st.shared.f32 [{address}], {value};",
        address = in(reg32) address, value = in(reg32) value, options(nostack));
    }
}

#[inline(always)]
pub(crate) fn shared_load(base: u32, index: isize) -> f32 {
    let address = base + (index as u32) * 4;
    let value;
    unsafe {
        asm!("ld.shared.f32 {value}, [{address}];",
        address = in(reg32) address, value = out(reg32) value, options(nostack, readonly));
    }
    value
}

#[inline(always)]
fn warp_reduce<const MAX: bool>(mut value: f32) -> f32 {
    for step in [16_u32, 8, 4, 2, 1] {
        let other;
        unsafe {
            asm!("shfl.sync.bfly.b32 {other}, {value}, {step}, 31, 0xffffffff;",
                other = out(reg32) other, value = in(reg32) value, step = in(reg32) step,
                options(nostack, nomem));
        }
        value = if MAX { value.max(other) } else { value + other };
    }
    value
}

#[inline(always)]
pub(crate) fn block_reduce<const MAX: bool>(value: f32, tid: isize, shared: u32) -> f32 {
    let warp = warp_reduce::<MAX>(value);
    if tid % 32 == 0 {
        shared_store(shared, tid / 32, warp);
    }
    barrier();
    if tid < 32 {
        let neutral = if MAX { f32::NEG_INFINITY } else { 0.0 };
        let value = if tid < ROW_BLOCK / 32 {
            shared_load(shared, tid)
        } else {
            neutral
        };
        let all = warp_reduce::<MAX>(value);
        if tid == 0 {
            shared_store(shared, 0, all);
        }
    }
    barrier();
    let result = shared_load(shared, 0);
    // Keep fast warps from reusing the scratch before slower warps have read the result.
    barrier();
    result
}

#[inline(always)]
pub(crate) unsafe fn atomic_add_f32(dst: *mut f32, value: f32) {
    asm!("red.global.add.f32 [{dst}], {value};",
        dst = in(reg64) dst, value = in(reg32) value, options(nostack));
}
