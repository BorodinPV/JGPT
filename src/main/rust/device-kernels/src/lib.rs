#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

mod basic;
mod elementwise;
mod flash;
mod layout;
mod norm;
mod optimizer;
mod reduction;
mod sampled_head;
mod softmax;
mod tts;

#[inline(always)]
fn linear_index() -> i64 {
    use core::arch::asm;

    let block: u32;
    let width: u32;
    let thread: u32;
    unsafe {
        asm!(
            "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {width}, %ntid.x;",
            "mov.u32 {thread}, %tid.x;",
            block = out(reg32) block,
            width = out(reg32) width,
            thread = out(reg32) thread,
            options(nomem, nostack, pure),
        );
    }
    i64::from(block) * i64::from(width) + i64::from(thread)
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        unsafe { core::arch::asm!("trap;", options(nomem, nostack)) }
    }
}

#[inline(always)]
fn read_half(bits: u16) -> f32 {
    let value;
    unsafe {
        core::arch::asm!("cvt.f32.f16 {value}, {bits};",
            value = out(reg32) value, bits = in(reg16) bits, options(nomem, nostack, pure));
    }
    value
}

#[inline(always)]
fn write_half(value: f32) -> u16 {
    let bits;
    unsafe {
        core::arch::asm!("cvt.rn.f16.f32 {bits}, {value};",
            bits = out(reg16) bits, value = in(reg32) value, options(nomem, nostack, pure));
    }
    bits
}
