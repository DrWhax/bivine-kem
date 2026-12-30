//! Cortex-M3 image of the masked gadgets for `scripts/leakage_sim.py`.
//!
//! The simulator loads the ELF into Unicorn, calls `bvh_setup` once, then for every trace writes
//! input shares and mask randomness, calls `harness_run(id)` and records the instructions of the
//! gadget call. `harness_run` resets the bump allocator, so every trace sees the same addresses.
#![no_std]
#![no_main]

use bivine_kem::masked::leakage_harness as h;
use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;

const HEAP: usize = 1 << 20;

struct Bump {
    heap: UnsafeCell<[u8; HEAP]>,
    next: UnsafeCell<usize>,
}

// SAFETY: the simulator runs one thread.
unsafe impl Sync for Bump {}

unsafe impl GlobalAlloc for Bump {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: single-threaded; `next` and `heap` are only touched here and in `harness_run`.
        unsafe {
            let next = &mut *self.next.get();
            let start = (*next + l.align() - 1) & !(l.align() - 1);
            if start + l.size() > HEAP {
                return core::ptr::null_mut();
            }
            *next = start + l.size();
            (self.heap.get() as *mut u8).add(start)
        }
    }
    unsafe fn dealloc(&self, _: *mut u8, _: Layout) {}
}

#[global_allocator]
static ALLOC: Bump = Bump { heap: UnsafeCell::new([0; HEAP]), next: UnsafeCell::new(0) };

/// Gadget ids: `0..h::ENTRIES.len()` are the library's entry points (each gadget with 3 shares,
/// then with 5), followed by the two positive controls. `scripts/leakage_sim.py` uses the same
/// numbering.
static CONTROLS: [extern "C" fn(); 2] = [ctl_first_order, ctl_transition];

/// Positive control: unmasks input 0 in a register (first-order leak by construction).
extern "C" fn ctl_first_order() {
    let i = &raw const h::BVH_IN as *const u8;
    // SAFETY: in bounds of BVH_IN.
    unsafe {
        let x = core::ptr::read_volatile(i) ^ core::ptr::read_volatile(i.add(256)) ^ core::ptr::read_volatile(i.add(512));
        core::ptr::write_volatile(&raw mut h::BVH_OUT as *mut u8, x);
    }
}

/// Positive control: share 1 overwrites the register holding share 0, then share 2 is loaded on
/// its own. No value depends on two shares, but the overwrite's transition HD(s0, s1) does: a
/// second-order (bivariate) leak that value-based reasoning misses.
extern "C" fn ctl_transition() {
    let i = &raw const h::BVH_IN as *const u8;
    // SAFETY: loads from BVH_IN only.
    unsafe {
        core::arch::asm!(
            "movs {r}, #0",
            "movs {q}, #0",
            "ldrb {r}, [{p}]",
            "ldrb {r}, [{p}, #256]",
            "movs {r}, #0",
            "nop", "nop",
            "ldrb {q}, [{p}, #512]",
            "movs {q}, #0",
            p = in(reg) i,
            r = out(reg) _,
            q = out(reg) _,
            options(nostack, readonly),
        );
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn harness_run(id: u32) {
    // SAFETY: single-threaded; no allocation is live between runs.
    unsafe { *ALLOC.next.get() = 0 };
    let id = id as usize;
    let n = h::ENTRIES.len();
    if id < n { (h::ENTRIES[id])() } else { (CONTROLS[id - n])() }
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
