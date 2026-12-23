//! RAII IEEE-754 floating-point control guard (`FTZ=0, DAZ=0, RNE`, ADR-0002).
//!
//! Host audio/GPU drivers can mutate thread `MXCSR` (`x86_64`) or `FPCR` (`aarch64`) to enable
//! flush-to-zero (`FTZ`) or non-default rounding, breaking cross-platform parity with WebAssembly
//! (which mandates IEEE-754 subnormals and round-to-nearest-even).
//!
//! `DeterministicFpGuard` enforces `FTZ=0, DAZ=0, RNE` for the lifetime of a step or worker task
//! and restores the caller's exact register state on drop. Pair with software subnormal flushing
//! (`1e-20 -> +0.0`) so native targets incur zero subnormal microcode stalls.

/// Scoped guard enforcing deterministic IEEE-754 rounding and subnormal handling.
#[derive(Debug)]
pub struct DeterministicFpGuard {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    prev_mxcsr: u32,
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    prev_fpcr: u64,
    #[cfg(not(any(
        all(target_arch = "x86_64", not(miri)),
        all(target_arch = "aarch64", not(miri))
    )))]
    _private: (),
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
const MXCSR_FTZ_BIT: u32 = 1 << 15;
#[cfg(all(target_arch = "x86_64", not(miri)))]
const MXCSR_RC_MASK: u32 = 0b11 << 13;
#[cfg(all(target_arch = "x86_64", not(miri)))]
const MXCSR_DAZ_BIT: u32 = 1 << 6;
#[cfg(all(target_arch = "x86_64", not(miri)))]
const MXCSR_DETERMINISTIC_CLEAR_MASK: u32 = MXCSR_FTZ_BIT | MXCSR_RC_MASK | MXCSR_DAZ_BIT;

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn read_mxcsr() -> u32 {
    let mut csr: u32 = 0;
    // SAFETY: SSE2 `stmxcsr` is baseline on all `x86_64` targets and writes 4 bytes to `&mut csr`.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{ptr}]",
            ptr = in(reg) &mut csr,
            options(nostack, preserves_flags),
        );
    }
    csr
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn write_mxcsr(csr: u32) {
    // SAFETY: SSE2 `ldmxcsr` is baseline on all `x86_64` targets and updates only this thread's FP control.
    unsafe {
        core::arch::asm!(
            "ldmxcsr [{ptr}]",
            ptr = in(reg) &csr,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
const FPCR_FZ_BIT: u64 = 1 << 24;
#[cfg(all(target_arch = "aarch64", not(miri)))]
const FPCR_RMODE_MASK: u64 = 0b11 << 22;
#[cfg(all(target_arch = "aarch64", not(miri)))]
const FPCR_FZ16_BIT: u64 = 1 << 19;
#[cfg(all(target_arch = "aarch64", not(miri)))]
const FPCR_AH_BIT: u64 = 1 << 1;
#[cfg(all(target_arch = "aarch64", not(miri)))]
const FPCR_DETERMINISTIC_CLEAR_MASK: u64 =
    FPCR_FZ_BIT | FPCR_RMODE_MASK | FPCR_FZ16_BIT | FPCR_AH_BIT;

impl DeterministicFpGuard {
    /// Enters a deterministic IEEE-754 scope (`FTZ=0, DAZ=0, RNE`), saving prior thread FP state.
    #[inline]
    pub fn enter() -> Self {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            // SAFETY: Per-thread `MXCSR` read/write; `Drop` restores `prev_mxcsr`.
            unsafe {
                let prev_mxcsr = read_mxcsr();
                let desired = prev_mxcsr & !MXCSR_DETERMINISTIC_CLEAR_MASK;
                if desired != prev_mxcsr {
                    write_mxcsr(desired);
                }
                Self { prev_mxcsr }
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: Unprivileged per-thread `fpcr` read/write on AArch64; `Drop` restores it.
            unsafe {
                let prev_fpcr: u64;
                core::arch::asm!("mrs {}, fpcr", out(reg) prev_fpcr, options(nomem, nostack));
                let desired = prev_fpcr & !FPCR_DETERMINISTIC_CLEAR_MASK;
                if desired != prev_fpcr {
                    core::arch::asm!("msr fpcr, {}", in(reg) desired, options(nomem, nostack));
                }
                Self { prev_fpcr }
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            Self { _private: () }
        }
    }

    /// Returns `true` if the current thread's hardware FP control register is in canonical
    /// `FTZ=0, DAZ=0, RNE` mode.
    #[inline]
    pub fn is_canonical_thread_state() -> bool {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            // SAFETY: Per-thread `MXCSR` read.
            let csr = unsafe { read_mxcsr() };
            (csr & MXCSR_DETERMINISTIC_CLEAR_MASK) == 0
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: Unprivileged per-thread `fpcr` read on AArch64.
            let fpcr: u64;
            unsafe {
                core::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack));
            }
            (fpcr & FPCR_DETERMINISTIC_CLEAR_MASK) == 0
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", not(miri)),
            all(target_arch = "aarch64", not(miri))
        )))]
        {
            true
        }
    }
}

impl Drop for DeterministicFpGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            // SAFETY: Restores the exact `MXCSR` saved when this guard was constructed.
            unsafe {
                let current = read_mxcsr();
                if current != self.prev_mxcsr {
                    write_mxcsr(self.prev_mxcsr);
                }
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        {
            // SAFETY: Restores the exact `FPCR` saved when this guard was constructed.
            unsafe {
                core::arch::asm!("msr fpcr, {}", in(reg) self.prev_fpcr, options(nomem, nostack));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_enforces_canonical_mode_and_restores_dirty_host_state() {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            // SAFETY: Test intentionally dirties FTZ|DAZ on this thread and restores it below.
            let original = unsafe { read_mxcsr() };
            let dirty = original | MXCSR_FTZ_BIT | MXCSR_DAZ_BIT;
            // SAFETY: Setting FTZ|DAZ on this test thread only; restored immediately after drop.
            unsafe { write_mxcsr(dirty) };
            assert!(!DeterministicFpGuard::is_canonical_thread_state());

            {
                let _guard = DeterministicFpGuard::enter();
                assert!(DeterministicFpGuard::is_canonical_thread_state());
                // Subnormal arithmetic must not flush to zero while inside the guard.
                let sub = core::hint::black_box(f32::MIN_POSITIVE) * core::hint::black_box(0.5_f32);
                assert_ne!(sub.to_bits(), 0);
            }

            // SAFETY: Reading back `MXCSR` and restoring original thread state.
            let after_drop = unsafe { read_mxcsr() };
            // SAFETY: Restoring original `MXCSR` for test hygiene.
            unsafe { write_mxcsr(original) };
            assert_eq!(
                after_drop & (MXCSR_FTZ_BIT | MXCSR_DAZ_BIT),
                MXCSR_FTZ_BIT | MXCSR_DAZ_BIT
            );
        }

        let _guard = DeterministicFpGuard::enter();
        assert!(DeterministicFpGuard::is_canonical_thread_state());
    }
}
