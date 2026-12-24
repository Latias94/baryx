//! RAII IEEE-754 floating-point control guard (`FTZ=0, DAZ=0, RNE`, ADR-0002).
//!
//! Host audio/GPU drivers can mutate thread `MXCSR` (`x86_64`) or `FPCR` (`aarch64`) to enable
//! flush-to-zero (`FTZ`) or non-default rounding, breaking cross-platform parity with WebAssembly
//! (which mandates IEEE-754 subnormals and round-to-nearest-even).
//!
//! `DeterministicFpGuard` is `!Send + !Sync`, checks and enforces `FTZ=0, DAZ=0, RNE` for the
//! duration of a step or worker task, and restores only modified control bits on drop (avoiding
//! serializing register writes on already-canonical hosts).
//!
//! Note on host ABI boundaries: per Rust's floating-point environment contract, foreign C/C++
//! callers that intentionally run with non-default `MXCSR`/`FPCR` rounding or `DAZ` must sanitize
//! FP control state at the FFI boundary before entering Rust code.

use core::marker::PhantomData;

/// Keeps the current thread in round-to-nearest-even mode with gradual underflow.
///
/// Bind the guard for the duration of a worker task. Each worker needs its own
/// `!Send`, `!Sync` guard. Dropping it restores the control bits changed on entry.
/// Foreign callers must establish Rust's required floating-point environment
/// before crossing the FFI boundary.
///
/// ```rust
/// use verim::fp_guard::DeterministicFpGuard;
///
/// let _guard = DeterministicFpGuard::enter();
/// assert!(DeterministicFpGuard::is_canonical_thread_state());
/// ```
///
/// # Errors
///
/// [Self::enter] is infallible and allocation-free. It skips register writes
/// when the thread is already canonical. On targets without a supported control
/// register, the guard is a no-op.
#[derive(Debug)]
pub struct DeterministicFpGuard {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
    prev_mxcsr: u32,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    prev_fpcr: u64,
    _not_send_sync: PhantomData<*mut ()>,
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
const MXCSR_FTZ_BIT: u32 = 1 << 15;
#[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
const MXCSR_RC_MASK: u32 = 0b11 << 13;
#[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
const MXCSR_DAZ_BIT: u32 = 1 << 6;
#[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
const MXCSR_DETERMINISTIC_CLEAR_MASK: u32 = MXCSR_FTZ_BIT | MXCSR_RC_MASK | MXCSR_DAZ_BIT;

#[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
#[inline(always)]
unsafe fn read_mxcsr() -> u32 {
    let mut csr: u32 = 0;
    // SAFETY: The target guarantees SSE. `stmxcsr` reads 4 bytes into `csr`
    // without modifying flags or stack.
    unsafe {
        core::arch::asm!(
            "stmxcsr [{ptr}]",
            ptr = in(reg) &mut csr,
            options(nostack, preserves_flags),
        );
    }
    csr
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
#[inline(always)]
unsafe fn write_mxcsr(csr: u32) {
    // SAFETY: The target guarantees SSE. `ldmxcsr` intentionally omits
    // `preserves_flags` (because MXCSR status flags PE/UE/OE/ZE/DE/IE are part of preserved flags
    // in Rust's `asm!` contract) and omits `nomem` so the compiler acts as a barrier around FP ops.
    unsafe {
        core::arch::asm!(
            "ldmxcsr [{ptr}]",
            ptr = in(reg) &csr,
            options(nostack),
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const FPCR_FZ_BIT: u64 = 1 << 24;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const FPCR_RMODE_MASK: u64 = 0b11 << 22;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const FPCR_FZ16_BIT: u64 = 1 << 19;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const FPCR_AH_BIT: u64 = 1 << 1;
/// `FEAT_AFP` Flush Inputs to Zero (`FIZ`, bit 0 of `FPCR`).
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const FPCR_FIZ_BIT: u64 = 1 << 0;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
const FPCR_DETERMINISTIC_CLEAR_MASK: u64 =
    FPCR_FZ_BIT | FPCR_RMODE_MASK | FPCR_FZ16_BIT | FPCR_AH_BIT | FPCR_FIZ_BIT;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline(always)]
unsafe fn read_fpcr() -> u64 {
    let fpcr: u64;
    // SAFETY: Unprivileged per-thread `fpcr` read on AArch64; omits `nomem` to prevent FP
    // reordering across the guard boundary.
    unsafe {
        core::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nostack, preserves_flags));
    }
    fpcr
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
#[inline(always)]
unsafe fn write_fpcr(fpcr: u64) {
    // SAFETY: Unprivileged per-thread `fpcr` write on AArch64; omits `nomem` to prevent FP
    // reordering across the guard boundary.
    unsafe {
        core::arch::asm!("msr fpcr, {}", in(reg) fpcr, options(nostack, preserves_flags));
    }
}

impl DeterministicFpGuard {
    /// Enters a deterministic IEEE-754 scope (`FTZ=0, DAZ=0, RNE`), saving prior thread FP state.
    #[inline]
    pub fn enter() -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
        {
            // SAFETY: Per-thread `MXCSR` read/write; `Drop` restores non-canonical control bits.
            unsafe {
                let prev_mxcsr = read_mxcsr();
                let desired = prev_mxcsr & !MXCSR_DETERMINISTIC_CLEAR_MASK;
                if desired != prev_mxcsr {
                    write_mxcsr(desired);
                }
                Self {
                    prev_mxcsr,
                    _not_send_sync: PhantomData,
                }
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            // SAFETY: Per-thread `FPCR` read/write; `Drop` restores non-canonical control bits.
            unsafe {
                let prev_fpcr = read_fpcr();
                let desired = prev_fpcr & !FPCR_DETERMINISTIC_CLEAR_MASK;
                if desired != prev_fpcr {
                    write_fpcr(desired);
                }
                Self {
                    prev_fpcr,
                    _not_send_sync: PhantomData,
                }
            }
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse", not(miri)),
            all(target_arch = "aarch64", target_feature = "neon", not(miri))
        )))]
        {
            Self {
                _not_send_sync: PhantomData,
            }
        }
    }

    /// Returns `true` if the current thread's hardware FP control register is in canonical
    /// `FTZ=0, DAZ=0, RNE` mode.
    #[inline]
    pub fn is_canonical_thread_state() -> bool {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
        {
            // SAFETY: Per-thread `MXCSR` read.
            let csr = unsafe { read_mxcsr() };
            (csr & MXCSR_DETERMINISTIC_CLEAR_MASK) == 0
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            // SAFETY: Per-thread `FPCR` read.
            let fpcr = unsafe { read_fpcr() };
            (fpcr & FPCR_DETERMINISTIC_CLEAR_MASK) == 0
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse", not(miri)),
            all(target_arch = "aarch64", target_feature = "neon", not(miri))
        )))]
        {
            true
        }
    }
}

impl Drop for DeterministicFpGuard {
    #[inline]
    fn drop(&mut self) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
        {
            // SAFETY: Only executes serializing `ldmxcsr` when deterministic control bits actually
            // differed on entry or exit, preserving sticky exception flags on canonical hosts.
            unsafe {
                let current = read_mxcsr();
                if (self.prev_mxcsr & MXCSR_DETERMINISTIC_CLEAR_MASK) != 0
                    || (current & MXCSR_DETERMINISTIC_CLEAR_MASK) != 0
                {
                    let restored = (current & !MXCSR_DETERMINISTIC_CLEAR_MASK)
                        | (self.prev_mxcsr & MXCSR_DETERMINISTIC_CLEAR_MASK);
                    write_mxcsr(restored);
                }
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
        {
            // SAFETY: Only executes `msr fpcr` when deterministic control bits differed.
            unsafe {
                let current = read_fpcr();
                if (self.prev_fpcr & FPCR_DETERMINISTIC_CLEAR_MASK) != 0
                    || (current & FPCR_DETERMINISTIC_CLEAR_MASK) != 0
                {
                    let restored = (current & !FPCR_DETERMINISTIC_CLEAR_MASK)
                        | (self.prev_fpcr & FPCR_DETERMINISTIC_CLEAR_MASK);
                    write_fpcr(restored);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_verifies_canonical_mode_subnormals_and_nesting() {
        assert!(DeterministicFpGuard::is_canonical_thread_state());
        let _outer = DeterministicFpGuard::enter();
        assert!(DeterministicFpGuard::is_canonical_thread_state());
        {
            let _inner = DeterministicFpGuard::enter();
            assert!(DeterministicFpGuard::is_canonical_thread_state());
            // Exercise inexact FP op (sets MXCSR.PE) and subnormal arithmetic safely inside guard.
            let inexact = core::hint::black_box(1.0_f32) / core::hint::black_box(3.0_f32);
            assert!(inexact > 0.333);
            let sub = core::hint::black_box(f32::MIN_POSITIVE) * core::hint::black_box(0.5_f32);
            assert_ne!(sub.to_bits(), 0);
        }
        assert!(DeterministicFpGuard::is_canonical_thread_state());
    }
}
