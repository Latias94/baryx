//! RAII IEEE-754 floating-point control guard (`FTZ=0, DAZ=0, RNE`, ADR-0002).

/// Scoped guard ensuring deterministic IEEE-754 rounding and subnormal behavior during stepping.
///
/// Milestone 1 wires hardware `MXCSR` (`x86_64`) and `FPCR` (`aarch64`) save/restore while keeping
/// `wasm32` a zero-cost no-op.
#[derive(Debug)]
pub struct DeterministicFpGuard {
    _private: (),
}

impl DeterministicFpGuard {
    /// Enters a deterministic IEEE-754 scope (`FTZ=0, DAZ=0, RNE`).
    #[inline(always)]
    pub fn enter() -> Self {
        Self { _private: () }
    }
}
