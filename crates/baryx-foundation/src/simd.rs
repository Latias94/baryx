//! Deterministic wide-SIMD backend selection and runtime provenance (ADR-0001).

/// Selectable SIMD execution backend for in-process cross-width differential testing.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SimdMode {
    /// Selects the fastest bit-exact backend available on the current CPU.
    Auto,
    /// Forces 4-wide native SIMD (`SSE2` / `NEON` / `Wasm128`) or `Scalar4`.
    Wide4,
    /// Forces portable 4-lane scalar execution (Miri and oracle baseline).
    Scalar4,
}

/// Build and runtime provenance for deterministic replay headers and host diagnostics.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Provenance {
    /// Engine semantic version string.
    pub version: &'static str,
    /// Active SIMD lane width (`4` or `8`).
    pub simd_lanes: u8,
    /// Whether bit-exact cross-platform determinism is active (always `true` by contract).
    pub deterministic: bool,
}

/// Returns the default compile-time provenance snapshot for the current target.
#[inline(always)]
pub const fn default_provenance() -> Provenance {
    Provenance {
        version: env!("CARGO_PKG_VERSION"),
        simd_lanes: 4,
        deterministic: true,
    }
}
