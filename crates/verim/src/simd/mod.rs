//! Zero-dependency deterministic 5-backend SIMD layer (`Scalar4`, `Sse2`, `Avx2`, `Neon`, `Wasm128`).
//!
//! Adopts `fearless_simd`'s capability-token and whole-stage `dispatch_simd` pattern while
//! guaranteeing bit-exact `Avx2 (W8) == Sse2 (W4) == Neon (W4) == Wasm128 (W4) == Scalar4`
//! semantics: zero FMA, exact IEEE `div`/`sqrt`, canonical `min`/`max`/`abs`/`neg`, software
//! subnormal flush at `1e-20`, 7-bit mantissa index embedding, and magic-constant RNE rounding.

mod double;
pub(crate) use double::{canonical_nan_f64, sqrt_f64_fast, sqrt_f64_nonneg};
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
mod scalar;
mod slice;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod x86;

#[cfg(test)]
mod tests;

pub use double::{MAX_SIMD64_LANES, Scalar2Token, Simd64, Simd64Kernel, dispatch_simd64, dot3_f64};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use neon::NeonToken;
pub use scalar::{F32x4Scalar, Mask4Scalar, Scalar4Token, U32x4Scalar};
pub use slice::{
    SimdBinaryOp, SimdUnaryOp, SliceLengthMismatch, atan2_slice, dot_f32, dot_f32_simd, exp_slice,
    ln_slice, map_f32_in_place, map_f32_in_place_simd, map_f32_slice, map_f32_slice_simd,
    powf_slice, sin_cos_slice, sqrt_slice, sum_f32, sum_f32_simd, sum_sq_f32, sum_sq_f32_simd,
    zip_map_f32_slice, zip_map_f32_slice_simd,
};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use wasm::Wasm128Token;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use x86::{Avx2Token, Sse2Token};

use core::fmt::{self, Debug};

/// A slice has fewer elements than the selected SIMD backend has lanes.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SliceTooShort;

impl fmt::Display for SliceTooShort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("slice is shorter than the SIMD lane count")
    }
}

impl core::error::Error for SliceTooShort {}

/// Maximum SIMD lane width supported across all targets (`Avx2` = 8 lanes).
pub const MAX_SIMD_LANES: usize = 8;

/// IEEE-754 magic constant (`1.5 * 2^23 = 12582912.0`) for branchless RNE rounding on `[-2^22+1, 2^22-1]`.
pub(crate) const RNE_MAGIC_F32: f32 = 12_582_912.0;
/// Bit representation of [`RNE_MAGIC_F32`] (`0x4B40_0000`).
pub(crate) const RNE_MAGIC_BITS: u32 = 0x4B40_0000;

/// Selectable SIMD execution mode for callers and in-process differential verification.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SimdMode {
    /// Selects the fastest bit-exact backend available on the current CPU.
    Auto,
    /// Forces 4-wide native SIMD (`Sse2` / `Neon` / `Wasm128`) or `Scalar4`.
    Wide4,
    /// Forces portable 4-lane scalar execution (Miri and oracle baseline).
    Scalar4,
    /// Request the 8-lane backend, falling back to the detected level on unsupported CPUs.
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

/// Concrete hardware SIMD backend tier.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SimdLevel {
    /// Portable 4-lane scalar backend (all targets, Miri-clean).
    Scalar4,
    /// 4-lane `x86_64` SSE2 backend.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Sse2,
    /// 8-lane `x86_64` AVX2 backend (strictly no `+fma`).
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Avx2,
    /// 4-lane `aarch64` NEON backend.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon,
    /// 4-lane `wasm32` SIMD128 backend.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Wasm128,
}

impl SimdLevel {
    /// Detects the fastest available bit-exact backend for the current CPU and target.
    #[inline]
    pub fn detect() -> Self {
        Self::resolve(SimdMode::Auto)
    }

    /// Resolves a requested [`SimdMode`] onto an available backend for this machine.
    #[inline]
    pub fn resolve(mode: SimdMode) -> Self {
        match mode {
            SimdMode::Scalar4 => Self::Scalar4,
            SimdMode::Wide4 => {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
                {
                    Self::Sse2
                }
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
                {
                    Self::Neon
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
                {
                    Self::Wasm128
                }
                #[cfg(not(any(
                    all(target_arch = "x86_64", target_feature = "sse2", not(miri)),
                    all(target_arch = "aarch64", target_feature = "neon", not(miri)),
                    all(target_arch = "wasm32", target_feature = "simd128", not(miri))
                )))]
                {
                    Self::Scalar4
                }
            }
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2 => Self::resolve(SimdMode::Auto),
            SimdMode::Auto => {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
                if Avx2Token::try_new().is_some() {
                    return Self::Avx2;
                }
                Self::resolve(SimdMode::Wide4)
            }
        }
    }

    /// Number of `f32` lanes processed per vector in this backend (`4` or `8`).
    #[inline(always)]
    pub const fn lanes(self) -> usize {
        match self {
            Self::Scalar4 => 4,
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Self::Sse2 => 4,
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Self::Avx2 => 8,
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Self::Neon => 4,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::Wasm128 => 4,
        }
    }
}

/// Build and runtime provenance for deterministic replay headers and host diagnostics.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Provenance {
    /// Crate semantic version string.
    pub version: &'static str,
    /// Active SIMD lane width (`4` or `8`).
    pub simd_lanes: u8,
    /// Active SIMD backend level.
    pub simd_level: SimdLevel,
    /// Whether bit-exact cross-platform determinism is active (always `true` by contract).
    pub deterministic: bool,
}

/// Returns the default compile-time provenance snapshot (`Scalar4` const baseline).
#[inline(always)]
pub const fn default_provenance() -> Provenance {
    Provenance {
        version: env!("CARGO_PKG_VERSION"),
        simd_lanes: 4,
        simd_level: SimdLevel::Scalar4,
        deterministic: true,
    }
}

/// Returns the runtime-detected provenance snapshot for the current host.
#[inline]
pub fn runtime_provenance(mode: SimdMode) -> Provenance {
    let simd_level = SimdLevel::resolve(mode);
    Provenance {
        version: env!("CARGO_PKG_VERSION"),
        simd_lanes: simd_level.lanes() as u8,
        simd_level,
        deterministic: true,
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Sealed deterministic wide-SIMD capability token trait (ADR-0001, ADR-0002).
///
/// On each operation's valid finite domain (including non-negative inputs for
/// [Self::sqrt]), lanes are bit-identical across Scalar4, Sse2, Avx2, Neon and Wasm128.
/// Arithmetic never fuses multiply and add. NaN payloads outside the valid domain
/// are unspecified unless an operation explicitly canonicalizes them.
///
/// Pass a token to a generic kernel once per batch. [Self::LANES] values occupy
/// one register. The same kernel runs on the portable [Scalar4Token] and the
/// native token selected by [dispatch_simd], without allocating a buffer.
///
/// ```rust
/// use verim::simd::{Scalar4Token, Simd, SliceTooShort};
///
/// fn square<S: Simd>(s: S, values: &mut [f32]) -> Result<(), SliceTooShort> {
///     let x = s.try_load_f32s(values)?;
///     s.try_store_f32s(s.mul(x, x), values)
/// }
///
/// let mut values = [1.0, 2.0, 3.0, 4.0];
/// square(Scalar4Token, &mut values).unwrap();
/// assert_eq!(values, [1.0, 4.0, 9.0, 16.0]);
/// assert_eq!(square(Scalar4Token, &mut values[..3]), Err(SliceTooShort));
/// ```
///
/// # Errors
///
/// [Self::try_load_f32s] and [Self::try_store_f32s] return [SliceTooShort] if
/// fewer than [Self::LANES] elements remain. [Self::load_f32s] and
/// [Self::store_f32s] panic on a short slice.
pub trait Simd: sealed::Sealed + Copy + Clone + Send + Sync + Debug + 'static {
    /// Lane count (`4` or `8`).
    const LANES: usize;
    /// Runtime backend level represented by this token.
    const LEVEL: SimdLevel;

    /// Wide `f32` vector register (`4` or `8` lanes).
    type F32s: Copy + Clone + Debug;
    /// Wide `u32` vector register (`4` or `8` lanes).
    type U32s: Copy + Clone + Debug;
    /// Canonical per-lane mask (`0x0000_0000` or `0xFFFF_FFFF` per lane).
    type Mask: Copy + Clone + Debug;

    /// Broadcasts a single `f32` across all lanes.
    fn splat_f32(self, value: f32) -> Self::F32s;
    /// Loads `Self::LANES` `f32` values from `slice[..Self::LANES]`.
    /// Panics on short slices. See [Self::try_load_f32s] for checked access.
    fn load_f32s(self, slice: &[f32]) -> Self::F32s;
    /// Stores `Self::LANES` `f32` values into `slice[..Self::LANES]`.
    /// Panics on short slices. See [Self::try_store_f32s] for checked access.
    fn store_f32s(self, v: Self::F32s, slice: &mut [f32]);

    /// Loads the first vector or returns [SliceTooShort] for a short slice.
    #[inline(always)]
    fn try_load_f32s(&self, src: &[f32]) -> Result<Self::F32s, SliceTooShort> {
        if src.len() < Self::LANES {
            return Err(SliceTooShort);
        }
        Ok(self.load_f32s(src))
    }

    /// Stores the first vector, leaving a short slice untouched on [SliceTooShort].
    #[inline(always)]
    fn try_store_f32s(&self, v: Self::F32s, dst: &mut [f32]) -> Result<(), SliceTooShort> {
        if dst.len() < Self::LANES {
            return Err(SliceTooShort);
        }
        self.store_f32s(v, dst);
        Ok(())
    }

    /// Broadcasts a single `u32` across all lanes.
    fn splat_u32(self, value: u32) -> Self::U32s;
    /// Loads `Self::LANES` `u32` values from `slice[..Self::LANES]`.
    fn load_u32s(self, slice: &[u32]) -> Self::U32s;
    /// Stores `Self::LANES` `u32` values into `slice[..Self::LANES]`.
    fn store_u32s(self, v: Self::U32s, slice: &mut [u32]);

    /// Loads the first vector or returns [SliceTooShort] for a short slice.
    #[inline(always)]
    fn try_load_u32s(&self, src: &[u32]) -> Result<Self::U32s, SliceTooShort> {
        if src.len() < Self::LANES {
            return Err(SliceTooShort);
        }
        Ok(self.load_u32s(src))
    }

    /// Stores the first vector, leaving a short slice untouched on [SliceTooShort].
    #[inline(always)]
    fn try_store_u32s(&self, v: Self::U32s, dst: &mut [u32]) -> Result<(), SliceTooShort> {
        if dst.len() < Self::LANES {
            return Err(SliceTooShort);
        }
        self.store_u32s(v, dst);
        Ok(())
    }

    /// Bitwise reinterprets `F32s` as `U32s`.
    fn f32_to_bits(self, v: Self::F32s) -> Self::U32s;
    /// Bitwise reinterprets `U32s` as `F32s`.
    fn bits_to_f32(self, v: Self::U32s) -> Self::F32s;

    /// IEEE-754 exact lane-wise `a + b`.
    fn add(self, a: Self::F32s, b: Self::F32s) -> Self::F32s;
    /// IEEE-754 exact lane-wise `a - b`.
    fn sub(self, a: Self::F32s, b: Self::F32s) -> Self::F32s;
    /// IEEE-754 exact lane-wise `a * b`.
    fn mul(self, a: Self::F32s, b: Self::F32s) -> Self::F32s;
    /// IEEE-754 exact lane-wise `a / b` (never approximate `rcp`).
    fn div(self, a: Self::F32s, b: Self::F32s) -> Self::F32s;
    /// Bit-exact IEEE square root for finite a >= 0, preserving both signed zeros.
    /// Positive infinity is unchanged. Negative values and NaNs yield canonical [f32::NAN].
    fn sqrt(self, a: Self::F32s) -> Self::F32s;

    /// Strictly non-fused `(a * b) + c` (two IEEE roundings; hardware FMA is forbidden).
    #[inline(always)]
    fn mul_add(self, a: Self::F32s, b: Self::F32s, c: Self::F32s) -> Self::F32s {
        self.add(self.mul(a, b), c)
    }

    /// Sign-bit flip (`neg(+0.0) == -0.0`, `neg(-0.0) == +0.0`).
    fn neg(self, a: Self::F32s) -> Self::F32s;
    /// Branchless sign-bit flip where `m` is set, preserving `a` elsewhere.
    fn neg_if(self, m: Self::Mask, a: Self::F32s) -> Self::F32s;
    /// Sign-bit clear (`abs(-0.0) == +0.0`).
    fn abs(self, a: Self::F32s) -> Self::F32s;

    /// Canonicalizes `-0.0 -> +0.0` (`a + 0.0`).
    #[inline(always)]
    fn canonicalize_zero(self, a: Self::F32s) -> Self::F32s {
        self.add(a, self.splat_f32(0.0))
    }

    /// Branchless deterministic software subnormal flush (`|a| < 1e-20 -> +0.0`).
    ///
    /// Uses the MKS physics threshold [`crate::math::SUBNORMAL_FLUSH_THRESHOLD`]. For micro-scale
    /// geometry, normalized RL observations, or astronomical scales, use
    /// [`Self::flush_subnormal_eps`].
    #[inline(always)]
    fn flush_subnormal(self, a: Self::F32s) -> Self::F32s {
        self.flush_subnormal_eps(a, self.splat_f32(crate::math::SUBNORMAL_FLUSH_THRESHOLD))
    }

    /// Branchless deterministic subnormal flush with an explicit per-lane `threshold`
    /// (`|a| < threshold -> +0.0`).
    ///
    /// Serves micro-scale geometry, normalized RL observation spaces, and astronomical coordinate
    /// domains without assuming the MKS `1e-20` threshold. Lanes where `a` or `threshold` is
    /// `NaN`, or where `threshold <= 0.0`, preserve `a`.
    #[inline(always)]
    fn flush_subnormal_eps(self, a: Self::F32s, threshold: Self::F32s) -> Self::F32s {
        let tiny = self.cmp_lt(self.abs(a), threshold);
        self.select(tiny, self.splat_f32(0.0), a)
    }

    /// Canonical minimum matching `(a < b) ? a : b` bit-for-bit across all 5 backends.
    fn min(self, a: Self::F32s, b: Self::F32s) -> Self::F32s;
    /// Canonical maximum matching `(a > b) ? a : b` bit-for-bit across all 5 backends.
    fn max(self, a: Self::F32s, b: Self::F32s) -> Self::F32s;
    /// Single-instruction `(a > +0.0) ? a : +0.0` returning `+0.0` on both `+0.0` and `-0.0`.
    fn max_zero(self, a: Self::F32s) -> Self::F32s;
    /// Single-instruction minimum for strictly distinct finite non-negative SAT inputs.
    fn min_distinct(self, a: Self::F32s, b: Self::F32s) -> Self::F32s;

    /// Lane-wise `a < b`.
    fn cmp_lt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask;
    /// Lane-wise `a <= b`.
    fn cmp_le(self, a: Self::F32s, b: Self::F32s) -> Self::Mask;
    /// Lane-wise `a > b`.
    fn cmp_gt(self, a: Self::F32s, b: Self::F32s) -> Self::Mask;
    /// Lane-wise `a >= b`.
    fn cmp_ge(self, a: Self::F32s, b: Self::F32s) -> Self::Mask;
    /// Lane-wise `a == b`.
    fn cmp_eq(self, a: Self::F32s, b: Self::F32s) -> Self::Mask;

    /// Returns a per-lane mask that is set iff the lane is finite (not NaN or ±infinity).
    #[inline(always)]
    fn is_finite(self, a: Self::F32s) -> Self::Mask {
        let exp_mask = self.splat_u32(0x7F80_0000);
        let exp_bits = self.bit_and_u32(self.f32_to_bits(a), exp_mask);
        self.mask_not(self.cmp_eq_u32(exp_bits, exp_mask))
    }

    /// Returns a mask with lanes `0..count.min(Self::LANES)` set and trailing padding lanes clear.
    #[inline(always)]
    fn active_lanes_mask(self, count: usize) -> Self::Mask {
        const LANE_INDICES: [f32; MAX_SIMD_LANES] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let clamped = count.min(Self::LANES) as f32;
        self.cmp_lt(self.load_f32s(&LANE_INDICES), self.splat_f32(clamped))
    }

    /// Mask bitwise AND.
    fn mask_and(self, a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// Mask bitwise OR.
    fn mask_or(self, a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// Mask bitwise `(!a) & b`.
    fn mask_andnot(self, a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// Mask bitwise NOT.
    fn mask_not(self, a: Self::Mask) -> Self::Mask;
    /// Returns a bitmask with bit `i` set iff lane `i` of `m` is true.
    fn bitmask(self, m: Self::Mask) -> u32;
    /// Returns `true` if any lane in `m` is true.
    #[inline(always)]
    fn any_true(self, m: Self::Mask) -> bool {
        self.bitmask(m) != 0
    }
    /// Selects `if_true` where `m` is set and `if_false` elsewhere.
    fn select(self, m: Self::Mask, if_true: Self::F32s, if_false: Self::F32s) -> Self::F32s;
    /// Selects `if_true` where `m` is set and `if_false` elsewhere for `U32s`.
    fn select_u32(self, m: Self::Mask, if_true: Self::U32s, if_false: Self::U32s) -> Self::U32s;

    /// Lane-wise `U32s` bitwise AND.
    fn bit_and_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s;
    /// Lane-wise `U32s` bitwise OR.
    fn bit_or_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s;
    /// Lane-wise `U32s` bitwise XOR.
    fn bit_xor_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s;
    /// Lane-wise wrapping `u32` addition.
    fn add_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s;
    /// Lane-wise wrapping `u32` subtraction.
    fn sub_u32(self, a: Self::U32s, b: Self::U32s) -> Self::U32s;
    /// Lane-wise logical left shift by compile-time constant `N` (`0..32`).
    fn shl_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s;
    /// Lane-wise logical right shift by compile-time constant `N` (`0..32`).
    fn shr_u32<const N: i32>(self, a: Self::U32s) -> Self::U32s;
    /// Lane-wise signed two's-complement arithmetic right shift by constant `N` (`0..32`).
    fn sar_i32<const N: i32>(self, a: Self::U32s) -> Self::U32s;
    /// Lane-wise IEEE-754 RNE conversion of signed two's-complement `i32` lanes to `f32`.
    ///
    /// Exact for every signed integer in `[-2^24, 2^24]` (including all unsigned `1..=24`-bit
    /// quantization codes) and bit-identical across all 5 SIMD backends on the full `i32` range.
    fn i32_to_f32(self, a: Self::U32s) -> Self::F32s;
    /// Lane-wise `U32s` equality comparison producing a [`Self::Mask`].
    fn cmp_eq_u32(self, a: Self::U32s, b: Self::U32s) -> Self::Mask;

    /// Embeds `(base_index + lane) & 0x7F` into the low 7 mantissa bits of a non-negative `F32s`.
    ///
    /// Precondition: every lane of `positive_val` is finite and `>= +0.0` (ensuring float ordering
    /// matches unsigned bit ordering without sign inversion, ADR-0006).
    fn embed_index(self, positive_val: Self::F32s, base_index: u32) -> Self::F32s;

    /// Horizontally extracts the winning 7-bit embedded index from the minimum lane of `embedded`.
    fn min_index(self, embedded: Self::F32s) -> u32;

    /// Horizontally reduces all lanes in register using canonical [`Self::max`] (`(a > b) ? a : b`)
    /// in `(lo, hi)` then `(0, 2) / (1, 3)` fold order and canonicalizes `-0.0` to `+0.0`.
    ///
    /// Guarantees bit-exact `Avx2 (W8) == Sse2 (W4) == Neon (W4) == Wasm128 (W4) == Scalar4`
    /// when reducing an 8-element (or multiple-of-8) array via `best = s.max(best, chunk)`.
    fn horizontal_max_f32(self, v: Self::F32s) -> f32;

    /// Rounds each finite lane in `[-4_194_303.0, +4_194_303.0]` to nearest integer (RNE) via the
    /// 2-instruction IEEE-754 magic-constant trick, returning `(rounded_f32, rounded_i32_as_u32)`.
    #[inline(always)]
    fn round_rne_magic(self, clamped_x: Self::F32s) -> (Self::F32s, Self::U32s) {
        let magic = self.splat_f32(RNE_MAGIC_F32);
        let shifted = self.add(clamped_x, magic);
        let rounded_f32 = self.sub(shifted, magic);
        let rounded_i32_bits =
            self.sub_u32(self.f32_to_bits(shifted), self.splat_u32(RNE_MAGIC_BITS));
        (rounded_f32, rounded_i32_bits)
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
// Hardware sqrt instructions disagree on the sign and payload of invalid results.
// Keep the fallback NaN opaque so LLVM cannot fold `select(a >= 0, sqrt(a), NAN)`
// back into a bare hardware `sqrt` instruction on x86_64/AArch64/Wasm128 in release builds.
#[inline(always)]
fn canonical_sqrt<S: Simd>(s: S, a: S::F32s, result: S::F32s) -> S::F32s {
    s.select(
        s.cmp_ge(a, s.splat_f32(0.0)),
        result,
        s.splat_f32(core::hint::black_box(f32::from_bits(0x7FC0_0000))),
    )
}

/// Fixed 4-wide SIMD operations (`Bvh4` ray/AABB traversal and 4×4 AoS↔SoA transposes).
pub trait Simd4: Simd {
    /// Transposes four 4-lane rows `(r0, r1, r2, r3)` in place.
    fn transpose_4x4(
        self,
        r0: Self::F32s,
        r1: Self::F32s,
        r2: Self::F32s,
        r3: Self::F32s,
    ) -> (Self::F32s, Self::F32s, Self::F32s, Self::F32s);

    /// Tests four 3D `u16`-quantized AABBs (`lo[axis][lane]..=hi[axis][lane]`) against
    /// `[min, max]`, returning a 4-bit mask where bit `l` is set iff for every `k in 0..3`,
    /// `lo[k][l] <= max[k] && hi[k][l] >= min[k]`.
    fn aabb_overlap_u16x4(
        &self,
        lo: &[[u16; 4]; 3],
        hi: &[[u16; 4]; 3],
        min: [u16; 3],
        max: [u16; 3],
    ) -> u32;

    /// Zero-extends four `u16` values (`0..=65535`) and converts them exactly to `F32s`.
    fn load_u16x4_f32(&self, v: &[u16; 4]) -> Self::F32s;
}

/// Internal in-register 4-lane shuffle helpers backing `Mat4` arithmetic without stack spills.
pub(crate) trait Simd4Ext: Simd4 {
    /// Broadcasts lane `LANE` (`0..4`) across all four lanes in register.
    fn splat_lane<const LANE: usize>(self, a: Self::F32s) -> Self::F32s;
    /// Permutes `[x, y, z, w]` to `[z, z, x, x]`.
    fn swizzle_zzxx(self, a: Self::F32s) -> Self::F32s;
    /// Permutes `[x, y, z, w]` to `[w, w, y, y]`.
    fn swizzle_wwyy(self, a: Self::F32s) -> Self::F32s;
    /// Permutes `[x, y, z, w]` to `[y, x, w, z]`.
    fn swizzle_yxwz(self, a: Self::F32s) -> Self::F32s;
    /// Permutes `[x, y, z, w]` to `[z, w, x, y]`.
    fn swizzle_zwxy(self, a: Self::F32s) -> Self::F32s;
    /// Extracts lane 0 as a scalar `f32`.
    fn lane0(self, a: Self::F32s) -> f32;
}

/// Whole-stage generic dispatch functor invoked inside a single target-feature boundary.
///
/// Implementations **must** annotate [`SimdDispatch::call`] (and inner SIMD helpers) with
/// `#[inline(always)]` so LLVM inlines the entire stage into `#[target_feature(enable = "avx2")]`
/// without emitting out-of-line intrinsic shims.
pub trait SimdDispatch {
    /// Return value of the dispatched kernel.
    type Output;

    /// Runs the kernel with capability token `simd`.
    fn call<S: Simd>(self, simd: S) -> Self::Output;
}

/// Dispatches `f` once at the stage boundary onto `level`'s concrete hardware token.
#[inline]
pub fn dispatch_simd<F: SimdDispatch>(level: SimdLevel, f: F) -> F::Output {
    match level {
        SimdLevel::Scalar4 => f.call(Scalar4Token),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        SimdLevel::Sse2 => f.call(Sse2Token),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        SimdLevel::Avx2 => {
            if let Some(token) = Avx2Token::try_new() {
                x86::dispatch_avx2(token, f)
            } else {
                f.call(Sse2Token)
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        SimdLevel::Neon => f.call(NeonToken),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdLevel::Wasm128 => f.call(Wasm128Token),
    }
}

/// Dispatches a kernel exclusively to 4-lane backends (`Scalar4`, `Sse2`, `Neon`, `Wasm128`),
/// degrading [`SimdLevel::Avx2`] to `Sse2` without instantiating 8-lane AVX2 codegen.
#[inline]
pub fn dispatch_simd_w4<F: SimdDispatch>(level: SimdLevel, f: F) -> F::Output {
    match level {
        SimdLevel::Scalar4 => f.call(Scalar4Token),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        SimdLevel::Sse2 | SimdLevel::Avx2 => f.call(Sse2Token),
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        SimdLevel::Neon => f.call(NeonToken),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdLevel::Wasm128 => f.call(Wasm128Token),
    }
}

/// Dispatches an 8-lane kernel exclusively to `Avx2` on `x86_64` without instantiating
/// 4-lane backends. Returns `None` when AVX2 is unavailable or on non-`x86_64` targets.
#[inline]
pub fn dispatch_simd_w8<F: SimdDispatch>(f: F) -> Option<F::Output> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        Avx2Token::try_new().map(|token| x86::dispatch_avx2(token, f))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        let _ = f;
        None
    }
}

/// Whole-stage dispatch functor restricted to fixed 4-wide backends (`Bvh4` traversal).
pub trait Simd4Dispatch {
    /// Return value of the dispatched 4-wide kernel.
    type Output;

    /// Runs the 4-wide kernel with capability token `simd`.
    fn call<S: Simd4>(self, simd: S) -> Self::Output;
}

/// Single-lane IEEE-754 exact `f32` square root for callers that have already proved `x >= 0.0`
/// (including `±0.0` and `+inf`, never negative non-zero or `NaN`).
///
/// Avoids the redundant sign check and XMM↔GPR NaN-masking round-trip on hot paths such as
/// vector normalization and quaternion interpolation while returning bit-identical IEEE-754 bits.
#[inline(always)]
pub(crate) fn sqrt_f32_nonneg(x: f32) -> f32 {
    debug_assert!(x >= 0.0, "sqrt_f32_nonneg requires non-negative input");
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(all(
        not(feature = "std"),
        target_arch = "wasm32",
        target_feature = "simd128",
        not(miri)
    ))]
    {
        use core::arch::wasm32::{f32x4_extract_lane, f32x4_splat, f32x4_sqrt};
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(all(
        not(feature = "std"),
        target_arch = "x86_64",
        target_feature = "sse",
        not(miri)
    ))]
    {
        // SAFETY: `target_feature = "sse"` is guaranteed by the cfg predicate on `x86_64`.
        unsafe {
            use core::arch::x86_64::{_mm_cvtss_f32, _mm_set_ss, _mm_sqrt_ss};
            _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
        }
    }
    #[cfg(all(
        not(feature = "std"),
        target_arch = "aarch64",
        target_feature = "neon",
        not(miri)
    ))]
    {
        // SAFETY: `target_feature = "neon"` is guaranteed by the cfg predicate on `aarch64`.
        unsafe {
            use core::arch::aarch64::{vdupq_n_f32, vgetq_lane_f32, vsqrtq_f32};
            vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)))
        }
    }
    #[cfg(all(
        not(feature = "std"),
        not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))),
        not(all(target_arch = "x86_64", target_feature = "sse", not(miri))),
        not(all(target_arch = "aarch64", target_feature = "neon", not(miri)))
    ))]
    {
        scalar::sqrt_f32_portable(x)
    }
}

/// Returns the canonical quiet binary32 NaN (`0x7FC0_0000`) through an opaque cold boundary so
/// LLVM cannot fold `if x >= 0.0 { sqrt(x) } else { canonical_nan_f32() }` back into a bare
/// hardware `sqrtss`/`sqrtps` instruction (which emits target-specific `-qNaN` `0xFFC0_0000` or
/// propagates input NaN payloads on x86_64).
#[cold]
#[inline(never)]
pub(crate) fn canonical_nan_f32() -> f32 {
    core::hint::black_box(f32::from_bits(0x7FC0_0000))
}

/// Single-lane IEEE-754 exact `f32` square root using a single hardware instruction when
/// available in `#![no_std]` and falling back to a single-lane portable loop otherwise (ADR-0014).
#[inline(always)]
pub(crate) fn sqrt_f32_fast(x: f32) -> f32 {
    if x >= 0.0 {
        sqrt_f32_nonneg(x)
    } else {
        canonical_nan_f32()
    }
}

/// Dispatches a fixed 4-wide kernel onto the best 4-wide backend (`Sse2`/`Neon`/`Wasm128`/`Scalar4`).
#[inline]
pub fn dispatch_simd4<F: Simd4Dispatch>(mode: SimdMode, f: F) -> F::Output {
    let level = match mode {
        SimdMode::Scalar4 => SimdLevel::Scalar4,
        _ => SimdLevel::resolve(SimdMode::Wide4),
    };
    match level {
        SimdLevel::Scalar4 => f.call(Scalar4Token),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        SimdLevel::Sse2 | SimdLevel::Avx2 => f.call(Sse2Token),
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        SimdLevel::Neon => f.call(NeonToken),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdLevel::Wasm128 => f.call(Wasm128Token),
    }
}

#[cfg(test)]
pub(crate) fn native_test_levels() -> impl Iterator<Item = SimdLevel> {
    let wide4 = SimdLevel::resolve(SimdMode::Wide4);
    let fastest = SimdLevel::detect();
    [
        (wide4 != SimdLevel::Scalar4).then_some(wide4),
        (fastest != wide4 && fastest != SimdLevel::Scalar4).then_some(fastest),
    ]
    .into_iter()
    .flatten()
}

#[cfg(test)]
mod u16x4_tests {
    use super::*;

    struct OverlapKernel<'a> {
        lo: &'a [[u16; 4]; 3],
        hi: &'a [[u16; 4]; 3],
        min: [u16; 3],
        max: [u16; 3],
    }

    impl Simd4Dispatch for OverlapKernel<'_> {
        type Output = u32;

        #[inline(always)]
        fn call<S: Simd4>(self, simd: S) -> Self::Output {
            simd.aabb_overlap_u16x4(self.lo, self.hi, self.min, self.max)
        }
    }

    struct LoadU16Kernel<'a> {
        v: &'a [u16; 4],
    }

    impl Simd4Dispatch for LoadU16Kernel<'_> {
        type Output = [u32; 4];

        #[inline(always)]
        fn call<S: Simd4>(self, simd: S) -> Self::Output {
            let mut out = [0u32; 4];
            let f = simd.load_u16x4_f32(self.v);
            simd.store_u32s(simd.f32_to_bits(f), &mut out);
            out
        }
    }

    fn oracle_overlap(lo: &[[u16; 4]; 3], hi: &[[u16; 4]; 3], min: [u16; 3], max: [u16; 3]) -> u32 {
        let mut mask = 0u32;
        for l in 0..4 {
            if lo[0][l] <= max[0]
                && hi[0][l] >= min[0]
                && lo[1][l] <= max[1]
                && hi[1][l] >= min[1]
                && lo[2][l] <= max[2]
                && hi[2][l] >= min[2]
            {
                mask |= 1 << l;
            }
        }
        mask
    }

    #[test]
    fn aabb_overlap_u16x4_edges_and_backend_parity() {
        const EDGES: [u16; 6] = [0, 1, 32_767, 32_768, 65_534, 65_535];
        let boxes_lo = [
            [0, 32_767, 32_768, 65_534],
            [1, 0, 32_768, 65_535],
            [0, 1, 32_767, 65_535],
        ];
        let boxes_hi = [
            [1, 32_768, 65_534, 65_535],
            [32_767, 65_535, 32_768, 65_535],
            [0, 32_767, 65_534, 65_535],
        ];
        // Include inverted min > max (used by strict point-between-quantized-ticks tests).
        for &min0 in &EDGES {
            for &max0 in &EDGES {
                for &min1 in &[0u16, 32_767, 32_768, 65_535] {
                    for &max1 in &[0u16, 32_767, 32_768, 65_535] {
                        for &min2 in &[0u16, 1, 32_767, 65_535] {
                            let max2 = min2.saturating_add(1);
                            let min = [min0, min1, min2];
                            let max = [max0, max1, max2];
                            let expected = oracle_overlap(&boxes_lo, &boxes_hi, min, max);
                            let scalar = dispatch_simd4(
                                SimdMode::Scalar4,
                                OverlapKernel {
                                    lo: &boxes_lo,
                                    hi: &boxes_hi,
                                    min,
                                    max,
                                },
                            );
                            let wide = dispatch_simd4(
                                SimdMode::Wide4,
                                OverlapKernel {
                                    lo: &boxes_lo,
                                    hi: &boxes_hi,
                                    min,
                                    max,
                                },
                            );
                            assert_eq!(scalar, expected);
                            assert_eq!(wide, expected);
                        }
                    }
                }
            }
        }
        // Single-axis separation in each of the 3 axes and each of the 4 lanes.
        for axis in 0..3 {
            for lane in 0..4 {
                for &(lo_v, hi_v, q_min, q_max) in &[
                    (0u16, 0u16, 1u16, 65_535u16),
                    (65_535, 65_535, 0, 65_534),
                    (32_768, 65_535, 0, 32_767),
                    (0, 32_767, 32_768, 65_535),
                    (10, 20, 20, 20),
                    (10, 20, 10, 10),
                    (10, 20, 15, 14),
                    (10, 10, 11, 10),
                ] {
                    let mut lo = [[0u16; 4]; 3];
                    let mut hi = [[u16::MAX; 4]; 3];
                    lo[axis][lane] = lo_v;
                    hi[axis][lane] = hi_v;
                    let mut min = [0u16; 3];
                    let mut max = [u16::MAX; 3];
                    min[axis] = q_min;
                    max[axis] = q_max;
                    let expected = oracle_overlap(&lo, &hi, min, max);
                    let scalar = dispatch_simd4(
                        SimdMode::Scalar4,
                        OverlapKernel {
                            lo: &lo,
                            hi: &hi,
                            min,
                            max,
                        },
                    );
                    let wide = dispatch_simd4(
                        SimdMode::Wide4,
                        OverlapKernel {
                            lo: &lo,
                            hi: &hi,
                            min,
                            max,
                        },
                    );
                    assert_eq!(scalar, expected);
                    assert_eq!(wide, expected);
                }
            }
        }
    }

    #[test]
    fn load_u16x4_f32_edges_and_backend_parity() {
        const CASES: [[u16; 4]; 5] = [
            [0, 1, 32_767, 32_768],
            [32_768, 65_534, 65_535, 0],
            [65_535, 65_535, 65_535, 65_535],
            [0, 0, 0, 0],
            [17, 1_024, 49_152, 65_534],
        ];
        for v in CASES {
            let expected = v.map(|x| f32::from(x).to_bits());
            let scalar = dispatch_simd4(SimdMode::Scalar4, LoadU16Kernel { v: &v });
            let wide = dispatch_simd4(SimdMode::Wide4, LoadU16Kernel { v: &v });
            assert_eq!(scalar, expected);
            assert_eq!(wide, expected);
        }
    }

    /// Directly exercise native SSE2 unaligned 16B/8B `u16` loads (including under Miri,
    /// where `SimdLevel::resolve(Wide4)` falls back to `Scalar4`).
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[test]
    fn sse2_u16x4_unaligned_loads_are_sound_and_match_scalar() {
        let sse = super::x86::Sse2Token;
        let sc = super::scalar::Scalar4Token;

        // Place arrays at odd `u16` offsets (2-byte alignment only, NOT 8/16-byte aligned).
        #[repr(C)]
        struct UnalignedPair {
            _pad: u16,
            lo: [[u16; 4]; 3],
            _pad2: u16,
            hi: [[u16; 4]; 3],
            _pad3: u16,
            vals: [u16; 4],
        }
        let pair = UnalignedPair {
            _pad: 0xDEAD,
            lo: [
                [0, 100, 32_768, 65_535],
                [10, 20, 30, 40],
                [0, 32_767, 32_768, 65_534],
            ],
            _pad2: 0xBEEF,
            hi: [
                [50, 200, 40_000, 65_535],
                [15, 25, 35, 45],
                [1, 32_768, 65_535, 65_535],
            ],
            _pad3: 0xCAFE,
            vals: [0, 1, 32_768, 65_535],
        };
        for (min, max) in [
            ([0, 0, 0], [u16::MAX, u16::MAX, u16::MAX]),
            ([50, 15, 1], [100, 20, 32_767]),
            ([32_768, 30, 32_768], [65_535, 45, 65_535]),
            ([51, 0, 0], [99, u16::MAX, u16::MAX]),
        ] {
            let expected = sc.aabb_overlap_u16x4(&pair.lo, &pair.hi, min, max);
            let got = sse.aabb_overlap_u16x4(&pair.lo, &pair.hi, min, max);
            assert_eq!(got, expected);
        }
        let mut out_sc = [0.0f32; 4];
        let mut out_sse = [0.0f32; 4];
        sc.store_f32s(sc.load_u16x4_f32(&pair.vals), &mut out_sc);
        sse.store_f32s(sse.load_u16x4_f32(&pair.vals), &mut out_sse);
        assert_eq!(out_sse.map(f32::to_bits), out_sc.map(f32::to_bits));
    }
}
