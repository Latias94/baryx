//! Binary64 kernels share hardware witnesses with binary32.
use super::{SimdLevel, SliceTooShort, sealed};
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
mod scalar;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod x86;
pub use scalar::Scalar2Token;

/// Largest binary64 vector width (AVX2).
pub const MAX_SIMD64_LANES: usize = 4;

/// Sealed binary64 operations on independent lanes. Use masks produced by comparisons.
/// The shared [SimdLevel::Scalar4] denotes [Scalar2Token] for binary64.
pub trait Simd64: sealed::Sealed + Copy + Send + Sync + core::fmt::Debug + 'static {
    /// Number of binary64 lanes.
    const LANES: usize;
    /// Backend tier shared with binary32.
    const LEVEL: SimdLevel;
    /// Packed binary64 values.
    type F64s: Copy;
    /// Packed predicates, one per lane.
    type Mask64: Copy;
    /// Reads one vector from the start of a slice.
    #[inline(always)]
    fn load(self, src: &[f64]) -> Result<Self::F64s, SliceTooShort> {
        let mut values = [0.0; MAX_SIMD64_LANES];
        values[..Self::LANES].copy_from_slice(src.get(..Self::LANES).ok_or(SliceTooShort)?);
        Ok(self.from_array(values))
    }

    /// Writes one vector, leaving a short slice untouched.
    #[inline(always)]
    fn store(self, a: Self::F64s, dst: &mut [f64]) -> Result<(), SliceTooShort> {
        dst.get_mut(..Self::LANES)
            .ok_or(SliceTooShort)?
            .copy_from_slice(&self.to_array(a)[..Self::LANES]);
        Ok(())
    }

    /// Broadcasts a scalar.
    fn splat(self, value: f64) -> Self::F64s;
    /// Reads the low lanes of a maximum-width array.
    #[allow(clippy::wrong_self_convention)]
    fn from_array(self, values: [f64; MAX_SIMD64_LANES]) -> Self::F64s;
    /// Returns lanes in order padded with positive zeros.
    fn to_array(self, a: Self::F64s) -> [f64; MAX_SIMD64_LANES];
    /// Lane-wise addition.
    fn add(self, a: Self::F64s, b: Self::F64s) -> Self::F64s;
    /// Lane-wise subtraction.
    fn sub(self, a: Self::F64s, b: Self::F64s) -> Self::F64s;
    /// Lane-wise multiplication.
    fn mul(self, a: Self::F64s, b: Self::F64s) -> Self::F64s;
    /// IEEE division with canonical NaN for invalid quotients.
    fn div(self, a: Self::F64s, b: Self::F64s) -> Self::F64s;
    /// Correctly rounded square root preserving signed zeros, canonical NaN on invalid inputs.
    fn sqrt(self, a: Self::F64s) -> Self::F64s;
    /// Clears each sign bit.
    fn abs(self, a: Self::F64s) -> Self::F64s;
    /// Flips each sign bit.
    fn neg(self, a: Self::F64s) -> Self::F64s;
    /// Ordered less than.
    fn lt(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64;
    /// Ordered less than or equal.
    fn le(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64;
    /// Ordered equality treating both zero signs as equal.
    fn eq(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64;
    /// Selects a for true lanes and b otherwise.
    fn select(self, m: Self::Mask64, a: Self::F64s, b: Self::F64s) -> Self::F64s;
    /// Extracts predicate bits with lane zero least significant.
    fn bitmask(self, m: Self::Mask64) -> u32;
    /// Ordered greater than.
    #[inline(always)]
    fn gt(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        self.lt(b, a)
    }

    /// Ordered greater than or equal.
    #[inline(always)]
    fn ge(self, a: Self::F64s, b: Self::F64s) -> Self::Mask64 {
        self.le(b, a)
    }

    /// True if any lane is set.
    #[inline(always)]
    fn any(self, m: Self::Mask64) -> bool {
        self.bitmask(m) != 0
    }

    /// True if all lanes are set.
    #[inline(always)]
    fn all(self, m: Self::Mask64) -> bool {
        self.bitmask(m) == (1 << Self::LANES) - 1
    }

    /// Activates the first count lanes, saturating at the vector width.
    #[inline(always)]
    fn active_lanes_mask(self, count: usize) -> Self::Mask64 {
        self.lt(
            self.from_array([0., 1., 2., 3.]),
            self.splat(count.min(Self::LANES) as f64),
        )
    }

    /// Minimum matching [crate::min_f64], choosing b on ties and unordered inputs.
    #[inline(always)]
    fn min(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        self.select(self.lt(a, b), a, b)
    }

    /// Maximum matching [crate::max_f64], choosing b on ties and unordered inputs.
    #[inline(always)]
    fn max(self, a: Self::F64s, b: Self::F64s) -> Self::F64s {
        self.select(self.gt(a, b), a, b)
    }

    /// Tests for finite values including subnormals.
    #[inline(always)]
    fn is_finite(self, a: Self::F64s) -> Self::Mask64 {
        self.le(self.abs(a), self.splat(f64::MAX))
    }

    /// Flips signs only in selected lanes.
    #[inline(always)]
    fn neg_if(self, m: Self::Mask64, a: Self::F64s) -> Self::F64s {
        self.select(m, self.neg(a), a)
    }

    /// Rounds the product before adding c.
    #[inline(always)]
    fn mul_add_separate(self, a: Self::F64s, b: Self::F64s, c: Self::F64s) -> Self::F64s {
        self.add(self.mul(a, b), c)
    }

    /// Maps magnitudes strictly below `1e-20` to positive zero.
    ///
    /// Uses the MKS physics threshold (`1e-20`). For micro-scale, normalized RL observation, or
    /// astronomical coordinate domains, use [`Self::flush_subnormal_eps`].
    #[inline(always)]
    fn flush_subnormal(self, a: Self::F64s) -> Self::F64s {
        self.flush_subnormal_eps(a, self.splat(1e-20))
    }

    /// Maps magnitudes strictly below `threshold` (`|a| < threshold`) to positive zero.
    ///
    /// Serves micro-scale, normalized RL observation, and astronomical coordinate domains without
    /// hardcoding the MKS `1e-20` threshold. Lanes where `a` or `threshold` is `NaN`, or where
    /// `threshold <= 0.0`, preserve `a`.
    #[inline(always)]
    fn flush_subnormal_eps(self, a: Self::F64s, threshold: Self::F64s) -> Self::F64s {
        self.select(self.lt(self.abs(a), threshold), self.splat(0.), a)
    }
}

/// Single-lane binary64 square root with a canonical NaN for every invalid input.
#[inline(always)]
pub(crate) fn sqrt_f64_fast(x: f64) -> f64 {
    if x >= 0.0 {
        sqrt_f64_nonneg(x)
    } else {
        canonical_nan_f64()
    }
}

/// For callers that have proved x >= 0, including both signed zeros and positive infinity.
#[inline(always)]
pub(crate) fn sqrt_f64_nonneg(x: f64) -> f64 {
    debug_assert!(x >= 0.0, "sqrt_f64_nonneg requires non-negative input");
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(all(
        not(feature = "std"),
        target_arch = "x86_64",
        target_feature = "sse2",
        not(miri)
    ))]
    {
        use core::arch::x86_64::{_mm_cvtsd_f64, _mm_set_sd, _mm_sqrt_sd};
        // SAFETY: The target guarantees SSE2. Only the low lane is read back.
        unsafe {
            let v = _mm_set_sd(x);
            _mm_cvtsd_f64(_mm_sqrt_sd(v, v))
        }
    }
    #[cfg(all(
        not(feature = "std"),
        target_arch = "aarch64",
        target_feature = "neon",
        not(miri)
    ))]
    {
        use core::arch::aarch64::{vdupq_n_f64, vgetq_lane_f64, vsqrtq_f64};
        // SAFETY: The target guarantees NEON and lane zero is in bounds.
        unsafe { vgetq_lane_f64::<0>(vsqrtq_f64(vdupq_n_f64(x))) }
    }
    #[cfg(all(
        not(feature = "std"),
        target_arch = "wasm32",
        target_feature = "simd128",
        not(miri)
    ))]
    {
        use core::arch::wasm32::{f64x2_extract_lane, f64x2_splat, f64x2_sqrt};
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
    }
    #[cfg(not(any(
        feature = "std",
        all(target_arch = "x86_64", target_feature = "sse2", not(miri)),
        all(target_arch = "aarch64", target_feature = "neon", not(miri)),
        all(target_arch = "wasm32", target_feature = "simd128", not(miri)),
    )))]
    {
        sqrt_f64_portable(x)
    }
}

/// Integer fallback and independent rounding oracle for hardware square roots.
#[cfg(any(
    test,
    not(any(
        feature = "std",
        all(target_arch = "x86_64", target_feature = "sse2", not(miri)),
        all(target_arch = "aarch64", target_feature = "neon", not(miri)),
        all(target_arch = "wasm32", target_feature = "simd128", not(miri)),
    ))
))]
pub(super) fn sqrt_f64_portable(x: f64) -> f64 {
    const HIDDEN_BIT: u64 = 1 << 52;
    const FRACTION_MASK: u64 = HIDDEN_BIT - 1;

    let bits = x.to_bits();
    let magnitude = bits & (u64::MAX >> 1);
    if magnitude == 0 || bits == f64::INFINITY.to_bits() {
        return x;
    }
    if bits != magnitude || magnitude > f64::INFINITY.to_bits() {
        return canonical_nan_f64();
    }

    let fraction = bits & FRACTION_MASK;
    let exponent = (bits >> 52) as i32;
    let (mut significand, mut exponent) = if exponent == 0 {
        let shift = fraction.leading_zeros() - 11;
        (fraction << shift, -1022 - shift as i32)
    } else {
        (fraction | HIDDEN_BIT, exponent - 1023)
    };
    // Make the exponent even and compute the root in units of the output significand.
    significand <<= exponent & 1;
    exponent &= !1;
    let radicand = u128::from(significand) << 52;
    let root = radicand.isqrt();
    // (root + 0.5)^2 = root^2 + root + 0.25, so the integer radicand cannot tie.
    let rounded = root as u64 + u64::from(radicand - root * root > root);
    let biased_exponent = (exponent / 2 + 1023) as u64;
    f64::from_bits((biased_exponent << 52) + (rounded - HIDDEN_BIT))
}

// Keep this opaque so LLVM cannot replace the checked square root with a bare sqrtsd.
#[cold]
#[inline(never)]
pub(crate) fn canonical_nan_f64() -> f64 {
    core::hint::black_box(f64::from_bits(0x7FF8_0000_0000_0000))
}

// Keep the fallback NaN opaque so LLVM cannot fold `select(v == v, v, NAN)`
// back into `v` (preserving non-canonical NaN signs/payloads on AArch64 NEON).
#[inline(always)]
fn canonical<S: Simd64>(s: S, value: S::F64s) -> S::F64s {
    s.select(
        s.eq(value, value),
        value,
        s.splat(core::hint::black_box(f64::from_bits(0x7FF8_0000_0000_0000))),
    )
}

/// Computes `(ax*bx + ay*by) + az*bz` per lane on triples of coordinate registers,
/// canonicalizing NaN outputs (including opposite-sign product overflow) across ISAs.
#[inline(always)]
pub fn dot3_f64<S: Simd64>(s: S, a: [S::F64s; 3], b: [S::F64s; 3]) -> S::F64s {
    let result = s.add(
        s.add(s.mul(a[0], b[0]), s.mul(a[1], b[1])),
        s.mul(a[2], b[2]),
    );
    canonical(s, result)
}

/// One binary64 batch. Mark `call` and inner helpers `#[inline(always)]` so the
/// entire loop can execute inside the AVX2 target-feature boundary.
pub trait Simd64Kernel {
    /// Kernel result.
    type Output;
    /// Runs the stage with a hardware capability or the portable reference.
    fn call<S: Simd64>(self, simd: S) -> Self::Output;
}

/// Dispatches a binary64 kernel once using [SimdLevel::resolve].
/// A requested but unavailable AVX2 tier falls back to SSE2.
///
/// ```
/// use verim::{parity_digest_f64, simd::{Simd64, Simd64Kernel, SimdLevel, SimdMode,
///     dispatch_simd64, dot3_f64}};
///
/// struct Length;
/// impl Simd64Kernel for Length {
///     type Output = f64;
///
///     #[inline(always)]
///     fn call<S: Simd64>(self, s: S) -> f64 {
///         let xyz = [s.splat(3.0), s.splat(4.0), s.splat(0.0)];
///         s.to_array(s.sqrt(dot3_f64(s, xyz, xyz)))[0]
///     }
/// }
///
/// assert_eq!(dispatch_simd64(SimdLevel::detect(), Length), 5.0);
/// let reference = parity_digest_f64(SimdMode::Scalar4);
/// assert_eq!(parity_digest_f64(SimdMode::Wide4), reference);
/// assert_eq!(parity_digest_f64(SimdMode::Auto), reference);
/// ```
#[inline]
pub fn dispatch_simd64<F: Simd64Kernel>(level: SimdLevel, f: F) -> F::Output {
    match level {
        SimdLevel::Scalar4 => f.call(Scalar2Token),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        SimdLevel::Sse2 => f.call(super::Sse2Token),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        SimdLevel::Avx2 => {
            #[target_feature(enable = "avx2")]
            unsafe fn run<F: Simd64Kernel>(s: super::Avx2Token, f: F) -> F::Output {
                f.call(s)
            }
            if let Some(token) = super::Avx2Token::try_new() {
                // SAFETY: The private AVX2 witness was obtained by feature detection above.
                unsafe { run(token, f) }
            } else {
                f.call(super::Sse2Token)
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        SimdLevel::Neon => f.call(super::NeonToken),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        SimdLevel::Wasm128 => f.call(super::Wasm128Token),
    }
}
