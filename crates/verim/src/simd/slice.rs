//! Zero-allocation, 100% safe SoA slice helpers and Virtual 8-Lane Reducers.
//!
//! All reductions in this module use a fixed **Virtual 8-Lane** reduction topology (`BLOCK = 8`)
//! so `Avx2` (8 lanes), `Sse2`/`Neon`/`Wasm128` (2 × 4 lanes), and `Scalar4` (2 × 4 lanes)
//! execute the exact same IEEE-754 addition tree and return bit-identical `f32` results for
//! every slice length `0..=N`.
//!
//! Elementwise slice maps pad partial trailing chunks with a caller-specified safe-domain value
//! (defaulting to `1.0` in transcendental batch helpers) so unused tail lanes never trigger
//! domain NaNs, slow range-reduction paths, or subnormal microcode penalties.

use core::fmt;

use super::{MAX_SIMD_LANES, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};
use crate::math::{atan2_simd, exp_simd, ln_simd, powf_simd, sin_cos_simd};

const VIRTUAL_LANES: usize = 8;

/// Input or output slices passed to a batch SIMD helper do not have matching lengths.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SliceLengthMismatch;

impl fmt::Display for SliceLengthMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("slice lengths do not match")
    }
}

impl core::error::Error for SliceLengthMismatch {}

#[inline(always)]
fn fold_pair_4<S: Simd>(s: S, lo: S::F32s, hi: S::F32s) -> f32 {
    let mut b = [0.0_f32; MAX_SIMD_LANES];
    s.store_f32s(s.add(lo, hi), &mut b);
    let sum = (b[0] + b[2]) + (b[1] + b[3]);
    if sum.is_nan() {
        crate::simd::canonical_nan_f32()
    } else {
        sum
    }
}

#[inline(always)]
fn fold_8<S: Simd>(s: S, acc: S::F32s) -> f32 {
    let mut lanes = [0.0_f32; MAX_SIMD_LANES];
    s.store_f32s(acc, &mut lanes);
    let b0 = lanes[0] + lanes[4];
    let b1 = lanes[1] + lanes[5];
    let b2 = lanes[2] + lanes[6];
    let b3 = lanes[3] + lanes[7];
    let sum = (b0 + b2) + (b1 + b3);
    if sum.is_nan() {
        crate::simd::canonical_nan_f32()
    } else {
        sum
    }
}

/// Sums `values` using the deterministic Virtual 8-Lane reduction tree.
///
/// Empty slices return `+0.0`. Non-empty slices initialize all 8 virtual accumulator lanes to
/// `-0.0` (the strict two-sided IEEE-754 RNE additive identity) so signed zeros are preserved
/// bit-for-bit across `Avx2`, `Sse2`, `Neon`, `Wasm128`, and `Scalar4` for every slice length.
/// `NaN` results (including opposite-sign infinity cancellation) are canonicalized to `f32::NAN`.
#[inline(always)]
pub fn sum_f32_simd<S: Simd>(s: S, values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let neg_zero = s.splat_f32(-0.0);
    let chunks = values.chunks_exact(VIRTUAL_LANES);
    let rem = chunks.remainder();
    if S::LANES == VIRTUAL_LANES {
        let mut acc = neg_zero;
        for chunk in chunks {
            acc = s.add(acc, s.load_f32s(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [-0.0_f32; VIRTUAL_LANES];
            tail[..rem.len()].copy_from_slice(rem);
            acc = s.add(acc, s.load_f32s(&tail));
        }
        fold_8(s, acc)
    } else {
        debug_assert_eq!(S::LANES, 4);
        let mut acc_lo = neg_zero;
        let mut acc_hi = neg_zero;
        for chunk in chunks {
            acc_lo = s.add(acc_lo, s.load_f32s(&chunk[..4]));
            acc_hi = s.add(acc_hi, s.load_f32s(&chunk[4..]));
        }
        if !rem.is_empty() {
            let mut tail = [-0.0_f32; VIRTUAL_LANES];
            tail[..rem.len()].copy_from_slice(rem);
            acc_lo = s.add(acc_lo, s.load_f32s(&tail[..4]));
            acc_hi = s.add(acc_hi, s.load_f32s(&tail[4..]));
        }
        fold_pair_4(s, acc_lo, acc_hi)
    }
}

/// Dispatches [`sum_f32_simd`] once onto `mode`'s backend.
///
/// Results are bit-identical across [`SimdMode::Scalar4`], [`SimdMode::Wide4`], and
/// [`SimdMode::Auto`] for every slice length `0..=N`.
#[inline]
pub fn sum_f32(mode: SimdMode, values: &[f32]) -> f32 {
    struct Kernel<'a>(&'a [f32]);

    impl SimdDispatch for Kernel<'_> {
        type Output = f32;

        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> f32 {
            sum_f32_simd(s, self.0)
        }
    }

    dispatch_simd(SimdLevel::resolve(mode), Kernel(values))
}

/// Computes `sum(values[i] * values[i])` using the deterministic Virtual 8-Lane reduction tree.
///
/// Empty slices return `+0.0`. Trailing inactive lanes are masked to `-0.0` after squaring so
/// every virtual accumulator lane follows the exact same IEEE-754 tree across all 5 backends.
/// `NaN` results are canonicalized to `f32::NAN`.
#[inline(always)]
pub fn sum_sq_f32_simd<S: Simd>(s: S, values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let neg_zero = s.splat_f32(-0.0);
    let chunks = values.chunks_exact(VIRTUAL_LANES);
    let rem = chunks.remainder();
    if S::LANES == VIRTUAL_LANES {
        let mut acc = neg_zero;
        for chunk in chunks {
            let v = s.load_f32s(chunk);
            acc = s.add(acc, s.mul(v, v));
        }
        if !rem.is_empty() {
            let mut tail = [0.0_f32; VIRTUAL_LANES];
            tail[..rem.len()].copy_from_slice(rem);
            let v = s.load_f32s(&tail);
            let active = s.active_lanes_mask(rem.len());
            let prod = s.select(active, s.mul(v, v), neg_zero);
            acc = s.add(acc, prod);
        }
        fold_8(s, acc)
    } else {
        debug_assert_eq!(S::LANES, 4);
        let mut acc_lo = neg_zero;
        let mut acc_hi = neg_zero;
        for chunk in chunks {
            let lo = s.load_f32s(&chunk[..4]);
            let hi = s.load_f32s(&chunk[4..]);
            acc_lo = s.add(acc_lo, s.mul(lo, lo));
            acc_hi = s.add(acc_hi, s.mul(hi, hi));
        }
        if !rem.is_empty() {
            let mut tail = [0.0_f32; VIRTUAL_LANES];
            tail[..rem.len()].copy_from_slice(rem);
            let lo = s.load_f32s(&tail[..4]);
            let hi = s.load_f32s(&tail[4..]);
            let active_lo = s.active_lanes_mask(rem.len());
            let active_hi = s.active_lanes_mask(rem.len().saturating_sub(4));
            let prod_lo = s.select(active_lo, s.mul(lo, lo), neg_zero);
            let prod_hi = s.select(active_hi, s.mul(hi, hi), neg_zero);
            acc_lo = s.add(acc_lo, prod_lo);
            acc_hi = s.add(acc_hi, prod_hi);
        }
        fold_pair_4(s, acc_lo, acc_hi)
    }
}

/// Dispatches [`sum_sq_f32_simd`] once onto `mode`'s backend.
#[inline]
pub fn sum_sq_f32(mode: SimdMode, values: &[f32]) -> f32 {
    struct Kernel<'a>(&'a [f32]);

    impl SimdDispatch for Kernel<'_> {
        type Output = f32;

        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> f32 {
            sum_sq_f32_simd(s, self.0)
        }
    }

    dispatch_simd(SimdLevel::resolve(mode), Kernel(values))
}

/// Computes `sum(a[i] * b[i])` using the deterministic Virtual 8-Lane reduction tree (zero FMA).
///
/// Returns [`SliceLengthMismatch`] if `a.len() != b.len()`. Empty slices return `Ok(+0.0)`.
/// Trailing inactive product lanes are masked to `-0.0` (never `+0.0`) so signed-zero dot
/// products preserve their exact sign bit across all 5 backends. `NaN` results are canonicalized
/// to `f32::NAN`.
#[inline(always)]
pub fn dot_f32_simd<S: Simd>(s: S, a: &[f32], b: &[f32]) -> Result<f32, SliceLengthMismatch> {
    if a.len() != b.len() {
        return Err(SliceLengthMismatch);
    }
    if a.is_empty() {
        return Ok(0.0);
    }
    let neg_zero = s.splat_f32(-0.0);
    let a_chunks = a.chunks_exact(VIRTUAL_LANES);
    let b_chunks = b.chunks_exact(VIRTUAL_LANES);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();
    if S::LANES == VIRTUAL_LANES {
        let mut acc = neg_zero;
        for (ca, cb) in a_chunks.zip(b_chunks) {
            acc = s.add(acc, s.mul(s.load_f32s(ca), s.load_f32s(cb)));
        }
        if !a_rem.is_empty() {
            let mut ta = [0.0_f32; VIRTUAL_LANES];
            let mut tb = [0.0_f32; VIRTUAL_LANES];
            ta[..a_rem.len()].copy_from_slice(a_rem);
            tb[..b_rem.len()].copy_from_slice(b_rem);
            let active = s.active_lanes_mask(a_rem.len());
            let prod = s.select(active, s.mul(s.load_f32s(&ta), s.load_f32s(&tb)), neg_zero);
            acc = s.add(acc, prod);
        }
        Ok(fold_8(s, acc))
    } else {
        debug_assert_eq!(S::LANES, 4);
        let mut acc_lo = neg_zero;
        let mut acc_hi = neg_zero;
        for (ca, cb) in a_chunks.zip(b_chunks) {
            let a_lo = s.load_f32s(&ca[..4]);
            let b_lo = s.load_f32s(&cb[..4]);
            let a_hi = s.load_f32s(&ca[4..]);
            let b_hi = s.load_f32s(&cb[4..]);
            acc_lo = s.add(acc_lo, s.mul(a_lo, b_lo));
            acc_hi = s.add(acc_hi, s.mul(a_hi, b_hi));
        }
        if !a_rem.is_empty() {
            let mut ta = [0.0_f32; VIRTUAL_LANES];
            let mut tb = [0.0_f32; VIRTUAL_LANES];
            ta[..a_rem.len()].copy_from_slice(a_rem);
            tb[..b_rem.len()].copy_from_slice(b_rem);
            let active_lo = s.active_lanes_mask(a_rem.len());
            let active_hi = s.active_lanes_mask(a_rem.len().saturating_sub(4));
            let prod_lo = s.select(
                active_lo,
                s.mul(s.load_f32s(&ta[..4]), s.load_f32s(&tb[..4])),
                neg_zero,
            );
            let prod_hi = s.select(
                active_hi,
                s.mul(s.load_f32s(&ta[4..]), s.load_f32s(&tb[4..])),
                neg_zero,
            );
            acc_lo = s.add(acc_lo, prod_lo);
            acc_hi = s.add(acc_hi, prod_hi);
        }
        Ok(fold_pair_4(s, acc_lo, acc_hi))
    }
}

/// Dispatches [`dot_f32_simd`] once onto `mode`'s backend.
///
/// Returns [`SliceLengthMismatch`] if `a.len() != b.len()`.
#[inline]
pub fn dot_f32(mode: SimdMode, a: &[f32], b: &[f32]) -> Result<f32, SliceLengthMismatch> {
    struct Kernel<'a>(&'a [f32], &'a [f32]);

    impl SimdDispatch for Kernel<'_> {
        type Output = Result<f32, SliceLengthMismatch>;

        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            dot_f32_simd(s, self.0, self.1)
        }
    }

    dispatch_simd(SimdLevel::resolve(mode), Kernel(a, b))
}

/// Lane-wise unary SIMD operation evaluated over slices with [`map_f32_slice`] or
/// [`map_f32_in_place`].
///
/// Annotate [`SimdUnaryOp::eval`] with `#[inline(always)]` so LLVM inlines the operation inside
/// the AVX2 target-feature boundary.
pub trait SimdUnaryOp {
    /// Applies the operation independently to each lane of `x`.
    fn eval<S: Simd>(&self, s: S, x: S::F32s) -> S::F32s;
}

/// Lane-wise binary SIMD operation evaluated over paired slices with [`zip_map_f32_slice`].
///
/// Annotate [`SimdBinaryOp::eval`] with `#[inline(always)]` so LLVM inlines the operation inside
/// the AVX2 target-feature boundary.
pub trait SimdBinaryOp {
    /// Applies the operation independently to corresponding lanes of `a` and `b`.
    fn eval<S: Simd>(&self, s: S, a: S::F32s, b: S::F32s) -> S::F32s;
}

/// Applies `op` across `src`, writing results into `dst` with safe-domain tail padding `tail_pad`.
///
/// Returns [`SliceLengthMismatch`] without modifying `dst` if `src.len() != dst.len()`.
#[inline(always)]
pub fn map_f32_slice_simd<S: Simd, Op: SimdUnaryOp>(
    s: S,
    src: &[f32],
    dst: &mut [f32],
    tail_pad: f32,
    op: Op,
) -> Result<(), SliceLengthMismatch> {
    if src.len() != dst.len() {
        return Err(SliceLengthMismatch);
    }
    let src_chunks = src.chunks_exact(S::LANES);
    let src_rem = src_chunks.remainder();
    let mut dst_chunks = dst.chunks_exact_mut(S::LANES);
    for (sc, dc) in src_chunks.zip(&mut dst_chunks) {
        s.store_f32s(op.eval(s, s.load_f32s(sc)), dc);
    }
    if !src_rem.is_empty() {
        let mut in_buf = [tail_pad; MAX_SIMD_LANES];
        in_buf[..src_rem.len()].copy_from_slice(src_rem);
        let mut out_buf = [0.0_f32; MAX_SIMD_LANES];
        s.store_f32s(op.eval(s, s.load_f32s(&in_buf)), &mut out_buf);
        dst_chunks
            .into_remainder()
            .copy_from_slice(&out_buf[..src_rem.len()]);
    }
    Ok(())
}

/// Dispatches [`map_f32_slice_simd`] once onto `mode`'s backend.
#[inline]
pub fn map_f32_slice<Op: SimdUnaryOp>(
    mode: SimdMode,
    src: &[f32],
    dst: &mut [f32],
    tail_pad: f32,
    op: Op,
) -> Result<(), SliceLengthMismatch> {
    struct Kernel<'a, Op> {
        src: &'a [f32],
        dst: &'a mut [f32],
        tail_pad: f32,
        op: Op,
    }

    impl<Op: SimdUnaryOp> SimdDispatch for Kernel<'_, Op> {
        type Output = Result<(), SliceLengthMismatch>;

        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            map_f32_slice_simd(s, self.src, self.dst, self.tail_pad, self.op)
        }
    }

    dispatch_simd(
        SimdLevel::resolve(mode),
        Kernel {
            src,
            dst,
            tail_pad,
            op,
        },
    )
}

/// Applies `op` in place across `values`, padding partial trailing chunks with `tail_pad`.
#[inline(always)]
pub fn map_f32_in_place_simd<S: Simd, Op: SimdUnaryOp>(
    s: S,
    values: &mut [f32],
    tail_pad: f32,
    op: Op,
) {
    let mut chunks = values.chunks_exact_mut(S::LANES);
    for chunk in &mut chunks {
        let out = op.eval(s, s.load_f32s(chunk));
        s.store_f32s(out, chunk);
    }
    let rem = chunks.into_remainder();
    if !rem.is_empty() {
        let mut buf = [tail_pad; MAX_SIMD_LANES];
        buf[..rem.len()].copy_from_slice(rem);
        let out = op.eval(s, s.load_f32s(&buf));
        s.store_f32s(out, &mut buf);
        rem.copy_from_slice(&buf[..rem.len()]);
    }
}

/// Dispatches [`map_f32_in_place_simd`] once onto `mode`'s backend.
#[inline]
pub fn map_f32_in_place<Op: SimdUnaryOp>(
    mode: SimdMode,
    values: &mut [f32],
    tail_pad: f32,
    op: Op,
) {
    struct Kernel<'a, Op> {
        values: &'a mut [f32],
        tail_pad: f32,
        op: Op,
    }

    impl<Op: SimdUnaryOp> SimdDispatch for Kernel<'_, Op> {
        type Output = ();

        #[inline(always)]
        fn call<S: Simd>(self, s: S) {
            map_f32_in_place_simd(s, self.values, self.tail_pad, self.op);
        }
    }

    dispatch_simd(
        SimdLevel::resolve(mode),
        Kernel {
            values,
            tail_pad,
            op,
        },
    );
}

/// Applies binary `op` across paired slices `a` and `b`, writing results into `dst` with
/// safe-domain tail padding `(pad_a, pad_b)`.
///
/// Returns [`SliceLengthMismatch`] without modifying `dst` if `a`, `b`, and `dst` do not all
/// share the same length.
#[inline(always)]
pub fn zip_map_f32_slice_simd<S: Simd, Op: SimdBinaryOp>(
    s: S,
    a: &[f32],
    b: &[f32],
    dst: &mut [f32],
    pad_a: f32,
    pad_b: f32,
    op: Op,
) -> Result<(), SliceLengthMismatch> {
    if a.len() != b.len() || a.len() != dst.len() {
        return Err(SliceLengthMismatch);
    }
    let a_chunks = a.chunks_exact(S::LANES);
    let b_chunks = b.chunks_exact(S::LANES);
    let a_rem = a_chunks.remainder();
    let b_rem = b_chunks.remainder();
    let mut dst_chunks = dst.chunks_exact_mut(S::LANES);
    for ((ac, bc), dc) in a_chunks.zip(b_chunks).zip(&mut dst_chunks) {
        let out = op.eval(s, s.load_f32s(ac), s.load_f32s(bc));
        s.store_f32s(out, dc);
    }
    if !a_rem.is_empty() {
        let mut a_buf = [pad_a; MAX_SIMD_LANES];
        let mut b_buf = [pad_b; MAX_SIMD_LANES];
        a_buf[..a_rem.len()].copy_from_slice(a_rem);
        b_buf[..b_rem.len()].copy_from_slice(b_rem);
        let mut out_buf = [0.0_f32; MAX_SIMD_LANES];
        s.store_f32s(
            op.eval(s, s.load_f32s(&a_buf), s.load_f32s(&b_buf)),
            &mut out_buf,
        );
        dst_chunks
            .into_remainder()
            .copy_from_slice(&out_buf[..a_rem.len()]);
    }
    Ok(())
}

/// Dispatches [`zip_map_f32_slice_simd`] once onto `mode`'s backend.
#[inline]
pub fn zip_map_f32_slice<Op: SimdBinaryOp>(
    mode: SimdMode,
    a: &[f32],
    b: &[f32],
    dst: &mut [f32],
    pad_a: f32,
    pad_b: f32,
    op: Op,
) -> Result<(), SliceLengthMismatch> {
    struct Kernel<'a, Op> {
        a: &'a [f32],
        b: &'a [f32],
        dst: &'a mut [f32],
        pad_a: f32,
        pad_b: f32,
        op: Op,
    }

    impl<Op: SimdBinaryOp> SimdDispatch for Kernel<'_, Op> {
        type Output = Result<(), SliceLengthMismatch>;

        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            zip_map_f32_slice_simd(s, self.a, self.b, self.dst, self.pad_a, self.pad_b, self.op)
        }
    }

    dispatch_simd(
        SimdLevel::resolve(mode),
        Kernel {
            a,
            b,
            dst,
            pad_a,
            pad_b,
            op,
        },
    )
}

/// Evaluates deterministic `(sin(angle), cos(angle))` across `angles`, writing into `out_sin`
/// and `out_cos`.
///
/// Unused tail lanes are padded with `1.0` so partial chunks never trigger Payne-Hanek fallback.
/// Returns [`SliceLengthMismatch`] if the three slices do not share the same length.
#[inline]
pub fn sin_cos_slice(
    mode: SimdMode,
    angles: &[f32],
    out_sin: &mut [f32],
    out_cos: &mut [f32],
) -> Result<(), SliceLengthMismatch> {
    if angles.len() != out_sin.len() || angles.len() != out_cos.len() {
        return Err(SliceLengthMismatch);
    }

    struct Kernel<'a> {
        angles: &'a [f32],
        out_sin: &'a mut [f32],
        out_cos: &'a mut [f32],
    }

    impl SimdDispatch for Kernel<'_> {
        type Output = ();

        #[inline(always)]
        fn call<S: Simd>(self, s: S) {
            let a_chunks = self.angles.chunks_exact(S::LANES);
            let a_rem = a_chunks.remainder();
            let mut s_chunks = self.out_sin.chunks_exact_mut(S::LANES);
            let mut c_chunks = self.out_cos.chunks_exact_mut(S::LANES);
            for (ac, (sc, cc)) in a_chunks.zip(s_chunks.by_ref().zip(c_chunks.by_ref())) {
                let (sv, cv) = sin_cos_simd(s, s.load_f32s(ac));
                s.store_f32s(sv, sc);
                s.store_f32s(cv, cc);
            }
            if !a_rem.is_empty() {
                let mut in_buf = [1.0_f32; MAX_SIMD_LANES];
                in_buf[..a_rem.len()].copy_from_slice(a_rem);
                let (sv, cv) = sin_cos_simd(s, s.load_f32s(&in_buf));
                let mut sin_buf = [0.0_f32; MAX_SIMD_LANES];
                let mut cos_buf = [0.0_f32; MAX_SIMD_LANES];
                s.store_f32s(sv, &mut sin_buf);
                s.store_f32s(cv, &mut cos_buf);
                s_chunks
                    .into_remainder()
                    .copy_from_slice(&sin_buf[..a_rem.len()]);
                c_chunks
                    .into_remainder()
                    .copy_from_slice(&cos_buf[..a_rem.len()]);
            }
        }
    }

    dispatch_simd(
        SimdLevel::resolve(mode),
        Kernel {
            angles,
            out_sin,
            out_cos,
        },
    );
    Ok(())
}

struct Atan2Op;
impl SimdBinaryOp for Atan2Op {
    #[inline(always)]
    fn eval<S: Simd>(&self, s: S, y: S::F32s, x: S::F32s) -> S::F32s {
        atan2_simd(s, y, x)
    }
}

/// Evaluates deterministic `atan2(y[i], x[i])` across paired slices, writing into `out`.
///
/// Pads trailing dummy lanes with `(1.0, 1.0)` and returns [`SliceLengthMismatch`] on mismatched
/// slice lengths.
#[inline]
pub fn atan2_slice(
    mode: SimdMode,
    y: &[f32],
    x: &[f32],
    out: &mut [f32],
) -> Result<(), SliceLengthMismatch> {
    zip_map_f32_slice(mode, y, x, out, 1.0, 1.0, Atan2Op)
}

struct ExpOp;
impl SimdUnaryOp for ExpOp {
    #[inline(always)]
    fn eval<S: Simd>(&self, s: S, x: S::F32s) -> S::F32s {
        exp_simd(s, x)
    }
}

/// Evaluates deterministic `e^x[i]` across `x`, writing into `out`.
///
/// Pads trailing dummy lanes with `1.0` and returns [`SliceLengthMismatch`] if `x.len() != out.len()`.
#[inline]
pub fn exp_slice(mode: SimdMode, x: &[f32], out: &mut [f32]) -> Result<(), SliceLengthMismatch> {
    map_f32_slice(mode, x, out, 1.0, ExpOp)
}

struct LnOp;
impl SimdUnaryOp for LnOp {
    #[inline(always)]
    fn eval<S: Simd>(&self, s: S, x: S::F32s) -> S::F32s {
        ln_simd(s, x)
    }
}

/// Evaluates deterministic `ln(x[i])` across `x`, writing into `out`.
///
/// Pads trailing dummy lanes with `1.0` (avoiding domain NaNs or subnormal scaling in unused
/// lanes) and returns [`SliceLengthMismatch`] if `x.len() != out.len()`.
#[inline]
pub fn ln_slice(mode: SimdMode, x: &[f32], out: &mut [f32]) -> Result<(), SliceLengthMismatch> {
    map_f32_slice(mode, x, out, 1.0, LnOp)
}

struct PowfOp;
impl SimdBinaryOp for PowfOp {
    #[inline(always)]
    fn eval<S: Simd>(&self, s: S, x: S::F32s, y: S::F32s) -> S::F32s {
        powf_simd(s, x, y)
    }
}

/// Evaluates deterministic `x[i]^y[i]` across paired slices, writing into `out`.
///
/// Pads trailing dummy lanes with `(1.0, 1.0)` (keeping unused lanes on the fast normal path)
/// and returns [`SliceLengthMismatch`] on mismatched slice lengths.
#[inline]
pub fn powf_slice(
    mode: SimdMode,
    x: &[f32],
    y: &[f32],
    out: &mut [f32],
) -> Result<(), SliceLengthMismatch> {
    zip_map_f32_slice(mode, x, y, out, 1.0, 1.0, PowfOp)
}

struct SqrtOp;
impl SimdUnaryOp for SqrtOp {
    #[inline(always)]
    fn eval<S: Simd>(&self, s: S, x: S::F32s) -> S::F32s {
        s.sqrt(x)
    }
}

/// Evaluates bit-exact IEEE-754 `sqrt(x[i])` across `x`, writing into `out`.
///
/// Pads trailing dummy lanes with `1.0` and returns [`SliceLengthMismatch`] if `x.len() != out.len()`.
#[inline]
pub fn sqrt_slice(mode: SimdMode, x: &[f32], out: &mut [f32]) -> Result<(), SliceLengthMismatch> {
    map_f32_slice(mode, x, out, 1.0, SqrtOp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp_guard::DeterministicFpGuard;
    use crate::math::{atan2, exp, ln, powf, sin_cos, sqrt_f32};

    fn test_modes() -> &'static [SimdMode] {
        #[cfg(target_arch = "x86_64")]
        {
            &[
                SimdMode::Scalar4,
                SimdMode::Wide4,
                SimdMode::Auto,
                SimdMode::Avx2,
            ]
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            &[SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto]
        }
    }

    #[test]
    fn virtual_8_lane_reducers_match_bit_exact_for_all_lengths_0_to_65() {
        let _guard = DeterministicFpGuard::enter();
        let a: [f32; 65] = core::array::from_fn(|i| {
            let k = (i as i32) - 32;
            (k as f32) * 0.375 + if i % 7 == 0 { -1.0e-5 } else { 0.125 }
        });
        let b: [f32; 65] = core::array::from_fn(|i| {
            let k = 33 - (i as i32);
            (k as f32) * 0.1875 - if i % 5 == 0 { 0.5 } else { -0.25 }
        });

        assert_eq!(sum_f32(SimdMode::Scalar4, &[]).to_bits(), 0);
        assert_eq!(sum_sq_f32(SimdMode::Scalar4, &[]).to_bits(), 0);
        assert_eq!(dot_f32(SimdMode::Scalar4, &[], &[]).unwrap().to_bits(), 0);
        assert_eq!(
            dot_f32(SimdMode::Auto, &a[..3], &b[..4]),
            Err(SliceLengthMismatch)
        );
        assert_eq!(
            dot_f32(SimdMode::Auto, &[], &b[..1]),
            Err(SliceLengthMismatch)
        );

        for len in 0..=65 {
            let sa = &a[..len];
            let sb = &b[..len];
            let ref_sum = sum_f32(SimdMode::Scalar4, sa).to_bits();
            let ref_sq = sum_sq_f32(SimdMode::Scalar4, sa).to_bits();
            let ref_dot = dot_f32(SimdMode::Scalar4, sa, sb).unwrap().to_bits();
            for &mode in test_modes() {
                assert_eq!(
                    sum_f32(mode, sa).to_bits(),
                    ref_sum,
                    "sum mismatch len={len} mode={mode:?}"
                );
                assert_eq!(
                    sum_sq_f32(mode, sa).to_bits(),
                    ref_sq,
                    "sum_sq mismatch len={len} mode={mode:?}"
                );
                assert_eq!(
                    dot_f32(mode, sa, sb).unwrap().to_bits(),
                    ref_dot,
                    "dot mismatch len={len} mode={mode:?}"
                );
            }
        }
    }

    #[test]
    fn reducers_preserve_signed_zero_cancellation_and_canonical_nan() {
        let _guard = DeterministicFpGuard::enter();
        for len in 1..=17 {
            let neg_zeros = [-0.0_f32; 17];
            let pos_zeros = [0.0_f32; 17];
            let mut mixed = [-0.0_f32; 17];
            mixed[len - 1] = 0.0;

            for &mode in test_modes() {
                // Sum of all -0.0 must stay -0.0 across all lengths and backends.
                assert_eq!(
                    sum_f32(mode, &neg_zeros[..len]).to_bits(),
                    (-0.0_f32).to_bits(),
                    "all -0.0 sum len={len} mode={mode:?}"
                );
                // Any +0.0 turns IEEE RNE sum to +0.0.
                assert_eq!(
                    sum_f32(mode, &mixed[..len]).to_bits(),
                    0.0_f32.to_bits(),
                    "mixed zero sum len={len} mode={mode:?}"
                );
                // dot(+0.0, -0.0) produces -0.0 products; inactive tail lanes masked to -0.0 keep -0.0!
                assert_eq!(
                    dot_f32(mode, &pos_zeros[..len], &neg_zeros[..len])
                        .unwrap()
                        .to_bits(),
                    (-0.0_f32).to_bits(),
                    "dot(+0, -0) len={len} mode={mode:?}"
                );
                // sum_sq(-0.0) squares to +0.0.
                assert_eq!(
                    sum_sq_f32(mode, &neg_zeros[..len]).to_bits(),
                    0.0_f32.to_bits(),
                    "sum_sq(-0.0) len={len} mode={mode:?}"
                );
            }
        }

        // Exact cancellation and extreme-scale ordering invariance across backends.
        let cancel = [
            1.0e7_f32, 1.0, -1.0e7, 0.25, 1.0e-3, -0.25, 0.5, -1.0e-3, -0.5, -1.0, 2.5, -2.5,
            1.0e6, -1.0e6, 0.125,
        ];
        let ref_cancel = sum_f32(SimdMode::Scalar4, &cancel).to_bits();
        for &mode in test_modes() {
            assert_eq!(sum_f32(mode, &cancel).to_bits(), ref_cancel);
        }

        // Opposite infinities and dual-sign qNaN fold to canonical f32::NAN on every backend.
        let inf_cancel = [f32::INFINITY, 1.0, f32::NEG_INFINITY, 2.0, 3.0];
        let pos_qnan = [1.0, f32::from_bits(0x7fc0_0000), -2.0];
        let neg_qnan = [1.0, f32::from_bits(0xffc0_0000), -2.0];
        let ones = [1.0, 1.0, 1.0];
        for &mode in test_modes() {
            assert_eq!(sum_f32(mode, &inf_cancel).to_bits(), f32::NAN.to_bits());
            assert_eq!(sum_f32(mode, &pos_qnan).to_bits(), f32::NAN.to_bits());
            assert_eq!(sum_f32(mode, &neg_qnan).to_bits(), f32::NAN.to_bits());
            assert_eq!(sum_sq_f32(mode, &pos_qnan).to_bits(), f32::NAN.to_bits());
            assert_eq!(sum_sq_f32(mode, &neg_qnan).to_bits(), f32::NAN.to_bits());
            assert_eq!(
                dot_f32(mode, &pos_qnan, &ones).unwrap().to_bits(),
                f32::NAN.to_bits()
            );
            assert_eq!(
                dot_f32(mode, &neg_qnan, &ones).unwrap().to_bits(),
                f32::NAN.to_bits()
            );
        }
    }

    #[test]
    fn slice_maps_match_scalar_bit_exact_across_all_lengths_and_modes() {
        let _guard = DeterministicFpGuard::enter();
        struct ScaleAdd(f32, f32);
        impl SimdUnaryOp for ScaleAdd {
            #[inline(always)]
            fn eval<S: Simd>(&self, s: S, x: S::F32s) -> S::F32s {
                s.mul_add(x, s.splat_f32(self.0), s.splat_f32(self.1))
            }
        }

        let angles: [f32; 19] = [
            -1000.0,
            -core::f32::consts::PI,
            -1.5,
            -0.5,
            -0.0,
            0.0,
            0.125,
            0.75,
            core::f32::consts::FRAC_PI_2,
            3.0,
            1024.0,
            2000.0,
            1.0e-20,
            -1.0e-20,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
        ];
        let pos: [f32; 19] = [
            0.0,
            -0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            0.25,
            0.5,
            1.0,
            1.5,
            2.0,
            4.0,
            10.0,
            100.0,
            -1.0,
            -0.25,
            88.0,
            -100.0,
            f32::INFINITY,
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
        ];
        let exps: [f32; 19] = [
            -3.0, -2.0, -1.0, -0.5, -0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 2.0, 0.5, 0.25, 1.0,
            2.0, 1.5, 1.5,
        ];

        for len in [0, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 19] {
            for &mode in test_modes() {
                let mut out_s = [999.0_f32; 19];
                let mut out_c = [999.0_f32; 19];
                sin_cos_slice(mode, &angles[..len], &mut out_s[..len], &mut out_c[..len]).unwrap();
                for i in 0..len {
                    let (es, ec) = sin_cos(angles[i]);
                    assert_eq!(out_s[i].to_bits(), es.to_bits());
                    assert_eq!(out_c[i].to_bits(), ec.to_bits());
                }
                // Trailing untouched elements must remain unmodified.
                for &sentinel in &out_s[len..] {
                    assert_eq!(sentinel, 999.0);
                }

                let mut out = [0.0_f32; 19];
                atan2_slice(mode, &angles[..len], &pos[..len], &mut out[..len]).unwrap();
                for i in 0..len {
                    assert_eq!(out[i].to_bits(), atan2(angles[i], pos[i]).to_bits());
                }

                exp_slice(mode, &pos[..len], &mut out[..len]).unwrap();
                for i in 0..len {
                    assert_eq!(out[i].to_bits(), exp(pos[i]).to_bits());
                }

                ln_slice(mode, &pos[..len], &mut out[..len]).unwrap();
                for i in 0..len {
                    assert_eq!(out[i].to_bits(), ln(pos[i]).to_bits());
                }

                powf_slice(mode, &pos[..len], &exps[..len], &mut out[..len]).unwrap();
                for i in 0..len {
                    assert_eq!(out[i].to_bits(), powf(pos[i], exps[i]).to_bits());
                }

                sqrt_slice(mode, &pos[..len], &mut out[..len]).unwrap();
                for i in 0..len {
                    assert_eq!(out[i].to_bits(), sqrt_f32(pos[i]).to_bits());
                }

                let mut in_place = pos;
                map_f32_in_place(mode, &mut in_place[..len], 0.0, ScaleAdd(2.5, -1.25));
                for i in 0..len {
                    let expected = (pos[i] * 2.5) + (-1.25);
                    if expected.is_nan() {
                        assert!(in_place[i].is_nan());
                    } else {
                        assert_eq!(in_place[i].to_bits(), expected.to_bits());
                    }
                }
            }
        }

        // Verify SliceLengthMismatch errors leave output untouched.
        let mut short = [42.0_f32; 2];
        let mut ok_c = [42.0_f32; 3];
        assert_eq!(
            sin_cos_slice(SimdMode::Auto, &angles[..3], &mut short, &mut ok_c),
            Err(SliceLengthMismatch)
        );
        assert_eq!(short, [42.0; 2]);
        assert_eq!(
            exp_slice(SimdMode::Auto, &pos[..3], &mut short),
            Err(SliceLengthMismatch)
        );
        assert_eq!(
            atan2_slice(SimdMode::Auto, &angles[..3], &pos[..2], &mut ok_c),
            Err(SliceLengthMismatch)
        );
    }
}
