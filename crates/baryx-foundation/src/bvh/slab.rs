use crate::math::{Aabb3, Vec3, abs_f32, narrow_down_f32, narrow_up_f32};
use crate::simd::Simd4;

/// Ize (2013) robust BVH ray-box slab bound for reciprocal-based traversal.
const EXIT_PADDING: f32 = 4.0 * f32::EPSILON;

/// Conservative upper bound for a nonnegative ray parameter. Apply the same
/// allowance both when queuing children and after a closer leaf tightens it.
#[inline(always)]
pub(super) fn padded_limit(t: f32) -> f32 {
    let padding = crate::math::max_f32(t * EXIT_PADDING, f32::from_bits(1));
    if t >= f32::MAX - padding {
        f32::MAX
    } else {
        t + padding
    }
}

/// Directed-rounded division bounds `(lo, hi)` for exact `(num_hi + num_lo) / d`.
/// When `num_hi + num_lo` is an exact two-term difference, guarantees
/// `lo <= (num_hi + num_lo) / d <= hi` without over-padding exact quotients.
#[inline]
fn exact_div_bounds(num_hi: f64, num_lo: f64, d: f64) -> (f64, f64) {
    let (nh, nl, den) = if d > 0. {
        (num_hi, num_lo, d)
    } else {
        (-num_hi, -num_lo, -d)
    };
    let q = nh / den;
    if !q.is_finite() {
        return (q, q);
    }
    let (p, e) = crate::math::two_prod_f64(q, den);
    if !p.is_finite() {
        return (q.next_down(), q.next_up());
    }
    let rem = crate::math::compensated_sum4_f64(nh, nl, -p, -e);
    if rem < 0. {
        (q.next_down(), q)
    } else if rem > 0. {
        (q, q.next_up())
    } else {
        (q, q)
    }
}

/// Intersect a point or box sweep before narrowing. Only the root interval is
/// padded for relocation. Leaf entries preserve rounded-to-nearest `f64` times
/// when the interval is non-empty, and verify exact directed-rounded EFT bounds
/// on near-grazing misses so exact diagonal point leaves are never dropped.
pub(super) fn ray_interval<const N: usize>(
    origin: [(f64, f64); N],
    dir: [f64; N],
    bounds: [(f32, f32); N],
    max_t: f64,
    pad: f64,
) -> Option<(f64, f64)> {
    let mut enter = 0.;
    let mut exit = max_t;
    for i in 0..N {
        let (lower, upper) = origin[i];
        let min = f64::from(bounds[i].0) - pad;
        let max = f64::from(bounds[i].1) + pad;
        if dir[i] == 0. {
            if upper < min || lower > max {
                return None;
            }
            continue;
        }
        let (near, far) = if dir[i] > 0. {
            (min - upper, max - lower)
        } else {
            (max - lower, min - upper)
        };
        let mut lo = near / dir[i];
        let mut hi = far / dir[i];
        if pad > 0. {
            lo = lo.next_down();
            hi = hi.next_up();
        }
        enter = crate::math::max_f64(enter, lo);
        exit = crate::math::min_f64(exit, hi);
    }
    if enter <= exit {
        return Some((crate::math::canonicalize_zero_f64(enter), exit));
    }
    if pad > 0. {
        return None;
    }
    // Only invoke exact two_diff + directed-division EFT on genuine grazing
    // misses within f64 rounding noise, never on ordinary separated leaves.
    let grazing_tol = 32.0 * f64::EPSILON * (enter.abs() + exit.abs() + 1.0);
    if enter - exit > grazing_tol {
        return None;
    }
    // Cold grazing-boundary verification with exact two_diff + directed division.
    let mut exact_enter = 0.;
    let mut exact_exit = max_t;
    for i in 0..N {
        let (lower, upper) = origin[i];
        let min = f64::from(bounds[i].0);
        let max = f64::from(bounds[i].1);
        if dir[i] == 0. {
            if upper < min || lower > max {
                return None;
            }
            continue;
        }
        let ((nh, nl), (fh, fl)) = if dir[i] > 0. {
            (
                crate::math::two_diff_f64(min, upper),
                crate::math::two_diff_f64(max, lower),
            )
        } else {
            (
                crate::math::two_diff_f64(max, lower),
                crate::math::two_diff_f64(min, upper),
            )
        };
        let (lo, _) = exact_div_bounds(nh, nl, dir[i]);
        let (_, hi) = exact_div_bounds(fh, fl, dir[i]);
        exact_enter = crate::math::max_f64(exact_enter, lo);
        exact_exit = crate::math::min_f64(exact_exit, hi);
        if exact_enter > exact_exit {
            return None;
        }
    }
    Some((crate::math::canonicalize_zero_f64(exact_enter), exact_exit))
}

/// Intersect a ray against `bounds` directly relative to `base` (`p(base) = origin + dir * base`)
/// so large `origin` and `dir * base` cancel before division, preserving local precision even at
/// extreme world coordinates (`|origin| ~ 1e20`).
pub(super) fn ray_interval_from_base<const N: usize>(
    origin: [(f64, f64); N],
    dir: [f64; N],
    base: f64,
    bounds: [(f32, f32); N],
    max_t: f64,
) -> Option<(f64, f64)> {
    let mut enter = 0.;
    let mut exit = crate::math::max_f64(0., max_t - base);
    for i in 0..N {
        let (lower, upper) = origin[i];
        let min = f64::from(bounds[i].0);
        let max = f64::from(bounds[i].1);
        if dir[i] == 0. {
            if upper < min || lower > max {
                return None;
            }
            continue;
        }
        let (p, e) = crate::math::two_prod_f64(dir[i], base);
        let (near_num, far_num) = if dir[i] > 0. {
            (
                crate::math::compensated_sum4_f64(min, -upper, -p, -e),
                crate::math::compensated_sum4_f64(max, -lower, -p, -e),
            )
        } else {
            (
                crate::math::compensated_sum4_f64(max, -lower, -p, -e),
                crate::math::compensated_sum4_f64(min, -upper, -p, -e),
            )
        };
        let (lo, _) = exact_div_bounds(near_num, 0., dir[i]);
        let (_, hi) = exact_div_bounds(far_num, 0., dir[i]);
        enter = crate::math::max_f64(enter, lo);
        exit = crate::math::min_f64(exit, hi);
        if enter > exit {
            return None;
        }
    }
    Some((crate::math::canonicalize_zero_f64(enter), exit))
}

/// The original query bound has already been applied in f64.
pub(super) fn within_clip<const ROUNDED_HITS: bool>(entry: f64, clip: f32) -> bool {
    if ROUNDED_HITS {
        entry as f32 <= clip
    } else {
        entry <= f64::from(clip)
    }
}

/// A span outside the callback domain requires per-leaf relocation for a moving ray.
pub(super) fn local_limit(enter: f64, exit: f64, max_t: f64, pad: f64) -> f32 {
    let span = crate::math::min_f64(max_t - enter, (exit - enter) + pad);
    narrow_up_f32(span)
}

/// Evaluate the point and its envelope at exactly the same (already adjusted) time.
pub(super) fn rebase_axis(origin: f64, dir: f64, start: f64) -> (f32, f32, f32) {
    use crate::math::{IntervalF64, compensated_sum3_f64, two_prod_f64};
    if dir == 0. || start == 0. {
        return (
            origin as f32,
            narrow_down_f32(origin),
            narrow_up_f32(origin),
        );
    }
    let (p, e) = two_prod_f64(dir, start);
    let center = compensated_sum3_f64(origin, p, e);
    let (lo, hi) = IntervalF64::exact(origin)
        .add(IntervalF64::exact(dir).mul(IntervalF64::exact(start)))
        .to_f32_bounds();
    (center as f32, lo, hi)
}

/// Compare global hits before tie keys, retaining distances smaller than one
/// ULP of a distant base. Only the public result rounds away the residual.
#[derive(Default)]
pub(super) struct RebasedBest(Option<(f64, f64, u64, u32)>);

impl RebasedBest {
    pub(super) fn record(
        &mut self,
        base: f64,
        hit: Option<f32>,
        limit: f32,
        max_t: f64,
        tie_key: u64,
        leaf_id: u32,
    ) -> super::VisitControl {
        if let Some(t) = hit
            && t >= 0.
            && t <= limit
        {
            let (global, residual) = crate::math::two_sum_f64(base, f64::from(t));
            let candidate = (global, residual, tie_key, leaf_id);
            if global <= max_t && self.0.is_none_or(|prev| candidate < prev) {
                self.0 = Some(candidate);
                return super::VisitControl::Clip(t);
            }
        }
        super::VisitControl::Continue
    }

    pub(super) fn finish(self) -> Option<(f64, u64, u32)> {
        self.0
            .map(|(t, _, key, id)| (crate::math::canonicalize_zero_f64(t), key, id))
    }
}

/// Keep the traversal and clip in global time when one f32 interval cannot
/// cover the chunk. A candidate's exact entry becomes its own local zero; if a
/// single leaf still spans more than `f32::MAX` in parameter space, step across
/// `[entry, min(exit, clip)]` in bounded `f32::MAX` segments.
#[cold]
pub(super) fn visit_wide<const N: usize>(
    origin: [(f64, f64); N],
    dir: [f64; N],
    start: f64,
    mut clip: f64,
    child: impl Fn(usize, usize) -> Option<(u32, [(f32, f32); N])>,
    mut visit: impl FnMut(usize, [f32; N], f32, f64) -> super::VisitControl,
) -> f64 {
    use super::{CHILD_INDEX_MASK, IS_LEAF_BIT, TraversalStack, VisitControl};
    use crate::math::{clamp_f32, min_f32, min_f64};
    const MAX_LEAF_SEGMENTS: usize = 1024;
    let root = (0u32, 0., clip, [(0., 0.); N]);
    let mut stack = TraversalStack::filled(root);
    stack.push(root);
    let mut base = start;
    while let Some((id, entry, exit, bounds)) = stack.pop() {
        if entry > clip {
            continue;
        }
        let index = (id & CHILD_INDEX_MASK) as usize;
        if id & IS_LEAF_BIT != 0 {
            let mut seg_start = entry;
            for _ in 0..MAX_LEAF_SEGMENTS {
                let seg_end = min_f64(exit, clip);
                if seg_start > seg_end {
                    break;
                }
                // Division to obtain entry can put the point just outside a face.
                let point = core::array::from_fn(|i| {
                    let (lo, hi) = bounds[i];
                    clamp_f32(rebase_axis(origin[i].0, dir[i], seg_start).0, lo, hi)
                });
                let limit = min_f32(narrow_up_f32(clip - seg_start), f32::MAX);
                match visit(index, point, limit, seg_start) {
                    VisitControl::Stop => return seg_start,
                    VisitControl::Clip(t)
                        if t >= 0. && t <= limit && seg_start + f64::from(t) <= clip =>
                    {
                        base = seg_start;
                        clip = seg_start + f64::from(t);
                        break;
                    }
                    _ => {}
                }
                if seg_end - seg_start <= f64::from(f32::MAX) {
                    break;
                }
                let next = seg_start + f64::from(f32::MAX);
                if !next.is_finite() || next <= seg_start {
                    break;
                }
                seg_start = next;
            }
        } else {
            let first = stack.len;
            for slot in 0..4 {
                if let Some((id, bounds)) = child(index, slot)
                    && let Some((t, t_exit)) = ray_interval(origin, dir, bounds, clip, 0.)
                {
                    stack.insert(first, (id, t, t_exit, bounds), |a, b| a.1 >= b.1);
                }
            }
        }
    }
    base
}

/// Make the remaining interval exactly representable at a distant endpoint.
/// Moving the start back keeps the rounded local origin and the clip consistent.
pub(super) fn rebase_start(enter: f64, max_t: f64) -> f64 {
    let remaining = crate::math::narrow_up_f32(max_t - enter);
    // Never move the rebase away from the chunk when the clip is far beyond it.
    if remaining.is_finite() && max_t - f64::from(remaining) >= enter - 1.0e-3 {
        crate::math::max_f64(
            0.,
            crate::math::min_f64(enter, max_t - f64::from(remaining)),
        )
    } else {
        enter
    }
}

/// Treat a ray as a point sweep so all traversal paths share the same
/// parallel test, overflow handling and outward rounding.
#[derive(Copy, Clone)]
pub(super) struct PreparedAxis<S: Simd4> {
    query: (f32, f32),
    dir: f32,
    lo: S::F32s,
    hi: S::F32s,
    inv: S::F32s,
    wide: bool,
}

impl<S: Simd4> PreparedAxis<S> {
    #[inline(always)]
    pub(super) fn is_wide(&self) -> bool {
        self.wide
    }

    #[inline(always)]
    pub(super) fn set_wide(&mut self) {
        self.wide = true;
    }

    #[inline(always)]
    pub(super) fn new(s: S, query: (f32, f32), dir: f32, root: (f32, f32), max_t: f32) -> Self {
        let (lo, hi) = query;
        let inv = if dir == 0.0 { 0.0 } else { 1.0 / dir };
        // The root extrema bound every child displacement, including the
        // Minkowski expansion. Avoid even forming 0 * infinity in SIMD.
        // A purely parallel axis (`dir == 0.0`) takes the exact overlap branch
        // and never uses reciprocals, so it must never force other normal axes
        // onto the cold scalar `wide_slab` path.
        let wide = dir != 0.0
            && (abs_f32(dir) <= 1.0e-20
                || max_t >= 1.0e20
                || !inv.is_normal()
                || !((root.0 - hi) * inv).is_finite()
                || !((root.1 - lo) * inv).is_finite());
        Self {
            query,
            dir,
            lo: s.splat_f32(lo),
            hi: s.splat_f32(hi),
            inv: s.splat_f32(inv),
            wide,
        }
    }

    #[inline(always)]
    pub(super) fn slab(
        self,
        s: S,
        min: S::F32s,
        max: S::F32s,
        interval: (S::F32s, S::F32s),
    ) -> (S::F32s, S::F32s, S::Mask) {
        let (enter, exit) = interval;
        if self.dir == 0.0 {
            return (
                enter,
                exit,
                s.mask_and(s.cmp_le(min, self.hi), s.cmp_le(self.lo, max)),
            );
        }
        let valid = s.cmp_le(min, max);
        let (near, far) = if self.wide {
            self.wide_slab(s, min, max, s.bitmask(valid))
        } else {
            let a = s.mul(s.sub(min, self.hi), self.inv);
            let b = s.mul(s.sub(max, self.lo), self.inv);
            let (near, far) = if self.dir > 0.0 { (a, b) } else { (b, a) };
            (
                near,
                s.add(
                    far,
                    s.max(
                        s.mul(s.abs(far), s.splat_f32(EXIT_PADDING)),
                        s.splat_f32(f32::from_bits(1)),
                    ),
                ),
            )
        };
        (s.max(enter, near), s.min(exit, far), valid)
    }

    #[cold]
    fn wide_slab(self, s: S, min: S::F32s, max: S::F32s, mut mask: u32) -> (S::F32s, S::F32s) {
        let mut mins = [0.0; 4];
        let mut maxs = [0.0; 4];
        s.store_f32s(min, &mut mins);
        s.store_f32s(max, &mut maxs);
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            (mins[i], maxs[i]) = wide_interval(self.query, self.dir, mins[i], maxs[i]);
        }
        (s.load_f32s(&mins), s.load_f32s(&maxs))
    }
}

pub(super) fn wide_interval((lo, hi): (f32, f32), dir: f32, min: f32, max: f32) -> (f32, f32) {
    let a = (f64::from(min) - f64::from(hi)) / f64::from(dir);
    let b = (f64::from(max) - f64::from(lo)) / f64::from(dir);
    let (near, far) = if dir > 0.0 { (a, b) } else { (b, a) };
    (narrow_down_f32(near), narrow_up_f32(far))
}

#[derive(Copy, Clone)]
pub(super) struct PreparedSweep3d<S: Simd4> {
    pub(super) x: PreparedAxis<S>,
    pub(super) y: PreparedAxis<S>,
    pub(super) z: PreparedAxis<S>,
    pub(super) zero_u: S::U32s,
    pub(super) zero_f: S::F32s,
}
impl<S: Simd4> PreparedSweep3d<S> {
    #[inline(always)]
    pub(super) fn new(s: S, q: Aabb3, d: Vec3, root: Aabb3, max_t: f32) -> Self {
        let mut x = PreparedAxis::new(s, (q.min.x, q.max.x), d.x, (root.min.x, root.max.x), max_t);
        let mut y = PreparedAxis::new(s, (q.min.y, q.max.y), d.y, (root.min.y, root.max.y), max_t);
        let mut z = PreparedAxis::new(s, (q.min.z, q.max.z), d.z, (root.min.z, root.max.z), max_t);
        // Never mix fast reciprocal rounding on one axis with unpadded wide_interval
        // bounds on another; promote all axes together on cold wide rays.
        if x.is_wide() || y.is_wide() || z.is_wide() {
            x.set_wide();
            y.set_wide();
            z.set_wide();
        }
        Self {
            x,
            y,
            z,
            zero_u: s.splat_u32(0),
            zero_f: s.splat_f32(0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebased_comparison_retains_distances_below_a_global_ulp() {
        let mut best = RebasedBest::default();
        let base = (1u64 << 54) as f64;
        best.record(base, Some(1.), 2., base + 4., 1, 3);
        best.record(base, Some(0.5), 1., base + 4., 999, 2);
        assert_eq!(best.finish(), Some((base, 999, 2)));
    }

    #[test]
    fn padding_saturates_without_infinite_clips() {
        for t in [f32::MAX, f32::MAX.next_down(), f32::MAX * 0.5] {
            assert!(padded_limit(t).is_finite() && padded_limit(t) >= t);
        }
        assert_eq!(padded_limit(f32::MAX), f32::MAX);
    }

    #[test]
    fn subnormal_reciprocals_select_wide_slabs_for_both_signs() {
        let s = crate::simd::Scalar4Token;
        for dir in [3e38f32, -3e38] {
            assert!((1. / dir).is_subnormal());
            assert!(PreparedAxis::new(s, (0., 0.), dir, (-1., 1.), 1.).wide);
        }
        assert!(!PreparedAxis::new(s, (0., 0.), 25., (-1., 1.), 1.).wide);
    }

    #[test]
    fn parallel_zero_axis_never_promotes_normal_axes_to_wide_slab() {
        let s = crate::simd::Scalar4Token;
        let q = Aabb3::new(Vec3::ZERO, Vec3::ZERO);
        let root = Aabb3::new(Vec3::splat(-100.), Vec3::splat(100.));
        for dir in [-Vec3::Y, Vec3::X, Vec3::Z, Vec3::new(1., 0., -1.)] {
            let sweep = PreparedSweep3d::new(s, q, dir, root, 10.0);
            assert!(
                !sweep.x.is_wide() && !sweep.y.is_wide() && !sweep.z.is_wide(),
                "parallel axis in {dir:?} must not force normal axes to wide_slab"
            );
        }
        // Genuine mixed normal + subnormal-reciprocal ray still promotes all axes together.
        let mixed = PreparedSweep3d::new(s, q, Vec3::new(1., 3e38, 0.), root, 10.0);
        assert!(mixed.x.is_wide() && mixed.y.is_wide());
    }

    #[test]
    fn adjusted_start_encloses_the_exact_product_after_cancellation() {
        let end = 1e8;
        let t = rebase_start(1e8_f64.next_down(), end);
        for d in [3., 7.] {
            let exact = (t - end) * d;
            let (center, lo, hi) = rebase_axis(-d * end, d, t);
            assert_eq!(center, exact as f32);
            assert!(f64::from(lo) <= exact && exact <= f64::from(hi));
        }
    }

    #[test]
    fn exit_padding_survives_subnormal_parameters() {
        let unit = f32::from_bits(1);
        assert!(padded_limit(unit) > unit);
    }

    #[test]
    fn overflowing_reciprocal_still_bounds_entry_in_both_directions() {
        let dir = f32::from_bits(1);
        for (d, lo, hi) in [(dir, dir, 2.0 * dir), (-dir, -2.0 * dir, -dir)] {
            let (entry, exit) = wide_interval((0.0, 0.0), d, lo, hi);
            assert_eq!((entry, exit), (1.0, 2.0));
        }
    }
}
