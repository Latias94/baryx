use crate::math::{Aabb3, Vec3, abs_f32, narrow_down_f32, narrow_up_f32};
use crate::simd::Simd4;

/// Ize (2013) robust BVH ray-box slab bound for reciprocal-based traversal.
const EXIT_PADDING: f32 = 4.0 * f32::EPSILON;

/// Conservative upper bound for a nonnegative ray parameter. Apply the same
/// allowance both when queuing children and after a closer leaf tightens it.
#[inline(always)]
pub(super) fn padded_limit(t: f32) -> f32 {
    t + crate::math::max_f32(t * EXIT_PADDING, f32::from_bits(1))
}

/// Intersect a point or box sweep before narrowing. Only the root interval is
/// padded for relocation. Leaf entries use the closed, unpadded global clip.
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
        if enter > exit {
            return None;
        }
    }
    Some((enter, exit))
}

/// Preserve exact ties when the callback clips to a rounded-down slab entry.
/// Explicit clips and the original ray bound never get rounding slack.
pub(super) fn visit_entry(
    clip: &mut f64,
    entry: f64,
    estimate: f32,
    visit: impl FnOnce(f32) -> super::VisitControl,
) -> super::VisitControl {
    // Preserve outward-rounded wide slabs. A reciprocal product can also
    // overshoot the nearest f32 entry, even at an exact endpoint.
    let local = crate::math::min_f32(estimate, entry as f32);
    let control = visit(local);
    if let super::VisitControl::Clip(t) = control
        && t >= 0.
    {
        let mut bound = f64::from(t);
        if t == local {
            bound = crate::math::max_f64(bound, entry);
        }
        *clip = crate::math::min_f64(*clip, bound);
    }
    control
}

/// Keep the local callback range finite even for stationary rays whose
/// global clip exceeds f32::MAX. The original f64 interval gates each leaf.
pub(super) fn local_limit(enter: f64, exit: f64, max_t: f64, pad: f64) -> f32 {
    let span = crate::math::min_f64(max_t - enter, (exit - enter) + pad);
    crate::math::min_f32(narrow_up_f32(span), f32::MAX)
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
    pub(super) fn new(s: S, query: (f32, f32), dir: f32, root: (f32, f32), max_t: f32) -> Self {
        let (lo, hi) = query;
        let inv = if dir == 0.0 { 0.0 } else { 1.0 / dir };
        // The root extrema bound every child displacement, including the
        // Minkowski expansion. Avoid even forming 0 * infinity in SIMD.
        let wide = abs_f32(dir) <= 1.0e-20
            || max_t >= 1.0e20
            || !inv.is_finite()
            || !((root.0 - hi) * inv).is_finite()
            || !((root.1 - lo) * inv).is_finite();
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
        Self {
            x: PreparedAxis::new(s, (q.min.x, q.max.x), d.x, (root.min.x, root.max.x), max_t),
            y: PreparedAxis::new(s, (q.min.y, q.max.y), d.y, (root.min.y, root.max.y), max_t),
            z: PreparedAxis::new(s, (q.min.z, q.max.z), d.z, (root.min.z, root.max.z), max_t),
            zero_u: s.splat_u32(0),
            zero_f: s.splat_f32(0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
