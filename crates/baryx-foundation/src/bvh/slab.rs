use crate::math::{Aabb3, Vec3, abs_f32, narrow_down_f32, narrow_up_f32};
use crate::simd::Simd4;

/// Ize (2013) robust BVH ray-box slab bound for reciprocal-based traversal.
const EXIT_PADDING: f32 = 4.0 * f32::EPSILON;

/// Conservative upper bound for a nonnegative ray parameter. Apply the same
/// allowance both when queuing children and after a closer leaf tightens it.
#[inline(always)]
pub(super) fn padded_limit(t: f32) -> f32 {
    t + t * EXIT_PADDING
}

/// Precomputed per-ray slab invariants hoisted outside the BVH traversal loop.
#[derive(Copy, Clone)]
pub(super) struct PreparedRayAxis<S: Simd4> {
    orig: f32,
    dir: f32,
    vo: S::F32s,
    inv: S::F32s,
    parallel: bool,
    safe_finite: bool,
}

impl<S: Simd4> PreparedRayAxis<S> {
    #[inline(always)]
    fn new(s: S, orig: f32, dir: f32, root_min: f32, root_max: f32) -> Self {
        let parallel = abs_f32(dir) <= 1.0e-20;
        let inv = if parallel { 0.0 } else { 1.0 / dir };
        let safe_finite =
            root_min <= root_max && (root_min - orig).is_finite() && (root_max - orig).is_finite();
        Self {
            orig,
            dir,
            vo: s.splat_f32(orig),
            inv: s.splat_f32(inv),
            parallel,
            safe_finite,
        }
    }

    #[inline(always)]
    pub(super) fn slab(
        self,
        s: S,
        bmin: S::F32s,
        bmax: S::F32s,
        interval: (S::F32s, S::F32s),
        constants: (S::F32s, S::F32s),
    ) -> (S::F32s, S::F32s, S::Mask) {
        let (t_enter, t_exit) = interval;
        let (pad, inf) = constants;
        if self.parallel {
            let inside = s.mask_and(s.cmp_le(bmin, self.vo), s.cmp_le(self.vo, bmax));
            return (t_enter, t_exit, inside);
        }

        let valid = s.cmp_le(bmin, bmax);
        let delta_min = s.sub(bmin, self.vo);
        let delta_max = s.sub(bmax, self.vo);
        let t0 = s.mul(delta_min, self.inv);
        let t1 = s.mul(delta_max, self.inv);
        let tmin = s.min(t0, t1);
        let tmax = s.max(t0, t1);
        let hi_adj = s.add(tmax, s.mul(s.abs(tmax), pad));

        if self.safe_finite {
            return (s.max(t_enter, tmin), s.min(t_exit, hi_adj), valid);
        }

        let finite = s.mask_and(
            s.cmp_lt(s.abs(delta_min), inf),
            s.cmp_lt(s.abs(delta_max), inf),
        );
        let overflow = s.bitmask(s.mask_and(valid, s.mask_not(finite)));
        if overflow == 0 {
            return (s.max(t_enter, tmin), s.min(t_exit, hi_adj), valid);
        }

        let mut mins = [0.0; 4];
        let mut maxs = [0.0; 4];
        let mut entries = [0.0; 4];
        let mut exits = [0.0; 4];
        s.store_f32s(bmin, &mut mins);
        s.store_f32s(bmax, &mut maxs);
        s.store_f32s(tmin, &mut entries);
        s.store_f32s(hi_adj, &mut exits);
        repair_overflowing_slabs(
            self.orig,
            self.dir,
            overflow,
            &mins,
            &maxs,
            &mut entries,
            &mut exits,
        );
        (
            s.max(t_enter, s.load_f32s(&entries)),
            s.min(t_exit, s.load_f32s(&exits)),
            valid,
        )
    }
}

/// Precomputed 3D ray slab state for zero-division BVH4 traversal.
#[derive(Copy, Clone)]
pub(super) struct PreparedRay3d<S: Simd4> {
    pub(super) x: PreparedRayAxis<S>,
    pub(super) y: PreparedRayAxis<S>,
    pub(super) z: PreparedRayAxis<S>,
    pub(super) zero_u: S::U32s,
    pub(super) zero_f: S::F32s,
    pub(super) pad: S::F32s,
    pub(super) inf: S::F32s,
}

impl<S: Simd4> PreparedRay3d<S> {
    #[inline(always)]
    pub(super) fn new(s: S, origin: Vec3, dir: Vec3, root_bounds: Aabb3) -> Self {
        Self {
            x: PreparedRayAxis::new(s, origin.x, dir.x, root_bounds.min.x, root_bounds.max.x),
            y: PreparedRayAxis::new(s, origin.y, dir.y, root_bounds.min.y, root_bounds.max.y),
            z: PreparedRayAxis::new(s, origin.z, dir.z, root_bounds.min.z, root_bounds.max.z),
            zero_u: s.splat_u32(0),
            zero_f: s.splat_f32(0.0),
            pad: s.splat_f32(EXIT_PADDING),
            inf: s.splat_f32(f32::INFINITY),
        }
    }
}

#[inline(always)]
pub(super) fn ray_axis_slab<S: Simd4>(
    s: S,
    orig: f32,
    dir: f32,
    bmin: S::F32s,
    bmax: S::F32s,
) -> (S::F32s, S::F32s, S::Mask) {
    let vo = s.splat_f32(orig);
    let inf = s.splat_f32(f32::INFINITY);
    if abs_f32(dir) <= 1.0e-20 {
        let inside = s.mask_and(s.cmp_le(bmin, vo), s.cmp_le(vo, bmax));
        return (s.splat_f32(f32::NEG_INFINITY), inf, inside);
    }

    let valid = s.cmp_le(bmin, bmax);
    let delta_min = s.sub(bmin, vo);
    let delta_max = s.sub(bmax, vo);
    let inv = s.splat_f32(1.0 / dir);
    let t0 = s.mul(delta_min, inv);
    let t1 = s.mul(delta_max, inv);
    let tmin = s.min(t0, t1);
    let tmax = s.max(t0, t1);
    let hi_adj = s.add(tmax, s.mul(s.abs(tmax), s.splat_f32(EXIT_PADDING)));

    let finite = s.mask_and(
        s.cmp_lt(s.abs(delta_min), inf),
        s.cmp_lt(s.abs(delta_max), inf),
    );
    let overflow = s.bitmask(s.mask_and(valid, s.mask_not(finite)));
    if overflow == 0 {
        return (tmin, hi_adj, valid);
    }

    let mut mins = [0.0; 4];
    let mut maxs = [0.0; 4];
    let mut entries = [0.0; 4];
    let mut exits = [0.0; 4];
    s.store_f32s(bmin, &mut mins);
    s.store_f32s(bmax, &mut maxs);
    s.store_f32s(tmin, &mut entries);
    s.store_f32s(hi_adj, &mut exits);
    repair_overflowing_slabs(orig, dir, overflow, &mins, &maxs, &mut entries, &mut exits);
    (s.load_f32s(&entries), s.load_f32s(&exits), valid)
}

#[cold]
fn repair_overflowing_slabs(
    orig: f32,
    dir: f32,
    mut mask: u32,
    mins: &[f32; 4],
    maxs: &[f32; 4],
    entries: &mut [f32; 4],
    exits: &mut [f32; 4],
) {
    let orig = f64::from(orig);
    let dir = f64::from(dir);
    let (near, far) = if dir > 0.0 {
        (mins, maxs)
    } else {
        (maxs, mins)
    };
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        entries[lane] = narrow_down_f32((f64::from(near[lane]) - orig) / dir);
        exits[lane] = narrow_up_f32((f64::from(far[lane]) - orig) / dir);
    }
}
