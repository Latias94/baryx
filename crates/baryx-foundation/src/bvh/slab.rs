use crate::math::{abs_f32, narrow_down_f32, narrow_up_f32};
use crate::simd::Simd4;

/// Conservative upper bound for a nonnegative ray parameter. Apply the same
/// allowance both when queuing children and after a closer leaf tightens it.
#[inline(always)]
pub(super) fn padded_limit(t: f32) -> f32 {
    t + t * (4.0 * f32::EPSILON)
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
    /// Ize (2013) robust BVH ray-box slab bound for reciprocal-based traversal.
    const EXIT_PADDING: f32 = 4.0 * f32::EPSILON;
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
