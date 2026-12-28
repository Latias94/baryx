//! Conservative limits when refining a local f32 BVH in a higher precision query frame.
use super::*;
use baryx_foundation::math::narrow_up_f32;

// Include rounding of the query, published bounds and a tied projection. The exact
// fixture test still owns the distance limit and stable shape-id tie break.
pub(super) fn projection_limit(tree: &Bvh4Tree2d, point: Vec2, distance: f32, hybrid: bool) -> f32 {
    let pad = if hybrid {
        publication_pad(tree, point)
    } else {
        0.
    };
    let limit = distance * (1. + 8. * f32::EPSILON) + 2. * pad;
    (limit * limit).next_up()
}

fn publication_pad(tree: &Bvh4Tree2d, point: Vec2) -> f32 {
    let b = tree.root_bounds();
    let scale = point.abs().max(b.min.abs()).max(b.max.abs());
    8. * f32::EPSILON * max_f32(1., max_f32(scale.x, scale.y))
}

/// A hybrid ray has an origin and fixture positions rounded independently into
/// local space. Sweep the rounding interval, then refine in fixture-relative f64.
pub(super) fn visit_hybrid_ray(
    tree: &Bvh4Tree2d,
    origin: DVec2,
    dir: Vec2,
    max_t: f64,
    filter: CollisionFilter,
    mode: baryx_foundation::simd::SimdMode,
    mut visit: impl FnMut(u32, f64) -> Option<f64>,
) {
    if tree.leaf_count() == 0 {
        return;
    }
    let p = Vec2::new(origin.x as f32, origin.y as f32);
    let pad = Vec2::splat(publication_pad(tree, p));
    let bounds = Aabb2::new(p - pad, p + pad);
    let mut limit = max_t;
    let mut refine = |id| {
        let t = visit(id, limit)?;
        if t < limit {
            limit = t;
        }
        Some(narrow_up_f32(limit))
    };
    if max_t > f64::from(f32::MAX) || !bounds.min.is_finite() || !bounds.max.is_finite() {
        // The local ray cannot represent this interval. Keep bilateral BVH pruning.
        tree.query_aabb_with(tree.root_bounds(), filter, mode, |id| {
            refine(id);
        });
    } else {
        tree.visit_aabb_sweep_closest(bounds, dir, narrow_up_f32(max_t), filter, mode, refine);
    }
}
