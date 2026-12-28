use super::*;
/// Replaces output with per-triangle patches in packed ID order. Normals follow the
/// manifold convention from the convex query towards the terrain.
pub fn collide_shape_heightfield_3d(
    a: &Shape3d,
    ta: Transform3,
    hf: &HeightField3d,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
    out: &mut Vec<(u32, Manifold3d)>,
) {
    collide_shape_grid_3d(Grid::Heights(hf), a, ta, tb, margin, mode, out)
}
/// Replaces output with per-triangle convex contact patches in packed voxel ID order.
pub fn collide_shape_voxels_3d(
    a: &Shape3d,
    ta: Transform3,
    grid: &crate::VoxelGrid3d,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
    out: &mut Vec<(u32, Manifold3d)>,
) {
    collide_shape_grid_3d(Grid::Voxels(grid), a, ta, tb, margin, mode, out)
}
fn collide_shape_grid_3d(
    grid: Grid<'_>,
    a: &Shape3d,
    ta: Transform3,
    tb: Transform3,
    margin: f32,
    mode: SimdMode,
    out: &mut Vec<(u32, Manifold3d)>,
) {
    out.clear();
    if !valid_tf(ta)
        || !valid_tf(tb)
        || !margin.is_finite()
        || margin < 0.
        || a.validate().is_err()
        || a.is_concave()
    {
        return;
    }
    let origin = ta.p;
    let (ta, tb) = relative_pair(ta, tb);
    let b = a.compute_aabb(Transform3 {
        p: local(tb, ta.p),
        q: tb.q.conjugate() * ta.q,
    });
    let pad = Vec3::splat(margin);
    let bounds = Aabb3::new(b.min - pad, b.max + pad);
    let back_face_mode = match grid {
        Grid::Heights(h) => h.back_face_mode(),
        Grid::Voxels(v) => v.back_face_mode(),
    };
    let patch = |f: SurfaceTriangle| {
        let m = triangle_patch_with_options(
            a.baked(),
            ta,
            f,
            tb,
            margin,
            mode,
            back_face_mode,
            None,
            0.0,
            None,
        );
        if m.point_count > 0 {
            out.push((f.id, m.translated(origin)))
        }
    };
    match grid {
        Grid::Heights(h) => h.visit(bounds, mode, patch),
        Grid::Voxels(v) => v.visit(bounds, mode, patch),
    }
    out.sort_unstable_by_key(|p| p.0);
}
