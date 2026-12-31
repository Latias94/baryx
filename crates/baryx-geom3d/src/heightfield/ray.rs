use super::*;
/// Two-sided ray test bounded by both ray.max_t and max_t. Ties use the packed ID.
pub fn raycast_heightfield_3d(
    hf: &HeightField3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
) -> Option<ShapeRayHit3d> {
    raycast_heightfield_3d_with_options(hf, tf, ray, max_t, RayCastOptions3d::default())
}
/// Raycast against a heightfield honoring `options.back_face_mode`.
pub fn raycast_heightfield_3d_with_options(
    hf: &HeightField3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
    options: RayCastOptions3d,
) -> Option<ShapeRayHit3d> {
    raycast_grid_3d(
        Grid::Heights(hf),
        tf,
        ray,
        max_t,
        options.back_face_mode,
        SimdMode::Auto,
    )
    .map(|(h, _)| h)
}
/// Two-sided raycast against exposed faces. Equal times prefer the lowest packed ID.
pub fn raycast_voxels_3d(
    grid: &crate::VoxelGrid3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
) -> Option<ShapeRayHit3d> {
    raycast_voxels_3d_with_options(grid, tf, ray, max_t, RayCastOptions3d::default())
}
/// Raycast against exposed voxel faces honoring `options.back_face_mode`.
pub fn raycast_voxels_3d_with_options(
    grid: &crate::VoxelGrid3d,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
    options: RayCastOptions3d,
) -> Option<ShapeRayHit3d> {
    raycast_grid_3d(
        Grid::Voxels(grid),
        tf,
        ray,
        max_t,
        options.back_face_mode,
        SimdMode::Auto,
    )
    .map(|(h, _)| h)
}
pub(crate) fn raycast_grid_3d(
    grid: Grid<'_>,
    tf: Transform3,
    ray: Ray3d,
    max_t: f32,
    back_face_mode: BackFaceMode,
    mode: SimdMode,
) -> Option<(ShapeRayHit3d, f64)> {
    if !valid_tf(tf)
        || !ray.origin.is_finite()
        || !ray.dir.is_finite()
        || !ray.max_t.is_finite()
        || !max_t.is_finite()
    {
        return None;
    }
    if let Grid::Voxels(v) = grid
        && !v.has_exposed_surface()
    {
        return None;
    }
    let max_t = min_f32(ray.max_t, max_t);
    let limit = f64::from(max_t);
    let mut best: Option<(f64, u32, Vec3, bool)> = None;
    visit_ray(
        RaySurface::Grid(grid),
        tf,
        wide(ray.origin),
        ray.dir,
        limit,
        back_face_mode,
        mode,
        |t, n, id, back| {
            if best.is_none_or(|(old, i, _, _)| (t, id) < (old, i)) {
                best = Some((t, id, n, back));
            }
            true
        },
    );
    let (time, id, n, back_face) = best?;

    Some((
        ShapeRayHit3d {
            t: min_f32(time as f32, max_t) + 0.,
            normal: n,
            point: narrow(wide(ray.origin) + (wide(ray.dir) * time)),
            subshape_id: id,
            triangle_index: Some(id),
            back_face,
        },
        time,
    ))
}
/// Visit each intersected mesh or grid primitive without narrowing the ray origin or time.
pub fn visit_surface_ray_3d(
    shape: &Shape3d,
    tf: Transform3,
    origin: DVec3,
    dir: Vec3,
    limit: f64,
    mut emit: impl FnMut(f64, Vec3, u32),
) {
    visit_surface_ray_3d_with_mode(
        shape,
        tf,
        origin,
        dir,
        limit,
        BackFaceMode::CollideWithBackFaces,
        |t, n, id, _| emit(t, n, id),
    );
}
/// Visit each intersected mesh or grid primitive honoring `back_face_mode` and reporting `back_face`.
pub fn visit_surface_ray_3d_with_mode(
    shape: &Shape3d,
    tf: Transform3,
    origin: DVec3,
    dir: Vec3,
    limit: f64,
    back_face_mode: BackFaceMode,
    emit: impl FnMut(f64, Vec3, u32, bool),
) {
    visit_surface_ray_3d_with_simd_mode(
        shape,
        tf,
        origin,
        dir,
        limit,
        back_face_mode,
        SimdMode::Auto,
        emit,
    );
}
/// Visit each intersected mesh or grid primitive honoring `back_face_mode` and explicit `simd_mode`.
#[allow(clippy::too_many_arguments)]
pub fn visit_surface_ray_3d_with_simd_mode(
    shape: &Shape3d,
    tf: Transform3,
    origin: DVec3,
    dir: Vec3,
    limit: f64,
    back_face_mode: BackFaceMode,
    simd_mode: SimdMode,
    emit: impl FnMut(f64, Vec3, u32, bool),
) {
    let mut emit = emit;
    let emit = |t, n, id, b| {
        emit(t, n, id, b);
        false
    };
    match shape.baked() {
        Shape3d::TriMesh(m) => visit_ray(
            RaySurface::Mesh(m),
            tf,
            origin,
            dir,
            limit,
            back_face_mode,
            simd_mode,
            emit,
        ),
        Shape3d::HeightField(h) => visit_ray(
            RaySurface::Grid(Grid::Heights(h)),
            tf,
            origin,
            dir,
            limit,
            back_face_mode,
            simd_mode,
            emit,
        ),
        Shape3d::Voxels(v) => visit_ray(
            RaySurface::Grid(Grid::Voxels(v)),
            tf,
            origin,
            dir,
            limit,
            back_face_mode,
            simd_mode,
            emit,
        ),
        _ => {}
    }
}
enum RaySurface<'a> {
    Mesh(&'a crate::TriMesh3d),
    Grid(Grid<'a>),
}
#[allow(clippy::too_many_arguments)]
fn visit_ray(
    surface: RaySurface<'_>,
    tf: Transform3,
    o: DVec3,
    d: Vec3,
    limit: f64,
    back_face_mode: BackFaceMode,
    mode: SimdMode,
    mut emit: impl FnMut(f64, Vec3, u32, bool) -> bool,
) {
    if !valid_tf(tf) || !o.is_finite() || !d.is_finite() || !limit.is_finite() || limit < 0. {
        return;
    }
    let inv = tf.q.conjugate();
    let origin = rotate(inv, o - wide(tf.p));
    let dir = rotate(inv, wide(d));
    if dir == DVec3::ZERO {
        return;
    }
    let local = crate::precision::TriangleRay::new(origin, dir, limit);
    use crate::picking::{RayTree, walk_ray};
    let tree = match surface {
        RaySurface::Mesh(m) => RayTree::Mesh(m),
        RaySurface::Grid(ref grid) => {
            let b = match grid {
                Grid::Heights(h) => &h.blocks,
                Grid::Voxels(v) => v.blocks(),
            };
            RayTree::Full(b.nodes(), b.leaves(), CollisionFilter::ALL)
        }
    };
    walk_ray(tree, origin, dir, limit, mode, |id, bound| {
        let mut test = |f: SurfaceTriangle| {
            let Some(t) = local.triangle(f.vertices) else {
                return;
            };
            if t > *bound {
                return;
            }
            let back = wide(f.normal).dot(dir) > 0.;
            if back && back_face_mode == BackFaceMode::IgnoreBackFaces {
                return;
            }
            let n = if back { -f.normal } else { f.normal };
            if emit(t, unit_or(tf.q.rotate(n), Vec3::Y), f.id, back) {
                *bound = t;
            }
        };
        match surface {
            RaySurface::Mesh(m) => test(m.surface_face(id)),
            RaySurface::Grid(Grid::Heights(h)) => h.visit_block(id, test),
            RaySurface::Grid(Grid::Voxels(v)) => v.visit_block(id, None, test),
        }
        true
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::picking::{RayTree, walk_ray};
    #[test]
    fn grid_ray_limits_reject_hits_that_round_back_to_the_endpoint() {
        let heights = HeightField3d::try_new(2, 2, Vec3::ONE, vec![0.; 4], None, None).unwrap();
        let voxels = crate::VoxelGrid3d::try_new([1; 3], Vec3::ONE, vec![1], None).unwrap();
        for (y, limit, offset) in [(f32::from_bits(1), 0_f32, 0.), (2e-8, 1., -1.)] {
            // At zero use the voxel bottom directly to preserve the subnormal.
            let hf_tf = Transform3 {
                p: Vec3::Y * offset,
                ..Transform3::IDENTITY
            };
            let voxel_tf = Transform3 {
                p: Vec3::Y * (2. * offset),
                ..Transform3::IDENTITY
            };
            let ray = Ray3d {
                origin: Vec3::new(0.25, y, 0.375),
                dir: -Vec3::Y,
                max_t: 2.,
            };
            for (bound, max_t) in [(limit, 2.), (2., limit), (limit.next_up(), 2.)] {
                let r = Ray3d { max_t, ..ray };
                let hit = min_f32(bound, max_t) > limit;
                assert_eq!(
                    raycast_heightfield_3d(&heights, hf_tf, r, bound).is_some(),
                    hit
                );
                assert_eq!(
                    raycast_voxels_3d(&voxels, voxel_tf, r, bound).is_some(),
                    hit
                );
            }
        }
    }

    #[test]
    fn near_block_clips_distant_siblings_in_every_mode() {
        let grid =
            HeightField3d::try_new(5, 257, Vec3::splat(1.), vec![0.; 5 * 257], None, None).unwrap();
        for mode in [SimdMode::Auto, SimdMode::Scalar4, SimdMode::Wide4] {
            for (x, dir, first) in [(-1., 1., 0), (257., -1., 252)] {
                let mut count = 0;
                walk_ray(
                    RayTree::Full(
                        grid.blocks.nodes(),
                        grid.blocks.leaves(),
                        CollisionFilter::ALL,
                    ),
                    DVec3::new(x, 0., 1.),
                    DVec3::new(dir, 0., 0.),
                    300.,
                    mode,
                    |id, limit| {
                        assert_eq!(id, first);
                        *limit = 2.;
                        count += 1;
                        true
                    },
                );
                assert_eq!(count, 1);
            }
        }
    }
}
