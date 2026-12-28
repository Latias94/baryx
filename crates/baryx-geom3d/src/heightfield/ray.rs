use super::*;
// Project along the dominant axis. Shared vertices use exactly the same shear,
// so reversing a shared edge only negates its determinant. Defer division to
// preserve zero edge functions for rays aimed directly at a vertex.
pub(crate) struct TerrainRay {
    origin: DVec3,
    dir: DVec3,
    axis: usize,
    limit: f64,
}
impl TerrainRay {
    pub(crate) fn new(origin: DVec3, dir: DVec3, limit: f64) -> Self {
        let d = [dir.x, dir.y, dir.z];
        let mut axis = 0;
        for k in 1..3 {
            if d[k].abs() > d[axis].abs() {
                axis = k;
            }
        }
        Self {
            origin,
            dir,
            axis,
            limit,
        }
    }
    pub(crate) fn triangle(&self, vertices: [Vec3; 3]) -> Option<f64> {
        let k = self.axis;
        let i = (k + 1) % 3;
        let j = (k + 2) % 3;
        let d = [self.dir.x, self.dir.y, self.dir.z];
        let [a, b, c] = vertices.map(|v| {
            let v = wide(v) - self.origin;
            let p = [v.x, v.y, v.z];
            [p[i] * d[k] - p[k] * d[i], p[j] * d[k] - p[k] * d[j], p[k]]
        });
        let edge = |a: [f64; 3], b: [f64; 3]| a[0] * b[1] - a[1] * b[0];
        let (u, v, w) = (edge(b, c), edge(c, a), edge(a, b));
        if (u < 0. || v < 0. || w < 0.) && (u > 0. || v > 0. || w > 0.) {
            return None;
        }
        let det = u + v + w;
        if det == 0. {
            return None;
        }
        // Cancel the opposite area at a vertex so all incident triangles
        // produce exactly the same time for the packed-ID tie break.
        let t = match (u == 0., v == 0., w == 0.) {
            _ if a[2] == b[2] && b[2] == c[2] => a[2] / d[k],
            (_, true, true) => a[2] / d[k],
            (true, _, true) => b[2] / d[k],
            (true, true, _) => c[2] / d[k],
            _ => (u * a[2] + v * b[2] + w * c[2]) / (det * d[k]),
        };
        (t >= 0. && t <= self.limit).then_some(t)
    }
}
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
    let max_t = min_f32(ray.max_t, max_t);
    let limit = max_t as f64 + (max_t as f64 - max_t.next_down() as f64) * 0.5;
    let mut best: Option<(f64, u32, Vec3, bool)> = None;
    visit_ray(
        RaySurface::Grid(grid, mode),
        tf,
        wide(ray.origin),
        ray.dir,
        limit,
        back_face_mode,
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
            emit,
        ),
        Shape3d::HeightField(h) => visit_ray(
            RaySurface::Grid(Grid::Heights(h), SimdMode::Auto),
            tf,
            origin,
            dir,
            limit,
            back_face_mode,
            emit,
        ),
        Shape3d::Voxels(v) => visit_ray(
            RaySurface::Grid(Grid::Voxels(v), SimdMode::Auto),
            tf,
            origin,
            dir,
            limit,
            back_face_mode,
            emit,
        ),
        _ => {}
    }
}
enum RaySurface<'a> {
    Mesh(&'a crate::TriMesh3d),
    Grid(Grid<'a>, SimdMode),
}
fn visit_ray(
    surface: RaySurface<'_>,
    tf: Transform3,
    o: DVec3,
    d: Vec3,
    limit: f64,
    back_face_mode: BackFaceMode,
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
    let local = TerrainRay::new(origin, dir, limit);
    use crate::picking::{RayTree, walk_ray};
    let (tree, mode) = match surface {
        RaySurface::Mesh(m) => (RayTree::Mesh(m), SimdMode::Auto),
        RaySurface::Grid(ref grid, mode) => {
            let b = match grid {
                Grid::Heights(h) => &h.blocks,
                Grid::Voxels(v) => v.blocks(),
            };
            (
                RayTree::Full(b.nodes(), b.leaves(), CollisionFilter::ALL),
                mode,
            )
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
            RaySurface::Grid(Grid::Heights(h), _) => h.visit_block(id, test),
            RaySurface::Grid(Grid::Voxels(v), _) => v.visit_block(id, None, test),
        }
        true
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::picking::{RayTree, walk_ray};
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
