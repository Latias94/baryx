//! Metamorphic checks and independent oracles for the world-free geometry API.
use baryx_foundation::{
    bvh::{CollisionFilter as F, Ray3d},
    math::{Aabb3, Quat, Transform3 as T, Vec3 as V},
    simd::SimdMode as M,
};
use baryx_geom3d::*;
extern crate alloc;
use alloc::{collections::BTreeMap, sync::Arc};
const I: T = T::IDENTITY;
const MODES: [M; 3] = [M::Scalar4, M::Wide4, M::Auto];
const TWO: BackFaceMode = BackFaceMode::DoubleSided;
fn at(p: V) -> T {
    T { p, ..I }
}
fn frame() -> T {
    T {
        p: V::new(13.7, -4.2, 8.9),
        q: Quat::from_axis_angle(
            V::new(0.42, -0.71, 0.56).normalize_or_zero(),
            137. * core::f32::consts::PI / 180.,
        ),
    }
}
fn ball(r: f32) -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(r).unwrap())
}
fn cube(r: f32) -> Shape3d {
    Shape3d::Box(Box3d::try_new(V::splat(r)).unwrap())
}
fn reflect(s: Shape3d) -> Shape3d {
    Shape3d::Scaled(
        ScaledShape3d::try_new(s, V::new(-1.2, 0.8, 1.5))
            .unwrap()
            .into(),
    )
}
fn shapes() -> Vec<Shape3d> {
    vec![
        ball(0.8),
        cube(0.7),
        Shape3d::Cylinder(Cylinder3d::try_new(0.8, 0.4).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.6, 0.4).unwrap()),
        Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.6, 0.37, 0.51).unwrap()),
        Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(0.9, 0.4, 0.7, 0.1).unwrap()),
        Shape3d::TaperedCylinder(TaperedCylinder3d::try_cone(0.7, 0.6).unwrap()),
        Shape3d::ConvexHull(
            ConvexHull3d::from_box(V::new(0.6, 0.7, 0.8))
                .unwrap()
                .into(),
        ),
        reflect(cube(0.5)),
        Shape3d::OffsetCenterOfMass(
            OffsetCenterOfMassShape3d::try_new(Arc::new(cube(0.9)), V::X * 0.2)
                .unwrap()
                .into(),
        ),
    ]
}
fn terrain() -> Vec<Shape3d> {
    let h = Shape3d::HeightField(
        HeightField3d::try_new(12, 13, V::splat(1.), vec![0.; 156], None, None)
            .unwrap()
            .into(),
    );
    let m = tri(&h, I);
    vec![
        h,
        Shape3d::TriMesh(TriMesh3d::try_new(m.vertices, m.indices).unwrap().into()),
        Shape3d::Voxels(
            VoxelGrid3d::try_from_coords(V::splat(1.), &[[0; 3], [1, 0, 0], [9, 0, 7]])
                .unwrap()
                .into(),
        ),
    ]
}
fn tri(s: &Shape3d, t: T) -> TriangulatedMesh3d {
    triangulate_shape_3d(s, t, Default::default())
}
fn volume(m: &TriangulatedMesh3d) -> f64 {
    let mut result = 0.;
    let mut edges = BTreeMap::new();
    for &[i, j, k] in &m.indices {
        let [a, b, c] = [i, j, k].map(|idx| m.vertices[idx as usize] - m.vertices[0]);
        result += a.dot(b.cross(c)) as f64 / 6.;
        for (a, b) in [(i, j), (j, k), (k, i)] {
            *edges.entry((a, b)).or_insert(0) += 1;
        }
    }
    assert!(!edges.is_empty());
    for (&(a, b), &n) in &edges {
        assert_eq!(n, 1);
        assert_eq!(edges.get(&(b, a)), Some(&1), "open {a} {b}");
    }
    result
}
#[track_caller]
fn near(a: f32, b: f32, e: f32) {
    assert!((a - b).abs() < e, "{a} != {b}, tolerance {e}")
}
#[test]
fn scales_and_rigid_plane_cuts() {
    for s in [0.01, 1., 100.] {
        let a = cube(s);
        let b = ball(0.4 * s);
        for m in MODES {
            let p = try_project_point_3d(&a, I, V::new(1.7, 1.4, 0.2) * s, m).unwrap();
            near(p.distance / s, baryx_foundation::math::sqrt_f32(0.65), 1e-5);
            near(
                project_point_3d(&a, I, V::X * 0.35 * s, m).signed_distance() / s,
                -0.65,
                1e-5,
            );
            for k in [1.25, 1.75] {
                let t = at(V::X * k * s);
                let d = shape_distance_3d(&a, I, &b, t, m).unwrap();
                near(d.distance / s, if k < 1.4 { 0. } else { 0.35 }, 1e-5);
                assert_eq!(intersection_test_3d(&a, I, &b, t, m), k < 1.4);
            }
        }
        let h = ConvexHull3d::from_box(V::new(1.2, 0.9, 0.8) * s).unwrap();
        let n = V::new(0.74, -0.12, 0.56).normalize_or_zero();
        let mut reference = None;
        for tf in [I, frame()] {
            let cloud: Vec<_> = h
                .vertices()
                .iter()
                .map(|&v| tf.transform_point(v))
                .collect();
            let sphere = bounding_sphere_3d(&cloud).unwrap();
            let obb = oriented_bounding_box_3d(&cloud).unwrap();
            for &p in &cloud {
                assert!((p - sphere.center).length() <= sphere.radius);
                assert!(obb.contains(p));
            }
            near(
                sphere.radius / s,
                baryx_foundation::math::sqrt_f32(2.89),
                0.001,
            );
            let e = obb.half_extents * (1. / s);
            near(e.x * e.y * e.z, 0.864, 0.002);
            let h = convex_hull_from_points_3d(&cloud, 0.).unwrap();
            let normal = tf.q.rotate(n);
            let p = Plane3 {
                normal,
                offset: normal.dot(tf.p) + 0.16 * s,
            };
            let (a, b) = split_convex_by_plane_3d(&h, p);
            let (a, b) = (a.unwrap(), b.unwrap());
            for (piece, sign) in [(&a, 1.), (&b, -1.)] {
                for &v in piece.vertices() {
                    assert!(p.separation(v) * sign >= -3e-6 * s - 2e-6);
                }
            }
            let x = a.unit_mass().mass / h.unit_mass().mass;
            let y = b.unit_mass().mass / h.unit_mass().mass;
            near(x + y, 1., 1e-4);
            near(x, *reference.get_or_insert(x), 0.0002);
        }
    }
}
#[test]
fn solid_winding_and_frame_covariance() {
    let tf = frame();
    for s in shapes() {
        let m = tri(&s, I);
        assert!(volume(&m) > 0.);
        for &t in &m.indices {
            let [a, b, c] = t.map(|i| m.vertices[i as usize]);
            assert!((b - a).cross(c - a).dot(a) > 0., "{s:?}");
        }
    }
    for s in shapes()
        .into_iter()
        .chain(terrain())
        .chain([Shape3d::HalfSpace(HalfSpace3d::try_new(V::Y, 0.1).unwrap())])
    {
        let q = V::new(1.72, 2.42, 0.31);
        let a = project_point_3d(&s, I, q, M::Auto);
        let b = try_project_point_3d(&s, tf, tf.transform_point(q), M::Wide4).unwrap();
        near(a.distance, b.distance, 1e-5);
        assert!((tf.transform_point(a.point) - b.point).length() < 1e-5);
        assert!((tf.q.rotate(a.normal) - b.normal).length() < 2e-5);
        let a = tri(&s, I);
        let b = tri(&s, tf);
        assert_eq!(a.indices, b.indices);
        for (&u, &v) in a.vertices.iter().zip(&b.vertices) {
            assert_eq!(tf.transform_point(u), v);
        }
    }
}
#[test]
fn exact_tile_and_compound() {
    let region = Aabb3::new(V::new(0.15, -0.1, 0.72), V::new(0.25, 0.1, 0.82));
    for s in terrain() {
        let mut v = vec![V::ZERO];
        let mut i = vec![];
        get_triangles_in_aabb_3d(&s, I, region, Default::default(), &mut v, &mut i);
        assert_eq!(i.len(), 1);
        assert!(i[0].iter().all(|&j| j > 0));
        assert_eq!(v.len(), 4);
        assert!(v[1..].contains(&V::Z));
    }
    let mut c = CompoundShape3d::new();
    for j in 0..45 {
        c.add_child(cube(0.5), at(V::X * 3. * j as f32), 1.)
            .unwrap();
    }
    let mut m = TriangulatedMesh3d::default();
    get_compound_triangles_in_aabb_3d(
        &c,
        I,
        Aabb3::new(-V::splat(1.), V::splat(1.)),
        Default::default(),
        &mut m.vertices,
        &mut m.indices,
    );
    assert_eq!(m.indices.len(), 12);
    near(volume(&m) as f32, 1., 1e-6);
    let p = project_point_compound_3d(&c, I, V::X * 94., M::Auto).unwrap();
    assert_eq!(p.subshape_id, 31);
    near(p.distance, 0.5, 1e-6);
}
#[test]
fn capped_mesh_cut() {
    let m = tri(&cube(1.), I);
    let p = Plane3 {
        normal: V::new(1., 0.4, -0.6).normalize_or_zero(),
        offset: 0.23,
    };
    let (a, b) = split_mesh_by_plane_3d(&m.vertices, &m.indices, p, true);
    near((volume(&a) + volume(&b)) as f32, 8., 1e-5);
}

fn soup() -> TriangleBvh3d {
    let mut v = vec![];
    let mut ids = vec![[0; 3]];
    for j in 0..32 {
        let base = V::Z * ((j % 16) as f32 * 0.25);
        let k = v.len() as u32;
        v.extend([base, base + V::X * 0.3, base + V::Y * 0.3]);
        ids.push(if j % 2 == 0 {
            [k, k + 1, k + 2]
        } else {
            [k, k + 2, k + 1]
        });
    }
    TriangleBvh3d::try_new(v, ids).unwrap()
}
#[test]
fn brute_force_collectors() {
    let b = soup();
    let cooked = Shape3d::TriMesh(
        TriMesh3d::try_new(b.vertices().to_vec(), b.indices().to_vec())
            .unwrap()
            .into(),
    );
    for x in [0.03, 0.19, 0.28] {
        for sign in [-1., 1.] {
            let ray = Ray3d {
                origin: V::new(x, 0.06, 2. - sign * 4.),
                dir: V::Z * sign,
                max_t: 8.,
            };
            for back in [TWO, BackFaceMode::Cull] {
                let mut expected = vec![];
                for (k, &t) in b.indices().iter().enumerate() {
                    let [a, b, c] = t.map(|i| b.vertices()[i as usize]);
                    let n = (b - a).cross(c - a);
                    if back == BackFaceMode::Cull && n.dot(ray.dir) >= 0. {
                        continue;
                    }
                    let time = (a.z - ray.origin.z) / sign;
                    let p = ray.origin + ray.dir * time;
                    if [(a, b), (b, c), (c, a)]
                        .iter()
                        .all(|&(a, b)| (b - a).cross(p - a).dot(n) >= 0.)
                    {
                        expected.push((time.to_bits(), k as u32 + 1));
                    }
                }
                expected.sort_unstable();
                let mut reference = None;
                for m in MODES {
                    let mut out = vec![];
                    b.raycast_all(ray, back, m, &mut out);
                    assert_eq!(
                        out.iter()
                            .map(|h| (h.t.to_bits(), h.subshape_id))
                            .collect::<Vec<_>>(),
                        expected
                    );
                    assert_eq!(&out, reference.get_or_insert(out.clone()));
                    assert_eq!(b.raycast_closest(ray, back, m), out.first().copied());
                    assert_eq!(b.raycast_any(ray, back, m), !out.is_empty());
                    let mut all = vec![];
                    raycast_shape_3d_with_collector(
                        &cooked,
                        I,
                        ray,
                        back,
                        m,
                        &mut AllHitsCollector3d::new(&mut all),
                    );
                    assert_eq!(all.len(), expected.len());
                }
            }
        }
    }
}
fn frustum(t: T) -> [Plane3; 6] {
    [V::X, -V::X, V::Y, -V::Y, V::Z, -V::Z].map(|n| {
        let normal = t.q.rotate(n);
        Plane3 {
            normal,
            offset: normal.dot(t.p) + 1.,
        }
    })
}
#[test]
fn scene_queries_in_both_frames() {
    for tf in [I, frame()] {
        for mesh in [false, true] {
            let mut items = vec![];
            let s = cube(0.5);
            let m = tri(&s, I);
            let b = Arc::new(TriangleBvh3d::try_new(m.vertices, m.indices).unwrap());
            for j in 0..24 {
                let g: StaticGeometry3d = if mesh {
                    b.clone().into()
                } else {
                    s.clone().into()
                };
                items.push(StaticSceneItem3d::new(
                    g,
                    tf * at(V::X * 4. * j as f32),
                    F::new(2, 1),
                    300 + j,
                ));
            }
            let scene = StaticScene3d::try_new(items).unwrap();
            let filter = F::new(1, 2);
            let mut ids = vec![];
            scene.query_frustum(&frustum(tf), filter, &mut ids);
            assert_eq!(ids, [0]);
            let p = tf.transform_point(V::new(0.13, 0.07, 3.));
            let dir = tf.q.rotate(-V::Z);
            let ray = Ray3d {
                origin: p,
                dir,
                max_t: 4.,
            };
            let mut reference = None;
            for m in MODES {
                let h = scene.raycast_closest(ray, filter, TWO, m).unwrap();
                let mut rays = Vec::with_capacity(2);
                scene.raycast_batch(
                    &[ray, Ray3d { dir: -dir, ..ray }],
                    filter,
                    TWO,
                    m,
                    &mut rays,
                );
                assert_eq!(rays, [Some(h), None]);
                let mut points = Vec::with_capacity(2);
                scene.project_points(&[p, V::splat(f32::NAN)], filter, m, &mut points);
                assert_eq!(points, [scene.project_point(p, filter, m), None]);
                assert_eq!(h.user_data, 300);
                near(h.t, 2.5, 2e-5);
                assert_eq!(h, *reference.get_or_insert(h));
                assert!(!scene.raycast_any(ray, F::NONE, TWO, m));
                let hit = scene.project_point(p, filter, m).unwrap();
                near(hit.distance, 2.5, 2e-5);
                assert!((hit.point - tf.transform_point(V::new(0.13, 0.07, 0.5))).length() < 2e-5);
                assert!((h.normal - tf.q.rotate(V::Z)).length() < 2e-5);
                assert_eq!(hit.item_index, 0);
                let cast = scene
                    .cast_shape(&ball(0.2), at(p), dir * 4., 1., filter, m)
                    .unwrap();
                near(cast.fraction, 2.3 / 4., 1e-4);
                assert_eq!(cast.item_index, 0);
                scene.overlap_shape(&ball(0.3), at(p + dir * 2.4), filter, m, &mut ids);
                assert_eq!(ids, [0]);
            }
        }
    }
}
#[test]
fn precision_at_fifty_kilometers() {
    let b = Arc::new(
        TriangleBvh3d::try_new(vec![V::ZERO, V::X * 0.3, V::Y * 0.3], vec![[0, 1, 2]]).unwrap(),
    );
    for offset in [V::ZERO, V::new(50_000., -12_000., 37_500.)] {
        let scene = StaticScene3d::try_new(vec![StaticSceneItem3d::new(
            b.clone(),
            at(offset),
            F::ALL,
            97,
        )])
        .unwrap();
        let local = V::new(0.0625, 0.125, 0.25);
        let p = offset + local;
        for mode in MODES {
            let ray = Ray3d {
                origin: p,
                dir: -V::Z,
                max_t: 8.,
            };
            let h = scene.raycast_closest(ray, F::ALL, TWO, mode).unwrap();
            near(h.t, 0.25, 1e-3);
            near(
                scene.project_point(p, F::ALL, mode).unwrap().distance,
                0.25,
                1e-3,
            );
            let global = TriangleBvh3d::try_new(
                b.vertices().iter().map(|&v| v + offset).collect(),
                b.indices().to_vec(),
            )
            .unwrap();
            near(
                global.raycast_closest(ray, TWO, mode).unwrap().t,
                0.25,
                1e-3,
            );
            near(global.project_point(p, mode).unwrap().distance, 0.25, 1e-3);
        }
    }
}
#[test]
fn nonconvex_pairs_segments_and_invalid_inputs() {
    for m in MODES {
        for s in terrain() {
            let t = at(V::new(0.35, -0.7, 0.6));
            let a = ball(0.2);
            for (a, x, b, y) in [(&s, I, &a, t), (&a, t, &s, I)] {
                near(
                    shape_distance_3d(a, x, b, y, m).unwrap().distance,
                    0.5,
                    1e-5,
                );
                assert!(!intersection_test_3d(a, x, b, y, m));
                assert!(intersection_test_3d(
                    &s,
                    I,
                    &ball(0.2),
                    at(V::new(0.35, 0.1, 0.6)),
                    m
                ));
            }
        }
    }
    let a = segment_distance_3d(V::ZERO, V::X, V::new(0.7, 0.4, 1.), V::new(0.7, 0.4, -1.));
    near(a.distance_sq, 0.16, 1e-6);
    near(a.s, 0.7, 1e-6);
    near(a.t, 0.5, 1e-6);
    for v in [V::ZERO, V::X] {
        assert_eq!(
            segment_distance_3d(V::ZERO, v, V::Y, V::X + V::Y).distance_sq,
            1.
        );
    }
    assert!(try_project_point_3d(&ball(1.), I, V::splat(f32::NAN), M::Auto).is_none());
    assert!(try_project_point_3d(&ball(1.), at(V::splat(f32::INFINITY)), V::X, M::Auto).is_none());
    assert!(TriangleBvh3d::try_new(vec![], vec![[0; 3]]).is_err());
}
#[cfg(all(feature = "glam", feature = "bytemuck"))]
#[test]
fn glam_and_packed_xyz() {
    let xyz = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let t = [[0, 1, 2]];
    let positions = xyz.map(|[x, y, z]| V::new(x, y, z));
    let glam = positions.map(|p| {
        let (v, _) = <(_, _)>::from(at(p));
        v
    });
    let a = TriangleBvh3d::from_slice(&glam, &t).unwrap();
    let b = TriangleBvh3d::from_f32_arrays(&xyz, &t).unwrap();
    assert_eq!(a.vertices(), b.vertices());
    assert_eq!(size_of::<V>(), size_of::<[f32; 3]>());
    assert_eq!(align_of::<V>(), align_of::<[f32; 3]>());
}

// Independent clipping oracle. A triangle intersects a closed box if clipping by all
// six half-spaces leaves any vertices, including point and line contacts.
fn clipped(t: [V; 3], b: Aabb3) -> bool {
    let mut poly = t.to_vec();
    for axis in [V::X, V::Y, V::Z] {
        for n in [axis, -axis] {
            let d = n.dot(if n == axis { b.max } else { b.min });
            let mut next = vec![];
            for i in 0..poly.len() {
                let a = poly[i];
                let c = poly[(i + 1) % poly.len()];
                let x = a.dot(n) - d;
                let y = c.dot(n) - d;
                if x <= 0. {
                    next.push(a);
                }
                if x * y < 0. {
                    next.push(a + (c - a) * (x / (x - y)));
                }
            }
            poly = next;
        }
    }
    !poly.is_empty()
}
fn triangles(m: &TriangulatedMesh3d, region: Option<Aabb3>) -> Vec<[[u32; 3]; 3]> {
    let mut tris = m
        .indices
        .iter()
        .map(|t| t.map(|k| m.vertices[k as usize]))
        .filter(|&t| region.is_none_or(|b| clipped(t, b)))
        .map(|t| t.map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]))
        .collect::<Vec<_>>();
    tris.sort_unstable();
    tris
}
#[test]
fn rotated_reflected_tiles_equal_independent_clipping() {
    let tf = frame();
    let cfg = TessellationConfig3d::default();
    let mut c = CompoundShape3d::new_static();
    for s in terrain().into_iter().map(reflect) {
        let full = tri(&s, tf);
        let mut found = false;
        for h in [0.23, 0.72, 1.59] {
            let p = tf.transform_point(V::new(-0.94, 0., 1.33));
            let region = Aabb3::new(p - V::splat(h), p + V::splat(h));
            let mut m = TriangulatedMesh3d::default();
            get_triangles_in_aabb_3d(&s, tf, region, cfg, &mut m.vertices, &mut m.indices);
            assert_eq!(triangles(&m, None), triangles(&full, Some(region)));
            found |= !m.indices.is_empty() && m.indices.len() < full.indices.len();
        }
        assert!(found);
        c.add_child(s, I, 1.).unwrap();
    }
    c.add_child(cube(0.85), at(V::X * 20.), 1.).unwrap();
    let mut full = TriangulatedMesh3d::default();
    append_triangulated_compound_3d(&c, tf, cfg, &mut full.vertices, &mut full.indices);
    let b = Aabb3::new(tf.p - V::ONE, tf.p + V::ONE);
    let mut m = TriangulatedMesh3d::default();
    get_compound_triangles_in_aabb_3d(&c, tf, b, cfg, &mut m.vertices, &mut m.indices);
    assert_eq!(triangles(&m, None), triangles(&full, Some(b)));
}
#[test]
fn halfspaces_surfaces_and_solid_cells() {
    let plane = Shape3d::HalfSpace(HalfSpace3d::try_new(V::Y, 0.).unwrap());
    let opposite = Shape3d::HalfSpace(HalfSpace3d::try_new(-V::Y, 0.).unwrap());
    let cells = Shape3d::Voxels(
        VoxelGrid3d::try_from_coords(V::ONE, &[[0; 3], [1, 0, 0]])
            .unwrap()
            .into(),
    );
    let p = V::new(1., 0.37, 0.49);
    for m in MODES {
        let h = try_project_point_3d(&cells, I, p, m).unwrap();
        near(h.signed_distance(), -0.37, 1e-6);
        assert_eq!(h.normal, -V::Y);
        assert!(intersection_test_3d(&cells, I, &ball(0.04), at(p), m));
        near(
            shape_distance_3d(&plane, I, &opposite, at(V::Y * 0.7), m)
                .unwrap()
                .distance,
            0.7,
            1e-6,
        );
        for s in terrain() {
            near(
                shape_distance_3d(&s, at(V::Y * 0.41), &plane, I, m)
                    .unwrap()
                    .distance,
                0.41,
                1e-5,
            );
            assert!(intersection_test_3d(&s, I, &plane, I, m));
        }
        let surfaces = terrain();
        for a in &surfaces[..2] {
            for b in &surfaces[..2] {
                assert!(intersection_test_3d(a, I, b, I, m));
                let q = at(V::Y * 0.27);
                let hit = shape_distance_3d(a, I, b, q, m).unwrap();
                near(hit.distance, 0.27, 1e-5);
                assert!(!intersection_test_3d(a, I, b, q, m));
            }
        }
    }
}
#[test]
fn collector_termination_bounds_and_precision() {
    struct Stop(usize);
    impl QueryCollector3d for Stop {
        fn add_hit(&mut self, _: QueryHit3d) -> bool {
            self.0 += 1;
            false
        }
    }
    let b = Arc::new(soup());
    let scene = StaticScene3d::try_new(
        (0..16)
            .map(|j| StaticSceneItem3d::new(b.clone(), I, F::ALL, j))
            .collect(),
    )
    .unwrap();
    let ray = Ray3d {
        origin: V::new(0.0625, 0.125, 4.),
        dir: -V::Z,
        max_t: 8.,
    };
    for m in MODES {
        let mut stop = Stop(0);
        scene.raycast_with_collector(ray, F::ALL, TWO, m, &mut stop);
        assert_eq!(stop.0, 1);
        let mut hits = vec![];
        scene.raycast_all(ray, F::ALL, TWO, m, &mut hits);
        assert_eq!(hits.len(), 32 * 16);
        assert_eq!(hits[0].item_index, 0);
        assert_eq!(hits[0].subshape_id, 16);
        assert_eq!(scene.raycast_closest(ray, F::ALL, TWO, m), Some(hits[0]));
        let area = Aabb3::new(V::new(0.02, 0.1, 0.7), V::new(0.05, 0.2, 0.85));
        let mut ids = vec![];
        b.query_aabb(area, m, &mut ids);
        assert_eq!(ids, [4, 20]);
        let mut v = vec![];
        let mut i = vec![];
        b.get_triangles_in_aabb(area, m, &mut v, &mut i);
        assert_eq!(i.len(), 2);
        assert!(b.memory_bytes() > size_of_val(b.vertices()) + size_of_val(b.indices()));
        // These times round to one f32 value. Ordering must use the original f64 ray parameter.
        let mut v = vec![];
        for z in [0., 0.0007] {
            let p = V::Z * z;
            v.extend([p, p + V::X, p + V::Y]);
        }
        let tiny = TriangleBvh3d::try_new(v, vec![[0, 1, 2], [3, 4, 5]]).unwrap();
        let far = Ray3d {
            origin: V::new(0.25, 0.25, 50_000.),
            max_t: 50_001.,
            ..ray
        };
        tiny.raycast_all(far, TWO, m, &mut hits);
        assert_eq!(hits[0].t, hits[1].t);
        assert!(hits[0].precise_t < hits[1].precise_t);
        assert_eq!(tiny.raycast_closest(far, TWO, m).unwrap().subshape_id, 1);
    }
}
#[test]
fn reflected_solids_and_cloud_degeneracies() {
    for s in shapes() {
        for scale in [-V::splat(1.3), V::new(-1.2, 0.8, 1.5)] {
            let m = triangulate_scaled_shape_3d(&s, scale, I, Default::default());
            if let Ok(baked) = ScaledShape3d::try_new(s.clone(), scale) {
                let solid = tri(&Shape3d::Scaled(baked.into()), I);
                assert!(volume(&solid) > 0.);
                for t in solid.indices {
                    let [a, b, c] = t.map(|i| solid.vertices[i as usize]);
                    assert!((b - a).cross(c - a).dot(a) > 0.);
                }
            }
            assert!(volume(&m) > 0.);
            for t in m.indices {
                let [a, b, c] = t.map(|i| m.vertices[i as usize]);
                assert!((b - a).cross(c - a).dot(a) > 0.);
            }
        }
    }
    for points in [
        vec![V::Y],
        vec![V::X, V::Y],
        vec![V::ZERO, V::X, V::Y],
        vec![V::ZERO; 4],
    ] {
        let sphere = bounding_sphere_3d(&points).unwrap();
        let obb = oriented_bounding_box_3d(&points).unwrap();
        for p in points {
            assert!((p - sphere.center).length() <= sphere.radius);
            assert!(obb.contains(p));
        }
    }
    assert!(bounding_sphere_3d(&[]).is_none());
    assert!(oriented_bounding_box_3d(&[V::splat(f32::NAN)]).is_none());
}
