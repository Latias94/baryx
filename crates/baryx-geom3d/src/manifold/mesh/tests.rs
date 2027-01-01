use super::*;

pub(in crate::manifold) fn assert_patch_bits(a: &Manifold3d, b: &Manifold3d) {
    assert_eq!(a, b);
    let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
    assert_eq!(bits(a.normal), bits(b.normal));
    assert_eq!(bits(a.friction_impulse), bits(b.friction_impulse));
    assert_eq!(bits(a.rolling_impulse), bits(b.rolling_impulse));
    assert_eq!(a.twist_impulse.to_bits(), b.twist_impulse.to_bits());
    for (p, q) in a.points.iter().zip(&b.points) {
        assert_eq!(p.normal_impulse.to_bits(), q.normal_impulse.to_bits());
        assert_eq!(bits(p.point), bits(q.point));
        assert_eq!(bits(p.local_anchor_a), bits(q.local_anchor_a));
        assert_eq!(bits(p.local_anchor_b), bits(q.local_anchor_b));
        assert_eq!(p.separation.to_bits(), q.separation.to_bits());
    }
}

#[test]
fn box_trimesh_narrowphase_fast_path_matches_reference_and_cross_isa() {
    use baryx_foundation::math::Quat;
    let mut state = 0x5ac0_9e11u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.
    };
    let mut scratch = MeshContactScratch3d::default();
    let mut cache = MeshCandidateCache3d::default();
    let mut hits = 0;
    let mut misses = 0;
    for ridge in [-0.45, 0., 0.45] {
        let mesh = TriMesh3d::try_new(
            alloc::vec![
                Vec3::new(-1., 0., -1.),
                Vec3::new(-1., 0., 1.),
                Vec3::new(0., ridge, -1.),
                Vec3::new(0., ridge, 1.),
                Vec3::new(1., 0., -1.),
                Vec3::new(1., 0., 1.)
            ],
            alloc::vec![[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]],
        )
        .unwrap()
        .with_triangle_materials(alloc::vec![11, 12, 13, 14])
        .unwrap();
        for i in 0..128 {
            let cube =
                crate::Box3d::try_new(Vec3::new(0.1 + 0.3 * random(), 0.2, 0.12 + 0.2 * random()))
                    .unwrap();
            let shape = Shape3d::Box(cube);
            let pose = Transform3 {
                p: Vec3::new(
                    random() * 2.4 - 1.2,
                    random() * 1.6 - 0.8,
                    random() * 2. - 1.,
                ),
                q: Quat::from_axis_angle(
                    Vec3::new(1., random(), random()).normalize_or_zero(),
                    random() * 3.,
                ),
            };
            let limit = if i % 2 == 0 { 0. } else { 0.032 };
            let bf = if i % 4 < 2 {
                BackFaceMode::IgnoreBackFaces
            } else {
                BackFaceMode::DoubleSided
            };
            let extra = if i % 8 < 4 { 0. } else { 0.015 };
            let options = ShapeQueryOptions3d {
                back_face_mode: Some(bf),
                extra_convex_radius: extra,
                active_edge_movement_direction: Some(Vec3::X),
            };
            let scalar = SimdMode::Scalar4;
            // Full-precision legacy BVH without packet plane culling or
            // cache. Distinct materials keep one reduced patch per owner.
            let at = Transform3 {
                p: Vec3::ZERO,
                ..pose
            };
            let bt = Transform3 {
                p: -pose.p,
                ..Transform3::IDENTITY
            };
            let prepared = (extra == 0.).then(|| MeshBox::new(cube, at));
            let pair = PreparedMeshShape::new(&shape, at, bt, scalar, extra, None);
            let mut expected = Vec::new();
            mesh.query_aabb_triangles(
                padded(shape.compute_aabb(pose), limit, extra),
                scalar,
                |id| {
                    let face = mesh.surface_face(id);
                    let mut m = prepared_triangle_patch(
                        &pair,
                        face,
                        limit,
                        bf,
                        Some(Vec3::X),
                        prepared.as_ref(),
                        Some(&mesh),
                        false,
                    );
                    if m.point_count == 0 {
                        return;
                    }
                    m.subshape_materials[1] = mesh.triangle_material(face.id);
                    for p in m.points_mut() {
                        p.subshape_b = face.id;
                        p.feature_id.0 ^= face.id.wrapping_mul(0x9e37_79b9) & 0x7fff_ffff;
                    }
                    let mut cluster = ContactCluster::default();
                    cluster.reset(m);
                    expected.push(cluster.finalize(false).translated(pose.p));
                },
            );
            if expected.is_empty() {
                misses += 1;
            } else {
                hits += 1;
            }
            for mode in [
                scalar,
                SimdMode::Wide4,
                #[cfg(target_arch = "x86_64")]
                SimdMode::Avx2,
            ] {
                for cached in [false, true] {
                    let mut actual = Vec::new();
                    visit_clustered_with_options(
                        &shape,
                        pose,
                        &mesh,
                        Transform3::IDENTITY,
                        limit,
                        mode,
                        options,
                        cached.then_some(&mut cache),
                        &mut scratch,
                        |m| actual.push(m),
                    );
                    assert_eq!(actual.len(), expected.len(), "ridge {ridge} case {i}");
                    for (a, b) in actual.iter().zip(&expected) {
                        assert_patch_bits(a, b);
                    }
                }
            }
        }
    }
    assert!(hits > 50 && misses > 50);
}

#[test]
fn cold_and_hot_box_mesh_contacts_are_bit_exact() {
    let mesh = TriMesh3d::try_new(
        alloc::vec![
            Vec3::new(-2., -0.125, -2.),
            Vec3::new(-2., -0.125, 2.),
            Vec3::new(2., 0.125, -2.),
            Vec3::new(2., 0.125, 2.)
        ],
        alloc::vec![[0, 1, 2], [2, 1, 3]],
    )
    .unwrap();
    let other = mesh
        .clone()
        .with_triangle_materials(alloc::vec![4, 7])
        .unwrap();
    let shape = Shape3d::Box(crate::Box3d::try_new(Vec3::splat(0.2)).unwrap());
    let mut scratch = MeshContactScratch3d::default();
    let mut hot = MeshCandidateCache3d::default();
    for surface in [&mesh, &other, &mesh] {
        for x in [0., 0., f32::EPSILON, 0.013, -0.01] {
            let pose = Transform3 {
                p: Vec3::new(x, 0.2, 0.),
                ..Transform3::IDENTITY
            };
            let mut run = |cache: &mut MeshCandidateCache3d| {
                let mut out = Vec::new();
                visit_cached_trimesh_3d_with_scratch(
                    &shape,
                    pose,
                    surface,
                    Transform3::IDENTITY,
                    0.02,
                    SimdMode::Scalar4,
                    cache,
                    &mut scratch,
                    |m| out.push(m),
                );
                out
            };
            let cold = run(&mut MeshCandidateCache3d::default());
            assert!(!cold.is_empty());
            for _ in 0..2 {
                let actual = run(&mut hot);
                assert_eq!(actual.len(), cold.len());
                for (a, b) in actual.iter().zip(&cold) {
                    assert_patch_bits(a, b);
                }
            }
        }
    }
}

#[test]
fn box_mesh_cache_reset_is_bit_exact_across_slip_tilt_and_changing_masks() {
    use baryx_foundation::math::Quat;
    let shape = Shape3d::Box(crate::Box3d::try_new(Vec3::new(0.12, 0.4, 0.14)).unwrap());
    let mut warm = MeshCandidateCache3d::default();
    let mut scratch = MeshContactScratch3d::default();
    scratch.warm();
    for slope in [0., 0.03125, 0.25] {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut materials = Vec::new();
        for z in 0..5 {
            for x in 0..5 {
                let u = x as f32 - 2.;
                vertices.push(Vec3::new(
                    u,
                    if u > 0. { u * slope } else { 0. },
                    z as f32 - 2.,
                ));
                if x < 4 && z < 4 {
                    let i = 5 * z + x;
                    indices.extend([[i, i + 5, i + 1], [i + 1, i + 5, i + 6]]);
                    materials.extend([if x < 2 { 3 } else { 7 }; 2]);
                }
            }
        }
        let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
        let split = mesh.clone().with_triangle_materials(materials).unwrap();
        for surface in [&mesh, &split, &mesh] {
            // At x=-0.13 the padded box enters the next column without
            // leaving the cached bounds. Vary depth to force SAT fallback.
            for i in [0, 1, 2, 3, 4, 5, 6, 4, 2, 0] {
                let pose = Transform3 {
                    p: Vec3::new(
                        -0.1315 + i as f32 * 0.0005,
                        if i == 4 { 0.38 } else { 0.4 },
                        0.25,
                    ),
                    q: Quat::from_axis_angle(Vec3::Z, i as f32 * 0.0001),
                };
                let run =
                    |mode, cache: &mut MeshCandidateCache3d, scratch: &mut MeshContactScratch3d| {
                        let mut out = Vec::new();
                        visit_cached_trimesh_3d_with_scratch(
                            &shape,
                            pose,
                            surface,
                            Transform3::IDENTITY,
                            0.01,
                            mode,
                            cache,
                            scratch,
                            |m| out.push(m),
                        );
                        out
                    };
                let cold = run(
                    SimdMode::Scalar4,
                    &mut MeshCandidateCache3d::default(),
                    &mut MeshContactScratch3d::default(),
                );
                assert!(!cold.is_empty());
                let mode = if i % 2 == 0 {
                    SimdMode::Wide4
                } else {
                    SimdMode::Auto
                };
                let hot = run(mode, &mut warm, &mut scratch);
                assert_eq!(hot.len(), cold.len());
                for (a, b) in hot.iter().zip(&cold) {
                    assert_patch_bits(a, b);
                }
            }
        }
    }
}

#[test]
fn shallow_valley_uses_both_planes_and_preserves_materials_across_cache_hits() {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    use baryx_foundation::math::max_f32;
    let mut materials = Vec::new();
    for z in 0..5 {
        for x in 0..5 {
            let dx = x as f32 - 2.;
            vertices.push(Vec3::new(dx, max_f32(dx, 0.) / 32., z as f32 - 2.));
            if x < 4 && z < 4 {
                let i = 5 * z + x;
                indices.extend([[i, i + 5, i + 1], [i + 1, i + 5, i + 6]]);
                materials.extend([if x < 2 { 3 } else { 7 }; 2]);
            }
        }
    }
    let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
    let split = mesh.clone().with_triangle_materials(materials).unwrap();
    let shape = Shape3d::Box(crate::Box3d::try_new(Vec3::new(0.12, 0.4, 0.14)).unwrap());
    let mut scratch = MeshContactScratch3d::default();
    let mut cache = MeshCandidateCache3d::default();
    for surface in [&mesh, &split, &mesh] {
        for (x, y) in [
            (0., 0.4),
            (0., 0.402),
            (0.005, 0.4),
            (-0.01, 0.4),
            (0.005, 0.4),
        ] {
            let pose = Transform3 {
                p: Vec3::new(x, y, 0.),
                ..Transform3::IDENTITY
            };
            let mut run = |mode, cache: &mut MeshCandidateCache3d| {
                let mut out = Vec::new();
                visit_cached_trimesh_3d_with_scratch(
                    &shape,
                    pose,
                    surface,
                    Transform3::IDENTITY,
                    0.01,
                    mode,
                    cache,
                    &mut scratch,
                    |m| out.push(m),
                );
                out
            };
            let cold = run(SimdMode::Scalar4, &mut MeshCandidateCache3d::default());
            if y > 0.4 {
                // Only the slope penetrates. A vertical reaction would lose
                // the closing velocity of a box sliding toward positive X.
                assert!(cold.iter().any(|m| m.normal.x > 0.03
                    && m.normal.y < -0.99
                    && m.points().iter().any(|p| p.separation < -0.001)));
            } else if surface.triangle_materials().is_empty() {
                assert_eq!(cold.len(), 1);
                assert_eq!(cold[0].point_count, 4);
                for p in cold[0].points() {
                    let b = p.local_anchor_b;
                    assert!((b.y - max_f32(b.x, 0.) / 32.).abs() < 1e-6);
                    assert!(surface.surface_face(p.subshape_b).contains_projection(b));
                    assert_eq!(p.feature_id.0 & 0xff00, 0xff00);
                }
            } else {
                assert_eq!(cold.len(), 2);
                assert_ne!(cold[0].subshape_materials[1], cold[1].subshape_materials[1]);
            }
            for mode in [SimdMode::Wide4, SimdMode::Auto, SimdMode::Scalar4] {
                let hot = run(mode, &mut cache);
                assert_eq!(hot.len(), cold.len());
                for (a, b) in hot.iter().zip(&cold) {
                    assert_patch_bits(a, b);
                }
            }
        }
    }
}

#[test]
fn coplanar_weld_preserves_interior_material_strip() {
    // All four corners land on material 3. Only the interior crosses 7.
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for x in [-3., -0.5, 0.5, 3.] {
        vertices.extend([Vec3::new(x, 0., -2.), Vec3::new(x, 0., 2.)]);
    }
    for i in [0, 2, 4] {
        indices.extend([[i, i + 1, i + 2], [i + 2, i + 1, i + 3]]);
    }
    let mesh = TriMesh3d::try_new(vertices, indices)
        .unwrap()
        .with_triangle_materials(alloc::vec![3, 3, 7, 7, 3, 3])
        .unwrap();
    let shape = Shape3d::Box(crate::Box3d::try_new(Vec3::new(1., 0.4, 0.12)).unwrap());
    let pose = Transform3 {
        p: Vec3::Y * 0.4,
        ..Transform3::IDENTITY
    };
    let mut patches = Vec::new();
    collide_shape_trimesh_3d(
        &shape,
        pose,
        &mesh,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut patches,
    );
    for material in [3, 7] {
        assert!(patches.iter().any(|m| m.subshape_materials[1] == material));
    }
}

#[test]
fn cached_welded_quad_preserves_corner_keys_and_material_seams() {
    let mesh = TriMesh3d::try_new(
        alloc::vec![
            Vec3::new(-2., 0., -2.),
            Vec3::new(-2., 0., 2.),
            Vec3::new(2., 0., -2.),
            Vec3::new(2., 0., 2.)
        ],
        alloc::vec![[0, 1, 2], [2, 1, 3]],
    )
    .unwrap();
    let split = mesh
        .clone()
        .with_triangle_materials(alloc::vec![3, 4])
        .unwrap();
    let shape = Shape3d::Box(crate::Box3d::try_new(Vec3::splat(0.2)).unwrap());
    let mut cache = MeshCandidateCache3d::default();
    let mut scratch = MeshContactScratch3d::default();
    for x in [-0.01, 0., 0.01] {
        let pose = Transform3 {
            p: Vec3::new(x, 0.201, 0.),
            ..Transform3::IDENTITY
        };
        for surface in [&mesh, &split] {
            let mut expected = Vec::new();
            collide_shape_trimesh_3d(
                &shape,
                pose,
                surface,
                Transform3::IDENTITY,
                0.005,
                SimdMode::Scalar4,
                &mut expected,
            );
            if surface.triangle_materials().is_empty() {
                assert_eq!(expected.len(), 1);
                assert_eq!(expected[0].point_count, 4);
                assert!(
                    expected[0]
                        .points()
                        .iter()
                        .all(|p| p.feature_id.0 & 0xff00 == 0xff00)
                );
            } else {
                assert_eq!(expected.len(), 2);
            }
            for mode in [
                SimdMode::Scalar4,
                SimdMode::Wide4,
                #[cfg(target_arch = "x86_64")]
                SimdMode::Avx2,
            ] {
                let mut actual = Vec::new();
                visit_cached_trimesh_3d_with_scratch(
                    &shape,
                    pose,
                    surface,
                    Transform3::IDENTITY,
                    0.005,
                    mode,
                    &mut cache,
                    &mut scratch,
                    |m| actual.push(m),
                );
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(&expected) {
                    assert_patch_bits(a, b);
                }
            }
        }
    }
}

#[test]
fn mesh_scratch_ignores_poisoned_tails() {
    let mesh = TriMesh3d::try_new(
        alloc::vec![-Vec3::X - Vec3::Z, Vec3::Z, Vec3::X - Vec3::Z],
        alloc::vec![[0, 1, 2]],
    )
    .unwrap();
    let mut scratch = MeshContactScratch3d::default();
    let mut cache = MeshCandidateCache3d::default();
    for shape in [
        Shape3d::Box(crate::Box3d::try_new(Vec3::splat(0.35)).unwrap()),
        Shape3d::Sphere(crate::Sphere3d::try_new(0.35).unwrap()),
    ] {
        let pose = Transform3 {
            p: Vec3::Y * 0.32,
            ..Transform3::IDENTITY
        };
        let visit = |scratch: &mut MeshContactScratch3d, cache: &mut MeshCandidateCache3d| {
            let mut out = Vec::new();
            visit_cached_trimesh_3d_with_scratch(
                &shape,
                pose,
                &mesh,
                Transform3::IDENTITY,
                0.01,
                SimdMode::Scalar4,
                cache,
                scratch,
                |m| out.push(m),
            );
            out
        };
        let expected = visit(&mut MeshContactScratch3d::default(), &mut cache);
        assert!(!expected.is_empty());
        let poison = Vec3::splat(f32::NAN);
        {
            let buf = scratch.ensure_buf();
            for c in buf.clusters.iter_mut() {
                c.count = 32;
                c.normal = poison;
                c.min_sep = f32::NEG_INFINITY;
                for p in &mut c.points {
                    p.point = poison;
                    p.normal_impulse = 42.;
                    p.separation = f32::NAN;
                }
            }
            for f in buf.faces.iter_mut() {
                f.vertices = [poison; 3];
                f.normal = poison;
                f.id = u32::MAX;
            }
        }
        assert_eq!(visit(&mut scratch, &mut cache), expected);
        assert!(
            scratch.ensure_buf().clusters[0].points[31]
                .separation
                .is_nan()
        );
    }
}
#[test]
fn deepest_cluster_normal_is_independent_of_visit_order() {
    let floor = -Vec3::Y;
    let ramp = Vec3::new(0.08715574, -0.9961947, 0.);
    assert!(floor.dot(ramp) > 0.996);
    let patch = |normal, separation, feature, tri| {
        let mut m = Manifold3d::with_normal(normal);
        m.point_count = 1;
        m.points[0].separation = separation;
        m.points[0].feature_id.0 = feature;
        m.points[0].subshape_b = tri;
        m
    };
    let rest = patch(floor, -0.001, 3, 7);
    for other in [
        patch(ramp, 0.001, 1, 1),
        patch(ramp, -0.001, 4, 1),
        patch(ramp, -0.001, 3, 8),
    ] {
        for (a, b) in [(rest, other), (other, rest)] {
            let mut c = ContactCluster::default();
            c.reset(a);
            c.merge(&b);
            assert_eq!(c.finalize(true), rest);
            assert_eq!(c.finalize(false).normal, floor);
        }
    }
}

#[test]
fn dense_cluster_extrema_survive_reversed_and_interleaved_visits() {
    let collect = |step: usize| {
        let mut cluster = ContactCluster::default();
        for i in 0..101 {
            let id = i * step % 101;
            let mut m = Manifold3d::with_normal(Vec3::Z);
            m.point_count = 1;
            m.points[0].point = Vec3::new((id % 10) as f32, (id / 10) as f32, 0.);
            m.points[0].subshape_b = id as u32;
            if id == 44 {
                m.points[0].separation = -1.;
            }
            cluster.merge(&m);
        }
        assert_eq!(cluster.finalize(true).points[0].subshape_b, 44);
        cluster.finalize(false)
    };
    let expected = collect(1);
    assert_eq!(expected.point_count, 4);
    for step in [100, 17, 37] {
        assert_eq!(collect(step), expected);
    }
}

#[test]
fn oversized_patch_slot_hits_the_same_scratch_entry_it_populated() {
    let mesh = TriMesh3d::try_new(
        alloc::vec![Vec3::ZERO, Vec3::Z, Vec3::X],
        alloc::vec![[0, 1, 2]],
    )
    .unwrap();
    let shape = Shape3d::Box(crate::Box3d::try_new(Vec3::splat(0.1)).unwrap());
    let mut scratch = MeshContactScratch3d::default();
    let mut run = |cache: &mut MeshCandidateCache3d| {
        cache.bind_patch_slot(255);
        let mut out = Vec::new();
        visit_cached_trimesh_3d_with_scratch(
            &shape,
            Transform3 {
                p: Vec3::new(0.25, 0.09, 0.25),
                ..Transform3::IDENTITY
            },
            &mesh,
            Transform3::IDENTITY,
            0.02,
            SimdMode::Scalar4,
            cache,
            &mut scratch,
            |m| out.push(m),
        );
        assert_eq!(out.len(), 1);
        out[0]
    };
    let mut first = MeshCandidateCache3d::default();
    let expected = run(&mut first);
    assert!(first.is_bound_to(&mesh));
    let mut fresh = MeshCandidateCache3d::default();
    assert_patch_bits(&run(&mut fresh), &expected);
    assert!(
        !fresh.is_bound_to(&mesh),
        "a patch hit must bypass packet traversal"
    );
}

fn packet_shapes() -> Vec<Shape3d> {
    let mut shapes = alloc::vec![
        Shape3d::Box(crate::Box3d::try_new(Vec3::new(0.145, 0.48, 0.115)).unwrap()),
        Shape3d::Sphere(crate::Sphere3d::try_new_at(Vec3::X * 0.015, 0.23).unwrap()),
        Shape3d::Capsule(crate::Capsule3d::try_vertical(0.29, 0.13).unwrap()),
    ];
    for count in (6..=12).chain([32]) {
        let mut points = alloc::vec![Vec3::Y * 0.32, -Vec3::Y * 0.28];
        for i in 0..count - 2 {
            let angle = core::f32::consts::TAU * i as f32 / (count - 2) as f32;
            let (x, z) = baryx_foundation::math::sin_cos(angle);
            points.push(Vec3::new(x * 0.24, 0., z * 0.19));
        }
        let h = crate::ConvexHull3d::try_from_points(&points, 0.).unwrap();
        assert_eq!(h.vertices().len(), count);
        shapes.push(Shape3d::ConvexHull(alloc::sync::Arc::new(h)));
    }
    shapes
}

fn packet_terrain(kind: usize) -> TriMesh3d {
    if kind == 5 {
        // Open boundary with an unwelded T-junction and a long thin sliver.
        return TriMesh3d::try_new(
            alloc::vec![
                -Vec3::X,
                Vec3::Z,
                Vec3::X,
                Vec3::ZERO,
                -Vec3::Z,
                Vec3::new(1000., 0.0002, -0.0001),
            ],
            alloc::vec![[0, 1, 2], [0, 3, 4], [3, 2, 4], [2, 5, 4]],
        )
        .unwrap();
    }
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let cell = if kind == 6 { 0.07 } else { 0.35 };
    for i in 0..9 {
        for j in 0..9 {
            let x = (i as f32 - 4.) * cell;
            let z = (j as f32 - 4.) * cell;
            let y = match kind {
                0 | 6 => {
                    0.16 * baryx_foundation::math::sin_cos(4. * x).0
                        * baryx_foundation::math::sin_cos(3. * z).1
                }
                1 => -0.06 * x.abs(),
                2 => -1.75 * x.abs(),
                3 => 1.25 * x.abs(),
                _ => 0.,
            };
            vertices.push(Vec3::new(x, y, z));
            if i < 8 && j < 8 {
                let a = i * 9 + j;
                triangles.extend([[a, a + 1, a + 9], [a + 9, a + 1, a + 10]]);
            }
        }
    }
    let mesh = TriMesh3d::try_new(vertices, triangles).unwrap();
    if kind == 4 {
        mesh.with_triangle_materials((0..128).map(|i| i % 3).collect())
            .unwrap()
    } else {
        mesh
    }
}

#[test]
fn terrain_packets_match_unfiltered_clusters_across_poses_caches_and_isa() {
    use baryx_foundation::math::Quat;
    let shapes = packet_shapes();
    let mut scratch = MeshContactScratch3d::default();
    scratch.warm();
    let mut cache = MeshCandidateCache3d::default();
    for kind in 0..7 {
        let mesh = packet_terrain(kind);
        for (index, shape) in shapes.iter().enumerate() {
            let mut hits = 0;
            for i in 0..16 {
                let pose = Transform3 {
                    p: Vec3::new(
                        (i as f32 - 7.) * 0.037,
                        [0.12, -0.07, 0.27, 0.001][i % 4],
                        (i % 5) as f32 * 0.083 - 0.17,
                    ),
                    q: Quat::from_axis_angle(Vec3::new(0.6, 0., 0.8), i as f32 * 0.119),
                };
                let target = Transform3 {
                    q: Quat::from_axis_angle(Vec3::Y, if i % 3 == 1 { 0.29 } else { 0. }),
                    ..Transform3::IDENTITY
                };
                let options = ShapeQueryOptions3d {
                    back_face_mode: (i % 4 >= 2).then_some(BackFaceMode::IgnoreBackFaces),
                    active_edge_movement_direction: (i % 3 == 2).then_some(Vec3::Z),
                    extra_convex_radius: if i % 5 == 4 { 0.021 } else { 0. },
                };
                let limit = if i % 2 == 0 { 0. } else { 0.031 };
                let mut reference = Vec::new();
                visit_clustered_impl::<false>(
                    shape,
                    pose,
                    &mesh,
                    target,
                    limit,
                    SimdMode::Scalar4,
                    options,
                    None,
                    &mut scratch,
                    |m| reference.push(m),
                );
                hits += reference.len();
                for mode in [
                    SimdMode::Scalar4,
                    SimdMode::Wide4,
                    #[cfg(target_arch = "x86_64")]
                    SimdMode::Avx2,
                ] {
                    // First replay can change pose, mesh, material or shape.
                    // The second replay exercises exact saved lane masks.
                    for cached in [false, true, true] {
                        let mut actual = Vec::new();
                        visit_clustered_with_options(
                            shape,
                            pose,
                            &mesh,
                            target,
                            limit,
                            mode,
                            options,
                            cached.then_some(&mut cache),
                            &mut scratch,
                            |m| actual.push(m),
                        );
                        assert_eq!(
                            actual.len(),
                            reference.len(),
                            "terrain {kind}, shape {index}, pose {i}, {mode:?}"
                        );
                        for (a, b) in actual.iter().zip(&reference) {
                            assert_patch_bits(a, b);
                        }
                    }
                }
            }
            assert!(hits > 0, "terrain {kind}, shape {index}");
        }
    }
}

#[test]
fn moving_mesh_pairs_reuse_all_warmed_storage() {
    let mut scratch = MeshContactScratch3d::default();
    scratch.warm();
    let storage = |s: &MeshContactScratch3d| {
        let buf = s.buf.as_deref().unwrap();
        (
            core::ptr::from_ref(buf),
            buf.faces.as_ptr(),
            buf.clusters.as_ptr(),
            s.patches.as_ptr(),
            s.patches.capacity(),
        )
    };
    let before = storage(&scratch);
    let mut cache = MeshCandidateCache3d::default();
    let mesh = packet_terrain(0);
    let mut count = 0;
    for shape in packet_shapes() {
        for i in 0..48 {
            let pose = Transform3 {
                p: Vec3::new(0.018 * i as f32 - 0.4, 0.14, 0.02),
                ..Transform3::IDENTITY
            };
            visit_cached_trimesh_3d_with_scratch(
                &shape,
                pose,
                &mesh,
                Transform3::IDENTITY,
                0.03,
                SimdMode::Auto,
                &mut cache,
                &mut scratch,
                |_| count += 1,
            );
            assert_eq!(storage(&scratch), before);
            assert!(cache.standalone.is_none());
        }
    }
    assert!(count > 0);
}

#[test]
fn tall_box_packet_culls_cell_diagonal_but_keeps_touching_lane() {
    // Both halves have identical AABBs and planes, with opposite diagonal edges.
    let mesh = TriMesh3d::try_new(
        alloc::vec![Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::X + Vec3::Z],
        alloc::vec![[0, 1, 2], [2, 1, 3]],
    )
    .unwrap();
    let cube = crate::Box3d::try_new(Vec3::new(0.125, 0.5, 0.125)).unwrap();
    let at = Transform3::IDENTITY;
    let prepared = MeshBox::new(cube, at);
    for x in [0.25, 0.375, 0.625, 0.75] {
        let translation = -Vec3::new(x, 0.5, x);
        let mut packets = [(0, 0); 2];
        let mut used = 0;
        mesh.visit_packet_masks(
            Aabb3::new(Vec3::ZERO, Vec3::splat(1.)),
            SimdMode::Scalar4,
            true,
            None,
            None,
            |id, mask| {
                packets[used] = (id, mask);
                used += 1;
            },
        );
        let count = |packets: &[(u32, u32)]| {
            packets
                .iter()
                .map(|(_, mask)| mask.count_ones())
                .sum::<u32>()
        };
        assert_eq!(count(&packets), 2);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let mut filtered = packets;
            dispatch_simd4(
                mode,
                BoxPackets {
                    mesh: &mesh,
                    packets: &mut filtered[..used],
                    cube: &prepared,
                    rotation: at.q,
                    translation,
                    limit: 0.,
                },
            );
            assert_eq!(count(&filtered), if x == 0.25 || x == 0.75 { 1 } else { 2 });
        }
    }
}

#[test]
fn packet_filters_reject_distant_footprints_on_the_same_plane() {
    let mesh = packet_terrain(4);
    let bounds = Aabb3::new(Vec3::splat(-2.), Vec3::splat(2.));
    for shape in &packet_shapes()[1..] {
        let mut hull = HullGeometry::default();
        let mut cache = MeshCandidateCache3d::default();
        let at = Transform3 {
            p: Vec3::Y * 0.31,
            ..Transform3::IDENTITY
        };
        let pair = PreparedMeshShape::new(
            shape,
            at,
            Transform3::IDENTITY,
            SimdMode::Scalar4,
            0.,
            Some(&mut hull),
        );
        let limit = 0.1;
        let mut reference = Vec::new();
        mesh.visit_packets(bounds, SimdMode::Scalar4, true, None, |face| {
            let m = prepared_triangle_patch(
                &pair,
                face,
                limit,
                BackFaceMode::CollideWithBackFaces,
                None,
                None,
                Some(&mesh),
                false,
            );
            if m.point_count != 0 {
                reference.push(face.id);
            }
        });
        assert!(!reference.is_empty());
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let mut survivors = Vec::new();
            mesh.visit_filtered_packets(
                bounds,
                mode,
                true,
                Some(&mut cache),
                pair.packet_filter(limit, false),
                |face| survivors.push(face.id),
            );
            assert!(survivors.len() < 128);
            assert!(reference.iter().all(|id| survivors.contains(id)));
        }
    }
}

#[test]
fn ccd_triangle_entry_matches_on_demand_hull_geometry() {
    use baryx_foundation::math::Quat;
    let mesh = packet_terrain(1);
    let face = mesh.surface_face(54);
    let target = Transform3 {
        q: Quat::from_axis_angle(Vec3::X, 0.21),
        ..Transform3::IDENTITY
    };
    for shape in &packet_shapes()[3..] {
        let mut hits = 0;
        for i in 0..12 {
            let at = Transform3 {
                p: Vec3::new(-0.09, 0.03 * i as f32, -0.08),
                q: Quat::from_axis_angle(Vec3::Z, 0.09 * i as f32),
            };
            let reference =
                PreparedMeshShape::new(shape, at, target, SimdMode::Scalar4, 0.01, None);
            let bf = BackFaceMode::CollideWithBackFaces;
            let expected =
                prepared_triangle_patch(&reference, face, 0.02, bf, None, None, Some(&mesh), false);
            let actual = super::super::triangle_patch_with_options(
                shape,
                at,
                face,
                target,
                0.02,
                SimdMode::Auto,
                bf,
                None,
                0.01,
                Some(&mesh),
            );
            assert_patch_bits(&actual, &expected);
            hits += actual.point_count;
        }
        assert!(hits > 0);
    }
}

#[track_caller]
fn boundary_case(
    shape: Shape3d,
    q: baryx_foundation::math::Quat,
    vertices: [Vec3; 3],
    offset: Vec3,
    limit: f32,
    hit: bool,
) {
    let mesh = TriMesh3d::try_new(vertices.to_vec(), alloc::vec![[0, 1, 2]])
        .unwrap()
        .with_back_face_mode(BackFaceMode::CollideWithBackFaces);
    let pose = Transform3 { p: Vec3::ZERO, q };
    let target = Transform3 {
        p: offset,
        ..Transform3::IDENTITY
    };
    let mut scratch = MeshContactScratch3d::default();
    let mut reference = Vec::new();
    visit_clustered_impl::<false>(
        &shape,
        pose,
        &mesh,
        target,
        limit,
        SimdMode::Scalar4,
        Default::default(),
        None,
        &mut scratch,
        |patch| reference.push(patch),
    );
    assert_eq!(
        reference.len(),
        usize::from(hit),
        "unfiltered scalar {shape:?}"
    );
    if hit {
        assert!(
            reference[0].points().iter().any(|p| p.separation < 0.),
            "{shape:?} {reference:?}"
        );
    }
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        let mut cache = MeshCandidateCache3d::default();
        for _ in 0..2 {
            let mut actual = Vec::new();
            visit_clustered_impl::<true>(
                &shape,
                pose,
                &mesh,
                target,
                limit,
                mode,
                Default::default(),
                Some(&mut cache),
                &mut scratch,
                |patch| actual.push(patch),
            );
            assert_eq!(actual.len(), reference.len(), "filtered {mode:?} {shape:?}");
            for (a, b) in actual.iter().zip(&reference) {
                assert_patch_bits(a, b);
            }
        }
    }
}

#[test]
fn boundary_nearly_parallel_long_box_edge() {
    boundary_case(
        Shape3d::Box(crate::Box3d::try_new(Vec3::new(0.01, 30., 0.01)).unwrap()),
        baryx_foundation::math::Quat::from_xyzw(0.2, 0.3, 0.4, 0.84261495),
        [
            Vec3::new(-11.081839, 12., 11.54092),
            Vec3::new(-15.514584, 16.800003, 16.157276),
            Vec3::new(-11.747409, 12.097045, 10.80092),
        ],
        Vec3::ZERO,
        0.02,
        true,
    );
}

#[test]
fn boundary_slender_box_and_hull_faces() {
    let h = Vec3::new(0.01, 1836., 1.);
    for shape in [
        Shape3d::Box(crate::Box3d::try_new(h).unwrap()),
        Shape3d::ConvexHull(alloc::sync::Arc::new(
            crate::ConvexHull3d::from_box(h).unwrap(),
        )),
    ] {
        boundary_case(
            shape,
            baryx_foundation::math::Quat::from_xyzw(0., 0., 0.1583309, 0.9873861),
            [
                Vec3::new(-542.78125, 1648.9647, -0.25),
                Vec3::new(-542.78125, 1648.9647, 0.25),
                Vec3::new(-541.78125, 1648.9647, 0.),
            ],
            Vec3::ZERO,
            0.,
            true,
        );
    }
}

#[test]
fn boundary_capsule_back_plane_with_distant_vertex() {
    let capsule = crate::Capsule3d::try_from_segment(
        Vec3::new(-0.012, -0.012, -0.25),
        Vec3::new(-0.012, -0.012, 0.25),
        0.018,
    )
    .unwrap();
    boundary_case(
        Shape3d::Capsule(capsule),
        Transform3::IDENTITY.q,
        [
            Vec3::new(-65536., 65536., -1.),
            Vec3::new(-65536., 65536., 1.),
            Vec3::new(65536., -65536., 0.),
        ],
        Vec3::ZERO,
        0.,
        true,
    );
}

#[test]
fn boundary_translated_sphere_keeps_sub_ulp_witness() {
    let m = 8192.;
    for (d, r, hit) in [(15. / 1024., 0.0105, true), (13. / 1024., 0.0085, false)] {
        boundary_case(
            Shape3d::Sphere(crate::Sphere3d::try_new(r).unwrap()),
            Transform3::IDENTITY.q,
            [
                Vec3::new(m - 1., m + 1. + d, -1.),
                Vec3::new(m + 1., m - 1. + d, -1.),
                Vec3::new(m, m + d, 1.),
            ],
            Vec3::new(-m, -m, 0.),
            0.,
            hit,
        );
    }
}
