use super::*;
use crate::{Box3d, Sphere3d};

#[test]
fn translated_huge_triangle_never_seeds_past_first_contact() {
    let half = Vec3::splat(0.25);
    let shape = Shape3d::Box(Box3d::try_new(half).unwrap());
    let target = Transform3 {
        p: Vec3::Y * 1.125,
        ..Transform3::IDENTITY
    };
    for power in [52, 53, 60, 51, 48, 32, 12] {
        let l = 3. * (1_u64 << power) as f32;
        let mesh = crate::TriMesh3d::try_new(
            alloc::vec![
                Vec3::new(l, -l, -l),
                Vec3::new(-l, l, 0.),
                Vec3::new(l, -l, l)
            ],
            alloc::vec![[0, 1, 2]],
        )
        .unwrap();
        let face = mesh.surface_face(0);
        for speed in [3., 2.] {
            let cast = Motion::new(
                &shape,
                Transform3::IDENTITY,
                Vec3::Y * speed,
                Vec3::Z * 0.01,
                target,
                1.,
                128,
                SimdMode::Scalar4,
            )
            .unwrap();
            let (seed, interior) = cast
                .face_start(
                    face,
                    BackFaceMode::DoubleSided,
                    &mut ArcFaceCache::default(),
                    false,
                )
                .unwrap()
                .unwrap();
            // The plane is x + y = 1.125. Box support along x + y is
            // 0.5 cos(0.01 t), bounded above by 0.5 throughout the cast.
            let earliest = 0.625 / f64::from(speed);
            assert!(!interior && seed <= earliest, "{power} {speed} {seed}");
            if power >= 52 {
                assert_eq!(seed, 0.);
            }
            let hit = cast.cast_face(face, BackFaceMode::DoubleSided).unwrap();
            assert!(
                (hit.precise_fraction - earliest).abs() < 1e-5,
                "{power} {speed} {hit:?}"
            );
            let linear = Motion {
                angular: Vec3::ZERO,
                ..cast
            };
            let hit = linear.cast_face(face, BackFaceMode::DoubleSided).unwrap();
            assert!(
                (hit.precise_fraction - earliest).abs() < 1e-5,
                "{power} {speed} {hit:?}"
            );
        }
    }
}

#[test]
fn non_unit_target_bounds_include_distant_triangle() {
    let mesh = crate::TriMesh3d::try_new(
        alloc::vec![
            Vec3::new(-100., -2., -2.),
            Vec3::new(-100., 2., -2.),
            Vec3::new(-100., 0., 2.)
        ],
        alloc::vec![[0, 1, 2]],
    )
    .unwrap();
    let target = Transform3 {
        p: Vec3::ZERO,
        q: Quat::from_xyzw(0., 0., 0.99975, 0.),
    };
    let hit = crate::sweep::cast_shape_nonlinear_3d(
        &Shape3d::Box(Box3d::try_new(Vec3::splat(0.05)).unwrap()),
        Transform3 {
            p: Vec3::X * 99.75,
            ..Transform3::IDENTITY
        },
        Vec3::X * 0.28,
        Vec3::X * 0.01,
        &Shape3d::TriMesh(mesh.into()),
        target,
        1.,
        128,
        SimdMode::Scalar4,
    )
    .unwrap();
    let x = 100. * (2. * f64::from(target.q.z) * f64::from(target.q.z) - 1.);
    assert!(
        (hit.precise_fraction - (x - 99.8) / 0.28).abs() < 1e-4,
        "{hit:?}"
    );
}

#[test]
fn closest_mesh_batch_preserves_ties_and_rejected_front_faces() {
    let cube = Shape3d::Box(Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap());
    let capsule = Shape3d::Capsule(crate::Capsule3d::try_vertical(0.2, 0.35).unwrap());
    let hull = Shape3d::ConvexHull(
        crate::ConvexHull3d::try_from_points(
            &[
                Vec3::new(0.32, 0., 0.),
                Vec3::new(-0.32, 0., 0.),
                Vec3::new(0., 0., 0.32),
                Vec3::new(0., 0., -0.32),
                Vec3::new(0., 0.3, 0.),
                Vec3::new(0., -0.3, 0.),
            ],
            0.,
        )
        .unwrap()
        .into(),
    );
    let cylinder = Shape3d::Cylinder(crate::Cylinder3d::try_new(0.3, 0.25).unwrap());
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap());
    let mut vertices = alloc::vec::Vec::new();
    let mut indices = alloc::vec::Vec::new();
    for layer in 0..12 {
        let height = layer as f32 * 0.1;
        let base = vertices.len() as u32;
        vertices.extend([
            Vec3::new(-2., height, -2.),
            Vec3::new(-2., height, 2.),
            Vec3::new(2., height, -2.),
            Vec3::new(2., height, 2.),
        ]);
        indices.extend([[base, base + 1, base + 2], [base + 2, base + 1, base + 3]]);
    }
    let mesh = crate::TriMesh3d::try_new(vertices, indices).unwrap();
    let start = Transform3 {
        p: Vec3::Y * 2.,
        ..Transform3::IDENTITY
    };
    let travel = -Vec3::Y * 2.;
    let mut context = crate::sweep::MeshSweepContext::default();
    for shape in [&cube, &capsule, &hull, &cylinder, &sphere] {
        for spin in [Vec3::ZERO, Vec3::Y * 0.3, Vec3::X * 0.12] {
            let mut full = alloc::vec::Vec::new();
            context.visit(
                shape,
                start,
                travel,
                spin,
                Vec3::ZERO,
                &mesh,
                Transform3::IDENTITY,
                1.,
                ShapeQueryOptions3d::default(),
                SimdMode::Scalar4,
                |hit, _| full.push(hit),
            );
            assert!(full.len() > 16);
            for cutoff in [24, 18, 2] {
                let key = |hit: &ShapeCastHit3d| (hit.fraction.to_bits(), hit.subshape);
                let expected = full
                    .iter()
                    .filter(|hit| hit.subshape < cutoff)
                    .min_by_key(|hit| key(hit));
                let mut best = None;
                let mut visits = 0;
                context.visit_closest(
                    shape,
                    start,
                    travel,
                    spin,
                    Vec3::ZERO,
                    &mesh,
                    Transform3::IDENTITY,
                    1.,
                    1.,
                    SimdMode::Scalar4,
                    |hit, _| {
                        visits += 1;
                        if hit.subshape < cutoff
                            && best.as_ref().is_none_or(|old| key(&hit) < key(old))
                        {
                            best = Some(hit);
                        }
                        best.map_or(1., |hit| hit.fraction)
                    },
                );
                assert_eq!(best.as_ref(), expected);
                if cutoff == 24 {
                    assert!(visits < full.len());
                }
            }
        }
    }
}

#[test]
fn initial_norm_defect_cannot_skip_a_finite_triangle() {
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.1, 1., 1.)).unwrap());
    let mesh = crate::TriMesh3d::try_new(
        alloc::vec![
            Vec3::new(-1., 0., -4.),
            Vec3::new(0., 0., 4.),
            Vec3::new(1., 0., -4.)
        ],
        alloc::vec![[0, 1, 2]],
    )
    .unwrap();
    let pose = Transform3 {
        p: Vec3::Y * 0.9995,
        q: Quat::from_xyzw(0., 0., 0.99975, 0.),
    };
    let mut cast = Motion::new(
        &shape,
        pose,
        Vec3::X * 12.,
        Vec3::Z * 0.02,
        Transform3::IDENTITY,
        1.,
        128,
        SimdMode::Scalar4,
    )
    .unwrap();
    cast.mesh = Some(&mesh);
    let hit = cast
        .cast_face(mesh.surface_face(0), BackFaceMode::DoubleSided)
        .unwrap();
    assert_eq!(hit.fraction, 0.);
    assert_ne!(hit.status, ShapeCastStatus::IterationCap);
}

#[test]
fn rotating_box_interior_matches_initial_gjk_witness() {
    let half = Vec3::new(0.18, 0.65, 0.18);
    let shape = Shape3d::Box(Box3d::try_new(half).unwrap());
    let mesh = crate::TriMesh3d::try_new(
        alloc::vec![
            Vec3::new(-2., 0., -2.),
            Vec3::Z * 2.,
            Vec3::new(2., 0., -2.)
        ],
        alloc::vec![[0, 1, 2]],
    )
    .unwrap();
    let face = mesh.surface_face(0);
    let side = BackFaceMode::DoubleSided;
    for height in [0.64, -0.64] {
        let pose = Transform3 {
            p: Vec3::Y * height,
            q: Quat::from_axis_angle(Vec3::X, 0.03),
        };
        let mut cast = Motion::new(
            &shape,
            pose,
            -Vec3::Y * 0.02,
            Vec3::Z * 0.04,
            Transform3::IDENTITY,
            1.,
            128,
            SimdMode::Scalar4,
        )
        .unwrap();
        cast.mesh = Some(&mesh);
        let tri = face.vertices.map(|v| wide(v) - wide(pose.p));
        assert_eq!(
            cast.box_arc_prefix(half, &tri, face.normal),
            Some((0., true))
        );
        let oracle = cast
            .advance(
                &ShapeSupport::Triangle(&face.vertices),
                None,
                Some(face),
                side,
                None,
            )
            .unwrap();
        assert_eq!(oracle.status, ShapeCastStatus::InitialOverlap);
        assert_eq!(cast.cast_face(face, side), Some(oracle));
    }
}

#[test]
fn filtered_arc_only_suppresses_strict_initial_overlap() {
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.2, 0.6, 0.15)).unwrap());
    let mesh = crate::TriMesh3d::try_new(
        alloc::vec![
            Vec3::new(-2., 0., -2.),
            Vec3::Z * 2.,
            Vec3::new(2., 0., -2.)
        ],
        alloc::vec![[0, 1, 2]],
    )
    .unwrap();
    let face = mesh.surface_face(0);
    for height in [0.59, 0.6, 0.605, 0.65] {
        let cast = Motion::new(
            &shape,
            Transform3 {
                p: Vec3::Y * height,
                ..Transform3::IDENTITY
            },
            -Vec3::Y * 0.02,
            Vec3::Z * 0.03,
            Transform3::IDENTITY,
            1.,
            128,
            SimdMode::Scalar4,
        )
        .unwrap();
        let side = BackFaceMode::DoubleSided;
        let full = cast.cast_face(face, side);
        let filtered = cast.cast_mesh_face(face, side, &mut ArcFaceCache::default(), true);
        if height < 0.6 {
            assert_eq!(full.unwrap().status, ShapeCastStatus::InitialOverlap);
            assert!(filtered.is_none());
        } else {
            assert_eq!(filtered, full);
            assert_eq!(filtered.is_some(), height <= 0.605);
        }
    }
}

#[test]
fn short_arc_separation_is_certified_in_one_iteration() {
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap());
    let ground = Shape3d::Box(Box3d::try_new(Vec3::new(2., 0.1, 2.)).unwrap());
    let cast = Motion::new(
        &shape,
        Transform3 {
            p: Vec3::Y * 0.754,
            ..Transform3::IDENTITY
        },
        Vec3::ZERO,
        Vec3::Z * 0.01,
        Transform3::IDENTITY,
        1.,
        1,
        SimdMode::Scalar4,
    )
    .unwrap();
    let bounds = cast.bounds();
    assert!(bounds.min.y > 0.1 && bounds.max.x < 0.19);
    cast.visit(&ground, |hit| panic!("separated arc returned {hit:?}"));
}

#[test]
fn eccentric_arc_keeps_interior_hits_with_clear_endpoints() {
    let shape = Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap());
    let arm = Quat::from_axis_angle(Vec3::Z, -0.6).rotate(-Vec3::Y);
    let mut cast = Motion::new(
        &shape,
        Transform3 {
            p: Vec3::Y * 1.04 + arm,
            ..Transform3::IDENTITY
        },
        Vec3::ZERO,
        Vec3::Z * 1.2,
        Transform3::IDENTITY,
        1.,
        128,
        SimdMode::Scalar4,
    )
    .unwrap();
    cast.arm = arm;
    cast.radius += arm.length();
    assert!(cast.bounds().min.y <= -0.06);
    let ground = Shape3d::Box(Box3d::try_new(Vec3::new(2., 0.01, 2.)).unwrap());
    let mut result = None;
    cast.visit(&ground, |hit| result = Some(hit));
    let hit = result.unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Hit);
    assert!(hit.fraction > 0. && hit.fraction < 0.5);
}
#[test]
fn rotating_box_prefix_never_skips_a_sampled_penetration() {
    use crate::sweep::tests::{rand_quat, rf};
    let mut state = 0x784b_055a;
    let mut overlaps = 0;
    for _ in 0..256 {
        let half = Vec3::new(0.32, 0.12, 0.19);
        let shape = Shape3d::Box(Box3d::try_new(half).unwrap());
        let pose = Transform3 {
            p: Vec3::Y * rf(&mut state, 0.2, 0.7),
            q: rand_quat(&mut state),
        };
        let omega = rand_quat(&mut state).rotate(Vec3::X) * rf(&mut state, 0.001, 3.);
        let d = Vec3::new(0.1, rf(&mut state, -0.6, 0.1), 0.2);
        let surface = Transform3 {
            p: Vec3::ZERO,
            q: rand_quat(&mut state),
        };
        let mut arc =
            Motion::new(&shape, pose, d, omega, surface, 1., 4, SimdMode::Scalar4).unwrap();
        arc.arm = rand_quat(&mut state).rotate(Vec3::X) * 0.13;
        arc.radius += arc.arm.length();
        let vertices = [
            Vec3::new(-0.5, 0., -0.5),
            Vec3::Z * 0.5,
            Vec3::new(0.5, 0., -0.5),
        ];
        let tri = vertices.map(|v| crate::precision::rotate(surface.q, wide(v)) - wide(pose.p));
        let prefix = arc.box_arc_prefix(half, &tri, Vec3::Y);
        for i in 0..=32 {
            let t = f64::from(i) / 32.;
            let (q, arm) = arc.rotation_at(omega.length(), t);
            let shift = wide(d) * t + (wide(arm) - wide(arc.arm));
            // Independent static 13-axis slab test with a shrunken box to
            // exclude cases that only touch its numerical tolerance band.
            let sample = Motion {
                start: Transform3 { q, ..pose },
                d: Vec3::ZERO,
                ..arc
            };
            if sample
                .linear_box_time(
                    half - Vec3::splat(1e-4),
                    &BoxTriangle::new(tri, -shift, Vec3::ZERO),
                )
                .is_some()
            {
                overlaps += 1;
                assert!(
                    prefix.is_some_and(|(p, _)| p <= t),
                    "prefix {prefix:?}, overlap at {t}"
                );
                break;
            }
        }
    }
    assert!(overlaps > 40);
}

#[test]
fn rotating_convex_separator_respects_skin_pivots_and_normalization() {
    let shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let mut cast = Motion::new(
        &shape,
        Transform3::IDENTITY,
        Vec3::Z * 12.,
        Vec3::X * 10.,
        Transform3 {
            p: Vec3::X * 1.1,
            ..Transform3::IDENTITY
        },
        1.,
        128,
        SimdMode::Scalar4,
    )
    .unwrap();
    cast.target_angular = -Vec3::X * 9.;
    cast.target_full_radius = Vec3::splat(0.5).length();
    cast.target_radius = cast.target_full_radius;
    assert!(cast.convex_separated(&shape));
    cast.visit(&shape, |hit| {
        panic!("separated axial spins produced {hit:?}")
    });
    cast.options.extra_convex_radius = 0.11;
    assert!(!cast.convex_separated(&shape));
    cast.options.extra_convex_radius = 0.;
    cast.target_arm = Vec3::Y * 2.;
    cast.target_angular = Vec3::Z * 0.1;
    assert!(!cast.convex_separated(&shape));
    cast.target_arm = Vec3::ZERO;
    cast.target_angular = Vec3::X * 0.001;
    cast.angular = Vec3::ZERO;
    cast.d = Vec3::ZERO;
    cast.target_position = DVec3::X * 0.9999;
    cast.target.q = Quat::from_xyzw(0., 0., 0.99975, 0.);
    assert!(!cast.convex_separated(&shape));
}

#[test]
fn convex_separator_preserves_exact_grazing_and_reentry_hits() {
    let ball = Shape3d::Sphere(Sphere3d::try_new(10.).unwrap());
    let rod = Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.1, 0.1)).unwrap());
    let plate = Shape3d::Box(Box3d::try_new(Vec3::new(3., 0.1, 2.)).unwrap());
    for (a, start, d, spin, b, target, interval) in [
        (
            &ball,
            Transform3 {
                p: Vec3::new(-2., 19.96, 0.),
                ..Transform3::IDENTITY
            },
            Vec3::X * 4.,
            Vec3::ZERO,
            &ball,
            Transform3::IDENTITY,
            0.18..0.19,
        ),
        (
            &rod,
            Transform3 {
                p: Vec3::Y * 0.646176,
                q: Quat::from_axis_angle(Vec3::Z, -0.6),
            },
            -Vec3::Y * 0.53,
            Vec3::Z * 0.7,
            &plate,
            Transform3 {
                p: Vec3::new(0.9, -0.1, 0.),
                ..Transform3::IDENTITY
            },
            0.86..0.95,
        ),
    ] {
        let mut expected = None;
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let cast = Motion::new(a, start, d, spin, target, 1., 128, mode).unwrap();
            assert!(!cast.convex_separated(b));
            let hit = cast
                .advance(
                    &convex(b, mode).unwrap(),
                    Some(b),
                    None,
                    BackFaceMode::DoubleSided,
                    None,
                )
                .unwrap();
            assert_eq!(hit.status, ShapeCastStatus::Hit);
            assert!(interval.contains(&hit.fraction), "{hit:?}");
            let mut actual = None;
            cast.visit(b, |h| actual = Some(h));
            assert_eq!(actual, Some(hit));
            let bits = (hit.fraction.to_bits(), hit.precise_fraction.to_bits());
            assert_eq!(*expected.get_or_insert(bits), bits);
        }
    }
}

#[test]
fn concave_overlaps_local_aabb_matches_surface_visit() {
    let hf = crate::HeightField3d::try_new(5, 5, Vec3::ONE, alloc::vec![0.0_f32; 25], None, None)
        .unwrap();
    let grid = crate::VoxelGrid3d::try_from_coords(Vec3::ONE, &[[1, 0, 1]]).unwrap();
    let empty_air = Aabb3::new(Vec3::new(0.5, 2.5, 0.5), Vec3::new(2.5, 3.5, 2.5));
    let touching = Aabb3::new(Vec3::new(0.5, -0.5, 0.5), Vec3::new(2.5, 0.5, 2.5));
    for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
        assert!(!hf.overlaps_local_aabb(empty_air, mode));
        assert!(hf.overlaps_local_aabb(touching, mode));
        assert!(!grid.overlaps_local_aabb(empty_air, mode));
        assert!(grid.overlaps_local_aabb(touching, mode));
        for area in [empty_air, touching] {
            let mut hf_hit = false;
            hf.visit(area, mode, |_| hf_hit = true);
            assert!(!hf_hit || hf.overlaps_local_aabb(area, mode));
            let mut vx_hit = false;
            grid.visit(area, mode, |_| vx_hit = true);
            assert!(!vx_hit || grid.overlaps_local_aabb(area, mode));
        }
    }
}

#[test]
fn rotating_pivot_sweep_is_bit_invariant_to_incumbent_cutoff() {
    let bullet = Shape3d::Sphere(crate::Sphere3d::try_new(0.46).unwrap());
    let target = Shape3d::Box(crate::Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let ta = Transform3 {
        p: Vec3::new(0.0, 3.5, 4.0),
        q: Quat::IDENTITY,
    };
    let tb = Transform3 {
        p: Vec3::new(0.25, 3.5, 0.0),
        q: Quat::from_axis_angle(Vec3::new(0.2, 0.9, 0.3).normalize_or_zero(), 0.35),
    };
    let d = Vec3::new(0.0, 0.0, -8.0);
    let target_spin = Vec3::new(0.4, -0.7, 0.25);

    let mut full = None;
    crate::sweep::visit_pivot_hits_3d_with_cutoff(
        &bullet,
        ta,
        d,
        Vec3::ZERO,
        Vec3::ZERO,
        &target,
        tb,
        target_spin,
        Vec3::ZERO,
        1.0,
        1.0,
        SimdMode::Scalar4,
        |h| full = Some(h),
    );
    let full = full.expect("expected rotating box hit");
    assert_eq!(full.status, ShapeCastStatus::Hit);
    assert!(full.fraction > 0.1 && full.fraction < 0.8);

    for cutoff in [
        full.fraction.next_up(),
        full.fraction + 0.05,
        full.fraction + 0.2,
        0.95,
    ] {
        let mut pruned = None;
        crate::sweep::visit_pivot_hits_3d_with_cutoff(
            &bullet,
            ta,
            d,
            Vec3::ZERO,
            Vec3::ZERO,
            &target,
            tb,
            target_spin,
            Vec3::ZERO,
            1.0,
            cutoff,
            SimdMode::Scalar4,
            |h| pruned = Some(h),
        );
        let pruned = pruned.expect("earlier hit must survive incumbent cutoff");
        assert_eq!(
            pruned.fraction.to_bits(),
            full.fraction.to_bits(),
            "cutoff {cutoff} shifted TOI bits"
        );
        assert_eq!(
            pruned.precise_fraction.to_bits(),
            full.precise_fraction.to_bits()
        );
        let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
        assert_eq!(bits(pruned.contact_normal), bits(full.contact_normal));
    }

    // A tighter cutoff strictly before the hit must prune it cleanly.
    let mut missed = None;
    crate::sweep::visit_pivot_hits_3d_with_cutoff(
        &bullet,
        ta,
        d,
        Vec3::ZERO,
        Vec3::ZERO,
        &target,
        tb,
        target_spin,
        Vec3::ZERO,
        1.0,
        full.fraction * 0.5,
        SimdMode::Scalar4,
        |h| missed = Some(h),
    );
    assert!(missed.is_none());
}
