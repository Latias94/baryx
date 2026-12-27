use super::*;

fn pose(p: Vec3) -> Transform3 {
    Transform3 {
        p,
        q: Quat::IDENTITY,
    }
}
fn sphere() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())
}
fn plane(n: Vec3, offset: f32) -> Shape3d {
    Shape3d::HalfSpace(HalfSpace3d::try_new(n, offset).unwrap())
}

#[test]
fn compound_uses_unrounded_child_distances() {
    let mut c = CompoundShape3d::new();
    for z in [0., 0.0007] {
        c.add_child(sphere(), pose(Vec3::Z * z), 2.).unwrap();
    }
    let h = project_point_compound_3d(&c, Transform3::default(), Vec3::Z * 50000., SimdMode::Auto)
        .unwrap();
    assert_eq!(h.subshape_id, 1);
    assert!((h.point.z - 0.5007).abs() < 1e-6);
}
#[test]
fn halo_uses_real_weld_distance() {
    for (offset, code) in [(1e-6, -1), (2e-5, 0)] {
        let delta = Vec3::X * offset;
        let mesh = TriMesh3d::try_new_with_ghost_halo(
            vec![Vec3::ZERO, Vec3::Z, Vec3::X],
            vec![[0, 1, 2]],
            vec![[Vec3::X + delta, Vec3::Z + delta, Vec3::X + Vec3::Z]],
        )
        .unwrap();
        assert_eq!(mesh.edge_angles()[0][1], code);
    }
}
#[test]
fn cyclic_sliver_sweeps_keep_nonzero_area() {
    let vertices = vec![
        Vec3::new(-50000., -50000., 0.),
        Vec3::ZERO,
        Vec3::new(50000., 50_000. + 1. / 64., 0.),
    ];
    for ids in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
        let mesh = Shape3d::TriMesh(Arc::new(
            TriMesh3d::try_new(vertices.clone(), vec![ids]).unwrap(),
        ));
        for &mode in MODES {
            let hit = cast_shape_3d(
                &sphere(),
                pose(Vec3::Z * 2.),
                -Vec3::Z * 3.,
                &mesh,
                Transform3::default(),
                1.,
                mode,
            )
            .unwrap();
            assert_eq!(hit.status, ShapeCastStatus::Hit);
            assert!((hit.fraction - 0.5).abs() < 1e-5, "{hit:?}");
        }
    }
}
#[test]
fn pivot_spin_and_rotating_plane() {
    let plane = plane(Vec3::Y, 0.);
    let arm = Vec3::X * 50.;
    let spin = Vec3::X * 137_f32.to_radians();
    let cast = |y| {
        cast_shape_about_pivot_3d(
            &sphere(),
            pose(arm + Vec3::Y * y),
            -Vec3::Y * 0.02,
            spin,
            arm,
            &plane,
            Transform3::default(),
            1.,
            SimdMode::Auto,
        )
        .unwrap()
    };
    let hit = cast(0.51);
    assert_eq!(hit.status, ShapeCastStatus::Hit);
    assert!((hit.fraction - 0.5).abs() < 1e-6, "{hit:?}");
    assert_eq!(cast(0.42).status, ShapeCastStatus::InitialOverlap);
    let mut hit = None;
    visit_pivot_hits_3d(
        &sphere(),
        pose(Vec3::Y * 2.),
        Vec3::ZERO,
        Vec3::ZERO,
        Vec3::ZERO,
        &plane,
        Transform3::default(),
        Vec3::Z * core::f32::consts::FRAC_PI_2,
        Vec3::ZERO,
        1.,
        SimdMode::Auto,
        |h| hit = Some(h),
    );
    let hit = hit.unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Hit);
    assert!((hit.fraction - 0.83913875).abs() < 1e-5, "{hit:?}");
    assert!((hit.surface_normal.y - 0.25).abs() < 1e-5);
}
#[test]
fn oblique_capsule_endpoint_reaches_past_axial_clearance() {
    let half = Vec3::new(0.000004, 10., 0.);
    let cap = Shape3d::Capsule(Capsule3d::try_from_segment(-half, half, 0.125).unwrap());
    let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
    let hit = cast_shape_3d(
        &cap,
        pose(Vec3::new(0.625002, 10., 2.)),
        -Vec3::Z * 3.,
        &cube,
        Transform3::default(),
        1.,
        SimdMode::Auto,
    )
    .unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Hit, "{hit:?}");
    assert!((hit.fraction - 0.5).abs() < 0.002, "{hit:?}");
}

#[test]
fn near_parallel_rods_have_a_separating_cross_axis() {
    let h = Vec3::new(25., 0.01, 0.01);
    let b = Transform3 {
        p: Vec3::new(0., 0.04, -0.04),
        q: Quat::from_axis_angle(Vec3::new(0., -1., 1.).normalize_or_zero(), 0.004),
    };
    for shape in [
        Shape3d::Box(Box3d::try_new(h).unwrap()),
        Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_box(h).unwrap())),
    ] {
        for &mode in MODES {
            let m = collide_shapes_3d(&shape, Transform3::IDENTITY, &shape, b, 0.002, mode);
            assert_eq!(m.point_count, 0, "{m:?}");
        }
    }
}
#[test]
fn coplanar_capsule_cores_only_penetrate_by_the_margins() {
    let cap = |d: Vec3| Capsule3d::try_from_segment(-d, d, 0.125).unwrap();
    let a = cap(Vec3::splat(1.));
    let b = cap(Vec3::new(1., -1., -1.));
    for angle in [0., 137_f32.to_radians()] {
        let tf = Transform3 {
            p: Vec3::ZERO,
            q: Quat::from_axis_angle(Vec3::X, angle),
        };
        let m = collide_convex_gjk_epa(&a, tf, &b, tf, 0.);
        assert_eq!(m.point_count, 1);
        assert!((m.points()[0].separation + 0.25).abs() < 1e-5, "{m:?}");
        assert!(m.normal.dot(tf.q.rotate(a.b)).abs() < 1e-5);
        assert!(m.normal.dot(tf.q.rotate(b.b)).abs() < 1e-5);
    }
}
#[test]
fn shallow_cylinder_support_and_cap_ids() {
    let c = Shape3d::Cylinder(Cylinder3d::try_new(1., 1.).unwrap());
    let patch = |degrees: f32, azimuth: f32, offset| {
        let (s, y) = sin_cos(degrees.to_radians());
        let (z, x) = sin_cos(azimuth.to_radians());
        collide_shapes_3d(
            &c,
            Transform3::IDENTITY,
            &plane(Vec3::new(s * x, y, s * z), offset),
            Transform3::IDENTITY,
            0.,
            SimdMode::Auto,
        )
    };
    let m = patch(4., 22.5, -1.065);
    assert_eq!(m.point_count, 1);
    assert!((m.points()[0].separation + 0.00232).abs() < 1e-5, "{m:?}");
    let a = patch(4.99, 90., -0.8);
    let b = patch(5.01, 90., -0.8);
    assert_eq!((a.point_count, b.point_count), (4, 4));
    for x in a.points() {
        for y in b.points() {
            if x.feature_id == y.feature_id {
                assert!((x.local_anchor_a - y.local_anchor_a).length() < 0.01);
            }
        }
    }
}
#[test]
fn skew_rounded_generators_retain_the_center_witness() {
    let c = Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(1., 0.5, 0.5, 0.125).unwrap());
    let b = Transform3 {
        p: Vec3::X * 0.999,
        q: Quat::from_axis_angle(Vec3::X, 0.08),
    };
    let m = collide_shapes_3d(&c, Transform3::IDENTITY, &c, b, 0., SimdMode::Auto);
    assert_eq!(m.point_count, 1, "{m:?}");
    for p in [m.points()[0].local_anchor_a, m.points()[0].local_anchor_b] {
        assert!(p.y.abs() < 1e-4 && (p.length() - 0.5).abs() < 1e-5, "{m:?}");
    }
}

#[test]
fn rounded_frustum_scale_and_spherical_limits() {
    use core::f64::consts::PI;
    for r in [1., 0.375, 2.5] {
        let ball = TaperedCylinder3d::try_new(r, r, r, r).unwrap();
        let shape = Shape3d::TaperedCylinder(ball);
        for scale in [Vec3::new(2., 3., 2.), Vec3::new(2., 2., 2.00001)] {
            assert!(ScaledShape3d::try_new(shape.clone(), scale).is_err());
        }
        assert!(ScaledShape3d::try_new(shape.clone(), Vec3::new(-2., 2., -2.)).is_ok());
        let p = shape.compute_mass_properties(1.);
        let radius = f64::from(r);
        assert!((ball.volume() - 4. * PI * radius.powi(3) / 3.).abs() < 1e-12);
        assert_eq!(p.center, Vec3::ZERO);
        for i in [p.inertia.xx, p.inertia.yy, p.inertia.zz] {
            assert!((f64::from(i) / (8. * PI * radius.powi(5) / 15.) - 1.).abs() < 1e-6);
        }
        let h = 2. * r;
        let rounded = Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(h + r, r, r, r).unwrap())
            .compute_mass_properties(2.);
        let capsule =
            Shape3d::Capsule(Capsule3d::try_vertical(h, r).unwrap()).compute_mass_properties(2.);
        for (x, y) in [
            (rounded.mass, capsule.mass),
            (rounded.inertia.xx, capsule.inertia.xx),
            (rounded.inertia.yy, capsule.inertia.yy),
        ] {
            assert!((x / y - 1.).abs() < 1e-5);
        }
    }
}
#[test]
fn fillet_moments_match_independent_disk_sums() {
    for (h, rt, rb, cr) in [
        (1., 0.4, 0.8, 0.02),
        (1.5, 0.4, 1.2, 0.05),
        (0.75, 0.8, 0., 0.18),
        (1.25, 0.875, 0.875, 0.5),
    ] {
        let c = TaperedCylinder3d::try_new(h, rt, rb, cr).unwrap();
        let p = Shape3d::TaperedCylinder(c).compute_mass_properties(2.);
        let mut sum = [0.; 4];
        let dy = 2. * f64::from(h) / 65536.;
        for i in 0..65536 {
            let y = (i as f64 + 0.5) * dy - f64::from(h);
            let r = c.radius_at_y(y);
            let dv = core::f64::consts::PI * r * r * dy;
            sum[0] += dv;
            sum[1] += dv * y;
            sum[2] += dv * (y * y + 0.25 * r * r);
            sum[3] += dv * 0.5 * r * r;
        }
        let shape = Shape3d::TaperedCylinder(c);
        for dir in [Vec3::Y, Vec3::new(3., 2., 1.).normalize_or_zero()] {
            let half =
                |n| submerged_volume_3d(&shape, Transform3::IDENTITY, Vec3::ZERO, n).unwrap();
            let (a, b) = (half(dir), half(-dir));
            assert!((a.submerged_volume + b.submerged_volume - c.volume()).abs() < 1e-10);
        }
        let y = sum[1] / sum[0];
        for (got, want) in [
            (c.volume(), sum[0]),
            (c.center_of_mass_y(), y),
            (f64::from(p.inertia.xx), 2. * (sum[2] - y * sum[1])),
            (f64::from(p.inertia.yy), 2. * sum[3]),
        ] {
            assert!((got - want).abs() < 2e-6, "{got} vs {want} for {c:?}");
        }
    }
}
#[test]
fn pivot_exposes_unresolved_advancement() {
    // The distant center starts at the bottom of its orbit. The speed
    // bound is large while the actual normal velocity starts at zero.
    let arm = -Vec3::Y * 50.;
    let hit = cast_shape_about_pivot_3d(
        &sphere(),
        pose(Vec3::Y * 0.5001),
        Vec3::ZERO,
        Vec3::Z * 2.,
        arm,
        &plane(Vec3::Y, 0.),
        Transform3::IDENTITY,
        1.,
        SimdMode::Auto,
    );
    assert_eq!(hit.unwrap().status, ShapeCastStatus::IterationCap);
}

#[test]
fn valid_mesh_beyond_default_vertex_budget_requires_explicit_opt_in() {
    use baryx_foundation::{BinaryLimitKind, PhysicsError, binary::BinaryLimits};
    // An ordered, sparse vertex buffer keeps this a linear-time fixture and
    // exercises the real default ceiling independently of the byte budget.
    let limit = BinaryLimits::default().max_vertices;
    let requested = limit + 1;
    let mut vertices: Vec<_> = (0..requested)
        .map(|i| Vec3::X * (i as f32 * 0.25))
        .collect();
    vertices[1].z = 0.5;
    let blob = CookedTriMeshBlob::cook(&TriMesh3d::try_new(vertices, vec![[0, 1, 2]]).unwrap());
    let bytes = blob.to_bytes();
    // The sparse fixture exceeds both ceilings. Verify byte rejection first, then isolate vertices.
    let defaults = BinaryLimits::default();
    assert_eq!(
        CookedTriMeshBlob::load_bytes(bytes).unwrap_err(),
        PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::TotalBytes,
            limit: defaults.max_total_bytes,
            requested: bytes.len()
        }
    );
    let byte_limits = BinaryLimits {
        max_total_bytes: bytes.len(),
        ..defaults
    };
    let error = CookedTriMeshBlob::load_bytes_with_limits(bytes, byte_limits).unwrap_err();
    assert_eq!(
        error,
        PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::Vertices,
            limit,
            requested
        }
    );
    assert!(error.to_string().contains("max_vertices"));
    let limits = BinaryLimits {
        max_vertices: requested,
        ..byte_limits
    };
    assert_eq!(
        CookedTriMeshBlob::load_bytes_with_limits(bytes, limits)
            .unwrap()
            .vertices()
            .len(),
        requested
    );
    assert_eq!(
        CookedTriMeshBlob::load_bytes_unchecked(bytes)
            .unwrap()
            .vertices()
            .len(),
        requested
    );
}
