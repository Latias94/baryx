//! Analytic geometry contracts for static planes, tapered capsules and editable compounds.
use baryx_foundation::{
    bvh::Ray3d,
    math::{Aabb3, Quat, Transform3, Vec3},
    simd::SimdMode,
};
use baryx_geom3d::*;
use std::f64::consts::PI;
const MODE: SimdMode = SimdMode::Auto;
const I: Transform3 = Transform3::IDENTITY;
fn at(p: Vec3) -> Transform3 {
    Transform3 { p, ..I }
}
fn plane() -> Shape3d {
    Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y * 8., 0.).unwrap())
}
fn ball() -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())
}
fn taper() -> Shape3d {
    Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.5, 0.5, 0.25).unwrap())
}
fn solids() -> [Shape3d; 7] {
    [
        ball(),
        Shape3d::Box(Box3d::try_new(Vec3::splat(1.)).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.5, 0.5).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(1., 0.5).unwrap()),
        taper(),
        Shape3d::ConvexHull(ConvexHull3d::from_box(Vec3::splat(1.)).unwrap().into()),
        Shape3d::Scaled(
            ScaledShape3d::try_new(taper(), Vec3::new(-1., 1., 1.))
                .unwrap()
                .into(),
        ),
    ]
}
#[test]
fn infinite_solid_queries_and_flat_patches() {
    assert!(HalfSpace3d::try_new(Vec3::ZERO, 1.).is_err());
    assert!(HalfSpace3d::try_new(Vec3::Y, f32::NAN).is_err());
    let h = plane();
    assert_eq!(h.compute_aabb(I), Aabb3::EMPTY);
    let origin = Vec3::new(10000., 3., 0.);
    let ray = Ray3d {
        origin,
        dir: -Vec3::Y * 2.,
        max_t: 2.,
    };
    let r = raycast_shape_3d(&h, I, ray, MODE).unwrap();
    assert_eq!(r.t, 1.5);
    assert_eq!(r.normal, Vec3::Y);
    let p = project_point_3d(&h, I, origin, MODE);
    assert_eq!(p.point, r.point);
    assert_eq!(p.distance, 3.);
    assert!(point_in_shape_3d(&h, I, r.point));
    assert!(!point_in_shape_3d(&h, I, origin));
    for (s, count) in solids().into_iter().zip([1, 4, 1, 4, 1, 4, 1]) {
        let tf = at(origin - Vec3::Y * 2.);
        let m = collide_shape_3d(&s, tf, &h, I, 0., MODE);
        assert_eq!(m.point_count, count);
        assert_eq!(m.normal, -Vec3::Y);
        assert_eq!(m, collide_shape_3d(&h, I, &s, tf, 0., MODE).flip());
        let hit = cast_shape_3d(&s, at(origin), -Vec3::Y * 4., &h, I, 1., MODE).unwrap();
        assert_eq!(hit.fraction, 0.5f32.next_down());
        assert_eq!(hit.contact_normal, Vec3::Y);
        let turn =
            cast_shape_nonlinear_3d(&s, at(origin), -Vec3::Y * 4., Vec3::Y, &h, I, 1., 64, MODE)
                .unwrap();
        assert_eq!(turn.status, ShapeCastStatus::Hit);
        assert!((turn.fraction - 0.5).abs() < 1e-5);
        assert!(cast_shape_3d(&s, at(origin), Vec3::Y, &h, I, 1., MODE).is_none());
    }
}
#[test]
fn capsule_and_containment_limits() {
    let ordinary = Shape3d::Capsule(Capsule3d::try_vertical(1., 0.5).unwrap());
    let sphere = Shape3d::Sphere(Sphere3d::try_new_at(Vec3::Y * 0.1, 1.).unwrap());
    for (c, s) in [
        (
            TaperedCapsule3d::try_vertical(1., 0.5, 0.5).unwrap(),
            ordinary,
        ),
        (
            TaperedCapsule3d::try_vertical(0.1, 0.3, 1.).unwrap(),
            sphere,
        ),
    ] {
        let t = Shape3d::TaperedCapsule(c);
        let tf = Transform3 {
            q: Quat::from_axis_angle(Vec3::X, 0.3),
            ..I
        };
        assert_eq!(t.compute_mass_properties(2.), s.compute_mass_properties(2.));
        assert_eq!(t.compute_aabb(tf), s.compute_aabb(tf));
        let ray = Ray3d {
            origin: Vec3::X * 3.,
            dir: -Vec3::X,
            max_t: 5.,
        };
        assert_eq!(
            raycast_shape_3d(&t, tf, ray, MODE),
            raycast_shape_3d(&s, tf, ray, MODE)
        );
        assert_eq!(
            collide_shape_3d(&t, tf, &ball(), I, 0., MODE),
            collide_shape_3d(&s, tf, &ball(), I, 0., MODE)
        );
        assert_eq!(
            submerged_volume_3d(&t, tf, Vec3::ZERO, Vec3::Y),
            submerged_volume_3d(&s, tf, Vec3::ZERO, Vec3::Y)
        );
    }
}
#[test]
fn cap_and_frustum_moments_and_tangency() {
    // Squared radii along Y are 1-y², (2+y)²/3 and 4-(y-2)².
    // Integrate on [-1,-1/2], [-1/2,1], [1,4] respectively.
    let c = TaperedCapsule3d::try_new(Vec3::ZERO, Vec3::Y * 2., 1., 2.).unwrap();
    let s = Shape3d::TaperedCapsule(c);
    let m = s.compute_mass_properties(1.);
    for (x, y) in [
        (m.mass, 71. * PI / 6.),
        (m.center.y, 1017. / 568.),
        (m.inertia.yy, 4313. * PI / 240.),
        (m.inertia.xx, 611491. * PI / 27264.),
    ] {
        assert!((x as f64 - y).abs() < 1e-5)
    }
    let wet = submerged_volume_3d(&s, I, Vec3::Y, Vec3::Y).unwrap();
    assert!(wet.exact);
    assert!((wet.submerged_volume - 17. * PI / 6.).abs() < 1e-10);
    assert!((wet.center_of_buoyancy.y - 45. / 136.).abs() < 1e-6);
    for n in [Vec3::X, Vec3::new(1., -2., 3.).normalize_or_zero()] {
        let a = submerged_volume_3d(&s, I, Vec3::Y, n).unwrap();
        let b = submerged_volume_3d(&s, I, Vec3::Y, -n).unwrap();
        assert!((a.submerged_volume + b.submerged_volume - a.total_volume).abs() < 1e-9);
        assert!(
            (a.center_of_buoyancy * a.submerged_fraction
                + b.center_of_buoyancy * b.submerged_fraction
                - m.center)
                .length()
                < 1e-5
        );
    }
    let r = raycast_shape_3d(
        &s,
        I,
        Ray3d {
            origin: Vec3::X * 3.,
            dir: -Vec3::X,
            max_t: 5.,
        },
        MODE,
    )
    .unwrap();
    assert!((r.point.x - 2. / 3f32.sqrt()).abs() < 1e-6);
    assert!((r.normal.y + 0.5).abs() < 1e-6);
    let p = project_point_3d(&s, I, r.point + r.normal * 0.2, MODE);
    assert!((p.point - r.point).length() < 1e-5);
    assert_eq!(c.support(Vec3::ZERO), c.a);
    let tie = TaperedCapsule3d::try_new(Vec3::ZERO, Vec3::new(1., 2., 0.), 1., 2.).unwrap();
    assert_eq!(tie.support(-Vec3::X), -Vec3::X);
}
#[test]
fn tapered_pairs_and_surfaces() {
    for s in solids() {
        assert!(
            overlap_shape_3d(&taper(), at(Vec3::X * 0.3), &s, I, MODE),
            "{s:?}"
        )
    }
    let mesh = TriMesh3d::try_new(
        vec![Vec3::ZERO, Vec3::Z * 4., Vec3::X * 4.],
        vec![[0, 1, 2]],
    )
    .unwrap();
    let terrain = HeightField3d::try_new(2, 2, Vec3::splat(4.), vec![0.; 4], None, None).unwrap();
    let grid = VoxelGrid3d::try_from_coords(Vec3::splat(4.), &[[0, 0, 0]]).unwrap();
    for (s, y) in [
        (Shape3d::TriMesh(mesh.into()), 0.),
        (Shape3d::HeightField(terrain.into()), 0.),
        (Shape3d::Voxels(grid.into()), 4.),
    ] {
        assert!(
            overlap_shape_3d(&taper(), at(Vec3::new(1., y + 0.95, 1.)), &s, I, MODE),
            "{s:?}"
        );
    }
}
#[test]
fn compound_parallel_axes_and_incremental_refit() {
    let mut c = MutableCompoundShape3d::new();
    assert!(c.add_child(plane(), I, 1.).is_err());
    let l = c.add_child(ball(), at(-Vec3::X), 1.).unwrap();
    let r = c.add_child(ball(), at(Vec3::X), 1.).unwrap();
    let unit = ball().compute_mass_properties(1.);
    let m = c.compute_mass_properties(1.);
    assert_eq!(m.center, Vec3::ZERO);
    assert_eq!(m.mass, 2. * unit.mass);
    assert!((m.inertia.yy - 2. * (unit.inertia.yy + unit.mass)).abs() < 1e-5);
    assert_eq!(c.compute_aabb(I).min.x, -2.);
    c.replace_child_transform(r, at(Vec3::X * 3.)).unwrap();
    assert_eq!(c.compute_aabb(I).max.x, 4.);
    assert_eq!(c.compute_mass_properties(1.).center, Vec3::X);
    c.remove_child(l).unwrap();
    assert!(c.remove_child(l).is_err());
    assert_eq!(c.compute_aabb(I).min.x, 2.);
    let fresh = c.add_child(ball(), I, 1.).unwrap();
    assert_ne!(l, fresh);
    assert_eq!(l.index, fresh.index);
    for i in 1..10 {
        c.add_child(ball(), at(Vec3::Y * i as f32), 1.).unwrap();
        assert_eq!(c.compute_aabb(I).max.y, i as f32 + 1.)
    }
}

#[test]
fn rotation_alone_crosses_the_plane() {
    let s = Shape3d::Capsule(Capsule3d::try_from_segment(-Vec3::X, Vec3::X, 0.25).unwrap());
    let hit = cast_shape_nonlinear_3d(
        &s,
        at(Vec3::Y * 0.75),
        Vec3::ZERO,
        Vec3::Z * std::f32::consts::FRAC_PI_2,
        &plane(),
        I,
        1.,
        64,
        MODE,
    )
    .unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Hit);
    assert!((hit.fraction - 1. / 3.).abs() < 1e-5);
}

#[test]
fn rotating_capsule_tied_support_is_conservative_for_reversed_endpoints() {
    for (a, b) in [(-Vec3::X, Vec3::X), (Vec3::X, -Vec3::X)] {
        let shape = Shape3d::Capsule(Capsule3d::try_from_segment(a, b, 0.01).unwrap());
        let hit = cast_shape_nonlinear_3d(
            &shape,
            at(Vec3::Y * 0.011),
            Vec3::ZERO,
            Vec3::Z * 0.3,
            &plane(),
            I,
            1.,
            64,
            MODE,
        );
        assert!(hit.is_some(), "endpoint order {a:?} -> {b:?}");
        assert_ne!(hit.unwrap().status, ShapeCastStatus::Separating);
    }
}

#[test]
fn box_triangle_large_coordinate_cancellation_keeps_contact() {
    let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(0.10001)).unwrap());
    let mesh = Shape3d::TriMesh(
        TriMesh3d::try_new(
            vec![
                Vec3::new(-256., 256.2, 0.),
                Vec3::new(256.2, -256., 0.),
                Vec3::new(256.2, 256.2, 0.),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap()
        .into(),
    );
    let manifold = collide_shape_3d(&cube, I, &mesh, I, 0.1, MODE);
    assert!(manifold.point_count > 0);
}

#[test]
fn far_single_compound_child_retains_mass() {
    let mut compound = MutableCompoundShape3d::new();
    compound
        .add_child(ball(), at(Vec3::X * 2.0e19), 1.)
        .unwrap();
    let mass = compound.compute_mass_properties(1.);
    assert!(mass.mass > 0.);
    assert!(mass.center.x.is_finite());
}

#[test]
fn compound_from_hulls_builds_valid_bounds_and_mass() {
    use baryx_foundation::error::PhysicsError;
    assert_eq!(
        MutableCompoundShape3d::from_hulls(&[]).unwrap_err(),
        PhysicsError::InvalidParameter
    );
    let left_pts = [
        Vec3::new(-2.0, -0.5, -0.5),
        Vec3::new(-1.0, -0.5, -0.5),
        Vec3::new(-2.0, 0.5, -0.5),
        Vec3::new(-1.0, 0.5, -0.5),
        Vec3::new(-2.0, -0.5, 0.5),
        Vec3::new(-1.0, -0.5, 0.5),
        Vec3::new(-2.0, 0.5, 0.5),
        Vec3::new(-1.0, 0.5, 0.5),
    ];
    let right_pts = left_pts.map(|p| p + Vec3::X * 3.0);
    let hulls = [
        ConvexHull3d::try_from_points(&left_pts, 0.0).unwrap(),
        ConvexHull3d::try_from_points(&right_pts, 0.0).unwrap(),
    ];
    let compound = MutableCompoundShape3d::from_hulls(&hulls).unwrap();
    assert_eq!(compound.child_count(), 2);
    let bounds = compound.compute_aabb(I);
    assert!((bounds.min.x + 2.0).abs() < 1e-5);
    assert!((bounds.max.x - 2.0).abs() < 1e-5);
    assert!((bounds.min.y + 0.5).abs() < 1e-5);
    assert!((bounds.max.y - 0.5).abs() < 1e-5);
    let mass = compound.compute_mass_properties(1.0);
    assert!((mass.mass - 2.0).abs() < 1e-4);
    assert!(mass.center.length() < 1e-5);

    let dense = MutableCompoundShape3d::from_hulls_with_density(&hulls, 3.0).unwrap();
    assert!((dense.compute_mass_properties(1.0).mass - 6.0).abs() < 1e-4);
    assert_eq!(
        MutableCompoundShape3d::from_hulls_with_density(&hulls, 0.0).unwrap_err(),
        PhysicsError::InvalidParameter
    );
    assert_eq!(
        MutableCompoundShape3d::from_hulls_with_density(&hulls, f32::NAN).unwrap_err(),
        PhysicsError::InvalidParameter
    );
}
#[test]
fn taper_validation_scaling_and_boundaries() {
    assert!(TaperedCapsule3d::try_vertical(1., 0.001, 0.5).is_err());
    assert!(TaperedCapsule3d::try_vertical(1., 0.5, f32::INFINITY).is_err());
    assert!(ScaledShape3d::try_new(taper(), Vec3::new(1., 2., 1.)).is_err());
    let s = Shape3d::Scaled(
        ScaledShape3d::try_new(taper(), Vec3::new(2., -2., 2.))
            .unwrap()
            .into(),
    );
    assert_eq!(
        s.compute_aabb(I),
        Aabb3::new(Vec3::new(-1., -1.5, -1.), Vec3::new(1., 2., 1.))
    );
    assert!(point_in_shape_3d(&s, I, Vec3::Y * 2.));
    assert!(!point_in_shape_3d(&s, I, Vec3::Y * 2.01));
    let mass = taper().compute_mass_properties(1.);
    let scaled = s.compute_mass_properties(1.);
    assert_eq!(scaled.center.y, -2. * mass.center.y);
    assert_eq!(scaled.inertia.xx, mass.inertia.xx * 32.);
    let hit = cast_shape_3d(&ball(), at(Vec3::Y * 5.), -Vec3::Y * 4., &s, I, 1., MODE).unwrap();
    assert_eq!(hit.status, ShapeCastStatus::Hit);
    assert!((hit.fraction - 0.5).abs() < 1e-5);
}
