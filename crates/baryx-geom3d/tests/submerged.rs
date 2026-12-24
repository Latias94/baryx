//! Independent hydrostatic volume and first-moment oracles.
use baryx_foundation::{
    error::PhysicsError,
    math::{DQuat, DVec3, Quat, Transform3, Vec3},
};
use baryx_geom3d::*;
use std::f64::consts::PI;

fn solids() -> [Shape3d; 6] {
    let h = Vec3::new(1., 3., 1.);
    [
        Shape3d::Box(Box3d::try_new(h).unwrap()),
        Shape3d::ConvexHull(ConvexHull3d::from_box(h).unwrap().into()),
        Shape3d::Scaled(
            ScaledShape3d::try_new(
                Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()),
                h * (-2.),
            )
            .unwrap()
            .into(),
        ),
        Shape3d::Cylinder(Cylinder3d::try_new(3., 1.).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(3., 1.).unwrap()),
        Shape3d::Sphere(Sphere3d::try_new(1.).unwrap()),
    ]
}
fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 1e-11 * (1. + y.abs()), "{x} != {y}");
}
fn near(x: Vec3, y: Vec3) {
    assert!((x - y).length() < 1e-6, "{x:?} != {y:?}");
}
fn cut(s: &Shape3d, p: Vec3, n: Vec3) -> SubmergedVolume3d {
    submerged_volume_3d(s, Transform3::IDENTITY, p, n).unwrap()
}

#[test]
fn quarters_and_tangency() {
    for (i, s) in solids().iter().enumerate() {
        let total = [24., 24., 24., 6. * PI, 22. * PI / 3., 4. * PI / 3.][i];
        for j in 0..=4 {
            let y = match i {
                4 => [-4., -11. / 6., 0., 11. / 6., 4.][j],
                5 => [-1., -0.34729636, 0., 0.34729636, 1.][j],
                _ => -3. + j as f32 * 1.5,
            };
            let part = cut(s, Vec3::Y * y, Vec3::Y);
            assert!(part.exact);
            close(part.total_volume, total);
            assert!((part.submerged_fraction - j as f32 * 0.25).abs() < 1e-7);
            if j == 0 || j == 4 {
                assert_eq!(
                    part.submerged_volume,
                    if j == 0 { 0. } else { part.total_volume }
                );
                near(part.center_of_buoyancy, Vec3::ZERO);
                continue;
            }
            let y = y as f64;
            let (volume, cy) = match i {
                4 => {
                    let height = 3. + y + 2. / 3.;
                    (
                        PI * height,
                        ((y * y - 9.) / 2. - (3. + 3. / 8.) * 2. / 3.) / height,
                    )
                }
                5 => (
                    PI * (1. + y) * (1. + y) * (2. - y) / 3.,
                    -0.75 * (1. - y) * (1. - y) / (2. - y),
                ),
                _ => (total * (3. + y) / 6., (y - 3.) * 0.5),
            };
            close(part.submerged_volume, volume);
            near(part.center_of_buoyancy, Vec3::Y * cy as f32);
        }
    }
}

#[test]
fn tilted_prisms_and_curves() {
    // Integrate vertical columns from -3 to k*x+b across the base. The
    // centroid depends only on base area and its second moment about Z.
    for degrees in [30., 45., 60.] {
        let tf = Transform3 {
            p: Vec3::new(1., 2., 3.),
            q: Quat::from_axis_angle(Vec3::Z, degrees * core::f32::consts::PI / 180.),
        };
        let q = DQuat::from_f32(tf.q).normalize_or_identity();
        let n = q.conjugate() * DVec3::Y;
        let k = -n.x / n.y;
        let b = 0.25 / n.y;
        for (i, shape) in solids().iter().enumerate() {
            let part = submerged_volume_3d(shape, tf, tf.p + Vec3::Y * 0.25, Vec3::Y).unwrap();
            if i == 5 {
                close(part.submerged_volume, PI * 1.25 * 1.25 * 1.75 / 3.);
                near(
                    part.center_of_buoyancy,
                    tf.p - Vec3::Y * (0.75 * 0.75 * 0.75 / 1.75),
                );
                continue;
            }
            let (area, second) = if i < 3 { (4., 4. / 3.) } else { (PI, PI / 4.) };
            let hemi = if i == 4 { 2. * PI / 3. } else { 0. };
            let v = area * (3. + b) + hemi;
            let m = DVec3::new(
                k * second,
                0.5 * ((b * b - 9.) * area + k * k * second) - hemi * 3.375,
                0.,
            );
            close(part.submerged_volume, v);
            near(
                part.center_of_buoyancy,
                tf.p + (q * (m / v)).sub_to_f32(DVec3::ZERO),
            );
        }
    }
}

#[test]
fn partial_end_caps_and_grazing_segments() {
    let shapes = solids();
    for slope in [1e-3, 1e-8, 1e-14, 1e-18] {
        let n = Vec3::new(slope, 1., 0.).normalize_or_zero();
        let wedge = cut(&shapes[3], -Vec3::Y * 3., n);
        let expected = 2. * n.x as f64 / (3. * n.y as f64);
        assert!(
            (wedge.submerged_volume / expected - 1.).abs() < 1e-10,
            "{wedge:?}"
        );
    }
    for (x, y, angle) in [
        (1., 1., PI / 4.),
        (3., 4., 0.6435011087932844),
        (4., 3., 0.9272952180016122),
    ] {
        let n = Vec3::new(x, y, 0.).normalize_or_zero();
        // A plane through the end center removes a wedge of the barrel
        // and includes a spherical lune with solid angle 2*angle.
        let barrel = 6. * PI - 2. * (n.x as f64 / n.y as f64) / 3.;
        let angle = if x == y {
            angle
        } else {
            angle + (n.x as f64 * y as f64 - n.y as f64 * x as f64) / 5.
        };
        close(cut(&shapes[3], Vec3::Y * 3., n).submerged_volume, barrel);
        close(
            cut(&shapes[4], Vec3::Y * 3., n).submerged_volume,
            barrel + 2. * (PI + angle) / 3.,
        );
    }
    let p = Vec3::X * (-0.5);
    let area = PI / 3. - 0.4330127018922193;
    close(cut(&shapes[3], p, Vec3::X).submerged_volume, 6. * area);
    close(
        cut(&shapes[4], p, Vec3::X).submerged_volume,
        6. * area + PI * 0.25 * 2.5 / 3.,
    );
    let n = Vec3::new(3., 4., 0.).normalize_or_zero();
    let p = -Vec3::Y * 4.;
    let h = 1. - DVec3::ZERO.offset(n).normalize_or_zero().y;
    close(
        cut(&shapes[4], p, n).submerged_volume,
        PI * h * h * (3. - h) / 3.,
    );
}

#[test]
fn complementary_random_planes_conserve_volume_and_moment() {
    let mut seed = 57u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as f32 / 2147483648. - 1.
    };
    let mut shapes = solids().to_vec();
    shapes.push(Shape3d::ConvexHull(
        ConvexHull3d::try_from_points(&[Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z], 0.)
            .unwrap()
            .into(),
    ));
    shapes.push(Shape3d::Capsule(
        Capsule3d::try_from_segment(Vec3::X, Vec3::Y + Vec3::Z, 0.5).unwrap(),
    ));
    for s in shapes {
        for _ in 0..64 {
            let tf = Transform3 {
                p: Vec3::new(0.25, -0.5, 1.),
                q: Quat::from_axis_angle(Vec3::X, random() * 3.),
            };
            let n = Vec3::new(random(), random(), random()).normalize_or_zero();
            let point = tf.p + n * (random() * 3.);
            let query = |normal| submerged_volume_3d(&s, tf, point, normal).unwrap();
            let (a, b) = (query(n), query(-n));
            close(a.total_volume, a.submerged_volume + b.submerged_volume);
            let m = |p: SubmergedVolume3d| {
                DVec3::ZERO.offset(p.center_of_buoyancy) * p.submerged_volume
            };
            let center = tf.p + tf.q.rotate(s.mass_properties(1.).center);
            assert!((m(a) + m(b) - DVec3::ZERO.offset(center) * a.total_volume).length() < 1e-5);
        }
    }
}

#[test]
fn coincident_vertices_edges_and_rounded_hull_core() {
    let h = ConvexHull3d::from_box(Vec3::splat(1.)).unwrap();
    let rounded = ConvexHull3d::try_from_points(h.vertices(), 0.1).unwrap();
    for hull in [h, rounded] {
        let exact = hull.radius() == 0.;
        let s = Shape3d::ConvexHull(hull.into());
        for n in [Vec3::Y, Vec3::X + Vec3::Y, Vec3::splat(1.)] {
            let n = n.normalize_or_zero();
            let a = cut(&s, Vec3::ZERO, n);
            assert_eq!(a.exact, exact);
            close(a.submerged_volume, 4.);
            assert_eq!(cut(&s, Vec3::splat(-1.), n).submerged_volume, 0.);
            assert_eq!(cut(&s, Vec3::splat(1.), n).submerged_volume, 8.);
        }
    }
}

#[test]
fn invalid_planes_shapes_and_open_surfaces() {
    let s = &solids()[0];
    for n in [
        Vec3::ZERO,
        Vec3::Y * 2.,
        Vec3::splat(f32::NAN),
        Vec3::splat(f32::INFINITY),
    ] {
        assert!(submerged_volume_3d(s, Transform3::IDENTITY, Vec3::ZERO, n).is_err());
    }
    let query = |s: &Shape3d| submerged_volume_3d(s, Transform3::IDENTITY, Vec3::ZERO, Vec3::Y);
    assert_eq!(
        query(&Shape3d::Sphere(Sphere3d {
            center: Vec3::ZERO,
            radius: 0.
        })),
        Err(PhysicsError::DegenerateShape)
    );
    for surface in [
        Shape3d::TriMesh(
            TriMesh3d::try_new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![[0, 1, 2]])
                .unwrap()
                .into(),
        ),
        Shape3d::Voxels(
            VoxelGrid3d::try_from_coords(Vec3::splat(1.), &[[0; 3]])
                .unwrap()
                .into(),
        ),
        Shape3d::HeightField(
            HeightField3d::try_new(2, 2, Vec3::splat(1.), vec![0.; 4], None, None)
                .unwrap()
                .into(),
        ),
    ] {
        assert_eq!(query(&surface), Err(PhysicsError::InvalidParameter));
    }
}
