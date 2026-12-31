use super::*;
use crate::{Box3d, Sphere3d};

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
        let filtered = cast.cast_mesh_face(face, side, &mut BoxArcPlanes::default(), true);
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
                .linear_box_time(half - Vec3::splat(1e-4), tri.map(|v| v - shift))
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
