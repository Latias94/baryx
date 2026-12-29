//! Analytic containment versus the wide projection oracle.
use baryx_foundation::{
    math::{Rot2, Transform2, Vec2},
    simd::SimdMode,
};
use baryx_geom2d::{Box2d, Capsule2d, Circle2d, Shape2d, point_in_shape_2d, try_project_point_2d};

#[test]
fn primitive_containment_matches_boundary_projection() {
    for shape in [
        Shape2d::Box(Box2d::try_new(Vec2::new(1., 2.)).unwrap()),
        Shape2d::Circle(Circle2d::try_new_at(Vec2::X, 1.).unwrap()),
        Shape2d::Capsule(Capsule2d::try_vertical(1., 1.).unwrap()),
    ] {
        for q in [Rot2::IDENTITY, Rot2::from_radians(0.73)] {
            for p in [
                Vec2::ZERO,
                Vec2::new(100_000., -100_000.),
                Vec2::splat(f32::MAX),
            ] {
                let tf = Transform2 { p, q };
                for local in [
                    Vec2::ZERO,
                    Vec2::X,
                    Vec2::new(1., 2.),
                    Vec2::Y * 2.,
                    Vec2::X * 2.,
                    Vec2::splat(3.),
                ] {
                    let x = tf.transform_point(local);
                    for point in [
                        x,
                        Vec2::new(x.x.next_up(), x.y),
                        Vec2::new(x.x.next_down(), x.y),
                    ] {
                        let oracle = try_project_point_2d(&shape, tf, point, SimdMode::Scalar4)
                            .is_some_and(|h| h.is_inside);
                        assert_eq!(
                            point_in_shape_2d(&shape, tf, point),
                            oracle,
                            "{shape:?} {tf:?} {point:?}"
                        );
                    }
                }
            }
        }
    }
}
