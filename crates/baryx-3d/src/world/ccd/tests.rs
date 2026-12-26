use super::*;
#[test]
fn slop_tracks_opposite_corner_across_rotation() {
    let box_shape = Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.1, 0.1)).unwrap());
    let still = (Vec3::ZERO, Quat::IDENTITY);
    let crossing = |angle, drop| {
        fraction_plus_slop(
            (0., still, still),
            ::core::iter::once((
                1.,
                (-Vec3::Y * drop, Quat::from_axis_angle(Vec3::Z, angle)),
                still,
            )),
            Vec3::Y,
            Vec3::ZERO,
            Vec3::ZERO,
            Some(Support {
                shape: &box_shape,
                arm: Vec3::ZERO,
                base: Quat::from_axis_angle(Vec3::Z, -0.6),
            }),
            0.005,
        )
    };
    // The original low corner rises away. Only the opposite corner
    // crosses the budget as the box rotates through horizontal.
    let t = crossing(0.7, 0.53);
    assert!((0.86..0.95).contains(&t), "{t}");
    // Tangential/separating linear motion never triggers a false crossing.
    assert_eq!(crossing(0., -0.01), 1.);
    assert_eq!(crossing(0., 0.), 1.);
}
