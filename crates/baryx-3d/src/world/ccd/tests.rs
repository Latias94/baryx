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

#[test]
fn exhausted_recasts_retain_only_certified_intervals() {
    let mut c = CcdScratch::default();
    c.recast_count.resize(2, 0);
    c.clamped.extend([false, true]);
    c.solid_time.extend([1., 0.25]);
    c.states.resize(
        2,
        BodyState3d {
            delta_pos: Vec3::X,
            delta_rot: Quat::from_axis_angle(Vec3::Y, 1.),
            ..Default::default()
        },
    );
    c.hits.resize(2, Ok(None));
    c.versions.resize(2, 0);
    let previous = c.states[1];
    for i in 0..2 {
        for _ in 0..4 {
            assert!(c.allow_recast(i));
        }
        assert!(!c.allow_recast(i));
        assert!(!c.allow_recast(i));
    }
    assert_eq!(c.states[0].delta_pos, Vec3::ZERO);
    assert_eq!(c.states[0].delta_rot, Quat::IDENTITY);
    assert_eq!(c.states[1].delta_pos, previous.delta_pos);
    assert_eq!(c.states[1].delta_rot, previous.delta_rot);
    assert_eq!(c.solid_time, [0., 0.25]);
    assert_eq!(c.versions, [1, 0]);
}
