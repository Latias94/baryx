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
        c.stop_recasts(i, 0., &[]);
    }
    assert_eq!(c.states[0].delta_pos, Vec3::ZERO);
    assert_eq!(c.states[0].delta_rot, Quat::IDENTITY);
    assert_eq!(c.states[1].delta_pos, previous.delta_pos);
    assert_eq!(c.states[1].delta_rot, previous.delta_rot);
    assert_eq!(c.solid_time, [0., 0.25]);
    assert_eq!(c.versions, [1, 0]);
}

#[test]
fn retry_frontier_clamps_free_bullets_even_without_a_queued_hit() {
    let mut c = CcdScratch::default();
    c.states.resize(2, BodyState3d::default());
    c.hits.resize(2, Ok(None));
    c.recast_count.extend([MAX_CCD_RECASTS_PER_BODY, 0]);
    c.clamped.resize(2, false);
    c.solid_time.resize(2, 1.);
    c.versions.resize(2, 0);
    assert!(!c.allow_recast(0));
    c.stop_recasts(
        0,
        0.25,
        &[(Vec3::Y, Quat::IDENTITY), (Vec3::X, Quat::IDENTITY)],
    );
    assert_eq!(c.states[0].delta_pos, Vec3::Y * 0.5);
    assert_eq!(c.solid_time[0], 0.25);
    // An unrelated free body is untouched by another body's recast cap until
    // global queue exhaustion explicitly invokes clamp_free on remaining bodies.
    assert!(!c.clamped[1]);
    c.clamp_free(
        1,
        0.25,
        &[(Vec3::Y, Quat::IDENTITY), (Vec3::X, Quat::IDENTITY)],
    );
    assert_eq!(c.states[1].delta_pos, Vec3::Y * 0.5);
    assert_eq!(c.solid_time[1], 0.25);
}
#[test]
fn sensor_target_moves_to_impact_then_waits() {
    let end = Quat::from_axis_angle(Vec3::Z, 1.);
    let sample = |t, stop| pipeline::sample_stopped(&[], 1, t, stop, Vec3::X, end);
    assert_eq!(sample(0.125, 0.25).0, Vec3::X * 0.5);
    for t in [0.25, 0.5, 1.] {
        assert_eq!(sample(t, 0.25), (Vec3::X, end));
    }
    assert_eq!(sample(0., 0.), (Vec3::X, end));
}
