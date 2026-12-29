use super::*;

#[test]
fn diagnostic_stage_hashes_are_opt_in() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let scheduler = baryx_core::scheduler::InlineScheduler;
    for enabled in [false, true, false] {
        world.config.enable_determinism_log = enabled;
        world.step_with_scheduler(1.0 / 60.0, &scheduler).unwrap();
        assert_eq!(
            world.last_determinism_log().entries().len(),
            if enabled { 6 } else { 0 }
        );
    }
}

#[test]
fn slot_reuse_does_not_overwrite_snapshot_user_data() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let mut desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
    desc.user_data = 42;
    let original = world.create_body(desc).unwrap();
    let mut snap = World2dSnapshot::default();
    world.capture_snapshot(&mut snap);
    world.destroy_body(original).unwrap();
    desc.user_data = 77;
    assert_eq!(world.create_body(desc).unwrap().index, original.index);
    world.restore_snapshot(&snap).unwrap();
    world
        .step_with_scheduler(1.0 / 60.0, &baryx_core::scheduler::InlineScheduler)
        .unwrap();
    assert!(
        world
            .moved_bodies()
            .iter()
            .any(|b| b.body_id == original && b.user_data == 42)
    );
}

#[test]
fn reused_contact_lanes_clear_old_points_and_rolling_impulses() {
    use baryx_core::scheduler::InlineScheduler;
    use baryx_geom2d::{Box2d, Circle2d};
    let dt = 1. / 60.;
    let mut w = World2d::try_with_config(-Vec2::Y * 10., SolverConfig::default()).unwrap();
    let ground = w
        .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
        .unwrap();
    let rect = |x| ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(x, 0.5)).unwrap()));
    w.attach_shape(ground, rect(5.)).unwrap();
    let a = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0., 0.49)))
        .unwrap();
    let shape = w.attach_shape(a, rect(0.5)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(3., 0.49)))
        .unwrap();
    let other = w.attach_shape(b, rect(0.5)).unwrap();
    w.step_with_scheduler(dt, &InlineScheduler).unwrap();
    assert_eq!(w.contacts[0].manifold.point_count, 2);
    assert_eq!(
        w.solver_scratch
            .batches_by_color
            .iter()
            .flatten()
            .next()
            .unwrap()
            .lane_count,
        2
    );
    // Force the full rolling kernel through a second independent lane.
    let mut mixed = w.clone();
    mixed.shapes[other.index as usize].rolling_resistance = 0.3;
    for old in [0., 0.125, 0.] {
        for world in [&mut w, &mut mixed] {
            world.contacts[0].manifold.rolling_impulse = old;
            world.step_with_scheduler(dt, &InlineScheduler).unwrap();
            assert_eq!(world.contacts[0].manifold.rolling_impulse.to_bits(), 0);
        }
        let bits = |world: &World2d| {
            let (v, r) = world.body_velocity(a).unwrap();
            let tf = world.body_transform(a).unwrap();
            [v.x, v.y, r, tf.p.x, tf.p.y, tf.q.cos, tf.q.sin].map(f32::to_bits)
        };
        assert_eq!(bits(&w), bits(&mixed));
    }
    w.replace_shape(
        shape,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    let mut fresh = w.clone();
    fresh.solver_scratch = ScratchSolver2d::new_boxed();
    for world in [&mut w, &mut fresh] {
        world.step_with_scheduler(dt, &InlineScheduler).unwrap();
        assert_eq!(world.contacts[0].manifold.point_count, 1);
    }
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        fresh.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
}
