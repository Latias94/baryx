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
    assert_eq!(w.solver_scratch.batches.first().unwrap().lane_count, 2);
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
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        fresh.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[cfg(feature = "std")]
#[test]
fn rotated_pyramid_replays_across_resident_widths_and_simd_modes() {
    use baryx_core::scheduler::ResidentThreadPool;
    use baryx_foundation::simd::SimdMode;
    let mut w = World2d::try_with_config(
        -Vec2::Y * 10.,
        SolverConfig {
            enable_sleeping: false,
            min_parallel_color_constraints: 32,
            ..Default::default()
        },
    )
    .unwrap();
    let rect = |x| {
        ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::new(x, 0.5)).unwrap(),
        ))
    };
    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0., -0.5)))
        .unwrap();
    w.attach_shape(floor, rect(20.)).unwrap();
    for y in 0..20 {
        for x in 0..20 - y {
            let mut desc = BodyDesc2d::dynamic_at(Vec2::new(
                x as f32 + (y as f32 - 19.) * 0.5,
                y as f32 + 0.495,
            ));
            desc.rotation = Rot2::from_radians(((x * 5 + y * 3) % 7) as f32 * 0.0005);
            let id = w.create_body(desc).unwrap();
            w.attach_shape(id, rect(0.499)).unwrap();
        }
    }
    w.step(1. / 60.).unwrap();
    assert!(w.contacts.len() > 256);
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut expected = None;
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            w.restore_snapshot(&snap).unwrap();
            w.config.simd_mode = mode;
            let mut trace = [[0; 32]; 2];
            for digest in &mut trace {
                w.step_with_scheduler(1. / 60., &pool).unwrap();
                *digest = w.state_digest(DigestMode::ExactInternal).unwrap();
            }
            assert_eq!(*expected.get_or_insert(trace), trace, "{workers} {mode:?}");
        }
    }
}
