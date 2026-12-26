//! Static CCD publication, scratch reuse and sleep eligibility regressions.
#![forbid(unsafe_code)]

use baryx_3d::*;

const DT: f32 = 1. / 60.;

#[cfg(feature = "std")]
#[global_allocator]
static ALLOC: core::disjoint::CountingSystem = core::disjoint::CountingSystem::new();

#[cfg(feature = "std")]
fn drop_scene(mode: SimdMode, count: usize) -> World3d {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mesh = TriMesh3d::try_new(
        vec![
            Vec3::new(-12., -0.12, -12.),
            Vec3::new(-12., -0.12, 12.),
            Vec3::new(12., 0.12, 12.),
            Vec3::new(12., 0.12, -12.),
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    w.attach_shape(floor, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
        .unwrap();
    for i in 0..count {
        let mut body =
            BodyDesc3d::dynamic_at(Vec3::new((i % 16) as f32 - 7.5, 1., (i / 16) as f32 - 5.));
        body.linear_velocity = Vec3::new(0.7, -48., 0.);
        body.angular_velocity = Vec3::Z * (2. + (i % 3) as f32);
        body.enable_sleep = false;
        let id = w.create_body(body).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap(),
        ));
        shape.enable_hit_events = true;
        w.attach_shape(id, shape).unwrap();
    }
    w
}

#[cfg(feature = "std")]
#[test]
fn sloped_mesh_impacts_match_ordered_sweeps_across_workers_and_simd() {
    // A no-op ordered hook forces the original serial CCD publication path.
    struct Ordered;
    impl PhysicsHooks3d for Ordered {
        fn modify_solver_contacts(&self, _: &mut SolverContact3d) {}
    }
    let run = |mode, scheduler: &dyn TaskScheduler, hooks: Option<&dyn PhysicsHooks3d>| {
        let mut world = drop_scene(mode, 144);
        world
            .step_with_options(DT, scheduler, &AllowAllContactFilter, hooks)
            .unwrap();
        let events = world.events().contacts.clone();
        assert!(
            events
                .iter()
                .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                .count()
                >= 128
        );
        (
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            events,
        )
    };
    let reference = run(SimdMode::Scalar4, &InlineScheduler, Some(&Ordered));
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(
                run(mode, &pool, None),
                reference,
                "{mode:?}, workers={workers}"
            );
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn replay_static_impacts_without_steady_state_allocations() {
    let mut w = drop_scene(SimdMode::Auto, 144);
    let pool = ResidentThreadPool::new(4);
    w.reserve_rollback_capacity(160, 160, 512, 8).unwrap();
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut tick = || {
        w.restore_snapshot(&snapshot).unwrap();
        w.step_with_scheduler(DT, &pool).unwrap();
        assert!(!w.events().contacts.is_empty());
    };
    for _ in 0..6 {
        tick();
    }
    let before = ALLOC.counts();
    for _ in 0..4 {
        tick();
    }
    let after = ALLOC.counts();
    if std::env::var_os("NEXTEST").is_some() {
        assert_eq!(before, after);
    }
}

#[test]
fn zero_eligible_sleep_recovers_after_edits_wakes_and_restore() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            sleep_time_threshold: 0.01,
            ..Default::default()
        },
    )
    .unwrap();
    let mut active = BodyDesc3d::dynamic_at(Vec3::X);
    active.enable_sleep = false;
    let active = w.create_body(active).unwrap();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(id), Some(false));
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(active), Some(true));
    w.wake_body(id).unwrap();
    w.set_body_can_sleep(id, false).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
    w.set_body_can_sleep(id, true).unwrap();
    w.set_body_can_sleep(id, true).unwrap();
    w.set_body_type(id, BodyType::Kinematic).unwrap();
    w.step(DT).unwrap();
    w.set_body_type(id, BodyType::Dynamic).unwrap();
    w.set_body_enabled(id, false).unwrap();
    w.step(DT).unwrap();
    w.set_body_enabled(id, true).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(id), Some(false));
    w.set_body_can_sleep(active, true).unwrap();
    w.restore_snapshot(&snapshot).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(active), Some(true));
    w.wake_body(id).unwrap();
    w.destroy_body(id).unwrap();
    w.step(DT).unwrap();
    let replacement = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(replacement), Some(false));
    assert_eq!(w.is_body_awake(active), Some(true));
}
