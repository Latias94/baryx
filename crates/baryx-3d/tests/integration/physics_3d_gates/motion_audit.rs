use super::*;
use std::cell::{Cell, RefCell};
fn shot(p: Vec3, v: Vec3) -> BodyDesc3d {
    let mut d = BodyDesc3d::dynamic_at(p);
    d.is_bullet = true;
    d.linear_velocity = v;
    d
}
fn platform(w: &mut World3d, d: BodyDesc3d) -> (BodyId, ShapeId) {
    let (b, s) = add(w, d, cube(Vec3::new(3., 0.1, 3.)));
    w.set_one_way_surface(s, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    (b, s)
}
fn ground(w: &mut World3d) -> ShapeId {
    platform(w, BodyDesc3d::static_at(Vec3::ZERO)).1
}
#[test]
fn invalid_ccd_hook_rolls_back_then_retries() {
    struct Hook(bool);
    impl PhysicsHooks3d for Hook {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            if self.0 {
                c.restitution = f32::NAN;
            }
        }
    }
    let mut w = world(Vec3::ZERO);
    let mut cfg = *w.config();
    cfg.enable_determinism_log = true;
    w.set_config(cfg).unwrap();
    floor(&mut w);
    let (other, _) = add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(5., 5., 0.)),
        unit(),
    );
    w.set_body_linear_velocity(other, Vec3::X).unwrap();
    w.set_body_angular_velocity(other, Vec3::Z).unwrap();
    tick(&mut w, 1);
    let (id, _) = add(&mut w, shot(Vec3::Y * 2., -Vec3::Y * 240.), ball());
    let epoch = w.sync_queries().unwrap().epoch;
    let log = w.last_determinism_log().entries().to_vec();
    let before = digest(&w);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    assert_eq!(
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Hook(true)),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(digest(&w), before);
    assert_eq!(epoch, w.query_view().unwrap().epoch);
    assert_eq!(log, w.last_determinism_log().entries());
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Hook(false))
        .unwrap();
    let h = digest(&w);
    assert!(pos(&w, id).y >= 0.4999);
    w.restore_snapshot(&snap).unwrap();
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Hook(false))
        .unwrap();
    assert_eq!(digest(&w), h);
}
#[test]
fn sliding_bullet_finds_wall_after_mesh_floor() {
    let mut w = world(Vec3::ZERO);
    let mut v = vec![];
    for (x, y) in [(-5., 0.), (0., 0.), (0., 4.)] {
        for z in [-3., 3.] {
            v.push(Vec3::new(x, y, z));
        }
    }
    let m = TriMesh3d::try_new(v, vec![[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]]).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::TriMesh(m.into())),
    );
    let mut d = ball();
    d.friction = 0.;
    let (id, _) = add(&mut w, shot(Vec3::new(-2., 0.5, 0.), Vec3::X * 240.), d);
    tick(&mut w, 1);
    assert!((pos(&w, id).x + 0.5).abs() < 0.001, "{:?}", pos(&w, id));
}
#[test]
fn bullet_hits_active_targets_without_one_way() {
    for d in [
        BodyDesc3d::kinematic_at(Vec3::ZERO),
        BodyDesc3d::dynamic_at(Vec3::ZERO),
    ] {
        let mut w = world(Vec3::ZERO);
        add(&mut w, d, cube(Vec3::new(0.01, 2., 2.)));
        let (id, _) = add(&mut w, shot(-Vec3::X * 2., Vec3::X * 240.), ball());
        tick(&mut w, 1);
        assert!((pos(&w, id).x + 0.51).abs() < 0.001);
    }
}
fn offset(x: f32) -> ShapeDesc3d {
    let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.12).unwrap()));
    d.local_transform.p = Vec3::X * x;
    d
}
#[test]
fn four_segment_rotation_keeps_positive_270_degree_path() {
    let mut w = world(Vec3::ZERO);
    let mut c = *w.config();
    c.substeps = 4;
    w.set_config(c).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(1., 1., 0.)),
        cube(Vec3::splat(0.1)),
    );
    let mut d = shot(Vec3::ZERO, Vec3::ZERO);
    d.angular_velocity = Vec3::Z * (1.5 * std::f32::consts::PI / DT);
    let (id, _) = add(&mut w, d, offset(1.414));
    w.attach_shape(id, offset(-1.414)).unwrap();
    tick(&mut w, 1);
    let axis = w.body_transform(id).unwrap().q.rotate(Vec3::X);
    assert!(axis.x > 0.7 && axis.y > 0.3, "{axis:?}");
}
#[test]
fn rising_platform_sweeps_awake_and_sleeping_balls() {
    for asleep in [false, true] {
        for reverse in [false, true] {
            let mut w = World3d::new();
            w.set_gravity(Vec3::ZERO).unwrap();
            let mut base = None;
            if reverse {
                base = Some(platform(&mut w, BodyDesc3d::kinematic_at(-Vec3::Y * 2.)).0);
            }
            let (id, _) = add(&mut w, BodyDesc3d::default(), ball());
            let base =
                base.unwrap_or_else(|| platform(&mut w, BodyDesc3d::kinematic_at(-Vec3::Y * 2.)).0);
            if asleep {
                tick(&mut w, 90);
                assert_eq!(w.is_body_awake(id), Some(false));
            }
            w.set_kinematic_target(base, Vec3::Y * 2., Quat::IDENTITY)
                .unwrap();
            tick(&mut w, 1);
            assert!(w.body_velocity(id).unwrap().0.y > 200.);
            assert!(pos(&w, id).y > 2.59);
        }
    }
}
#[test]
fn intrinsic_sphere_offset_uses_solid_side() {
    for y in [-1., -2.41] {
        let mut w = world(Vec3::ZERO);
        ground(&mut w);
        let d = ShapeDesc3d::new(Shape3d::Sphere(
            Sphere3d::try_new_at(Vec3::Y * 3., 0.5).unwrap(),
        ));
        let (id, _) = add(&mut w, shot(Vec3::Y * y, -Vec3::Y * 180.), d);
        tick(&mut w, 1);
        if y == -1. {
            assert!((pos(&w, id).y + 2.4).abs() < 0.001);
        } else {
            assert!(!w.events().contacts.is_empty());
            assert!(w.body_velocity(id).unwrap().0.y > -2.);
        }
    }
}
#[test]
fn ceiling_truncation_latches_actual_passage() {
    let mut w = world(Vec3::ZERO);
    ground(&mut w);
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::Y * 0.9),
        cube(Vec3::new(2., 0.1, 2.)),
    );
    let (id, _) = add(&mut w, shot(-Vec3::Y * 2., Vec3::Y * 240.), ball());
    tick(&mut w, 1);
    assert!((pos(&w, id).y - 0.3).abs() < 0.001);
    w.set_body_linear_velocity(id, -Vec3::Y * 120.).unwrap();
    tick(&mut w, 1);
    assert!(pos(&w, id).y < -1.6);
}
#[test]
fn speculative_gap_clears_passage_before_reversal() {
    let mut w = world(Vec3::ZERO);
    ground(&mut w);
    let (id, _) = add(&mut w, shot(-Vec3::Y, Vec3::Y * 72.), ball());
    tick(&mut w, 1);
    w.set_body_linear_velocity(id, Vec3::Y * 24.6).unwrap();
    tick(&mut w, 1);
    assert!((pos(&w, id).y - 0.61).abs() < 0.0001);
    w.set_body_linear_velocity(id, -Vec3::Y * 120.).unwrap();
    tick(&mut w, 1);
    assert!(pos(&w, id).y > 0.59);
}
#[test]
fn one_way_cow_failure_preserves_contacts() {
    let mut w = world(Vec3::ZERO);
    let (_, s) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), unit());
    let (_, a) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.99), ball());
    tick(&mut w, 1);
    w.reserve_rollback_capacity(2, 2, 4, 0).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let h = digest(&w);
    assert_eq!(
        w.set_one_way_surface(s, Some(OneWaySurface3d { normal: Vec3::Y })),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(h, digest(&w));
    assert_eq!(w.manifold_count(a, s), 1);
}
#[test]
fn unrelated_sensor_detach_preserves_passage() {
    let mut w = world(Vec3::ZERO);
    ground(&mut w);
    let (id, _) = add(&mut w, shot(-Vec3::Y, Vec3::Y * 72.), ball());
    let mut sensor = offset(4.);
    sensor.is_sensor = true;
    let child = w.attach_shape(id, sensor).unwrap();
    tick(&mut w, 1);
    w.detach_shape(child).unwrap();
    w.set_body_linear_velocity(id, -Vec3::Y * 120.).unwrap();
    tick(&mut w, 1);
    assert!(pos(&w, id).y < -1.7);
}
#[test]
fn disabled_contacts_do_not_wake_sleepers_or_repeat_hooks() {
    struct Ignore(Cell<usize>);
    impl PhysicsHooks3d for Ignore {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            self.0.set(self.0.get() + 1);
            c.enabled = false;
        }
    }
    for one_way in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let (id, _) = add(&mut w, BodyDesc3d::default(), ball());
        tick(&mut w, 90);
        assert_eq!(w.is_body_awake(id), Some(false));
        let d = BodyDesc3d::kinematic_at(Vec3::Y * 0.55);
        if one_way {
            platform(&mut w, d);
            // Editing the platform wakes overlaps immediately. Isolate the next
            // contact pass from that explicit host edit.
            assert_eq!(w.is_body_awake(id), Some(true));
            w.set_body_sleeping(id, true).unwrap();
        } else {
            add(&mut w, d, unit());
        }
        let h = Ignore(Cell::new(0));
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
            .unwrap();
        assert_eq!(h.0.get(), usize::from(!one_way));
        assert_eq!(w.is_body_awake(id), Some(false));
    }
}
#[test]
fn contact_latch_replays_and_resets_on_separation() {
    #[derive(Default)]
    struct Hook(RefCell<Vec<([ShapeId; 2], u64)>>);
    impl PhysicsHooks3d for Hook {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.latch_state += 1;
            c.enabled = false;
        }
        fn pre_solve(&self, c: &SolverContact3d) {
            self.0.borrow_mut().push((c.contact_id(), c.latch_state));
        }
    }
    let mut w = world(Vec3::ZERO);
    floor(&mut w);
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.49), ball());
    add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(2., 0.49, 0.)),
        ball(),
    );
    let h = Hook::default();
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
        .unwrap();
    let first = h.0.take();
    assert_eq!(first.len(), 2);
    assert!(first[0].0 < first[1].0);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
        .unwrap();
    let expected = digest(&w);
    assert_eq!(h.0.take()[0].1, 2);
    w.restore_snapshot(&snap).unwrap();
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
        .unwrap();
    assert_eq!(expected, digest(&w));
    assert_eq!(h.0.take()[0].1, 2);
    w.set_body_transform(id, Vec3::Y * 0.51, Quat::IDENTITY)
        .unwrap();
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
        .unwrap();
    let reset = h.0.take();
    assert_eq!(reset[0].1, 1);
}
#[test]
fn eccentric_linear_impact_adds_spin() {
    let mut w = world(Vec3::ZERO);
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::X),
        cube(Vec3::new(0.25, 0.05, 1.)),
    );
    let (id, _) = add(&mut w, shot(Vec3::Y * 2., -Vec3::Y * 240.), offset(1.));
    w.attach_shape(id, offset(-1.)).unwrap();
    tick(&mut w, 1);
    assert!(w.body_velocity(id).unwrap().1.z > 1.);
}

#[test]
fn rejected_mesh_primitive_does_not_mask_second_wall() {
    struct RejectFirst(Cell<bool>);
    impl PhysicsHooks3d for RejectFirst {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            if c.normal.x.abs() > 0.9 {
                self.0.set(true);
                c.enabled = false;
            }
        }
    }
    let mut w = world(Vec3::ZERO);
    let vertices = vec![
        Vec3::new(-1., -4., -4.),
        Vec3::new(-1., 4., -4.),
        Vec3::new(-1., 0., 4.),
        Vec3::new(-4., -4., 1.),
        Vec3::new(4., -4., 1.),
        Vec3::new(0., 4., 1.),
    ];
    let mesh = TriMesh3d::try_new(vertices, vec![[0, 1, 2], [3, 4, 5]]).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())),
    );
    let d = Vec3::X + Vec3::Z;
    let (id, _) = add(&mut w, shot(-d * 2., d * 240.), ball());
    let hook = RejectFirst(Cell::new(false));
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &hook)
        .unwrap();
    assert!(hook.0.get());
    assert!((pos(&w, id).z - 0.5).abs() < 0.001);
}
#[test]
fn spinning_kinematic_sweep_wakes_sleeper_once() {
    struct Count(Cell<usize>);
    impl PhysicsHooks3d for Count {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, _: &mut SolverContact3d) {
            self.0.set(self.0.get() + 1);
        }
    }
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let (bar, _) = add(
        &mut w,
        BodyDesc3d::kinematic_at(Vec3::ZERO),
        cube(Vec3::new(2., 0.05, 0.05)),
    );
    let (ball, _) = add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(1., 1., 0.)),
        ball(),
    );
    tick(&mut w, 90);
    assert_eq!(w.is_body_awake(ball), Some(false));
    w.set_kinematic_target(
        bar,
        Vec3::ZERO,
        Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2),
    )
    .unwrap();
    let hook = Count(Cell::new(0));
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &hook)
        .unwrap();
    assert_eq!(hook.0.get(), 1);
    assert_eq!(w.is_body_awake(ball), Some(true));
    assert!(w.body_velocity(ball).unwrap().0.y > 1.);
}

#[cfg(feature = "std")]
#[test]
fn parallel_ccd_matches_serial_with_moving_targets_and_hit_events() {
    const COUNT: usize = 200;
    let run = |simd_mode, scheduler: &dyn TaskScheduler| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode,
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let (wall, _) = add(
            &mut w,
            BodyDesc3d::kinematic_at(Vec3::ZERO),
            cube(Vec3::new(0.01, 100., 2.)),
        );
        let mut shots = Vec::new();
        for i in 0..COUNT {
            let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap()));
            shape.enable_hit_events = true;
            let p = Vec3::new(-1., i as f32 * 0.25, 0.);
            shots.push(add(&mut w, shot(p, Vec3::X * 120.), shape).0);
        }
        w.set_kinematic_target(wall, Vec3::X * 0.125, Quat::IDENTITY)
            .unwrap();
        w.step_with_scheduler(DT, scheduler).unwrap();
        assert!(
            shots
                .iter()
                .all(|&id| w.body_velocity(id).unwrap().0.x < 7.6)
        );
        assert_eq!(
            w.events()
                .contacts
                .iter()
                .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                .count(),
            COUNT
        );
        (digest(&w), w.events().contacts.clone())
    };
    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for n in 1..=16 {
        let scheduler = ResidentThreadPool::new(n);
        assert_eq!(run(SimdMode::Wide4, &scheduler), reference);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(run(SimdMode::Avx2, &scheduler), reference);
    }
}
