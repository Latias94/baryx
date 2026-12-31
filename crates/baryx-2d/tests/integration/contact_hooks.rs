//! Contact policy, rollback and post-commit impulse contracts.
use baryx_2d::prelude::*;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, Ordering};

const _: () = {
    assert!(size_of::<World2d>() <= 4096);
    #[cfg(feature = "f64-world")]
    assert!(size_of::<World2dF64>() <= 4096);
};

const DT: f32 = 1. / 60.;

fn world() -> World2d {
    World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap()
}

fn add(w: &mut World2d, body: BodyDesc2d, enabled: bool) -> (BodyId, ShapeId) {
    let b = w.create_body(body).unwrap();
    let mut d = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap()));
    assert!(!d.enable_contact_hooks);
    d.enable_contact_hooks = enabled;
    (b, w.attach_shape(b, d).unwrap())
}

fn pair(w: &mut World2d, y: f32, ccd: bool, enabled: bool) -> [(BodyId, ShapeId); 2] {
    let origin = Vec2::Y * y;
    let target = add(w, BodyDesc2d::dynamic_at(origin), enabled);
    let shot = add(
        w,
        BodyDesc2d {
            is_bullet: ccd,
            linear_velocity: Vec2::X * if ccd { 120. } else { 3. },
            ..BodyDesc2d::dynamic_at(origin - Vec2::X * if ccd { 1. } else { 0.5 })
        },
        false,
    );
    [target, shot]
}

#[derive(Default)]
struct Filter(AtomicU32);
impl PureParallelContactFilter for Filter {
    fn should_collide(&self, a: ShapeId, _: BodyId, _: u64, _: ShapeId, _: BodyId, _: u64) -> bool {
        self.0.fetch_or(1 << (a.index % 32), Ordering::Relaxed);
        true
    }
}

#[derive(Default)]
struct Probe {
    scope: ContactHookScope,
    filter: Filter,
    modified: Cell<usize>,
    ordered: Cell<usize>,
    report: bool,
    mode: ContactResponseMode,
    scale: ContactMassScale2d,
    solved: RefCell<Vec<(ShapeId, ShapeId, bool, ContactImpulse2d)>>,
}
impl PhysicsHooks2d for Probe {
    fn pair_filter(&self) -> &dyn PureParallelContactFilter {
        &self.filter
    }
    fn hook_scope(&self) -> ContactHookScope {
        self.scope
    }
    fn modify_solver_contacts(&self, pair: ContactContext2d, out: &mut SolverContact2d) {
        assert!(pair.a.0 < pair.b.0);
        assert_eq!(out.mode, ContactResponseMode::Solve);
        assert!(out.mass_scale.is_identity() && !out.report_solved);
        self.modified.set(self.modified.get() + 1);
        out.mass_scale = self.scale;
        out.mode = self.mode;
    }
    fn ordered_pre_solve(&self, _: ContactContext2d, out: &mut SolverContact2d, _: &mut u64) {
        self.ordered.set(self.ordered.get() + 1);
        out.report_solved = self.report;
    }
    fn on_contact_solved(&self, pair: ContactContext2d, impulse: ContactImpulse2d) {
        assert_eq!(pair.normal, impulse.normal);
        self.solved
            .borrow_mut()
            .push((pair.a.0, pair.b.0, pair.continuous, impulse));
    }
}

#[test]
fn scope_leaves_tier_one_unconditional_and_reporting_is_per_pair() {
    for scope in [ContactHookScope::OptInShapes, ContactHookScope::All] {
        for report in [false, true] {
            let mut w = world();
            let h = Probe {
                scope,
                report,
                ..Default::default()
            };
            let mut expected = Vec::new();
            for (i, ccd) in [true, false, false, true].into_iter().enumerate() {
                let enabled = i < 2;
                let [(_, a), (_, b)] = pair(&mut w, i as f32 * 3., ccd, enabled);
                if enabled || scope == ContactHookScope::All {
                    expected.push((a, b, ccd));
                }
            }
            w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
            assert_eq!(h.filter.0.load(Ordering::Relaxed), 0b0101_0101);
            assert_eq!(h.modified.get(), expected.len());
            assert_eq!(h.ordered.get(), expected.len());
            let solved = h.solved.borrow();
            if !report {
                assert!(solved.is_empty());
                continue;
            }
            assert_eq!(solved.len(), expected.len());
            for (&(a, b, ccd, impulse), key) in solved.iter().zip(expected) {
                assert_eq!((a, b, ccd), key);
                assert_eq!(Some(impulse), w.contact_impulse(a, b, 0));
                if ccd {
                    assert!(impulse.load > 0.);
                }
            }
        }
    }
}

#[test]
fn toggle_is_durable_and_wakes_only_on_change() {
    let mut w = world();
    let (body, id) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::ZERO), false);
    w.set_body_sleeping(body, true).unwrap();
    w.set_shape_contact_hooks(id, false).unwrap();
    assert_eq!(w.is_body_awake(body), Some(false));
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.set_shape_contact_hooks(id, true).unwrap();
    assert_eq!(w.is_body_awake(body), Some(true));
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.set_shape_contact_hooks(id, false).unwrap();
    assert_ne!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    w.set_shape_contact_hooks(id, true).unwrap();
    w.sync_queries().unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    w.restore_snapshot(&snap).unwrap();
    assert!(!w.shape(id).unwrap().enable_contact_hooks);
    w.decode_binary_state(&bytes).unwrap();
    assert!(w.shape(id).unwrap().enable_contact_hooks);
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    let mut out = Vec::new();
    w.encode_binary_state(&mut out).unwrap();
    assert_eq!(bytes, out);
    w.capture_snapshot(&mut snap);
    w.set_shape_contact_hooks(id, false).unwrap();
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    assert!(w.shape(id).unwrap().enable_contact_hooks);
    w.detach_shape(id).unwrap();
    assert_eq!(
        w.set_shape_contact_hooks(id, true),
        Err(PhysicsError::InvalidHandle)
    );
}

#[test]
fn scaled_momentum_matches_inverse_mass_ratio_across_backends() {
    for scale in [
        ContactMassScale2d::new(0., 1., 0., 1.),
        ContactMassScale2d::new(2., 0.5, 0.5, 2.),
    ] {
        let run = |simd_mode, scheduler: &dyn TaskScheduler| {
            let mut w = World2d::try_with_config(
                Vec2::ZERO,
                SolverConfig {
                    simd_mode,
                    min_parallel_color_constraints: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            let h = Probe {
                scale,
                report: true,
                ..Default::default()
            };
            let mut bodies = Vec::new();
            for i in 0..18 {
                let ccd = i == 0;
                let [(a, _), (b, _)] = pair(&mut w, i as f32 * 2., ccd, true);
                bodies.push((a, b, ccd));
            }
            w.step_with_hooks(DT, scheduler, &h).unwrap();
            assert_eq!(h.solved.borrow().len(), bodies.len());
            for (a, b, ccd) in bodies {
                let va = w.body_velocity(a).unwrap().0.x;
                let vb = w.body_velocity(b).unwrap().0.x;
                let dv = if ccd { 120. } else { 3. } - vb;
                assert!(dv > 0.);
                if scale.inv_mass[0] == 0. {
                    assert_eq!(va, 0.);
                } else {
                    assert!((va - 4. * dv).abs() < 0.0001, "{ccd} {va} {vb}");
                }
            }
            (
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                h.solved.into_inner(),
            )
        };
        let baseline = run(SimdMode::Scalar4, &InlineScheduler);
        assert_eq!(run(SimdMode::Wide4, &InlineScheduler), baseline);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(run(SimdMode::Avx2, &InlineScheduler), baseline);
        #[cfg(feature = "std")]
        for workers in 1..=16 {
            assert_eq!(
                run(SimdMode::Auto, &ResidentThreadPool::new(workers)),
                baseline
            );
        }
    }
}

#[test]
fn pull_only_publishes_on_commit() {
    let mut w = world();
    pair(&mut w, 0., true, true);
    pair(&mut w, 3., false, true);
    let h = Probe {
        report: true,
        ..Default::default()
    };
    let mut other = w.clone();
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    let expected = h.solved.take();
    assert_eq!(expected.len(), 2);
    for abort in [true, false] {
        let mut step = other
            .begin_step_with_hooks(DT, &InlineScheduler, &h)
            .unwrap();
        while step.continue_step().unwrap() {}
        assert!(h.solved.borrow().is_empty());
        if abort {
            step.abort_step().unwrap();
        } else {
            step.finish_step().unwrap();
        }
    }
    assert_eq!(expected, h.solved.take());
    assert_eq!(diff_world_state_2d(&w, &other), None);
}

#[test]
fn hook_overlap_transitions_survive_replay_and_response_changes() {
    let mut w = world();
    let (_, a) = add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), false);
    let (visitor, b) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::X * 0.4), true);
    let h = Probe {
        mode: ContactResponseMode::Sensor,
        report: true,
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    let enter = w.events().sensors[0];
    assert!(enter.entered);
    assert_eq!((enter.sensor_shape, enter.visitor_shape), (a, b));
    assert!(w.events().contacts.is_empty());
    assert_eq!(w.contact_impulse(a, b, 0), None);
    assert_eq!(w.body_velocity(visitor), Some((Vec2::ZERO, 0.)));
    assert!(h.solved.borrow().is_empty());
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    for binary in [true, false] {
        if binary {
            w.decode_binary_state(&bytes).unwrap();
        } else {
            w.restore_snapshot(&snap).unwrap();
        }
        let mut out = Vec::new();
        w.encode_binary_state(&mut out).unwrap();
        if binary {
            assert_eq!(bytes, out);
        }
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert!(w.events().sensors.is_empty());
        w.set_body_transform(
            visitor,
            Transform2 {
                p: Vec2::X * 3.,
                ..Transform2::IDENTITY
            },
        )
        .unwrap();
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(w.events().sensors.len(), 1);
        assert!(!w.events().sensors[0].entered);
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert!(w.events().sensors.is_empty());
    }
    w.restore_snapshot(&snap).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(!w.events().sensors[0].entered);
    assert_eq!(w.events().contacts[0].kind, ContactEventKind::Begin);
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    assert_eq!(w.events().contacts[0].kind, ContactEventKind::End);
    assert!(w.events().sensors[0].entered);
}

#[test]
fn stationary_speculative_gap_has_no_solved_callback() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            linear_slop: 0.005,
            speculative_distance: 0.02,
            ..Default::default()
        },
    )
    .unwrap();
    let (_, a) = add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), true);
    let (_, b) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::Y * 0.51), false);
    let h = Probe {
        report: true,
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    assert_eq!(h.modified.get(), 1);
    assert_eq!(w.contact_impulse(a, b, 0).unwrap().load, 0.);
    assert!(w.events().contacts.is_empty());
    assert!(h.solved.borrow().is_empty());
}

#[test]
fn disabled_rows_drop_warm_load_and_recover_across_widths() {
    let run = |simd_mode| {
        let mut w = World2d::try_with_config(
            -Vec2::Y * 10.,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let base = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let floor = w
            .attach_shape(
                base,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(2., 0.25)).unwrap())),
            )
            .unwrap();
        let (body, ball) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::Y * 0.5), true);
        let mut h = Probe {
            report: true,
            ..Default::default()
        };
        for _ in 0..12 {
            w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        }
        assert!(w.contact_impulse(floor, ball, 0).unwrap().load > 0.);
        h.solved.borrow_mut().clear();
        h.scale = ContactMassScale2d::new(0., 0., 0., 0.);
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        let unloaded = w.contact_impulse(floor, ball, 0).unwrap();
        assert_eq!(
            unloaded,
            ContactImpulse2d {
                normal: unloaded.normal,
                ..Default::default()
            }
        );
        assert_eq!(h.solved.take(), [(floor, ball, false, unloaded)]);
        assert!(w.body_velocity(body).unwrap().0.y < -0.15);
        assert_eq!(w.is_body_awake(body), Some(true));
        let free = w.state_digest(DigestMode::ExactInternal).unwrap();
        h.scale = ContactMassScale2d::default();
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        let restored = w.contact_impulse(floor, ball, 0).unwrap();
        assert!(restored.load > 0.);
        assert_eq!(h.solved.take(), [(floor, ball, false, restored)]);
        (
            free,
            restored,
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };
    assert_eq!(run(SimdMode::Scalar4), run(SimdMode::Auto));
}

#[test]
fn disabled_tangent_and_rolling_drop_cached_impulses_under_normal_load() {
    let mut w = World2d::try_with_config(-Vec2::Y * 10., SolverConfig::default()).unwrap();
    let base = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let mut slab = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(2., 0.25)).unwrap()));
    slab.rolling_resistance = 0.05;
    let floor = w.attach_shape(base, slab).unwrap();
    let (_, ball) = add(
        &mut w,
        BodyDesc2d {
            locked_axes: LockedAxes2d::LOCK_LIN_X,
            angular_velocity: 10.,
            ..BodyDesc2d::dynamic_at(Vec2::Y * 0.5)
        },
        true,
    );
    w.step(DT).unwrap();
    let before = w.contact_impulse(floor, ball, 0).unwrap();
    assert!(before.friction != 0. && before.rolling != 0.);
    let h = Probe {
        scale: ContactMassScale2d::new(1., 1., 0., 0.),
        report: true,
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    let after = w.contact_impulse(floor, ball, 0).unwrap();
    assert!(after.load > 0.);
    assert_eq!((after.friction, after.rolling), (0., 0.));
    assert_eq!(h.solved.take(), [(floor, ball, false, after)]);
}

#[test]
fn sleeping_hook_overlap_counts_after_each_restore() {
    let mut w = world();
    add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), true);
    let (body, _) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::Y * 0.45), false);
    let h = Probe {
        mode: ContactResponseMode::Sensor,
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    w.set_body_sleeping(body, true).unwrap();
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    for binary in [false, true] {
        if binary {
            w.decode_binary_state(&bytes).unwrap();
        } else {
            w.restore_snapshot(&snap).unwrap();
        }
        assert_eq!(
            w.count_awake_candidate_pairs_up_to(0),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            w.validate_rollback_capacity(2, 2, 0, 0),
            Err(PhysicsError::CapacityExceeded)
        );
        w.reserve_rollback_capacity(2, 2, 0, 0).unwrap();
        assert_eq!(
            w.step_with_hooks(DT, &InlineScheduler, &h),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(w.count_awake_candidate_pairs_up_to(1), Ok(1));
        w.validate_rollback_capacity(2, 2, 1, 0).unwrap();
        w.reserve_rollback_capacity(2, 2, 1, 0).unwrap();
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(w.is_body_awake(body), Some(false));
        assert!(w.events().sensors.is_empty());
    }
}

#[test]
fn capped_spinning_arm_requires_confirmed_sensor_transit() {
    use baryx_2d::geom::{ShapeCastStatus2d, cast_relative_2d};
    let arm = Shape2d::Box(Box2d::try_new(Vec2::new(20., 0.05)).unwrap());
    let disk = Shape2d::Circle(Circle2d::try_new(0.05).unwrap());
    let offset = Vec2::new(0.04, 0.15);
    for (angle, expected) in [(0.5, 0), (1., 1), (2.4, 2)] {
        let hit = cast_relative_2d(
            &arm,
            Transform2::IDENTITY,
            Vec2::ZERO,
            Vec2::ZERO,
            angle,
            &disk,
            offset.into(),
            Rot2::IDENTITY,
            Vec2::ZERO,
            0.,
            1.,
            128,
        )
        .unwrap();
        assert_eq!(hit.status, ShapeCastStatus2d::IterationCap);
        assert!(hit.separation > 0.);
        let mut w = world();
        let body = w
            .create_body(BodyDesc2d {
                angular_velocity: angle / DT,
                is_bullet: true,
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        let target = w.create_body(BodyDesc2d::static_at(offset)).unwrap();
        w.attach_shape(body, ShapeDesc2d::new(arm.clone())).unwrap();
        let mut sensor = ShapeDesc2d::new(disk.clone());
        sensor.enable_contact_hooks = true;
        w.attach_shape(target, sensor).unwrap();
        let h = Probe {
            mode: ContactResponseMode::Sensor,
            ..Default::default()
        };
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(h.modified.get(), 1, "angle {angle}");
        assert_eq!(w.events().sensors.len(), expected, "angle {angle}");
        for (i, event) in w.events().sensors.iter().enumerate() {
            assert_eq!(event.entered, i == 0);
        }
    }
}

#[test]
fn swept_pair_budgets_are_atomic_and_include_discrete_contacts() {
    for (speed, discrete, mode, required) in [
        (60., false, ContactResponseMode::Sensor, 1),
        (60., true, ContactResponseMode::Sensor, 2),
        (120., false, ContactResponseMode::Sensor, 1),
        (120., true, ContactResponseMode::Solve, 2),
    ] {
        let mut w = world();
        let [(_, a), (bullet, b)] = pair(&mut w, 0., true, true);
        w.set_body_velocity(bullet, Vec2::X * speed, 0.).unwrap();
        if discrete {
            pair(&mut w, 3., false, false);
        }
        let h = Probe {
            mode,
            report: true,
            ..Default::default()
        };
        w.reserve_rollback_capacity(4, 4, required - 1, 0).unwrap();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            w.step_with_hooks(DT, &InlineScheduler, &h),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        assert!(w.events().sensors.is_empty() && w.events().contacts.is_empty());
        assert!(h.solved.borrow().is_empty());
        w.reserve_rollback_capacity(4, 4, required, 0).unwrap();
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        if mode == ContactResponseMode::Sensor {
            let events = &w.events().sensors;
            assert_eq!(events.len(), if speed == 60. { 1 } else { 2 });
            assert!(events[0].entered);
            assert_eq!((events[0].sensor_shape, events[0].visitor_shape), (a, b));
        } else {
            assert!(w.contact_impulse(a, b, 0).unwrap().load > 0.);
            assert!(h.solved.borrow()[0].2);
        }
    }
}

#[test]
fn swept_sensors_distinguish_pass_through_and_persistent_overlap() {
    for speed in [60., 120.] {
        let mut w = world();
        let [(_, a), (bullet, b)] = pair(&mut w, 0., true, true);
        w.set_body_velocity(bullet, Vec2::X * speed, 0.).unwrap();
        let h = Probe {
            mode: ContactResponseMode::Sensor,
            report: true,
            ..Default::default()
        };
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(w.body_velocity(bullet).unwrap().0.x, speed);
        assert_eq!(w.contact_impulse(a, b, 0), None);
        assert!(h.solved.borrow().is_empty());
        let events = &w.events().sensors;
        assert_eq!(events.len(), if speed == 60. { 1 } else { 2 });
        assert!(
            events
                .iter()
                .all(|e| (e.sensor_shape, e.visitor_shape) == (a, b))
        );
        assert_eq!(events.iter().filter(|e| e.entered).count(), 1);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        w.decode_binary_state(&bytes).unwrap();
        w.set_body_velocity(bullet, Vec2::ZERO, 0.).unwrap();
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert!(w.events().sensors.is_empty());
    }
}

#[test]
fn invalid_hook_edits_are_transactional() {
    struct Bad(u8);
    impl PhysicsHooks2d for Bad {
        fn ordered_pre_solve(&self, _: ContactContext2d, out: &mut SolverContact2d, _: &mut u64) {
            match self.0 {
                0 => out.mass_scale.inv_mass[0] = f32::NAN,
                1 => out.mass_scale.inv_mass[1] = -0.1,
                2 => out.mass_scale.inv_inertia[1] = 1_000_001.,
                3 => out.friction = 1_000_001.,
                4 => out.restitution = 1.1,
                _ => out.tangent_velocity = -1_000_001.,
            }
        }
    }
    for ccd in [false, true] {
        let mut w = world();
        pair(&mut w, 0., ccd, true);
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        for n in 0..6 {
            let error = if n == 0 {
                PhysicsError::NonFinite
            } else {
                PhysicsError::InvalidParameter
            };
            assert_eq!(w.step_with_hooks(DT, &InlineScheduler, &Bad(n)), Err(error));
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        }
    }
}

#[test]
fn sleeping_hook_overlap_stays_live_until_policy_changes() {
    let mut w = world();
    let (_, floor) = add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), true);
    let (body, ball) = add(&mut w, BodyDesc2d::dynamic_at(Vec2::Y * 0.45), false);
    let h = Probe {
        mode: ContactResponseMode::Sensor,
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    assert!(w.events().sensors[0].entered);
    w.set_body_sleeping(body, true).unwrap();
    for _ in 0..3 {
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(w.is_body_awake(body), Some(false));
        assert!(w.events().sensors.is_empty());
    }
    w.set_shape_contact_hooks(floor, false).unwrap();
    assert_eq!(w.is_body_awake(body), Some(true));
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(!w.events().sensors[0].entered);
    assert_eq!(w.manifold_count(floor, ball), 1);
}

#[test]
fn only_requested_solving_pairs_publish() {
    struct Selective(ShapeId, ShapeId, Cell<usize>);
    impl PhysicsHooks2d for Selective {
        fn modify_solver_contacts(&self, pair: ContactContext2d, out: &mut SolverContact2d) {
            assert!(pair.a.0 <= self.1);
            out.report_solved = pair.a.0 == self.0 || pair.a.0 == self.1;
            if pair.a.0 == self.1 {
                out.mode = ContactResponseMode::Ignore;
            }
        }
        fn on_contact_solved(&self, pair: ContactContext2d, _: ContactImpulse2d) {
            assert_eq!(pair.a.0, self.0);
            self.2.set(self.2.get() + 1);
        }
    }
    for ccd in [false, true] {
        let mut w = world();
        let [(_, a), _] = pair(&mut w, 0., ccd, true);
        pair(&mut w, 2., !ccd, true);
        let [(_, ignored), (_, other)] = pair(&mut w, 4., ccd, true);
        pair(&mut w, 6., ccd, false);
        let h = Selective(a, ignored, Cell::new(0));
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(h.2.get(), 1);
        assert!(w.events().sensors.is_empty());
        assert_eq!(w.manifold_count(ignored, other), 0);
    }
}

#[test]
fn angular_scale_freezes_only_the_selected_response() {
    for ccd in [false, true] {
        let run = |inertia| {
            let mut w = world();
            add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), true);
            let (body, _) = add(
                &mut w,
                BodyDesc2d {
                    is_bullet: ccd,
                    linear_velocity: Vec2::X * if ccd { 120. } else { 3. },
                    ..BodyDesc2d::dynamic_at(-Vec2::X * if ccd { 1. } else { 0.5 })
                },
                false,
            );
            w.set_body_mass_properties(body, 1., Vec2::Y * 0.1, 0.25)
                .unwrap();
            let h = Probe {
                scale: ContactMassScale2d::new(1., 1., 1., inertia),
                ..Default::default()
            };
            w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
            w.body_velocity(body).unwrap()
        };
        let (velocity, spin) = run(0.);
        assert_eq!(spin, 0.);
        assert!(velocity.x < 1.);
        assert!(run(1.).1.abs() > 0.01);
    }
}

#[test]
fn two_point_elastic_batches_match_across_widths_and_replay() {
    let run = |simd_mode| {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        for i in 0..17 {
            let offset = Vec2::X * (i as f32 * 3.);
            for (y, speed) in [(0., 0.), (1., -6.)] {
                let b = w
                    .create_body(BodyDesc2d {
                        linear_velocity: Vec2::Y * speed,
                        ..BodyDesc2d::dynamic_at(offset + Vec2::Y * y)
                    })
                    .unwrap();
                let mut d =
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
                d.enable_contact_hooks = y == 1.;
                d.restitution = 0.5;
                w.attach_shape(b, d).unwrap();
            }
        }
        let h = Probe {
            scale: ContactMassScale2d::new(2., 0.5, 0.25, 1.5),
            report: true,
            ..Default::default()
        };
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        let mut count = 0;
        w.visit_contact_manifolds(|_, _, m| {
            assert_eq!(m.point_count, 2);
            count += 1;
        });
        assert_eq!(count, 17);
        for &(a, b, _, impulse) in h.solved.borrow().iter() {
            assert_eq!(w.contact_impulse(a, b, 0), Some(impulse));
            assert!(impulse.load > 0.);
        }
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut restored = world();
        restored.decode_binary_state(&bytes).unwrap();
        w.step(DT).unwrap();
        restored.step(DT).unwrap();
        assert_eq!(diff_world_state_2d(&w, &restored), None);
        (
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            h.solved.into_inner(),
        )
    };
    let baseline = run(SimdMode::Scalar4);
    assert_eq!(run(SimdMode::Wide4), baseline);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run(SimdMode::Avx2), baseline);
}

#[test]
fn restoring_identity_mass_never_replays_scaled_friction() {
    const H: f32 = 1. / 64.;
    for simd_mode in [SimdMode::Scalar4, SimdMode::Auto] {
        for spill in [false, true] {
            let mut w = World2d::try_with_config(
                -Vec2::Y * 8.,
                SolverConfig {
                    simd_mode,
                    substeps: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            let body = w
                .create_body(BodyDesc2d {
                    fixed_rotation: true,
                    linear_velocity: Vec2::X * 0.125,
                    ..BodyDesc2d::dynamic_at(Vec2::Y * 0.5)
                })
                .unwrap();
            let mut disk = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
            disk.friction = 1.;
            disk.enable_contact_hooks = true;
            let ball = w.attach_shape(body, disk).unwrap();
            w.set_body_mass_properties(body, 1., Vec2::ZERO, 1.)
                .unwrap();
            let floor = |w: &mut World2d, gap: f32| {
                let base = w
                    .create_body(BodyDesc2d::static_at(Vec2::new(0., -0.5 - gap)))
                    .unwrap();
                let mut slab =
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(4., 0.5)).unwrap()));
                slab.friction = 1.;
                w.attach_shape(base, slab).unwrap()
            };
            // Earlier speculative rows share this body and exhaust every graph color.
            if spill {
                for _ in 0..32 {
                    floor(&mut w, 0.012);
                }
            }
            let ground = floor(&mut w, 0.);
            let mut h = Probe::default();
            h.scale.inv_mass[0] = 1. / 1024.;
            w.step_with_hooks(H, &InlineScheduler, &h).unwrap();
            let load = w.contact_impulse(ball, ground, 0).unwrap();
            assert!(load.load >= 127. && load.friction.abs() >= 127., "{load:?}");
            if spill {
                assert_eq!(h.modified.get(), 33);
            }
            let x = w.body_transform(body).unwrap().p.x;
            h.scale = ContactMassScale2d::default();
            w.step_with_hooks(H, &InlineScheduler, &h).unwrap();
            assert_eq!(w.body_velocity(body).unwrap().0, Vec2::ZERO);
            assert_eq!(w.body_transform(body).unwrap().p.x, x);
        }
    }
}

#[test]
fn ignored_or_sensor_tile_cannot_weld_away_solid_neighbor() {
    cross_filtered_seam(false);
}

#[test]
fn cached_hook_veto_keeps_swept_seam_solid() {
    cross_filtered_seam(true);
}

fn cross_filtered_seam(swept: bool) {
    for mode in [ContactResponseMode::Ignore, ContactResponseMode::Sensor] {
        let mut w = World2d::new();
        let mut tile = |x, enabled| {
            let base = w
                .create_body(BodyDesc2d::static_at(Vec2::new(x, -0.5)))
                .unwrap();
            let mut s = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1., 0.5)).unwrap()));
            s.friction = 0.;
            s.enable_contact_hooks = enabled;
            w.attach_shape(base, s).unwrap()
        };
        tile(-1., true);
        let right = tile(1., false);
        // At y=0.5199 the left face is speculative but the right corner
        // is outside the 0.02 band. Only a continuous hit can support it.
        let body = w
            .create_body(BodyDesc2d {
                is_bullet: swept,
                linear_velocity: Vec2::new(0.5, if swept { -6. } else { 0. }),
                ..BodyDesc2d::dynamic_at(Vec2::new(-0.02, if swept { 0.5199 } else { 0.499 }))
            })
            .unwrap();
        let ball = w
            .attach_shape(
                body,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
        let h = Probe {
            mode,
            ..Default::default()
        };
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert!(h.modified.get() > 0);
        assert!(
            w.contact_impulse(right, ball, 0)
                .is_some_and(|imp| imp.load > 0.),
            "{mode:?} swept={swept}"
        );
        for _ in 0..20 {
            assert!(w.body_transform(body).unwrap().p.y >= 0.494);
            w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        }
        assert!(w.body_transform(body).unwrap().p.x > 0.);
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn far_overlapping_circles_keep_their_latch() {
    struct Latch(Cell<u64>);
    impl PhysicsHooks2d for Latch {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, _: ContactContext2d, out: &mut SolverContact2d) {
            self.0.set(out.latch_state);
            out.latch_state += 1;
            out.mode = ContactResponseMode::Ignore;
        }
    }
    let mut w = World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
    for x in [50_000.001_8, 50_000.501_99] {
        let body = w
            .create_body_f64(DVec2::new(x, 0.), BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        w.attach_shape(
            body,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.2502).unwrap())),
        )
        .unwrap();
    }
    let hook = Latch(Cell::new(u64::MAX));
    for expected in 0..3 {
        w.step_with_hooks(DT, &InlineScheduler, &hook).unwrap();
        assert_eq!(hook.0.get(), expected);
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn far_one_way_passage_survives_until_clearance_in_f64() {
    let mut w = World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
    let plat_body = w
        .create_body_f64(
            DVec2::new(0., 50_000.001_8),
            BodyDesc2d::static_at(Vec2::ZERO),
        )
        .unwrap();
    let plat = w
        .attach_shape(
            plat_body,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.2502).unwrap())),
        )
        .unwrap();
    w.set_one_way_surface(
        plat,
        Some(OneWaySurface2d {
            normal: Vec2::Y,
            tolerance: 0.01,
        }),
    )
    .unwrap();
    let mover = w
        .create_body_f64(
            DVec2::new(0., 50_000.501_99),
            BodyDesc2d {
                linear_velocity: Vec2::new(0., -0.25),
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            },
        )
        .unwrap();
    w.attach_shape(
        mover,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.2502).unwrap())),
    )
    .unwrap();
    w.request_drop_through(mover, plat).unwrap();
    for _ in 0..6 {
        w.step(DT).unwrap();
        assert!(w.events().contacts.is_empty());
        assert!(w.body_velocity(mover).unwrap().0.y <= -0.24);
    }
    assert!(w.body_transform_f64(mover).unwrap().p.y < 50_000.48);
}

#[test]
fn zero_mobility_ccd_stops_both_awake_circles_at_impact() {
    let mut w = world();
    let bullet = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::X * 180.,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    let target = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::X * 1.001))
        .unwrap();
    for body in [bullet, target] {
        w.attach_shape(
            body,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
        assert_eq!(w.is_body_awake(body), Some(true));
    }
    let h = Probe {
        scope: ContactHookScope::All,
        scale: ContactMassScale2d::new(0., 0., 0., 0.),
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    assert_eq!(h.modified.get(), 1);
    let x = w.body_transform(bullet).unwrap().p.x;
    assert!((0.0009..0.0011).contains(&x), "{x}");
    assert_eq!(w.body_transform(target).unwrap().p.x, 1.001);
}

#[test]
fn kinematic_crossing_wakes_sleepers_only_for_solid_response() {
    for mode in [
        ContactResponseMode::Ignore,
        ContactResponseMode::Sensor,
        ContactResponseMode::Solve,
    ] {
        let mut w = world();
        add(
            &mut w,
            BodyDesc2d {
                linear_velocity: Vec2::X * 240.,
                ..BodyDesc2d::kinematic_at(Vec2::ZERO)
            },
            true,
        );
        let (body, _) = add(
            &mut w,
            BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::X * 2.)
            },
            false,
        );
        let h = Probe {
            mode,
            ..Default::default()
        };
        assert_eq!(w.is_body_awake(body), Some(false));
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(h.modified.get(), 1);
        assert_eq!(h.ordered.get(), 1);
        assert_eq!(
            w.is_body_awake(body),
            Some(mode == ContactResponseMode::Solve)
        );
        assert_eq!(
            w.events().sensors.len(),
            if mode == ContactResponseMode::Sensor {
                2
            } else {
                0
            }
        );
    }
}

#[test]
fn cached_sensor_reports_grazing_transit_inside_solid_slop() {
    let mut w = world();
    let (_, a) = add(&mut w, BodyDesc2d::static_at(Vec2::ZERO), true);
    let (_, b) = add(
        &mut w,
        BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::X * (0.08 / DT),
            ..BodyDesc2d::dynamic_at(Vec2::new(-0.04, 0.4999))
        },
        false,
    );
    let h = Probe {
        mode: ContactResponseMode::Sensor,
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    assert_eq!(h.modified.get(), 1);
    let events = &w.events().sensors;
    assert_eq!(events.len(), 2);
    assert!(
        events
            .iter()
            .all(|e| (e.sensor_shape, e.visitor_shape) == (a, b))
    );
    assert!(events[0].entered && !events[1].entered);
}

#[test]
fn changing_mass_scale_cold_starts_full_two_point_batches() {
    use baryx_2d::foundation::hash::DeterminismStage;
    let run = |simd_mode, enable_warm_starting| {
        let mut w = World2d::try_with_config(
            -Vec2::Y * 8.,
            SolverConfig {
                simd_mode,
                enable_warm_starting,
                enable_determinism_log: true,
                substeps: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
            .unwrap();
        let ground = w
            .attach_shape(
                floor,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20., 0.5)).unwrap())),
            )
            .unwrap();
        let mut boxes = Vec::new();
        for i in 0..8 {
            let body = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(2. * i as f32, 0.5)))
                .unwrap();
            boxes.push(
                w.attach_shape(
                    body,
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap())),
                )
                .unwrap(),
            );
        }
        w.step(1. / 64.).unwrap();
        for shape in boxes {
            assert!(
                w.contact_impulse(ground, shape, 0)
                    .unwrap()
                    .point_loads
                    .iter()
                    .all(|&x| x > 0.)
            );
        }
        let mut hook = Probe {
            scope: ContactHookScope::All,
            ..Default::default()
        };
        hook.scale.inv_mass[1] = 4.;
        w.step_with_hooks(1. / 64., &InlineScheduler, &hook)
            .unwrap();
        w.last_determinism_log()
            .entries()
            .iter()
            .find(|e| e.stage == DeterminismStage::PostWarmStart)
            .unwrap()
            .digest
    };
    let cold = run(SimdMode::Scalar4, false);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        assert_eq!(run(mode, true), cold);
    }
}
