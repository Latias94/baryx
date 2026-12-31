//! Allocation-free steady-state stepping and rollback.
use baryx_2d::{
    core::scheduler::InlineScheduler,
    foundation::{
        error::PhysicsError,
        hash::CanonicalHasher,
        id::BodyId,
        math::{Transform2, Vec2},
    },
    geom::{Box2d, Circle2d, Shape2d},
    *,
};
#[derive(Clone)]
struct Block([BodyId; 1], Vec2);
impl UserConstraint for Block {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
    fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        ctx.rows_mut()[0].softness = baryx_2d::core::solver_sets::Softness::RIGID;
        ctx.rows_mut()[0].min_impulse = -1.;
        ctx.rows_mut()[0].max_impulse = 1.;
    }
}
impl UserConstraint2d for Block {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec2, f32) {
        (self.1, 0.)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.1.x.to_bits());
        h.push_u32(self.1.y.to_bits());
        Ok(())
    }
}
#[test]
fn warmed_passage_queries_extensions_and_rollback_do_not_allocate() {
    crate::measure();
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let s = w
        .attach_shape(
            a,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(1.)).unwrap())),
        )
        .unwrap();
    w.set_one_way_surface(
        s,
        Some(OneWaySurface2d {
            normal: Vec2::Y,
            tolerance: 0.01,
        }),
    )
    .unwrap();
    let b = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            ..Default::default()
        })
        .unwrap();
    let ball = Shape2d::Scaled(
        ScaledShape2d::try_new(
            Shape2d::Circle(Circle2d::try_new(0.25).unwrap()),
            Vec2::splat(2.),
        )
        .unwrap()
        .into(),
    );
    w.attach_shape(b, ShapeDesc2d::new(ball.clone())).unwrap();
    w.request_drop_through(b, s).unwrap();
    w.register_user_constraint(Block([b], Vec2::X)).unwrap();
    let mut snap = World2dSnapshot::default();
    let mut collector = InternalEdgeRemovingCollector2d::new();
    let mut contacts = Vec::new();
    let mut overlaps = Vec::new();
    let f = QueryFilter2d {
        exclude_body: Some(b),
        ..Default::default()
    };
    let mut tick = || {
        w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        w.capture_snapshot_read_only(&mut snap).unwrap();
        assert_eq!(
            w.capture_snapshot_read_only(&mut snap),
            Err(PhysicsError::InvalidParameter)
        );
        w.restore_snapshot(&snap).unwrap();
        w.reclaim_snapshot(&mut snap);
        let pose = Transform2 {
            p: Vec2::Y * 1.4,
            ..Default::default()
        };
        let ray = foundation::bvh::Ray2d {
            origin: Vec2::Y * 3.,
            dir: -Vec2::Y,
            max_t: 8.,
        };
        assert_eq!(w.cast_ray(ray, f).unwrap().unwrap().shape_id, s);
        let q = w.query_view().unwrap();
        q.collide_shape_with_collector(&ball, pose, 0.1, f, &mut collector, 0.5, &mut contacts)
            .unwrap();
        assert!(!contacts.is_empty());
        q.overlap_shape(&ball, pose, f, &mut overlaps).unwrap();
        assert_eq!(overlaps, [s]);
        assert!(
            q.cast_shape_nonlinear(&ball, pose, -Vec2::Y, 1., f)
                .unwrap()
                .is_some()
        );
        assert!(
            q.project_point(Vec2::ZERO, f32::INFINITY, f)
                .unwrap()
                .is_some()
        );
    };
    for _ in 0..8 {
        tick()
    }
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        tick()
    }
    assert_eq!(before, crate::ALLOC.counts());
    warmed_joint_colors_do_not_allocate();
    warmed_mixed_budgets_do_not_allocate();
    warmed_bullet_wake_and_replay_do_not_allocate();
    sleeping_snapshot_round_trips_do_not_allocate();
    alternating_schema_capture_does_not_allocate();
    pending_removal_reads_do_not_allocate();
}

// Run under the same process-wide counter isolation as the main gate.
fn alternating_schema_capture_does_not_allocate() {
    let make = |axis| {
        let mut w = World2d::new();
        let b = w.create_body(BodyDesc2d::default()).unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.register_user_constraint(Block([b], axis)).unwrap();
        w
    };
    let mut a = make(Vec2::X);
    let mut b = make(Vec2::Y);
    for _ in 0..8 {
        a.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        b.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
    }
    let mut snap = World2dSnapshot::default();
    a.capture_snapshot(&mut snap);
    b.capture_snapshot(&mut snap);
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        a.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        b.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        a.capture_snapshot(&mut snap);
        b.capture_snapshot(&mut snap)
    }
    assert_eq!(before, crate::ALLOC.counts());
}

// Keep the mixed active/parked case under the same process-wide counter.
fn sleeping_snapshot_round_trips_do_not_allocate() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        baryx_2d::core::solver_sets::SolverConfig {
            sleep_time_threshold: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    for i in 0..33 {
        let id = w
            .create_body(BodyDesc2d {
                enable_sleep: i != 32,
                ..BodyDesc2d::dynamic_at(Vec2::X * if i == 32 { 40. } else { i as f32 })
            })
            .unwrap();
        w.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    let mut snap = World2dSnapshot::default();
    let mut tick = || {
        w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        assert_eq!(w.awake_dynamic_body_count(), 1);
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
    };
    for _ in 0..4 {
        tick();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(crate::ALLOC.counts(), before);
}

// Exercise the unsorted, inter-step pending queues with the same isolated counter.
fn pending_removal_reads_do_not_allocate() {
    use baryx_2d::core::rollback::DigestMode;
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let mut bodies = Vec::new();
    for i in 0..16 {
        let body = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * i as f32))
            .unwrap();
        let mut shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        shape.is_sensor = i % 4 == 1;
        w.attach_shape(body, shape).unwrap();
        bodies.push(body);
    }
    w.step(1. / 60.).unwrap();
    for &id in bodies.iter().rev().step_by(3) {
        w.destroy_body(id).unwrap();
    }
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let expected = w.state_digest(DigestMode::ExactInternal).unwrap();
    let before = crate::ALLOC.counts();
    for _ in 0..8 {
        w.capture_snapshot(&mut snap);
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), expected);
    }
    assert_eq!(before, crate::ALLOC.counts());
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), expected);
}

fn warmed_joint_colors_do_not_allocate() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        baryx_2d::core::solver_sets::SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    // Cover parallel integration, mixed scalar/pin preparation and reverse store.
    for i in 0..2065 {
        let p = Vec2::X * (i as f32 * 2.);
        let b = w.create_body(BodyDesc2d::dynamic_at(p)).unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
        )
        .unwrap();
        let mut joint = JointDesc2d::revolute(ground, b, p, Vec2::ZERO);
        if i % 2 == 0 {
            joint.hertz = 10.;
        }
        w.create_joint(joint).unwrap();
    }
    let pool = baryx_2d::core::scheduler::ResidentThreadPool::new(8);
    let mut snap = World2dSnapshot::default();
    let mut tick = || {
        w.step_with_scheduler(1. / 60., &pool).unwrap();
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
        w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
    };
    for _ in 0..4 {
        tick();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(before, crate::ALLOC.counts());
}

fn warmed_bullet_wake_and_replay_do_not_allocate() {
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let a = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::X * 120.,
            ..BodyDesc2d::dynamic_at(-Vec2::X)
        })
        .unwrap();
    let b = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            ..Default::default()
        })
        .unwrap();
    for id in [a, b] {
        w.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
        )
        .unwrap();
    }
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut tick = || {
        w.restore_snapshot(&snapshot).unwrap();
        w.apply_wind_to_body(a, WindDesc2d::new(Vec2::X * 120.01, 0.1, 0.))
            .unwrap();
        w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        assert!(w.body_velocity(b).unwrap().0.x > 59.);
    };
    for _ in 0..4 {
        tick();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(before, crate::ALLOC.counts());
}

#[test]
fn reserved_motion_edits_and_branch_replay_reuse_storage() {
    crate::measure();
    let mut w = World2d::new();
    w.reserve_rollback_capacity(16, 16, 32, 4).unwrap();
    let id = w.create_body(BodyDesc2d::default()).unwrap();
    let mut snap = World2dSnapshot::default();
    let mut moves = Vec::with_capacity(16);
    let mut tick = || {
        w.capture_snapshot(&mut snap);
        w.set_body_locked_axes(id, LockedAxes2d::LOCK_LIN_X)
            .unwrap();
        w.set_body_velocity_limits(id, 1., 2.).unwrap();
        w.set_body_linear_velocity(id, Vec2::splat(2.)).unwrap();
        w.step(1. / 60.).unwrap();
        w.copy_moved_bodies_into(&mut moves);
        w.restore_snapshot(&snap).unwrap();
        w.recycle_snapshot(&mut snap);
    };
    for _ in 0..8 {
        tick();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(before, crate::ALLOC.counts());
}

#[test]
fn active_snapshot_rings_reuse_joint_rows_and_logged_shape_ranks() {
    crate::measure();
    for n in 2..=16 {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                enable_determinism_log: true,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
        let disk = || ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap()));
        let first = w.attach_shape(a, disk()).unwrap();
        w.attach_shape(b, disk()).unwrap();
        w.detach_shape(first).unwrap();
        assert_eq!(w.attach_shape(a, disk()).unwrap().index, first.index);
        w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.))
            .unwrap();
        w.reserve_rollback_capacity(2, 2, 2, 2).unwrap();
        let mut slots = vec![World2dSnapshot::default(); n];
        let mut cycle = || {
            for slot in &mut slots {
                w.capture_snapshot(slot);
                w.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
            }
        };
        for _ in 0..5 {
            cycle();
        }
        let before = crate::ALLOC.counts();
        for _ in 0..8 {
            cycle();
        }
        assert_eq!(before, crate::ALLOC.counts(), "ring size {n}");
    }
}

#[test]
fn anchor_replay_reuses_displaced_snapshot_rows() {
    crate::measure();
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    w.attach_shape(
        b,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.))
        .unwrap();
    // The second island crosses into sleeping storage during every replay.
    let c = w.create_body(BodyDesc2d::dynamic_at(Vec2::X * 5.)).unwrap();
    let d = w.create_body(BodyDesc2d::dynamic_at(Vec2::X * 6.)).unwrap();
    for id in [c, d] {
        w.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    assert_eq!(w.is_body_awake(c), Some(true));
    let mut anchor = World2dSnapshot::default();
    let mut slot = World2dSnapshot::default();
    w.capture_snapshot(&mut anchor);
    let mut replay = || {
        w.restore_snapshot(&anchor).unwrap();
        w.step(1. / 60.).unwrap();
        assert_eq!(w.is_body_awake(c), Some(false));
        w.capture_snapshot(&mut slot);
    };
    for _ in 0..8 {
        replay();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        replay();
    }
    assert_eq!(before, crate::ALLOC.counts());
}

#[test]
fn cold_shape_ranks_do_not_allocate_during_diff() {
    crate::measure();
    for logged in [false, true] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_determinism_log: logged,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let disk = || ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap()));
        let first = w.attach_shape(a, disk()).unwrap();
        w.attach_shape(a, disk()).unwrap();
        w.detach_shape(first).unwrap();
        assert_eq!(w.attach_shape(a, disk()).unwrap().index, first.index);
        w.step(1. / 60.).unwrap();
        let mut slot = World2dSnapshot::default();
        w.capture_snapshot(&mut slot);
        let other = w.clone();
        w.restore_snapshot(&slot).unwrap();
        let before = crate::ALLOC.counts();
        assert_eq!(diff_world_state_2d(&w, &w), None);
        assert_eq!(diff_world_state_2d(&w, &other), None);
        assert_eq!(before, crate::ALLOC.counts());
    }
}

#[test]
fn warmed_parallel_ccd_tumbler_and_rollback_do_not_allocate() {
    crate::measure();
    let mut w = World2d::try_with_config(-Vec2::Y * 9.81, SolverConfig::default()).unwrap();
    let rotor = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
    let side = 3.0_f32;
    for axis in [Vec2::X, Vec2::Y] {
        for sign in [-1.0_f32, 1.0] {
            let mut s = ShapeDesc2d::new(Shape2d::Box(
                Box2d::try_new(Vec2::splat(side) - axis * (side - 0.25)).unwrap(),
            ));
            s.local_transform.p = axis * (sign * (side + 0.25));
            w.attach_shape(rotor, s).unwrap();
        }
    }
    for i in 0..96 {
        let x = ((i % 12) as f32 - 5.5) * 0.4;
        let y = ((i / 12) as f32 - 3.5) * 0.4;
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, y)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.14)).unwrap())),
        )
        .unwrap();
    }
    w.reserve_rollback_capacity(128, 128, 1024, 16).unwrap();
    let pool = baryx_2d::core::scheduler::ResidentThreadPool::new(4);
    let mut anchor = World2dSnapshot::default();
    let mut slot = World2dSnapshot::default();
    for tick in 1..=45u32 {
        let angle = tick as f32 * (std::f32::consts::PI / 360.0);
        w.set_kinematic_target(rotor, Vec2::ZERO, Rot2::from_radians(angle))
            .unwrap();
        w.step_with_scheduler(1.0 / 60.0, &pool).unwrap();
    }
    w.capture_snapshot(&mut anchor);
    let next_angle = 46.0_f32 * (std::f32::consts::PI / 360.0);
    let mut replay = || {
        w.restore_snapshot(&anchor).unwrap();
        w.set_kinematic_target(rotor, Vec2::ZERO, Rot2::from_radians(next_angle))
            .unwrap();
        w.step_with_scheduler(1.0 / 60.0, &pool).unwrap();
        w.capture_snapshot(&mut slot);
    };
    for _ in 0..4 {
        replay();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..24 {
        replay();
    }
    assert_eq!(before, crate::ALLOC.counts());
}

fn warmed_mixed_budgets_do_not_allocate() {
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    for i in 0..8 {
        let id = w
            .create_body(BodyDesc2d {
                extra_substeps: i % 3,
                extra_solver_iterations: i % 2,
                ..BodyDesc2d::dynamic_at(Vec2::X * f32::from(i))
            })
            .unwrap();
        w.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
        )
        .unwrap();
    }
    let mut snap = World2dSnapshot::default();
    let mut tick = || {
        w.step(1. / 60.).unwrap();
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
    };
    for _ in 0..4 {
        tick();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..16 {
        tick();
    }
    assert_eq!(before, crate::ALLOC.counts());
}

#[test]
fn warmed_bullet_queues_and_replay_do_not_allocate() {
    crate::measure();
    for dynamic in [false, true] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_dynamic_ccd: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut ids = Vec::new();
        for lane in 0..64 {
            let p = Vec2::Y * lane as f32;
            for sign in [-1., 1.] {
                let mut desc = BodyDesc2d::dynamic_at(p + Vec2::X * sign);
                desc.linear_velocity = -Vec2::X * (sign * 180.);
                desc.is_bullet = true;
                if !dynamic && sign > 0. {
                    desc = BodyDesc2d::static_at(p);
                }
                let id = w.create_body(desc).unwrap();
                let mut shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap()));
                if !dynamic && sign < 0. {
                    shape.filter = baryx_2d::foundation::bvh::CollisionFilter::new(2, 1);
                }
                w.attach_shape(id, shape).unwrap();
                ids.push(id);
            }
        }
        w.reserve_rollback_capacity(128, 128, 512, 16).unwrap();
        let mut anchor = World2dSnapshot::default();
        w.capture_snapshot(&mut anchor);
        for iteration in 0..8 {
            w.restore_snapshot(&anchor).unwrap();
            let before = crate::ALLOC.counts();
            w.step(1. / 60.).unwrap();
            if iteration >= 4 {
                assert_eq!(before, crate::ALLOC.counts(), "dynamic={dynamic}");
            }
            for pair in ids.as_chunks::<2>().0 {
                let a = w.body_transform(pair[0]).unwrap().p.x;
                let b = w.body_transform(pair[1]).unwrap().p.x;
                assert!((0.19..0.21).contains(&(b - a)), "{a} {b}");
            }
        }
    }
}

#[test]
fn warmed_opt_in_contacts_and_swept_reports_do_not_allocate() {
    crate::measure();
    struct Report(std::cell::Cell<usize>);
    impl PhysicsHooks2d for Report {
        fn modify_solver_contacts(&self, _: ContactContext2d, out: &mut SolverContact2d) {
            out.mass_scale = ContactMassScale2d::new(0.5, 2., 1., 0.);
            out.report_solved = true;
        }
        fn on_contact_solved(&self, _: ContactContext2d, _: ContactImpulse2d) {
            self.0.set(self.0.get() + 1);
        }
    }
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    for (y, x) in [(0., -1.), (2., -0.2)] {
        for desc in [
            BodyDesc2d::static_at(Vec2::Y * y),
            BodyDesc2d {
                is_bullet: y == 0.,
                linear_velocity: Vec2::X * if y == 0. { 120. } else { 1. },
                ..BodyDesc2d::dynamic_at(Vec2::new(x, y))
            },
        ] {
            let b = w.create_body(desc).unwrap();
            let mut d = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap()));
            d.enable_contact_hooks = true;
            w.attach_shape(b, d).unwrap();
        }
    }
    let hooks = Report(Default::default());
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut tick = || {
        w.restore_snapshot(&snapshot).unwrap();
        w.step_with_hooks(1. / 60., &InlineScheduler, &hooks)
            .unwrap();
        assert_eq!(hooks.0.take(), 2);
    };
    for _ in 0..6 {
        tick();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(before, crate::ALLOC.counts());
}

#[test]
fn reserved_initial_sleepers_reuse_full_order_without_allocating() {
    crate::measure();
    let mut w = World2d::new();
    w.reserve_rollback_capacity(8, 8, 8, 4).unwrap();
    let d = BodyDesc2d {
        start_asleep: true,
        ..BodyDesc2d::dynamic_at(Vec2::ZERO)
    };
    let ids: [_; 8] = std::array::from_fn(|_| w.create_body(d).unwrap());
    let before = crate::ALLOC.counts();
    for id in ids {
        w.destroy_body(id).unwrap();
        assert_eq!(w.create_body(d).unwrap().index, id.index);
    }
    assert_eq!(before, crate::ALLOC.counts());
}
