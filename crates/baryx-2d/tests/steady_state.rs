//! Process-wide counters require a single isolated test in this binary.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]
use baryx_2d::{
    core::{disjoint::CountingSystem, scheduler::InlineScheduler},
    foundation::{
        error::PhysicsError,
        hash::CanonicalHasher,
        id::BodyId,
        math::{Transform2, Vec2},
    },
    geom::{Box2d, Circle2d, Shape2d},
    *,
};
#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();
#[derive(Clone)]
struct Block([BodyId; 1]);
impl WorldExtension for Block {
    fn extension_id(&self) -> u32 {
        1
    }
    fn capture_tier1(&self, b: &mut Vec<u8>) {
        b.extend_from_slice(&self.0[0].raw().to_le_bytes())
    }
    fn restore_tier1(&mut self, b: &[u8]) -> Result<(), PhysicsError> {
        assert_eq!(b, self.0[0].raw().to_le_bytes());
        Ok(())
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) {
        h.push_u64(self.0[0].raw())
    }
}
impl UserConstraint for Block {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
}
impl UserConstraint2d for Block {
    fn prepare_rows(
        &mut self,
        ctx: &mut ConstraintStageContext<'_>,
        bodies: &[SolverBody2d],
        terms: &mut [Jacobian2d],
    ) {
        assert_eq!(bodies[0].id, terms[0].body);
        ctx.rows_mut()[0].softness = baryx_2d::core::solver_sets::Softness::RIGID;
        ctx.rows_mut()[0].min_impulse = -1.;
        ctx.rows_mut()[0].max_impulse = 1.;
    }
}
#[test]
fn warmed_passage_queries_extensions_and_rollback_do_not_allocate() {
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
    w.register_user_constraint(Block([b]), 1, 0).unwrap();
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
        assert_eq!(w.cast_ray(ray, f).unwrap().shape_id, s);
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
        assert!(q.project_point(Vec2::ZERO, f).unwrap().is_some());
    };
    for _ in 0..8 {
        tick()
    }
    let before = COUNTER.counts();
    for _ in 0..32 {
        tick()
    }
    assert_eq!(before, COUNTER.counts());
    warmed_joint_colors_do_not_allocate();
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
        w.register_solved_rows(
            Block([b]),
            1,
            0,
            &[Jacobian2d {
                body: b,
                row: 0,
                linear: axis,
                angular: 0.,
            }],
        )
        .unwrap();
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
    let before = COUNTER.counts();
    for _ in 0..32 {
        a.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        b.step_with_scheduler(1. / 60., &InlineScheduler).unwrap();
        a.capture_snapshot(&mut snap);
        b.capture_snapshot(&mut snap)
    }
    assert_eq!(before, COUNTER.counts());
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
    let before = COUNTER.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(COUNTER.counts(), before);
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
    w.step_default(1. / 60.).unwrap();
    for &id in bodies.iter().rev().step_by(3) {
        w.destroy_body(id).unwrap();
    }
    let mut snap = World2dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let expected = w.canonical_digest(DigestMode::ExactInternal).unwrap();
    let before = COUNTER.counts();
    for _ in 0..8 {
        w.capture_snapshot(&mut snap);
        assert_eq!(
            w.canonical_digest(DigestMode::ExactInternal).unwrap(),
            expected
        );
    }
    assert_eq!(before, COUNTER.counts());
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        expected
    );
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
    let before = COUNTER.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(before, COUNTER.counts());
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
    let before = COUNTER.counts();
    for _ in 0..32 {
        tick();
    }
    assert_eq!(before, COUNTER.counts());
}
