//! Dedicated zero-allocation steady-state verification for all v0.4 2D features.
//! Process-wide `CountingSystem` requires a single isolated test in this binary.
#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use baryx_2d::{
    core::{
        disjoint::CountingSystem,
        extension::{ConstraintStageContext, UserConstraint},
        graph::SolverOwner,
        scheduler::InlineScheduler,
        solver_sets::Softness,
    },
    foundation::{bvh::Ray2d, error::PhysicsError, hash::CanonicalHasher, id::BodyId, math::Vec2},
    geom::{Box2d, Circle2d, Shape2d},
    *,
};

#[global_allocator]
static COUNTER: CountingSystem = CountingSystem::new();

#[derive(Clone)]
struct SteadyDamper2d {
    bodies: [BodyId; 1],
    damping: f32,
}

impl UserConstraint for SteadyDamper2d {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        out.push(SolverOwner::Rigid(self.bodies[0].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = 0.5;
        row.bias = 0.0;
        row.min_impulse = -self.damping;
        row.max_impulse = self.damping;
        row.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let use_bias = ctx.use_bias;
        let row = &mut ctx.rows_mut()[0];
        let _ = solve_tgs_row(row, 0.0, use_bias);
    }
}

impl CustomConstraint2d for SteadyDamper2d {
    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            (Vec2::X, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_f32(self.damping)
    }
}

#[derive(Clone)]
struct SteadySpring2d {
    bodies: [BodyId; 1],
    stiffness: f32,
}

impl UserConstraint for SteadySpring2d {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        out.push(SolverOwner::Rigid(self.bodies[0].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = 0.25;
        row.bias = 0.1;
        row.min_impulse = -self.stiffness;
        row.max_impulse = self.stiffness;
        row.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let use_bias = ctx.use_bias;
        let row = &mut ctx.rows_mut()[0];
        let _ = solve_tgs_row(row, 0.0, use_bias);
    }
}

impl CustomConstraint2d for SteadySpring2d {
    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            (Vec2::Y, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_f32(self.stiffness)
    }
}

#[test]
fn v04_steady_state_step_pull_step_snapshot_and_raycast_zero_alloc() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        enable_restitution_propagation: true,
        restitution_iterations: 4,
        hit_event_speed_threshold: 2.0,
        ..Default::default()
    };

    let mut world = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();

    // Ground chain built via Chain2d.
    let ground = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let chain_pts: Vec<Vec2> = (0..16)
        .map(|i| Vec2::new(i as f32 * 2.0 - 15.0, 0.0))
        .collect();
    let _chain = world
        .attach_chain(ground, &ChainDesc2d::open(chain_pts))
        .unwrap();

    // Chassis + wheel + pogo + mover + filter + unified spring + custom constraint.
    let chassis = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.5)))
        .unwrap();
    let s_chassis = world
        .attach_shape(
            chassis,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 0.35)).unwrap())),
        )
        .unwrap();
    world
        .set_shape_combine_rules(
            s_chassis,
            CoefficientCombineRule::Average,
            CoefficientCombineRule::Min,
        )
        .unwrap();

    let wheel = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-0.7, 0.6)))
        .unwrap();
    world
        .attach_shape(
            wheel,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35).unwrap())),
        )
        .unwrap();
    world
        .create_joint(JointDesc2d::wheel(
            chassis,
            wheel,
            Vec2::new(-0.7, -0.5),
            Vec2::ZERO,
            Vec2::Y,
        ))
        .unwrap();

    let pogo_body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(3.0, 1.5)))
        .unwrap();
    world
        .attach_shape(
            pogo_body,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
        )
        .unwrap();
    world
        .create_joint(JointDesc2d::pogo(
            ground,
            pogo_body,
            Vec2::new(3.0, 0.0),
            Vec2::ZERO,
            Vec2::Y,
            1.2,
            5.0,
            0.7,
        ))
        .unwrap();

    let mover_body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-3.0, 1.0)))
        .unwrap();
    world
        .attach_shape(
            mover_body,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
        )
        .unwrap();
    world
        .create_joint(JointDesc2d::mover(
            ground,
            mover_body,
            Vec2::new(1.0, 0.0),
            Vec2::new(20.0, 0.0),
        ))
        .unwrap();

    world
        .create_joint(JointDesc2d::filter(chassis, pogo_body))
        .unwrap();

    let spring_arm = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(6.0, 2.0)))
        .unwrap();
    world
        .attach_shape(
            spring_arm,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.2)).unwrap())),
        )
        .unwrap();
    let rev = world
        .create_joint(JointDesc2d::revolute(
            ground,
            spring_arm,
            Vec2::new(6.0, 2.0),
            Vec2::ZERO,
        ))
        .unwrap();
    world
        .set_joint_spring(
            rev,
            Some(JointSpring2d::new(3.0, 0.6, 0.5).with_max_effort(15.0)),
        )
        .unwrap();

    let damper_id = world
        .register_custom_constraint(SteadyDamper2d {
            bodies: [mover_body],
            damping: 5.0,
        })
        .unwrap();

    let mut snap = World2dSnapshot::default();
    let mut snap_alt = World2dSnapshot::default();
    let dt = 1.0 / 60.0;

    // Warm up step, pull-step, cancel-step, snapshot capture/restore (including alternating
    // concrete custom constraint types in slot 0 via `spare` recycling), and raycast capacities.
    for _ in 0..8 {
        world.step_with_scheduler(dt, &InlineScheduler).unwrap();
    }
    world.capture_snapshot(&mut snap);
    world.remove_custom_constraint(damper_id).unwrap();
    world
        .register_custom_constraint(SteadySpring2d {
            bodies: [mover_body],
            stiffness: 4.0,
        })
        .unwrap();
    world.step_with_scheduler(dt, &InlineScheduler).unwrap();
    world.capture_snapshot(&mut snap_alt);

    // Warm up alternating restores and pull-step drop-rollback so spare pools and scratch buffers settle.
    world.restore_snapshot(&snap).unwrap();
    world.restore_snapshot(&snap_alt).unwrap();
    world.restore_snapshot(&snap).unwrap();
    {
        let mut step = world.begin_step(dt).unwrap();
        let _ = step.continue_step().unwrap();
    }
    {
        let mut step = world.begin_step(dt).unwrap();
        while step.continue_step_batched(2).unwrap() {}
        step.finish_step().unwrap();
    }
    world.capture_snapshot(&mut snap);
    world.restore_snapshot(&snap_alt).unwrap();
    world.restore_snapshot(&snap).unwrap();
    let ray = Ray2d {
        origin: Vec2::new(0.0, 5.0),
        dir: -Vec2::Y,
        max_t: 10.0,
    };
    let _ = world.cast_ray(ray, QueryFilter2d::ALL);

    // Measure steady-state allocations: MUST be 0 across all hot operations including
    // alternating concrete custom-constraint snapshot restores and RAII pull-step drop-rollback!
    let before = COUNTER.counts();
    world.step_with_scheduler(dt, &InlineScheduler).unwrap();
    world.capture_snapshot(&mut snap);
    {
        let mut step = world.begin_step(dt).unwrap();
        let _ = step.continue_step().unwrap();
    }
    {
        let mut step = world.begin_step(dt).unwrap();
        while step.continue_step().unwrap() {}
        step.finish_step().unwrap();
    }
    let hit = world.cast_ray(ray, QueryFilter2d::ALL);
    assert!(hit.is_some());
    world.restore_snapshot(&snap_alt).unwrap();
    world.step_with_scheduler(dt, &InlineScheduler).unwrap();
    world.restore_snapshot(&snap).unwrap();
    let after = COUNTER.counts();
    assert_eq!(
        before, after,
        "expected 0 heap allocations in v0.4 steady state, observed {:?} -> {:?}",
        before, after
    );
}
