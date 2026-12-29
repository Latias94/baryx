//! Regression cases for 2D simulation, filtering, and replay.
use baryx_2d::core::{
    events::{ContactEventKind, PureParallelContactFilter},
    rollback::DigestMode,
    scheduler::InlineScheduler,
    solver_sets::SolverConfig,
};
use baryx_2d::foundation::{
    bvh::CollisionFilter,
    error::PhysicsError,
    id::{BodyId, ShapeId},
    math::{Transform2, Vec2, abs_f32, sqrt_f32},
};
use baryx_2d::geom::{Box2d, Capsule2d, Circle2d, Shape2d};
use baryx_2d::{BodyDesc2d, JointDesc2d, JointKind2d, ShapeDesc2d, World2d};

const DT: f32 = 1.0 / 60.0;

fn world() -> World2d {
    World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap()
}

fn circle(r: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()))
}

fn at(x: f32) -> Transform2 {
    Transform2 {
        p: Vec2::new(x, 0.0),
        ..Default::default()
    }
}

fn bullet_scene(y: f32) -> (World2d, BodyId, BodyId) {
    let mut w = world();
    let wall = w
        .create_body(BodyDesc2d {
            user_data: 7,
            ..BodyDesc2d::static_at(Vec2::ZERO)
        })
        .unwrap();
    w.attach_shape(
        wall,
        ShapeDesc2d {
            filter: CollisionFilter::new(1, 1),
            user_data: 7,
            ..circle(0.1)
        },
    )
    .unwrap();
    let b = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::X * 120.0,
            user_data: 9,
            ..BodyDesc2d::dynamic_at(Vec2::new(-1.0, y))
        })
        .unwrap();
    (w, b, wall)
}

struct Deny;

impl PureParallelContactFilter for Deny {
    fn should_collide(
        &self,
        a: ShapeId,
        _: BodyId,
        ua: u64,
        b: ShapeId,
        _: BodyId,
        ub: u64,
    ) -> bool {
        assert!(a.index < b.index);
        assert_eq!((ua, ub), (7, 9));
        false
    }
}

#[test]
fn bullet_respects_callback() {
    let (mut w, b, _) = bullet_scene(0.0);
    w.attach_shape(
        b,
        ShapeDesc2d {
            user_data: 9,
            ..circle(0.1)
        },
    )
    .unwrap();
    w.step_with_filter(DT, &InlineScheduler, &Deny).unwrap();
    assert!(w.body_transform(b).unwrap().p.x > 0.99);
}

#[test]
fn bullet_respects_noncolliding_joint() {
    let (mut w, b, wall) = bullet_scene(0.0);
    w.attach_shape(b, circle(0.1)).unwrap();
    let mut joint = JointDesc2d::distance(wall, b, Vec2::ZERO, Vec2::ZERO, 1.0);
    if let JointKind2d::Distance {
        min_length,
        max_length,
        ..
    } = &mut joint.kind
    {
        *min_length = 0.0;
        *max_length = 3.0;
    }
    w.create_joint(joint).unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert!(w.body_transform(b).unwrap().p.x > 0.99);
}

#[test]
fn bullet_checks_bilateral_masks_per_shape() {
    let (mut w, b, _) = bullet_scene(0.0);
    for filter in [CollisionFilter::new(1, 2), CollisionFilter::new(2, 1)] {
        w.attach_shape(
            b,
            ShapeDesc2d {
                filter,
                ..circle(0.1)
            },
        )
        .unwrap();
    }
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert!(w.body_transform(b).unwrap().p.x > 0.99);
}

#[test]
fn grazing_circle_stops_at_analytic_toi() {
    let (mut w, b, _) = bullet_scene(0.15);
    w.attach_shape(b, circle(0.1)).unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    let p = w.body_transform(b).unwrap().p;
    assert!(
        abs_f32(p.x + sqrt_f32(0.2 * 0.2 - 0.15 * 0.15)) < 1e-5,
        "{p:?}"
    );
}

#[test]
fn offset_compound_sweeps_each_convex_shape() {
    let rect = Box2d::try_new(Vec2::new(0.1, 0.2)).unwrap();
    for shape in [
        Shape2d::Box(rect),
        Shape2d::Polygon(rect.to_polygon()),
        Shape2d::Capsule(Capsule2d::try_vertical(0.2, 0.1).unwrap()),
        circle(0.1).shape,
    ] {
        let (mut w, b, _) = bullet_scene(1.0);
        w.attach_shape(b, circle(0.05)).unwrap();
        let mut s = ShapeDesc2d::new(shape.clone());
        s.local_transform.p = -Vec2::Y;
        s.density = 0.0;
        w.attach_shape(b, s).unwrap();
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        let x = w.body_transform(b).unwrap().p.x;
        assert!(abs_f32(x + 0.2) < 1e-4, "{shape:?} {x}");
    }
}

fn sleeper(scale: f32) -> (World2d, BodyId) {
    let mut w = world();
    let b = w
        .create_body(BodyDesc2d {
            gravity_scale: scale,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    w.attach_shape(b, circle(0.5)).unwrap();
    w.step_with_scheduler(0.6, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    (w, b)
}

#[test]
fn disabling_sleep_wakes_sleepers() {
    let (mut w, b) = sleeper(1.0);
    w.set_config(SolverConfig {
        enable_sleeping: false,
        ..*w.config()
    })
    .unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
}

#[test]
fn gravity_wakes_only_affected_sleepers() {
    for scale in [1.0, 0.0] {
        let (mut w, b) = sleeper(scale);
        w.set_gravity(Vec2::ZERO).unwrap();
        assert_eq!(w.is_body_awake(b), Some(false));
        w.set_gravity(-Vec2::Y).unwrap();
        assert_eq!(w.is_body_awake(b), Some(scale != 0.0));
    }
}

#[test]
fn static_attachment_and_teleport_wake_new_overlaps() {
    for teleport in [true, false] {
        let (mut w, b) = sleeper(1.0);
        let wall = w
            .create_body(BodyDesc2d::static_at(
                Vec2::X * if teleport { 3.0 } else { 0.8 },
            ))
            .unwrap();
        w.attach_shape(wall, circle(0.5)).unwrap();
        if teleport {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            assert_eq!(w.is_body_awake(b), Some(false));
            w.set_body_transform(wall, at(0.8)).unwrap();
        }
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        assert_eq!(w.is_body_awake(b), Some(true));
        assert!(w.body_transform(b).unwrap().p.x < 0.0);
    }
}

#[test]
fn zero_sleep_time_still_requires_rest() {
    let mut w = world();
    w.set_config(SolverConfig {
        sleep_time_threshold: 0.0,
        ..*w.config()
    })
    .unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.set_body_velocity(b, Vec2::X * 10.0, 0.0).unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    assert_eq!(w.body_velocity(b).unwrap().0.x, 10.0);
}

fn circles(x: f32) -> (World2d, BodyId) {
    let mut w = world();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X * x)).unwrap();
    w.attach_shape(a, circle(0.5)).unwrap();
    w.attach_shape(b, circle(0.5)).unwrap();
    (w, b)
}

#[test]
fn speculative_recontact_does_not_end_touching() {
    let (mut w, b) = circles(1.0);
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert_eq!(w.events().contacts[0].kind, ContactEventKind::Begin);
    w.set_body_transform(b, at(1.01)).unwrap();
    w.set_body_velocity(b, -Vec2::X * 2.0, 0.0).unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert!(w.body_velocity(b).unwrap().0.x > -2.0);
    assert!(w.events().contacts.is_empty());
    w.set_body_transform(b, at(1.01)).unwrap();
    w.set_body_velocity(b, Vec2::ZERO, 0.0).unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert_eq!(w.events().contacts.len(), 1);
    assert_eq!(w.events().contacts[0].kind, ContactEventKind::End);
}

#[test]
fn kinematic_half_turn_is_committed() {
    let mut w = world();
    let b = w
        .create_body(BodyDesc2d {
            angular_velocity: 4.0,
            ..BodyDesc2d::kinematic_at(Vec2::ZERO)
        })
        .unwrap();
    w.step_with_scheduler(1.0, &InlineScheduler).unwrap();
    let q = w.body_transform(b).unwrap().q;
    assert_eq!(q.sin, 0.0);
    assert!(q.cos < -0.999);
    assert_eq!(w.moved_bodies()[0].body_id, b);
}

#[test]
fn extreme_density_fails_atomically() {
    let mut w = world();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let old = w.canonical_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        w.attach_shape(
            b,
            ShapeDesc2d {
                density: f32::MAX,
                ..circle(1.0)
            }
        ),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(old, w.canonical_digest(DigestMode::ExactInternal).unwrap());
    assert_eq!(w.attach_shape(b, circle(1.0)).unwrap().index, 0);
}

#[test]
fn high_friction_remains_encodable() {
    let mut w = world();
    for desc in [
        BodyDesc2d::static_at(Vec2::ZERO),
        BodyDesc2d::dynamic_at(Vec2::X),
    ] {
        let b = w.create_body(desc).unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d {
                friction: 1e20,
                ..circle(0.5)
            },
        )
        .unwrap();
    }
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    w.canonical_digest(DigestMode::ExactInternal).unwrap();
    assert!(w.events().quarantined.is_empty());
}

#[test]
fn tiny_mass_has_physical_inverse() {
    let mut w = world();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(
        b,
        ShapeDesc2d {
            density: 1e-9,
            ..circle(1.0)
        },
    )
    .unwrap();
    w.apply_impulse(b, Vec2::X * (core::f32::consts::PI * 1e-9))
        .unwrap();
    assert!(abs_f32(w.body_velocity(b).unwrap().0.x - 1.0) < 1e-6);
}

#[cfg(feature = "f64-world")]
#[test]
fn sub_ulp_motion_accumulates_in_world_coordinates() {
    use baryx_2d::{World2dF64, foundation::math::DVec2};
    let mut w =
        World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, SolverConfig::default()).unwrap();
    let b = w
        .create_body_f64(
            DVec2::new(1_000_000.0, 0.0),
            BodyDesc2d {
                linear_velocity: Vec2::X,
                ..BodyDesc2d::kinematic_at(Vec2::ZERO)
            },
        )
        .unwrap();
    for _ in 0..60 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    assert!((w.body_transform_f64(b).unwrap().p.x - 1_000_001.0).abs() < 1e-6);
    assert_eq!(
        w.body_transform(b).unwrap().p.sub_to_f32(w.origin()).x,
        1_000_001.0
    );
}

#[test]
fn strict_configuration_is_atomic() {
    let bad = SolverConfig {
        substeps: 0,
        ..Default::default()
    };
    assert_eq!(
        World2d::try_with_config(Vec2::new(f32::NAN, 0.0), bad).unwrap_err(),
        PhysicsError::NonFinite
    );
    let mut w = World2d::new();
    for config in [
        bad,
        SolverConfig {
            extra_substeps: u32::MAX,
            ..Default::default()
        },
        SolverConfig {
            extra_solver_iterations: u32::MAX,
            ..Default::default()
        },
    ] {
        assert_eq!(
            World2d::try_with_config(Vec2::ZERO, config).unwrap_err(),
            PhysicsError::InvalidParameter
        );
        assert_eq!(w.set_config(config), Err(PhysicsError::InvalidParameter));
        assert_eq!(*w.config(), SolverConfig::default());
    }
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
}

#[test]
fn extra_substeps_match_an_equivalent_fixed_step_count() {
    let fall = |substeps, extra_substeps| {
        let mut w = World2d::try_with_config(
            -Vec2::Y,
            SolverConfig {
                substeps,
                extra_substeps,
                ..Default::default()
            },
        )
        .unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        w.step_with_scheduler(1.0, &InlineScheduler).unwrap();
        w.body_transform(b).unwrap().p.y
    };
    assert_eq!(fall(1, 3), fall(4, 0));
    assert_eq!(fall(1, 3), -0.625);
    assert_eq!(fall(1, 0), -1.0);
}

#[test]
fn extra_solver_iterations_propagate_a_coupled_contact() {
    let solve = |extra_solver_iterations| {
        let (mut w, b) = circles(1.0);
        w.set_config(SolverConfig {
            substeps: 1,
            extra_solver_iterations,
            ..Default::default()
        })
        .unwrap();
        let c = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * 2.0))
            .unwrap();
        w.attach_shape(c, circle(0.5)).unwrap();
        w.set_body_velocity(c, -Vec2::X, 0.0).unwrap();
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        // Normal velocity residual across the dynamic pair should converge to zero.
        abs_f32(w.body_velocity(c).unwrap().0.x - w.body_velocity(b).unwrap().0.x)
    };
    assert!(solve(4) < 0.1 * solve(0));
}

#[test]
fn linear_slop_controls_touching_without_masking_penetration() {
    let solve = |x, linear_slop| {
        let (mut w, b) = circles(x);
        w.set_config(SolverConfig {
            linear_slop,
            speculative_distance: 0.0,
            ..Default::default()
        })
        .unwrap();
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        (w.events().contacts.len(), w.body_transform(b).unwrap().p.x)
    };
    assert_eq!(solve(1.003, 0.005).0, 1);
    assert_eq!(solve(1.003, 0.0).0, 0);
    assert_eq!(solve(0.997, 0.005).1, solve(0.997, 0.0).1);
    assert!(solve(0.997, 0.0).1 > 0.997);
}

#[test]
fn stage_log_uses_one_tick_and_distinguishes_kinematic_poses() {
    let trace = |x| {
        let mut w = world();
        w.set_config(SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        })
        .unwrap();
        w.create_body(BodyDesc2d::kinematic_at(Vec2::X * x))
            .unwrap();
        for tick in 1..=2 {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            let entries = w.last_determinism_log().entries();
            assert_eq!(entries.len(), 6);
            assert!(entries.iter().all(|e| e.step_index == tick));
        }
        w.last_determinism_log().entries()[4].digest
    };
    assert_ne!(trace(0.0), trace(1.0));
}

#[test]
fn quarantined_body_and_joint_remain_encodable() {
    let mut w = world();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    w.create_joint(JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.0))
        .unwrap();
    w.apply_force(b, Vec2::X * f32::MAX).unwrap();
    w.step_with_scheduler(16.0, &InlineScheduler).unwrap();
    assert_eq!(w.events().quarantined[0].body_id, b);
    w.canonical_digest(DigestMode::ExactInternal).unwrap();
}

#[cfg(feature = "f64-world")]
#[test]
fn rebase_rejects_previous_position_or_center_overflow_atomically() {
    use baryx_2d::{
        World2dF64,
        foundation::math::{DVec2, Rot2, WorldTransform2F64},
    };
    for previous in [true, false] {
        let mut w = World2dF64::new();
        let far = DVec2::new(2e38, 0.0);
        let b = w
            .create_body_f64(
                if previous { far } else { DVec2::ZERO },
                BodyDesc2d::dynamic_at(Vec2::ZERO),
            )
            .unwrap();
        if previous {
            w.set_body_transform_f64(
                b,
                WorldTransform2F64 {
                    p: DVec2::ZERO,
                    q: Rot2::IDENTITY,
                },
            )
            .unwrap();
        } else {
            let mut s = circle(0.1);
            s.local_transform.p = Vec2::X * 2e38;
            w.attach_shape(b, s).unwrap();
        }
        let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            w.set_origin(DVec2::new(-2e38, 0.0)),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(w.origin(), DVec2::ZERO);
        assert_eq!(
            w.canonical_digest(DigestMode::ExactInternal).unwrap(),
            before
        );
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn hybrid_raycast_returns_world_point_after_rebase() {
    use baryx_2d::{World2dF64, WorldRayHit2dF64, foundation::math::DVec2};
    let origin = DVec2::new(100_000_000.125, 9.0);
    let mut w = World2dF64::try_with_origin(origin, Vec2::ZERO, SolverConfig::default()).unwrap();
    let b = w
        .create_body_f64(
            origin.offset(Vec2::X * 3.0),
            BodyDesc2d::static_at(Vec2::ZERO),
        )
        .unwrap();
    w.attach_shape(b, circle(0.5)).unwrap();
    w.sync_queries().unwrap();
    for shift in [0.0, 4.0] {
        w.set_origin(origin.offset(Vec2::X * shift)).unwrap();
        let hit: WorldRayHit2dF64 = w
            .cast_ray_f64(origin, Vec2::X, 5.0, CollisionFilter::ALL)
            .unwrap();
        assert_eq!(hit.point, origin.offset(Vec2::X * 2.5));
        assert_eq!(hit.body_id, b);
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn hybrid_rotation_preserves_offset_com_below_local_ulp() {
    use baryx_2d::{World2dF64, foundation::math::DVec2};
    let mut w =
        World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, SolverConfig::default()).unwrap();
    let p = DVec2::new(1_000_000.0, 0.0);
    let b = w
        .create_body_f64(
            p,
            BodyDesc2d {
                angular_velocity: 4.0,
                is_bullet: true,
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            },
        )
        .unwrap();
    let mut s = circle(0.1);
    s.local_transform.p = Vec2::X * 0.01;
    w.attach_shape(b, s).unwrap();
    w.step_with_scheduler(1.0, &InlineScheduler).unwrap();
    let next = w.body_transform_f64(b).unwrap();
    assert!((next.p.x - p.x - 0.02).abs() < 1e-7);
}

#[test]
fn quarantined_contact_does_not_poison_future_snapshots() {
    let (mut w, b) = circles(1.0);
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    w.apply_force(b, -Vec2::X * f32::MAX).unwrap();
    w.step_with_scheduler(16.0, &InlineScheduler).unwrap();
    assert_eq!(w.events().quarantined[0].body_id, b);
    w.canonical_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(w.events().contacts.len(), 1);
    assert_eq!(w.events().contacts[0].kind, ContactEventKind::End);
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert!(w.events().contacts.is_empty());
    w.canonical_digest(DigestMode::ExactInternal).unwrap();
}

#[test]
fn rejected_zero_mass_and_overflowing_compound_leave_body_intact() {
    let mut w = world();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();
    for density in [0.0, f32::from_bits(1)] {
        assert!(
            w.attach_shape(
                b,
                ShapeDesc2d {
                    density,
                    ..circle(0.1)
                }
            )
            .is_err()
        );
        assert_eq!(
            before,
            w.canonical_digest(DigestMode::ExactInternal).unwrap()
        );
    }
    w.attach_shape(b, circle(1.0)).unwrap();
    let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();
    let mut offset = circle(1.0);
    offset.local_transform.p = Vec2::X * 1e30;
    assert_eq!(w.attach_shape(b, offset), Err(PhysicsError::NonFinite));
    assert_eq!(
        before,
        w.canonical_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[test]
fn grazing_near_miss_and_separating_bullet_are_free_to_move() {
    for (x, y) in [(-1.0, 0.201), (0.19, 0.0)] {
        let (mut w, b, _) = bullet_scene(y);
        w.set_body_transform(
            b,
            Transform2 {
                p: Vec2::new(x, y),
                ..Default::default()
            },
        )
        .unwrap();
        w.attach_shape(b, circle(0.1)).unwrap();
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        assert!(w.body_transform(b).unwrap().p.x >= x + 1.99);
    }
}

#[test]
fn rotating_offset_bullet_cannot_sweep_through_static_circle() {
    let (mut w, b, _) = bullet_scene(0.0);
    w.attach_shape(b, circle(0.05)).unwrap();
    let mut arm = circle(0.1);
    arm.local_transform.p = -Vec2::Y;
    arm.density = 0.0;
    w.attach_shape(b, arm).unwrap();
    w.set_body_velocity(b, Vec2::ZERO, 4.0).unwrap();
    w.step_with_scheduler(1.0, &InlineScheduler).unwrap();
    assert!(w.body_transform(b).unwrap().q.cos > 0.0);
}

#[test]
fn filtered_static_overlap_leaves_sleepers_alone() {
    let (mut w, b) = sleeper(1.0);
    let wall = w.create_body(BodyDesc2d::static_at(Vec2::X * 0.8)).unwrap();
    w.attach_shape(
        wall,
        ShapeDesc2d {
            filter: CollisionFilter::NONE,
            ..circle(0.5)
        },
    )
    .unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
}

#[test]
fn extra_solver_work_and_stage_logs_are_width_invariant() {
    use baryx_2d::foundation::simd::SimdMode;
    let run = |simd_mode| {
        let mut w = World2d::try_with_config(
            -Vec2::Y,
            SolverConfig {
                simd_mode,
                extra_substeps: 1,
                extra_solver_iterations: 2,
                linear_slop: 0.001,
                enable_determinism_log: true,
                ..Default::default()
            },
        )
        .unwrap();
        let ground = w.create_body(BodyDesc2d::static_at(-Vec2::Y)).unwrap();
        w.attach_shape(
            ground,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(30.0, 0.5)).unwrap())),
        )
        .unwrap();
        for x in 0..17 {
            let b = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(x as f32, -0.003)))
                .unwrap();
            w.attach_shape(b, circle(0.5)).unwrap();
        }
        for _ in 0..5 {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        (
            w.canonical_digest(DigestMode::ExactInternal).unwrap(),
            w.last_determinism_log().entries().to_vec(),
        )
    };
    let reference = run(SimdMode::Scalar4);
    assert_eq!(run(SimdMode::Wide4), reference);
    assert_eq!(run(SimdMode::Auto), reference);
}

#[test]
fn dropped_and_persisting_contacts_share_one_transition_pass() {
    let mut w = world();
    let mut bodies = Vec::new();
    for x in [0.0, 4.0, 8.0] {
        let a = w.create_body(BodyDesc2d::static_at(Vec2::X * x)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * (x + 1.0)))
            .unwrap();
        w.attach_shape(a, circle(0.5)).unwrap();
        w.attach_shape(b, circle(0.5)).unwrap();
        bodies.push(b);
    }
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert_eq!(w.events().contacts.len(), 3);
    w.set_body_transform(bodies[0], at(-2.0)).unwrap();
    w.set_body_transform(bodies[1], at(5.01)).unwrap();
    w.set_body_velocity(bodies[1], -Vec2::X * 2.0, 0.0).unwrap();
    w.set_body_transform(bodies[2], at(10.0)).unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    let ends = &w.events().contacts;
    assert_eq!(ends.len(), 2);
    assert_eq!([ends[0].body_b, ends[1].body_b], [bodies[0], bodies[2]]);
    assert!(ends.iter().all(|e| e.kind == ContactEventKind::End));
}

#[test]
fn finite_parameter_ranges_have_a_distinct_error() {
    let mut w = world();
    assert_eq!(
        w.step_with_scheduler(0., &InlineScheduler),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        w.step_with_scheduler(f32::NAN, &InlineScheduler),
        Err(PhysicsError::NonFinite)
    );
    let b = w.create_body(BodyDesc2d::default()).unwrap();
    let mut sh = circle(1.);
    sh.restitution = 2.;
    assert_eq!(w.attach_shape(b, sh), Err(PhysicsError::InvalidParameter));
}

fn rect(x: f32, y: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(x, y)).unwrap()))
}

#[test]
fn static_anchor_edit_wakes_parked_joint_without_contacts() {
    let mut w = world();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::default()).unwrap();
    w.create_joint(JointDesc2d::revolute(b, a, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    w.step_with_scheduler(0.6, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    w.attach_shape(a, circle(0.1)).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    w.step_with_scheduler(0.6, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    w.set_body_transform(a, at(1.)).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert!(w.body_transform(b).unwrap().p.x > 0.1);
}

#[test]
fn changing_gravity_restarts_rest_timer_even_with_support() {
    let mut w = world();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::default()).unwrap();
    w.create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    w.step_with_scheduler(0.49, &InlineScheduler).unwrap();
    w.set_gravity(-Vec2::Y * 0.001).unwrap();
    w.step_with_scheduler(0.02, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    w.step_with_scheduler(0.49, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
}

#[test]
fn low_speed_hinge_and_slider_keep_their_island_awake() {
    for hinge in [true, false] {
        let mut w = world();
        let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let b = w.create_body(BodyDesc2d::default()).unwrap();
        let c = w.create_body(BodyDesc2d::default()).unwrap();
        w.create_joint(JointDesc2d::weld(b, c, Vec2::ZERO, Vec2::ZERO))
            .unwrap();
        let mut joint = JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO);
        if hinge {
            if let JointKind2d::Revolute {
                enable_motor,
                motor_speed,
                max_motor_torque,
                ..
            } = &mut joint.kind
            {
                *enable_motor = true;
                *motor_speed = 0.01;
                *max_motor_torque = 2.;
            }
        } else {
            joint.kind = JointKind2d::Prismatic {
                local_anchor_a: Vec2::ZERO,
                local_anchor_b: Vec2::ZERO,
                local_axis_a: Vec2::X,
                reference_angle: 0.,
                enable_limit: false,
                lower_translation: 0.,
                upper_translation: 0.,
                enable_motor: true,
                motor_speed: 0.01,
                max_motor_force: 2.,
            };
        }
        w.create_joint(joint).unwrap();
        for _ in 0..60 {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        assert_eq!(w.is_body_awake(c), Some(true));
        let (v, spin) = w.body_velocity(b).unwrap();
        assert!((if hinge { spin } else { v.x }) > 0.005);
    }
}

#[test]
fn diagonal_box_fast_path_stops_at_euclidean_corner_contact() {
    let mut w = world();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::splat(1.01)))
        .unwrap();
    for id in [a, b] {
        w.attach_shape(id, rect(0.5, 0.5)).unwrap();
    }
    w.set_body_velocity(b, Vec2::splat(-10.), 0.).unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    let p = w.body_transform(b).unwrap().p;
    assert!((p - Vec2::splat(1.)).length() < 1e-4, "{p:?}");
}

#[test]
fn flat_square_elastic_bounce_has_no_spin_discrete_and_ccd() {
    for bullet in [false, true] {
        let mut w = world();
        let a = w
            .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
            .unwrap();
        w.attach_shape(a, rect(8., 0.5)).unwrap();
        let speed = if bullet { 120. } else { 10. };
        let b = w
            .create_body(BodyDesc2d {
                is_bullet: bullet,
                linear_velocity: -Vec2::Y * speed,
                ..BodyDesc2d::dynamic_at(Vec2::Y * if bullet { 1.5 } else { 0.5 })
            })
            .unwrap();
        let mut square = rect(0.5, 0.5);
        square.restitution = 1.;
        w.attach_shape(b, square).unwrap();
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        let (v, spin) = w.body_velocity(b).unwrap();
        assert!(
            spin.abs() < 1e-5 && (v - Vec2::Y * speed).length() < 1e-4,
            "{bullet}: {v:?} {spin}"
        );
        if bullet {
            assert!((w.body_transform(b).unwrap().p.y - 0.5).abs() < 1e-5);
        }
    }
}

#[test]
fn bullet_dynamic_toi_clamps_both_poses_and_transfers_momentum() {
    for (sleeping, bullet, v) in [
        (false, false, 0.),
        (true, false, 0.),
        (false, false, -120.),
        (false, true, -120.),
    ] {
        for reverse in [true, false] {
            let mut w = world();
            let a = BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::X * 120.,
                ..BodyDesc2d::dynamic_at(-Vec2::X)
            };
            let b = BodyDesc2d {
                is_bullet: bullet,
                start_asleep: sleeping,
                linear_velocity: Vec2::X * v,
                ..BodyDesc2d::dynamic_at(Vec2::X * if v == 0. { 0. } else { 2. })
            };
            let (a, b) = if reverse {
                let b = w.create_body(b).unwrap();
                (w.create_body(a).unwrap(), b)
            } else {
                (w.create_body(a).unwrap(), w.create_body(b).unwrap())
            };
            for id in [a, b] {
                w.attach_shape(id, circle(0.1)).unwrap();
            }
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            let x = w.body_transform(a).unwrap().p.x;
            let y = w.body_transform(b).unwrap().p.x;
            assert!(
                (y - x - 0.2).abs() < 1e-5 && (x - if v == 0. { -0.2 } else { 0.4 }).abs() < 1e-5,
                "{x} {y}"
            );
            for id in [a, b] {
                let u = w.body_velocity(id).unwrap().0.x;
                assert!(
                    w.moved_bodies()
                        .iter()
                        .any(|m| m.body_id == id && m.linear_velocity.x == u)
                );
                assert_eq!(w.is_body_awake(id), Some(true));
                assert!((u - 0.5 * (120. + v)).abs() < 1e-4, "{u}");
            }
        }
    }
}

#[test]
fn flush_bullet_cannot_cross_minimum_wall_even_with_large_slop() {
    for linear_slop in [0.005, 1.] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                linear_slop,
                substeps: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w
            .create_body(BodyDesc2d::static_at(Vec2::X * 0.0025))
            .unwrap();
        w.attach_shape(a, rect(0.0025, 4.)).unwrap();
        let b = w
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::X * 120.,
                ..BodyDesc2d::dynamic_at(-Vec2::X * 0.01)
            })
            .unwrap();
        w.attach_shape(b, circle(0.01)).unwrap();
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        assert!(w.body_transform(b).unwrap().p.x <= -0.00999);
    }
}

#[test]
fn rotating_offset_disk_leaves_then_reenters_the_same_floor() {
    for floor_depth in [0.6, 0.59999] {
        let mut w = world();
        let floor = w
            .create_body(BodyDesc2d::static_at(-Vec2::Y * floor_depth))
            .unwrap();
        w.attach_shape(floor, rect(4., 0.5)).unwrap();
        let b = w
            .create_body(BodyDesc2d {
                is_bullet: true,
                ..Default::default()
            })
            .unwrap();
        w.attach_shape(b, circle(0.05)).unwrap();
        let mut tip = circle(0.1);
        tip.local_transform.p = Vec2::X;
        tip.density = 0.;
        w.attach_shape(b, tip).unwrap();
        w.set_body_velocity(b, Vec2::ZERO, 300.).unwrap();
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        let q = w.body_transform(b).unwrap().q;
        assert!(q.cos < -0.999 && q.sin.abs() < 1e-4, "{q:?}");
    }
}

#[test]
fn second_bullet_hits_first_bullet_at_its_clamped_pose() {
    let mut w = world();
    let target = w.create_body(BodyDesc2d::default()).unwrap();
    w.attach_shape(target, circle(0.1)).unwrap();
    let mut launch = |p, v| {
        let b = w
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: v,
                ..BodyDesc2d::dynamic_at(p)
            })
            .unwrap();
        w.attach_shape(b, circle(0.1)).unwrap();
        b
    };
    let first = launch(-Vec2::X, Vec2::X * 120.);
    let second = launch(Vec2::new(-0.2, 1.6), -Vec2::Y * 120.);
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert!((w.body_transform(first).unwrap().p.x + 0.2).abs() < 1e-5);
    assert!((w.body_transform(second).unwrap().p.y - 0.2).abs() < 1e-5);
    assert!((w.body_velocity(second).unwrap().0.y + 60.).abs() < 1e-3);
}

#[test]
fn rounded_negative_determinant_pin_cannot_inject_kinetic_energy() {
    // With unit inverse mass and inertia, rounding K to f32 before
    // inversion makes this determinant negative.
    let arm = Vec2::new(10001., 12000.);
    let radial = arm.normalize_or_zero();
    let mut w = world();
    let a = w.create_body(BodyDesc2d::static_at(arm)).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            linear_velocity: radial,
            ..Default::default()
        })
        .unwrap();
    w.create_joint(JointDesc2d::revolute(a, b, Vec2::ZERO, arm))
        .unwrap();
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    assert!(w.events().quarantined.is_empty());
    let (v, spin) = w.body_velocity(b).unwrap();
    assert!(v.length_squared() + spin * spin < 1e-3, "{v:?} {spin}");
}

#[test]
fn flat_chain_seam_rolls_without_a_second_normal_torque() {
    use baryx_2d::geom::ChainSegment2d;
    let mut w = World2d::new();
    let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    for x in [-2., 0.] {
        let edge = ChainSegment2d::try_new(
            Vec2::X * (x - 2.),
            Vec2::X * x,
            Vec2::X * (x + 2.),
            Vec2::X * (x + 4.),
        )
        .unwrap();
        w.attach_shape(ground, ShapeDesc2d::new(Shape2d::ChainSegment(edge)))
            .unwrap();
    }
    let b = w
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::X,
            angular_velocity: -2.,
            ..BodyDesc2d::dynamic_at(Vec2::new(-0.02, 0.5))
        })
        .unwrap();
    let mut disk = circle(0.5);
    disk.friction = 0.;
    w.attach_shape(b, disk).unwrap();
    for _ in 0..4 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        let mut points = 0;
        w.visit_contact_manifolds(|_, _, m| points += m.point_count);
        assert_eq!(points, 1);
        assert!((w.body_velocity(b).unwrap().1 + 2.).abs() < 1e-5);
    }
    assert!(w.body_transform(b).unwrap().p.x > 0.);
}

#[test]
fn unloaded_side_contact_does_not_put_free_fall_to_sleep() {
    let mut w = World2d::try_with_config(-Vec2::Y * 0.01, Default::default()).unwrap();
    let wall = w
        .create_body(BodyDesc2d::static_at(-Vec2::X * 0.5))
        .unwrap();
    w.attach_shape(wall, rect(0.5, 4.)).unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::X * 0.5))
        .unwrap();
    w.attach_shape(b, circle(0.5)).unwrap();
    w.step_with_scheduler(0.6, &InlineScheduler).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    assert!(w.body_velocity(b).unwrap().0.y < -0.005);
}
