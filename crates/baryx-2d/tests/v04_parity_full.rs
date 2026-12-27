//! Comprehensive 6-layer verification suite for Wave 2 — Track 2A (`baryx-geom2d` & `baryx-2d`
//! mature-engine parity):
//! 1. Analytical Oracles (`WheelJoint2d`, `Chain2d`, `apply_wind_2d`, `explode_2d`,
//!    `enable_restitution_propagation`, `hit_event_speed_threshold`, `set_body_target_transform`,
//!    `decompose_polygon_2d`, `FilterJoint2d`, `MoverJoint2d`, `PogoJoint2d`, unified
//!    `JointSpring2d`, `CoefficientCombineRule` + custom combiners, `enable_dynamic_ccd`,
//!    `CustomConstraint2d`, pull-model `begin_step`/`continue_step`).
//! 2. Determinism & Invariance (`SimdMode::{Scalar4, Wide4, Auto}` x `1..=16` workers).
//! 3. Far-Origin `World2dF64` (`(50_000.0, -50_000.0)` parity & `shift_origin`).
//! 4. Rollback snapshot & `BARYXWLD` binary codec roundtrip (with `CustomConstraintRegistry2d`).
#![cfg(feature = "std")]
#![forbid(unsafe_code)]

use std::sync::Arc;

use baryx_2d::{
    core::{
        extension::{ConstraintStageContext, UserConstraint},
        graph::SolverOwner,
        rollback::DigestMode,
        scheduler::{InlineScheduler, ScopedThreadScheduler},
        solver_sets::Softness,
    },
    foundation::{
        error::PhysicsError,
        hash::CanonicalHasher,
        id::BodyId,
        math::{
            DVec2, Rot2, Transform2, Vec2, WorldTransform2F64, abs_f32, atan2, max_f32, sqrt_f32,
        },
        simd::SimdMode,
    },
    geom::{Box2d, Circle2d, Shape2d},
    *,
};

const DT: f32 = 1.0 / 60.0;

fn wheel_desc(
    body_a: BodyId,
    body_b: BodyId,
    local_anchor_a: Vec2,
    local_anchor_b: Vec2,
    local_axis_a: Vec2,
    spring_hertz: f32,
    spring_damping_ratio: f32,
) -> JointDesc2d {
    let mut d = JointDesc2d::wheel(body_a, body_b, local_anchor_a, local_anchor_b, local_axis_a);
    if let JointKind2d::Wheel {
        spring_hertz: ref mut hz,
        spring_damping_ratio: ref mut zeta,
        ..
    } = d.kind
    {
        *hz = spring_hertz;
        *zeta = spring_damping_ratio;
    }
    d
}

fn shoelace_area(verts: &[Vec2]) -> f32 {
    let mut sum = 0.0f64;
    let n = verts.len();
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        sum += f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y);
    }
    (0.5 * sum).abs() as f32
}

// ============================================================================
// Layer 1: Analytical Oracles
// ============================================================================

#[test]
fn oracle_wheel_joint_suspension_frequency_and_car_ramp_climbing() {
    // 1a. Single-wheel undamped spring frequency matches f = (1 / 2pi) * sqrt(k / m) = f0 within < 5%,
    //     and lateral axle error stays < 1e-3 m.
    let target_hz = 2.5f32;
    let cfg = SolverConfig {
        enable_sleeping: false,
        substeps: 8,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();

    let chassis = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let wheel = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, -0.25)))
        .unwrap();
    w.attach_shape(
        wheel,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    let wj = w
        .create_joint(wheel_desc(
            chassis,
            wheel,
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::Y,
            target_hz,
            0.0, // Undamped SHM
        ))
        .unwrap();
    assert!(w.joint_desc(wj).is_some());

    let mut crossings: Vec<f32> = Vec::new();
    let mut prev_y = w.body_transform(wheel).unwrap().p.y;
    let mut max_lateral_err = 0.0f32;
    for step in 1..=240 {
        w.step_default(DT).unwrap();
        let p = w.body_transform(wheel).unwrap().p;
        max_lateral_err = max_f32(max_lateral_err, abs_f32(p.x));
        if prev_y < 0.0 && p.y >= 0.0 {
            let frac = -prev_y / (p.y - prev_y);
            crossings.push(((step - 1) as f32 + frac) * DT);
        }
        prev_y = p.y;
    }
    assert!(
        max_lateral_err < 1.0e-3,
        "wheel lateral axle error {max_lateral_err} exceeded 1e-3 m"
    );
    assert!(
        crossings.len() >= 4,
        "expected >= 4 upward crossings, got {}",
        crossings.len()
    );
    let avg_period =
        (crossings[crossings.len() - 1] - crossings[0]) / ((crossings.len() - 1) as f32);
    let measured_hz = 1.0 / avg_period;
    let rel_err = abs_f32(measured_hz - target_hz) / target_hz;
    assert!(
        rel_err < 0.05,
        "wheel suspension freq {measured_hz:.4} Hz vs target {target_hz:.4} Hz (err {:.2}%)",
        rel_err * 100.0
    );

    // 1b. 2-wheel 2D car with suspension, travel limits, and rotational motor climbing a ramp + step.
    let car_cfg = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };
    let mut car_w = World2d::try_with_config(Vec2::new(0.0, -9.81), car_cfg).unwrap();

    let terrain = car_w
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    // Flat run -> gentle ramp -> step -> upper plateau.
    let terrain_pts = vec![
        Vec2::new(-5.0, 0.0),
        Vec2::new(3.0, 0.0),
        Vec2::new(7.0, 0.8),
        Vec2::new(8.5, 0.8),
        Vec2::new(8.5, 0.92),
        Vec2::new(16.0, 0.92),
    ];
    let ground_mat = ChainMaterial2d {
        friction: 1.2,
        ..Default::default()
    };
    car_w
        .attach_chain(
            terrain,
            &ChainDesc2d::open(terrain_pts).with_material(ground_mat),
        )
        .unwrap();

    let body = car_w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.0)))
        .unwrap();
    let mut body_shape =
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.1, 0.3)).unwrap()));
    body_shape.density = 1.5;
    car_w.attach_shape(body, body_shape).unwrap();

    let mut wheels = Vec::new();
    let mut joints = Vec::new();
    for &x_off in &[-0.85f32, 0.85f32] {
        let wh = car_w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x_off, 0.45)))
            .unwrap();
        let mut ws = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35).unwrap()));
        ws.density = 1.2;
        ws.friction = 1.4;
        car_w.attach_shape(wh, ws).unwrap();
        let j = car_w
            .create_joint(wheel_desc(
                body,
                wh,
                Vec2::new(x_off, -0.45),
                Vec2::ZERO,
                Vec2::Y,
                5.0,
                0.75,
            ))
            .unwrap();
        car_w.set_joint_limits(j, Some((-0.30, 0.25))).unwrap();
        car_w
            .set_joint_drive(
                j,
                Some(JointDrive2d {
                    speed: -12.0, // CW spin drives +X
                    max_effort: 45.0,
                }),
            )
            .unwrap();
        wheels.push((wh, x_off));
        joints.push(j);
    }

    let mut worst_axle_err = 0.0f32;
    for _ in 0..240 {
        car_w.step_default(DT).unwrap();
        let tf_c = car_w.body_transform(body).unwrap();
        let lateral = tf_c.q.rotate(Vec2::X);
        for &(wh, x_off) in &wheels {
            let anchor_a = tf_c.p + tf_c.q.rotate(Vec2::new(x_off, -0.45));
            let p_w = car_w.body_transform(wh).unwrap().p;
            let lat_err = abs_f32((p_w - anchor_a).dot(lateral));
            worst_axle_err = max_f32(worst_axle_err, lat_err);
        }
    }
    let final_pos = car_w.body_transform(body).unwrap().p;
    assert!(
        final_pos.x > 8.8 && final_pos.y > 1.45,
        "2-wheel car failed to climb ramp+step: final pos = {final_pos:?}"
    );
    assert!(
        worst_axle_err < 0.05,
        "car wheel transient impact lateral axle drift {worst_axle_err} exceeded 0.05 m"
    );
    // Once rolling smoothly on the upper plateau (past the vertical step impact), lateral axle error
    // returns to < 1e-3 m.
    let mut steady_axle_err = 0.0f32;
    for _ in 0..30 {
        car_w.step_default(DT).unwrap();
        let tf_c = car_w.body_transform(body).unwrap();
        let lateral = tf_c.q.rotate(Vec2::X);
        for &(wh, x_off) in &wheels {
            let anchor_a = tf_c.p + tf_c.q.rotate(Vec2::new(x_off, -0.45));
            let p_w = car_w.body_transform(wh).unwrap().p;
            steady_axle_err = max_f32(steady_axle_err, abs_f32((p_w - anchor_a).dot(lateral)));
        }
    }
    assert!(
        steady_axle_err < 1.0e-3,
        "car wheel steady lateral axle error {steady_axle_err} exceeded 1e-3 m"
    );
}

#[test]
fn oracle_chain_2d_200_segments_zero_ghost_bumps_and_material_editing() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();

    let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let seg_count = 200usize;
    let pts: Vec<Vec2> = (0..=seg_count)
        .map(|i| Vec2::new(i as f32 * 0.25, 0.0))
        .collect();
    let mat = ChainMaterial2d {
        friction: 0.15,
        restitution: 0.0,
        ..Default::default()
    };
    let chain = w
        .attach_chain(ground, &ChainDesc2d::open(pts).with_material(mat))
        .unwrap();
    assert_eq!(chain.segment_count(), seg_count);

    // High-speed sliding circle and box over all 200 internal ghost-welded vertices.
    let mut circle_desc = BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.35));
    circle_desc.linear_velocity = Vec2::new(12.0, 0.0);
    circle_desc.fixed_rotation = true;
    let circle = w.create_body(circle_desc).unwrap();
    let mut cs = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35).unwrap()));
    cs.friction = 0.15;
    cs.restitution = 0.0;
    w.attach_shape(circle, cs).unwrap();

    let mut box_desc = BodyDesc2d::dynamic_at(Vec2::new(4.0, 0.35));
    box_desc.linear_velocity = Vec2::new(12.0, 0.0);
    box_desc.fixed_rotation = true;
    let slider = w.create_body(box_desc).unwrap();
    let mut bs = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.35)).unwrap()));
    bs.friction = 0.15;
    bs.restitution = 0.0;
    w.attach_shape(slider, bs).unwrap();

    // Prevent the two test bodies from colliding with each other.
    w.create_joint(JointDesc2d::filter(circle, slider)).unwrap();

    // Let settle for 2 ticks, then slide across >100 segments checking zero upward bounce and
    // monotonic horizontal deceleration.
    for _ in 0..2 {
        w.step_default(DT).unwrap();
    }
    let mut prev_vc = w.body_velocity(circle).unwrap().0.x;
    let mut prev_vb = w.body_velocity(slider).unwrap().0.x;
    for step in 0..160 {
        w.step_default(DT).unwrap();
        let (vc, _) = w.body_velocity(circle).unwrap();
        let (vb, _) = w.body_velocity(slider).unwrap();
        assert!(
            vc.y <= 0.02,
            "circle ghost bump at step {step}: vy = {}",
            vc.y
        );
        assert!(vb.y <= 0.02, "box ghost bump at step {step}: vy = {}", vb.y);
        assert!(
            vc.x <= prev_vc + 1.0e-3 && vc.x >= 0.0,
            "circle non-monotonic vx at step {step}: {} -> {}",
            prev_vc,
            vc.x
        );
        assert!(
            vb.x <= prev_vb + 1.0e-3 && vb.x >= 0.0,
            "box non-monotonic vx at step {step}: {} -> {}",
            prev_vb,
            vb.x
        );
        prev_vc = vc.x;
        prev_vb = vb.x;
    }
    assert!(w.body_transform(circle).unwrap().p.x > 25.0);
    assert!(w.body_transform(slider).unwrap().p.x > 28.0);

    // Per-segment and uniform chain material edits + detach_chain.
    let icy = ChainMaterial2d {
        friction: 0.02,
        restitution: 0.5,
        ..Default::default()
    };
    w.set_chain_segment_material(&chain, 10, icy).unwrap();
    assert_eq!(w.shape(chain.shape_at(10).unwrap()).unwrap().friction, 0.02);
    w.set_chain_all_materials(&chain, icy).unwrap();
    assert_eq!(
        w.shape(chain.shape_at(199).unwrap()).unwrap().restitution,
        0.5
    );
    w.detach_chain(&chain).unwrap();
    assert!(w.shape(chain.shape_at(0).unwrap()).is_none());
}

#[test]
fn oracle_apply_wind_2d_drag_lift_and_stability_clamp() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();

    // 45-deg tilted slender box (nose up: -45 deg rotation so bottom long face faces wind).
    let hx = 1.0f32;
    let hy = 0.05f32;
    let mut bd = BodyDesc2d::dynamic_at(Vec2::ZERO);
    bd.rotation = Rot2::from_radians(-std::f32::consts::FRAC_PI_4);
    bd.fixed_rotation = true;
    let airfoil = w.create_body(bd).unwrap();
    let mut sd = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(hx, hy)).unwrap()));
    sd.density = 10.0; // mass = 10 * (2*1.0) * (2*0.05) = 2.0 kg
    let s_air = w.attach_shape(airfoil, sd).unwrap();

    let wind_speed = 10.0f32;
    let rho = 1.225f32;
    let cd = 1.2f32;
    let cl = 0.8f32;
    let wind = WindDesc2d {
        velocity: Vec2::new(wind_speed, 0.0),
        drag: cd,
        lift: cl,
        air_density: rho,
        wake: true,
    };
    w.apply_wind(s_air, wind).unwrap();
    w.step_default(DT).unwrap();

    let (vel, _) = w.body_velocity(airfoil).unwrap();
    let mass = 10.0 * (2.0 * hx) * (2.0 * hy);
    let measured_force = vel * (mass / DT);

    // Analytical windward projections at 45 degrees:
    // A_perp = 2*hx*sin(45) + 2*hy*cos(45) = sqrt(2) * (hx + hy)
    // Lift effective windward projection = (2*hx - 2*hy) * sin(45) * cos(45) = (hx - hy)
    let q_dyn = 0.5 * rho * wind_speed * wind_speed;
    let expected_drag = q_dyn * cd * sqrt_f32(2.0) * (hx + hy);
    let expected_lift = q_dyn * cl * (hx - hy);

    assert!(
        abs_f32(measured_force.x - expected_drag) / expected_drag < 0.01,
        "drag force {} vs analytical {}",
        measured_force.x,
        expected_drag
    );
    assert!(
        measured_force.y > 0.0 && abs_f32(measured_force.y - expected_lift) / expected_lift < 0.01,
        "lift force {} vs analytical {}",
        measured_force.y,
        expected_lift
    );

    // High-wind stability clamp: hurricane wind must never reverse or overshoot wind velocity in 1 step.
    let light = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 5.0)))
        .unwrap();
    let mut ls = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    ls.density = 0.05;
    let s_light = w.attach_shape(light, ls).unwrap();
    let hurricane = WindDesc2d::new(Vec2::new(5_000.0, 0.0), 2.0, 0.0);
    w.apply_wind(s_light, hurricane).unwrap();
    w.step_default(DT).unwrap();
    let (v_light, _) = w.body_velocity(light).unwrap();
    assert!(
        v_light.x > 0.0 && v_light.x <= hurricane.velocity.x * 1.05,
        "high-wind stability clamp failed: vx = {}",
        v_light.x
    );
}

#[test]
fn oracle_explode_2d_radial_symmetry_and_static_occlusion() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();

    // 12 equal boxes in a symmetric ring around the origin.
    let radius_ring = 3.0f32;
    let mut ring_bodies = Vec::new();
    for i in 0..12 {
        let angle = (i as f32) * (std::f32::consts::TAU / 12.0);
        let q = Rot2::from_radians(angle);
        let pos = q.rotate(Vec2::new(radius_ring, 0.0));
        let mut bd = BodyDesc2d::dynamic_at(pos);
        bd.rotation = q;
        let b = w.create_body(bd).unwrap();
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.3)).unwrap())),
        )
        .unwrap();
        ring_bodies.push((b, pos.normalize_or_zero()));
    }
    w.sync_queries().unwrap();

    let affected = w
        .explode(ExplosionDesc2d::new(Vec2::ZERO, 2.0, 4.0, 10.0))
        .unwrap();
    assert_eq!(affected, 12);

    let ref_speed = w.body_velocity(ring_bodies[0].0).unwrap().0.length();
    assert!(ref_speed > 1.0);
    for (idx, &(b, expected_dir)) in ring_bodies.iter().enumerate() {
        let (v, _) = w.body_velocity(b).unwrap();
        let speed = v.length();
        assert!(
            abs_f32(speed - ref_speed) < 1.0e-3,
            "box {idx} speed {speed} broke radial symmetry vs {ref_speed}"
        );
        let align = v.normalize_or_zero().dot(expected_dir);
        assert!(
            align > 0.999,
            "box {idx} velocity direction misaligned: dot = {align}"
        );
    }

    // Static occlusion test: shield one box behind a thick static wall.
    let mut wo = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let wall = wo
        .create_body(BodyDesc2d::static_at(Vec2::new(1.5, 0.0)))
        .unwrap();
    wo.attach_shape(
        wall,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 2.0)).unwrap())),
    )
    .unwrap();
    let shielded = wo
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(3.0, 0.0)))
        .unwrap();
    wo.attach_shape(
        shielded,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.3)).unwrap())),
    )
    .unwrap();
    let exposed = wo
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-3.0, 0.0)))
        .unwrap();
    wo.attach_shape(
        exposed,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.3)).unwrap())),
    )
    .unwrap();
    wo.sync_queries().unwrap();

    // Default `ExplosionDesc2d::new` enables static occlusion (matching 3D).
    let blast = ExplosionDesc2d::new(Vec2::ZERO, 2.0, 4.0, 12.0);
    assert!(blast.occlusion);
    let count = wo.explode(blast).unwrap();
    assert_eq!(count, 1);
    assert_eq!(wo.body_velocity(shielded).unwrap().0, Vec2::ZERO);
    assert!(wo.body_velocity(exposed).unwrap().0.x < -1.0);

    // Explicitly disabling occlusion lets the blast pass through the wall.
    let mut unoccluded = ExplosionDesc2d::new(Vec2::ZERO, 2.0, 4.0, 12.0);
    unoccluded.occlusion = false;
    assert_eq!(wo.explode(unoccluded).unwrap(), 2);
    assert!(wo.body_velocity(shielded).unwrap().0.x > 1.0);
}

#[test]
fn oracle_restitution_propagation_5_ball_newtons_cradle() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        enable_restitution_propagation: true,
        restitution_iterations: 8,
        restitution_threshold: 0.01,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();

    let r = 0.5f32;
    let v0 = 5.0f32;
    let mut balls = Vec::new();
    for i in 0..5 {
        // Ball 0 starts just left of touching ball 1; balls 1..4 are touching in a line.
        let x = if i == 0 {
            -0.015
        } else {
            (i as f32) * (2.0 * r)
        };
        let mut bd = BodyDesc2d::dynamic_at(Vec2::new(x, 0.0));
        if i == 0 {
            bd.linear_velocity = Vec2::new(v0, 0.0);
        }
        let b = w.create_body(bd).unwrap();
        let mut sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()));
        sd.friction = 0.0;
        sd.restitution = 1.0;
        w.attach_shape(b, sd).unwrap();
        balls.push(b);
    }

    for _ in 0..10 {
        w.step_default(DT).unwrap();
    }

    let v_end = w.body_velocity(balls[4]).unwrap().0.x;
    assert!(
        v_end >= 0.95 * v0,
        "5-ball Newton's cradle end ball vx = {v_end} < 0.95 * {v0}"
    );
    for (idx, &b) in balls[1..4].iter().enumerate() {
        let vx = abs_f32(w.body_velocity(b).unwrap().0.x);
        assert!(
            vx < 0.05 * v0,
            "intermediate ball {} vx = {vx} >= 0.05 * {v0}",
            idx + 1
        );
    }
}

#[test]
fn oracle_hit_event_speed_threshold_and_approach_speed() {
    let g = 9.81f32;
    let cfg = SolverConfig {
        enable_sleeping: false,
        hit_event_speed_threshold: 4.0,
        restitution_threshold: 0.5,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::new(0.0, -g), cfg).unwrap();

    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let mut fs = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap()));
    fs.enable_hit_events = true;
    w.attach_shape(floor, fs).unwrap();

    // Low drop: height = 0.25 m -> v = sqrt(2*g*0.25) = 2.21 m/s < 4.0 -> 0 Hit events.
    let low_ball = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-2.0, 0.5 + 0.25)))
        .unwrap();
    let mut ls = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    ls.enable_hit_events = true;
    w.attach_shape(low_ball, ls).unwrap();

    // High drop: height = 2.0 m -> v = sqrt(2*g*2.0) = 6.264 m/s >= 4.0 -> Hit event emitted.
    let h = 2.0f32;
    let high_ball = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 0.5 + h)))
        .unwrap();
    let mut hs = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    hs.enable_hit_events = true;
    w.attach_shape(high_ball, hs).unwrap();

    let mut low_hits = 0usize;
    let mut high_approach: Option<f32> = None;
    for _ in 0..90 {
        w.step_default(DT).unwrap();
        for ev in &w.events().contacts {
            if let ContactEventKind::Hit { approach_speed, .. } = ev.kind {
                if ev.body_a == low_ball || ev.body_b == low_ball {
                    low_hits += 1;
                }
                if (ev.body_a == high_ball || ev.body_b == high_ball) && high_approach.is_none() {
                    high_approach = Some(approach_speed);
                }
            }
        }
    }
    assert_eq!(low_hits, 0, "low-speed drop should emit 0 Hit events");
    let expected_v = sqrt_f32(2.0 * g * h);
    let measured = high_approach.expect("high-speed drop must emit Hit event");
    let rel_err = abs_f32(measured - expected_v) / expected_v;
    assert!(
        rel_err < 0.03,
        "Hit approach_speed {measured:.4} vs sqrt(2gh) = {expected_v:.4} (err {:.2}%)",
        rel_err * 100.0
    );
}

#[test]
fn oracle_kinematic_set_body_target_transform_elevator_lift_and_sleep() {
    let cfg = SolverConfig {
        enable_sleeping: true,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();

    let elev = w
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, 0.0)))
        .unwrap();
    w.attach_shape(
        elev,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(2.0, 0.2)).unwrap())),
    )
    .unwrap();

    let rider = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.55)))
        .unwrap();
    w.attach_shape(
        rider,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.35)).unwrap())),
    )
    .unwrap();

    // Lift elevator smoothly from y = 0.0 to y = 3.0 over 90 ticks.
    for step in 1..=90 {
        let target_y = 3.0 * (step as f32 / 90.0);
        w.set_body_target_transform(
            elev,
            Transform2 {
                p: Vec2::new(0.0, target_y),
                q: Rot2::IDENTITY,
            },
            DT,
        )
        .unwrap();
        w.step_default(DT).unwrap();
        let elev_y = w.body_transform(elev).unwrap().p.y;
        let rider_y = w.body_transform(rider).unwrap().p.y;
        assert!(
            rider_y >= elev_y + 0.2 + 0.35 - 0.03,
            "rider tunneled into elevator at step {step}: rider_y={rider_y}, elev_y={elev_y}"
        );
    }

    // Stop elevator at y = 3.0; dynamic rider must settle and fall asleep.
    let stop_tf = w.body_transform(elev).unwrap();
    for _ in 0..120 {
        w.set_body_target_transform(elev, stop_tf, DT).unwrap();
        w.step_default(DT).unwrap();
    }
    assert!(
        !w.is_body_awake(rider).unwrap(),
        "rider on stopped elevator should fall asleep"
    );
}

#[test]
fn oracle_decompose_polygon_2d_concave_shapes_area_winding_and_world_simulation() {
    let shapes: [(&str, Vec<Vec2>); 4] = [
        (
            "L-shape",
            vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(2.0, 0.0),
                Vec2::new(2.0, 0.6),
                Vec2::new(0.6, 0.6),
                Vec2::new(0.6, 2.0),
                Vec2::new(0.0, 2.0),
            ],
        ),
        (
            "U-shape",
            vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(3.0, 0.0),
                Vec2::new(3.0, 2.0),
                Vec2::new(2.2, 2.0),
                Vec2::new(2.2, 0.6),
                Vec2::new(0.8, 0.6),
                Vec2::new(0.8, 2.0),
                Vec2::new(0.0, 2.0),
            ],
        ),
        (
            "C-shape",
            vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(2.5, 0.0),
                Vec2::new(2.5, 0.5),
                Vec2::new(0.5, 0.5),
                Vec2::new(0.5, 1.5),
                Vec2::new(2.5, 1.5),
                Vec2::new(2.5, 2.0),
                Vec2::new(0.0, 2.0),
            ],
        ),
        (
            "5-point star",
            (0..10)
                .map(|i| {
                    let r = if i % 2 == 0 { 1.5 } else { 0.6 };
                    let a = (i as f32) * (std::f32::consts::TAU / 10.0);
                    let q = Rot2::from_radians(a);
                    q.rotate(Vec2::new(r, 0.0))
                })
                .collect(),
        ),
    ];

    for (name, verts) in &shapes {
        let expected_area = shoelace_area(verts);
        let pieces = decompose_polygon_2d(verts).unwrap();
        assert!(!pieces.is_empty(), "{name} produced no pieces");
        let mut total_area = 0.0f32;
        for poly in &pieces {
            poly.validate().unwrap();
            assert!(poly.count as usize <= baryx_geom2d::shape::MAX_POLYGON_VERTICES_2D);
            total_area += shoelace_area(poly.vertices());
        }
        assert!(
            abs_f32(total_area - expected_area) < 1.0e-5,
            "{name} area mismatch: {total_area} vs {expected_area}"
        );

        // Winding reversal + cyclic start rotation must produce bit-identical pieces.
        let mut reversed = verts.clone();
        reversed.reverse();
        let pieces_rev = decompose_polygon_2d(&reversed).unwrap();
        assert_eq!(pieces, pieces_rev, "{name} not winding-invariant");

        let mut rotated = verts.clone();
        let shift = 3 % rotated.len();
        rotated.rotate_left(shift);
        let pieces_rot = decompose_polygon_2d(&rotated).unwrap();
        assert_eq!(pieces, pieces_rot, "{name} not cyclic-start-invariant");
    }

    // Attach decomposed star pieces to a dynamic body in World2d and drop onto static ground.
    let mut w = World2d::new();
    let ground = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    w.attach_shape(
        ground,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
    )
    .unwrap();
    let star_body = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 3.0)))
        .unwrap();
    for poly in decompose_polygon_2d_with_radius(&shapes[3].1, 0.01).unwrap() {
        w.attach_shape(star_body, ShapeDesc2d::new(Shape2d::Polygon(poly)))
            .unwrap();
    }
    for _ in 0..90 {
        w.step_default(DT).unwrap();
    }
    let y = w.body_transform(star_body).unwrap().p.y;
    assert!(y > 0.5 && y < 2.0, "decomposed star resting y = {y}");
}

#[test]
fn oracle_filter_mover_pogo_and_unified_joint_springs() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();

    let anchor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();

    // 1. FilterJoint2d: disables collision between overlapping dynamic bodies and rejects collide_connected = true.
    let fa = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-5.0, 0.0)))
        .unwrap();
    let fb = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-5.0, 0.0)))
        .unwrap();
    for b in [fa, fb] {
        w.attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    let mut bad_filter = JointDesc2d::filter(fa, fb);
    bad_filter.collide_connected = true;
    assert_eq!(
        w.create_joint(bad_filter),
        Err(PhysicsError::InvalidParameter)
    );
    let fj = w.create_joint(JointDesc2d::filter(fa, fb)).unwrap();
    assert_eq!(
        w.set_joint_collide_connected(fj, true),
        Err(PhysicsError::InvalidParameter)
    );

    // 2. MoverJoint2d: drives horizontal speed to 4.0 m/s under force cap while gravity acts freely on Y.
    let mover_body = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 2.0)))
        .unwrap();
    w.attach_shape(
        mover_body,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d::mover(
        anchor,
        mover_body,
        Vec2::new(4.0, 0.0),
        Vec2::new(30.0, 0.0),
    ))
    .unwrap();

    // 3. PogoJoint2d: spring support along +Y maintaining rest_length = 2.0 above static anchor.
    let pogo_body = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(5.0, 1.2)))
        .unwrap();
    w.attach_shape(
        pogo_body,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d::pogo(
        anchor,
        pogo_body,
        Vec2::new(5.0, 0.0),
        Vec2::ZERO,
        Vec2::Y,
        2.0,
        5.0,
        0.9,
    ))
    .unwrap();

    // 4. Unified JointSpring2d on Revolute, Prismatic, and Distance.
    let mut w_z = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
    let base = w_z.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();

    let rev_b = w_z.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w_z.attach_shape(
        rev_b,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.2)).unwrap())),
    )
    .unwrap();
    let rev_j = w_z
        .create_joint(JointDesc2d::revolute(base, rev_b, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    w_z.set_joint_spring(
        rev_j,
        Some(JointSpring2d::new(4.0, 0.8, 0.8).with_max_effort(50.0)),
    )
    .unwrap();
    w_z.set_joint_spring_target(rev_j, 0.6).unwrap();
    w_z.set_joint_spring_limits(rev_j, Some(40.0)).unwrap();

    let pris_b = w_z
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(3.0, 0.0)))
        .unwrap();
    w_z.attach_shape(
        pris_b,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.3)).unwrap())),
    )
    .unwrap();
    let pris_j = w_z
        .create_joint(JointDesc2d::prismatic(
            base,
            pris_b,
            Vec2::new(3.0, 0.0),
            Vec2::ZERO,
            Vec2::X,
        ))
        .unwrap();
    w_z.set_joint_spring(pris_j, Some(JointSpring2d::new(4.0, 0.85, 1.25)))
        .unwrap();

    let dist_b = w_z
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 4.5)))
        .unwrap();
    w_z.attach_shape(
        dist_b,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    let dist_j = w_z
        .create_joint(JointDesc2d::distance(
            base,
            dist_b,
            Vec2::new(0.0, 3.0),
            Vec2::ZERO,
            1.5,
        ))
        .unwrap();
    w_z.set_joint_limits(dist_j, Some((0.5, 4.0))).unwrap();
    w_z.set_joint_spring(dist_j, Some(JointSpring2d::new(4.0, 0.85, 2.5)))
        .unwrap();

    for _ in 0..90 {
        w.step_default(DT).unwrap();
        w_z.step_default(DT).unwrap();
    }

    // Filter bodies never separated horizontally due to overlap contact.
    assert!(
        abs_f32(w.body_transform(fa).unwrap().p.x - w.body_transform(fb).unwrap().p.x) < 1.0e-5,
        "FilterJoint2d bodies should not collide"
    );
    // Mover reached target X velocity while Y fell under gravity.
    let (mv, _) = w.body_velocity(mover_body).unwrap();
    assert!(
        abs_f32(mv.x - 4.0) < 0.05 && mv.y < -10.0,
        "MoverJoint2d velocity unexpected: {mv:?}"
    );
    // Pogo hovers near rest_length minus static gravity sag (g / omega^2 = 9.81 / (2*pi*5)^2 ≈ 0.01 m).
    let pogo_y = w.body_transform(pogo_body).unwrap().p.y;
    assert!(
        abs_f32(pogo_y - 2.0) < 0.05,
        "PogoJoint2d failed to settle near rest_length 2.0: y = {pogo_y}"
    );
    // Unified spring targets reached on Revolute, Prismatic, and Distance.
    let rq = w_z.body_transform(rev_b).unwrap().q;
    let rev_ang = atan2(rq.sin, rq.cos);
    assert!(
        abs_f32(rev_ang - 0.6) < 0.05,
        "Revolute spring angle = {rev_ang} vs 0.6"
    );
    let pris_x = w_z.body_transform(pris_b).unwrap().p.x - 3.0;
    assert!(
        abs_f32(pris_x - 1.25) < 0.05,
        "Prismatic spring translation = {pris_x} vs 1.25"
    );
    let dist_len = (w_z.body_transform(dist_b).unwrap().p - Vec2::new(0.0, 3.0)).length();
    assert!(
        abs_f32(dist_len - 2.5) < 0.05,
        "Distance spring length = {dist_len} vs 2.5"
    );
}

#[test]
fn oracle_combine_rules_custom_combiners_and_dynamic_ccd() {
    // 1. Per-shape CoefficientCombineRule & world-level custom combiners.
    let test_bounce = |rule_a: CoefficientCombineRule,
                       rule_b: CoefficientCombineRule,
                       custom_rest: Option<MaterialCombinerFn>|
     -> f32 {
        let cfg = SolverConfig {
            enable_sleeping: false,
            restitution_threshold: 0.01,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let wall = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let mut ws = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(5.0, 0.5)).unwrap()));
        ws.restitution = 0.2;
        ws.material = 10;
        let sw = w.attach_shape(wall, ws).unwrap();
        w.set_shape_combine_rules(sw, CoefficientCombineRule::DEFAULT_FRICTION, rule_a)
            .unwrap();

        let mut bd = BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.01));
        bd.linear_velocity = Vec2::new(0.0, -4.0);
        let ball = w.create_body(bd).unwrap();
        let mut bs = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        bs.restitution = 0.8;
        bs.material = 20;
        let sb = w.attach_shape(ball, bs).unwrap();
        w.set_shape_combine_rules(sb, CoefficientCombineRule::DEFAULT_FRICTION, rule_b)
            .unwrap();
        w.set_restitution_combiner(custom_rest);

        for _ in 0..5 {
            w.step_default(DT).unwrap();
        }
        w.body_velocity(ball).unwrap().0.y / 4.0
    };

    let e_max = test_bounce(
        CoefficientCombineRule::Max,
        CoefficientCombineRule::Max,
        None,
    );
    let e_min = test_bounce(
        CoefficientCombineRule::Min,
        CoefficientCombineRule::Min,
        None,
    );
    let e_avg = test_bounce(
        CoefficientCombineRule::Average,
        CoefficientCombineRule::Average,
        None,
    );
    let e_mul = test_bounce(
        CoefficientCombineRule::Multiply,
        CoefficientCombineRule::Multiply,
        None,
    );
    assert!(abs_f32(e_max - 0.8) < 0.05, "Max e = {e_max}");
    assert!(abs_f32(e_min - 0.2) < 0.05, "Min e = {e_min}");
    assert!(abs_f32(e_avg - 0.5) < 0.05, "Average e = {e_avg}");
    assert!(abs_f32(e_mul - 0.16) < 0.05, "Multiply e = {e_mul}");

    // World-level custom combiner inspects material IDs (10, 20) and returns 0.9.
    let custom_cb: MaterialCombinerFn = Arc::new(|_ra, ma, _rb, mb| {
        if (ma == 10 && mb == 20) || (ma == 20 && mb == 10) {
            0.9
        } else {
            0.0
        }
    });
    let e_custom = test_bounce(
        CoefficientCombineRule::Min,
        CoefficientCombineRule::Min,
        Some(custom_cb),
    );
    assert!(
        abs_f32(e_custom - 0.9) < 0.05,
        "custom restitution combiner e = {e_custom}"
    );

    // 2. SolverConfig::enable_dynamic_ccd (true blocks bullet-vs-dynamic; false skips dynamic-vs-dynamic CCD).
    let run_bullet = |enable_dyn_ccd: bool| -> (f32, f32) {
        let cfg = SolverConfig {
            enable_sleeping: false,
            enable_dynamic_ccd: enable_dyn_ccd,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();

        let mut b_desc = BodyDesc2d::dynamic_at(Vec2::new(-2.0, 0.0));
        b_desc.is_bullet = true;
        b_desc.linear_velocity = Vec2::new(240.0, 0.0); // 4.0 m per 1/60s step!
        let bullet = w.create_body(b_desc).unwrap();
        w.attach_shape(
            bullet,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.1).unwrap())),
        )
        .unwrap();

        let target = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.0)))
            .unwrap();
        w.attach_shape(
            target,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.1, 1.0)).unwrap())),
        )
        .unwrap();

        // Static backstop at x = 3.0 must ALWAYS block the bullet even when enable_dynamic_ccd = false.
        let backstop = w
            .create_body(BodyDesc2d::static_at(Vec2::new(3.0, 0.0)))
            .unwrap();
        w.attach_shape(
            backstop,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.2, 2.0)).unwrap())),
        )
        .unwrap();

        for _ in 0..3 {
            w.step_default(DT).unwrap();
        }
        (
            w.body_transform(bullet).unwrap().p.x,
            w.body_velocity(target).unwrap().0.x,
        )
    };

    let (bx_on, tv_on) = run_bullet(true);
    let (bx_off, tv_off) = run_bullet(false);
    assert!(
        tv_on > 10.0,
        "enable_dynamic_ccd = true should collide bullet with dynamic target (tv = {tv_on})"
    );
    assert_eq!(
        tv_off, 0.0,
        "enable_dynamic_ccd = false should skip bullet-vs-dynamic CCD (tv = {tv_off})"
    );
    assert!(
        bx_on < 3.0 && bx_off < 3.0,
        "static backstop must block bullet in both modes (bx_on={bx_on}, bx_off={bx_off})"
    );
}

// ============================================================================
// CustomConstraint2d + CustomConstraintRegistry2d + Pull-Step + Multi-Layer Suite
// ============================================================================

#[derive(Clone)]
struct VelocityServo2d {
    bodies: [BodyId; 1],
    target_vx: f32,
    max_impulse: f32,
    last_vel: f32,
}

impl UserConstraint for VelocityServo2d {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        out.push(SolverOwner::Rigid(self.bodies[0].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = std::f32::consts::PI * 0.3 * 0.3;
        row.bias = 0.0;
        row.min_impulse = -self.max_impulse;
        row.max_impulse = self.max_impulse;
        row.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let use_bias = ctx.use_bias;
        let row = &mut ctx.rows_mut()[0];
        let _ = solve_tgs_row(row, self.last_vel - self.target_vx, use_bias);
    }
}

impl CustomConstraint2d for VelocityServo2d {
    fn block_order(&self) -> u32 {
        7
    }

    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            (Vec2::X, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn row_velocity(&mut self, _row: usize, velocity: f32) {
        self.last_vel = velocity;
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_f32(self.target_vx)?;
        h.push_f32(self.max_impulse)
    }
}

struct VelocityServoCodec2d;

impl UserConstraintCodec2d for VelocityServoCodec2d {
    fn codec_id(&self) -> u32 {
        0x5653_3244
    }

    fn schema_version(&self) -> u32 {
        1
    }

    fn validate_payload(&self, bytes: &[u8]) -> Result<(), PhysicsError> {
        if bytes.len() != 8 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let target = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let max_imp = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if !target.is_finite() || !max_imp.is_finite() || max_imp < 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }

    fn encode_payload(
        &self,
        object: &dyn std::any::Any,
        out: &mut Vec<u8>,
    ) -> Result<bool, PhysicsError> {
        let Some(servo) = object.downcast_ref::<VelocityServo2d>() else {
            return Ok(false);
        };
        out.extend_from_slice(&servo.target_vx.to_le_bytes());
        out.extend_from_slice(&servo.max_impulse.to_le_bytes());
        Ok(true)
    }

    fn decode_payload(
        &self,
        bodies: &[BodyId],
        bytes: &[u8],
    ) -> Result<DecodedConstraint2d, PhysicsError> {
        self.validate_payload(bytes)?;
        if bodies.len() != 1 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let target_vx = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let max_impulse = f32::from_le_bytes(bytes[4..8].try_into().unwrap());
        Ok(DecodedConstraint2d::new(VelocityServo2d {
            bodies: [bodies[0]],
            target_vx,
            max_impulse,
            last_vel: 0.0,
        }))
    }
}

fn build_rich_v04_world(simd_mode: SimdMode) -> (World2d, BodyId, ShapeId) {
    let cfg = SolverConfig {
        simd_mode,
        enable_sleeping: false,
        enable_restitution_propagation: true,
        restitution_iterations: 4,
        hit_event_speed_threshold: 2.0,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();

    // Chain ground.
    let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let pts: Vec<Vec2> = (0..24)
        .map(|i| Vec2::new(i as f32 * 1.0 - 8.0, 0.0))
        .collect();
    w.attach_chain(ground, &ChainDesc2d::open(pts)).unwrap();

    // Car with WheelJoint2d + combine rules.
    let chassis = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 1.2)))
        .unwrap();
    let sc = w
        .attach_shape(
            chassis,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.9, 0.25)).unwrap())),
        )
        .unwrap();
    w.set_shape_combine_rules(
        sc,
        CoefficientCombineRule::Average,
        CoefficientCombineRule::Multiply,
    )
    .unwrap();

    let wheel = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-0.6, 0.55)))
        .unwrap();
    let sw = w
        .attach_shape(
            wheel,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
        )
        .unwrap();
    let wj = w
        .create_joint(wheel_desc(
            chassis,
            wheel,
            Vec2::new(-0.6, -0.45),
            Vec2::ZERO,
            Vec2::Y,
            4.5,
            0.7,
        ))
        .unwrap();
    w.set_joint_drive(
        wj,
        Some(JointDrive2d {
            speed: -6.0,
            max_effort: 25.0,
        }),
    )
    .unwrap();
    w.set_joint_limits(wj, Some((-0.25, 0.25))).unwrap();

    // Pogo + Mover + Filter + Unified JointSpring2d + Concave decomposed body + CustomConstraint2d.
    let pogo = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(4.0, 1.5)))
        .unwrap();
    w.attach_shape(
        pogo,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d::pogo(
        ground,
        pogo,
        Vec2::new(4.0, 0.0),
        Vec2::ZERO,
        Vec2::Y,
        1.5,
        5.0,
        0.75,
    ))
    .unwrap();

    let mover = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(6.0, 2.0)))
        .unwrap();
    w.attach_shape(
        mover,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d::mover(
        ground,
        mover,
        Vec2::new(2.0, 0.0),
        Vec2::new(15.0, 0.0),
    ))
    .unwrap();
    w.create_joint(JointDesc2d::filter(chassis, pogo)).unwrap();

    let arm = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-4.0, 2.5)))
        .unwrap();
    w.attach_shape(
        arm,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.15)).unwrap())),
    )
    .unwrap();
    let rj = w
        .create_joint(JointDesc2d::revolute(
            ground,
            arm,
            Vec2::new(-4.0, 2.5),
            Vec2::ZERO,
        ))
        .unwrap();
    w.set_joint_spring(
        rj,
        Some(JointSpring2d::new(3.5, 0.7, 0.4).with_max_effort(20.0)),
    )
    .unwrap();

    let l_verts = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 0.35),
        Vec2::new(0.35, 0.35),
        Vec2::new(0.35, 1.0),
        Vec2::new(0.0, 1.0),
    ];
    let concave = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(8.0, 2.0)))
        .unwrap();
    for poly in decompose_polygon_2d(&l_verts).unwrap() {
        w.attach_shape(concave, ShapeDesc2d::new(Shape2d::Polygon(poly)))
            .unwrap();
    }

    let servo_body = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-6.0, 2.0)))
        .unwrap();
    w.attach_shape(
        servo_body,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    w.register_custom_constraint(VelocityServo2d {
        bodies: [servo_body],
        target_vx: 3.0,
        max_impulse: 5.0,
        last_vel: 0.0,
    })
    .unwrap();

    // Add a couple of elastic balls to exercise restitution propagation.
    for i in 0..3 {
        let mut bd = BodyDesc2d::dynamic_at(Vec2::new(10.0 + i as f32 * 0.62, 0.35));
        if i == 0 {
            bd.linear_velocity = Vec2::new(4.0, 0.0);
        }
        let b = w.create_body(bd).unwrap();
        let mut sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap()));
        sd.restitution = 0.95;
        w.attach_shape(b, sd).unwrap();
    }

    w.sync_queries().unwrap();
    let _ = w
        .explode(ExplosionDesc2d::new(Vec2::new(2.0, 1.0), 3.0, 4.0, 2.0))
        .unwrap();
    (w, servo_body, sw)
}

#[test]
fn layer2_pull_step_0bit_parity_and_simd_worker_invariance() {
    let (mut baseline, servo_body, wheel_shape) = build_rich_v04_world(SimdMode::Scalar4);
    let wind = WindDesc2d::new(Vec2::new(6.0, 0.0), 0.8, 0.2);

    // 1. Run baseline with Scalar4 + 1 worker via `step`.
    for _ in 0..30 {
        baseline.apply_wind(wheel_shape, wind).unwrap();
        baseline.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    let ref_digest = baseline
        .canonical_digest(DigestMode::ExactInternal)
        .unwrap();
    // Verify CustomConstraint2d actually drove servo_body velocity toward +3.0 m/s.
    let servo_vx = baseline.body_velocity(servo_body).unwrap().0.x;
    assert!(
        abs_f32(servo_vx - 3.0) < 0.25,
        "CustomConstraint2d VelocityServo2d vx = {servo_vx} vs 3.0"
    );

    // 2. Pull-model `begin_step` / `continue_step_batched` / `finish_step` matches `step` 0-bit
    // across batch sizes [1, 2, 4, 64].
    for &batch_size in &[1usize, 2, 4, 64] {
        let (mut pw, _, sw) = build_rich_v04_world(SimdMode::Auto);
        for _ in 0..30 {
            pw.apply_wind(sw, wind).unwrap();
            let mut step = pw.begin_step(DT).unwrap();
            assert_eq!(step.stage_count(), 5);
            let mut batches = 0usize;
            while step.continue_step_batched(batch_size).unwrap() {
                batches += 1;
            }
            assert!(step.is_complete());
            assert!(batches >= 5);
            step.finish_step().unwrap();
        }
        assert_eq!(
            pw.canonical_digest(DigestMode::ExactInternal).unwrap(),
            ref_digest,
            "pull-model step (batch_size={batch_size}) diverged from step()"
        );
    }

    // 3. Full SimdMode x Worker count invariance matrix (1, 2, 4, 8, 16 workers).
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        for workers in [1usize, 2, 4, 8, 16] {
            let (mut w, _, sw) = build_rich_v04_world(mode);
            let sched = ScopedThreadScheduler::new(workers);
            for _ in 0..30 {
                w.apply_wind(sw, wind).unwrap();
                w.step_with_scheduler(DT, &sched).unwrap();
            }
            assert_eq!(
                w.canonical_digest(DigestMode::ExactInternal).unwrap(),
                ref_digest,
                "divergence for {mode:?} with {workers} workers"
            );
        }
    }

    // Pull-model with multi-worker scheduler also matches 0-bit.
    let (mut mpw, _, sw) = build_rich_v04_world(SimdMode::Auto);
    let sched4 = ScopedThreadScheduler::new(4);
    for _ in 0..30 {
        mpw.apply_wind(sw, wind).unwrap();
        let mut step = mpw
            .begin_step_with_options(DT, &sched4, &AllowAllContactFilter, None)
            .unwrap();
        while step.continue_step_batched(2).unwrap() {}
        step.finish_step().unwrap();
    }
    assert_eq!(
        mpw.canonical_digest(DigestMode::ExactInternal).unwrap(),
        ref_digest,
        "multi-worker pull-step diverged"
    );
}

// ============================================================================
// Layer 3: Far-Origin World2dF64 Parity
// ============================================================================

#[test]
#[cfg(feature = "f64-world")]
fn layer3_far_origin_world2d_f64_wheel_chain_explode_wind_kinematic_and_pull_step() {
    let run_f64 = |origin: DVec2, use_pull: bool| -> (Vec2, Vec2, Vec2, f32) {
        let cfg = SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        };
        let mut w = World2dF64::try_with_origin(origin, Vec2::new(0.0, -9.81), cfg).unwrap();

        let ground = w
            .create_body_f64(origin, BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let pts: Vec<Vec2> = (0..12)
            .map(|i| Vec2::new(i as f32 * 1.5 - 4.0, 0.0))
            .collect();
        w.attach_chain(ground, &ChainDesc2d::open(pts)).unwrap();

        let chassis = w
            .create_body_f64(
                origin.offset(Vec2::new(0.0, 1.2)),
                BodyDesc2d::dynamic_at(Vec2::ZERO),
            )
            .unwrap();
        w.attach_shape(
            chassis,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.8, 0.25)).unwrap())),
        )
        .unwrap();
        let wheel = w
            .create_body_f64(
                origin.offset(Vec2::new(-0.5, 0.55)),
                BodyDesc2d::dynamic_at(Vec2::ZERO),
            )
            .unwrap();
        let ws = w
            .attach_shape(
                wheel,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
            )
            .unwrap();
        let wj = w
            .create_joint(wheel_desc(
                chassis,
                wheel,
                Vec2::new(-0.5, -0.45),
                Vec2::ZERO,
                Vec2::Y,
                5.0,
                0.7,
            ))
            .unwrap();
        w.set_joint_drive(
            wj,
            Some(JointDrive2d {
                speed: -8.0,
                max_effort: 25.0,
            }),
        )
        .unwrap();

        let elev = w
            .create_body_f64(
                origin.offset(Vec2::new(5.0, 0.5)),
                BodyDesc2d::kinematic_at(Vec2::ZERO),
            )
            .unwrap();
        w.attach_shape(
            elev,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 0.2)).unwrap())),
        )
        .unwrap();

        w.sync_queries().unwrap();
        let hit = w
            .explode(ExplosionDesc2dF64::new(
                origin.offset(Vec2::new(-2.0, 1.0)),
                3.0,
                4.0,
                3.0,
            ))
            .unwrap();
        assert!(hit >= 1);

        let wind = WindDesc2d::new(Vec2::new(4.0, 0.0), 0.6, 0.1);
        for step in 1..=45 {
            w.apply_wind(ws, wind).unwrap();
            let target = WorldTransform2F64 {
                p: origin.offset(Vec2::new(5.0, 0.5 + 0.02 * step as f32)),
                q: Rot2::IDENTITY,
            };
            w.set_body_target_transform(elev, target, DT).unwrap();
            if use_pull {
                let mut step = w.begin_step(DT).unwrap();
                while step.continue_step_batched(2).unwrap() {}
                step.finish_step().unwrap();
            } else {
                w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            }
            if step == 20 {
                w.shift_origin(DVec2::new(1000.0, -500.0)).unwrap();
            }
        }

        let rel_c = w.body_transform_f64(chassis).unwrap().p.sub_to_f32(origin);
        let rel_w = w.body_transform_f64(wheel).unwrap().p.sub_to_f32(origin);
        let rel_e = w.body_transform_f64(elev).unwrap().p.sub_to_f32(origin);
        let q_c = w.body_transform_f64(chassis).unwrap().q;
        let rot_c = atan2(q_c.sin, q_c.cos);
        (rel_c, rel_w, rel_e, rot_c)
    };

    let at_zero = run_f64(DVec2::ZERO, false);
    let at_far = run_f64(DVec2::new(50_000.0, -50_000.0), false);
    let at_far_pull = run_f64(DVec2::new(50_000.0, -50_000.0), true);

    assert!(
        (at_zero.0 - at_far.0).length() < 1.0e-4,
        "chassis far-origin drift: {:?} vs {:?}",
        at_zero.0,
        at_far.0
    );
    assert!(
        (at_zero.1 - at_far.1).length() < 1.0e-4,
        "wheel far-origin drift: {:?} vs {:?}",
        at_zero.1,
        at_far.1
    );
    assert!(
        (at_zero.2 - at_far.2).length() < 1.0e-4,
        "elevator far-origin drift: {:?} vs {:?}",
        at_zero.2,
        at_far.2
    );
    assert!(abs_f32(at_zero.3 - at_far.3) < 1.0e-4);
    assert_eq!(
        at_far, at_far_pull,
        "World2dF64 pull-step must match step 0-bit"
    );
}

// ============================================================================
// Layer 4: Rollback Snapshots & BARYXWLD Binary Codec Roundtrip
// ============================================================================

#[test]
fn layer4_rollback_and_binary_roundtrip_with_custom_registry_and_v04_state() {
    let (mut world, _, wheel_shape) = build_rich_v04_world(SimdMode::Auto);
    let wind = WindDesc2d::new(Vec2::new(5.0, 0.0), 0.7, 0.15);

    for _ in 0..15 {
        world.apply_wind(wheel_shape, wind).unwrap();
        world.step_default(DT).unwrap();
    }

    // 1. Rollback snapshot capture -> advance -> restore -> replay must be 0-bit identical.
    let mut snap = World2dSnapshot::default();
    world.capture_snapshot(&mut snap);
    for _ in 0..15 {
        world.apply_wind(wheel_shape, wind).unwrap();
        world.step_default(DT).unwrap();
    }
    let expected_after = world.canonical_digest(DigestMode::ExactInternal).unwrap();

    world.restore_snapshot(&snap).unwrap();

    // 2. BARYXWLD binary encode/decode roundtrip with CustomConstraintRegistry2d.
    let mut reg = CustomConstraintRegistry2d::new();
    reg.register(VelocityServoCodec2d).unwrap();

    // Encoding without the matching codec must fail cleanly.
    let mut tmp = Vec::new();
    assert_eq!(
        world.encode_binary_state(&mut tmp),
        Err(PhysicsError::BinaryCapabilityMissing)
    );

    let mut bytes = Vec::new();
    world
        .encode_binary_state_with_registry(&mut bytes, &reg)
        .unwrap();

    // Decoding without the matching codec must fail cleanly.
    let mut missing = World2d::new();
    assert_eq!(
        missing.decode_binary_state(&bytes),
        Err(PhysicsError::BinaryCapabilityMissing)
    );

    let mut decoded = World2d::new();
    decoded
        .decode_binary_state_with_registry(&bytes, &reg)
        .unwrap();
    assert_eq!(diff_world_state_2d(&world, &decoded), None);
    assert_eq!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        decoded.canonical_digest(DigestMode::ExactInternal).unwrap()
    );

    // Advance both restored and binary-decoded worlds 15 more ticks -> 0-bit match!
    for _ in 0..15 {
        world.apply_wind(wheel_shape, wind).unwrap();
        world.step_default(DT).unwrap();
        decoded.apply_wind(wheel_shape, wind).unwrap();
        decoded.step_default(DT).unwrap();
    }
    assert_eq!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        expected_after,
        "rollback replay diverged"
    );
    assert_eq!(
        decoded.canonical_digest(DigestMode::ExactInternal).unwrap(),
        expected_after,
        "BARYXWLD decoded world diverged on subsequent steps"
    );
}

#[test]
#[cfg(feature = "f64-world")]
fn layer4_world2d_f64_binary_roundtrip_with_v04_features() {
    let cfg = SolverConfig {
        enable_sleeping: false,
        enable_restitution_propagation: true,
        restitution_iterations: 6,
        hit_event_speed_threshold: 1.5,
        enable_dynamic_ccd: false,
        ..Default::default()
    };
    let origin = DVec2::new(25_000.0, -12_000.0);
    let mut w = World2dF64::try_with_origin(origin, Vec2::new(0.0, -9.81), cfg).unwrap();

    let anchor = w
        .create_body_f64(origin, BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let dyn_b = w
        .create_body_f64(
            origin.offset(Vec2::new(0.0, 2.0)),
            BodyDesc2d::dynamic_at(Vec2::ZERO),
        )
        .unwrap();
    let sh = w
        .attach_shape(
            dyn_b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
        )
        .unwrap();
    w.set_shape_combine_rules(
        sh,
        CoefficientCombineRule::Min,
        CoefficientCombineRule::Average,
    )
    .unwrap();
    let wj = w
        .create_joint(wheel_desc(
            anchor,
            dyn_b,
            Vec2::ZERO,
            Vec2::ZERO,
            Vec2::Y,
            3.0,
            0.6,
        ))
        .unwrap();
    w.set_joint_limits(wj, Some((-1.0, 1.0))).unwrap();
    let rev = w
        .create_joint(JointDesc2d::revolute(anchor, dyn_b, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    w.set_joint_spring(
        rev,
        Some(JointSpring2d::new(2.0, 0.5, 0.3).with_max_effort(10.0)),
    )
    .unwrap();
    w.register_custom_constraint(VelocityServo2d {
        bodies: [dyn_b],
        target_vx: 1.5,
        max_impulse: 4.0,
        last_vel: 0.0,
    })
    .unwrap();

    for _ in 0..10 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }

    let mut reg = CustomConstraintRegistry2d::new();
    reg.register(VelocityServoCodec2d).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state_with_registry(&mut bytes, &reg)
        .unwrap();

    let mut restored = World2dF64::new();
    restored
        .decode_binary_state_with_registry(&bytes, &reg)
        .unwrap();
    assert_eq!(diff_world_state_2d_f64(&w, &restored), None);
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        restored
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
    );
    assert!(restored.config().enable_restitution_propagation);
    assert_eq!(restored.config().restitution_iterations, 6);
    assert_eq!(restored.config().hit_event_speed_threshold, 1.5);
    assert!(!restored.config().enable_dynamic_ccd);

    for _ in 0..10 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        restored.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    assert_eq!(
        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
        restored
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
    );
}
