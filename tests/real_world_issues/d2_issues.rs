//! Landed 2D real-world production regressions (Box2D v3, Rapier 2D, and Baryx R1/R1.5 audits).

use std::collections::BTreeSet;
use std::f32::consts::{FRAC_PI_4, PI};

use baryx::character::{CharacterSettings2d, CharacterVirtual2d, GroundState2d, UpdateSettings};
use baryx::core::events::ContactEventKind;
use baryx::core::solver_sets::BodyType;
use baryx::d2::{
    BodyDesc2d, BodyId, Box2d, Capsule2d, ChainSegment2d, Circle2d, CollisionFilter,
    ConvexPolygon2d, InlineScheduler, JointDesc2d, JointKind2d, PhysicsError, QueryFilter2d, Rot2,
    Shape2d, ShapeDesc2d, ShapeId, SolverConfig, Transform2, Vec2, World2d,
};
use baryx::foundation::simd::SimdMode;
use baryx::geom2d::{cast_shape_2d, collide_shape_2d};
use baryx::math::{abs_f32, max_f32, min_f32, sin_cos, sqrt_f32};

use crate::{DT, GRAVITY_2D};

fn rect(hx: f32, hy: f32) -> Shape2d {
    Shape2d::Box(Box2d::try_new(Vec2::new(hx, hy)).unwrap())
}

fn static_floor_2d(world: &mut World2d, half_w: f32, y_top: f32, friction: f32) -> BodyId {
    let id = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, y_top - 0.5)))
        .unwrap();
    let mut sd = ShapeDesc2d::new(rect(half_w, 0.5));
    sd.friction = friction;
    world.attach_shape(id, sd).unwrap();
    id
}

// 1. Upstream: Rapier #1070 (SL-01)
#[test]
fn rapier_1070_rolling_circle_and_capsule_zero_sink_2d() {
    let mut world = World2d::try_with_config(
        GRAVITY_2D,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            ..Default::default()
        },
    )
    .unwrap();
    static_floor_2d(&mut world, 200.0, 0.0, 0.8);

    // Pure-rolling circle: v = -omega * R (15.0 m/s, -30.0 rad/s, R = 0.5).
    let mut c_desc = BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5));
    c_desc.linear_velocity = Vec2::new(15.0, 0.0);
    c_desc.angular_velocity = -30.0;
    let circle_body = world.create_body(c_desc).unwrap();
    let mut c_shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    c_shape.friction = 0.8;
    c_shape.rolling_resistance = 0.0;
    world.attach_shape(circle_body, c_shape).unwrap();

    // Rolling zero-length / horizontal-equivalent capsule wheel at z-offset (spaced in X).
    let mut cap_desc = BodyDesc2d::dynamic_at(Vec2::new(-10.0, 0.4));
    cap_desc.linear_velocity = Vec2::new(12.0, 0.0);
    cap_desc.angular_velocity = -30.0;
    let cap_body = world.create_body(cap_desc).unwrap();
    let mut cap_shape =
        ShapeDesc2d::new(Shape2d::Capsule(Capsule2d::try_vertical(0.0, 0.4).unwrap()));
    cap_shape.friction = 0.8;
    cap_shape.rolling_resistance = 0.0;
    world.attach_shape(cap_body, cap_shape).unwrap();

    let mut min_circle_y = f32::MAX;
    let mut min_cap_y = f32::MAX;
    for _ in 0..120 {
        world.step_default(DT).unwrap();
        min_circle_y = min_f32(min_circle_y, world.body_transform(circle_body).unwrap().p.y);
        min_cap_y = min_f32(min_cap_y, world.body_transform(cap_body).unwrap().p.y);
    }

    let vx_circle = world.body_velocity(circle_body).unwrap().0.x;
    assert!(
        min_circle_y >= 0.5 - 0.005,
        "Rapier #1070: rolling 2D circle sank below 5 mm budget: min_y={min_circle_y}"
    );
    assert!(
        min_cap_y >= 0.4 - 0.005,
        "Rapier #1070: rolling 2D capsule sank below 5 mm budget: min_y={min_cap_y}"
    );
    assert!(
        vx_circle >= 14.5,
        "Rapier #1070: phantom sink drag slowed pure-rolling circle: vx={vx_circle}"
    );
}

// 2. Upstream: Rapier joint_contact_solve_order (SL-02)
#[test]
fn rapier_joint_contact_solve_order_heavy_on_light_spring_2d() {
    let mut world = World2d::try_with_config(
        GRAVITY_2D,
        SolverConfig {
            enable_sleeping: false,
            substeps: 4,
            extra_solver_iterations: 0,
            ..Default::default()
        },
    )
    .unwrap();

    let mut pairs = Vec::with_capacity(16);
    for i in 0..16 {
        let x = (i as f32) * 3.0;
        let ceiling = world
            .create_body(BodyDesc2d::static_at(Vec2::new(x, 4.0)))
            .unwrap();
        let ball = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, 2.0)))
            .unwrap();
        let mut ball_sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap()));
        ball_sd.density = 1.0;
        world.attach_shape(ball, ball_sd).unwrap();

        let mut jd = JointDesc2d::distance(ceiling, ball, Vec2::ZERO, Vec2::ZERO, 2.0);
        jd.hertz = 4.0;
        jd.damping_ratio = 0.5;
        world.create_joint(jd).unwrap();

        let mut heavy_desc = BodyDesc2d::dynamic_at(Vec2::new(x, 3.2));
        heavy_desc.fixed_rotation = true;
        let heavy = world.create_body(heavy_desc).unwrap();
        let mut heavy_sd = ShapeDesc2d::new(rect(0.5, 0.5));
        heavy_sd.density = 56.0; // ~200x heavier than the light circle (~0.28 kg vs 56 kg)
        world.attach_shape(heavy, heavy_sd).unwrap();
        pairs.push((ball, heavy));
    }

    for step in 0..180 {
        world.step_default(DT).unwrap();
        for (idx, &(ball, heavy)) in pairs.iter().enumerate() {
            let by = world.body_transform(ball).unwrap().p.y;
            let hy = world.body_transform(heavy).unwrap().p.y;
            assert!(
                hy > by + 0.3,
                "Rapier joint_contact_solve_order: pair {idx} heavy box tunneled at step {step}: heavy_y={hy}, ball_y={by}"
            );
        }
    }
}

// 3. Upstream: Box2D #1009, Rapier #967 (LC-02)
#[test]
fn box2d_1009_rapier_967_empty_and_sensor_only_dynamic_gravity_2d() {
    let mut world = World2d::try_with_config(GRAVITY_2D, SolverConfig::default()).unwrap();

    // Dynamic body whose sole solid shape is detached leaving only a sensor -> inv_mass == 0.
    let body = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 5.0)))
        .unwrap();
    let solid = world
        .attach_shape(body, ShapeDesc2d::new(rect(0.5, 0.5)))
        .unwrap();
    let mut sensor_sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.0).unwrap()));
    sensor_sd.is_sensor = true;
    sensor_sd.density = 0.0;
    world.attach_shape(body, sensor_sd).unwrap();
    world.detach_shape(solid).unwrap();

    // Attach a 1 kg dynamic companion on a static shelf via a Distance joint:
    // the zero-mass sensor body must NEVER accelerate under gravity and drag it through the shelf.
    static_floor_2d(&mut world, 10.0, 4.0, 0.5);
    let crate_b = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 4.5)))
        .unwrap();
    world
        .attach_shape(crate_b, ShapeDesc2d::new(rect(0.5, 0.5)))
        .unwrap();
    world
        .create_joint(JointDesc2d::distance(
            body,
            crate_b,
            Vec2::ZERO,
            Vec2::ZERO,
            2.0,
        ))
        .unwrap();

    for _ in 0..90 {
        world.step_default(DT).unwrap();
    }

    let pos_a = world.body_transform(body).unwrap().p;
    let (vel_a, _) = world.body_velocity(body).unwrap();
    let pos_b = world.body_transform(crate_b).unwrap().p;
    assert!(
        abs_f32(pos_a.y - 5.0) < 1e-4 && vel_a.length() < 1e-4,
        "Box2D #1009 / Rapier #967: zero-mass sensor-only dynamic body accelerated under gravity: pos={pos_a:?} vel={vel_a:?}"
    );
    assert!(
        pos_b.y >= 4.45,
        "Box2D #1009 / Rapier #967: companion dragged through shelf: y={}",
        pos_b.y
    );
    assert_eq!(
        world.is_body_awake(body),
        Some(false),
        "zero-mass dynamic body must be able to sleep cleanly"
    );
}

// 4. Upstream: Rapier #813, Rapier #545 (LC-03)
#[test]
fn rapier_813_sensor_detach_and_replace_preserves_custom_mass_2d() {
    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();

    let make_body = |w: &mut World2d, x: f32| {
        let id = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(x, 0.0)))
            .unwrap();
        w.attach_shape(id, ShapeDesc2d::new(rect(0.5, 0.5)))
            .unwrap();
        w.set_body_mass_properties(id, 10.0, Vec2::new(0.0, -0.3), 5.0)
            .unwrap();
        id
    };

    let control = make_body(&mut world, -5.0);
    let subject = make_body(&mut world, 5.0);

    // Attach, replace, and detach a pure sensor on `subject` — must NEVER wipe custom mass/CoM/I!
    let mut sensor_sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.0).unwrap()));
    sensor_sd.is_sensor = true;
    sensor_sd.density = 0.0;
    let sid = world.attach_shape(subject, sensor_sd.clone()).unwrap();
    world.step_default(DT).unwrap();

    let mut sensor_sd2 = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.5).unwrap()));
    sensor_sd2.is_sensor = true;
    sensor_sd2.density = 0.0;
    world.replace_shape(sid, sensor_sd2).unwrap();
    world.step_default(DT).unwrap();

    world.detach_shape(sid).unwrap();
    world.step_default(DT).unwrap();

    // Apply identical off-center impulse at body origin (moment arm = (0, +0.3) from custom CoM).
    world
        .apply_impulse_at_point(control, Vec2::new(20.0, 0.0), Vec2::new(-5.0, 0.0))
        .unwrap();
    world
        .apply_impulse_at_point(subject, Vec2::new(20.0, 0.0), Vec2::new(5.0, 0.0))
        .unwrap();
    for _ in 0..10 {
        world.step_default(DT).unwrap();
    }

    let (vc, wc) = world.body_velocity(control).unwrap();
    let (vs, ws) = world.body_velocity(subject).unwrap();
    assert!(
        (vs - vc).length() < 1e-6 && abs_f32(ws - wc) < 1e-6,
        "Rapier #813: sensor detach/replace wiped custom mass override! control=({vc:?},{wc}) subject=({vs:?},{ws})"
    );
    // Analytic check: v_x = 20 / 10 = 2.0, omega = ((0, 0.3) x (20, 0)) / 5.0 = -6.0 / 5.0 = -1.2.
    assert!(abs_f32(vs.x - 2.0) < 1e-5 && abs_f32(ws - (-1.2)) < 1e-5);
}

// 5. Upstream: Rapier #448, Box2D #828 (LC-09)
#[test]
fn rapier_448_box2d_828_teleport_and_immediate_sleep_retires_contacts_2d() {
    let mut world = World2d::try_with_config(GRAVITY_2D, SolverConfig::default()).unwrap();
    static_floor_2d(&mut world, 10.0, 0.0, 0.5);

    let zone = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 0.5)))
        .unwrap();
    let mut zsd = ShapeDesc2d::new(rect(1.0, 1.0));
    zsd.is_sensor = true;
    world.attach_shape(zone, zsd).unwrap();

    let box_id = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.52)))
        .unwrap();
    world
        .attach_shape(box_id, ShapeDesc2d::new(rect(0.5, 0.5)))
        .unwrap();

    let mut active_contacts = BTreeSet::new();
    let mut active_sensors = BTreeSet::new();
    for _ in 0..5 {
        world.step_default(DT).unwrap();
        for e in &world.events().contacts {
            match e.kind {
                ContactEventKind::Begin => {
                    assert!(active_contacts.insert((e.shape_a, e.shape_b)));
                }
                ContactEventKind::End => {
                    assert!(active_contacts.remove(&(e.shape_a, e.shape_b)));
                }
                ContactEventKind::Hit { .. } => {}
            }
        }
        for e in &world.events().sensors {
            if e.entered {
                assert!(active_sensors.insert((e.sensor_shape, e.visitor_shape)));
            } else {
                assert!(active_sensors.remove(&(e.sensor_shape, e.visitor_shape)));
            }
        }
    }
    assert!(!active_contacts.is_empty(), "box should touch floor first");
    assert!(
        !active_sensors.is_empty(),
        "box should overlap sensor first"
    );

    // Exact Rapier #448 object-pooling sequence: teleport + zero velocity + immediate manual sleep.
    world
        .set_body_transform(
            box_id,
            Transform2 {
                p: Vec2::new(0.0, 20.0),
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
    world.set_body_velocity(box_id, Vec2::ZERO, 0.0).unwrap();
    world.set_body_sleeping(box_id, true).unwrap();

    for _ in 0..10 {
        world.step_default(DT).unwrap();
        for e in &world.events().contacts {
            match e.kind {
                ContactEventKind::Begin => {
                    assert!(active_contacts.insert((e.shape_a, e.shape_b)));
                }
                ContactEventKind::End => {
                    assert!(active_contacts.remove(&(e.shape_a, e.shape_b)));
                }
                ContactEventKind::Hit { .. } => {}
            }
        }
        for e in &world.events().sensors {
            if e.entered {
                assert!(active_sensors.insert((e.sensor_shape, e.visitor_shape)));
            } else {
                assert!(active_sensors.remove(&(e.sensor_shape, e.visitor_shape)));
            }
        }
    }

    assert_eq!(
        world.is_body_awake(box_id),
        Some(false),
        "Rapier #448: manually slept pooled body must stay asleep"
    );
    assert!(
        (world.body_transform(box_id).unwrap().p - Vec2::new(0.0, 20.0)).length() < 1e-5,
        "pooled sleeping body drifted from parking transform"
    );
    assert!(
        active_contacts.is_empty() && active_sensors.is_empty(),
        "Box2D #828 / Rapier #448: stale contacts/sensors leaked into sleeping set! contacts={active_contacts:?} sensors={active_sensors:?}"
    );
}

// 6. Upstream: Box2D #1016, Box2D #1058, DegenerateGhostTest (NP-02)
#[test]
fn box2d_1016_1058_degenerate_chain_ghost_caps_2d() {
    let chain = Shape2d::ChainSegment(
        ChainSegment2d::try_new(
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 0.0),
            Vec2::new(4.0, 0.0),
            Vec2::new(4.0, 0.0),
        )
        .unwrap(),
    );
    let circle = Shape2d::Circle(Circle2d::try_new(0.5).unwrap());
    let box_s = rect(0.25, 0.25);

    // Circle grazing left & right degenerate-ghost ends.
    for (pos, sign_x) in [(Vec2::new(-0.3, 0.2), -1.0_f32), (Vec2::new(4.3, 0.2), 1.0)] {
        let m = collide_shape_2d(
            &chain,
            Transform2::IDENTITY,
            &circle,
            Transform2 {
                p: pos,
                q: Rot2::IDENTITY,
            },
            0.02,
            SimdMode::Scalar4,
        );
        assert_eq!(
            m.point_count, 1,
            "Box2D #1016: circle at {pos:?} missed degenerate-ghost cap"
        );
        assert!(
            m.normal.x * sign_x > 0.5,
            "Box2D #1016: expected outward diagonal normal at {pos:?}, got {:?}",
            m.normal
        );
    }

    // Box corners grazing left & right degenerate-ghost ends (outside endpoints in 2 cm spec band).
    for (pos, sign_x) in [
        (Vec2::new(-0.26, 0.26), -1.0_f32),
        (Vec2::new(4.26, 0.26), 1.0),
    ] {
        let m = collide_shape_2d(
            &chain,
            Transform2::IDENTITY,
            &box_s,
            Transform2 {
                p: pos,
                q: Rot2::IDENTITY,
            },
            0.02,
            SimdMode::Scalar4,
        );
        assert!(
            m.point_count >= 1,
            "Box2D #1058: box corner at {pos:?} dropped on degenerate-ghost end cap"
        );
        assert!(
            m.normal.x * sign_x > 0.3,
            "Box2D #1058: box corner normal snapped flat at {pos:?}: {:?}",
            m.normal
        );
    }
}

// 7. Upstream: Box2D #868 (NP-04)
#[test]
fn box2d_868_aligned_box_two_point_landing_stability_2d() {
    let unit = rect(0.5, 0.5);
    for dx in [0.0_f32, 1e-7, -1e-7, 1e-5, -1e-5] {
        // Direct narrowphase check in speculative band: must emit 2 balanced points.
        let m = collide_shape_2d(
            &unit,
            Transform2::IDENTITY,
            &unit,
            Transform2 {
                p: Vec2::new(dx, 1.015),
                q: Rot2::IDENTITY,
            },
            0.02,
            SimdMode::Scalar4,
        );
        assert_eq!(
            m.point_count, 2,
            "Box2D #868: aligned box at dx={dx} dropped to {} points",
            m.point_count
        );

        // Full dynamic landing stability.
        let mut world = World2d::try_with_config(GRAVITY_2D, SolverConfig::default()).unwrap();
        let base = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        world
            .attach_shape(base, ShapeDesc2d::new(unit.clone()))
            .unwrap();

        let mut ddesc = BodyDesc2d::dynamic_at(Vec2::new(dx, 1.015));
        ddesc.linear_velocity = Vec2::new(0.0, -5.0);
        let dyn_b = world.create_body(ddesc).unwrap();
        let mut sd = ShapeDesc2d::new(unit.clone());
        sd.friction = 0.3;
        sd.restitution = 0.0;
        world.attach_shape(dyn_b, sd).unwrap();

        for _ in 0..60 {
            world.step_default(DT).unwrap();
        }
        let tf = world.body_transform(dyn_b).unwrap();
        let (_, ang_vel) = world.body_velocity(dyn_b).unwrap();
        let angle = baryx::math::atan2(tf.q.sin, tf.q.cos);
        assert!(
            abs_f32(angle) < 1e-4 && abs_f32(ang_vel) < 1e-3,
            "Box2D #868: aligned box tipped at dx={dx}: angle={angle}, ang_vel={ang_vel}"
        );
    }
}

// 8. Upstream: Box2D #756, Box2D #1006 (NP-06)
#[test]
fn box2d_756_1006_slender_and_offset_polygon_f64_inertia_2d() {
    // Analytic f64 central second moment of area for a CCW convex polygon.
    let f64_ref_inertia = |verts: &[Vec2], density: f64| -> (f64, f64) {
        let n = verts.len();
        let mut area2 = 0.0_f64;
        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        let r0 = [verts[0].x as f64, verts[0].y as f64];
        for i in 1..(n - 1) {
            let e1 = [verts[i].x as f64 - r0[0], verts[i].y as f64 - r0[1]];
            let e2 = [verts[i + 1].x as f64 - r0[0], verts[i + 1].y as f64 - r0[1]];
            let cross = e1[0] * e2[1] - e1[1] * e2[0];
            area2 += cross;
            cx += cross * (e1[0] + e2[0]) / 3.0;
            cy += cross * (e1[1] + e2[1]) / 3.0;
        }
        let area = 0.5 * area2;
        let c = [r0[0] + cx / area2, r0[1] + cy / area2];
        let mut i_cent = 0.0_f64;
        for i in 0..n {
            let p1 = [verts[i].x as f64 - c[0], verts[i].y as f64 - c[1]];
            let p2 = [
                verts[(i + 1) % n].x as f64 - c[0],
                verts[(i + 1) % n].y as f64 - c[1],
            ];
            let cross = p1[0] * p2[1] - p1[1] * p2[0];
            let ix = p1[0] * p1[0] + p1[0] * p2[0] + p2[0] * p2[0];
            let iy = p1[1] * p1[1] + p1[1] * p2[1] + p2[1] * p2[1];
            i_cent += cross * (ix + iy) / 12.0;
        }
        (density * area, density * i_cent)
    };

    // Case A (Box2D #756): slender offset triangle (50 m x 0.008 m at (-71.27, 36.0)).
    let tri_verts = [
        Vec2::new(-71.27, 36.0),
        Vec2::new(-71.27 + 50.0, 36.0),
        Vec2::new(-71.27 + 25.0, 36.008),
    ];
    let tri = Shape2d::Polygon(ConvexPolygon2d::try_from_points(&tri_verts, 0.0).unwrap());
    let mp_tri = tri.compute_mass_properties(1.0);
    let (m_ref, i_ref) = f64_ref_inertia(&tri_verts, 1.0);
    let rel_i_tri = ((mp_tri.inertia as f64) - i_ref).abs() / i_ref;
    assert!(
        mp_tri.inertia.is_finite() && rel_i_tri < 1e-3,
        "Box2D #756: slender triangle inertia cancellation! got={} ref={i_ref} rel_err={rel_i_tri} mass={} ref_m={m_ref}",
        mp_tri.inertia,
        mp_tri.mass
    );

    // Case B (Box2D #1006): unit square offset to (1000, 1000).
    let sq_verts = [
        Vec2::new(999.5, 999.5),
        Vec2::new(1000.5, 999.5),
        Vec2::new(1000.5, 1000.5),
        Vec2::new(999.5, 1000.5),
    ];
    let sq = Shape2d::Polygon(ConvexPolygon2d::try_from_points(&sq_verts, 0.0).unwrap());
    let mp_sq = sq.compute_mass_properties(1.0);
    let expected_sq_i = 1.0_f64 / 6.0;
    let rel_i_sq = ((mp_sq.inertia as f64) - expected_sq_i).abs() / expected_sq_i;
    assert!(
        rel_i_sq < 1e-3,
        "Box2D #1006: offset unit square inertia cancellation! got={} expected={expected_sq_i}",
        mp_sq.inertia
    );
}

// 9. Upstream: Box2D #935, Box2D #917 (CQ-07)
#[test]
fn box2d_935_917_flat_and_grazing_box_shape_cast_normals_2d() {
    let target = rect(1.0, 0.5);
    let mover = rect(0.5, 0.5);

    // Suite 1: straight-down face-on sweep across 25 horizontal offsets.
    for i in 0..25 {
        let x = -1.44 + (i as f32) * (2.88 / 24.0);
        let hit = cast_shape_2d(
            &mover,
            Transform2 {
                p: Vec2::new(x, 1.5),
                q: Rot2::IDENTITY,
            },
            Vec2::new(0.0, -2.0),
            &target,
            Transform2::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        )
        .unwrap_or_else(|| panic!("Box2D #935: expected face-on hit at x={x}"));
        assert!(
            abs_f32(hit.contact_normal.x) < 1e-4 && hit.contact_normal.y > 0.9999,
            "Box2D #935: tilted normal at x={x}: {:?}",
            hit.contact_normal
        );
        assert!(
            abs_f32(hit.fraction - 0.25) < 1e-4,
            "unexpected hit.fraction={}",
            hit.fraction
        );
    }

    // Suite 2 (Box2D #917): parallel grazing sweeps with tiny vertical clearances.
    for eps in [0.0_f32, 1e-6, 1e-5, 1e-4] {
        let res = cast_shape_2d(
            &mover,
            Transform2 {
                p: Vec2::new(-2.0, 1.0 + eps),
                q: Rot2::IDENTITY,
            },
            Vec2::new(2.0, 0.0),
            &target,
            Transform2::IDENTITY,
            1.0,
            SimdMode::Scalar4,
        );
        if let Some(hit) = res {
            assert!(
                hit.contact_normal.is_finite() && abs_f32(hit.contact_normal.length() - 1.0) < 1e-3,
                "Box2D #917: non-unit grazing normal at eps={eps}: {hit:?}"
            );
        }
    }
}

// 10. Upstream: Baryx CPR-P1-3
#[test]
fn cpr_p1_3_shallow_angle_crossing_capsules_2d() {
    // Exact CPR-P1-3 repro: 16 km capsules crossing at sin(angle) ~= 9.54e-7 where endpoints
    // are 7.8125 mm apart (> sum of radii 6 mm), so endpoint fallback alone misses completely.
    let long_a = Shape2d::Capsule(
        Capsule2d::try_from_segment(Vec2::new(-8192.0, 0.0), Vec2::new(8192.0, 0.0), 0.003)
            .unwrap(),
    );
    let long_b = Shape2d::Capsule(
        Capsule2d::try_from_segment(
            Vec2::new(-8192.0, -0.007_812_5),
            Vec2::new(8192.0, 0.007_812_5),
            0.003,
        )
        .unwrap(),
    );
    let m_long = collide_shape_2d(
        &long_a,
        Transform2::IDENTITY,
        &long_b,
        Transform2::IDENTITY,
        0.0,
        SimdMode::Scalar4,
    );
    assert!(
        m_long.point_count >= 1 && m_long.points[0].separation < 0.0,
        "CPR-P1-3: 16 km shallow crossing capsules missed: {m_long:?}"
    );
    assert!(
        m_long.normal.is_finite() && abs_f32(m_long.normal.length() - 1.0) < 1e-4,
        "CPR-P1-3: non-unit normal: {:?}",
        m_long.normal
    );

    // Moderate 10 m capsules crossing at shallow angles: deepest endpoint projection is
    // exactly -(2*r + half_len * sin(angle)) along the segment normal.
    let cap_a = Shape2d::Capsule(
        Capsule2d::try_from_segment(Vec2::new(-5.0, 0.0), Vec2::new(5.0, 0.0), 0.1).unwrap(),
    );
    for angle in [1e-1_f32.to_radians(), 1e-2_f32.to_radians(), 1e-4_f32] {
        let (s, c) = sin_cos(angle);
        let cap_b = Shape2d::Capsule(
            Capsule2d::try_from_segment(
                Vec2::new(-5.0 * c, -5.0 * s),
                Vec2::new(5.0 * c, 5.0 * s),
                0.1,
            )
            .unwrap(),
        );
        let m = collide_shape_2d(
            &cap_a,
            Transform2::IDENTITY,
            &cap_b,
            Transform2::IDENTITY,
            0.0,
            SimdMode::Scalar4,
        );
        assert!(
            m.point_count >= 1,
            "CPR-P1-3: crossing capsules missed at angle={angle}"
        );
        let expected_sep = -(0.2 + 5.0 * s);
        assert!(
            abs_f32(m.points[0].separation - expected_sep) < 2e-3,
            "CPR-P1-3: shallow crossing capsule separation error at angle={angle}: sep={} expected={expected_sep}",
            m.points[0].separation
        );
    }
}

// 11. Upstream: Baryx CPR-P1-4
#[test]
fn cpr_p1_4_zero_length_slack_distance_joint_symmetry_2d() {
    let speed = 6.0_f32;
    let mut final_speeds = Vec::with_capacity(8);
    for dir_idx in 0..8 {
        let theta = (dir_idx as f32) * FRAC_PI_4;
        let (s, c) = sin_cos(theta);
        let dir = Vec2::new(c, s);

        let mut world = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let anchor = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let mut bd = BodyDesc2d::dynamic_at(Vec2::ZERO);
        bd.linear_velocity = dir * speed;
        let mover = world.create_body(bd).unwrap();
        world
            .attach_shape(
                mover,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap())),
            )
            .unwrap();

        let mut jd = JointDesc2d::distance(anchor, mover, Vec2::ZERO, Vec2::ZERO, 0.0);
        jd.kind = JointKind2d::Distance {
            local_anchor_a: Vec2::ZERO,
            local_anchor_b: Vec2::ZERO,
            length: 0.0,
            min_length: 0.0,
            max_length: 2.0,
        };
        world.create_joint(jd).unwrap();

        // Step while strictly inside the [0, 2.0] slack interior (distance = 6 * 0.1 = 0.6 m).
        for _ in 0..6 {
            world.step_default(DT).unwrap();
        }
        let (v, _) = world.body_velocity(mover).unwrap();
        let along = v.dot(dir);
        let perp = abs_f32(v.x * (-dir.y) + v.y * dir.x);
        assert!(
            abs_f32(along - speed) < 1e-4 && perp < 1e-4,
            "CPR-P1-4: slack zero-lower-bound Distance joint braked/deflected at dir {dir_idx}: v={v:?}"
        );
        final_speeds.push(v.length());
    }
    let spread = final_speeds.iter().copied().fold(0.0_f32, max_f32)
        - final_speeds.iter().copied().fold(f32::MAX, min_f32);
    assert!(
        spread < 1e-4,
        "CPR-P1-4: directional asymmetry detected across 8 compass angles: spread={spread}"
    );
}

// 12. Upstream: Rapier #669, Rapier #643, Box2D PolygonChains (NP-01, NP-03)
#[test]
fn box2d_rapier_669_643_ghost_free_chain_floor_and_corner_2d() {
    // Part A: Flat chain floors with micro (0.02 m) and macro (100 m) segments — zero ghost snag.
    for seg_len in [0.02_f32, 100.0_f32] {
        let mut world = World2d::try_with_config(
            GRAVITY_2D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        for i in 0..10 {
            let x0 = (i as f32) * seg_len;
            let x1 = ((i + 1) as f32) * seg_len;
            let g1 = Vec2::new(x0 - seg_len, 0.0);
            let g2 = Vec2::new(x1 + seg_len, 0.0);
            let mut sd = ShapeDesc2d::new(Shape2d::ChainSegment(
                ChainSegment2d::try_new(g1, Vec2::new(x0, 0.0), Vec2::new(x1, 0.0), g2).unwrap(),
            ));
            sd.friction = 0.0;
            world.attach_shape(floor, sd).unwrap();
        }
        let start_x = if seg_len < 1.0 { 0.01 } else { 98.0 };
        let mut bd = BodyDesc2d::dynamic_at(Vec2::new(start_x, 0.246));
        bd.linear_velocity = Vec2::new(5.0, 0.0);
        bd.fixed_rotation = true;
        let box_id = world.create_body(bd).unwrap();
        let mut bsd = ShapeDesc2d::new(rect(0.25, 0.25));
        bsd.friction = 0.0;
        world.attach_shape(box_id, bsd).unwrap();

        let ticks = if seg_len < 1.0 { 2 } else { 60 };
        for _ in 0..ticks {
            world.step_default(DT).unwrap();
            let p = world.body_transform(box_id).unwrap().p;
            let (v, _) = world.body_velocity(box_id).unwrap();
            assert!(
                v.x >= 4.95,
                "Rapier #669: ghost snag lost speed on seg_len={seg_len}: vx={}",
                v.x
            );
            assert!(
                p.y >= 0.23 && p.y <= 0.26,
                "Rapier #669: ghost hop/sink on seg_len={seg_len}: y={}",
                p.y
            );
        }
    }

    // Part B (Rapier #643): Box walking off a closed 90-degree CCW ChainSegment square ledge.
    let mut world = World2d::try_with_config(
        GRAVITY_2D,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let plat = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    // Outward normals point LEFT of (b - a), so CW square perimeter has outward normals (+Y top, +X right).
    let pts = [
        Vec2::new(-2.0, 0.0),
        Vec2::new(2.0, 0.0),
        Vec2::new(2.0, -2.0),
        Vec2::new(-2.0, -2.0),
    ];
    for i in 0..4 {
        let g1 = pts[(i + 3) % 4];
        let a = pts[i];
        let b = pts[(i + 1) % 4];
        let g2 = pts[(i + 2) % 4];
        let mut sd = ShapeDesc2d::new(Shape2d::ChainSegment(
            ChainSegment2d::try_new(g1, a, b, g2).unwrap(),
        ));
        sd.friction = 0.0;
        world.attach_shape(plat, sd).unwrap();
    }
    let mut bd = BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.4));
    bd.fixed_rotation = true;
    let walker = world.create_body(bd).unwrap();
    let mut wsd = ShapeDesc2d::new(rect(0.4, 0.4));
    wsd.friction = 0.0;
    world.attach_shape(walker, wsd).unwrap();

    for _ in 0..150 {
        world.apply_force(walker, Vec2::new(10.0, 0.0)).unwrap();
        world.step_default(DT).unwrap();
        let (v, _) = world.body_velocity(walker).unwrap();
        assert!(
            v.x >= -1e-3,
            "Rapier #643: box kicked backward at 90 deg convex chain corner: vx={}",
            v.x
        );
    }
    let final_p = world.body_transform(walker).unwrap().p;
    assert!(
        final_p.x > 2.4 && final_p.y < -0.5,
        "Rapier #643: box snagged on 90 deg ledge corner: final_p={final_p:?}"
    );
}

// 13. Upstream: Box2D #828, Box2D SensorBookend (LC-01)
#[test]
fn box2d_828_sensor_begin_end_lifecycle_teardown_2d() {
    for mode in 0..6u8 {
        let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let floor = world
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        world
            .attach_shape(floor, ShapeDesc2d::new(rect(5.0, 0.5)))
            .unwrap();

        let zone = world
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 0.5)))
            .unwrap();
        let mut zsd = ShapeDesc2d::new(rect(1.5, 1.5));
        zsd.is_sensor = true;
        world.attach_shape(zone, zsd).unwrap();

        let visitor = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.48)))
            .unwrap();
        let vshape = world
            .attach_shape(visitor, ShapeDesc2d::new(rect(0.5, 0.5)))
            .unwrap();

        let mut contacts = BTreeSet::<(ShapeId, ShapeId)>::new();
        let mut sensors = BTreeSet::<(ShapeId, ShapeId)>::new();
        let drain = |w: &World2d,
                     c: &mut BTreeSet<(ShapeId, ShapeId)>,
                     s: &mut BTreeSet<(ShapeId, ShapeId)>| {
            for e in &w.events().contacts {
                match e.kind {
                    ContactEventKind::Begin => assert!(c.insert((e.shape_a, e.shape_b))),
                    ContactEventKind::End => assert!(c.remove(&(e.shape_a, e.shape_b))),
                    ContactEventKind::Hit { .. } => {}
                }
            }
            for e in &w.events().sensors {
                if e.entered {
                    assert!(s.insert((e.sensor_shape, e.visitor_shape)));
                } else {
                    assert!(s.remove(&(e.sensor_shape, e.visitor_shape)));
                }
            }
        };

        for _ in 0..2 {
            world.step_default(DT).unwrap();
            drain(&world, &mut contacts, &mut sensors);
        }
        assert!(!contacts.is_empty() && !sensors.is_empty(), "mode={mode}");

        match mode {
            0 => world.destroy_body(visitor).unwrap(),
            1 => world.detach_shape(vshape).unwrap(),
            2 => world.set_body_enabled(visitor, false).unwrap(),
            3 => world.set_body_type(visitor, BodyType::Static).unwrap(),
            4 => world
                .set_body_transform(
                    visitor,
                    Transform2 {
                        p: Vec2::new(50.0, 50.0),
                        q: Rot2::IDENTITY,
                    },
                )
                .unwrap(),
            _ => {
                let mut none_sd = ShapeDesc2d::new(rect(0.5, 0.5));
                none_sd.filter = CollisionFilter::new(0, 0);
                world.replace_shape(vshape, none_sd).unwrap();
            }
        }

        for _ in 0..3 {
            world.step_default(DT).unwrap();
            drain(&world, &mut contacts, &mut sensors);
        }
        assert!(
            contacts.is_empty() && sensors.is_empty(),
            "Box2D #828 mode={mode}: unbalanced teardown contacts={contacts:?} sensors={sensors:?}"
        );
    }
}

// 14. Upstream: Jolt #1564, Box2D BadBody (D5 / CD-07)
#[test]
fn jolt_1564_kinematic_crusher_isolation_2d() {
    let mut world = World2d::try_with_config(GRAVITY_2D, SolverConfig::default()).unwrap();
    static_floor_2d(&mut world, 30.0, 0.0, 0.5);

    // Crushed victim at x = 0.
    let victim = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.2)))
        .unwrap();
    world
        .attach_shape(victim, ShapeDesc2d::new(rect(0.2, 0.2)))
        .unwrap();

    let anvil = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, 2.0)))
        .unwrap();
    world
        .attach_shape(anvil, ShapeDesc2d::new(rect(1.0, 0.5)))
        .unwrap();

    // Unrelated 4-box bystander stack 10 m away.
    let mut stack = Vec::new();
    for i in 0..4 {
        let b = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(10.0, 0.5 + (i as f32))))
            .unwrap();
        world
            .attach_shape(b, ShapeDesc2d::new(rect(0.5, 0.5)))
            .unwrap();
        stack.push(b);
    }

    // Drive kinematic anvil straight through the floor at -50 m/s for 30 ticks.
    for tick in 1..=30 {
        let target_y = 2.0 - (tick as f32) * (50.0 * DT);
        world
            .set_kinematic_target(anvil, Vec2::new(0.0, target_y), Rot2::IDENTITY)
            .unwrap();
        world.step_default(DT).unwrap();
        for &b in &stack {
            let tf = world.body_transform(b).unwrap();
            let (v, w) = world.body_velocity(b).unwrap();
            assert!(
                tf.p.is_finite() && tf.q.is_finite() && v.is_finite() && w.is_finite(),
                "Jolt #1564: bystander poisoned on tick {tick}"
            );
        }
    }
    let top_p = world.body_transform(stack[3]).unwrap().p;
    assert!(
        abs_f32(top_p.x - 10.0) < 0.05 && top_p.y > 3.3,
        "Jolt #1564: bystander stack disturbed by crusher: {top_p:?}"
    );
}

// 15. Upstream: Rapier #488, Rapier #1019, Rapier #485, Rapier #1072 (CD-02, CD-03)
#[test]
fn rapier_488_1019_character_2d_elevators_stairs_and_v_grooves() {
    // Subcase A: Fast-rising elevator keeps OnGround continuously.
    let mut world = World2d::new();
    let elev = world
        .create_body(BodyDesc2d::kinematic_at(Vec2::new(0.0, -0.25)))
        .unwrap();
    world
        .attach_shape(elev, ShapeDesc2d::new(rect(4.0, 0.25)))
        .unwrap();
    world.sync_queries().unwrap();

    let mut ch = CharacterVirtual2d::new(
        CharacterSettings2d {
            penetration_recovery_speed: 0.25,
            ..Default::default()
        },
        Vec2::new(0.0, 0.75),
    )
    .unwrap();
    let mut cmds = baryx::d2::CommandBuffer2d::default();
    for tick in 0..30 {
        let next_y = -0.25 + ((tick + 1) as f32) * 0.05;
        world
            .set_kinematic_target(elev, Vec2::new(0.0, next_y), Rot2::IDENTITY)
            .unwrap();
        world.sync_queries().unwrap();
        cmds.clear(world.step_index());
        ch.set_relative_velocity(Vec2::ZERO).unwrap();
        ch.extended_update(
            DT,
            GRAVITY_2D,
            UpdateSettings::default(),
            &world.query_view().unwrap(),
            &mut cmds,
        )
        .unwrap();
        assert_eq!(
            ch.ground_state(),
            GroundState2d::OnGround,
            "Rapier #488: dropped OnGround on rising elevator at tick {tick}"
        );
        world.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }

    // Subcase B: Multi-tile floor + staircase climb without micro-facet deadstop.
    let mut w2 = World2d::new();
    for i in 0..8 {
        let tile = w2
            .create_body(BodyDesc2d::static_at(Vec2::new((i as f32) - 2.0, -0.25)))
            .unwrap();
        w2.attach_shape(tile, ShapeDesc2d::new(rect(0.5, 0.25)))
            .unwrap();
    }
    for s in 0..6 {
        let rise = ((s + 1) as f32) * 0.18;
        let step_b = w2
            .create_body(BodyDesc2d::static_at(Vec2::new(
                6.0 + (s as f32) * 0.45,
                rise * 0.5,
            )))
            .unwrap();
        w2.attach_shape(step_b, ShapeDesc2d::new(rect(0.225, rise * 0.5)))
            .unwrap();
    }
    w2.sync_queries().unwrap();

    let mut runner =
        CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(-1.5, 0.85)).unwrap();
    for _ in 0..150 {
        cmds.clear(world.step_index());
        runner.set_relative_velocity(Vec2::new(4.0, 0.0)).unwrap();
        runner
            .extended_update(
                DT,
                GRAVITY_2D,
                UpdateSettings::default(),
                &w2.query_view().unwrap(),
                &mut cmds,
            )
            .unwrap();
    }
    assert!(
        runner.position().x > 7.5 && runner.position().y > 1.5,
        "Rapier #1019: character failed tile floor + staircase climb: pos={:?}",
        runner.position()
    );

    // Subcase C: 60-degree V-groove resolves to supported ground without deadlock/NaN.
    let mut w3 = World2d::new();
    let slope = 60.0_f32 * (PI / 180.0);
    let (ss, cs) = sin_cos(slope);
    let n_l = Vec2::new(ss, cs);
    let n_r = Vec2::new(-ss, cs);
    for (pos, rot) in [
        (-n_l * 0.25, Rot2::from_radians(-slope)),
        (-n_r * 0.25, Rot2::from_radians(slope)),
    ] {
        let mut bd = BodyDesc2d::static_at(pos);
        bd.rotation = rot;
        let wall = w3.create_body(bd).unwrap();
        w3.attach_shape(wall, ShapeDesc2d::new(rect(4.0, 0.25)))
            .unwrap();
    }
    w3.sync_queries().unwrap();
    let mut vchar = CharacterVirtual2d::new(
        CharacterSettings2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
        Vec2::new(0.0, 0.72),
    )
    .unwrap();
    for _ in 0..45 {
        cmds.clear(world.step_index());
        vchar
            .extended_update(
                DT,
                GRAVITY_2D,
                UpdateSettings::default(),
                &w3.query_view().unwrap(),
                &mut cmds,
            )
            .unwrap();
    }
    assert!(
        vchar.position().is_finite() && vchar.ground_state() == GroundState2d::OnGround,
        "V-groove failed to resolve to OnGround: state={:?} pos={:?}",
        vchar.ground_state(),
        vchar.position()
    );
}

// 16. Upstream: Rapier #1097, Rapier #659 (LC-11, CD-06)
#[test]
fn rapier_1097_moving_disabled_body_and_dt_bounds_2d() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    for i in 0..32 {
        let b = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::new((i as f32) * 2.0, 0.0)))
            .unwrap();
        world
            .attach_shape(b, ShapeDesc2d::new(rect(0.4, 0.4)))
            .unwrap();
    }
    let disabled = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-10.0, 0.0)))
        .unwrap();
    world
        .attach_shape(disabled, ShapeDesc2d::new(rect(0.4, 0.4)))
        .unwrap();
    world.set_body_enabled(disabled, false).unwrap();

    world.step_default(DT).unwrap();
    world.sync_queries().unwrap();
    for tick in 0..30 {
        world
            .set_body_transform(
                disabled,
                Transform2 {
                    p: Vec2::new(-10.0 - (tick as f32), 0.0),
                    q: Rot2::IDENTITY,
                },
            )
            .unwrap();
        world.step_default(DT).unwrap();
    }
    world.sync_queries().unwrap();
    // Disabled body remains invisible to spatial queries at its moved location.
    assert!(
        world
            .project_point(Vec2::new(-39.0, 0.0), QueryFilter2d::ALL)
            .unwrap()
            .is_none_or(|hit| hit.body != disabled),
        "Rapier #1097: moved disabled body leaked into spatial query"
    );

    // CD-06: Consistent finite dt bounds [1e-8, 1e3] rejecting 0.0, negative, 1e-20, 1e6, NaN.
    let step_before = world.step_index();
    for bad_dt in [0.0_f32, -DT, 1e-20, 1e6, f32::NAN, f32::INFINITY] {
        let res = world.step_default(bad_dt);
        assert!(
            matches!(
                res,
                Err(PhysicsError::InvalidParameter | PhysicsError::NonFinite)
            ),
            "Rapier #659: bad dt={bad_dt} must be rejected cleanly, got {res:?}"
        );
    }
    assert_eq!(world.step_index(), step_before);
    // Boundary legal small dt=1e-6 succeeds with finite state.
    world.step_default(1e-6).unwrap();
    let _ = sqrt_f32(1.0);
}

// 17. Upstream: Box2D #872 (LC-04, 2D)
#[test]
fn box2d_872_set_shape_material_conveyor_zero_contact_flicker_2d() {
    let mut world = World2d::try_with_config(GRAVITY_2D, SolverConfig::default()).unwrap();
    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let mut floor_sd = ShapeDesc2d::new(rect(100.0, 0.5));
    floor_sd.friction = 0.0;
    floor_sd.tangent_speed = 0.0;
    let floor_shape = world.attach_shape(floor, floor_sd).unwrap();

    let crate_id = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.52)))
        .unwrap();
    let mut crate_sd = ShapeDesc2d::new(rect(0.5, 0.5));
    crate_sd.friction = 0.6;
    let crate_shape = world.attach_shape(crate_id, crate_sd).unwrap();

    let mut begin_count = 0usize;
    let mut end_count = 0usize;
    for _ in 0..90 {
        world.step_default(DT).unwrap();
        for e in &world.events().contacts {
            match e.kind {
                ContactEventKind::Begin => begin_count += 1,
                ContactEventKind::End => end_count += 1,
                ContactEventKind::Hit { .. } => {}
            }
        }
    }
    assert_eq!(begin_count, 1, "crate should establish one floor contact");
    assert_eq!(end_count, 0);
    assert_eq!(
        world.is_body_awake(crate_id),
        Some(false),
        "resting crate on stationary floor should sleep cleanly"
    );

    // Turning on conveyor speed and friction in place wakes the sleeping crate and accelerates it
    // without ever emitting a spurious End/Begin contact flicker.
    let frictions = [0.4_f32, 0.65, 0.85, 0.55, 0.9, 0.7];
    for tick in 0..60 {
        let mu = frictions[tick % frictions.len()];
        world
            .set_shape_material(floor_shape, mu, 0.0, 0.0, 4.0)
            .unwrap();
        world
            .set_shape_material(crate_shape, 0.7 + 0.05 * ((tick % 3) as f32), 0.0, 0.0, 0.0)
            .unwrap();
        world.step_default(DT).unwrap();
        for e in &world.events().contacts {
            assert!(
                !matches!(e.kind, ContactEventKind::Begin | ContactEventKind::End),
                "Box2D #872 (2D): set_shape_material emitted contact flicker on tick {tick}: {e:?}"
            );
        }
    }

    let (vel, _) = world.body_velocity(crate_id).unwrap();
    let pos = world.body_transform(crate_id).unwrap().p;
    assert!(
        abs_f32(vel.x) > 2.0 && abs_f32(pos.x) > 1.0,
        "Box2D #872 (2D): crate failed to wake and accelerate on conveyor: vel={vel:?} pos={pos:?}"
    );
    // Reject invalid material inputs atomically.
    assert_eq!(
        world.set_shape_material(floor_shape, -0.1, 0.0, 0.0, 0.0),
        Err(PhysicsError::InvalidParameter)
    );
    assert_eq!(
        world.set_shape_material(floor_shape, 0.5, f32::NAN, 0.0, 0.0),
        Err(PhysicsError::NonFinite)
    );
}

// 18. Upstream: Box2D #1046, Rapier #866 (LC-06, 2D)
#[test]
fn box2d_1046_rapier_866_set_joint_collide_connected_runtime_toggle_2d() {
    use baryx::d2::DigestMode;

    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let a = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-0.3, 0.0)))
        .unwrap();
    let b = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.3, 0.0)))
        .unwrap();
    world
        .attach_shape(a, ShapeDesc2d::new(rect(0.5, 0.5)))
        .unwrap();
    world
        .attach_shape(b, ShapeDesc2d::new(rect(0.5, 0.5)))
        .unwrap();

    // Start with collide_connected = false: overlapping jointed boxes must NOT separate or contact.
    let mut jd = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 0.6);
    jd.hertz = 2.0;
    jd.damping_ratio = 0.5;
    jd.collide_connected = false;
    let joint = world.create_joint(jd).unwrap();

    for _ in 0..10 {
        world.step_default(DT).unwrap();
        assert!(
            world.events().contacts.is_empty(),
            "collide_connected=false must suppress contacts"
        );
    }
    let sep_suppressed =
        abs_f32(world.body_transform(b).unwrap().p.x - world.body_transform(a).unwrap().p.x);
    assert!(
        sep_suppressed < 0.7,
        "overlapping boxes should remain nested while collide_connected=false: sep={sep_suppressed}"
    );

    // Enable collide_connected at runtime: boxes must generate Begin contact and push apart.
    world.set_joint_collide_connected(joint, true).unwrap();
    assert!(world.joint_desc(joint).unwrap().collide_connected);
    let mut saw_begin = false;
    for _ in 0..20 {
        world.step_default(DT).unwrap();
        if world
            .events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::Begin)
        {
            saw_begin = true;
        }
    }
    assert!(
        saw_begin,
        "Box2D #1046 (2D): enabling collide_connected failed to establish contact"
    );
    let sep_enabled =
        abs_f32(world.body_transform(b).unwrap().p.x - world.body_transform(a).unwrap().p.x);
    assert!(
        sep_enabled > 0.9,
        "Box2D #1046 (2D): enabling collide_connected failed to separate overlapping boxes: sep={sep_enabled}"
    );

    // Verify binary state round-trip preserves non_colliding_joint_count cleanly in both states,
    // then flip back to false and confirm clean contact End + binary validity.
    let mut bytes_true = Vec::new();
    world.encode_binary_state(&mut bytes_true).unwrap();
    let mut roundtrip = World2d::new();
    roundtrip.decode_binary_state(&bytes_true).unwrap();
    assert_eq!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        roundtrip
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
    );

    // Push them back into overlap, step once to guarantee live contact, then suppress again.
    world
        .set_body_transform(
            a,
            Transform2 {
                p: Vec2::new(-0.3, 0.0),
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
    world
        .set_body_transform(
            b,
            Transform2 {
                p: Vec2::new(0.3, 0.0),
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
    world.step_default(DT).unwrap();
    world.set_joint_collide_connected(joint, false).unwrap();
    assert!(!world.joint_desc(joint).unwrap().collide_connected);
    let mut saw_end = false;
    for _ in 0..5 {
        world.step_default(DT).unwrap();
        if world
            .events()
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::End)
        {
            saw_end = true;
        }
    }
    assert!(
        saw_end,
        "Box2D #1046 / Rapier #866 (2D): suppressing collide_connected failed to emit End"
    );
    let mut bytes_false = Vec::new();
    world.encode_binary_state(&mut bytes_false).unwrap();
    let mut roundtrip2 = World2d::new();
    roundtrip2.decode_binary_state(&bytes_false).unwrap();
    assert_eq!(
        world.canonical_digest(DigestMode::ExactInternal).unwrap(),
        roundtrip2
            .canonical_digest(DigestMode::ExactInternal)
            .unwrap()
    );
}
