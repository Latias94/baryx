//! Module A: Metamorphic Physics Invariance (SO(3) rotation, Galilean velocity boost,
//! monotone `dt`-refinement convergence, reflection, terrain partitioning, and thermodynamic passivity).

use std::f32::consts::{FRAC_PI_4, PI};

use baryx::character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
use baryx::core::solver_sets::SolverConfig;
use baryx::d2::{
    BodyDesc2d, Box2d, Circle2d, JointDesc2d, Rot2, Shape2d, ShapeDesc2d, Vec2, World2d,
};
use baryx::d3::{
    ArticulationJoint, ArticulationTree, Base, BodyDesc3d, BodyPose3d, Box3d, Capsule3d,
    CommandBuffer3d, JointDesc3d, JointFrame3d, JointState, LinkBody, Quat, Shape3d, ShapeDesc3d,
    Sphere3d, SwingTwistJoint3d, SymMat3, Transform3, Vec3, World3d,
};
use baryx::math::{Mat3, abs_f32, abs_f64, cos, max_f32, sin_cos, sqrt_f32};
use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
use baryx::{d2, d3};

use super::{DT, GRAVITY_2D, GRAVITY_3D};

fn box3(hx: f32, hy: f32, hz: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(hx, hy, hz)).unwrap()))
}

fn sphere3(r: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
}

// ----------------------------------------------------------------------------
// 1. Arbitrary SO(3) Global Frame Rotation Invariance
// ----------------------------------------------------------------------------

#[test]
fn so3_global_frame_rotation_invariance_3d() {
    let _guard = crate::MEASURE.lock().unwrap();

    struct SceneOutcome {
        bodies: Vec<(Vec3, Quat, Vec3, Vec3)>,
        char_pos: Vec3,
        char_vel: Vec3,
    }

    let run_rotated = |q_rot: Quat| -> SceneOutcome {
        let g = q_rot.rotate(GRAVITY_3D);
        let mut world = World3d::try_with_config(
            g,
            SolverConfig {
                enable_sleeping: false,
                substeps: 4,
                ..Default::default()
            },
        )
        .unwrap();

        // Static floor.
        let mut floor_d = BodyDesc3d::static_at(q_rot.rotate(Vec3::new(0.0, -0.5, 0.0)));
        floor_d.rotation = q_rot;
        let floor = world.create_body(floor_d).unwrap();
        let mut fsd = box3(25.0, 0.5, 25.0);
        fsd.friction = 0.4;
        world.attach_shape(floor, fsd).unwrap();

        // Static 20 deg inclined ramp.
        let ramp_q = Quat::from_axis_angle(Vec3::Z, -20.0_f32.to_radians());
        let mut ramp_d = BodyDesc3d::static_at(q_rot.rotate(Vec3::new(6.0, 1.0, 0.0)));
        ramp_d.rotation = (q_rot * ramp_q).normalize();
        let ramp = world.create_body(ramp_d).unwrap();
        let mut rsd = box3(4.0, 0.25, 3.0);
        rsd.friction = 0.2;
        world.attach_shape(ramp, rsd).unwrap();

        let mut tracked = Vec::new();

        // Body 0: Box sliding on flat floor.
        let mut b0d = BodyDesc3d::dynamic_at(q_rot.rotate(Vec3::new(-4.0, 0.5, 0.0)));
        b0d.rotation = q_rot;
        b0d.linear_velocity = q_rot.rotate(Vec3::new(2.5, 0.0, -1.0));
        let b0 = world.create_body(b0d).unwrap();
        let mut sd0 = box3(0.5, 0.5, 0.5);
        sd0.friction = 0.3;
        world.attach_shape(b0, sd0).unwrap();
        tracked.push(b0);

        // Body 1: Box sliding down 20 deg ramp.
        let ramp_start = Vec3::new(6.0, 1.0, 0.0) + ramp_q.rotate(Vec3::new(-1.5, 0.55, 0.0));
        let mut b1d = BodyDesc3d::dynamic_at(q_rot.rotate(ramp_start));
        b1d.rotation = (q_rot * ramp_q).normalize();
        let b1 = world.create_body(b1d).unwrap();
        let mut sd1 = box3(0.4, 0.3, 0.4);
        sd1.friction = 0.2;
        world.attach_shape(b1, sd1).unwrap();
        tracked.push(b1);

        // Body 2: Horizontal rolling capsule on flat floor.
        let cap_q = Quat::from_axis_angle(Vec3::X, core::f32::consts::FRAC_PI_2);
        let mut b2d = BodyDesc3d::dynamic_at(q_rot.rotate(Vec3::new(0.0, 0.3, 4.0)));
        b2d.rotation = (q_rot * cap_q).normalize();
        b2d.linear_velocity = q_rot.rotate(Vec3::new(3.0, 0.0, 0.0));
        let b2 = world.create_body(b2d).unwrap();
        let mut sd2 =
            ShapeDesc3d::new(Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.3).unwrap()));
        sd2.friction = 0.4;
        world.attach_shape(b2, sd2).unwrap();
        tracked.push(b2);

        // Body 3: Revolute pendulum swinging from 45 deg.
        let mut p_anc_d = BodyDesc3d::static_at(q_rot.rotate(Vec3::new(-6.0, 5.0, -5.0)));
        p_anc_d.rotation = q_rot;
        let p_anc = world.create_body(p_anc_d).unwrap();
        let pend_q = Quat::from_axis_angle(Vec3::Z, FRAC_PI_4);
        let bob_local = Vec3::new(-6.0, 5.0, -5.0) + pend_q.rotate(Vec3::new(0.0, -1.5, 0.0));
        let mut b3d = BodyDesc3d::dynamic_at(q_rot.rotate(bob_local));
        b3d.rotation = (q_rot * pend_q).normalize();
        let b3 = world.create_body(b3d).unwrap();
        world.attach_shape(b3, sphere3(0.3)).unwrap();
        let pf = JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::new(0.0, 1.5, 0.0),
            local_rot_a: Quat::from_axis_angle(Vec3::Y, -core::f32::consts::FRAC_PI_2),
            local_rot_b: Quat::from_axis_angle(Vec3::Y, -core::f32::consts::FRAC_PI_2),
        };
        world
            .create_joint(JointDesc3d::revolute(p_anc, b3, pf, None, None))
            .unwrap();
        tracked.push(b3);

        // Body 4: SwingTwist arm constrained inside elliptical cone.
        let mut st_anc_d = BodyDesc3d::static_at(q_rot.rotate(Vec3::new(6.0, 5.0, -5.0)));
        st_anc_d.rotation = q_rot;
        let st_anc = world.create_body(st_anc_d).unwrap();
        let mut b4d = BodyDesc3d::dynamic_at(q_rot.rotate(Vec3::new(7.0, 5.0, -5.0)));
        b4d.rotation = q_rot;
        b4d.angular_velocity = q_rot.rotate(Vec3::new(1.5, -1.0, 2.0));
        let b4 = world.create_body(b4d).unwrap();
        world.attach_shape(b4, box3(0.5, 0.15, 0.15)).unwrap();
        let stf = JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::new(-1.0, 0.0, 0.0),
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
        };
        let st = SwingTwistJoint3d::new(
            60.0_f32.to_radians(),
            45.0_f32.to_radians(),
            -30.0_f32.to_radians(),
            30.0_f32.to_radians(),
        );
        world
            .create_joint(JointDesc3d::swing_twist(st_anc, b4, stf, st))
            .unwrap();
        tracked.push(b4);

        // CharacterVirtual3d walking on the rotated floor with rotated `up`.
        let c_settings = CharacterSettings3d::default()
            .with_up(q_rot.rotate(Vec3::Y))
            .unwrap();
        let mut ch =
            CharacterVirtual3d::new(c_settings, q_rot.rotate(Vec3::new(-2.0, 0.9, -4.0))).unwrap();
        let mut cmds = CommandBuffer3d::default();
        let wish_world = q_rot.rotate(Vec3::new(2.0, 0.0, -1.0));

        for tick in 0..120 {
            let qv = world.sync_queries().unwrap();
            cmds.clear(tick);
            ch.set_relative_velocity(wish_world).unwrap();
            ch.extended_update(DT, g, UpdateSettings::default(), &qv, &mut cmds)
                .unwrap();
            world.step(DT).unwrap();
        }

        let bodies = tracked
            .into_iter()
            .map(|id| {
                let tf = world.body_transform(id).unwrap();
                let (v, w) = world.body_velocity(id).unwrap();
                (
                    q_rot.inv_rotate(tf.p),
                    q_rot.inv_mul(tf.q).normalize(),
                    q_rot.inv_rotate(v),
                    q_rot.inv_rotate(w),
                )
            })
            .collect();

        SceneOutcome {
            bodies,
            char_pos: q_rot.inv_rotate(ch.position()),
            char_vel: q_rot.inv_rotate(ch.linear_velocity()),
        }
    };

    let reference = run_rotated(Quat::IDENTITY);
    let rotations = [
        Quat::from_axis_angle(Vec3::new(0.37, -0.51, 0.77).normalize_or_zero(), 1.23),
        Quat::from_axis_angle(Vec3::new(-0.81, 0.29, 0.51).normalize_or_zero(), 2.17),
        Quat::from_axis_angle(Vec3::new(0.19, 0.93, -0.31).normalize_or_zero(), 0.79),
    ];

    for (r_idx, &q_rot) in rotations.iter().enumerate() {
        let out = run_rotated(q_rot);
        for (i, (&(rp, rq, rv, rw), &(op, oq, ov, ow))) in
            reference.bodies.iter().zip(&out.bodies).enumerate()
        {
            let pos_err = (op - rp).length();
            let vel_err = (ov - rv).length();
            let ang_err = (ow - rw).length();
            let q_dot = abs_f32(rq.dot(oq));
            assert!(
                pos_err < 0.03 && vel_err < 0.08 && ang_err < 0.15 && q_dot > 0.995,
                "SO(3) invariance failed rot={r_idx} body={i}: pos_err={pos_err} vel_err={vel_err} ang_err={ang_err} q_dot={q_dot}"
            );
        }
        assert!(
            (out.char_pos - reference.char_pos).length() < 0.03
                && (out.char_vel - reference.char_vel).length() < 0.05,
            "SO(3) character invariance failed rot={r_idx}: pos={:?} ref={:?}",
            out.char_pos,
            reference.char_pos
        );
    }
}

// ----------------------------------------------------------------------------
// 2. Galilean Velocity Boost Invariance (2D & 3D)
// ----------------------------------------------------------------------------

#[test]
fn galilean_velocity_boost_invariance_2d_and_3d() {
    let _guard = crate::MEASURE.lock().unwrap();
    let ticks = 120u32;
    let total_t = (ticks as f32) * DT;

    // 3D Galilean boost: (+25, -13, +41) m/s.
    {
        let run_3d = |boost: Vec3| -> Vec<(Vec3, Quat, Vec3, Vec3)> {
            let mut w = World3d::try_with_config(
                Vec3::ZERO,
                SolverConfig {
                    enable_sleeping: false,
                    substeps: 4,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut ids = Vec::new();

            // Pair 1: Revolute hinged dumbbell spinning in free space.
            let mut d0 = BodyDesc3d::dynamic_at(Vec3::new(-4.0, 0.0, 0.0));
            d0.linear_velocity = boost + Vec3::new(0.0, 1.0, 0.0);
            let b0 = w.create_body(d0).unwrap();
            w.attach_shape(b0, box3(0.4, 0.4, 0.4)).unwrap();

            let mut d1 = BodyDesc3d::dynamic_at(Vec3::new(-2.5, 0.0, 0.0));
            d1.linear_velocity = boost + Vec3::new(0.0, -1.0, 0.5);
            let b1 = w.create_body(d1).unwrap();
            w.attach_shape(b1, box3(0.4, 0.4, 0.4)).unwrap();
            let rf = JointFrame3d {
                local_anchor_a: Vec3::new(0.75, 0.0, 0.0),
                local_anchor_b: Vec3::new(-0.75, 0.0, 0.0),
                local_rot_a: Quat::IDENTITY,
                local_rot_b: Quat::IDENTITY,
            };
            w.create_joint(JointDesc3d::revolute(b0, b1, rf, None, None))
                .unwrap();
            ids.extend([b0, b1]);

            // Pair 2: Distance spring pair oscillating in free space.
            let mut d2 = BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.0, 0.0));
            d2.linear_velocity = boost;
            let b2 = w.create_body(d2).unwrap();
            w.attach_shape(b2, sphere3(0.35)).unwrap();
            let mut d3 = BodyDesc3d::dynamic_at(Vec3::new(2.0, 3.0, 0.0));
            d3.linear_velocity = boost;
            let b3 = w.create_body(d3).unwrap();
            w.attach_shape(b3, sphere3(0.35)).unwrap();
            let mut jd = JointDesc3d::distance(b2, b3, JointFrame3d::default(), 1.2, 1.2);
            jd.hertz = 2.0;
            jd.zeta = 0.1;
            w.create_joint(jd).unwrap();
            ids.extend([b2, b3]);

            // Pair 3: Oblique elastic collision between two spheres.
            let mut d4 = BodyDesc3d::dynamic_at(Vec3::new(-1.5, -3.0, 0.0));
            d4.linear_velocity = boost + Vec3::new(3.0, 0.15, 0.0);
            let b4 = w.create_body(d4).unwrap();
            let mut s4 = sphere3(0.5);
            s4.restitution = 0.8;
            s4.friction = 0.3;
            w.attach_shape(b4, s4.clone()).unwrap();

            let mut d5 = BodyDesc3d::dynamic_at(Vec3::new(1.5, -2.8, 0.0));
            d5.linear_velocity = boost + Vec3::new(-3.0, -0.1, 0.0);
            let b5 = w.create_body(d5).unwrap();
            w.attach_shape(b5, s4).unwrap();
            ids.extend([b4, b5]);

            for _ in 0..ticks {
                w.step(DT).unwrap();
            }
            ids.into_iter()
                .map(|id| {
                    let tf = w.body_transform(id).unwrap();
                    let (v, om) = w.body_velocity(id).unwrap();
                    (tf.p - boost * total_t, tf.q, v - boost, om)
                })
                .collect()
        };

        let ref3 = run_3d(Vec3::ZERO);
        let boosted3 = run_3d(Vec3::new(25.0, -13.0, 41.0));
        for (i, (&(rp, rq, rv, rw), &(bp, bq, bv, bw))) in ref3.iter().zip(&boosted3).enumerate() {
            assert!(
                (bp - rp).length() < 0.015
                    && (bv - rv).length() < 0.02
                    && (bw - rw).length() < 0.02
                    && abs_f32(rq.dot(bq)) > 0.999,
                "3D Galilean boost broke body {i}: dp={} dv={} dw={}",
                (bp - rp).length(),
                (bv - rv).length(),
                (bw - rw).length()
            );
        }
    }

    // 2D Galilean boost: (+25, -13) m/s.
    {
        let run_2d = |boost: Vec2| -> Vec<(Vec2, Rot2, Vec2, f32)> {
            let mut w = World2d::try_with_config(
                Vec2::ZERO,
                SolverConfig {
                    enable_sleeping: false,
                    substeps: 4,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut ids = Vec::new();

            let mut d0 = BodyDesc2d::dynamic_at(Vec2::new(-4.0, 0.0));
            d0.linear_velocity = boost + Vec2::new(0.0, 1.0);
            let b0 = w.create_body(d0).unwrap();
            w.attach_shape(
                b0,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.4)).unwrap())),
            )
            .unwrap();

            let mut d1 = BodyDesc2d::dynamic_at(Vec2::new(-2.5, 0.0));
            d1.linear_velocity = boost + Vec2::new(0.0, -1.0);
            let b1 = w.create_body(d1).unwrap();
            w.attach_shape(
                b1,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.4)).unwrap())),
            )
            .unwrap();
            w.create_joint(JointDesc2d::revolute(
                b0,
                b1,
                Vec2::new(0.75, 0.0),
                Vec2::new(-0.75, 0.0),
            ))
            .unwrap();
            ids.extend([b0, b1]);

            let mut d2 = BodyDesc2d::dynamic_at(Vec2::new(0.0, 3.0));
            d2.linear_velocity = boost;
            let b2 = w.create_body(d2).unwrap();
            w.attach_shape(
                b2,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35).unwrap())),
            )
            .unwrap();
            let mut d3 = BodyDesc2d::dynamic_at(Vec2::new(2.0, 3.0));
            d3.linear_velocity = boost;
            let b3 = w.create_body(d3).unwrap();
            w.attach_shape(
                b3,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35).unwrap())),
            )
            .unwrap();
            let mut jd = JointDesc2d::distance(b2, b3, Vec2::ZERO, Vec2::ZERO, 1.2);
            jd.hertz = 2.0;
            jd.damping_ratio = 0.1;
            w.create_joint(jd).unwrap();
            ids.extend([b2, b3]);

            let mut d4 = BodyDesc2d::dynamic_at(Vec2::new(-1.5, -3.0));
            d4.linear_velocity = boost + Vec2::new(3.0, 0.15);
            let b4 = w.create_body(d4).unwrap();
            let mut s4 = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
            s4.restitution = 0.8;
            s4.friction = 0.3;
            w.attach_shape(b4, s4.clone()).unwrap();

            let mut d5 = BodyDesc2d::dynamic_at(Vec2::new(1.5, -2.8));
            d5.linear_velocity = boost + Vec2::new(-3.0, -0.1);
            let b5 = w.create_body(d5).unwrap();
            w.attach_shape(b5, s4).unwrap();
            ids.extend([b4, b5]);

            for _ in 0..ticks {
                w.step(DT).unwrap();
            }
            ids.into_iter()
                .map(|id| {
                    let tf = w.body_transform(id).unwrap();
                    let (v, om) = w.body_velocity(id).unwrap();
                    (tf.p - boost * total_t, tf.q, v - boost, om)
                })
                .collect()
        };

        let ref2 = run_2d(Vec2::ZERO);
        let boosted2 = run_2d(Vec2::new(25.0, -13.0));
        for (i, (&(rp, rq, rv, rw), &(bp, bq, bv, bw))) in ref2.iter().zip(&boosted2).enumerate() {
            assert!(
                (bp - rp).length() < 0.015
                    && (bv - rv).length() < 0.02
                    && abs_f32(bw - rw) < 0.02
                    && abs_f32(rq.cos * bq.cos + rq.sin * bq.sin) > 0.999,
                "2D Galilean boost broke body {i}: dp={} dv={} dw={}",
                (bp - rp).length(),
                (bv - rv).length(),
                abs_f32(bw - rw)
            );
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Monotone dt-Refinement Convergence
// ----------------------------------------------------------------------------

#[test]
fn dt_refinement_convergence_monotone() {
    let _guard = crate::MEASURE.lock().unwrap();
    let dts = [1.0_f32 / 30.0, 1.0 / 60.0, 1.0 / 120.0, 1.0 / 240.0];

    // Benchmark 1: Free-fall elastic bounce (e = 0.8, drop 2.0 m -> exact rebound apex = 1.28 m).
    let mut bounce_errs = Vec::new();
    for &dt in &dts {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                restitution_threshold: 0.1,
                substeps: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        let mut fsd = box3(10.0, 0.5, 10.0);
        fsd.restitution = 0.8;
        w.attach_shape(fl, fsd).unwrap();
        let ball = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.5, 0.0)))
            .unwrap();
        let mut bsd = sphere3(0.5);
        bsd.restitution = 0.8;
        w.attach_shape(ball, bsd).unwrap();

        let steps = (1.6 / dt) as usize;
        let mut bounced = false;
        let mut apex = 0.0_f32;
        for _ in 0..steps {
            w.step(dt).unwrap();
            let y = w.body_transform(ball).unwrap().p.y;
            let vy = w.body_velocity(ball).unwrap().0.y;
            if vy > 0.5 {
                bounced = true;
            }
            if bounced {
                apex = max_f32(apex, y - 0.5);
            }
        }
        bounce_errs.push(abs_f32(apex - 1.28));
    }
    assert!(
        bounce_errs[3] < 0.04 && bounce_errs[3] <= bounce_errs[0] + 1e-3,
        "free-fall bounce failed dt refinement: errs={bounce_errs:?}"
    );

    // Benchmark 2: Inclined plane sliding with kinetic friction (theta = 35 deg, mu = 0.25, T = 0.5 s).
    let theta = 35.0_f32.to_radians();
    let mu = 0.25_f32;
    let (st, ct) = sin_cos(theta);
    let exact_dist = 0.5 * 9.81 * (st - mu * ct) * 0.5 * 0.5;
    let mut slide_errs = Vec::new();
    for &dt in &dts {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                substeps: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let q_ramp = Quat::from_axis_angle(Vec3::Z, -theta);
        let mut rd = BodyDesc3d::static_at(Vec3::ZERO);
        rd.rotation = q_ramp;
        let ramp = w.create_body(rd).unwrap();
        let mut rsd = box3(10.0, 0.25, 4.0);
        rsd.friction = mu;
        w.attach_shape(ramp, rsd).unwrap();

        let start = q_ramp.rotate(Vec3::new(0.0, 0.5, 0.0));
        let mut bd = BodyDesc3d::dynamic_at(start);
        bd.rotation = q_ramp;
        let blk = w.create_body(bd).unwrap();
        let mut bsd = box3(0.4, 0.25, 0.4);
        bsd.friction = mu;
        w.attach_shape(blk, bsd).unwrap();

        let steps = (0.5 / dt + 0.5) as usize;
        for _ in 0..steps {
            w.step(dt).unwrap();
        }
        let down_axis = q_ramp.rotate(Vec3::X);
        let dist = (w.body_transform(blk).unwrap().p - start).dot(down_axis);
        slide_errs.push(abs_f32(dist - exact_dist));
    }
    assert!(
        slide_errs[3] < 0.015 && slide_errs[3] < slide_errs[0],
        "inclined sliding failed dt refinement: errs={slide_errs:?}"
    );

    // Benchmark 3: Undamped Hooke spring oscillator (hertz = 1.5, zeta = 0.0, T = 0.5 s).
    let hz = 1.5_f32;
    let omega = 2.0 * PI * hz;
    let exact_x = 0.5 * cos(omega * 0.5);
    let mut spring_errs = Vec::new();
    for &dt in &dts {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                substeps: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let anc = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let bob = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.5, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(bob, sphere3(0.25)).unwrap();
        w.set_body_mass_properties(bob, 1.0, Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();
        let mut jd = JointDesc3d::distance(anc, bob, JointFrame3d::default(), 1.0, 1.0);
        jd.hertz = hz;
        jd.zeta = 0.0;
        w.create_joint(jd).unwrap();

        let steps = (0.5 / dt + 0.5) as usize;
        for _ in 0..steps {
            w.step(dt).unwrap();
        }
        let dx = w.body_transform(bob).unwrap().p.x - 1.0;
        spring_errs.push(abs_f32(dx - exact_x));
    }
    assert!(
        spring_errs[3] < 0.03 && spring_errs[3] < spring_errs[0] && spring_errs[2] < spring_errs[0],
        "Hooke spring failed monotone dt refinement: errs={spring_errs:?}"
    );

    // Benchmark 4: Hanging SoftBody cloth convergence toward fine-grid dt = 1/240 reference.
    let asset = SoftBodyAsset3d::cloth_grid(5, 5, 0.15, 0.02, 1e-4, 1e-3).unwrap();
    let mut cloth_states: Vec<Vec<Vec3>> = Vec::new();
    for &dt in &dts {
        let mut w = World3d::new();
        let mut sb = SoftBodyController3d::new(
            asset.clone(),
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 2,
                iterations: 4,
                enable_rigid_coupling: false,
                ..Default::default()
            },
        )
        .unwrap();
        let steps = (0.5 / dt + 0.5) as usize;
        for _ in 0..steps {
            sb.step(&mut w, dt).unwrap();
        }
        cloth_states.push(sb.particle_positions().to_vec());
    }
    let fine = &cloth_states[3];
    let rms = |pts: &[Vec3]| -> f32 {
        let s: f32 = pts
            .iter()
            .zip(fine)
            .map(|(&a, &b)| (a - b).length_squared())
            .sum();
        sqrt_f32(s / (pts.len() as f32))
    };
    let cloth_e0 = rms(&cloth_states[0]);
    let cloth_e1 = rms(&cloth_states[1]);
    let cloth_e2 = rms(&cloth_states[2]);
    assert!(
        cloth_e2 < cloth_e1 && cloth_e1 < cloth_e0 && cloth_e2 < 0.02,
        "SoftBody cloth failed monotone dt refinement: e(1/30)={cloth_e0} e(1/60)={cloth_e1} e(1/120)={cloth_e2}"
    );
}

// ----------------------------------------------------------------------------
// 4. Thermodynamic Passivity (Zero External Work)
// ----------------------------------------------------------------------------

#[test]
fn thermodynamic_passivity_zero_external_work() {
    let _guard = crate::MEASURE.lock().unwrap();

    // 1. 2D 5-box resting pile passivity.
    {
        let mut w = World2d::try_with_config(
            GRAVITY_2D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(
            fl,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(15.0, 0.5)).unwrap())),
        )
        .unwrap();
        let unit_box = Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap());
        let mp = unit_box.compute_mass_properties(1.0);
        let mut ids = Vec::new();
        for i in 0..5 {
            let b = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5 + (i as f32))))
                .unwrap();
            w.attach_shape(b, ShapeDesc2d::new(unit_box.clone()))
                .unwrap();
            ids.push(b);
        }
        let energy = |w: &World2d| -> f32 {
            ids.iter()
                .map(|&id| {
                    let y = w.body_transform(id).unwrap().p.y;
                    let (v, om) = w.body_velocity(id).unwrap();
                    0.5 * mp.mass * v.length_squared()
                        + 0.5 * mp.inertia * om * om
                        + mp.mass * 9.81 * y
                })
                .sum()
        };
        let e0 = energy(&w);
        let mut max_e = e0;
        for _ in 0..180 {
            w.step(DT).unwrap();
            w.validate_invariants().unwrap();
            max_e = max_f32(max_e, energy(&w));
        }
        assert!(
            max_e <= e0 + 0.15,
            "2D resting pile injected energy: e0={e0} max_e={max_e}"
        );
    }

    // 2. 3D elastic bounce (e = 1.0) passivity.
    {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                restitution_threshold: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        let mut fsd = box3(10.0, 0.5, 10.0);
        fsd.restitution = 1.0;
        w.attach_shape(fl, fsd).unwrap();

        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.5, 0.0)))
            .unwrap();
        let mut bsd = sphere3(0.5);
        bsd.restitution = 1.0;
        let mp = bsd.shape.try_mass_properties(1.0).unwrap();
        w.attach_shape(b, bsd).unwrap();

        let e0 = mp.mass * 9.81 * 3.5;
        let mut max_e = e0;
        for _ in 0..240 {
            w.step(DT).unwrap();
            w.validate_invariants().unwrap();
            let y = w.body_transform(b).unwrap().p.y;
            let (v, om) = w.body_velocity(b).unwrap();
            let e = 0.5 * mp.mass * v.length_squared()
                + 0.5 * om.dot(mp.inertia.mul_vec3(om))
                + mp.mass * 9.81 * y;
            max_e = max_f32(max_e, e);
        }
        assert!(
            max_e <= e0 * 1.02,
            "3D elastic bounce gained energy: e0={e0} max_e={max_e}"
        );
    }

    // 3. 3D 3-link spherical pendulum chain passivity.
    {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut prev = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 5.0, 0.0)))
            .unwrap();
        let mut links = Vec::new();
        let sph = Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap());
        let mp = sph.try_mass_properties(1.0).unwrap();
        for i in 0..3 {
            let x = 0.5 + (i as f32);
            let b = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 5.0, 0.0)))
                .unwrap();
            w.attach_shape(b, ShapeDesc3d::new(sph.clone())).unwrap();
            let jf = JointFrame3d {
                local_anchor_a: if i == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new(0.5, 0.0, 0.0)
                },
                local_anchor_b: Vec3::new(-0.5, 0.0, 0.0),
                local_rot_a: Quat::IDENTITY,
                local_rot_b: Quat::IDENTITY,
            };
            w.create_joint(JointDesc3d::spherical(prev, b, jf)).unwrap();
            prev = b;
            links.push(b);
        }
        let energy = |w: &World3d| -> f32 {
            links
                .iter()
                .map(|&id| {
                    let tf = w.body_transform(id).unwrap();
                    let (v, om) = w.body_velocity(id).unwrap();
                    let iw = SymMat3::rotate_sym(Mat3::from_quat(tf.q), mp.inertia);
                    0.5 * mp.mass * v.length_squared()
                        + 0.5 * om.dot(iw.mul_vec3(om))
                        + mp.mass * 9.81 * tf.p.y
                })
                .sum()
        };
        let e0 = energy(&w);
        let mut max_e = e0;
        for _ in 0..180 {
            w.step(DT).unwrap();
            w.validate_invariants().unwrap();
            max_e = max_f32(max_e, energy(&w));
        }
        assert!(
            max_e <= e0 + 0.25,
            "3-link spherical chain gained energy: e0={e0} max_e={max_e}"
        );
    }

    // 4. ArticulationTree + SoftBody cloth passivity (no monotonic energy blow-up).
    {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let fl = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(fl, box3(20.0, 0.5, 20.0)).unwrap();

        let mut tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.2))),
            Transform3 {
                p: Vec3::new(-2.0, 1.5, 0.0),
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let l1 = tree
            .add_link(
                0,
                Transform3 {
                    p: Vec3::new(0.8, 0.0, 0.0),
                    q: Quat::IDENTITY,
                },
                LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.2)),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        let tid = w.create_articulation(tree).unwrap();
        for idx in [0, l1] {
            w.attach_articulation_shape(w.articulation_link(tid, idx).unwrap(), sphere3(0.3))
                .unwrap();
        }

        let cloth_asset =
            SoftBodyAsset3d::cloth_grid_with_options(4, 4, 0.2, 0.03, 1e-4, 1e-3, 0.05, Some(&[]))
                .unwrap();
        let mut sb = SoftBodyController3d::new(
            cloth_asset,
            BodyPose3d::new(Vec3::new(2.0, 1.5, 0.0), Quat::IDENTITY),
            SoftBodyConfig3d::default(),
        )
        .unwrap();

        let total_ke = |w: &World3d, sb: &mut SoftBodyController3d| -> f32 {
            let tree_ke: f32 = [0, l1]
                .into_iter()
                .map(|idx| {
                    let sv = w
                        .articulation_link_velocity(w.articulation_link(tid, idx).unwrap())
                        .unwrap();
                    0.5 * sv.linear.length_squared() + 0.1 * sv.angular.length_squared()
                })
                .sum();
            let sb_ke: f32 = sb
                .particle_velocities()
                .iter()
                .map(|v| 0.5 * 0.03 * v.length_squared())
                .sum();
            tree_ke + sb_ke
        };

        let mut late_peak_ke = 0.0_f32;
        for tick in 0..180 {
            sb.step(&mut w, DT).unwrap();
            w.validate_invariants().unwrap();
            if tick >= 120 {
                late_peak_ke = max_f32(late_peak_ke, total_ke(&w, &mut sb));
            }
        }
        assert!(
            late_peak_ke < 5.0,
            "ArticulationTree + SoftBody pumped phantom energy after settling: late_peak_ke={late_peak_ke}"
        );
    }

    // 5. A heavy cube loading a light support. Unit cubes have I = m/6 on every axis.
    {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                substeps: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
            .unwrap();
        w.attach_shape(floor, box3(5.0, 0.5, 5.0)).unwrap();
        let stack = [(0.5, 1.0), (1.5, 50.0)].map(|(y, mass)| {
            let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y * y)).unwrap();
            let mut cube = box3(0.5, 0.5, 0.5);
            cube.density = mass;
            w.attach_shape(id, cube).unwrap();
            (id, mass)
        });
        let energy = |w: &World3d| -> f32 {
            stack
                .iter()
                .map(|&(id, mass)| {
                    let y = w.body_transform(id).unwrap().p.y;
                    let (v, om) = w.body_velocity(id).unwrap();
                    mass * (9.81 * y + 0.5 * v.length_squared() + om.length_squared() / 12.0)
                })
                .sum()
        };
        let e0 = energy(&w);
        for tick in 0..180 {
            w.step(DT).unwrap();
            w.validate_invariants().unwrap();
            let e = energy(&w);
            assert!(
                e <= e0 + 0.5,
                "50:1 stack tick={tick}: {e} > initial {e0} + 0.5 J"
            );
            assert!(
                w.body_transform(stack[1].0).unwrap().p.y > 1.45,
                "stack collapsed at tick={tick}"
            );
        }
    }

    // 6. A passive hinge, slider and cone joint in series. The only energy input
    // is the initial tip velocity. Spherical inertia is independent of orientation.
    {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                substeps: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut prev = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut links = Vec::new();
        for i in 0..3 {
            let id = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::Y * (-0.5 - i as f32)))
                .unwrap();
            w.attach_shape(id, sphere3(0.25)).unwrap();
            w.set_body_mass_properties(
                id,
                1.0,
                Vec3::ZERO,
                SymMat3::from_diagonal(Vec3::splat(0.025)),
            )
            .unwrap();
            let frame = JointFrame3d {
                local_anchor_a: if i == 0 { Vec3::ZERO } else { -Vec3::Y * 0.5 },
                local_anchor_b: Vec3::Y * 0.5,
                ..Default::default()
            };
            let joint = match i {
                0 => JointDesc3d::revolute(prev, id, frame, None, None),
                1 => JointDesc3d::prismatic(prev, id, frame, Some((-0.4, 0.4)), None),
                _ => JointDesc3d::swing_twist(
                    prev,
                    id,
                    frame,
                    SwingTwistJoint3d::new(0.6, 0.5, -0.4, 0.4),
                ),
            };
            w.create_joint(joint).unwrap();
            links.push(id);
            prev = id;
        }
        w.set_body_velocity(prev, Vec3::new(0.8, 0.0, 1.2), Vec3::Z)
            .unwrap();
        let energy = |w: &World3d| -> f32 {
            links
                .iter()
                .map(|&id| {
                    let (v, om) = w.body_velocity(id).unwrap();
                    0.5 * (v.length_squared() + 0.025 * om.length_squared())
                })
                .sum()
        };
        let e0 = energy(&w);
        let mut travel = [0.0_f32; 3];
        for tick in 0..180 {
            w.step(DT).unwrap();
            w.validate_invariants().unwrap();
            assert!(w.events().quarantined.is_empty());
            let mut anchor = Vec3::ZERO;
            let mut axis = Vec3::X;
            for (i, &link) in links.iter().enumerate() {
                let pose = w.body_transform(link).unwrap();
                let offset = pose.q.rotate(Vec3::Y * 0.5);
                let gap = pose.p + offset - anchor;
                // Only the slider permits separation along its parent's local X.
                let slide = if i == 1 {
                    baryx::math::clamp_f32(gap.dot(axis), -0.4, 0.4)
                } else {
                    0.0
                };
                let error = (gap - axis * slide).length();
                assert!(error < 0.01, "joint {i} tick {tick}: {error}");
                anchor = pose.p - offset;
                axis = pose.q.rotate(Vec3::X);
                travel[i] = max_f32(travel[i], (pose.p + Vec3::Y * (0.5 + i as f32)).length());
            }
            let e = energy(&w);
            assert!(
                e <= e0 * 1.01,
                "passive mechanism tick={tick}: e={e} initial={e0}"
            );
        }
        assert!(travel.iter().all(|&d| d > 0.05), "travel {travel:?}");
    }
}

// A reflection reverses angular handedness. Reflect local asymmetric geometry
// too, so each orientation is the proper rotation M R M, M = diag(-1, 1, 1).
#[test]
fn mirror_reflection_invariance_2d() {
    let _guard = crate::MEASURE.lock().unwrap();
    let build = |s: f32| {
        let mut w = World2d::try_with_config(
            GRAVITY_2D,
            SolverConfig {
                enable_sleeping: false,
                substeps: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut ramp = BodyDesc2d::static_at(Vec2::new(-2.0 * s, 0.0));
        ramp.rotation = Rot2::from_radians(-0.23 * s);
        let ramp = w.create_body(ramp).unwrap();
        w.attach_shape(
            ramp,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(3.0, 0.2)).unwrap())),
        )
        .unwrap();
        let polygon = |sign: f32| {
            Shape2d::Polygon(
                d2::ConvexPolygon2d::try_from_points(
                    &[
                        Vec2::new(-0.4 * sign, -0.2),
                        Vec2::new(0.3 * sign, -0.25),
                        Vec2::new(0.1 * sign, 0.5),
                    ],
                    0.0,
                )
                .unwrap(),
            )
        };
        let shapes = [
            Shape2d::Circle(Circle2d::try_new(0.35).unwrap()),
            Shape2d::Box(Box2d::try_new(Vec2::new(0.35, 0.25)).unwrap()),
            Shape2d::Capsule(d2::Capsule2d::try_vertical(0.4, 0.2).unwrap()),
            polygon(s),
            Shape2d::Scaled(
                d2::ScaledShape2d::try_new(polygon(1.0), Vec2::new(-1.2 * s, 0.9))
                    .unwrap()
                    .into(),
            ),
        ];
        let mut ids = Vec::new();
        for (i, shape) in shapes.into_iter().enumerate() {
            let x = -3.0 + 2.15 * i as f32;
            let mut d = BodyDesc2d::dynamic_at(Vec2::new(
                s * x,
                if i == 0 { 1.15 } else { 4.0 + i as f32 * 0.25 },
            ));
            d.rotation = Rot2::from_radians(s * 0.35);
            d.linear_velocity = Vec2::new(s * 0.6, -0.2);
            d.angular_velocity = -s * 0.7;
            let id = w.create_body(d).unwrap();
            w.attach_shape(id, ShapeDesc2d::new(shape)).unwrap();
            if i == 2 {
                let anchor = Vec2::Y * 0.9;
                let pivot = w.body_transform(id).unwrap().p + d.rotation.rotate(anchor);
                let pin = w.create_body(BodyDesc2d::static_at(pivot)).unwrap();
                w.create_joint(JointDesc2d::revolute(pin, id, Vec2::ZERO, anchor))
                    .unwrap();
            }
            ids.push(id);
        }
        (w, ids)
    };
    let (mut a, left) = build(1.0);
    let (mut b, right) = build(-1.0);
    let mirror = |v: Vec2| Vec2::new(-v.x, v.y);
    for tick in 0..45 {
        for world in [&mut a, &mut b] {
            world.step(DT).unwrap();
            world.validate_invariants().unwrap();
        }
        for (&i, &j) in left.iter().zip(&right) {
            let p = a.body_transform(i).unwrap();
            let r = b.body_transform(j).unwrap();
            let (v, w) = a.body_velocity(i).unwrap();
            let (u, z) = b.body_velocity(j).unwrap();
            let dp = (mirror(p.p) - r.p).length();
            let dv = (mirror(v) - u).length();
            let dw = abs_f32(w + z);
            let dq = (mirror(-p.q.rotate(Vec2::X)) - r.q.rotate(Vec2::X)).length();
            assert!(
                dp < 0.002 && dv < 0.005 && dw < 0.01 && dq < 0.002,
                "2D reflection tick={tick} body={i:?} dp={dp} dv={dv} dw={dw} dq={dq}"
            );
        }
    }
    assert!(
        a.body_velocity(left[0]).unwrap().0.y > -1.0,
        "circle missed ramp"
    );
}

#[test]
fn mirror_reflection_invariance_3d() {
    let _guard = crate::MEASURE.lock().unwrap();
    let build = |s: f32| {
        let mut w = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                enable_sleeping: false,
                substeps: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let mut ramp = BodyDesc3d::static_at(Vec3::new(-2.0 * s, 0.0, 0.0));
        ramp.rotation = Quat::from_axis_angle(Vec3::Z, -0.23 * s);
        let ramp = w.create_body(ramp).unwrap();
        w.attach_shape(ramp, box3(3.0, 0.2, 2.0)).unwrap();
        let hull = |sign: f32| {
            Shape3d::ConvexHull(
                d3::ConvexHull3d::try_from_points(
                    &[
                        Vec3::X * (sign * 0.5),
                        Vec3::Y * 0.4,
                        Vec3::Z * 0.3,
                        Vec3::new(-sign * 0.3, -0.2, -0.3),
                    ],
                    0.0,
                )
                .unwrap()
                .into(),
            )
        };
        let shapes = [
            sphere3(0.35).shape,
            box3(0.35, 0.25, 0.3).shape,
            Shape3d::Capsule(Capsule3d::try_vertical(0.4, 0.2).unwrap()),
            hull(s),
            Shape3d::Scaled(
                d3::ScaledShape3d::try_new(hull(1.0), Vec3::new(-1.2 * s, 0.9, 1.1))
                    .unwrap()
                    .into(),
            ),
            sphere3(0.25).shape,
        ];
        let mut ids = Vec::new();
        for (i, shape) in shapes.into_iter().enumerate() {
            let x = -3.0 + 2.15 * i as f32;
            let mut d = BodyDesc3d::dynamic_at(Vec3::new(
                s * x,
                if i == 0 { 1.15 } else { 4.0 + i as f32 * 0.25 },
                0.3 + i as f32 * 0.2,
            ));
            d.rotation = Quat::from_axis_angle(Vec3::X, 0.35);
            d.linear_velocity = Vec3::new(s * 0.6, -0.2, 0.3);
            d.angular_velocity = Vec3::new(0.45, -0.7 * s, 0.35 * s);
            let id = w.create_body(d).unwrap();
            w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
            if matches!(i, 2 | 5) {
                let anchor = Vec3::Y * 0.9;
                let pivot = w.body_transform(id).unwrap().p + d.rotation.rotate(anchor);
                let pin = w.create_body(BodyDesc3d::static_at(pivot)).unwrap();
                let frame = JointFrame3d {
                    local_anchor_b: anchor,
                    ..Default::default()
                };
                w.create_joint(if i == 2 {
                    JointDesc3d::revolute(pin, id, frame, None, None)
                } else {
                    JointDesc3d::spherical(pin, id, frame)
                })
                .unwrap();
            }
            ids.push(id);
        }
        (w, ids)
    };
    let (mut a, left) = build(1.0);
    let (mut b, right) = build(-1.0);
    let mirror = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
    for tick in 0..45 {
        for world in [&mut a, &mut b] {
            world.step(DT).unwrap();
            world.validate_invariants().unwrap();
        }
        for (&i, &j) in left.iter().zip(&right) {
            let p = a.body_transform(i).unwrap();
            let r = b.body_transform(j).unwrap();
            let (v, w) = a.body_velocity(i).unwrap();
            let (u, z) = b.body_velocity(j).unwrap();
            let dp = (mirror(p.p) - r.p).length();
            let dv = (mirror(v) - u).length();
            let dw = (-mirror(w) - z).length();
            let q = Quat {
                y: -p.q.y,
                z: -p.q.z,
                ..p.q
            };
            let dot = abs_f32(q.dot(r.q));
            assert!(
                dp < 0.002 && dv < 0.005 && dw < 0.01 && dot > 0.999995,
                "3D reflection tick={tick} body={i:?} dp={dp} dv={dv} dw={dw} dot={dot}"
            );
        }
    }
    assert!(
        a.body_velocity(left[0]).unwrap().0.y > -1.0,
        "sphere missed ramp"
    );
}

// The two tilings share a surface at x=16. Ghost triangles affect adjacency only.
fn terrain_world(split: bool, voxel: bool) -> World3d {
    let mut w = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            enable_sleeping: false,
            substeps: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let width = if split { 16 } else { 32 };
    for x in (0..32).step_by(width) {
        let shape = if voxel {
            let dims = [width as u32, 4, 16];
            let halo = split.then(|| {
                let mut halo = d3::VoxelBoundaryHalo3d::try_empty(dims).unwrap();
                let face = if x == 0 { 1 } else { 0 };
                for y in 0..4 {
                    for z in 0..16 {
                        halo.set_face_solid(face, y, z, true).unwrap();
                    }
                }
                halo
            });
            let grid = d3::VoxelGrid3d::try_new_with_boundary_halo(
                dims,
                Vec3::ONE,
                vec![0xff; width * 4 * 16 / 8],
                None,
                halo,
            )
            .unwrap();
            Shape3d::Voxels(grid.into())
        } else {
            let edge = |dx: f32| {
                let y = 4.0 + (16.0 - x as f32 - dx) / 16.0;
                [Vec3::new(dx, y, 0.0), Vec3::new(dx, y, 16.0)]
            };
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            for i in 0..=width / 4 {
                vertices.extend(edge((i * 4) as f32));
                if i > 0 {
                    let k = (2 * i - 2) as u32;
                    indices.extend([[k, k + 1, k + 2], [k + 2, k + 1, k + 3]]);
                }
            }
            let ghosts = if split {
                let start = if x == 0 { 16.0 } else { -4.0 };
                let [a, b] = edge(start);
                let [c, d] = edge(start + 4.0);
                vec![[a, b, c], [c, b, d]]
            } else {
                Vec::new()
            };
            Shape3d::TriMesh(
                d3::TriMesh3d::try_new_with_ghost_halo(vertices, indices, ghosts)
                    .unwrap()
                    .into(),
            )
        };
        let id = w
            .create_body(BodyDesc3d::static_at(Vec3::X * x as f32))
            .unwrap();
        w.attach_shape(id, ShapeDesc3d::new(shape)).unwrap();
    }
    w.sync_queries().unwrap();
    w.validate_invariants().unwrap();
    w
}

fn check_terrain_split(voxel: bool) {
    let mut whole = terrain_world(false, voxel);
    let mut split = terrain_world(true, voxel);
    let slope = if voxel { 0.0 } else { 1.0 / 16.0 };
    let normal = Vec3::new(slope, 1.0, 0.0).normalize_or_zero();
    let tangent = Vec3::new(1.0, -slope, 0.0).normalize_or_zero();
    let probe = sphere3(0.2).shape;
    for sample in -8..=8 {
        let x = 16.0 + sample as f32 / 8.0;
        let origin = Vec3::new(x, 6.0, 7.25);
        let query = |w: &World3d| {
            let ray = w
                .cast_ray(
                    d3::Ray3d {
                        origin,
                        dir: -Vec3::Y,
                        max_t: 4.0,
                    },
                    d3::QueryFilter3d::ALL,
                )
                .unwrap()
                .unwrap();
            // Move obliquely through the seam as well as sampling it vertically.
            let cast = w
                .cast_shape(
                    &probe,
                    BodyPose3d::new(origin - Vec3::X, Quat::IDENTITY),
                    Vec3::new(2.0, -4.0, 0.0),
                    d3::QueryFilter3d::ALL,
                )
                .unwrap()
                .unwrap();
            (ray, cast)
        };
        let (r, c) = query(&whole);
        let (s, d) = query(&split);
        assert!(
            abs_f64(r.t - s.t) < 1e-4
                && abs_f64(r.t - f64::from(2.0 + (x - 16.0) * slope)) < 1e-4
                && (r.normal - normal).length() < 1e-4
                && (r.normal - s.normal).length() < 1e-4,
            "ray voxel={voxel} x={x}: {r:?} {s:?}"
        );
        assert!(
            abs_f32(c.fraction - d.fraction) < 0.0005
                && (c.witness_target - d.witness_target).length() < 0.003
                && (c.contact_normal - d.contact_normal).length() < 0.005
                && c.contact_normal.dot(normal) > 0.999,
            "sweep voxel={voxel} x={x}: {c:?} {d:?}"
        );
    }
    let spawn = |w: &mut World3d| {
        let mut ids = Vec::new();
        for ball in [false, true] {
            if ball && !voxel {
                continue;
            }
            let start =
                Vec3::new(13.0, 4.0 + 3.0 * slope, if ball { 10.25 } else { 6.25 }) + normal * 0.5;
            let mut desc = BodyDesc3d::dynamic_at(start);
            desc.linear_velocity = tangent * 8.0;
            desc.linear_damping = 0.0;
            desc.angular_damping = 0.0;
            desc.fixed_rotation = !ball;
            // Shortest rotation from Y to the surface normal.
            desc.rotation = Quat {
                x: 0.0,
                y: 0.0,
                z: -normal.x,
                w: 1.0 + normal.y,
            }
            .normalize();
            let shape = if ball {
                desc.angular_velocity = -Vec3::Z * 16.0;
                sphere3(0.5)
            } else {
                let mut shape = box3(0.5, 0.5, 0.5);
                shape.friction = 0.0;
                shape
            };
            let id = w.create_body(desc).unwrap();
            w.attach_shape(id, shape).unwrap();
            ids.push(id);
        }
        ids
    };
    let a = spawn(&mut whole);
    let b = spawn(&mut split);
    for tick in 0..45 {
        for w in [&mut whole, &mut split] {
            w.step(DT).unwrap();
            w.validate_invariants().unwrap();
        }
        for (&i, &j) in a.iter().zip(&b) {
            let p = whole.body_transform(i).unwrap();
            let q = split.body_transform(j).unwrap();
            let (v, om) = whole.body_velocity(i).unwrap();
            let (u, z) = split.body_velocity(j).unwrap();
            assert!(
                (p.p - q.p).length() < 0.01
                    && (v - u).length() < 0.03
                    && (om - z).length() < 0.05
                    && abs_f32(p.q.dot(q.q)) > 0.9999,
                "split voxel={voxel} tick={tick} body={i:?} p={p:?}/{q:?} v={v:?}/{u:?} w={om:?}/{z:?}"
            );
            assert!(
                u.dot(tangent) > 7.9 && abs_f32(u.dot(normal)) < 0.05,
                "snag voxel={voxel} tick={tick} body={j:?} p={q:?} v={u:?}"
            );
        }
    }
    for id in b {
        assert!(split.body_transform(id).unwrap().p.x > 18.0);
    }
}

#[test]
fn voxel_chunk_split_invariance() {
    let _guard = crate::MEASURE.lock().unwrap();
    check_terrain_split(true);
}

#[test]
fn trimesh_chunk_split_invariance() {
    let _guard = crate::MEASURE.lock().unwrap();
    check_terrain_split(false);
}
