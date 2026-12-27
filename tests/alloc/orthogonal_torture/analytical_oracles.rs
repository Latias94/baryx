//! Module B: Textbook Analytical Mechanics Golden Oracles.
//!
//! 1. Critical static & kinetic friction angle `theta_c = atan(mu)` across 2D & 3D shapes.
//! 2. Dzhanibekov / Tennis Racket intermediate-axis flip with `|L|` and `T` conservation.
//! 3. Hooke spring natural frequency `omega = sqrt(k/m)` across 2D & 3D `Distance`/`Prismatic`.
//! 4. 1000:1 heavy-light elastic momentum & restitution transfer across 2D & 3D.
//! 5. Archimedes metacentric restoring torque on a tilted floating wooden pontoon.

use std::f32::consts::PI;
use std::sync::Arc;

use baryx::core::solver_sets::SolverConfig;
use baryx::d2::{
    BodyDesc2d, Box2d, Circle2d, ConvexPolygon2d, JointDesc2d, JointKind2d, Rot2, Shape2d,
    ShapeDesc2d, Vec2, World2d,
};
use baryx::d3::{
    BodyDesc3d, Box3d, BuoyancySurface3d, ConvexHull3d, Cylinder3d, JointDesc3d, JointFrame3d,
    Quat, Shape3d, ShapeDesc3d, Sphere3d, SymMat3, Vec3, World3d,
};
use baryx::math::{Mat3, abs_f32, atan, max_f32, sin_cos};

use super::{DT, GRAVITY_2D, GRAVITY_3D};

// ----------------------------------------------------------------------------
// 1. Critical Static & Kinetic Friction Angle theta_c = atan(mu) (2D & 3D)
// ----------------------------------------------------------------------------

#[test]
fn critical_static_and_kinetic_friction_angle_2d_and_3d() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mu = 0.5_f32;
    let theta_c = atan(mu); // ~26.565 deg
    let theta_static = theta_c - 2.0_f32.to_radians();
    let theta_slide = theta_c + 5.0_f32.to_radians();
    let (s_sl, c_sl) = sin_cos(theta_slide);
    let exact_acc = 9.81 * (s_sl - mu * c_sl);

    // --- 2D: Box, ConvexPolygon (flat-bottom hexagon), fixed-rotation Circle ---
    let hex_pts: Vec<Vec2> = (0..6)
        .map(|i| {
            let (s, c) = sin_cos((i as f32) * (PI / 3.0));
            Vec2::new(c * 0.35, s * 0.25)
        })
        .collect();
    let hex_half_h = 0.25 * sin_cos(PI / 3.0).0;
    let shapes_2d: [(&str, Shape2d, f32, bool); 3] = [
        (
            "Box2d",
            Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.2)).unwrap()),
            0.2,
            false,
        ),
        (
            "ConvexPolygon2d",
            Shape2d::Polygon(ConvexPolygon2d::try_from_points(&hex_pts, 0.0).unwrap()),
            hex_half_h,
            false,
        ),
        (
            "Circle2d_locked",
            Shape2d::Circle(Circle2d::try_new(0.25).unwrap()),
            0.25,
            true,
        ),
    ];

    for (name, shape, half_h, fixed_rot) in &shapes_2d {
        // Static regime: theta_c - 2 deg -> stays stationary.
        {
            let mut w = World2d::try_with_config(
                GRAVITY_2D,
                SolverConfig {
                    enable_sleeping: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let q = Rot2::from_radians(-theta_static);
            let mut rd = BodyDesc2d::static_at(Vec2::ZERO);
            rd.rotation = q;
            let ramp = w.create_body(rd).unwrap();
            let mut rsd =
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(15.0, 0.25)).unwrap()));
            rsd.friction = mu;
            w.attach_shape(ramp, rsd).unwrap();

            let start = q.rotate(Vec2::new(0.0, 0.25 + *half_h));
            let mut bd = BodyDesc2d::dynamic_at(start);
            bd.rotation = q;
            bd.fixed_rotation = *fixed_rot;
            let body = w.create_body(bd).unwrap();
            let mut bsd = ShapeDesc2d::new(shape.clone());
            bsd.friction = mu;
            w.attach_shape(body, bsd).unwrap();

            for _ in 0..60 {
                w.step_default(DT).unwrap();
            }
            let down = q.rotate(Vec2::X);
            let slide = (w.body_transform(body).unwrap().p - start).dot(down);
            assert!(
                abs_f32(slide) < 0.015,
                "2D {name} slipped below critical angle atan(mu)-2 deg: slide={slide}"
            );
        }

        // Kinetic regime: theta_c + 5 deg -> exact a = g * (sin - mu * cos) within < 2%.
        {
            let mut w = World2d::try_with_config(
                GRAVITY_2D,
                SolverConfig {
                    enable_sleeping: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let q = Rot2::from_radians(-theta_slide);
            let mut rd = BodyDesc2d::static_at(Vec2::ZERO);
            rd.rotation = q;
            let ramp = w.create_body(rd).unwrap();
            let mut rsd =
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(20.0, 0.25)).unwrap()));
            rsd.friction = mu;
            w.attach_shape(ramp, rsd).unwrap();

            let start = q.rotate(Vec2::new(0.0, 0.25 + *half_h));
            let mut bd = BodyDesc2d::dynamic_at(start);
            bd.rotation = q;
            bd.fixed_rotation = *fixed_rot;
            let body = w.create_body(bd).unwrap();
            let mut bsd = ShapeDesc2d::new(shape.clone());
            bsd.friction = mu;
            w.attach_shape(body, bsd).unwrap();

            let down = q.rotate(Vec2::X);
            let mut v1 = 0.0_f32;
            for tick in 1..=60 {
                w.step_default(DT).unwrap();
                if tick == 15 {
                    v1 = w.body_velocity(body).unwrap().0.dot(down);
                }
            }
            let v2 = w.body_velocity(body).unwrap().0.dot(down);
            let meas_acc = (v2 - v1) / (45.0 * DT);
            let rel_err = abs_f32(meas_acc - exact_acc) / exact_acc;
            assert!(
                rel_err < 0.02,
                "2D {name} kinetic friction acc error {:.2}%: got={meas_acc} exact={exact_acc}",
                rel_err * 100.0
            );
        }
    }

    // --- 3D: Box, Cylinder, ConvexHull (prism), fixed-rotation Sphere ---
    let mut prism_pts = Vec::new();
    for y in [-0.2_f32, 0.2] {
        for i in 0..8 {
            let (s, c) = sin_cos((i as f32) * (PI / 4.0));
            prism_pts.push(Vec3::new(c * 0.35, y, s * 0.35));
        }
    }
    let hull = Arc::new(ConvexHull3d::try_from_points(&prism_pts, 0.0).unwrap());
    let shapes_3d: [(&str, Shape3d, f32, bool); 4] = [
        (
            "Box3d",
            Shape3d::Box(Box3d::try_new(Vec3::new(0.4, 0.2, 0.4)).unwrap()),
            0.2,
            false,
        ),
        (
            "Cylinder3d",
            Shape3d::Cylinder(Cylinder3d::try_new(0.2, 0.35).unwrap()),
            0.2,
            false,
        ),
        ("ConvexHull3d", Shape3d::ConvexHull(hull), 0.2, false),
        (
            "Sphere3d_locked",
            Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()),
            0.25,
            true,
        ),
    ];

    for (name, shape, half_h, fixed_rot) in &shapes_3d {
        // Static regime: theta_c - 2 deg.
        {
            let mut w = World3d::try_with_config(
                GRAVITY_3D,
                SolverConfig {
                    enable_sleeping: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let q = Quat::from_axis_angle(Vec3::Z, -theta_static);
            let mut rd = BodyDesc3d::static_at(Vec3::ZERO);
            rd.rotation = q;
            let ramp = w.create_body(rd).unwrap();
            let mut rsd = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(15.0, 0.25, 4.0)).unwrap(),
            ));
            rsd.friction = mu;
            w.attach_shape(ramp, rsd).unwrap();

            let start = q.rotate(Vec3::new(0.0, 0.25 + *half_h, 0.0));
            let mut bd = BodyDesc3d::dynamic_at(start);
            bd.rotation = q;
            bd.fixed_rotation = *fixed_rot;
            let body = w.create_body(bd).unwrap();
            let mut bsd = ShapeDesc3d::new(shape.clone());
            bsd.friction = mu;
            w.attach_shape(body, bsd).unwrap();

            for _ in 0..60 {
                w.step(DT).unwrap();
            }
            let down = q.rotate(Vec3::X);
            let slide = (w.body_transform(body).unwrap().p - start).dot(down);
            assert!(
                abs_f32(slide) < 0.015,
                "3D {name} slipped below critical angle atan(mu)-2 deg: slide={slide}"
            );
        }

        // Kinetic regime: theta_c + 5 deg.
        {
            let mut w = World3d::try_with_config(
                GRAVITY_3D,
                SolverConfig {
                    enable_sleeping: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let q = Quat::from_axis_angle(Vec3::Z, -theta_slide);
            let mut rd = BodyDesc3d::static_at(Vec3::ZERO);
            rd.rotation = q;
            let ramp = w.create_body(rd).unwrap();
            let mut rsd = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(20.0, 0.25, 4.0)).unwrap(),
            ));
            rsd.friction = mu;
            w.attach_shape(ramp, rsd).unwrap();

            let start = q.rotate(Vec3::new(0.0, 0.25 + *half_h, 0.0));
            let mut bd = BodyDesc3d::dynamic_at(start);
            bd.rotation = q;
            bd.fixed_rotation = *fixed_rot;
            let body = w.create_body(bd).unwrap();
            let mut bsd = ShapeDesc3d::new(shape.clone());
            bsd.friction = mu;
            w.attach_shape(body, bsd).unwrap();

            let down = q.rotate(Vec3::X);
            let mut v1 = 0.0_f32;
            for tick in 1..=60 {
                w.step(DT).unwrap();
                if tick == 15 {
                    v1 = w.body_velocity(body).unwrap().0.dot(down);
                }
            }
            let v2 = w.body_velocity(body).unwrap().0.dot(down);
            let meas_acc = (v2 - v1) / (45.0 * DT);
            let rel_err = abs_f32(meas_acc - exact_acc) / exact_acc;
            assert!(
                rel_err < 0.02,
                "3D {name} kinetic friction acc error {:.2}%: got={meas_acc} exact={exact_acc}",
                rel_err * 100.0
            );
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Dzhanibekov / Tennis Racket Intermediate-Axis Flip
// ----------------------------------------------------------------------------

#[test]
fn dzhanibekov_tennis_racket_intermediate_axis_flip() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            substeps: 8,
            ..Default::default()
        },
    )
    .unwrap();

    // Box(0.6, 0.3, 0.1): I_x ∝ 0.09+0.01=0.10 < I_y ∝ 0.36+0.01=0.37 < I_z ∝ 0.36+0.09=0.45.
    // Intermediate principal axis is local Y!
    let shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.6, 0.3, 0.1)).unwrap());
    let mp = shape.try_mass_properties(1.0).unwrap();
    assert!(mp.inertia.xx < mp.inertia.yy && mp.inertia.yy < mp.inertia.zz);

    let mut bd = BodyDesc3d::dynamic_at(Vec3::ZERO);
    bd.angular_velocity = Vec3::new(0.05, 18.0, 0.0);
    let body = world.create_body(bd).unwrap();
    world.attach_shape(body, ShapeDesc3d::new(shape)).unwrap();

    let l0 = mp.inertia.mul_vec3(bd.angular_velocity);
    let l0_mag = l0.length();
    let t0 = 0.5 * bd.angular_velocity.dot(l0);

    let mut flips = 0usize;
    let mut prev_sign = 1.0_f32;
    let mut max_l_err = 0.0_f32;
    let mut max_t_err = 0.0_f32;

    for _ in 0..600 {
        world.step(DT).unwrap();
        let q = world.body_transform(body).unwrap().q;
        let (_, w) = world.body_velocity(body).unwrap();
        let w_local = q.inv_rotate(w);
        if w_local.y * prev_sign < -10.0 {
            flips += 1;
            prev_sign = -prev_sign;
        }
        let i_world = SymMat3::rotate_sym(Mat3::from_quat(q), mp.inertia);
        let l = i_world.mul_vec3(w);
        let t = 0.5 * w.dot(l);
        max_l_err = max_f32(max_l_err, (l - l0).length() / l0_mag);
        max_t_err = max_f32(max_t_err, abs_f32(t - t0) / t0);
    }

    assert!(
        flips >= 2,
        "Dzhanibekov intermediate-axis flip failed to occur periodically: flips={flips}"
    );
    assert!(
        max_l_err < 0.025,
        "Angular momentum |L| drifted during Dzhanibekov flip: max_rel_err={max_l_err}"
    );
    assert!(
        max_t_err < 0.04,
        "Rotational kinetic energy T drifted during Dzhanibekov flip: max_rel_err={max_t_err}"
    );
}

// ----------------------------------------------------------------------------
// 3. Hooke Spring Natural Frequency omega = sqrt(k/m) (2D & 3D, Distance & Prismatic)
// ----------------------------------------------------------------------------

#[test]
fn hooke_spring_natural_frequency_2d_and_3d() {
    let _guard = crate::MEASURE.lock().unwrap();
    let hz = 1.0_f32;
    let omega = 2.0 * PI * hz;
    let expected_period = 1.0 / hz;
    let x0 = 0.5_f32;

    // 2D Distance & Prismatic undamped springs (substeps = 8 keeps implicit-Euler decay small).
    for use_prismatic in [false, true] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                substeps: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let anc = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let rest_x = if use_prismatic { 0.0 } else { 1.0 };
        let bob = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(rest_x + x0, 0.0)))
            .unwrap();
        w.attach_shape(
            bob,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap())),
        )
        .unwrap();
        w.set_body_mass_properties(bob, 1.0, Vec2::ZERO, 1.0)
            .unwrap();
        let mut jd = JointDesc2d::distance(anc, bob, Vec2::ZERO, Vec2::ZERO, rest_x);
        if use_prismatic {
            jd.kind = JointKind2d::Prismatic {
                local_anchor_a: Vec2::ZERO,
                local_anchor_b: Vec2::ZERO,
                local_axis_a: Vec2::X,
                reference_angle: 0.0,
                enable_limit: true,
                lower_translation: 0.0,
                upper_translation: 0.0,
                enable_motor: false,
                motor_speed: 0.0,
                max_motor_force: 0.0,
            };
        }
        jd.hertz = hz;
        jd.damping_ratio = 0.0;
        w.create_joint(jd).unwrap();

        let mut crossings = Vec::new();
        let mut prev_x = x0;
        let mut peak_v = 0.0_f32;
        let mut second_cycle_peak = 0.0_f32;
        for step in 1..=150 {
            w.step_default(DT).unwrap();
            let dx = w.body_transform(bob).unwrap().p.x - rest_x;
            let vx = abs_f32(w.body_velocity(bob).unwrap().0.x);
            peak_v = max_f32(peak_v, vx);
            if (prev_x > 0.0 && dx <= 0.0) || (prev_x < 0.0 && dx >= 0.0) {
                let frac = abs_f32(prev_x) / abs_f32(prev_x - dx);
                crossings.push(((step - 1) as f32 + frac) * DT);
            }
            if (45..=90).contains(&step) {
                second_cycle_peak = max_f32(second_cycle_peak, abs_f32(dx));
            }
            prev_x = dx;
        }
        assert!(
            crossings.len() >= 4,
            "2D spring (prismatic={use_prismatic}) stopped oscillating: crossings={crossings:?}"
        );
        let meas_period = crossings[2] - crossings[0];
        assert!(
            abs_f32(meas_period - expected_period) / expected_period < 0.04,
            "2D spring period mismatch (prismatic={use_prismatic}): got={meas_period} expected={expected_period}"
        );
        assert!(
            abs_f32(peak_v - omega * x0) / (omega * x0) < 0.08,
            "2D spring peak velocity mismatch (prismatic={use_prismatic}): peak_v={peak_v} expected={}",
            omega * x0
        );
        assert!(
            second_cycle_peak >= x0 * 0.80,
            "2D undamped spring lost excessive amplitude (prismatic={use_prismatic}): second_cycle_peak={second_cycle_peak}"
        );
    }

    // 3D Distance & Prismatic undamped springs.
    for use_prismatic in [false, true] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                substeps: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let anc = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let rest_x = if use_prismatic { 0.0 } else { 1.0 };
        let bob = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(rest_x + x0, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(
            bob,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
        )
        .unwrap();
        w.set_body_mass_properties(bob, 1.0, Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();
        let mut jd = if use_prismatic {
            JointDesc3d::prismatic(anc, bob, JointFrame3d::default(), Some((0.0, 0.0)), None)
        } else {
            JointDesc3d::distance(anc, bob, JointFrame3d::default(), rest_x, rest_x)
        };
        jd.hertz = hz;
        jd.zeta = 0.0;
        w.create_joint(jd).unwrap();

        let mut crossings = Vec::new();
        let mut prev_x = x0;
        let mut peak_v = 0.0_f32;
        let mut second_cycle_peak = 0.0_f32;
        for step in 1..=150 {
            w.step(DT).unwrap();
            let dx = w.body_transform(bob).unwrap().p.x - rest_x;
            let vx = abs_f32(w.body_velocity(bob).unwrap().0.x);
            peak_v = max_f32(peak_v, vx);
            if (prev_x > 0.0 && dx <= 0.0) || (prev_x < 0.0 && dx >= 0.0) {
                let frac = abs_f32(prev_x) / abs_f32(prev_x - dx);
                crossings.push(((step - 1) as f32 + frac) * DT);
            }
            if (45..=90).contains(&step) {
                second_cycle_peak = max_f32(second_cycle_peak, abs_f32(dx));
            }
            prev_x = dx;
        }
        assert!(
            crossings.len() >= 4,
            "3D spring (prismatic={use_prismatic}) stopped oscillating: crossings={crossings:?}"
        );
        let meas_period = crossings[2] - crossings[0];
        assert!(
            abs_f32(meas_period - expected_period) / expected_period < 0.04,
            "3D spring period mismatch (prismatic={use_prismatic}): got={meas_period} expected={expected_period}"
        );
        assert!(
            abs_f32(peak_v - omega * x0) / (omega * x0) < 0.08,
            "3D spring peak velocity mismatch (prismatic={use_prismatic}): peak_v={peak_v} expected={}",
            omega * x0
        );
        assert!(
            second_cycle_peak >= x0 * 0.80,
            "3D undamped spring lost excessive amplitude (prismatic={use_prismatic}): second_cycle_peak={second_cycle_peak}"
        );
    }
}

// ----------------------------------------------------------------------------
// 4. 1000:1 Heavy-Light Elastic Momentum & Restitution Transfer (2D & 3D)
// ----------------------------------------------------------------------------

#[test]
fn heavy_light_1000_to_1_elastic_momentum_transfer_2d_and_3d() {
    let _guard = crate::MEASURE.lock().unwrap();
    let m_heavy = 1000.0_f32;
    let m_light = 1.0_f32;
    let v0 = 2.0_f32;
    let expected_v_light = (2.0 * m_heavy / (m_heavy + m_light)) * v0; // 3.996004
    let expected_v_heavy = ((m_heavy - m_light) / (m_heavy + m_light)) * v0; // 1.996004
    let p0 = m_heavy * v0;
    let ke0 = 0.5 * m_heavy * v0 * v0;

    // 2D 1000:1 head-on elastic impact.
    {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                enable_sleeping: false,
                restitution_threshold: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dh = BodyDesc2d::dynamic_at(Vec2::new(-1.05, 0.0));
        dh.linear_velocity = Vec2::new(v0, 0.0);
        let heavy = w.create_body(dh).unwrap();
        let light = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(1.05, 0.0)))
            .unwrap();
        let mut sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        sd.friction = 0.0;
        sd.restitution = 1.0;
        w.attach_shape(heavy, sd.clone()).unwrap();
        w.attach_shape(light, sd).unwrap();
        w.set_body_mass_properties(heavy, m_heavy, Vec2::ZERO, m_heavy * 0.125)
            .unwrap();
        w.set_body_mass_properties(light, m_light, Vec2::ZERO, m_light * 0.125)
            .unwrap();

        for _ in 0..35 {
            w.step_default(DT).unwrap();
        }
        let vh = w.body_velocity(heavy).unwrap().0.x;
        let vl = w.body_velocity(light).unwrap().0.x;
        let p1 = m_heavy * vh + m_light * vl;
        let ke1 = 0.5 * m_heavy * vh * vh + 0.5 * m_light * vl * vl;
        assert!(
            abs_f32(vl - expected_v_light) / expected_v_light < 0.02,
            "2D 1000:1 light velocity mismatch: got={vl} expected={expected_v_light}"
        );
        assert!(
            abs_f32(vh - expected_v_heavy) / expected_v_heavy < 0.01,
            "2D 1000:1 heavy velocity mismatch: got={vh} expected={expected_v_heavy}"
        );
        assert!(abs_f32(p1 - p0) / p0 < 0.005 && abs_f32(ke1 - ke0) / ke0 < 0.02);
    }

    // 3D 1000:1 head-on elastic impact.
    {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                restitution_threshold: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let mut dh = BodyDesc3d::dynamic_at(Vec3::new(-1.05, 0.0, 0.0));
        dh.linear_velocity = Vec3::new(v0, 0.0, 0.0);
        let heavy = w.create_body(dh).unwrap();
        let light = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.05, 0.0, 0.0)))
            .unwrap();
        let mut sd = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        sd.friction = 0.0;
        sd.restitution = 1.0;
        w.attach_shape(heavy, sd.clone()).unwrap();
        w.attach_shape(light, sd).unwrap();
        w.set_body_mass_properties(
            heavy,
            m_heavy,
            Vec3::ZERO,
            SymMat3::from_diagonal(Vec3::splat(m_heavy * 0.1)),
        )
        .unwrap();
        w.set_body_mass_properties(
            light,
            m_light,
            Vec3::ZERO,
            SymMat3::from_diagonal(Vec3::splat(m_light * 0.1)),
        )
        .unwrap();

        for _ in 0..35 {
            w.step(DT).unwrap();
        }
        let vh = w.body_velocity(heavy).unwrap().0.x;
        let vl = w.body_velocity(light).unwrap().0.x;
        let p1 = m_heavy * vh + m_light * vl;
        let ke1 = 0.5 * m_heavy * vh * vh + 0.5 * m_light * vl * vl;
        assert!(
            abs_f32(vl - expected_v_light) / expected_v_light < 0.02,
            "3D 1000:1 light velocity mismatch: got={vl} expected={expected_v_light}"
        );
        assert!(
            abs_f32(vh - expected_v_heavy) / expected_v_heavy < 0.01,
            "3D 1000:1 heavy velocity mismatch: got={vh} expected={expected_v_heavy}"
        );
        assert!(abs_f32(p1 - p0) / p0 < 0.005 && abs_f32(ke1 - ke0) / ke0 < 0.02);
    }
}

// ----------------------------------------------------------------------------
// 5. Archimedes Metacentric Restoring Torque (Tilted Floating Wooden Block)
// ----------------------------------------------------------------------------

#[test]
fn archimedes_metacentric_restoring_torque_3d() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();

    // Wide wooden pontoon (2.0 x 0.8 x 2.0 m, density = 500 kg/m^3 -> 50% submerged at y = 0).
    // Metacentric height BM = I_area / V_sub = (2 * 2^3 / 12) / (2 * 0.4 * 2) = 0.833 m > BG = 0.2 m,
    // so it is hydrostatically stable and must right itself cleanly from a 25 deg roll!
    let mut bd = BodyDesc3d::dynamic_at(Vec3::ZERO);
    bd.rotation = Quat::from_axis_angle(Vec3::Z, 25.0_f32.to_radians());
    let pontoon = world.create_body(bd).unwrap();
    let mut sd = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(1.0, 0.4, 1.0)).unwrap(),
    ));
    sd.density = 500.0;
    world.attach_shape(pontoon, sd).unwrap();

    let mut water = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.0).unwrap();
    water.linear_drag = 1.4;
    water.angular_drag = 1.2;

    for _ in 0..360 {
        world.apply_buoyancy_impulse(pontoon, &water, DT).unwrap();
        world.step(DT).unwrap();
    }

    let tf = world.body_transform(pontoon).unwrap();
    let (v, w) = world.body_velocity(pontoon).unwrap();
    let up = tf.q.rotate(Vec3::Y);
    let tilt_cos = up.dot(Vec3::Y);
    assert!(
        tilt_cos > 0.999,
        "Archimedes metacentric restoring torque failed to right pontoon: up={up:?} cos={tilt_cos}"
    );
    assert!(
        abs_f32(tf.p.y) < 0.03,
        "Archimedes equilibrium depth mismatch (expected 50% submerged at y=0): y={}",
        tf.p.y
    );
    assert!(
        v.length() < 0.08 && w.length() < 0.1,
        "Pontoon failed to damp around hydrostatic equilibrium: v={v:?} w={w:?}"
    );
}
