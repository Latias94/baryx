//! Full 6-layer parity verification suite for `baryx-geom3d` and `baryx-3d`.
//!
//! Covers:
//! 1. Analytical oracles (`ContactHitEvent` + `hit_event_speed_threshold`, `explode_3d` symmetry &
//!    occlusion, `PathConstraint3d` 600-tick closed loop + modes/limits/breakage, `TaperedCylinder3d`,
//!    `OffsetCenterOfMassShape3d` roly-poly self-righting, `EmptyShape3d`, 5-ball 3D Newton's cradle
//!    `enable_restitution_propagation`, dynamic `HeightField3d`/`VoxelGrid3d` hot-update excavation,
//!    `enable_dynamic_ccd`, `CoefficientCombineRule` + custom combiners, and Pull-Model step parity).
//! 2. Determinism & invariance (`SimdMode::{Scalar4, Wide4, Auto}` × `1..=16` workers).
//! 3. Far-origin `World3dF64` parity at `(50_000, 0, -50_000)` + `shift_origin`.
//! 4. Rollback replay 0-bit parity + `BARYXWLD` binary roundtrip + `diff_world_state_3d`.

use ::core::f32::consts::{FRAC_PI_2, PI};
use baryx_3d::prelude::*;
use std::sync::Arc;

const DT: f32 = 1.0 / 60.0;

fn circular_hermite_loop(radius: f32) -> Arc<PathConstraintPathHermite3d> {
    let k = 4.0 * (2.0_f32.sqrt() - 1.0) * radius;
    Arc::new(
        PathConstraintPathHermite3d::try_new(
            vec![
                PathHermitePoint3d::new(
                    Vec3::new(radius, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, k),
                    Vec3::Y,
                ),
                PathHermitePoint3d::new(
                    Vec3::new(0.0, 0.0, radius),
                    Vec3::new(-k, 0.0, 0.0),
                    Vec3::Y,
                ),
                PathHermitePoint3d::new(
                    Vec3::new(-radius, 0.0, 0.0),
                    Vec3::new(0.0, 0.0, -k),
                    Vec3::Y,
                ),
                PathHermitePoint3d::new(
                    Vec3::new(0.0, 0.0, -radius),
                    Vec3::new(k, 0.0, 0.0),
                    Vec3::Y,
                ),
            ],
            true,
        )
        .unwrap(),
    )
}

#[test]
fn contact_hit_event_speed_threshold_analytical_oracle() {
    // 1. Free-falling sphere from h = 2.0 m onto static floor -> approach_speed within < 2% of sqrt(2gh).
    let cfg = SolverConfig {
        hit_event_speed_threshold: 0.5,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        )),
    )
    .unwrap();

    let h_drop = 2.0_f32;
    let radius = 0.5_f32;
    let ball = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, h_drop + radius, 0.0)))
        .unwrap();
    let mut ball_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(radius).unwrap()));
    ball_desc.enable_hit_events = true;
    w.attach_shape(ball, ball_desc).unwrap();

    let expected_v = (2.0 * 9.81 * h_drop).sqrt();
    let mut hit_speed = None;
    let mut hit_impulse = 0.0_f32;
    for _ in 0..90 {
        w.step(DT).unwrap();
        for ev in &w.events().contacts {
            if let ContactEventKind::Hit {
                approach_speed,
                normal_impulse,
            } = ev.kind
            {
                hit_speed = Some(approach_speed);
                hit_impulse = normal_impulse;
                break;
            }
        }
        if hit_speed.is_some() {
            break;
        }
    }
    let measured = hit_speed.expect("expected Hit event on impact");
    let rel_err = (measured - expected_v).abs() / expected_v;
    assert!(
        rel_err < 0.02,
        "approach_speed {measured} differed from sqrt(2gh)={expected_v} by {:.2}%",
        rel_err * 100.0
    );
    assert!(hit_impulse > 0.0, "expected positive normal impulse");

    // 2. Low-speed drop below hit_event_speed_threshold emits 0 Hit events.
    let low_cfg = SolverConfig {
        hit_event_speed_threshold: 2.5,
        ..Default::default()
    };
    let mut w_low = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), low_cfg).unwrap();
    let fl = w_low
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    w_low
        .attach_shape(
            fl,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
    let low_ball = w_low
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.1 + radius, 0.0)))
        .unwrap();
    let mut low_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(radius).unwrap()));
    low_desc.enable_hit_events = true;
    w_low.attach_shape(low_ball, low_desc).unwrap();
    let mut low_hits = 0usize;
    for _ in 0..60 {
        w_low.step(DT).unwrap();
        low_hits += w_low
            .events()
            .contacts
            .iter()
            .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
            .count();
    }
    assert_eq!(low_hits, 0, "low-speed drop below threshold emitted Hit");

    // 3. Resting stack emits 0 spurious Hit events.
    let rest_cfg = SolverConfig {
        hit_event_speed_threshold: 0.25,
        ..Default::default()
    };
    let mut w_rest = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), rest_cfg).unwrap();
    let rfl = w_rest
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    w_rest
        .attach_shape(
            rfl,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
    let mut box_desc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    box_desc.enable_hit_events = true;
    for k in 0..3 {
        let b = w_rest
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5 + k as f32, 0.0)))
            .unwrap();
        w_rest.attach_shape(b, box_desc.clone()).unwrap();
    }
    for _ in 0..120 {
        w_rest.step(DT).unwrap();
    }
    let mut spurious_hits = 0usize;
    for _ in 0..60 {
        w_rest.step(DT).unwrap();
        spurious_hits += w_rest
            .events()
            .contacts
            .iter()
            .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
            .count();
    }
    assert_eq!(
        spurious_hits, 0,
        "resting stack emitted spurious Hit events"
    );
}

#[test]
fn explode_3d_spherical_shell_symmetry_falloff_and_occlusion() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let cube = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()));

    // 16 equal cubes on two concentric octahedral/cubic shells (8 inner at R=3, 8 outer at R=6).
    let inv_sqrt3 = 1.0 / 3.0_f32.sqrt();
    let mut inner = Vec::new();
    let mut outer = Vec::new();
    for sx in [-1.0_f32, 1.0] {
        for sy in [-1.0_f32, 1.0] {
            for sz in [-1.0_f32, 1.0] {
                let dir = Vec3::new(sx, sy, sz) * inv_sqrt3;
                let bi = w.create_body(BodyDesc3d::dynamic_at(dir * 3.0)).unwrap();
                w.attach_shape(bi, cube.clone()).unwrap();
                w.set_body_sleeping(bi, true).unwrap();
                inner.push((bi, dir));

                let bo = w.create_body(BodyDesc3d::dynamic_at(dir * 6.0)).unwrap();
                w.attach_shape(bo, cube.clone()).unwrap();
                w.set_body_sleeping(bo, true).unwrap();
                outer.push((bo, dir));
            }
        }
    }

    // Thick static shield wall at x=1.5 blocking the cube at x=3.0 without occluding the ±45° shells.
    let wall = w
        .create_body(BodyDesc3d::static_at(Vec3::new(1.5, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(
        wall,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.3, 0.5, 0.5)).unwrap(),
        )),
    )
    .unwrap();
    let shielded = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(3.0, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(shielded, cube.clone()).unwrap();
    w.set_body_sleeping(shielded, true).unwrap();

    // Out-of-range cube at x=20.0.
    let far = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(20.0, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(far, cube).unwrap();
    w.set_body_sleeping(far, true).unwrap();

    w.sync_queries().unwrap();

    let affected = w
        .explode(ExplosionDesc3d::new(Vec3::ZERO, 4.0, 4.0, 10.0))
        .unwrap();
    assert_eq!(
        affected, 16,
        "expected exactly 16 unoccluded shell cubes affected"
    );

    // Verify radial direction + symmetry on inner shell.
    let inner_ref = w.body_velocity(inner[0].0).unwrap().0.length();
    assert!(inner_ref > 1.0, "expected substantial inner blast impulse");
    for &(id, dir) in &inner {
        assert_eq!(w.is_body_awake(id), Some(true));
        let v = w.body_velocity(id).unwrap().0;
        let speed = v.length();
        assert!(
            (speed - inner_ref).abs() < 1.0e-3,
            "asymmetric inner shell: {speed} vs {inner_ref}"
        );
        assert!(
            v.normalize_or_zero().dot(dir) > 0.999,
            "non-radial impulse: {v:?} vs {dir:?}"
        );
    }

    // Verify distance falloff + symmetry on outer shell.
    let outer_ref = w.body_velocity(outer[0].0).unwrap().0.length();
    assert!(
        outer_ref > 0.1 && outer_ref < inner_ref * 0.75,
        "expected falloff: {outer_ref} vs {inner_ref}"
    );
    for &(id, dir) in &outer {
        assert_eq!(w.is_body_awake(id), Some(true));
        let v = w.body_velocity(id).unwrap().0;
        assert!((v.length() - outer_ref).abs() < 1.0e-3);
        assert!(v.normalize_or_zero().dot(dir) > 0.999);
    }

    // Shielded & out-of-range cubes stayed asleep with zero velocity.
    assert_eq!(w.is_body_awake(shielded), Some(false));
    assert_eq!(w.body_velocity(shielded).unwrap().0, Vec3::ZERO);
    assert_eq!(w.is_body_awake(far), Some(false));
    assert_eq!(w.body_velocity(far).unwrap().0, Vec3::ZERO);

    // With occlusion disabled, shielded cube receives an outward +X impulse.
    let mut no_occ = ExplosionDesc3d::new(Vec3::ZERO, 4.0, 4.0, 5.0);
    no_occ.occlusion = false;
    let affected2 = w.explode(no_occ).unwrap();
    assert_eq!(affected2, 17);
    assert_eq!(w.is_body_awake(shielded), Some(true));
    assert!(w.body_velocity(shielded).unwrap().0.x > 1.0);
}

#[test]
fn path_constraint_3d_closed_loop_600_ticks_limits_rotation_and_breakage() {
    // 1. Closed circular Hermite loop rail cart under gravity + velocity motor for 600 ticks (10s).
    let mut w = World3d::new();
    let path = circular_hermite_loop(4.0);
    let path_id = w.register_path(path.clone()).unwrap();

    let rail = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let cart = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(4.0, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(
        cart,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.2)).unwrap())),
    )
    .unwrap();

    let pc = PathConstraint3d::new(path_id)
        .with_rotation_mode(PathRotationMode3d::FullyConstrained)
        .with_motor(PathMotor3d::Velocity {
            target_speed: 6.0,
            max_force: 200.0,
        });
    let joint = w
        .create_joint(JointDesc3d::path(rail, cart, JointFrame3d::default(), pc))
        .unwrap();

    // Cannot unregister a path while referenced by a live joint.
    assert!(w.unregister_path(path_id).is_err());

    let mut hint = 0.0_f32;
    let mut max_err = 0.0_f32;
    for tick in 0..600 {
        w.step(DT).unwrap();
        let pose = w.body_transform(cart).unwrap();
        let frac = path.closest_point(pose.p, hint);
        hint = frac;
        let sample = path.evaluate(frac);
        let dist = (pose.p - sample.position).length();
        if dist > max_err {
            max_err = dist;
        }
        assert!(
            dist < 1.0e-3,
            "tick {tick}: rail cart drifted {dist} m from Hermite spline (pos={:?})",
            pose.p
        );
        if tick >= 120 {
            let v = w.body_velocity(cart).unwrap().0;
            let tang_speed = v.dot(sample.tangent);
            assert!(
                (tang_speed - 6.0).abs() < 0.15,
                "tick {tick}: motor speed {tang_speed} did not converge to 6.0"
            );
            let align = pose.q.rotate(Vec3::X).dot(sample.tangent);
            assert!(
                align > 0.98,
                "tick {tick}: tangent alignment {align} too low"
            );
        }
    }
    assert!(w.path_joint_fraction(joint).is_some());

    // 2. Open spline with custom fraction limits + Position motor + Tangent mode + Breakage.
    let open_path = Arc::new(
        PathConstraintPathHermite3d::try_new(
            vec![
                PathHermitePoint3d::new(
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(4.0, 0.0, 0.0),
                    Vec3::Y,
                ),
                PathHermitePoint3d::new(
                    Vec3::new(4.0, 0.0, 0.0),
                    Vec3::new(4.0, 0.0, 0.0),
                    Vec3::Y,
                ),
            ],
            false,
        )
        .unwrap(),
    );
    let open_id = w.register_path(open_path).unwrap();
    let slider = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.8, 0.0, 0.0)))
        .unwrap();
    w.attach_shape(
        slider,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap())),
    )
    .unwrap();
    let open_pc = PathConstraint3d::new(open_id)
        .with_rotation_mode(PathRotationMode3d::Tangent)
        .with_limits(0.2, 0.8)
        .with_motor(PathMotor3d::Position {
            target_fraction: 0.6,
            frequency: 6.0,
            damping_ratio: 1.0,
            max_force: 100.0,
        });
    let open_joint = w
        .create_joint(
            JointDesc3d::path(rail, slider, JointFrame3d::default(), open_pc)
                .with_break_force(500.0),
        )
        .unwrap();
    for _ in 0..90 {
        w.step(DT).unwrap();
    }
    let pos_x = w.body_transform(slider).unwrap().p.x;
    assert!(
        (pos_x - 2.4).abs() < 0.05,
        "position motor expected x=2.4, got {pos_x}"
    );

    // Drive past upper limit 0.8 (x=3.2): limit must hold slider <= 3.22.
    w.set_path_motor(
        open_joint,
        Some(PathMotor3d::Velocity {
            target_speed: 10.0,
            max_force: 80.0,
        }),
    )
    .unwrap();
    for _ in 0..60 {
        w.step(DT).unwrap();
    }
    let clamped_x = w.body_transform(slider).unwrap().p.x;
    assert!(
        (3.15..=3.25).contains(&clamped_x),
        "upper limit expected ~3.2, got {clamped_x}"
    );

    // Apply huge lateral impulse to trigger breakage (> 500 N).
    w.apply_impulse(slider, Vec3::new(0.0, 200.0, 0.0)).unwrap();
    w.step(DT).unwrap();
    assert!(
        w.broken_joints().iter().any(|e| e.joint_id == open_joint),
        "expected breakable PathConstraint3d to break"
    );

    // Unregister path succeeds once its joint is gone.
    w.unregister_path(open_id).unwrap();
    assert!(w.path(open_id).is_none());
}

#[test]
fn tapered_cylinder_offset_com_roly_poly_and_empty_shape_oracles() {
    // 1. TaperedCylinder3d analytical volume, raycast, buoyancy, collision, and debug draw.
    let frustum = TaperedCylinder3d::try_new(1.0, 0.4, 0.8, 0.02).unwrap();
    let expected_vol =
        (1.0_f64 / 3.0) * ::core::f64::consts::PI * 2.0 * (0.4 * 0.4 + 0.4 * 0.8 + 0.8 * 0.8);
    assert!(
        (TaperedCylinder3d::try_new(1.0, 0.4, 0.8, 0.0)
            .unwrap()
            .volume()
            - expected_vol)
            .abs()
            < 1.0e-5
    );
    // Rounded rims remove material from the sharp analytical frustum.
    assert!((frustum.volume() - 2.344_920_426).abs() < 1.0e-7);
    let cone = TaperedCylinder3d::try_new(1.0, 0.0, 0.6, 0.0).unwrap();
    let expected_cone = (1.0_f64 / 3.0) * ::core::f64::consts::PI * 2.0 * 0.6 * 0.6;
    assert!((cone.volume() - expected_cone).abs() < 1.0e-5);

    let mut w = World3d::new();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        )),
    )
    .unwrap();
    let tc_body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.5, 0.0)))
        .unwrap();
    let tc_shape = w
        .attach_shape(tc_body, ShapeDesc3d::new(Shape3d::TaperedCylinder(frustum)))
        .unwrap();
    w.sync_queries().unwrap();

    let ray_hit = w
        .cast_ray(
            Ray3d {
                origin: Vec3::new(-3.0, 1.5, 0.0),
                dir: Vec3::X,
                max_t: 6.0,
            },
            QueryFilter3d::ALL,
        )
        .unwrap()
        .expect("expected ray hit on TaperedCylinder3d");
    assert_eq!(ray_hit.shape_id, tc_shape);
    assert!(
        (ray_hit.t - 2.4).abs() < 0.02,
        "mid-height frustum radius is 0.6 -> t~2.4, got {}",
        ray_hit.t
    );

    // Buoyancy query on half-submerged frustum.
    let water = BuoyancySurface3d::try_new(Vec3::new(0.0, 1.5, 0.0), Vec3::Y, 1000.0).unwrap();
    let buoy = w.query_buoyancy(tc_body, &water).unwrap();
    assert!((buoy.total_volume - expected_vol).abs() < 1.0e-3);
    assert!(buoy.submerged_fraction > 0.5 && buoy.submerged_fraction < 0.8);

    // Drop TaperedCylinder3d onto floor and verify stable landing.
    for _ in 0..120 {
        w.step(DT).unwrap();
    }
    let tc_y = w.body_transform(tc_body).unwrap().p.y;
    assert!(
        (tc_y - 1.0).abs() < 0.05,
        "frustum should rest at y~1.0, got {tc_y}"
    );

    // 2. OffsetCenterOfMassShape3d roly-poly self-righting oracle!
    let mut w_roly = World3d::new();
    let rfl = w_roly
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    w_roly
        .attach_shape(
            rfl,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
    let base_sphere = Arc::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    let lowered_sphere = Shape3d::OffsetCenterOfMass(Arc::new(
        OffsetCenterOfMassShape3d::try_new(base_sphere.clone(), Vec3::new(0.0, -0.35, 0.0))
            .unwrap(),
    ));
    let tilt = Quat::from_axis_angle(Vec3::Z, PI / 3.0); // 60 degrees tilt!
    let mut roly_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
    roly_desc.rotation = tilt;
    roly_desc.angular_damping = 1.5;
    let roly = w_roly.create_body(roly_desc).unwrap();
    w_roly
        .attach_shape(roly, ShapeDesc3d::new(lowered_sphere))
        .unwrap();

    // Un-offset tilted tall cylinder tips over, whereas identical cylinder with lowered COM self-rights!
    let tall_cyl = Arc::new(Shape3d::Cylinder(Cylinder3d::try_new(0.6, 0.35).unwrap()));
    let lowered_cyl = Shape3d::OffsetCenterOfMass(Arc::new(
        OffsetCenterOfMassShape3d::try_new(tall_cyl.clone(), Vec3::new(0.0, -0.55, 0.0)).unwrap(),
    ));
    let cyl_tilt = Quat::from_axis_angle(Vec3::Z, 0.72); // ~41 deg > atan(0.35/0.6)=30 deg tipping angle
    let mut desc_right = BodyDesc3d::dynamic_at(Vec3::new(4.0, 0.72, 0.0));
    desc_right.rotation = cyl_tilt;
    desc_right.angular_damping = 0.8;
    let cyl_self_right = w_roly.create_body(desc_right).unwrap();
    w_roly
        .attach_shape(cyl_self_right, ShapeDesc3d::new(lowered_cyl))
        .unwrap();

    let mut desc_tip = BodyDesc3d::dynamic_at(Vec3::new(8.0, 0.72, 0.0));
    desc_tip.rotation = cyl_tilt;
    desc_tip.angular_damping = 0.8;
    let cyl_tip_over = w_roly.create_body(desc_tip).unwrap();
    w_roly
        .attach_shape(cyl_tip_over, ShapeDesc3d::new((*tall_cyl).clone()))
        .unwrap();

    w_roly.sync_queries().unwrap();
    // Raycast hits the OffsetCenterOfMass sphere at its body-local origin (not shifted by COM offset!).
    let hit = w_roly
        .cast_ray(
            Ray3d {
                origin: Vec3::new(0.0, 2.0, 0.0),
                dir: -Vec3::Y,
                max_t: 4.0,
            },
            QueryFilter3d::ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.body_id, roly);
    assert!((hit.point.y - 1.0).abs() < 1.0e-3);

    for _ in 0..300 {
        w_roly.step(DT).unwrap();
    }
    let roly_up = w_roly.body_transform(roly).unwrap().q.rotate(Vec3::Y).y;
    assert!(
        roly_up > 0.98,
        "roly-poly sphere failed to self-right: up.y={roly_up}"
    );
    let right_up = w_roly
        .body_transform(cyl_self_right)
        .unwrap()
        .q
        .rotate(Vec3::Y)
        .y;
    let tip_up = w_roly
        .body_transform(cyl_tip_over)
        .unwrap()
        .q
        .rotate(Vec3::Y)
        .y;
    assert!(
        right_up > 0.98,
        "lowered-COM cylinder failed to self-right: up.y={right_up}"
    );
    assert!(
        tip_up < 0.25,
        "un-offset cylinder should tip over: up.y={tip_up}"
    );

    // 3. EmptyShape3d generates 0 contacts and 0 ray/overlap hits, while acting as a valid pivot.
    let mut w_empty = World3d::new();
    let ghost = w_empty
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    w_empty
        .attach_shape(
            ghost,
            ShapeDesc3d::new(Shape3d::Empty(
                EmptyShape3d::try_new(Vec3::new(0.0, 0.1, 0.0)).unwrap(),
            )),
        )
        .unwrap();
    let pivot = w_empty
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 0.0, 0.0)))
        .unwrap();
    w_empty
        .attach_shape(
            pivot,
            ShapeDesc3d::new(Shape3d::Empty(EmptyShape3d::default())),
        )
        .unwrap();
    let dropper = w_empty
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.0, 0.0)))
        .unwrap();
    w_empty
        .attach_shape(
            dropper,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
    w_empty.sync_queries().unwrap();

    // Ray straight through static & dynamic EmptyShape3d hits nothing.
    assert!(
        w_empty
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(-2.0, 0.0, 0.0),
                    dir: Vec3::X,
                    max_t: 10.0,
                },
                QueryFilter3d::ALL,
            )
            .unwrap()
            .is_none()
    );
    let mut hits = Vec::new();
    w_empty
        .overlap_point(Vec3::ZERO, QueryFilter3d::ALL, &mut hits)
        .unwrap();
    assert!(hits.is_empty());

    // Box falls right through static EmptyShape3d with 0 contacts!
    let mut contact_events = 0usize;
    for _ in 0..40 {
        w_empty.step(DT).unwrap();
        contact_events += w_empty.events().contacts.len();
    }
    assert_eq!(contact_events, 0);
    assert!(w_empty.body_transform(dropper).unwrap().p.y < -0.5);

    // Smoke test DebugDraw3d on all 3 new shapes + PathConstraint3d.
    struct Sink {
        lines: usize,
        tris: usize,
    }
    impl DebugDraw3d for Sink {
        fn line(&mut self, _: Vec3, _: Vec3, _: u32) {
            self.lines += 1;
        }
        fn point(&mut self, _: Vec3, _: f32, _: u32) {}
        fn triangle(&mut self, _: Vec3, _: Vec3, _: Vec3, _: u32) {
            self.tris += 1;
        }
    }
    let mut sink = Sink { lines: 0, tris: 0 };
    w.debug_draw(DebugDrawFlags::ALL, &mut sink);
    w_roly.debug_draw(DebugDrawFlags::ALL, &mut sink);
    w_empty.debug_draw(DebugDrawFlags::ALL, &mut sink);
    assert!(sink.lines > 0 && sink.tris > 0);
}

#[test]
fn newtons_cradle_3d_5_balls_restitution_propagation() {
    let cfg = SolverConfig {
        enable_restitution_propagation: true,
        restitution_iterations: 8,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();

    let r = 0.5_f32;
    let v0 = 5.0_f32;
    let mut ball_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()));
    ball_desc.restitution = 1.0;
    ball_desc.friction = 0.0;

    let mut balls = Vec::with_capacity(5);
    for i in 0..5 {
        let x = if i == 0 {
            -1.005_f32
        } else {
            (i - 1) as f32 * (2.0 * r)
        };
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(x, 0.0, 0.0));
        if i == 0 {
            bd.linear_velocity = Vec3::new(v0, 0.0, 0.0);
        }
        let id = w.create_body(bd).unwrap();
        w.attach_shape(id, ball_desc.clone()).unwrap();
        balls.push(id);
    }

    for _ in 0..10 {
        w.step(DT).unwrap();
    }

    let vx: Vec<f32> = balls
        .iter()
        .map(|&id| w.body_velocity(id).unwrap().0.x)
        .collect();
    assert!(
        vx[4] >= 0.95 * v0,
        "Newton's cradle end ball should receive >= 0.95*v0 ({:.2}), got {:?}",
        0.95 * v0,
        vx
    );
    for (idx, &v) in vx[..4].iter().enumerate() {
        assert!(
            v.abs() < 0.05 * v0,
            "Newton's cradle intermediate ball {idx} should stay < 0.05*v0, got {:?}",
            vx
        );
    }
}

#[test]
fn dynamic_terrain_excavation_heightfield_and_voxels_wakes_sleeping_bodies() {
    // 1. HeightField3d excavation wakes sleeping boxes directly overhead and updates raycasts.
    let cfg = SolverConfig {
        sleep_time_threshold: 0.25,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();

    let rows = 16u32;
    let cols = 16u32;
    let hf = Arc::new(
        HeightField3d::try_new(
            rows,
            cols,
            Vec3::splat(1.0),
            vec![0.0; (rows * cols) as usize],
            None,
            None,
        )
        .unwrap(),
    );
    let terrain = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let hf_shape = w
        .attach_shape(terrain, ShapeDesc3d::new(Shape3d::HeightField(hf)))
        .unwrap();

    let unit = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45)).unwrap()));
    let over_pit = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(7.5, 0.46, 7.5)))
        .unwrap();
    w.attach_shape(over_pit, unit.clone()).unwrap();
    let far_box = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.5, 0.46, 2.5)))
        .unwrap();
    w.attach_shape(far_box, unit.clone()).unwrap();

    for _ in 0..90 {
        w.step(DT).unwrap();
    }
    assert_eq!(
        w.is_body_awake(over_pit),
        Some(false),
        "center box must sleep"
    );
    assert_eq!(w.is_body_awake(far_box), Some(false), "far box must sleep");

    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let pre_digest = w.state_digest(DigestMode::ExactInternal).unwrap();

    // Excavate a 5x5 pit (-4.0 m deep) directly under (7.5, 7.5).
    w.modify_heightfield_samples(hf_shape, 6, 6, 5, 5, &[-4.0; 25])
        .unwrap();

    assert_eq!(
        w.is_body_awake(over_pit),
        Some(true),
        "center box must auto-wake on excavation"
    );
    assert_eq!(
        w.is_body_awake(far_box),
        Some(false),
        "far box should stay asleep"
    );

    // Raycast hits the new pit floor at y = -4.0 immediately.
    let pit_hit = w
        .cast_ray(
            Ray3d {
                origin: Vec3::new(7.5, 5.0, 7.5),
                dir: -Vec3::Y,
                max_t: 15.0,
            },
            QueryFilter3d {
                body_types: 1 << BodyType::Static as u8,
                ..QueryFilter3d::ALL
            },
        )
        .unwrap()
        .expect("raycast should hit excavated pit floor");
    assert!(
        (pit_hit.point.y - (-4.0)).abs() < 1.0e-3,
        "got y={}",
        pit_hit.point.y
    );

    for _ in 0..120 {
        w.step(DT).unwrap();
    }
    assert!(
        w.body_transform(over_pit).unwrap().p.y < -2.5,
        "box over pit should have fallen into the pit, got {:?}",
        w.body_transform(over_pit).unwrap().p
    );
    assert!((w.body_transform(far_box).unwrap().p.y - 0.45).abs() < 0.05);

    // Rollback restores pre-excavation terrain cleanly via CoW!
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        pre_digest
    );
    let restored_hit = w
        .cast_ray(
            Ray3d {
                origin: Vec3::new(7.5, 5.0, 7.5),
                dir: -Vec3::Y,
                max_t: 15.0,
            },
            QueryFilter3d {
                body_types: 1 << BodyType::Static as u8,
                ..QueryFilter3d::ALL
            },
        )
        .unwrap()
        .unwrap();
    assert!(restored_hit.point.y.abs() < 1.0e-3);

    // 2. VoxelGrid3d local excavation wakes sleeping box overhead and updates raycasts.
    let mut wv = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();
    let dims = [10u32, 4, 10];
    let total_cells = (dims[0] * dims[1] * dims[2]) as usize;
    let occupied = vec![0xFFu8; total_cells.div_ceil(8)];
    let vox = Arc::new(VoxelGrid3d::try_new(dims, Vec3::splat(1.0), occupied, None).unwrap());
    let vb = wv.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let vox_shape = wv
        .attach_shape(vb, ShapeDesc3d::new(Shape3d::Voxels(vox)))
        .unwrap();

    let v_center = wv
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, 4.46, 5.0)))
        .unwrap();
    wv.attach_shape(v_center, unit.clone()).unwrap();
    let v_far = wv
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.5, 4.46, 1.5)))
        .unwrap();
    wv.attach_shape(v_far, unit).unwrap();

    for _ in 0..90 {
        wv.step(DT).unwrap();
    }
    assert_eq!(wv.is_body_awake(v_center), Some(false));
    assert_eq!(wv.is_body_awake(v_far), Some(false));

    let mut vsnap = World3dSnapshot::default();
    wv.capture_snapshot(&mut vsnap);
    let v_pre = wv.state_digest(DigestMode::ExactInternal).unwrap();

    // Carve a 2x3x2 shaft (x in 4..6, y in 1..4, z in 4..6).
    let mut edits = Vec::new();
    for x in 4..6 {
        for y in 1..4 {
            for z in 4..6 {
                edits.push(([x, y, z], false));
            }
        }
    }
    wv.modify_voxel_cells(vox_shape, &edits).unwrap();
    assert_eq!(wv.is_body_awake(v_center), Some(true));
    assert_eq!(wv.is_body_awake(v_far), Some(false));

    let vhit = wv
        .cast_ray(
            Ray3d {
                origin: Vec3::new(5.0, 8.0, 5.0),
                dir: -Vec3::Y,
                max_t: 15.0,
            },
            QueryFilter3d {
                body_types: 1 << BodyType::Static as u8,
                ..QueryFilter3d::ALL
            },
        )
        .unwrap()
        .unwrap();
    assert!(
        (vhit.point.y - 1.0).abs() < 1.0e-3,
        "carved voxel floor expected y=1.0, got {}",
        vhit.point.y
    );

    for _ in 0..90 {
        wv.step(DT).unwrap();
    }
    assert!(wv.body_transform(v_center).unwrap().p.y < 2.0);
    assert!((wv.body_transform(v_far).unwrap().p.y - 4.45).abs() < 0.05);

    wv.restore_snapshot(&vsnap).unwrap();
    assert_eq!(wv.state_digest(DigestMode::ExactInternal).unwrap(), v_pre);
}

#[test]
fn enable_dynamic_ccd_controls_bullet_vs_bullet_sweeps() {
    let run = |enable_dynamic_ccd: bool| -> (f32, f32) {
        let cfg = SolverConfig {
            substeps: 1,
            speculative_distance: 0.0,
            enable_dynamic_ccd,
            ..Default::default()
        };
        let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();

        let mut ball = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
        ball.restitution = 1.0;

        let mut left = BodyDesc3d::dynamic_at(Vec3::new(-1.0, 0.0, 0.0));
        left.is_bullet = true;
        left.linear_velocity = Vec3::new(120.0, 0.0, 0.0);
        let a = w.create_body(left).unwrap();
        w.attach_shape(a, ball.clone()).unwrap();

        let mut right = BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.0, 0.0));
        right.is_bullet = true;
        right.linear_velocity = Vec3::new(-120.0, 0.0, 0.0);
        let b = w.create_body(right).unwrap();
        w.attach_shape(b, ball).unwrap();

        w.step(DT).unwrap();
        (
            w.body_velocity(a).unwrap().0.x,
            w.body_transform(a).unwrap().p.x,
        )
    };

    let (vx_ccd, px_ccd) = run(true);
    let (vx_off, px_off) = run(false);
    assert!(
        vx_ccd < 0.0 && px_ccd < 0.0,
        "dynamic CCD ON should collide & rebound: v={vx_ccd}, p={px_ccd}"
    );
    assert!(
        vx_off > 100.0 && px_off > 0.5,
        "dynamic CCD OFF should tunnel past: v={vx_off}, p={px_off}"
    );
}

#[test]
fn coefficient_combine_rules_custom_combiners_and_pull_step_parity() {
    // 1. Per-shape CoefficientCombineRule::Min overrides default friction/restitution.
    let mut w = World3d::new();
    let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut fl_desc = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
    ));
    fl_desc.friction = 1.0;
    fl_desc.restitution = 0.0;
    let fl_shape = w.attach_shape(fl, fl_desc).unwrap();

    // Ice block with friction=0.0, Min rule -> should not decelerate on friction=1.0 floor.
    let mut ice_bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
    ice_bd.linear_velocity = Vec3::new(4.0, 0.0, 0.0);
    let ice = w.create_body(ice_bd).unwrap();
    let mut ice_desc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    ice_desc.friction = 0.0;
    ice_desc.friction_combine_rule = CoefficientCombineRule::Min;
    let ice_shape = w.attach_shape(ice, ice_desc).unwrap();
    assert_eq!(
        w.shape_combine_rules(ice_shape),
        Some((
            CoefficientCombineRule::Min,
            CoefficientCombineRule::DEFAULT_RESTITUTION
        ))
    );

    // Bouncy ball (e=0.9) dropped onto floor after setting floor restitution rule to Min (e=0.0).
    w.set_shape_combine_rules(
        fl_shape,
        CoefficientCombineRule::DEFAULT_FRICTION,
        CoefficientCombineRule::Min,
    )
    .unwrap();
    let ball = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.5, 3.0)))
        .unwrap();
    let mut b_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    b_desc.restitution = 0.9;
    w.attach_shape(ball, b_desc).unwrap();

    for _ in 0..60 {
        w.step(DT).unwrap();
    }
    assert!(
        w.body_velocity(ice).unwrap().0.x > 3.95,
        "Min friction rule should preserve speed, got {:?}",
        w.body_velocity(ice)
    );
    assert!(
        w.body_velocity(ball).unwrap().0.y.abs() < 0.1 && w.body_transform(ball).unwrap().p.y < 0.6,
        "Min restitution rule should suppress bounce, got pos={:?}, vel={:?}",
        w.body_transform(ball),
        w.body_velocity(ball)
    );

    // 2. World custom restitution combiner overrides shape rules -> now the ball bounces high!
    fn always_bouncy(_: f32, _: u64, _: f32, _: u64) -> f32 {
        0.9
    }
    fn invalid_restitution(_: f32, _: u64, _: f32, _: u64) -> f32 {
        1.5
    }
    let mut w_cb = World3d::new();
    let cfl = w_cb.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w_cb.attach_shape(
        cfl,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        )),
    )
    .unwrap();
    let cball = w_cb
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.5, 0.0)))
        .unwrap();
    w_cb.attach_shape(
        cball,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w_cb.set_restitution_combiner(Some(always_bouncy)).unwrap();
    assert!(w_cb.restitution_combiner().is_some());
    let mut max_up_vy = 0.0_f32;
    for _ in 0..60 {
        w_cb.step(DT).unwrap();
        let vy = w_cb.body_velocity(cball).unwrap().0.y;
        if vy > max_up_vy {
            max_up_vy = vy;
        }
    }
    assert!(
        max_up_vy > 4.5,
        "custom restitution combiner should produce high rebound, got {max_up_vy}"
    );

    // Out-of-range custom combiner fails cleanly.
    w_cb.set_restitution_combiner(Some(invalid_restitution))
        .unwrap();
    w_cb.set_body_transform(cball, Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY)
        .unwrap();
    assert!(w_cb.step(DT).is_err());

    // 3. Pull-Model Step API (`begin_step` / `continue_step` / `split` + `poll_batch` / `finish_step`)
    // produces 0-bit identical BLAKE3 digest vs `World3d::step`.
    let build_scene = || {
        let mut sc = World3d::new();
        let floor = sc.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        sc.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
        let pid = sc.register_path(circular_hermite_loop(3.0)).unwrap();
        let cart = sc
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(3.0, 1.0, 0.0)))
            .unwrap();
        sc.attach_shape(
            cart,
            ShapeDesc3d::new(Shape3d::TaperedCylinder(
                TaperedCylinder3d::try_new(0.4, 0.2, 0.35, 0.02).unwrap(),
            )),
        )
        .unwrap();
        sc.create_joint(JointDesc3d::path(
            floor,
            cart,
            JointFrame3d {
                local_anchor_a: Vec3::new(0.0, 1.0, 0.0),
                ..Default::default()
            },
            PathConstraint3d::new(pid).with_motor(PathMotor3d::Velocity {
                target_speed: 4.0,
                max_force: 80.0,
            }),
        ))
        .unwrap();
        for i in 0..4 {
            let b = sc
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                    i as f32 * 1.2 - 2.0,
                    1.5,
                    2.0,
                )))
                .unwrap();
            sc.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.4)).unwrap())),
            )
            .unwrap();
        }
        sc
    };

    let mut w_push = build_scene();
    let mut w_pull = build_scene();
    let mut w_batch = build_scene();
    for _ in 0..45 {
        w_push.step(DT).unwrap();

        let mut st = w_pull.begin_step(DT).unwrap();
        assert_eq!(st.stage_count(), 4);
        while st.continue_step().unwrap() {}
        assert!(st.is_complete());
        st.finish_step().unwrap();

        let mut sb = w_batch.begin_step(DT).unwrap();
        {
            let (sess, exec) = sb.split();
            while let StepBatchPoll::Work(batch) = sess.poll_batch(2) {
                exec.execute_batch(batch).unwrap();
            }
        }
        sb.finish_step().unwrap();
    }
    let d_push = w_push.state_digest(DigestMode::ExactInternal).unwrap();
    let d_pull = w_pull.state_digest(DigestMode::ExactInternal).unwrap();
    let d_batch = w_batch.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        d_push, d_pull,
        "begin_step/continue_step diverged from step"
    );
    assert_eq!(d_push, d_batch, "split/poll_batch diverged from step");
}

fn build_mixed_v04_world(mode: SimdMode) -> World3d {
    let cfg = SolverConfig {
        simd_mode: mode,
        hit_event_speed_threshold: 0.5,
        enable_restitution_propagation: true,
        restitution_iterations: 6,
        enable_dynamic_ccd: true,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();

    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut fdesc = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(20.0, 0.5, 20.0)).unwrap(),
    ));
    fdesc.local_transform.p = Vec3::new(0.0, -0.5, 0.0);
    fdesc.friction_combine_rule = CoefficientCombineRule::Average;
    w.attach_shape(floor, fdesc).unwrap();

    // TaperedCylinder + OffsetCenterOfMass + Empty pivot
    let tc = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-3.0, 1.5, 0.0)))
        .unwrap();
    let mut tcd = ShapeDesc3d::new(Shape3d::TaperedCylinder(
        TaperedCylinder3d::try_new(0.5, 0.25, 0.45, 0.02).unwrap(),
    ));
    tcd.enable_hit_events = true;
    tcd.restitution = 0.4;
    w.attach_shape(tc, tcd).unwrap();

    let com_b = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-1.0, 1.0, 1.5)))
        .unwrap();
    let mut com_d = ShapeDesc3d::new(Shape3d::OffsetCenterOfMass(Arc::new(
        OffsetCenterOfMassShape3d::try_new(
            Arc::new(Shape3d::Sphere(Sphere3d::try_new(0.45).unwrap())),
            Vec3::new(0.0, -0.25, 0.0),
        )
        .unwrap(),
    )));
    com_d.restitution = 0.5;
    com_d.restitution_combine_rule = CoefficientCombineRule::Average;
    w.attach_shape(com_b, com_d).unwrap();

    let emp = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, 2.0, 0.0)))
        .unwrap();
    w.attach_shape(
        emp,
        ShapeDesc3d::new(Shape3d::Empty(EmptyShape3d::default())),
    )
    .unwrap();

    // PathConstraint3d rail cart
    let pid = w.register_path(circular_hermite_loop(2.5)).unwrap();
    let cart = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.5, 2.0, 0.0)))
        .unwrap();
    w.attach_shape(
        cart,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc3d::path(
        floor,
        cart,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.0, 2.0, 0.0),
            ..Default::default()
        },
        PathConstraint3d::new(pid)
            .with_rotation_mode(PathRotationMode3d::Tangent)
            .with_motor(PathMotor3d::Velocity {
                target_speed: 3.5,
                max_force: 60.0,
            }),
    ))
    .unwrap();

    // Touching bouncy spheres for restitution propagation
    let mut sb_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.35).unwrap()));
    sb_desc.restitution = 0.95;
    sb_desc.friction = 0.1;
    for i in 0..4 {
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 0.72 - 1.0, 0.36, -4.0));
        if i == 0 {
            bd.linear_velocity = Vec3::new(4.0, 0.0, 0.0);
        }
        let b = w.create_body(bd).unwrap();
        w.attach_shape(b, sb_desc.clone()).unwrap();
    }

    w.sync_queries().unwrap();
    w.explode(ExplosionDesc3d::new(
        Vec3::new(-2.0, 0.5, 0.5),
        2.0,
        3.0,
        1.5,
    ))
    .unwrap();
    w
}

#[cfg(feature = "std")]
#[test]
fn v04_worker_parity_simd_widths_and_workers_1_to_16() {
    let mut baseline: Option<[u8; 32]> = None;
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        for workers in [1usize, 2, 4, 8, 16] {
            let mut w = build_mixed_v04_world(mode);
            let sched = ScopedThreadScheduler::new(workers);
            for _ in 0..45 {
                w.step_with_scheduler(DT, &sched).unwrap();
            }
            let d = w.state_digest(DigestMode::ExactInternal).unwrap();
            if let Some(ref base) = baseline {
                assert_eq!(
                    &d, base,
                    "determinism mismatch for mode={mode:?}, workers={workers}"
                );
            } else {
                baseline = Some(d);
            }
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn far_origin_world3d_f64_parity_50km() {
    let run_at = |offset: DVec3| -> (Vec3, Vec3, Vec3, f32) {
        let cfg = SolverConfig {
            sleep_time_threshold: 0.2,
            ..Default::default()
        };
        let mut w = World3dF64::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();

        let hf = Arc::new(
            HeightField3d::try_new(12, 12, Vec3::splat(1.0), vec![0.0; 144], None, None).unwrap(),
        );
        let terrain = w.create_body(BodyDesc3d::static_at(offset)).unwrap();
        let hf_shape = w
            .attach_shape(terrain, ShapeDesc3d::new(Shape3d::HeightField(hf)))
            .unwrap();

        // TaperedCylinder resting & then blasted by explode_3d
        let tc = w
            .create_body(BodyDesc3d::dynamic_at(offset + DVec3::new(2.0, 0.6, 2.0)))
            .unwrap();
        w.attach_shape(
            tc,
            ShapeDesc3d::new(Shape3d::TaperedCylinder(
                TaperedCylinder3d::try_new(0.4, 0.2, 0.35, 0.02).unwrap(),
            )),
        )
        .unwrap();

        // Sleeping box over excavation pit
        let pit_box = w
            .create_body(BodyDesc3d::dynamic_at(offset + DVec3::new(6.5, 0.46, 6.5)))
            .unwrap();
        w.attach_shape(
            pit_box,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45)).unwrap())),
        )
        .unwrap();

        // PathConstraint3d rail cart
        let path = circular_hermite_loop(3.0);
        let pid = w.register_path(path.clone()).unwrap();
        let cart = w
            .create_body(BodyDesc3d::dynamic_at(offset + DVec3::new(3.0, 4.0, 0.0)))
            .unwrap();
        w.attach_shape(
            cart,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.2)).unwrap())),
        )
        .unwrap();
        w.create_joint(JointDesc3d::path(
            terrain,
            cart,
            JointFrame3d {
                local_anchor_a: Vec3::new(0.0, 4.0, 0.0),
                ..Default::default()
            },
            PathConstraint3d::new(pid).with_motor(PathMotor3d::Velocity {
                target_speed: 5.0,
                max_force: 120.0,
            }),
        ))
        .unwrap();

        // Let pit_box settle to sleep while cart runs on rail.
        for _ in 0..90 {
            w.step(DT).unwrap();
        }
        assert_eq!(w.is_body_awake(pit_box), Some(false));

        // Excavate pit underneath pit_box at 50 km!
        w.modify_heightfield_samples(hf_shape, 5, 5, 4, 4, &[-3.0; 16])
            .unwrap();
        assert_eq!(w.is_body_awake(pit_box), Some(true));

        // Trigger radial explosion near TaperedCylinder at 50 km!
        w.explode(ExplosionDesc3dF64::new(
            offset + DVec3::new(0.5, 0.6, 2.0),
            3.0,
            2.0,
            5.0,
        ))
        .unwrap();

        let mut max_cart_err = 0.0_f32;
        for _ in 0..60 {
            w.step(DT).unwrap();
            let rel_cart = w
                .body_transform(cart)
                .unwrap()
                .p
                .sub_to_f32(offset + DVec3::new(0.0, 4.0, 0.0));
            let f = path.closest_point(rel_cart, 0.0);
            let err = (rel_cart - path.evaluate(f).position).length();
            if err > max_cart_err {
                max_cart_err = err;
            }
        }
        assert!(
            max_cart_err < 1.0e-3,
            "far-origin path error {max_cart_err}"
        );

        // Verify binary roundtrip + shift_origin on World3dF64 with all new features.
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut decoded = World3dF64::new();
        decoded.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            decoded.state_digest(DigestMode::ExactInternal).unwrap()
        );
        decoded.shift_origin(offset).unwrap();
        let shifted_cart = decoded.body_transform(cart).unwrap().p;
        assert!(shifted_cart.x.abs() < 10.0 && shifted_cart.z.abs() < 10.0);

        (
            w.body_transform(tc).unwrap().p.sub_to_f32(offset),
            w.body_transform(pit_box).unwrap().p.sub_to_f32(offset),
            w.body_transform(cart).unwrap().p.sub_to_f32(offset),
            max_cart_err,
        )
    };

    let (tc0, pit0, cart0, _) = run_at(DVec3::ZERO);
    let (tc50, pit50, cart50, _) = run_at(DVec3::new(50_000.0, 0.0, -50_000.0));
    assert!(
        (tc0 - tc50).length() < 1.0e-3,
        "TC far-origin mismatch: {tc0:?} vs {tc50:?}"
    );
    assert!(
        (pit0 - pit50).length() < 1.0e-3,
        "pit box far-origin mismatch: {pit0:?} vs {pit50:?}"
    );
    assert!(
        (cart0 - cart50).length() < 1.0e-3,
        "cart far-origin mismatch: {cart0:?} vs {cart50:?}"
    );
    assert!(
        pit50.y < -1.0,
        "pit box at 50km should fall into pit: {pit50:?}"
    );
}

#[test]
fn rollback_replay_and_binary_roundtrip_all_v04_features() {
    let mut w = build_mixed_v04_world(SimdMode::Auto);
    // Add a modified HeightField + VoxelGrid too so every v0.4 feature is serialized.
    let hf = Arc::new(
        HeightField3d::try_new(6, 6, Vec3::splat(1.0), vec![0.0; 36], None, None).unwrap(),
    );
    let tb = w
        .create_body(BodyDesc3d::static_at(Vec3::new(10.0, 0.0, 10.0)))
        .unwrap();
    let hfs = w
        .attach_shape(tb, ShapeDesc3d::new(Shape3d::HeightField(hf)))
        .unwrap();
    w.modify_heightfield_samples(hfs, 2, 2, 2, 2, &[-1.5; 4])
        .unwrap();

    for _ in 0..20 {
        w.step(DT).unwrap();
    }

    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let d20 = w.state_digest(DigestMode::ExactInternal).unwrap();

    // Binary encode/decode at tick 20.
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut w_bin = World3d::new();
    w_bin.decode_binary_state(&bytes).unwrap();
    assert_eq!(w_bin.state_digest(DigestMode::ExactInternal).unwrap(), d20);
    assert_eq!(diff_world_state_3d(&w, &w_bin), None);

    // Step original to tick 50.
    for _ in 0..30 {
        w.step(DT).unwrap();
    }
    let d50 = w.state_digest(DigestMode::ExactInternal).unwrap();

    // Rollback original to tick 20 and replay to tick 50.
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), d20);
    for _ in 0..30 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), d50);

    // Step binary-decoded world from tick 20 to tick 50.
    for _ in 0..30 {
        w_bin.step(DT).unwrap();
    }
    assert_eq!(w_bin.state_digest(DigestMode::ExactInternal).unwrap(), d50);
    assert_eq!(diff_world_state_3d(&w, &w_bin), None);

    // Check `FRAC_PI_2` unused-import prevention via a quick PathRotationMode3d::Normal smoke check.
    let mut wn = World3d::new();
    let a = wn.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = wn
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(3.0, 0.0, 0.0)))
        .unwrap();
    wn.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
    )
    .unwrap();
    let pid = wn.register_path(circular_hermite_loop(3.0)).unwrap();
    wn.set_body_transform(
        b,
        Vec3::new(3.0, 0.0, 0.0),
        Quat::from_axis_angle(Vec3::X, FRAC_PI_2),
    )
    .unwrap();
    wn.create_joint(JointDesc3d::path(
        a,
        b,
        JointFrame3d::default(),
        PathConstraint3d::new(pid).with_rotation_mode(PathRotationMode3d::Normal),
    ))
    .unwrap();
    for _ in 0..30 {
        wn.step(DT).unwrap();
    }
    assert!(wn.body_transform(b).unwrap().q.rotate(Vec3::Y).y > 0.95);
}
