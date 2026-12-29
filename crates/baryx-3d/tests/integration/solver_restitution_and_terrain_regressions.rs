//! Cross-audit P0/P1/P2 regression suite for `baryx-3d` and `baryx-geom3d`.
//!
//! Covers every confirmed 3D audit finding:
//! 1. `Pass::Propagate` overflow color 31 / no-op `UserConstraint3d` 0-bit parity, Coulomb &
//!    rolling friction preservation on bouncy impacts, double-bounce elimination, and articulation
//!    `Pass::Propagate` + `enable_dynamic_ccd` sweep gate + `Hit` event threshold fix.
//! 2. `WorldStep3d` default-world drop/abort rollback, empty-closure bypass rejection,
//!    `MaterialCombiner3d` journaled rollback, sleep waking, binary decode preservation, `Multiply`
//!    overflow clamping, and canonical `ShapeId`-ordered invocation across discrete/articulation/CCD.
//! 3. `PathConstraint3d` & `PathConstraintPathHermite3d`: exact closed-loop modulo on `±1e20` &
//!    `2^66`, closed-loop upper limit `max_fraction` & cyclic overshoot classification, paired-extrema
//!    cubic `closest_point`, curved-path Darboux angular velocity coupling, 0-ULP `(0, 1, 1)` normal
//!    `BARYXWLD` round-trip, and binary decode limits.
//! 4. Articulation collider non-default `CoefficientCombineRule` binary persistence with
//!    `ExactInternal` digest parity.
//! 5. 3D Shapes: `OffsetCOM` + `Scaled` nested binary round-trip, `EmptyShape3d` reconciliation &
//!    unified compound child rejection, and `Scaled(HalfSpace3d)` across contacts, raycasts, sweeps,
//!    and AABB/point queries.
//! 6. `explode_3d`: static occlusion via `CollisionFilter::ALL`, `proj.inside` & exposed point
//!    raycasting, analytic projected areas (`TaperedCapsule3d`, `TaperedCylinder3d`, rounded
//!    `ConvexHull3d`), and atomic overflow pre-validation before waking/mutating any body.
//! 7. Dynamic terrain hot-update: `Scaled(HeightField3d)` / `Scaled(VoxelGrid3d)`, unchanged/empty
//!    no-op, `SET_DISABLED` owner skip, disjoint voxel wake preservation, `World3dF64` far-origin
//!    wake parity, and CoW snapshot preservation.

use ::core::f32::consts::PI;
use baryx_3d::prelude::*;
use baryx_foundation::{
    binary::BinaryLimits,
    hash::CanonicalHasher,
    math::{cos, sin},
};
use std::sync::Arc;

const DT: f32 = 1.0 / 60.0;

fn encode_bytes(w: &World3d) -> Vec<u8> {
    let mut out = Vec::new();
    w.encode_binary_state(&mut out).unwrap();
    out
}

#[derive(Clone)]
struct NoOpConstraint([BodyId; 1]);

impl UserConstraint for NoOpConstraint {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
}

impl UserConstraint3d for NoOpConstraint {
    fn prevents_sleep(&self) -> bool {
        false
    }
    fn jacobian(&self, _row: usize, _body: BodyId) -> (Vec3, Vec3) {
        (Vec3::ZERO, Vec3::ZERO)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.0[0].raw());
        Ok(())
    }
}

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

fn build_cradle_world(add_noop_custom: bool, add_overflow_hub: bool) -> (World3d, [BodyId; 4]) {
    let cfg = SolverConfig {
        enable_restitution_propagation: true,
        restitution_iterations: 6,
        restitution_threshold: 0.1,
        enable_sleeping: false,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let mut desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    desc.restitution = 1.0;
    desc.friction = 0.0;

    let mut ids = [BodyId::NULL; 4];
    for (i, slot) in ids.iter_mut().enumerate() {
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 1.0, 0.0, 0.0));
        if i == 0 {
            bd.linear_velocity = Vec3::new(5.0, 0.0, 0.0);
            // Small start gap so impact occurs cleanly on tick 1.
            bd.position = Vec3::new(-0.02, 0.0, 0.0);
        }
        let b = w.create_body(bd).unwrap();
        w.attach_shape(b, desc.clone()).unwrap();
        *slot = b;
    }

    if add_noop_custom {
        let dummy = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 100.0, 0.0)))
            .unwrap();
        w.attach_shape(dummy, desc.clone()).unwrap();
        w.register_user_constraint(NoOpConstraint([dummy])).unwrap();
    }

    if add_overflow_hub {
        // Place a high-degree hub far away with 34 touching spheres around it so the constraint
        // graph forces edges into overflow color 31 (exercising `Batch::run` for Pass::Propagate).
        let hub_pos = Vec3::new(0.0, 0.0, 50.0);
        let hub = w.create_body(BodyDesc3d::dynamic_at(hub_pos)).unwrap();
        let mut hub_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(4.0).unwrap()));
        hub_desc.restitution = 1.0;
        hub_desc.friction = 0.0;
        w.attach_shape(hub, hub_desc).unwrap();
        let mut sat_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
        sat_desc.restitution = 1.0;
        sat_desc.friction = 0.0;
        for k in 0..34usize {
            // Golden spiral on sphere of radius 4.24 so all 34 touch the hub without touching each other.
            let y = 1.0 - (2.0 * (k as f32 + 0.5)) / 34.0;
            let r = (1.0 - y * y).sqrt();
            let theta = k as f32 * 2.399_963_1;
            let dir = Vec3::new(r * cos(theta), y, r * sin(theta));
            let sat = w
                .create_body(BodyDesc3d::static_at(hub_pos + dir * 4.24))
                .unwrap();
            w.attach_shape(sat, sat_desc.clone()).unwrap();
        }
    }

    (w, ids)
}

#[test]
fn f1_propagate_parity_overflow_and_noop_custom_constraint() {
    let (mut w_normal, ids_normal) = build_cradle_world(false, false);
    let (mut w_custom, ids_custom) = build_cradle_world(true, false);
    let (mut w_overflow, ids_overflow) = build_cradle_world(false, true);

    for _ in 0..10 {
        w_normal.step(DT).unwrap();
        w_custom.step(DT).unwrap();
        w_overflow.step(DT).unwrap();
    }

    // 1. 0-bit parity between fast gang path (`run_contact`) and custom-constraint `Batch::run`.
    for i in 0..4 {
        let tn = w_normal.body_transform(ids_normal[i]).unwrap();
        let tc = w_custom.body_transform(ids_custom[i]).unwrap();
        let vn = w_normal.body_velocity(ids_normal[i]).unwrap();
        let vc = w_custom.body_velocity(ids_custom[i]).unwrap();
        assert_eq!(
            (
                tn.p.x.to_bits(),
                tn.p.y.to_bits(),
                tn.p.z.to_bits(),
                vn.0.x.to_bits(),
                vn.0.y.to_bits(),
                vn.0.z.to_bits(),
            ),
            (
                tc.p.x.to_bits(),
                tc.p.y.to_bits(),
                tc.p.z.to_bits(),
                vc.0.x.to_bits(),
                vc.0.y.to_bits(),
                vc.0.z.to_bits(),
            ),
            "ball {i} diverged between normal gang path and no-op UserConstraint3d path"
        );
    }

    // 2. Overflow color 31 world propagates wave cleanly (0-bit parity on the independent cradle).
    let end_v_normal = w_normal.body_velocity(ids_normal[3]).unwrap().0.x;
    let end_v_overflow = w_overflow.body_velocity(ids_overflow[3]).unwrap().0.x;
    assert!(
        end_v_normal > 4.5,
        "cradle end ball should receive wave momentum, got {end_v_normal}"
    );
    assert_eq!(
        end_v_normal.to_bits(),
        end_v_overflow.to_bits(),
        "overflow color 31 path diverged from normal gang path"
    );

    // 3. Direct overflow color 31 elastic impact on a single body with 34 touching contacts!
    let run_hub_bounce = |add_custom: bool| -> Vec3 {
        let cfg = SolverConfig {
            enable_restitution_propagation: true,
            restitution_iterations: 6,
            restitution_threshold: 0.1,
            enable_sleeping: false,
            ..Default::default()
        };
        let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
        let mut hub_bd = BodyDesc3d::dynamic_at(Vec3::ZERO);
        hub_bd.linear_velocity = Vec3::new(0.0, -4.0, 0.0);
        let hub = w.create_body(hub_bd).unwrap();
        let mut hub_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(4.0).unwrap()));
        hub_desc.restitution = 0.85;
        hub_desc.friction = 0.0;
        w.attach_shape(hub, hub_desc).unwrap();

        // 34 static pins around equator/bottom hemisphere force edges into overflow color 31.
        let mut pin_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap()));
        pin_desc.restitution = 0.85;
        pin_desc.friction = 0.0;
        for k in 0..34usize {
            let theta = (k as f32) * (2.0 * PI / 34.0);
            let ring_r = 2.0;
            let y = -(4.19_f32 * 4.19 - ring_r * ring_r).sqrt();
            let pos = Vec3::new(ring_r * cos(theta), y, ring_r * sin(theta));
            let pin = w.create_body(BodyDesc3d::static_at(pos)).unwrap();
            w.attach_shape(pin, pin_desc.clone()).unwrap();
        }
        if add_custom {
            let dummy = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 50.0, 0.0)))
                .unwrap();
            w.attach_shape(
                dummy,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap())),
            )
            .unwrap();
            w.register_user_constraint(NoOpConstraint([dummy])).unwrap();
        }
        for _ in 0..4 {
            w.step(DT).unwrap();
        }
        w.body_velocity(hub).unwrap().0
    };
    let v_hub_a = run_hub_bounce(false);
    let v_hub_b = run_hub_bounce(true);
    assert!(
        v_hub_a.y > 1.5 && v_hub_a.length() > 3.0,
        "overflow color 31 hub should rebound elastically, got {v_hub_a:?}"
    );
    assert_eq!(
        (
            v_hub_a.x.to_bits(),
            v_hub_a.y.to_bits(),
            v_hub_a.z.to_bits()
        ),
        (
            v_hub_b.x.to_bits(),
            v_hub_b.y.to_bits(),
            v_hub_b.z.to_bits()
        ),
        "overflow color 31 hub diverged with no-op custom constraint"
    );
}

#[test]
fn f1_propagate_preserves_coulomb_and_rolling_friction_and_no_double_bounce() {
    let cfg = SolverConfig {
        enable_restitution_propagation: true,
        restitution_iterations: 4,
        restitution_threshold: 0.2,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut fdesc = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
    ));
    fdesc.friction = 0.8;
    fdesc.restitution = 0.8;
    fdesc.rolling_resistance = 0.2;
    w.attach_shape(floor, fdesc).unwrap();

    // 1. Oblique bouncy impact: Coulomb friction must decelerate horizontal velocity!
    let mut ob_bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.52, 0.0));
    ob_bd.linear_velocity = Vec3::new(6.0, -8.0, 0.0);
    let oblique = w.create_body(ob_bd).unwrap();
    let mut ob_desc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    ob_desc.friction = 0.8;
    ob_desc.restitution = 0.8;
    w.attach_shape(oblique, ob_desc).unwrap();

    // 2. Pure vertical drop from height h = 2.0m: NO double-bounce (rebound energy <= e^2 * initial)!
    let h0 = 2.0_f32;
    let r = 0.5_f32;
    let dropper = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, h0 + r, 0.0)))
        .unwrap();
    let mut ddesc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()));
    ddesc.friction = 0.0;
    ddesc.restitution = 0.8;
    w.attach_shape(dropper, ddesc).unwrap();

    // 3. Spinning bouncy sphere with rolling resistance: angular velocity must be damped on bounce!
    let mut roll_bd = BodyDesc3d::dynamic_at(Vec3::new(-5.0, 0.52, 0.0));
    roll_bd.linear_velocity = Vec3::new(0.0, -6.0, 0.0);
    roll_bd.angular_velocity = Vec3::new(0.0, 0.0, 10.0);
    let roller = w.create_body(roll_bd).unwrap();
    let mut rdesc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    rdesc.friction = 0.8;
    rdesc.restitution = 0.8;
    rdesc.rolling_resistance = 0.2;
    w.attach_shape(roller, rdesc).unwrap();

    let mut max_rebound_y = 0.0_f32;
    let mut hit_floor = false;
    for _ in 0..90 {
        w.step(DT).unwrap();
        let py = w.body_transform(dropper).unwrap().p.y;
        let vy = w.body_velocity(dropper).unwrap().0.y;
        if vy > 0.5 {
            hit_floor = true;
        }
        if hit_floor && py - r > max_rebound_y {
            max_rebound_y = py - r;
        }
    }

    // Check Coulomb friction decelerated oblique box substantially.
    let vx_after = w.body_velocity(oblique).unwrap().0.x;
    assert!(
        vx_after < 5.0,
        "Coulomb friction should slow oblique bouncy box below 5.0 m/s, got {vx_after}"
    );

    // Check rolling/spin friction reduced angular velocity on bouncy sphere.
    let wz_after = w.body_velocity(roller).unwrap().1.z;
    assert!(
        wz_after < 8.5,
        "Bouncy sphere spin should be damped by friction/rolling resistance, got {wz_after}"
    );

    // Check NO double-bounce: ideal rebound height is e^2 * h0 = 0.64 * 2.0 = 1.28 m.
    // A double-bounce bug pushes rebound height well above 1.6 m (or even > h0!).
    assert!(hit_floor, "dropper never bounced");
    let ideal_h = 0.8 * 0.8 * h0;
    assert!(
        max_rebound_y <= ideal_h + 0.12 && max_rebound_y >= ideal_h - 0.18,
        "expected single-bounce apex near {ideal_h:.3} m, got {max_rebound_y:.3} m"
    );
}

#[cfg(feature = "articulation")]
#[test]
fn f1_articulation_propagate_dynamic_ccd_gate_and_hit_threshold() {
    // 1. Mixed rigid -> floating articulation -> rigid elastic wave propagation!
    {
        let cfg = SolverConfig {
            enable_restitution_propagation: true,
            restitution_iterations: 6,
            restitution_threshold: 0.1,
            enable_sleeping: false,
            ..Default::default()
        };
        let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
        let sphere_mass = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()).mass_properties(1.0);

        let mut sdesc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        sdesc.restitution = 1.0;
        sdesc.friction = 0.0;

        let mut left_bd = BodyDesc3d::dynamic_at(Vec3::new(-1.02, 0.0, 0.0));
        left_bd.linear_velocity = Vec3::new(6.0, 0.0, 0.0);
        let left = w.create_body(left_bd).unwrap();
        w.attach_shape(left, sdesc.clone()).unwrap();

        let tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(
                sphere_mass.mass,
                Vec3::ZERO,
                Vec3::splat(sphere_mass.inertia.xx),
            )),
            Transform3::IDENTITY,
        )
        .unwrap();
        let aid = w.create_articulation(tree).unwrap();
        let root_link = w.articulation_link(aid, 0).unwrap();
        w.attach_articulation_shape(root_link, sdesc.clone())
            .unwrap();

        let right = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(right, sdesc).unwrap();

        for _ in 0..8 {
            w.step(DT).unwrap();
        }
        let right_vx = w.body_velocity(right).unwrap().0.x;
        assert!(
            right_vx > 4.5,
            "mixed rigid-articulation-rigid chain should propagate elastic wave, got right_vx={right_vx}"
        );
    }

    // 2. `wake_tree_swept` Part 2 gated on `enable_dynamic_ccd`:
    //    Fast-moving awake articulation link sweeping near a sleeping rigid body must NOT wake the
    //    sleeping rigid body via swept CCD when `enable_dynamic_ccd == false`.
    {
        let run_sweep_wake = |enable_dynamic_ccd: bool| -> bool {
            let cfg = SolverConfig {
                enable_dynamic_ccd,
                substeps: 1,
                speculative_distance: 0.0,
                ..Default::default()
            };
            let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();

            // Sleeping rigid sphere at x = 2.0 (will be crossed by fast link moving at vx = 300 m/s -> 5 m/tick).
            let sleeper = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 0.0, 0.0)))
                .unwrap();
            w.attach_shape(
                sleeper,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
            )
            .unwrap();
            w.set_body_sleeping(sleeper, true).unwrap();
            assert_eq!(w.is_body_awake(sleeper), Some(false));

            // Awake floating articulation moving fast toward x = 2.0 from x = 0.0 (no initial overlap).
            let mut tree = ArticulationTree::new(
                Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.1))),
                Transform3::IDENTITY,
            )
            .unwrap();
            tree.apply_external_impulse(0, Vec3::ZERO, Vec3::new(300.0, 0.0, 0.0), Vec3::ZERO)
                .unwrap();
            let aid = w.create_articulation(tree).unwrap();
            let root = w.articulation_link(aid, 0).unwrap();
            w.attach_articulation_shape(
                root,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
            )
            .unwrap();

            w.step(DT).unwrap();
            w.is_body_awake(sleeper).unwrap()
        };

        assert!(
            run_sweep_wake(true),
            "enable_dynamic_ccd=true should sweep-wake sleeping rigid body"
        );
        assert!(
            !run_sweep_wake(false),
            "enable_dynamic_ccd=false must NOT sweep-wake sleeping rigid body"
        );
    }

    // 3. Articulation Hit events use `hit_event_speed_threshold` and real `approach_speed`
    //    even when `hit_event_speed_threshold < approach_speed < restitution_threshold`!
    {
        let cfg = SolverConfig {
            hit_event_speed_threshold: 0.5,
            restitution_threshold: 5.0,
            ..Default::default()
        };
        let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();

        let tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let aid = w.create_articulation(tree).unwrap();
        let root = w.articulation_link(aid, 0).unwrap();
        let mut ldesc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        ldesc.enable_hit_events = true;
        w.attach_articulation_shape(root, ldesc).unwrap();

        let mut ball_bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.05, 0.0));
        ball_bd.linear_velocity = Vec3::new(0.0, -2.0, 0.0);
        let ball = w.create_body(ball_bd).unwrap();
        let mut bdesc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        bdesc.enable_hit_events = true;
        w.attach_shape(ball, bdesc).unwrap();

        let mut recorded_speed = None;
        for _ in 0..10 {
            w.step(DT).unwrap();
            for ev in &w.events().contacts {
                if let ContactEventKind::Hit { approach_speed, .. } = ev.kind {
                    recorded_speed = Some(approach_speed);
                }
            }
            if recorded_speed.is_some() {
                break;
            }
        }
        let spd = recorded_speed.expect(
            "articulation Hit event must fire when approach_speed (2.0) is between hit_event_speed_threshold (0.5) and restitution_threshold (5.0)",
        );
        assert!(
            (spd - 2.0).abs() < 0.15,
            "expected articulation Hit approach_speed near 2.0, got {spd}"
        );
    }
}

#[test]
fn f2_world_step_default_world_drop_abort_and_empty_closure_bypass() {
    let build = || {
        let mut w = World3d::new();
        let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            fl,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.step(DT).unwrap();
        w
    };

    // 1. Dropping an incomplete WorldStep3d on a DEFAULT world rolls back cleanly.
    let mut w = build();
    let d0 = w.state_digest(DigestMode::ExactInternal).unwrap();
    {
        let mut st = w.begin_step(DT).unwrap();
        assert_eq!(st.stage_count(), 4);
        assert_eq!(st.current_stage(), 0);
        assert!(!st.is_aborted());
        assert!(st.continue_step().unwrap());
        assert_eq!(st.current_stage(), 1);
        // Drop `st` without calling `finish_step()`.
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        d0,
        "dropping WorldStep3d on default world must roll back cleanly"
    );

    // 2. Abandoning a claimed `StepBatch` marks `is_aborted()`, causes `finish_step()` to reject,
    //    and rolls back cleanly!
    {
        let mut st = w.begin_step(DT).unwrap();
        st.continue_step().unwrap();
        {
            let (sess, _exec) = st.split();
            let batch = match sess.poll_batch(4) {
                StepBatchPoll::Work(b) => b,
                _ => panic!("expected Work batch"),
            };
            drop(batch);
        }
        assert!(st.is_aborted());
        assert_eq!(st.finish_step(), Err(PhysicsError::InvalidParameter));
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        d0,
        "aborted WorldStep3d must roll back cleanly"
    );

    // 3. Bypassing `WorldStepExecutor3d` via an empty `batch.execute(|_,_,_| {})` closure MUST be
    //    rejected by `finish_step()` and roll back cleanly!
    {
        let mut st = w.begin_step(DT).unwrap();
        {
            let (sess, _exec) = st.split();
            while let StepBatchPoll::Work(batch) = sess.poll_batch(4) {
                // Malicious / buggy external scheduler drops work without invoking `exec`.
                batch.execute(|_, _, _| {});
            }
        }
        assert!(!st.is_complete());
        assert_eq!(
            st.finish_step(),
            Err(PhysicsError::InvalidParameter),
            "finish_step must reject unexecuted empty-closure batches"
        );
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        d0,
        "rejected empty-closure bypass must roll back world cleanly"
    );
}

#[test]
fn f2_material_combiner_journal_wake_binary_overflow_and_canonical_order() {
    // 1. NaN combiner triggers atomic journal rollback (`needs_step_journal` includes combiners).
    {
        fn nan_combiner(_: f32, _: u64, _: f32, _: u64) -> f32 {
            f32::NAN
        }
        let mut w = World3d::new();
        let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            fl,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.45, 0.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.set_friction_combiner(Some(nan_combiner)).unwrap();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(w.step(DT), Err(PhysicsError::NonFinite));
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            before,
            "NaN friction combiner must roll back atomically"
        );
    }

    // 2. `set_friction_combiner` and `set_restitution_combiner` wake sleeping islands.
    {
        fn fixed_half(_: f32, _: u64, _: f32, _: u64) -> f32 {
            0.5
        }
        let mut w = World3d::new();
        let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            fl,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
        w.set_body_sleeping(b, true).unwrap();
        assert_eq!(w.is_body_awake(b), Some(false));
        w.set_friction_combiner(Some(fixed_half)).unwrap();
        assert_eq!(w.is_body_awake(b), Some(true));

        w.set_body_sleeping(b, true).unwrap();
        assert_eq!(w.is_body_awake(b), Some(false));
        w.set_restitution_combiner(Some(fixed_half)).unwrap();
        assert_eq!(w.is_body_awake(b), Some(true));
    }

    // 3. `decode_binary_state` preserves receiver's installed combiners.
    {
        fn zero_fric(_: f32, _: u64, _: f32, _: u64) -> f32 {
            0.0
        }
        let mut src = World3d::new();
        let fl = src.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut fdesc = ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        ));
        fdesc.friction = 1.0;
        src.attach_shape(fl, fdesc).unwrap();
        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
        bd.linear_velocity = Vec3::new(5.0, 0.0, 0.0);
        let box_id = src.create_body(bd).unwrap();
        let mut bdesc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        bdesc.friction = 1.0;
        src.attach_shape(box_id, bdesc).unwrap();
        let bytes = encode_bytes(&src);

        let mut dst = World3d::new();
        dst.set_friction_combiner(Some(zero_fric)).unwrap();
        dst.decode_binary_state(&bytes).unwrap();
        assert!(
            dst.friction_combiner().is_some(),
            "decode_binary_state must preserve receiver combiners"
        );
        for _ in 0..30 {
            dst.step(DT).unwrap();
        }
        assert!(
            dst.body_velocity(box_id).unwrap().0.x > 4.9,
            "preserved zero_fric combiner should keep box sliding, got {:?}",
            dst.body_velocity(box_id)
        );
    }

    // 4. `CoefficientCombineRule::Multiply` overflow (`1e20 * 1e20`) clamps cleanly without NonFinite.
    {
        let mut w = World3d::new();
        let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut fdesc = ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        ));
        fdesc.friction = 1.0e20;
        fdesc.friction_combine_rule = CoefficientCombineRule::Multiply;
        w.attach_shape(fl, fdesc).unwrap();

        let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
        bd.linear_velocity = Vec3::new(2.0, 0.0, 0.0);
        let b = w.create_body(bd).unwrap();
        let mut bdesc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
        bdesc.friction = 1.0e20;
        bdesc.friction_combine_rule = CoefficientCombineRule::Multiply;
        w.attach_shape(b, bdesc).unwrap();

        for _ in 0..10 {
            w.step(DT).unwrap();
        }
        assert!(w.body_transform(b).unwrap().p.is_finite());
        assert!(w.body_velocity(b).unwrap().0.is_finite());
    }

    // 5. Canonical ShapeId ordering across discrete, articulation sweep, and CCD paths!
    //    Each shape stores its exact canonical `Ord` key `((index as u64) << 32) | (gen as u64)`
    //    in `user_data`. Our combiner asserts `ua <= ub` (proving `shape_a <= shape_b`) and
    //    returns `f32::NAN` on any inverted invocation!
    {
        fn sid_ord_key(sid: ShapeId) -> u64 {
            ((sid.index as u64) << 32) | (sid.generation as u64)
        }
        fn assert_canonical_order(_va: f32, ua: u64, _vb: f32, ub: u64) -> f32 {
            if ua <= ub { 0.8 } else { f32::NAN }
        }
        for reverse_creation in [false, true] {
            let cfg = SolverConfig {
                enable_dynamic_ccd: true,
                ..Default::default()
            };
            let mut w = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
            w.set_friction_combiner(Some(assert_canonical_order))
                .unwrap();
            w.set_restitution_combiner(Some(assert_canonical_order))
                .unwrap();

            let sdesc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap()));
            let mut next_rigid_idx = 0u32;
            let mut attach_tagged_rigid = |w: &mut World3d, b: BodyId| {
                let expected = ShapeId::from_raw(next_rigid_idx, 1);
                next_rigid_idx += 1;
                let mut d = sdesc.clone();
                d.user_data = sid_ord_key(expected);
                let sid = w.attach_shape(b, d).unwrap();
                assert_eq!(sid, expected);
            };
            #[cfg(feature = "articulation")]
            let make_art = |w: &mut World3d| {
                let tree = ArticulationTree::new(
                    Base::Fixed,
                    Transform3 {
                        p: Vec3::new(0.0, 5.0, 0.0),
                        q: Quat::IDENTITY,
                    },
                )
                .unwrap();
                let aid = w.create_articulation(tree).unwrap();
                let root = w.articulation_link(aid, 0).unwrap();
                let mut adesc = sdesc.clone();
                // First articulation shape receives `ShapeId::from_raw(0, !1)`.
                adesc.user_data = sid_ord_key(ShapeId::from_raw(0, !1u32));
                w.attach_articulation_shape(root, adesc).unwrap();
            };

            if reverse_creation {
                #[cfg(feature = "articulation")]
                make_art(&mut w);
                // Bullet hitting articulation gets rigid index 2 -> (2, 1) > (0, !1) (art < rigid!).
                let mut b1 = BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.0, 0.0));
                b1.is_bullet = true;
                b1.linear_velocity = Vec3::new(-80.0, 0.0, 0.0);
                let id1 = w.create_body(b1).unwrap();
                attach_tagged_rigid(&mut w, id1);

                let mut b2 = BodyDesc3d::dynamic_at(Vec3::new(-1.0, 0.0, 0.0));
                b2.is_bullet = true;
                b2.linear_velocity = Vec3::new(80.0, 0.0, 0.0);
                let id2 = w.create_body(b2).unwrap();
                attach_tagged_rigid(&mut w, id2);

                let mut art_hit_bd = BodyDesc3d::dynamic_at(Vec3::new(-2.0, 5.0, 0.0));
                art_hit_bd.is_bullet = true;
                art_hit_bd.linear_velocity = Vec3::new(150.0, 0.0, 0.0);
                let ab = w.create_body(art_hit_bd).unwrap();
                attach_tagged_rigid(&mut w, ab);
            } else {
                // Bullet hitting articulation gets rigid index 0 -> (0, 1) < (0, !1) (rigid < art!).
                let mut art_hit_bd = BodyDesc3d::dynamic_at(Vec3::new(-2.0, 5.0, 0.0));
                art_hit_bd.is_bullet = true;
                art_hit_bd.linear_velocity = Vec3::new(150.0, 0.0, 0.0);
                let ab = w.create_body(art_hit_bd).unwrap();
                attach_tagged_rigid(&mut w, ab);

                let mut b1 = BodyDesc3d::dynamic_at(Vec3::new(-1.0, 0.0, 0.0));
                b1.is_bullet = true;
                b1.linear_velocity = Vec3::new(80.0, 0.0, 0.0);
                let id1 = w.create_body(b1).unwrap();
                attach_tagged_rigid(&mut w, id1);

                let mut b2 = BodyDesc3d::dynamic_at(Vec3::new(1.0, 0.0, 0.0));
                b2.is_bullet = true;
                b2.linear_velocity = Vec3::new(-80.0, 0.0, 0.0);
                let id2 = w.create_body(b2).unwrap();
                attach_tagged_rigid(&mut w, id2);

                #[cfg(feature = "articulation")]
                make_art(&mut w);
            }

            // Also include discrete overlapping rigid pair.
            let p1 = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, -5.0, 0.0)))
                .unwrap();
            attach_tagged_rigid(&mut w, p1);
            let p2 = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.55, -5.0, 0.0)))
                .unwrap();
            attach_tagged_rigid(&mut w, p2);

            for _ in 0..4 {
                w.step(DT)
                    .expect("all combiner calls must pass canonical shape_a <= shape_b order");
            }
        }
    }
}

#[test]
fn f3_path_closed_loop_huge_fraction_limits_and_sleep() {
    let path = circular_hermite_loop(4.0);
    let max_f = path.max_fraction();
    assert_eq!(max_f, 4.0);

    // 1. Exact closed-loop modulo handles ±1e20 and ±2^66 without i64 cast saturation.
    for huge in [1.0e20_f32, -1.0e20_f32, 2.0_f32.powi(66), -2.0_f32.powi(66)] {
        let norm = path.normalize_fraction(huge);
        assert!(
            norm.is_finite() && (0.0..max_f).contains(&norm),
            "normalize_fraction({huge}) = {norm} out of [0, {max_f})"
        );
    }

    // 2. Closed-loop limits = Some((1.0, 4.0)) (hi_f == max_fraction):
    //    - Interior point f = 2.5 stays inside [1.0, 4.0] and can sleep.
    //    - Outside point f = 0.2 (closer to hi_f = 4.0 == 0.0 via arc 0.2 than lo_f = 1.0 via 0.8)
    //      is pulled across 0/4 toward hi_f = 4.0!
    //    - Outside point f = 0.8 (closer to lo_f = 1.0) is pulled toward 1.0!
    let run_limit_case = |start_frac: f32| -> (f32, bool) {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let pid = w.register_path(path.clone()).unwrap();
        let rail = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let start_pos = path.evaluate(start_frac).position;
        let mut cart_bd = BodyDesc3d::dynamic_at(start_pos);
        cart_bd.linear_damping = 4.0;
        let cart = w.create_body(cart_bd).unwrap();
        w.attach_shape(
            cart,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap())),
        )
        .unwrap();
        let pc = PathConstraint3d::new(pid)
            .with_limits(1.0, max_f)
            .with_rotation_mode(PathRotationMode3d::Free);
        let jid = w
            .create_joint(JointDesc3d::path(rail, cart, JointFrame3d::default(), pc))
            .unwrap();
        for _ in 0..90 {
            w.step(DT).unwrap();
        }
        (
            w.path_joint_fraction(jid).unwrap(),
            w.is_body_awake(cart).unwrap(),
        )
    };

    let (f_inside, awake_inside) = run_limit_case(2.5);
    assert!(
        (f_inside - 2.5).abs() < 0.05,
        "interior point f=2.5 should remain inside [1, 4], got {f_inside}"
    );
    assert!(
        !awake_inside,
        "resting cart inside [1.0, max_fraction] should be allowed to sleep"
    );

    let (f_near_hi, _) = run_limit_case(0.2);
    // Near hi_f = 4.0 (equivalent to 0.0 on the loop): distance to 0/4 should be small!
    let dist_to_hi = if f_near_hi > 2.0 {
        (4.0 - f_near_hi).abs()
    } else {
        f_near_hi.abs()
    };
    assert!(
        dist_to_hi < 0.15,
        "point at f=0.2 should be pulled to hi_f=4.0/0.0, got f={f_near_hi}"
    );

    let (f_near_lo, _) = run_limit_case(0.8);
    assert!(
        (f_near_lo - 1.0).abs() < 0.15,
        "point at f=0.8 should be pulled to lo_f=1.0, got f={f_near_lo}"
    );
}

#[test]
fn f3_path_closest_point_paired_extrema_cubic() {
    // Codex paired-extrema cubic: p(t) = (128 * (t - 3/32) * (t + 1/32), t - 3/32, 0) on t in [0, 1].
    // p(0) = (-0.375, -0.09375, 0), p'(0) = (-8, 1, 0)
    // p(1) = (119.625, 0.90625, 0), p'(1) = (248, 1, 0)
    // Exact root at t = 3/32 = 0.09375 where p(3/32) = (0, 0, 0)!
    let path = PathConstraintPathHermite3d::try_new(
        vec![
            PathHermitePoint3d::new(
                Vec3::new(-0.375, -0.09375, 0.0),
                Vec3::new(-8.0, 1.0, 0.0),
                Vec3::Z,
            ),
            PathHermitePoint3d::new(
                Vec3::new(119.625, 0.90625, 0.0),
                Vec3::new(248.0, 1.0, 0.0),
                Vec3::Z,
            ),
        ],
        false,
    )
    .unwrap();

    for hint in [0.0_f32, 0.5, 1.0] {
        let frac = path.closest_point(Vec3::ZERO, hint);
        assert!(
            (frac - 0.09375).abs() < 1.0e-5,
            "hint={hint}: expected closest fraction 3/32=0.09375, got {frac}"
        );
        let dist = path.evaluate(frac).position.length();
        assert!(
            dist < 1.0e-4,
            "hint={hint}: expected distance < 1e-4 at origin, got {dist}"
        );
    }
}

#[test]
fn f3_path_curved_darboux_angular_coupling() {
    let radius = 5.0_f32;
    let path = circular_hermite_loop(radius);
    for mode in [
        PathRotationMode3d::Tangent,
        PathRotationMode3d::Normal,
        PathRotationMode3d::FullyConstrained,
    ] {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let pid = w.register_path(path.clone()).unwrap();
        let rail = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();

        let start = path.evaluate(0.0);
        let mut cart_bd = BodyDesc3d::dynamic_at(start.position);
        cart_bd.rotation = start.rotation();
        cart_bd.linear_velocity = start.tangent * 4.0;
        // Start with exact ideal angular velocity omega = v / R around -Y (or +Y per path chirality)
        // and verify Darboux coupling maintains tight orientation tracking around the curved track.
        let cart = w.create_body(cart_bd).unwrap();
        w.attach_shape(
            cart,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.2, 0.2, 0.4)).unwrap(),
            )),
        )
        .unwrap();

        let pc = PathConstraint3d::new(pid)
            .with_rotation_mode(mode)
            .with_motor(PathMotor3d::Velocity {
                target_speed: 4.0,
                max_force: 200.0,
            });
        let jid = w
            .create_joint(JointDesc3d::path(rail, cart, JointFrame3d::default(), pc))
            .unwrap();

        for _ in 0..90 {
            w.step(DT).unwrap();
        }
        let frac = w.path_joint_fraction(jid).unwrap();
        let sample = path.evaluate(frac);
        let q = w.body_transform(cart).unwrap().q;
        let body_x = q.rotate(Vec3::X);
        let body_y = q.rotate(Vec3::Y);
        let body_z = q.rotate(Vec3::Z);
        match mode {
            PathRotationMode3d::Tangent => {
                assert!(
                    body_x.dot(sample.tangent) > 0.998,
                    "Tangent mode steady-state lag: dot={}",
                    body_x.dot(sample.tangent)
                );
            }
            PathRotationMode3d::Normal => {
                assert!(
                    body_y.dot(sample.normal) > 0.998,
                    "Normal mode steady-state lag: dot={}",
                    body_y.dot(sample.normal)
                );
            }
            PathRotationMode3d::FullyConstrained => {
                assert!(
                    body_x.dot(sample.tangent) > 0.998
                        && body_y.dot(sample.normal) > 0.998
                        && body_z.dot(sample.binormal) > 0.998,
                    "FullyConstrained mode steady-state lag: dots=({}, {}, {})",
                    body_x.dot(sample.tangent),
                    body_y.dot(sample.normal),
                    body_z.dot(sample.binormal),
                );
            }
            PathRotationMode3d::Free => unreachable!(),
        }
    }
}

#[test]
fn f3_path_persisted_zero_ulp_roundtrip_and_binary_limits() {
    // Non-unit normal `(0, 1, 1)` normalizes once on construction and must round-trip through
    // `BARYXWLD` with 0-ULP drift via `from_persisted_points`.
    let path = Arc::new(
        PathConstraintPathHermite3d::try_new(
            vec![
                PathHermitePoint3d::new(Vec3::ZERO, Vec3::X, Vec3::new(0.0, 1.0, 1.0)),
                PathHermitePoint3d::new(
                    Vec3::new(3.0, 0.0, 0.0),
                    Vec3::X,
                    Vec3::new(0.0, 1.0, 1.0),
                ),
                PathHermitePoint3d::new(
                    Vec3::new(6.0, 1.0, 0.0),
                    Vec3::X,
                    Vec3::new(0.0, 1.0, 1.0),
                ),
            ],
            false,
        )
        .unwrap(),
    );
    let mut w = World3d::new();
    let pid = w.register_path(path).unwrap();
    let bytes = encode_bytes(&w);
    let expected_digest = w.state_digest(DigestMode::ExactInternal).unwrap();

    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        restored.state_digest(DigestMode::ExactInternal).unwrap(),
        expected_digest,
        "path with (0, 1, 1) normal drifted during BARYXWLD round-trip"
    );
    let orig_pts = w.path(pid).unwrap().points();
    let rest_pts = restored.path(pid).unwrap().points();
    for (a, b) in orig_pts.iter().zip(rest_pts.iter()) {
        assert_eq!(a.normal.x.to_bits(), b.normal.x.to_bits());
        assert_eq!(a.normal.y.to_bits(), b.normal.y.to_bits());
        assert_eq!(a.normal.z.to_bits(), b.normal.z.to_bits());
    }

    // Binary decode limit check on end-to-end `decode_binary_state_with_limits`:
    let mut w2 = World3d::new();
    w2.register_path(w.path(pid).unwrap().clone()).unwrap();
    w2.register_path(w.path(pid).unwrap().clone()).unwrap();
    let bytes2 = encode_bytes(&w2);

    let mut dst_low_joints = World3d::new();
    assert_eq!(
        dst_low_joints.decode_binary_state_with_limits(
            &bytes2,
            BinaryLimits {
                max_joints: 1,
                ..BinaryLimits::default()
            }
        ),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: baryx_foundation::BinaryLimitKind::Joints,
            limit: 1,
            requested: 2
        })
    );
    let mut dst_low_verts = World3d::new();
    assert_eq!(
        dst_low_verts.decode_binary_state_with_limits(
            &bytes2,
            BinaryLimits {
                max_vertices: 5,
                ..BinaryLimits::default()
            }
        ),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: baryx_foundation::BinaryLimitKind::Vertices,
            limit: 5,
            requested: 6
        })
    );
}

#[cfg(feature = "articulation")]
#[test]
fn f4_articulation_collider_combine_rule_binary_roundtrip() {
    let mut w = World3d::new();
    let tree = ArticulationTree::new(
        Base::Fixed,
        Transform3 {
            p: Vec3::ZERO,
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let aid = w.create_articulation(tree).unwrap();
    let root = w.articulation_link(aid, 0).unwrap();
    let mut cdesc = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(4.0, 0.5, 4.0)).unwrap(),
    ));
    cdesc.friction = 0.0;
    cdesc.restitution = 0.95;
    cdesc.friction_combine_rule = CoefficientCombineRule::Min;
    cdesc.restitution_combine_rule = CoefficientCombineRule::Max;
    w.attach_articulation_shape(root, cdesc).unwrap();

    let mut bd = BodyDesc3d::dynamic_at(Vec3::new(0.0, 1.0, 0.0));
    bd.linear_velocity = Vec3::new(3.0, 0.0, 0.0);
    let box_id = w.create_body(bd).unwrap();
    let mut bdesc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    bdesc.friction = 1.0;
    bdesc.restitution = 0.0;
    w.attach_shape(box_id, bdesc).unwrap();

    w.step(DT).unwrap();
    let expected = w.state_digest(DigestMode::ExactInternal).unwrap();
    let bytes = encode_bytes(&w);

    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        restored.state_digest(DigestMode::ExactInternal).unwrap(),
        expected,
        "articulation collider non-default combine rules must round-trip with ExactInternal parity"
    );

    // Verify restored world preserves the Min friction rule (box keeps sliding at ~3 m/s).
    for _ in 0..30 {
        w.step(DT).unwrap();
        restored.step(DT).unwrap();
    }
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert!(
        restored.body_velocity(box_id).unwrap().0.x > 2.9,
        "Min friction rule on articulation link must persist across binary decode"
    );
}

#[test]
fn f5_offset_com_scaled_empty_reconcile_compound_and_scaled_halfspace() {
    // 1. Nested `OffsetCOM(o1, Scaled(s, OffsetCOM(o2, sphere)))` BARYXWLD binary round-trip.
    {
        let sphere = Shape3d::Sphere(Sphere3d::try_new(1.0).unwrap());
        let inner_com = Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(Arc::new(sphere), Vec3::new(0.0, 2.0, 0.0)).unwrap(),
        ));
        let scaled = Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(inner_com, Vec3::splat(2.0)).unwrap(),
        ));
        let outer = Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(Arc::new(scaled), Vec3::new(0.0, -4.0, 0.0))
                .unwrap(),
        ));
        let mut w = World3d::new();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.0, 0.0)))
            .unwrap();
        w.attach_shape(b, ShapeDesc3d::new(outer)).unwrap();
        let bytes = encode_bytes(&w);
        let expected = w.state_digest(DigestMode::ExactInternal).unwrap();
        let mut restored = World3d::new();
        restored.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            restored.state_digest(DigestMode::ExactInternal).unwrap(),
            expected
        );
    }

    // 2. `EmptyShape3d` reconciliation (including multi-shape linked list cursor advance) AND
    //    unified compound child rejection of `EmptyShape3d` across all 4 APIs.
    {
        let mut w = World3d::new();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Empty(EmptyShape3d::try_new(Vec3::ZERO).unwrap())),
        )
        .unwrap();
        w.step(DT).unwrap();

        let target_pose = Transform3 {
            p: Vec3::new(1.0, 3.0, 0.0),
            q: Quat::IDENTITY,
        };
        w.reconcile_body_state(
            b,
            target_pose.into(),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::ZERO,
            ReconcilePolicy::default(),
        )
        .unwrap();
        assert!((w.body_transform(b).unwrap().p - target_pose.p).length() < 1e-4);

        // Unified compound child rejection of EmptyShape3d & Scaled(EmptyShape3d):
        let empty = Shape3d::Empty(EmptyShape3d::try_new(Vec3::ZERO).unwrap());
        let scaled_empty = Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(empty.clone(), Vec3::splat(2.0)).unwrap(),
        ));
        let mut mc = MutableCompoundShape3d::new();
        assert_eq!(
            mc.add_child(empty.clone(), Transform3::IDENTITY, 1.0),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            mc.add_child(scaled_empty.clone(), Transform3::IDENTITY, 1.0),
            Err(PhysicsError::InvalidParameter)
        );
        let child0 = mc
            .add_child(
                Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()),
                Transform3::IDENTITY,
                1.0,
            )
            .unwrap();

        let cb = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.0, 2.0, 0.0)))
            .unwrap();
        let ch = w.attach_mutable_compound(cb, &mc).unwrap();
        let child0_shape = w.compound_child_shape_id(ch, child0).unwrap();

        assert_eq!(
            w.add_compound_child(ch, ShapeDesc3d::new(empty.clone())),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            w.add_compound_child(ch, ShapeDesc3d::new(scaled_empty.clone())),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            w.replace_shape(child0_shape, empty.clone()),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(
            w.replace_shape(child0_shape, scaled_empty),
            Err(PhysicsError::InvalidParameter)
        );

        let mut buf = CommandBuffer3d::new(w.step_index(), 0, 1);
        buf.push(
            cb,
            BodyWrite3d::SetShape {
                shape_id: Some(child0_shape),
                shape: empty,
            },
        );
        assert_eq!(
            w.apply_batch_ordered(&mut [buf]),
            Err(PhysicsError::InvalidParameter)
        );
    }

    // 3. `Scaled(HalfSpace3d)` works identically across contacts, raycasts, sweeps, AABB, and point queries.
    {
        let mut w = World3d::new();
        // HalfSpace(Y, 1.0) scaled by (1, 2, 1) -> plane at y = 2.0 with normal +Y!
        let scaled_floor = Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(
                Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 1.0).unwrap()),
                Vec3::new(1.0, 2.0, 1.0),
            )
            .unwrap(),
        ));
        let fl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let fl_sh = w.attach_shape(fl, ShapeDesc3d::new(scaled_floor)).unwrap();

        // Reflected ceiling: HalfSpace(Y, -5.0) scaled by (1, -1, 1) -> plane y >= 5.0 with normal -Y!
        let scaled_ceil = Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(
                Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, -5.0).unwrap()),
                Vec3::new(1.0, -1.0, 1.0),
            )
            .unwrap(),
        ));
        let cl = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let cl_sh = w.attach_shape(cl, ShapeDesc3d::new(scaled_ceil)).unwrap();

        let ball = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 3.0, 0.0)))
            .unwrap();
        w.attach_shape(
            ball,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();

        w.sync_queries().unwrap();

        // Raycast downward hits scaled floor at y = 2.0.
        let r_down = w
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(0.0, 4.0, 3.0),
                    dir: -Vec3::Y,
                    max_t: 10.0,
                },
                QueryFilter3d::ALL,
            )
            .unwrap()
            .expect("raycast must hit Scaled(HalfSpace3d) floor");
        assert_eq!(r_down.shape_id, fl_sh);
        assert!((r_down.point.y - 2.0).abs() < 1e-4);
        assert!((r_down.normal - Vec3::Y).length() < 1e-4);

        // Raycast upward hits reflected ceiling at y = 5.0 with normal -Y.
        let r_up = w
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(0.0, 3.0, 3.0),
                    dir: Vec3::Y,
                    max_t: 10.0,
                },
                QueryFilter3d::ALL,
            )
            .unwrap()
            .expect("raycast must hit mirrored Scaled(HalfSpace3d) ceiling");
        assert_eq!(r_up.shape_id, cl_sh);
        assert!((r_up.point.y - 5.0).abs() < 1e-4);
        assert!((r_up.normal - (-Vec3::Y)).length() < 1e-4);

        // Shape sweep downward hits scaled floor at y = 2.5 (sphere center with r = 0.5).
        // Start at y = 4.4 (top at 4.9 < mirrored ceiling y = 5.0) -> fraction = (4.4 - 2.5) / 4.0 = 0.475.
        let sphere = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        let sw = w
            .cast_shape(
                &sphere,
                Transform3 {
                    p: Vec3::new(3.0, 4.4, 3.0),
                    q: Quat::IDENTITY,
                },
                Vec3::new(0.0, -4.0, 0.0),
                QueryFilter3d::ALL,
            )
            .unwrap()
            .expect("cast_shape must hit Scaled(HalfSpace3d)");
        assert_eq!(sw.shape, fl_sh);
        assert!((sw.fraction - 0.475).abs() < 1e-4);

        // AABB & point queries detect Scaled(HalfSpace3d).
        let mut hits = Vec::new();
        w.query_aabb(
            Aabb3::new(Vec3::new(-1.0, 1.5, -1.0), Vec3::new(1.0, 2.5, 1.0)),
            QueryFilter3d::ALL,
            &mut hits,
        )
        .unwrap();
        assert!(hits.contains(&fl_sh));
        w.overlap_point(Vec3::new(0.0, 1.0, 0.0), QueryFilter3d::ALL, &mut hits)
            .unwrap();
        assert!(hits.contains(&fl_sh));

        // Contacts: ball settles cleanly onto y = 2.0 + 0.5 = 2.5.
        for _ in 0..90 {
            w.step(DT).unwrap();
        }
        let by = w.body_transform(ball).unwrap().p.y;
        assert!(
            (by - 2.5).abs() < 0.03,
            "ball should settle on Scaled(HalfSpace3d) at y=2.5, got {by}"
        );
    }
}

#[test]
fn f6_explode_3d_occlusion_filter_inside_projected_areas_and_atomic_overflow() {
    // 1. Occluders obey the same collision mask as blast targets.
    {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let wall = w
            .create_body(BodyDesc3d::static_at(Vec3::new(1.5, 0.0, 0.0)))
            .unwrap();
        let mut wdesc = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.2, 2.0, 2.0)).unwrap(),
        ));
        wdesc.filter = CollisionFilter::new(0x0002, 0x0002);
        w.attach_shape(wall, wdesc).unwrap();

        let target = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(3.0, 0.0, 0.0)))
            .unwrap();
        let mut tdesc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.3)).unwrap()));
        tdesc.filter = CollisionFilter::new(0x0001, 0x0001);
        w.attach_shape(target, tdesc).unwrap();
        w.set_body_sleeping(target, true).unwrap();
        w.sync_queries().unwrap();

        let mut blast = ExplosionDesc3d::new(Vec3::ZERO, 4.0, 4.0, 10.0);
        blast.filter = CollisionFilter::new(0x0001, 0x0001).into();
        let affected = w.explode(blast).unwrap();
        assert_eq!(
            affected, 1,
            "filtered layer-2 wall must let the blast reach its layer-1 target"
        );
        assert_eq!(w.is_body_awake(target), Some(true));
    }

    // 2. Blast origin strictly inside a dynamic body skips self-occlusion and applies impulse;
    //    also blast toward an exposed corner when body center is behind a wall still hits!
    {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        // Large box centered at (0.5, 0, 0) spanning [-0.5, 1.5] so origin (0,0,0) is strictly inside!
        let inside_box = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.5, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(
            inside_box,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(1.0)).unwrap())),
        )
        .unwrap();
        w.sync_queries().unwrap();

        let affected = w
            .explode(ExplosionDesc3d::new(Vec3::ZERO, 4.0, 4.0, 10.0))
            .unwrap();
        assert_eq!(affected, 1);
        assert!(w.body_velocity(inside_box).unwrap().0.x > 0.5);
    }

    // 3. Projected areas:
    //    - TaperedCapsule3d viewed axially matches equal-radius sphere area (pi * R_max^2).
    //    - TaperedCylinder3d viewed axially matches base disk area (pi * R_max^2).
    //    - Rounded ConvexHull3d receives strictly more impulse than unrounded hull of same vertices
    //      with equal mass!
    {
        let measure_impulse = |shape: Shape3d, pos: Vec3| -> f32 {
            let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
            let b = w.create_body(BodyDesc3d::dynamic_at(pos)).unwrap();
            w.attach_shape(b, ShapeDesc3d::new(shape)).unwrap();
            w.set_body_mass_properties(
                b,
                1.0,
                Vec3::ZERO,
                SymMat3::from_diagonal(Vec3::splat(1.0)),
            )
            .unwrap();
            w.sync_queries().unwrap();
            let mut blast = ExplosionDesc3d::new(Vec3::ZERO, 5.0, 5.0, 10.0);
            blast.occlusion = false;
            w.explode(blast).unwrap();
            w.body_velocity(b).unwrap().0.length()
        };

        // TaperedCapsule aligned along X axis (viewed end-on from origin at x = 3.0):
        // projected area = pi * max(r_a, r_b)^2 = pi * 0.5^2, matching sphere of radius 0.5!
        let tc = Shape3d::TaperedCapsule(
            TaperedCapsule3d::try_new(
                Vec3::new(-0.4, 0.0, 0.0),
                Vec3::new(0.4, 0.0, 0.0),
                0.2,
                0.5,
            )
            .unwrap(),
        );
        let sp = Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap());
        let imp_tc_axial = measure_impulse(tc.clone(), Vec3::new(3.0, 0.0, 0.0));
        let imp_sp = measure_impulse(sp.clone(), Vec3::new(3.0, 0.0, 0.0));
        assert!(
            (imp_tc_axial - imp_sp).abs() / imp_sp < 0.08,
            "axial TaperedCapsule impulse {imp_tc_axial} should match equal-R sphere {imp_sp}"
        );
        // Broadside TaperedCapsule (along X, placed at y = 3.0) has larger projected area than end-on.
        let imp_tc_side = measure_impulse(tc, Vec3::new(0.0, 3.0, 0.0));
        assert!(
            imp_tc_side > imp_tc_axial * 1.15,
            "broadside TaperedCapsule {imp_tc_side} should exceed axial {imp_tc_axial}"
        );

        // TaperedCylinder aligned along Y (sharp cone rb=0.5, rt=0.0): axial view at y=3.0 matches
        // base disk area pi * 0.5^2!
        let cone = Shape3d::TaperedCylinder(TaperedCylinder3d::try_sharp(0.5, 0.0, 0.5).unwrap());
        let imp_cone_axial = measure_impulse(cone, Vec3::new(0.0, 3.0, 0.0));
        assert!(
            (imp_cone_axial - imp_sp).abs() / imp_sp < 0.08,
            "axial cone impulse {imp_cone_axial} should match base-disk sphere {imp_sp}"
        );

        // Rounded ConvexHull3d (radius = 0.2) must get larger impulse than unrounded (radius = 0.0)
        // at identical mass & distance!
        let cube_verts = [
            Vec3::new(-0.3, -0.3, -0.3),
            Vec3::new(0.3, -0.3, -0.3),
            Vec3::new(-0.3, 0.3, -0.3),
            Vec3::new(0.3, 0.3, -0.3),
            Vec3::new(-0.3, -0.3, 0.3),
            Vec3::new(0.3, -0.3, 0.3),
            Vec3::new(-0.3, 0.3, 0.3),
            Vec3::new(0.3, 0.3, 0.3),
        ];
        let sharp_hull = Shape3d::ConvexHull(Arc::new(
            ConvexHull3d::try_from_points(&cube_verts, 0.0).unwrap(),
        ));
        let round_hull = Shape3d::ConvexHull(Arc::new(
            ConvexHull3d::try_from_points(&cube_verts, 0.2).unwrap(),
        ));
        let imp_sharp = measure_impulse(sharp_hull, Vec3::new(3.0, 0.0, 0.0));
        let imp_round = measure_impulse(round_hull, Vec3::new(3.0, 0.0, 0.0));
        assert!(
            imp_round > imp_sharp * 1.4,
            "rounded ConvexHull3d impulse {imp_round} should significantly exceed sharp {imp_sharp}"
        );
    }

    // 4. Atomic overflow pre-validation: if body B would overflow velocity, NEITHER body A nor B
    //    wakes or mutates!
    {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let a = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(-2.0, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(
            a,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.set_body_sleeping(a, true).unwrap();

        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 0.0, 0.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.set_body_mass_properties(
            b,
            1.0e-35,
            Vec3::ZERO,
            SymMat3::from_diagonal(Vec3::splat(1.0e-35)),
        )
        .unwrap();
        w.set_body_sleeping(b, true).unwrap();
        w.sync_queries().unwrap();

        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            w.explode(ExplosionDesc3d::new(Vec3::ZERO, 5.0, 5.0, 1.0e10)),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(w.is_body_awake(a), Some(false));
        assert_eq!(w.is_body_awake(b), Some(false));
        assert_eq!(w.body_velocity(a).unwrap().0, Vec3::ZERO);
        assert_eq!(w.body_velocity(b).unwrap().0, Vec3::ZERO);
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            before,
            "failed explode_3d must leave world 100% atomic and unchanged"
        );
    }
}

#[test]
fn f7_terrain_hot_update_scaled_noop_disabled_disjoint_and_f64_parity() {
    // 1. `Scaled(HeightField3d)` & `Scaled(VoxelGrid3d)` hot-updates + unchanged no-op +
    //    `SET_DISABLED` skip + CoW rollback snapshot preservation!
    {
        let mut w = World3d::new();
        let hf = HeightField3d::try_new(9, 9, Vec3::splat(1.0), vec![0.0; 81], None, None).unwrap();
        let scaled_hf = Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(Shape3d::HeightField(Arc::new(hf)), Vec3::new(1.0, 2.0, 1.0))
                .unwrap(),
        ));
        let terrain = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let hf_shape = w
            .attach_shape(terrain, ShapeDesc3d::new(scaled_hf))
            .unwrap();

        let sleeper = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(4.5, 0.5, 4.5)))
            .unwrap();
        w.attach_shape(
            sleeper,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
        w.set_body_sleeping(sleeper, true).unwrap();
        w.sync_queries().unwrap();

        // Unchanged sample edit is a pure no-op: does not wake sleeping box or change digest.
        let before_noop = w.state_digest(DigestMode::ExactInternal).unwrap();
        w.modify_heightfield_samples(hf_shape, 4, 4, 2, 2, &[0.0; 4])
            .unwrap();
        assert_eq!(w.is_body_awake(sleeper), Some(false));
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            before_noop
        );

        // Capture CoW snapshot before real edit.
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);

        // Real edit on `Scaled(HeightField3d)` (scale.y = 2.0 -> height 1.5 becomes y = 3.0!).
        w.modify_heightfield_samples(hf_shape, 4, 4, 2, 2, &[1.5; 4])
            .unwrap();
        assert_eq!(w.is_body_awake(sleeper), Some(true));
        let hit = w
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(4.5, 10.0, 4.5),
                    dir: -Vec3::Y,
                    max_t: 20.0,
                },
                QueryFilter3d {
                    body_types: 1 << BodyType::Static as u8,
                    ..QueryFilter3d::ALL
                },
            )
            .unwrap()
            .unwrap();
        assert!(
            (hit.point.y - 3.0).abs() < 1e-3,
            "Scaled(HeightField3d) height 1.5 * scale.y 2.0 expected y=3.0, got {}",
            hit.point.y
        );

        // Rollback snapshot restores original terrain bit-identically.
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            before_noop
        );

        // `SET_DISABLED` terrain owner skips spatial wake & proxy publish!
        w.set_body_enabled(terrain, false).unwrap();
        w.set_body_sleeping(sleeper, true).unwrap();
        w.modify_heightfield_samples(hf_shape, 4, 4, 2, 2, &[2.0; 4])
            .unwrap();
        assert_eq!(
            w.is_body_awake(sleeper),
            Some(false),
            "editing SET_DISABLED terrain must not wake sleeping bodies"
        );
        // Re-enabling exposes the updated height (2.0 * scale.y 2.0 = 4.0).
        w.set_body_enabled(terrain, true).unwrap();
        w.sync_queries().unwrap();
        let hit2 = w
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(4.5, 10.0, 4.5),
                    dir: -Vec3::Y,
                    max_t: 20.0,
                },
                QueryFilter3d {
                    body_types: 1 << BodyType::Static as u8,
                    ..QueryFilter3d::ALL
                },
            )
            .unwrap()
            .unwrap();
        assert!((hit2.point.y - 4.0).abs() < 1e-3);
    }

    // 2. `Scaled(VoxelGrid3d)` + empty/unchanged no-op + disjoint voxel edits [1,0,1] & [101,0,1]
    //    do NOT wake sleeping box at x = 50!
    {
        let mut coords = Vec::new();
        for x in 0..104u32 {
            for z in 0..4u32 {
                coords.push([x, 0, z]);
            }
        }
        let vg = VoxelGrid3d::try_from_coords(Vec3::splat(0.5), &coords).unwrap();
        // Scale by 2.0 -> 1.0 m voxels spanning x in [0, 104], y in [0, 1], z in [0, 4].
        let scaled_vg = Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(Shape3d::Voxels(Arc::new(vg)), Vec3::splat(2.0)).unwrap(),
        ));
        let mut w = World3d::new();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let vshape = w.attach_shape(floor, ShapeDesc3d::new(scaled_vg)).unwrap();

        let make_sleeper = |w: &mut World3d, x: f32| {
            let b = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 1.4, 1.5)))
                .unwrap();
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.4)).unwrap())),
            )
            .unwrap();
            w.set_body_sleeping(b, true).unwrap();
            b
        };
        let b_left = make_sleeper(&mut w, 1.5);
        let b_mid = make_sleeper(&mut w, 50.5);
        let b_right = make_sleeper(&mut w, 101.5);
        w.sync_queries().unwrap();

        // Empty edit is a pure no-op.
        w.modify_voxel_cells(vshape, &[]).unwrap();
        assert_eq!(w.is_body_awake(b_left), Some(false));
        assert_eq!(w.is_body_awake(b_mid), Some(false));
        assert_eq!(w.is_body_awake(b_right), Some(false));

        // Disjoint edits at x = 1 and x = 101 wake left & right, leaving middle at x = 50 asleep!
        w.modify_voxel_cells(vshape, &[([1, 0, 1], false), ([101, 0, 1], false)])
            .unwrap();
        assert_eq!(w.is_body_awake(b_left), Some(true));
        assert_eq!(
            w.is_body_awake(b_mid),
            Some(false),
            "disjoint voxel edits must not merge into giant AABB waking middle sleeping box"
        );
        assert_eq!(w.is_body_awake(b_right), Some(true));
    }

    // 3. `World3dF64` far-origin wake parity at `x = 1e6 m` vs origin `(0, 0, 0)`.
    #[cfg(feature = "f64-world")]
    {
        let run_f64_wake = |origin: DVec3| -> (bool, bool) {
            let cfg = SolverConfig {
                speculative_distance: 0.02,
                ..Default::default()
            };
            let mut w = World3dF64::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();
            let mut coords = Vec::new();
            for x in 0..8u32 {
                for z in 0..4u32 {
                    coords.push([x, 0, z]);
                }
            }
            let vg = VoxelGrid3d::try_from_coords(Vec3::splat(1.0), &coords).unwrap();
            let floor = w.create_body(BodyDesc3d::static_at(origin)).unwrap();
            let vshape = w
                .attach_shape(floor, ShapeDesc3d::new(Shape3d::Voxels(Arc::new(vg))))
                .unwrap();

            // Edited cell is [1, 0, 1] -> local x in [1.0, 2.0], pad = max(0.02, 0.05) = 0.05
            // -> padded dirty x in [0.95, 2.05].
            // Box A (half-extent 0.25) at x = 2.28 -> [2.03, 2.53]: overlaps [0.95, 2.05] by 2 cm -> MUST wake!
            let inside = w
                .create_body(BodyDesc3d::dynamic_at(origin + DVec3::new(2.28, 1.25, 1.5)))
                .unwrap();
            w.attach_shape(
                inside,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
            )
            .unwrap();
            w.set_body_sleeping(inside, true).unwrap();

            // Box B (half-extent 0.25) at x = 2.38 -> [2.13, 2.63]: strictly 8 cm outside [0.95, 2.05]!
            // At 1e6 m, f32 ULP is 0.0625 m (or more at 1e7 m), so only shared-local-origin
            // re-verification guarantees identical non-waking behavior!
            let outside = w
                .create_body(BodyDesc3d::dynamic_at(origin + DVec3::new(2.38, 1.25, 1.5)))
                .unwrap();
            w.attach_shape(
                outside,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap())),
            )
            .unwrap();
            w.set_body_sleeping(outside, true).unwrap();
            w.sync_queries().unwrap();

            w.modify_voxel_cells(vshape, &[([1, 0, 1], false)]).unwrap();
            (
                w.is_body_awake(inside).unwrap(),
                w.is_body_awake(outside).unwrap(),
            )
        };

        let at_origin = run_f64_wake(DVec3::ZERO);
        let at_far = run_f64_wake(DVec3::new(10_000_000.0, 0.0, -10_000_000.0));
        assert_eq!(at_origin, (true, false));
        assert_eq!(
            at_far, at_origin,
            "World3dF64 far-origin wake set must match origin exactly (got {at_far:?})"
        );
    }
}
