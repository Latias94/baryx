use super::*;

// ============================================================================
// Finding 6 [P1/P2]: UserConstraint2d ground-last order, impulse clamp &
// zero effective_mass, transitive wake closure, disabled endpoint, stationary kinematic
// ============================================================================

#[derive(Clone)]
struct DownwardPairPush {
    bodies: [BodyId; 2],
}

impl UserConstraint for DownwardPairPush {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        out.push(SolverOwner::Rigid(self.bodies[0].index));
        out.push(SolverOwner::Rigid(self.bodies[1].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let r = &mut ctx.rows_mut()[0];
        r.effective_mass = 1.0;
        r.min_impulse = -100.0;
        r.max_impulse = 100.0;
        r.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        // Applies a strong downward impulse to bodies[0] and upward to bodies[1].
        if ctx.use_bias {
            ctx.rows_mut()[0].impulse = 10.0;
        }
    }
}

impl UserConstraint2d for DownwardPairPush {
    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            (-Vec2::Y, 0.0)
        } else if body == self.bodies[1] {
            (Vec2::Y, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_u64(self.bodies[1].raw());
        Ok(())
    }
}

#[derive(Clone)]
struct ClampAndZeroMassCustom {
    bodies: [BodyId; 1],
}

impl UserConstraint for ClampAndZeroMassCustom {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        out.push(SolverOwner::Rigid(self.bodies[0].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let rows = ctx.rows_mut();
        // Row 0: clamped to [0, 1.0], callback tries to force 999.0.
        rows[0].effective_mass = 1.0;
        rows[0].min_impulse = 0.0;
        rows[0].max_impulse = 1.0;
        rows[0].softness = Softness::RIGID;
        // Row 1: effective_mass == 0.0 (inactive), callback tries to inject 50.0 along +Y!
        rows[1].effective_mass = 0.0;
        rows[1].min_impulse = -100.0;
        rows[1].max_impulse = 100.0;
        rows[1].softness = Softness::RIGID;
    }

    fn warm_start(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let rows = ctx.rows_mut();
        rows[0].impulse = 500.0;
        rows[1].impulse = 50.0;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let rows = ctx.rows_mut();
        rows[0].impulse = 999.0;
        rows[1].impulse = 50.0;
    }
}

impl UserConstraint2d for ClampAndZeroMassCustom {
    fn row_count(&self) -> usize {
        2
    }

    fn jacobian(&self, row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[0] {
            if row == 0 {
                (Vec2::X, 0.0)
            } else {
                (Vec2::Y, 0.0)
            }
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        Ok(())
    }
}

#[derive(Clone)]
struct PairLinkCustom {
    bodies: [BodyId; 2],
    body0_is_dynamic: bool,
    push_x: f32,
}

impl UserConstraint for PairLinkCustom {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn collect_dependencies(&self, out: &mut Vec<SolverOwner>) {
        if self.body0_is_dynamic {
            out.push(SolverOwner::Rigid(self.bodies[0].index));
        }
        out.push(SolverOwner::Rigid(self.bodies[1].index));
    }

    fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let r = &mut ctx.rows_mut()[0];
        r.effective_mass = 1.0;
        r.min_impulse = -10.0;
        r.max_impulse = 10.0;
        r.softness = Softness::RIGID;
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        ctx.rows_mut()[0].impulse = self.push_x;
    }
}

impl UserConstraint2d for PairLinkCustom {
    fn prevents_sleep(&self) -> bool {
        self.push_x != 0.0
    }

    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec2, f32) {
        if body == self.bodies[1] {
            (Vec2::X, 0.0)
        } else {
            (Vec2::ZERO, 0.0)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.bodies[0].raw());
        h.push_u64(self.bodies[1].raw());
        h.push_f32(self.push_x)
    }
}

#[test]
fn w2_06_custom_constraint_ground_last_clamp_transitive_wake_disabled_and_kinematic() {
    // Part A: Dynamic custom block runs BEFORE built-in ground contact (ground-last), so the
    // static floor catches a strong downward dynamic custom push in the very same substep.
    {
        let cfg = SolverConfig {
            enable_sleeping: false,
            substeps: 1,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(floor, box_desc(10.0, 0.5)).unwrap();
        let lower = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
            .unwrap();
        w.attach_shape(lower, box_desc(0.5, 0.5)).unwrap();
        let upper = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 3.0)))
            .unwrap();
        w.attach_shape(upper, box_desc(0.5, 0.5)).unwrap();
        w.register_user_constraint(DownwardPairPush {
            bodies: [lower, upper],
        })
        .unwrap();
        w.step(DT).unwrap();
        let (v_lower, _) = w.body_velocity(lower).unwrap();
        assert!(
            v_lower.y >= -0.05,
            "ground contact failed to catch dynamic custom push in same substep (ground-last violated): vy={}",
            v_lower.y
        );
    }

    // Part B: Custom row impulse clamped to `[min, max]` and `effective_mass == 0.0` zeroed.
    {
        let cfg = SolverConfig {
            enable_sleeping: false,
            substeps: 1,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap(); // area = 1.0 => mass = 1.0
        w.register_user_constraint(ClampAndZeroMassCustom { bodies: [b] })
            .unwrap();
        w.step(DT).unwrap();
        let (v, _) = w.body_velocity(b).unwrap();
        assert!(
            (v.x - 1.0).abs() < 1.0e-5,
            "custom row impulse was not clamped to max_impulse=1.0: vx={}",
            v.x
        );
        assert!(
            v.y.abs() < 1.0e-6,
            "inactive effective_mass==0.0 custom row leaked impulse: vy={}",
            v.y
        );
    }

    // Part C: Transitive dynamic support wake closure `A -> B -> C` even when `B -> C` is
    // registered BEFORE `A -> B`.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let mut desc = BodyDesc2d::dynamic_at(Vec2::ZERO);
        desc.start_asleep = true;
        let a = w.create_body(desc).unwrap();
        let b = w
            .create_body(BodyDesc2d {
                position: Vec2::new(5.0, 0.0),
                ..desc
            })
            .unwrap();
        let c = w
            .create_body(BodyDesc2d {
                position: Vec2::new(10.0, 0.0),
                ..desc
            })
            .unwrap();
        for body in [a, b, c] {
            w.attach_shape(body, circle_desc(0.4)).unwrap();
        }
        // Register B->C BEFORE A->B to guarantee fixed-point closure is order-independent.
        w.register_user_constraint(SimplePushCustom {
            bodies: [b],
            support: Some(c),
            force_y: 0.0,
        })
        .unwrap();
        w.register_user_constraint(SimplePushCustom {
            bodies: [a],
            support: Some(b),
            force_y: 0.0,
        })
        .unwrap();
        // Put A, B, C to sleep after registration; step once to verify they stay asleep.
        for body in [a, b, c] {
            w.set_body_sleeping(body, true).unwrap();
        }
        w.step(DT).unwrap();
        assert!(!w.is_body_awake(a).unwrap());
        assert!(!w.is_body_awake(b).unwrap());
        assert!(!w.is_body_awake(c).unwrap());

        // Now wake A only — B and C MUST both wake transitively on the very next tick!
        w.wake_body(a).unwrap();
        w.step(DT).unwrap();
        assert!(w.is_body_awake(b).unwrap(), "B did not wake from A -> B");
        assert!(
            w.is_body_awake(c).unwrap(),
            "C did not wake transitively from A -> B -> C"
        );
    }

    // Part D: Disabled permanent endpoint skips the entire block (no wake, no impulse).
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.0)))
            .unwrap();
        w.attach_shape(a, box_desc(0.5, 0.5)).unwrap();
        w.attach_shape(b, box_desc(0.5, 0.5)).unwrap();
        w.register_user_constraint(PairLinkCustom {
            bodies: [a, b],
            body0_is_dynamic: true,
            push_x: 5.0,
        })
        .unwrap();
        w.set_body_enabled(a, false).unwrap();
        w.step(DT).unwrap();
        let (vb, _) = w.body_velocity(b).unwrap();
        assert!(
            vb.length() < 1.0e-6,
            "disabled permanent endpoint still let custom block push B: vb={vb:?}"
        );
        // Sleeping B must stay asleep while A is disabled.
        w.set_body_sleeping(b, true).unwrap();
        w.step(DT).unwrap();
        assert!(!w.is_body_awake(b).unwrap());
    }

    // Part E: Stationary kinematic in custom constraint does NOT wake sleeping dynamic partner;
    // moving/teleported kinematic DOES wake it.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let kin = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
        w.attach_shape(kin, box_desc(0.5, 0.5)).unwrap();
        let dyn_b = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.0))
            })
            .unwrap();
        w.attach_shape(dyn_b, box_desc(0.5, 0.5)).unwrap();
        w.register_user_constraint(PairLinkCustom {
            bodies: [kin, dyn_b],
            body0_is_dynamic: false,
            push_x: 0.0,
        })
        .unwrap();
        w.set_body_sleeping(dyn_b, true).unwrap();

        // Stationary kinematic must NOT wake sleeping dynamic partner.
        w.step(DT).unwrap();
        assert!(
            !w.is_body_awake(dyn_b).unwrap(),
            "stationary kinematic woke sleeping dynamic custom partner"
        );

        // Moving kinematic MUST wake sleeping dynamic partner.
        w.set_body_velocity(kin, Vec2::new(1.0, 0.0), 0.0).unwrap();
        w.step(DT).unwrap();
        assert!(
            w.is_body_awake(dyn_b).unwrap(),
            "moving kinematic failed to wake sleeping dynamic custom partner"
        );
    }
}

// ============================================================================
// Finding 7 [P1]: `set_body_target_transform` exact substep rotation (90 deg,
// 1 and 4 substeps) aligned with `predicted_step_pose`
// ============================================================================

#[test]
fn w2_07_set_body_target_transform_90_deg_exact_1_and_4_substeps() {
    for substeps in [1u32, 4] {
        let cfg = SolverConfig {
            substeps,
            ..Default::default()
        };
        let mut w = World2d::try_with_config(Vec2::ZERO, cfg).unwrap();
        let k = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::new(1.0, 2.0)))
            .unwrap();
        // Attach an offset shape so non-zero local_center is also exercised.
        let mut sd = box_desc(0.5, 0.25);
        sd.local_transform = Transform2 {
            p: Vec2::new(0.4, -0.2),
            q: Rot2::IDENTITY,
        };
        w.attach_shape(k, sd).unwrap();

        let target = Transform2 {
            p: Vec2::new(3.0, -1.0),
            q: Rot2::from_radians(std::f32::consts::FRAC_PI_2),
        };
        w.set_body_target_transform(k, target, DT).unwrap();
        let predicted = w.predicted_step_pose(k, DT).unwrap();
        w.step(DT).unwrap();
        let actual = w.body_transform(k).unwrap();

        assert_eq!(
            actual, predicted,
            "predicted_step_pose diverged from step(dt) for substeps={substeps}"
        );
        assert!(
            (actual.p - target.p).length() < 1.0e-4,
            "translation error too large for substeps={substeps}: actual={:?}, target={:?}",
            actual.p,
            target.p
        );
        let rel = target.q.inv_mul(actual.q);
        let angle_err = baryx_foundation::math::atan2(rel.sin, rel.cos).abs();
        let tol = if substeps == 1 { 2.0e-4 } else { 1.0e-5 };
        assert!(
            angle_err < tol,
            "90-deg rotation error {angle_err} >= {tol} for substeps={substeps}"
        );
    }
}

// ============================================================================
// Finding 9 [P1/P2]: `apply_wind`, `explode`, `chain.rs`, and `Multiply`
// friction overflow guard
// ============================================================================

#[test]
fn w2_09_wind_clamps_drag_lift_angular_and_compound_once() {
    // 1. Pure lift (`drag = 0.0, lift = 50.0`) on an asymmetric tilted airfoil must be clamped
    // so body does not explode past wind speed while still producing non-zero lift.
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            rotation: Rot2::from_radians(0.35),
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    let s = w.attach_shape(b, box_desc(1.0, 0.1)).unwrap();
    // Establish an actual step dt of 0.1s (6x larger than default 1/60) to verify wind uses
    // the world's actual step dt rather than hardcoded 1/60!
    w.step(0.1).unwrap();
    w.apply_wind(s, WindDesc2d::new(Vec2::new(10.0, 0.0), 0.0, 50.0))
        .unwrap();
    w.step(0.1).unwrap();
    let (v, _) = w.body_velocity(b).unwrap();
    assert!(
        v.length() <= 10.05,
        "pure lift wind overshot wind speed with dt=0.1: v={v:?}"
    );
    assert!(
        v.y.abs() > 0.1,
        "pure lift wind produced no lift impulse: v={v:?}"
    );

    // 2. Multi-shape compound `apply_wind_to_body` clamps total impulse across all shapes once.
    let mut wc = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let comp = wc.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    for i in 0..4 {
        let mut sd = box_desc(0.5, 0.5);
        sd.local_transform.p = Vec2::new((i as f32 - 1.5) * 1.2, 0.0);
        wc.attach_shape(comp, sd).unwrap();
    }
    wc.step(DT).unwrap();
    wc.apply_wind_to_body(comp, WindDesc2d::new(Vec2::new(5.0, 0.0), 500.0, 500.0))
        .unwrap();
    wc.step(DT).unwrap();
    let (vc, ang_c) = wc.body_velocity(comp).unwrap();
    assert!(
        vc.length() <= 5.05 && ang_c.abs() < 20.0,
        "compound apply_wind_to_body overshot wind speed: v={vc:?}, ang={ang_c}"
    );

    // 3. Spinning body with offset fixture (distinct from body COM via central hub) accounts
    // for angular lever arm `v + w x r` and damps spin passively without overshoot.
    let mut ws = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let spin = ws
        .create_body(BodyDesc2d {
            angular_velocity: 20.0,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    let mut hub = circle_desc(0.5);
    hub.density = 50.0;
    ws.attach_shape(spin, hub).unwrap();
    let mut off = box_desc(0.5, 0.5);
    off.local_transform.p = Vec2::new(2.0, 0.0);
    off.density = 0.5;
    let ss = ws.attach_shape(spin, off).unwrap();
    ws.step(DT).unwrap();
    ws.apply_wind(ss, WindDesc2d::new(Vec2::ZERO, 200.0, 0.0))
        .unwrap();
    ws.step(DT).unwrap();
    let (_, ang_after) = ws.body_velocity(spin).unwrap();
    assert!(
        ang_after > -0.5 && ang_after < 19.5,
        "wind on spinning offset fixture failed to damp spin passively: ang={ang_after}"
    );
}

#[test]
fn w2_09_explode_sensor_only_atomic_finiteness_and_f64_far_origin() {
    // 1. SensorMode::Only returns Ok(0) immediately without waking any body.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let b = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.0))
            })
            .unwrap();
        let mut sd = circle_desc(0.5);
        sd.is_sensor = true;
        w.attach_shape(b, sd).unwrap();
        let mut desc = ExplosionDesc2d::new(Vec2::ZERO, 5.0, 0.0, 50.0);
        desc.filter.sensor_mode = SensorMode::Only;
        assert_eq!(w.explode(desc), Ok(0));
        assert!(!w.is_body_awake(b).unwrap());
    }

    // 2. Atomic finiteness: multi-shape body whose per-shape impulses are individually finite
    // but sum to +Inf MUST return Err(NonFinite) without waking or mutating ANY body.
    {
        let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
        let bystander = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(-1.0, 0.0))
            })
            .unwrap();
        w.attach_shape(bystander, circle_desc(0.5)).unwrap();

        let target = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(1.0, 0.0))
            })
            .unwrap();
        for y in [-0.25, 0.25] {
            let mut sd = box_desc(0.5, 0.2);
            sd.local_transform.p = Vec2::new(0.0, y);
            sd.density = 1.0e-3;
            w.attach_shape(target, sd).unwrap();
        }
        w.sync_queries().unwrap();
        let desc = ExplosionDesc2d::new(Vec2::ZERO, 5.0, 0.0, 1.0e38);
        assert_eq!(w.explode(desc), Err(PhysicsError::NonFinite));
        assert!(
            !w.is_body_awake(bystander).unwrap(),
            "bystander was woken before atomic explosion finiteness validation failed"
        );
        assert!(
            !w.is_body_awake(target).unwrap(),
            "target was woken before atomic explosion finiteness validation failed"
        );
        assert_eq!(w.body_velocity(bystander).unwrap().0, Vec2::ZERO);
        assert_eq!(w.body_velocity(target).unwrap().0, Vec2::ZERO);
    }

    // 3. World2dF64 far-origin (1e8 m) explode & apply_wind match origin behavior.
    #[cfg(feature = "f64-world")]
    {
        let far = DVec2::new(1.0e8, -1.0e8);
        let run_explode = |origin: DVec2, world_off: DVec2| {
            let mut w =
                World2dF64::try_with_origin(origin, Vec2::ZERO, SolverConfig::default()).unwrap();
            let b = w
                .create_body_f64(
                    world_off.offset(Vec2::new(2.0, 0.0)),
                    BodyDesc2d::dynamic_at(Vec2::ZERO),
                )
                .unwrap();
            w.attach_shape(b, circle_desc(0.5)).unwrap();
            let hit = w
                .explode(ExplosionDesc2d::new(world_off, 5.0, 0.0, 20.0))
                .unwrap();
            (hit, w.body_velocity(b).unwrap())
        };
        let (h0, v0) = run_explode(DVec2::ZERO, DVec2::ZERO);
        let (h1, v1) = run_explode(far, far);
        assert_eq!(h0, 1);
        assert_eq!(h1, 1);
        assert!((v0.0 - v1.0).length() < 1.0e-4);

        // Wind lever arm at far origin (1e8 m) computed in local space without f32 cancellation!
        let run_wind = |origin: DVec2| {
            let mut w =
                World2dF64::try_with_origin(origin, Vec2::ZERO, SolverConfig::default()).unwrap();
            let b = w
                .create_body_f64(origin, BodyDesc2d::dynamic_at(Vec2::ZERO))
                .unwrap();
            let mut sd = box_desc(0.5, 0.25);
            sd.local_transform.p = Vec2::new(0.0, 1.0);
            let s = w.attach_shape(b, sd).unwrap();
            w.apply_wind(s, WindDesc2d::new(Vec2::new(10.0, 0.0), 1.0, 0.0))
                .unwrap();
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            w.body_velocity(b).unwrap()
        };
        let w0 = run_wind(DVec2::ZERO);
        let w1 = run_wind(far);
        assert!(
            (w0.0 - w1.0).length() < 1.0e-5 && (w0.1 - w1.1).abs() < 1.0e-5,
            "World2dF64 far-origin wind diverged: origin={w0:?}, far={w1:?}"
        );
    }
}

#[test]
fn w2_09_chain_prevalidation_atomic_and_multiply_friction_finite() {
    // Part A: `chain.rs` pre-validates EVERY handle before mutating or detaching ANY segment.
    {
        let mut w = World2d::new();
        let ground = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let chain = w
            .attach_chain(
                ground,
                &ChainDesc2d::open(vec![
                    Vec2::new(0.0, 0.0),
                    Vec2::new(1.0, 0.0),
                    Vec2::new(2.0, 0.0),
                    Vec2::new(3.0, 0.0),
                ]),
            )
            .unwrap();
        let shapes = chain.shapes().to_vec();
        assert_eq!(shapes.len(), 3);

        // Replace the LAST segment handle with a Circle shape (not a ChainSegment).
        w.replace_shape(shapes[2], circle_desc(0.25).shape).unwrap();

        // `set_chain_all_materials` and `detach_chain` MUST reject atomically without touching shapes[0..2].
        let orig_f0 = w.shape(shapes[0]).unwrap().friction;
        assert_eq!(
            w.set_chain_all_materials(
                &chain,
                ChainMaterial2d {
                    friction: 0.9,
                    restitution: 0.5,
                    rolling_resistance: 0.1,
                    tangent_speed: 0.0,
                    ..Default::default()
                },
            ),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(w.shape(shapes[0]).unwrap().friction, orig_f0);
        assert_eq!(w.detach_chain(&chain), Err(PhysicsError::InvalidHandle));
        // Verify shapes[0] and shapes[1] are still live and unmodified!
        assert!(w.shape(shapes[0]).is_some());
        assert!(w.shape(shapes[1]).is_some());
        assert!(w.shape(shapes[2]).is_some());
    }

    // Part B: Quarantined chain owner rejected atomically.
    {
        let mut w = World2d::new();
        let kin = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::new(2.5e38, 0.0)))
            .unwrap();
        let chain = w
            .attach_chain(
                kin,
                &ChainDesc2d::open(vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0)]),
            )
            .unwrap();
        w.set_body_velocity(kin, Vec2::new(2.5e38, 0.0), 0.0)
            .unwrap();
        w.step(1.0).unwrap();
        assert!(
            !w.events().quarantined.is_empty(),
            "expected kinematic body to be quarantined"
        );
        assert_eq!(
            w.set_chain_all_materials(
                &chain,
                ChainMaterial2d {
                    friction: 0.5,
                    restitution: 0.2,
                    rolling_resistance: 0.0,
                    tangent_speed: 0.0,
                    ..Default::default()
                },
            ),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(w.detach_chain(&chain), Err(PhysicsError::InvalidParameter));
        assert!(w.shape(chain.shapes()[0]).is_some());
    }

    // Part C: `CoefficientCombineRule::Multiply` with `1e20 * 1e20` friction clamps cleanly to
    // finite `f32::MAX` without quarantine or binary encoding failure.
    {
        let mut w =
            World2d::try_with_config(Vec2::new(0.0, -9.81), SolverConfig::default()).unwrap();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        let mut fs = box_desc(10.0, 0.5);
        fs.friction = 1.0e20;
        let f_id = w.attach_shape(floor, fs).unwrap();
        w.set_shape_combine_rules(
            f_id,
            CoefficientCombineRule::Multiply,
            CoefficientCombineRule::Max,
        )
        .unwrap();

        let box_b = w
            .create_body(BodyDesc2d {
                linear_velocity: Vec2::new(2.0, -1.0),
                ..BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.49))
            })
            .unwrap();
        let mut bs = box_desc(0.5, 0.5);
        bs.friction = 1.0e20;
        let b_id = w.attach_shape(box_b, bs).unwrap();
        w.set_shape_combine_rules(
            b_id,
            CoefficientCombineRule::Multiply,
            CoefficientCombineRule::Max,
        )
        .unwrap();

        for _ in 0..5 {
            w.step(DT).unwrap();
            assert!(
                w.events().quarantined.is_empty(),
                "Multiply 1e20 * 1e20 friction triggered quarantine"
            );
        }
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes)
            .expect("binary encode must succeed with clamped finite Multiply friction");
        let mut roundtrip = World2d::new();
        roundtrip.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            roundtrip.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[test]
fn phase_i1_2d_3d_symmetry_mobility_shift_origin_debug_draw_and_reexports() {
    // 1. Unified Stage 1 re-exports are type-identical across crates.
    let _: baryx_2d::BinaryLimits = baryx_2d::foundation::binary::BinaryLimits::default();
    let _: baryx_2d::FeatureId = baryx_2d::geom::FeatureId::default();
    let _: baryx_2d::CompoundChildId = baryx_2d::foundation::id::CompoundChildId {
        index: 0,
        generation: 1,
    };
    let _: baryx_2d::BuoyancyWakePolicy = baryx_2d::core::BuoyancyWakePolicy::PreserveSleep;
    let _: baryx_2d::UserConstraintId = baryx_2d::core::UserConstraintId::from_raw(7);

    // 2. World2d::shift_origin auto-syncs queries; World2d::body_mobility_world matches
    // inverse_mass_at_point; debug_draw_relative_to / _in_bounds & remove_user_constraint work.
    #[derive(Clone)]
    struct ShiftCounter([BodyId; 1], u32);
    impl UserConstraint for ShiftCounter {
        fn bodies(&self) -> &[BodyId] {
            &self.0
        }
    }
    impl UserConstraint2d for ShiftCounter {
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec2, f32) {
            (Vec2::X, 0.)
        }
        fn shift_origin(
            &mut self,
            _: baryx_2d::foundation::math::DVec2,
        ) -> Result<(), PhysicsError> {
            self.1 += 1;
            Ok(())
        }
        fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
            h.push_u32(self.1);
            Ok(())
        }
    }

    let mut w = World2d::new();
    let dyn_b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(10.0, 2.0)))
        .unwrap();
    let mut off_shape = circle_desc(0.5);
    off_shape.local_transform.p = Vec2::new(0.25, -0.15);
    let shape_id = w.attach_shape(dyn_b, off_shape).unwrap();
    let static_b = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();

    let key = w
        .register_user_constraint(ShiftCounter([dyn_b], 0))
        .unwrap();
    w.shift_origin(Vec2::new(4.0, 1.0)).unwrap();
    assert_eq!(w.user_constraint::<ShiftCounter>(key).unwrap().1, 1);
    let ray = Ray2d {
        origin: Vec2::new(4.0, 0.85),
        dir: Vec2::X,
        max_t: 5.0,
    };
    let hit = w
        .cast_ray(ray, QueryFilter2d::ALL)
        .unwrap()
        .expect("World2d::shift_origin must sync_queries automatically");
    assert_eq!(hit.shape_id, shape_id);

    // Verify body_mobility_world matches inverse_mass_at_point.
    let (com, inv_m, inv_i) = w.body_mobility_world(dyn_b).unwrap();
    assert!(inv_m.x > 0.0 && inv_m.x == inv_m.y && inv_i > 0.0);
    let probe_pt = com + Vec2::new(0.3, 0.4);
    let dir = Vec2::new(0.6, 0.8);
    let r = probe_pt - com;
    let cross = r.perp_dot(dir);
    let from_mob = dir.dot(Vec2::new(dir.x * inv_m.x, dir.y * inv_m.y)) + inv_i * cross * cross;
    let from_query = w.inverse_mass_at_point(dyn_b, probe_pt, dir).unwrap();
    assert!((from_mob - from_query).abs() < 1.0e-6);
    assert_eq!(w.body_mobility_world(static_b).unwrap().1, Vec2::ZERO);
    assert_eq!(w.body_mobility_world(static_b).unwrap().2, 0.0);

    // Verify debug_draw_relative_to and debug_draw_relative_to_in_bounds.
    #[derive(Default)]
    struct Sink2d {
        points: Vec<Vec2>,
        lines: usize,
    }
    impl DebugDraw2d for Sink2d {
        fn line(&mut self, _a: Vec2, _b: Vec2, _color: u32) {
            self.lines += 1;
        }
        fn point(&mut self, p: Vec2, _size: f32, _color: u32) {
            self.points.push(p);
        }
    }
    let mut sink = Sink2d::default();
    let cam = Vec2::new(6.0, 1.0);
    w.debug_draw_relative_to(
        cam,
        DebugDrawFlags {
            bodies: true,
            ..Default::default()
        },
        &mut sink,
    );
    assert!(
        sink.points
            .iter()
            .any(|p| (*p - Vec2::ZERO).length() < 1.0e-4)
    );
    let mut culled = Sink2d::default();
    w.debug_draw_relative_to_in_bounds(
        cam,
        Some(Aabb2::new(Vec2::new(100.0, 100.0), Vec2::new(110.0, 110.0))),
        DebugDrawFlags {
            bodies: true,
            ..Default::default()
        },
        &mut culled,
    );
    assert!(culled.points.is_empty() && culled.lines == 0);

    // Verify remove_user_constraint removes the extension and rejects double removal.
    assert!(w.user_constraint::<ShiftCounter>(key).is_some());
    w.remove_user_constraint(key).unwrap();
    assert!(w.user_constraint::<ShiftCounter>(key).is_none());
    assert_eq!(
        w.remove_user_constraint(key),
        Err(PhysicsError::InvalidHandle)
    );

    // 3. World2dF64 forwarded mutators, visit_bodies_f64, body_mobility_world,
    // remove_user_constraint, and set_origin/shift_origin NOT firing constraint rebasing.
    #[cfg(feature = "f64-world")]
    {
        let origin = DVec2::new(1.0e6, -5.0e5);
        let mut wf =
            World2dF64::try_with_origin(origin, Vec2::new(0.0, -9.81), SolverConfig::default())
                .unwrap();

        let b1 = wf
            .create_body_f64(
                origin.offset(Vec2::new(1.0, 2.0)),
                BodyDesc2d::dynamic_at(Vec2::ZERO),
            )
            .unwrap();
        let b2 = wf
            .create_body_f64(
                origin.offset(Vec2::new(2.0, 2.0)),
                BodyDesc2d::dynamic_at(Vec2::ZERO),
            )
            .unwrap();
        wf.attach_shape(b1, circle_desc(0.5)).unwrap();
        wf.attach_shape(b2, circle_desc(0.5)).unwrap();
        let key = wf.register_user_constraint(ShiftCounter([b1], 0)).unwrap();
        wf.ignore_body_pair(b1, b2).unwrap();
        assert!(wf.is_body_pair_ignored(b1, b2));
        wf.remove_ignored_body_pair(b1, b2).unwrap();
        assert!(!wf.is_body_pair_ignored(b1, b2));

        wf.set_body_can_sleep(b1, false).unwrap();
        wf.set_body_bullet(b1, true).unwrap();
        wf.set_body_damping(b1, 0.2, 0.3).unwrap();
        wf.set_body_gravity_scale(b1, 0.5).unwrap();
        wf.set_body_mass_properties(b1, 4.0, Vec2::new(0.1, 0.0), 2.0)
            .unwrap();
        wf.set_body_type(b2, BodyType::Kinematic).unwrap();
        assert_eq!(wf.body_type(b2), Some(BodyType::Kinematic));
        wf.set_body_enabled(b2, false).unwrap();
        assert_eq!(wf.is_body_enabled(b2), Some(false));
        wf.set_body_enabled(b2, true).unwrap();

        let (com64, im64, ii64) = wf.body_mobility_world(b1).unwrap();
        assert!((com64.x - (origin.x + 1.1)).abs() < 1.0e-5);
        assert!((im64.x - 0.25).abs() < 1.0e-6 && (ii64 - 0.5).abs() < 1.0e-6);

        let mut visited = Vec::new();
        wf.visit_bodies_f64(|id, tf| visited.push((id, tf.p)));
        assert_eq!(visited.len(), 2);
        assert_eq!(visited[0].0, b1);
        assert!((visited[0].1.x - (origin.x + 1.0)).abs() < 1.0e-6);

        // Floating-origin rebase must NOT fire constraint rebasing on extensions!
        let pos_before = wf.body_transform_f64(b1).unwrap().p;
        wf.rebase_local_origin(DVec2::new(128.0, -64.0)).unwrap();
        wf.set_origin(origin).unwrap();
        assert_eq!(wf.user_constraint::<ShiftCounter>(key).unwrap().1, 0);
        assert_eq!(wf.body_transform_f64(b1).unwrap().p, pos_before);

        wf.step(DT).unwrap();
        assert!(wf.body_transform_f64(b1).unwrap().p.y < pos_before.y);

        wf.remove_user_constraint(key).unwrap();
        assert_eq!(
            wf.remove_user_constraint(key),
            Err(PhysicsError::InvalidHandle)
        );
    }
}
