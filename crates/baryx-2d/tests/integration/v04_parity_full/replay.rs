use super::*;

// ============================================================================
// UserConstraint2d + CustomConstraintRegistry2d + Pull-Step + Multi-Layer Suite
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

impl UserConstraint2d for VelocityServo2d {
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

    // Pogo + Mover + Filter + Unified JointSpring2d + Concave decomposed body + UserConstraint2d.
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
    w.register_user_constraint(VelocityServo2d {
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
    let ref_digest = baseline.state_digest(DigestMode::ExactInternal).unwrap();
    // Verify UserConstraint2d actually drove servo_body velocity toward +3.0 m/s.
    let servo_vx = baseline.body_velocity(servo_body).unwrap().0.x;
    assert!(
        abs_f32(servo_vx - 3.0) < 0.25,
        "UserConstraint2d VelocityServo2d vx = {servo_vx} vs 3.0"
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
            pw.state_digest(DigestMode::ExactInternal).unwrap(),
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
                w.state_digest(DigestMode::ExactInternal).unwrap(),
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
        mpw.state_digest(DigestMode::ExactInternal).unwrap(),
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
                w.rebase_local_origin(DVec2::new(1000.0, -500.0)).unwrap();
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
        world.step(DT).unwrap();
    }

    // 1. Rollback snapshot capture -> advance -> restore -> replay must be 0-bit identical.
    let mut snap = World2dSnapshot::default();
    world.capture_snapshot(&mut snap);
    for _ in 0..15 {
        world.apply_wind(wheel_shape, wind).unwrap();
        world.step(DT).unwrap();
    }
    let expected_after = world.state_digest(DigestMode::ExactInternal).unwrap();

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
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        decoded.state_digest(DigestMode::ExactInternal).unwrap()
    );

    // Advance both restored and binary-decoded worlds 15 more ticks -> 0-bit match!
    for _ in 0..15 {
        world.apply_wind(wheel_shape, wind).unwrap();
        world.step(DT).unwrap();
        decoded.apply_wind(wheel_shape, wind).unwrap();
        decoded.step(DT).unwrap();
    }
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        expected_after,
        "rollback replay diverged"
    );
    assert_eq!(
        decoded.state_digest(DigestMode::ExactInternal).unwrap(),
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
    w.register_user_constraint(VelocityServo2d {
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
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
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
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );
}
