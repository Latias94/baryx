use super::*;

#[derive(Clone)]
struct DeckBlock {
    members: Vec<BodyId>,
    active: Option<BodyId>,
    passive: Vec<BodyId>,
    prevent: bool,
    budget: u32,
    callbacks: u32,
}
impl DeckBlock {
    fn new(body: BodyId) -> Self {
        Self {
            members: vec![body],
            active: None,
            passive: Vec::new(),
            prevent: false,
            budget: 0,
            callbacks: 0,
        }
    }
}
impl UserConstraint for DeckBlock {
    fn bodies(&self) -> &[BodyId] {
        &self.members
    }
    fn prepare_step(&mut self, c: &mut ConstraintStageContext<'_>) {
        self.budget = c.substeps;
        self.callbacks = 0;
    }
    fn prepare_substep(&mut self, c: &mut ConstraintStageContext<'_>) {
        assert_eq!(self.budget, c.substeps);
        assert_eq!(c.substep, self.callbacks);
        self.callbacks += 1;
    }
    fn store_impulses(&mut self, c: &ConstraintStageContext<'_>) {
        assert_eq!(self.budget, c.substeps);
    }
}
impl UserConstraint3d for DeckBlock {
    fn prevents_sleep(&self) -> bool {
        self.prevent
    }
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        out.extend(self.active);
    }
    fn passive_dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        out.extend_from_slice(&self.passive);
    }
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (O, O)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.budget);
        h.push_u32(self.callbacks);
        Ok(())
    }
}
#[test]
fn manual_sleep_after_restore_follows_only_wake_edges() {
    let mut w = world();
    let [owner, active, passive] = [O, X, Y].map(|p| mass(&mut w, p, 1.));
    let mut block = DeckBlock::new(owner);
    block.active = Some(active);
    block.passive.push(passive);
    w.register_user_constraint(block).unwrap();
    w.step(DT).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    for restore in [false, true] {
        if restore {
            w.restore_snapshot(&snap).unwrap();
        }
        assert_eq!(w.stats().awake_island_count, 2);
        w.set_body_sleeping(owner, true).unwrap();
        assert_eq!(
            [owner, active, passive].map(|id| w.is_body_awake(id)),
            [Some(false), Some(false), Some(true)]
        );
    }
}
#[test]
fn moving_passive_support_does_not_delay_quiet_chassis_sleep() {
    let mut w = world();
    let [owner, deck] = [O, Y].map(|p| mass(&mut w, p, 1.));
    let mut block = DeckBlock::new(owner);
    block.passive.push(deck);
    w.register_user_constraint(block).unwrap();
    w.set_body_linear_velocity(deck, X).unwrap();
    for _ in 0..120 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.is_body_awake(owner), Some(false));
    assert_eq!(w.is_body_awake(deck), Some(true));
}
#[test]
fn disabled_permanent_member_suppresses_wakes_and_sleep_veto() {
    let mut w = world();
    let [a, b, c] = [O, Y, X].map(|p| mass(&mut w, p, 1.));
    let mut block = DeckBlock::new(a);
    block.members.push(b);
    block.active = Some(c);
    block.prevent = true;
    let id = w.register_user_constraint(block).unwrap();
    w.set_body_enabled(b, false).unwrap();
    w.set_body_sleeping(c, true).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.user_constraint::<DeckBlock>(id).unwrap().callbacks, 0);
    assert_eq!(w.is_body_awake(c), Some(false));
    w.set_body_sleeping(a, true).unwrap();
}
#[cfg(feature = "std")]
#[test]
fn sleeping_chassis_cannot_synchronize_independent_deck_budgets() {
    let run = |mode, pool: &dyn TaskScheduler| {
        let mut w = World3d::try_with_config(
            O,
            SolverConfig {
                simd_mode: mode,
                ..config()
            },
        )
        .unwrap();
        let owner = mass(&mut w, O, 1.);
        let slow = mass(&mut w, X, 1.);
        let mut body = BodyDesc3d::dynamic_at(Y);
        body.extra_substeps = 3;
        let fast = w.create_body(body).unwrap();
        let mut bridge = DeckBlock::new(owner);
        bridge.passive.extend([fast, slow]);
        w.register_user_constraint(bridge).unwrap();
        let probe = w.register_user_constraint(DeckBlock::new(slow)).unwrap();
        w.step_with_scheduler(DT, pool).unwrap();
        assert_eq!(w.user_constraint::<DeckBlock>(probe).unwrap().callbacks, 4);
        w.set_body_sleeping(owner, true).unwrap();
        w.step_with_scheduler(DT, pool).unwrap();
        assert_eq!(w.user_constraint::<DeckBlock>(probe).unwrap().callbacks, 1);
        assert_eq!(w.is_body_awake(fast), Some(true));
        digest(&w)
    };
    let expected = run(SimdMode::Scalar4, &InlineScheduler);
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(run(mode, &pool), expected);
        }
    }
}
#[test]
fn cancelled_distant_plane_offset_matches_local_bullet_stop() {
    let run = |height: f32| {
        let mut w = ccd();
        let mut ground = plane();
        ground.shape = Shape3d::HalfSpace(HalfSpace3d {
            normal: Y,
            offset: -height,
        });
        add(&mut w, BodyDesc3d::static_at(Y * height), ground);
        let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Y * 1.25), sphere(0.25));
        w.set_body_bullet(b, true).unwrap();
        w.set_body_linear_velocity(b, -Y * 150.).unwrap();
        w.step(DT).unwrap();
        pos(&w, b)
    };
    let local = run(0.);
    assert!(local.y > 0.2);
    assert_eq!(run(16_777_216.), local);
}

#[test]
fn visitor_crosses_sensor_after_its_carrier_hits_a_wall() {
    let mut w = ccd();
    let mut b = BodyDesc3d::dynamic_at(-X);
    b.linear_velocity = X * (4. / DT);
    b.is_bullet = true;
    let (carrier, _) = add(&mut w, b, sphere(0.1));
    let mut sensor = sphere(0.05);
    sensor.is_sensor = true;
    sensor.local_transform.p = Y * 2.;
    let sid = w.attach_shape(carrier, sensor).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(X * 0.2),
        cuboid(Vec3::splat(0.1)),
    );
    let (visitor, vid) = add(&mut w, BodyDesc3d::kinematic_at(Y), sphere(0.05));
    w.set_kinematic_target(visitor, Y * 2.5, Quat::IDENTITY)
        .unwrap();
    w.step(DT).unwrap();
    assert!(pos(&w, carrier).x.abs() < 0.01);
    assert_eq!(
        w.events()
            .sensors
            .iter()
            .filter(|e| e.sensor_shape == sid && e.visitor_shape == vid)
            .map(|e| e.entered)
            .collect::<Vec<_>>(),
        [true, false]
    );
}

#[test]
fn kinematic_carry_sweeps_non_bullet_dynamic_target() {
    let mut w = ccd();
    let (plate, _) = add(
        &mut w,
        BodyDesc3d::kinematic_at(-X * 2.),
        cuboid(Vec3::new(0.1, 1., 1.)),
    );
    let (carried, _) = add(&mut w, BodyDesc3d::dynamic_at(O), sphere(0.25));
    let (target, _) = add(&mut w, BodyDesc3d::dynamic_at(X * 1.5), sphere(0.25));
    w.set_kinematic_target(plate, X * 3., Quat::IDENTITY)
        .unwrap();
    w.step(DT).unwrap();
    let gap = pos(&w, target).x - pos(&w, carried).x;
    assert!(gap >= 0.49, "{gap}");
    assert!(vel(&w, target).x > 0.);
}

#[test]
fn serial_non_bullet_impact_precedes_resting_pair_in_binary_state() {
    let mut w = world();
    // A stationary kinematic keeps the serial finalizer active without a moving track.
    let (fast, fast_shape) = add(&mut w, BodyDesc3d::dynamic_at(-X * 2.), sphere(0.25));
    let (_, wall) = add(&mut w, BodyDesc3d::static_at(O), sphere(0.25));
    let (_, floor) = add(&mut w, BodyDesc3d::kinematic_at(Y * 5.), sphere(0.5));
    let (_, resting) = add(&mut w, BodyDesc3d::dynamic_at(Y * 6.), sphere(0.5));
    w.step(DT).unwrap();
    assert!(w.manifold_count(floor, resting) > 0);
    w.set_body_linear_velocity(fast, X * (4. / DT)).unwrap();
    w.step(DT).unwrap();
    assert!(
        w.events()
            .contacts
            .iter()
            .any(|e| e.shape_a == fast_shape && e.shape_b == wall)
    );
    assert!(w.manifold_count(floor, resting) > 0);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut copy = world();
    copy.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        copy.state_digest(DigestMode::ExactInternal).unwrap(),
        w.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[test]
fn crossing_kinematic_blocks_carry_with_linear_and_reused_awake_tree() {
    let run = |padding| {
        let mut w = ccd();
        let (plate, _) = add(
            &mut w,
            BodyDesc3d::kinematic_at(-X * 2.),
            cuboid(Vec3::new(0.1, 1., 1.)),
        );
        let (carried, _) = add(&mut w, BodyDesc3d::dynamic_at(O), sphere(0.25));
        let (blocker, obstacle) = add(
            &mut w,
            BodyDesc3d::kinematic_at(X * 1.5 - Y * 3.15),
            sphere(0.25),
        );
        for i in 0..padding {
            add(
                &mut w,
                BodyDesc3d::dynamic_at(Y * (10. + i as f32)),
                sphere(0.1),
            );
        }
        w.set_kinematic_target(plate, X * 3., Quat::IDENTITY)
            .unwrap();
        w.set_kinematic_target(blocker, X * 1.5 + Y * 1.85, Quat::IDENTITY)
            .unwrap();
        w.step(DT).unwrap();
        assert!(
            w.events()
                .contacts
                .iter()
                .any(|e| [e.shape_a, e.shape_b].contains(&obstacle)),
            "{:?}",
            pos(&w, carried)
        );
        (pos(&w, carried), vel(&w, carried))
    };
    assert_eq!(run(0), run(20));
}

#[test]
fn offset_sensor_follows_wall_slide_and_rejects_endpoint_chord() {
    for awake in [false, true] {
        let mut w = ccd();
        let mut body = BodyDesc3d::dynamic_at(-X);
        body.linear_velocity = (X + Y) * (4. / DT);
        body.is_bullet = true;
        let (carrier, _) = add(&mut w, body, sphere(0.1));
        let mut sensor = sphere(0.05);
        sensor.is_sensor = true;
        sensor.local_transform.p = Z * 2.;
        let sid = w.attach_shape(carrier, sensor).unwrap();
        add(
            &mut w,
            BodyDesc3d::static_at(X * 0.2),
            cuboid(Vec3::new(0.1, 5., 0.5)),
        );
        let visitors = [(-0.5, 0.5), (0., 2.), (-0.5, 2.)].map(|(x, y)| {
            let p = Vec3::new(x, y, 2.);
            add(
                &mut w,
                if awake {
                    BodyDesc3d::dynamic_at(p)
                } else {
                    BodyDesc3d::static_at(p)
                },
                sphere(0.05),
            )
            .1
        });
        w.step(DT).unwrap();
        assert!(
            (pos(&w, carrier) - Y * 4.).length() < 0.01,
            "{:?}",
            pos(&w, carrier)
        );
        let passes = visitors.map(|v| {
            w.events()
                .sensors
                .iter()
                .filter(|e| e.sensor_shape == sid && e.visitor_shape == v)
                .map(|e| e.entered)
                .collect::<Vec<_>>()
        });
        assert_eq!(
            passes,
            [vec![true, false], vec![true, false], vec![]],
            "awake={awake}"
        );
    }
}
