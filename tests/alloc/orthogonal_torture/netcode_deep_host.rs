//! Fixed-tick host integration. Step N consumes input N and produces snapshot N.

use super::{DT, GRAVITY_2D, GRAVITY_3D};
use baryx::{
    OverThresholdAction, RollbackParticipant, TransactionError,
    character::{
        CharacterSettings2d, CharacterSettings3d, CharacterSnapshot2d, CharacterSnapshot3d,
        CharacterVirtual2d, CharacterVirtual3d, UpdateSettings,
    },
    core::{
        rollback::{RollbackRing, RollbackSnapshot},
        solver_sets::SolverConfig,
    },
    d2::{
        self, BodyDesc2d, Box2d, Circle2d, Shape2d, ShapeDesc2d, SyncTransactionScratch2d, Vec2,
        World2d, World2dSnapshot,
    },
    d3::{
        BinaryLimits, BodyDesc3d, BodyId, Box3d, CommandBuffer3d, CustomConstraintRegistry3d,
        DigestMode, JointDesc3d, JointFrame3d, Quat, ReconcileOutcome, ReconcilePolicy, Shape3d,
        ShapeDesc3d, Sphere3d, SyncTransactionScratch3d, Vec3, World3d, World3dSnapshot,
        WorldStateDiff3d, diff_world_state_3d,
    },
    foundation::{
        hash::{DeterminismLog, DeterminismStage},
        simd::SimdMode,
    },
    math::sin_cos,
    vehicle::{
        DifferentialDesc, DifferentialKind, Gear, VehicleCodec3d, VehicleController3d,
        VehicleDesc3d, VehicleInput, WheelCorrection3d, WheelDesc3d, WheelReconcileTolerance,
    },
};

const WINDOW: usize = 64;
const RING_SLOTS: usize = WINDOW + 1;
const TICKS: usize = 272;
const JOIN: usize = 120;
const FAULT: usize = 150;

fn soft_policy() -> ReconcilePolicy {
    ReconcilePolicy {
        on_exceed_threshold: OverThresholdAction::RejectWithoutMutation,
        ..Default::default()
    }
}

#[derive(Default)]
struct HostFrame {
    world: World3dSnapshot,
    actor: CharacterSnapshot3d,
}

impl RollbackSnapshot for HostFrame {
    fn step_index(&self) -> u64 {
        self.world.tick()
    }
}

struct Host {
    world: World3d,
    actor: CharacterVirtual3d,
    car: VehicleController3d,
    commands: CommandBuffer3d,
    chassis: BodyId,
    ball: BodyId,
    lift: BodyId,
}

fn add_box(world: &mut World3d, desc: BodyDesc3d, half: Vec3, density: f32) -> BodyId {
    let id = world.create_body(desc).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
    shape.density = density;
    world.attach_shape(id, shape).unwrap();
    id
}

fn reserve_arena(world: &mut World3d) {
    // Floor, two ramps, lift, ball, cargo, pendulum and chassis, one shape each.
    assert_eq!(world.body_count(), 8);
    world.validate_rollback_capacity(8, 8, 8, 8).unwrap();
    world.reserve_rollback_capacity(8, 8, 8, 8).unwrap();
}

impl Host {
    fn new(simd_mode: SimdMode) -> Self {
        let mut world = World3d::try_with_config(
            GRAVITY_3D,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = add_box(
            &mut world,
            BodyDesc3d::static_at(Vec3::new(0., -0.5, 0.)),
            Vec3::new(24., 0.5, 64.),
            1.,
        );
        for sign in [-1., 1.] {
            let mut ramp = BodyDesc3d::static_at(Vec3::new(-5. + sign * 1.95, 0.28, 3.));
            ramp.rotation = Quat::from_axis_angle(Vec3::Z, -sign * 0.19);
            add_box(&mut world, ramp, Vec3::new(2., 0.1, 1.5), 1.);
        }
        let lift = add_box(
            &mut world,
            BodyDesc3d::kinematic_at(Vec3::new(4., 1., 0.)),
            Vec3::new(1.6, 0.2, 1.6),
            1.,
        );
        let ball = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0., 0.45, -3.)))
            .unwrap();
        world
            .attach_shape(
                ball,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.45).unwrap())),
            )
            .unwrap();
        add_box(
            &mut world,
            BodyDesc3d::dynamic_at(Vec3::new(4., 1.6, 0.)),
            Vec3::splat(0.4),
            1.,
        );
        let bob = add_box(
            &mut world,
            BodyDesc3d::dynamic_at(Vec3::new(-2., 3., -6.)),
            Vec3::splat(0.3),
            2.,
        );
        world
            .create_joint(JointDesc3d::spherical(
                floor,
                bob,
                JointFrame3d {
                    local_anchor_a: Vec3::new(-3., 4.5, -6.),
                    local_anchor_b: Vec3::new(-1., 1., 0.),
                    ..Default::default()
                },
            ))
            .unwrap();
        let chassis = add_box(
            &mut world,
            BodyDesc3d::dynamic_at(Vec3::new(10., 0.85, -12.)),
            Vec3::new(0.8, 0.2, 1.5),
            500.,
        );
        let wheels = [(-0.8, 1.2), (0.8, 1.2), (-0.8, -1.2), (0.8, -1.2)].map(|(x, z)| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0., z));
            wheel.steer = z > 0.;
            wheel
        });
        let mut desc = VehicleDesc3d::new(wheels.into());
        desc.differentials.push(DifferentialDesc {
            left: 2,
            right: 3,
            kind: DifferentialKind::Open,
            torque_share: 1.,
        });
        let car = VehicleController3d::register(&mut world, 1, chassis, desc).unwrap();
        let actor =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-10., 0.85, 3.))
                .unwrap();
        reserve_arena(&mut world);
        Self {
            world,
            actor,
            car,
            commands: CommandBuffer3d::default(),
            chassis,
            ball,
            lift,
        }
    }

    fn join(&self) -> Self {
        let mut registry = CustomConstraintRegistry3d::new();
        registry
            .register(VehicleCodec3d::<Vec3>::default())
            .unwrap();
        let mut wire = Vec::new();
        self.world
            .encode_binary_state_with_registry(&mut wire, &registry)
            .unwrap();
        assert!(wire.starts_with(b"BARYXWLD"));
        let mut world = World3d::new();
        world
            .decode_binary_state_with_registry_and_limits(&wire, &registry, BinaryLimits::default())
            .unwrap();
        let key = world
            .constraint_handle(self.car.constraint_id().raw())
            .unwrap();
        let car = VehicleController3d::rebind(&world, key, Default::default()).unwrap();
        // The actor travels in the host payload, separately from world-owned constraints.
        let mut bytes = Vec::new();
        RollbackParticipant::<Vec3>::capture_state(&self.actor, &mut bytes);
        let mut actor =
            CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::ZERO).unwrap();
        let participant: &mut dyn RollbackParticipant<Vec3> = &mut actor;
        participant.validate_state(&bytes).unwrap();
        participant.restore_state(&bytes).unwrap();
        reserve_arena(&mut world);
        let peer = Self {
            world,
            actor,
            car,
            commands: CommandBuffer3d::default(),
            chassis: self.chassis,
            ball: self.ball,
            lift: self.lift,
        };
        peer.validate();
        peer.assert_matches(self);
        peer
    }

    fn capture(&mut self, ring: &mut RollbackRing<HostFrame>) {
        let slot = ring.capture_slot_for_step_with(self.world.step_index(), |s| {
            self.world.recycle_snapshot(&mut s.world)
        });
        self.world.capture_snapshot(&mut slot.world);
        self.actor.capture_snapshot(&mut slot.actor);
    }

    fn rewind_no_validate(&mut self, ring: &mut RollbackRing<HostFrame>, step: u64) {
        let frame = ring.find_step(step).unwrap();
        self.world.restore_snapshot(&frame.world).unwrap();
        self.actor.restore_snapshot(&frame.actor).unwrap();
        ring.truncate_after_with(step, |s| self.world.recycle_snapshot(&mut s.world));
        assert_eq!(self.world.step_index(), step);
    }

    fn rewind(&mut self, ring: &mut RollbackRing<HostFrame>, step: u64) {
        self.rewind_no_validate(ring, step);
        self.validate();
    }

    // A remote action simultaneously kicks the ball, changes walking speed and opens the throttle.
    fn advance(&mut self, tick: usize, action: f32) {
        let (s, _) = sin_cos(tick as f32 * 0.06);
        let w = &mut self.world;
        w.set_kinematic_target(self.lift, Vec3::new(4., 1. + s * 0.35, 0.), Quat::IDENTITY)
            .unwrap();
        if action != 0. {
            w.apply_impulse(self.ball, Vec3::new(0.08 * action, 0.12 * action.abs(), 0.))
                .unwrap();
        }
        w.sync_queries().unwrap();
        self.actor
            .set_relative_velocity(Vec3::X * (1.85 + action * 0.5))
            .unwrap();
        self.commands.clear(tick as u64);
        self.actor
            .extended_update(
                DT,
                GRAVITY_3D,
                UpdateSettings::default(),
                &w.query_view().unwrap(),
                &mut self.commands,
            )
            .unwrap();
        w.apply_batch_ordered(std::slice::from_mut(&mut self.commands))
            .unwrap();
        self.car
            .step(
                w,
                DT,
                VehicleInput {
                    throttle: 0.4 + 0.2 * action,
                    steer: s * 0.04,
                    gear: Some(Gear::Forward(1)),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(w.step_index(), tick as u64);
        assert!(w.events().quarantined.is_empty(), "quarantine at {tick}");
    }

    fn validate(&self) {
        self.world.validate_invariants().unwrap();
        assert!(self.world.events().quarantined.is_empty());
        self.world.visit_bodies(|id, pose| {
            let (linear, angular) = self.world.body_velocity(id).unwrap();
            assert!(pose.p.is_finite() && linear.is_finite() && angular.is_finite());
        });
        assert!(self.actor.position().is_finite() && self.actor.linear_velocity().is_finite());
        for i in 0..4 {
            let wheel = self.car.wheel_state(&self.world, i).unwrap();
            assert!(
                wheel.spin_angle.is_finite()
                    && wheel.angular_velocity.is_finite()
                    && wheel.compression.is_finite()
            );
        }
    }

    fn digests(&self) -> [[u8; 32]; 2] {
        [
            self.world.state_digest(DigestMode::ExactInternal).unwrap(),
            self.actor.state_digest(),
        ]
    }

    fn assert_matches(&self, other: &Self) {
        assert_eq!(
            self.digests(),
            other.digests(),
            "host mismatch at {}: {:?}",
            self.world.step_index(),
            diff_world_state_3d(&self.world, &other.world)
        );
        assert_eq!(
            self.car.capture_state(&self.world).unwrap(),
            other.car.capture_state(&other.world).unwrap()
        );
    }
}

// A stale origin in a packet must not apply even the sleep or wheel updates.
fn reconcile(observer: &mut Host, server: &Host, stale: bool) -> [ReconcileOutcome; 3] {
    let shift = if stale { Vec3::X * 4. } else { Vec3::ZERO };
    let before = stale.then(|| {
        (
            observer.digests(),
            observer.car.capture_state(&observer.world).unwrap(),
        )
    });
    let before_ball = (
        observer.world.body_transform(observer.ball).unwrap(),
        observer.world.body_velocity(observer.ball).unwrap(),
    );
    let before_actor = (observer.actor.position(), observer.actor.linear_velocity());
    let before_car_pose = (
        observer.world.body_transform(observer.chassis).unwrap(),
        observer.world.body_velocity(observer.chassis).unwrap(),
        [0, 1, 2, 3].map(|i| {
            observer
                .car
                .wheel_state(&observer.world, i)
                .unwrap()
                .angular_velocity
        }),
    );
    let policy = soft_policy();
    let mut ball_pose = server.world.body_transform(server.ball).unwrap();
    ball_pose.p += shift;
    let (ball_v, ball_w) = server.world.body_velocity(server.ball).unwrap();
    let body = observer
        .world
        .reconcile_body_state_with_sleep(
            observer.ball,
            ball_pose,
            ball_v,
            ball_w,
            policy,
            Some(stale || !server.world.is_body_awake(server.ball).unwrap()),
        )
        .unwrap();
    let actor_pos = server.actor.position() + shift;
    let actor_vel = server.actor.linear_velocity();
    let actor = observer
        .actor
        .reconcile_state(actor_pos, actor_vel, policy)
        .unwrap();
    let mut car_pose = server.world.body_transform(server.chassis).unwrap();
    car_pose.p += shift;
    let (car_v, car_w) = server.world.body_velocity(server.chassis).unwrap();
    let mut wheels = [0, 1, 2, 3].map(|i| {
        let w = server.car.wheel_state(&server.world, i).unwrap();
        WheelCorrection3d {
            spin_angle: w.spin_angle,
            angular_velocity: w.angular_velocity,
            compression: w.compression,
        }
    });
    if stale {
        wheels[0].angular_velocity += 8.;
    }
    let car = observer
        .car
        .reconcile_state_with_sleep(
            &mut observer.world,
            car_pose,
            car_v,
            car_w,
            &wheels,
            policy,
            Some(stale),
            WheelReconcileTolerance::DEFAULT_SOFT,
        )
        .unwrap();
    let outcomes = [body, actor, car];
    observer.world.sync_queries().unwrap();
    observer.validate();
    if let Some((digests, state)) = before {
        assert_eq!(outcomes, [ReconcileOutcome::ExceededThreshold; 3]);
        assert_eq!(observer.digests(), digests);
        assert_eq!(observer.car.capture_state(&observer.world).unwrap(), state);
    } else {
        match body {
            ReconcileOutcome::SoftReconciled => {
                let actual = observer.world.body_transform(observer.ball).unwrap();
                assert_eq!(actual.p, ball_pose.p);
                assert!(
                    (actual.q.x - ball_pose.q.x).abs() <= 1e-6
                        && (actual.q.y - ball_pose.q.y).abs() <= 1e-6
                        && (actual.q.z - ball_pose.q.z).abs() <= 1e-6
                        && (actual.q.w - ball_pose.q.w).abs() <= 1e-6
                );
                assert_eq!(
                    observer.world.body_velocity(observer.ball).unwrap(),
                    (ball_v, ball_w)
                );
            }
            ReconcileOutcome::Skipped => {
                assert_eq!(
                    (
                        observer.world.body_transform(observer.ball).unwrap(),
                        observer.world.body_velocity(observer.ball).unwrap(),
                    ),
                    before_ball
                );
            }
            other => panic!("unexpected body reconcile outcome: {other:?}"),
        }
        match actor {
            ReconcileOutcome::SoftReconciled => {
                assert_eq!(observer.actor.position(), actor_pos);
                assert_eq!(observer.actor.linear_velocity(), actor_vel);
            }
            ReconcileOutcome::Skipped => {
                assert_eq!(
                    (observer.actor.position(), observer.actor.linear_velocity()),
                    before_actor
                );
            }
            other => panic!("unexpected actor reconcile outcome: {other:?}"),
        }
        match car {
            ReconcileOutcome::SoftReconciled => {
                let actual = observer.world.body_transform(observer.chassis).unwrap();
                assert_eq!(actual.p, car_pose.p);
                assert!(
                    (actual.q.x - car_pose.q.x).abs() <= 1e-6
                        && (actual.q.y - car_pose.q.y).abs() <= 1e-6
                        && (actual.q.z - car_pose.q.z).abs() <= 1e-6
                        && (actual.q.w - car_pose.q.w).abs() <= 1e-6
                );
                assert_eq!(
                    observer.world.body_velocity(observer.chassis).unwrap(),
                    (car_v, car_w)
                );
                for (i, wheel) in wheels.iter().enumerate() {
                    assert!(
                        (observer
                            .car
                            .wheel_state(&observer.world, i)
                            .unwrap()
                            .angular_velocity
                            - wheel.angular_velocity)
                            .abs()
                            <= 1e-5
                    );
                }
            }
            ReconcileOutcome::Skipped => {
                assert_eq!(
                    (
                        observer.world.body_transform(observer.chassis).unwrap(),
                        observer.world.body_velocity(observer.chassis).unwrap(),
                        [0, 1, 2, 3].map(|i| {
                            observer
                                .car
                                .wheel_state(&observer.world, i)
                                .unwrap()
                                .angular_velocity
                        }),
                    ),
                    before_car_pose
                );
            }
            other => panic!("unexpected car reconcile outcome: {other:?}"),
        }
    }
    outcomes
}

#[derive(Default)]
struct Trace {
    snapshot: World3dSnapshot,
    digest: [u8; 32],
    log: DeterminismLog,
}

impl RollbackSnapshot for Trace {
    fn step_index(&self) -> u64 {
        self.snapshot.tick()
    }
}

fn bisect_desync(server: &Host, inputs: &[f32]) {
    let mut reference = server.join();
    let mut branch = server.join();
    let mut traces = [
        RollbackRing::<Trace>::try_with_capacity(WINDOW).unwrap(),
        RollbackRing::<Trace>::try_with_capacity(WINDOW).unwrap(),
    ];
    reference.world.set_determinism_log_enabled(true);
    branch.world.set_determinism_log_enabled(true);
    for (tick, &input) in inputs.iter().enumerate().skip(JOIN + 1).take(WINDOW) {
        if tick == FAULT {
            let (v, _) = branch.world.body_velocity(branch.ball).unwrap();
            branch
                .world
                .set_body_linear_velocity(branch.ball, v + Vec3::X * (1. / 256.))
                .unwrap();
        }
        for (peer, ring) in [&mut reference, &mut branch].into_iter().zip(&mut traces) {
            peer.advance(tick, input);
            let w = &mut peer.world;
            let slot = ring
                .capture_slot_for_step_with(tick as u64, |s| w.recycle_snapshot(&mut s.snapshot));
            w.capture_snapshot(&mut slot.snapshot);
            slot.digest = w.state_digest(DigestMode::ExactInternal).unwrap();
            slot.log.clone_from(w.last_determinism_log());
        }
    }
    // Probe the last frame of each of 16 chunks, then bisect the first bad chunk.
    let frames = |tick: usize| traces.each_ref().map(|r| r.find_step(tick as u64).unwrap());
    let different = |tick| {
        let [a, b] = frames(tick);
        a.digest != b.digest
    };
    let stride = WINDOW / 16;
    let mut hi = (1..=16)
        .map(|i| JOIN + stride * i)
        .find(|&end| different(end))
        .unwrap();
    let mut lo = hi - stride + 1;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if different(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    assert_eq!(lo, FAULT);
    assert!(!different(lo - 1));
    let [a, b] = frames(lo);
    let point = a.log.first_divergence(&b.log).unwrap();
    for entry in [point.expected, point.actual] {
        assert_eq!(entry.step_index, lo as u64);
        assert_eq!(entry.stage, DeterminismStage::PostWarmStart);
    }
    assert_ne!(point.expected.digest, point.actual.digest);
    reference.world.restore_snapshot(&a.snapshot).unwrap();
    branch.world.restore_snapshot(&b.snapshot).unwrap();
    let diff = diff_world_state_3d(&reference.world, &branch.world);
    assert!(
        matches!(diff, Some(WorldStateDiff3d::BodyPosition { id, field: "position.x", a_bits, b_bits, .. })
        if id == server.ball && a_bits != b_bits),
        "{diff:?}"
    );
}

struct Client {
    host: Host,
    history: RollbackRing<HostFrame>,
}

impl Client {
    fn new(mode: SimdMode) -> Self {
        let mut host = Host::new(mode);
        let mut history = RollbackRing::try_with_capacity(RING_SLOTS).unwrap();
        host.capture(&mut history);
        Self { host, history }
    }

    fn predict(&mut self, tick: usize, action: f32) {
        self.host.advance(tick, action);
        self.host.capture(&mut self.history);
    }
}

#[test]
fn netcode_deep_64_frame_rollback_reconcile_bisect_and_late_join_3d() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut server = Host::new(SimdMode::Auto);
    let mut observer = Host::new(SimdMode::Auto);
    let mut clients = [Client::new(SimdMode::Scalar4), Client::new(SimdMode::Auto)];
    let mut joined: Option<Host> = None;
    let mut authority = [0.; TICKS + 1];
    let mut known = [0.; TICKS + 1];
    let mut arrivals = vec![Vec::new(); TICKS + 1];
    // Six consecutive lost inputs per burst. A newer action reaches the client
    // first, forcing a short correction that the later retransmit must preserve.
    for (i, delay) in [63, 49, 55, 52].into_iter().enumerate() {
        let first = i * WINDOW + 5;
        let sign = if i % 2 == 0 { 1. } else { -1. };
        authority[first..first + 6].fill(sign);
        authority[first + 16..first + 19].fill(-sign);
        arrivals[first + 23].push(first + 16..first + 19);
        arrivals[first + delay].push(first..first + 6);
    }
    let mut confirmed = vec![server.digests()];
    let mut rewinds = 0;
    let mut deep_rewinds = 0;
    let mut max_rewind_depth = 0;
    let mut soft = [0; 3];
    for tick in 1..=TICKS {
        server.advance(tick, authority[tick]);
        confirmed.push(server.digests());
        for client in &mut clients {
            client.predict(tick, known[tick]);
        }
        clients[0].host.assert_matches(&clients[1].host);
        for packet in arrivals[tick].iter().cloned() {
            let start = packet.start;
            assert_ne!(known[start], authority[start]);
            known[packet.clone()].copy_from_slice(&authority[packet]);
            let depth = tick + 1 - start;
            assert!(depth <= WINDOW);
            deep_rewinds += usize::from(depth >= 48);
            max_rewind_depth = max_rewind_depth.max(depth);
            rewinds += 1;
            let caught_up = known[..=tick] == authority[..=tick];
            for client in &mut clients {
                client.host.rewind(&mut client.history, (start - 1) as u64);
            }
            for step in start..=tick {
                for client in &mut clients {
                    client.predict(step, known[step]);
                }
                clients[0].host.assert_matches(&clients[1].host);
                if caught_up {
                    assert_eq!(clients[0].host.digests(), confirmed[step], "replay {step}");
                }
            }
            for client in &clients {
                client.host.validate();
                if caught_up {
                    client.host.assert_matches(&server);
                } else {
                    assert_ne!(client.host.digests(), confirmed[tick]);
                }
            }
            server.validate();
        }
        if known[..=tick] == authority[..=tick] {
            assert_eq!(
                clients[1].host.digests(),
                confirmed[tick],
                "confirmed {tick}"
            );
        }
        observer.advance(tick, authority[tick] + 0.015);
        if tick % 31 == 0 {
            reconcile(&mut observer, &server, true);
        }
        for (count, outcome) in soft
            .iter_mut()
            .zip(reconcile(&mut observer, &server, false))
        {
            *count += usize::from(outcome == ReconcileOutcome::SoftReconciled);
        }
        if tick == JOIN {
            bisect_desync(&server, &authority);
            joined = Some(server.join());
        } else if let Some(peer) = &mut joined {
            peer.advance(tick, authority[tick]);
            peer.validate();
            peer.assert_matches(&server);
        }
    }
    assert_eq!(known, authority);
    assert_eq!(rewinds, 8);
    assert_eq!(deep_rewinds, 4);
    assert_eq!(max_rewind_depth, WINDOW);
    assert!(soft.into_iter().all(|n| n > 0));
    assert!(server.actor.position().x > -5.);
    assert!(server.world.body_transform(server.chassis).unwrap().p.z > -8.);
    assert!(server.car.wheel_state(&server.world, 0).unwrap().grounded);
    assert_eq!(joined.unwrap().world.step_index(), TICKS as u64);
    for client in clients {
        client.host.assert_matches(&server);
    }
}

// Keep the measured rings strictly world-typed. The 2D host stores character
// checkpoints in parallel slots indexed by the same simulation step.
trait LocalPlayer<W> {
    fn update(&mut self, _world: &mut W, _predicted: bool) {}
    fn capture(&mut self, _step: u64) {}
    fn restore(&mut self, _step: u64) {}
    fn check(&self, _server: &Self) {}
}

impl LocalPlayer<World3d> for () {}

struct Player2d {
    floor: d2::BodyId,
    actor: CharacterVirtual2d,
    commands: d2::CommandBuffer2d,
    slots: Vec<CharacterSnapshot2d>,
}

impl LocalPlayer<World2d> for Player2d {
    fn update(&mut self, world: &mut World2d, predicted: bool) {
        world.sync_queries().unwrap();
        self.commands.clear(world.step_index());
        self.actor
            .set_relative_velocity(Vec2::X * if predicted { 1.25 } else { 1. })
            .unwrap();
        self.actor
            .extended_update(
                DT,
                GRAVITY_2D,
                UpdateSettings::default(),
                &world.query_view().unwrap(),
                &mut self.commands,
            )
            .unwrap();
        // No proxy or dynamic contacts in this lane, so there are no body writes to submit.
        assert_eq!(self.actor.ground_body(), Some(self.floor));
        assert!(
            self.actor
                .active_contacts()
                .iter()
                .all(|c| c.body == self.floor)
        );
    }

    fn capture(&mut self, step: u64) {
        self.actor
            .capture_snapshot(&mut self.slots[step as usize % RING_SLOTS]);
    }

    fn restore(&mut self, step: u64) {
        self.actor
            .restore_snapshot(&self.slots[step as usize % RING_SLOTS])
            .unwrap();
    }

    fn check(&self, server: &Self) {
        assert_eq!(self.actor.state_digest(), server.actor.state_digest());
        assert!(!self.actor.active_contacts().is_empty());
    }
}

fn gate_2d() -> (World2d, d2::BodyId, Player2d) {
    let mut world = World2d::try_with_config(GRAVITY_2D, SolverConfig::default()).unwrap();
    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0., -0.5)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(24., 0.5)).unwrap())),
        )
        .unwrap();
    let ball = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0., 0.5)))
        .unwrap();
    world
        .attach_shape(
            ball,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
    world.validate_rollback_capacity(2, 2, 1, 4).unwrap();
    world.reserve_rollback_capacity(2, 2, 1, 4).unwrap();
    let player = Player2d {
        floor,
        actor: CharacterVirtual2d::new(CharacterSettings2d::default(), Vec2::new(-12., 0.8))
            .unwrap(),
        commands: d2::CommandBuffer2d::default(),
        slots: (0..RING_SLOTS)
            .map(|_| CharacterSnapshot2d::default())
            .collect(),
    };
    (world, ball, player)
}

fn gate_3d() -> (World3d, BodyId, ()) {
    let mut world = World3d::try_with_config(GRAVITY_3D, SolverConfig::default()).unwrap();
    add_box(
        &mut world,
        BodyDesc3d::static_at(Vec3::new(0., -0.5, 0.)),
        Vec3::new(24., 0.5, 4.),
        1.,
    );
    let ball = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0., 0.5, 0.)))
        .unwrap();
    world
        .attach_shape(
            ball,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    world.validate_rollback_capacity(2, 2, 1, 4).unwrap();
    world.reserve_rollback_capacity(2, 2, 1, 4).unwrap();
    (world, ball, ())
}

// The engines have matching methods but different pose, angular velocity,
// snapshot and scratch types. Expand the very same measured operations for both.
macro_rules! measure_replay {
    ($build:ident, $world:ty, $snapshot:ty, $scratch:ty, $axis:expr) => {{
        let (mut server, server_ball, mut remote) = $build();
        let (mut client, ball, mut local) = $build();
        let mut history = RollbackRing::<$snapshot>::try_with_capacity(RING_SLOTS).unwrap();
        let mut scratch = <$scratch>::default();
        let capture = |world: &mut $world, ring: &mut RollbackRing<$snapshot>| {
            let step = world.step_index();
            let slot = ring.capture_slot_for_step_with(step, |s| world.recycle_snapshot(s));
            world.capture_snapshot(slot);
        };
        let drive = |world: &mut $world, id| {
            let sign = if world.step_index() % 32 < 16 {
                1.
            } else {
                -1.
            };
            world.apply_impulse(id, $axis * (sign * 0.01)).unwrap();
            world.step(DT).unwrap();
            assert!(world.events().quarantined.is_empty());
        };
        for _ in 0..RING_SLOTS {
            remote.update(&mut server, false);
            drive(&mut server, server_ball);
            local.update(&mut client, false);
            drive(&mut client, ball);
            capture(&mut client, &mut history);
            local.capture(client.step_index());
        }
        // Exercise wraparound, both transaction outcomes and restore scratch
        // before measuring. Digesting and structural validation are offline work.
        for (warmup, depth) in [(true, WINDOW), (true, 48), (false, 48), (false, WINDOW)] {
            let anchor = client.step_index();
            let before = crate::COUNTER.counts();
            for _ in 0..depth {
                remote.update(&mut server, false);
                drive(&mut server, server_ball);
                local.update(&mut client, true);
                let velocity = client.body_velocity(ball).unwrap();
                assert_eq!(
                    client.try_sync_transaction_with_scratch(&mut scratch, |w| {
                        w.apply_impulse(ball, -$axis).unwrap();
                        w.step(DT).unwrap();
                        Err::<(), _>("dropped input")
                    }),
                    Err(TransactionError::Operation("dropped input"))
                );
                assert_eq!(client.body_velocity(ball).unwrap(), velocity);
                client
                    .try_sync_transaction_with_scratch(&mut scratch, |w| {
                        w.apply_impulse(ball, $axis * 0.04)?;
                        w.step(DT)
                    })
                    .unwrap();
                assert_eq!(client.step_index(), server.step_index());
                assert!(client.events().quarantined.is_empty());
                let pose = server.body_transform(server_ball).unwrap();
                let (v, omega) = server.body_velocity(server_ball).unwrap();
                assert_eq!(
                    client
                        .reconcile_body_state_with_sleep(
                            ball,
                            pose,
                            v,
                            omega,
                            soft_policy(),
                            Some(false)
                        )
                        .unwrap(),
                    ReconcileOutcome::SoftReconciled
                );
                client.sync_queries().unwrap();
                capture(&mut client, &mut history);
                local.capture(client.step_index());
            }
            client
                .restore_snapshot(history.find_step(anchor).unwrap())
                .unwrap();
            local.restore(anchor);
            history.truncate_after_with(anchor, |s| client.recycle_snapshot(s));
            assert_eq!(client.step_index(), anchor);
            for _ in 0..depth {
                local.update(&mut client, false);
                drive(&mut client, ball);
                capture(&mut client, &mut history);
                local.capture(client.step_index());
            }
            let after = crate::COUNTER.counts();
            if !warmup {
                assert_eq!(
                    (after.0 - before.0, after.1 - before.1),
                    (0, 0),
                    "{} depth {depth}: (allocations, reallocations)",
                    stringify!($world)
                );
            }
            assert_eq!(client.step_index(), anchor + depth as u64);
            client.validate_invariants().unwrap();
            server.validate_invariants().unwrap();
            assert_eq!(
                client.state_digest(DigestMode::ExactInternal).unwrap(),
                server.state_digest(DigestMode::ExactInternal).unwrap()
            );
            local.check(&remote);
        }
    }};
}

#[test]
fn netcode_deep_64_frame_rollback_and_reconcile_zero_alloc_2d_and_3d() {
    let _guard = crate::MEASURE.lock().unwrap();
    measure_replay!(
        gate_2d,
        World2d,
        World2dSnapshot,
        SyncTransactionScratch2d,
        Vec2::X
    );
    measure_replay!(
        gate_3d,
        World3d,
        World3dSnapshot,
        SyncTransactionScratch3d,
        Vec3::X
    );

    // Also measure the full multi-extension 3D Host (Rigid + CharacterVirtual3d +
    // VehicleController3d) across a warmed 64-frame capture -> rewind -> replay cycle.
    let mut server = Host::new(SimdMode::Auto);
    let mut client = Client::new(SimdMode::Auto);
    let mut step = 0usize;
    for _ in 0..RING_SLOTS {
        step += 1;
        server.advance(step, 0.25);
        client.predict(step, 0.25);
    }
    // Warm up rewind + replay paths once before measuring.
    let warm_anchor = client.host.world.step_index();
    for _ in 0..WINDOW {
        step += 1;
        server.advance(step, -0.25);
        client.predict(step, 0.25);
    }
    client.host.rewind(&mut client.history, warm_anchor);
    for s in (warm_anchor as usize + 1)..=step {
        client.predict(s, -0.25);
    }
    client.host.assert_matches(&server);

    // Measured steady-state 64-frame deep rollback window on the full multi-extension 3D Host.
    let anchor = client.host.world.step_index();
    let before = crate::COUNTER.counts();
    for _ in 0..WINDOW {
        step += 1;
        server.advance(step, 0.5);
        client.predict(step, -0.5);
    }
    client.host.rewind_no_validate(&mut client.history, anchor);
    for s in (anchor as usize + 1)..=step {
        client.predict(s, 0.5);
    }
    let after = crate::COUNTER.counts();
    assert_eq!(
        (after.0 - before.0, after.1 - before.1),
        (0, 0),
        "full multi-extension 3D Host 64-frame rollback must stay allocation-free"
    );
    client.host.validate();
    client.host.assert_matches(&server);
}
