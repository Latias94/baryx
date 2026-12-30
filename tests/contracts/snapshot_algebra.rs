//! Byte equality includes the allocator free lists, warm starts, sleep history and host payloads.
use super::{DT, stateful_fuzz::SplitMix64};
#[cfg(feature = "character")]
use baryx::character::{CharacterVirtual2d, CharacterVirtual3d, UpdateSettings};
#[cfg(feature = "ragdoll")]
use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
#[cfg(feature = "softbody")]
use baryx::softbody::{SoftBodyAsset3d, SoftBodyController3d};
#[cfg(feature = "vehicle")]
use baryx::vehicle::{VehicleController3d, VehicleDesc3d, VehicleInput, WheelDesc3d};
use baryx::{RollbackParticipant, d2, d3, foundation::hash::CanonicalHasher};
#[cfg(feature = "f64-world")]
use baryx::{
    d2::{DVec2, World2dF64},
    d3::DVec3,
};
use d2::{BodyDesc2d, Box2d, JointDesc2d, Rot2, Shape2d, ShapeDesc2d, Vec2, World2d};
#[cfg(any(feature = "ragdoll", feature = "softbody"))]
use d3::BodyPose3d;
use d3::{
    BodyDesc3d, BodyId, Box3d, CableDesc3d, CableEndpoint3d, DigestMode, JointDesc3d, JointFrame3d,
    Quat, ResidentThreadPool, Shape3d, ShapeDesc3d, SimdMode, SolverConfig, Vec3, World3dCore,
    WorldPos3,
};

const M: usize = 23;
const PRIMES: [usize; 3] = [17, 53, 137];
const G2: Vec2 = Vec2::new(0., -9.81);
const G3: Vec3 = Vec3::new(0., -9.81, 0.);

fn config(simd_mode: SimdMode) -> SolverConfig {
    SolverConfig {
        simd_mode,
        substeps: 1,
        min_parallel_color_constraints: 1,
        sleep_time_threshold: 0.2,
        ..Default::default()
    }
}

#[derive(PartialEq, Debug)]
struct Participant {
    bytes: Vec<u8>,
    hash: [u8; 32],
}

fn host<P>(participants: Vec<&mut dyn RollbackParticipant<P>>) -> Vec<Participant> {
    participants
        .into_iter()
        .map(|p| {
            let mut bytes = Vec::new();
            p.capture_state(&mut bytes);
            assert!(!bytes.is_empty());
            let mut h = CanonicalHasher::new("baryx.contracts.snapshot_algebra");
            p.encode_deterministic(&mut h);
            Participant {
                bytes,
                hash: h.finalize(),
            }
        })
        .collect()
}

struct Frame {
    bytes: Vec<u8>,
    digest: [u8; 32],
    participants: Vec<Participant>,
}
impl Frame {
    fn check(&self, other: &Self, stage: &str, tick: usize) {
        assert_eq!(self.digest, other.digest, "{stage} tick={tick}");
        assert_eq!(self.participants, other.participants, "{stage} tick={tick}");
        if self.bytes != other.bytes {
            let offset = self
                .bytes
                .iter()
                .zip(&other.bytes)
                .position(|(a, b)| a != b);
            panic!(
                "{stage} tick={tick} BARYXWLD mismatch at {offset:?}, lengths {} vs {}",
                self.bytes.len(),
                other.bytes.len()
            );
        }
    }
}

trait Scene {
    type Snapshot;
    type Position;
    fn capture(&mut self) -> Self::Snapshot;
    fn snapshot_frame(&mut self, slot: &Self::Snapshot) -> Frame;
    fn restore(&mut self, snapshot: &Self::Snapshot);
    fn encode(&self, out: &mut Vec<u8>);
    fn decode(&mut self, bytes: &[u8]);
    fn digest(&self) -> [u8; 32];
    fn mode(&self) -> SimdMode;
    fn participants(&mut self) -> Vec<&mut dyn RollbackParticipant<Self::Position>>;
    fn tick(&mut self, pool: &ResidentThreadPool, tick: usize, kick: f32);

    fn frame(&mut self) -> Frame {
        let mut bytes = Vec::new();
        self.encode(&mut bytes);
        Frame {
            bytes,
            digest: self.digest(),
            participants: host(self.participants()),
        }
    }
    fn rebind(&mut self) {}
    fn restore_host(&mut self, saved: &[Participant]) {
        self.rebind();
        let mut participants = self.participants();
        assert_eq!(participants.len(), saved.len());
        for (p, s) in participants.iter().zip(saved) {
            p.validate_state(&s.bytes).unwrap();
        }
        for (p, s) in participants.iter_mut().zip(saved) {
            p.restore_state(&s.bytes).unwrap();
        }
        assert_eq!(host(participants), saved);
    }
}

// Snapshot slots have no standalone wire encoder. Install the re-captured slot before
// comparing its digest and bytes, so this checks both halves of the second round trip.
macro_rules! snapshot_ops {
    ($slot:ty) => {
        type Snapshot = $slot;
        fn capture(&mut self) -> Self::Snapshot {
            let mut slot = Self::Snapshot::default();
            self.world.capture_snapshot(&mut slot);
            slot
        }
        fn snapshot_frame(&mut self, slot: &Self::Snapshot) -> Frame {
            // Use the same empty receiver for each slot. Query epochs are local
            // to the receiver and are themselves part of the full wire frame.
            let live = std::mem::take(&mut self.world);
            self.world.restore_snapshot(slot).unwrap();
            let frame = self.frame();
            self.world = live;
            frame
        }
        fn restore(&mut self, slot: &Self::Snapshot) {
            self.world.restore_snapshot(slot).unwrap();
        }
        fn mode(&self) -> SimdMode {
            self.world.config().simd_mode
        }
        fn digest(&self) -> [u8; 32] {
            self.world.state_digest(DigestMode::ExactInternal).unwrap()
        }
    };
}

// Both 2D APIs use local f32 descriptors. Hybrid character positions are absolute.
macro_rules! scene2 {
    ($name:ident, $world:ty, $slot:ty, $pos:ty) => {
        struct $name {
            world: $world,
            low: BodyId,
            high: BodyId,
            active: BodyId,
            #[cfg(feature = "character")]
            player: CharacterVirtual2d<$pos>,
        }
        impl $name {
            fn new(mut world: $world, _start: $pos) -> Self {
                let origin = world.local_origin();
                let at = |p| <$pos as baryx::d2::WorldPos2>::from_dvec2(origin.offset(p));
                let mut add = |desc, size| {
                    let id = world.create_body(desc).unwrap();
                    world
                        .attach_shape(
                            id,
                            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(size).unwrap())),
                        )
                        .unwrap();
                    id
                };
                let floor = add(
                    BodyDesc2d::static_at(at(Vec2::new(0., -0.5))),
                    Vec2::new(15., 0.5),
                );
                let low = add(
                    BodyDesc2d::dynamic_at(at(Vec2::new(-3., 0.5))),
                    Vec2::splat(0.5),
                );
                let high = add(
                    BodyDesc2d::dynamic_at(at(Vec2::new(-3., 1.5))),
                    Vec2::splat(0.5),
                );
                let active = add(
                    BodyDesc2d::dynamic_at(at(Vec2::new(0., 0.5))),
                    Vec2::splat(0.5),
                );
                let mut rotated = BodyDesc2d::dynamic_at(at(Vec2::new(0., 1.6)));
                rotated.rotation = Rot2::from_radians(0.23);
                add(rotated, Vec2::splat(0.5));
                rotated.position = at(Vec2::new(3., 2.));
                let bob = add(rotated, Vec2::splat(0.3));
                world
                    .create_joint(JointDesc2d::distance(
                        floor,
                        bob,
                        Vec2::new(3., 4.),
                        Vec2::ZERO,
                        1.5,
                    ))
                    .unwrap();
                Self {
                    world,
                    low,
                    high,
                    active,
                    #[cfg(feature = "character")]
                    player: CharacterVirtual2d::new(Default::default(), _start).unwrap(),
                }
            }
        }
        impl Scene for $name {
            type Position = $pos;
            snapshot_ops!($slot);
            fn encode(&self, out: &mut Vec<u8>) {
                self.world.encode_binary_state(out).unwrap();
            }
            fn decode(&mut self, bytes: &[u8]) {
                self.world.decode_binary_state(bytes).unwrap();
            }
            fn participants(&mut self) -> Vec<&mut dyn RollbackParticipant<$pos>> {
                vec![
                    #[cfg(feature = "character")]
                    &mut self.player,
                ]
            }
            fn tick(&mut self, pool: &ResidentThreadPool, tick: usize, kick: f32) {
                let w = &mut self.world;
                if tick % 11 == 3 {
                    w.apply_impulse(self.active, Vec2::new(kick, 0.18)).unwrap();
                }
                #[cfg(feature = "character")]
                {
                    self.player
                        .set_relative_velocity(Vec2::new(kick, 0.))
                        .unwrap();
                    w.sync_queries().unwrap();
                    let mut cmds = d2::CommandBuffer2d::default();
                    self.player
                        .extended_update(
                            DT,
                            G2,
                            UpdateSettings::default(),
                            &w.query_view().unwrap(),
                            &mut cmds,
                        )
                        .unwrap();
                    w.apply_batch_ordered(std::slice::from_mut(&mut cmds))
                        .unwrap();
                }
                w.step_with_scheduler(DT, pool).unwrap();
                assert_eq!(w.step_index(), tick as u64 + 1);
                assert!(
                    w.events().quarantined.is_empty(),
                    "quarantine at tick {tick}"
                );
            }
        }
    };
}
scene2!(Scene2, World2d, d2::World2dSnapshot, Vec2);
#[cfg(feature = "f64-world")]
scene2!(Large2, World2dF64, d2::World2dF64Snapshot, DVec2);
fn build2(mode: SimdMode) -> Scene2 {
    Scene2::new(
        World2d::try_with_config(G2, config(mode)).unwrap(),
        Vec2::new(-7., 2.),
    )
}

struct Scene3<P: WorldPos3> {
    world: World3dCore<P>,
    low: BodyId,
    high: BodyId,
    active: BodyId,
    #[cfg(feature = "vehicle")]
    car: VehicleController3d<P>,
    #[cfg(feature = "character")]
    player: CharacterVirtual3d<P>,
    #[cfg(feature = "ragdoll")]
    doll: RagdollPool3d<P>,
    #[cfg(all(feature = "ragdoll", feature = "articulation"))]
    tree: baryx::ragdoll::ArticulatedRagdoll3d<P>,
    #[cfg(feature = "softbody")]
    cloth: SoftBodyController3d<P>,
}

fn build3<P: WorldPos3 + 'static>(mode: SimdMode, origin: P) -> Scene3<P> {
    let mut world = World3dCore::try_with_config(G3, config(mode)).unwrap();
    let at = |x, y, z| origin.add_f32(Vec3::new(x, y, z));
    let mut add = |desc, size| {
        let id = world.create_body(desc).unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(size).unwrap())),
            )
            .unwrap();
        id
    };
    let floor = add(
        BodyDesc3d::static_at(at(0., -0.5, 0.)),
        Vec3::new(15., 0.5, 15.),
    );
    let low = add(BodyDesc3d::dynamic_at(at(-3., 0.5, 0.)), Vec3::splat(0.5));
    let high = add(BodyDesc3d::dynamic_at(at(-3., 1.5, 0.)), Vec3::splat(0.5));
    let active = add(BodyDesc3d::dynamic_at(at(0., 0.5, 0.)), Vec3::splat(0.5));
    let mut rotated = BodyDesc3d::dynamic_at(at(0., 1.5, 0.));
    rotated.rotation = Quat::from_axis_angle(Vec3::Y, 0.78);
    add(rotated, Vec3::splat(0.5));
    rotated.position = at(3., 2., 0.);
    let bob = add(rotated, Vec3::splat(0.3));
    let weight = add(BodyDesc3d::dynamic_at(at(5., 2., 0.)), Vec3::splat(0.25));
    #[cfg(feature = "vehicle")]
    let chassis = add(
        BodyDesc3d::dynamic_at(at(0., 0.8, 6.)),
        Vec3::new(0.85, 0.25, 1.25),
    );
    world
        .create_joint(JointDesc3d::revolute(
            floor,
            bob,
            JointFrame3d {
                local_anchor_a: Vec3::new(3., 3.5, 0.),
                local_anchor_b: Vec3::Y,
                ..Default::default()
            },
            None,
            None,
        ))
        .unwrap();
    world
        .create_cable(CableDesc3d::new(
            CableEndpoint3d::Body {
                body: floor,
                local_anchor: Vec3::new(5., 4.5, 0.),
            },
            CableEndpoint3d::Body {
                body: weight,
                local_anchor: Vec3::ZERO,
            },
            2.,
        ))
        .unwrap();
    #[cfg(feature = "vehicle")]
    let car = {
        let wheels = [-Vec3::X, Vec3::X].map(WheelDesc3d::new).to_vec();
        VehicleController3d::register(&mut world, 31, chassis, VehicleDesc3d::new(wheels)).unwrap()
    };
    #[cfg(feature = "ragdoll")]
    let asset = {
        // Keep the pelvis and spine to exercise real joint frames at low debug cost.
        let humanoid = RagdollAsset3d::humanoid_preset().unwrap();
        RagdollAsset3d::new(humanoid.bones()[..2].to_vec(), &[]).unwrap()
    };
    #[cfg(feature = "ragdoll")]
    let doll = {
        let root = BodyPose3d::new(at(7., 1., 0.), Quat::from_axis_angle(Vec3::Y, 0.8));
        let mut pool = RagdollPool3d::new(
            &mut world,
            asset.clone(),
            1,
            BodyPose3d::new(at(7., 4., 0.), Quat::IDENTITY),
        )
        .unwrap();
        let mut poses = [root; 2];
        asset.write_bind_poses(root, &mut poses).unwrap();
        pool.activate(
            &mut world,
            0,
            RagdollMode::ActiveDrive {
                stiffness: 140.,
                damping: 18.,
                max_torque: 60.,
            },
            &poses,
            &poses,
            DT,
        )
        .unwrap();
        pool
    };
    #[cfg(all(feature = "ragdoll", feature = "articulation"))]
    let tree = baryx::ragdoll::ArticulatedRagdoll3d::spawn(
        &mut world,
        asset,
        BodyPose3d::new(at(9., 1., 0.), Quat::IDENTITY),
    )
    .unwrap();
    #[cfg(feature = "softbody")]
    let cloth = SoftBodyController3d::new(
        SoftBodyAsset3d::cloth_grid(2, 2, 0.25, 0.05, 1e-5, 1e-3).unwrap(),
        BodyPose3d::new(at(4., 2., 3.), Quat::IDENTITY),
        baryx::softbody::SoftBodyConfig3d {
            substeps: 1,
            iterations: 1,
            ..Default::default()
        },
    )
    .unwrap();
    Scene3 {
        world,
        low,
        high,
        active,
        #[cfg(feature = "vehicle")]
        car,
        #[cfg(feature = "character")]
        player: CharacterVirtual3d::new(Default::default(), at(-7., 2., 0.)).unwrap(),
        #[cfg(feature = "ragdoll")]
        doll,
        #[cfg(all(feature = "ragdoll", feature = "articulation"))]
        tree,
        #[cfg(feature = "softbody")]
        cloth,
    }
}

impl<P: WorldPos3 + 'static> Scene for Scene3<P> {
    type Position = P;
    snapshot_ops!(d3::Snapshot<P>);
    fn participants(&mut self) -> Vec<&mut dyn RollbackParticipant<P>> {
        vec![
            #[cfg(feature = "character")]
            &mut self.player,
            #[cfg(feature = "ragdoll")]
            &mut self.doll,
            #[cfg(all(feature = "ragdoll", feature = "articulation"))]
            &mut self.tree,
            #[cfg(feature = "softbody")]
            &mut self.cloth,
        ]
    }
    fn encode(&self, out: &mut Vec<u8>) {
        #[cfg(feature = "vehicle")]
        {
            let mut registry = d3::CustomConstraintRegistry3d::new();
            self.car.register_codec(&mut registry).unwrap();
            self.world
                .encode_binary_state_with_registry(out, &registry)
                .unwrap();
        }
        #[cfg(not(feature = "vehicle"))]
        self.world.encode_binary_state(out).unwrap();
    }
    fn decode(&mut self, bytes: &[u8]) {
        #[cfg(feature = "vehicle")]
        {
            let mut registry = d3::CustomConstraintRegistry3d::new();
            self.car.register_codec(&mut registry).unwrap();
            self.world
                .decode_binary_state_with_registry(bytes, &registry)
                .unwrap();
        }
        #[cfg(not(feature = "vehicle"))]
        self.world.decode_binary_state(bytes).unwrap();
    }
    #[cfg(feature = "vehicle")]
    fn rebind(&mut self) {
        // The ordinal survives transfer, the handle belongs to the receiving world.
        let key = self
            .world
            .constraint_handle(self.car.constraint_id().raw())
            .unwrap();
        self.car = VehicleController3d::rebind(&self.world, key, Default::default()).unwrap();
    }
    fn tick(&mut self, pool: &ResidentThreadPool, tick: usize, kick: f32) {
        let w = &mut self.world;
        let prop = if tick % 9 == 2 {
            let p = w
                .body_transform(self.active)
                .unwrap()
                .p
                .add_f32(Vec3::new(kick, 1.2, 0.));
            let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            w.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.17)).unwrap())),
            )
            .unwrap();
            Some(id)
        } else {
            None
        };
        match tick % 11 {
            0 => w.set_body_sleeping(self.active, true).unwrap(),
            1 => w.set_body_sleeping(self.active, false).unwrap(),
            3 => w
                .apply_impulse(self.active, Vec3::new(kick, 0.18, -kick))
                .unwrap(),
            _ => {}
        }
        w.sync_queries().unwrap();
        #[cfg(feature = "character")]
        {
            self.player
                .set_relative_velocity(Vec3::new(kick, 0., 0.))
                .unwrap();
            let mut cmds = d3::CommandBuffer3d::default();
            self.player
                .extended_update(
                    DT,
                    G3,
                    UpdateSettings::default(),
                    &w.query_view().unwrap(),
                    &mut cmds,
                )
                .unwrap();
            w.apply_batch_ordered(std::slice::from_mut(&mut cmds))
                .unwrap();
        }
        #[cfg(feature = "vehicle")]
        self.car
            .prepare_step(
                w,
                DT,
                VehicleInput {
                    throttle: kick.abs(),
                    ..Default::default()
                },
            )
            .unwrap();
        #[cfg(feature = "ragdoll")]
        self.doll.prepare_step(w, DT).unwrap();
        #[cfg(all(feature = "ragdoll", feature = "articulation"))]
        if tick % 6 == 5 {
            self.tree
                .apply_hit_reaction(w, 1, Vec3::X * kick, kick.abs(), 0.25)
                .unwrap();
        }
        #[cfg(feature = "softbody")]
        self.cloth.prepare_step(w, DT, pool).unwrap();
        w.step_with_scheduler(DT, pool).unwrap();
        assert_eq!(w.step_index(), tick as u64 + 1);
        assert!(
            w.events().quarantined.is_empty(),
            "quarantine at tick {tick}"
        );
        if let Some(id) = prop {
            w.destroy_body(id).unwrap();
        }
    }
}

fn inputs() -> [f32; PRIMES[2] + M] {
    let mut rng = SplitMix64(0x5ca1_2026_1228);
    std::array::from_fn(|_| rng.f32_signed(0.35))
}
fn advance(scene: &mut impl Scene, pool: &ResidentThreadPool, start: usize, end: usize) {
    let kicks = inputs();
    for (offset, &kick) in kicks[start..end].iter().enumerate() {
        scene.tick(pool, start + offset, kick);
    }
}

fn round_trip<S: Scene>(scene: &mut S, pool: &ResidentThreadPool, k: usize) {
    let saved = scene.capture();
    let before = scene.frame();
    advance(scene, pool, k, k + 1);
    for (i, (old, new)) in before
        .participants
        .iter()
        .zip(host(scene.participants()))
        .enumerate()
    {
        assert!(
            old.bytes != new.bytes,
            "participant {i} was not perturbed before restore"
        );
    }
    scene.restore(&saved);
    scene.restore_host(&before.participants);
    // The wire format also carries last-step events and moves. Snapshot restore
    // clears those publications. Compare S and capture(restore(S)) through the
    // same restore/encode path, and check the original full wire frame separately.
    let restored = scene.snapshot_frame(&saved);
    assert_eq!(before.digest, restored.digest);
    let next = scene.capture();
    assert_eq!(before.digest, scene.digest());
    restored.check(&scene.snapshot_frame(&next), "recapture", k);
    advance(scene, pool, k, k + 1);
    scene.decode(&before.bytes);
    scene.restore_host(&before.participants);
    before.check(&scene.frame(), "decode", k);
}

// Keep the reference run untouched. Both branches start from the same tick and
// replay the exact input suffix, including topology edits after the checkpoint.
fn branch<S: Scene>(
    live: &mut S,
    replay: &mut S,
    receivers: &mut [S],
    serial: &ResidentThreadPool,
    pool: &ResidentThreadPool,
    k: usize,
) -> Frame {
    let snap = live.capture();
    let checkpoint = live.frame();
    let original = live.snapshot_frame(&snap);
    advance(live, serial, k, k + M);
    let expected = live.frame();
    replay.restore(&snap);
    replay.restore_host(&checkpoint.participants);
    assert_eq!(checkpoint.digest, replay.digest(), "snapshot fork tick={k}");
    let recaptured = replay.capture();
    original.check(&replay.snapshot_frame(&recaptured), "recapture", k);
    advance(replay, pool, k, k + M);
    let continuous = live.capture();
    let replayed = replay.capture();
    let reference = live.snapshot_frame(&continuous);
    assert_eq!(expected.digest, replay.digest(), "snapshot replay tick={k}");
    reference.check(&replay.snapshot_frame(&replayed), "snapshot replay", k + M);
    for receiver in receivers {
        let mode = receiver.mode();
        receiver.decode(&checkpoint.bytes);
        assert_eq!(receiver.mode(), mode);
        receiver.restore_host(&checkpoint.participants);
        checkpoint.check(&receiver.frame(), "binary fork", k);
        advance(receiver, pool, k, k + M);
        assert_eq!(expected.digest, receiver.digest(), "binary replay tick={k}");
        let decoded = receiver.capture();
        reference.check(&receiver.snapshot_frame(&decoded), "binary replay", k + M);
    }
    expected
}

#[test]
fn axiom1_capture_restore_and_binary_idempotency_all_worlds_and_participants() {
    let pool = ResidentThreadPool::new(1);
    let mode = SimdMode::Auto;
    macro_rules! check {
        ($scene:expr) => {{
            let mut s = $scene;
            advance(&mut s, &pool, 0, 17);
            assert_eq!(s.world.is_body_awake(s.low), Some(false));
            assert_eq!(s.world.is_body_awake(s.high), Some(false));
            assert_eq!(s.world.is_body_awake(s.active), Some(true));
            assert!(s.world.stats().contact_point_count > 0);
            assert!(s.world.stats().joint_count > 0);
            round_trip(&mut s, &pool, 17);
        }};
    }
    check!(build2(mode));
    check!(build3(mode, Vec3::ZERO));
    #[cfg(feature = "f64-world")]
    {
        check!(Large2::new(
            World2dF64::try_with_config(G2, config(mode)).unwrap(),
            DVec2::new(-7., 2.)
        ));
        check!(build3(mode, DVec3::ZERO));
    }
}

fn matrix<S: Scene>(build: impl Fn(SimdMode) -> S, workers: usize) {
    // Snapshot restore inherits the sender's mode. Binary decode preserves the
    // receiver's mode, so one continuous scalar history exercises all backends.
    let serial = ResidentThreadPool::new(1);
    let pool = ResidentThreadPool::new(workers);
    assert_eq!(d3::TaskScheduler::worker_count(&pool), workers);
    let mut live = build(SimdMode::Scalar4);
    let mut replay = build(SimdMode::Scalar4);
    let mut receivers = [build(SimdMode::Wide4), build(SimdMode::Auto)];
    let mut parallel = build(SimdMode::Auto);
    let mut start = 0;
    for k in PRIMES {
        advance(&mut live, &serial, start, k);
        advance(&mut parallel, &pool, start, k);
        live.frame()
            .check(&parallel.frame(), "checkpoint worker and SIMD parity", k);
        let expected = branch(&mut live, &mut replay, &mut receivers, &serial, &pool, k);
        advance(&mut parallel, &pool, k, k + M);
        expected.check(
            &parallel.frame(),
            "continuous worker and SIMD parity",
            k + M,
        );
        start = k + M;
    }
}

#[test]
fn axiom2_prime_checkpoint_branch_step_and_thread_isa_equivalence() {
    matrix(build2, 4);
    matrix(|mode| build3(mode, Vec3::ZERO), 8);
}

#[cfg(feature = "f64-world")]
#[test]
fn axiom3_large_world_50km_origin_rebase_sleep_reconcile_idempotency() {
    let pool = ResidentThreadPool::new(1);
    let mode = SimdMode::Auto;
    let base2 = DVec2::new(50_000., 0.);
    let base3 = DVec3::new(50_000., 0., -50_000.);
    let make2 = || {
        Large2::new(
            World2dF64::try_with_origin(base2, G2, config(mode)).unwrap(),
            base2 + DVec2::new(-7., 2.),
        )
    };
    let make3 = || build3(mode, base3);
    let mut a = make2();
    let mut b = make3();
    let k = PRIMES[0];
    advance(&mut a, &pool, 0, k - 1);
    advance(&mut b, &pool, 0, k - 1);
    macro_rules! wake {
        ($s:ident,$impulse:expr) => {{
            let w = &mut $s.world;
            w.set_body_sleeping($s.active, true).unwrap();
            assert_eq!(w.is_body_awake($s.active), Some(false));
            w.apply_impulse($s.active, $impulse).unwrap();
            $s.tick(&pool, k - 1, inputs()[k - 1]);
            let w = &$s.world;
            assert_eq!(w.is_body_awake($s.active), Some(true));
            assert_eq!(w.is_body_awake($s.low), Some(false));
            assert_eq!(w.is_body_awake($s.high), Some(false));
            let view = w.query_view().unwrap();
            let mut touching = false;
            w.visit_contact_manifolds(|a, b, m| {
                touching |= !m.points().is_empty()
                    && [a, b]
                        .iter()
                        .any(|&id| view.shape_owner(id) == Some($s.active));
            });
            assert!(touching, "the woken body must participate in a contact");
        }};
    }
    wake!(a, Vec2::new(0.1, 0.6));
    wake!(b, Vec3::new(0.1, 0.6, 0.));
    let mut p = a.world.body_transform(a.active).unwrap();
    a.world
        .rebase_local_origin(DVec2::new(0.375, -0.125))
        .unwrap();
    assert_eq!(a.world.body_transform(a.active).unwrap().p, p.p);
    p.p.x += 0.000_001;
    a.world
        .reconcile_body_state(a.active, p, Vec2::X, 0., Default::default())
        .unwrap();
    assert_eq!(
        a.world.body_transform(a.active).unwrap().p.x.to_bits(),
        p.p.x.to_bits()
    );
    let mut q = b.world.body_transform(b.active).unwrap();
    // Rebase X while retaining the distant Z coordinate for a sub-f32 correction.
    let shift = DVec3::new(base3.x, 0., 0.25);
    b.world.shift_origin(shift).unwrap();
    #[cfg(feature = "vehicle")]
    b.car.shift_origin(&mut b.world, shift).unwrap();
    for part in b.participants() {
        part.shift_origin(shift).unwrap();
    }
    q.p -= shift;
    assert_eq!(b.world.body_transform(b.active).unwrap().p, q.p);
    q.p.z += 0.000_001;
    b.world
        .reconcile_body_state(b.active, q, Vec3::X, Vec3::ZERO, Default::default())
        .unwrap();
    assert_eq!(
        b.world.body_transform(b.active).unwrap().p.z.to_bits(),
        q.p.z.to_bits()
    );
    branch(&mut a, &mut make2(), &mut [make2()], &pool, &pool, k);
    branch(&mut b, &mut make3(), &mut [make3()], &pool, &pool, k);
}

#[test]
fn axiom4_dirty_slot_cross_history_restore_and_error_atomicity() {
    use baryx::d2::{QueryFilter2d, World2dSnapshot};
    use baryx::d3::{QueryFilter3d, Sphere3d, World3d, World3dSnapshot};
    use baryx::foundation::bvh::{Ray2d, Ray3d};
    use baryx::foundation::math::Aabb2;

    // 1. 3D dirty-slot cross-history restore: stale kinematic spin in dense slot 0 must
    //    never alter sleep transitions or ExactInternal digest when restoring a snapshot.
    let dt = 1.0 / 64.0;
    let cfg = SolverConfig {
        substeps: 1,
        sleep_time_threshold: dt,
        ..Default::default()
    };
    let mut src3 = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let ball3 = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    let body3 = src3
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    src3.attach_shape(body3, ball3.clone()).unwrap();
    src3.apply_torque(body3, Vec3::Y * (1.0 / 64.0)).unwrap();
    let mut snap3 = World3dSnapshot::default();
    src3.capture_snapshot(&mut snap3);

    let mut fresh3 = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let mut polluted3 = World3d::try_with_config(Vec3::ZERO, cfg).unwrap();
    let mut kin = BodyDesc3d::kinematic_at(Vec3::ZERO);
    kin.angular_velocity = Vec3::Y * (1.0 / 4096.0);
    let k_id = polluted3.create_body(kin).unwrap();
    polluted3.attach_shape(k_id, ball3.clone()).unwrap();
    polluted3.step(dt).unwrap();
    polluted3.set_body_enabled(k_id, false).unwrap();
    polluted3.step(dt).unwrap();
    polluted3.destroy_body(k_id).unwrap();

    fresh3.restore_snapshot(&snap3).unwrap();
    polluted3.restore_snapshot(&snap3).unwrap();
    assert_eq!(
        fresh3.state_digest(DigestMode::ExactInternal).unwrap(),
        polluted3.state_digest(DigestMode::ExactInternal).unwrap(),
        "3D dirty-slot restore diverged immediately"
    );
    let ray3 = Ray3d {
        origin: Vec3::new(-3.0, 0.0, 0.0),
        dir: Vec3::X,
        max_t: 10.0,
    };
    for (i, step_dt) in [dt, dt, dt * 0.5, dt, dt, dt].into_iter().enumerate() {
        fresh3.step(step_dt).unwrap();
        polluted3.step(step_dt).unwrap();
        assert_eq!(
            fresh3.is_body_awake(body3),
            polluted3.is_body_awake(body3),
            "3D dirty-slot sleep state diverged at step {i}"
        );
        assert_eq!(
            fresh3.state_digest(DigestMode::ExactInternal).unwrap(),
            polluted3.state_digest(DigestMode::ExactInternal).unwrap(),
            "3D dirty-slot ExactInternal digest diverged at step {i}"
        );
        assert_eq!(
            fresh3
                .cast_ray(ray3, QueryFilter3d::ALL)
                .unwrap()
                .map(|h| h.body_id),
            polluted3
                .cast_ray(ray3, QueryFilter3d::ALL)
                .unwrap()
                .map(|h| h.body_id),
            "3D dirty-slot raycast diverged at step {i}"
        );
    }

    // 2. 3D error-atomicity on failed step: digest, tick, and query epoch remain unchanged.
    let mut err_world = World3d::new();
    let a = err_world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    let b = err_world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.2, 0.0, 0.0)))
        .unwrap();
    err_world.attach_shape(a, ball3.clone()).unwrap();
    err_world.attach_shape(b, ball3).unwrap();
    err_world.sync_queries().unwrap();
    err_world.reserve_rollback_capacity(2, 2, 0, 1).unwrap();
    let before_digest = err_world.state_digest(DigestMode::ExactInternal).unwrap();
    let before_tick = err_world.step_index();
    let before_epoch = err_world.query_view().unwrap().epoch;
    assert!(err_world.step(DT).is_err());
    assert_eq!(
        err_world.state_digest(DigestMode::ExactInternal).unwrap(),
        before_digest
    );
    assert_eq!(err_world.step_index(), before_tick);
    assert_eq!(err_world.query_view().unwrap().epoch, before_epoch);

    // 3. 2D dirty-slot cross-history restore: Disabled -> Awake and recycled shape slot
    //    with identical AABB must both restore live BVH proxies, PairTable owners, and digests.
    let mut w2 = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let box2 = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
    let body_a = w2.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w2.attach_shape(body_a, box2.clone()).unwrap();
    let mut snap_awake = World2dSnapshot::default();
    w2.capture_snapshot(&mut snap_awake);

    // Pollute via Disabled -> Awake transition.
    w2.set_body_enabled(body_a, false).unwrap();
    let mut snap_disabled = World2dSnapshot::default();
    w2.capture_snapshot(&mut snap_disabled);
    let ray2 = Ray2d {
        origin: Vec2::new(-3.0, 0.0),
        dir: Vec2::X,
        max_t: 10.0,
    };
    for _ in 0..8 {
        w2.restore_snapshot(&snap_awake).unwrap();
        let hit = w2.cast_ray(ray2, QueryFilter2d::ALL).unwrap();
        assert_eq!(hit.map(|h| h.body_id), Some(body_a));
        let mut found = Vec::new();
        w2.query_aabb(
            Aabb2::new(Vec2::splat(-1.0), Vec2::splat(1.0)),
            QueryFilter2d::ALL,
            &mut found,
        )
        .unwrap();
        assert_eq!(found.len(), 1);
        w2.restore_snapshot(&snap_disabled).unwrap();
        assert!(w2.cast_ray(ray2, QueryFilter2d::ALL).unwrap().is_none());
    }

    // Pollute via shape-slot reuse on a different body with identical AABB, then restore.
    let mut reused2 = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    reused2.restore_snapshot(&snap_awake).unwrap();
    reused2.destroy_body(body_a).unwrap();
    let body_c = reused2
        .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
        .unwrap();
    reused2.attach_shape(body_c, box2).unwrap();
    reused2.step(DT).unwrap();

    let mut fresh2 = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    fresh2.restore_snapshot(&snap_awake).unwrap();
    reused2.restore_snapshot(&snap_awake).unwrap();
    for step_dt in [DT, DT * 0.5, DT] {
        fresh2.step(step_dt).unwrap();
        reused2.step(step_dt).unwrap();
        assert_eq!(
            fresh2.state_digest(DigestMode::ExactInternal).unwrap(),
            reused2.state_digest(DigestMode::ExactInternal).unwrap()
        );
        assert_eq!(
            fresh2
                .cast_ray(ray2, QueryFilter2d::ALL)
                .unwrap()
                .map(|h| h.body_id),
            Some(body_a)
        );
        assert_eq!(
            reused2
                .cast_ray(ray2, QueryFilter2d::ALL)
                .unwrap()
                .map(|h| h.body_id),
            Some(body_a)
        );
    }
}

#[test]
fn axiom5_y_forked_branch_rollback_and_cross_world_pool_boundedness() {
    use baryx::d2::{Circle2d, QueryFilter2d, World2dSnapshot};
    use baryx::foundation::bvh::Ray2d;

    // 1. Y-forked 2D Disabled -> Sleeping branch restore with identical fixed_set_epoch:
    //    restoring Branch B onto Branch A must publish B's BVH proxy and remove A's stale proxy.
    let mut base = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let circle = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    let a = base
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-5.0, 0.0)))
        .unwrap();
    let b = base
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(5.0, 0.0)))
        .unwrap();
    base.attach_shape(a, circle.clone()).unwrap();
    base.attach_shape(b, circle).unwrap();
    base.set_body_enabled(a, false).unwrap();
    base.set_body_enabled(b, false).unwrap();

    let mut snap_base = World2dSnapshot::default();
    base.capture_snapshot(&mut snap_base);

    let mut branch_a = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let mut branch_b = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    branch_a.restore_snapshot(&snap_base).unwrap();
    branch_b.restore_snapshot(&snap_base).unwrap();

    branch_a.set_body_enabled(a, true).unwrap();
    branch_a.set_body_sleeping(a, true).unwrap();
    branch_b.set_body_enabled(b, true).unwrap();
    branch_b.set_body_sleeping(b, true).unwrap();

    let mut snap_b = World2dSnapshot::default();
    branch_b.capture_snapshot(&mut snap_b);
    branch_a.restore_snapshot(&snap_b).unwrap();

    let ray_a = Ray2d {
        origin: Vec2::new(-8.0, 0.0),
        dir: Vec2::X,
        max_t: 6.0,
    };
    let ray_b = Ray2d {
        origin: Vec2::new(2.0, 0.0),
        dir: Vec2::X,
        max_t: 6.0,
    };
    assert!(
        branch_a
            .cast_ray(ray_a, QueryFilter2d::ALL)
            .unwrap()
            .is_none(),
        "stale proxy for A survived Y-forked restore"
    );
    assert_eq!(
        branch_a
            .cast_ray(ray_b, QueryFilter2d::ALL)
            .unwrap()
            .map(|h| h.body_id),
        Some(b),
        "live proxy for B missing after Y-forked restore"
    );

    // 2. Y-forked RagdollPool3d reverse-order slot activation + overwrite capture_state SSOT.
    #[cfg(feature = "ragdoll")]
    {
        use baryx::d3::{BodyPose3d, Quat, World3d, World3dSnapshot};
        use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};

        let mut rw = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let mut pool = RagdollPool3d::new(
            &mut rw,
            asset.clone(),
            2,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        )
        .unwrap();
        let n = asset.bones().len();
        let bind = vec![BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY); n];
        pool.activate(&mut rw, 0, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
        pool.activate(&mut rw, 1, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
        pool.detach_limb(&mut rw, 0, 1).unwrap();
        pool.detach_limb(&mut rw, 1, 1).unwrap();

        // Inherent capture_state must overwrite without growing buffer on repeated calls.
        let mut s_world = World3dSnapshot::default();
        let mut s_pool = Vec::new();
        rw.capture_snapshot(&mut s_world);
        pool.capture_state(&mut s_pool);
        let len_once = s_pool.len();
        pool.capture_state(&mut s_pool);
        assert_eq!(
            s_pool.len(),
            len_once,
            "inherent capture_state must overwrite"
        );

        // Branch A activates (0, 1).
        pool.activate(&mut rw, 0, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
        pool.activate(&mut rw, 1, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
        let mut a_world = World3dSnapshot::default();
        let mut a_pool = Vec::new();
        rw.capture_snapshot(&mut a_world);
        pool.capture_state(&mut a_pool);

        // Restore S, then Branch B activates (1, 0) in reverse order.
        rw.restore_snapshot(&s_world).unwrap();
        pool.restore_with_world(&rw, &s_pool).unwrap();
        pool.activate(&mut rw, 1, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();
        pool.activate(&mut rw, 0, RagdollMode::Dynamic, &bind, &bind, DT)
            .unwrap();

        // Cross-branch restore from B directly back to A must succeed cleanly.
        rw.restore_snapshot(&a_world).unwrap();
        pool.restore_with_world(&rw, &a_pool)
            .expect("Y-forked ragdoll cross-branch restore must succeed");
    }

    // 3. 64-iteration cross-world A.capture -> B.restore -> A.step with articulated tree.
    #[cfg(feature = "articulation")]
    {
        use baryx::d3::{
            ArticulationTree, Base, LinkBody, Quat, Sphere3d, Transform3, World3d, World3dSnapshot,
        };

        let mut wa = World3d::new();
        let mut wb = World3d::new();
        let tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::ONE)),
            Transform3 {
                p: Vec3::Y * 3.0,
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let art = wa.create_articulation(tree).unwrap();
        let link = wa.articulation_link(art, 0).unwrap();
        wa.attach_articulation_shape(
            link,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        let mut snap = World3dSnapshot::default();
        for _ in 0..64 {
            wa.capture_snapshot(&mut snap);
            wb.restore_snapshot(&snap).unwrap();
            assert_eq!(
                wa.state_digest(DigestMode::ExactInternal).unwrap(),
                wb.state_digest(DigestMode::ExactInternal).unwrap()
            );
            wa.step(DT).unwrap();
        }
    }
}
