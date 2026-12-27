//! End-to-end synchronization and replay contracts for the flat v1 formats.
#![cfg(all(feature = "2d", feature = "3d", feature = "std"))]

use baryx::core::{rollback::DigestMode::ExactInternal, scheduler::InlineScheduler};
use baryx::foundation::{BinaryLimitKind, binary::BinaryLimits, error::PhysicsError};
use baryx::{d2, d3, delta::*, recording::*};
use d2::Vec2;
use d3::Vec3;

const DT: f32 = 1.0 / 64.0;

macro_rules! delta_contract {
    ($name:ident, $encoder:ty, $decoder:ty, $build:expr, $step:expr, $teleport:expr,
     $velocity:expr, $angular:expr, $moves:ident, $digest:ident) => {
        #[test]
        fn $name() {
            let build = $build;
            let step = $step;
            let teleport = $teleport;
            let (mut source, id) = build(true);
            let (mut target, _) = build(true);
            let (mut blocked, _) = build(false);
            let mut encoder = <$encoder>::new();
            let decoder = <$decoder>::new();
            let mut wire = Vec::new();
            for world in [&mut source, &mut target] {
                world.set_body_sleeping(id, true).unwrap();
                step(world);
            }
            encoder.sync_baseline(&source);
            source.set_body_velocity(id, $velocity, $angular).unwrap();
            step(&mut source);
            source.set_body_sleeping(id, true).unwrap();
            step(&mut source);
            step(&mut source);
            assert!(source.$moves().is_empty());
            let frame = encoder.encode_delta(&source, &mut wire).unwrap();
            assert!(frame.bodies[0].position.is_some());
            assert!(frame.bodies[0].flags.went_to_sleep);
            decoder.apply_delta(&mut target, &wire).unwrap();
            assert_eq!(target.is_body_awake(id), Some(false));
            blocked.set_body_velocity(id, $velocity, $angular).unwrap();
            step(&mut blocked);
            let before = blocked.$digest(ExactInternal).unwrap();
            let epoch = blocked.query_view().unwrap().epoch;
            let moves = blocked.$moves().to_vec();
            assert!(!moves.is_empty());
            assert_eq!(
                decoder.apply_delta(&mut blocked, &wire).unwrap_err(),
                PhysicsError::InvalidParameter
            );
            assert_eq!(blocked.$digest(ExactInternal).unwrap(), before);
            assert_eq!(blocked.query_view().unwrap().epoch, epoch);
            assert_eq!(blocked.$moves(), moves);
            step(&mut source);
            assert!(
                encoder
                    .encode_delta(&source, &mut wire)
                    .unwrap()
                    .bodies
                    .is_empty()
            );

            source.set_body_velocity(id, $velocity, $angular).unwrap();
            step(&mut source);
            let ordinary = encoder.encode_delta(&source, &mut wire).unwrap();
            assert!(ordinary.bodies[0].position.is_some());
            assert!(!ordinary.bodies[0].flags.teleported);
            decoder.apply_delta(&mut target, &wire).unwrap();
            step(&mut target);
            assert!(!target.$moves()[0].teleported);

            source
                .set_body_velocity(id, $velocity * 0., $angular)
                .unwrap();
            target
                .set_body_velocity(id, $velocity * 0., $angular)
                .unwrap();
            encoder.sync_baseline(&source);
            teleport(&mut source, id);
            step(&mut source);
            let same_pose = encoder.encode_delta(&source, &mut wire).unwrap();
            assert!(same_pose.bodies[0].position.is_none());
            assert!(same_pose.bodies[0].rotation.is_none());
            assert!(same_pose.bodies[0].flags.teleported);
            let previous_pose = target.body_transform(id).unwrap();
            decoder.apply_delta(&mut target, &wire).unwrap();
            assert_eq!(target.body_transform(id).unwrap(), previous_pose);
            step(&mut target);
            assert!(target.$moves()[0].teleported);
        }
    };
}

fn circle() -> d2::ShapeDesc2d {
    d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap()))
}
fn sphere() -> d3::ShapeDesc3d {
    d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap()))
}

fn scene_2d(enable_sleep: bool) -> (d2::World2d, d2::BodyId) {
    let mut world = d2::World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let mut desc = d2::BodyDesc2d::dynamic_at(Vec2::ZERO);
    desc.enable_sleep = enable_sleep;
    let id = world.create_body(desc).unwrap();
    world.attach_shape(id, circle()).unwrap();
    (world, id)
}
fn scene_3d(enable_sleep: bool) -> (d3::World3d, d3::BodyId) {
    let mut world = d3::World3d::try_with_config(Vec3::ZERO, Default::default()).unwrap();
    let mut desc = d3::BodyDesc3d::dynamic_at(Vec3::ZERO);
    desc.enable_sleep = enable_sleep;
    let id = world.create_body(desc).unwrap();
    world.attach_shape(id, sphere()).unwrap();
    (world, id)
}

delta_contract!(
    delta_lifecycle_2d,
    DeltaEncoder2d,
    DeltaDecoder2d,
    scene_2d,
    |w: &mut d2::World2d| w.step_with_scheduler(DT, &InlineScheduler).unwrap(),
    |w: &mut d2::World2d, id| w
        .set_body_transform(id, w.body_transform(id).unwrap())
        .unwrap(),
    Vec2::X,
    0.,
    moved_bodies,
    canonical_digest
);
#[cfg(feature = "f64-world")]
delta_contract!(
    delta_lifecycle_2d_f64,
    DeltaEncoder2dF64,
    DeltaDecoder2dF64,
    |enable_sleep| {
        let mut w = d2::World2dF64::try_with_config(Vec2::ZERO, Default::default()).unwrap();
        let mut desc = d2::BodyDesc2d::dynamic_at(Vec2::ZERO);
        desc.enable_sleep = enable_sleep;
        let id = w.create_body_f64(d2::DVec2::ZERO, desc).unwrap();
        w.attach_shape(id, circle()).unwrap();
        (w, id)
    },
    |w: &mut d2::World2dF64| w.step_with_scheduler(DT, &InlineScheduler).unwrap(),
    |w: &mut d2::World2dF64, id| w
        .set_body_transform_f64(id, w.body_transform_f64(id).unwrap())
        .unwrap(),
    Vec2::X,
    0.,
    moved_bodies_f64,
    canonical_digest
);
delta_contract!(
    delta_lifecycle_3d,
    DeltaEncoder3d,
    DeltaDecoder3d,
    scene_3d,
    |w: &mut d3::World3d| w.step(DT).unwrap(),
    |w: &mut d3::World3d, id| {
        let p = w.body_transform(id).unwrap();
        w.set_body_transform(id, p.p, p.q).unwrap()
    },
    Vec3::X,
    Vec3::ZERO,
    moved_bodies,
    state_digest
);
#[cfg(feature = "f64-world")]
delta_contract!(
    delta_lifecycle_3d_f64,
    DeltaEncoder3dF64,
    DeltaDecoder3dF64,
    |enable_sleep| {
        let mut w = d3::World3dF64::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let mut desc = d3::BodyDesc3d::dynamic_at(d3::DVec3::ZERO);
        desc.enable_sleep = enable_sleep;
        let id = w.create_body(desc).unwrap();
        w.attach_shape(id, sphere()).unwrap();
        (w, id)
    },
    |w: &mut d3::World3dF64| w.step(DT).unwrap(),
    |w: &mut d3::World3dF64, id| {
        let p = w.body_transform(id).unwrap();
        w.set_body_transform(id, p.p, p.q).unwrap()
    },
    Vec3::X,
    Vec3::ZERO,
    moved_bodies,
    state_digest
);

macro_rules! parked_and_mounted {
    ($name:ident, $world:ty, $pos:ty, $encoder:ty, $decoder:ty) => {
        #[test]
        fn $name() {
            let build = || {
                let mut w = <$world>::new();
                let id = w
                    .create_body(d3::BodyDesc3d::dynamic_at(<$pos>::ZERO))
                    .unwrap();
                w.set_body_enabled(id, false).unwrap();
                let leaf = baryx::foundation::bvh::Bvh4Leaf3d {
                    bounds: d3::Aabb3::new(Vec3::ZERO, Vec3::splat(1.)),
                    leaf_id: 7,
                    tie_key: 7,
                    filter: Default::default(),
                };
                let chunk = w
                    .mount_static_chunk(d3::StaticChunkBvh4_3d::prepare(
                        d3::DVec3::ZERO,
                        vec![leaf],
                    ))
                    .unwrap();
                (w, id, chunk)
            };
            let (mut source, id, chunk) = build();
            let (mut target, _, _) = build();
            let mut enc = <$encoder>::new();
            let dec = <$decoder>::new();
            let mut wire = Vec::new();
            let p = <$pos>::new(2., 0., 0.);
            source
                .set_body_transform(id, p, d3::Quat::IDENTITY)
                .unwrap();
            for _ in 0..2 {
                let frame = enc.encode_delta(&source, &mut wire).unwrap();
                assert_eq!(frame.bodies.len(), 1);
                let update = &frame.bodies[0];
                assert_eq!(update.body_id, id);
                assert!(update.linear_velocity.is_none() && update.angular_velocity.is_none());
                assert!(!update.flags.went_to_sleep && !update.flags.woke_up);
                dec.apply_delta(&mut target, &wire).unwrap();
                assert_eq!(target.body_transform(id).unwrap().p, p);
                assert_eq!(target.is_body_enabled(id), Some(false));
                enc.reset();
            }
            enc.sync_baseline(&source);
            source.unmount_static_chunk(chunk).unwrap();
            let frame = enc.encode_delta(&source, &mut wire).unwrap();
            assert!(frame.removed_bodies.is_empty() && frame.bodies.is_empty());
            for w in [&mut source, &mut target] {
                w.set_body_enabled(id, true).unwrap();
            }
            target.set_body_velocity(id, Vec3::X, Vec3::Y).unwrap();
            let resumed = enc.encode_delta(&source, &mut wire).unwrap();
            assert_eq!(resumed.bodies[0].linear_velocity, Some(Vec3::ZERO));
            assert_eq!(resumed.bodies[0].angular_velocity, Some(Vec3::ZERO));
            dec.apply_delta(&mut target, &wire).unwrap();
            assert_eq!(target.body_velocity(id), source.body_velocity(id));
            for w in [&mut source, &mut target] {
                w.set_body_enabled(id, false).unwrap();
            }
            let parked = enc.encode_delta(&source, &mut wire).unwrap();
            assert!(parked.removed_bodies.is_empty() && parked.bodies.is_empty());
            source.destroy_body(id).unwrap();
            assert_eq!(
                enc.encode_delta(&source, &mut wire).unwrap().removed_bodies,
                [id]
            );
        }
    };
}
parked_and_mounted!(
    disabled_and_mounted_3d,
    d3::World3d,
    Vec3,
    DeltaEncoder3d,
    DeltaDecoder3d
);
#[cfg(feature = "f64-world")]
parked_and_mounted!(
    disabled_and_mounted_3d_f64,
    d3::World3dF64,
    d3::DVec3,
    DeltaEncoder3dF64,
    DeltaDecoder3dF64
);

#[test]
fn sparse_half_space_commands_keep_normal_bits() {
    let mut world = d3::World3d::new();
    let body_id = world
        .create_body(d3::BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let plane = d3::HalfSpace3d::try_new(Vec3::new(1., 19., 11.), 0.).unwrap();
    let shape = d3::ShapeDesc3d::new(d3::Shape3d::HalfSpace(plane));
    let commands = [
        RecordedCommand3d::CreateBody {
            desc: d3::BodyDesc3d::static_at(Vec3::X),
            shapes: vec![shape.clone()],
        },
        RecordedCommand3d::AttachShape { body_id, shape },
    ];
    let mut recorder = WorldRecorder3d::try_new(DT, "planes")
        .unwrap()
        .with_keyframe_interval(8);
    recorder.record_frame(&world, None).unwrap();
    recorder
        .step_and_record(&mut world, &commands, None)
        .unwrap();
    let bytes = recorder.to_bytes().unwrap();
    let replay = WorldReplayer3d::from_bytes(&bytes).unwrap();
    let frame = replay.frame(1).unwrap();
    assert!(frame.world_state.is_none());
    let encoded = frame.commands.unwrap();
    let mut roundtrip = Vec::new();
    encode_commands_3d(&decode_commands_3d(encoded).unwrap(), &mut roundtrip).unwrap();
    assert_eq!(roundtrip, encoded);
    let mut target = d3::World3d::new();
    replay.restore_frame(1, &mut target).unwrap();
    assert_eq!(
        target.state_digest(ExactInternal),
        world.state_digest(ExactInternal)
    );
}

// Compare all streams explicitly, including the previously published query view.
macro_rules! publication {
    ($w:ident, $digest:ident) => {{
        let events = $w.events();
        let view = $w.query_view().unwrap();
        (
            $w.$digest(ExactInternal).unwrap(),
            $w.step_index(),
            view.epoch,
            view.kind,
            $w.moved_bodies().to_vec(),
            events.contacts.clone(),
            events.sensors.clone(),
            events.quarantined.clone(),
            events.broken_joints.clone(),
            $w.last_determinism_log().entries().to_vec(),
        )
    }};
}

struct ShortSink(std::rc::Rc<std::cell::Cell<usize>>);
impl std::io::Write for ShortSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let n = self.0.get();
        self.0.set(n + 1);
        match n {
            1 => Ok(3),
            2 => Err(std::io::ErrorKind::BrokenPipe.into()),
            _ => Ok(bytes.len()),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn rollback_errors_take_precedence_over_invalid_commands() {
    #[derive(Clone)]
    struct RejectRestore;
    impl baryx::core::extension::WorldExtension for RejectRestore {
        fn extension_id(&self) -> u32 {
            17
        }
        fn capture_tier1(&self, _: &mut Vec<u8>) {}
        fn restore_tier1(&mut self, _: &[u8]) -> Result<(), PhysicsError> {
            Err(PhysicsError::BinaryCapabilityMissing)
        }
        fn encode_deterministic(&self, _: &mut baryx::foundation::hash::CanonicalHasher) {}
    }

    let body_id = d2::BodyId::from_raw(999, 1);
    let mut two = d2::World2d::new();
    two.register_extension(RejectRestore).unwrap();
    assert_eq!(
        apply_commands_2d(&mut two, &[RecordedCommand2d::DestroyBody { body_id }]),
        Err(PhysicsError::BinaryCapabilityMissing)
    );
    let mut three = d3::World3d::new();
    three.register_extension(Box::new(RejectRestore)).unwrap();
    assert_eq!(
        apply_commands_3d(&mut three, &[RecordedCommand3d::DestroyBody { body_id }]),
        Err(PhysicsError::BinaryCapabilityMissing)
    );
}

macro_rules! recording_contract {
    ($name:ident, $scene:ident, $desc:ident, $shape:ident, $v:ident, $command:ident,
     $rec:ident, $stream:ident, $replay:ident, $apply:ident, $encoder:ident, $decoder:ident,
     $digest:ident, $step:expr, $restore:expr) => {
        #[test]
        fn $name() {
            let step = $step;
            let (mut src, body_id) = $scene(true);
            let mut rec = $rec::try_new(DT, "sparse")
                .unwrap()
                .with_keyframe_interval(8);
            rec.record_frame(&src, None).unwrap();
            let commands = [$command::ApplyImpulse {
                body_id,
                impulse: $v::X,
            }];
            $apply(&mut src, &commands).unwrap();
            src.set_gravity($v::Y).unwrap();
            step(&mut src);
            rec.record_frame_with_commands(&src, &commands, None)
                .unwrap();
            let bytes = rec.to_bytes().unwrap();
            let replay = $replay::from_bytes(&bytes).unwrap();

            let (mut dst, _) = $scene(true);
            let mut config = *dst.config();
            config.enable_determinism_log = true;
            dst.set_config(config).unwrap();
            let floor = dst.create_body($desc::static_at(-$v::Y * 0.9)).unwrap();
            dst.attach_shape(floor, $shape()).unwrap();
            $apply(&mut dst, &commands).unwrap();
            step(&mut dst);
            assert!(!dst.events().contacts.is_empty());
            assert!(!dst.moved_bodies().is_empty());
            assert!(!dst.last_determinism_log().entries().is_empty());
            let before = publication!(dst, $digest);
            assert_eq!(
                replay.restore_frame(1, &mut dst),
                Err(PhysicsError::BinaryChecksum)
            );
            assert_eq!(before, publication!(dst, $digest));
            let invalid = $command::DestroyBody {
                body_id: d2::BodyId::from_raw(999, 1),
            };
            assert_eq!(
                $apply(&mut dst, &[commands[0].clone(), invalid]),
                Err(PhysicsError::InvalidHandle)
            );
            assert_eq!(before, publication!(dst, $digest));

            let mut wire = Vec::new();
            src.create_body($desc::static_at($v::ZERO)).unwrap();
            src.create_body($desc::static_at($v::X)).unwrap();
            $encoder::new().encode_delta(&src, &mut wire).unwrap();
            assert_eq!(
                $decoder::new().apply_delta(&mut dst, &wire).unwrap_err(),
                PhysicsError::InvalidHandle
            );
            assert_eq!(before, publication!(dst, $digest));

            let calls = std::rc::Rc::new(std::cell::Cell::new(0));
            let mut stream = $stream::try_new(
                ShortSink(calls.clone()),
                DT,
                "short",
                StreamChunkConfig {
                    frames_per_chunk: 1,
                    max_chunk_bytes: 65536,
                    compress: false,
                },
            )
            .unwrap();
            assert!(matches!(
                stream.step_and_record(&mut dst, &commands, None),
                Err(StreamingRecordingError::Io(_))
            ));
            assert_eq!(before, publication!(dst, $digest));
            assert!(stream.step_and_record(&mut dst, &commands, None).is_err());
            assert_eq!(before, publication!(dst, $digest));
            assert!(stream.finish().is_err());
            assert_eq!(calls.get(), 3);

            let large = vec![
                $command::Custom {
                    tag: 1,
                    payload: vec![0; 1 << 20]
                };
                4
            ];
            let mut other = $rec::try_new(DT, "limit").unwrap();
            assert_eq!(
                other.step_and_record_with_custom(&mut dst, &large, None, |_, _, _| panic!(
                    "over-budget command dispatched"
                )),
                Err(PhysicsError::CapacityExceeded)
            );
            assert_eq!(
                other.record_frame_with_commands(&dst, &large, None),
                Err(PhysicsError::CapacityExceeded)
            );
            assert_eq!(other.frame_count(), 0);
            assert_eq!(before, publication!(dst, $digest));
            other.record_frame(&dst, None).unwrap();
            other.to_bytes().unwrap();
            other.to_chunked_bytes(Default::default()).unwrap();
            ($restore)(&replay, &mut dst, body_id);
            assert_eq!(
                dst.$digest(ExactInternal).unwrap(),
                replay.frame(1).unwrap().digest
            );
        }
    };
}
use d2::BodyDesc2d;
use d3::BodyDesc3d;
recording_contract!(
    recording_transactions_2d,
    scene_2d,
    BodyDesc2d,
    circle,
    Vec2,
    RecordedCommand2d,
    WorldRecorder2d,
    StreamingWorldRecorder2d,
    WorldReplayer2d,
    apply_commands_2d,
    DeltaEncoder2d,
    DeltaDecoder2d,
    canonical_digest,
    |w: &mut d2::World2d| w.step_with_scheduler(DT, &InlineScheduler).unwrap(),
    |r: &WorldReplayer2d<'_>, w: &mut d2::World2d, id| {
        r.restore_frame_with_stepper(1, w, |w, _, dt| {
            assert!(w.body_velocity(id).unwrap().0.x > 0.);
            w.set_gravity(Vec2::Y)?;
            w.step_with_scheduler(dt, &InlineScheduler)
        })
        .unwrap();
    }
);
recording_contract!(
    recording_transactions_3d,
    scene_3d,
    BodyDesc3d,
    sphere,
    Vec3,
    RecordedCommand3d,
    WorldRecorder3d,
    StreamingWorldRecorder3d,
    WorldReplayer3d,
    apply_commands_3d,
    DeltaEncoder3d,
    DeltaDecoder3d,
    state_digest,
    |w: &mut d3::World3d| w.step(DT).unwrap(),
    |r: &WorldReplayer3d<'_>, w: &mut d3::World3d, id| {
        r.restore_frame_with_registry_and_stepper(
            1,
            w,
            &d3::CustomConstraintRegistry3d::new(),
            |w, _, dt| {
                assert!(w.body_velocity(id).unwrap().0.x > 0.);
                w.set_gravity(Vec3::Y)?;
                w.step(dt)
            },
        )
        .unwrap();
    }
);

fn assert_limit(
    error: PhysicsError,
    kind: BinaryLimitKind,
    limit: usize,
    requested: usize,
    knob: &str,
) {
    assert_eq!(
        error,
        PhysicsError::BinaryLimitExceeded {
            kind,
            limit,
            requested
        }
    );
    let message = error.to_string();
    for hint in [knob, "_with_limits", "_unchecked"] {
        assert!(message.contains(hint), "{message}");
    }
}

#[test]
fn default_decode_limits_are_actionable() {
    use baryx::geom3d::CookedTriMeshBlob;
    let limits = BinaryLimits::default();
    let bomb = vec![0; limits.max_total_bytes + 1];
    let check_bytes = |e| {
        assert_limit(
            e,
            BinaryLimitKind::TotalBytes,
            limits.max_total_bytes,
            bomb.len(),
            "max_total_bytes",
        )
    };
    check_bytes(d2::World2d::new().decode_binary_state(&bomb).unwrap_err());
    check_bytes(d3::World3d::new().decode_binary_state(&bomb).unwrap_err());
    check_bytes(CookedTriMeshBlob::load_bytes(&bomb).unwrap_err());
    #[cfg(feature = "vhacd")]
    check_bytes(baryx::vhacd::CookedCompoundBlob::decode_bytes(&bomb).unwrap_err());
    let count = limits.max_extensions + 1;
    assert_limit(
        baryx::core::binary::decode_extensions(&(count as u32).to_le_bytes()).unwrap_err(),
        BinaryLimitKind::Extensions,
        limits.max_extensions,
        count,
        "max_extensions",
    );

    let mut rec = WorldRecorder2d::try_new(DT, "x").unwrap();
    rec.record_frame(&d2::World2d::new(), None).unwrap();
    let frames = RecordingLimits::default().max_frames;
    let mut flat = rec.to_bytes().unwrap();
    flat[21..29].copy_from_slice(&((frames + 1) as u64).to_le_bytes());
    let mut chunked = rec.to_chunked_bytes(Default::default()).unwrap();
    // Header prefix, label, header checksum, then tag, index and flags.
    let pos = 25 + 1 + 32 + 9;
    chunked[pos..pos + 4].copy_from_slice(&((frames + 1) as u32).to_le_bytes());
    for bytes in [&flat, &chunked] {
        let error = WorldReplayer2d::from_bytes(bytes).err().unwrap();
        assert_limit(
            error,
            BinaryLimitKind::Frames,
            frames,
            frames + 1,
            "max_frames",
        );
    }
}
