mod commands;
mod wire;

pub use commands::{
    RecordedCommand2d, apply_commands_2d, apply_commands_2d_with_custom, decode_commands_2d,
    encode_commands_2d,
};

#[cfg(feature = "f64-world")]
pub use commands::{
    RecordedCommand2dF64, apply_commands_2d_f64, apply_commands_2d_f64_with_custom,
    decode_commands_2d_f64, encode_commands_2d_f64,
};

use super::*;
use baryx_2d::{CustomConstraintRegistry2d, Vec2, World2d, World2dCore, WorldStateDiff2d};
#[cfg(feature = "f64-world")]
use baryx_2d::{DVec2, World2dF64};
use baryx_core::scheduler::InlineScheduler;
use baryx_foundation::math::{abs_f32, max_f32};
use commands::CommandPosition2d;

/// Captures a [`RecordingStepProfile`] from `world.step_profile()`, `world.stats()`,
/// `world.custom_constraint_count()`, and active/sleeping contact manifolds.
pub fn capture_step_profile_2d(
    world: &baryx_2d::World2dCore<impl baryx_2d::WorldPos2>,
) -> RecordingStepProfile {
    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[6]);
    let narrowphase_ns = prof.nanos[1];
    let solver_ns = prof.nanos[4];
    let mut max_impulse = 0.0_f32;
    world.visit_contact_manifolds(|_, _, m| {
        for pt in m.points() {
            if pt.normal_impulse.is_finite() {
                max_impulse = max_f32(max_impulse, abs_f32(pt.normal_impulse));
            }
        }
    });
    let max_penetration_m = if prof.max_penetration.is_finite() && prof.max_penetration >= 0.0 {
        prof.max_penetration
    } else {
        0.0
    };
    RecordingStepProfile {
        broadphase_us: broadphase_ns / 1_000,
        narrowphase_us: narrowphase_ns / 1_000,
        solver_us: solver_ns / 1_000,
        total_us: total_ns / 1_000,
        body_count: stats.body_count.min(u32::MAX as usize) as u32,
        awake_count: stats.awake_dynamic_body_count.min(u32::MAX as usize) as u32,
        sleeping_count: stats.sleeping_dynamic_body_count.min(u32::MAX as usize) as u32,
        contact_count: stats.contact_point_count.min(u32::MAX as usize) as u32,
        joint_count: stats.joint_count.min(u32::MAX as usize) as u32,
        custom_constraint_count: world.custom_constraint_count().min(u32::MAX as usize) as u32,
        max_penetration_m,
        max_contact_impulse: max_impulse,
    }
}

impl<P: CommandPosition2d> session::RecordableWorld for World2dCore<P> {
    const KIND: WorldKind = if P::DOUBLE {
        WorldKind::World2dF64
    } else {
        WorldKind::World2d
    };
    world_io!(
        P::Command,
        CustomConstraintRegistry2d,
        P::encode,
        P::decode,
        P::run,
        P::digest,
        P::keyframe,
        P::restore
    );

    fn profile(&self) -> RecordingStepProfile {
        capture_step_profile_2d(self)
    }
}

/// 2D recorder specialized by position precision.
pub type WorldRecorder2dCore<P> = session::Recorder<World2dCore<P>>;
/// 2D streaming recorder specialized by position precision.
#[cfg(feature = "std")]
pub type StreamingWorldRecorder2dCore<W, P> = session::Stream<W, World2dCore<P>>;
/// 2D replayer specialized by position precision.
pub type WorldReplayer2dCore<'a, P> = session::Replayer<'a, World2dCore<P>>;

/// In-memory recorder for World2d.
pub type WorldRecorder2d = WorldRecorder2dCore<Vec2>;
/// Streaming recorder for World2d.
#[cfg(feature = "std")]
pub type StreamingWorldRecorder2d<W> = StreamingWorldRecorder2dCore<W, Vec2>;
/// Seekable replayer for World2d.
pub type WorldReplayer2d<'a> = WorldReplayer2dCore<'a, Vec2>;
/// Constraint codecs, command handler and stepper for World2d.
pub type ReplayOptions2d<'a> = ReplayOptions<'a, World2d, CustomConstraintRegistry2d>;

/// In-memory recorder for World2dF64.
#[cfg(feature = "f64-world")]
pub type WorldRecorder2dF64 = WorldRecorder2dCore<DVec2>;
/// Streaming recorder for World2dF64.
#[cfg(all(feature = "std", feature = "f64-world"))]
pub type StreamingWorldRecorder2dF64<W> = StreamingWorldRecorder2dCore<W, DVec2>;
/// Seekable replayer for World2dF64.
#[cfg(feature = "f64-world")]
pub type WorldReplayer2dF64<'a> = WorldReplayer2dCore<'a, DVec2>;
/// Constraint codecs, command handler and stepper for World2dF64.
#[cfg(feature = "f64-world")]
pub type ReplayOptions2dF64<'a> = ReplayOptions<'a, World2dF64, CustomConstraintRegistry2d>;

impl WorldRecorder2d {
    /// Validates the fixed time step and session label. Every frame initially includes a keyframe.
    pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
        Self::open(fixed_dt, label)
    }
}
#[cfg(feature = "std")]
impl<W: std::io::Write> StreamingWorldRecorder2d<W> {
    /// Validates stream settings and writes the authenticated header.
    pub fn try_new(
        writer: W,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        Self::open(writer, fixed_dt, label, config)
    }
}
impl<'a> WorldReplayer2d<'a> {
    /// Validates and opens a recording under default resource limits.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::default())
    }
}

#[cfg(feature = "f64-world")]
impl WorldRecorder2dF64 {
    /// Validates the fixed time step and session label. Every frame initially includes a keyframe.
    pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
        Self::open(fixed_dt, label)
    }
}
#[cfg(feature = "f64-world")]
#[cfg(feature = "std")]
impl<W: std::io::Write> StreamingWorldRecorder2dF64<W> {
    /// Validates stream settings and writes the authenticated header.
    pub fn try_new(
        writer: W,
        fixed_dt: f32,
        label: &str,
        config: StreamChunkConfig,
    ) -> Result<Self, StreamingRecordingError> {
        Self::open(writer, fixed_dt, label, config)
    }
}
#[cfg(feature = "f64-world")]
impl<'a> WorldReplayer2dF64<'a> {
    /// Validates and opens a recording under default resource limits.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::default())
    }
}
/// Dual-peer 2D desync report combining frame-level divergence with exact 1-ULP state diff.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingDiffReport2d {
    /// First frame-level divergence between peer A and peer B.
    pub divergence: RecordingDivergence,
    /// Exact bit-level world state difference at the first diverging frame, when decodable.
    pub state_diff: Option<WorldStateDiff2d>,
    /// Reason field-level restoration did not produce a state diff.
    pub diff_error: Option<PhysicsError>,
    /// Optional annotation on peer A at the diverging frame.
    pub note_a: Option<String>,
    /// Optional annotation on peer B at the diverging frame.
    pub note_b: Option<String>,
}

/// Hybrid 2D diff report including authoritative positions.
#[cfg(feature = "f64-world")]
pub type RecordingDiffReport2dF64 = RecordingDiffReport2d;
fn diff_recordings_2d_core<P: CommandPosition2d>(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World2dCore<P>,
    world_b: &mut World2dCore<P>,
    registry: &CustomConstraintRegistry2d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
    let ra = WorldReplayer2dCore::<P>::from_bytes_with_limits(a_bytes, limits)?;
    let rb = WorldReplayer2dCore::<P>::from_bytes_with_limits(b_bytes, limits)?;
    let view_a = ra.archive_ref();
    let view_b = rb.archive_ref();
    let Some((divergence, state_diff, diff_error, note_a, note_b)) =
        diff_archives_with_restore(&view_a, &view_b, |frame_index| {
            ra.restore_frame_with_registry(frame_index, world_a, registry)?;
            rb.restore_frame_with_registry(frame_index, world_b, registry)?;
            Ok(P::diff(world_a, world_b))
        })
    else {
        return Ok(None);
    };
    Ok(Some(RecordingDiffReport2d {
        divergence,
        state_diff,
        diff_error,
        note_a,
        note_b,
    }))
}

diff_api!(
    World2d,
    RecordingDiffReport2d,
    CustomConstraintRegistry2d,
    diff_recordings_2d_core,
    diff_recordings_2d,
    diff_recordings_2d_with_limits,
    diff_recordings_2d_with_registry,
    diff_recordings_2d_with_worlds,
    diff_recordings_2d_with_worlds_and_registry
);
#[cfg(feature = "f64-world")]
diff_api!(
    World2dF64,
    RecordingDiffReport2dF64,
    CustomConstraintRegistry2d,
    diff_recordings_2d_core,
    diff_recordings_2d_f64,
    diff_recordings_2d_f64_with_limits,
    diff_recordings_2d_f64_with_registry,
    diff_recordings_2d_f64_with_worlds,
    diff_recordings_2d_f64_with_worlds_and_registry
);
#[cfg(all(test, feature = "f64-world"))]
mod tests {
    use super::*;
    use RecordedCommand2dF64 as Command;
    use baryx_2d::{BodyDesc2d, DVec2, Rot2, Vec2, WorldTransform2F64};
    use baryx_core::rollback::DigestMode;

    #[test]
    fn recorder_and_replayer_2d_f64_command_stream_and_custom_handler_roundtrip() {
        let dt = 1. / 60.;
        let origin = DVec2::new(100_000_000., -100_000_000.);
        let mut world =
            World2dF64::try_with_origin(origin, Vec2::ZERO, Default::default()).unwrap();
        let body_id = world
            .create_body_f64(origin, BodyDesc2d::default())
            .unwrap();
        let mut recorder = WorldRecorder2dF64::try_new(dt, "commands")
            .unwrap()
            .with_keyframe_interval(8);
        recorder.record_keyframe(&world, None).unwrap();

        let transform = WorldTransform2F64 {
            p: origin + DVec2::new(0.125, -0.25),
            q: Rot2::IDENTITY,
        };
        let first = [
            Command::SetTransform { body_id, transform },
            Command::ApplyImpulseAtPoint {
                body_id,
                impulse: Vec2::Y,
                point: origin + DVec2::new(0.625, -0.25),
            },
        ];
        let mut encoded = Vec::new();
        encode_commands_2d_f64(&first, &mut encoded).unwrap();
        assert_eq!(decode_commands_2d_f64(&encoded).unwrap(), first);
        assert_eq!(
            decode_commands_2d(&encoded),
            Err(PhysicsError::BinaryMalformed)
        );
        apply_commands_2d_f64(&mut world, &first).unwrap();
        assert_eq!(world.body_transform_f64(body_id).unwrap().p, transform.p);
        world.step_default(dt).unwrap();
        recorder
            .record_frame_with_commands(&world, &first, None)
            .unwrap();
        let digest = |w: &World2dF64| w.canonical_digest(DigestMode::ExactInternal).unwrap();
        let after_first = digest(&world);

        let second = [
            Command::SetVelocity {
                body_id,
                linear: Vec2::X,
                angular: 0.,
            },
            Command::Custom {
                tag: 7,
                payload: alloc::vec![3, 5],
            },
        ];
        let handler = |w: &mut World2dF64, tag: u32, payload: &[u8]| {
            assert_eq!(tag, 7);
            assert_eq!(payload, &[3, 5]);
            w.apply_impulse(body_id, Vec2::Y * f32::from(payload[0]))
        };
        assert_eq!(
            recorder.step_and_record_with_custom(&mut world, &second, None, |_, _, _| Err(
                PhysicsError::InvalidParameter
            )),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(digest(&world), after_first);
        assert_eq!(recorder.frame_count(), 2);
        recorder
            .step_and_record_with_custom(&mut world, &second, Some("impulse"), handler)
            .unwrap();
        recorder.step_and_record(&mut world, &[], None).unwrap();
        let bytes = recorder.to_bytes().unwrap();
        let replay = WorldReplayer2dF64::from_bytes(&bytes).unwrap();
        assert!(replay.frame(3).unwrap().world_state.is_none());
        assert_eq!(
            decode_commands_2d_f64(replay.frame(2).unwrap().commands.unwrap()).unwrap(),
            second
        );
        let mut dst = World2dF64::new();
        assert_eq!(replay.restore_frame(1, &mut dst).unwrap(), 1);
        assert_eq!(digest(&dst), after_first);
        assert_eq!(
            replay.restore_frame(3, &mut dst),
            Err(PhysicsError::BinaryChecksum)
        );
        assert_eq!(digest(&dst), after_first);
        assert_eq!(
            replay
                .restore_frame_with_custom_handler(3, &mut dst, handler)
                .unwrap(),
            3
        );
        assert_eq!(digest(&dst), digest(&world));
    }
}
