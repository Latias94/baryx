mod wire;

// Keep two concrete enums so existing variant imports and unconstrained constructors
// still work. Only absolute positions and the command magic depend on precision.
mod commands {
    use super::wire::{read_vec2 as read_point, write_vec2 as write_point};
    use baryx_2d::{Transform2 as WorldTransform, Vec2 as WorldPoint, World2d as World};
    const CMD2D_MAGIC: &[u8; 4] = b"BC2D";
    include!("commands.rs");
    define_commands!(CreateBody);
}

#[cfg(feature = "f64-world")]
mod commands_f64 {
    use super::wire::{read_dvec2 as read_point, write_dvec2 as write_point};
    use baryx_2d::{
        DVec2 as WorldPoint, World2dF64 as World, WorldTransform2F64 as WorldTransform,
    };
    const CMD2D_MAGIC: &[u8; 4] = b"BD2D";
    include!("commands.rs");
    define_commands!(CreateBodyLocal, CreateBody);
}

#[cfg(feature = "f64-world")]
use commands_f64::run_commands_2d as run_commands_2d_f64;
#[cfg(feature = "f64-world")]
pub use commands_f64::{
    RecordedCommand2d as RecordedCommand2dF64, apply_commands_2d as apply_commands_2d_f64,
    apply_commands_2d_with_custom as apply_commands_2d_f64_with_custom,
    decode_commands_2d as decode_commands_2d_f64, encode_commands_2d as encode_commands_2d_f64,
};

pub use commands::{
    RecordedCommand2d, apply_commands_2d, apply_commands_2d_with_custom, decode_commands_2d,
    encode_commands_2d,
};

use super::*;
use baryx_2d::{CustomConstraintRegistry2d, World2d, WorldStateDiff2d, diff_world_state_2d};
#[cfg(feature = "f64-world")]
use baryx_2d::{World2dF64, diff_world_state_2d_f64};
use baryx_core::scheduler::InlineScheduler;
use baryx_foundation::math::{abs_f32, max_f32};
use commands::run_commands_2d;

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

trait RecordableWorld2d: session::RecordableWorld<Registry = CustomConstraintRegistry2d> {
    fn diff(&self, other: &Self) -> Option<WorldStateDiff2d>;
}
impl session::RecordableWorld for World2d {
    const KIND: WorldKind = WorldKind::World2d;
    world_io!(
        RecordedCommand2d,
        CustomConstraintRegistry2d,
        encode_commands_2d,
        decode_commands_2d,
        run_commands_2d
    );
    fn profile(&self) -> RecordingStepProfile {
        capture_step_profile_2d(self)
    }
}
impl RecordableWorld2d for World2d {
    fn diff(&self, other: &Self) -> Option<WorldStateDiff2d> {
        diff_world_state_2d(self, other)
    }
}
#[cfg(feature = "f64-world")]
impl session::RecordableWorld for World2dF64 {
    const KIND: WorldKind = WorldKind::World2dF64;
    world_io!(
        RecordedCommand2dF64,
        CustomConstraintRegistry2d,
        encode_commands_2d_f64,
        decode_commands_2d_f64,
        run_commands_2d_f64
    );
    fn profile(&self) -> RecordingStepProfile {
        capture_step_profile_2d(self)
    }
}
#[cfg(feature = "f64-world")]
impl RecordableWorld2d for World2dF64 {
    fn diff(&self, other: &Self) -> Option<WorldStateDiff2d> {
        diff_world_state_2d_f64(self, other)
    }
}

/// In-memory recorder for World2d.
pub type WorldRecorder2d = session::Recorder<World2d>;
/// Streaming recorder for World2d.
#[cfg(feature = "std")]
pub type StreamingWorldRecorder2d<W> = session::Stream<W, World2d>;
/// Seekable replayer for World2d.
pub type WorldReplayer2d<'a> = session::Replayer<'a, World2d>;
/// Constraint codecs, command handler and stepper for World2d.
pub type ReplayOptions2d<'a> = ReplayOptions<'a, World2d, CustomConstraintRegistry2d>;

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

/// In-memory recorder for World2dF64.
#[cfg(feature = "f64-world")]
pub type WorldRecorder2dF64 = session::Recorder<World2dF64>;
/// Streaming recorder for World2dF64.
#[cfg(feature = "f64-world")]
#[cfg(feature = "std")]
pub type StreamingWorldRecorder2dF64<W> = session::Stream<W, World2dF64>;
/// Seekable replayer for World2dF64.
#[cfg(feature = "f64-world")]
pub type WorldReplayer2dF64<'a> = session::Replayer<'a, World2dF64>;
/// Constraint codecs, command handler and stepper for World2dF64.
#[cfg(feature = "f64-world")]
pub type ReplayOptions2dF64<'a> = ReplayOptions<'a, World2dF64, CustomConstraintRegistry2d>;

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
fn diff_recordings_2d_core<T: RecordableWorld2d>(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut T,
    world_b: &mut T,
    registry: &CustomConstraintRegistry2d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
    let ra = session::Replayer::<T>::from_bytes_with_limits(a_bytes, limits)?;
    let rb = session::Replayer::<T>::from_bytes_with_limits(b_bytes, limits)?;
    let view_a = ra.archive_ref();
    let view_b = rb.archive_ref();
    let Some((divergence, state_diff, diff_error, note_a, note_b)) =
        diff_archives_with_restore(&view_a, &view_b, |frame_index| {
            ra.restore_frame_with_registry(frame_index, world_a, registry)?;
            rb.restore_frame_with_registry(frame_index, world_b, registry)?;
            Ok(world_a.diff(world_b))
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
