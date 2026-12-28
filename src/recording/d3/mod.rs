mod commands;
mod wire;

pub use commands::{
    RecordedCommand3d, apply_commands_3d, apply_commands_3d_with_custom, decode_commands_3d,
    encode_commands_3d,
};
#[cfg(feature = "f64-world")]
pub use commands::{
    RecordedCommand3dF64, apply_commands_3d_f64, apply_commands_3d_f64_with_custom,
    decode_commands_3d_f64, encode_commands_3d_f64,
};

use super::*;
use baryx_3d::{
    CustomConstraintRegistry3d, Vec3, World3d, World3dCore, WorldPos3, WorldStateDiff3d,
    diff_world_state_3d,
};
#[cfg(feature = "f64-world")]
use baryx_3d::{DVec3, World3dF64};
use baryx_core::scheduler::InlineScheduler;
use baryx_foundation::math::{abs_f32, max_f32};
use commands::{decode_commands_3d_core, encode_commands_3d_core, run_commands_3d_core};

use wire::is_f64_pos3;

#[inline]
const fn world_kind_3d<P: WorldPos3>() -> WorldKind {
    if is_f64_pos3::<P>() {
        WorldKind::World3dF64
    } else {
        WorldKind::World3d
    }
}

/// Captures a [`RecordingStepProfile`] from `world.step_profile()`, `world.stats()`,
/// `world.custom_constraint_count()`, and active/sleeping contact manifolds.
pub fn capture_step_profile_3d<P: WorldPos3>(world: &World3dCore<P>) -> RecordingStepProfile {
    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[8]);
    let narrowphase_ns = prof.nanos[1];
    let solver_ns = prof.nanos[5];
    let mut max_impulse = 0.0_f32;
    world.visit_contact_manifolds(|_, _, m| {
        for pt in m.points() {
            if pt.normal_impulse.is_finite() {
                max_impulse = max_f32(max_impulse, abs_f32(pt.normal_impulse));
            }
        }
    });
    let max_penetration_m = if prof.penetration.is_finite() && prof.penetration >= 0.0 {
        prof.penetration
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

impl<P: WorldPos3> session::RecordableWorld for World3dCore<P> {
    const KIND: WorldKind = world_kind_3d::<P>();
    world_io!(
        RecordedCommand3d<P>,
        CustomConstraintRegistry3d,
        encode_commands_3d_core,
        decode_commands_3d_core,
        run_commands_3d_core,
        |world: &Self| world.state_digest(baryx_core::rollback::DigestMode::ExactInternal),
        Self::encode_binary_state_with_registry,
        Self::decode_binary_state_with_registry_and_limits
    );
    fn profile(&self) -> RecordingStepProfile {
        capture_step_profile_3d(self)
    }
}
/// 3D recorder specialized by position precision.
pub type WorldRecorder3dCore<P> = session::Recorder<World3dCore<P>>;
/// 3D streaming recorder specialized by position precision.
#[cfg(feature = "std")]
pub type StreamingWorldRecorder3dCore<W, P> = session::Stream<W, World3dCore<P>>;
/// 3D replayer specialized by position precision.
pub type WorldReplayer3dCore<'a, P> = session::Replayer<'a, World3dCore<P>>;

/// In-memory recorder for World3d.
pub type WorldRecorder3d = WorldRecorder3dCore<Vec3>;
/// Streaming recorder for World3d.
#[cfg(feature = "std")]
pub type StreamingWorldRecorder3d<W> = StreamingWorldRecorder3dCore<W, Vec3>;
/// Seekable replayer for World3d.
pub type WorldReplayer3d<'a> = WorldReplayer3dCore<'a, Vec3>;
/// Constraint codecs, command handler and stepper for World3d.
pub type ReplayOptions3d<'a> = ReplayOptions<'a, World3d, CustomConstraintRegistry3d>;

impl<P: WorldPos3> WorldRecorder3dCore<P> {
    /// Validates the fixed time step and session label. Every frame initially includes a keyframe.
    pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
        Self::open(fixed_dt, label)
    }
}
#[cfg(feature = "std")]
impl<W: std::io::Write, P: WorldPos3> StreamingWorldRecorder3dCore<W, P> {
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
impl<'a, P: WorldPos3> WorldReplayer3dCore<'a, P> {
    /// Validates and opens a recording under default resource limits.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
        Self::from_bytes_with_limits(bytes, RecordingLimits::default())
    }
}

/// In-memory recorder for World3dF64.
#[cfg(feature = "f64-world")]
pub type WorldRecorder3dF64 = WorldRecorder3dCore<DVec3>;
/// Streaming recorder for World3dF64.
#[cfg(feature = "f64-world")]
#[cfg(feature = "std")]
pub type StreamingWorldRecorder3dF64<W> = StreamingWorldRecorder3dCore<W, DVec3>;
/// Seekable replayer for World3dF64.
#[cfg(feature = "f64-world")]
pub type WorldReplayer3dF64<'a> = WorldReplayer3dCore<'a, DVec3>;
/// Constraint codecs, command handler and stepper for World3dF64.
#[cfg(feature = "f64-world")]
pub type ReplayOptions3dF64<'a> = ReplayOptions<'a, World3dF64, CustomConstraintRegistry3d>;
/// Dual-peer 3D desync report combining frame-level divergence with exact 1-ULP state diff.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordingDiffReport3d<P: WorldPos3 = Vec3> {
    /// First frame-level divergence between peer A and peer B.
    pub divergence: RecordingDivergence,
    /// Exact bit-level world state difference at the first diverging frame, when decodable.
    pub state_diff: Option<WorldStateDiff3d<P>>,
    /// Reason field-level restoration did not produce a state diff.
    pub diff_error: Option<PhysicsError>,
    /// Optional annotation on peer A at the diverging frame.
    pub note_a: Option<String>,
    /// Optional annotation on peer B at the diverging frame.
    pub note_b: Option<String>,
}

/// Hybrid double-precision (`DVec3`) 3D desync report alias.
#[cfg(feature = "f64-world")]
pub type RecordingDiffReport3dF64 = RecordingDiffReport3d<DVec3>;

fn diff_recordings_3d_core<P: WorldPos3>(
    a_bytes: &[u8],
    b_bytes: &[u8],
    world_a: &mut World3dCore<P>,
    world_b: &mut World3dCore<P>,
    registry: &CustomConstraintRegistry3d,
    limits: RecordingLimits,
) -> Result<Option<RecordingDiffReport3d<P>>, PhysicsError> {
    let ra = WorldReplayer3dCore::<P>::from_bytes_with_limits(a_bytes, limits)?;
    let rb = WorldReplayer3dCore::<P>::from_bytes_with_limits(b_bytes, limits)?;
    let view_a = ra.archive_ref();
    let view_b = rb.archive_ref();
    let Some((divergence, state_diff, diff_error, note_a, note_b)) =
        diff_archives_with_restore(&view_a, &view_b, |frame_index| {
            ra.restore_frame_with_registry(frame_index, world_a, registry)?;
            rb.restore_frame_with_registry(frame_index, world_b, registry)?;
            Ok(diff_world_state_3d(world_a, world_b))
        })
    else {
        return Ok(None);
    };
    Ok(Some(RecordingDiffReport3d {
        divergence,
        state_diff,
        diff_error,
        note_a,
        note_b,
    }))
}

diff_api!(
    World3d,
    RecordingDiffReport3d,
    CustomConstraintRegistry3d,
    diff_recordings_3d_core,
    diff_recordings_3d,
    diff_recordings_3d_with_limits,
    diff_recordings_3d_with_registry,
    diff_recordings_3d_with_worlds,
    diff_recordings_3d_with_worlds_and_registry
);
#[cfg(feature = "f64-world")]
diff_api!(
    World3dF64,
    RecordingDiffReport3dF64,
    CustomConstraintRegistry3d,
    diff_recordings_3d_core,
    diff_recordings_3d_f64,
    diff_recordings_3d_f64_with_limits,
    diff_recordings_3d_f64_with_registry,
    diff_recordings_3d_f64_with_worlds,
    diff_recordings_3d_f64_with_worlds_and_registry
);
