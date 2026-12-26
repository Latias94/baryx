//! Offline deterministic recording (`BARYXREC` v1 & streaming `BARYXSTR` v1), command-stream
//! replay, embedded step profiling, keyframe seeking, and dual-peer 1-ULP diffing.
//!
//! Records monotonically increasing simulation ticks alongside canonical 256-bit `ExactInternal`
//! BLAKE3 digests, embedded `BARYXWLD` keyframes, optional deterministic host command streams
//! (`RecordedCommand2d` / `RecordedCommand3d`), and optional
//! [`RecordingStepProfile`](baryx_foundation::binary::recording::RecordingStepProfile)
//! diagnostics. Two recordings from independent peers can be compared offline to pinpoint the
//! exact first diverging tick and first bit-level `WorldStateDiff2d` / `WorldStateDiff3d` field.

#[cfg(any(feature = "2d", feature = "3d"))]
use alloc::{
    string::{String, ToString},
    vec::Vec,
};
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_core::rollback::DigestMode;
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_foundation::binary::{BinaryReader, BinaryWriter, WorldKind};
#[cfg(any(feature = "2d", feature = "3d"))]
use baryx_foundation::error::PhysicsError;

pub use baryx_foundation::binary::compress::{COMPRESS_MAGIC, compress_block, decompress_block};
pub use baryx_foundation::binary::recording::{
    ChunkedRecordingDecoder, ChunkedRecordingWriter, DecodedRecording, MAX_RECORDING_DT,
    MIN_RECORDING_DT, RECORDING_FLAG_COMPRESSED, RECORDING_FLAG_HAS_COMMANDS,
    RECORDING_FLAG_HAS_PROFILES, RECORDING_MAGIC, RECORDING_SCHEMA_MAJOR, RECORDING_SCHEMA_MINOR,
    RECORDING_STEP_PROFILE_BYTES, RecordingArchive, RecordingArchiveRef, RecordingDivergence,
    RecordingEncodeOptions, RecordingFrame, RecordingFrameRef, RecordingHeader, RecordingLimits,
    RecordingStepProfile, STREAM_RECORDING_MAGIC, StreamChunkConfig, decode_recording,
    decode_recording_owned, encode_recording, encode_recording_with_options, find_first_divergence,
};
#[cfg(feature = "std")]
pub use baryx_foundation::binary::recording::{
    StreamingRecordingError, StreamingRecordingReader, StreamingRecordingWriter,
};

#[cfg(any(feature = "2d", feature = "3d"))]
const MAX_COMMANDS_PER_FRAME: usize = 65_536;
#[cfg(any(feature = "2d", feature = "3d"))]
const MAX_CUSTOM_COMMAND_BYTES: usize = 1 << 20;
#[cfg(any(feature = "2d", feature = "3d"))]
const MAX_SHAPES_PER_CREATE: usize = 256;

/// Computes the exact IEEE-754 ULP distance between two canonical `f32` bit patterns,
/// returning `None` if either operand is `NaN` or infinite.
pub fn ulp_distance_f32(a_bits: u32, b_bits: u32) -> Option<u32> {
    let a = f32::from_bits(a_bits);
    let b = f32::from_bits(b_bits);
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let ord = |bits: u32| -> i64 {
        let canon = if bits == 0x8000_0000 { 0 } else { bits };
        if (canon & 0x8000_0000) != 0 {
            -((canon & 0x7FFF_FFFF) as i64)
        } else {
            canon as i64
        }
    };
    Some(ord(a_bits).abs_diff(ord(b_bits)) as u32)
}

/// Computes the exact IEEE-754 ULP distance between two canonical `f64` bit patterns,
/// returning `None` if either operand is `NaN` or infinite.
pub fn ulp_distance_f64(a_bits: u64, b_bits: u64) -> Option<u64> {
    let a = f64::from_bits(a_bits);
    let b = f64::from_bits(b_bits);
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let ord = |bits: u64| -> i128 {
        let canon = if bits == 0x8000_0000_0000_0000 {
            0
        } else {
            bits
        };
        if (canon & 0x8000_0000_0000_0000) != 0 {
            -((canon & 0x7FFF_FFFF_FFFF_FFFF) as i128)
        } else {
            canon as i128
        }
    };
    Some(ord(a_bits).abs_diff(ord(b_bits)) as u64)
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn validate_recorder_params(fixed_dt: f32, label: &str) -> Result<(), PhysicsError> {
    if !fixed_dt.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    if !(MIN_RECORDING_DT..=MAX_RECORDING_DT).contains(&fixed_dt) || label.len() > 256 {
        return Err(PhysicsError::InvalidParameter);
    }
    Ok(())
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn validate_note(note: Option<&str>) -> Result<Option<String>, PhysicsError> {
    match note {
        Some(text) if text.len() > 1024 => Err(PhysicsError::InvalidParameter),
        Some(text) => Ok(Some(text.to_string())),
        None => Ok(None),
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn body_type_to_u8(ty: baryx_core::solver_sets::BodyType) -> u8 {
    ty as u8
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn body_type_from_u8(v: u8) -> Result<baryx_core::solver_sets::BodyType, PhysicsError> {
    use baryx_core::solver_sets::BodyType;
    match v {
        0 => Ok(BodyType::Static),
        1 => Ok(BodyType::Kinematic),
        2 => Ok(BodyType::Dynamic),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn write_bool(w: &mut BinaryWriter<'_>, b: bool) -> Result<(), PhysicsError> {
    w.u8(u8::from(b))
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn read_bool(r: &mut BinaryReader<'_>) -> Result<bool, PhysicsError> {
    match r.u8()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn write_opt_f32(w: &mut BinaryWriter<'_>, val: Option<f32>) -> Result<(), PhysicsError> {
    match val {
        None => w.u8(0),
        Some(v) => {
            w.u8(1)?;
            w.finite_f32(v)
        }
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn read_opt_f32(r: &mut BinaryReader<'_>) -> Result<Option<f32>, PhysicsError> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(r.finite_f32()?)),
        _ => Err(PhysicsError::BinaryMalformed),
    }
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn write_body_id(
    w: &mut BinaryWriter<'_>,
    id: baryx_foundation::id::BodyId,
) -> Result<(), PhysicsError> {
    w.u32(id.index)?;
    w.u32(id.generation)
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn read_body_id(r: &mut BinaryReader<'_>) -> Result<baryx_foundation::id::BodyId, PhysicsError> {
    let index = r.u32()?;
    let generation = r.u32()?;
    Ok(baryx_foundation::id::BodyId::from_raw(index, generation))
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn write_joint_id(
    w: &mut BinaryWriter<'_>,
    id: baryx_foundation::id::JointId,
) -> Result<(), PhysicsError> {
    w.u32(id.index)?;
    w.u32(id.generation)
}

#[cfg(any(feature = "2d", feature = "3d"))]
fn read_joint_id(r: &mut BinaryReader<'_>) -> Result<baryx_foundation::id::JointId, PhysicsError> {
    let index = r.u32()?;
    let generation = r.u32()?;
    Ok(baryx_foundation::id::JointId::from_raw(index, generation))
}

#[cfg(any(feature = "2d", feature = "3d"))]
#[derive(Clone, Debug)]
enum ReplayerStorage<'a> {
    Borrowed(RecordingArchiveRef<'a>),
    Owned(DecodedRecording),
}

#[cfg(any(feature = "2d", feature = "3d"))]
impl<'a> ReplayerStorage<'a> {
    fn decode(bytes: &'a [u8], limits: RecordingLimits) -> Result<Self, PhysicsError> {
        if bytes.len() >= 8 && &bytes[..8] == STREAM_RECORDING_MAGIC {
            return Ok(Self::Owned(decode_recording_owned(bytes, limits)?));
        }
        match decode_recording(bytes, limits) {
            Ok(borrowed) => Ok(Self::Borrowed(borrowed)),
            Err(PhysicsError::BinaryCapabilityMissing) => {
                Ok(Self::Owned(decode_recording_owned(bytes, limits)?))
            }
            Err(e) => Err(e),
        }
    }

    fn header(&self) -> RecordingHeader {
        match self {
            Self::Borrowed(a) => a.header,
            Self::Owned(o) => o.header,
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Borrowed(a) => a.label,
            Self::Owned(o) => &o.archive.label,
        }
    }

    fn frame_count(&self) -> usize {
        match self {
            Self::Borrowed(a) => a.frames.len(),
            Self::Owned(o) => o.archive.frames.len(),
        }
    }

    fn frame(&self, index: usize) -> Option<RecordingFrameRef<'_>> {
        match self {
            Self::Borrowed(a) => a.frames.get(index).copied(),
            Self::Owned(o) => o.archive.frames.get(index).map(RecordingFrame::as_ref),
        }
    }

    fn find_tick(&self, tick: u64) -> Option<usize> {
        match self {
            Self::Borrowed(a) => a.find_tick(tick),
            Self::Owned(o) => o.find_tick(tick),
        }
    }

    fn nearest_keyframe_at_or_before(&self, index: usize) -> Option<usize> {
        match self {
            Self::Borrowed(a) => a.nearest_keyframe_at_or_before(index),
            Self::Owned(o) => o.nearest_keyframe_at_or_before(index),
        }
    }

    fn archive_ref(&self) -> RecordingArchiveRef<'_> {
        match self {
            Self::Borrowed(a) => a.clone(),
            Self::Owned(o) => o.as_ref(),
        }
    }
}

/// 2D offline recording, command-stream replay, and dual-peer diffing helpers.
#[cfg(feature = "2d")]
mod d2_rec {
    use super::*;
    use alloc::sync::Arc;
    use baryx_2d::{
        BodyDesc2d, BodyId, Box2d, BreakableJointDesc2d, Capsule2d, ChainSegment2d, Circle2d,
        CollisionFilter, ConvexPolygon2d, JointDesc2d, JointId, JointKind2d, Rot2, ScaledShape2d,
        Segment2d, Shape2d, ShapeDesc2d, Transform2, Vec2, World2d, World2dSnapshot,
        WorldStateDiff2d, diff_world_state_2d,
    };
    use baryx_core::scheduler::InlineScheduler;
    use baryx_foundation::math::{abs_f32, max_f32};

    const CMD2D_MAGIC: &[u8; 4] = b"BC2D";
    const CMD2D_VERSION: u8 = 1;

    /// Deterministic 2D host mutation command recorded per simulation tick in `BARYXREC` v1.
    #[derive(Clone, Debug, PartialEq)]
    pub enum RecordedCommand2d {
        /// Create a rigid body and immediately attach zero or more shapes in order.
        CreateBody {
            /// Body descriptor.
            desc: BodyDesc2d,
            /// Attached shape descriptors (applied in deterministic slice order).
            shapes: Vec<ShapeDesc2d>,
        },
        /// Attach a shape to an existing live body.
        AttachShape {
            /// Target body handle.
            body_id: BodyId,
            /// Shape descriptor.
            shape: ShapeDesc2d,
        },
        /// Destroy an existing rigid body and its attached shapes/joints.
        DestroyBody {
            /// Target body handle.
            body_id: BodyId,
        },
        /// Teleport a body to an exact world transform.
        SetTransform {
            /// Target body handle.
            body_id: BodyId,
            /// New world transform.
            transform: Transform2,
        },
        /// Prescribe the next kinematic target pose.
        SetKinematicTarget {
            /// Target kinematic body handle.
            body_id: BodyId,
            /// Target position.
            position: Vec2,
            /// Target orientation.
            rotation: Rot2,
        },
        /// Replace linear and angular velocities atomically.
        SetVelocity {
            /// Target body handle.
            body_id: BodyId,
            /// Linear velocity (m/s).
            linear: Vec2,
            /// Angular velocity (rad/s).
            angular: f32,
        },
        /// Explicitly sleep or wake a dynamic body's connected component.
        SetSleeping {
            /// Target body handle.
            body_id: BodyId,
            /// `true` to put the island to sleep, `false` to wake.
            sleeping: bool,
        },
        /// Explicitly wake a body.
        WakeBody {
            /// Target body handle.
            body_id: BodyId,
        },
        /// Add a center-of-mass force for one tick.
        ApplyForce {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Force vector in Newtons.
            force: Vec2,
        },
        /// Apply a center-of-mass linear impulse.
        ApplyImpulse {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Linear impulse in N·s.
            impulse: Vec2,
        },
        /// Apply a linear impulse at a world-space point.
        ApplyImpulseAtPoint {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Linear impulse in N·s.
            impulse: Vec2,
            /// Application point in world coordinates.
            point: Vec2,
        },
        /// Add a scalar torque for one tick.
        ApplyTorque {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Torque in N·m.
            torque: f32,
        },
        /// Apply a scalar angular impulse.
        ApplyAngularImpulse {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Angular impulse in N·m·s.
            impulse: f32,
        },
        /// Create a 2D joint (with optional force/torque breakage limits).
        CreateJoint {
            /// Joint descriptor and optional break thresholds.
            desc: BreakableJointDesc2d,
        },
        /// Destroy a live 2D joint.
        DestroyJoint {
            /// Target joint handle.
            joint_id: JointId,
        },
        /// Update optional force/torque break thresholds on a live joint.
        SetJointBreakLimits {
            /// Target joint handle.
            joint_id: JointId,
            /// Optional maximum reaction force in Newtons.
            force: Option<f32>,
            /// Optional maximum reaction torque in N·m.
            torque: Option<f32>,
        },
        /// Opaque host-defined deterministic command payload dispatched via custom handler.
        Custom {
            /// Application-defined command tag.
            tag: u32,
            /// Opaque deterministic byte payload.
            payload: Vec<u8>,
        },
    }

    fn write_vec2(w: &mut BinaryWriter<'_>, v: Vec2) -> Result<(), PhysicsError> {
        w.finite_f32(v.x)?;
        w.finite_f32(v.y)
    }

    fn read_vec2(r: &mut BinaryReader<'_>) -> Result<Vec2, PhysicsError> {
        Ok(Vec2::new(r.finite_f32()?, r.finite_f32()?))
    }

    fn write_rot2(w: &mut BinaryWriter<'_>, q: Rot2) -> Result<(), PhysicsError> {
        w.finite_f32(q.cos)?;
        w.finite_f32(q.sin)
    }

    fn read_rot2(r: &mut BinaryReader<'_>) -> Result<Rot2, PhysicsError> {
        Ok(Rot2 {
            cos: r.finite_f32()?,
            sin: r.finite_f32()?,
        })
    }

    fn write_tf2(w: &mut BinaryWriter<'_>, tf: Transform2) -> Result<(), PhysicsError> {
        write_vec2(w, tf.p)?;
        write_rot2(w, tf.q)
    }

    fn read_tf2(r: &mut BinaryReader<'_>) -> Result<Transform2, PhysicsError> {
        Ok(Transform2 {
            p: read_vec2(r)?,
            q: read_rot2(r)?,
        })
    }

    fn write_body_desc_2d(w: &mut BinaryWriter<'_>, d: &BodyDesc2d) -> Result<(), PhysicsError> {
        w.u8(body_type_to_u8(d.body_type))?;
        write_vec2(w, d.position)?;
        write_rot2(w, d.rotation)?;
        write_vec2(w, d.linear_velocity)?;
        w.finite_f32(d.angular_velocity)?;
        w.finite_f32(d.linear_damping)?;
        w.finite_f32(d.angular_damping)?;
        w.finite_f32(d.gravity_scale)?;
        write_bool(w, d.enable_sleep)?;
        write_bool(w, d.start_asleep)?;
        write_bool(w, d.fixed_rotation)?;
        write_bool(w, d.is_bullet)?;
        w.u64(d.user_data)
    }

    fn read_body_desc_2d(r: &mut BinaryReader<'_>) -> Result<BodyDesc2d, PhysicsError> {
        Ok(BodyDesc2d {
            body_type: body_type_from_u8(r.u8()?)?,
            position: read_vec2(r)?,
            rotation: read_rot2(r)?,
            linear_velocity: read_vec2(r)?,
            angular_velocity: r.finite_f32()?,
            linear_damping: r.finite_f32()?,
            angular_damping: r.finite_f32()?,
            gravity_scale: r.finite_f32()?,
            enable_sleep: read_bool(r)?,
            start_asleep: read_bool(r)?,
            fixed_rotation: read_bool(r)?,
            is_bullet: read_bool(r)?,
            user_data: r.u64()?,
        })
    }

    fn write_shape_2d(w: &mut BinaryWriter<'_>, s: &Shape2d) -> Result<(), PhysicsError> {
        match s {
            Shape2d::Circle(c) => {
                w.u8(0)?;
                write_vec2(w, c.center)?;
                w.finite_f32(c.radius)
            }
            Shape2d::Box(b) => {
                w.u8(1)?;
                write_vec2(w, b.half_extents)
            }
            Shape2d::Capsule(c) => {
                w.u8(2)?;
                write_vec2(w, c.a)?;
                write_vec2(w, c.b)?;
                w.finite_f32(c.radius)
            }
            Shape2d::Segment(seg) => {
                w.u8(3)?;
                write_vec2(w, seg.a)?;
                write_vec2(w, seg.b)
            }
            Shape2d::ChainSegment(ch) => {
                w.u8(4)?;
                write_vec2(w, ch.ghost1)?;
                write_vec2(w, ch.a)?;
                write_vec2(w, ch.b)?;
                write_vec2(w, ch.ghost2)
            }
            Shape2d::Polygon(poly) => {
                w.u8(5)?;
                w.u8(poly.count)?;
                w.finite_f32(poly.radius)?;
                for &v in &poly.vertices {
                    write_vec2(w, v)?;
                }
                for &n in &poly.normals {
                    write_vec2(w, n)?;
                }
                Ok(())
            }
            Shape2d::Scaled(sc) => {
                w.u8(6)?;
                write_vec2(w, sc.scale())?;
                write_shape_2d(w, sc.shape())
            }
        }
    }

    fn read_shape_2d(r: &mut BinaryReader<'_>) -> Result<Shape2d, PhysicsError> {
        read_shape_2d_inner(r, true)
    }

    fn read_shape_2d_inner(
        r: &mut BinaryReader<'_>,
        allow_scaled: bool,
    ) -> Result<Shape2d, PhysicsError> {
        let shape = match r.u8()? {
            0 => {
                let center = read_vec2(r)?;
                let radius = r.finite_f32()?;
                Shape2d::Circle(Circle2d::try_new_at(center, radius)?)
            }
            1 => Shape2d::Box(Box2d::try_new(read_vec2(r)?)?),
            2 => {
                let a = read_vec2(r)?;
                let b = read_vec2(r)?;
                let radius = r.finite_f32()?;
                Shape2d::Capsule(Capsule2d::try_from_segment(a, b, radius)?)
            }
            3 => {
                let a = read_vec2(r)?;
                let b = read_vec2(r)?;
                Shape2d::Segment(Segment2d::try_new(a, b)?)
            }
            4 => {
                let g1 = read_vec2(r)?;
                let a = read_vec2(r)?;
                let b = read_vec2(r)?;
                let g2 = read_vec2(r)?;
                Shape2d::ChainSegment(ChainSegment2d::try_new(g1, a, b, g2)?)
            }
            5 => {
                let count = r.u8()?;
                if !(3..=8).contains(&count) {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let radius = r.finite_f32()?;
                let mut vertices = [Vec2::ZERO; 8];
                let mut normals = [Vec2::ZERO; 8];
                for p in &mut vertices {
                    *p = read_vec2(r)?;
                }
                for n in &mut normals {
                    *n = read_vec2(r)?;
                }
                Shape2d::Polygon(ConvexPolygon2d {
                    count,
                    vertices,
                    normals,
                    radius,
                })
            }
            6 if allow_scaled => {
                let scale = read_vec2(r)?;
                let baked = read_shape_2d_inner(r, false)?;
                Shape2d::Scaled(Arc::new(ScaledShape2d::from_baked(baked, scale)?))
            }
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        shape.validate()?;
        Ok(shape)
    }

    fn write_shape_desc_2d(w: &mut BinaryWriter<'_>, d: &ShapeDesc2d) -> Result<(), PhysicsError> {
        write_shape_2d(w, &d.shape)?;
        w.u16(d.material)?;
        write_tf2(w, d.local_transform)?;
        w.finite_f32(d.density)?;
        w.finite_f32(d.friction)?;
        w.finite_f32(d.restitution)?;
        w.finite_f32(d.rolling_resistance)?;
        w.finite_f32(d.tangent_speed)?;
        w.u32(d.filter.memberships)?;
        w.u32(d.filter.filters)?;
        write_bool(w, d.is_sensor)?;
        write_bool(w, d.enable_hit_events)?;
        w.u64(d.user_data)
    }

    fn read_shape_desc_2d(r: &mut BinaryReader<'_>) -> Result<ShapeDesc2d, PhysicsError> {
        let shape = read_shape_2d(r)?;
        let material = r.u16()?;
        let local_transform = read_tf2(r)?;
        let density = r.finite_f32()?;
        let friction = r.finite_f32()?;
        let restitution = r.finite_f32()?;
        let rolling_resistance = r.finite_f32()?;
        let tangent_speed = r.finite_f32()?;
        let memberships = r.u32()?;
        let filters = r.u32()?;
        let is_sensor = read_bool(r)?;
        let enable_hit_events = read_bool(r)?;
        let user_data = r.u64()?;
        Ok(ShapeDesc2d {
            shape,
            material,
            local_transform,
            density,
            friction,
            restitution,
            rolling_resistance,
            tangent_speed,
            filter: CollisionFilter {
                memberships,
                filters,
            },
            is_sensor,
            enable_hit_events,
            user_data,
        })
    }

    fn write_joint_desc_2d(
        w: &mut BinaryWriter<'_>,
        d: &BreakableJointDesc2d,
    ) -> Result<(), PhysicsError> {
        write_body_id(w, d.joint.body_a)?;
        write_body_id(w, d.joint.body_b)?;
        match d.joint.kind {
            JointKind2d::Revolute {
                local_anchor_a,
                local_anchor_b,
                reference_angle,
                enable_limit,
                lower_angle,
                upper_angle,
                enable_motor,
                motor_speed,
                max_motor_torque,
            } => {
                w.u8(0)?;
                write_vec2(w, local_anchor_a)?;
                write_vec2(w, local_anchor_b)?;
                w.finite_f32(reference_angle)?;
                write_bool(w, enable_limit)?;
                w.finite_f32(lower_angle)?;
                w.finite_f32(upper_angle)?;
                write_bool(w, enable_motor)?;
                w.finite_f32(motor_speed)?;
                w.finite_f32(max_motor_torque)?;
            }
            JointKind2d::Distance {
                local_anchor_a,
                local_anchor_b,
                length,
                min_length,
                max_length,
            } => {
                w.u8(1)?;
                write_vec2(w, local_anchor_a)?;
                write_vec2(w, local_anchor_b)?;
                w.finite_f32(length)?;
                w.finite_f32(min_length)?;
                w.finite_f32(max_length)?;
            }
            JointKind2d::Weld {
                local_anchor_a,
                local_anchor_b,
                reference_angle,
            } => {
                w.u8(2)?;
                write_vec2(w, local_anchor_a)?;
                write_vec2(w, local_anchor_b)?;
                w.finite_f32(reference_angle)?;
            }
            JointKind2d::Prismatic {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                reference_angle,
                enable_limit,
                lower_translation,
                upper_translation,
                enable_motor,
                motor_speed,
                max_motor_force,
            } => {
                w.u8(3)?;
                write_vec2(w, local_anchor_a)?;
                write_vec2(w, local_anchor_b)?;
                write_vec2(w, local_axis_a)?;
                w.finite_f32(reference_angle)?;
                write_bool(w, enable_limit)?;
                w.finite_f32(lower_translation)?;
                w.finite_f32(upper_translation)?;
                write_bool(w, enable_motor)?;
                w.finite_f32(motor_speed)?;
                w.finite_f32(max_motor_force)?;
            }
            JointKind2d::Motor {
                linear_offset,
                angular_offset,
                max_force,
                max_torque,
                correction_factor,
            } => {
                w.u8(4)?;
                write_vec2(w, linear_offset)?;
                w.finite_f32(angular_offset)?;
                w.finite_f32(max_force)?;
                w.finite_f32(max_torque)?;
                w.finite_f32(correction_factor)?;
            }
            JointKind2d::Wheel {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                enable_limit,
                lower_translation,
                upper_translation,
                enable_motor,
                motor_speed,
                max_motor_torque,
                spring_hertz,
                spring_damping_ratio,
            } => {
                w.u8(5)?;
                write_vec2(w, local_anchor_a)?;
                write_vec2(w, local_anchor_b)?;
                write_vec2(w, local_axis_a)?;
                write_bool(w, enable_limit)?;
                w.finite_f32(lower_translation)?;
                w.finite_f32(upper_translation)?;
                write_bool(w, enable_motor)?;
                w.finite_f32(motor_speed)?;
                w.finite_f32(max_motor_torque)?;
                w.finite_f32(spring_hertz)?;
                w.finite_f32(spring_damping_ratio)?;
            }
            JointKind2d::Filter => w.u8(6)?,
            JointKind2d::Mover {
                target_linear_velocity,
                max_force,
            } => {
                w.u8(7)?;
                write_vec2(w, target_linear_velocity)?;
                write_vec2(w, max_force)?;
            }
            JointKind2d::Pogo {
                local_anchor_a,
                local_anchor_b,
                local_axis_a,
                rest_length,
                spring_hertz,
                spring_damping_ratio,
            } => {
                w.u8(8)?;
                write_vec2(w, local_anchor_a)?;
                write_vec2(w, local_anchor_b)?;
                write_vec2(w, local_axis_a)?;
                w.finite_f32(rest_length)?;
                w.finite_f32(spring_hertz)?;
                w.finite_f32(spring_damping_ratio)?;
            }
        }
        w.finite_f32(d.joint.hertz)?;
        w.finite_f32(d.joint.damping_ratio)?;
        write_bool(w, d.joint.collide_connected)?;
        w.u64(d.joint.user_data)?;
        write_opt_f32(w, d.break_force)?;
        write_opt_f32(w, d.break_torque)
    }

    fn read_joint_desc_2d(r: &mut BinaryReader<'_>) -> Result<BreakableJointDesc2d, PhysicsError> {
        let body_a = read_body_id(r)?;
        let body_b = read_body_id(r)?;
        let kind = match r.u8()? {
            0 => JointKind2d::Revolute {
                local_anchor_a: read_vec2(r)?,
                local_anchor_b: read_vec2(r)?,
                reference_angle: r.finite_f32()?,
                enable_limit: read_bool(r)?,
                lower_angle: r.finite_f32()?,
                upper_angle: r.finite_f32()?,
                enable_motor: read_bool(r)?,
                motor_speed: r.finite_f32()?,
                max_motor_torque: r.finite_f32()?,
            },
            1 => JointKind2d::Distance {
                local_anchor_a: read_vec2(r)?,
                local_anchor_b: read_vec2(r)?,
                length: r.finite_f32()?,
                min_length: r.finite_f32()?,
                max_length: r.finite_f32()?,
            },
            2 => JointKind2d::Weld {
                local_anchor_a: read_vec2(r)?,
                local_anchor_b: read_vec2(r)?,
                reference_angle: r.finite_f32()?,
            },
            3 => JointKind2d::Prismatic {
                local_anchor_a: read_vec2(r)?,
                local_anchor_b: read_vec2(r)?,
                local_axis_a: read_vec2(r)?,
                reference_angle: r.finite_f32()?,
                enable_limit: read_bool(r)?,
                lower_translation: r.finite_f32()?,
                upper_translation: r.finite_f32()?,
                enable_motor: read_bool(r)?,
                motor_speed: r.finite_f32()?,
                max_motor_force: r.finite_f32()?,
            },
            4 => JointKind2d::Motor {
                linear_offset: read_vec2(r)?,
                angular_offset: r.finite_f32()?,
                max_force: r.finite_f32()?,
                max_torque: r.finite_f32()?,
                correction_factor: r.finite_f32()?,
            },
            5 => JointKind2d::Wheel {
                local_anchor_a: read_vec2(r)?,
                local_anchor_b: read_vec2(r)?,
                local_axis_a: read_vec2(r)?,
                enable_limit: read_bool(r)?,
                lower_translation: r.finite_f32()?,
                upper_translation: r.finite_f32()?,
                enable_motor: read_bool(r)?,
                motor_speed: r.finite_f32()?,
                max_motor_torque: r.finite_f32()?,
                spring_hertz: r.finite_f32()?,
                spring_damping_ratio: r.finite_f32()?,
            },
            6 => JointKind2d::Filter,
            7 => JointKind2d::Mover {
                target_linear_velocity: read_vec2(r)?,
                max_force: read_vec2(r)?,
            },
            8 => JointKind2d::Pogo {
                local_anchor_a: read_vec2(r)?,
                local_anchor_b: read_vec2(r)?,
                local_axis_a: read_vec2(r)?,
                rest_length: r.finite_f32()?,
                spring_hertz: r.finite_f32()?,
                spring_damping_ratio: r.finite_f32()?,
            },
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        let hertz = r.finite_f32()?;
        let damping_ratio = r.finite_f32()?;
        let collide_connected = read_bool(r)?;
        let user_data = r.u64()?;
        let break_force = read_opt_f32(r)?;
        let break_torque = read_opt_f32(r)?;
        Ok(BreakableJointDesc2d {
            joint: JointDesc2d {
                body_a,
                body_b,
                kind,
                hertz,
                damping_ratio,
                collide_connected,
                user_data,
            },
            break_force,
            break_torque,
        })
    }

    /// Encodes a slice of 2D replay commands into a canonical binary payload.
    pub fn encode_commands_2d(
        commands: &[RecordedCommand2d],
        out: &mut Vec<u8>,
    ) -> Result<(), PhysicsError> {
        if commands.len() > MAX_COMMANDS_PER_FRAME {
            return Err(PhysicsError::CapacityExceeded);
        }
        let mut buf = Vec::new();
        {
            let mut w = BinaryWriter::new(&mut buf);
            w.bytes(CMD2D_MAGIC)?;
            w.u8(CMD2D_VERSION)?;
            w.u32(commands.len() as u32)?;
            for cmd in commands {
                match cmd {
                    RecordedCommand2d::CreateBody { desc, shapes } => {
                        if shapes.len() > MAX_SHAPES_PER_CREATE {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        w.u8(0)?;
                        write_body_desc_2d(&mut w, desc)?;
                        w.u16(shapes.len() as u16)?;
                        for s in shapes {
                            write_shape_desc_2d(&mut w, s)?;
                        }
                    }
                    RecordedCommand2d::AttachShape { body_id, shape } => {
                        w.u8(1)?;
                        write_body_id(&mut w, *body_id)?;
                        write_shape_desc_2d(&mut w, shape)?;
                    }
                    RecordedCommand2d::DestroyBody { body_id } => {
                        w.u8(2)?;
                        write_body_id(&mut w, *body_id)?;
                    }
                    RecordedCommand2d::SetTransform { body_id, transform } => {
                        w.u8(3)?;
                        write_body_id(&mut w, *body_id)?;
                        write_tf2(&mut w, *transform)?;
                    }
                    RecordedCommand2d::SetKinematicTarget {
                        body_id,
                        position,
                        rotation,
                    } => {
                        w.u8(4)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec2(&mut w, *position)?;
                        write_rot2(&mut w, *rotation)?;
                    }
                    RecordedCommand2d::SetVelocity {
                        body_id,
                        linear,
                        angular,
                    } => {
                        w.u8(5)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec2(&mut w, *linear)?;
                        w.finite_f32(*angular)?;
                    }
                    RecordedCommand2d::SetSleeping { body_id, sleeping } => {
                        w.u8(6)?;
                        write_body_id(&mut w, *body_id)?;
                        write_bool(&mut w, *sleeping)?;
                    }
                    RecordedCommand2d::WakeBody { body_id } => {
                        w.u8(7)?;
                        write_body_id(&mut w, *body_id)?;
                    }
                    RecordedCommand2d::ApplyForce { body_id, force } => {
                        w.u8(8)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec2(&mut w, *force)?;
                    }
                    RecordedCommand2d::ApplyImpulse { body_id, impulse } => {
                        w.u8(9)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec2(&mut w, *impulse)?;
                    }
                    RecordedCommand2d::ApplyImpulseAtPoint {
                        body_id,
                        impulse,
                        point,
                    } => {
                        w.u8(10)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec2(&mut w, *impulse)?;
                        write_vec2(&mut w, *point)?;
                    }
                    RecordedCommand2d::ApplyTorque { body_id, torque } => {
                        w.u8(11)?;
                        write_body_id(&mut w, *body_id)?;
                        w.finite_f32(*torque)?;
                    }
                    RecordedCommand2d::ApplyAngularImpulse { body_id, impulse } => {
                        w.u8(12)?;
                        write_body_id(&mut w, *body_id)?;
                        w.finite_f32(*impulse)?;
                    }
                    RecordedCommand2d::CreateJoint { desc } => {
                        w.u8(13)?;
                        write_joint_desc_2d(&mut w, desc)?;
                    }
                    RecordedCommand2d::DestroyJoint { joint_id } => {
                        w.u8(14)?;
                        write_joint_id(&mut w, *joint_id)?;
                    }
                    RecordedCommand2d::SetJointBreakLimits {
                        joint_id,
                        force,
                        torque,
                    } => {
                        w.u8(15)?;
                        write_joint_id(&mut w, *joint_id)?;
                        write_opt_f32(&mut w, *force)?;
                        write_opt_f32(&mut w, *torque)?;
                    }
                    RecordedCommand2d::Custom { tag, payload } => {
                        if payload.len() > MAX_CUSTOM_COMMAND_BYTES {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        w.u8(16)?;
                        w.u32(*tag)?;
                        w.u32(payload.len() as u32)?;
                        w.bytes(payload)?;
                    }
                }
            }
        }
        *out = buf;
        Ok(())
    }

    /// Validates and decodes a canonical binary 2D command payload.
    pub fn decode_commands_2d(bytes: &[u8]) -> Result<Vec<RecordedCommand2d>, PhysicsError> {
        let mut r = BinaryReader::new(bytes);
        if r.bytes(4)? != CMD2D_MAGIC {
            return Err(PhysicsError::BinaryMalformed);
        }
        if r.u8()? != CMD2D_VERSION {
            return Err(PhysicsError::BinarySchema);
        }
        let count = r.u32()? as usize;
        if count > MAX_COMMANDS_PER_FRAME {
            return Err(PhysicsError::CapacityExceeded);
        }
        if count > r.remaining() {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut cmds = Vec::new();
        cmds.try_reserve(count)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..count {
            let cmd = match r.u8()? {
                0 => {
                    let desc = read_body_desc_2d(&mut r)?;
                    let sc = r.u16()? as usize;
                    if sc > MAX_SHAPES_PER_CREATE {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    let mut shapes = Vec::new();
                    shapes
                        .try_reserve(sc)
                        .map_err(|_| PhysicsError::CapacityExceeded)?;
                    for _ in 0..sc {
                        shapes.push(read_shape_desc_2d(&mut r)?);
                    }
                    RecordedCommand2d::CreateBody { desc, shapes }
                }
                1 => RecordedCommand2d::AttachShape {
                    body_id: read_body_id(&mut r)?,
                    shape: read_shape_desc_2d(&mut r)?,
                },
                2 => RecordedCommand2d::DestroyBody {
                    body_id: read_body_id(&mut r)?,
                },
                3 => RecordedCommand2d::SetTransform {
                    body_id: read_body_id(&mut r)?,
                    transform: read_tf2(&mut r)?,
                },
                4 => RecordedCommand2d::SetKinematicTarget {
                    body_id: read_body_id(&mut r)?,
                    position: read_vec2(&mut r)?,
                    rotation: read_rot2(&mut r)?,
                },
                5 => RecordedCommand2d::SetVelocity {
                    body_id: read_body_id(&mut r)?,
                    linear: read_vec2(&mut r)?,
                    angular: r.finite_f32()?,
                },
                6 => RecordedCommand2d::SetSleeping {
                    body_id: read_body_id(&mut r)?,
                    sleeping: read_bool(&mut r)?,
                },
                7 => RecordedCommand2d::WakeBody {
                    body_id: read_body_id(&mut r)?,
                },
                8 => RecordedCommand2d::ApplyForce {
                    body_id: read_body_id(&mut r)?,
                    force: read_vec2(&mut r)?,
                },
                9 => RecordedCommand2d::ApplyImpulse {
                    body_id: read_body_id(&mut r)?,
                    impulse: read_vec2(&mut r)?,
                },
                10 => RecordedCommand2d::ApplyImpulseAtPoint {
                    body_id: read_body_id(&mut r)?,
                    impulse: read_vec2(&mut r)?,
                    point: read_vec2(&mut r)?,
                },
                11 => RecordedCommand2d::ApplyTorque {
                    body_id: read_body_id(&mut r)?,
                    torque: r.finite_f32()?,
                },
                12 => RecordedCommand2d::ApplyAngularImpulse {
                    body_id: read_body_id(&mut r)?,
                    impulse: r.finite_f32()?,
                },
                13 => RecordedCommand2d::CreateJoint {
                    desc: read_joint_desc_2d(&mut r)?,
                },
                14 => RecordedCommand2d::DestroyJoint {
                    joint_id: read_joint_id(&mut r)?,
                },
                15 => RecordedCommand2d::SetJointBreakLimits {
                    joint_id: read_joint_id(&mut r)?,
                    force: read_opt_f32(&mut r)?,
                    torque: read_opt_f32(&mut r)?,
                },
                16 => {
                    let tag = r.u32()?;
                    let len = r.u32()? as usize;
                    if len > MAX_CUSTOM_COMMAND_BYTES {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    let payload = r.bytes(len)?.to_vec();
                    RecordedCommand2d::Custom { tag, payload }
                }
                _ => return Err(PhysicsError::BinaryMalformed),
            };
            cmds.push(cmd);
        }
        if r.remaining() != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(cmds)
    }

    /// Deterministically applies a slice of [`RecordedCommand2d`] to `world`.
    pub fn apply_commands_2d(
        world: &mut World2d,
        commands: &[RecordedCommand2d],
    ) -> Result<(), PhysicsError> {
        apply_commands_2d_with_custom(world, commands, |_, _, _| Ok(()))
    }

    /// Deterministically applies [`RecordedCommand2d`] to `world`, forwarding
    /// [`RecordedCommand2d::Custom`] payloads to `custom_handler`.
    ///
    /// Atomic: if any command or shape attachment fails, `world` is rolled back bit-for-bit
    /// to its snapshot prior to the batch.
    pub fn apply_commands_2d_with_custom<F>(
        world: &mut World2d,
        commands: &[RecordedCommand2d],
        mut custom_handler: F,
    ) -> Result<(), PhysicsError>
    where
        F: FnMut(&mut World2d, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        if commands.is_empty() {
            return Ok(());
        }
        let mut backup = World2dSnapshot::default();
        world.capture_snapshot(&mut backup);
        let outcome = (|| -> Result<(), PhysicsError> {
            for cmd in commands {
                match cmd {
                    RecordedCommand2d::CreateBody { desc, shapes } => {
                        let id = world.create_body(*desc)?;
                        for shape in shapes {
                            world.attach_shape(id, shape.clone())?;
                        }
                    }
                    RecordedCommand2d::AttachShape { body_id, shape } => {
                        world.attach_shape(*body_id, shape.clone())?;
                    }
                    RecordedCommand2d::DestroyBody { body_id } => {
                        world.destroy_body(*body_id)?;
                    }
                    RecordedCommand2d::SetTransform { body_id, transform } => {
                        world.set_body_transform(*body_id, *transform)?;
                    }
                    RecordedCommand2d::SetKinematicTarget {
                        body_id,
                        position,
                        rotation,
                    } => {
                        world.set_kinematic_target(*body_id, *position, *rotation)?;
                    }
                    RecordedCommand2d::SetVelocity {
                        body_id,
                        linear,
                        angular,
                    } => {
                        world.set_body_velocity(*body_id, *linear, *angular)?;
                    }
                    RecordedCommand2d::SetSleeping { body_id, sleeping } => {
                        world.set_body_sleeping(*body_id, *sleeping)?;
                    }
                    RecordedCommand2d::WakeBody { body_id } => {
                        world.wake_body(*body_id)?;
                    }
                    RecordedCommand2d::ApplyForce { body_id, force } => {
                        world.apply_force(*body_id, *force)?;
                    }
                    RecordedCommand2d::ApplyImpulse { body_id, impulse } => {
                        world.apply_impulse(*body_id, *impulse)?;
                    }
                    RecordedCommand2d::ApplyImpulseAtPoint {
                        body_id,
                        impulse,
                        point,
                    } => {
                        world.apply_impulse_at_point(*body_id, *impulse, *point)?;
                    }
                    RecordedCommand2d::ApplyTorque { body_id, torque } => {
                        world.apply_torque(*body_id, *torque)?;
                    }
                    RecordedCommand2d::ApplyAngularImpulse { body_id, impulse } => {
                        world.apply_angular_impulse(*body_id, *impulse)?;
                    }
                    RecordedCommand2d::CreateJoint { desc } => {
                        let _ = world.create_joint(*desc)?;
                    }
                    RecordedCommand2d::DestroyJoint { joint_id } => {
                        world.destroy_joint(*joint_id)?;
                    }
                    RecordedCommand2d::SetJointBreakLimits {
                        joint_id,
                        force,
                        torque,
                    } => {
                        world.set_joint_break_limits(*joint_id, *force, *torque)?;
                    }
                    RecordedCommand2d::Custom { tag, payload } => {
                        custom_handler(world, *tag, payload)?;
                    }
                }
            }
            Ok(())
        })();
        if outcome.is_err() {
            let _ = world.restore_snapshot(&backup);
        }
        outcome
    }

    /// Captures a [`RecordingStepProfile`] from `world.step_profile()`, `world.stats()`, and
    /// active/sleeping contact manifolds.
    pub fn capture_step_profile_2d(world: &World2d) -> RecordingStepProfile {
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
            extension_count: 0,
            max_penetration_m,
            max_contact_impulse: max_impulse,
        }
    }

    /// Records `World2d` ticks into a BLAKE3-authenticated `BARYXREC` v1 stream.
    #[derive(Clone, Debug)]
    pub struct WorldRecorder2d {
        archive: RecordingArchive,
        keyframe_interval: u64,
        capture_profiles: bool,
        compress: bool,
    }

    impl WorldRecorder2d {
        /// Creates a new 2D recorder with keyframe capture enabled on every recorded frame.
        pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
            validate_recorder_params(fixed_dt, label)?;
            Ok(Self {
                archive: RecordingArchive {
                    world_kind: WorldKind::World2d,
                    fixed_dt,
                    label: label.to_string(),
                    frames: Vec::new(),
                },
                keyframe_interval: 1,
                capture_profiles: false,
                compress: false,
            })
        }

        /// Sets how often embedded `BARYXWLD` keyframes are written (`1` = every recorded frame).
        ///
        /// The first recorded frame always carries a keyframe regardless of `interval`.
        pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
            self.keyframe_interval = interval.max(1);
            self
        }

        /// Enables automatic per-frame [`RecordingStepProfile`] capture.
        pub fn with_profile_capture(mut self, enabled: bool) -> Self {
            self.capture_profiles = enabled;
            self
        }

        /// Enables deterministic `BXLZ` compression when encoding.
        pub fn with_compression(mut self, enabled: bool) -> Self {
            self.compress = enabled;
            self
        }

        /// Appends the current `World2d` tick, embedding a `BARYXWLD` keyframe per the configured
        /// interval.
        pub fn record_frame(
            &mut self,
            world: &World2d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            let embed_keyframe = self.archive.frames.is_empty()
                || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
            self.record_inner(world, None, note, embed_keyframe)
        }

        /// Appends the current `World2d` tick together with the deterministic pre-step command
        /// stream applied to reach this tick.
        pub fn record_frame_with_commands(
            &mut self,
            world: &World2d,
            commands: &[RecordedCommand2d],
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            let embed_keyframe = self.archive.frames.is_empty()
                || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
            let encoded_cmds = if commands.is_empty() {
                None
            } else {
                let mut buf = Vec::new();
                encode_commands_2d(commands, &mut buf)?;
                Some(buf)
            };
            self.record_inner(world, encoded_cmds, note, embed_keyframe)
        }

        /// Applies `commands`, advances `world` by `fixed_dt`, and records the resulting frame
        /// together with the commands and optional step profile.
        pub fn step_and_record(
            &mut self,
            world: &mut World2d,
            commands: &[RecordedCommand2d],
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            self.step_and_record_with_custom(world, commands, note, |_, _, _| Ok(()))
        }

        /// Like [`Self::step_and_record`], forwarding [`RecordedCommand2d::Custom`] commands to
        /// `custom_handler`.
        ///
        /// Atomic: pre-validates `note`, command encoding, and tick monotonicity before mutating
        /// `world`, and rolls `world` back to its prior snapshot if any apply, step, or record
        /// operation fails.
        pub fn step_and_record_with_custom<F>(
            &mut self,
            world: &mut World2d,
            commands: &[RecordedCommand2d],
            note: Option<&str>,
            custom_handler: F,
        ) -> Result<(), PhysicsError>
        where
            F: FnMut(&mut World2d, u32, &[u8]) -> Result<(), PhysicsError>,
        {
            let note_owned = validate_note(note)?;
            let encoded_cmds = if commands.is_empty() {
                None
            } else {
                let mut buf = Vec::new();
                encode_commands_2d(commands, &mut buf)?;
                Some(buf)
            };
            let expected_tick = world
                .step_index()
                .checked_add(1)
                .ok_or(PhysicsError::CapacityExceeded)?;
            if self
                .archive
                .frames
                .last()
                .is_some_and(|prev| expected_tick <= prev.tick)
            {
                return Err(PhysicsError::InvalidParameter);
            }

            let mut backup = World2dSnapshot::default();
            world.capture_snapshot(&mut backup);
            let outcome = (|| -> Result<(), PhysicsError> {
                apply_commands_2d_with_custom(world, commands, custom_handler)?;
                world.step(self.archive.fixed_dt, &InlineScheduler)?;
                let embed_keyframe = self.archive.frames.is_empty()
                    || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
                self.record_inner_prevalidated(world, encoded_cmds, note_owned, embed_keyframe)
            })();
            if outcome.is_err() {
                let _ = world.restore_snapshot(&backup);
            }
            outcome
        }

        /// Appends the current `World2d` tick and unconditionally embeds a `BARYXWLD` keyframe.
        pub fn record_keyframe(
            &mut self,
            world: &World2d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            self.record_inner(world, None, note, true)
        }

        fn record_inner(
            &mut self,
            world: &World2d,
            commands: Option<Vec<u8>>,
            note: Option<&str>,
            embed_keyframe: bool,
        ) -> Result<(), PhysicsError> {
            let note = validate_note(note)?;
            self.record_inner_prevalidated(world, commands, note, embed_keyframe)
        }

        fn record_inner_prevalidated(
            &mut self,
            world: &World2d,
            commands: Option<Vec<u8>>,
            note: Option<String>,
            embed_keyframe: bool,
        ) -> Result<(), PhysicsError> {
            let tick = world.step_index();
            if self
                .archive
                .frames
                .last()
                .is_some_and(|prev| tick <= prev.tick)
            {
                return Err(PhysicsError::InvalidParameter);
            }
            let digest = world.canonical_digest(DigestMode::ExactInternal)?;
            let world_state = if embed_keyframe {
                let mut bytes = Vec::new();
                world.encode_binary_state(&mut bytes)?;
                Some(bytes)
            } else {
                None
            };
            let profile = self
                .capture_profiles
                .then(|| capture_step_profile_2d(world));
            self.archive.frames.push(RecordingFrame {
                tick,
                digest,
                world_state,
                note,
                commands,
                profile,
            });
            Ok(())
        }

        /// Encodes the accumulated recording into `out` atomically.
        pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
            encode_recording_with_options(
                &self.archive,
                RecordingEncodeOptions {
                    compress: self.compress,
                },
                out,
            )
        }

        /// Encodes the accumulated recording with explicit options into `out` atomically.
        pub fn encode_with_options(
            &self,
            options: RecordingEncodeOptions,
            out: &mut Vec<u8>,
        ) -> Result<(), PhysicsError> {
            encode_recording_with_options(&self.archive, options, out)
        }

        /// Encodes the accumulated recording into a newly allocated byte vector.
        pub fn to_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
            let mut out = Vec::new();
            self.encode(&mut out)?;
            Ok(out)
        }

        /// Encodes the accumulated recording into a `BARYXSTR` v1 streaming chunked byte vector.
        pub fn to_chunked_bytes(&self, config: StreamChunkConfig) -> Result<Vec<u8>, PhysicsError> {
            let mut w = ChunkedRecordingWriter::try_new(
                self.archive.world_kind,
                self.archive.fixed_dt,
                &self.archive.label,
                config,
            )?;
            for f in &self.archive.frames {
                w.push_frame(f.clone())?;
            }
            w.finish()
        }

        /// Read-only access to the underlying recording archive.
        pub fn archive(&self) -> &RecordingArchive {
            &self.archive
        }

        /// Number of frames recorded so far.
        pub fn frame_count(&self) -> usize {
            self.archive.frames.len()
        }

        /// Clears recorded frames while preserving the header configuration.
        pub fn clear(&mut self) {
            self.archive.frames.clear();
        }
    }

    /// Bounded-RAM `std::io::Write` streaming 2D recorder emitting `BARYXSTR` v1 chunks.
    #[cfg(feature = "std")]
    pub struct StreamingWorldRecorder2d<W: std::io::Write> {
        writer: StreamingRecordingWriter<W>,
        fixed_dt: f32,
        keyframe_interval: u64,
        capture_profiles: bool,
        frames_written: u64,
        last_tick: Option<u64>,
    }

    #[cfg(feature = "std")]
    impl<W: std::io::Write> StreamingWorldRecorder2d<W> {
        /// Opens a streaming 2D recorder writing authenticated `BARYXSTR` v1 chunks to `writer`.
        pub fn try_new(
            writer: W,
            fixed_dt: f32,
            label: &str,
            config: StreamChunkConfig,
        ) -> Result<Self, StreamingRecordingError> {
            let writer = StreamingRecordingWriter::try_new(
                writer,
                WorldKind::World2d,
                fixed_dt,
                label,
                config,
            )?;
            Ok(Self {
                writer,
                fixed_dt,
                keyframe_interval: 1,
                capture_profiles: false,
                frames_written: 0,
                last_tick: None,
            })
        }

        /// Configures sparse keyframe cadence (`1` = every frame).
        pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
            self.keyframe_interval = interval.max(1);
            self
        }

        /// Enables automatic per-frame [`RecordingStepProfile`] capture.
        pub fn with_profile_capture(mut self, enabled: bool) -> Self {
            self.capture_profiles = enabled;
            self
        }

        /// Records the current `World2d` state and optional pre-step commands into the stream.
        pub fn record_frame(
            &mut self,
            world: &World2d,
            commands: &[RecordedCommand2d],
            note: Option<&str>,
        ) -> Result<(), StreamingRecordingError> {
            let note = validate_note(note)?;
            let encoded_cmds = if commands.is_empty() {
                None
            } else {
                let mut buf = Vec::new();
                encode_commands_2d(commands, &mut buf)?;
                Some(buf)
            };
            self.record_frame_prevalidated(world, encoded_cmds, note)
        }

        fn record_frame_prevalidated(
            &mut self,
            world: &World2d,
            encoded_cmds: Option<Vec<u8>>,
            note: Option<String>,
        ) -> Result<(), StreamingRecordingError> {
            let tick = world.step_index();
            if self.last_tick.is_some_and(|prev| tick <= prev) {
                return Err(PhysicsError::InvalidParameter.into());
            }
            let embed_kf = self.frames_written == 0
                || self.frames_written.is_multiple_of(self.keyframe_interval);
            let digest = world.canonical_digest(DigestMode::ExactInternal)?;
            let world_state = if embed_kf {
                let mut bytes = Vec::new();
                world.encode_binary_state(&mut bytes)?;
                Some(bytes)
            } else {
                None
            };
            let profile = self
                .capture_profiles
                .then(|| capture_step_profile_2d(world));
            self.writer.write_frame(RecordingFrame {
                tick,
                digest,
                world_state,
                note,
                commands: encoded_cmds,
                profile,
            })?;
            self.frames_written += 1;
            self.last_tick = Some(tick);
            Ok(())
        }

        /// Applies `commands`, steps `world` by `fixed_dt`, and streams the resulting frame.
        ///
        /// Atomic with respect to `world`: pre-validates `note`, command encoding, and tick
        /// monotonicity before mutating `world`, and restores `world` from a snapshot if any
        /// apply, step, or stream write error occurs.
        pub fn step_and_record(
            &mut self,
            world: &mut World2d,
            commands: &[RecordedCommand2d],
            note: Option<&str>,
        ) -> Result<(), StreamingRecordingError> {
            let note_owned = validate_note(note)?;
            let encoded_cmds = if commands.is_empty() {
                None
            } else {
                let mut buf = Vec::new();
                encode_commands_2d(commands, &mut buf)?;
                Some(buf)
            };
            let expected_tick = world
                .step_index()
                .checked_add(1)
                .ok_or(PhysicsError::CapacityExceeded)?;
            if self.last_tick.is_some_and(|prev| expected_tick <= prev) {
                return Err(PhysicsError::InvalidParameter.into());
            }

            let mut backup = World2dSnapshot::default();
            world.capture_snapshot(&mut backup);
            let outcome = (|| -> Result<(), StreamingRecordingError> {
                apply_commands_2d(world, commands)?;
                world.step(self.fixed_dt, &InlineScheduler)?;
                self.record_frame_prevalidated(world, encoded_cmds, note_owned)
            })();
            if outcome.is_err() {
                let _ = world.restore_snapshot(&backup);
            }
            outcome
        }

        /// Finishes the stream, writes the authenticated EOS footer, and returns the writer.
        pub fn finish(self) -> Result<W, StreamingRecordingError> {
            self.writer.finish()
        }
    }

    /// `BARYXREC` v1 (including compressed) and `BARYXSTR` v1 replayer for `World2d` streams.
    #[derive(Clone, Debug)]
    pub struct WorldReplayer2d<'a> {
        storage: ReplayerStorage<'a>,
        limits: RecordingLimits,
    }

    impl<'a> WorldReplayer2d<'a> {
        /// Validates and opens a 2D recording (`BARYXREC` v1 or `BARYXSTR` v1) under default limits.
        pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
            Self::from_bytes_with_limits(bytes, RecordingLimits::default())
        }

        /// Opens a trusted recording without resource ceilings. Wire validation still applies.
        pub fn from_bytes_unchecked(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
            Self::from_bytes_with_limits(bytes, RecordingLimits::unbounded())
        }

        /// Validates and opens a 2D recording under explicit defensive limits.
        pub fn from_bytes_with_limits(
            bytes: &'a [u8],
            limits: RecordingLimits,
        ) -> Result<Self, PhysicsError> {
            let storage = ReplayerStorage::decode(bytes, limits)?;
            if storage.header().world_kind != WorldKind::World2d {
                return Err(PhysicsError::BinarySchema);
            }
            Ok(Self { storage, limits })
        }

        /// Constructs a replayer directly from a previously decoded [`DecodedRecording`].
        pub fn from_decoded(
            decoded: DecodedRecording,
            limits: RecordingLimits,
        ) -> Result<Self, PhysicsError> {
            let limits = limits.validate()?;
            if decoded.header.world_kind != WorldKind::World2d {
                return Err(PhysicsError::BinarySchema);
            }
            Ok(Self {
                storage: ReplayerStorage::Owned(decoded),
                limits,
            })
        }

        /// Validated recording header.
        pub fn header(&self) -> RecordingHeader {
            self.storage.header()
        }

        /// Peer or session label.
        pub fn label(&self) -> &str {
            self.storage.label()
        }

        /// Borrowed validated archive view.
        pub fn archive_ref(&self) -> RecordingArchiveRef<'_> {
            self.storage.archive_ref()
        }

        /// Number of frames in this recording.
        pub fn frame_count(&self) -> usize {
            self.storage.frame_count()
        }

        /// Returns frame metadata at `index`.
        pub fn frame(&self, index: usize) -> Option<RecordingFrameRef<'_>> {
            self.storage.frame(index)
        }

        /// Binary-searches for the frame index recorded at `tick`.
        pub fn find_tick(&self, tick: u64) -> Option<usize> {
            self.storage.find_tick(tick)
        }

        /// Atomically restores `world` to recorded frame `index`, decoding the nearest preceding
        /// `BARYXWLD` keyframe, replaying any recorded command streams, stepping
        /// deterministically with `fixed_dt`, and verifying both `step_index()` and the 256-bit
        /// `ExactInternal` digest against the recorded frame.
        pub fn restore_frame(
            &self,
            index: usize,
            world: &mut World2d,
        ) -> Result<u64, PhysicsError> {
            self.restore_frame_with_custom_handler(index, world, |_, _, _| Ok(()))
        }

        /// Like [`Self::restore_frame`], forwarding [`RecordedCommand2d::Custom`] payloads to
        /// `custom_handler`.
        pub fn restore_frame_with_custom_handler<H>(
            &self,
            index: usize,
            world: &mut World2d,
            mut custom_handler: H,
        ) -> Result<u64, PhysicsError>
        where
            H: FnMut(&mut World2d, u32, &[u8]) -> Result<(), PhysicsError>,
        {
            self.restore_inner(
                index,
                world,
                true,
                &mut custom_handler,
                |w, _next_tick, dt| w.step(dt, &InlineScheduler),
            )
        }

        /// Like [`Self::restore_frame`], delegating each intermediate tick between the nearest
        /// preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)` so
        /// callers can replay custom external inputs or extension controllers.
        pub fn restore_frame_with_stepper<F>(
            &self,
            index: usize,
            world: &mut World2d,
            stepper: F,
        ) -> Result<u64, PhysicsError>
        where
            F: FnMut(&mut World2d, u64, f32) -> Result<(), PhysicsError>,
        {
            self.restore_inner(index, world, false, &mut |_, _, _| Ok(()), stepper)
        }

        fn restore_inner<H, F>(
            &self,
            index: usize,
            world: &mut World2d,
            replay_recorded_commands: bool,
            custom_handler: &mut H,
            mut stepper: F,
        ) -> Result<u64, PhysicsError>
        where
            H: FnMut(&mut World2d, u32, &[u8]) -> Result<(), PhysicsError>,
            F: FnMut(&mut World2d, u64, f32) -> Result<(), PhysicsError>,
        {
            let target = self.frame(index).ok_or(PhysicsError::InvalidParameter)?;
            let kf_idx = self
                .storage
                .nearest_keyframe_at_or_before(index)
                .ok_or(PhysicsError::BinaryMalformed)?;
            let kf = self.frame(kf_idx).ok_or(PhysicsError::BinaryMalformed)?;
            let total_steps = target
                .tick
                .checked_sub(kf.tick)
                .ok_or(PhysicsError::BinaryMalformed)?;
            if total_steps > self.limits.max_frames as u64 {
                return Err(PhysicsError::BinaryLimitExceeded {
                    kind: baryx_foundation::BinaryLimitKind::Frames,
                    limit: self.limits.max_frames,
                    requested: usize::try_from(total_steps).unwrap_or(usize::MAX),
                });
            }
            let blob = kf.world_state.ok_or(PhysicsError::BinaryMalformed)?;
            let dt = self.header().fixed_dt;

            let mut backup = World2dSnapshot::default();
            world.capture_snapshot(&mut backup);

            let outcome = (|| -> Result<u64, PhysicsError> {
                world.decode_binary_state_with_limits(blob, self.limits.binary_limits)?;
                if world.step_index() != kf.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if world.canonical_digest(DigestMode::ExactInternal)? != kf.digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                let mut cur_tick = kf.tick;
                for fi in (kf_idx + 1)..=index {
                    let frame = self.frame(fi).ok_or(PhysicsError::BinaryMalformed)?;
                    if frame.tick <= cur_tick || frame.tick > target.tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    // Step through any unrecorded tick gaps before applying this frame's commands.
                    for gap_tick in (cur_tick + 1)..frame.tick {
                        stepper(world, gap_tick, dt)?;
                    }
                    if replay_recorded_commands && let Some(cmd_bytes) = frame.commands {
                        let cmds = decode_commands_2d(cmd_bytes)?;
                        apply_commands_2d_with_custom(world, &cmds, &mut *custom_handler)?;
                    }
                    stepper(world, frame.tick, dt)?;
                    cur_tick = frame.tick;
                }
                if world.step_index() != target.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if world.canonical_digest(DigestMode::ExactInternal)? != target.digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                Ok(target.tick)
            })();

            if outcome.is_err() {
                let _ = world.restore_snapshot(&backup);
            }
            outcome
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

    /// Compares two 2D recordings under default limits and pinpoints the first diverging tick
    /// plus its first bit-level [`WorldStateDiff2d`] difference.
    pub fn diff_recordings_2d(
        a_bytes: &[u8],
        b_bytes: &[u8],
    ) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
        diff_recordings_2d_with_limits(a_bytes, b_bytes, RecordingLimits::default())
    }

    /// Compares two 2D recordings under explicit defensive limits.
    pub fn diff_recordings_2d_with_limits(
        a_bytes: &[u8],
        b_bytes: &[u8],
        limits: RecordingLimits,
    ) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
        let mut wa = World2d::new();
        let mut wb = World2d::new();
        diff_recordings_2d_with_worlds(a_bytes, b_bytes, &mut wa, &mut wb, limits)
    }

    /// Compares two 2D recordings using caller-provided preconfigured worlds.
    pub fn diff_recordings_2d_with_worlds(
        a_bytes: &[u8],
        b_bytes: &[u8],
        world_a: &mut World2d,
        world_b: &mut World2d,
        limits: RecordingLimits,
    ) -> Result<Option<RecordingDiffReport2d>, PhysicsError> {
        let ra = WorldReplayer2d::from_bytes_with_limits(a_bytes, limits)?;
        let rb = WorldReplayer2d::from_bytes_with_limits(b_bytes, limits)?;
        let view_a = ra.archive_ref();
        let view_b = rb.archive_ref();
        let Some(divergence) = find_first_divergence(&view_a, &view_b) else {
            return Ok(None);
        };
        let (state_diff, diff_error, note_a, note_b) = match divergence {
            RecordingDivergence::DigestMismatch { frame_index, .. }
            | RecordingDivergence::TickMismatch { frame_index, .. } => {
                let fa = ra.frame(frame_index);
                let fb = rb.frame(frame_index);
                let (diff, err) = if view_a.nearest_keyframe_at_or_before(frame_index).is_some()
                    && view_b.nearest_keyframe_at_or_before(frame_index).is_some()
                {
                    match ra
                        .restore_frame(frame_index, world_a)
                        .and_then(|_| rb.restore_frame(frame_index, world_b))
                    {
                        Ok(_) => (diff_world_state_2d(world_a, world_b), None),
                        Err(e) => (None, Some(e)),
                    }
                } else {
                    (None, None)
                };
                (
                    diff,
                    err,
                    fa.and_then(|f| f.note.map(str::to_string)),
                    fb.and_then(|f| f.note.map(str::to_string)),
                )
            }
            _ => (None, None, None, None),
        };
        Ok(Some(RecordingDiffReport2d {
            divergence,
            state_diff,
            diff_error,
            note_a,
            note_b,
        }))
    }
}

#[cfg(all(feature = "2d", feature = "std"))]
pub use d2_rec::StreamingWorldRecorder2d;
#[cfg(feature = "2d")]
pub use d2_rec::{
    RecordedCommand2d, RecordingDiffReport2d, WorldRecorder2d, WorldReplayer2d, apply_commands_2d,
    apply_commands_2d_with_custom, capture_step_profile_2d, decode_commands_2d, diff_recordings_2d,
    diff_recordings_2d_with_limits, diff_recordings_2d_with_worlds, encode_commands_2d,
};

/// 3D offline recording, command-stream replay, and dual-peer diffing helpers.
#[cfg(feature = "3d")]
mod d3_rec {
    use super::*;
    use alloc::sync::Arc;
    use baryx_3d::{
        AngularMotor3d, AngularMotorSpring3d, BodyDesc3d, BodyId, Box3d, Capsule3d,
        CoefficientCombineRule, CollisionFilter, ConvexHull3d, CustomConstraintRegistry3d,
        Cylinder3d, DVec3, EmptyShape3d, GearJoint3d, HalfSpace3d, JointAxis3d, JointDesc3d,
        JointDrive3d, JointFrame3d, JointId, JointKind3d, LockedAxes3d, OffsetCenterOfMassShape3d,
        PathConstraint3d, PathId, PathMotor3d, PathRotationMode3d, PulleyJoint3d, Quat,
        RackAndPinionJoint3d, ScaledShape3d, Shape3d, ShapeDesc3d, Sphere3d, SwingTwistJoint3d,
        TaperedCapsule3d, TaperedCylinder3d, Transform3, Vec3, World3d, World3dSnapshot,
        WorldStateDiff3d, diff_world_state_3d,
    };
    use baryx_core::scheduler::InlineScheduler;
    use baryx_foundation::math::{abs_f32, max_f32};

    const CMD3D_MAGIC: &[u8; 4] = b"BC3D";
    const CMD3D_VERSION: u8 = 1;
    const MAX_HULL_POINTS: usize = 2048;

    /// Deterministic 3D host mutation command recorded per simulation tick in `BARYXREC` v1.
    #[derive(Clone, Debug)]
    pub enum RecordedCommand3d {
        /// Create a 3D rigid body and attach zero or more shapes in deterministic order.
        CreateBody {
            /// Body descriptor.
            desc: BodyDesc3d,
            /// Attached shape descriptors (primitives and convex hulls).
            shapes: Vec<ShapeDesc3d>,
        },
        /// Attach a shape to an existing live body.
        AttachShape {
            /// Target body handle.
            body_id: BodyId,
            /// Shape descriptor.
            shape: ShapeDesc3d,
        },
        /// Destroy an existing rigid body and its attached shapes/joints.
        DestroyBody {
            /// Target body handle.
            body_id: BodyId,
        },
        /// Teleport a body to an exact world position and orientation.
        SetTransform {
            /// Target body handle.
            body_id: BodyId,
            /// New world position.
            position: Vec3,
            /// New world orientation.
            rotation: Quat,
        },
        /// Prescribe the next kinematic target pose.
        SetKinematicTarget {
            /// Target kinematic body handle.
            body_id: BodyId,
            /// Target world position.
            position: Vec3,
            /// Target world orientation.
            rotation: Quat,
        },
        /// Replace linear and angular velocities atomically.
        SetVelocity {
            /// Target body handle.
            body_id: BodyId,
            /// Linear velocity (m/s).
            linear: Vec3,
            /// Angular velocity (rad/s).
            angular: Vec3,
        },
        /// Explicitly sleep or wake a dynamic body's connected component.
        SetSleeping {
            /// Target body handle.
            body_id: BodyId,
            /// `true` to put the island to sleep, `false` to wake.
            sleeping: bool,
        },
        /// Explicitly wake a body.
        WakeBody {
            /// Target body handle.
            body_id: BodyId,
        },
        /// Add a center-of-mass force for one tick.
        ApplyForce {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Force vector in Newtons.
            force: Vec3,
        },
        /// Add a force at a world-space point for one tick.
        ApplyForceAtPoint {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Force vector in Newtons.
            force: Vec3,
            /// Application point in world coordinates.
            point: Vec3,
        },
        /// Apply a center-of-mass linear impulse.
        ApplyImpulse {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Linear impulse in N·s.
            impulse: Vec3,
        },
        /// Apply a world-space linear impulse at a world-space point.
        ApplyImpulseAtPoint {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Linear impulse in N·s.
            impulse: Vec3,
            /// Application point in world coordinates.
            point: Vec3,
        },
        /// Add a world-frame torque for one tick.
        ApplyTorque {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Torque vector in N·m.
            torque: Vec3,
        },
        /// Apply a world-frame angular impulse.
        ApplyAngularImpulse {
            /// Target dynamic body handle.
            body_id: BodyId,
            /// Angular impulse in N·m·s.
            impulse: Vec3,
        },
        /// Create a 3D joint (including optional breakable force/torque limits).
        CreateJoint {
            /// 3D joint descriptor.
            desc: JointDesc3d,
        },
        /// Destroy a live 3D joint.
        DestroyJoint {
            /// Target joint handle.
            joint_id: JointId,
        },
        /// Opaque host-defined deterministic command payload dispatched via custom handler.
        Custom {
            /// Application-defined command tag.
            tag: u32,
            /// Opaque deterministic byte payload.
            payload: Vec<u8>,
        },
    }

    fn write_vec3(w: &mut BinaryWriter<'_>, v: Vec3) -> Result<(), PhysicsError> {
        w.finite_f32(v.x)?;
        w.finite_f32(v.y)?;
        w.finite_f32(v.z)
    }

    fn read_vec3(r: &mut BinaryReader<'_>) -> Result<Vec3, PhysicsError> {
        Ok(Vec3::new(r.finite_f32()?, r.finite_f32()?, r.finite_f32()?))
    }

    fn write_dvec3(w: &mut BinaryWriter<'_>, v: DVec3) -> Result<(), PhysicsError> {
        w.finite_f64(v.x)?;
        w.finite_f64(v.y)?;
        w.finite_f64(v.z)
    }

    fn read_dvec3(r: &mut BinaryReader<'_>) -> Result<DVec3, PhysicsError> {
        Ok(DVec3::new(
            r.finite_f64()?,
            r.finite_f64()?,
            r.finite_f64()?,
        ))
    }

    fn write_quat(w: &mut BinaryWriter<'_>, q: Quat) -> Result<(), PhysicsError> {
        w.finite_f32(q.x)?;
        w.finite_f32(q.y)?;
        w.finite_f32(q.z)?;
        w.finite_f32(q.w)
    }

    fn read_quat(r: &mut BinaryReader<'_>) -> Result<Quat, PhysicsError> {
        Ok(Quat::from_xyzw(
            r.finite_f32()?,
            r.finite_f32()?,
            r.finite_f32()?,
            r.finite_f32()?,
        ))
    }

    fn write_tf3(w: &mut BinaryWriter<'_>, tf: Transform3) -> Result<(), PhysicsError> {
        write_vec3(w, tf.p)?;
        write_quat(w, tf.q)
    }

    fn read_tf3(r: &mut BinaryReader<'_>) -> Result<Transform3, PhysicsError> {
        Ok(Transform3 {
            p: read_vec3(r)?,
            q: read_quat(r)?,
        })
    }

    fn combine_rule_to_u8(r: CoefficientCombineRule) -> u8 {
        r as u8
    }

    fn combine_rule_from_u8(v: u8) -> Result<CoefficientCombineRule, PhysicsError> {
        match v {
            0 => Ok(CoefficientCombineRule::Average),
            1 => Ok(CoefficientCombineRule::Min),
            2 => Ok(CoefficientCombineRule::Multiply),
            3 => Ok(CoefficientCombineRule::Max),
            4 => Ok(CoefficientCombineRule::GeometricMean),
            _ => Err(PhysicsError::BinaryMalformed),
        }
    }

    fn write_body_desc_3d(w: &mut BinaryWriter<'_>, d: &BodyDesc3d) -> Result<(), PhysicsError> {
        w.u8(d.locked_axes.0)?;
        w.u32(d.extra_substeps)?;
        w.u32(d.extra_solver_iterations)?;
        w.u8(body_type_to_u8(d.body_type))?;
        write_vec3(w, d.position)?;
        write_quat(w, d.rotation)?;
        write_vec3(w, d.linear_velocity)?;
        write_vec3(w, d.angular_velocity)?;
        w.finite_f32(d.linear_damping)?;
        w.finite_f32(d.angular_damping)?;
        w.finite_f32(d.gravity_scale)?;
        write_bool(w, d.enable_sleep)?;
        write_bool(w, d.start_asleep)?;
        write_bool(w, d.fixed_rotation)?;
        write_bool(w, d.is_bullet)?;
        w.u64(d.user_data)
    }

    fn read_body_desc_3d(r: &mut BinaryReader<'_>) -> Result<BodyDesc3d, PhysicsError> {
        let mut d = BodyDesc3d::default();
        d.locked_axes = LockedAxes3d(r.u8()?);
        d.extra_substeps = r.u32()?;
        d.extra_solver_iterations = r.u32()?;
        d.body_type = body_type_from_u8(r.u8()?)?;
        d.position = read_vec3(r)?;
        d.rotation = read_quat(r)?;
        d.linear_velocity = read_vec3(r)?;
        d.angular_velocity = read_vec3(r)?;
        d.linear_damping = r.finite_f32()?;
        d.angular_damping = r.finite_f32()?;
        d.gravity_scale = r.finite_f32()?;
        d.enable_sleep = read_bool(r)?;
        d.start_asleep = read_bool(r)?;
        d.fixed_rotation = read_bool(r)?;
        d.is_bullet = read_bool(r)?;
        d.user_data = r.u64()?;
        Ok(d)
    }

    fn write_shape_3d(w: &mut BinaryWriter<'_>, s: &Shape3d) -> Result<(), PhysicsError> {
        match s {
            Shape3d::Sphere(sp) => {
                w.u8(0)?;
                write_vec3(w, sp.center)?;
                w.finite_f32(sp.radius)
            }
            Shape3d::Box(b) => {
                w.u8(1)?;
                write_vec3(w, b.half_extents)
            }
            Shape3d::Capsule(c) => {
                w.u8(2)?;
                write_vec3(w, c.a)?;
                write_vec3(w, c.b)?;
                w.finite_f32(c.radius)
            }
            Shape3d::Cylinder(c) => {
                w.u8(3)?;
                w.finite_f32(c.half_height)?;
                w.finite_f32(c.radius)
            }
            Shape3d::TaperedCapsule(c) => {
                w.u8(4)?;
                write_vec3(w, c.a)?;
                write_vec3(w, c.b)?;
                w.finite_f32(c.radius_a)?;
                w.finite_f32(c.radius_b)
            }
            Shape3d::TaperedCylinder(c) => {
                w.u8(5)?;
                w.finite_f32(c.half_height)?;
                w.finite_f32(c.top_radius)?;
                w.finite_f32(c.bottom_radius)?;
                w.finite_f32(c.convex_radius)
            }
            Shape3d::HalfSpace(h) => {
                w.u8(6)?;
                write_vec3(w, h.normal)?;
                w.finite_f32(h.offset)
            }
            Shape3d::Empty(e) => {
                w.u8(7)?;
                write_vec3(w, e.center_of_mass)
            }
            Shape3d::ConvexHull(hull) => {
                let verts = hull.vertices();
                let (face_indices, face_counts) = hull.face_loops_flat();
                if verts.len() > MAX_HULL_POINTS
                    || face_indices.len() > MAX_HULL_POINTS * 6
                    || face_counts.len() > MAX_HULL_POINTS * 6
                {
                    return Err(PhysicsError::CapacityExceeded);
                }
                w.u8(8)?;
                w.finite_f32(hull.radius())?;
                w.u16(verts.len() as u16)?;
                for &v in verts {
                    write_vec3(w, v)?;
                }
                w.u16(face_indices.len() as u16)?;
                for idx in face_indices {
                    w.u16(idx)?;
                }
                w.u16(face_counts.len() as u16)?;
                for cnt in face_counts {
                    w.u16(cnt)?;
                }
                Ok(())
            }
            Shape3d::Scaled(sc) => {
                w.u8(9)?;
                write_vec3(w, sc.scale())?;
                write_shape_3d(w, sc.shape())
            }
            Shape3d::OffsetCenterOfMass(oc) => {
                w.u8(10)?;
                write_vec3(w, oc.offset())?;
                write_shape_3d(w, oc.inner())
            }
            // Concave terrain assets (TriMesh/HeightField/Voxels) are encoded in keyframes or
            // spawned via Custom commands referencing host asset IDs.
            _ => Err(PhysicsError::InvalidParameter),
        }
    }

    fn read_shape_3d(r: &mut BinaryReader<'_>) -> Result<Shape3d, PhysicsError> {
        read_shape_3d_inner(r, true, true)
    }

    fn read_shape_3d_inner(
        r: &mut BinaryReader<'_>,
        allow_scaled: bool,
        allow_offset_com: bool,
    ) -> Result<Shape3d, PhysicsError> {
        let shape = match r.u8()? {
            0 => {
                let center = read_vec3(r)?;
                let radius = r.finite_f32()?;
                Shape3d::Sphere(Sphere3d::try_new_at(center, radius)?)
            }
            1 => Shape3d::Box(Box3d::try_new(read_vec3(r)?)?),
            2 => {
                let a = read_vec3(r)?;
                let b = read_vec3(r)?;
                let radius = r.finite_f32()?;
                Shape3d::Capsule(Capsule3d::try_from_segment(a, b, radius)?)
            }
            3 => {
                let hh = r.finite_f32()?;
                let rad = r.finite_f32()?;
                Shape3d::Cylinder(Cylinder3d::try_new(hh, rad)?)
            }
            4 => {
                let a = read_vec3(r)?;
                let b = read_vec3(r)?;
                let ra = r.finite_f32()?;
                let rb = r.finite_f32()?;
                Shape3d::TaperedCapsule(TaperedCapsule3d::try_new(a, b, ra, rb)?)
            }
            5 => {
                let hh = r.finite_f32()?;
                let top = r.finite_f32()?;
                let bot = r.finite_f32()?;
                let cr = r.finite_f32()?;
                Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(hh, top, bot, cr)?)
            }
            6 => {
                let n = read_vec3(r)?;
                let off = r.finite_f32()?;
                Shape3d::HalfSpace(HalfSpace3d::try_new(n, off)?)
            }
            7 => Shape3d::Empty(EmptyShape3d::try_new(read_vec3(r)?)?),
            8 => {
                let radius = r.finite_f32()?;
                let n = r.u16()? as usize;
                if !(4..=MAX_HULL_POINTS).contains(&n) {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if n.saturating_mul(12) > r.remaining() {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let mut pts = Vec::new();
                pts.try_reserve(n)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                for _ in 0..n {
                    pts.push(read_vec3(r)?);
                }
                let max_topology = n.saturating_mul(6);
                let ni = r.u16()? as usize;
                if ni > max_topology || ni.saturating_mul(2) > r.remaining() {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let mut indices = Vec::new();
                indices
                    .try_reserve(ni)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                for _ in 0..ni {
                    indices.push(r.u16()?);
                }
                let nc = r.u16()? as usize;
                if nc > max_topology || nc.saturating_mul(2) > r.remaining() {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let mut counts = Vec::new();
                counts
                    .try_reserve(nc)
                    .map_err(|_| PhysicsError::CapacityExceeded)?;
                for _ in 0..nc {
                    counts.push(r.u16()?);
                }
                Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_verified_topology(
                    &pts, &indices, &counts, radius,
                )?))
            }
            9 if allow_scaled => {
                let scale = read_vec3(r)?;
                let baked = read_shape_3d_inner(r, false, allow_offset_com)?;
                Shape3d::Scaled(Arc::new(ScaledShape3d::from_baked(baked, scale)?))
            }
            10 if allow_offset_com => {
                let offset = read_vec3(r)?;
                let inner = read_shape_3d_inner(r, allow_scaled, false)?;
                Shape3d::OffsetCenterOfMass(Arc::new(OffsetCenterOfMassShape3d::try_new(
                    Arc::new(inner),
                    offset,
                )?))
            }
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        shape.validate()?;
        Ok(shape)
    }

    fn write_shape_desc_3d(w: &mut BinaryWriter<'_>, d: &ShapeDesc3d) -> Result<(), PhysicsError> {
        write_shape_3d(w, &d.shape)?;
        write_tf3(w, d.local_transform)?;
        w.finite_f32(d.twist_resistance)?;
        w.finite_f32(d.density)?;
        w.finite_f32(d.friction)?;
        w.finite_f32(d.restitution)?;
        w.u8(combine_rule_to_u8(d.friction_combine_rule))?;
        w.u8(combine_rule_to_u8(d.restitution_combine_rule))?;
        w.finite_f32(d.rolling_resistance)?;
        w.finite_f32(d.tangent_speed)?;
        w.u32(d.filter.memberships)?;
        w.u32(d.filter.filters)?;
        write_bool(w, d.is_sensor)?;
        write_bool(w, d.enable_hit_events)?;
        w.u64(d.user_data)
    }

    fn read_shape_desc_3d(r: &mut BinaryReader<'_>) -> Result<ShapeDesc3d, PhysicsError> {
        let shape = read_shape_3d(r)?;
        let mut d = ShapeDesc3d::new(shape);
        d.local_transform = read_tf3(r)?;
        d.twist_resistance = r.finite_f32()?;
        d.density = r.finite_f32()?;
        d.friction = r.finite_f32()?;
        d.restitution = r.finite_f32()?;
        d.friction_combine_rule = combine_rule_from_u8(r.u8()?)?;
        d.restitution_combine_rule = combine_rule_from_u8(r.u8()?)?;
        d.rolling_resistance = r.finite_f32()?;
        d.tangent_speed = r.finite_f32()?;
        d.filter = CollisionFilter {
            memberships: r.u32()?,
            filters: r.u32()?,
        };
        d.is_sensor = read_bool(r)?;
        d.enable_hit_events = read_bool(r)?;
        d.user_data = r.u64()?;
        Ok(d)
    }

    fn write_opt_pair(
        w: &mut BinaryWriter<'_>,
        pair: Option<(f32, f32)>,
    ) -> Result<(), PhysicsError> {
        match pair {
            None => w.u8(0),
            Some((a, b)) => {
                w.u8(1)?;
                w.finite_f32(a)?;
                w.finite_f32(b)
            }
        }
    }

    fn read_opt_pair(r: &mut BinaryReader<'_>) -> Result<Option<(f32, f32)>, PhysicsError> {
        match r.u8()? {
            0 => Ok(None),
            1 => Ok(Some((r.finite_f32()?, r.finite_f32()?))),
            _ => Err(PhysicsError::BinaryMalformed),
        }
    }

    fn write_opt_drive(
        w: &mut BinaryWriter<'_>,
        drive: Option<JointDrive3d>,
    ) -> Result<(), PhysicsError> {
        match drive {
            None => w.u8(0),
            Some(d) => {
                w.u8(1)?;
                w.finite_f32(d.speed)?;
                w.finite_f32(d.max_effort)
            }
        }
    }

    fn read_opt_drive(r: &mut BinaryReader<'_>) -> Result<Option<JointDrive3d>, PhysicsError> {
        match r.u8()? {
            0 => Ok(None),
            1 => Ok(Some(JointDrive3d {
                speed: r.finite_f32()?,
                max_effort: r.finite_f32()?,
            })),
            _ => Err(PhysicsError::BinaryMalformed),
        }
    }

    fn write_spring(w: &mut BinaryWriter<'_>, s: AngularMotorSpring3d) -> Result<(), PhysicsError> {
        w.finite_f32(s.frequency)?;
        w.finite_f32(s.damping_ratio)?;
        w.finite_f32(s.max_torque)
    }

    fn read_spring(r: &mut BinaryReader<'_>) -> Result<AngularMotorSpring3d, PhysicsError> {
        Ok(AngularMotorSpring3d {
            frequency: r.finite_f32()?,
            damping_ratio: r.finite_f32()?,
            max_torque: r.finite_f32()?,
        })
    }

    fn write_joint_desc_3d(w: &mut BinaryWriter<'_>, d: &JointDesc3d) -> Result<(), PhysicsError> {
        write_body_id(w, d.body_a)?;
        write_body_id(w, d.body_b)?;
        write_vec3(w, d.frame.local_anchor_a)?;
        write_vec3(w, d.frame.local_anchor_b)?;
        write_quat(w, d.frame.local_rot_a)?;
        write_quat(w, d.frame.local_rot_b)?;
        match d.kind {
            JointKind3d::Spherical => w.u8(0)?,
            JointKind3d::Distance(lo, hi) => {
                w.u8(1)?;
                w.finite_f32(lo)?;
                w.finite_f32(hi)?;
            }
            JointKind3d::Revolute(lim, drv) => {
                w.u8(2)?;
                write_opt_pair(w, lim)?;
                write_opt_drive(w, drv)?;
            }
            JointKind3d::Prismatic(lim, drv) => {
                w.u8(3)?;
                write_opt_pair(w, lim)?;
                write_opt_drive(w, drv)?;
            }
            JointKind3d::Fixed => w.u8(4)?,
            JointKind3d::Motor(lv, av, mf, mt) => {
                w.u8(5)?;
                write_vec3(w, lv)?;
                write_vec3(w, av)?;
                w.finite_f32(mf)?;
                w.finite_f32(mt)?;
            }
            JointKind3d::Generic6Dof(axes) => {
                w.u8(6)?;
                for ax in axes {
                    match ax {
                        JointAxis3d::Free => w.u8(0)?,
                        JointAxis3d::Locked => w.u8(1)?,
                        JointAxis3d::Limited(lo, hi) => {
                            w.u8(2)?;
                            w.finite_f32(lo)?;
                            w.finite_f32(hi)?;
                        }
                        JointAxis3d::Motorized(drv) => {
                            w.u8(3)?;
                            w.finite_f32(drv.speed)?;
                            w.finite_f32(drv.max_effort)?;
                        }
                    }
                }
            }
            JointKind3d::Gear(g) => {
                w.u8(7)?;
                write_vec3(w, g.axis_a)?;
                write_vec3(w, g.axis_b)?;
                w.finite_f32(g.ratio)?;
            }
            JointKind3d::RackAndPinion(rp) => {
                w.u8(8)?;
                write_vec3(w, rp.slide_axis_a)?;
                write_vec3(w, rp.hinge_axis_b)?;
                w.finite_f32(rp.pitch_radius)?;
            }
            JointKind3d::Pulley(p) => {
                w.u8(9)?;
                write_dvec3(w, p.ground_anchor_a)?;
                write_dvec3(w, p.ground_anchor_b)?;
                w.finite_f32(p.ratio)?;
                w.finite_f32(p.max_length)?;
                write_bool(w, p.allow_slack)?;
            }
            JointKind3d::SwingTwist(st) => {
                w.u8(10)?;
                w.finite_f32(st.normal_half_cone_angle)?;
                w.finite_f32(st.plane_half_cone_angle)?;
                w.finite_f32(st.twist_min)?;
                w.finite_f32(st.twist_max)?;
                match st.motor {
                    None => w.u8(0)?,
                    Some(m) => {
                        w.u8(1)?;
                        write_quat(w, m.target_orientation)?;
                        write_vec3(w, m.target_angular_velocity)?;
                        write_spring(w, m.swing)?;
                        write_spring(w, m.twist)?;
                    }
                }
            }
            JointKind3d::Path(pc) => {
                w.u8(11)?;
                w.u32(pc.path_id.index)?;
                w.u32(pc.path_id.generation)?;
                w.u8(pc.rotation_mode as u8)?;
                write_opt_pair(w, pc.limits)?;
                match pc.motor {
                    None => w.u8(0)?,
                    Some(PathMotor3d::Velocity {
                        target_speed,
                        max_force,
                    }) => {
                        w.u8(1)?;
                        w.finite_f32(target_speed)?;
                        w.finite_f32(max_force)?;
                    }
                    Some(PathMotor3d::Position {
                        target_fraction,
                        frequency,
                        damping_ratio,
                        max_force,
                    }) => {
                        w.u8(2)?;
                        w.finite_f32(target_fraction)?;
                        w.finite_f32(frequency)?;
                        w.finite_f32(damping_ratio)?;
                        w.finite_f32(max_force)?;
                    }
                }
                w.finite_f32(pc.max_friction_force)?;
            }
        }
        write_bool(w, d.collide_connected)?;
        write_opt_f32(w, d.break_force)?;
        write_opt_f32(w, d.break_torque)?;
        w.finite_f32(d.hertz)?;
        w.finite_f32(d.zeta)?;
        w.u32(d.extra_substeps)?;
        w.u32(d.extra_solver_iterations)?;
        w.u64(d.user_data)
    }

    fn read_joint_desc_3d(r: &mut BinaryReader<'_>) -> Result<JointDesc3d, PhysicsError> {
        let body_a = read_body_id(r)?;
        let body_b = read_body_id(r)?;
        let frame = JointFrame3d {
            local_anchor_a: read_vec3(r)?,
            local_anchor_b: read_vec3(r)?,
            local_rot_a: read_quat(r)?,
            local_rot_b: read_quat(r)?,
        };
        let kind = match r.u8()? {
            0 => JointKind3d::Spherical,
            1 => JointKind3d::Distance(r.finite_f32()?, r.finite_f32()?),
            2 => JointKind3d::Revolute(read_opt_pair(r)?, read_opt_drive(r)?),
            3 => JointKind3d::Prismatic(read_opt_pair(r)?, read_opt_drive(r)?),
            4 => JointKind3d::Fixed,
            5 => JointKind3d::Motor(
                read_vec3(r)?,
                read_vec3(r)?,
                r.finite_f32()?,
                r.finite_f32()?,
            ),
            6 => {
                let mut axes = [JointAxis3d::Free; 6];
                for ax in &mut axes {
                    *ax = match r.u8()? {
                        0 => JointAxis3d::Free,
                        1 => JointAxis3d::Locked,
                        2 => JointAxis3d::Limited(r.finite_f32()?, r.finite_f32()?),
                        3 => JointAxis3d::Motorized(JointDrive3d {
                            speed: r.finite_f32()?,
                            max_effort: r.finite_f32()?,
                        }),
                        _ => return Err(PhysicsError::BinaryMalformed),
                    };
                }
                JointKind3d::Generic6Dof(axes)
            }
            7 => JointKind3d::Gear(GearJoint3d {
                axis_a: read_vec3(r)?,
                axis_b: read_vec3(r)?,
                ratio: r.finite_f32()?,
            }),
            8 => JointKind3d::RackAndPinion(RackAndPinionJoint3d {
                slide_axis_a: read_vec3(r)?,
                hinge_axis_b: read_vec3(r)?,
                pitch_radius: r.finite_f32()?,
            }),
            9 => JointKind3d::Pulley(PulleyJoint3d {
                ground_anchor_a: read_dvec3(r)?,
                ground_anchor_b: read_dvec3(r)?,
                ratio: r.finite_f32()?,
                max_length: r.finite_f32()?,
                allow_slack: read_bool(r)?,
            }),
            10 => {
                let normal_half_cone_angle = r.finite_f32()?;
                let plane_half_cone_angle = r.finite_f32()?;
                let twist_min = r.finite_f32()?;
                let twist_max = r.finite_f32()?;
                let motor = match r.u8()? {
                    0 => None,
                    1 => Some(AngularMotor3d {
                        target_orientation: read_quat(r)?,
                        target_angular_velocity: read_vec3(r)?,
                        swing: read_spring(r)?,
                        twist: read_spring(r)?,
                    }),
                    _ => return Err(PhysicsError::BinaryMalformed),
                };
                JointKind3d::SwingTwist(SwingTwistJoint3d {
                    normal_half_cone_angle,
                    plane_half_cone_angle,
                    twist_min,
                    twist_max,
                    motor,
                })
            }
            11 => {
                let path_id = PathId::from_raw(r.u32()?, r.u32()?);
                let rotation_mode =
                    PathRotationMode3d::from_u8(r.u8()?).ok_or(PhysicsError::BinaryMalformed)?;
                let limits = read_opt_pair(r)?;
                let motor = match r.u8()? {
                    0 => None,
                    1 => Some(PathMotor3d::Velocity {
                        target_speed: r.finite_f32()?,
                        max_force: r.finite_f32()?,
                    }),
                    2 => Some(PathMotor3d::Position {
                        target_fraction: r.finite_f32()?,
                        frequency: r.finite_f32()?,
                        damping_ratio: r.finite_f32()?,
                        max_force: r.finite_f32()?,
                    }),
                    _ => return Err(PhysicsError::BinaryMalformed),
                };
                let max_friction_force = r.finite_f32()?;
                JointKind3d::Path(PathConstraint3d {
                    path_id,
                    rotation_mode,
                    limits,
                    motor,
                    max_friction_force,
                })
            }
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        let collide_connected = read_bool(r)?;
        let break_force = read_opt_f32(r)?;
        let break_torque = read_opt_f32(r)?;
        let hertz = r.finite_f32()?;
        let zeta = r.finite_f32()?;
        let extra_substeps = r.u32()?;
        let extra_solver_iterations = r.u32()?;
        let user_data = r.u64()?;
        let mut d = JointDesc3d::new(body_a, body_b, frame, kind);
        d.collide_connected = collide_connected;
        d.break_force = break_force;
        d.break_torque = break_torque;
        d.hertz = hertz;
        d.zeta = zeta;
        d.extra_substeps = extra_substeps;
        d.extra_solver_iterations = extra_solver_iterations;
        d.user_data = user_data;
        Ok(d)
    }

    /// Encodes a slice of 3D replay commands into a canonical binary payload.
    pub fn encode_commands_3d(
        commands: &[RecordedCommand3d],
        out: &mut Vec<u8>,
    ) -> Result<(), PhysicsError> {
        if commands.len() > MAX_COMMANDS_PER_FRAME {
            return Err(PhysicsError::CapacityExceeded);
        }
        let mut buf = Vec::new();
        {
            let mut w = BinaryWriter::new(&mut buf);
            w.bytes(CMD3D_MAGIC)?;
            w.u8(CMD3D_VERSION)?;
            w.u32(commands.len() as u32)?;
            for cmd in commands {
                match cmd {
                    RecordedCommand3d::CreateBody { desc, shapes } => {
                        if shapes.len() > MAX_SHAPES_PER_CREATE {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        w.u8(0)?;
                        write_body_desc_3d(&mut w, desc)?;
                        w.u16(shapes.len() as u16)?;
                        for s in shapes {
                            write_shape_desc_3d(&mut w, s)?;
                        }
                    }
                    RecordedCommand3d::AttachShape { body_id, shape } => {
                        w.u8(1)?;
                        write_body_id(&mut w, *body_id)?;
                        write_shape_desc_3d(&mut w, shape)?;
                    }
                    RecordedCommand3d::DestroyBody { body_id } => {
                        w.u8(2)?;
                        write_body_id(&mut w, *body_id)?;
                    }
                    RecordedCommand3d::SetTransform {
                        body_id,
                        position,
                        rotation,
                    } => {
                        w.u8(3)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *position)?;
                        write_quat(&mut w, *rotation)?;
                    }
                    RecordedCommand3d::SetKinematicTarget {
                        body_id,
                        position,
                        rotation,
                    } => {
                        w.u8(4)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *position)?;
                        write_quat(&mut w, *rotation)?;
                    }
                    RecordedCommand3d::SetVelocity {
                        body_id,
                        linear,
                        angular,
                    } => {
                        w.u8(5)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *linear)?;
                        write_vec3(&mut w, *angular)?;
                    }
                    RecordedCommand3d::SetSleeping { body_id, sleeping } => {
                        w.u8(6)?;
                        write_body_id(&mut w, *body_id)?;
                        write_bool(&mut w, *sleeping)?;
                    }
                    RecordedCommand3d::WakeBody { body_id } => {
                        w.u8(7)?;
                        write_body_id(&mut w, *body_id)?;
                    }
                    RecordedCommand3d::ApplyForce { body_id, force } => {
                        w.u8(8)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *force)?;
                    }
                    RecordedCommand3d::ApplyForceAtPoint {
                        body_id,
                        force,
                        point,
                    } => {
                        w.u8(9)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *force)?;
                        write_vec3(&mut w, *point)?;
                    }
                    RecordedCommand3d::ApplyImpulse { body_id, impulse } => {
                        w.u8(10)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *impulse)?;
                    }
                    RecordedCommand3d::ApplyImpulseAtPoint {
                        body_id,
                        impulse,
                        point,
                    } => {
                        w.u8(11)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *impulse)?;
                        write_vec3(&mut w, *point)?;
                    }
                    RecordedCommand3d::ApplyTorque { body_id, torque } => {
                        w.u8(12)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *torque)?;
                    }
                    RecordedCommand3d::ApplyAngularImpulse { body_id, impulse } => {
                        w.u8(13)?;
                        write_body_id(&mut w, *body_id)?;
                        write_vec3(&mut w, *impulse)?;
                    }
                    RecordedCommand3d::CreateJoint { desc } => {
                        w.u8(14)?;
                        write_joint_desc_3d(&mut w, desc)?;
                    }
                    RecordedCommand3d::DestroyJoint { joint_id } => {
                        w.u8(15)?;
                        write_joint_id(&mut w, *joint_id)?;
                    }
                    RecordedCommand3d::Custom { tag, payload } => {
                        if payload.len() > MAX_CUSTOM_COMMAND_BYTES {
                            return Err(PhysicsError::CapacityExceeded);
                        }
                        w.u8(16)?;
                        w.u32(*tag)?;
                        w.u32(payload.len() as u32)?;
                        w.bytes(payload)?;
                    }
                }
            }
        }
        *out = buf;
        Ok(())
    }

    /// Validates and decodes a canonical binary 3D command payload.
    pub fn decode_commands_3d(bytes: &[u8]) -> Result<Vec<RecordedCommand3d>, PhysicsError> {
        let mut r = BinaryReader::new(bytes);
        if r.bytes(4)? != CMD3D_MAGIC {
            return Err(PhysicsError::BinaryMalformed);
        }
        if r.u8()? != CMD3D_VERSION {
            return Err(PhysicsError::BinarySchema);
        }
        let count = r.u32()? as usize;
        if count > MAX_COMMANDS_PER_FRAME {
            return Err(PhysicsError::CapacityExceeded);
        }
        if count > r.remaining() {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut cmds = Vec::new();
        cmds.try_reserve(count)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..count {
            let cmd = match r.u8()? {
                0 => {
                    let desc = read_body_desc_3d(&mut r)?;
                    let sc = r.u16()? as usize;
                    if sc > MAX_SHAPES_PER_CREATE {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    let mut shapes = Vec::new();
                    shapes
                        .try_reserve(sc)
                        .map_err(|_| PhysicsError::CapacityExceeded)?;
                    for _ in 0..sc {
                        shapes.push(read_shape_desc_3d(&mut r)?);
                    }
                    RecordedCommand3d::CreateBody { desc, shapes }
                }
                1 => RecordedCommand3d::AttachShape {
                    body_id: read_body_id(&mut r)?,
                    shape: read_shape_desc_3d(&mut r)?,
                },
                2 => RecordedCommand3d::DestroyBody {
                    body_id: read_body_id(&mut r)?,
                },
                3 => RecordedCommand3d::SetTransform {
                    body_id: read_body_id(&mut r)?,
                    position: read_vec3(&mut r)?,
                    rotation: read_quat(&mut r)?,
                },
                4 => RecordedCommand3d::SetKinematicTarget {
                    body_id: read_body_id(&mut r)?,
                    position: read_vec3(&mut r)?,
                    rotation: read_quat(&mut r)?,
                },
                5 => RecordedCommand3d::SetVelocity {
                    body_id: read_body_id(&mut r)?,
                    linear: read_vec3(&mut r)?,
                    angular: read_vec3(&mut r)?,
                },
                6 => RecordedCommand3d::SetSleeping {
                    body_id: read_body_id(&mut r)?,
                    sleeping: read_bool(&mut r)?,
                },
                7 => RecordedCommand3d::WakeBody {
                    body_id: read_body_id(&mut r)?,
                },
                8 => RecordedCommand3d::ApplyForce {
                    body_id: read_body_id(&mut r)?,
                    force: read_vec3(&mut r)?,
                },
                9 => RecordedCommand3d::ApplyForceAtPoint {
                    body_id: read_body_id(&mut r)?,
                    force: read_vec3(&mut r)?,
                    point: read_vec3(&mut r)?,
                },
                10 => RecordedCommand3d::ApplyImpulse {
                    body_id: read_body_id(&mut r)?,
                    impulse: read_vec3(&mut r)?,
                },
                11 => RecordedCommand3d::ApplyImpulseAtPoint {
                    body_id: read_body_id(&mut r)?,
                    impulse: read_vec3(&mut r)?,
                    point: read_vec3(&mut r)?,
                },
                12 => RecordedCommand3d::ApplyTorque {
                    body_id: read_body_id(&mut r)?,
                    torque: read_vec3(&mut r)?,
                },
                13 => RecordedCommand3d::ApplyAngularImpulse {
                    body_id: read_body_id(&mut r)?,
                    impulse: read_vec3(&mut r)?,
                },
                14 => RecordedCommand3d::CreateJoint {
                    desc: read_joint_desc_3d(&mut r)?,
                },
                15 => RecordedCommand3d::DestroyJoint {
                    joint_id: read_joint_id(&mut r)?,
                },
                16 => {
                    let tag = r.u32()?;
                    let len = r.u32()? as usize;
                    if len > MAX_CUSTOM_COMMAND_BYTES {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                    let payload = r.bytes(len)?.to_vec();
                    RecordedCommand3d::Custom { tag, payload }
                }
                _ => return Err(PhysicsError::BinaryMalformed),
            };
            cmds.push(cmd);
        }
        if r.remaining() != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        Ok(cmds)
    }

    /// Deterministically applies a slice of [`RecordedCommand3d`] to `world`.
    pub fn apply_commands_3d(
        world: &mut World3d,
        commands: &[RecordedCommand3d],
    ) -> Result<(), PhysicsError> {
        apply_commands_3d_with_custom(world, commands, |_, _, _| Ok(()))
    }

    /// Deterministically applies [`RecordedCommand3d`] to `world`, forwarding
    /// [`RecordedCommand3d::Custom`] payloads to `custom_handler`.
    ///
    /// Atomic: if any command or shape attachment fails, `world` is rolled back bit-for-bit
    /// to its snapshot prior to the batch.
    pub fn apply_commands_3d_with_custom<F>(
        world: &mut World3d,
        commands: &[RecordedCommand3d],
        mut custom_handler: F,
    ) -> Result<(), PhysicsError>
    where
        F: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
    {
        if commands.is_empty() {
            return Ok(());
        }
        let mut backup = World3dSnapshot::default();
        world.capture_snapshot(&mut backup);
        let outcome = (|| -> Result<(), PhysicsError> {
            for cmd in commands {
                match cmd {
                    RecordedCommand3d::CreateBody { desc, shapes } => {
                        let id = world.create_body(*desc)?;
                        for shape in shapes {
                            world.attach_shape(id, shape.clone())?;
                        }
                    }
                    RecordedCommand3d::AttachShape { body_id, shape } => {
                        world.attach_shape(*body_id, shape.clone())?;
                    }
                    RecordedCommand3d::DestroyBody { body_id } => {
                        world.destroy_body(*body_id)?;
                    }
                    RecordedCommand3d::SetTransform {
                        body_id,
                        position,
                        rotation,
                    } => {
                        world.set_body_transform(*body_id, *position, *rotation)?;
                    }
                    RecordedCommand3d::SetKinematicTarget {
                        body_id,
                        position,
                        rotation,
                    } => {
                        world.set_kinematic_target(*body_id, *position, *rotation)?;
                    }
                    RecordedCommand3d::SetVelocity {
                        body_id,
                        linear,
                        angular,
                    } => {
                        world.set_body_velocity(*body_id, *linear, *angular)?;
                    }
                    RecordedCommand3d::SetSleeping { body_id, sleeping } => {
                        world.set_body_sleeping(*body_id, *sleeping)?;
                    }
                    RecordedCommand3d::WakeBody { body_id } => {
                        world.wake_body(*body_id)?;
                    }
                    RecordedCommand3d::ApplyForce { body_id, force } => {
                        world.apply_force(*body_id, *force)?;
                    }
                    RecordedCommand3d::ApplyForceAtPoint {
                        body_id,
                        force,
                        point,
                    } => {
                        world.apply_force_at_point(*body_id, *force, *point)?;
                    }
                    RecordedCommand3d::ApplyImpulse { body_id, impulse } => {
                        world.apply_impulse(*body_id, *impulse)?;
                    }
                    RecordedCommand3d::ApplyImpulseAtPoint {
                        body_id,
                        impulse,
                        point,
                    } => {
                        world.apply_impulse_at_point(*body_id, *impulse, *point)?;
                    }
                    RecordedCommand3d::ApplyTorque { body_id, torque } => {
                        world.apply_torque(*body_id, *torque)?;
                    }
                    RecordedCommand3d::ApplyAngularImpulse { body_id, impulse } => {
                        world.apply_angular_impulse(*body_id, *impulse)?;
                    }
                    RecordedCommand3d::CreateJoint { desc } => {
                        let _ = world.create_joint(*desc)?;
                    }
                    RecordedCommand3d::DestroyJoint { joint_id } => {
                        world.destroy_joint(*joint_id)?;
                    }
                    RecordedCommand3d::Custom { tag, payload } => {
                        custom_handler(world, *tag, payload)?;
                    }
                }
            }
            Ok(())
        })();
        if outcome.is_err() {
            let _ = world.restore_snapshot(&backup);
        }
        outcome
    }

    /// Captures a [`RecordingStepProfile`] from `world.step_profile()`, `world.stats()`, and
    /// active/sleeping contact manifolds.
    pub fn capture_step_profile_3d(world: &World3d) -> RecordingStepProfile {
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
            extension_count: 0,
            max_penetration_m,
            max_contact_impulse: max_impulse,
        }
    }

    /// Records `World3d` ticks into a BLAKE3-authenticated `BARYXREC` v1 stream.
    #[derive(Clone, Debug)]
    pub struct WorldRecorder3d {
        archive: RecordingArchive,
        keyframe_interval: u64,
        capture_profiles: bool,
        compress: bool,
    }

    impl WorldRecorder3d {
        /// Creates a new 3D recorder with keyframe capture enabled on every recorded frame.
        pub fn try_new(fixed_dt: f32, label: &str) -> Result<Self, PhysicsError> {
            validate_recorder_params(fixed_dt, label)?;
            Ok(Self {
                archive: RecordingArchive {
                    world_kind: WorldKind::World3d,
                    fixed_dt,
                    label: label.to_string(),
                    frames: Vec::new(),
                },
                keyframe_interval: 1,
                capture_profiles: false,
                compress: false,
            })
        }

        /// Sets how often embedded `BARYXWLD` keyframes are written (`1` = every recorded frame).
        pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
            self.keyframe_interval = interval.max(1);
            self
        }

        /// Enables automatic per-frame [`RecordingStepProfile`] capture.
        pub fn with_profile_capture(mut self, enabled: bool) -> Self {
            self.capture_profiles = enabled;
            self
        }

        /// Enables deterministic `BXLZ` compression when encoding.
        pub fn with_compression(mut self, enabled: bool) -> Self {
            self.compress = enabled;
            self
        }

        /// Appends the current `World3d` tick, embedding a `BARYXWLD` keyframe per the configured
        /// interval.
        pub fn record_frame(
            &mut self,
            world: &World3d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            self.record_frame_with_registry(world, &CustomConstraintRegistry3d::new(), note)
        }

        /// Appends the current `World3d` tick together with deterministic pre-step commands.
        pub fn record_frame_with_commands(
            &mut self,
            world: &World3d,
            commands: &[RecordedCommand3d],
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            let embed_keyframe = self.archive.frames.is_empty()
                || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
            let encoded_cmds = if commands.is_empty() {
                None
            } else {
                let mut buf = Vec::new();
                encode_commands_3d(commands, &mut buf)?;
                Some(buf)
            };
            self.record_inner(
                world,
                &CustomConstraintRegistry3d::new(),
                encoded_cmds,
                note,
                embed_keyframe,
            )
        }

        /// Applies `commands`, advances `world` by `fixed_dt`, and records the resulting frame
        /// together with the commands and optional step profile.
        pub fn step_and_record(
            &mut self,
            world: &mut World3d,
            commands: &[RecordedCommand3d],
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            self.step_and_record_with_custom(world, commands, note, |_, _, _| Ok(()))
        }

        /// Like [`Self::step_and_record`], forwarding [`RecordedCommand3d::Custom`] commands to
        /// `custom_handler`.
        ///
        /// Atomic: pre-validates `note`, command encoding, and tick monotonicity before mutating
        /// `world`, and rolls `world` back to its prior snapshot if any apply, step, or record
        /// operation fails.
        pub fn step_and_record_with_custom<F>(
            &mut self,
            world: &mut World3d,
            commands: &[RecordedCommand3d],
            note: Option<&str>,
            custom_handler: F,
        ) -> Result<(), PhysicsError>
        where
            F: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
        {
            let note_owned = validate_note(note)?;
            let encoded_cmds = if commands.is_empty() {
                None
            } else {
                let mut buf = Vec::new();
                encode_commands_3d(commands, &mut buf)?;
                Some(buf)
            };
            let expected_tick = world
                .step_index()
                .checked_add(1)
                .ok_or(PhysicsError::CapacityExceeded)?;
            if self
                .archive
                .frames
                .last()
                .is_some_and(|prev| expected_tick <= prev.tick)
            {
                return Err(PhysicsError::InvalidParameter);
            }

            let mut backup = World3dSnapshot::default();
            world.capture_snapshot(&mut backup);
            let outcome = (|| -> Result<(), PhysicsError> {
                apply_commands_3d_with_custom(world, commands, custom_handler)?;
                world.step_with_scheduler(self.archive.fixed_dt, &InlineScheduler)?;
                let embed_keyframe = self.archive.frames.is_empty()
                    || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
                self.record_inner_prevalidated(
                    world,
                    &CustomConstraintRegistry3d::new(),
                    encoded_cmds,
                    note_owned,
                    embed_keyframe,
                )
            })();
            if outcome.is_err() {
                let _ = world.restore_snapshot(&backup);
            }
            outcome
        }

        /// Appends the current `World3d` tick using an explicit custom-constraint registry.
        pub fn record_frame_with_registry(
            &mut self,
            world: &World3d,
            registry: &CustomConstraintRegistry3d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            let embed_keyframe = self.archive.frames.is_empty()
                || (self.archive.frames.len() as u64).is_multiple_of(self.keyframe_interval);
            self.record_inner(world, registry, None, note, embed_keyframe)
        }

        /// Appends the current `World3d` tick and unconditionally embeds a `BARYXWLD` keyframe.
        pub fn record_keyframe(
            &mut self,
            world: &World3d,
            note: Option<&str>,
        ) -> Result<(), PhysicsError> {
            self.record_inner(world, &CustomConstraintRegistry3d::new(), None, note, true)
        }

        fn record_inner(
            &mut self,
            world: &World3d,
            registry: &CustomConstraintRegistry3d,
            commands: Option<Vec<u8>>,
            note: Option<&str>,
            embed_keyframe: bool,
        ) -> Result<(), PhysicsError> {
            let note = validate_note(note)?;
            self.record_inner_prevalidated(world, registry, commands, note, embed_keyframe)
        }

        fn record_inner_prevalidated(
            &mut self,
            world: &World3d,
            registry: &CustomConstraintRegistry3d,
            commands: Option<Vec<u8>>,
            note: Option<String>,
            embed_keyframe: bool,
        ) -> Result<(), PhysicsError> {
            let tick = world.step_index();
            if self
                .archive
                .frames
                .last()
                .is_some_and(|prev| tick <= prev.tick)
            {
                return Err(PhysicsError::InvalidParameter);
            }
            let digest = world.state_digest(DigestMode::ExactInternal)?;
            let world_state = if embed_keyframe {
                let mut bytes = Vec::new();
                world.encode_binary_state_with_registry(&mut bytes, registry)?;
                Some(bytes)
            } else {
                None
            };
            let profile = self
                .capture_profiles
                .then(|| capture_step_profile_3d(world));
            self.archive.frames.push(RecordingFrame {
                tick,
                digest,
                world_state,
                note,
                commands,
                profile,
            });
            Ok(())
        }

        /// Encodes the accumulated recording into `out` atomically.
        pub fn encode(&self, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
            encode_recording_with_options(
                &self.archive,
                RecordingEncodeOptions {
                    compress: self.compress,
                },
                out,
            )
        }

        /// Encodes the accumulated recording with explicit options into `out` atomically.
        pub fn encode_with_options(
            &self,
            options: RecordingEncodeOptions,
            out: &mut Vec<u8>,
        ) -> Result<(), PhysicsError> {
            encode_recording_with_options(&self.archive, options, out)
        }

        /// Encodes the accumulated recording into a newly allocated byte vector.
        pub fn to_bytes(&self) -> Result<Vec<u8>, PhysicsError> {
            let mut out = Vec::new();
            self.encode(&mut out)?;
            Ok(out)
        }

        /// Encodes the accumulated recording into a `BARYXSTR` v1 streaming chunked byte vector.
        pub fn to_chunked_bytes(&self, config: StreamChunkConfig) -> Result<Vec<u8>, PhysicsError> {
            let mut w = ChunkedRecordingWriter::try_new(
                self.archive.world_kind,
                self.archive.fixed_dt,
                &self.archive.label,
                config,
            )?;
            for f in &self.archive.frames {
                w.push_frame(f.clone())?;
            }
            w.finish()
        }

        /// Read-only access to the underlying recording archive.
        pub fn archive(&self) -> &RecordingArchive {
            &self.archive
        }

        /// Number of frames recorded so far.
        pub fn frame_count(&self) -> usize {
            self.archive.frames.len()
        }

        /// Clears recorded frames while preserving the header configuration.
        pub fn clear(&mut self) {
            self.archive.frames.clear();
        }
    }

    /// Bounded-RAM `std::io::Write` streaming 3D recorder emitting `BARYXSTR` v1 chunks.
    #[cfg(feature = "std")]
    pub struct StreamingWorldRecorder3d<W: std::io::Write> {
        writer: StreamingRecordingWriter<W>,
        fixed_dt: f32,
        keyframe_interval: u64,
        capture_profiles: bool,
        frames_written: u64,
        last_tick: Option<u64>,
    }

    #[cfg(feature = "std")]
    impl<W: std::io::Write> StreamingWorldRecorder3d<W> {
        /// Opens a streaming 3D recorder writing authenticated `BARYXSTR` v1 chunks to `writer`.
        pub fn try_new(
            writer: W,
            fixed_dt: f32,
            label: &str,
            config: StreamChunkConfig,
        ) -> Result<Self, StreamingRecordingError> {
            let writer = StreamingRecordingWriter::try_new(
                writer,
                WorldKind::World3d,
                fixed_dt,
                label,
                config,
            )?;
            Ok(Self {
                writer,
                fixed_dt,
                keyframe_interval: 1,
                capture_profiles: false,
                frames_written: 0,
                last_tick: None,
            })
        }

        /// Configures sparse keyframe cadence (`1` = every frame).
        pub fn with_keyframe_interval(mut self, interval: u64) -> Self {
            self.keyframe_interval = interval.max(1);
            self
        }

        /// Enables automatic per-frame [`RecordingStepProfile`] capture.
        pub fn with_profile_capture(mut self, enabled: bool) -> Self {
            self.capture_profiles = enabled;
            self
        }

        /// Records the current `World3d` state and optional pre-step commands into the stream.
        pub fn record_frame(
            &mut self,
            world: &World3d,
            commands: &[RecordedCommand3d],
            note: Option<&str>,
        ) -> Result<(), StreamingRecordingError> {
            let note = validate_note(note)?;
            let encoded_cmds = if commands.is_empty() {
                None
            } else {
                let mut buf = Vec::new();
                encode_commands_3d(commands, &mut buf)?;
                Some(buf)
            };
            self.record_frame_prevalidated(world, encoded_cmds, note)
        }

        fn record_frame_prevalidated(
            &mut self,
            world: &World3d,
            encoded_cmds: Option<Vec<u8>>,
            note: Option<String>,
        ) -> Result<(), StreamingRecordingError> {
            let tick = world.step_index();
            if self.last_tick.is_some_and(|prev| tick <= prev) {
                return Err(PhysicsError::InvalidParameter.into());
            }
            let embed_kf = self.frames_written == 0
                || self.frames_written.is_multiple_of(self.keyframe_interval);
            let digest = world.state_digest(DigestMode::ExactInternal)?;
            let world_state = if embed_kf {
                let mut bytes = Vec::new();
                world.encode_binary_state(&mut bytes)?;
                Some(bytes)
            } else {
                None
            };
            let profile = self
                .capture_profiles
                .then(|| capture_step_profile_3d(world));
            self.writer.write_frame(RecordingFrame {
                tick,
                digest,
                world_state,
                note,
                commands: encoded_cmds,
                profile,
            })?;
            self.frames_written += 1;
            self.last_tick = Some(tick);
            Ok(())
        }

        /// Applies `commands`, steps `world` by `fixed_dt`, and streams the resulting frame.
        ///
        /// Atomic with respect to `world`: pre-validates `note`, command encoding, and tick
        /// monotonicity before mutating `world`, and restores `world` from a snapshot if any
        /// apply, step, or stream write error occurs.
        pub fn step_and_record(
            &mut self,
            world: &mut World3d,
            commands: &[RecordedCommand3d],
            note: Option<&str>,
        ) -> Result<(), StreamingRecordingError> {
            let note_owned = validate_note(note)?;
            let encoded_cmds = if commands.is_empty() {
                None
            } else {
                let mut buf = Vec::new();
                encode_commands_3d(commands, &mut buf)?;
                Some(buf)
            };
            let expected_tick = world
                .step_index()
                .checked_add(1)
                .ok_or(PhysicsError::CapacityExceeded)?;
            if self.last_tick.is_some_and(|prev| expected_tick <= prev) {
                return Err(PhysicsError::InvalidParameter.into());
            }

            let mut backup = World3dSnapshot::default();
            world.capture_snapshot(&mut backup);
            let outcome = (|| -> Result<(), StreamingRecordingError> {
                apply_commands_3d(world, commands)?;
                world.step_with_scheduler(self.fixed_dt, &InlineScheduler)?;
                self.record_frame_prevalidated(world, encoded_cmds, note_owned)
            })();
            if outcome.is_err() {
                let _ = world.restore_snapshot(&backup);
            }
            outcome
        }

        /// Finishes the stream, writes the authenticated EOS footer, and returns the writer.
        pub fn finish(self) -> Result<W, StreamingRecordingError> {
            self.writer.finish()
        }
    }

    /// `BARYXREC` v1 (including compressed) and `BARYXSTR` v1 replayer for `World3d` streams.
    #[derive(Clone, Debug)]
    pub struct WorldReplayer3d<'a> {
        storage: ReplayerStorage<'a>,
        limits: RecordingLimits,
    }

    impl<'a> WorldReplayer3d<'a> {
        /// Validates and opens a 3D recording (`BARYXREC` v1 or `BARYXSTR` v1) under default limits.
        pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
            Self::from_bytes_with_limits(bytes, RecordingLimits::default())
        }

        /// Opens a trusted recording without resource ceilings. Wire validation still applies.
        pub fn from_bytes_unchecked(bytes: &'a [u8]) -> Result<Self, PhysicsError> {
            Self::from_bytes_with_limits(bytes, RecordingLimits::unbounded())
        }

        /// Validates and opens a 3D recording under explicit defensive limits.
        pub fn from_bytes_with_limits(
            bytes: &'a [u8],
            limits: RecordingLimits,
        ) -> Result<Self, PhysicsError> {
            let storage = ReplayerStorage::decode(bytes, limits)?;
            if storage.header().world_kind != WorldKind::World3d {
                return Err(PhysicsError::BinarySchema);
            }
            Ok(Self { storage, limits })
        }

        /// Constructs a replayer directly from a previously decoded [`DecodedRecording`].
        pub fn from_decoded(
            decoded: DecodedRecording,
            limits: RecordingLimits,
        ) -> Result<Self, PhysicsError> {
            let limits = limits.validate()?;
            if decoded.header.world_kind != WorldKind::World3d {
                return Err(PhysicsError::BinarySchema);
            }
            Ok(Self {
                storage: ReplayerStorage::Owned(decoded),
                limits,
            })
        }

        /// Validated recording header.
        pub fn header(&self) -> RecordingHeader {
            self.storage.header()
        }

        /// Peer or session label.
        pub fn label(&self) -> &str {
            self.storage.label()
        }

        /// Borrowed validated archive view.
        pub fn archive_ref(&self) -> RecordingArchiveRef<'_> {
            self.storage.archive_ref()
        }

        /// Number of frames in this recording.
        pub fn frame_count(&self) -> usize {
            self.storage.frame_count()
        }

        /// Returns frame metadata at `index`.
        pub fn frame(&self, index: usize) -> Option<RecordingFrameRef<'_>> {
            self.storage.frame(index)
        }

        /// Binary-searches for the frame index recorded at `tick`.
        pub fn find_tick(&self, tick: u64) -> Option<usize> {
            self.storage.find_tick(tick)
        }

        /// Atomically restores `world` to recorded frame `index`, decoding the nearest preceding
        /// `BARYXWLD` keyframe, replaying any recorded command streams, stepping
        /// deterministically with `fixed_dt`, and verifying both `step_index()` and the 256-bit
        /// `ExactInternal` digest against the recorded frame.
        pub fn restore_frame(
            &self,
            index: usize,
            world: &mut World3d,
        ) -> Result<u64, PhysicsError> {
            self.restore_frame_with_registry(index, world, &CustomConstraintRegistry3d::new())
        }

        /// Like [`Self::restore_frame`], forwarding [`RecordedCommand3d::Custom`] payloads to
        /// `custom_handler`.
        pub fn restore_frame_with_custom_handler<H>(
            &self,
            index: usize,
            world: &mut World3d,
            mut custom_handler: H,
        ) -> Result<u64, PhysicsError>
        where
            H: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
        {
            self.restore_inner(
                index,
                world,
                &CustomConstraintRegistry3d::new(),
                true,
                &mut custom_handler,
                |w, _next_tick, dt| w.step_with_scheduler(dt, &InlineScheduler),
            )
        }

        /// Atomically restores `world` to recorded frame `index` using an explicit custom-constraint
        /// registry.
        pub fn restore_frame_with_registry(
            &self,
            index: usize,
            world: &mut World3d,
            registry: &CustomConstraintRegistry3d,
        ) -> Result<u64, PhysicsError> {
            self.restore_inner(
                index,
                world,
                registry,
                true,
                &mut |_, _, _| Ok(()),
                |w, _next_tick, dt| w.step_with_scheduler(dt, &InlineScheduler),
            )
        }

        /// Like [`Self::restore_frame_with_registry`], delegating each intermediate tick between
        /// the nearest preceding keyframe and `index` to `stepper(world, target_step_tick, fixed_dt)`.
        pub fn restore_frame_with_registry_and_stepper<F>(
            &self,
            index: usize,
            world: &mut World3d,
            registry: &CustomConstraintRegistry3d,
            stepper: F,
        ) -> Result<u64, PhysicsError>
        where
            F: FnMut(&mut World3d, u64, f32) -> Result<(), PhysicsError>,
        {
            self.restore_inner(
                index,
                world,
                registry,
                false,
                &mut |_, _, _| Ok(()),
                stepper,
            )
        }

        fn restore_inner<H, F>(
            &self,
            index: usize,
            world: &mut World3d,
            registry: &CustomConstraintRegistry3d,
            replay_recorded_commands: bool,
            custom_handler: &mut H,
            mut stepper: F,
        ) -> Result<u64, PhysicsError>
        where
            H: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
            F: FnMut(&mut World3d, u64, f32) -> Result<(), PhysicsError>,
        {
            let target = self.frame(index).ok_or(PhysicsError::InvalidParameter)?;
            let kf_idx = self
                .storage
                .nearest_keyframe_at_or_before(index)
                .ok_or(PhysicsError::BinaryMalformed)?;
            let kf = self.frame(kf_idx).ok_or(PhysicsError::BinaryMalformed)?;
            let total_steps = target
                .tick
                .checked_sub(kf.tick)
                .ok_or(PhysicsError::BinaryMalformed)?;
            if total_steps > self.limits.max_frames as u64 {
                return Err(PhysicsError::BinaryLimitExceeded {
                    kind: baryx_foundation::BinaryLimitKind::Frames,
                    limit: self.limits.max_frames,
                    requested: usize::try_from(total_steps).unwrap_or(usize::MAX),
                });
            }
            let blob = kf.world_state.ok_or(PhysicsError::BinaryMalformed)?;
            let dt = self.header().fixed_dt;

            let mut backup = World3dSnapshot::default();
            world.capture_snapshot(&mut backup);

            let outcome = (|| -> Result<u64, PhysicsError> {
                world.decode_binary_state_with_registry_and_limits(
                    blob,
                    registry,
                    self.limits.binary_limits,
                )?;
                if world.step_index() != kf.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if world.state_digest(DigestMode::ExactInternal)? != kf.digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                let mut cur_tick = kf.tick;
                for fi in (kf_idx + 1)..=index {
                    let frame = self.frame(fi).ok_or(PhysicsError::BinaryMalformed)?;
                    if frame.tick <= cur_tick || frame.tick > target.tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    for gap_tick in (cur_tick + 1)..frame.tick {
                        stepper(world, gap_tick, dt)?;
                    }
                    if replay_recorded_commands && let Some(cmd_bytes) = frame.commands {
                        let cmds = decode_commands_3d(cmd_bytes)?;
                        apply_commands_3d_with_custom(world, &cmds, &mut *custom_handler)?;
                    }
                    stepper(world, frame.tick, dt)?;
                    cur_tick = frame.tick;
                }
                if world.step_index() != target.tick {
                    return Err(PhysicsError::BinaryMalformed);
                }
                if world.state_digest(DigestMode::ExactInternal)? != target.digest {
                    return Err(PhysicsError::BinaryChecksum);
                }
                Ok(target.tick)
            })();

            if outcome.is_err() {
                let _ = world.restore_snapshot(&backup);
            }
            outcome
        }
    }

    /// Dual-peer 3D desync report combining frame-level divergence with exact 1-ULP state diff.
    #[derive(Clone, Debug, PartialEq)]
    pub struct RecordingDiffReport3d {
        /// First frame-level divergence between peer A and peer B.
        pub divergence: RecordingDivergence,
        /// Exact bit-level world state difference at the first diverging frame, when decodable.
        pub state_diff: Option<WorldStateDiff3d>,
        /// Reason field-level restoration did not produce a state diff.
        pub diff_error: Option<PhysicsError>,
        /// Optional annotation on peer A at the diverging frame.
        pub note_a: Option<String>,
        /// Optional annotation on peer B at the diverging frame.
        pub note_b: Option<String>,
    }

    /// Compares two 3D recordings under default limits and pinpoints the first diverging tick
    /// plus its first bit-level [`WorldStateDiff3d`] difference.
    pub fn diff_recordings_3d(
        a_bytes: &[u8],
        b_bytes: &[u8],
    ) -> Result<Option<RecordingDiffReport3d>, PhysicsError> {
        diff_recordings_3d_with_limits(
            a_bytes,
            b_bytes,
            &CustomConstraintRegistry3d::new(),
            RecordingLimits::default(),
        )
    }

    /// Compares two 3D recordings under explicit custom-constraint registry and defensive limits.
    pub fn diff_recordings_3d_with_limits(
        a_bytes: &[u8],
        b_bytes: &[u8],
        registry: &CustomConstraintRegistry3d,
        limits: RecordingLimits,
    ) -> Result<Option<RecordingDiffReport3d>, PhysicsError> {
        let mut wa = World3d::new();
        let mut wb = World3d::new();
        diff_recordings_3d_with_worlds(a_bytes, b_bytes, &mut wa, &mut wb, registry, limits)
    }

    /// Compares two 3D recordings using caller-provided preconfigured worlds.
    pub fn diff_recordings_3d_with_worlds(
        a_bytes: &[u8],
        b_bytes: &[u8],
        world_a: &mut World3d,
        world_b: &mut World3d,
        registry: &CustomConstraintRegistry3d,
        limits: RecordingLimits,
    ) -> Result<Option<RecordingDiffReport3d>, PhysicsError> {
        let ra = WorldReplayer3d::from_bytes_with_limits(a_bytes, limits)?;
        let rb = WorldReplayer3d::from_bytes_with_limits(b_bytes, limits)?;
        let view_a = ra.archive_ref();
        let view_b = rb.archive_ref();
        let Some(divergence) = find_first_divergence(&view_a, &view_b) else {
            return Ok(None);
        };
        let (state_diff, diff_error, note_a, note_b) = match divergence {
            RecordingDivergence::DigestMismatch { frame_index, .. }
            | RecordingDivergence::TickMismatch { frame_index, .. } => {
                let fa = ra.frame(frame_index);
                let fb = rb.frame(frame_index);
                let (diff, err) = if view_a.nearest_keyframe_at_or_before(frame_index).is_some()
                    && view_b.nearest_keyframe_at_or_before(frame_index).is_some()
                {
                    match ra
                        .restore_frame_with_registry(frame_index, world_a, registry)
                        .and_then(|_| {
                            rb.restore_frame_with_registry(frame_index, world_b, registry)
                        }) {
                        Ok(_) => (diff_world_state_3d(world_a, world_b), None),
                        Err(e) => (None, Some(e)),
                    }
                } else {
                    (None, None)
                };
                (
                    diff,
                    err,
                    fa.and_then(|f| f.note.map(str::to_string)),
                    fb.and_then(|f| f.note.map(str::to_string)),
                )
            }
            _ => (None, None, None, None),
        };
        Ok(Some(RecordingDiffReport3d {
            divergence,
            state_diff,
            diff_error,
            note_a,
            note_b,
        }))
    }
}

#[cfg(all(feature = "3d", feature = "std"))]
pub use d3_rec::StreamingWorldRecorder3d;
#[cfg(feature = "3d")]
pub use d3_rec::{
    RecordedCommand3d, RecordingDiffReport3d, WorldRecorder3d, WorldReplayer3d, apply_commands_3d,
    apply_commands_3d_with_custom, capture_step_profile_3d, decode_commands_3d, diff_recordings_3d,
    diff_recordings_3d_with_limits, diff_recordings_3d_with_worlds, encode_commands_3d,
};
