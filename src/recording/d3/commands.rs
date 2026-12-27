use super::super::{
    MAX_COMMAND_BYTES_PER_FRAME, MAX_COMMANDS_PER_FRAME, MAX_CUSTOM_COMMAND_BYTES,
    MAX_SHAPES_PER_CREATE, check_command_bytes_limit, read_body_id, read_bool, read_joint_id,
    read_opt_f32, write_body_id, write_bool, write_joint_id, write_opt_f32,
};
use super::wire::{
    is_f64_pos3, read_body_desc_3d, read_joint_desc_3d, read_pos3, read_quat, read_shape_desc_3d,
    read_vec3, write_body_desc_3d, write_joint_desc_3d, write_pos3, write_quat,
    write_shape_desc_3d, write_vec3,
};
use alloc::vec::Vec;
use baryx_3d::{
    BodyDesc3d, BodyId, JointDesc3d, JointId, Quat, ShapeDesc3d, Vec3, World3d, World3dCore,
    WorldPos3,
};
#[cfg(feature = "f64-world")]
use baryx_3d::{DVec3, World3dF64};
use baryx_foundation::binary::{BinaryReader, BinaryWriter};
use baryx_foundation::error::PhysicsError;

const CMD3D_MAGIC: &[u8; 4] = b"BC3D";
const CMD3D_F64_MAGIC: &[u8; 4] = b"BD3D";
const CMD3D_VERSION: u8 = 1;

#[inline]
const fn cmd3d_magic<P: WorldPos3>() -> &'static [u8; 4] {
    if is_f64_pos3::<P>() {
        CMD3D_F64_MAGIC
    } else {
        CMD3D_MAGIC
    }
}

/// Deterministic 3D host mutation command recorded per simulation tick in `BARYXREC` v1.
#[derive(Clone, Debug)]
pub enum RecordedCommand3d<P = Vec3> {
    /// Create a 3D rigid body and attach zero or more shapes in deterministic order.
    CreateBody {
        /// Body descriptor.
        desc: BodyDesc3d<P>,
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
        position: P,
        /// New world orientation.
        rotation: Quat,
    },
    /// Prescribe the next kinematic target pose.
    SetKinematicTarget {
        /// Target kinematic body handle.
        body_id: BodyId,
        /// Target world position.
        position: P,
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
        point: P,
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
        point: P,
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
    /// Update the thresholds on a live joint without discarding cached impulses.
    SetJointBreakLimits {
        /// Target joint handle.
        joint_id: JointId,
        /// Maximum reaction force in Newtons.
        force: Option<f32>,
        /// Maximum reaction torque in newton metres.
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

// ShapeDesc3d does not implement PartialEq. Compare geometry and all descriptor
// fields directly so equality does not allocate or depend on successful encoding.
fn shape_eq(a: &ShapeDesc3d, b: &ShapeDesc3d) -> bool {
    use alloc::sync::Arc;
    use baryx_3d::Shape3d::*;
    fn geometry(a: &baryx_3d::Shape3d, b: &baryx_3d::Shape3d) -> bool {
        match (a, b) {
            (Sphere(a), Sphere(b)) => a == b,
            (Box(a), Box(b)) => a == b,
            (Capsule(a), Capsule(b)) => a == b,
            (Cylinder(a), Cylinder(b)) => a == b,
            (TaperedCapsule(a), TaperedCapsule(b)) => a == b,
            (TaperedCylinder(a), TaperedCylinder(b)) => a == b,
            (HalfSpace(a), HalfSpace(b)) => a == b,
            (Empty(a), Empty(b)) => a == b,
            (ConvexHull(a), ConvexHull(b)) => {
                Arc::ptr_eq(a, b)
                    || (a.radius() == b.radius()
                        && a.vertices() == b.vertices()
                        && a.faces().len() == b.faces().len()
                        && (0..a.faces().len())
                            .all(|i| a.face_vertex_indices(i).eq(b.face_vertex_indices(i))))
            }
            (Scaled(a), Scaled(b)) => a.scale() == b.scale() && geometry(a.shape(), b.shape()),
            (OffsetCenterOfMass(a), OffsetCenterOfMass(b)) => {
                a.offset() == b.offset() && geometry(a.inner(), b.inner())
            }
            // Terrain assets have no command encoding and are shared by identity.
            (TriMesh(a), TriMesh(b)) => Arc::ptr_eq(a, b),
            (HeightField(a), HeightField(b)) => Arc::ptr_eq(a, b),
            (Voxels(a), Voxels(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
    geometry(&a.shape, &b.shape)
        && a.material_id == b.material_id
        && a.local_transform == b.local_transform
        && a.twist_resistance == b.twist_resistance
        && a.density == b.density
        && a.friction == b.friction
        && a.restitution == b.restitution
        && a.friction_combine_rule == b.friction_combine_rule
        && a.restitution_combine_rule == b.restitution_combine_rule
        && a.rolling_resistance == b.rolling_resistance
        && a.tangent_speed == b.tangent_speed
        && a.filter == b.filter
        && a.is_sensor == b.is_sensor
        && a.enable_hit_events == b.enable_hit_events
        && a.user_data == b.user_data
}
impl<P: PartialEq> PartialEq for RecordedCommand3d<P> {
    fn eq(&self, other: &Self) -> bool {
        use RecordedCommand3d::*;
        // Match each ordinary variant by field name. The compiler checks that no
        // field was omitted when a command gains another parameter.
        macro_rules! compare {
            ($($variant:ident { $($field:ident : $rhs:ident),+ }),+ $(,)?)=>{
                match (self,other) {
                    (CreateBody {desc,shapes},CreateBody{desc:other_desc,shapes:other_shapes})=>
                        desc==other_desc && shapes.len()==other_shapes.len() && shapes.iter().zip(other_shapes).all(|(a,b)|shape_eq(a,b)),
                    (AttachShape{body_id,shape},AttachShape{body_id:id,shape:other_shape})=>body_id==id && shape_eq(shape,other_shape),
                    $(( $variant { $($field),+ }, $variant { $($field:$rhs),+ })=> $($field==$rhs)&&+,)+
                    _=>false,
                }
            };
        }
        compare! {
            DestroyBody {body_id: id},
            SetTransform {body_id: id, position: p, rotation: q},
            SetKinematicTarget {body_id: id, position: p, rotation: q},
            SetVelocity {body_id: id, linear: v, angular: w},
            SetSleeping {body_id: id, sleeping: flag},
            WakeBody {body_id: id},
            ApplyForce {body_id: id, force: f},
            ApplyForceAtPoint {body_id: id, force: f, point: p},
            ApplyImpulse {body_id: id, impulse: v},
            ApplyImpulseAtPoint {body_id: id, impulse: v, point: p},
            ApplyTorque {body_id: id, torque: t},
            ApplyAngularImpulse {body_id: id, impulse: v},
            CreateJoint {desc: d},
            DestroyJoint {joint_id: id},
            SetJointBreakLimits {joint_id: id, force: f, torque: t},
            Custom {tag: t, payload: bytes},
        }
    }
}

/// Hybrid double-precision (`DVec3`) 3D recorded command alias.
#[cfg(feature = "f64-world")]
pub type RecordedCommand3dF64 = RecordedCommand3d<DVec3>;

pub(super) fn encode_commands_3d_core<P: WorldPos3>(
    commands: &[RecordedCommand3d<P>],
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    if commands.len() > MAX_COMMANDS_PER_FRAME {
        return Err(PhysicsError::CapacityExceeded);
    }
    let mut buf = Vec::new();
    {
        let mut w = BinaryWriter::new(&mut buf);
        w.bytes(cmd3d_magic::<P>())?;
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
                    write_pos3(&mut w, *position)?;
                    write_quat(&mut w, *rotation)?;
                }
                RecordedCommand3d::SetKinematicTarget {
                    body_id,
                    position,
                    rotation,
                } => {
                    w.u8(4)?;
                    write_body_id(&mut w, *body_id)?;
                    write_pos3(&mut w, *position)?;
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
                    write_pos3(&mut w, *point)?;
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
                    write_pos3(&mut w, *point)?;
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
                RecordedCommand3d::SetJointBreakLimits {
                    joint_id,
                    force,
                    torque,
                } => {
                    w.u8(17)?;
                    write_joint_id(&mut w, *joint_id)?;
                    write_opt_f32(&mut w, *force)?;
                    write_opt_f32(&mut w, *torque)?;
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
            if w.len() > MAX_COMMAND_BYTES_PER_FRAME {
                return Err(PhysicsError::CapacityExceeded);
            }
        }
    }
    *out = buf;
    Ok(())
}

pub(super) fn decode_commands_3d_core<P: WorldPos3>(
    bytes: &[u8],
) -> Result<Vec<RecordedCommand3d<P>>, PhysicsError> {
    check_command_bytes_limit(bytes)?;
    let mut r = BinaryReader::new(bytes);
    if r.bytes(4)? != cmd3d_magic::<P>() {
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
                position: read_pos3(&mut r)?,
                rotation: read_quat(&mut r)?,
            },
            4 => RecordedCommand3d::SetKinematicTarget {
                body_id: read_body_id(&mut r)?,
                position: read_pos3(&mut r)?,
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
                point: read_pos3(&mut r)?,
            },
            10 => RecordedCommand3d::ApplyImpulse {
                body_id: read_body_id(&mut r)?,
                impulse: read_vec3(&mut r)?,
            },
            11 => RecordedCommand3d::ApplyImpulseAtPoint {
                body_id: read_body_id(&mut r)?,
                impulse: read_vec3(&mut r)?,
                point: read_pos3(&mut r)?,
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
            17 => RecordedCommand3d::SetJointBreakLimits {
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

/// Encodes a slice of `f32` 3D replay commands into a canonical binary payload.
///
/// # Errors
///
/// Returns [`PhysicsError::CapacityExceeded`] if counts, payload size, or encoded length exceed
/// per-frame limits, or [`PhysicsError::NonFinite`] / [`PhysicsError::InvalidParameter`] on
/// invalid descriptors.
pub fn encode_commands_3d(
    commands: &[RecordedCommand3d],
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    encode_commands_3d_core(commands, out)
}

/// Validates and decodes a canonical binary `f32` 3D command payload.
///
/// # Errors
///
/// Returns [`PhysicsError::BinaryLimitExceeded`] if `bytes.len() > MAX_COMMAND_BYTES_PER_FRAME`,
/// [`PhysicsError::BinarySchema`] on unsupported schema version,
/// [`PhysicsError::CapacityExceeded`] on excessive counts, or [`PhysicsError::BinaryMalformed`] /
/// [`PhysicsError::NonFinite`] on corrupt wire data.
pub fn decode_commands_3d(bytes: &[u8]) -> Result<Vec<RecordedCommand3d>, PhysicsError> {
    decode_commands_3d_core(bytes)
}

/// Deterministically applies a slice of [`RecordedCommand3d`] to `world`.
///
/// # Errors
///
/// Returns the first world mutation error encountered and atomically rolls `world` back to its
/// prior snapshot.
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
///
/// # Errors
///
/// Returns the first error raised by any world mutation or `custom_handler`, leaving `world`
/// restored to its pre-batch snapshot.
pub fn apply_commands_3d_with_custom<F>(
    world: &mut World3d,
    commands: &[RecordedCommand3d],
    custom_handler: F,
) -> Result<(), PhysicsError>
where
    F: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
{
    apply_commands_3d_core_with_custom(world, commands, custom_handler)
}

/// Encodes a slice of hybrid `f64` 3D replay commands into a canonical binary payload.
///
/// # Errors
///
/// Same as [`encode_commands_3d`].
#[cfg(feature = "f64-world")]
pub fn encode_commands_3d_f64(
    commands: &[RecordedCommand3dF64],
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    encode_commands_3d_core(commands, out)
}

/// Validates and decodes a canonical binary `f64` 3D command payload.
///
/// # Errors
///
/// Same as [`decode_commands_3d`].
#[cfg(feature = "f64-world")]
pub fn decode_commands_3d_f64(bytes: &[u8]) -> Result<Vec<RecordedCommand3dF64>, PhysicsError> {
    decode_commands_3d_core(bytes)
}

/// Deterministically applies a slice of [`RecordedCommand3dF64`] to `world`.
///
/// # Errors
///
/// Same as [`apply_commands_3d`].
#[cfg(feature = "f64-world")]
pub fn apply_commands_3d_f64(
    world: &mut World3dF64,
    commands: &[RecordedCommand3dF64],
) -> Result<(), PhysicsError> {
    apply_commands_3d_f64_with_custom(world, commands, |_, _, _| Ok(()))
}

/// Deterministically applies [`RecordedCommand3dF64`] to `world`, forwarding
/// [`RecordedCommand3d::Custom`] payloads to `custom_handler`.
///
/// # Errors
///
/// Same as [`apply_commands_3d_with_custom`].
#[cfg(feature = "f64-world")]
pub fn apply_commands_3d_f64_with_custom<F>(
    world: &mut World3dF64,
    commands: &[RecordedCommand3dF64],
    custom_handler: F,
) -> Result<(), PhysicsError>
where
    F: FnMut(&mut World3dF64, u32, &[u8]) -> Result<(), PhysicsError>,
{
    apply_commands_3d_core_with_custom(world, commands, custom_handler)
}

fn apply_commands_3d_core_with_custom<P: WorldPos3, F>(
    world: &mut World3dCore<P>,
    commands: &[RecordedCommand3d<P>],
    custom_handler: F,
) -> Result<(), PhysicsError>
where
    F: FnMut(&mut World3dCore<P>, u32, &[u8]) -> Result<(), PhysicsError>,
{
    if commands.is_empty() {
        return Ok(());
    }
    world.try_sync_transaction(|world| run_commands_3d_core(world, commands, custom_handler))
}

// The caller owns the transaction for the whole batch, recording step or seek.
pub(super) fn run_commands_3d_core<P: WorldPos3>(
    world: &mut World3dCore<P>,
    commands: &[RecordedCommand3d<P>],
    mut custom_handler: impl FnMut(&mut World3dCore<P>, u32, &[u8]) -> Result<(), PhysicsError>,
) -> Result<(), PhysicsError> {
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
            RecordedCommand3d::SetJointBreakLimits {
                joint_id,
                force,
                torque,
            } => {
                world.set_joint_break_thresholds(*joint_id, *force, *torque)?;
            }
            RecordedCommand3d::Custom { tag, payload } => {
                custom_handler(world, *tag, payload)?;
            }
        }
    }
    Ok(())
}
