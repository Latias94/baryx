use super::super::{
    MAX_COMMAND_BYTES_PER_FRAME, MAX_COMMANDS_PER_FRAME, MAX_CUSTOM_COMMAND_BYTES,
    MAX_SHAPES_PER_CREATE, read_body_id, read_bool, read_joint_id, write_body_id, write_bool,
    write_joint_id,
};
use super::wire::{
    read_body_desc_3d, read_joint_desc_3d, read_quat, read_shape_desc_3d, read_vec3,
    write_body_desc_3d, write_joint_desc_3d, write_quat, write_shape_desc_3d, write_vec3,
};
use alloc::vec::Vec;
use baryx_3d::{BodyDesc3d, BodyId, JointDesc3d, JointId, Quat, ShapeDesc3d, Vec3, World3d};
use baryx_foundation::binary::{BinaryReader, BinaryWriter};
use baryx_foundation::error::PhysicsError;

const CMD3D_MAGIC: &[u8; 4] = b"BC3D";
const CMD3D_VERSION: u8 = 1;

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
            if w.len() > MAX_COMMAND_BYTES_PER_FRAME {
                return Err(PhysicsError::CapacityExceeded);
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
    custom_handler: F,
) -> Result<(), PhysicsError>
where
    F: FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
{
    if commands.is_empty() {
        return Ok(());
    }
    world.try_sync_transaction(|world| run_commands_3d(world, commands, custom_handler))
}

// The caller owns the transaction for the whole batch, recording step or seek.
pub(super) fn run_commands_3d(
    world: &mut World3d,
    commands: &[RecordedCommand3d],
    mut custom_handler: impl FnMut(&mut World3d, u32, &[u8]) -> Result<(), PhysicsError>,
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
            RecordedCommand3d::Custom { tag, payload } => {
                custom_handler(world, *tag, payload)?;
            }
        }
    }
    Ok(())
}
