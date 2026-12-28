use super::super::{
    MAX_COMMAND_BYTES_PER_FRAME, MAX_COMMANDS_PER_FRAME, MAX_CUSTOM_COMMAND_BYTES,
    check_command_bytes_limit, read_body_id, read_bool, read_joint_id, read_opt_f32, write_body_id,
    write_bool, write_joint_id, write_opt_f32,
};
use super::wire::{
    read_creation, read_joint_desc_2d, read_rot2, read_shape_desc_2d, read_vec2, write_creation,
    write_joint_desc_2d, write_rot2, write_shape_desc_2d, write_vec2,
};
use alloc::vec::Vec;
use baryx_2d::{BodyDesc2d, BodyId, JointId, JointOptions2d, Rot2, ShapeDesc2d, Vec2};
use baryx_foundation::binary::{BinaryReader, BinaryWriter};
use baryx_foundation::error::PhysicsError;

const CMD2D_VERSION: u8 = 1;

// Tag 0 always means origin-relative f32, including in old BD2D archives.
// Only the double-precision command set adds the absolute creation opcode.
macro_rules! define_commands {
    ($local:ident $(, $absolute:ident)?) => {
        /// Deterministic 2D host mutation command recorded per simulation tick in `BARYXREC` v1.
        #[derive(Clone, Debug, PartialEq)]
        pub enum RecordedCommand2d {
            /// Create a rigid body and immediately attach zero or more shapes in order.
            $local {
                /// Body descriptor. Its position is relative to the current world origin.
                desc: BodyDesc2d,
                /// Attached shape descriptors (applied in deterministic slice order).
                shapes: Vec<ShapeDesc2d>,
            },
            $(
            /// Create a body at an authoritative double-precision world position.
            $absolute {
                /// Absolute position used by create_body_f64.
                position: WorldPoint,
                /// Body properties. The local position is ignored during creation.
                desc: BodyDesc2d,
                /// Shapes in attachment order.
                shapes: Vec<ShapeDesc2d>,
            },
            )?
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
                transform: WorldTransform,
            },
            /// Prescribe the next kinematic target pose.
            SetKinematicTarget {
                /// Target kinematic body handle.
                body_id: BodyId,
                /// Target position.
                position: WorldPoint,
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
            /// Apply a force at a world-space point for one tick.
            ApplyForceAtPoint {
                /// Target dynamic body handle.
                body_id: BodyId,
                /// Force in Newtons.
                force: Vec2,
                /// Application point in world coordinates.
                point: WorldPoint,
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
                point: WorldPoint,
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
            /// Create a 2D joint (with optional break thresholds and limit springs).
            CreateJoint {
                /// Joint descriptor, optional break thresholds, and optional limit spring.
                desc: JointOptions2d,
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

        /// Encodes a slice of 2D replay commands into a canonical binary payload.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::CapacityExceeded`] if the command count, shape count, custom payload
        /// size, or encoded byte length exceeds per-frame limits, or [`PhysicsError::NonFinite`] /
        /// [`PhysicsError::InvalidParameter`] if any descriptor contains invalid values.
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
                        RecordedCommand2d::$local { desc, shapes } => {
                            w.u8(0)?;
                            write_creation(&mut w, desc, shapes)?;
                        }
                        $(RecordedCommand2d::$absolute { position, desc, shapes } => {
                            w.u8(18)?;
                            write_point(&mut w, *position)?;
                            write_creation(&mut w, desc, shapes)?;
                        })?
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
                            write_point(&mut w, transform.p)?;
                            write_rot2(&mut w, transform.q)?;
                        }
                        RecordedCommand2d::SetKinematicTarget {
                            body_id,
                            position,
                            rotation,
                        } => {
                            w.u8(4)?;
                            write_body_id(&mut w, *body_id)?;
                            write_point(&mut w, *position)?;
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
                        RecordedCommand2d::ApplyForceAtPoint { body_id, force, point } => {
                            w.u8(17)?;
                            write_body_id(&mut w, *body_id)?;
                            write_vec2(&mut w, *force)?;
                            write_point(&mut w, *point)?;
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
                            write_point(&mut w, *point)?;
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
                    if w.len() > MAX_COMMAND_BYTES_PER_FRAME {
                        return Err(PhysicsError::CapacityExceeded);
                    }
                }
            }
            *out = buf;
            Ok(())
        }

        /// Validates and decodes a canonical binary 2D command payload.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::BinaryLimitExceeded`] if `bytes.len() > MAX_COMMAND_BYTES_PER_FRAME`,
        /// [`PhysicsError::BinarySchema`] on unsupported command schema version,
        /// [`PhysicsError::CapacityExceeded`] on excessive command/shape/payload counts, or
        /// [`PhysicsError::BinaryMalformed`] / [`PhysicsError::NonFinite`] on corrupt wire data.
        pub fn decode_commands_2d(bytes: &[u8]) -> Result<Vec<RecordedCommand2d>, PhysicsError> {
            check_command_bytes_limit(bytes)?;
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
                        let (desc, shapes) = read_creation(&mut r)?;
                        RecordedCommand2d::$local { desc, shapes }
                    }
                    $(18 => {
                        let position = read_point(&mut r)?;
                        let (desc, shapes) = read_creation(&mut r)?;
                        RecordedCommand2d::$absolute { position, desc, shapes }
                    })?
                    1 => RecordedCommand2d::AttachShape {
                        body_id: read_body_id(&mut r)?,
                        shape: read_shape_desc_2d(&mut r)?,
                    },
                    2 => RecordedCommand2d::DestroyBody {
                        body_id: read_body_id(&mut r)?,
                    },
                    3 => RecordedCommand2d::SetTransform {
                        body_id: read_body_id(&mut r)?,
                        transform: WorldTransform {
                            p: read_point(&mut r)?,
                            q: read_rot2(&mut r)?,
                        },
                    },
                    4 => RecordedCommand2d::SetKinematicTarget {
                        body_id: read_body_id(&mut r)?,
                        position: read_point(&mut r)?,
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
                    17 => RecordedCommand2d::ApplyForceAtPoint {
                        body_id: read_body_id(&mut r)?,
                        force: read_vec2(&mut r)?,
                        point: read_point(&mut r)?,
                    },
                    9 => RecordedCommand2d::ApplyImpulse {
                        body_id: read_body_id(&mut r)?,
                        impulse: read_vec2(&mut r)?,
                    },
                    10 => RecordedCommand2d::ApplyImpulseAtPoint {
                        body_id: read_body_id(&mut r)?,
                        impulse: read_vec2(&mut r)?,
                        point: read_point(&mut r)?,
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
        ///
        /// # Errors
        ///
        /// Returns the first world mutation error encountered and atomically rolls `world` back to its
        /// prior snapshot.
        pub fn apply_commands_2d(
            world: &mut World,
            commands: &[RecordedCommand2d],
        ) -> Result<(), PhysicsError> {
            apply_commands_2d_with_custom(world, commands, |_, _, _| Ok(()))
        }

        /// Deterministically applies [`RecordedCommand2d`] to `world`, forwarding
        /// [`RecordedCommand2d::Custom`] payloads to `custom_handler`.
        ///
        /// Atomic: if any command or shape attachment fails, `world` is rolled back bit-for-bit
        /// to its snapshot prior to the batch.
        ///
        /// # Errors
        ///
        /// Returns the first error raised by any world mutation or `custom_handler`, leaving `world`
        /// rolled back bit-for-bit to its pre-batch snapshot.
        pub fn apply_commands_2d_with_custom<F>(
            world: &mut World,
            commands: &[RecordedCommand2d],
            custom_handler: F,
        ) -> Result<(), PhysicsError>
        where
            F: FnMut(&mut World, u32, &[u8]) -> Result<(), PhysicsError>,
        {
            if commands.is_empty() {
                return Ok(());
            }
            world.try_sync_transaction(|world| run_commands_2d(world, commands, custom_handler))
        }

        // The caller owns the transaction for the whole batch, recording step or seek.
        pub(super) fn run_commands_2d(
            world: &mut World,
            commands: &[RecordedCommand2d],
            mut custom_handler: impl FnMut(&mut World, u32, &[u8]) -> Result<(), PhysicsError>,
        ) -> Result<(), PhysicsError> {
            for cmd in commands {
                match cmd {
                    $(RecordedCommand2d::$absolute { position, desc, shapes } => {
                        let id = world.create_body_f64(*position, *desc)?;
                        for shape in shapes {
                            world.attach_shape(id, shape.clone())?;
                        }
                    })?
                    RecordedCommand2d::$local { desc, shapes } => {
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
                    RecordedCommand2d::ApplyForceAtPoint { body_id, force, point } => {
                        world.apply_force_at_point(*body_id, *force, *point)?;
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
        }
    };
}
