use super::super::wire::{read_commands, read_custom, write_commands, write_custom};
use super::super::{
    MAX_COMMAND_BYTES_PER_FRAME, read_body_id, read_bool, read_joint_id, read_opt_f32,
    write_body_id, write_bool, write_joint_id, write_opt_f32,
};
use super::wire::{
    read_creation, read_joint_desc_2d, read_rot2, read_shape_desc_2d, read_vec2, write_creation,
    write_joint_desc_2d, write_rot2, write_shape_desc_2d, write_vec2,
};
#[cfg(feature = "f64-world")]
use super::wire::{read_dvec2, write_dvec2};
use alloc::vec::Vec;
use baryx_2d::CustomConstraintRegistry2d;
use baryx_2d::{
    BodyDesc2d, BodyId, JointDesc2d, JointId, Rot2, ShapeDesc2d, Transform2, Vec2, World2dCore,
    WorldPos2, WorldStateDiff2d,
};
#[cfg(feature = "f64-world")]
use baryx_2d::{DVec2, WorldTransform2F64};
use baryx_core::rollback::DigestMode;
use baryx_foundation::{binary::BinaryLimits, error::PhysicsError};

// Tag 0 always means origin-relative f32, including in old BD2D archives.
// Only the double-precision command set adds the absolute creation opcode.
macro_rules! define_commands {
    ($command:ident, $point:ty, $transform:ident, $magic:literal,
     $read_point:ident, $write_point:ident, $apply:ident, $apply_with_custom:ident,
     $encode:ident, $decode:ident, $diff:path, $local:ident $(, $absolute:ident)?) => {
        /// Deterministic 2D host mutation command recorded per simulation tick in `BARYXREC` v1.
        #[derive(Clone, Debug, PartialEq)]
        pub enum $command {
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
                position: $point,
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
                transform: $transform,
            },
            /// Prescribe the next kinematic target pose.
            SetKinematicTarget {
                /// Target kinematic body handle.
                body_id: BodyId,
                /// Target position.
                position: $point,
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
                point: $point,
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
                point: $point,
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
                desc: JointDesc2d,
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
        pub fn $encode(
            commands: &[$command],
            out: &mut Vec<u8>,
        ) -> Result<(), PhysicsError> {
            write_commands($magic, commands, out, |w, cmd| {
            match cmd {
                        $command::$local { desc, shapes } => {
                            w.u8(0)?;
                            write_creation(w, desc, shapes)?;
                        }
                        $($command::$absolute { position, desc, shapes } => {
                            w.u8(18)?;
                            $write_point(w, *position)?;
                            write_creation(w, desc, shapes)?;
                        })?
                        $command::AttachShape { body_id, shape } => {
                            w.u8(1)?;
                            write_body_id(w, *body_id)?;
                            write_shape_desc_2d(w, shape)?;
                        }
                        $command::DestroyBody { body_id } => {
                            w.u8(2)?;
                            write_body_id(w, *body_id)?;
                        }
                        $command::SetTransform { body_id, transform } => {
                            w.u8(3)?;
                            write_body_id(w, *body_id)?;
                            $write_point(w, transform.p)?;
                            write_rot2(w, transform.q)?;
                        }
                        $command::SetKinematicTarget {
                            body_id,
                            position,
                            rotation,
                        } => {
                            w.u8(4)?;
                            write_body_id(w, *body_id)?;
                            $write_point(w, *position)?;
                            write_rot2(w, *rotation)?;
                        }
                        $command::SetVelocity {
                            body_id,
                            linear,
                            angular,
                        } => {
                            w.u8(5)?;
                            write_body_id(w, *body_id)?;
                            write_vec2(w, *linear)?;
                            w.finite_f32(*angular)?;
                        }
                        $command::SetSleeping { body_id, sleeping } => {
                            w.u8(6)?;
                            write_body_id(w, *body_id)?;
                            write_bool(w, *sleeping)?;
                        }
                        $command::WakeBody { body_id } => {
                            w.u8(7)?;
                            write_body_id(w, *body_id)?;
                        }
                        $command::ApplyForce { body_id, force } => {
                            w.u8(8)?;
                            write_body_id(w, *body_id)?;
                            write_vec2(w, *force)?;
                        }
                        $command::ApplyForceAtPoint { body_id, force, point } => {
                            w.u8(17)?;
                            write_body_id(w, *body_id)?;
                            write_vec2(w, *force)?;
                            $write_point(w, *point)?;
                        }
                        $command::ApplyImpulse { body_id, impulse } => {
                            w.u8(9)?;
                            write_body_id(w, *body_id)?;
                            write_vec2(w, *impulse)?;
                        }
                        $command::ApplyImpulseAtPoint {
                            body_id,
                            impulse,
                            point,
                        } => {
                            w.u8(10)?;
                            write_body_id(w, *body_id)?;
                            write_vec2(w, *impulse)?;
                            $write_point(w, *point)?;
                        }
                        $command::ApplyTorque { body_id, torque } => {
                            w.u8(11)?;
                            write_body_id(w, *body_id)?;
                            w.finite_f32(*torque)?;
                        }
                        $command::ApplyAngularImpulse { body_id, impulse } => {
                            w.u8(12)?;
                            write_body_id(w, *body_id)?;
                            w.finite_f32(*impulse)?;
                        }
                        $command::CreateJoint { desc } => {
                            w.u8(13)?;
                            write_joint_desc_2d(w, desc)?;
                        }
                        $command::DestroyJoint { joint_id } => {
                            w.u8(14)?;
                            write_joint_id(w, *joint_id)?;
                        }
                        $command::SetJointBreakLimits {
                            joint_id,
                            force,
                            torque,
                        } => {
                            w.u8(15)?;
                            write_joint_id(w, *joint_id)?;
                            write_opt_f32(w, *force)?;
                            write_opt_f32(w, *torque)?;
                        }
                        $command::Custom { tag, payload } => {
                            write_custom(w, *tag, payload)?;
                        }
                    }
                    Ok(())
        })
        }

        /// Validates and decodes a canonical binary 2D command payload.
        ///
        /// # Errors
        ///
        /// Returns [`PhysicsError::BinaryLimitExceeded`] if `bytes.len() > MAX_COMMAND_BYTES_PER_FRAME`,
        /// [`PhysicsError::BinarySchema`] on unsupported command schema version,
        /// [`PhysicsError::CapacityExceeded`] on excessive command/shape/payload counts, or
        /// [`PhysicsError::BinaryMalformed`] / [`PhysicsError::NonFinite`] on corrupt wire data.
        pub fn $decode(bytes: &[u8]) -> Result<Vec<$command>, PhysicsError> {
            <$point>::decode(bytes, MAX_COMMAND_BYTES_PER_FRAME)
        }

        impl $command {
        fn decode(bytes: &[u8], max_bytes: usize) -> Result<Vec<Self>, PhysicsError> {
            read_commands($magic, bytes, max_bytes, |r| {
        Ok(match r.u8()? {
                    0 => {
                        let (desc, shapes) = read_creation(r)?;
                        $command::$local { desc, shapes }
                    }
                    $(18 => {
                        let position = $read_point(r)?;
                        let (desc, shapes) = read_creation(r)?;
                        $command::$absolute { position, desc, shapes }
                    })?
                    1 => $command::AttachShape {
                        body_id: read_body_id(r)?,
                        shape: read_shape_desc_2d(r)?,
                    },
                    2 => $command::DestroyBody {
                        body_id: read_body_id(r)?,
                    },
                    3 => $command::SetTransform {
                        body_id: read_body_id(r)?,
                        transform: $transform {
                            p: $read_point(r)?,
                            q: read_rot2(r)?,
                        },
                    },
                    4 => $command::SetKinematicTarget {
                        body_id: read_body_id(r)?,
                        position: $read_point(r)?,
                        rotation: read_rot2(r)?,
                    },
                    5 => $command::SetVelocity {
                        body_id: read_body_id(r)?,
                        linear: read_vec2(r)?,
                        angular: r.finite_f32()?,
                    },
                    6 => $command::SetSleeping {
                        body_id: read_body_id(r)?,
                        sleeping: read_bool(r)?,
                    },
                    7 => $command::WakeBody {
                        body_id: read_body_id(r)?,
                    },
                    8 => $command::ApplyForce {
                        body_id: read_body_id(r)?,
                        force: read_vec2(r)?,
                    },
                    17 => $command::ApplyForceAtPoint {
                        body_id: read_body_id(r)?,
                        force: read_vec2(r)?,
                        point: $read_point(r)?,
                    },
                    9 => $command::ApplyImpulse {
                        body_id: read_body_id(r)?,
                        impulse: read_vec2(r)?,
                    },
                    10 => $command::ApplyImpulseAtPoint {
                        body_id: read_body_id(r)?,
                        impulse: read_vec2(r)?,
                        point: $read_point(r)?,
                    },
                    11 => $command::ApplyTorque {
                        body_id: read_body_id(r)?,
                        torque: r.finite_f32()?,
                    },
                    12 => $command::ApplyAngularImpulse {
                        body_id: read_body_id(r)?,
                        impulse: r.finite_f32()?,
                    },
                    13 => $command::CreateJoint {
                        desc: read_joint_desc_2d(r)?,
                    },
                    14 => $command::DestroyJoint {
                        joint_id: read_joint_id(r)?,
                    },
                    15 => $command::SetJointBreakLimits {
                        joint_id: read_joint_id(r)?,
                        force: read_opt_f32(r)?,
                        torque: read_opt_f32(r)?,
                    },
                    16 => {
                        let (tag, payload) = read_custom(r)?;
                        $command::Custom { tag, payload }
                    }
                    _ => return Err(PhysicsError::BinaryMalformed),
                })
    })
        }
        }

        /// Deterministically applies a slice of this command type to `world`.
        ///
        /// # Errors
        ///
        /// Returns the first world mutation error encountered and atomically rolls `world` back to its
        /// prior snapshot.
        pub fn $apply(
            world: &mut World2dCore<$point>,
            commands: &[$command],
        ) -> Result<(), PhysicsError> {
            $apply_with_custom(world, commands, |_, _, _| Ok(()))
        }

        /// Deterministically applies this command type to `world`, forwarding
        /// `Custom` payloads to `custom_handler`.
        ///
        /// Atomic: if any command or shape attachment fails, `world` is rolled back bit-for-bit
        /// to its snapshot prior to the batch.
        ///
        /// # Errors
        ///
        /// Returns the first error raised by any world mutation or `custom_handler`, leaving `world`
        /// rolled back bit-for-bit to its pre-batch snapshot.
        pub fn $apply_with_custom<F>(
            world: &mut World2dCore<$point>,
            commands: &[$command],
            custom_handler: F,
        ) -> Result<(), PhysicsError>
        where
            F: FnMut(&mut World2dCore<$point>, u32, &[u8]) -> Result<(), PhysicsError>,
        {
            if commands.is_empty() {
                return Ok(());
            }
            world.try_sync_transaction(|world| <$point>::run(world, commands, custom_handler))
        }

        impl CommandPosition2d for $point {
            type Command = $command;

            fn encode(commands: &[Self::Command], out: &mut Vec<u8>) -> Result<(), PhysicsError> {
                $encode(commands, out)
            }

            fn decode(bytes: &[u8], max_bytes: usize) -> Result<Vec<Self::Command>, PhysicsError> {
                $command::decode(bytes, max_bytes)
            }

            fn digest(world: &World2dCore<Self>) -> Result<[u8; 32], PhysicsError> {
                world.state_digest(DigestMode::ExactInternal)
            }

            fn keyframe(world: &World2dCore<Self>, out: &mut Vec<u8>, registry: &CustomConstraintRegistry2d) -> Result<(), PhysicsError> {
                world.encode_binary_state_with_registry(out, registry)
            }

            fn restore(world: &mut World2dCore<Self>, bytes: &[u8], registry: &CustomConstraintRegistry2d, limits: BinaryLimits) -> Result<(), PhysicsError> {
                world.decode_binary_state_with_registry_and_limits(bytes, registry, limits)
            }

            fn diff(a: &World2dCore<Self>, b: &World2dCore<Self>) -> Option<WorldStateDiff2d> {
                $diff(a, b)
            }

            // The caller owns the transaction for the whole batch, recording step or seek.
            fn run(
                world: &mut World2dCore<$point>,
                commands: &[$command],
                mut custom_handler: impl FnMut(&mut World2dCore<$point>, u32, &[u8]) -> Result<(), PhysicsError>,
            ) -> Result<(), PhysicsError> {
                for cmd in commands {
                    match cmd {
                        $($command::$absolute { position, desc, shapes } => {
                            let id = world.create_body_f64(*position, *desc)?;
                            for shape in shapes {
                                world.attach_shape(id, shape.clone())?;
                            }
                        })?
                        $command::$local { desc, shapes } => {
                            let id = world.create_body(*desc)?;
                            for shape in shapes {
                                world.attach_shape(id, shape.clone())?;
                            }
                        }
                        $command::AttachShape { body_id, shape } => {
                            world.attach_shape(*body_id, shape.clone())?;
                        }
                        $command::DestroyBody { body_id } => {
                            world.destroy_body(*body_id)?;
                        }
                        $command::SetTransform { body_id, transform } => {
                            world.set_body_transform(*body_id, *transform)?;
                        }
                        $command::SetKinematicTarget {
                            body_id,
                            position,
                            rotation,
                        } => {
                            world.set_kinematic_target(*body_id, *position, *rotation)?;
                        }
                        $command::SetVelocity {
                            body_id,
                            linear,
                            angular,
                        } => {
                            world.set_body_velocity(*body_id, *linear, *angular)?;
                        }
                        $command::SetSleeping { body_id, sleeping } => {
                            world.set_body_sleeping(*body_id, *sleeping)?;
                        }
                        $command::WakeBody { body_id } => {
                            world.wake_body(*body_id)?;
                        }
                        $command::ApplyForce { body_id, force } => {
                            world.apply_force(*body_id, *force)?;
                        }
                        $command::ApplyForceAtPoint { body_id, force, point } => {
                            world.apply_force_at_point(*body_id, *force, *point)?;
                        }
                        $command::ApplyImpulse { body_id, impulse } => {
                            world.apply_impulse(*body_id, *impulse)?;
                        }
                        $command::ApplyImpulseAtPoint {
                            body_id,
                            impulse,
                            point,
                        } => {
                            world.apply_impulse_at_point(*body_id, *impulse, *point)?;
                        }
                        $command::ApplyTorque { body_id, torque } => {
                            world.apply_torque(*body_id, *torque)?;
                        }
                        $command::ApplyAngularImpulse { body_id, impulse } => {
                            world.apply_angular_impulse(*body_id, *impulse)?;
                        }
                        $command::CreateJoint { desc } => {
                            let _ = world.create_joint(*desc)?;
                        }
                        $command::DestroyJoint { joint_id } => {
                            world.destroy_joint(*joint_id)?;
                        }
                        $command::SetJointBreakLimits {
                            joint_id,
                            force,
                            torque,
                        } => {
                            world.set_joint_break_limits(*joint_id, *force, *torque)?;
                        }
                        $command::Custom { tag, payload } => {
                            custom_handler(world, *tag, payload)?;
                        }
                    }
                }
                Ok(())
            }
        }
    };
}

pub trait CommandPosition2d: WorldPos2 {
    type Command;
    fn digest(world: &World2dCore<Self>) -> Result<[u8; 32], PhysicsError>;
    fn keyframe(
        world: &World2dCore<Self>,
        out: &mut Vec<u8>,
        registry: &CustomConstraintRegistry2d,
    ) -> Result<(), PhysicsError>;
    fn restore(
        world: &mut World2dCore<Self>,
        bytes: &[u8],
        registry: &CustomConstraintRegistry2d,
        limits: BinaryLimits,
    ) -> Result<(), PhysicsError>;
    fn encode(commands: &[Self::Command], out: &mut Vec<u8>) -> Result<(), PhysicsError>;
    fn decode(bytes: &[u8], max_bytes: usize) -> Result<Vec<Self::Command>, PhysicsError>;
    fn run(
        world: &mut World2dCore<Self>,
        commands: &[Self::Command],
        handler: impl FnMut(&mut World2dCore<Self>, u32, &[u8]) -> Result<(), PhysicsError>,
    ) -> Result<(), PhysicsError>;
    fn diff(a: &World2dCore<Self>, b: &World2dCore<Self>) -> Option<WorldStateDiff2d>;
}

define_commands!(
    RecordedCommand2d,
    Vec2,
    Transform2,
    b"BC2D",
    read_vec2,
    write_vec2,
    apply_commands_2d,
    apply_commands_2d_with_custom,
    encode_commands_2d,
    decode_commands_2d,
    baryx_2d::diff_world_state_2d,
    CreateBody
);

#[cfg(feature = "f64-world")]
define_commands!(
    RecordedCommand2dF64,
    DVec2,
    WorldTransform2F64,
    b"BD2D",
    read_dvec2,
    write_dvec2,
    apply_commands_2d_f64,
    apply_commands_2d_f64_with_custom,
    encode_commands_2d_f64,
    decode_commands_2d_f64,
    baryx_2d::diff_world_state_2d_f64,
    CreateBodyLocal,
    CreateBody
);
