//! One v1 command manifest for both dimensions and both position precisions.
//! The two opcode columns are the historical 2D and 3D tags. Never infer them
//! from declaration order. Fields are listed in wire and world argument order.

macro_rules! opcode {
    (planar, $two:literal, $three:literal) => {
        $two
    };
    (spatial, $two:literal, $three:literal) => {
        $three
    };
}

// Shape descriptors in 3D need structural geometry comparisons. Ordinary
// variants compare borrowed fields, including positions without a WorldPos bound.
macro_rules! command_equality {
    ($command:ident; $($fields:tt)*) => {};
    ($command:ident<$p:ident>; $($variant:ident { $($field:ident),+ })+) => {
        impl<$p: PartialEq> PartialEq for $command<$p> {
            fn eq(&self, other: &Self) -> bool {
                match self {
                    Self::CreateBody { desc, shapes } => matches!(other,
                        Self::CreateBody { desc: d, shapes: s } if desc == d && shapes.len() == s.len()
                            && shapes.iter().zip(s).all(|(a, b)| shape_eq(a, b))),
                    Self::AttachShape { body_id, shape } => matches!(other,
                        Self::AttachShape { body_id: id, shape: s } if body_id == id && shape_eq(shape, s)),
                    $(Self::$variant { $($field),+ } => {
                        let lhs = ($($field,)+);
                        matches!(other, Self::$variant { $($field),+ } if lhs == ($($field,)+))
                    })+
                }
            }
        }
    };
}

macro_rules! write_field {
    (write_joint, $w:ident, $value:ident) => {
        write_joint($w, $value)
    };
    ($write:ident, $w:ident, $value:ident) => {
        $write($w, *$value)
    };
}

// The legacy hybrid local opcode stores an offset from the current solver origin.
macro_rules! create_recorded_body {
    (CreateBodyLocal, $world:ident, $desc:ident) => {
        $world.create_body_f64($world.origin().offset($desc.position), *$desc)
    };
    ($local:ident, $world:ident, $desc:ident) => {
        $world.create_body(*$desc)
    };
}
macro_rules! define_recording_ops {
    (
        $dim:ident, $(#[$derive:meta])* $command:ident $(<$p:ident: $bound:ident = $default:ty>)?,
        $world:ty, $magic:expr, $body:ty, $local:ident,
        $(absolute $absolute:ident ($point:ty, $read_point:ident, $write_point:ident),)?
        create: $create:literal, absolute: $absolute_tag:literal, attach: $attach:literal, custom: $custom:literal;
        $(
            $(#[$doc:meta])* $two:literal / $three:literal $variant:ident => $method:ident {
                $($(#[$field_doc:meta])* $field:ident: $ty:ty => $read:ident, $write:ident;)+
            }
        )+
    ) => {
        /// Deterministic host mutation recorded per simulation tick in `BARYXREC` v1.
        #[derive(Clone, Debug)]
        $(#[$derive])*
        pub enum $command $(<$p = $default>)? {
            /// Create a body and attach shapes in order.
            $local {
                /// Body properties. In 2D the position is relative to the current origin.
                desc: $body,
                /// Shapes in attachment order.
                shapes: Vec<ShapeDesc>,
            },
            $(
            /// Create a body at an absolute double-precision world position.
            $absolute {
                /// Authoritative world position.
                position: $point,
                /// Body properties, ignoring the local position.
                desc: $body,
                /// Shapes in attachment order.
                shapes: Vec<ShapeDesc>,
            },)?
            /// Attach a shape to a live body.
            AttachShape {
                /// Target body handle.
                body_id: BodyId,
                /// Shape descriptor.
                shape: ShapeDesc,
            },
            $($(#[$doc])* $variant { $($(#[$field_doc])* $field: $ty,)+ },)+
            /// Forward an opaque command to the host's custom handler.
            Custom {
                /// Application-defined command tag.
                tag: u32,
                /// Deterministic payload bytes.
                payload: Vec<u8>,
            },
        }

        command_equality!($command $(<$p>)?; $($variant { $($field),+ })+ Custom { tag, payload });

        impl $(<$p: $bound>)? $command $(<$p>)? {
            pub(super) fn encode(commands: &[Self], out: &mut Vec<u8>) -> Result<(), PhysicsError> {
                wire::write_commands($magic, commands, out, |w, cmd| {
                    match cmd {
                        Self::$local { desc, shapes } => {
                            w.u8($create)?;
                            wire::write_creation(w, desc, shapes, write_body, write_shape)
                        }
                        $(Self::$absolute { position, desc, shapes } => {
                            w.u8($absolute_tag)?;
                            $write_point(w, *position)?;
                            wire::write_creation(w, desc, shapes, write_body, write_shape)
                        })?
                        Self::AttachShape { body_id, shape } => {
                            w.u8($attach)?;
                            write_body_id(w, *body_id)?;
                            write_shape(w, shape)
                        }
                        $(Self::$variant { $($field),+ } => {
                            w.u8(opcode!($dim, $two, $three))?;
                            $(write_field!($write, w, $field)?;)+
                            Ok(())
                        })+
                        Self::Custom { tag, payload } => {
                            w.u8($custom)?;
                            wire::write_custom(w, *tag, payload)
                        }
                    }
                })
            }

            pub(super) fn decode(bytes: &[u8], max_bytes: usize) -> Result<Vec<Self>, PhysicsError> {
                wire::read_commands($magic, bytes, max_bytes, |r| {
                    Ok(match r.u8()? {
                        $create => {
                            let (desc, shapes) = wire::read_creation(r, read_body, read_shape)?;
                            Self::$local { desc, shapes }
                        }
                        $($absolute_tag => {
                            let position = $read_point(r)?;
                            let (desc, shapes) = wire::read_creation(r, read_body, read_shape)?;
                            Self::$absolute { position, desc, shapes }
                        })?
                        $attach => Self::AttachShape { body_id: read_body_id(r)?, shape: read_shape(r)? },
                        $(opcode!($dim, $two, $three) => Self::$variant { $($field: $read(r)?,)+ },)+
                        $custom => {
                            let (tag, payload) = wire::read_custom(r)?;
                            Self::Custom { tag, payload }
                        }
                        _ => return Err(PhysicsError::BinaryMalformed),
                    })
                })
            }

            // The batch, recording step or seek owns the surrounding transaction.
            pub(super) fn run(
                world: &mut $world,
                commands: &[Self],
                mut handler: impl FnMut(&mut $world, u32, &[u8]) -> Result<(), PhysicsError>,
            ) -> Result<(), PhysicsError> {
                for cmd in commands {
                    match cmd {
                        Self::$local { desc, shapes } => {
                            let id = create_recorded_body!($local, world, desc)?;
                            for shape in shapes { world.attach_shape(id, shape.clone())?; }
                        }
                        $(Self::$absolute { position, desc, shapes } => {
                            let id = world.create_body_f64(*position, *desc)?;
                            for shape in shapes { world.attach_shape(id, shape.clone())?; }
                        })?
                        Self::AttachShape { body_id, shape } => {
                            world.attach_shape(*body_id, shape.clone())?;
                        }
                        $(Self::$variant { $($field),+ } => { world.$method($(*$field),+)?; })+
                        Self::Custom { tag, payload } => handler(world, *tag, payload)?,
                    }
                }
                Ok(())
            }
        }
    };
}

macro_rules! recording_ops {
    (
        [$($binding:tt)*]
        point: $point:ty, $read_point:ident, $write_point:ident;
        transform: { $($transform:tt)* }
        break_limits: $limits:ident;
    ) => {
        define_recording_ops! {
            $($binding)*
            // Variable-length payloads use the bounded creation and custom codecs.
            create: 0, absolute: 18, attach: 1, custom: 16;
            /// Destroy a rigid body and its attached shapes and joints.
            2 / 2 DestroyBody => destroy_body {
                /// Target body handle.
                body_id: BodyId => read_body_id, write_body_id;
            }
            /// Teleport a body to an exact world pose.
            3 / 3 SetTransform => set_body_transform {
                /// Target body handle.
                body_id: BodyId => read_body_id, write_body_id;
                $($transform)*
            }
            /// Prescribe the next kinematic target pose.
            4 / 4 SetKinematicTarget => set_kinematic_target {
                /// Target kinematic body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// Target world position.
                position: $point => $read_point, $write_point;
                /// Target orientation.
                rotation: Rotation => read_rotation, write_rotation;
            }
            /// Replace linear and angular velocities atomically.
            5 / 5 SetVelocity => set_body_velocity {
                /// Target body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// Linear velocity (m/s).
                linear: Vector => read_vector, write_vector;
                /// Angular velocity (rad/s).
                angular: Angular => read_angular, write_angular;
            }
            /// Sleep or wake a dynamic body's connected component.
            6 / 6 SetSleeping => set_body_sleeping {
                /// Target body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// True to put the island to sleep, false to wake.
                sleeping: bool => read_bool, write_bool;
            }
            /// Wake a body.
            7 / 7 WakeBody => wake_body {
                /// Target body handle.
                body_id: BodyId => read_body_id, write_body_id;
            }
            /// Add a center-of-mass force for one tick.
            8 / 8 ApplyForce => apply_force {
                /// Target dynamic body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// Force in newtons.
                force: Vector => read_vector, write_vector;
            }
            /// Apply a force at a world-space point for one tick.
            17 / 9 ApplyForceAtPoint => apply_force_at_point {
                /// Target dynamic body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// Force in newtons.
                force: Vector => read_vector, write_vector;
                /// Application point in world coordinates.
                point: $point => $read_point, $write_point;
            }
            /// Apply a center-of-mass linear impulse.
            9 / 10 ApplyImpulse => apply_impulse {
                /// Target dynamic body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// Linear impulse in N·s.
                impulse: Vector => read_vector, write_vector;
            }
            /// Apply a linear impulse at a world-space point.
            10 / 11 ApplyImpulseAtPoint => apply_impulse_at_point {
                /// Target dynamic body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// Linear impulse in N·s.
                impulse: Vector => read_vector, write_vector;
                /// Application point in world coordinates.
                point: $point => $read_point, $write_point;
            }
            /// Add a torque for one tick.
            11 / 12 ApplyTorque => apply_torque {
                /// Target dynamic body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// Torque in N·m.
                torque: Angular => read_angular, write_angular;
            }
            /// Apply an angular impulse.
            12 / 13 ApplyAngularImpulse => apply_angular_impulse {
                /// Target dynamic body handle.
                body_id: BodyId => read_body_id, write_body_id;
                /// Angular impulse in N·m·s.
                impulse: Angular => read_angular, write_angular;
            }
            /// Create a joint with optional break thresholds.
            13 / 14 CreateJoint => create_joint {
                /// Joint descriptor.
                desc: JointDesc => read_joint, write_joint;
            }
            /// Destroy a live joint.
            14 / 15 DestroyJoint => destroy_joint {
                /// Target joint handle.
                joint_id: JointId => read_joint_id, write_joint_id;
            }
            /// Update optional force and torque break thresholds on a live joint.
            15 / 17 SetJointBreakLimits => $limits {
                /// Target joint handle.
                joint_id: JointId => read_joint_id, write_joint_id;
                /// Maximum reaction force in newtons.
                force: Option<f32> => read_opt_f32, write_opt_f32;
                /// Maximum reaction torque in N·m.
                torque: Option<f32> => read_opt_f32, write_opt_f32;
            }
        }
    };
}

macro_rules! command_api {
    ($command:ty, $world:ty, $encode:ident, $decode:ident, $apply:ident, $custom:ident) => {
        /// Encodes canonical v1 commands. Invalid values or exceeded limits leave the output intact.
        pub fn $encode(commands: &[$command], out: &mut Vec<u8>) -> Result<(), PhysicsError> {
            <$command>::encode(commands, out)
        }

        /// Decodes a bounded v1 command stream, rejecting unknown tags and trailing bytes.
        pub fn $decode(bytes: &[u8]) -> Result<Vec<$command>, PhysicsError> {
            <$command>::decode(bytes, MAX_COMMAND_BYTES_PER_FRAME)
        }

        /// Applies a batch atomically, ignoring host-defined commands.
        pub fn $apply(world: &mut $world, commands: &[$command]) -> Result<(), PhysicsError> {
            $custom(world, commands, |_, _, _| Ok(()))
        }

        /// Applies a batch and invokes the custom handler in command order.
        /// The first error rolls the world back to its exact pre-batch state.
        pub fn $custom<F>(
            world: &mut $world,
            commands: &[$command],
            custom_handler: F,
        ) -> Result<(), PhysicsError>
        where
            F: FnMut(&mut $world, u32, &[u8]) -> Result<(), PhysicsError>,
        {
            if commands.is_empty() {
                return Ok(());
            }
            world
                .try_sync_transaction(|world| <$command>::run(world, commands, custom_handler))
                .map_err(crate::TransactionError::into_error)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use baryx_foundation::id::{BodyId, JointId};

    // Assemble the v1 bytes independently of the command codecs. The force and
    // impulse tags diverge between dimensions, and only positions widen.
    macro_rules! check_stream {
        ($command:ident, $encode:ident, $decode:ident, $magic:literal,
         $vector:ident, $point:ident, $scalar:ty, $dim:literal, $force:literal, $impulse:literal, $limits:literal) => {{
            let body_id = BodyId::from_raw(3, 4);
            let commands = [
                $command::ApplyForceAtPoint {
                    body_id,
                    force: $vector::X,
                    point: $point::Y,
                },
                $command::ApplyImpulse {
                    body_id,
                    impulse: $vector::X,
                },
                $command::SetJointBreakLimits {
                    joint_id: JointId::from_raw(5, 6),
                    force: None,
                    torque: Some(2.),
                },
                $command::Custom {
                    tag: 42,
                    payload: alloc::vec![9, 8],
                },
            ];
            let mut expected = $magic.to_vec();
            expected.extend([1, 4, 0, 0, 0]);
            for tag in [$force, $impulse] {
                expected.extend([tag, 3, 0, 0, 0, 4, 0, 0, 0]);
                expected.extend(1f32.to_le_bytes());
                expected.extend([0; 4 * ($dim - 1)]);
                if tag == $force {
                    let mut position = [0 as $scalar; $dim];
                    position[1] = 1.;
                    for component in position {
                        expected.extend(component.to_le_bytes());
                    }
                }
            }
            expected.extend([$limits, 5, 0, 0, 0, 6, 0, 0, 0, 0, 1]);
            expected.extend(2f32.to_le_bytes());
            expected.extend([16, 42, 0, 0, 0, 2, 0, 0, 0, 9, 8]);
            let mut bytes = Vec::new();
            $encode(&commands, &mut bytes).unwrap();
            assert_eq!(bytes, expected);
            assert_eq!($decode(&expected).unwrap(), commands);
            expected[9] = 255;
            assert_eq!($decode(&expected), Err(PhysicsError::BinaryMalformed));
        }};
    }

    #[cfg(feature = "2d")]
    #[test]
    fn planar_command_tags_and_position_width_match_v1() {
        use baryx_2d::Vec2;
        check_stream!(
            RecordedCommand2d,
            encode_commands_2d,
            decode_commands_2d,
            b"BC2D",
            Vec2,
            Vec2,
            f32,
            2,
            17,
            9,
            15
        );
        #[cfg(feature = "f64-world")]
        {
            use baryx_2d::DVec2;
            check_stream!(
                RecordedCommand2dF64,
                encode_commands_2d_f64,
                decode_commands_2d_f64,
                b"BD2D",
                Vec2,
                DVec2,
                f64,
                2,
                17,
                9,
                15
            );
        }
    }

    #[cfg(feature = "3d")]
    #[test]
    fn spatial_command_tags_and_position_width_match_v1() {
        use baryx_3d::Vec3;
        check_stream!(
            RecordedCommand3d,
            encode_commands_3d,
            decode_commands_3d,
            b"BC3D",
            Vec3,
            Vec3,
            f32,
            3,
            9,
            10,
            17
        );
        #[cfg(feature = "f64-world")]
        {
            use baryx_3d::DVec3;
            check_stream!(
                RecordedCommand3dF64,
                encode_commands_3d_f64,
                decode_commands_3d_f64,
                b"BD3D",
                Vec3,
                DVec3,
                f64,
                3,
                9,
                10,
                17
            );
        }
    }

    #[cfg(all(feature = "2d", feature = "f64-world"))]
    #[test]
    fn double_precision_creation_preserves_origin_relative_and_absolute_tags() {
        use RecordedCommand2dF64::{CreateBody, CreateBodyLocal};
        let mut bytes = b"BD2D\x01\x02\0\0\0".to_vec();
        // Static body, identity rotation, zero motion and no attached shapes.
        let mut creation = [0; 55];
        creation[9..13].copy_from_slice(&1f32.to_le_bytes());
        bytes.push(0);
        bytes.extend(creation);
        bytes.push(18);
        bytes.extend(100_000_000.125f64.to_le_bytes());
        bytes.extend((-2f64).to_le_bytes());
        bytes.extend(creation);
        let commands = decode_commands_2d_f64(&bytes).unwrap();
        assert!(
            matches!(commands.as_slice(), [CreateBodyLocal { .. }, CreateBody { position, .. }]
            if *position == baryx_2d::DVec2::new(100_000_000.125, -2.))
        );
        let mut encoded = Vec::new();
        encode_commands_2d_f64(&commands, &mut encoded).unwrap();
        assert_eq!(encoded, bytes);
    }
}
