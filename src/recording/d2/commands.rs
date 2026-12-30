use super::super::wire;
use super::super::{
    MAX_COMMAND_BYTES_PER_FRAME, read_body_id, read_bool, read_joint_id, read_opt_f32,
    write_body_id, write_bool, write_joint_id, write_opt_f32,
};
use super::wire::{
    read_body_desc_2d as read_body, read_joint_desc_2d as read_joint, read_rot2 as read_rotation,
    read_shape_desc_2d as read_shape, read_tf2, read_vec2 as read_vector,
    write_body_desc_2d as write_body, write_joint_desc_2d as write_joint,
    write_rot2 as write_rotation, write_shape_desc_2d as write_shape, write_tf2,
    write_vec2 as write_vector,
};
#[cfg(feature = "f64-world")]
use super::wire::{read_dvec2, read_tf2_f64, write_dvec2, write_tf2_f64};
use alloc::vec::Vec;
use baryx_2d::{
    BodyDesc2d, BodyId, CustomConstraintRegistry2d, JointDesc2d as JointDesc, JointId,
    Rot2 as Rotation, ShapeDesc2d as ShapeDesc, Transform2, Vec2 as Vector, World2dCore, WorldPos2,
    WorldStateDiff2d,
};
#[cfg(feature = "f64-world")]
use baryx_2d::{DVec2, WorldTransform2F64};
use baryx_core::rollback::DigestMode;
use baryx_foundation::{
    binary::{BinaryLimits, BinaryReader, BinaryWriter},
    error::PhysicsError,
};

type Angular = f32;
fn read_angular(r: &mut BinaryReader<'_>) -> Result<f32, PhysicsError> {
    r.finite_f32()
}
fn write_angular(w: &mut BinaryWriter<'_>, v: f32) -> Result<(), PhysicsError> {
    w.finite_f32(v)
}

// Tag zero is origin-relative even in legacy BD2D archives. Only the double
// precision command set adds absolute creation at tag 18.
recording_ops! {
    [planar, #[derive(PartialEq)] RecordedCommand2d, World2dCore<Vector>, b"BC2D", BodyDesc2d, CreateBody,]
    point: Vector, read_vector, write_vector;
    transform: {
        /// New world transform.
        transform: Transform2 => read_tf2, write_tf2;
    }
    break_limits: set_joint_break_limits;
}
#[cfg(feature = "f64-world")]
recording_ops! {
    [planar, #[derive(PartialEq)] RecordedCommand2dF64, World2dCore<DVec2>, b"BD2D", BodyDesc2d, CreateBodyLocal,
        absolute CreateBody(DVec2, read_dvec2, write_dvec2),]
    point: DVec2, read_dvec2, write_dvec2;
    transform: {
        /// New world transform.
        transform: WorldTransform2F64 => read_tf2_f64, write_tf2_f64;
    }
    break_limits: set_joint_break_limits;
}

command_api!(
    RecordedCommand2d,
    World2dCore<Vector>,
    encode_commands_2d,
    decode_commands_2d,
    apply_commands_2d,
    apply_commands_2d_with_custom
);
#[cfg(feature = "f64-world")]
command_api!(
    RecordedCommand2dF64,
    World2dCore<DVec2>,
    encode_commands_2d_f64,
    decode_commands_2d_f64,
    apply_commands_2d_f64,
    apply_commands_2d_f64_with_custom
);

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
    fn diff(a: &World2dCore<Self>, b: &World2dCore<Self>) -> Option<WorldStateDiff2d<Self>>;
}

macro_rules! command_position {
    ($point:ty, $command:ident, $diff:path) => {
        impl CommandPosition2d for $point {
            type Command = $command;

            fn encode(commands: &[Self::Command], out: &mut Vec<u8>) -> Result<(), PhysicsError> {
                $command::encode(commands, out)
            }

            fn decode(bytes: &[u8], max_bytes: usize) -> Result<Vec<Self::Command>, PhysicsError> {
                $command::decode(bytes, max_bytes)
            }

            fn digest(world: &World2dCore<Self>) -> Result<[u8; 32], PhysicsError> {
                world.state_digest(DigestMode::ExactInternal)
            }

            fn keyframe(
                world: &World2dCore<Self>,
                out: &mut Vec<u8>,
                registry: &CustomConstraintRegistry2d,
            ) -> Result<(), PhysicsError> {
                world.encode_binary_state_with_registry(out, registry)
            }

            fn restore(
                world: &mut World2dCore<Self>,
                bytes: &[u8],
                registry: &CustomConstraintRegistry2d,
                limits: BinaryLimits,
            ) -> Result<(), PhysicsError> {
                world.decode_binary_state_with_registry_and_limits(bytes, registry, limits)
            }

            fn diff(
                a: &World2dCore<Self>,
                b: &World2dCore<Self>,
            ) -> Option<WorldStateDiff2d<Self>> {
                $diff(a, b)
            }

            fn run(
                world: &mut World2dCore<Self>,
                commands: &[Self::Command],
                handler: impl FnMut(&mut World2dCore<Self>, u32, &[u8]) -> Result<(), PhysicsError>,
            ) -> Result<(), PhysicsError> {
                $command::run(world, commands, handler)
            }
        }
    };
}
command_position!(Vector, RecordedCommand2d, baryx_2d::diff_world_state_2d);
#[cfg(feature = "f64-world")]
command_position!(
    DVec2,
    RecordedCommand2dF64,
    baryx_2d::diff_world_state_2d_f64
);
