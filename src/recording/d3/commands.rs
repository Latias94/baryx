use super::super::wire;
use super::super::{
    MAX_COMMAND_BYTES_PER_FRAME, read_body_id, read_bool, read_joint_id, read_opt_f32,
    write_body_id, write_bool, write_joint_id, write_opt_f32,
};
use super::wire::{
    is_f64_pos3, read_body_desc_3d as read_body, read_joint_desc_3d as read_joint, read_pos3,
    read_quat as read_rotation, read_shape_desc_3d as read_shape, read_vec3 as read_vector,
    read_vec3 as read_angular, write_body_desc_3d as write_body,
    write_joint_desc_3d as write_joint, write_pos3, write_quat as write_rotation,
    write_shape_desc_3d as write_shape, write_vec3 as write_vector, write_vec3 as write_angular,
};
use alloc::vec::Vec;
use baryx_3d::{
    BodyDesc3d, BodyId, JointDesc3d as JointDesc, JointId, Quat as Rotation,
    ShapeDesc3d as ShapeDesc, Vec3 as Vector, Vec3 as Angular, World3d, World3dCore, WorldPos3,
};
#[cfg(feature = "f64-world")]
use baryx_3d::{DVec3, World3dF64};
use baryx_foundation::error::PhysicsError;

const CMD3D_MAGIC: &[u8; 4] = b"BC3D";
const CMD3D_F64_MAGIC: &[u8; 4] = b"BD3D";

#[inline]
const fn cmd3d_magic<P: WorldPos3>() -> &'static [u8; 4] {
    if is_f64_pos3::<P>() {
        CMD3D_F64_MAGIC
    } else {
        CMD3D_MAGIC
    }
}

recording_ops! {
    [spatial, RecordedCommand3d<P: WorldPos3 = Vector>, World3dCore<P>,
        cmd3d_magic::<P>(), BodyDesc3d<P>, CreateBody,]
    point: P, read_pos3, write_pos3;
    transform: {
        /// New world position.
        position: P => read_pos3, write_pos3;
        /// New world orientation.
        rotation: Rotation => read_rotation, write_rotation;
    }
    break_limits: set_joint_break_limits;
}

/// Hybrid double-precision (`DVec3`) 3D recorded command alias.
#[cfg(feature = "f64-world")]
pub type RecordedCommand3dF64 = RecordedCommand3d<DVec3>;

command_api!(
    RecordedCommand3d,
    World3d,
    encode_commands_3d,
    decode_commands_3d,
    apply_commands_3d,
    apply_commands_3d_with_custom
);
#[cfg(feature = "f64-world")]
command_api!(
    RecordedCommand3dF64,
    World3dF64,
    encode_commands_3d_f64,
    decode_commands_3d_f64,
    apply_commands_3d_f64,
    apply_commands_3d_f64_with_custom
);

// ShapeDesc3d does not implement PartialEq. Compare geometry and all descriptor
// fields directly so equality does not allocate or depend on successful encoding.
fn shape_eq(a: &ShapeDesc, b: &ShapeDesc) -> bool {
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
        && a.enable_contact_hooks == b.enable_contact_hooks
        && a.user_data == b.user_data
}
