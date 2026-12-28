use baryx::recording::{ulp_distance_f32, ulp_distance_f64};
use baryx_2d::{
    BodyId as BodyId2d, Shape2d, ShapeDesc2d, ShapeId as ShapeId2d, World2d, WorldStateDiff2d,
};
use baryx_3d::{
    BodyId as BodyId3d, Shape3d, ShapeDesc3d, ShapeId as ShapeId3d, World3d, WorldStateDiff3d,
};
use std::fmt::Write as _;

pub(super) fn canonical_f32_bits(v: f32) -> u32 {
    (if v == 0.0 { 0.0 } else { v }).to_bits()
}

fn shape_desc_differs_3d(da: &ShapeDesc3d, db: &ShapeDesc3d) -> bool {
    da.local_transform != db.local_transform
        || da.friction.to_bits() != db.friction.to_bits()
        || da.restitution.to_bits() != db.restitution.to_bits()
        || da.density.to_bits() != db.density.to_bits()
        || da.is_sensor != db.is_sensor
        || da.filter != db.filter
        || shape3d_geom_differs(&da.shape, &db.shape)
}

fn shape3d_geom_differs(a: &Shape3d, b: &Shape3d) -> bool {
    match (a, b) {
        (Shape3d::Sphere(x), Shape3d::Sphere(y)) => {
            x.center != y.center || x.radius.to_bits() != y.radius.to_bits()
        }
        (Shape3d::Box(x), Shape3d::Box(y)) => x.half_extents != y.half_extents,
        (Shape3d::Capsule(x), Shape3d::Capsule(y)) => {
            x.a != y.a || x.b != y.b || x.radius.to_bits() != y.radius.to_bits()
        }
        (Shape3d::Cylinder(x), Shape3d::Cylinder(y)) => {
            x.half_height.to_bits() != y.half_height.to_bits()
                || x.radius.to_bits() != y.radius.to_bits()
        }
        _ => {
            a.compute_aabb(baryx_3d::Transform3::IDENTITY)
                != b.compute_aabb(baryx_3d::Transform3::IDENTITY)
        }
    }
}

fn shape_desc_differs_2d(da: &ShapeDesc2d, db: &ShapeDesc2d) -> bool {
    da.local_transform != db.local_transform
        || da.friction.to_bits() != db.friction.to_bits()
        || da.restitution.to_bits() != db.restitution.to_bits()
        || da.density.to_bits() != db.density.to_bits()
        || da.is_sensor != db.is_sensor
        || da.filter != db.filter
        || shape2d_geom_differs(&da.shape, &db.shape)
}

fn shape2d_geom_differs(a: &Shape2d, b: &Shape2d) -> bool {
    match (a, b) {
        (Shape2d::Circle(x), Shape2d::Circle(y)) => {
            x.center != y.center || x.radius.to_bits() != y.radius.to_bits()
        }
        (Shape2d::Box(x), Shape2d::Box(y)) => x.half_extents != y.half_extents,
        (Shape2d::Capsule(x), Shape2d::Capsule(y)) => {
            x.a != y.a || x.b != y.b || x.radius.to_bits() != y.radius.to_bits()
        }
        (Shape2d::Segment(x), Shape2d::Segment(y)) => x.a != y.a || x.b != y.b,
        (Shape2d::Polygon(x), Shape2d::Polygon(y)) => {
            x.count != y.count
                || x.radius.to_bits() != y.radius.to_bits()
                || x.vertices[..x.count as usize] != y.vertices[..y.count as usize]
        }
        _ => {
            a.compute_aabb(baryx_2d::Transform2::IDENTITY)
                != b.compute_aabb(baryx_2d::Transform2::IDENTITY)
        }
    }
}

fn body_diverges_3d(wa: &World3d, wb: &World3d, id: BodyId3d, shape_diff: bool) -> (bool, f32) {
    match (wa.body_transform(id), wb.body_transform(id)) {
        (Some(pa), Some(pb)) => {
            let dp = (pb.p - pa.p).length();
            let pos_diff = pa.p.x.to_bits() != pb.p.x.to_bits()
                || pa.p.y.to_bits() != pb.p.y.to_bits()
                || pa.p.z.to_bits() != pb.p.z.to_bits();
            let rot_diff = pa.q.x.to_bits() != pb.q.x.to_bits()
                || pa.q.y.to_bits() != pb.q.y.to_bits()
                || pa.q.z.to_bits() != pb.q.z.to_bits()
                || pa.q.w.to_bits() != pb.q.w.to_bits();
            let vel_diff = wa.body_velocity(id) != wb.body_velocity(id);
            (pos_diff || rot_diff || vel_diff || shape_diff, dp)
        }
        _ => (true, 0.0),
    }
}

fn body_diverges_2d(wa: &World2d, wb: &World2d, id: BodyId2d, shape_diff: bool) -> (bool, f32) {
    match (wa.body_transform(id), wb.body_transform(id)) {
        (Some(pa), Some(pb)) => {
            let dp = (pb.p - pa.p).length();
            let pos_diff =
                pa.p.x.to_bits() != pb.p.x.to_bits() || pa.p.y.to_bits() != pb.p.y.to_bits();
            let rot_diff = pa.q.cos.to_bits() != pb.q.cos.to_bits()
                || pa.q.sin.to_bits() != pb.q.sin.to_bits();
            let vel_diff = wa.body_velocity(id) != wb.body_velocity(id);
            (pos_diff || rot_diff || vel_diff || shape_diff, dp)
        }
        _ => (true, 0.0),
    }
}

#[derive(Default)]
pub(super) struct BodyDifferences {
    pub(super) count: u32,
    pub(super) max_distance: f32,
    peer_b: Vec<bool>,
}

impl BodyDifferences {
    pub(super) fn peer_b_differs(&self, index: usize) -> bool {
        self.peer_b.get(index).copied().unwrap_or_default()
    }

    fn record(&mut self, distance: f32) {
        self.count += 1;
        if distance.is_finite() {
            self.max_distance = verim::math::max_f32(self.max_distance, distance);
        }
    }
}

fn slot<T: Default>(slots: &mut Vec<T>, index: usize) -> &mut T {
    if slots.len() <= index {
        slots.resize_with(index + 1, T::default);
    }
    &mut slots[index]
}

// Index by shape slot and compare full handles, including their generations.
// A changed owner marks both bodies. Only peer B needs a per-body overlay index.
macro_rules! compare_bodies {
    ($name:ident, $world:ty, $shape_id:ty, $body_id:ty, $desc:ty, $shape_diff:ident, $body_diff:ident) => {
        pub(super) fn $name(a: &$world, b: &$world) -> BodyDifferences {
            let mut shapes: Vec<Option<($shape_id, $body_id, $desc)>> = Vec::new();
            a.visit_shapes(|id, owner, desc| {
                *slot(&mut shapes, id.index as usize) = Some((id, owner, desc.clone()));
            });
            let mut changed = Vec::new();
            b.visit_shapes(|id, owner, desc| {
                if let Some((old_id, old_owner, old_desc)) =
                    shapes.get_mut(id.index as usize).and_then(Option::take)
                {
                    if old_id == id && old_owner == owner && !$shape_diff(&old_desc, desc) {
                        return;
                    }
                    *slot(&mut changed, old_owner.index as usize) = true;
                }
                *slot(&mut changed, owner.index as usize) = true;
            });
            for (_, owner, _) in shapes.into_iter().flatten() {
                *slot(&mut changed, owner.index as usize) = true;
            }
            let mut result = BodyDifferences::default();
            b.visit_bodies(|id, _| {
                let index = id.index as usize;
                let shape_diff = changed.get(index).copied().unwrap_or_default();
                let (differs, distance) = $body_diff(a, b, id, shape_diff);
                if differs {
                    *slot(&mut result.peer_b, index) = true;
                    result.record(distance);
                }
            });
            a.visit_bodies(|id, _| {
                if b.body_transform(id).is_none() {
                    result.record(0.0);
                }
            });
            result
        }
    };
}

compare_bodies!(
    compare_bodies_2d,
    World2d,
    ShapeId2d,
    BodyId2d,
    ShapeDesc2d,
    shape_desc_differs_2d,
    body_diverges_2d
);
compare_bodies!(
    compare_bodies_3d,
    World3d,
    ShapeId3d,
    BodyId3d,
    ShapeDesc3d,
    shape_desc_differs_3d,
    body_diverges_3d
);

#[derive(Clone, Copy)]
enum FieldValueKind {
    F32,
    F64,
    U64,
    Int,
}

fn classify_diff_field(field: &str, is_2d: bool) -> FieldValueKind {
    if is_2d && field == "sleep_drift.com" {
        return FieldValueKind::U64;
    }
    match field {
        "origin.x"
        | "origin.y"
        | "origin.z"
        | "world_position.x"
        | "world_position.y"
        | "prev_world_position.x"
        | "prev_world_position.y"
        | "target.world.x"
        | "target.world.y"
        | "target.p.x"
        | "target.p.y"
        | "target.p.z"
        | "pulley.ground_anchor_a.x"
        | "pulley.ground_anchor_a.y"
        | "pulley.ground_anchor_a.z"
        | "pulley.ground_anchor_b.x"
        | "pulley.ground_anchor_b.y"
        | "pulley.ground_anchor_b.z" => FieldValueKind::F64,
        "ExactInternal"
        | "exact_internal[0]"
        | "exact_internal[1]"
        | "exact_internal[2]"
        | "exact_internal[3]"
        | "UserConstraint2d"
        | "queued_edits"
        | "latches_and_passages"
        | "compounds"
        | "islands"
        | "id_pools"
        | "pending_ends"
        | "user_data"
        | "body_a"
        | "body_b"
        | "body_id"
        | "owner"
        | "target.id"
        | "path.path_id"
        | "collider.id"
        | "compound.body"
        | "compound.shape"
        | "shape.geometry"
        | "island_root"
        | "sleep_drift.axis"
        | "sensors.prev.sensor_shape"
        | "sensors.prev.visitor_shape"
        | "sensors.prev.sensor_body"
        | "sensors.prev.visitor_body" => FieldValueKind::U64,
        "awake"
        | "sleeping"
        | "disabled"
        | "quarantined"
        | "pending_wake"
        | "body_type"
        | "flags"
        | "locked_axes"
        | "set_index"
        | "local_index"
        | "sleep_next"
        | "teleported"
        | "first_shape"
        | "non_colliding_joint_count"
        | "apply_gyroscopic_force"
        | "enhanced_internal_edge_removal"
        | "shape_count"
        | "link_count"
        | "point_count"
        | "manifold_count"
        | "polygon.count"
        | "point.feature_id"
        | "point.subshape_a"
        | "point.subshape_b"
        | "touching"
        | "was_touching"
        | "has_manifold"
        | "sensor_is_b"
        | "is_sensor"
        | "enable_hit_events"
        | "enable_limit"
        | "enable_motor"
        | "collide_connected"
        | "one_way"
        | "attached_at"
        | "next_body_shape"
        | "friction_combine_rule"
        | "restitution_combine_rule"
        | "spring.present"
        | "spring.max_effort_present"
        | "material_id"
        | "material_a"
        | "material_b"
        | "bounced"
        | "steps"
        | "iters"
        | "target"
        | "targets.len"
        | "sensors.prev.len"
        | "sensors.prev.entered"
        | "kind"
        | "shape.kind"
        | "filter.memberships"
        | "filter.filters"
        | "collider.link"
        | "compound.epoch"
        | "compound.generation"
        | "compound.ordinal"
        | "compound.slots"
        | "compounds.len"
        | "generic6dof.axis"
        | "pulley.allow_slack"
        | "swing_twist.has_motor"
        | "extra_substeps"
        | "extra_solver_iterations"
        | "path.rotation_mode"
        | "path.motor.kind"
        | "material"
        | "articulation"
        | "config.substeps"
        | "config.extra_substeps"
        | "config.extra_solver_iterations"
        | "config.enable_sleeping"
        | "config.enable_warm_starting"
        | "config.enable_dynamic_ccd"
        | "config.enable_restitution_propagation"
        | "config.restitution_iterations"
        | "config.min_parallel_color_constraints" => FieldValueKind::Int,
        _ => FieldValueKind::F32,
    }
}

fn format_typed_bits(
    field: &str,
    is_2d: bool,
    a_bits: u64,
    b_bits: u64,
    a_bits_s: &mut String,
    b_bits_s: &mut String,
    ulp_s: &mut String,
) {
    match classify_diff_field(field, is_2d) {
        FieldValueKind::F64 => {
            let _ = write!(a_bits_s, "0x{a_bits:016x}");
            let _ = write!(b_bits_s, "0x{b_bits:016x}");
            if let Some(u) = ulp_distance_f64(a_bits, b_bits) {
                *ulp_s = u.to_string();
            }
        }
        FieldValueKind::U64 => {
            let _ = write!(a_bits_s, "0x{a_bits:016x}");
            let _ = write!(b_bits_s, "0x{b_bits:016x}");
        }
        FieldValueKind::Int => {
            if a_bits > u32::MAX as u64 || b_bits > u32::MAX as u64 {
                let _ = write!(a_bits_s, "0x{a_bits:016x}");
                let _ = write!(b_bits_s, "0x{b_bits:016x}");
            } else {
                let _ = write!(a_bits_s, "{a_bits}");
                let _ = write!(b_bits_s, "{b_bits}");
            }
        }
        FieldValueKind::F32 => {
            // Safety guard: never truncate a 64-bit value if upper 32 bits are nonzero.
            if a_bits > u32::MAX as u64 || b_bits > u32::MAX as u64 {
                let _ = write!(a_bits_s, "0x{a_bits:016x}");
                let _ = write!(b_bits_s, "0x{b_bits:016x}");
            } else {
                let a32 = a_bits as u32;
                let b32 = b_bits as u32;
                let _ = write!(a_bits_s, "0x{a32:08x}");
                let _ = write!(b_bits_s, "0x{b32:08x}");
                if let Some(u) = ulp_distance_f32(a32, b32) {
                    *ulp_s = u.to_string();
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn format_diff_3d(
    d: WorldStateDiff3d,
    primary_body: &mut Option<u64>,
    kind: &mut &'static str,
    target: &mut String,
    field: &mut String,
    a_bits_s: &mut String,
    b_bits_s: &mut String,
    ulp_s: &mut String,
) {
    match d {
        WorldStateDiff3d::StepIndex { a, b } => {
            *kind = "StepIndex";
            target.push_str("World");
            field.push_str("step_index");
            let _ = write!(a_bits_s, "{a}");
            let _ = write!(b_bits_s, "{b}");
        }
        WorldStateDiff3d::GlobalField {
            field: f,
            a_bits,
            b_bits,
        } => {
            *kind = "GlobalField";
            target.push_str("World");
            field.push_str(f);
            format_typed_bits(f, false, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff3d::BodyPosition {
            id,
            field: f,
            a_bits,
            b_bits,
            ..
        } => {
            *primary_body = Some(id.raw());
            *kind = "BodyPosition";
            let _ = write!(target, "Body({}:{})", id.index, id.generation);
            field.push_str(f);
            format_typed_bits(f, false, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff3d::BodyField {
            id,
            field: f,
            a_bits,
            b_bits,
        } => {
            *primary_body = Some(id.raw());
            *kind = "BodyField";
            let _ = write!(target, "Body({}:{})", id.index, id.generation);
            field.push_str(f);
            format_typed_bits(f, false, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff3d::ShapeField {
            id,
            field: f,
            a_bits,
            b_bits,
        } => {
            *kind = "ShapeField";
            let _ = write!(target, "Shape({}:{})", id.index, id.generation);
            field.push_str(f);
            format_typed_bits(f, false, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff3d::JointField {
            id,
            field: f,
            a_bits,
            b_bits,
        } => {
            *kind = "JointField";
            let _ = write!(target, "Joint({}:{})", id.index, id.generation);
            field.push_str(f);
            format_typed_bits(f, false, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff3d::ContactField {
            shapes,
            field: f,
            a_bits,
            b_bits,
        } => {
            *kind = "ContactField";
            let _ = write!(
                target,
                "Contact({}:{}, {}:{})",
                shapes[0].index, shapes[0].generation, shapes[1].index, shapes[1].generation
            );
            field.push_str(f);
            format_typed_bits(f, false, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff3d::BodyCount { a, b } => {
            *kind = "BodyCount";
            target.push_str("World");
            field.push_str("body_count");
            let _ = write!(a_bits_s, "{a}");
            let _ = write!(b_bits_s, "{b}");
        }
        other => {
            *kind = "WorldDiff";
            let _ = write!(target, "{other:?}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn format_diff_2d(
    d: WorldStateDiff2d,
    primary_body: &mut Option<u64>,
    kind: &mut &'static str,
    target: &mut String,
    field: &mut String,
    a_bits_s: &mut String,
    b_bits_s: &mut String,
    ulp_s: &mut String,
) {
    match d {
        WorldStateDiff2d::StepIndex { a, b } => {
            *kind = "StepIndex";
            target.push_str("World");
            field.push_str("step_index");
            let _ = write!(a_bits_s, "{a}");
            let _ = write!(b_bits_s, "{b}");
        }
        WorldStateDiff2d::GlobalField {
            field: f,
            a_bits,
            b_bits,
        } => {
            *kind = "GlobalField";
            target.push_str("World");
            field.push_str(f);
            format_typed_bits(f, true, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff2d::BodyField {
            id,
            field: f,
            a_bits,
            b_bits,
        } => {
            *primary_body = Some(id.raw());
            *kind = "BodyField";
            let _ = write!(target, "Body({}:{})", id.index, id.generation);
            field.push_str(f);
            format_typed_bits(f, true, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff2d::ShapeField {
            id,
            field: f,
            a_bits,
            b_bits,
        } => {
            *kind = "ShapeField";
            let _ = write!(target, "Shape({}:{})", id.index, id.generation);
            field.push_str(f);
            format_typed_bits(f, true, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff2d::JointField {
            id,
            field: f,
            a_bits,
            b_bits,
        } => {
            *kind = "JointField";
            let _ = write!(target, "Joint({}:{})", id.index, id.generation);
            field.push_str(f);
            format_typed_bits(f, true, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff2d::ContactField {
            shapes,
            field: f,
            a_bits,
            b_bits,
        } => {
            *kind = "ContactField";
            let _ = write!(
                target,
                "Contact({}:{}, {}:{})",
                shapes[0].index, shapes[0].generation, shapes[1].index, shapes[1].generation
            );
            field.push_str(f);
            format_typed_bits(f, true, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
        }
        WorldStateDiff2d::BodyCount { a, b } => {
            *kind = "BodyCount";
            target.push_str("World");
            field.push_str("body_count");
            let _ = write!(a_bits_s, "{a}");
            let _ = write!(b_bits_s, "{b}");
        }
        other => {
            *kind = "WorldDiff";
            let _ = write!(target, "{other:?}");
        }
    }
}

pub(super) fn hex32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

pub(super) fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt_dim(field: &str, is_2d: bool, a: u64, b: u64) -> (String, String, String) {
        let mut a_s = String::new();
        let mut b_s = String::new();
        let mut ulp_s = String::new();
        format_typed_bits(field, is_2d, a, b, &mut a_s, &mut b_s, &mut ulp_s);
        (a_s, b_s, ulp_s)
    }

    fn fmt(field: &str, a: u64, b: u64) -> (String, String, String) {
        fmt_dim(field, false, a, b)
    }

    #[test]
    fn sleep_drift_com_distinguishes_2d_packed_u64_from_3d_scalar_f32() {
        let a = 1.0_f32.to_bits() as u64;
        let b = (1.0_f32.to_bits() + 2) as u64;
        let (a2, b2, ulp2) = fmt_dim("sleep_drift.com", true, a, b);
        assert_eq!(a2, format!("0x{a:016x}"));
        assert_eq!(b2, format!("0x{b:016x}"));
        assert_eq!(ulp2, "");
        let (a3, b3, ulp3) = fmt_dim("sleep_drift.com", false, a, b);
        assert_eq!(a3, format!("0x{a:08x}"));
        assert_eq!(b3, format!("0x{b:08x}"));
        assert_eq!(ulp3, "2");
    }

    #[test]
    fn emitted_int_u64_f64_fields_format_without_spurious_f32_ulp() {
        for int_field in [
            "config.enable_sleeping",
            "config.extra_substeps",
            "config.extra_solver_iterations",
            "config.enable_restitution_propagation",
            "config.restitution_iterations",
            "local_index",
            "sleep_next",
            "teleported",
            "first_shape",
            "non_colliding_joint_count",
            "spring.present",
            "target",
            "apply_gyroscopic_force",
            "enhanced_internal_edge_removal",
            "material_id",
            "extra_substeps",
            "extra_solver_iterations",
            "path.rotation_mode",
            "path.motor.kind",
            "point.subshape_a",
            "point.subshape_b",
        ] {
            let (a, b, ulp) = fmt(int_field, 0, 1);
            assert_eq!((a.as_str(), b.as_str(), ulp.as_str()), ("0", "1", ""), "{int_field}");
        }

        for u64_field in [
            "sensors.prev.sensor_shape",
            "sensors.prev.visitor_shape",
            "sensors.prev.sensor_body",
            "sensors.prev.visitor_body",
            "exact_internal[0]",
            "exact_internal[3]",
            "id_pools",
            "sleep_drift.axis",
        ] {
            let (a, b, ulp) = fmt(u64_field, 0, 1);
            assert_eq!(
                (a.as_str(), b.as_str(), ulp.as_str()),
                ("0x0000000000000000", "0x0000000000000001", ""),
                "{u64_field}"
            );
        }

        for f64_field in ["prev_world_position.x", "prev_world_position.y", "target.p.z"] {
            let a = 1.0_f64.to_bits();
            let b = a + 3;
            let (a_s, b_s, ulp) = fmt(f64_field, a, b);
            assert_eq!(a_s, format!("0x{a:016x}"), "{f64_field}");
            assert_eq!(b_s, format!("0x{b:016x}"), "{f64_field}");
            assert_eq!(ulp, "3", "{f64_field}");
        }
    }
}
