use baryx::core::DiffValue;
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
        || da.enable_contact_hooks != db.enable_contact_hooks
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
        || da.enable_contact_hooks != db.enable_contact_hooks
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

fn format_diff_value(
    value: DiffValue,
    a_bits_s: &mut String,
    b_bits_s: &mut String,
    ulp_s: &mut String,
) {
    match value {
        DiffValue::F32 { a, b } => {
            let _ = write!(a_bits_s, "0x{a:08x}");
            let _ = write!(b_bits_s, "0x{b:08x}");
            if let Some(u) = ulp_distance_f32(a, b) {
                *ulp_s = u.to_string();
            }
        }
        DiffValue::F64 { a, b } => {
            let _ = write!(a_bits_s, "0x{a:016x}");
            let _ = write!(b_bits_s, "0x{b:016x}");
            if let Some(u) = ulp_distance_f64(a, b) {
                *ulp_s = u.to_string();
            }
        }
        DiffValue::U64 { a, b } => {
            let _ = write!(a_bits_s, "0x{a:016x}");
            let _ = write!(b_bits_s, "0x{b:016x}");
        }
        DiffValue::Int { a, b } => {
            if a > u32::MAX as u64 || b > u32::MAX as u64 {
                let _ = write!(a_bits_s, "0x{a:016x}");
                let _ = write!(b_bits_s, "0x{b:016x}");
            } else {
                let _ = write!(a_bits_s, "{a}");
                let _ = write!(b_bits_s, "{b}");
            }
        }
        DiffValue::Bool { a, b } => {
            let _ = write!(a_bits_s, "{}", u8::from(a));
            let _ = write!(b_bits_s, "{}", u8::from(b));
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
    let typed = d.value();
    match d {
        WorldStateDiff3d::StepIndex { a, b } => {
            *kind = "StepIndex";
            target.push_str("World");
            field.push_str("step_index");
            let _ = write!(a_bits_s, "{a}");
            let _ = write!(b_bits_s, "{b}");
            return;
        }
        WorldStateDiff3d::GlobalField { field: f, .. } => {
            *kind = "GlobalField";
            target.push_str("World");
            field.push_str(f);
        }
        WorldStateDiff3d::BodyPosition { id, field: f, .. } => {
            *primary_body = Some(id.raw());
            *kind = "BodyPosition";
            let _ = write!(target, "Body({}:{})", id.index, id.generation);
            field.push_str(f);
        }
        WorldStateDiff3d::BodyField { id, field: f, .. } => {
            *primary_body = Some(id.raw());
            *kind = "BodyField";
            let _ = write!(target, "Body({}:{})", id.index, id.generation);
            field.push_str(f);
        }
        WorldStateDiff3d::ShapeField { id, field: f, .. } => {
            *kind = "ShapeField";
            let _ = write!(target, "Shape({}:{})", id.index, id.generation);
            field.push_str(f);
        }
        WorldStateDiff3d::JointField { id, field: f, .. } => {
            *kind = "JointField";
            let _ = write!(target, "Joint({}:{})", id.index, id.generation);
            field.push_str(f);
        }
        WorldStateDiff3d::ArticulationField {
            id,
            link,
            field: f,
            ..
        } => {
            *kind = "ArticulationField";
            let raw = id.raw();
            let (idx, generation) = ((raw >> 32) as u32, raw as u32);
            if link == usize::MAX {
                let _ = write!(target, "Articulation({idx}:{generation})");
            } else {
                let _ = write!(target, "Articulation({idx}:{generation}#link{link})");
            }
            field.push_str(f);
        }
        WorldStateDiff3d::ContactField {
            shapes, field: f, ..
        } => {
            *kind = "ContactField";
            let _ = write!(
                target,
                "Contact({}:{}, {}:{})",
                shapes[0].index, shapes[0].generation, shapes[1].index, shapes[1].generation
            );
            field.push_str(f);
        }
        WorldStateDiff3d::BodyCount { .. } => {
            *kind = "BodyCount";
            target.push_str("World");
            field.push_str("body_count");
        }
        WorldStateDiff3d::ShapeCount { .. } => {
            *kind = "ShapeCount";
            target.push_str("World");
            field.push_str("shape_count");
        }
        WorldStateDiff3d::JointCount { .. } => {
            *kind = "JointCount";
            target.push_str("World");
            field.push_str("joint_count");
        }
        WorldStateDiff3d::ContactCount { .. } => {
            *kind = "ContactCount";
            target.push_str("World");
            field.push_str("contact_count");
        }
        WorldStateDiff3d::ArticulationCount { .. } => {
            *kind = "ArticulationCount";
            target.push_str("World");
            field.push_str("articulation_count");
        }
        other => {
            *kind = "WorldDiff";
            let _ = write!(target, "{other:?}");
        }
    }
    if let Some(value) = typed {
        format_diff_value(value, a_bits_s, b_bits_s, ulp_s);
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
    let typed = d.value();
    match d {
        WorldStateDiff2d::StepIndex { a, b } => {
            *kind = "StepIndex";
            target.push_str("World");
            field.push_str("step_index");
            let _ = write!(a_bits_s, "{a}");
            let _ = write!(b_bits_s, "{b}");
            return;
        }
        WorldStateDiff2d::GlobalField { field: f, .. } => {
            *kind = "GlobalField";
            target.push_str("World");
            field.push_str(f);
        }
        WorldStateDiff2d::BodyPosition { id, field: f, .. } => {
            *primary_body = Some(id.raw());
            *kind = "BodyPosition";
            let _ = write!(target, "Body({}:{})", id.index, id.generation);
            field.push_str(f);
        }
        WorldStateDiff2d::BodyField { id, field: f, .. } => {
            *primary_body = Some(id.raw());
            *kind = "BodyField";
            let _ = write!(target, "Body({}:{})", id.index, id.generation);
            field.push_str(f);
        }
        WorldStateDiff2d::ShapeField { id, field: f, .. } => {
            *kind = "ShapeField";
            let _ = write!(target, "Shape({}:{})", id.index, id.generation);
            field.push_str(f);
        }
        WorldStateDiff2d::JointField { id, field: f, .. } => {
            *kind = "JointField";
            let _ = write!(target, "Joint({}:{})", id.index, id.generation);
            field.push_str(f);
        }
        WorldStateDiff2d::ContactField {
            shapes, field: f, ..
        } => {
            *kind = "ContactField";
            let _ = write!(
                target,
                "Contact({}:{}, {}:{})",
                shapes[0].index, shapes[0].generation, shapes[1].index, shapes[1].generation
            );
            field.push_str(f);
        }
        WorldStateDiff2d::BodyCount { .. } => {
            *kind = "BodyCount";
            target.push_str("World");
            field.push_str("body_count");
        }
        WorldStateDiff2d::ShapeCount { .. } => {
            *kind = "ShapeCount";
            target.push_str("World");
            field.push_str("shape_count");
        }
        WorldStateDiff2d::JointCount { .. } => {
            *kind = "JointCount";
            target.push_str("World");
            field.push_str("joint_count");
        }
        WorldStateDiff2d::ContactCount { .. } => {
            *kind = "ContactCount";
            target.push_str("World");
            field.push_str("contact_count");
        }
        other => {
            *kind = "WorldDiff";
            let _ = write!(target, "{other:?}");
        }
    }
    if let Some(value) = typed {
        format_diff_value(value, a_bits_s, b_bits_s, ulp_s);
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

    fn fmt_2d(d: WorldStateDiff2d) -> (&'static str, String, String, String, String, String) {
        let mut primary = None;
        let mut kind = "";
        let mut target = String::new();
        let mut field = String::new();
        let mut a_s = String::new();
        let mut b_s = String::new();
        let mut ulp_s = String::new();
        format_diff_2d(
            d,
            &mut primary,
            &mut kind,
            &mut target,
            &mut field,
            &mut a_s,
            &mut b_s,
            &mut ulp_s,
        );
        (kind, target, field, a_s, b_s, ulp_s)
    }

    fn fmt_3d(d: WorldStateDiff3d) -> (&'static str, String, String, String, String, String) {
        let mut primary = None;
        let mut kind = "";
        let mut target = String::new();
        let mut field = String::new();
        let mut a_s = String::new();
        let mut b_s = String::new();
        let mut ulp_s = String::new();
        format_diff_3d(
            d,
            &mut primary,
            &mut kind,
            &mut target,
            &mut field,
            &mut a_s,
            &mut b_s,
            &mut ulp_s,
        );
        (kind, target, field, a_s, b_s, ulp_s)
    }

    #[test]
    fn sleep_drift_com_distinguishes_2d_packed_u64_from_3d_scalar_f32() {
        let a = 1.0_f32.to_bits() as u64;
        let b = (1.0_f32.to_bits() + 2) as u64;
        let (_, _, _, a2, b2, ulp2) = fmt_2d(WorldStateDiff2d::BodyField {
            id: BodyId2d::from_raw(0, 1),
            field: "sleep_drift.com",
            a_bits: a,
            b_bits: b,
        });
        assert_eq!(a2, format!("0x{a:016x}"));
        assert_eq!(b2, format!("0x{b:016x}"));
        assert_eq!(ulp2, "");
        let (_, _, _, a3, b3, ulp3) = fmt_3d(WorldStateDiff3d::BodyField {
            id: BodyId3d::from_raw(0, 1),
            field: "sleep_drift.com",
            a_bits: a,
            b_bits: b,
        });
        assert_eq!(a3, format!("0x{a:08x}"));
        assert_eq!(b3, format!("0x{b:08x}"));
        assert_eq!(ulp3, "2");
    }

    #[test]
    fn articulation_and_typed_diffs_delegate_to_exhaustive_diff_value() {
        let mut wa = World3d::new();
        let tree = baryx_3d::ArticulationTree::new(
            baryx_3d::Base::Fixed,
            baryx_3d::Transform3::IDENTITY,
        )
        .unwrap();
        let id_a = wa.create_articulation(tree).unwrap();
        let a32 = 1.0_f32.to_bits();
        let b32 = a32 + 3;
        let (kind, target, field, a_s, b_s, ulp) = fmt_3d(WorldStateDiff3d::ArticulationField {
            id: id_a,
            link: 4,
            field: "origin.x",
            a_bits: u64::from(a32),
            b_bits: u64::from(b32),
        });
        assert_eq!(kind, "ArticulationField");
        assert!(target.starts_with("Articulation(") && target.ends_with("#link4)"));
        assert_eq!(field, "origin.x");
        assert_eq!(a_s, format!("0x{a32:08x}"));
        assert_eq!(b_s, format!("0x{b32:08x}"));
        assert_eq!(ulp, "3");

        let a64 = 1.0_f64.to_bits();
        let b64 = a64 + 3;
        let (_, _, _, a_s, b_s, ulp) = fmt_3d(WorldStateDiff3d::BodyField {
            id: BodyId3d::from_raw(0, 1),
            field: "target.p.z",
            a_bits: a64,
            b_bits: b64,
        });
        assert_eq!(a_s, format!("0x{a64:016x}"));
        assert_eq!(b_s, format!("0x{b64:016x}"));
        assert_eq!(ulp, "3");

        let (kind, target, field, a_s, b_s, ulp) = fmt_3d(WorldStateDiff3d::GlobalField {
            field: "config.enable_sleeping",
            a_bits: 0,
            b_bits: 1,
        });
        assert_eq!(kind, "GlobalField");
        assert_eq!(target, "World");
        assert_eq!(field, "config.enable_sleeping");
        assert_eq!((a_s.as_str(), b_s.as_str(), ulp.as_str()), ("0", "1", ""));

        let (_, _, _, a_s, b_s, ulp) = fmt_3d(WorldStateDiff3d::GlobalField {
            field: "exact_internal[0]",
            a_bits: 0,
            b_bits: 1,
        });
        assert_eq!(
            (a_s.as_str(), b_s.as_str(), ulp.as_str()),
            ("0x0000000000000000", "0x0000000000000001", "")
        );
    }

    #[test]
    fn format_diff_2d_preserves_counts_step_index_and_handles() {
        for (diff, expected_kind, expected_field) in [
            (WorldStateDiff2d::BodyCount { a: 5, b: 6 }, "BodyCount", "body_count"),
            (WorldStateDiff2d::ShapeCount { a: 5, b: 6 }, "ShapeCount", "shape_count"),
            (WorldStateDiff2d::JointCount { a: 5, b: 6 }, "JointCount", "joint_count"),
            (
                WorldStateDiff2d::ContactCount { a: 5, b: 6 },
                "ContactCount",
                "contact_count",
            ),
        ] {
            let (kind, target, field, a_s, b_s, ulp) = fmt_2d(diff);
            assert_eq!(kind, expected_kind);
            assert_eq!(target, "World");
            assert_eq!(field, expected_field);
            assert_eq!((a_s.as_str(), b_s.as_str(), ulp.as_str()), ("5", "6", ""));
        }
        let (kind, target, field, a_s, b_s, ulp) =
            fmt_2d(WorldStateDiff2d::StepIndex { a: 12, b: 13 });
        assert_eq!((kind, target.as_str(), field.as_str()), ("StepIndex", "World", "step_index"));
        assert_eq!((a_s.as_str(), b_s.as_str(), ulp.as_str()), ("12", "13", ""));
        let (kind, target, field, a_s, b_s, ulp) = fmt_2d(WorldStateDiff2d::DigestUnavailable);
        assert_eq!(kind, "WorldDiff");
        assert!(target.contains("DigestUnavailable"));
        assert_eq!((field.as_str(), a_s.as_str(), b_s.as_str(), ulp.as_str()), ("", "", "", ""));
    }
}
