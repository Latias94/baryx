use super::*;
use crate::delta::{DeltaLimits, decode_delta_header};
use baryx_foundation::{
    binary::{BinaryLimits, BinaryReader as Reader, BinaryWriter as Writer, WorldKind},
    error::{BinaryLimitKind, PhysicsError},
    id::BodyId,
};
use core::fmt::Write as _;
impl LiveInspectorFrame {
    /// Serializes this frame into a canonical, deterministic JSON string without external crates.
    ///
    /// Any non-finite `f32` value (`NaN` or `±Inf`) or negative zero (`-0.0`) is clamped to `0`
    /// so the output is guaranteed valid RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.bodies.len().saturating_mul(220));
        self.write_json(&mut out);
        out
    }

    /// Appends the canonical JSON representation of this frame to `out`.
    ///
    /// Non-finite `f32` values (`NaN`, `+Inf`, `-Inf`) and `-0.0` are normalized to `0` so emitted
    /// numbers always conform to RFC 8259 JSON.
    ///
    /// Body IDs retain the v1 numeric `id` field. Above JavaScript's safe integer limit
    /// (2^53 - 1), `id_exact` also carries the exact unsigned decimal ID as a string.
    /// Consumers that compare IDs should prefer `id_exact` when present.
    pub fn write_json(&self, out: &mut String) {
        out.push_str("{\"v\":");
        let _ = write!(out, "{}", self.v);
        out.push_str(",\"dim\":");
        let _ = write!(out, "{}", self.dim);
        out.push_str(",\"tick\":");
        let _ = write!(out, "{}", self.tick);
        out.push_str(",\"digest\":\"");
        write_hex_lower(out, &self.digest);
        out.push_str("\",\"label\":");
        write_json_string(out, &self.label);
        out.push_str(",\"fixed_dt\":");
        write_json_f32(out, self.fixed_dt);
        out.push_str(",\"profile\":{\"broadphase_us\":");
        let _ = write!(out, "{}", self.profile.broadphase_us);
        out.push_str(",\"narrowphase_us\":");
        let _ = write!(out, "{}", self.profile.narrowphase_us);
        out.push_str(",\"solver_us\":");
        let _ = write!(out, "{}", self.profile.solver_us);
        out.push_str(",\"total_us\":");
        let _ = write!(out, "{}", self.profile.total_us);
        out.push_str("},\"stats\":{\"bodies\":");
        let _ = write!(out, "{}", self.stats.bodies);
        out.push_str(",\"awake\":");
        let _ = write!(out, "{}", self.stats.awake);
        out.push_str(",\"sleeping\":");
        let _ = write!(out, "{}", self.stats.sleeping);
        out.push_str(",\"contacts\":");
        let _ = write!(out, "{}", self.stats.contacts);
        out.push_str(",\"joints\":");
        let _ = write!(out, "{}", self.stats.joints);
        out.push_str("},\"bodies\":[");
        for (idx, b) in self.bodies.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            let _ = write!(out, "{}", b.id);
            if b.id > (1_u64 << 53) - 1 {
                let _ = write!(out, ",\"id_exact\":\"{}\"", b.id);
            }
            out.push_str(",\"kind\":");
            let _ = write!(out, "{}", b.kind);
            out.push_str(",\"awake\":");
            out.push_str(if b.awake { "true" } else { "false" });
            out.push_str(",\"pos\":");
            write_xyz(out, b.pos);
            out.push_str(",\"rot\":[");
            write_json_f32(out, b.rot[0]);
            out.push(',');
            write_json_f32(out, b.rot[1]);
            out.push(',');
            write_json_f32(out, b.rot[2]);
            out.push(',');
            write_json_f32(out, b.rot[3]);
            out.push(']');
            for (name, value) in [
                ("vel", b.vel),
                ("half_extents", b.half_extents),
                ("center", b.center()),
                ("com", b.com()),
            ] {
                let _ = write!(out, ",\"{name}\":");
                write_xyz(out, value);
            }
            out.push('}');
        }
        out.push(']');
        write_overlay(out, "contacts", &self.contacts, |out, contact| {
            out.push_str("{\"point\":");
            write_xyz(out, contact.point);
            out.push_str(",\"normal\":");
            write_xyz(out, contact.normal);
            out.push_str(",\"normal_impulse\":");
            write_json_f32(out, contact.normal_impulse);
            out.push('}');
        });
        write_overlay(out, "chunks", &self.chunks, |out, chunk| {
            out.push_str("{\"min\":");
            write_xyz(out, chunk.min);
            out.push_str(",\"max\":");
            write_xyz(out, chunk.max);
            out.push('}');
        });
        write_overlay(out, "lines", &self.lines, |out, line| {
            out.push_str("{\"a\":");
            write_xyz(out, line.a);
            out.push_str(",\"b\":");
            write_xyz(out, line.b);
            let _ = write!(out, ",\"color\":{}}}", line.color);
        });
        out.push('}');
    }

    /// Appends a complete JSON representation including binary-only metadata (`is_f64`,
    /// `tick_exact`, `origin`, `world_positions`, `shapes`, and `telemetry`) for WASM/host
    /// inspector bridges.
    pub fn write_full_json(&self, out: &mut String) {
        self.write_json(out);
        debug_assert!(out.ends_with('}'));
        out.pop();
        let _ = write!(
            out,
            ",\"is_f64\":{},\"tick_exact\":\"{}\",\"origin\":",
            self.is_f64, self.tick
        );
        write_xyz_f64(out, self.origin);
        out.push_str(",\"world_positions\":[");
        for (i, pos) in self.world_positions.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            write_xyz_f64(out, *pos);
        }
        out.push_str("],\"shapes\":[");
        for (i, shape) in self.shapes.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{},\"id_exact\":\"{}\",\"body_id\":{},\"body_id_exact\":\"{}\",\"pos\":",
                shape.id, shape.id, shape.body_id, shape.body_id
            );
            write_xyz(out, shape.pos);
            out.push_str(",\"rot\":[");
            write_json_f32(out, shape.rot[0]);
            out.push(',');
            write_json_f32(out, shape.rot[1]);
            out.push(',');
            write_json_f32(out, shape.rot[2]);
            out.push(',');
            write_json_f32(out, shape.rot[3]);
            out.push_str("],\"geometry\":");
            write_geometry_json(out, &shape.geometry);
            out.push('}');
        }
        let _ = write!(
            out,
            "],\"telemetry\":{{\"awake_islands\":{},\"sleeping_islands\":{},\"profile\":",
            self.telemetry.awake_islands, self.telemetry.sleeping_islands
        );
        if let Some(phases) = self.telemetry.profile {
            out.push('[');
            for (i, ns) in phases.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                let _ = write!(out, "\"{ns}\"");
            }
            out.push(']');
        } else {
            out.push_str("null");
        }
        out.push_str(",\"extensions\":[");
        for (i, ext) in self.telemetry.extensions.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"id\":{},\"value\":\"{}\"}}", ext.id, ext.value);
        }
        out.push_str("]}}");
    }
}

fn write_xyz_f64(out: &mut String, [x, y, z]: [f64; 3]) {
    out.push('[');
    write_json_f64(out, x);
    out.push(',');
    write_json_f64(out, y);
    out.push(',');
    write_json_f64(out, z);
    out.push(']');
}

fn write_json_f64(out: &mut String, value: f64) {
    let v = if !value.is_finite() || value == 0.0 {
        0.0
    } else {
        value
    };
    let _ = write!(out, "{v}");
}

fn write_geometry_json(out: &mut String, g: &LiveInspectorGeometry) {
    use LiveInspectorGeometry::*;
    match *g {
        Empty => out.push_str("{\"kind\":\"Empty\"}"),
        Ball { center, radius } => {
            out.push_str("{\"kind\":\"Ball\",\"center\":");
            write_xyz(out, center);
            out.push_str(",\"radius\":");
            write_json_f32(out, radius);
            out.push('}');
        }
        Box { half_extents } => {
            out.push_str("{\"kind\":\"Box\",\"half_extents\":");
            write_xyz(out, half_extents);
            out.push('}');
        }
        Capsule {
            a,
            b,
            radius_a,
            radius_b,
        } => {
            out.push_str("{\"kind\":\"Capsule\",\"a\":");
            write_xyz(out, a);
            out.push_str(",\"b\":");
            write_xyz(out, b);
            out.push_str(",\"radius_a\":");
            write_json_f32(out, radius_a);
            out.push_str(",\"radius_b\":");
            write_json_f32(out, radius_b);
            out.push('}');
        }
        Cylinder {
            half_height,
            top_radius,
            bottom_radius,
        } => {
            out.push_str("{\"kind\":\"Cylinder\",\"half_height\":");
            write_json_f32(out, half_height);
            out.push_str(",\"top_radius\":");
            write_json_f32(out, top_radius);
            out.push_str(",\"bottom_radius\":");
            write_json_f32(out, bottom_radius);
            out.push('}');
        }
        Segment { a, b, chain } => {
            out.push_str("{\"kind\":\"Segment\",\"a\":");
            write_xyz(out, a);
            out.push_str(",\"b\":");
            write_xyz(out, b);
            let _ = write!(out, ",\"chain\":{chain}}}");
        }
        Convex { vertices } => {
            let _ = write!(out, "{{\"kind\":\"Convex\",\"vertices\":{vertices}}}");
        }
        Mesh {
            vertices,
            triangles,
        } => {
            let _ = write!(
                out,
                "{{\"kind\":\"Mesh\",\"vertices\":{vertices},\"triangles\":{triangles}}}"
            );
        }
        HeightField { rows, cols } => {
            let _ = write!(
                out,
                "{{\"kind\":\"HeightField\",\"rows\":{rows},\"cols\":{cols}}}"
            );
        }
        Voxels { dims, voxel_size } => {
            let _ = write!(
                out,
                "{{\"kind\":\"Voxels\",\"dims\":[{},{},{}],\"voxel_size\":",
                dims[0], dims[1], dims[2]
            );
            write_xyz(out, voxel_size);
            out.push('}');
        }
        HalfSpace { normal, offset } => {
            out.push_str("{\"kind\":\"HalfSpace\",\"normal\":");
            write_xyz(out, normal);
            out.push_str(",\"offset\":");
            write_json_f32(out, offset);
            out.push('}');
        }
        RoundedTaperedCylinder {
            half_height,
            top_radius,
            bottom_radius,
            convex_radius,
        } => {
            out.push_str("{\"kind\":\"RoundedTaperedCylinder\",\"half_height\":");
            write_json_f32(out, half_height);
            out.push_str(",\"top_radius\":");
            write_json_f32(out, top_radius);
            out.push_str(",\"bottom_radius\":");
            write_json_f32(out, bottom_radius);
            out.push_str(",\"convex_radius\":");
            write_json_f32(out, convex_radius);
            out.push('}');
        }
    }
}

fn write_overlay<T>(out: &mut String, name: &str, items: &[T], emit: impl Fn(&mut String, &T)) {
    if items.is_empty() {
        return;
    }
    let _ = write!(out, ",\"{name}\":[");
    for (index, item) in items.iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        emit(out, item);
    }
    out.push(']');
}

fn write_xyz(out: &mut String, [x, y, z]: [f32; 3]) {
    out.push('[');
    write_json_f32(out, x);
    out.push(',');
    write_json_f32(out, y);
    out.push(',');
    write_json_f32(out, z);
    out.push(']');
}

fn write_hex_lower(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
}

fn write_json_f32(out: &mut String, value: f32) {
    let v = if !value.is_finite() || value == 0.0 {
        0.0
    } else {
        value
    };
    let _ = write!(out, "{v}");
}

fn write_json_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

type Result<T> = core::result::Result<T, PhysicsError>;
const MALFORMED: PhysicsError = PhysicsError::BinaryMalformed;
/// Binary frame prefix. All multibyte fields are little endian.
pub const LIVE_INSPECTOR_BINARY_MAGIC: &[u8; 8] = b"BARYXLI1";

trait Field: Sized {
    fn put(&self, w: &mut Writer<'_>) -> Result<()>;
    fn get(r: &mut Reader<'_>) -> Result<Self>;
}
macro_rules! primitive {
    ($ty:ty,$method:ident) => {
        impl Field for $ty {
            fn put(&self, w: &mut Writer<'_>) -> Result<()> {
                w.$method(*self)
            }
            fn get(r: &mut Reader<'_>) -> Result<Self> {
                r.$method()
            }
        }
    };
}
primitive!(u8, u8);
primitive!(u32, u32);
primitive!(u64, u64);
primitive!(f32, finite_f32);
primitive!(f64, finite_f64);
impl Field for bool {
    fn put(&self, w: &mut Writer<'_>) -> Result<()> {
        w.u8(u8::from(*self))
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        match r.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(MALFORMED),
        }
    }
}
impl<T: Field + Default + Copy, const N: usize> Field for [T; N] {
    fn put(&self, w: &mut Writer<'_>) -> Result<()> {
        for x in self {
            x.put(w)?;
        }
        Ok(())
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let mut xs = [T::default(); N];
        for x in &mut xs {
            *x = T::get(r)?;
        }
        Ok(xs)
    }
}
// Keep each record's field order in one place for both directions.
macro_rules! record {
    ($name:ident, $($field:ident),+) => {
        impl Field for $name {
            fn put(&self, w: &mut Writer<'_>) -> Result<()> {
                $(self.$field.put(w)?;)+
                Ok(())
            }
            fn get(r: &mut Reader<'_>) -> Result<Self> {
                Ok(Self { $($field: Field::get(r)?),+ })
            }
        }
    };
}
record!(
    LiveInspectorBody,
    id,
    kind,
    awake,
    pos,
    rot,
    vel,
    half_extents,
    local_center,
    local_com
);
record!(
    LiveInspectorProfile,
    broadphase_us,
    narrowphase_us,
    solver_us,
    total_us
);
record!(
    LiveInspectorStats,
    bodies,
    awake,
    sleeping,
    contacts,
    joints
);
record!(LiveInspectorShape, id, body_id, pos, rot, geometry);
record!(LiveInspectorContact, point, normal, normal_impulse);
record!(LiveInspectorChunk, min, max);
record!(LiveInspectorLine, a, b, color);
record!(LiveInspectorExtension, id, value);
macro_rules! geometries {
    ($($tag:literal => $variant:ident { $($field:ident),* }),+ $(,)?) => {
        impl Field for LiveInspectorGeometry {
            fn put(&self, w: &mut Writer<'_>) -> Result<()> {
                match self {
                    $(Self::$variant { $($field),* } => {
                        w.u8($tag)?;
                        $($field.put(w)?;)*
                    }),+
                }
                Ok(())
            }
            fn get(r: &mut Reader<'_>) -> Result<Self> {
                Ok(match r.u8()? {
                    $($tag => Self::$variant { $($field: Field::get(r)?),* },)+
                    _ => return Err(MALFORMED),
                })
            }
        }
    };
}
geometries! {
    0 => Empty {},
    1 => Ball { center, radius },
    2 => Box { half_extents },
    3 => Capsule { a, b, radius_a, radius_b },
    4 => Cylinder { half_height, top_radius, bottom_radius },
    5 => Segment { a, b, chain },
    6 => Convex { vertices },
    7 => Mesh { vertices, triangles },
    8 => HeightField { rows, cols },
    9 => Voxels { dims, voxel_size },
    10 => HalfSpace { normal, offset },
    11 => RoundedTaperedCylinder { half_height, top_radius, bottom_radius, convex_radius },
}
const MAX_LABEL_BYTES: usize = 65_536;

fn all_finite_f32<const N: usize>(vals: &[f32; N]) -> bool {
    vals.iter().all(|v| v.is_finite())
}

fn validate_body(b: &LiveInspectorBody, err: PhysicsError) -> Result<()> {
    if b.kind > 2 {
        return Err(err);
    }
    if !all_finite_f32(&b.pos)
        || !all_finite_f32(&b.rot)
        || !all_finite_f32(&b.vel)
        || !all_finite_f32(&b.half_extents)
        || !all_finite_f32(&b.local_center)
        || !all_finite_f32(&b.local_com)
    {
        return Err(PhysicsError::NonFinite);
    }
    if b.half_extents.iter().any(|&v| v < 0.0) {
        return Err(err);
    }
    Ok(())
}

fn validate_geometry(g: &LiveInspectorGeometry, err: PhysicsError) -> Result<()> {
    use LiveInspectorGeometry::*;
    match *g {
        Empty | Convex { .. } | Mesh { .. } | HeightField { .. } => Ok(()),
        Ball { center, radius } => {
            if !all_finite_f32(&center) || !radius.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            (radius >= 0.0).then_some(()).ok_or(err)
        }
        Box { half_extents } => {
            if !all_finite_f32(&half_extents) {
                return Err(PhysicsError::NonFinite);
            }
            half_extents
                .iter()
                .all(|&v| v >= 0.0)
                .then_some(())
                .ok_or(err)
        }
        Capsule {
            a,
            b,
            radius_a,
            radius_b,
        } => {
            if !all_finite_f32(&a)
                || !all_finite_f32(&b)
                || !radius_a.is_finite()
                || !radius_b.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            (radius_a >= 0.0 && radius_b >= 0.0)
                .then_some(())
                .ok_or(err)
        }
        Cylinder {
            half_height,
            top_radius,
            bottom_radius,
        } => {
            if !half_height.is_finite() || !top_radius.is_finite() || !bottom_radius.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            (half_height >= 0.0 && top_radius >= 0.0 && bottom_radius >= 0.0)
                .then_some(())
                .ok_or(err)
        }
        RoundedTaperedCylinder {
            half_height,
            top_radius,
            bottom_radius,
            convex_radius,
        } => {
            if !half_height.is_finite()
                || !top_radius.is_finite()
                || !bottom_radius.is_finite()
                || !convex_radius.is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
            (half_height >= 0.0
                && top_radius >= 0.0
                && bottom_radius >= 0.0
                && convex_radius >= 0.0)
                .then_some(())
                .ok_or(err)
        }
        Segment { a, b, .. } => {
            if !all_finite_f32(&a) || !all_finite_f32(&b) {
                return Err(PhysicsError::NonFinite);
            }
            Ok(())
        }
        Voxels { voxel_size, .. } => {
            if !all_finite_f32(&voxel_size) {
                return Err(PhysicsError::NonFinite);
            }
            voxel_size.iter().all(|&v| v > 0.0).then_some(()).ok_or(err)
        }
        HalfSpace { normal, offset } => {
            if !all_finite_f32(&normal) || !offset.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let len_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
            (len_sq.is_finite() && len_sq > 0.0)
                .then_some(())
                .ok_or(err)
        }
    }
}

fn validate_shape(s: &LiveInspectorShape, err: PhysicsError) -> Result<()> {
    if !all_finite_f32(&s.pos) || !all_finite_f32(&s.rot) {
        return Err(PhysicsError::NonFinite);
    }
    validate_geometry(&s.geometry, err)
}

fn validate_contact(c: &LiveInspectorContact, err: PhysicsError) -> Result<()> {
    if !all_finite_f32(&c.point) || !all_finite_f32(&c.normal) || !c.normal_impulse.is_finite() {
        return Err(PhysicsError::NonFinite);
    }
    (c.normal_impulse >= 0.0).then_some(()).ok_or(err)
}

fn validate_chunk(c: &LiveInspectorChunk) -> Result<()> {
    if !all_finite_f32(&c.min) || !all_finite_f32(&c.max) {
        return Err(PhysicsError::NonFinite);
    }
    Ok(())
}

fn validate_line(l: &LiveInspectorLine) -> Result<()> {
    if !all_finite_f32(&l.a) || !all_finite_f32(&l.b) {
        return Err(PhysicsError::NonFinite);
    }
    Ok(())
}

fn length(w: &mut Writer<'_>, n: usize) -> Result<()> {
    w.u32(n.try_into().map_err(|_| PhysicsError::CapacityExceeded)?)
}
fn write_list<T: Field>(w: &mut Writer<'_>, items: &[T]) -> Result<()> {
    length(w, items.len())?;
    for item in items {
        item.put(w)?;
    }
    Ok(())
}
fn read_list_limited<T: Field>(
    r: &mut Reader<'_>,
    out: &mut Vec<T>,
    kind: BinaryLimitKind,
    max_count: usize,
    mut validate: impl FnMut(&T) -> Result<()>,
) -> Result<()> {
    let n = r.u32()? as usize;
    if n > max_count {
        return Err(PhysicsError::BinaryLimitExceeded {
            kind,
            limit: max_count,
            requested: n,
        });
    }
    out.clear();
    // Never reserve according to an untrusted count. Grow only for complete records.
    for _ in 0..n {
        let item = T::get(r)?;
        validate(&item)?;
        out.try_reserve(1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        out.push(item);
    }
    Ok(())
}
fn blob_limited<'a>(r: &mut Reader<'a>, max_len: usize) -> Result<&'a [u8]> {
    let n = r.u32()? as usize;
    if n > max_len {
        return Err(PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::TotalBytes,
            limit: max_len,
            requested: n,
        });
    }
    r.bytes(n)
}
fn geometry_encoded_len(g: &LiveInspectorGeometry) -> usize {
    use LiveInspectorGeometry::*;
    1 + match g {
        Empty => 0,
        Ball { .. } => 16,
        Box { .. } => 12,
        Capsule { .. } => 32,
        Cylinder { .. } => 12,
        Segment { .. } => 25,
        Convex { .. } => 4,
        Mesh { .. } => 8,
        HeightField { .. } => 8,
        Voxels { .. } => 24,
        HalfSpace { .. } => 16,
        RoundedTaperedCylinder { .. } => 16,
    }
}

impl LiveInspectorFrame {
    fn default_delta_limits() -> DeltaLimits {
        let limits = BinaryLimits::default();
        DeltaLimits {
            max_bodies: limits.max_bodies,
            max_removed: limits.max_bodies,
            max_total_bytes: limits.max_total_bytes,
        }
    }

    fn encoded_binary_len(&self, delta: Option<&[u8]>, exact: bool) -> Result<usize> {
        let mut total: usize = 8 + 1 + 1 + 1 + 8 + 32 + 24 + 4 + 4;
        total = total
            .checked_add(self.label.len())
            .and_then(|n| n.checked_add(32 + 20 + 4 + 4 + 1))
            .ok_or(PhysicsError::CapacityExceeded)?;
        if self.telemetry.phase_nanos().is_some() {
            total = total
                .checked_add(80)
                .ok_or(PhysicsError::CapacityExceeded)?;
        }
        if let Some(bytes) = delta {
            total = total
                .checked_add(4)
                .and_then(|n| n.checked_add(bytes.len()))
                .ok_or(PhysicsError::CapacityExceeded)?;
        } else {
            let body_bytes = self
                .bodies
                .len()
                .checked_mul(86)
                .ok_or(PhysicsError::CapacityExceeded)?;
            total = total
                .checked_add(4)
                .and_then(|n| n.checked_add(body_bytes))
                .ok_or(PhysicsError::CapacityExceeded)?;
            if exact {
                let pos_bytes = self
                    .world_positions
                    .len()
                    .checked_mul(24)
                    .ok_or(PhysicsError::CapacityExceeded)?;
                total = total
                    .checked_add(pos_bytes)
                    .ok_or(PhysicsError::CapacityExceeded)?;
            }
        }
        total = total.checked_add(4).ok_or(PhysicsError::CapacityExceeded)?;
        for s in &self.shapes {
            total = total
                .checked_add(16 + 12 + 16 + geometry_encoded_len(&s.geometry))
                .ok_or(PhysicsError::CapacityExceeded)?;
        }
        let overlays = 4usize
            .checked_add(
                self.contacts
                    .len()
                    .checked_mul(28)
                    .ok_or(PhysicsError::CapacityExceeded)?,
            )
            .and_then(|n| n.checked_add(4))
            .and_then(|n| {
                n.checked_add(
                    self.chunks
                        .len()
                        .checked_mul(24)
                        .ok_or(PhysicsError::CapacityExceeded)
                        .ok()?,
                )
            })
            .and_then(|n| n.checked_add(4))
            .and_then(|n| {
                n.checked_add(
                    self.lines
                        .len()
                        .checked_mul(28)
                        .ok_or(PhysicsError::CapacityExceeded)
                        .ok()?,
                )
            })
            .and_then(|n| n.checked_add(4))
            .and_then(|n| {
                n.checked_add(
                    self.telemetry
                        .extensions
                        .len()
                        .checked_mul(12)
                        .ok_or(PhysicsError::CapacityExceeded)
                        .ok()?,
                )
            })
            .ok_or(PhysicsError::CapacityExceeded)?;
        total
            .checked_add(overlays)
            .ok_or(PhysicsError::CapacityExceeded)
    }

    fn check_delta(&self, bytes: &[u8], limits: DeltaLimits) -> Result<()> {
        let (h, _) = decode_delta_header(bytes, limits)?;
        let kind = match (self.dim, self.is_f64) {
            (2, false) => WorldKind::World2d,
            (2, true) => WorldKind::World2dF64,
            (3, false) => WorldKind::World3d,
            (3, true) => WorldKind::World3dF64,
            _ => return Err(MALFORMED),
        };
        if h.world_kind != kind || h.target_tick != self.tick {
            return Err(MALFORMED);
        }
        Ok(())
    }
    fn validate_for_write(&self, delta: Option<&[u8]>) -> Result<bool> {
        if !matches!(self.dim, 2 | 3) {
            return Err(PhysicsError::InvalidParameter);
        }
        if !self.origin.iter().all(|v| v.is_finite()) || !self.fixed_dt.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if self.fixed_dt <= 0.0 {
            return Err(PhysicsError::InvalidParameter);
        }
        if self.label.len() > MAX_LABEL_BYTES {
            return Err(PhysicsError::CapacityExceeded);
        }
        let exact = delta.is_none() && !self.world_positions.is_empty();
        if exact && (!self.is_f64 || self.world_positions.len() != self.bodies.len()) {
            return Err(PhysicsError::InvalidParameter);
        }
        if let Some(bytes) = delta {
            u32::try_from(bytes.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
            self.check_delta(bytes, Self::default_delta_limits())?;
        } else {
            u32::try_from(self.bodies.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
            for b in &self.bodies {
                validate_body(b, PhysicsError::InvalidParameter)?;
            }
            for position in &self.world_positions {
                if !position.iter().all(|v| v.is_finite()) {
                    return Err(PhysicsError::NonFinite);
                }
            }
        }
        u32::try_from(self.shapes.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
        for s in &self.shapes {
            validate_shape(s, PhysicsError::InvalidParameter)?;
        }
        u32::try_from(self.contacts.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
        for c in &self.contacts {
            validate_contact(c, PhysicsError::InvalidParameter)?;
        }
        u32::try_from(self.chunks.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
        for c in &self.chunks {
            validate_chunk(c)?;
        }
        u32::try_from(self.lines.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
        for l in &self.lines {
            validate_line(l)?;
        }
        u32::try_from(self.telemetry.extensions.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        Ok(exact)
    }
    /// Replace out with a canonical `BARYXLI1` keyframe (`None`) or an incremental message
    /// (`Some` authenticated `BARYXDLT` packet at this tick). Synchronize the delta
    /// encoder at each keyframe. Body positions in keyframes are camera-relative,
    /// whereas deltas use world coordinates. Send another keyframe on topology changes.
    ///
    /// Validation and capacity reservation complete before `out` is cleared so errors
    /// leave `out` intact.
    ///
    /// Layout: magic, dimension, double flag, payload tag, tick, digest, origin,
    /// timestep, UTF-8 label, profile, stats, awake/sleeping islands, optional
    /// ten u64 nanos, body list or delta bytes, shapes, contacts, chunks, lines,
    /// host metrics. Lists and blobs use u32 lengths. Booleans use one byte.
    /// Payload tag 0 carries the original body list, 1 carries a delta and 2
    /// adds one absolute f64 triple per body immediately after the body list.
    pub fn write_binary(&self, delta: Option<&[u8]>, out: &mut Vec<u8>) -> Result<()> {
        let exact = self.validate_for_write(delta)?;
        let needed = self.encoded_binary_len(delta, exact)?;
        if out.capacity() < needed {
            out.try_reserve(needed - out.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        out.clear();
        let w = &mut Writer::new(out);
        w.bytes(LIVE_INSPECTOR_BINARY_MAGIC)?;
        w.u8(self.dim)?;
        self.is_f64.put(w)?;
        w.u8(if exact { 2 } else { u8::from(delta.is_some()) })?;
        w.u64(self.tick)?;
        w.bytes(&self.digest)?;
        self.origin.put(w)?;
        w.finite_f32(self.fixed_dt)?;
        length(w, self.label.len())?;
        w.bytes(self.label.as_bytes())?;
        self.profile.put(w)?;
        self.stats.put(w)?;
        w.u32(self.telemetry.awake_islands)?;
        w.u32(self.telemetry.sleeping_islands)?;
        let nanos = self.telemetry.phase_nanos();
        nanos.is_some().put(w)?;
        if let Some(phases) = nanos {
            phases.put(w)?;
        }
        if let Some(bytes) = delta {
            length(w, bytes.len())?;
            w.bytes(bytes)?;
        } else {
            write_list(w, &self.bodies)?;
            for position in &self.world_positions {
                position.put(w)?;
            }
        }
        write_list(w, &self.shapes)?;
        write_list(w, &self.contacts)?;
        write_list(w, &self.chunks)?;
        write_list(w, &self.lines)?;
        write_list(w, &self.telemetry.extensions)
    }
    /// Refill this frame from canonical `BARYXLI1` binary using default defensive [`BinaryLimits`].
    /// Returns `None` for a full keyframe. For a delta, `bodies` is empty and
    /// the returned slice borrows the original packet for the matching `DeltaDecoder`.
    /// Discard partial output on error.
    pub fn decode_binary_into<'a>(&mut self, bytes: &'a [u8]) -> Result<Option<&'a [u8]>> {
        self.decode_binary_with_limits_into(bytes, BinaryLimits::default())
    }
    /// Refill this frame from canonical `BARYXLI1` binary while enforcing caller-supplied [`BinaryLimits`].
    /// Returns `None` for a full keyframe. For a delta, `bodies` is empty and
    /// the returned slice borrows the original packet for the matching `DeltaDecoder`.
    /// Discard partial output on error.
    pub fn decode_binary_with_limits_into<'a>(
        &mut self,
        bytes: &'a [u8],
        limits: BinaryLimits,
    ) -> Result<Option<&'a [u8]>> {
        if bytes.len() > limits.max_total_bytes {
            return Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::TotalBytes,
                limit: limits.max_total_bytes,
                requested: bytes.len(),
            });
        }
        let r = &mut Reader::new(bytes);
        if r.bytes(8)? != LIVE_INSPECTOR_BINARY_MAGIC {
            return Err(PhysicsError::BinarySchema);
        }
        self.v = LIVE_INSPECTOR_PROTOCOL_VERSION;
        self.dim = r.u8()?;
        if !matches!(self.dim, 2 | 3) {
            return Err(MALFORMED);
        }
        self.is_f64 = bool::get(r)?;
        let payload = r.u8()?;
        if payload > 2 || (payload == 2 && !self.is_f64) {
            return Err(MALFORMED);
        }
        self.tick = r.u64()?;
        self.digest.copy_from_slice(r.bytes(32)?);
        self.origin = Field::get(r)?;
        self.fixed_dt = r.finite_f32()?;
        if self.fixed_dt <= 0.0 {
            return Err(MALFORMED);
        }
        let label_limit = limits.max_total_bytes.min(MAX_LABEL_BYTES);
        let label = core::str::from_utf8(blob_limited(r, label_limit)?).map_err(|_| MALFORMED)?;
        self.label.clear();
        self.label
            .try_reserve(label.len())
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.label.push_str(label);
        self.profile = Field::get(r)?;
        self.stats = Field::get(r)?;
        self.telemetry.awake_islands = r.u32()?;
        self.telemetry.sleeping_islands = r.u32()?;
        self.telemetry.profile = if bool::get(r)? {
            Some(<[u64; 10]>::get(r)?)
        } else {
            None
        };
        self.world_positions.clear();
        let delta_limits = DeltaLimits {
            max_bodies: limits.max_bodies,
            max_removed: limits.max_bodies,
            max_total_bytes: limits.max_total_bytes,
        };
        let delta = if payload == 1 {
            let packet = blob_limited(r, limits.max_total_bytes)?;
            self.check_delta(packet, delta_limits)?;
            self.bodies.clear();
            Some(packet)
        } else {
            read_list_limited(
                r,
                &mut self.bodies,
                BinaryLimitKind::Bodies,
                limits.max_bodies,
                |b| validate_body(b, MALFORMED),
            )?;
            if payload == 2 {
                for _ in &self.bodies {
                    let pos = <[f64; 3]>::get(r)?;
                    self.world_positions
                        .try_reserve(1)
                        .map_err(|_| PhysicsError::CapacityExceeded)?;
                    self.world_positions.push(pos);
                }
            }
            None
        };
        read_list_limited(
            r,
            &mut self.shapes,
            BinaryLimitKind::Shapes,
            limits.max_shapes,
            |s| validate_shape(s, MALFORMED),
        )?;
        read_list_limited(
            r,
            &mut self.contacts,
            BinaryLimitKind::Shapes,
            limits.max_shapes,
            |c| validate_contact(c, MALFORMED),
        )?;
        read_list_limited(
            r,
            &mut self.chunks,
            BinaryLimitKind::Bodies,
            limits.max_bodies,
            validate_chunk,
        )?;
        read_list_limited(
            r,
            &mut self.lines,
            BinaryLimitKind::Shapes,
            limits.max_shapes,
            validate_line,
        )?;
        read_list_limited(
            r,
            &mut self.telemetry.extensions,
            BinaryLimitKind::Bodies,
            limits.max_bodies,
            |_| Ok(()),
        )?;
        if r.remaining() != 0 {
            return Err(MALFORMED);
        }
        Ok(delta)
    }
}

/// Client request. The host decides which commands to honor and when to apply them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LiveInspectorCommand {
    /// Stop automatic simulation steps.
    Pause,
    /// Restart automatic simulation steps.
    Resume,
    /// Advance a fixed number of steps.
    Step {
        /// Requested step count.
        count: u32,
    },
    /// Seek in a host-managed recording.
    Scrub {
        /// Absolute simulation tick.
        tick: u64,
    },
    /// Change the highlighted body.
    Select {
        /// None clears selection.
        body_id: Option<BodyId>,
    },
    /// Begin, update, or end a drag.
    PickDrag {
        /// Generational handle of the picked body.
        body_id: BodyId,
        /// World coordinates in meters.
        target: [f64; 3],
        /// False ends the drag.
        active: bool,
    },
}
fn body_id(raw: u64) -> BodyId {
    BodyId::from_raw((raw >> 32) as u32, raw as u32)
}
impl LiveInspectorCommand {
    /// Replace out with a one-byte tag (0..5 in enum order), followed by
    /// little-endian fields. Options use a presence byte before the raw ID.
    ///
    /// Validation and capacity reservation complete before `out` is cleared so
    /// errors leave `out` intact.
    pub fn write_binary(self, out: &mut Vec<u8>) -> Result<()> {
        let needed = match self {
            Self::Pause | Self::Resume => 1,
            Self::Step { .. } => 5,
            Self::Scrub { .. } => 9,
            Self::Select { body_id: None } => 2,
            Self::Select { body_id: Some(_) } => 10,
            Self::PickDrag { target, .. } => {
                if !target.iter().all(|v| v.is_finite()) {
                    return Err(PhysicsError::NonFinite);
                }
                34
            }
        };
        if out.capacity() < needed {
            out.try_reserve(needed - out.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        out.clear();
        let w = &mut Writer::new(out);
        match self {
            Self::Pause => w.u8(0),
            Self::Resume => w.u8(1),
            Self::Step { count } => {
                w.u8(2)?;
                w.u32(count)
            }
            Self::Scrub { tick } => {
                w.u8(3)?;
                w.u64(tick)
            }
            Self::Select { body_id } => {
                w.u8(4)?;
                body_id.is_some().put(w)?;
                if let Some(id) = body_id {
                    w.u64(id.raw())?;
                }
                Ok(())
            }
            Self::PickDrag {
                body_id,
                target,
                active,
            } => {
                w.u8(5)?;
                w.u64(body_id.raw())?;
                target.put(w)?;
                active.put(w)
            }
        }
    }
    /// Decode one complete binary message, rejecting trailing data.
    pub fn from_binary(bytes: &[u8]) -> Result<Self> {
        let r = &mut Reader::new(bytes);
        let cmd = match r.u8()? {
            0 => Self::Pause,
            1 => Self::Resume,
            2 => Self::Step { count: r.u32()? },
            3 => Self::Scrub { tick: r.u64()? },
            4 => Self::Select {
                body_id: if bool::get(r)? {
                    Some(body_id(r.u64()?))
                } else {
                    None
                },
            },
            5 => Self::PickDrag {
                body_id: body_id(r.u64()?),
                target: Field::get(r)?,
                active: bool::get(r)?,
            },
            _ => return Err(MALFORMED),
        };
        if r.remaining() != 0 {
            return Err(MALFORMED);
        }
        Ok(cmd)
    }
    /// Append a JSON command. IDs and ticks are decimal strings to avoid
    /// rounding 64-bit integers in JavaScript clients.
    pub fn write_json(self, out: &mut String) -> Result<()> {
        match self {
            Self::Pause => out.push_str(r#"{"cmd":"pause"}"#),
            Self::Resume => out.push_str(r#"{"cmd":"resume"}"#),
            Self::Step { count } => {
                let _ = write!(out, r#"{{"cmd":"step","count":{count}}}"#);
            }
            Self::Scrub { tick } => {
                let _ = write!(out, r#"{{"cmd":"scrub","tick":"{tick}"}}"#);
            }
            Self::Select { body_id: None } => out.push_str(r#"{"cmd":"select","body_id":null}"#),
            Self::Select { body_id: Some(id) } => {
                let _ = write!(out, r#"{{"cmd":"select","body_id":"{}"}}"#, id.raw());
            }
            Self::PickDrag {
                body_id,
                target,
                active,
            } => {
                if !target.iter().all(|v| v.is_finite()) {
                    return Err(PhysicsError::NonFinite);
                }
                let [x, y, z] = target.map(|v| if v == 0. { 0. } else { v });
                let _ = write!(
                    out,
                    r#"{{"cmd":"pick_drag","body_id":"{}","target":[{x:?},{y:?},{z:?}],"active":{active}}}"#,
                    body_id.raw()
                );
            }
        }
        Ok(())
    }
    /// Parse a flat JSON command object in any field order. Keys and command
    /// names are literal ASCII. Accepts numeric or decimal-string ticks and IDs.
    pub fn from_json(text: &str) -> Result<Self> {
        let mut j = Json(text);
        let (mut name, mut count, mut tick, mut id, mut target, mut active) =
            (None, None, None, None, None, None);
        j.expect("{")?;
        loop {
            let key = j.string()?;
            j.expect(":")?;
            match key {
                "cmd" if name.is_none() => name = Some(j.string()?),
                "count" if count.is_none() => {
                    count = Some(j.number()?.parse::<u32>().map_err(|_| MALFORMED)?)
                }
                "tick" if tick.is_none() => tick = Some(j.integer()?),
                "body_id" if id.is_none() => {
                    id = Some(if j.take("null") {
                        None
                    } else {
                        Some(body_id(j.integer()?))
                    })
                }
                "active" if active.is_none() => {
                    active = Some(if j.take("true") {
                        true
                    } else {
                        j.expect("false")?;
                        false
                    })
                }
                "target" if target.is_none() => {
                    j.expect("[")?;
                    let mut xyz = [0f64; 3];
                    for (i, v) in xyz.iter_mut().enumerate() {
                        if i != 0 {
                            j.expect(",")?;
                        }
                        *v = j.number()?.parse().map_err(|_| MALFORMED)?;
                        if !v.is_finite() {
                            return Err(PhysicsError::NonFinite);
                        }
                    }
                    j.expect("]")?;
                    target = Some(xyz);
                }
                _ => return Err(MALFORMED),
            }
            if j.take("}") {
                break;
            }
            j.expect(",")?;
        }
        j.whitespace();
        if !j.0.is_empty() {
            return Err(MALFORMED);
        }
        match (name, count, tick, id, target, active) {
            (Some("pause"), None, None, None, None, None) => Ok(Self::Pause),
            (Some("resume"), None, None, None, None, None) => Ok(Self::Resume),
            (Some("step"), Some(count), None, None, None, None) => Ok(Self::Step { count }),
            (Some("scrub"), None, Some(tick), None, None, None) => Ok(Self::Scrub { tick }),
            (Some("select"), None, None, Some(body_id), None, None) => Ok(Self::Select { body_id }),
            (Some("pick_drag"), None, None, Some(Some(body_id)), Some(target), Some(active)) => {
                Ok(Self::PickDrag {
                    body_id,
                    target,
                    active,
                })
            }
            _ => Err(MALFORMED),
        }
    }
}
// Only the command grammar is supported. No recursion or temporary strings.
struct Json<'a>(&'a str);
impl<'a> Json<'a> {
    fn whitespace(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\r', '\n', '\t']);
    }
    fn take(&mut self, s: &str) -> bool {
        self.whitespace();
        if let Some(rest) = self.0.strip_prefix(s) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, s: &str) -> Result<()> {
        self.take(s).then_some(()).ok_or(MALFORMED)
    }
    fn string(&mut self) -> Result<&'a str> {
        self.expect("\"")?;
        let (s, rest) = self.0.split_once('"').ok_or(MALFORMED)?;
        self.0 = rest;
        Ok(s)
    }
    fn integer(&mut self) -> Result<u64> {
        self.whitespace();
        let s = if self.0.starts_with('"') {
            self.string()?
        } else {
            self.number()?
        };
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(MALFORMED);
        }
        s.parse().map_err(|_| MALFORMED)
    }
    fn number(&mut self) -> Result<&'a str> {
        self.whitespace();
        let start = self.0;
        let mut s = start.strip_prefix('-').unwrap_or(start);
        fn digits(s: &str) -> Result<&str> {
            let rest = s.trim_start_matches(|c: char| c.is_ascii_digit());
            (rest.len() < s.len()).then_some(rest).ok_or(MALFORMED)
        }
        s = if let Some(rest) = s.strip_prefix('0') {
            rest
        } else {
            digits(s)?
        };
        if let Some(rest) = s.strip_prefix('.') {
            s = digits(rest)?;
        }
        if let Some(rest) = s.strip_prefix(['e', 'E']) {
            s = digits(rest.strip_prefix(['+', '-']).unwrap_or(rest))?;
        }
        self.0 = s;
        Ok(&start[..start.len() - s.len()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn json_preserves_unsafe_integer_body_ids_as_decimal() {
        let mut frame = LiveInspectorFrame::default();
        for id in [(1_u64 << 53) - 1, (1_u64 << 53) + 1] {
            frame.bodies.push(LiveInspectorBody {
                id,
                kind: 2,
                awake: true,
                pos: [0.0; 3],
                rot: [0.0, 0.0, 0.0, 1.0],
                vel: [0.0; 3],
                half_extents: [0.5; 3],
                local_center: [0.0; 3],
                local_com: [0.0; 3],
            });
        }
        let json = frame.to_json();
        assert!(json.contains(r#""id":9007199254740991,"kind""#));
        assert!(json.contains(r#""id":9007199254740993,"id_exact":"9007199254740993""#));
    }

    #[test]
    fn json_string_escaping_and_canonical_numbers() {
        let frame = LiveInspectorFrame {
            v: LIVE_INSPECTOR_PROTOCOL_VERSION,
            dim: 3,
            tick: 42,
            digest: [0x0A; 32],
            label: "demo \"quote\" \\slash\nline\t\u{0007}".into(),
            fixed_dt: -0.0,
            profile: LiveInspectorProfile {
                broadphase_us: 10,
                narrowphase_us: 20,
                solver_us: 30,
                total_us: 65,
            },
            stats: LiveInspectorStats {
                bodies: 1,
                awake: 1,
                sleeping: 0,
                contacts: 2,
                joints: 0,
            },
            bodies: alloc::vec![LiveInspectorBody {
                id: 7,
                kind: 2,
                awake: true,
                pos: [-0.0, 1.5, f32::NAN],
                rot: [0.0, 0.0, 0.0, 1.0],
                vel: [0.0, -2.0, 0.0],
                half_extents: [0.5, 0.5, 0.5],
                local_center: [0.25, 0.0, 0.0],
                local_com: [-0.0, -0.25, 0.0],
            }],
            ..Default::default()
        };
        let json = frame.to_json();
        assert!(json.contains("\"v\":1,\"dim\":3,\"tick\":42"));
        assert!(json.contains("\"label\":\"demo \\\"quote\\\" \\\\slash\\nline\\t\\u0007\""));
        assert!(json.contains("\"fixed_dt\":0,"));
        assert!(json.contains("\"pos\":[0,1.5,0]"));
        assert!(json.contains("\"center\":[0.25,1.5,0]"));
        assert!(json.contains("\"com\":[0,1.25,0]"));
        assert!(!json.contains("NaN"));
        assert!(!json.contains("-0"));
    }

    #[test]
    fn commands_roundtrip_and_reject_malformed_input() {
        use LiveInspectorCommand::*;
        let id = BodyId::from_raw(u32::MAX, 7);
        for cmd in [
            Pause,
            Resume,
            Step { count: u32::MAX },
            Scrub { tick: u64::MAX },
            Select { body_id: None },
            Select { body_id: Some(id) },
            PickDrag {
                body_id: id,
                target: [-2.5, 1e100, 1e-100],
                active: true,
            },
            PickDrag {
                body_id: id,
                target: [0.; 3],
                active: false,
            },
        ] {
            let mut text = String::new();
            cmd.write_json(&mut text).unwrap();
            assert_eq!(LiveInspectorCommand::from_json(&text), Ok(cmd));
            let mut bytes = Vec::new();
            cmd.write_binary(&mut bytes).unwrap();
            assert_eq!(LiveInspectorCommand::from_binary(&bytes), Ok(cmd));
            for i in 0..bytes.len() {
                assert!(LiveInspectorCommand::from_binary(&bytes[..i]).is_err());
            }
            bytes.push(0);
            assert!(LiveInspectorCommand::from_binary(&bytes).is_err());
        }
        assert_eq!(
            LiveInspectorCommand::from_json(r#" { "tick": 99, "cmd": "scrub" } "#),
            Ok(Scrub { tick: 99 })
        );
        for input in [
            r#"{"cmd":"pause","cmd":"step"}"#,
            r#"{"cmd":"pause"}x"#,
            r#"{"cmd":"pause","count":0}"#,
            r#"{"cmd":"step","count":01}"#,
            r#"{"cmd":"step","count":4294967296}"#,
            r#"{"cmd":"select"}"#,
            r#"{"cmd":"pick_drag","body_id":1,"target":[0,1,1e999],"active":true}"#,
        ] {
            assert!(LiveInspectorCommand::from_json(input).is_err(), "{input}");
        }
        assert!(LiveInspectorCommand::from_binary(&[4, 2]).is_err());
        let invalid = PickDrag {
            body_id: id,
            target: [f64::NAN; 3],
            active: true,
        };
        assert!(invalid.write_json(&mut String::new()).is_err());
        assert!(invalid.write_binary(&mut Vec::new()).is_err());
    }

    #[test]
    fn keyframe_and_incremental_telemetry_roundtrip() {
        use crate::delta::{DeltaFrame3d, decode_delta_3d, encode_delta_3d};
        use LiveInspectorGeometry::*;
        let mut f = LiveInspectorFrame {
            v: 1,
            dim: 3,
            tick: 13,
            origin: [1e9, -1., 3.],
            label: "test".into(),
            fixed_dt: 1.0 / 60.0,
            ..Default::default()
        };
        f.stats.joints = 7;
        f.telemetry.awake_islands = 8;
        f.telemetry.sleeping_islands = 2;
        f.telemetry.extensions.push(LiveInspectorExtension {
            id: 2,
            value: u64::MAX,
        });
        f.telemetry.profile = Some(core::array::from_fn(|i| i as u64 + 1));
        let zero = [0.; 3];
        let rot = [0., 0., 0., 1.];
        f.bodies.push(LiveInspectorBody {
            id: 1,
            kind: 2,
            awake: true,
            pos: zero,
            rot,
            vel: zero,
            half_extents: [1.; 3],
            local_center: zero,
            local_com: zero,
        });
        f.stats.bodies = 1;
        for (i, geometry) in [
            Empty,
            Ball {
                center: zero,
                radius: 1.,
            },
            Box {
                half_extents: [1.; 3],
            },
            Capsule {
                a: zero,
                b: [1.; 3],
                radius_a: 1.,
                radius_b: 2.,
            },
            Cylinder {
                half_height: 1.,
                top_radius: 1.,
                bottom_radius: 2.,
            },
            Segment {
                a: zero,
                b: [1.; 3],
                chain: true,
            },
            Convex { vertices: 7 },
            Mesh {
                vertices: 10,
                triangles: 3,
            },
            HeightField { rows: 4, cols: 5 },
            Voxels {
                dims: [3, 4, 5],
                voxel_size: [0.5; 3],
            },
            HalfSpace {
                normal: [0., 1., 0.],
                offset: 1.,
            },
            RoundedTaperedCylinder {
                half_height: 1.,
                top_radius: 0.5,
                bottom_radius: 1.0,
                convex_radius: 0.1,
            },
        ]
        .into_iter()
        .enumerate()
        {
            f.shapes.push(LiveInspectorShape {
                id: i as u64 + 1,
                body_id: 1,
                pos: zero,
                rot,
                geometry,
            });
        }
        let mut out = Vec::new();
        let mut decoded = LiveInspectorFrame::default();
        f.write_binary(None, &mut out).unwrap();
        assert_eq!(&out[..8], b"BARYXLI1");
        assert_eq!(decoded.decode_binary_into(&out), Ok(None));
        assert_eq!(decoded, f);
        let mut again = Vec::new();
        decoded.write_binary(None, &mut again).unwrap();
        assert_eq!(again, out);
        let d = DeltaFrame3d {
            base_tick: 12,
            target_tick: 13,
            ..Default::default()
        };
        let mut packet = Vec::new();
        encode_delta_3d(&d, &mut packet).unwrap();
        f.write_binary(Some(&packet), &mut out).unwrap();
        let raw = decoded.decode_binary_into(&out).unwrap().unwrap();
        assert_eq!(raw, packet);
        assert_eq!(decode_delta_3d(raw, DeltaLimits::default()).unwrap(), d);
        f.bodies.clear();
        assert_eq!(decoded, f);
        for n in 0..out.len() {
            assert!(decoded.decode_binary_into(&out[..n]).is_err());
        }
        out.push(0);
        assert!(decoded.decode_binary_into(&out).is_err());
        out.pop();
        out[11] ^= 1;
        assert!(decoded.decode_binary_into(&out).is_err());
        f.is_f64 = true;
        assert!(f.write_binary(Some(&packet), &mut out).is_err());
        f.is_f64 = false;
        packet[60] ^= 1;
        assert!(f.write_binary(Some(&packet), &mut out).is_err());
    }

    #[test]
    fn nine_thousand_boxes_fit_default_queue() {
        let mut f = LiveInspectorFrame {
            dim: 3,
            v: 1,
            fixed_dt: 1.0 / 60.0,
            ..Default::default()
        };
        let rot = [0., 0., 0., 1.];
        for id in 1..=9000 {
            f.bodies.push(LiveInspectorBody {
                id,
                kind: 2,
                awake: true,
                pos: [0.; 3],
                rot,
                vel: [0.; 3],
                half_extents: [1.; 3],
                local_center: [0.; 3],
                local_com: [0.; 3],
            });
            f.shapes.push(LiveInspectorShape {
                id,
                body_id: id,
                pos: [0.; 3],
                rot,
                geometry: LiveInspectorGeometry::Box {
                    half_extents: [1.; 3],
                },
            });
        }
        f.stats.bodies = 9000;
        let mut out = Vec::new();
        f.write_binary(None, &mut out).unwrap();
        assert!(out.len() + 10 <= 2 << 20);
    }

    #[test]
    fn binary_limits_validation_and_write_atomicity() {
        let mut f = LiveInspectorFrame {
            v: 1,
            dim: 3,
            tick: 7,
            fixed_dt: 1.0 / 60.0,
            label: "ok".into(),
            ..Default::default()
        };
        f.bodies.push(LiveInspectorBody {
            id: 1,
            kind: 2,
            awake: true,
            pos: [0.; 3],
            rot: [0., 0., 0., 1.],
            vel: [0.; 3],
            half_extents: [0.5; 3],
            local_center: [0.; 3],
            local_com: [0.; 3],
        });
        f.shapes.push(LiveInspectorShape {
            id: 1,
            body_id: 1,
            pos: [0.; 3],
            rot: [0., 0., 0., 1.],
            geometry: LiveInspectorGeometry::Ball {
                center: [0.; 3],
                radius: 0.5,
            },
        });
        let mut valid = Vec::new();
        f.write_binary(None, &mut valid).unwrap();

        let mut dst = LiveInspectorFrame::default();
        assert_eq!(
            dst.decode_binary_with_limits_into(
                &valid,
                BinaryLimits {
                    max_total_bytes: valid.len() - 1,
                    ..BinaryLimits::default()
                }
            ),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::TotalBytes,
                limit: valid.len() - 1,
                requested: valid.len(),
            })
        );
        assert_eq!(
            dst.decode_binary_with_limits_into(
                &valid,
                BinaryLimits {
                    max_bodies: 0,
                    ..BinaryLimits::default()
                }
            ),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Bodies,
                limit: 0,
                requested: 1,
            })
        );
        assert_eq!(
            dst.decode_binary_with_limits_into(
                &valid,
                BinaryLimits {
                    max_shapes: 0,
                    ..BinaryLimits::default()
                }
            ),
            Err(PhysicsError::BinaryLimitExceeded {
                kind: BinaryLimitKind::Shapes,
                limit: 0,
                requested: 1,
            })
        );

        let sentinel = alloc::vec![0xAA, 0xBB, 0xCC];
        let mut preserved = sentinel.clone();
        let mut bad_exact = f.clone();
        bad_exact.world_positions.push([0.0; 3]);
        assert_eq!(
            bad_exact.write_binary(None, &mut preserved),
            Err(PhysicsError::InvalidParameter)
        );
        assert_eq!(preserved, sentinel);

        let mut cmd_buf = sentinel.clone();
        assert_eq!(
            LiveInspectorCommand::PickDrag {
                body_id: BodyId::from_raw(3, 1),
                target: [f64::NAN, 0.0, 0.0],
                active: true,
            }
            .write_binary(&mut cmd_buf),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(cmd_buf, sentinel);

        let mut bad_dt = valid.clone();
        bad_dt[75..79].copy_from_slice(&0.0_f32.to_le_bytes());
        assert_eq!(
            dst.decode_binary_into(&bad_dt),
            Err(PhysicsError::BinaryMalformed)
        );

        let mut bad_kind = valid.clone();
        let body_kind_off = 75 + 4 + (4 + 2) + 32 + 20 + 8 + 1 + 4 + 8;
        assert_eq!(bad_kind[body_kind_off], 2);
        bad_kind[body_kind_off] = 255;
        assert_eq!(
            dst.decode_binary_into(&bad_kind),
            Err(PhysicsError::BinaryMalformed)
        );

        let mut bad_radius = valid.clone();
        let rad_needle = 0.5_f32.to_le_bytes();
        let last_half = bad_radius
            .windows(4)
            .rposition(|w| w == rad_needle)
            .expect("ball radius present");
        bad_radius[last_half..last_half + 4].copy_from_slice(&(-1.0_f32).to_le_bytes());
        assert_eq!(
            dst.decode_binary_into(&bad_radius),
            Err(PhysicsError::BinaryMalformed)
        );
    }
}
