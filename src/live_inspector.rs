//! Deterministic `#![no_std]` Live Inspector wire protocol (JSON v1) and `std`-gated zero-dependency
//! RFC 6455 WebSocket broadcaster.
//!
//! Matches the wire schema shared with the Baryx Website Replayer (`v: 1`), enabling live browser
//! visualization of desktop `World2d`, `World2dF64`, `World3d`, and `World3dF64` simulations
//! without adding external crates or blocking the physics thread.

use alloc::{string::String, vec::Vec};
use core::fmt::Write as _;

/// Wire protocol schema version emitted in every [`LiveInspectorFrame`].
pub const LIVE_INSPECTOR_PROTOCOL_VERSION: u32 = 1;

/// Timing telemetry embedded inside a [`LiveInspectorFrame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveInspectorProfile {
    /// Broadphase / tree maintenance time in microseconds.
    pub broadphase_us: u64,
    /// Narrowphase time in microseconds.
    pub narrowphase_us: u64,
    /// Solver time in microseconds.
    pub solver_us: u64,
    /// Total step time in microseconds.
    pub total_us: u64,
}

/// Entity and constraint counters embedded inside a [`LiveInspectorFrame`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveInspectorStats {
    /// Total live bodies.
    pub bodies: u32,
    /// Live awake dynamic bodies.
    pub awake: u32,
    /// Live sleeping dynamic bodies.
    pub sleeping: u32,
    /// Live contact points.
    pub contacts: u32,
    /// Live joints.
    pub joints: u32,
}

/// Renderable rigid-body snapshot emitted inside [`LiveInspectorFrame::bodies`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorBody {
    /// Stable 64-bit generational handle (`BodyId::raw()`).
    pub id: u64,
    /// Mobility class: `0 = Static`, `1 = Kinematic`, `2 = Dynamic`.
    pub kind: u8,
    /// Whether this body is currently awake.
    pub awake: bool,
    /// World (or origin-relative) position `[x, y, z]` in `m` (for 2D: `[x, y, 0.0]`).
    pub pos: [f32; 3],
    /// Unit orientation quaternion `[qx, qy, qz, qw]` (for 2D: `[0.0, 0.0, sin(a/2), cos(a/2)]`).
    pub rot: [f32; 4],
    /// Linear velocity `[vx, vy, vz]` in `m/s` (for 2D: `[vx, vy, 0.0]`).
    pub vel: [f32; 3],
    /// Local bounding half-extents `[hx, hy, hz]` in `m` (for 2D: `[hx, hy, 0.1]`).
    pub half_extents: [f32; 3],
    /// World (or origin-relative) union shape AABB center `[cx, cy, cz]` in `m` (for 2D: `[cx, cy, 0.0]`).
    pub center: [f32; 3],
    /// World (or origin-relative) body center of mass `[mx, my, mz]` in `m` (for 2D: `[mx, my, 0.0]`).
    pub com: [f32; 3],
}

/// A solved contact witness in the camera-relative frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorContact {
    /// Witness position in meters.
    pub point: [f32; 3],
    /// Unit normal in canonical shape order.
    pub normal: [f32; 3],
    /// Compressive impulse in newton seconds.
    pub normal_impulse: f32,
}

/// Camera-relative bounds of one mounted static chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorChunk {
    /// Lower corner in meters.
    pub min: [f32; 3],
    /// Upper corner in meters.
    pub max: [f32; 3],
}

/// Camera-relative debug overlay segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInspectorLine {
    /// Start point in meters.
    pub a: [f32; 3],
    /// End point in meters.
    pub b: [f32; 3],
    /// Packed RGBA color with alpha in the low byte.
    pub color: u32,
}

/// Self-contained JSON-serializable Live Inspector frame (`v: 1`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveInspectorFrame {
    /// Wire schema version (always [`LIVE_INSPECTOR_PROTOCOL_VERSION`]).
    pub v: u32,
    /// World dimension (`2` or `3`).
    pub dim: u8,
    /// Monotonic simulation tick index.
    pub tick: u64,
    /// Canonical 256-bit `ExactInternal` BLAKE3 digest.
    pub digest: [u8; 32],
    /// Session or world label.
    pub label: String,
    /// Fixed timestep in seconds (`s`).
    pub fixed_dt: f32,
    /// Step timing breakdown in microseconds.
    pub profile: LiveInspectorProfile,
    /// Entity and constraint counters.
    pub stats: LiveInspectorStats,
    /// Sorted live bodies (ascending by `id`).
    pub bodies: Vec<LiveInspectorBody>,
    /// Contact witnesses, omitted from JSON when empty.
    pub contacts: Vec<LiveInspectorContact>,
    /// Mounted static chunk bounds, omitted from JSON when empty.
    pub chunks: Vec<LiveInspectorChunk>,
    /// Host or fracture overlays, omitted from JSON when empty.
    pub lines: Vec<LiveInspectorLine>,
}

#[cfg(feature = "3d")]
fn xyz(value: baryx_foundation::math::Vec3) -> [f32; 3] {
    [value.x, value.y, value.z]
}

#[cfg(feature = "3d")]
impl baryx_3d::DebugDraw3d for LiveInspectorFrame {
    fn line(&mut self, a: baryx_3d::Vec3, b: baryx_3d::Vec3, color: u32) {
        self.lines.push(LiveInspectorLine {
            a: xyz(a),
            b: xyz(b),
            color,
        });
    }
    fn point(&mut self, _: baryx_3d::Vec3, _: f32, _: u32) {}
}

impl LiveInspectorFrame {
    /// Append fracture bonds using the same camera origin as frame capture.
    #[cfg(feature = "3d")]
    pub fn push_fracture_stress<P: baryx_3d::WorldPos3>(
        &mut self,
        world: &baryx_3d::World3dCore<P>,
        origin: baryx_foundation::math::DVec3,
        fracture: &baryx_3d::FractureSystem3d,
    ) {
        fracture.debug_draw(world, origin, self);
    }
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
            out.push_str(",\"kind\":");
            let _ = write!(out, "{}", b.kind);
            out.push_str(",\"awake\":");
            out.push_str(if b.awake { "true" } else { "false" });
            out.push_str(",\"pos\":[");
            write_json_f32(out, b.pos[0]);
            out.push(',');
            write_json_f32(out, b.pos[1]);
            out.push(',');
            write_json_f32(out, b.pos[2]);
            out.push_str("],\"rot\":[");
            write_json_f32(out, b.rot[0]);
            out.push(',');
            write_json_f32(out, b.rot[1]);
            out.push(',');
            write_json_f32(out, b.rot[2]);
            out.push(',');
            write_json_f32(out, b.rot[3]);
            out.push_str("],\"vel\":[");
            write_json_f32(out, b.vel[0]);
            out.push(',');
            write_json_f32(out, b.vel[1]);
            out.push(',');
            write_json_f32(out, b.vel[2]);
            out.push_str("],\"half_extents\":[");
            write_json_f32(out, b.half_extents[0]);
            out.push(',');
            write_json_f32(out, b.half_extents[1]);
            out.push(',');
            write_json_f32(out, b.half_extents[2]);
            out.push_str("],\"center\":[");
            write_json_f32(out, b.center[0]);
            out.push(',');
            write_json_f32(out, b.center[1]);
            out.push(',');
            write_json_f32(out, b.center[2]);
            out.push_str("],\"com\":[");
            write_json_f32(out, b.com[0]);
            out.push(',');
            write_json_f32(out, b.com[1]);
            out.push(',');
            write_json_f32(out, b.com[2]);
            out.push_str("]}");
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

/// Captures a [`LiveInspectorFrame`] from a 2D [`baryx_2d::World2d`].
///
/// Body positions, shape centers, and centers of mass are reported in meters (`m`) and linear
/// velocities in meters per second (`m/s`).
///
/// # Errors
///
/// Propagates [`baryx_foundation::error::PhysicsError`] if computing the canonical world digest
/// fails.
#[cfg(feature = "2d")]
pub fn capture_live_frame_2d(
    world: &baryx_2d::World2d,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    let digest = world.canonical_digest(baryx_core::rollback::DigestMode::ExactInternal)?;
    Ok(frame_2d_relative(
        world,
        baryx_foundation::math::DVec2::ZERO,
        label,
        fixed_dt,
        digest,
    ))
}

/// Capture 2D telemetry relative to a double-precision origin. An unavailable
/// canonical digest is represented by all zeroes in this infallible view, and a
/// non-finite `origin` falls back to `DVec2::ZERO`.
#[cfg(feature = "2d")]
pub fn capture_live_frame_2d_relative(
    world: &baryx_2d::World2d,
    origin: baryx_foundation::math::DVec2,
    label: &str,
    fixed_dt: f32,
) -> LiveInspectorFrame {
    let origin = if origin.is_finite() {
        origin
    } else {
        baryx_foundation::math::DVec2::ZERO
    };
    let digest = world
        .canonical_digest(baryx_core::rollback::DigestMode::ExactInternal)
        .unwrap_or_default();
    frame_2d_relative(world, origin, label, fixed_dt, digest)
}

#[cfg(feature = "2d")]
fn frame_2d_relative(
    world: &baryx_2d::World2d,
    origin: baryx_foundation::math::DVec2,
    label: &str,
    fixed_dt: f32,
    digest: [u8; 32],
) -> LiveInspectorFrame {
    use alloc::collections::BTreeMap;
    use baryx_core::solver_sets::BodyType;
    use baryx_foundation::id::BodyId;
    use baryx_foundation::math::{Aabb2, DVec2, Vec2, atan2, max_f32, sin_cos};

    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[6]);

    // Compute local-space shape AABB union per body so half_extents remain rotation-invariant
    // and world-space union center matches offset shapes accurately.
    let mut local_bounds: BTreeMap<BodyId, Aabb2> = BTreeMap::new();
    world.visit_shapes(|_, owner, desc| {
        let aabb = desc.shape.compute_aabb(desc.local_transform);
        if aabb.min.x.is_finite()
            && aabb.min.y.is_finite()
            && aabb.max.x.is_finite()
            && aabb.max.y.is_finite()
            && aabb.max.x >= aabb.min.x
            && aabb.max.y >= aabb.min.y
        {
            local_bounds
                .entry(owner)
                .and_modify(|acc| *acc = acc.union(aabb))
                .or_insert(aabb);
        }
    });

    let mut bodies = Vec::with_capacity(stats.body_count);
    world.visit_bodies(|id, tf| {
        let kind = match world.body_type(id).unwrap_or(BodyType::Static) {
            BodyType::Static => 0u8,
            BodyType::Kinematic => 1u8,
            BodyType::Dynamic => 2u8,
        };
        let awake = world.is_body_awake(id).unwrap_or(false);
        let (lin, _) = world.body_velocity(id).unwrap_or((Vec2::ZERO, 0.0));
        let position = DVec2::from(tf.p);
        let relative = position.sub_to_f32(origin);
        let half_a = atan2(tf.q.sin, tf.q.cos) * 0.5;
        let (sz, cw) = sin_cos(half_a);
        let (half_extents, center) = match local_bounds.get(&id) {
            Some(b) => {
                let local_mid = (b.min + b.max) * 0.5;
                let world_mid = position.offset(tf.q.rotate(local_mid)).sub_to_f32(origin);
                (
                    [
                        max_f32((b.max.x - b.min.x) * 0.5, 0.02),
                        max_f32((b.max.y - b.min.y) * 0.5, 0.02),
                        0.1,
                    ],
                    [world_mid.x, world_mid.y, 0.0],
                )
            }
            None => ([0.25, 0.25, 0.1], [relative.x, relative.y, 0.0]),
        };
        let com_v = DVec2::from(
            world
                .body_mobility_world(id)
                .map_or(tf.p, |(com, _, _)| com),
        )
        .sub_to_f32(origin);
        bodies.push(LiveInspectorBody {
            id: id.raw(),
            kind,
            awake,
            pos: [relative.x, relative.y, 0.0],
            rot: [0.0, 0.0, sz, cw],
            vel: [lin.x, lin.y, 0.0],
            half_extents,
            center,
            com: [com_v.x, com_v.y, 0.0],
        });
    });
    bodies.sort_unstable_by_key(|b| b.id);

    LiveInspectorFrame {
        v: LIVE_INSPECTOR_PROTOCOL_VERSION,
        dim: 2,
        tick: world.step_index(),
        digest,
        label: String::from(label),
        fixed_dt,
        profile: LiveInspectorProfile {
            broadphase_us: broadphase_ns / 1_000,
            narrowphase_us: prof.nanos[1] / 1_000,
            solver_us: prof.nanos[4] / 1_000,
            total_us: total_ns / 1_000,
        },
        stats: LiveInspectorStats {
            bodies: stats.body_count.min(u32::MAX as usize) as u32,
            awake: stats.awake_dynamic_body_count.min(u32::MAX as usize) as u32,
            sleeping: stats.sleeping_dynamic_body_count.min(u32::MAX as usize) as u32,
            contacts: stats.contact_point_count.min(u32::MAX as usize) as u32,
            joints: stats.joint_count.min(u32::MAX as usize) as u32,
        },
        bodies,
        ..Default::default()
    }
}

/// Captures a [`LiveInspectorFrame`] from a hybrid double-precision [`baryx_2d::World2dF64`]
/// projected relative to `origin` (`m`) in `f64` before narrowing to `f32` for JSON transport.
///
/// Body positions, shape centers, and centers of mass are reported relative to `origin` in meters
/// (`m`), and linear velocities in meters per second (`m/s`).
///
/// # Errors
///
/// Returns [`baryx_foundation::error::PhysicsError::NonFinite`] if `origin` is non-finite, or
/// propagates digest computation errors.
#[cfg(all(feature = "2d", feature = "f64-world"))]
pub fn capture_live_frame_2d_f64(
    world: &baryx_2d::World2dF64,
    origin: baryx_foundation::math::DVec2,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    use alloc::collections::BTreeMap;
    use baryx_core::rollback::DigestMode;
    use baryx_core::solver_sets::BodyType;
    use baryx_foundation::error::PhysicsError;
    use baryx_foundation::id::BodyId;
    use baryx_foundation::math::{Aabb2, Vec2, atan2, max_f32, sin_cos};

    if !origin.is_finite() {
        return Err(PhysicsError::NonFinite);
    }

    let digest = world.canonical_digest(DigestMode::ExactInternal)?;
    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[6]);

    let mut local_bounds: BTreeMap<BodyId, Aabb2> = BTreeMap::new();
    world.inner().visit_shapes(|_, owner, desc| {
        let aabb = desc.shape.compute_aabb(desc.local_transform);
        if aabb.min.x.is_finite()
            && aabb.min.y.is_finite()
            && aabb.max.x.is_finite()
            && aabb.max.y.is_finite()
            && aabb.max.x >= aabb.min.x
            && aabb.max.y >= aabb.min.y
        {
            local_bounds
                .entry(owner)
                .and_modify(|acc| *acc = acc.union(aabb))
                .or_insert(aabb);
        }
    });

    let mut bodies = Vec::with_capacity(stats.body_count);
    world.visit_bodies_f64(|id, tf| {
        let kind = match world.inner().body_type(id).unwrap_or(BodyType::Static) {
            BodyType::Static => 0u8,
            BodyType::Kinematic => 1u8,
            BodyType::Dynamic => 2u8,
        };
        let awake = world.inner().is_body_awake(id).unwrap_or(false);
        let (lin, _) = world.inner().body_velocity(id).unwrap_or((Vec2::ZERO, 0.0));
        let half_a = atan2(tf.q.sin, tf.q.cos) * 0.5;
        let (sz, cw) = sin_cos(half_a);
        let rel_p = tf.p.sub_to_f32(origin);
        let (half_extents, center) = match local_bounds.get(&id) {
            Some(b) => {
                let local_mid = (b.min + b.max) * 0.5;
                let world_mid = tf.p.offset(tf.q.rotate(local_mid));
                let rel_mid = world_mid.sub_to_f32(origin);
                (
                    [
                        max_f32((b.max.x - b.min.x) * 0.5, 0.02),
                        max_f32((b.max.y - b.min.y) * 0.5, 0.02),
                        0.1,
                    ],
                    [rel_mid.x, rel_mid.y, 0.0],
                )
            }
            None => ([0.25, 0.25, 0.1], [rel_p.x, rel_p.y, 0.0]),
        };
        let com_w = world
            .body_mobility_world(id)
            .map_or(tf.p, |(com, _, _)| com);
        let rel_com = com_w.sub_to_f32(origin);
        bodies.push(LiveInspectorBody {
            id: id.raw(),
            kind,
            awake,
            pos: [rel_p.x, rel_p.y, 0.0],
            rot: [0.0, 0.0, sz, cw],
            vel: [lin.x, lin.y, 0.0],
            half_extents,
            center,
            com: [rel_com.x, rel_com.y, 0.0],
        });
    });
    bodies.sort_unstable_by_key(|b| b.id);

    Ok(LiveInspectorFrame {
        v: LIVE_INSPECTOR_PROTOCOL_VERSION,
        dim: 2,
        tick: world.step_index(),
        digest,
        label: String::from(label),
        fixed_dt,
        profile: LiveInspectorProfile {
            broadphase_us: broadphase_ns / 1_000,
            narrowphase_us: prof.nanos[1] / 1_000,
            solver_us: prof.nanos[4] / 1_000,
            total_us: total_ns / 1_000,
        },
        stats: LiveInspectorStats {
            bodies: stats.body_count.min(u32::MAX as usize) as u32,
            awake: stats.awake_dynamic_body_count.min(u32::MAX as usize) as u32,
            sleeping: stats.sleeping_dynamic_body_count.min(u32::MAX as usize) as u32,
            contacts: stats.contact_point_count.min(u32::MAX as usize) as u32,
            joints: stats.joint_count.min(u32::MAX as usize) as u32,
        },
        bodies,
        ..Default::default()
    })
}

/// Captures a [`LiveInspectorFrame`] from a 3D [`baryx_3d::World3dCore<P>`] projected relative to
/// `origin` (`m`) in `f64` before narrowing to `f32` for JSON transport.
///
/// Body positions, shape centers, and centers of mass are reported relative to `origin` in meters
/// (`m`), and linear velocities in meters per second (`m/s`).
///
/// # Errors
///
/// Returns [`baryx_foundation::error::PhysicsError::NonFinite`] if `origin` is non-finite, or
/// propagates digest computation errors.
#[cfg(feature = "3d")]
pub fn capture_live_frame_3d_relative<P: baryx_3d::WorldPos3>(
    world: &baryx_3d::World3dCore<P>,
    origin: baryx_foundation::math::DVec3,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    let mut frame = LiveInspectorFrame::default();
    capture_live_frame_3d_into(
        world,
        origin,
        label,
        fixed_dt,
        &mut LiveInspectorScratch::default(),
        &mut frame,
    )?;
    Ok(frame)
}

/// Reusable per-body bounds and half-space flags for 3D frame capture.
#[cfg(feature = "3d")]
#[derive(Default)]
pub struct LiveInspectorScratch {
    bounds: Vec<(Option<baryx_foundation::math::Aabb3>, bool)>,
}

/// Capture a fresh frame, clearing prior overlays and reusing all warmed buffers.
/// Returns a validation or digest error before modifying the output.
#[cfg(feature = "3d")]
pub fn capture_live_frame_3d_into<P: baryx_3d::WorldPos3>(
    world: &baryx_3d::World3dCore<P>,
    origin: baryx_foundation::math::DVec3,
    label: &str,
    fixed_dt: f32,
    scratch: &mut LiveInspectorScratch,
    out_frame: &mut LiveInspectorFrame,
) -> Result<(), baryx_foundation::error::PhysicsError> {
    use baryx_3d::Shape3d;
    use baryx_core::rollback::DigestMode;
    use baryx_core::solver_sets::BodyType;
    use baryx_foundation::error::PhysicsError;

    use baryx_foundation::math::{Aabb3, Vec3, max_f32};

    if !origin.is_finite() {
        return Err(PhysicsError::NonFinite);
    }

    let digest = world.state_digest(DigestMode::ExactInternal)?;
    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[8]);

    scratch.bounds.clear();
    world.visit_shapes(|_, owner, desc| {
        let index = owner.index as usize;
        if index >= scratch.bounds.len() {
            scratch.bounds.resize(index + 1, (None, false));
        }
        let (bounds, halfspace) = &mut scratch.bounds[index];
        if matches!(desc.shape.baked(), Shape3d::HalfSpace(_)) {
            *halfspace = true;
            return;
        }
        let aabb = desc.shape.compute_aabb(desc.local_transform);
        if aabb.min.x.is_finite()
            && aabb.min.y.is_finite()
            && aabb.min.z.is_finite()
            && aabb.max.x.is_finite()
            && aabb.max.y.is_finite()
            && aabb.max.z.is_finite()
            && aabb.max.x >= aabb.min.x
            && aabb.max.y >= aabb.min.y
            && aabb.max.z >= aabb.min.z
        {
            *bounds = Some(bounds.map_or(aabb, |previous| previous.union(aabb)));
        }
    });

    let bodies = &mut out_frame.bodies;
    bodies.clear();
    bodies.reserve(stats.body_count);
    world.visit_bodies(|id, pose| {
        let kind = match world.body_type(id).unwrap_or(BodyType::Static) {
            BodyType::Static => 0u8,
            BodyType::Kinematic => 1u8,
            BodyType::Dynamic => 2u8,
        };
        let awake = world.is_body_awake(id).unwrap_or(false);
        let (lin, _) = world.body_velocity(id).unwrap_or((Vec3::ZERO, Vec3::ZERO));
        let pos_d = pose.p.to_dvec3();
        let rel_p = pos_d.sub_to_f32(origin);
        let (half_extents, center) = match scratch
            .bounds
            .get(id.index as usize)
            .copied()
            .unwrap_or_default()
        {
            (Some(b), _) => {
                let local_mid = (b.min + b.max) * 0.5;
                let rel_mid = pos_d.offset(pose.q.rotate(local_mid)).sub_to_f32(origin);
                (
                    [
                        max_f32((b.max.x - b.min.x) * 0.5, 0.02),
                        max_f32((b.max.y - b.min.y) * 0.5, 0.02),
                        max_f32((b.max.z - b.min.z) * 0.5, 0.02),
                    ],
                    [rel_mid.x, rel_mid.y, rel_mid.z],
                )
            }
            (None, true) => ([20.0, 0.1, 20.0], [rel_p.x, rel_p.y, rel_p.z]),
            (None, false) => ([0.25, 0.25, 0.25], [rel_p.x, rel_p.y, rel_p.z]),
        };
        let com_d = world
            .body_mobility_world(id)
            .map_or(pos_d, |(com, _, _)| com.to_dvec3());
        let rel_com = com_d.sub_to_f32(origin);
        bodies.push(LiveInspectorBody {
            id: id.raw(),
            kind,
            awake,
            pos: [rel_p.x, rel_p.y, rel_p.z],
            rot: [pose.q.x, pose.q.y, pose.q.z, pose.q.w],
            vel: [lin.x, lin.y, lin.z],
            half_extents,
            center,
            com: [rel_com.x, rel_com.y, rel_com.z],
        });
    });
    bodies.sort_unstable_by_key(|b| b.id);

    let contacts = &mut out_frame.contacts;
    contacts.clear();
    contacts.reserve(stats.contact_point_count);
    world.visit_relative_contacts(origin, |_, _, manifold| {
        for point in manifold.points() {
            contacts.push(LiveInspectorContact {
                point: xyz(point.point),
                normal: xyz(manifold.normal),
                normal_impulse: point.normal_impulse,
            });
        }
    });
    let chunks = &mut out_frame.chunks;
    chunks.clear();
    chunks.reserve(stats.static_chunk_count);
    world.visit_static_chunks(|_, chunk| {
        let bounds = Aabb3::from_f64_offset(chunk.tree.root_bounds(), chunk.origin - origin);
        chunks.push(LiveInspectorChunk {
            min: xyz(bounds.min),
            max: xyz(bounds.max),
        });
    });
    out_frame.lines.clear();
    out_frame.label.clear();
    out_frame.label.push_str(label);
    out_frame.v = LIVE_INSPECTOR_PROTOCOL_VERSION;
    out_frame.dim = 3;
    out_frame.tick = world.step_index();
    out_frame.digest = digest;
    out_frame.fixed_dt = fixed_dt;
    out_frame.profile = LiveInspectorProfile {
        broadphase_us: broadphase_ns / 1_000,
        narrowphase_us: prof.nanos[1] / 1_000,
        solver_us: prof.nanos[5] / 1_000,
        total_us: total_ns / 1_000,
    };
    out_frame.stats = LiveInspectorStats {
        bodies: stats.body_count.min(u32::MAX as usize) as u32,
        awake: stats.awake_dynamic_body_count.min(u32::MAX as usize) as u32,
        sleeping: stats.sleeping_dynamic_body_count.min(u32::MAX as usize) as u32,
        contacts: stats.contact_point_count.min(u32::MAX as usize) as u32,
        joints: stats.joint_count.min(u32::MAX as usize) as u32,
    };
    Ok(())
}

/// Captures a [`LiveInspectorFrame`] from a 3D [`baryx_3d::World3d`].
///
/// Body positions, shape centers, and centers of mass are reported in meters (`m`) and linear
/// velocities in meters per second (`m/s`).
///
/// # Errors
///
/// Propagates [`baryx_foundation::error::PhysicsError`] if computing the canonical world digest
/// fails.
#[cfg(feature = "3d")]
pub fn capture_live_frame_3d(
    world: &baryx_3d::World3d,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    capture_live_frame_3d_relative(world, baryx_foundation::math::DVec3::ZERO, label, fixed_dt)
}

/// Captures a [`LiveInspectorFrame`] from a hybrid double-precision [`baryx_3d::World3dF64`]
/// projected relative to `origin` (`m`).
///
/// # Errors
///
/// Returns [`baryx_foundation::error::PhysicsError::NonFinite`] if `origin` is non-finite, or
/// propagates digest computation errors.
#[cfg(all(feature = "3d", feature = "f64-world"))]
pub fn capture_live_frame_3d_f64(
    world: &baryx_3d::World3dF64,
    origin: baryx_foundation::math::DVec3,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    capture_live_frame_3d_relative(world, origin, label, fixed_dt)
}

/// Zero-dependency, `#![forbid(unsafe_code)]`, non-blocking RFC 6455 WebSocket broadcaster.
#[cfg(feature = "std")]
mod ws_server {
    use super::LiveInspectorFrame;
    use alloc::{string::String, vec::Vec};
    use std::io::{self, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
    use std::time::{Duration, Instant};

    const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const MAX_HANDSHAKE_BYTES: usize = 4096;
    const MAX_READ_BUF_BYTES: usize = 16_384;
    const MAX_POLL_READ_BYTES: usize = 65_536;
    const MAX_OUTBOUND_QUEUE_BYTES: usize = 2 << 20;
    const MIN_OUTBOUND_QUEUE_BYTES: usize = 512;
    const DEFAULT_MAX_CLIENTS: usize = 16;
    const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
    const CLOSING_TIMEOUT: Duration = Duration::from_secs(2);

    /// Pure safe Rust SHA-1 (FIPS 180-4) used exclusively for RFC 6455 `Sec-WebSocket-Accept`.
    fn sha1_digest(input: &[u8]) -> [u8; 20] {
        let mut h: [u32; 5] = [
            0x6745_2301,
            0xEFCD_AB89,
            0x98BA_DCFE,
            0x1032_5476,
            0xC3D2_E1F0,
        ];

        let bit_len = (input.len() as u64).wrapping_mul(8);
        let mut msg = Vec::with_capacity(input.len() + 72);
        msg.extend_from_slice(input);
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());

        for chunk in msg.as_chunks::<64>().0 {
            let mut w = [0u32; 80];
            for (i, slot) in w.iter_mut().enumerate().take(16) {
                let off = i * 4;
                *slot = u32::from_be_bytes([
                    chunk[off],
                    chunk[off + 1],
                    chunk[off + 2],
                    chunk[off + 3],
                ]);
            }
            for i in 16..80 {
                w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
            }

            let [mut a, mut b, mut c, mut d, mut e] = h;
            for (i, &wi) in w.iter().enumerate() {
                let (f, k) = match i {
                    0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                    20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                    40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                    _ => (b ^ c ^ d, 0xCA62_C1D6),
                };
                let temp = a
                    .rotate_left(5)
                    .wrapping_add(f)
                    .wrapping_add(e)
                    .wrapping_add(k)
                    .wrapping_add(wi);
                e = d;
                d = c;
                c = b.rotate_left(30);
                b = a;
                a = temp;
            }
            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
        }

        let mut out = [0u8; 20];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn base64_encode(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        let mut i = 0;
        while i + 3 <= input.len() {
            let n =
                ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push(TABLE[(n & 0x3F) as usize] as char);
            i += 3;
        }
        let rem = input.len() - i;
        if rem == 1 {
            let n = (input[i] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        } else if rem == 2 {
            let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        out
    }

    /// Computes the RFC 6455 §1.3 `Sec-WebSocket-Accept` header value for a client key.
    pub fn compute_websocket_accept(client_key: &str) -> String {
        let mut combined = Vec::with_capacity(client_key.len() + WS_GUID.len());
        combined.extend_from_slice(client_key.as_bytes());
        combined.extend_from_slice(WS_GUID.as_bytes());
        let hash = sha1_digest(&combined);
        base64_encode(&hash)
    }

    /// Encodes a single unmasked server-to-client RFC 6455 WebSocket frame.
    pub fn encode_ws_frame(opcode: u8, payload: &[u8], out: &mut Vec<u8>) {
        out.push(0x80 | (opcode & 0x0F));
        let len = payload.len();
        if len <= 125 {
            out.push(len as u8);
        } else if len <= u16::MAX as usize {
            out.push(126);
            out.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            out.push(127);
            out.extend_from_slice(&(len as u64).to_be_bytes());
        }
        out.extend_from_slice(payload);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ClientState {
        Handshaking,
        Open,
        Closing,
    }

    struct ClientConn {
        stream: TcpStream,
        state: ClientState,
        connected_at: Instant,
        closing_since: Option<Instant>,
        read_buf: Vec<u8>,
        write_buf: Vec<u8>,
        write_pos: usize,
        max_outbound_bytes: usize,
        in_fragment: bool,
    }

    impl ClientConn {
        fn new(stream: TcpStream, max_outbound_bytes: usize) -> Self {
            Self {
                stream,
                state: ClientState::Handshaking,
                connected_at: Instant::now(),
                closing_since: None,
                read_buf: Vec::new(),
                write_buf: Vec::new(),
                write_pos: 0,
                max_outbound_bytes,
                in_fragment: false,
            }
        }

        fn has_pending_write(&self) -> bool {
            self.write_pos < self.write_buf.len()
        }

        fn enter_closing(&mut self) {
            self.state = ClientState::Closing;
            if self.closing_since.is_none() {
                self.closing_since = Some(Instant::now());
            }
        }

        fn close_with_code(&mut self, code: u16) -> bool {
            let mut close = Vec::new();
            encode_ws_frame(0x8, &code.to_be_bytes(), &mut close);
            if !self.enqueue(&close) || !self.flush_nonblocking() {
                return false;
            }
            self.enter_closing();
            true
        }

        fn enqueue(&mut self, data: &[u8]) -> bool {
            let pending = self.write_buf.len().saturating_sub(self.write_pos);
            if pending.saturating_add(data.len()) > self.max_outbound_bytes {
                return false;
            }
            if self.write_pos > 0 && self.write_pos == self.write_buf.len() {
                self.write_buf.clear();
                self.write_pos = 0;
            }
            self.write_buf.extend_from_slice(data);
            true
        }

        fn flush_nonblocking(&mut self) -> bool {
            while self.write_pos < self.write_buf.len() {
                match self.stream.write(&self.write_buf[self.write_pos..]) {
                    Ok(0) => return false,
                    Ok(n) => self.write_pos += n,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => return false,
                }
            }
            if self.write_pos > 0 && self.write_pos == self.write_buf.len() {
                self.write_buf.clear();
                self.write_pos = 0;
            } else if self.write_pos >= 8192 {
                self.write_buf.drain(..self.write_pos);
                self.write_pos = 0;
            }
            true
        }

        fn poll_lifecycle(&mut self) -> bool {
            match self.state {
                ClientState::Handshaking => {
                    if self.connected_at.elapsed() >= HANDSHAKE_TIMEOUT {
                        return false;
                    }
                    if !self.poll_read() || !self.flush_nonblocking() {
                        return false;
                    }
                    if self.state == ClientState::Closing {
                        return self.has_pending_write();
                    }
                    true
                }
                ClientState::Open => {
                    if !self.poll_read() || !self.flush_nonblocking() {
                        return false;
                    }
                    if self.state == ClientState::Closing {
                        return self.has_pending_write();
                    }
                    true
                }
                ClientState::Closing => {
                    if self
                        .closing_since
                        .is_some_and(|t| t.elapsed() >= CLOSING_TIMEOUT)
                    {
                        return false;
                    }
                    if !self.flush_nonblocking() {
                        return false;
                    }
                    self.has_pending_write()
                }
            }
        }

        fn poll_read(&mut self) -> bool {
            if self.state == ClientState::Closing {
                return true;
            }
            let mut tmp = [0u8; 2048];
            let mut total_read = 0usize;
            while total_read < MAX_POLL_READ_BYTES {
                let space = MAX_READ_BUF_BYTES.saturating_sub(self.read_buf.len());
                if space == 0 {
                    return false;
                }
                let want = tmp.len().min(space).min(MAX_POLL_READ_BYTES - total_read);
                match self.stream.read(&mut tmp[..want]) {
                    Ok(0) => return false,
                    Ok(n) => {
                        total_read += n;
                        self.read_buf.extend_from_slice(&tmp[..n]);
                        let ok = match self.state {
                            ClientState::Handshaking => self.try_complete_handshake(),
                            ClientState::Open => self.process_incoming_frames(),
                            ClientState::Closing => return true,
                        };
                        if !ok {
                            return false;
                        }
                        if self.state == ClientState::Closing {
                            return true;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => return false,
                }
            }
            true
        }

        fn try_complete_handshake(&mut self) -> bool {
            let Some(header_end) = self
                .read_buf
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|i| i + 4)
            else {
                return self.read_buf.len() <= MAX_HANDSHAKE_BYTES;
            };
            if header_end > MAX_HANDSHAKE_BYTES {
                return false;
            }
            let Ok(req) = core::str::from_utf8(&self.read_buf[..header_end]) else {
                return false;
            };
            let Some(accept) = parse_ws_upgrade_request(req) else {
                let _ = self.enqueue(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
                let _ = self.flush_nonblocking();
                self.enter_closing();
                return true;
            };

            let mut resp = String::with_capacity(160);
            resp.push_str("HTTP/1.1 101 Switching Protocols\r\n");
            resp.push_str("Upgrade: websocket\r\n");
            resp.push_str("Connection: Upgrade\r\n");
            resp.push_str("Sec-WebSocket-Accept: ");
            resp.push_str(&accept);
            resp.push_str("\r\n\r\n");

            self.read_buf.drain(..header_end);
            self.state = ClientState::Open;
            if !self.enqueue(resp.as_bytes()) {
                return false;
            }
            if !self.flush_nonblocking() {
                return false;
            }
            // Process any WebSocket frames piggybacked immediately after the HTTP upgrade.
            self.process_incoming_frames()
        }

        fn process_incoming_frames(&mut self) -> bool {
            loop {
                if self.read_buf.len() < 2 {
                    return true;
                }
                let b0 = self.read_buf[0];
                let b1 = self.read_buf[1];
                let fin = (b0 & 0x80) != 0;
                let rsv = b0 & 0x70;
                let opcode = b0 & 0x0F;
                let masked = (b1 & 0x80) != 0;
                // RFC 6455 §5.1 (client masking), §5.2 (RSV1-3 must be zero), §5.5 (control frames).
                if !masked || rsv != 0 {
                    return self.close_with_code(1002);
                }
                let valid_opcode = matches!(opcode, 0x0 | 0x1 | 0x2 | 0x8 | 0x9 | 0xA);
                if !valid_opcode {
                    return self.close_with_code(1002);
                }
                let is_control = opcode >= 0x8;
                let raw_len = b1 & 0x7F;
                if is_control && (!fin || raw_len > 125) {
                    return self.close_with_code(1002);
                }
                let mut offset = 2usize;
                let payload_len: usize = match raw_len {
                    n @ 0..=125 => n as usize,
                    126 => {
                        if self.read_buf.len() < offset + 2 {
                            return true;
                        }
                        let len =
                            u16::from_be_bytes([self.read_buf[offset], self.read_buf[offset + 1]])
                                as usize;
                        offset += 2;
                        len
                    }
                    127 => {
                        if self.read_buf.len() < offset + 8 {
                            return true;
                        }
                        let len = u64::from_be_bytes([
                            self.read_buf[offset],
                            self.read_buf[offset + 1],
                            self.read_buf[offset + 2],
                            self.read_buf[offset + 3],
                            self.read_buf[offset + 4],
                            self.read_buf[offset + 5],
                            self.read_buf[offset + 6],
                            self.read_buf[offset + 7],
                        ]);
                        offset += 8;
                        // RFC 6455 §5.2: the most significant bit of a 64-bit length MUST be 0.
                        if (len >> 63) != 0 {
                            return self.close_with_code(1002);
                        }
                        let Ok(len) = usize::try_from(len) else {
                            return self.close_with_code(1009);
                        };
                        len
                    }
                    _ => return self.close_with_code(1002),
                };
                let Some(frame_end) = offset
                    .checked_add(4)
                    .and_then(|n| n.checked_add(payload_len))
                else {
                    return self.close_with_code(1009);
                };
                if frame_end > MAX_READ_BUF_BYTES {
                    return self.close_with_code(1009);
                }
                if self.read_buf.len() < frame_end {
                    return true;
                }
                let mask = [
                    self.read_buf[offset],
                    self.read_buf[offset + 1],
                    self.read_buf[offset + 2],
                    self.read_buf[offset + 3],
                ];
                let payload_start = offset + 4;
                let mut payload = self.read_buf[payload_start..frame_end].to_vec();
                for (i, byte) in payload.iter_mut().enumerate() {
                    *byte ^= mask[i & 3];
                }
                self.read_buf.drain(..frame_end);

                match opcode {
                    // Close (RFC 6455 §5.5.1 & §7.4.1)
                    0x8 => {
                        if payload.len() == 1 {
                            return self.close_with_code(1002);
                        }
                        let reply_code: u16 = if payload.len() >= 2 {
                            let code = u16::from_be_bytes([payload[0], payload[1]]);
                            if !matches!(code, 1000..=1003 | 1007..=1011 | 3000..=4999) {
                                return self.close_with_code(1002);
                            }
                            if core::str::from_utf8(&payload[2..]).is_err() {
                                return self.close_with_code(1007);
                            }
                            code
                        } else {
                            1000
                        };
                        let mut reply = Vec::new();
                        encode_ws_frame(0x8, &reply_code.to_be_bytes(), &mut reply);
                        let _ = self.enqueue(&reply);
                        let _ = self.flush_nonblocking();
                        self.enter_closing();
                        return true;
                    }
                    // Ping -> Pong
                    0x9 => {
                        let mut pong = Vec::new();
                        encode_ws_frame(0xA, &payload, &mut pong);
                        if !self.enqueue(&pong) || !self.flush_nonblocking() {
                            return false;
                        }
                    }
                    // Continuation (RFC 6455 §5.4): only valid inside an open fragmented message.
                    0x0 => {
                        if !self.in_fragment {
                            return self.close_with_code(1002);
                        }
                        self.in_fragment = !fin;
                    }
                    // Data frames (Text / Binary): forbidden while a fragmented message is open.
                    0x1 | 0x2 => {
                        if self.in_fragment {
                            return self.close_with_code(1002);
                        }
                        self.in_fragment = !fin;
                    }
                    // Pong: ignore safely.
                    0xA => {}
                    _ => return self.close_with_code(1002),
                }
            }
        }
    }

    fn parse_ws_upgrade_request(req: &str) -> Option<String> {
        let mut lines = req.split("\r\n");
        let request_line = lines.next()?;
        let mut req_parts = request_line.split(' ');
        let method = req_parts.next()?;
        let target = req_parts.next()?;
        let version = req_parts.next()?;
        if method != "GET"
            || target.is_empty()
            || version != "HTTP/1.1"
            || req_parts.next().is_some()
        {
            return None;
        }
        let mut has_upgrade = false;
        let mut has_connection_upgrade = false;
        let mut has_version_13 = false;
        let mut key: Option<&str> = None;

        for line in lines {
            if line.is_empty() {
                break;
            }
            let (name, value) = line.split_once(':')?;
            let name = name.trim();
            let value = value.trim();
            if name.eq_ignore_ascii_case("upgrade")
                && value
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("websocket"))
            {
                has_upgrade = true;
            } else if name.eq_ignore_ascii_case("connection")
                && value
                    .split(',')
                    .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade"))
            {
                has_connection_upgrade = true;
            } else if name.eq_ignore_ascii_case("sec-websocket-version") && value == "13" {
                has_version_13 = true;
            } else if name.eq_ignore_ascii_case("sec-websocket-key")
                && !value.is_empty()
                && value.len() <= 128
            {
                key = Some(value);
            }
        }

        if has_upgrade && has_connection_upgrade && has_version_13 {
            key.map(compute_websocket_accept)
        } else {
            None
        }
    }

    /// Non-blocking RFC 6455 WebSocket server broadcasting [`LiveInspectorFrame`] JSON payloads.
    ///
    /// Designed to be polled directly on the simulation thread (`accept_pending` / `broadcast_frame`)
    /// without ever blocking physics stepping or allocating unbounded per-client buffers.
    pub struct LiveInspectorServer {
        listener: TcpListener,
        clients: Vec<ClientConn>,
        max_clients: usize,
        max_outbound_bytes: usize,
    }

    impl LiveInspectorServer {
        /// Binds a non-blocking TCP listener at `addr` (use `"127.0.0.1:0"` for an ephemeral port).
        ///
        /// # Errors
        ///
        /// Propagates [`std::io::Error`] if binding the socket or enabling non-blocking mode fails.
        pub fn bind(addr: impl ToSocketAddrs) -> io::Result<Self> {
            let listener = TcpListener::bind(addr)?;
            listener.set_nonblocking(true)?;
            Ok(Self {
                listener,
                clients: Vec::new(),
                max_clients: DEFAULT_MAX_CLIENTS,
                max_outbound_bytes: MAX_OUTBOUND_QUEUE_BYTES,
            })
        }

        /// Caps the maximum simultaneous client connections accepted by this server (default `16`).
        pub fn with_max_clients(mut self, max_clients: usize) -> Self {
            self.max_clients = max_clients.max(1);
            self
        }

        /// Caps the per-client outbound write queue in bytes (default `2 MiB`, floored safely at
        /// `512` bytes so RFC 6455 upgrade responses and control frames always fit).
        ///
        /// Slow or stalled clients whose queued outbound bytes would exceed this cap are
        /// disconnected immediately to keep physics stepping bounded.
        pub fn with_max_outbound_bytes(mut self, max_bytes: usize) -> Self {
            self.max_outbound_bytes = max_bytes.max(MIN_OUTBOUND_QUEUE_BYTES);
            self
        }

        /// Configured per-client outbound queue ceiling in bytes.
        pub fn max_outbound_bytes(&self) -> usize {
            self.max_outbound_bytes
        }

        /// Returns the bound local socket address.
        ///
        /// # Errors
        ///
        /// Propagates [`std::io::Error`] if querying the bound listener address fails.
        pub fn local_addr(&self) -> io::Result<SocketAddr> {
            self.listener.local_addr()
        }

        /// Number of open, handshaked WebSocket clients currently connected.
        pub fn client_count(&self) -> usize {
            self.clients
                .iter()
                .filter(|c| c.state == ClientState::Open)
                .count()
        }

        /// Number of TCP clients still completing the HTTP WebSocket upgrade handshake.
        pub fn pending_count(&self) -> usize {
            self.clients
                .iter()
                .filter(|c| c.state == ClientState::Handshaking)
                .count()
        }

        /// Prunes timed-out/dead/closing clients, accepts bounded queued TCP connections, drives
        /// non-blocking RFC 6455 handshakes, responds to Ping/Close control frames, and flushes
        /// queued writes.
        ///
        /// Returns the current number of open WebSocket clients.
        pub fn accept_pending(&mut self) -> usize {
            // 1. Prune timed-out Slowloris handshakes, dead sockets, and finished Closing clients
            //    BEFORE enforcing `self.max_clients` so freed slots are immediately reusable.
            self.clients.retain_mut(ClientConn::poll_lifecycle);

            // 2. Cap accept() iterations per poll so connection floods cannot stall physics.
            let prev_len = self.clients.len();
            let max_accepts = self.max_clients.saturating_mul(2).max(16);
            for _ in 0..max_accepts {
                match self.listener.accept() {
                    Ok((stream, _)) => {
                        if self.clients.len() >= self.max_clients {
                            drop(stream);
                            continue;
                        }
                        if stream.set_nonblocking(true).is_ok() {
                            let _ = stream.set_nodelay(true);
                            self.clients
                                .push(ClientConn::new(stream, self.max_outbound_bytes));
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }

            // 3. Immediately poll newly accepted sockets so ready HTTP upgrades complete on the
            //    same tick without re-polling pre-existing clients.
            if self.clients.len() > prev_len {
                let mut i = prev_len;
                while i < self.clients.len() {
                    if self.clients[i].poll_lifecycle() {
                        i += 1;
                    } else {
                        self.clients.swap_remove(i);
                    }
                }
            }

            self.client_count()
        }

        /// Serializes `frame` to canonical JSON and broadcasts it as an RFC 6455 text frame to
        /// all open WebSocket clients without blocking.
        ///
        /// Polls pending connections first and returns `0` immediately before serializing JSON
        /// whenever no open browser client is connected.
        pub fn broadcast_frame(&mut self, frame: &LiveInspectorFrame) -> usize {
            self.broadcast_lazy(|| frame.to_json())
        }

        /// Broadcasts an arbitrary UTF-8 text payload as an RFC 6455 text frame to all open clients.
        pub fn broadcast_text(&mut self, text: &str) -> usize {
            self.accept_pending();
            if self.client_count() == 0 {
                return 0;
            }
            self.broadcast_text_ready(text)
        }

        pub(super) fn broadcast_lazy(&mut self, build_text: impl FnOnce() -> String) -> usize {
            self.accept_pending();
            if self.client_count() == 0 {
                return 0;
            }
            let text = build_text();
            self.broadcast_text_ready(&text)
        }

        fn broadcast_text_ready(&mut self, text: &str) -> usize {
            let mut wire = Vec::with_capacity(text.len() + 10);
            encode_ws_frame(0x1, text.as_bytes(), &mut wire);

            let mut delivered = 0usize;
            self.clients.retain_mut(|c| {
                if c.state != ClientState::Open {
                    return c.state == ClientState::Handshaking
                        || (c.state == ClientState::Closing && c.has_pending_write());
                }
                if !c.enqueue(&wire) || !c.flush_nonblocking() {
                    return false;
                }
                delivered += 1;
                true
            });
            delivered
        }

        #[cfg(test)]
        pub(super) fn backdate_handshakes_for_test(&mut self, age: Duration) {
            for c in &mut self.clients {
                if c.state == ClientState::Handshaking {
                    c.connected_at -= age;
                }
            }
        }
    }
}

#[cfg(feature = "std")]
pub use ws_server::{LiveInspectorServer, compute_websocket_accept, encode_ws_frame};

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "std")]
    use alloc::format;

    #[cfg(all(feature = "std", feature = "3d"))]
    #[global_allocator]
    static COUNTER: baryx_core::disjoint::CountingSystem =
        baryx_core::disjoint::CountingSystem::new();

    #[cfg(feature = "2d")]
    #[test]
    fn relative_capture_subtracts_camera_before_narrowing() {
        use baryx_2d::{BodyDesc2d, Box2d, Shape2d, ShapeDesc2d, World2d};
        use baryx_foundation::math::{DVec2, Vec2};
        let mut world = World2d::new();
        let body = world
            .create_body(BodyDesc2d::static_at(Vec2::new(1.0e8, 4.)))
            .unwrap();
        let mut shape = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).unwrap()));
        shape.local_transform.p = Vec2::X * 0.5;
        world.attach_shape(body, shape).unwrap();
        let frame =
            capture_live_frame_2d_relative(&world, DVec2::new(1.0e8 + 0.25, 2.), "relative", 0.01);
        assert_eq!(frame.bodies[0].pos, [-0.25, 2., 0.]);
        assert_eq!(frame.bodies[0].center, [0.25, 2., 0.]);
        assert_eq!(
            capture_live_frame_2d(&world, "zero", 0.01).unwrap(),
            capture_live_frame_2d_relative(&world, DVec2::ZERO, "zero", 0.01)
        );
    }

    #[cfg(all(feature = "std", feature = "3d"))]
    #[test]
    fn warmed_capture_reuses_buffers_and_emits_overlays() {
        use baryx_3d::*;
        use baryx_foundation::bvh::{Bvh4Leaf3d, StaticChunkBvh4_3d};
        use baryx_foundation::math::{Aabb3, DVec3};
        if std::env::var_os("NEXTEST").is_none()
            && std::env::var_os("BARYX_ISOLATED_ALLOC_CHECK").is_none()
        {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env("BARYX_ISOLATED_ALLOC_CHECK", "1")
                .args([
                    "--exact",
                    "live_inspector::tests::warmed_capture_reuses_buffers_and_emits_overlays",
                ])
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let mut world = World3d::new();
        let origin = DVec3::new(10., 0., 0.);
        let leaf = Bvh4Leaf3d {
            bounds: Aabb3::new(Vec3::splat(-1.), Vec3::splat(1.)),
            leaf_id: 1,
            tie_key: 1,
            filter: CollisionFilter::ALL,
        };
        world
            .mount_static_chunk(StaticChunkBvh4_3d::prepare(origin, alloc::vec![leaf]))
            .unwrap();
        let ball = || ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        let body = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(10., 1.49, 0.)))
            .unwrap();
        world.attach_shape(body, ball()).unwrap();
        let parent = world
            .create_body(BodyDesc3d::static_at(Vec3::X * 14.))
            .unwrap();
        let chunks = [0., 1.].map(|offset| {
            let mut shape = ball();
            shape.local_transform.p = Vec3::X * offset;
            FractureChunkDesc3d {
                shape,
                anchored: true,
            }
        });
        let bond = FractureBondDesc3d {
            a: 0,
            b: 1,
            centroid: Vec3::X * 0.5,
            normal: Vec3::X,
            area: 1.,
            strength: 2.,
            impulse_threshold: 0.,
        };
        let asset = FractureAsset3d::new(chunks.to_vec(), alloc::vec![bond]).unwrap();
        let fracture = FractureSystem3d::attach(&mut world, parent, asset.into()).unwrap();
        world.step(0.01).unwrap();
        let mut frame = LiveInspectorFrame::default();
        let mut scratch = LiveInspectorScratch::default();
        let mut capture = |frame: &mut LiveInspectorFrame| {
            capture_live_frame_3d_into(&world, origin, "scene", 0.01, &mut scratch, frame).unwrap();
            frame.push_fracture_stress(&world, origin, &fracture);
        };
        capture(&mut frame);
        let before = COUNTER.counts();
        for _ in 0..16 {
            capture(&mut frame);
        }
        assert_eq!(COUNTER.counts(), before);
        assert_eq!(frame.chunks.len(), 1);
        assert_eq!(frame.chunks[0].min, [-1.; 3]);
        assert_eq!(frame.lines.len(), 1);
        assert_eq!(frame.lines[0].a, [4., 0., 0.]);
        assert!(
            frame
                .contacts
                .iter()
                .any(|contact| contact.normal_impulse > 0. && contact.point[0] == 0.)
        );
        let json = frame.to_json();
        for key in [
            "\"contacts\":[{",
            "\"chunks\":[{",
            "\"lines\":[{",
            "\"normal_impulse\":",
        ] {
            assert!(json.contains(key));
        }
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
                center: [0.25, 1.5, 0.0],
                com: [-0.0, 1.25, 0.0],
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

    #[cfg(feature = "std")]
    #[test]
    fn rfc6455_websocket_accept_matches_standard_vector() {
        assert_eq!(
            compute_websocket_accept("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[cfg(feature = "std")]
    fn connect_nonblocking(addr: std::net::SocketAddr) -> std::net::TcpStream {
        let s = std::net::TcpStream::connect(addr).unwrap();
        s.set_nodelay(true).unwrap();
        s.set_nonblocking(true).unwrap();
        s
    }

    #[cfg(feature = "std")]
    fn poll_until(
        server: &mut LiveInspectorServer,
        desc: &str,
        mut pred: impl FnMut(&LiveInspectorServer) -> bool,
    ) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            server.accept_pending();
            if pred(server) {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for server condition: {desc} (clients={}, pending={})",
                server.client_count(),
                server.pending_count()
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[cfg(feature = "std")]
    fn write_all_polling(
        server: &mut LiveInspectorServer,
        stream: &mut std::net::TcpStream,
        mut data: &[u8],
    ) {
        use std::io::Write;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !data.is_empty() {
            server.accept_pending();
            match stream.write(data) {
                Ok(0) => panic!("unexpected zero-byte write"),
                Ok(n) => data = &data[n..],
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::Interrupted =>
                {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out writing test bytes"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(e) => panic!("unexpected write error: {e:?}"),
            }
        }
    }

    #[cfg(feature = "std")]
    fn read_http_headers_polling(
        server: &mut LiveInspectorServer,
        stream: &mut std::net::TcpStream,
    ) -> String {
        use std::io::Read;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut resp = Vec::new();
        let mut b = [0u8; 1];
        while !resp.ends_with(b"\r\n\r\n") {
            server.accept_pending();
            match stream.read(&mut b) {
                Ok(0) => panic!("unexpected EOF reading HTTP response"),
                Ok(_) => {
                    resp.push(b[0]);
                    assert!(resp.len() < 2048);
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::Interrupted =>
                {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out reading HTTP response headers"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(e) => panic!("unexpected read error: {e:?}"),
            }
        }
        String::from_utf8(resp).unwrap()
    }

    #[cfg(feature = "std")]
    #[test]
    fn slowloris_handshake_timeout_evicts_stalled_client() {
        use std::time::Duration;

        let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let mut stalled = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut stalled, b"GET /inspector HTTP/1.1\r\n");

        poll_until(&mut server, "slowloris pending", |s| s.pending_count() == 1);
        assert_eq!(server.client_count(), 0);

        // Backdate handshake timestamp past the 5-second Slowloris cutoff -> evicted cleanly.
        server.backdate_handshakes_for_test(Duration::from_secs(6));
        server.accept_pending();
        assert_eq!(server.pending_count(), 0);
        assert_eq!(server.client_count(), 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn prune_before_cap_frees_timed_out_slot_for_incoming_client_on_same_poll() {
        use std::time::Duration;

        let mut server = LiveInspectorServer::bind("127.0.0.1:0")
            .unwrap()
            .with_max_clients(1);
        let addr = server.local_addr().unwrap();

        // Fill the single slot with a stalled Slowloris connection.
        let mut stalled = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut stalled, b"GET /inspector HTTP/1.1\r\n");
        poll_until(&mut server, "stalled slot filled", |s| {
            s.pending_count() == 1
        });

        // Expire the stalled slot and immediately queue a valid client BEFORE polling.
        server.backdate_handshakes_for_test(Duration::from_secs(6));
        let mut fresh = connect_nonblocking(addr);
        let req = format!(
            "GET /inspector HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        write_all_polling(&mut server, &mut fresh, req.as_bytes());
        poll_until(&mut server, "fresh client promoted", |s| {
            s.client_count() == 1
        });
        assert_eq!(server.pending_count(), 0);

        let resp = read_http_headers_polling(&mut server, &mut fresh);
        assert!(resp.starts_with("HTTP/1.1 101 Switching Protocols\r\n"));
    }

    #[cfg(feature = "std")]
    #[test]
    fn broadcast_zero_client_fast_path_skips_json_serialization() {
        let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();

        // 0 clients connected: builder closure must NOT be invoked.
        let mut serialized = false;
        assert_eq!(
            server.broadcast_lazy(|| {
                serialized = true;
                String::from("{}")
            }),
            0
        );
        assert!(!serialized);

        // Even with a pending (non-open) handshake client, builder closure must NOT be invoked.
        let mut pending = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut pending, b"GET /inspector HTTP/1.1\r\n");
        poll_until(&mut server, "pending handshake", |s| s.pending_count() == 1);
        assert_eq!(server.client_count(), 0);

        assert_eq!(
            server.broadcast_lazy(|| {
                serialized = true;
                String::from("{}")
            }),
            0
        );
        assert!(!serialized);

        // Complete the handshake -> now the closure IS invoked and delivered.
        let rest = format!(
            "Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        write_all_polling(&mut server, &mut pending, rest.as_bytes());
        poll_until(&mut server, "pending upgraded", |s| s.client_count() == 1);

        let delivered = server.broadcast_lazy(|| {
            serialized = true;
            String::from("{\"ok\":true}")
        });
        assert_eq!(delivered, 1);
        assert!(serialized);
    }

    #[cfg(feature = "std")]
    #[test]
    fn with_max_outbound_bytes_floors_safely_and_evicts_oversized_broadcast() {
        let mut server = LiveInspectorServer::bind("127.0.0.1:0")
            .unwrap()
            .with_max_outbound_bytes(1);
        // Safely floored so HTTP 101 upgrade response always fits.
        assert_eq!(server.max_outbound_bytes(), 512);

        let addr = server.local_addr().unwrap();
        let mut cli = connect_nonblocking(addr);
        let req = format!(
            "GET /inspector HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        write_all_polling(&mut server, &mut cli, req.as_bytes());
        poll_until(&mut server, "outbound cap client open", |s| {
            s.client_count() == 1
        });

        // Broadcast a payload exceeding the 512-byte outbound cap -> client is dropped cleanly.
        let big = "x".repeat(600);
        assert_eq!(server.broadcast_text(&big), 0);
        assert_eq!(server.client_count(), 0);
    }

    #[cfg(all(feature = "2d", feature = "f64-world"))]
    #[test]
    fn capture_live_frame_2d_f64_preserves_precision_relative_to_large_origin() {
        use baryx_2d::{BodyDesc2d, Box2d, Rot2, Shape2d, ShapeDesc2d, World2dF64};
        use baryx_foundation::error::PhysicsError;
        use baryx_foundation::math::{DVec2, Vec2, abs_f32};

        let origin = DVec2::new(10_000_000.0, -25_000_000.0);
        let mut world = World2dF64::new();
        let mut bdesc = BodyDesc2d::dynamic_at(Vec2::ZERO);
        bdesc.rotation = Rot2::from_radians(core::f32::consts::FRAC_PI_2);
        let id = world
            .create_body_f64(origin + DVec2::new(2.0, 1.0), bdesc)
            .unwrap();
        let mut sdesc =
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.5, 0.25)).unwrap()));
        sdesc.local_transform.p = Vec2::new(1.0, 0.0);
        world.attach_shape(id, sdesc).unwrap();
        world
            .set_body_mass_properties(id, 2.0, Vec2::new(0.0, 2.0), 1.0)
            .unwrap();

        assert_eq!(
            capture_live_frame_2d_f64(&world, DVec2::new(f64::NAN, 0.0), "bad", 1.0 / 60.0),
            Err(PhysicsError::NonFinite)
        );

        let frame = capture_live_frame_2d_f64(&world, origin, "f64-2d", 1.0 / 60.0).unwrap();
        assert_eq!(frame.dim, 2);
        assert_eq!(frame.bodies.len(), 1);
        let b = frame.bodies[0];
        assert!(abs_f32(b.pos[0] - 2.0) < 1e-4);
        assert!(abs_f32(b.pos[1] - 1.0) < 1e-4);
        // Local (1, 0) rotated +90 deg = (0, 1) -> relative center (2, 2, 0).
        assert!(abs_f32(b.center[0] - 2.0) < 1e-4);
        assert!(abs_f32(b.center[1] - 2.0) < 1e-4);
        // Local COM (0, 2) rotated +90 deg = (-2, 0) -> relative com (0, 1, 0).
        assert!(abs_f32(b.com[0] - 0.0) < 1e-4);
        assert!(abs_f32(b.com[1] - 1.0) < 1e-4);
    }

    #[cfg(all(feature = "3d", feature = "f64-world"))]
    #[test]
    fn capture_live_frame_3d_f64_preserves_precision_relative_to_large_origin() {
        use alloc::sync::Arc;
        use baryx_3d::{
            BodyDesc3d, Box3d, OffsetCenterOfMassShape3d, Shape3d, ShapeDesc3d, World3dF64,
        };
        use baryx_foundation::error::PhysicsError;
        use baryx_foundation::math::{DVec3, Quat, Vec3, abs_f32};

        let origin = DVec3::new(10_000_000.0, -5_000_000.0, 25_000_000.0);
        let mut world = World3dF64::new();
        let mut bdesc = BodyDesc3d::dynamic_at(origin + DVec3::new(3.0, 4.0, 5.0));
        bdesc.rotation = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
        let id = world.create_body(bdesc).unwrap();
        let ocom = Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(
                Arc::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                Vec3::new(0.0, -0.5, 0.0),
            )
            .unwrap(),
        ));
        let mut sdesc = ShapeDesc3d::new(ocom);
        sdesc.local_transform.p = Vec3::new(1.0, 0.0, 0.0);
        world.attach_shape(id, sdesc).unwrap();

        assert_eq!(
            capture_live_frame_3d_f64(
                &world,
                DVec3::new(f64::INFINITY, 0.0, 0.0),
                "bad",
                1.0 / 60.0
            ),
            Err(PhysicsError::NonFinite)
        );

        let frame = capture_live_frame_3d_f64(&world, origin, "f64-3d", 1.0 / 60.0).unwrap();
        assert_eq!(frame.dim, 3);
        assert_eq!(frame.bodies.len(), 1);
        let b = frame.bodies[0];
        assert!(abs_f32(b.pos[0] - 3.0) < 1e-4);
        assert!(abs_f32(b.pos[1] - 4.0) < 1e-4);
        assert!(abs_f32(b.pos[2] - 5.0) < 1e-4);
        // Local (1, 0, 0) rotated +90 deg around Y = (0, 0, -1) -> relative center (3, 4, 4).
        assert!(abs_f32(b.center[0] - 3.0) < 1e-4);
        assert!(abs_f32(b.center[1] - 4.0) < 1e-4);
        assert!(abs_f32(b.center[2] - 4.0) < 1e-4);
        // True COM includes OffsetCenterOfMass (-0.5 on Y) -> (3, 3.5, 4).
        assert!(abs_f32(b.com[0] - 3.0) < 1e-4);
        assert!(abs_f32(b.com[1] - 3.5) < 1e-4);
        assert!(abs_f32(b.com[2] - 4.0) < 1e-4);
    }
}
