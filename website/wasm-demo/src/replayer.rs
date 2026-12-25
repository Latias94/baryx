//! Dual-peer `BARYXREC` v1 offline recording loader, seeker, 1-ULP diff inspector, and renderer.

use crate::decode_debug_flags;
use crate::draw::Geometry;
use baryx::core::rollback::DigestMode;
use baryx::foundation::binary::WorldKind;
use baryx::recording::{
    RecordingDivergence, RecordingLimits, WorldRecorder2d, WorldRecorder3d, WorldReplayer2d,
    WorldReplayer3d, decode_recording, find_first_divergence, ulp_distance_f32,
};
use baryx_2d::{
    BodyDesc2d, BodyId as BodyId2d, Box2d, DebugDraw2d, DebugDrawFlags, Shape2d, ShapeDesc2d, Vec2,
    World2d, WorldStateDiff2d, diff_world_state_2d,
};
use baryx_3d::{
    BodyDesc3d, BodyId as BodyId3d, Box3d, DebugDraw3d, Shape3d, ShapeDesc3d, Vec3, World3d,
    WorldStateDiff3d, diff_world_state_3d,
};
use std::cell::RefCell;
use std::fmt::Write as _;

const MAX_UPLOAD_BYTES: usize = 64 << 20;
const GHOST_COLOR: u32 = 0xff46_60ff;
const GHOST_PRIMARY: u32 = 0xffb0_40ff;
const DELTA_ARROW: u32 = 0xffe0_66ff;

enum WorldSlot {
    D2(Box<World2d>),
    D3(Box<World3d>),
}

impl WorldSlot {
    fn new(kind: WorldKind) -> Option<Self> {
        match kind {
            WorldKind::World2d => Some(Self::D2(Box::new(World2d::new()))),
            WorldKind::World3d => Some(Self::D3(Box::new(World3d::new()))),
            _ => None,
        }
    }
}

struct LoadedTrack {
    bytes: Vec<u8>,
    world: WorldSlot,
    kind: WorldKind,
    frame_count: usize,
    loaded_index: Option<usize>,
}

impl LoadedTrack {
    fn from_bytes(bytes: Vec<u8>) -> Option<Self> {
        let parsed = decode_recording(&bytes, RecordingLimits::default()).ok()?;
        let kind = parsed.header.world_kind;
        let frame_count = parsed.frames.len();
        if frame_count == 0 {
            return None;
        }
        let world = WorldSlot::new(kind)?;
        Some(Self {
            bytes,
            world,
            kind,
            frame_count,
            loaded_index: None,
        })
    }

    fn seek(&mut self, index: usize) -> Option<u64> {
        if index >= self.frame_count {
            return None;
        }
        if self.loaded_index == Some(index) {
            let parsed = decode_recording(&self.bytes, RecordingLimits::default()).ok()?;
            return Some(parsed.frames[index].tick);
        }
        let tick = match &mut self.world {
            WorldSlot::D2(w) => {
                let rep = WorldReplayer2d::from_bytes(&self.bytes).ok()?;
                rep.restore_frame(index, w).ok()?
            }
            WorldSlot::D3(w) => {
                let rep = WorldReplayer3d::from_bytes(&self.bytes).ok()?;
                rep.restore_frame(index, w).ok()?
            }
        };
        self.loaded_index = Some(index);
        Some(tick)
    }
}

#[derive(Default)]
struct ReplayerState {
    staging: Vec<u8>,
    peer_a: Option<LoadedTrack>,
    peer_b: Option<LoadedTrack>,
    current_index: usize,
    first_diff_index: i32,
    first_diff_tick: i32,
    summary_json: Vec<u8>,
    geometry: Geometry,
    cam_height: f32,
    cam_distance: f32,
    primary_diff_body: Option<u64>,
}

impl ReplayerState {
    fn recompute_divergence(&mut self) {
        self.first_diff_index = -1;
        self.first_diff_tick = -1;
        let (Some(a), Some(b)) = (&self.peer_a, &self.peer_b) else {
            return;
        };
        let (Ok(da), Ok(db)) = (
            decode_recording(&a.bytes, RecordingLimits::default()),
            decode_recording(&b.bytes, RecordingLimits::default()),
        ) else {
            return;
        };
        if let Some(div) = find_first_divergence(&da, &db) {
            match div {
                RecordingDivergence::DigestMismatch {
                    frame_index, tick, ..
                }
                | RecordingDivergence::TickMismatch {
                    frame_index,
                    tick_a: tick,
                    ..
                } => {
                    self.first_diff_index = frame_index as i32;
                    self.first_diff_tick = tick as i32;
                }
                RecordingDivergence::LengthMismatch { frames_a, frames_b } => {
                    let idx = frames_a.min(frames_b);
                    self.first_diff_index = idx as i32;
                    self.first_diff_tick = idx as i32;
                }
                _ => {
                    self.first_diff_index = 0;
                    self.first_diff_tick = 0;
                }
            }
        }
    }

    fn compute_camera_framing(&mut self) {
        self.cam_height = 2.0;
        self.cam_distance = 13.0;
        let Some(a) = &self.peer_a else { return };
        match &a.world {
            WorldSlot::D2(w) => {
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                let mut max_x = 1.0_f32;
                w.visit_bodies(|id, pose| {
                    if w.body_type(id) == Some(baryx_2d::BodyType::Dynamic) {
                        min_y = verim::math::min_f32(min_y, pose.p.y);
                        max_y = verim::math::max_f32(max_y, pose.p.y);
                        max_x = verim::math::max_f32(max_x, verim::math::abs_f32(pose.p.x));
                    }
                });
                if min_y.is_finite() && max_y.is_finite() {
                    self.cam_height = 0.5 * (min_y + max_y);
                    let span = verim::math::max_f32(max_y - min_y, max_x * 2.0);
                    self.cam_distance = verim::math::clamp_f32(span * 1.8 + 5.0, 7.0, 32.0);
                }
            }
            WorldSlot::D3(w) => {
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                let mut max_r = 1.0_f32;
                w.visit_bodies(|id, pose| {
                    if w.body_type(id) == Some(baryx_3d::BodyType::Dynamic) {
                        min_y = verim::math::min_f32(min_y, pose.p.y);
                        max_y = verim::math::max_f32(max_y, pose.p.y);
                        max_r = verim::math::max_f32(
                            max_r,
                            verim::math::sqrt_f32(pose.p.x * pose.p.x + pose.p.z * pose.p.z),
                        );
                    }
                });
                if min_y.is_finite() && max_y.is_finite() {
                    self.cam_height = verim::math::max_f32(0.8, 0.5 * (min_y + max_y));
                    let span = verim::math::max_f32(max_y - min_y, max_r * 2.0);
                    self.cam_distance = verim::math::clamp_f32(span * 2.0 + 7.5, 9.0, 36.0);
                }
            }
        }
    }

    fn seek(&mut self, index: usize) -> bool {
        let Some(a) = &mut self.peer_a else {
            return false;
        };
        let clamped = index.min(a.frame_count.saturating_sub(1));
        if a.seek(clamped).is_none() {
            return false;
        }
        if let Some(b) = &mut self.peer_b
            && clamped < b.frame_count
        {
            let _ = b.seek(clamped);
        }
        self.current_index = clamped;
        self.rebuild_summary();
        true
    }

    fn rebuild_summary(&mut self) {
        self.summary_json.clear();
        self.primary_diff_body = None;
        let Some(a) = &self.peer_a else { return };
        let Ok(arc_a) = decode_recording(&a.bytes, RecordingLimits::default()) else {
            return;
        };
        let idx = self.current_index.min(arc_a.frames.len().saturating_sub(1));
        let fa = arc_a.frames[idx];
        let arc_b = self
            .peer_b
            .as_ref()
            .and_then(|b| decode_recording(&b.bytes, RecordingLimits::default()).ok());
        let fb = arc_b.as_ref().and_then(|b| b.frames.get(idx).copied());

        let digest_a = hex32(&fa.digest);
        let digest_b = fb.map(|f| hex32(&f.digest)).unwrap_or_default();
        let digest_match = fb.is_none_or(|f| f.digest == fa.digest);
        let is_2d = a.kind == WorldKind::World2d;

        let (bodies, awake, sleeping, islands, contacts) = match &a.world {
            WorldSlot::D2(w) => {
                let s = w.stats();
                (
                    s.body_count,
                    s.awake_dynamic_body_count,
                    s.sleeping_dynamic_body_count,
                    s.awake_island_count + s.sleeping_island_count,
                    s.contact_point_count,
                )
            }
            WorldSlot::D3(w) => {
                let s = w.stats();
                (
                    s.body_count,
                    s.awake_dynamic_body_count,
                    s.sleeping_dynamic_body_count,
                    s.awake_island_count + s.sleeping_island_count,
                    s.contact_point_count,
                )
            }
        };

        let mut divergent_bodies = 0u32;
        let mut max_pos_delta = 0.0_f32;
        let mut diff_kind = "none";
        let mut diff_target = String::new();
        let mut diff_field = String::new();
        let mut a_bits_str = String::new();
        let mut b_bits_str = String::new();
        let mut ulp_str = String::from("null");

        if let Some(b) = &self.peer_b
            && idx < b.frame_count
        {
            match (&a.world, &b.world) {
                (WorldSlot::D3(wa), WorldSlot::D3(wb)) => {
                    wa.visit_bodies(|id, pa| {
                        if let Some(pb) = wb.body_transform(id) {
                            let dp = (pb.p - pa.p).length();
                            let dq = (pb.q.x - pa.q.x) * (pb.q.x - pa.q.x)
                                + (pb.q.y - pa.q.y) * (pb.q.y - pa.q.y)
                                + (pb.q.z - pa.q.z) * (pb.q.z - pa.q.z)
                                + (pb.q.w - pa.q.w) * (pb.q.w - pa.q.w);
                            let vel_diff = wa.body_velocity(id) != wb.body_velocity(id);
                            if dp > 0.0 || dq > 0.0 || vel_diff {
                                divergent_bodies += 1;
                                max_pos_delta = verim::math::max_f32(max_pos_delta, dp);
                            }
                        } else {
                            divergent_bodies += 1;
                        }
                    });
                    if let Some(d) = diff_world_state_3d(wa, wb) {
                        format_diff_3d(
                            d,
                            &mut self.primary_diff_body,
                            &mut diff_kind,
                            &mut diff_target,
                            &mut diff_field,
                            &mut a_bits_str,
                            &mut b_bits_str,
                            &mut ulp_str,
                        );
                    }
                }
                (WorldSlot::D2(wa), WorldSlot::D2(wb)) => {
                    wa.visit_bodies(|id, pa| {
                        if let Some(pb) = wb.body_transform(id) {
                            let dp = (pb.p - pa.p).length();
                            let dr = verim::math::abs_f32(pb.q.cos - pa.q.cos)
                                + verim::math::abs_f32(pb.q.sin - pa.q.sin);
                            let vel_diff = wa.body_velocity(id) != wb.body_velocity(id);
                            if dp > 0.0 || dr > 0.0 || vel_diff {
                                divergent_bodies += 1;
                                max_pos_delta = verim::math::max_f32(max_pos_delta, dp);
                            }
                        } else {
                            divergent_bodies += 1;
                        }
                    });
                    if let Some(d) = diff_world_state_2d(wa, wb) {
                        format_diff_2d(
                            d,
                            &mut self.primary_diff_body,
                            &mut diff_kind,
                            &mut diff_target,
                            &mut diff_field,
                            &mut a_bits_str,
                            &mut b_bits_str,
                            &mut ulp_str,
                        );
                    }
                }
                _ => {}
            }
        }

        let mut json = String::with_capacity(512);
        let _ = write!(
            json,
            "{{\"index\":{},\"frameCount\":{},\"tick\":{},\"is2d\":{},\"fixedDt\":{:.6},\
             \"labelA\":\"{}\",\"labelB\":\"{}\",\"hasB\":{},\
             \"digestA\":\"{}\",\"digestB\":\"{}\",\"digestMatch\":{},\
             \"firstDiffIndex\":{},\"firstDiffTick\":{},\
             \"noteA\":\"{}\",\"noteB\":\"{}\",\
             \"bodies\":{},\"awake\":{},\"sleeping\":{},\"islands\":{},\"contacts\":{},\
             \"divergentBodies\":{},\"maxPosDelta\":{:.6},\
             \"diffKind\":\"{}\",\"diffTarget\":\"{}\",\"diffField\":\"{}\",\
             \"aBits\":\"{}\",\"bBits\":\"{}\",\"ulp\":{}}}",
            idx,
            a.frame_count,
            fa.tick,
            is_2d,
            arc_a.header.fixed_dt,
            escape_json(arc_a.label),
            escape_json(arc_b.as_ref().map_or("", |b| b.label)),
            self.peer_b.is_some(),
            digest_a,
            digest_b,
            digest_match,
            self.first_diff_index,
            self.first_diff_tick,
            escape_json(fa.note.unwrap_or("")),
            escape_json(fb.and_then(|f| f.note).unwrap_or("")),
            bodies,
            awake,
            sleeping,
            islands,
            contacts,
            divergent_bodies,
            max_pos_delta,
            diff_kind,
            escape_json(&diff_target),
            escape_json(&diff_field),
            a_bits_str,
            b_bits_str,
            ulp_str,
        );
        self.summary_json = json.into_bytes();
    }

    fn render(&mut self, raw_flags: u32, peer_mode: u32) {
        self.geometry.lines.clear();
        self.geometry.points.clear();
        self.geometry.tris.clear();
        let Some(a) = &self.peer_a else { return };
        let is_2d = a.kind == WorldKind::World2d;
        let flags = decode_debug_flags(raw_flags, is_2d);
        let has_b_frame = self
            .peer_b
            .as_ref()
            .is_some_and(|b| self.current_index < b.frame_count);

        match peer_mode {
            1 => draw_world_slot(&a.world, flags, &mut self.geometry),
            2 if has_b_frame => {
                if let Some(b) = &self.peer_b {
                    draw_world_slot(&b.world, flags, &mut self.geometry);
                }
            }
            _ => {
                // Mode 0: Dual diff overlay — Peer A rendered normally, Peer B divergent bodies
                // overlaid as bright coral wireframe ghosts + yellow displacement vectors.
                draw_world_slot(&a.world, flags, &mut self.geometry);
                if has_b_frame && let Some(b) = &self.peer_b {
                    draw_diff_overlay(
                        &a.world,
                        &b.world,
                        self.primary_diff_body,
                        &mut self.geometry,
                    );
                }
            }
        }
        self.geometry.finalize_tri_edges();
    }
}

fn draw_world_slot(slot: &WorldSlot, flags: DebugDrawFlags, g: &mut Geometry) {
    match slot {
        WorldSlot::D2(w) => w.debug_draw(flags, g),
        WorldSlot::D3(w) => w.debug_draw(flags, g),
    }
}

fn draw_box_wire_3d(g: &mut Geometry, min: Vec3, max: Vec3, color: u32) {
    let c = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ];
    for (u, v) in [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        DebugDraw3d::line(g, c[u], c[v], color);
    }
}

fn draw_box_wire_2d(g: &mut Geometry, min: Vec2, max: Vec2, color: u32) {
    let a = Vec2::new(min.x, min.y);
    let b = Vec2::new(max.x, min.y);
    let c = Vec2::new(max.x, max.y);
    let d = Vec2::new(min.x, max.y);
    DebugDraw2d::line(g, a, b, color);
    DebugDraw2d::line(g, b, c, color);
    DebugDraw2d::line(g, c, d, color);
    DebugDraw2d::line(g, d, a, color);
}

fn draw_shape_wire_3d(g: &mut Geometry, shape: &Shape3d, tf: baryx_3d::Transform3, color: u32) {
    match shape {
        Shape3d::Box(b) => {
            let h = b.half_extents;
            let pts = [
                Vec3::new(-h.x, -h.y, -h.z),
                Vec3::new(h.x, -h.y, -h.z),
                Vec3::new(h.x, h.y, -h.z),
                Vec3::new(-h.x, h.y, -h.z),
                Vec3::new(-h.x, -h.y, h.z),
                Vec3::new(h.x, -h.y, h.z),
                Vec3::new(h.x, h.y, h.z),
                Vec3::new(-h.x, h.y, h.z),
            ]
            .map(|p| tf.transform_point(p));
            for (u, v) in [
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            ] {
                DebugDraw3d::line(g, pts[u], pts[v], color);
            }
        }
        _ => {
            let aabb = shape.compute_aabb(tf);
            draw_box_wire_3d(g, aabb.min, aabb.max, color);
        }
    }
}

fn draw_shape_wire_2d(g: &mut Geometry, shape: &Shape2d, tf: baryx_2d::Transform2, color: u32) {
    match shape {
        Shape2d::Box(b) => {
            let h = b.half_extents;
            let pts = [
                Vec2::new(-h.x, -h.y),
                Vec2::new(h.x, -h.y),
                Vec2::new(h.x, h.y),
                Vec2::new(-h.x, h.y),
            ]
            .map(|p| tf.transform_point(p));
            for (u, v) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
                DebugDraw2d::line(g, pts[u], pts[v], color);
            }
        }
        _ => {
            let aabb = shape.compute_aabb(tf);
            draw_box_wire_2d(g, aabb.min, aabb.max, color);
        }
    }
}

fn draw_diff_overlay(
    a: &WorldSlot,
    b: &WorldSlot,
    primary_body_raw: Option<u64>,
    g: &mut Geometry,
) {
    match (a, b) {
        (WorldSlot::D3(wa), WorldSlot::D3(wb)) => {
            if wa.state_digest(DigestMode::ExactInternal).ok()
                == wb.state_digest(DigestMode::ExactInternal).ok()
            {
                return;
            }
            // Only draw coral wireframe ghosts for bodies that actually diverge between Peer A and Peer B.
            wb.visit_shapes(|_, owner, desc| {
                let Some(pb) = wb.body_transform(owner) else {
                    return;
                };
                let diverges = match wa.body_transform(owner) {
                    Some(pa) => {
                        pa.p != pb.p
                            || pa.q != pb.q
                            || wa.body_velocity(owner) != wb.body_velocity(owner)
                    }
                    None => true,
                };
                if !diverges {
                    return;
                }
                let tf = baryx_3d::Transform3 {
                    p: pb.p + pb.q.rotate(desc.local_transform.p),
                    q: pb.q * desc.local_transform.q,
                };
                let is_primary = primary_body_raw == Some(owner.raw());
                draw_shape_wire_3d(
                    g,
                    &desc.shape,
                    tf,
                    if is_primary {
                        GHOST_PRIMARY
                    } else {
                        GHOST_COLOR
                    },
                );
            });

            wa.visit_bodies(|id, pa| {
                let Some(pb) = wb.body_transform(id) else {
                    return;
                };
                let is_primary = primary_body_raw == Some(id.raw());
                let dp = (pb.p - pa.p).length();
                if dp > 1e-4 {
                    DebugDraw3d::line(g, pa.p, pb.p, DELTA_ARROW);
                    DebugDraw3d::point(g, pb.p, 6.0, GHOST_COLOR);
                }
                if is_primary {
                    let half = Vec3::splat(0.62);
                    draw_box_wire_3d(g, pa.p - half, pa.p + half, GHOST_PRIMARY);
                    DebugDraw3d::point(g, pa.p, 7.0, GHOST_PRIMARY);
                }
            });
        }
        (WorldSlot::D2(wa), WorldSlot::D2(wb)) => {
            if wa.canonical_digest(DigestMode::ExactInternal).ok()
                == wb.canonical_digest(DigestMode::ExactInternal).ok()
            {
                return;
            }
            wb.visit_shapes(|_, owner, desc| {
                let Some(pb) = wb.body_transform(owner) else {
                    return;
                };
                let diverges = match wa.body_transform(owner) {
                    Some(pa) => {
                        pa.p != pb.p
                            || pa.q != pb.q
                            || wa.body_velocity(owner) != wb.body_velocity(owner)
                    }
                    None => true,
                };
                if !diverges {
                    return;
                }
                let tf = baryx_2d::Transform2 {
                    p: pb.transform_point(desc.local_transform.p),
                    q: pb.q * desc.local_transform.q,
                };
                let is_primary = primary_body_raw == Some(owner.raw());
                draw_shape_wire_2d(
                    g,
                    &desc.shape,
                    tf,
                    if is_primary {
                        GHOST_PRIMARY
                    } else {
                        GHOST_COLOR
                    },
                );
            });

            wa.visit_bodies(|id, pa| {
                let Some(pb) = wb.body_transform(id) else {
                    return;
                };
                let is_primary = primary_body_raw == Some(id.raw());
                let dp = (pb.p - pa.p).length();
                if dp > 1e-4 {
                    DebugDraw2d::line(g, pa.p, pb.p, DELTA_ARROW);
                    DebugDraw2d::point(g, pb.p, 6.0, GHOST_COLOR);
                }
                if is_primary {
                    let half = Vec2::splat(0.62);
                    draw_box_wire_2d(g, pa.p - half, pa.p + half, GHOST_PRIMARY);
                    DebugDraw2d::point(g, pa.p, 7.0, GHOST_PRIMARY);
                }
            });
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn format_diff_3d(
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
            let _ = write!(a_bits_s, "0x{:08x}", a_bits as u32);
            let _ = write!(b_bits_s, "0x{:08x}", b_bits as u32);
            if let Some(u) = ulp_distance_f32(a_bits as u32, b_bits as u32) {
                *ulp_s = u.to_string();
            }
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
            let _ = write!(a_bits_s, "0x{:08x}", a_bits as u32);
            let _ = write!(b_bits_s, "0x{:08x}", b_bits as u32);
            if is_f32_field(f)
                && let Some(u) = ulp_distance_f32(a_bits as u32, b_bits as u32)
            {
                *ulp_s = u.to_string();
            }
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
            let _ = write!(a_bits_s, "0x{:08x}", a_bits as u32);
            let _ = write!(b_bits_s, "0x{:08x}", b_bits as u32);
            if let Some(u) = ulp_distance_f32(a_bits as u32, b_bits as u32) {
                *ulp_s = u.to_string();
            }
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
            let _ = write!(a_bits_s, "0x{:08x}", a_bits as u32);
            let _ = write!(b_bits_s, "0x{:08x}", b_bits as u32);
        }
        other => {
            *kind = "WorldDiff";
            let _ = write!(target, "{other:?}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn format_diff_2d(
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
            let _ = write!(a_bits_s, "0x{:08x}", a_bits as u32);
            let _ = write!(b_bits_s, "0x{:08x}", b_bits as u32);
            if is_f32_field(f)
                && let Some(u) = ulp_distance_f32(a_bits as u32, b_bits as u32)
            {
                *ulp_s = u.to_string();
            }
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
            let _ = write!(a_bits_s, "0x{:08x}", a_bits as u32);
            let _ = write!(b_bits_s, "0x{:08x}", b_bits as u32);
            if let Some(u) = ulp_distance_f32(a_bits as u32, b_bits as u32) {
                *ulp_s = u.to_string();
            }
        }
        other => {
            *kind = "WorldDiff";
            let _ = write!(target, "{other:?}");
        }
    }
}

fn is_f32_field(f: &str) -> bool {
    f.starts_with("position.")
        || f.starts_with("rotation.")
        || f.starts_with("linear_velocity.")
        || f.starts_with("angular_velocity")
        || f.starts_with("sleep")
        || f.starts_with("inv_mass")
}

fn hex32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn escape_json(s: &str) -> String {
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

fn build_demo_3d(inject_desync: bool) -> Option<(Vec<u8>, Vec<u8>)> {
    let dt = 1.0 / 60.0;
    let edge_x = 1.5_f32;
    let make = || -> Option<(World3d, BodyId3d)> {
        let mut w = World3d::new();
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .ok()?;
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(14.0, 0.5, 14.0)).ok()?,
            )),
        )
        .ok()?;

        // Elevated static ledge ending at exact x = 1.0 (top at y = 3.25).
        // A falling box with half_x = 0.5 at x = 1.5 clips the corner; at x = 1.5 + 1 ULP it misses cleanly.
        let ledge = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 3.0, 0.0)))
            .ok()?;
        let mut ledge_shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(1.0, 0.25, 1.4)).ok()?,
        ));
        ledge_shape.friction = 0.4;
        ledge_shape.restitution = 0.1;
        w.attach_shape(ledge, ledge_shape).ok()?;

        // Target 3D box pyramid positioned below the right side of the ledge.
        for row in 0..3usize {
            let cols = 3 - row;
            for col in 0..cols {
                let bx = 1.55 + (col as f32 - (cols as f32 - 1.0) * 0.5) * 0.86;
                let by = 0.41 + row as f32 * 0.81;
                let b = w
                    .create_body(BodyDesc3d::dynamic_at(Vec3::new(bx, by, 0.0)))
                    .ok()?;
                w.attach_shape(
                    b,
                    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.39)).ok()?)),
                )
                .ok()?;
            }
        }

        // Falling striker cube positioned directly above the ledge boundary (x = 1.5).
        let striker = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(edge_x, 5.1, 0.0)))
            .ok()?;
        let mut s = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).ok()?));
        s.density = 3.0;
        s.friction = 0.4;
        w.attach_shape(striker, s).ok()?;
        Some((w, striker))
    };

    let (mut wa, target_a) = make()?;
    let (mut wb, target_b) = make()?;
    let mut rec_a = WorldRecorder3d::try_new(dt, "peer-a-x86-avx2").ok()?;
    let mut rec_b = WorldRecorder3d::try_new(
        dt,
        if inject_desync {
            "peer-b-desync-1ulp"
        } else {
            "peer-b-wasm-simd128"
        },
    )
    .ok()?;
    rec_a
        .record_frame(&wa, Some("initial 3D ledge & stack"))
        .ok()?;
    rec_b
        .record_frame(&wb, Some("initial 3D ledge & stack"))
        .ok()?;

    let total_ticks = if inject_desync { 120 } else { 90 };
    let inject_tick = 16u64;
    for tick in 1..=total_ticks {
        wa.step(dt).ok()?;
        wb.step(dt).ok()?;
        let mut note_a = None;
        let mut note_b = None;
        if inject_desync && tick == inject_tick {
            let mut ta = wa.body_transform(target_a)?;
            let mut tb = wb.body_transform(target_b)?;
            ta.p.x = edge_x;
            tb.p.x = f32::from_bits(edge_x.to_bits() + 1);
            wa.set_body_transform(target_a, ta.p, ta.q).ok()?;
            wb.set_body_transform(target_b, tb.p, tb.q).ok()?;
            note_a = Some("reference position.x (clips ledge)");
            note_b = Some("+1 ULP position.x injected (0.12 µm)");
        }
        rec_a.record_frame(&wa, note_a).ok()?;
        rec_b.record_frame(&wb, note_b).ok()?;
    }
    Some((rec_a.to_bytes().ok()?, rec_b.to_bytes().ok()?))
}

fn build_demo_2d_desync() -> Option<(Vec<u8>, Vec<u8>)> {
    let dt = 1.0 / 60.0;
    let edge_x = 1.5_f32;
    let make = || -> Option<(World2d, BodyId2d)> {
        let mut w = World2d::new();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .ok()?;
        w.attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(12.0, 0.5)).ok()?)),
        )
        .ok()?;

        // Elevated 2D static ledge ending at exact x = 1.0 (top at y = 3.25).
        let ledge = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 3.0)))
            .ok()?;
        let mut ledge_shape =
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.0, 0.25)).ok()?));
        ledge_shape.friction = 0.4;
        w.attach_shape(ledge, ledge_shape).ok()?;

        for row in 0..3usize {
            let cols = 3 - row;
            for col in 0..cols {
                let bx = 1.55 + (col as f32 - (cols as f32 - 1.0) * 0.5) * 0.86;
                let by = 0.41 + row as f32 * 0.81;
                let b = w
                    .create_body(BodyDesc2d::dynamic_at(Vec2::new(bx, by)))
                    .ok()?;
                w.attach_shape(
                    b,
                    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.39)).ok()?)),
                )
                .ok()?;
            }
        }

        let striker = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(edge_x, 5.1)))
            .ok()?;
        let mut s = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5)).ok()?));
        s.density = 3.0;
        s.friction = 0.4;
        w.attach_shape(striker, s).ok()?;
        Some((w, striker))
    };

    let (mut wa, target_a) = make()?;
    let (mut wb, target_b) = make()?;
    let mut rec_a = WorldRecorder2d::try_new(dt, "peer-2d-a-reference").ok()?;
    let mut rec_b = WorldRecorder2d::try_new(dt, "peer-2d-b-desync-1ulp").ok()?;
    rec_a
        .record_frame(&wa, Some("initial 2D ledge & stack"))
        .ok()?;
    rec_b
        .record_frame(&wb, Some("initial 2D ledge & stack"))
        .ok()?;

    let inject_tick = 16u64;
    for tick in 1..=120u64 {
        wa.step_default(dt).ok()?;
        wb.step_default(dt).ok()?;
        let mut note_a = None;
        let mut note_b = None;
        if tick == inject_tick {
            let mut ta = wa.body_transform(target_a)?;
            let mut tb = wb.body_transform(target_b)?;
            ta.p.x = edge_x;
            tb.p.x = f32::from_bits(edge_x.to_bits() + 1);
            wa.set_body_transform(target_a, ta).ok()?;
            wb.set_body_transform(target_b, tb).ok()?;
            note_a = Some("reference position.x (clips ledge)");
            note_b = Some("+1 ULP position.x injected (0.12 µm)");
        }
        rec_a.record_frame(&wa, note_a).ok()?;
        rec_b.record_frame(&wb, note_b).ok()?;
    }
    Some((rec_a.to_bytes().ok()?, rec_b.to_bytes().ok()?))
}

thread_local! {
    static REPLAYER: RefCell<ReplayerState> = RefCell::new(ReplayerState::default());
}

fn with_replayer<T: Default>(f: impl FnOnce(&mut ReplayerState) -> T) -> T {
    REPLAYER.with_borrow_mut(f)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_staging_ptr(len: u32) -> *mut u8 {
    let n = len as usize;
    if n == 0 || n > MAX_UPLOAD_BYTES {
        return core::ptr::null_mut();
    }
    with_replayer(|r| {
        r.staging.resize(n, 0);
        r.staging.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_commit_a() -> u32 {
    with_replayer(|r| {
        let bytes = core::mem::take(&mut r.staging);
        let Some(track) = LoadedTrack::from_bytes(bytes) else {
            return 0;
        };
        let kind = track.kind;
        r.peer_a = Some(track);
        if r.peer_b.as_ref().is_some_and(|b| b.kind != kind) {
            r.peer_b = None;
        }
        r.recompute_divergence();
        let ok = r.seek(0);
        r.compute_camera_framing();
        u32::from(ok)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_commit_b() -> u32 {
    with_replayer(|r| {
        let bytes = core::mem::take(&mut r.staging);
        let Some(track) = LoadedTrack::from_bytes(bytes) else {
            return 0;
        };
        if r.peer_a.as_ref().is_some_and(|a| a.kind != track.kind) {
            return 0;
        }
        if r.peer_a.is_none() {
            r.peer_a = Some(track);
            r.recompute_divergence();
            let ok = r.seek(0);
            r.compute_camera_framing();
            return u32::from(ok);
        }
        r.peer_b = Some(track);
        r.recompute_divergence();
        let target = if r.first_diff_index >= 0 {
            r.first_diff_index as usize
        } else {
            r.current_index
        };
        u32::from(r.seek(target))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_clear_b() -> u32 {
    with_replayer(|r| {
        r.peer_b = None;
        r.recompute_divergence();
        r.rebuild_summary();
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_load_demo(preset: u32) -> u32 {
    let pair = match preset {
        0 => build_demo_3d(true),
        1 => build_demo_3d(false),
        2 => build_demo_2d_desync(),
        _ => return 0,
    };
    let Some((bytes_a, bytes_b)) = pair else {
        return 0;
    };
    with_replayer(|r| {
        let (Some(ta), Some(tb)) = (
            LoadedTrack::from_bytes(bytes_a),
            LoadedTrack::from_bytes(bytes_b),
        ) else {
            return 0;
        };
        r.peer_a = Some(ta);
        r.peer_b = Some(tb);
        r.recompute_divergence();
        let start_idx = if r.first_diff_index >= 0 {
            r.first_diff_index as usize
        } else {
            0
        };
        let ok = r.seek(start_idx);
        r.compute_camera_framing();
        u32::from(ok)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_seek(index: u32) -> u32 {
    with_replayer(|r| u32::from(r.seek(index as usize)))
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_render(flags: u32, peer_mode: u32) {
    with_replayer(|r| r.render(flags, peer_mode));
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_frame_count() -> u32 {
    with_replayer(|r| r.peer_a.as_ref().map_or(0, |a| a.frame_count as u32))
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_is_2d() -> u32 {
    with_replayer(|r| {
        u32::from(
            r.peer_a
                .as_ref()
                .is_some_and(|a| a.kind == WorldKind::World2d),
        )
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_first_diff_index() -> i32 {
    with_replayer(|r| r.first_diff_index)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_camera_height() -> f32 {
    with_replayer(|r| r.cam_height)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_camera_distance() -> f32 {
    with_replayer(|r| r.cam_distance)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_summary_ptr() -> *const u8 {
    with_replayer(|r| r.summary_json.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_summary_len() -> u32 {
    with_replayer(|r| r.summary_json.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_export_a_ptr() -> *const u8 {
    with_replayer(|r| {
        r.peer_a
            .as_ref()
            .map_or(core::ptr::null(), |a| a.bytes.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_export_a_len() -> u32 {
    with_replayer(|r| r.peer_a.as_ref().map_or(0, |a| a.bytes.len() as u32))
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_export_b_ptr() -> *const u8 {
    with_replayer(|r| {
        r.peer_b
            .as_ref()
            .map_or(core::ptr::null(), |b| b.bytes.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_export_b_len() -> u32 {
    with_replayer(|r| r.peer_b.as_ref().map_or(0, |b| b.bytes.len() as u32))
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_line_buf_ptr() -> *const u32 {
    with_replayer(|r| r.geometry.lines.as_ptr().cast())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_line_count() -> u32 {
    with_replayer(|r| r.geometry.lines.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_point_buf_ptr() -> *const u32 {
    with_replayer(|r| r.geometry.points.as_ptr().cast())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_point_count() -> u32 {
    with_replayer(|r| r.geometry.points.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_tri_buf_ptr() -> *const u32 {
    with_replayer(|r| r.geometry.tris.as_ptr().cast())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_tri_count() -> u32 {
    with_replayer(|r| r.geometry.tris.len() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butterfly_1_ulp_presets_diverge_visibly() {
        for preset in [0u32, 2u32] {
            assert_eq!(replayer_load_demo(preset), 1);
            assert_eq!(replayer_first_diff_index(), 16);
            assert_eq!(replayer_seek(115), 1);
            let s = with_replayer(|r| String::from_utf8(r.summary_json.clone()).unwrap());
            assert!(
                !s.contains("\"maxPosDelta\":0.000000"),
                "preset {preset} did not visibly diverge by tick 115: {s}"
            );
            println!("preset {preset} tick 115: {s}");
        }
        assert_eq!(replayer_load_demo(1), 1);
        assert_eq!(replayer_first_diff_index(), -1);
    }
}
