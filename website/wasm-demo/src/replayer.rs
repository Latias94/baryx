//! Dual-peer `BARYXREC` v1/v2 & `BARYXSTR` v2 offline recording loader, seeker, 1-ULP diff inspector, and renderer.

use crate::decode_debug_flags;
use crate::draw::Geometry;
use baryx::core::rollback::DigestMode;
use baryx::core::scheduler::InlineScheduler;
use baryx::foundation::binary::{BinaryLimits, WorldKind};
use baryx::foundation::error::PhysicsError;
use baryx::recording::{
    RecordingLimits, RecordingStepProfile, STREAM_RECORDING_MAGIC, WorldRecorder2d,
    WorldRecorder3d, apply_commands_2d, apply_commands_3d, decode_commands_2d, decode_commands_3d,
    decode_recording, decode_recording_owned, ulp_distance_f32, ulp_distance_f64,
};
use baryx_2d::{
    BodyDesc2d, BodyId as BodyId2d, Box2d, DebugDraw2d, DebugDrawFlags, Shape2d, ShapeDesc2d,
    ShapeId as ShapeId2d, Vec2, World2d, World2dSnapshot, WorldStateDiff2d, diff_world_state_2d,
};
use baryx_3d::{
    BodyDesc3d, BodyId as BodyId3d, Box3d, CustomConstraintRegistry3d, DebugDraw3d, Shape3d,
    ShapeDesc3d, ShapeId as ShapeId3d, Vec3, World3d, World3dSnapshot, WorldStateDiff3d,
    diff_world_state_3d,
};
use std::cell::RefCell;
use std::collections::BTreeSet;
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

enum FrameStorage {
    Slice(usize, usize),
    Owned(Vec<u8>),
}

impl FrameStorage {
    fn from_borrowed(backing: &[u8], sub: &[u8]) -> Self {
        if sub.is_empty() {
            return Self::Slice(0, 0);
        }
        let base = backing.as_ptr() as usize;
        let ptr = sub.as_ptr() as usize;
        if let Some(off) = ptr.checked_sub(base)
            && off
                .checked_add(sub.len())
                .is_some_and(|end| end <= backing.len())
        {
            Self::Slice(off, sub.len())
        } else {
            Self::Owned(sub.to_vec())
        }
    }

    fn as_bytes<'a>(&'a self, backing: &'a [u8]) -> &'a [u8] {
        match self {
            Self::Slice(off, len) => &backing[*off..*off + *len],
            Self::Owned(vec) => vec.as_slice(),
        }
    }

    fn as_str<'a>(&'a self, backing: &'a [u8]) -> &'a str {
        core::str::from_utf8(self.as_bytes(backing)).unwrap_or("")
    }
}

struct StoredFrame {
    tick: u64,
    digest: [u8; 32],
    world_state: Option<FrameStorage>,
    note: Option<FrameStorage>,
    commands: Option<FrameStorage>,
    profile: Option<RecordingStepProfile>,
}

struct LoadedTrack {
    bytes: Vec<u8>,
    kind: WorldKind,
    fixed_dt: f32,
    label: String,
    frames: Vec<StoredFrame>,
    metadata_only: bool,
    world: WorldSlot,
    loaded_index: Option<usize>,
}

impl LoadedTrack {
    fn from_bytes(bytes: Vec<u8>) -> Result<Self, &'static str> {
        let map_err = |e: PhysicsError| match e {
            PhysicsError::BinaryChecksum => "BARYXREC checksum mismatch",
            PhysicsError::BinarySchema => "Unsupported BARYXREC schema or world kind",
            PhysicsError::CapacityExceeded => "BARYXREC archive exceeds defensive limits",
            _ => "Malformed BARYXREC archive",
        };
        let limits = RecordingLimits::default();
        let owned_frames = |src: Vec<baryx::recording::RecordingFrame>| -> Vec<StoredFrame> {
            src.into_iter()
                .map(|f| StoredFrame {
                    tick: f.tick,
                    digest: f.digest,
                    world_state: f.world_state.map(FrameStorage::Owned),
                    note: f.note.map(|s| FrameStorage::Owned(s.into_bytes())),
                    commands: f.commands.map(FrameStorage::Owned),
                    profile: f.profile,
                })
                .collect()
        };
        let (kind, fixed_dt, label, frames): (WorldKind, f32, String, Vec<StoredFrame>) =
            if bytes.len() >= 8 && &bytes[..8] == STREAM_RECORDING_MAGIC {
                let parsed = decode_recording_owned(&bytes, limits).map_err(map_err)?;
                (
                    parsed.header.world_kind,
                    parsed.header.fixed_dt,
                    parsed.archive.label,
                    owned_frames(parsed.archive.frames),
                )
            } else {
                match decode_recording(&bytes, limits) {
                    Ok(borrowed) => {
                        let frames = borrowed
                            .frames
                            .into_iter()
                            .map(|f| StoredFrame {
                                tick: f.tick,
                                digest: f.digest,
                                world_state: f
                                    .world_state
                                    .map(|s| FrameStorage::from_borrowed(&bytes, s)),
                                note: f
                                    .note
                                    .map(|s| FrameStorage::from_borrowed(&bytes, s.as_bytes())),
                                commands: f
                                    .commands
                                    .map(|s| FrameStorage::from_borrowed(&bytes, s)),
                                profile: f.profile,
                            })
                            .collect();
                        (
                            borrowed.header.world_kind,
                            borrowed.header.fixed_dt,
                            borrowed.label.to_string(),
                            frames,
                        )
                    }
                    Err(PhysicsError::BinaryCapabilityMissing) => {
                        let parsed = decode_recording_owned(&bytes, limits).map_err(map_err)?;
                        (
                            parsed.header.world_kind,
                            parsed.header.fixed_dt,
                            parsed.archive.label,
                            owned_frames(parsed.archive.frames),
                        )
                    }
                    Err(e) => return Err(map_err(e)),
                }
            };
        if frames.is_empty() {
            return Err("BARYXREC archive contains zero frames");
        }
        let world = WorldSlot::new(kind)
            .ok_or("Web Replayer currently supports World2d and World3d f32 recordings")?;

        let has_any_keyframe = frames.iter().any(|f| f.world_state.is_some());

        let mut track = Self {
            bytes,
            kind,
            fixed_dt,
            label,
            frames,
            metadata_only: !has_any_keyframe,
            world,
            loaded_index: None,
        };
        // Eagerly validate that frame 0 restores cleanly when keyframes are present, so tracks
        // requiring unregistered extensions are rejected atomically before replacing active state.
        if !track.metadata_only {
            track.seek(0)?;
        }
        Ok(track)
    }

    fn frame_count(&self) -> usize {
        self.frames.len()
    }

    fn nearest_keyframe_at_or_before(&self, index: usize) -> Option<usize> {
        let limit = index.min(self.frames.len().saturating_sub(1));
        (0..=limit)
            .rev()
            .find(|&i| self.frames[i].world_state.is_some())
    }

    fn restore_verified(&mut self, index: usize) -> Result<u64, &'static str> {
        if index >= self.frames.len() {
            return Err("Frame index out of range");
        }
        if self.metadata_only {
            self.loaded_index = Some(index);
            return Ok(self.frames[index].tick);
        }
        if self.loaded_index == Some(index) {
            return Ok(self.frames[index].tick);
        }

        let target_tick = self.frames[index].tick;
        let target_digest = self.frames[index].digest;
        let fixed_dt = self.fixed_dt;

        // Fast path: sequential forward playback from an already-verified preceding frame without
        // a keyframe on the target tick (avoids re-decoding the earlier keyframe).
        if self.frames[index].world_state.is_none()
            && self.loaded_index.is_some_and(|prev| prev + 1 == index)
        {
            let prev_tick = self.frames[index - 1].tick;
            if let Some(delta) = target_tick.checked_sub(prev_tick)
                && delta > 0
                && delta <= 64
            {
                let cmd_bytes = self.frames[index]
                    .commands
                    .as_ref()
                    .map(|c| c.as_bytes(&self.bytes));
                let fast_ok = match &mut self.world {
                    WorldSlot::D2(w) => {
                        let mut backup = World2dSnapshot::default();
                        w.capture_snapshot(&mut backup);
                        let res = (|| -> Result<(), PhysicsError> {
                            for _ in 0..(delta - 1) {
                                w.step(fixed_dt, &InlineScheduler)?;
                            }
                            if let Some(raw) = cmd_bytes {
                                let cmds = decode_commands_2d(raw)?;
                                apply_commands_2d(w, &cmds)?;
                            }
                            w.step(fixed_dt, &InlineScheduler)?;
                            if w.step_index() != target_tick
                                || w.canonical_digest(DigestMode::ExactInternal)? != target_digest
                            {
                                return Err(PhysicsError::BinaryChecksum);
                            }
                            Ok(())
                        })();
                        if res.is_err() {
                            let _ = w.restore_snapshot(&backup);
                        }
                        res.is_ok()
                    }
                    WorldSlot::D3(w) => {
                        let mut backup = World3dSnapshot::default();
                        w.capture_snapshot(&mut backup);
                        let res = (|| -> Result<(), PhysicsError> {
                            for _ in 0..(delta - 1) {
                                w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                            }
                            if let Some(raw) = cmd_bytes {
                                let cmds = decode_commands_3d(raw)?;
                                apply_commands_3d(w, &cmds)?;
                            }
                            w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                            if w.step_index() != target_tick
                                || w.state_digest(DigestMode::ExactInternal)? != target_digest
                            {
                                return Err(PhysicsError::BinaryChecksum);
                            }
                            Ok(())
                        })();
                        if res.is_err() {
                            let _ = w.restore_snapshot(&backup);
                        }
                        res.is_ok()
                    }
                };
                if fast_ok {
                    self.loaded_index = Some(index);
                    return Ok(target_tick);
                }
            }
        }

        let kf_idx = self
            .nearest_keyframe_at_or_before(index)
            .ok_or("No preceding BARYXWLD keyframe for requested frame")?;
        let kf_tick = self.frames[kf_idx].tick;
        let kf_digest = self.frames[kf_idx].digest;
        let total_steps = target_tick
            .checked_sub(kf_tick)
            .ok_or("Non-monotonic frame tick")?;
        if total_steps > RecordingLimits::default().max_frames as u64 {
            return Err("Sparse replay step gap exceeds safe limit");
        }
        let blob = self.frames[kf_idx]
            .world_state
            .as_ref()
            .map(|b| b.as_bytes(&self.bytes))
            .ok_or("Missing BARYXWLD keyframe blob")?;
        let limits = BinaryLimits::default();

        let err_label = |e: PhysicsError| -> &'static str {
            match e {
                PhysicsError::BinaryCapabilityMissing => {
                    "Keyframe requires registered extension unavailable in Web Replayer"
                }
                PhysicsError::BinaryChecksum => {
                    "Sparse replay digest diverged from recorded frame (missing host input)"
                }
                PhysicsError::BinarySchema => "Unsupported BARYXWLD schema in keyframe",
                PhysicsError::CapacityExceeded => "Keyframe exceeds Web Replayer memory limits",
                _ => "Failed to decode BARYXWLD keyframe",
            }
        };

        match &mut self.world {
            WorldSlot::D2(w) => {
                let mut backup = World2dSnapshot::default();
                w.capture_snapshot(&mut backup);
                let outcome = (|| -> Result<(), PhysicsError> {
                    w.decode_binary_state_with_limits(blob, limits)?;
                    if w.step_index() != kf_tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    if w.canonical_digest(DigestMode::ExactInternal)? != kf_digest {
                        return Err(PhysicsError::BinaryChecksum);
                    }
                    let mut cur_tick = kf_tick;
                    for fi in (kf_idx + 1)..=index {
                        let frame = &self.frames[fi];
                        if frame.tick <= cur_tick || frame.tick > target_tick {
                            return Err(PhysicsError::BinaryMalformed);
                        }
                        for _ in (cur_tick + 1)..frame.tick {
                            w.step(fixed_dt, &InlineScheduler)?;
                        }
                        if let Some(raw) = frame.commands.as_ref().map(|c| c.as_bytes(&self.bytes))
                        {
                            let cmds = decode_commands_2d(raw)?;
                            apply_commands_2d(w, &cmds)?;
                        }
                        w.step(fixed_dt, &InlineScheduler)?;
                        cur_tick = frame.tick;
                    }
                    if w.step_index() != target_tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    if w.canonical_digest(DigestMode::ExactInternal)? != target_digest {
                        return Err(PhysicsError::BinaryChecksum);
                    }
                    Ok(())
                })();
                if let Err(e) = outcome {
                    let _ = w.restore_snapshot(&backup);
                    return Err(err_label(e));
                }
            }
            WorldSlot::D3(w) => {
                let mut backup = World3dSnapshot::default();
                w.capture_snapshot(&mut backup);
                let registry = CustomConstraintRegistry3d::new();
                let outcome = (|| -> Result<(), PhysicsError> {
                    w.decode_binary_state_with_registry_and_limits(blob, &registry, limits)?;
                    if w.step_index() != kf_tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    if w.state_digest(DigestMode::ExactInternal)? != kf_digest {
                        return Err(PhysicsError::BinaryChecksum);
                    }
                    let mut cur_tick = kf_tick;
                    for fi in (kf_idx + 1)..=index {
                        let frame = &self.frames[fi];
                        if frame.tick <= cur_tick || frame.tick > target_tick {
                            return Err(PhysicsError::BinaryMalformed);
                        }
                        for _ in (cur_tick + 1)..frame.tick {
                            w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                        }
                        if let Some(raw) = frame.commands.as_ref().map(|c| c.as_bytes(&self.bytes))
                        {
                            let cmds = decode_commands_3d(raw)?;
                            apply_commands_3d(w, &cmds)?;
                        }
                        w.step_with_scheduler(fixed_dt, &InlineScheduler)?;
                        cur_tick = frame.tick;
                    }
                    if w.step_index() != target_tick {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                    if w.state_digest(DigestMode::ExactInternal)? != target_digest {
                        return Err(PhysicsError::BinaryChecksum);
                    }
                    Ok(())
                })();
                if let Err(e) = outcome {
                    let _ = w.restore_snapshot(&backup);
                    return Err(err_label(e));
                }
            }
        }
        self.loaded_index = Some(index);
        Ok(target_tick)
    }

    fn seek(&mut self, index: usize) -> Result<u64, &'static str> {
        self.restore_verified(index)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DivergenceKind {
    None,
    Digest,
    Tick,
    Length,
    Timestep,
    WorldKind,
}

impl DivergenceKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Digest => "digest",
            Self::Tick => "tick",
            Self::Length => "length",
            Self::Timestep => "timestep",
            Self::WorldKind => "world_kind",
        }
    }
}

struct ReplayerState {
    staging: Vec<u8>,
    peer_a: Option<LoadedTrack>,
    peer_b: Option<LoadedTrack>,
    current_index: usize,
    divergence_kind: DivergenceKind,
    first_diff_index: i32,
    first_diff_tick: Option<u64>,
    summary_json: Vec<u8>,
    last_error: Vec<u8>,
    geometry: Geometry,
    cam_height: f32,
    cam_distance: f32,
    primary_diff_body: Option<u64>,
}

impl Default for ReplayerState {
    fn default() -> Self {
        Self {
            staging: Vec::new(),
            peer_a: None,
            peer_b: None,
            current_index: 0,
            divergence_kind: DivergenceKind::None,
            first_diff_index: -1,
            first_diff_tick: None,
            summary_json: Vec::new(),
            last_error: Vec::new(),
            geometry: Geometry::default(),
            cam_height: 2.0,
            cam_distance: 13.0,
            primary_diff_body: None,
        }
    }
}

impl ReplayerState {
    fn set_error(&mut self, msg: &str) {
        self.last_error.clear();
        self.last_error.extend_from_slice(msg.as_bytes());
    }

    fn clear_error(&mut self) {
        self.last_error.clear();
    }

    fn total_frame_count(&self) -> usize {
        let len_a = self.peer_a.as_ref().map_or(0, LoadedTrack::frame_count);
        let len_b = self.peer_b.as_ref().map_or(0, LoadedTrack::frame_count);
        len_a.max(len_b)
    }

    fn recompute_divergence(&mut self) {
        self.divergence_kind = DivergenceKind::None;
        self.first_diff_index = -1;
        self.first_diff_tick = None;
        let (Some(a), Some(b)) = (&self.peer_a, &self.peer_b) else {
            return;
        };
        if a.kind != b.kind {
            self.divergence_kind = DivergenceKind::WorldKind;
            self.first_diff_index = 0;
            self.first_diff_tick = Some(a.frames[0].tick);
            return;
        }
        let dt_a = canonical_f32_bits(a.fixed_dt);
        let dt_b = canonical_f32_bits(b.fixed_dt);
        if dt_a != dt_b {
            self.divergence_kind = DivergenceKind::Timestep;
            self.first_diff_index = 0;
            self.first_diff_tick = Some(a.frames[0].tick);
            return;
        }
        let shared = a.frames.len().min(b.frames.len());
        for i in 0..shared {
            let fa = &a.frames[i];
            let fb = &b.frames[i];
            if fa.tick != fb.tick {
                self.divergence_kind = DivergenceKind::Tick;
                self.first_diff_index = i as i32;
                self.first_diff_tick = Some(fa.tick);
                return;
            }
            if fa.digest != fb.digest {
                self.divergence_kind = DivergenceKind::Digest;
                self.first_diff_index = i as i32;
                self.first_diff_tick = Some(fa.tick);
                return;
            }
        }
        if a.frames.len() != b.frames.len() {
            let longer_tick = if a.frames.len() > shared {
                a.frames[shared].tick
            } else {
                b.frames[shared].tick
            };
            self.divergence_kind = DivergenceKind::Length;
            self.first_diff_index = shared as i32;
            self.first_diff_tick = Some(longer_tick);
        }
    }

    fn compute_camera_framing(&mut self) {
        self.cam_height = 2.0;
        self.cam_distance = 13.0;
        let track = self
            .peer_a
            .as_ref()
            .filter(|t| !t.metadata_only)
            .or_else(|| self.peer_b.as_ref().filter(|t| !t.metadata_only));
        let Some(a) = track else { return };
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
        let total = self.total_frame_count();
        if total == 0 {
            self.set_error("No recording loaded");
            return false;
        }
        let clamped = index.min(total - 1);
        let prev_a = self.peer_a.as_ref().and_then(|t| t.loaded_index);

        if let Some(a) = &mut self.peer_a
            && clamped < a.frame_count()
            && let Err(msg) = a.seek(clamped)
        {
            self.set_error(msg);
            return false;
        }
        if let Some(b) = &mut self.peer_b
            && clamped < b.frame_count()
            && let Err(msg) = b.seek(clamped)
        {
            // Roll back Peer A to its previous frame so A and B stay transactionally consistent.
            if let (Some(a), Some(pa)) = (&mut self.peer_a, prev_a) {
                let _ = a.seek(pa);
            }
            self.set_error(msg);
            return false;
        }
        self.clear_error();
        self.current_index = clamped;
        self.rebuild_summary();
        true
    }

    fn rebuild_summary(&mut self) {
        self.summary_json.clear();
        self.primary_diff_body = None;
        let total_frames = self.total_frame_count();
        if total_frames == 0 {
            return;
        }
        let idx = self.current_index.min(total_frames - 1);
        let fa = self.peer_a.as_ref().and_then(|a| a.frames.get(idx));
        let fb = self.peer_b.as_ref().and_then(|b| b.frames.get(idx));

        let active_tick = fa
            .map(|f| f.tick)
            .or_else(|| fb.map(|f| f.tick))
            .unwrap_or(0);
        let next_tick_delta = self
            .peer_a
            .as_ref()
            .and_then(|a| {
                a.frames
                    .get(idx)
                    .zip(a.frames.get(idx + 1))
                    .map(|(cur, nxt)| nxt.tick.saturating_sub(cur.tick))
            })
            .or_else(|| {
                self.peer_b.as_ref().and_then(|b| {
                    b.frames
                        .get(idx)
                        .zip(b.frames.get(idx + 1))
                        .map(|(cur, nxt)| nxt.tick.saturating_sub(cur.tick))
                })
            })
            .unwrap_or(1)
            .max(1);

        let is_2d = self
            .peer_a
            .as_ref()
            .or(self.peer_b.as_ref())
            .is_some_and(|t| t.kind == WorldKind::World2d);
        let fixed_dt = self
            .peer_a
            .as_ref()
            .or(self.peer_b.as_ref())
            .map_or(1.0 / 60.0, |t| t.fixed_dt);
        let fixed_dt_b = self.peer_b.as_ref().map(|t| t.fixed_dt);
        let metadata_only = self.peer_a.as_ref().is_some_and(|t| t.metadata_only)
            || self.peer_b.as_ref().is_some_and(|t| t.metadata_only);

        let digest_a = fa.map(|f| hex32(&f.digest)).unwrap_or_default();
        let digest_b = fb.map(|f| hex32(&f.digest)).unwrap_or_default();

        let has_b_track = self.peer_b.is_some();
        let has_a_frame = fa.is_some();
        let has_b_frame = fb.is_some();
        let timestep_mismatch = self.divergence_kind == DivergenceKind::Timestep;

        let compare_state = if !has_b_track {
            if metadata_only {
                "metadata_only"
            } else {
                "single_peer"
            }
        } else if timestep_mismatch {
            "timestep_mismatch"
        } else if !has_a_frame {
            "missing_peer_a"
        } else if !has_b_frame {
            "missing_peer_b"
        } else if let (Some(a_f), Some(b_f)) = (fa, fb) {
            if a_f.tick == b_f.tick && a_f.digest == b_f.digest {
                if metadata_only {
                    "metadata_only"
                } else {
                    "match"
                }
            } else {
                "mismatch"
            }
        } else {
            "mismatch"
        };

        let digest_match = matches!(compare_state, "match" | "single_peer")
            || (compare_state == "metadata_only"
                && fa
                    .zip(fb)
                    .is_none_or(|(a_f, b_f)| a_f.tick == b_f.tick && a_f.digest == b_f.digest));

        // Derive BOTH stats and profile from the SAME active source track so dual-peer
        // metadata/frame counts never mix across peers.
        let active_source = if let Some((t, f)) = self
            .peer_a
            .as_ref()
            .filter(|t| !t.metadata_only)
            .and_then(|t| t.frames.get(idx).map(|f| (t, f)))
        {
            Some((t, f))
        } else if let Some((t, f)) = self
            .peer_b
            .as_ref()
            .filter(|t| !t.metadata_only)
            .and_then(|t| t.frames.get(idx).map(|f| (t, f)))
        {
            Some((t, f))
        } else if let Some((t, f)) = self
            .peer_a
            .as_ref()
            .and_then(|t| t.frames.get(idx).map(|f| (t, f)))
        {
            Some((t, f))
        } else {
            self.peer_b
                .as_ref()
                .and_then(|t| t.frames.get(idx).map(|f| (t, f)))
        };

        let (bodies, awake, sleeping, islands, contacts, joints, profile) = match active_source {
            Some((track, frame)) if !track.metadata_only => {
                let (bodies, awake, sleeping, islands, contacts, joints, fallback_profile) =
                    match &track.world {
                        WorldSlot::D2(w) => {
                            let s = w.stats();
                            let p = w.step_profile();
                            let bp = p.nanos[0].saturating_add(p.nanos[6]) / 1_000;
                            let np = p.nanos[1] / 1_000;
                            let sv = p.nanos[4] / 1_000;
                            let tot =
                                p.nanos.iter().copied().fold(0u64, u64::saturating_add) / 1_000;
                            (
                                s.body_count,
                                s.awake_dynamic_body_count,
                                s.sleeping_dynamic_body_count,
                                s.awake_island_count + s.sleeping_island_count,
                                s.contact_point_count,
                                s.joint_count,
                                [bp, np, sv, tot],
                            )
                        }
                        WorldSlot::D3(w) => {
                            let s = w.stats();
                            let p = w.step_profile();
                            let bp = p.nanos[0].saturating_add(p.nanos[8]) / 1_000;
                            let np = p.nanos[1] / 1_000;
                            let sv = p.nanos[5] / 1_000;
                            let tot =
                                p.nanos.iter().copied().fold(0u64, u64::saturating_add) / 1_000;
                            (
                                s.body_count,
                                s.awake_dynamic_body_count,
                                s.sleeping_dynamic_body_count,
                                s.awake_island_count + s.sleeping_island_count,
                                s.contact_point_count,
                                s.joint_count,
                                [bp, np, sv, tot],
                            )
                        }
                    };
                let profile = frame
                    .profile
                    .map(|p| [p.broadphase_us, p.narrowphase_us, p.solver_us, p.total_us])
                    .unwrap_or(fallback_profile);
                (bodies, awake, sleeping, islands, contacts, joints, profile)
            }
            Some((_, frame)) => match frame.profile {
                Some(p) => (
                    p.body_count as usize,
                    p.awake_count as usize,
                    p.sleeping_count as usize,
                    0,
                    p.contact_count as usize,
                    p.joint_count as usize,
                    [p.broadphase_us, p.narrowphase_us, p.solver_us, p.total_us],
                ),
                None => (0, 0, 0, 0, 0, 0, [0; 4]),
            },
            None => (0, 0, 0, 0, 0, 0, [0; 4]),
        };

        let mut divergent_bodies = 0u32;
        let mut max_pos_delta = 0.0_f32;
        let mut diff_kind = "none";
        let mut diff_target = String::new();
        let mut diff_field = String::new();
        let mut a_bits_str = String::new();
        let mut b_bits_str = String::new();
        let mut ulp_str = String::from("null");

        if timestep_mismatch {
            diff_kind = "TimestepMismatch";
            diff_target = String::from("Header");
            diff_field = String::from("fixed_dt");
            let a_bits = canonical_f32_bits(fixed_dt);
            let b_bits = canonical_f32_bits(fixed_dt_b.unwrap_or(fixed_dt));
            let _ = write!(a_bits_str, "0x{a_bits:08x}");
            let _ = write!(b_bits_str, "0x{b_bits:08x}");
            if let Some(u) = ulp_distance_f32(a_bits, b_bits) {
                ulp_str = u.to_string();
            }
        } else if !has_a_frame && has_b_frame {
            diff_kind = "MissingPeerA";
            diff_target = String::from("Peer A");
            diff_field = String::from("frame");
        } else if has_a_frame && has_b_track && !has_b_frame {
            diff_kind = "MissingPeerB";
            diff_target = String::from("Peer B");
            diff_field = String::from("frame");
        } else if let (Some(a), Some(b)) = (&self.peer_a, &self.peer_b)
            && has_a_frame
            && has_b_frame
            && !a.metadata_only
            && !b.metadata_only
        {
            match (&a.world, &b.world) {
                (WorldSlot::D3(wa), WorldSlot::D3(wb)) => {
                    let (count, max_dp) = count_divergent_bodies_3d(wa, wb);
                    divergent_bodies = count;
                    max_pos_delta = max_dp;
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
                    } else if compare_state == "mismatch" {
                        diff_kind = "Unclassified";
                        diff_target = String::from("Internal / Config / Extension state");
                    }
                }
                (WorldSlot::D2(wa), WorldSlot::D2(wb)) => {
                    let (count, max_dp) = count_divergent_bodies_2d(wa, wb);
                    divergent_bodies = count;
                    max_pos_delta = max_dp;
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
                    } else if compare_state == "mismatch" {
                        diff_kind = "Unclassified";
                        diff_target = String::from("Internal / Config / Extension state");
                    }
                }
                _ => {}
            }
        } else if compare_state == "mismatch" && metadata_only {
            diff_kind = "MetadataOnly";
            diff_target = String::from("Digest-only archive (no BARYXWLD keyframes)");
        }

        let first_diff_tick_num = self
            .first_diff_tick
            .map_or(-1_i64, |t| t.min(i64::MAX as u64) as i64);
        let first_diff_tick_str = self
            .first_diff_tick
            .map(|t| t.to_string())
            .unwrap_or_default();

        let safe_max_pos_delta = if max_pos_delta.is_finite() && max_pos_delta >= 0.0 {
            max_pos_delta
        } else {
            0.0
        };
        let note_a = self
            .peer_a
            .as_ref()
            .and_then(|a| {
                a.frames
                    .get(idx)
                    .and_then(|f| f.note.as_ref())
                    .map(|n| n.as_str(&a.bytes))
            })
            .unwrap_or("");
        let note_b = self
            .peer_b
            .as_ref()
            .and_then(|b| {
                b.frames
                    .get(idx)
                    .and_then(|f| f.note.as_ref())
                    .map(|n| n.as_str(&b.bytes))
            })
            .unwrap_or("");

        let mut json = String::with_capacity(768);
        let _ = write!(
            json,
            "{{\"index\":{},\"frameCount\":{},\"frameCountA\":{},\"frameCountB\":{},\
             \"tick\":{},\"tickStr\":\"{}\",\"nextTickDelta\":{},\
             \"is2d\":{},\"fixedDt\":{},\"fixedDtB\":{},\
             \"labelA\":\"{}\",\"labelB\":\"{}\",\
             \"hasA\":{},\"hasB\":{},\"hasAFrame\":{},\"hasBFrame\":{},\"metadataOnly\":{},\
             \"digestA\":\"{}\",\"digestB\":\"{}\",\"digestMatch\":{},\
             \"compareState\":\"{}\",\"divergenceKind\":\"{}\",\
             \"firstDiffIndex\":{},\"firstDiffTick\":{},\"firstDiffTickStr\":\"{}\",\
             \"noteA\":\"{}\",\"noteB\":\"{}\",\
             \"bodies\":{},\"awake\":{},\"sleeping\":{},\"islands\":{},\"contacts\":{},\"joints\":{},\
             \"profile\":{{\"broadphase_us\":{},\"narrowphase_us\":{},\"solver_us\":{},\"total_us\":{}}},\
             \"divergentBodies\":{},\"maxPosDelta\":{},\"diffKind\":\"{}\",\"diffTarget\":\"{}\",\"diffField\":\"{}\",\
             \"aBits\":\"{}\",\"bBits\":\"{}\",\"ulp\":{}}}",
            idx,
            total_frames,
            self.peer_a.as_ref().map_or(0, LoadedTrack::frame_count),
            self.peer_b.as_ref().map_or(0, LoadedTrack::frame_count),
            active_tick,
            active_tick,
            next_tick_delta,
            is_2d,
            fixed_dt,
            fixed_dt_b.map_or_else(|| String::from("null"), |v| format!("{v}")),
            escape_json(self.peer_a.as_ref().map_or("", |a| a.label.as_str())),
            escape_json(self.peer_b.as_ref().map_or("", |b| b.label.as_str())),
            self.peer_a.is_some(),
            has_b_track,
            has_a_frame,
            has_b_frame,
            metadata_only,
            digest_a,
            digest_b,
            digest_match,
            compare_state,
            self.divergence_kind.as_str(),
            self.first_diff_index,
            first_diff_tick_num,
            first_diff_tick_str,
            escape_json(note_a),
            escape_json(note_b),
            bodies,
            awake,
            sleeping,
            islands,
            contacts,
            joints,
            profile[0],
            profile[1],
            profile[2],
            profile[3],
            divergent_bodies,
            safe_max_pos_delta,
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
        let is_2d = self
            .peer_a
            .as_ref()
            .or(self.peer_b.as_ref())
            .is_some_and(|t| t.kind == WorldKind::World2d);
        let flags = decode_debug_flags(raw_flags, is_2d);
        let has_a_frame = self
            .peer_a
            .as_ref()
            .is_some_and(|a| !a.metadata_only && self.current_index < a.frame_count());
        let has_b_frame = self
            .peer_b
            .as_ref()
            .is_some_and(|b| !b.metadata_only && self.current_index < b.frame_count());

        match peer_mode {
            1 => {
                if has_a_frame && let Some(a) = &self.peer_a {
                    draw_world_slot(&a.world, flags, &mut self.geometry);
                }
            }
            2 => {
                // Strictly render Peer B only — NEVER fall back to Peer A when B lacks this frame.
                if has_b_frame && let Some(b) = &self.peer_b {
                    draw_world_slot(&b.world, flags, &mut self.geometry);
                }
            }
            _ => {
                if has_a_frame && let Some(a) = &self.peer_a {
                    draw_world_slot(&a.world, flags, &mut self.geometry);
                    if has_b_frame && let Some(b) = &self.peer_b {
                        draw_diff_overlay(
                            &a.world,
                            &b.world,
                            self.primary_diff_body,
                            &mut self.geometry,
                        );
                    }
                } else if has_b_frame && let Some(b) = &self.peer_b {
                    draw_world_slot(&b.world, flags, &mut self.geometry);
                }
            }
        }
        self.geometry.finalize_tri_edges();
    }
}

fn canonical_f32_bits(v: f32) -> u32 {
    (if v == 0.0 { 0.0 } else { v }).to_bits()
}

fn body_shapes_differ_3d(wa: &World3d, wb: &World3d, owner: BodyId3d) -> bool {
    let mut sa: Vec<(ShapeId3d, ShapeDesc3d)> = Vec::new();
    let mut sb: Vec<(ShapeId3d, ShapeDesc3d)> = Vec::new();
    wa.visit_shapes(|id, b, desc| {
        if b == owner {
            sa.push((id, desc.clone()));
        }
    });
    wb.visit_shapes(|id, b, desc| {
        if b == owner {
            sb.push((id, desc.clone()));
        }
    });
    if sa.len() != sb.len() {
        return true;
    }
    sa.sort_by_key(|(id, _)| id.raw());
    sb.sort_by_key(|(id, _)| id.raw());
    sa.iter().zip(&sb).any(|((ia, da), (ib, db))| {
        ia != ib
            || da.local_transform != db.local_transform
            || da.friction.to_bits() != db.friction.to_bits()
            || da.restitution.to_bits() != db.restitution.to_bits()
            || da.density.to_bits() != db.density.to_bits()
            || da.is_sensor != db.is_sensor
            || da.filter != db.filter
            || shape3d_geom_differs(&da.shape, &db.shape)
    })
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

fn body_shapes_differ_2d(wa: &World2d, wb: &World2d, owner: BodyId2d) -> bool {
    let mut sa: Vec<(ShapeId2d, ShapeDesc2d)> = Vec::new();
    let mut sb: Vec<(ShapeId2d, ShapeDesc2d)> = Vec::new();
    wa.visit_shapes(|id, b, desc| {
        if b == owner {
            sa.push((id, desc.clone()));
        }
    });
    wb.visit_shapes(|id, b, desc| {
        if b == owner {
            sb.push((id, desc.clone()));
        }
    });
    if sa.len() != sb.len() {
        return true;
    }
    sa.sort_by_key(|(id, _)| id.raw());
    sb.sort_by_key(|(id, _)| id.raw());
    sa.iter().zip(&sb).any(|((ia, da), (ib, db))| {
        ia != ib
            || da.local_transform != db.local_transform
            || da.friction.to_bits() != db.friction.to_bits()
            || da.restitution.to_bits() != db.restitution.to_bits()
            || da.density.to_bits() != db.density.to_bits()
            || da.is_sensor != db.is_sensor
            || da.filter != db.filter
            || shape2d_geom_differs(&da.shape, &db.shape)
    })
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

fn body_diverges_3d(wa: &World3d, wb: &World3d, id: BodyId3d) -> (bool, f32) {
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
            let shape_diff = body_shapes_differ_3d(wa, wb, id);
            (pos_diff || rot_diff || vel_diff || shape_diff, dp)
        }
        _ => (true, 0.0),
    }
}

fn body_diverges_2d(wa: &World2d, wb: &World2d, id: BodyId2d) -> (bool, f32) {
    match (wa.body_transform(id), wb.body_transform(id)) {
        (Some(pa), Some(pb)) => {
            let dp = (pb.p - pa.p).length();
            let pos_diff =
                pa.p.x.to_bits() != pb.p.x.to_bits() || pa.p.y.to_bits() != pb.p.y.to_bits();
            let rot_diff = pa.q.cos.to_bits() != pb.q.cos.to_bits()
                || pa.q.sin.to_bits() != pb.q.sin.to_bits();
            let vel_diff = wa.body_velocity(id) != wb.body_velocity(id);
            let shape_diff = body_shapes_differ_2d(wa, wb, id);
            (pos_diff || rot_diff || vel_diff || shape_diff, dp)
        }
        _ => (true, 0.0),
    }
}

fn count_divergent_bodies_3d(wa: &World3d, wb: &World3d) -> (u32, f32) {
    let mut ids = BTreeSet::new();
    wa.visit_bodies(|id, _| {
        ids.insert(id.raw());
    });
    wb.visit_bodies(|id, _| {
        ids.insert(id.raw());
    });
    let mut count = 0u32;
    let mut max_dp = 0.0_f32;
    for raw in ids {
        let id = BodyId3d::from_raw((raw >> 32) as u32, raw as u32);
        let (div, dp) = body_diverges_3d(wa, wb, id);
        if div {
            count += 1;
            if dp.is_finite() {
                max_dp = verim::math::max_f32(max_dp, dp);
            }
        }
    }
    (count, max_dp)
}

fn count_divergent_bodies_2d(wa: &World2d, wb: &World2d) -> (u32, f32) {
    let mut ids = BTreeSet::new();
    wa.visit_bodies(|id, _| {
        ids.insert(id.raw());
    });
    wb.visit_bodies(|id, _| {
        ids.insert(id.raw());
    });
    let mut count = 0u32;
    let mut max_dp = 0.0_f32;
    for raw in ids {
        let id = BodyId2d::from_raw((raw >> 32) as u32, raw as u32);
        let (div, dp) = body_diverges_2d(wa, wb, id);
        if div {
            count += 1;
            if dp.is_finite() {
                max_dp = verim::math::max_f32(max_dp, dp);
            }
        }
    }
    (count, max_dp)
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

fn draw_ring_3d(g: &mut Geometry, center: Vec3, u: Vec3, v: Vec3, r: f32, color: u32) {
    const SEG: usize = 16;
    let step = core::f32::consts::TAU / SEG as f32;
    let mut prev = center + u * r;
    for i in 1..=SEG {
        let (s, c) = verim::math::sin_cos(i as f32 * step);
        let cur = center + u * (c * r) + v * (s * r);
        DebugDraw3d::line(g, prev, cur, color);
        prev = cur;
    }
}

fn ortho_basis(axis: Vec3) -> (Vec3, Vec3) {
    let n = axis.normalize_or_zero();
    let ref_v = if verim::math::abs_f32(n.y) < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let u = n.cross(ref_v).normalize_or_zero();
    let v = n.cross(u);
    (u, v)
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
        Shape3d::Sphere(s) => {
            let c = tf.transform_point(s.center);
            let ax = tf.q.rotate(Vec3::X);
            let ay = tf.q.rotate(Vec3::Y);
            let az = tf.q.rotate(Vec3::Z);
            draw_ring_3d(g, c, ax, ay, s.radius, color);
            draw_ring_3d(g, c, ay, az, s.radius, color);
            draw_ring_3d(g, c, az, ax, s.radius, color);
        }
        Shape3d::Capsule(cap) => {
            let wa = tf.transform_point(cap.a);
            let wb = tf.transform_point(cap.b);
            let axis = wb - wa;
            let (u, v) = if axis.length_squared() > 1e-12 {
                ortho_basis(axis)
            } else {
                (tf.q.rotate(Vec3::X), tf.q.rotate(Vec3::Z))
            };
            draw_ring_3d(g, wa, u, v, cap.radius, color);
            draw_ring_3d(g, wb, u, v, cap.radius, color);
            for dir in [u, -u, v, -v] {
                DebugDraw3d::line(g, wa + dir * cap.radius, wb + dir * cap.radius, color);
            }
        }
        Shape3d::Cylinder(cyl) => {
            let top = tf.transform_point(Vec3::new(0.0, cyl.half_height, 0.0));
            let bot = tf.transform_point(Vec3::new(0.0, -cyl.half_height, 0.0));
            let u = tf.q.rotate(Vec3::X);
            let v = tf.q.rotate(Vec3::Z);
            draw_ring_3d(g, top, u, v, cyl.radius, color);
            draw_ring_3d(g, bot, u, v, cyl.radius, color);
            for dir in [u, -u, v, -v] {
                DebugDraw3d::line(g, top + dir * cyl.radius, bot + dir * cyl.radius, color);
            }
        }
        _ => {
            let aabb = shape.compute_aabb(tf);
            draw_box_wire_3d(g, aabb.min, aabb.max, color);
        }
    }
}

fn draw_circle_2d(g: &mut Geometry, center: Vec2, radius: f32, color: u32) {
    const SEG: usize = 20;
    let step = core::f32::consts::TAU / SEG as f32;
    let mut prev = center + Vec2::new(radius, 0.0);
    for i in 1..=SEG {
        let (s, c) = verim::math::sin_cos(i as f32 * step);
        let cur = center + Vec2::new(c * radius, s * radius);
        DebugDraw2d::line(g, prev, cur, color);
        prev = cur;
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
        Shape2d::Circle(c) => {
            draw_circle_2d(g, tf.transform_point(c.center), c.radius, color);
        }
        Shape2d::Capsule(cap) => {
            let wa = tf.transform_point(cap.a);
            let wb = tf.transform_point(cap.b);
            let d = wb - wa;
            let n = if d.length_squared() > 1e-12 {
                let u = d.normalize_or_zero();
                Vec2::new(-u.y, u.x)
            } else {
                Vec2::Y
            };
            DebugDraw2d::line(g, wa + n * cap.radius, wb + n * cap.radius, color);
            DebugDraw2d::line(g, wa - n * cap.radius, wb - n * cap.radius, color);
            draw_circle_2d(g, wa, cap.radius, color);
            draw_circle_2d(g, wb, cap.radius, color);
        }
        Shape2d::Segment(seg) => {
            DebugDraw2d::line(
                g,
                tf.transform_point(seg.a),
                tf.transform_point(seg.b),
                color,
            );
        }
        Shape2d::Polygon(poly) => {
            let n = poly.count as usize;
            if n >= 3 {
                for i in 0..n {
                    let a = tf.transform_point(poly.vertices[i]);
                    let b = tf.transform_point(poly.vertices[(i + 1) % n]);
                    DebugDraw2d::line(g, a, b, color);
                }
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
            wb.visit_shapes(|_, owner, desc| {
                let Some(pb) = wb.body_transform(owner) else {
                    return;
                };
                if !body_diverges_3d(wa, wb, owner).0 {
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
                if !body_diverges_2d(wa, wb, owner).0 {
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

#[derive(Clone, Copy)]
enum FieldValueKind {
    F32,
    F64,
    U64,
    Int,
}

fn classify_diff_field(field: &str) -> FieldValueKind {
    match field {
        "origin.x" | "origin.y" | "origin.z" => FieldValueKind::F64,
        "user_data" | "body_a" | "body_b" | "body_id" | "owner" | "collider.id"
        | "compound.body" | "compound.shape" | "shape.geometry" | "island_root" => {
            FieldValueKind::U64
        }
        "awake"
        | "sleeping"
        | "disabled"
        | "quarantined"
        | "body_type"
        | "flags"
        | "locked_axes"
        | "set_index"
        | "shape_count"
        | "link_count"
        | "point_count"
        | "manifold_count"
        | "polygon.count"
        | "point.feature_id"
        | "touching"
        | "is_sensor"
        | "enable_hit_events"
        | "enable_limit"
        | "enable_motor"
        | "collide_connected"
        | "kind"
        | "shape.kind"
        | "filter.memberships"
        | "filter.filters"
        | "cache.phase"
        | "cache.rows"
        | "collider.link"
        | "compound.epoch"
        | "compound.generation"
        | "compound.ordinal"
        | "compound.slots"
        | "compounds.len"
        | "generic6dof.axis"
        | "pulley.allow_slack"
        | "swing_twist.has_motor"
        | "material"
        | "articulation" => FieldValueKind::Int,
        _ => FieldValueKind::F32,
    }
}

fn format_typed_bits(
    field: &str,
    a_bits: u64,
    b_bits: u64,
    a_bits_s: &mut String,
    b_bits_s: &mut String,
    ulp_s: &mut String,
) {
    match classify_diff_field(field) {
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
            format_typed_bits(f, a_bits, b_bits, a_bits_s, b_bits_s, ulp_s);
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
    let mut rec_a = WorldRecorder3d::try_new(dt, "peer-a-reference").ok()?;
    let mut rec_b = WorldRecorder3d::try_new(
        dt,
        if inject_desync {
            "peer-b-desync-1ulp"
        } else {
            "peer-b-control"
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
        let track = match LoadedTrack::from_bytes(bytes) {
            Ok(t) => t,
            Err(msg) => {
                r.set_error(msg);
                return 0;
            }
        };
        let prev_a = r.peer_a.replace(track);
        let prev_b = if r
            .peer_b
            .as_ref()
            .is_some_and(|b| b.kind != r.peer_a.as_ref().unwrap().kind)
        {
            r.peer_b.take()
        } else {
            None
        };
        let prev_idx = r.current_index;
        r.recompute_divergence();
        if !r.seek(0) {
            // Roll back completely on error.
            r.peer_a = prev_a;
            if prev_b.is_some() {
                r.peer_b = prev_b;
            }
            r.current_index = prev_idx;
            r.recompute_divergence();
            r.rebuild_summary();
            return 0;
        }
        r.compute_camera_framing();
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_commit_b() -> u32 {
    with_replayer(|r| {
        let bytes = core::mem::take(&mut r.staging);
        let track = match LoadedTrack::from_bytes(bytes) {
            Ok(t) => t,
            Err(msg) => {
                r.set_error(msg);
                return 0;
            }
        };
        if r.peer_a.as_ref().is_some_and(|a| a.kind != track.kind) {
            r.set_error("Peer B WorldKind does not match Peer A");
            return 0;
        }
        if r.peer_a.is_none() {
            r.peer_a = Some(track);
            r.recompute_divergence();
            if !r.seek(0) {
                r.peer_a = None;
                return 0;
            }
            r.compute_camera_framing();
            return 1;
        }
        let prev_b = r.peer_b.replace(track);
        let prev_idx = r.current_index;
        r.recompute_divergence();
        let target = if r.first_diff_index >= 0 {
            (r.first_diff_index as usize).min(r.total_frame_count().saturating_sub(1))
        } else {
            r.current_index.min(r.total_frame_count().saturating_sub(1))
        };
        if !r.seek(target) {
            r.peer_b = prev_b;
            r.current_index = prev_idx;
            r.recompute_divergence();
            r.rebuild_summary();
            return 0;
        }
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_clear_b() -> u32 {
    with_replayer(|r| {
        r.peer_b = None;
        r.recompute_divergence();
        let clamped = r.current_index.min(r.total_frame_count().saturating_sub(1));
        if r.peer_a.is_some() {
            let _ = r.seek(clamped);
        } else {
            r.rebuild_summary();
        }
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
        let (Ok(ta), Ok(tb)) = (
            LoadedTrack::from_bytes(bytes_a),
            LoadedTrack::from_bytes(bytes_b),
        ) else {
            r.set_error("Failed to initialize built-in demo archive");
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
    with_replayer(|r| r.total_frame_count() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_is_2d() -> u32 {
    with_replayer(|r| {
        u32::from(
            r.peer_a
                .as_ref()
                .or(r.peer_b.as_ref())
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
pub extern "C" fn replayer_last_error_ptr() -> *const u8 {
    with_replayer(|r| r.last_error.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_last_error_len() -> u32 {
    with_replayer(|r| r.last_error.len() as u32)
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

    fn summary_str() -> String {
        with_replayer(|r| String::from_utf8(r.summary_json.clone()).unwrap())
    }

    #[test]
    fn butterfly_1_ulp_presets_diverge_visibly_and_preserve_tiny_delta() {
        for preset in [0u32, 2u32] {
            assert_eq!(replayer_load_demo(preset), 1);
            assert_eq!(replayer_first_diff_index(), 16);
            let s16 = summary_str();
            assert!(
                !s16.contains("\"maxPosDelta\":0,"),
                "preset {preset} tick 16 truncated 1-ULP delta to zero: {s16}"
            );
            assert!(s16.contains("\"compareState\":\"mismatch\""), "{s16}");
            assert!(s16.contains("\"ulp\":1"), "{s16}");
            assert!(s16.contains("\"joints\":0"), "{s16}");
            assert!(s16.contains("\"profile\":{\"broadphase_us\":"), "{s16}");

            assert_eq!(replayer_seek(115), 1);
            let s115 = summary_str();
            assert!(
                !s115.contains("\"maxPosDelta\":0,"),
                "preset {preset} did not visibly diverge by tick 115: {s115}"
            );
        }
        assert_eq!(replayer_load_demo(1), 1);
        assert_eq!(replayer_first_diff_index(), -1);
        let s1 = summary_str();
        assert!(s1.contains("\"compareState\":\"match\""), "{s1}");
    }

    #[test]
    fn unequal_length_tracks_report_missing_peer_and_empty_b_only_view() {
        let (a_long, _) = build_demo_3d(true).unwrap(); // 121 frames
        let (b_short, _) = build_demo_3d(false).unwrap(); // 91 frames

        // A longer (121), B shorter (91).
        with_replayer(|r| r.staging = a_long.clone());
        assert_eq!(replayer_commit_a(), 1);
        with_replayer(|r| r.staging = b_short.clone());
        assert_eq!(replayer_commit_b(), 1);
        assert_eq!(replayer_frame_count(), 121);
        assert_eq!(replayer_seek(95), 1);
        let s = summary_str();
        assert!(s.contains("\"digestMatch\":false"), "{s}");
        assert!(s.contains("\"compareState\":\"missing_peer_b\""), "{s}");
        assert!(s.contains("\"hasBFrame\":false"), "{s}");
        // Peer B only mode MUST emit zero geometry instead of drawing Peer A.
        replayer_render(1 << 11, 2);
        assert_eq!(replayer_tri_count(), 0);
        assert_eq!(replayer_line_count(), 0);

        // Reversed: A shorter (91), B longer (121) — timeline MUST reach index 112.
        with_replayer(|r| r.staging = b_short);
        assert_eq!(replayer_commit_a(), 1);
        with_replayer(|r| r.staging = a_long);
        assert_eq!(replayer_commit_b(), 1);
        assert_eq!(replayer_frame_count(), 121);
        assert_eq!(replayer_seek(112), 1);
        let s2 = summary_str();
        assert!(s2.contains("\"index\":112"), "{s2}");
        assert!(s2.contains("\"compareState\":\"missing_peer_a\""), "{s2}");
        assert!(s2.contains("\"hasAFrame\":false"), "{s2}");
        replayer_render(1 << 11, 1);
        assert_eq!(replayer_tri_count(), 0);
    }

    #[test]
    fn u64_user_data_is_not_truncated_and_b_only_bodies_are_counted() {
        let dt = 1.0 / 60.0;
        let mut wa = World2d::new();
        let mut wb = World2d::new();
        let mut desc_a = BodyDesc2d::dynamic_at(Vec2::ZERO);
        desc_a.user_data = 0;
        let mut desc_b = BodyDesc2d::dynamic_at(Vec2::ZERO);
        desc_b.user_data = 1u64 << 32;
        wa.create_body(desc_a).unwrap();
        wb.create_body(desc_b).unwrap();

        let mut ra = WorldRecorder2d::try_new(dt, "a").unwrap();
        let mut rb = WorldRecorder2d::try_new(dt, "b").unwrap();
        ra.record_frame(&wa, None).unwrap();
        rb.record_frame(&wb, None).unwrap();

        with_replayer(|r| r.staging = ra.to_bytes().unwrap());
        assert_eq!(replayer_commit_a(), 1);
        with_replayer(|r| r.staging = rb.to_bytes().unwrap());
        assert_eq!(replayer_commit_b(), 1);
        let s = summary_str();
        assert!(s.contains("\"aBits\":\"0x0000000000000000\""), "{s}");
        assert!(s.contains("\"bBits\":\"0x0000000100000000\""), "{s}");
        assert!(s.contains("\"ulp\":null"), "{s}");

        // B has an extra body not in A -> divergentBodies >= 1.
        let mut wc = World2d::new();
        let mut wd = World2d::new();
        wc.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        wd.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        wd.create_body(BodyDesc2d::dynamic_at(Vec2::new(2.0, 0.0)))
            .unwrap();
        let (count, _) = count_divergent_bodies_2d(&wc, &wd);
        assert_eq!(count, 1);

        // Invalid upload must preserve prior active session atomically.
        with_replayer(|r| r.staging = b"NOT_A_VALID_BARYXREC".to_vec());
        assert_eq!(replayer_commit_a(), 0);
        assert_eq!(replayer_frame_count(), 1);
    }

    #[test]
    fn v2_compressed_command_stream_and_embedded_profile_seek_exactly() {
        use baryx::recording::{RecordedCommand2d, RecordingStepProfile};
        let dt = 1.0 / 60.0;
        let mut world = World2d::new();
        let body = world
            .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
            .unwrap();
        let mut rec = WorldRecorder2d::try_new(dt, "v2-stream")
            .unwrap()
            .with_keyframe_interval(100)
            .with_compression(true)
            .with_profile_capture(true);
        rec.record_keyframe(&world, Some("start")).unwrap();
        for t in 1..=10u64 {
            let cmds = if t == 5 {
                vec![RecordedCommand2d::ApplyImpulse {
                    body_id: body,
                    impulse: Vec2::new(4.0, 2.0),
                }]
            } else {
                Vec::new()
            };
            rec.step_and_record(&mut world, &cmds, None).unwrap();
        }
        // Inject a deterministic embedded profile on the final frame to confirm UI readout.
        let mut archive = rec.archive().clone();
        archive.frames[10].profile = Some(RecordingStepProfile {
            broadphase_us: 11,
            narrowphase_us: 22,
            solver_us: 33,
            total_us: 77,
            body_count: 1,
            awake_count: 1,
            sleeping_count: 0,
            contact_count: 0,
            joint_count: 0,
            extension_count: 0,
            max_penetration_m: 0.0,
            max_contact_impulse: 0.0,
        });
        let mut bytes = Vec::new();
        baryx::recording::encode_recording_with_options(
            &archive,
            baryx::recording::RecordingEncodeOptions {
                compress: true,
                ..Default::default()
            },
            &mut bytes,
        )
        .unwrap();

        with_replayer(|r| r.staging = bytes);
        assert_eq!(replayer_commit_a(), 1);
        assert_eq!(replayer_frame_count(), 11);
        assert_eq!(replayer_seek(10), 1);
        let s = summary_str();
        assert!(
            s.contains("\"profile\":{\"broadphase_us\":11,\"narrowphase_us\":22,\"solver_us\":33,\"total_us\":77}"),
            "expected embedded v2 profile in summary: {s}"
        );
    }

    #[test]
    fn sparse_replay_step_gap_exceeding_limit_is_rejected_for_2d_and_3d() {
        use baryx::recording::{RecordingArchive, RecordingEncodeOptions, RecordingFrame};
        let dt = 1.0 / 60.0;
        let bad_tick = RecordingLimits::default().max_frames as u64 + 5;

        // 2D sparse archive with huge tick gap.
        let w2 = World2d::new();
        let mut blob2 = Vec::new();
        w2.encode_binary_state(&mut blob2).unwrap();
        let d2 = w2.canonical_digest(DigestMode::ExactInternal).unwrap();
        let archive2 = RecordingArchive {
            world_kind: WorldKind::World2d,
            fixed_dt: dt,
            label: "dos-2d".to_string(),
            frames: vec![
                RecordingFrame {
                    tick: 0,
                    digest: d2,
                    world_state: Some(blob2),
                    note: None,
                    commands: None,
                    profile: None,
                },
                RecordingFrame::new(bad_tick, d2),
            ],
        };
        let mut bytes2 = Vec::new();
        baryx::recording::encode_recording_with_options(
            &archive2,
            RecordingEncodeOptions::default(),
            &mut bytes2,
        )
        .unwrap();
        let mut track2 = LoadedTrack::from_bytes(bytes2).unwrap();
        assert_eq!(
            track2.seek(1),
            Err("Sparse replay step gap exceeds safe limit")
        );

        // 3D sparse archive with huge tick gap.
        let w3 = World3d::new();
        let mut blob3 = Vec::new();
        w3.encode_binary_state(&mut blob3).unwrap();
        let d3 = w3.state_digest(DigestMode::ExactInternal).unwrap();
        let archive3 = RecordingArchive {
            world_kind: WorldKind::World3d,
            fixed_dt: dt,
            label: "dos-3d".to_string(),
            frames: vec![
                RecordingFrame {
                    tick: 0,
                    digest: d3,
                    world_state: Some(blob3),
                    note: None,
                    commands: None,
                    profile: None,
                },
                RecordingFrame::new(bad_tick, d3),
            ],
        };
        let mut bytes3 = Vec::new();
        baryx::recording::encode_recording_with_options(
            &archive3,
            RecordingEncodeOptions::default(),
            &mut bytes3,
        )
        .unwrap();
        let mut track3 = LoadedTrack::from_bytes(bytes3).unwrap();
        assert_eq!(
            track3.seek(1),
            Err("Sparse replay step gap exceeds safe limit")
        );
    }

    #[test]
    fn zero_copy_uncompressed_and_same_peer_stats_profile_consistency() {
        use baryx::recording::{
            RecordingArchive, RecordingEncodeOptions, RecordingFrame, RecordingStepProfile,
            StreamChunkConfig,
        };
        let dt = 1.0 / 60.0;

        // 1. Uncompressed single-archive BARYXREC keeps Slice zero-copy storage;
        //    compressed v2 and BARYXSTR fall back to Owned storage.
        let mut w = World2d::new();
        w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let mut rec = WorldRecorder2d::try_new(dt, "zc").unwrap();
        rec.record_frame(&w, Some("hello")).unwrap();
        let uncompressed = rec.to_bytes().unwrap();
        let track_zc = LoadedTrack::from_bytes(uncompressed).unwrap();
        assert!(matches!(
            track_zc.frames[0].world_state,
            Some(FrameStorage::Slice(_, _))
        ));
        assert!(matches!(
            track_zc.frames[0].note,
            Some(FrameStorage::Slice(_, _))
        ));

        let mut compressed = Vec::new();
        rec.encode_with_options(
            RecordingEncodeOptions {
                compress: true,
                force_v2: true,
            },
            &mut compressed,
        )
        .unwrap();
        let track_comp = LoadedTrack::from_bytes(compressed).unwrap();
        assert!(matches!(
            track_comp.frames[0].world_state,
            Some(FrameStorage::Owned(_))
        ));

        let chunked = rec.to_chunked_bytes(StreamChunkConfig::default()).unwrap();
        let track_stream = LoadedTrack::from_bytes(chunked).unwrap();
        assert!(matches!(
            track_stream.frames[0].world_state,
            Some(FrameStorage::Owned(_))
        ));

        // 2. Metadata-only track with embedded RecordingStepProfile populates entity counts + profile.
        let meta_profile = RecordingStepProfile {
            broadphase_us: 15,
            narrowphase_us: 25,
            solver_us: 40,
            total_us: 90,
            body_count: 12,
            awake_count: 9,
            sleeping_count: 3,
            contact_count: 18,
            joint_count: 4,
            extension_count: 0,
            max_penetration_m: 0.0,
            max_contact_impulse: 0.0,
        };
        let meta_archive = RecordingArchive {
            world_kind: WorldKind::World2d,
            fixed_dt: dt,
            label: "meta-prof".to_string(),
            frames: vec![RecordingFrame {
                tick: 0,
                digest: [7u8; 32],
                world_state: None,
                note: Some("digest-only".to_string()),
                commands: None,
                profile: Some(meta_profile),
            }],
        };
        let mut meta_bytes = Vec::new();
        baryx::recording::encode_recording_with_options(
            &meta_archive,
            RecordingEncodeOptions::default(),
            &mut meta_bytes,
        )
        .unwrap();
        let _ = replayer_clear_b();
        with_replayer(|r| r.staging = meta_bytes);
        assert_eq!(replayer_commit_a(), 1);
        let sm = summary_str();
        assert!(sm.contains("\"bodies\":12"), "{sm}");
        assert!(sm.contains("\"awake\":9"), "{sm}");
        assert!(sm.contains("\"sleeping\":3"), "{sm}");
        assert!(sm.contains("\"contacts\":18"), "{sm}");
        assert!(sm.contains("\"joints\":4"), "{sm}");
        assert!(
            sm.contains("\"profile\":{\"broadphase_us\":15,\"narrowphase_us\":25,\"solver_us\":40,\"total_us\":90}"),
            "{sm}"
        );

        // 3. Peer A (without embedded profile) + Peer B (with embedded profile): Peer A's frame
        //    must NOT borrow Peer B's embedded profile.
        let mut ra = WorldRecorder2d::try_new(dt, "peer-a-noprof").unwrap();
        ra.record_frame(&w, None).unwrap();
        let mut rb_archive = ra.archive().clone();
        rb_archive.label = "peer-b-prof".to_string();
        rb_archive.frames[0].profile = Some(RecordingStepProfile {
            broadphase_us: 777,
            narrowphase_us: 888,
            solver_us: 999,
            total_us: 2777,
            body_count: 1,
            awake_count: 1,
            sleeping_count: 0,
            contact_count: 0,
            joint_count: 0,
            extension_count: 0,
            max_penetration_m: 0.0,
            max_contact_impulse: 0.0,
        });
        let mut bytes_b = Vec::new();
        baryx::recording::encode_recording_with_options(
            &rb_archive,
            RecordingEncodeOptions::default(),
            &mut bytes_b,
        )
        .unwrap();
        with_replayer(|r| r.staging = ra.to_bytes().unwrap());
        assert_eq!(replayer_commit_a(), 1);
        with_replayer(|r| r.staging = bytes_b);
        assert_eq!(replayer_commit_b(), 1);
        let s_same = summary_str();
        assert!(
            !s_same.contains("\"broadphase_us\":777"),
            "Peer A summary leaked Peer B's embedded profile: {s_same}"
        );
    }
}
