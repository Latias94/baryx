use super::diff::{
    canonical_f32_bits, count_divergent_bodies_2d, count_divergent_bodies_3d, escape_json,
    format_diff_2d, format_diff_3d, hex32,
};
use super::render::{draw_diff_overlay, draw_world_slot};
use super::track::{DivergenceKind, LoadedTrack, WorldSlot};
use crate::decode_debug_flags;
use crate::draw::Geometry;
use baryx::foundation::binary::WorldKind;
use baryx::recording::ulp_distance_f32;
use baryx_2d::diff_world_state_2d;
use baryx_3d::diff_world_state_3d;
use std::fmt::Write as _;

pub(super) struct ReplayerState {
    pub(super) staging: Vec<u8>,
    pub(super) peer_a: Option<LoadedTrack>,
    pub(super) peer_b: Option<LoadedTrack>,
    pub(super) current_index: usize,
    pub(super) divergence_kind: DivergenceKind,
    pub(super) first_diff_index: i32,
    pub(super) first_diff_tick: Option<u64>,
    pub(super) summary_json: Vec<u8>,
    pub(super) last_error: Vec<u8>,
    pub(super) geometry: Geometry,
    pub(super) cam_height: f32,
    pub(super) cam_distance: f32,
    pub(super) primary_diff_body: Option<u64>,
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
    pub(super) fn set_error(&mut self, msg: &str) {
        self.last_error.clear();
        self.last_error.extend_from_slice(msg.as_bytes());
    }

    fn clear_error(&mut self) {
        self.last_error.clear();
    }

    pub(super) fn total_frame_count(&self) -> usize {
        let len_a = self.peer_a.as_ref().map_or(0, LoadedTrack::frame_count);
        let len_b = self.peer_b.as_ref().map_or(0, LoadedTrack::frame_count);
        len_a.max(len_b)
    }

    pub(super) fn recompute_divergence(&mut self) {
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

    pub(super) fn compute_camera_framing(&mut self) {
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

    pub(super) fn seek(&mut self, index: usize) -> bool {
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

    pub(super) fn rebuild_summary(&mut self) {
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

    pub(super) fn render(&mut self, raw_flags: u32, peer_mode: u32) {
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
