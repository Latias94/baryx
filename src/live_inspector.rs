//! Deterministic `#![no_std]` Live Inspector wire protocol (JSON v1) and `std`-gated zero-dependency
//! RFC 6455 WebSocket broadcaster.
//!
//! Matches the wire schema shared with the Baryx Website Replayer (`v: 1`), enabling live browser
//! visualization of desktop `World2d` and `World3d` simulations without adding external crates or
//! blocking the physics thread.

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
    /// World position `[x, y, z]` (for 2D: `[x, y, 0.0]`).
    pub pos: [f32; 3],
    /// Unit orientation quaternion `[qx, qy, qz, qw]` (for 2D: `[0.0, 0.0, sin(a/2), cos(a/2)]`).
    pub rot: [f32; 4],
    /// Linear velocity `[vx, vy, vz]` (for 2D: `[vx, vy, 0.0]`).
    pub vel: [f32; 3],
    /// Local bounding half-extents `[hx, hy, hz]` (for 2D: `[hx, hy, 0.1]`).
    pub half_extents: [f32; 3],
}

/// Self-contained JSON-serializable Live Inspector frame (`v: 1`).
#[derive(Clone, Debug, PartialEq)]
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
    /// Fixed timestep in seconds.
    pub fixed_dt: f32,
    /// Step timing breakdown in microseconds.
    pub profile: LiveInspectorProfile,
    /// Entity and constraint counters.
    pub stats: LiveInspectorStats,
    /// Sorted live bodies (ascending by `id`).
    pub bodies: Vec<LiveInspectorBody>,
}

impl LiveInspectorFrame {
    /// Serializes this frame into a canonical, deterministic JSON string without external crates.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.bodies.len().saturating_mul(160));
        self.write_json(&mut out);
        out
    }

    /// Appends the canonical JSON representation of this frame to `out`.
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
            out.push_str("]}");
        }
        out.push_str("]}");
    }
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
#[cfg(feature = "2d")]
pub fn capture_live_frame_2d(
    world: &baryx_2d::World2d,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    use alloc::collections::BTreeMap;
    use baryx_core::rollback::DigestMode;
    use baryx_core::solver_sets::BodyType;
    use baryx_foundation::id::BodyId;
    use baryx_foundation::math::{Aabb2, Vec2, atan2, max_f32, sin_cos};

    let digest = world.canonical_digest(DigestMode::ExactInternal)?;
    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[6]);

    // Compute local-space shape AABB union per body so half_extents remain rotation-invariant.
    let mut local_bounds: BTreeMap<BodyId, Aabb2> = BTreeMap::new();
    world.visit_shapes(|_, owner, desc| {
        let aabb = desc.shape.compute_aabb(desc.local_transform);
        local_bounds
            .entry(owner)
            .and_modify(|acc| *acc = acc.union(aabb))
            .or_insert(aabb);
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
        let half_a = atan2(tf.q.sin, tf.q.cos) * 0.5;
        let (sz, cw) = sin_cos(half_a);
        let half_extents = match local_bounds.get(&id) {
            Some(b) if b.min.x.is_finite() && b.max.x.is_finite() && b.max.x >= b.min.x => [
                max_f32((b.max.x - b.min.x) * 0.5, 0.02),
                max_f32((b.max.y - b.min.y) * 0.5, 0.02),
                0.1,
            ],
            _ => [0.25, 0.25, 0.1],
        };
        bodies.push(LiveInspectorBody {
            id: id.raw(),
            kind,
            awake,
            pos: [tf.p.x, tf.p.y, 0.0],
            rot: [0.0, 0.0, sz, cw],
            vel: [lin.x, lin.y, 0.0],
            half_extents,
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
    })
}

/// Captures a [`LiveInspectorFrame`] from a 3D [`baryx_3d::World3d`].
#[cfg(feature = "3d")]
pub fn capture_live_frame_3d(
    world: &baryx_3d::World3d,
    label: &str,
    fixed_dt: f32,
) -> Result<LiveInspectorFrame, baryx_foundation::error::PhysicsError> {
    use alloc::collections::BTreeMap;
    use baryx_3d::Shape3d;
    use baryx_core::rollback::DigestMode;
    use baryx_core::solver_sets::BodyType;
    use baryx_foundation::id::BodyId;
    use baryx_foundation::math::{Aabb3, Vec3, max_f32};

    let digest = world.state_digest(DigestMode::ExactInternal)?;
    let prof = world.step_profile();
    let stats = world.stats();
    let total_ns = prof.nanos.iter().copied().fold(0u64, u64::saturating_add);
    let broadphase_ns = prof.nanos[0].saturating_add(prof.nanos[8]);

    let mut local_bounds: BTreeMap<BodyId, Aabb3> = BTreeMap::new();
    let mut has_halfspace: BTreeMap<BodyId, bool> = BTreeMap::new();
    world.visit_shapes(|_, owner, desc| {
        if matches!(desc.shape.baked(), Shape3d::HalfSpace(_)) {
            has_halfspace.insert(owner, true);
            return;
        }
        let aabb = desc.shape.compute_aabb(desc.local_transform);
        if aabb.min.x.is_finite() && aabb.max.x.is_finite() && aabb.max.x >= aabb.min.x {
            local_bounds
                .entry(owner)
                .and_modify(|acc| *acc = acc.union(aabb))
                .or_insert(aabb);
        }
    });

    let mut bodies = Vec::with_capacity(stats.body_count);
    world.visit_bodies(|id, pose| {
        let kind = match world.body_type(id).unwrap_or(BodyType::Static) {
            BodyType::Static => 0u8,
            BodyType::Kinematic => 1u8,
            BodyType::Dynamic => 2u8,
        };
        let awake = world.is_body_awake(id).unwrap_or(false);
        let (lin, _) = world.body_velocity(id).unwrap_or((Vec3::ZERO, Vec3::ZERO));
        let half_extents = match local_bounds.get(&id) {
            Some(b) => [
                max_f32((b.max.x - b.min.x) * 0.5, 0.02),
                max_f32((b.max.y - b.min.y) * 0.5, 0.02),
                max_f32((b.max.z - b.min.z) * 0.5, 0.02),
            ],
            None if has_halfspace.contains_key(&id) => [20.0, 0.1, 20.0],
            None => [0.25, 0.25, 0.25],
        };
        bodies.push(LiveInspectorBody {
            id: id.raw(),
            kind,
            awake,
            pos: [pose.p.x, pose.p.y, pose.p.z],
            rot: [pose.q.x, pose.q.y, pose.q.z, pose.q.w],
            vel: [lin.x, lin.y, lin.z],
            half_extents,
        });
    });
    bodies.sort_unstable_by_key(|b| b.id);

    Ok(LiveInspectorFrame {
        v: LIVE_INSPECTOR_PROTOCOL_VERSION,
        dim: 3,
        tick: world.step_index(),
        digest,
        label: String::from(label),
        fixed_dt,
        profile: LiveInspectorProfile {
            broadphase_us: broadphase_ns / 1_000,
            narrowphase_us: prof.nanos[1] / 1_000,
            solver_us: prof.nanos[5] / 1_000,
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
    })
}

/// Zero-dependency, `#![forbid(unsafe_code)]`, non-blocking RFC 6455 WebSocket broadcaster.
#[cfg(feature = "std")]
mod ws_server {
    use super::LiveInspectorFrame;
    use alloc::{string::String, vec::Vec};
    use std::io::{self, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};

    const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const MAX_HANDSHAKE_BYTES: usize = 4096;
    const MAX_READ_BUF_BYTES: usize = 16_384;
    const MAX_OUTBOUND_QUEUE_BYTES: usize = 2 << 20;
    const DEFAULT_MAX_CLIENTS: usize = 16;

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
        read_buf: Vec<u8>,
        write_buf: Vec<u8>,
        write_pos: usize,
    }

    impl ClientConn {
        fn new(stream: TcpStream) -> Self {
            Self {
                stream,
                state: ClientState::Handshaking,
                read_buf: Vec::new(),
                write_buf: Vec::new(),
                write_pos: 0,
            }
        }

        fn enqueue(&mut self, data: &[u8]) -> bool {
            let pending = self.write_buf.len().saturating_sub(self.write_pos);
            if pending.saturating_add(data.len()) > MAX_OUTBOUND_QUEUE_BYTES {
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

        fn poll_read(&mut self) -> bool {
            let mut tmp = [0u8; 2048];
            loop {
                match self.stream.read(&mut tmp) {
                    Ok(0) => return false,
                    Ok(n) => {
                        let cap = if self.state == ClientState::Handshaking {
                            MAX_HANDSHAKE_BYTES
                        } else {
                            MAX_READ_BUF_BYTES
                        };
                        if self.read_buf.len().saturating_add(n) > cap {
                            return false;
                        }
                        self.read_buf.extend_from_slice(&tmp[..n]);
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => return false,
                }
            }

            if self.state == ClientState::Handshaking {
                return self.try_complete_handshake();
            }
            if self.state == ClientState::Open {
                return self.process_incoming_frames();
            }
            false
        }

        fn try_complete_handshake(&mut self) -> bool {
            let Some(header_end) = self
                .read_buf
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|i| i + 4)
            else {
                return true;
            };
            let Ok(req) = core::str::from_utf8(&self.read_buf[..header_end]) else {
                return false;
            };
            let Some(accept) = parse_ws_upgrade_request(req) else {
                let _ = self
                    .stream
                    .write_all(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
                return false;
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
                let opcode = b0 & 0x0F;
                let masked = (b1 & 0x80) != 0;
                // RFC 6455 §5.1 requires all client-to-server frames to be masked.
                if !masked {
                    let mut close = Vec::new();
                    encode_ws_frame(0x8, &1002u16.to_be_bytes(), &mut close);
                    let _ = self.enqueue(&close);
                    let _ = self.flush_nonblocking();
                    return false;
                }
                let mut offset = 2usize;
                let payload_len: usize = match b1 & 0x7F {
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
                        let Ok(len) = usize::try_from(len) else {
                            return false;
                        };
                        len
                    }
                    _ => return false,
                };
                if payload_len > MAX_READ_BUF_BYTES {
                    return false;
                }
                let Some(frame_end) = offset
                    .checked_add(4)
                    .and_then(|n| n.checked_add(payload_len))
                else {
                    return false;
                };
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
                    // Close
                    0x8 => {
                        let mut reply = Vec::new();
                        let code = if payload.len() >= 2 {
                            &payload[..2]
                        } else {
                            &1000u16.to_be_bytes()[..]
                        };
                        encode_ws_frame(0x8, code, &mut reply);
                        let _ = self.enqueue(&reply);
                        let _ = self.flush_nonblocking();
                        self.state = ClientState::Closing;
                        return false;
                    }
                    // Ping -> Pong
                    0x9 => {
                        if payload.len() > 125 {
                            return false;
                        }
                        let mut pong = Vec::new();
                        encode_ws_frame(0xA, &payload, &mut pong);
                        if !self.enqueue(&pong) || !self.flush_nonblocking() {
                            return false;
                        }
                    }
                    // Pong / Text / Binary / Continuation: ignore client payloads safely.
                    0x0 | 0x1 | 0x2 | 0xA => {}
                    _ => return false,
                }
            }
        }
    }

    fn parse_ws_upgrade_request(req: &str) -> Option<String> {
        let mut lines = req.split("\r\n");
        let request_line = lines.next()?;
        if !request_line.starts_with("GET ") {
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
            if name.eq_ignore_ascii_case("upgrade") && value.eq_ignore_ascii_case("websocket") {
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
    }

    impl LiveInspectorServer {
        /// Binds a non-blocking TCP listener at `addr` (use `"127.0.0.1:0"` for an ephemeral port).
        pub fn bind(addr: impl ToSocketAddrs) -> io::Result<Self> {
            let listener = TcpListener::bind(addr)?;
            listener.set_nonblocking(true)?;
            Ok(Self {
                listener,
                clients: Vec::new(),
                max_clients: DEFAULT_MAX_CLIENTS,
            })
        }

        /// Caps the maximum simultaneous client connections accepted by this server (default `16`).
        pub fn with_max_clients(mut self, max_clients: usize) -> Self {
            self.max_clients = max_clients.max(1);
            self
        }

        /// Returns the bound local socket address.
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

        /// Accepts any queued TCP connections, drives non-blocking RFC 6455 handshakes, responds
        /// to Ping/Close control frames, flushes queued writes, and prunes dead clients.
        ///
        /// Returns the current number of open WebSocket clients.
        pub fn accept_pending(&mut self) -> usize {
            loop {
                match self.listener.accept() {
                    Ok((stream, _)) => {
                        if self.clients.len() >= self.max_clients {
                            drop(stream);
                            continue;
                        }
                        if stream.set_nonblocking(true).is_ok() {
                            let _ = stream.set_nodelay(true);
                            self.clients.push(ClientConn::new(stream));
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }

            self.clients.retain_mut(|c| {
                let alive = c.poll_read() && c.flush_nonblocking();
                alive && c.state != ClientState::Closing
            });

            self.client_count()
        }

        /// Serializes `frame` to canonical JSON and broadcasts it as an RFC 6455 text frame to
        /// all open WebSocket clients without blocking.
        ///
        /// Returns the number of clients that accepted the frame.
        pub fn broadcast_frame(&mut self, frame: &LiveInspectorFrame) -> usize {
            let json = frame.to_json();
            self.broadcast_text(&json)
        }

        /// Broadcasts an arbitrary UTF-8 text payload as an RFC 6455 text frame to all open clients.
        pub fn broadcast_text(&mut self, text: &str) -> usize {
            self.accept_pending();
            if self.client_count() == 0 {
                return 0;
            }
            let mut wire = Vec::with_capacity(text.len() + 10);
            encode_ws_frame(0x1, text.as_bytes(), &mut wire);

            let mut delivered = 0usize;
            self.clients.retain_mut(|c| {
                if c.state != ClientState::Open {
                    return c.state == ClientState::Handshaking;
                }
                if !c.enqueue(&wire) || !c.flush_nonblocking() {
                    return false;
                }
                delivered += 1;
                true
            });
            delivered
        }
    }
}

#[cfg(feature = "std")]
pub use ws_server::{LiveInspectorServer, compute_websocket_accept, encode_ws_frame};

#[cfg(test)]
mod tests {
    use super::*;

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
            }],
        };
        let json = frame.to_json();
        assert!(json.contains("\"v\":1,\"dim\":3,\"tick\":42"));
        assert!(json.contains("\"label\":\"demo \\\"quote\\\" \\\\slash\\nline\\t\\u0007\""));
        assert!(json.contains("\"fixed_dt\":0,"));
        assert!(json.contains("\"pos\":[0,1.5,0]"));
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
}
