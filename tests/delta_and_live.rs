//! Integration tests for quantized delta snapshots (`BARYXDLT` v1) wired to 2D/3D worlds
//! and Live Inspector JSON protocol + localhost RFC 6455 WebSocket broadcaster.

#![forbid(unsafe_code)]

use baryx::delta::{DELTA_HEADER_LEN, DeltaLimits, DeltaQuantConfig, QuatPrecision};
use baryx::foundation::error::PhysicsError;
use baryx::foundation::math::abs_f32;
use baryx::live_inspector::{
    LIVE_INSPECTOR_PROTOCOL_VERSION, LiveInspectorServer, compute_websocket_accept,
};

// ============================================================================
// Minimal Strict RFC 8259 JSON Parser (Zero External Dependencies)
// ============================================================================

#[derive(Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn as_obj(&self) -> &[(String, JsonVal)] {
        match self {
            Self::Obj(entries) => entries,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }

    fn get(&self, key: &str) -> &JsonVal {
        self.as_obj()
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing JSON key `{key}`"))
    }

    fn as_u64(&self) -> u64 {
        match self {
            Self::Num(n) if *n >= 0.0 && n.fract() == 0.0 => *n as u64,
            other => panic!("expected u64 JSON number, got {other:?}"),
        }
    }

    fn as_f64(&self) -> f64 {
        match self {
            Self::Num(n) => *n,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[JsonVal] {
        match self {
            Self::Arr(a) => a,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> JsonVal {
        let mut p = Self {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value();
        p.skip_ws();
        assert_eq!(p.pos, p.bytes.len(), "trailing JSON bytes at {}", p.pos);
        val
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> u8 {
        self.skip_ws();
        *self
            .bytes
            .get(self.pos)
            .expect("unexpected EOF in JSON input")
    }

    fn parse_value(&mut self) -> JsonVal {
        match self.peek() {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => JsonVal::Str(self.parse_string()),
            b't' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"true");
                self.pos += 4;
                JsonVal::Bool(true)
            }
            b'f' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 5], b"false");
                self.pos += 5;
                JsonVal::Bool(false)
            }
            b'n' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"null");
                self.pos += 4;
                JsonVal::Null
            }
            _ => JsonVal::Num(self.parse_number()),
        }
    }

    fn parse_object(&mut self) -> JsonVal {
        assert_eq!(self.bytes[self.pos], b'{');
        self.pos += 1;
        let mut entries = Vec::new();
        if self.peek() == b'}' {
            self.pos += 1;
            return JsonVal::Obj(entries);
        }
        loop {
            let key = self.parse_string();
            assert_eq!(self.peek(), b':');
            self.pos += 1;
            let val = self.parse_value();
            entries.push((key, val));
            match self.peek() {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                c => panic!("unexpected byte `{}` in JSON object", c as char),
            }
        }
        JsonVal::Obj(entries)
    }

    fn parse_array(&mut self) -> JsonVal {
        assert_eq!(self.bytes[self.pos], b'[');
        self.pos += 1;
        let mut items = Vec::new();
        if self.peek() == b']' {
            self.pos += 1;
            return JsonVal::Arr(items);
        }
        loop {
            items.push(self.parse_value());
            match self.peek() {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    break;
                }
                c => panic!("unexpected byte `{}` in JSON array", c as char),
            }
        }
        JsonVal::Arr(items)
    }

    fn parse_string(&mut self) -> String {
        assert_eq!(self.peek(), b'"');
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return out,
                b'\\' => {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex =
                                core::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).unwrap();
                            self.pos += 4;
                            let code = u32::from_str_radix(hex, 16).unwrap();
                            out.push(char::from_u32(code).unwrap());
                        }
                        other => panic!("invalid JSON escape \\{}", other as char),
                    }
                }
                _ => {
                    let start = self.pos - 1;
                    while self.pos < self.bytes.len()
                        && self.bytes[self.pos] != b'"'
                        && self.bytes[self.pos] != b'\\'
                    {
                        self.pos += 1;
                    }
                    out.push_str(core::str::from_utf8(&self.bytes[start..self.pos]).unwrap());
                }
            }
        }
        panic!("unterminated JSON string");
    }

    fn parse_number(&mut self) -> f64 {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'
            )
        {
            self.pos += 1;
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        s.parse::<f64>()
            .unwrap_or_else(|e| panic!("invalid JSON number `{s}`: {e}"))
    }
}

// ============================================================================
// Delta Sync Tests (2D, 3D, and f64-world)
// ============================================================================

#[cfg(feature = "2d")]
mod delta_2d_tests {
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::d2::prelude as d2;
    use baryx::delta::{DeltaDecoder2d, DeltaEncoder2d};

    fn make_2d_world() -> (d2::World2d, d2::BodyId, Vec<d2::BodyId>) {
        let mut w = d2::World2d::new();
        let ground = w
            .create_body(d2::BodyDesc2d::static_at(d2::Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(
            ground,
            d2::ShapeDesc2d::new(d2::Shape2d::Box(
                d2::Box2d::try_new(d2::Vec2::new(15.0, 0.5)).unwrap(),
            )),
        )
        .unwrap();

        let mut dyn_ids = Vec::new();
        for i in 0..4 {
            let b = w
                .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(
                    -1.5 + i as f32 * 1.1,
                    0.55 + (i % 2) as f32 * 0.6,
                )))
                .unwrap();
            w.attach_shape(
                b,
                d2::ShapeDesc2d::new(d2::Shape2d::Box(
                    d2::Box2d::try_new(d2::Vec2::splat(0.45)).unwrap(),
                )),
            )
            .unwrap();
            dyn_ids.push(b);
        }
        (w, ground, dyn_ids)
    }

    #[test]
    fn delta_2d_accuracy_sleeping_o1_removal_and_atomic_errors() {
        let dt = 1.0 / 60.0;
        let (mut server, _ground, ids) = make_2d_world();
        let (mut client, _, _) = make_2d_world();

        let quant = DeltaQuantConfig {
            position_frac_bits: 16,
            velocity_frac_bits: 12,
            quat_precision: QuatPrecision::Bits32,
        };
        let pos_step = 1.0 / ((1u64 << quant.position_frac_bits) as f32);
        let vel_step = 1.0 / ((1u64 << quant.velocity_frac_bits) as f32);

        let mut encoder = DeltaEncoder2d::try_new(quant).unwrap();
        let decoder = DeltaDecoder2d::new();
        encoder.sync_baseline(&server);

        server
            .set_body_velocity(ids[0], d2::Vec2::new(2.25, 1.5), 1.75)
            .unwrap();

        let mut bytes = Vec::new();
        for _ in 0..25 {
            server.step_default(dt).unwrap();
            encoder.encode_delta(&server, &mut bytes).unwrap();
            decoder.apply_delta(&mut client, &bytes).unwrap();

            for &id in &ids {
                let s_tf = server.body_transform(id).unwrap();
                let c_tf = client.body_transform(id).unwrap();
                assert!(
                    abs_f32(s_tf.p.x - c_tf.p.x) <= pos_step,
                    "x err {} > {}",
                    abs_f32(s_tf.p.x - c_tf.p.x),
                    pos_step
                );
                assert!(
                    abs_f32(s_tf.p.y - c_tf.p.y) <= pos_step,
                    "y err {} > {}",
                    abs_f32(s_tf.p.y - c_tf.p.y),
                    pos_step
                );
                // 16-bit angle precision: |cos(da) - 1| <= 1e-4
                let dot = s_tf.q.cos * c_tf.q.cos + s_tf.q.sin * c_tf.q.sin;
                assert!(dot > 0.9999, "2D rotation dot {dot}");

                let (sv, sw) = server.body_velocity(id).unwrap();
                let (cv, cw) = client.body_velocity(id).unwrap();
                assert!(abs_f32(sv.x - cv.x) <= vel_step);
                assert!(abs_f32(sv.y - cv.y) <= vel_step);
                assert!(abs_f32(sw - cw) <= vel_step);
            }
        }

        // Destroy a body and teleport another on server; verify delta sync removes & teleports cleanly.
        let removed_id = ids[3];
        server.destroy_body(removed_id).unwrap();
        server
            .set_body_transform(
                ids[1],
                d2::Transform2 {
                    p: d2::Vec2::new(4.5, 1.25),
                    q: d2::Rot2::from_radians(0.4),
                },
            )
            .unwrap();
        server.step_default(dt).unwrap();

        let frame = encoder.encode_delta(&server, &mut bytes).unwrap();
        assert_eq!(frame.removed_bodies, vec![removed_id]);
        decoder.apply_delta(&mut client, &bytes).unwrap();
        assert!(client.body_transform(removed_id).is_none());
        let c1 = client.body_transform(ids[1]).unwrap();
        let s1 = server.body_transform(ids[1]).unwrap();
        assert!(abs_f32(c1.p.x - s1.p.x) <= pos_step);

        // Let the remaining scene sleep and verify O(1) header-only packet (exact 92 bytes <= 128).
        for _ in 0..360 {
            server.step_default(dt).unwrap();
        }
        encoder.sync_baseline(&server);
        server.step_default(dt).unwrap();
        let sleep_frame = encoder.encode_delta(&server, &mut bytes).unwrap();
        assert!(sleep_frame.bodies.is_empty());
        assert!(sleep_frame.removed_bodies.is_empty());
        assert_eq!(bytes.len(), DELTA_HEADER_LEN);
        assert!(bytes.len() <= 128);

        // Atomic error rejection: corrupt checksum, tight limits, and unknown handle leave client untouched.
        let client_before = client.canonical_digest(DigestMode::ExactInternal).unwrap();

        let mut bad_crc = bytes.clone();
        bad_crc[70] ^= 0x01;
        assert_eq!(
            decoder.apply_delta(&mut client, &bad_crc),
            Err(PhysicsError::BinaryChecksum)
        );
        assert_eq!(
            client.canonical_digest(DigestMode::ExactInternal).unwrap(),
            client_before
        );

        let tight = DeltaDecoder2d::new().with_limits(DeltaLimits {
            max_bodies: 0,
            max_removed: 0,
            max_total_bytes: DELTA_HEADER_LEN,
        });
        // Forge a valid 1-body delta referencing a nonexistent BodyId
        let mut bogus_bytes = Vec::new();
        baryx::delta::encode_delta_2d(
            &baryx::delta::DeltaFrame2d {
                world_kind: baryx::foundation::binary::WorldKind::World2d,
                quant,
                base_tick: 1,
                target_tick: 2,
                bodies: vec![baryx::delta::BodyDelta2d {
                    body_id: d2::BodyId::from_raw(999, 1),
                    position: Some(baryx::delta::DeltaPosition2d::Absolute([0, 0])),
                    rotation: None,
                    linear_velocity: None,
                    angular_velocity: None,
                    flags: baryx::delta::BodyDeltaFlags::default(),
                }],
                removed_bodies: vec![],
            },
            &mut bogus_bytes,
        )
        .unwrap();
        assert_eq!(
            tight.apply_delta(&mut client, &bogus_bytes),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            decoder.apply_delta(&mut client, &bogus_bytes),
            Err(PhysicsError::InvalidHandle)
        );
        assert_eq!(
            client.canonical_digest(DigestMode::ExactInternal).unwrap(),
            client_before
        );
    }

    #[cfg(feature = "f64-world")]
    #[test]
    fn delta_2d_f64_large_world_precision() {
        let dt = 1.0 / 60.0;
        let origin = d2::DVec2::new(100_000.0, -50_000.0);
        let mut server = d2::World2dF64::new();
        let mut client = d2::World2dF64::new();
        let b_s = server
            .create_body_f64(origin + d2::DVec2::new(0.0, 2.0), d2::BodyDesc2d::default())
            .unwrap();
        let b_c = client
            .create_body_f64(origin + d2::DVec2::new(0.0, 2.0), d2::BodyDesc2d::default())
            .unwrap();
        assert_eq!(b_s, b_c);
        server
            .attach_shape(
                b_s,
                d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
        client
            .attach_shape(
                b_c,
                d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();

        let mut enc = baryx::delta::DeltaEncoder2dF64::new();
        let dec = baryx::delta::DeltaDecoder2dF64::new();
        enc.sync_baseline(&server);
        let mut buf = Vec::new();
        let step_tol = 1.0 / 65_536.0;
        for _ in 0..15 {
            server
                .step(dt, &baryx::core::scheduler::InlineScheduler)
                .unwrap();
            enc.encode_delta(&server, &mut buf).unwrap();
            dec.apply_delta(&mut client, &buf).unwrap();
            let sp = server.body_transform_f64(b_s).unwrap().p;
            let cp = client.body_transform_f64(b_c).unwrap().p;
            assert!((sp.x - cp.x).abs() <= step_tol);
            assert!((sp.y - cp.y).abs() <= step_tol);
        }
    }
}

#[cfg(feature = "3d")]
mod delta_3d_tests {
    use super::*;
    use baryx::core::rollback::DigestMode;
    use baryx::d3::prelude as d3;
    use baryx::delta::{DeltaDecoder3d, DeltaEncoder3d};

    fn make_3d_world() -> (d3::World3d, d3::BodyId, Vec<d3::BodyId>) {
        let mut w = d3::World3d::new();
        let ground = w
            .create_body(d3::BodyDesc3d::static_at(d3::Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            ground,
            d3::ShapeDesc3d::new(d3::Shape3d::Box(
                d3::Box3d::try_new(d3::Vec3::new(15.0, 0.5, 15.0)).unwrap(),
            )),
        )
        .unwrap();

        let mut ids = Vec::new();
        for i in 0..4 {
            let b = w
                .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(
                    -1.5 + i as f32 * 1.1,
                    0.55 + (i % 2) as f32 * 0.6,
                    0.0,
                )))
                .unwrap();
            w.attach_shape(
                b,
                d3::ShapeDesc3d::new(d3::Shape3d::Box(
                    d3::Box3d::try_new(d3::Vec3::splat(0.45)).unwrap(),
                )),
            )
            .unwrap();
            ids.push(b);
        }
        (w, ground, ids)
    }

    #[test]
    fn delta_3d_accuracy_bits32_and_bits64_sleeping_o1_removal_and_atomicity() {
        let dt = 1.0 / 60.0;
        for precision in [QuatPrecision::Bits32, QuatPrecision::Bits64] {
            let (mut server, _, ids) = make_3d_world();
            let (mut client, _, _) = make_3d_world();

            let quant = DeltaQuantConfig {
                position_frac_bits: 16,
                velocity_frac_bits: 12,
                quat_precision: precision,
            };
            let pos_step = 1.0 / ((1u64 << quant.position_frac_bits) as f32);
            let vel_step = 1.0 / ((1u64 << quant.velocity_frac_bits) as f32);
            let min_quat_dot = match precision {
                QuatPrecision::Bits32 => 0.9999,
                QuatPrecision::Bits64 => 0.999999,
            };

            let mut encoder = DeltaEncoder3d::try_new(quant).unwrap();
            let decoder = DeltaDecoder3d::new();
            encoder.sync_baseline(&server);

            server
                .set_body_velocity(
                    ids[0],
                    d3::Vec3::new(2.0, 1.25, -0.75),
                    d3::Vec3::new(0.5, 1.5, -0.25),
                )
                .unwrap();

            let mut bytes = Vec::new();
            for _ in 0..25 {
                server.step(dt).unwrap();
                encoder.encode_delta(&server, &mut bytes).unwrap();
                decoder.apply_delta(&mut client, &bytes).unwrap();

                for &id in &ids {
                    let s_tf = server.body_transform(id).unwrap();
                    let c_tf = client.body_transform(id).unwrap();
                    assert!(abs_f32(s_tf.p.x - c_tf.p.x) <= pos_step);
                    assert!(abs_f32(s_tf.p.y - c_tf.p.y) <= pos_step);
                    assert!(abs_f32(s_tf.p.z - c_tf.p.z) <= pos_step);
                    let dot = abs_f32(s_tf.q.dot(c_tf.q));
                    assert!(dot >= min_quat_dot, "{precision:?} quat dot {dot}");

                    let (sv, sw) = server.body_velocity(id).unwrap();
                    let (cv, cw) = client.body_velocity(id).unwrap();
                    assert!(abs_f32(sv.x - cv.x) <= vel_step);
                    assert!(abs_f32(sv.y - cv.y) <= vel_step);
                    assert!(abs_f32(sv.z - cv.z) <= vel_step);
                    assert!(abs_f32(sw.x - cw.x) <= vel_step);
                    assert!(abs_f32(sw.y - cw.y) <= vel_step);
                    assert!(abs_f32(sw.z - cw.z) <= vel_step);
                }
            }

            // Removal + teleport
            let victim = ids[3];
            server.destroy_body(victim).unwrap();
            server
                .set_body_transform(
                    ids[2],
                    d3::Vec3::new(3.5, 2.0, -1.5),
                    d3::Quat::from_axis_angle(d3::Vec3::Y, 1.1),
                )
                .unwrap();
            server.step(dt).unwrap();
            let f = encoder.encode_delta(&server, &mut bytes).unwrap();
            assert_eq!(f.removed_bodies, vec![victim]);
            decoder.apply_delta(&mut client, &bytes).unwrap();
            assert!(client.body_transform(victim).is_none());

            // Sleeping scene -> exact 92-byte header-only packet (<= 128 bytes)
            for _ in 0..360 {
                server.step(dt).unwrap();
            }
            encoder.sync_baseline(&server);
            server.step(dt).unwrap();
            let sf = encoder.encode_delta(&server, &mut bytes).unwrap();
            assert!(sf.bodies.is_empty());
            assert!(sf.removed_bodies.is_empty());
            assert_eq!(bytes.len(), DELTA_HEADER_LEN);
            assert!(bytes.len() <= 128);

            // Wrong dimension + corrupted checksum + invalid handle fail atomically
            let before = client.state_digest(DigestMode::ExactInternal).unwrap();
            let mut tampered = bytes.clone();
            tampered[80] ^= 0xFF;
            assert_eq!(
                decoder.apply_delta(&mut client, &tampered),
                Err(PhysicsError::BinaryChecksum)
            );
            #[cfg(feature = "2d")]
            {
                let mut w2_bytes = Vec::new();
                baryx::delta::encode_delta_2d(
                    &baryx::delta::DeltaFrame2d {
                        world_kind: baryx::foundation::binary::WorldKind::World2d,
                        quant: DeltaQuantConfig::default(),
                        base_tick: 0,
                        target_tick: 1,
                        bodies: vec![],
                        removed_bodies: vec![],
                    },
                    &mut w2_bytes,
                )
                .unwrap();
                assert_eq!(
                    decoder.apply_delta(&mut client, &w2_bytes),
                    Err(PhysicsError::BinarySchema)
                );
            }
            assert_eq!(
                client.state_digest(DigestMode::ExactInternal).unwrap(),
                before
            );
        }
    }

    #[cfg(feature = "f64-world")]
    #[test]
    fn delta_3d_f64_large_world_precision() {
        let dt = 1.0 / 60.0;
        let origin = d3::DVec3::new(100_000.0, 25_000.0, -75_000.0);
        let mut server = d3::World3dF64::new();
        let mut client = d3::World3dF64::new();
        let bs = server
            .create_body(d3::BodyDesc3d::dynamic_at(origin + d3::DVec3::Y * 3.0))
            .unwrap();
        let bc = client
            .create_body(d3::BodyDesc3d::dynamic_at(origin + d3::DVec3::Y * 3.0))
            .unwrap();
        assert_eq!(bs, bc);
        server
            .attach_shape(
                bs,
                d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        client
            .attach_shape(
                bc,
                d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();

        let mut enc = baryx::delta::DeltaEncoder3dF64::new();
        let dec = baryx::delta::DeltaDecoder3dF64::new();
        enc.sync_baseline(&server);
        let mut buf = Vec::new();
        let step_tol = 1.0 / 65_536.0;
        for _ in 0..15 {
            server.step(dt).unwrap();
            enc.encode_delta(&server, &mut buf).unwrap();
            dec.apply_delta(&mut client, &buf).unwrap();
            let sp = server.body_transform(bs).unwrap().p;
            let cp = client.body_transform(bc).unwrap().p;
            assert!((sp.x - cp.x).abs() <= step_tol);
            assert!((sp.y - cp.y).abs() <= step_tol);
            assert!((sp.z - cp.z).abs() <= step_tol);
        }
    }
}

// ============================================================================
// Live Inspector JSON Schema (2D & 3D) + Localhost RFC 6455 WebSocket Loopback
// ============================================================================

#[cfg(all(feature = "2d", feature = "3d"))]
mod live_inspector_tests {
    use super::*;
    use baryx::d2::prelude as d2;
    use baryx::d3::prelude as d3;
    use baryx::live_inspector::{capture_live_frame_2d, capture_live_frame_3d};
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    static LIVE_CLOCK: AtomicU64 = AtomicU64::new(5_000_000);
    fn live_clock() -> u64 {
        LIVE_CLOCK.fetch_add(12_000, Ordering::Relaxed)
    }

    fn validate_live_json_schema(json: &str, expected_dim: u64, expected_label: &str) {
        let root = JsonParser::parse(json);
        assert_eq!(
            root.get("v").as_u64(),
            u64::from(LIVE_INSPECTOR_PROTOCOL_VERSION)
        );
        assert_eq!(root.get("dim").as_u64(), expected_dim);
        assert!(root.get("tick").as_u64() >= 1);
        let digest = root.get("digest").as_str();
        assert_eq!(digest.len(), 64);
        assert!(
            digest
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );
        assert_eq!(root.get("label").as_str(), expected_label);
        assert!(root.get("fixed_dt").as_f64() > 0.0);

        let profile = root.get("profile");
        let bp = profile.get("broadphase_us").as_u64();
        let np = profile.get("narrowphase_us").as_u64();
        let sv = profile.get("solver_us").as_u64();
        let tot = profile.get("total_us").as_u64();
        assert!(tot > 0 && bp + np + sv <= tot + 1);

        let stats = root.get("stats");
        let body_count = stats.get("bodies").as_u64();
        let _ = stats.get("awake").as_u64();
        let _ = stats.get("sleeping").as_u64();
        let _ = stats.get("contacts").as_u64();
        let _ = stats.get("joints").as_u64();

        let bodies = root.get("bodies").as_arr();
        assert_eq!(bodies.len() as u64, body_count);
        for b in bodies {
            let _ = b.get("id").as_u64();
            let kind = b.get("kind").as_u64();
            assert!(kind <= 2);
            let _ = b.get("awake").as_bool();
            assert_eq!(b.get("pos").as_arr().len(), 3);
            assert_eq!(b.get("rot").as_arr().len(), 4);
            assert_eq!(b.get("vel").as_arr().len(), 3);
            let he = b.get("half_extents").as_arr();
            assert_eq!(he.len(), 3);
            for axis in he {
                assert!(axis.as_f64() > 0.0);
            }
            if expected_dim == 2 {
                assert_eq!(b.get("pos").as_arr()[2].as_f64(), 0.0);
                assert_eq!(b.get("rot").as_arr()[0].as_f64(), 0.0);
                assert_eq!(b.get("rot").as_arr()[1].as_f64(), 0.0);
                assert_eq!(b.get("vel").as_arr()[2].as_f64(), 0.0);
                assert!((he[2].as_f64() - 0.1).abs() < 1e-5);
            }
        }
    }

    fn read_ws_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
        let mut hdr = [0u8; 2];
        stream.read_exact(&mut hdr).unwrap();
        assert_ne!(hdr[0] & 0x80, 0, "expected FIN=1 server frame");
        assert_eq!(hdr[1] & 0x80, 0, "server frames must be unmasked");
        let opcode = hdr[0] & 0x0F;
        let len = match hdr[1] & 0x7F {
            n @ 0..=125 => n as usize,
            126 => {
                let mut ext = [0u8; 2];
                stream.read_exact(&mut ext).unwrap();
                u16::from_be_bytes(ext) as usize
            }
            127 => {
                let mut ext = [0u8; 8];
                stream.read_exact(&mut ext).unwrap();
                u64::from_be_bytes(ext) as usize
            }
            _ => unreachable!(),
        };
        let mut payload = vec![0u8; len];
        stream.read_exact(&mut payload).unwrap();
        (opcode, payload)
    }

    fn write_masked_client_ws_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) {
        assert!(payload.len() <= 125);
        let mask = [0x37u8, 0xFA, 0x21, 0x3D];
        let mut frame = Vec::with_capacity(6 + payload.len());
        frame.push(0x80 | (opcode & 0x0F));
        frame.push(0x80 | (payload.len() as u8));
        frame.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            frame.push(b ^ mask[i & 3]);
        }
        stream.write_all(&frame).unwrap();
        stream.flush().unwrap();
    }

    #[test]
    fn live_inspector_json_2d_3d_and_localhost_rfc6455_websocket_roundtrip() {
        let dt = 1.0 / 60.0;

        // Build 2D scene (static + kinematic + dynamic)
        let mut w2 = d2::World2d::new();
        w2.set_profile_clock(Some(live_clock));
        let g2 = w2
            .create_body(d2::BodyDesc2d::static_at(d2::Vec2::new(0.0, -0.5)))
            .unwrap();
        w2.attach_shape(
            g2,
            d2::ShapeDesc2d::new(d2::Shape2d::Box(
                d2::Box2d::try_new(d2::Vec2::new(10.0, 0.5)).unwrap(),
            )),
        )
        .unwrap();
        let k2 = w2
            .create_body(d2::BodyDesc2d::kinematic_at(d2::Vec2::new(-3.0, 1.0)))
            .unwrap();
        w2.attach_shape(
            k2,
            d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
        let d2b = w2
            .create_body(d2::BodyDesc2d::dynamic_at(d2::Vec2::new(0.0, 0.5)))
            .unwrap();
        w2.attach_shape(
            d2b,
            d2::ShapeDesc2d::new(d2::Shape2d::Box(
                d2::Box2d::try_new(d2::Vec2::new(0.6, 0.4)).unwrap(),
            )),
        )
        .unwrap();
        w2.step_default(dt).unwrap();

        let label_2d = "scene-2d \"quoted\" \\path";
        let frame_2d = capture_live_frame_2d(&w2, label_2d, dt).unwrap();
        let json_2d = frame_2d.to_json();
        validate_live_json_schema(&json_2d, 2, label_2d);

        // Build 3D scene (static + kinematic + dynamic)
        let mut w3 = d3::World3d::new();
        w3.set_profile_clock(Some(live_clock));
        let g3 = w3
            .create_body(d3::BodyDesc3d::static_at(d3::Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w3.attach_shape(
            g3,
            d3::ShapeDesc3d::new(d3::Shape3d::Box(
                d3::Box3d::try_new(d3::Vec3::new(10.0, 0.5, 10.0)).unwrap(),
            )),
        )
        .unwrap();
        let k3 = w3
            .create_body(d3::BodyDesc3d::kinematic_at(d3::Vec3::new(2.0, 1.0, 0.0)))
            .unwrap();
        w3.attach_shape(
            k3,
            d3::ShapeDesc3d::new(d3::Shape3d::Sphere(d3::Sphere3d::try_new(0.4).unwrap())),
        )
        .unwrap();
        let d3b = w3
            .create_body(d3::BodyDesc3d::dynamic_at(d3::Vec3::new(0.0, 0.5, 0.0)))
            .unwrap();
        w3.attach_shape(
            d3b,
            d3::ShapeDesc3d::new(d3::Shape3d::Box(
                d3::Box3d::try_new(d3::Vec3::new(0.5, 0.5, 0.5)).unwrap(),
            )),
        )
        .unwrap();
        w3.step(dt).unwrap();

        let label_3d = "scene-3d-live";
        let frame_3d = capture_live_frame_3d(&w3, label_3d, dt).unwrap();
        let json_3d = frame_3d.to_json();
        validate_live_json_schema(&json_3d, 3, label_3d);

        // Localhost RFC 6455 WebSocket loopback test
        let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();

        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let client_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let req = format!(
            "GET /inspector HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: {client_key}\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        client.write_all(req.as_bytes()).unwrap();
        client.flush().unwrap();

        // Poll server non-blockingly until handshake completes (no sleep needed; yield briefly).
        for _ in 0..200 {
            if server.accept_pending() == 1 {
                break;
            }
            std::thread::yield_now();
        }
        assert_eq!(server.client_count(), 1);

        // Read HTTP 101 response up to \r\n\r\n.
        let mut resp_bytes = Vec::new();
        let mut byte = [0u8; 1];
        while !resp_bytes.ends_with(b"\r\n\r\n") {
            client.read_exact(&mut byte).unwrap();
            resp_bytes.push(byte[0]);
            assert!(resp_bytes.len() < 2048);
        }
        let resp_str = String::from_utf8(resp_bytes).unwrap();
        assert!(resp_str.starts_with("HTTP/1.1 101 Switching Protocols\r\n"));
        let expected_accept = compute_websocket_accept(client_key);
        assert_eq!(expected_accept, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
        assert!(resp_str.contains(&format!("Sec-WebSocket-Accept: {expected_accept}\r\n")));

        // Broadcast 2D & 3D frames and verify exact byte-for-byte JSON delivery.
        assert_eq!(server.broadcast_frame(&frame_2d), 1);
        let (op2, payload2) = read_ws_frame(&mut client);
        assert_eq!(op2, 0x1);
        assert_eq!(String::from_utf8(payload2).unwrap(), json_2d);

        assert_eq!(server.broadcast_frame(&frame_3d), 1);
        let (op3, payload3) = read_ws_frame(&mut client);
        assert_eq!(op3, 0x1);
        assert_eq!(String::from_utf8(payload3).unwrap(), json_3d);

        // Send masked Ping -> verify server Pong reply.
        write_masked_client_ws_frame(&mut client, 0x9, b"baryx-ping");
        for _ in 0..200 {
            server.accept_pending();
            std::thread::yield_now();
        }
        let (pong_op, pong_payload) = read_ws_frame(&mut client);
        assert_eq!(pong_op, 0xA);
        assert_eq!(pong_payload, b"baryx-ping");

        // Send masked Close -> verify server Close reply and client removal.
        write_masked_client_ws_frame(&mut client, 0x8, &1000u16.to_be_bytes());
        for _ in 0..200 {
            if server.accept_pending() == 0 {
                break;
            }
            std::thread::yield_now();
        }
        let (close_op, close_payload) = read_ws_frame(&mut client);
        assert_eq!(close_op, 0x8);
        assert_eq!(close_payload, 1000u16.to_be_bytes());
        assert_eq!(server.client_count(), 0);
    }
}
