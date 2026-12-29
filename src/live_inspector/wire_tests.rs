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
