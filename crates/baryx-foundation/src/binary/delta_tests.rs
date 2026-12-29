use super::*;
use alloc::vec;

#[test]
fn roundtrip_3d_relative_and_absolute_deltas_with_both_quat_precisions() {
    for precision in [QuatPrecision::Bits32, QuatPrecision::Bits64] {
        let quant = DeltaQuantConfig {
            position_frac_bits: 16,
            velocity_frac_bits: 12,
            quat_precision: precision,
        };
        let base = DVec3::new(100_000.25, -42.5, 999.125);
        let moved = DVec3::new(100_000.265625, -42.484375, 999.140625);
        let q = Quat::from_axis_angle(Vec3::Y, 0.75);

        let frame = DeltaFrame3d {
            world_kind: WorldKind::World3dF64,
            quant,
            base_tick: 120,
            target_tick: 121,
            bodies: vec![
                BodyDelta3d {
                    body_id: BodyId::from_raw(0, 1),
                    position: Some(
                        DeltaPosition3d::relative_dvec3(base, moved, quant.position_frac_bits)
                            .unwrap(),
                    ),
                    rotation: Some(DeltaRotation3d::from_quat(q, precision).unwrap()),
                    linear_velocity: Some(Vec3::new(1.5, -0.25, 0.0)),
                    angular_velocity: Some(Vec3::new(0.0, 0.5, -0.125)),
                    flags: BodyDeltaFlags {
                        went_to_sleep: false,
                        woke_up: true,
                        teleported: false,
                    },
                },
                BodyDelta3d {
                    body_id: BodyId::from_raw(3, 2),
                    position: Some(
                        DeltaPosition3d::absolute_vec3(
                            Vec3::new(-3.0, 4.5, 5.25),
                            quant.position_frac_bits,
                        )
                        .unwrap(),
                    ),
                    rotation: Some(DeltaRotation3d::from_quat(Quat::IDENTITY, precision).unwrap()),
                    linear_velocity: None,
                    angular_velocity: None,
                    flags: BodyDeltaFlags {
                        went_to_sleep: true,
                        woke_up: false,
                        teleported: true,
                    },
                },
            ],
            removed_bodies: vec![BodyId::from_raw(1, 1), BodyId::from_raw(7, 3)],
        };

        let mut bytes = Vec::new();
        encode_delta_3d(&frame, &mut bytes).unwrap();
        assert!(bytes.starts_with(DELTA_MAGIC));

        let decoded = decode_delta_3d(&bytes, DeltaLimits::default()).unwrap();
        assert_eq!(decoded.world_kind, WorldKind::World3dF64);
        assert_eq!(decoded.quant, quant);
        assert_eq!(decoded.base_tick, 120);
        assert_eq!(decoded.target_tick, 121);
        assert_eq!(decoded.removed_bodies, frame.removed_bodies);
        assert_eq!(decoded.bodies.len(), 2);

        // Relative dyadic delta resolves bit-identically on exact dyadic points.
        let resolved = decoded.bodies[0]
            .position
            .unwrap()
            .resolve_dvec3(base, quant.position_frac_bits)
            .unwrap();
        assert_eq!(resolved, moved);

        // Rotation matches smallest-three precision bound.
        let dq = decoded.bodies[0].rotation.unwrap().to_quat();
        let dot = crate::math::abs_f32(q.dot(dq));
        let min_dot = match precision {
            QuatPrecision::Bits32 => 0.9999,
            QuatPrecision::Bits64 => 0.9999999,
        };
        assert!(dot > min_dot, "quat precision {precision:?} dot={dot}");
        assert_eq!(
            decoded.bodies[0].linear_velocity,
            Some(Vec3::new(1.5, -0.25, 0.0))
        );
        assert_eq!(
            decoded.bodies[0].angular_velocity,
            Some(Vec3::new(0.0, 0.5, -0.125))
        );
        assert_eq!(decoded.bodies[0].flags, frame.bodies[0].flags);

        // Re-encoding decoded frame must be byte-for-byte canonical.
        let mut reencoded = Vec::new();
        encode_delta_3d(&decoded, &mut reencoded).unwrap();
        assert_eq!(bytes, reencoded);
    }
}

#[test]
fn roundtrip_2d_delta_and_rot2_packing() {
    assert_eq!(pack_rot2_u16(Rot2::IDENTITY), 0);
    assert_eq!(unpack_rot2_u16(0), Rot2::IDENTITY);
    assert_eq!(
        pack_rot2_u16(Rot2 {
            cos: f32::NAN,
            sin: 0.0
        }),
        0
    );

    let quant = DeltaQuantConfig::default();
    let base = Vec2::new(10.0, -5.0);
    let next = Vec2::new(10.125, -4.875);
    let rot = Rot2::from_radians(1.2345);
    let frame = DeltaFrame2d {
        world_kind: WorldKind::World2d,
        quant,
        base_tick: 10,
        target_tick: 12,
        bodies: vec![BodyDelta2d {
            body_id: BodyId::from_raw(2, 1),
            position: Some(
                DeltaPosition2d::relative_dvec2(
                    DVec2::new(f64::from(base.x), f64::from(base.y)),
                    DVec2::new(f64::from(next.x), f64::from(next.y)),
                    quant.position_frac_bits,
                )
                .unwrap(),
            ),
            rotation: Some(rot),
            linear_velocity: Some(Vec2::new(3.5, -2.25)),
            angular_velocity: Some(-1.5),
            flags: BodyDeltaFlags::default(),
        }],
        removed_bodies: vec![BodyId::from_raw(5, 1)],
    };
    let mut bytes = Vec::new();
    encode_delta_2d(&frame, &mut bytes).unwrap();
    let decoded = decode_delta_2d(&bytes, DeltaLimits::default()).unwrap();
    assert_eq!(
        decoded.bodies[0]
            .position
            .unwrap()
            .resolve_vec2(base, quant.position_frac_bits)
            .unwrap(),
        next
    );
    let dr = decoded.bodies[0].rotation.unwrap();
    assert!(crate::math::abs_f32(dr.cos - rot.cos) < 1e-4);
    assert!(crate::math::abs_f32(dr.sin - rot.sin) < 1e-4);
    assert_eq!(
        decoded.bodies[0].linear_velocity,
        Some(Vec2::new(3.5, -2.25))
    );
    assert_eq!(decoded.bodies[0].angular_velocity, Some(-1.5));
    assert_eq!(decoded.removed_bodies, vec![BodyId::from_raw(5, 1)]);
}

#[test]
fn checksum_tamper_limits_and_malformed_inputs_are_rejected() {
    let frame = DeltaFrame3d {
        world_kind: WorldKind::World3d,
        quant: DeltaQuantConfig::default(),
        base_tick: 1,
        target_tick: 2,
        bodies: vec![BodyDelta3d {
            body_id: BodyId::from_raw(0, 1),
            position: Some(DeltaPosition3d::Relative([1, -2, 3])),
            rotation: None,
            linear_velocity: None,
            angular_velocity: None,
            flags: BodyDeltaFlags::default(),
        }],
        removed_bodies: vec![],
    };
    let mut bytes = Vec::new();
    encode_delta_3d(&frame, &mut bytes).unwrap();

    // Any flipped bit trips BLAKE3 checksum.
    let mut bad = bytes.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0x01;
    assert_eq!(
        decode_delta_3d(&bad, DeltaLimits::default()),
        Err(PhysicsError::BinaryChecksum)
    );

    // Wrong dimension decoder rejects with BinarySchema.
    assert_eq!(
        decode_delta_2d(&bytes, DeltaLimits::default()),
        Err(PhysicsError::BinarySchema)
    );

    // Tight limits reject before allocating.
    assert_eq!(
        decode_delta_3d(
            &bytes,
            DeltaLimits {
                max_bodies: 0,
                ..DeltaLimits::default()
            }
        ),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::Bodies,
            limit: 0,
            requested: frame.bodies.len()
        })
    );
    assert_eq!(
        decode_delta_3d(
            &bytes,
            DeltaLimits {
                max_total_bytes: bytes.len() - 1,
                ..DeltaLimits::default()
            }
        ),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::TotalBytes,
            limit: bytes.len() - 1,
            requested: bytes.len()
        })
    );

    // Unsorted or overlapping body/removed lists are rejected at encode time.
    let dup = DeltaFrame3d {
        removed_bodies: vec![BodyId::from_raw(0, 1)],
        ..frame.clone()
    };
    let mut out = Vec::new();
    assert_eq!(
        encode_delta_3d(&dup, &mut out),
        Err(PhysicsError::InvalidParameter)
    );
    assert!(out.is_empty());

    // Non-canonical varint (overlong 0x80 0x00) is rejected.
    let mut r = BinaryReader::new(&[0x80, 0x00]);
    assert_eq!(read_varint_u64(&mut r), Err(PhysicsError::BinaryMalformed));
}

#[test]
fn out_of_range_finite_positions_and_velocities_return_error_never_saturate() {
    // Exact Codex counterexample: at position_frac_bits = 52, 2^63 / 2^52 = 2048.0, so
    // moving from 3000.0 to 3001.0 must fail instead of silently encoding a 0 delta.
    assert_eq!(
        DeltaPosition3d::relative_dvec3(
            DVec3::new(3000.0, 0.0, 0.0),
            DVec3::new(3001.0, 0.0, 0.0),
            52,
        ),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        DeltaPosition2d::relative_dvec2(DVec2::new(3000.0, 0.0), DVec2::new(3001.0, 0.0), 52),
        Err(PhysicsError::CapacityExceeded)
    );
    // Exact boundary checks at frac_bits = 52: +2048.0 overflows i64::MAX (2^63 - 1),
    // while -2048.0 equals i64::MIN (-2^63) exactly and the next f64 below -2048.0 fails.
    assert_eq!(
        DeltaPosition3d::absolute_dvec3(DVec3::new(2048.0, 0.0, 0.0), 52),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        DeltaPosition3d::absolute_dvec3(DVec3::new(-2048.0, 0.0, 0.0), 52),
        Ok(DeltaPosition3d::Absolute([i64::MIN, 0, 0]))
    );
    assert_eq!(
        DeltaPosition3d::absolute_dvec3(
            DVec3::new(f64::from_bits((-2048.0_f64).to_bits() + 1), 0.0, 0.0),
            52
        ),
        Err(PhysicsError::CapacityExceeded)
    );
    // Resolve with an out-of-range relative baseline must also fail.
    assert_eq!(
        DeltaPosition3d::Relative([1, 0, 0]).resolve_dvec3(DVec3::new(3000.0, 0.0, 0.0), 52),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        DeltaPosition2d::Relative([1, 0]).resolve_dvec2(DVec2::new(3000.0, 0.0), 52),
        Err(PhysicsError::CapacityExceeded)
    );

    // Out-of-range finite velocities must fail cleanly on encode for both 2D and 3D.
    let quant = DeltaQuantConfig {
        position_frac_bits: 16,
        velocity_frac_bits: 30,
        quat_precision: QuatPrecision::Bits32,
    };
    let bad_vel_3d = DeltaFrame3d {
        world_kind: WorldKind::World3d,
        quant,
        base_tick: 1,
        target_tick: 2,
        bodies: vec![BodyDelta3d {
            body_id: BodyId::from_raw(0, 1),
            position: None,
            rotation: None,
            linear_velocity: Some(Vec3::new(1.0e10, 0.0, 0.0)),
            angular_velocity: None,
            flags: BodyDeltaFlags::default(),
        }],
        removed_bodies: vec![],
    };
    let mut out = Vec::new();
    assert_eq!(
        encode_delta_3d(&bad_vel_3d, &mut out),
        Err(PhysicsError::CapacityExceeded)
    );
    assert!(out.is_empty());

    let bad_vel_2d = DeltaFrame2d {
        world_kind: WorldKind::World2d,
        quant,
        base_tick: 1,
        target_tick: 2,
        bodies: vec![BodyDelta2d {
            body_id: BodyId::from_raw(0, 1),
            position: None,
            rotation: None,
            linear_velocity: None,
            angular_velocity: Some(1.0e10),
            flags: BodyDeltaFlags::default(),
        }],
        removed_bodies: vec![],
    };
    assert_eq!(
        encode_delta_2d(&bad_vel_2d, &mut out),
        Err(PhysicsError::CapacityExceeded)
    );
    assert!(out.is_empty());
}

#[test]
fn tied_and_near_tie_quaternions_preserve_byte_exact_wire_encoding_on_forward() {
    let test_quats = [
        // Exact 4-way tie where Bits64 rounding flips the largest component on unpack.
        Quat::from_xyzw(0.5, 0.5, 0.5, 0.5),
        Quat::from_xyzw(-0.5, 0.5, -0.5, 0.5),
        // Near-ties where Bits32 rounding can flip the largest component on unpack.
        Quat::from_xyzw(0.6, 0.6, 0.529_150_25, 0.0),
        Quat::from_xyzw(0.500_001, 0.5, 0.5, 0.499_999),
        Quat::from_xyzw(
            core::f32::consts::FRAC_1_SQRT_2,
            core::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
        ),
    ];

    for precision in [QuatPrecision::Bits32, QuatPrecision::Bits64] {
        let quant = DeltaQuantConfig {
            position_frac_bits: 16,
            velocity_frac_bits: 12,
            quat_precision: precision,
        };
        let bodies: Vec<_> = test_quats
            .iter()
            .enumerate()
            .map(|(i, &q)| BodyDelta3d {
                body_id: BodyId::from_raw(i as u32, 1),
                position: None,
                rotation: Some(DeltaRotation3d::from_quat(q, precision).unwrap()),
                linear_velocity: None,
                angular_velocity: None,
                flags: BodyDeltaFlags::default(),
            })
            .collect();
        let frame = DeltaFrame3d {
            world_kind: WorldKind::World3d,
            quant,
            base_tick: 10,
            target_tick: 11,
            bodies,
            removed_bodies: vec![],
        };

        let mut wire = Vec::new();
        encode_delta_3d(&frame, &mut wire).unwrap();
        let decoded = decode_delta_3d(&wire, DeltaLimits::default()).unwrap();
        assert_eq!(decoded, frame);

        let mut forwarded = Vec::new();
        encode_delta_3d(&decoded, &mut forwarded).unwrap();
        assert_eq!(
            wire, forwarded,
            "decode->re-encode drifted on tied/near-tie quaternions in {precision:?}"
        );
    }

    // Precision mismatch and reserved top bits in Packed64 are rejected on encode.
    let mismatch = DeltaFrame3d {
        world_kind: WorldKind::World3d,
        quant: DeltaQuantConfig {
            quat_precision: QuatPrecision::Bits64,
            ..DeltaQuantConfig::default()
        },
        base_tick: 0,
        target_tick: 1,
        bodies: vec![BodyDelta3d {
            body_id: BodyId::from_raw(0, 1),
            position: None,
            rotation: Some(DeltaRotation3d::Packed32(3)),
            linear_velocity: None,
            angular_velocity: None,
            flags: BodyDeltaFlags::default(),
        }],
        removed_bodies: vec![],
    };
    let mut out = Vec::new();
    assert_eq!(
        encode_delta_3d(&mismatch, &mut out),
        Err(PhysicsError::InvalidParameter)
    );
    let bad_reserved = DeltaFrame3d {
        bodies: vec![BodyDelta3d {
            rotation: Some(DeltaRotation3d::Packed64(1u64 << 63)),
            ..mismatch.bodies[0]
        }],
        ..mismatch
    };
    assert_eq!(
        encode_delta_3d(&bad_reserved, &mut out),
        Err(PhysicsError::InvalidParameter)
    );
}

#[test]
fn non_canonical_i64_velocity_varints_are_rejected_on_decode() {
    // Forge valid BLAKE3-authenticated BARYXDLT frames containing raw i64 velocity
    // varints that either cannot re-encode (i64::MAX rounds to +2^63 in f32) or lose
    // precision on f32 conversion ((1<<24)+1 rounds to 1<<24 in f32, mutating q).
    for bad_q in [i64::MAX, (1i64 << 24) + 1, -((1i64 << 24) + 1)] {
        // 2D angular velocity
        let mut payload_2d = Vec::new();
        {
            let mut w = BinaryWriter::new(&mut payload_2d);
            w.u64(BodyId::from_raw(0, 1).raw()).unwrap();
            w.u8(ENTRY_HAS_ANGULAR_VELOCITY).unwrap();
            write_signed_varint(&mut w, bad_q).unwrap();
        }
        let mut wire_2d = Vec::new();
        finalize_delta_frame(
            &mut wire_2d,
            DeltaHeader {
                schema_major: DELTA_SCHEMA_MAJOR,
                schema_minor: DELTA_SCHEMA_MINOR,
                world_kind: WorldKind::World2d,
                quant: DeltaQuantConfig::default(),
                flags: 0,
                base_tick: 0,
                target_tick: 1,
                body_count: 1,
                removed_count: 0,
            },
            &payload_2d,
        )
        .unwrap();
        assert_eq!(
            decode_delta_2d(&wire_2d, DeltaLimits::default()),
            Err(PhysicsError::BinaryMalformed),
            "2D must reject non-canonical velocity varint q={bad_q}"
        );

        // 3D linear velocity
        let mut payload_3d = Vec::new();
        {
            let mut w = BinaryWriter::new(&mut payload_3d);
            w.u64(BodyId::from_raw(0, 1).raw()).unwrap();
            w.u8(ENTRY_HAS_LINEAR_VELOCITY).unwrap();
            write_signed_varint(&mut w, bad_q).unwrap();
            write_signed_varint(&mut w, 0).unwrap();
            write_signed_varint(&mut w, 0).unwrap();
        }
        let mut wire_3d = Vec::new();
        finalize_delta_frame(
            &mut wire_3d,
            DeltaHeader {
                schema_major: DELTA_SCHEMA_MAJOR,
                schema_minor: DELTA_SCHEMA_MINOR,
                world_kind: WorldKind::World3d,
                quant: DeltaQuantConfig::default(),
                flags: 0,
                base_tick: 0,
                target_tick: 1,
                body_count: 1,
                removed_count: 0,
            },
            &payload_3d,
        )
        .unwrap();
        assert_eq!(
            decode_delta_3d(&wire_3d, DeltaLimits::default()),
            Err(PhysicsError::BinaryMalformed),
            "3D must reject non-canonical velocity varint q={bad_q}"
        );
    }
}

#[test]
fn rejects_conflicting_sleep_transition_bits_on_encode_and_decode() {
    let bad_flags = BodyDeltaFlags {
        went_to_sleep: true,
        woke_up: true,
        teleported: false,
    };
    let frame_2d = DeltaFrame2d {
        world_kind: WorldKind::World2d,
        quant: DeltaQuantConfig::default(),
        base_tick: 0,
        target_tick: 1,
        bodies: vec![BodyDelta2d {
            body_id: BodyId::from_raw(0, 1),
            position: None,
            rotation: None,
            linear_velocity: None,
            angular_velocity: None,
            flags: bad_flags,
        }],
        removed_bodies: Vec::new(),
    };
    assert_eq!(
        encode_delta_2d(&frame_2d, &mut Vec::new()),
        Err(PhysicsError::InvalidParameter)
    );
    let frame_3d = DeltaFrame3d {
        world_kind: WorldKind::World3d,
        quant: DeltaQuantConfig::default(),
        base_tick: 0,
        target_tick: 1,
        bodies: vec![BodyDelta3d {
            body_id: BodyId::from_raw(0, 1),
            position: None,
            rotation: None,
            linear_velocity: None,
            angular_velocity: None,
            flags: bad_flags,
        }],
        removed_bodies: Vec::new(),
    };
    assert_eq!(
        encode_delta_3d(&frame_3d, &mut Vec::new()),
        Err(PhysicsError::InvalidParameter)
    );

    let mut payload = Vec::new();
    {
        let mut w = BinaryWriter::new(&mut payload);
        w.u64(BodyId::from_raw(0, 1).raw()).unwrap();
        w.u8(0b11 << ENTRY_SLEEP_SHIFT).unwrap();
    }
    for (kind, is_3d) in [(WorldKind::World2d, false), (WorldKind::World3d, true)] {
        let mut wire = Vec::new();
        finalize_delta_frame(
            &mut wire,
            DeltaHeader {
                schema_major: DELTA_SCHEMA_MAJOR,
                schema_minor: DELTA_SCHEMA_MINOR,
                world_kind: kind,
                quant: DeltaQuantConfig::default(),
                flags: 0,
                base_tick: 0,
                target_tick: 1,
                body_count: 1,
                removed_count: 0,
            },
            &payload,
        )
        .unwrap();
        if is_3d {
            assert_eq!(
                decode_delta_3d(&wire, DeltaLimits::default()),
                Err(PhysicsError::BinaryMalformed)
            );
        } else {
            assert_eq!(
                decode_delta_2d(&wire, DeltaLimits::default()),
                Err(PhysicsError::BinaryMalformed)
            );
        }
    }
}
