use super::*;

#[test]
fn optional_sections_require_ordered_unique_v1_headers() {
    let mut payload = Vec::new();
    for tag in [META, STATE, SHAPETABLE, OUTPUTS, SLEEP_DRIFT] {
        append_section(&mut payload, tag, 1, &[1]).unwrap();
    }
    assert!(sections(&payload).is_ok());
    for (tag, version) in [
        (SLEEP_DRIFT, 1),
        (solver_options::TAG, 1),
        (MATERIALS, 2),
        (0, 1),
    ] {
        let mut invalid = payload.clone();
        append_section(&mut invalid, tag, version, &[1]).unwrap();
        assert!(sections(&invalid).is_err());
    }
    assert!(sections(&payload[..payload.len() - 1]).is_err());
    payload[6] = 1;
    assert!(sections(&payload).is_err());
}

fn sample_path(pts: usize) -> Arc<PathConstraintPathHermite3d> {
    let mut points = Vec::with_capacity(pts);
    for i in 0..pts {
        points.push(PathHermitePoint3d::new(
            Vec3::new(i as f32, 0.0, 0.0),
            Vec3::X,
            Vec3::Y,
        ));
    }
    Arc::new(PathConstraintPathHermite3d::try_new(points, false).unwrap())
}

#[test]
fn decode_paths_enforces_max_joints_cumulative_vertices_parity_and_trailing_none() {
    // Empty registry round-trips cleanly.
    let empty = World3d::new();
    let mut empty_encoded = Vec::new();
    encode_paths(&mut BinaryWriter::new(&mut empty_encoded), &empty.s.paths).unwrap();
    let mut er = BinaryReader::new(&empty_encoded);
    let mut empty_budget = BinaryBudget::new(BinaryLimits::default());
    let decoded_empty = decode_paths(&mut er, &mut empty_budget).unwrap();
    assert!(decoded_empty.is_empty());
    assert_eq!(er.remaining(), 0);

    let mut w = World3d::new();
    w.register_path(sample_path(3)).unwrap();
    w.register_path(sample_path(3)).unwrap();

    let mut encoded = Vec::new();
    encode_paths(&mut BinaryWriter::new(&mut encoded), &w.s.paths).unwrap();

    // 1. max_joints = 1 must reject 2 paths (no `.max(1024)` floor!).
    let low_joints = BinaryLimits {
        max_joints: 1,
        ..BinaryLimits::default()
    };
    assert_eq!(
        decode_paths(
            &mut BinaryReader::new(&encoded),
            &mut BinaryBudget::new(low_joints),
        )
        .err(),
        Some(PhysicsError::BinaryLimitExceeded {
            kind: baryx_foundation::BinaryLimitKind::Joints,
            limit: 1,
            requested: 2
        })
    );

    // 2. Cumulative total_path_points = 6 > max_vertices = 5 must reject even though each
    //    individual path has 3 <= 5 vertices.
    let low_verts = BinaryLimits {
        max_vertices: 5,
        ..BinaryLimits::default()
    };
    assert_eq!(
        decode_paths(
            &mut BinaryReader::new(&encoded),
            &mut BinaryBudget::new(low_verts),
        )
        .err(),
        Some(PhysicsError::BinaryLimitExceeded {
            kind: baryx_foundation::BinaryLimitKind::Vertices,
            limit: 5,
            requested: 6
        })
    );

    // 3. Trailing `None` entry (`n == ids.high_water_mark() + 1`) must be rejected.
    let mut padded = Vec::new();
    {
        let mut bw = BinaryWriter::new(&mut padded);
        pool(&mut bw, &w.s.paths.ids).unwrap();
        let hwm = w.s.paths.ids.high_water_mark();
        assert_eq!(hwm, 2);
        bw.u64((hwm + 1) as u64).unwrap();
        for entry in &w.s.paths.entries {
            bw.u8(entry.is_some() as u8).unwrap();
            if let Some(p) = entry {
                bw.u8(p.is_loop() as u8).unwrap();
                bw.u64(p.points().len() as u64).unwrap();
                for pt in p.points() {
                    v3w(&mut bw, pt.position).unwrap();
                    v3w(&mut bw, pt.tangent).unwrap();
                    v3w(&mut bw, pt.normal).unwrap();
                }
            }
        }
        // Spurious trailing `None` padding byte beyond `high_water_mark`.
        bw.u8(0).unwrap();
    }
    assert_eq!(
        decode_paths(
            &mut BinaryReader::new(&padded),
            &mut BinaryBudget::new(BinaryLimits::default()),
        )
        .err(),
        Some(PhysicsError::BinaryMalformed)
    );

    // 4. Loop path with < 2 points must be rejected.
    let mut single_pt = Vec::new();
    {
        let mut w1 = World3d::new();
        w1.register_path(sample_path(2)).unwrap();
        let mut bw = BinaryWriter::new(&mut single_pt);
        pool(&mut bw, &w1.s.paths.ids).unwrap();
        bw.u64(1).unwrap();
        bw.u8(1).unwrap();
        bw.u8(1).unwrap(); // is_loop = true
        bw.u64(1).unwrap(); // only 1 point (< 2)
        v3w(&mut bw, Vec3::ZERO).unwrap();
        v3w(&mut bw, Vec3::X).unwrap();
        v3w(&mut bw, Vec3::Y).unwrap();
    }
    assert_eq!(
        decode_paths(
            &mut BinaryReader::new(&single_pt),
            &mut BinaryBudget::new(BinaryLimits::default()),
        )
        .err(),
        Some(PhysicsError::InvalidParameter)
    );

    // 5. Generation parity mismatch (present == false for live odd generation) must be rejected.
    let mut bad_parity = Vec::new();
    {
        let mut w1 = World3d::new();
        w1.register_path(sample_path(2)).unwrap();
        let mut bw = BinaryWriter::new(&mut bad_parity);
        pool(&mut bw, &w1.s.paths.ids).unwrap();
        bw.u64(1).unwrap();
        bw.u8(0).unwrap(); // absent despite odd generation
    }
    assert!(
        decode_paths(
            &mut BinaryReader::new(&bad_parity),
            &mut BinaryBudget::new(BinaryLimits::default()),
        )
        .is_err()
    );
}

#[test]
fn flat_v1_shape_combine_rules_keep_constant_size_and_reject_invalid_tags() {
    let mut w_def = World3d::new();
    let b0 = w_def.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    w_def
        .attach_shape(
            b0,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    let mut def_bytes = Vec::new();
    w_def.encode_binary_state(&mut def_bytes).unwrap();

    let mut w_custom = World3d::new();
    let b1 = w_custom
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y))
        .unwrap();
    let mut desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    desc.friction_combine_rule = CoefficientCombineRule::Max;
    desc.restitution_combine_rule = CoefficientCombineRule::Min;
    w_custom.attach_shape(b1, desc.clone()).unwrap();
    let mut custom_bytes = Vec::new();
    w_custom.encode_binary_state(&mut custom_bytes).unwrap();

    assert_eq!(def_bytes.len(), custom_bytes.len());
    assert!(!custom_bytes.windows(4).any(|w| w == b"SV04"));

    let mut restored = World3d::new();
    restored.decode_binary_state(&custom_bytes).unwrap();
    assert_eq!(
        w_custom.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );

    // Invalid combine-rule enum tag in `decode_desc` must return `BinaryMalformed`.
    let mut desc_bytes = Vec::new();
    let mut table = ShapeTable::default();
    encode_desc(&mut BinaryWriter::new(&mut desc_bytes), &desc, &mut table).unwrap();
    // Offset of friction_combine_rule = tfw(28) + 6 * f32(24) = 52.
    assert_eq!(desc_bytes[52], CoefficientCombineRule::Max as u8);
    assert_eq!(desc_bytes[53], CoefficientCombineRule::Min as u8);
    let mut bad_fric = desc_bytes.clone();
    bad_fric[52] = 77;
    assert_eq!(
        decode_desc(
            &mut BinaryReader::new(&bad_fric),
            &mut BinaryBudget::new(BinaryLimits::default()),
            &[]
        )
        .err(),
        Some(PhysicsError::BinaryMalformed)
    );
    let mut bad_rest = desc_bytes;
    bad_rest[53] = 200;
    assert_eq!(
        decode_desc(
            &mut BinaryReader::new(&bad_rest),
            &mut BinaryBudget::new(BinaryLimits::default()),
            &[]
        )
        .err(),
        Some(PhysicsError::BinaryMalformed)
    );
}

#[test]
fn decode_sets_and_stream_enforce_cumulative_slab_and_chunk_leaf_limits() {
    // 1. Multiple sleeping slabs cannot amplify past `max_bodies` or `max_joints`.
    let mut w = World3d::new();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(100.0, 0.5, 100.0)).unwrap(),
        )),
    )
    .unwrap();
    for i in 0..3 {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 10.0, 1.0, 0.0)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
    }
    for _ in 0..240 {
        w.step(1.0 / 60.0).unwrap();
    }
    assert!(
        w.s.sets
            .sleeping_directory()
            .iter()
            .filter(|x| x.is_some())
            .count()
            >= 3
    );
    let mut sets_bytes = Vec::new();
    encode_sets(&mut BinaryWriter::new(&mut sets_bytes), &w.s).unwrap();
    // 1 static floor + 3 sleeping bodies in separate slabs = 4 cumulative bodies.
    let mut dj = 0usize;
    let mut dc = 0usize;
    let mut b_ok = BinaryBudget::new(BinaryLimits {
        max_bodies: 4,
        ..BinaryLimits::default()
    });
    assert!(
        decode_sets::<Vec3>(
            &mut BinaryReader::new(&sets_bytes),
            &mut b_ok,
            &mut dj,
            &mut dc
        )
        .is_ok()
    );

    let mut dj2 = 0usize;
    let mut dc2 = 0usize;
    let mut b_low = BinaryBudget::new(BinaryLimits {
        max_bodies: 3,
        ..BinaryLimits::default()
    });
    assert_eq!(
        decode_sets::<Vec3>(
            &mut BinaryReader::new(&sets_bytes),
            &mut b_low,
            &mut dj2,
            &mut dc2
        )
        .err(),
        Some(PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::Bodies,
            limit: 3,
            requested: 4,
        })
    );

    // 2. Hostile multi-chunk stream where 2 chunks each declare 3 leaves (6 total)
    //    must reject at `max_shapes = 5` BEFORE allocating.
    let mut stream_bytes = Vec::new();
    {
        let mut bw = BinaryWriter::new(&mut stream_bytes);
        bw.u64(0).unwrap(); // queue len = 0
        bw.u8(0).unwrap(); // watermark = None
        bw.u64(0).unwrap(); // revision = 0
        bw.u64(2).unwrap(); // 2 chunks
        for chunk_i in 0..2u32 {
            bw.u32(chunk_i).unwrap();
            bw.u32(1).unwrap();
            bw.u64(BodyId::from_raw(chunk_i, 1).raw()).unwrap();
            d3w(&mut bw, DVec3::ZERO).unwrap();
            bw.u64(3).unwrap(); // 3 leaves in this chunk
            for li in 0..3u32 {
                bw.u32(li).unwrap();
                bw.u64(u64::from(li)).unwrap();
                v3w(&mut bw, Vec3::ZERO).unwrap();
                v3w(&mut bw, Vec3::ONE).unwrap();
                bw.u32(u32::MAX).unwrap();
                bw.u32(u32::MAX).unwrap();
            }
            bw.u64(3).unwrap(); // mapped leaves = 3
            for li in 0..3u32 {
                bw.u32(li).unwrap();
                bw.u64(ShapeId::from_raw(chunk_i * 3 + li, 1).raw())
                    .unwrap();
            }
            bw.u8(0).unwrap(); // stream = None
        }
    }
    let mut target = World3d::new();
    let mut b_stream = BinaryBudget::new(BinaryLimits {
        max_shapes: 5,
        ..BinaryLimits::default()
    });
    assert_eq!(
        decode_stream(
            &mut BinaryReader::new(&stream_bytes),
            &mut b_stream,
            &mut target.s,
            &[]
        ),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::Shapes,
            limit: 5,
            requested: 6,
        })
    );
}

#[test]
fn waking_sleeping_islands_preserves_canonical_contact_and_joint_order() {
    let make = || {
        let mut w = World3d::new();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
            )),
        )
        .unwrap();
        let mut islands = [BodyId::NULL; 2];
        for (idx, x) in [-6.0f32, 6.0f32].into_iter().enumerate() {
            let a = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.)))
                .unwrap();
            let b = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(x + 1.1, 0.5, 0.)))
                .unwrap();
            for body in [a, b] {
                w.attach_shape(
                    body,
                    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                )
                .unwrap();
            }
            w.create_joint(JointDesc3d::distance(
                a,
                b,
                JointFrame3d::default(),
                0.9,
                1.3,
            ))
            .unwrap();
            islands[idx] = a;
        }
        for _ in 0..90 {
            w.step(1. / 60.).unwrap();
        }
        assert!(w.s.slot(islands[0]).unwrap().set_index >= FIRST_SLEEPING_SET);
        assert!(w.s.slot(islands[1]).unwrap().set_index >= FIRST_SLEEPING_SET);
        (w, islands)
    };
    let (mut ab, ids_ab) = make();
    ab.wake_body(ids_ab[0]).unwrap();
    ab.wake_body(ids_ab[1]).unwrap();
    let (mut ba, ids_ba) = make();
    ba.wake_body(ids_ba[1]).unwrap();
    ba.wake_body(ids_ba[0]).unwrap();
    assert_eq!(
        ab.state_digest(DigestMode::Semantic).unwrap(),
        ba.state_digest(DigestMode::Semantic).unwrap()
    );
    let keys_ab: Vec<_> = ab.s.contacts.live_pairs().map(|p| p.key).collect();
    let keys_ba: Vec<_> = ba.s.contacts.live_pairs().map(|p| p.key).collect();
    assert!(!keys_ab.is_empty() && keys_ab == keys_ba && keys_ab.windows(2).all(|w| w[0] < w[1]));
    let links_ab: Vec<_> = ab.s.links.iter().map(|l| l.id).collect();
    let links_ba: Vec<_> = ba.s.links.iter().map(|l| l.id).collect();
    assert!(links_ab.len() == 2 && links_ab == links_ba && links_ab[0] < links_ab[1]);
    for w in [&ab, &ba] {
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut restored = World3d::new();
        restored.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            restored.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[test]
fn ccd_impact_contacts_remain_sorted_for_immediate_binary_roundtrip() {
    let mut w = World3d::new();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let floor_shape = w
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
            )),
        )
        .unwrap();
    // Existing resting pair has higher shape index than the fast bullet pair below.
    let mut bullet_desc = BodyDesc3d::dynamic_at(Vec3::new(0., 3.0, 0.));
    bullet_desc.is_bullet = true;
    bullet_desc.linear_velocity = Vec3::new(0., -300.0, 0.);
    let bullet = w.create_body(bullet_desc).unwrap();
    let bullet_shape = w
        .attach_shape(
            bullet,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
        )
        .unwrap();
    let resting = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(10., 0.5, 0.)))
        .unwrap();
    let resting_shape = w
        .attach_shape(
            resting,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
        )
        .unwrap();
    w.step(1. / 60.).unwrap();
    let bullet_pair = PairKey::new(floor_shape.index, bullet_shape.index);
    let resting_pair = PairKey::new(floor_shape.index, resting_shape.index);
    assert!(bullet_pair < resting_pair);
    let live: Vec<_> = w.s.contacts.live_pairs().collect();
    assert!(live.windows(2).all(|pair| pair[0].key < pair[1].key));
    assert!(
        live.iter().any(|p| p.key == bullet_pair && p.touching),
        "expected touching CCD bullet-floor pair in live contacts"
    );
    assert!(
        live.iter().any(|p| p.key == resting_pair),
        "expected resting box-floor pair in live contacts"
    );
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[test]
fn joint_creation_destruction_and_body_teardown_preserve_canonical_link_order() {
    let make = || {
        let mut w = World3d::new();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
            )),
        )
        .unwrap();
        let mut pairs = [(BodyId::NULL, BodyId::NULL); 3];
        let mut joints = [JointId::NULL; 3];
        for (idx, x) in [-12.0f32, 0.0, 12.0].into_iter().enumerate() {
            let a = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.)))
                .unwrap();
            let b = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(x + 1.1, 0.5, 0.)))
                .unwrap();
            for body in [a, b] {
                w.attach_shape(
                    body,
                    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                )
                .unwrap();
            }
            joints[idx] = w
                .create_joint(JointDesc3d::distance(
                    a,
                    b,
                    JointFrame3d::default(),
                    0.9,
                    1.3,
                ))
                .unwrap();
            pairs[idx] = (a, b);
        }
        for _ in 0..90 {
            w.step(1. / 60.).unwrap();
        }
        (w, pairs, joints)
    };

    // Comparing (wake C -> destroy A) against (destroy A -> wake C) after waking A and B.
    let (mut w1, p1, j1) = make();
    w1.wake_body(p1[0].0).unwrap();
    w1.wake_body(p1[1].0).unwrap();
    w1.wake_body(p1[2].0).unwrap();
    w1.destroy_joint(j1[0]).unwrap();

    let (mut w2, p2, j2) = make();
    w2.wake_body(p2[0].0).unwrap();
    w2.wake_body(p2[1].0).unwrap();
    w2.destroy_joint(j2[0]).unwrap();
    w2.wake_body(p2[2].0).unwrap();

    let links1: Vec<_> = w1.s.links.iter().map(|l| l.id).collect();
    let links2: Vec<_> = w2.s.links.iter().map(|l| l.id).collect();
    assert_eq!(links1, links2);
    assert!(links1.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(
        w1.state_digest(DigestMode::ExactInternal).unwrap(),
        w2.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let (mut b1, mut b2) = (Vec::new(), Vec::new());
    w1.encode_binary_state(&mut b1).unwrap();
    w2.encode_binary_state(&mut b2).unwrap();
    assert_eq!(b1, b2);

    // Slot-reusing create_joint and destroy_body teardown also preserve ascending JointId order.
    let reused = w1
        .create_joint(JointDesc3d::distance(
            p1[0].0,
            p1[0].1,
            JointFrame3d::default(),
            0.9,
            1.3,
        ))
        .unwrap();
    assert_eq!(reused.index, j1[0].index);
    assert!(w1.s.links.windows(2).all(|w| w[0].id < w[1].id));
    w1.destroy_body(p1[1].0).unwrap();
    assert!(w1.s.links.windows(2).all(|w| w[0].id < w[1].id));
    let mut bytes = Vec::new();
    w1.encode_binary_state(&mut bytes).unwrap();
    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        w1.state_digest(DigestMode::ExactInternal).unwrap(),
        restored.state_digest(DigestMode::ExactInternal).unwrap()
    );
}
