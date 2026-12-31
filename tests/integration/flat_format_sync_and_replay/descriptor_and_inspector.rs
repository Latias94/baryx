//! Sparse command replay and hybrid inspector keyframe regressions.
use super::*;
use baryx::live_inspector::*;

#[test]
fn legacy_command_descriptors_use_defaults_and_reencode_verbatim() {
    // BC3D v1 CreateBody with one sphere, followed by CreateJoint (spherical).
    // The three original booleans are all true, with no extension payloads.
    let mut legacy = [0u8; 288];
    legacy[..9].copy_from_slice(b"BC3D\x01\x02\0\0\0");
    legacy[19] = 2; // dynamic
    legacy[87] = 1; // bullet
    legacy[96] = 1; // shape count
    legacy[178] = 1; // hit events
    legacy[187] = 14; // joint opcode
    legacy[196] = 1; // second body index
    legacy[261] = 1; // collide connected
    for offset in [44, 111, 139, 240, 256] {
        // quaternion W components and radius
        legacy[offset..offset + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    let commands = decode_commands_3d(&legacy).unwrap();
    let [
        RecordedCommand3d::CreateBody { desc, shapes },
        RecordedCommand3d::CreateJoint { desc: joint },
    ] = commands.as_slice()
    else {
        panic!("unexpected legacy command sequence")
    };
    assert!(
        desc.is_bullet
            && shapes[0].enable_hit_events
            && !shapes[0].enable_contact_hooks
            && joint.collide_connected
    );
    assert_eq!(desc.max_linear_velocity, f32::MAX);
    assert_eq!(desc.max_angular_velocity, f32::MAX);
    assert!(desc.apply_gyroscopic_force && !desc.enhanced_internal_edge_removal);
    assert_eq!(shapes[0].material_id, 0);
    assert_eq!(joint.break_impulse, None);
    assert_eq!(joint.limit_spring, None);
    let mut encoded = Vec::new();
    encode_commands_3d(&commands, &mut encoded).unwrap();
    assert_eq!(encoded, legacy);
    for (offset, bad) in [(87, 2u8), (178, 4u8), (261, 2u8)] {
        let mut invalid = legacy;
        invalid[offset] = bad;
        assert_eq!(
            decode_commands_3d(&invalid),
            Err(PhysicsError::BinaryMalformed)
        );
    }
}

macro_rules! descriptor_replay {
    ($test:ident,$world:ty,$pos:ty,$record:ty,$stream:ident,$replay:ty,$encode:ident,$decode:ident) => {
        #[test]
        fn $test() {
            let mut world = <$world>::new();
            let a = world
                .create_body(d3::BodyDesc3d::static_at(<$pos>::ZERO))
                .unwrap();
            let b = world
                .create_body(d3::BodyDesc3d::dynamic_at(<$pos>::X))
                .unwrap();
            world.attach_shape(b, sphere()).unwrap();
            let mut record = <$record>::try_new(DT, "commands")
                .unwrap()
                .with_keyframe_interval(2);
            let mut stream =
                $stream::try_new(Vec::new(), DT, "commands", StreamChunkConfig::default())
                    .unwrap()
                    .with_keyframe_interval(2);
            record.record_frame(&world, None).unwrap();
            stream.record_frame(&world, &[], None).unwrap();
            let mut shape = sphere();
            shape.material_id = 0x1234;
            shape.enable_hit_events = true;
            shape.enable_contact_hooks = true;
            let mut joint = d3::JointDesc3d::distance(a, b, Default::default(), 0.5, 1.5);
            joint.break_impulse = Some(123.);
            joint.limit_spring = Some(d3::LimitSpring3d::new(8., 0.75));
            joint.collide_connected = true;
            let mut desc = d3::BodyDesc3d::dynamic_at(<$pos>::Y * 3.);
            desc.max_linear_velocity = 42.;
            desc.max_angular_velocity = 7.;
            desc.apply_gyroscopic_force = false;
            desc.enhanced_internal_edge_removal = true;
            desc.is_bullet = true;
            let commands = [
                RecordedCommand3d::CreateBody {
                    desc,
                    shapes: vec![shape.clone()],
                },
                RecordedCommand3d::AttachShape { body_id: a, shape },
                RecordedCommand3d::CreateJoint { desc: joint },
            ];
            let mut bytes = Vec::new();
            $encode(&commands, &mut bytes).unwrap();
            assert_eq!($decode(&bytes).unwrap(), commands);
            record.step_and_record(&mut world, &commands, None).unwrap();
            stream.record_frame(&world, &commands, None).unwrap();
            let expected = world.state_digest(ExactInternal).unwrap();
            for blob in [record.to_bytes().unwrap(), stream.finish().unwrap()] {
                let replay = <$replay>::from_bytes(&blob).unwrap();
                assert!(replay.frame(1).unwrap().world_state.is_none());
                let mut restored = <$world>::new();
                assert_eq!(replay.restore_frame(1, &mut restored), Ok(1));
                assert_eq!(restored.state_digest(ExactInternal).unwrap(), expected);
            }
        }
    };
}
descriptor_replay!(
    extended_descriptors_3d,
    d3::World3d,
    Vec3,
    WorldRecorder3d,
    StreamingWorldRecorder3d,
    WorldReplayer3d,
    encode_commands_3d,
    decode_commands_3d
);
#[cfg(feature = "f64-world")]
descriptor_replay!(
    extended_descriptors_3d_f64,
    d3::World3dF64,
    d3::DVec3,
    WorldRecorder3dF64,
    StreamingWorldRecorder3dF64,
    WorldReplayer3dF64,
    encode_commands_3d_f64,
    decode_commands_3d_f64
);

macro_rules! descriptor_replay_2d {
    ($test:ident,$world:ty,$pos:ty,$cmd:ident,$create:expr,$record:ty,$stream:ident,$replay:ty,$encode:ident,$decode:ident) => {
        #[test]
        fn $test() {
            let mut world = <$world>::new();
            let a = world
                .create_body(d2::BodyDesc2d::static_at(<$pos>::ZERO))
                .unwrap();
            let b = world
                .create_body(d2::BodyDesc2d::dynamic_at(<$pos>::X))
                .unwrap();
            let circle =
                || d2::ShapeDesc2d::new(d2::Shape2d::Circle(d2::Circle2d::try_new(0.25).unwrap()));
            world.attach_shape(b, circle()).unwrap();
            let mut record = <$record>::try_new(DT, "commands2d")
                .unwrap()
                .with_keyframe_interval(2);
            let mut stream =
                $stream::try_new(Vec::new(), DT, "commands2d", StreamChunkConfig::default())
                    .unwrap()
                    .with_keyframe_interval(2);
            record.record_frame(&world, None).unwrap();
            stream.record_frame(&world, &[], None).unwrap();
            let mut shape = circle();
            shape.material_id = 0x0042;
            shape.enable_hit_events = true;
            shape.enable_contact_hooks = true;
            let mut desc = d2::BodyDesc2d::dynamic_at(Vec2::Y * 3.);
            desc.is_bullet = true;
            let commands = [
                ($create)(desc, vec![shape.clone()]),
                $cmd::AttachShape { body_id: a, shape },
            ];
            let mut bytes = Vec::new();
            $encode(&commands, &mut bytes).unwrap();
            let decoded = $decode(&bytes).unwrap();
            assert_eq!(decoded, commands);
            if let $cmd::AttachShape { shape, .. } = &decoded[1] {
                assert!(shape.enable_hit_events && shape.enable_contact_hooks);
            } else {
                panic!("expected AttachShape command");
            }
            record.step_and_record(&mut world, &commands, None).unwrap();
            stream.record_frame(&world, &commands, None).unwrap();
            let expected = world.state_digest(ExactInternal).unwrap();
            for blob in [record.to_bytes().unwrap(), stream.finish().unwrap()] {
                let replay = <$replay>::from_bytes(&blob).unwrap();
                assert!(replay.frame(1).unwrap().world_state.is_none());
                let mut restored = <$world>::new();
                assert_eq!(replay.restore_frame(1, &mut restored), Ok(1));
                assert_eq!(restored.state_digest(ExactInternal).unwrap(), expected);
            }
        }
    };
}
descriptor_replay_2d!(
    extended_descriptors_2d,
    d2::World2d,
    Vec2,
    RecordedCommand2d,
    |desc, shapes| RecordedCommand2d::CreateBody { desc, shapes },
    WorldRecorder2d,
    StreamingWorldRecorder2d,
    WorldReplayer2d,
    encode_commands_2d,
    decode_commands_2d
);
#[cfg(feature = "f64-world")]
descriptor_replay_2d!(
    extended_descriptors_2d_f64,
    d2::World2dF64,
    d2::DVec2,
    RecordedCommand2dF64,
    |desc, shapes| RecordedCommand2dF64::CreateBody {
        desc,
        position: d2::DVec2::new(0.0, 3.0),
        shapes,
    },
    WorldRecorder2dF64,
    StreamingWorldRecorder2dF64,
    WorldReplayer2dF64,
    encode_commands_2d_f64,
    decode_commands_2d_f64
);

#[test]
fn rounded_frustum_and_phase_nanos_survive_binary_capture() {
    let mut world = d3::World3d::new();
    let id = world
        .create_body(d3::BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    for radius in [0., 0.125] {
        let shape = d3::TaperedCylinder3d::try_new(1., 0.5, 0.75, radius).unwrap();
        world
            .attach_shape(
                id,
                d3::ShapeDesc3d::new(d3::Shape3d::TaperedCylinder(shape)),
            )
            .unwrap();
    }
    let frame = capture_live_frame_3d(&world, "frustum", DT).unwrap();
    let profile: Option<[u64; 10]> = frame.telemetry.profile;
    assert_eq!(profile, Some(world.step_profile().nanos));
    let mut wire = Vec::new();
    frame.write_binary(None, &mut wire).unwrap();
    let mut dst = LiveInspectorFrame::default();
    assert_eq!(dst.decode_binary_into(&wire), Ok(None));
    assert_eq!(dst, frame);
    assert!(matches!(
        dst.shapes[0].geometry,
        LiveInspectorGeometry::Cylinder { .. }
    ));
    assert_eq!(
        dst.shapes[1].geometry,
        LiveInspectorGeometry::RoundedTaperedCylinder {
            half_height: 1.,
            top_radius: 0.5,
            bottom_radius: 0.75,
            convex_radius: 0.125
        }
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn hybrid_keyframes_seed_exact_delta_baselines() {
    use d2::DVec2;
    use d3::DVec3;
    const X: f64 = 16_777_217.;
    let mut packet = Vec::new();
    let mut wire = Vec::new();
    let mut dst = LiveInspectorFrame::default();
    let mut baseline = |mut frame: LiveInspectorFrame| {
        frame.write_binary(None, &mut wire).unwrap();
        assert_eq!(dst.decode_binary_into(&wire), Ok(None));
        assert_eq!(dst, frame);
        let p = dst.world_positions[0];
        assert_eq!(p, [X, 0., 0.]);
        // The original hybrid keyframe layout remains readable.
        frame.world_positions.clear();
        frame.write_binary(None, &mut wire).unwrap();
        assert_eq!(dst.decode_binary_into(&wire), Ok(None));
        assert_eq!(dst, frame);
        p[0]
    };
    let scene2 = |x| {
        let mut w = d2::World2dF64::try_with_config(Vec2::ZERO, Default::default()).unwrap();
        let id = w
            .create_body_f64(DVec2::X * x, d2::BodyDesc2d::default())
            .unwrap();
        w.attach_shape(id, circle()).unwrap();
        (w, id)
    };
    let scene3 = |x| {
        let mut w = d3::World3dF64::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let id = w
            .create_body(d3::BodyDesc3d::dynamic_at(DVec3::X * x))
            .unwrap();
        w.attach_shape(id, sphere()).unwrap();
        (w, id)
    };
    let (mut a, i) = scene2(X);
    let (mut b, j) = scene3(X);
    let capture2 =
        |w: &d2::World2dF64| capture_live_frame_2d_f64(w, DVec2::ZERO, "2d", DT).unwrap();
    let capture3 =
        |w: &d3::World3dF64| capture_live_frame_3d_f64(w, DVec3::ZERO, "3d", DT).unwrap();
    let (mut client2, _) = scene2(baseline(capture2(&a)));
    let (mut client3, _) = scene3(baseline(capture3(&b)));
    let mut enc2 = DeltaEncoder2dF64::new();
    enc2.sync_baseline(&a);
    let mut pose = a.body_transform_f64(i).unwrap();
    pose.p = DVec2::X;
    a.set_body_transform_f64(i, pose).unwrap();
    a.step(DT).unwrap();
    enc2.encode_delta(&a, &mut packet).unwrap();
    capture2(&a).write_binary(Some(&packet), &mut wire).unwrap();
    let delta = dst.decode_binary_into(&wire).unwrap().unwrap();
    DeltaDecoder2dF64::new()
        .apply_delta(&mut client2, delta)
        .unwrap();
    assert_eq!(client2.body_transform_f64(i).unwrap().p, DVec2::X);
    let mut enc3 = DeltaEncoder3dF64::new();
    enc3.sync_baseline(&b);
    b.set_body_transform(j, DVec3::X, d3::Quat::IDENTITY)
        .unwrap();
    b.step(DT).unwrap();
    enc3.encode_delta(&b, &mut packet).unwrap();
    capture3(&b).write_binary(Some(&packet), &mut wire).unwrap();
    let delta = dst.decode_binary_into(&wire).unwrap().unwrap();
    DeltaDecoder3dF64::new()
        .apply_delta(&mut client3, delta)
        .unwrap();
    assert_eq!(client3.body_transform(j).unwrap().p, DVec3::X);
}
