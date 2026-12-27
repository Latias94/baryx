use super::*;
use baryx_softbody::{
    SoftBodyAsset3d as Asset, SoftBodyConfig3d as Config, SoftBodyController3d as Soft,
};

fn build_world(scale: Scale) -> (World3d, Soft, usize) {
    let mut w = scene();
    let plane_body = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(
        plane_body,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
        )),
    )
    .unwrap();
    let count = scale.size(48, 256);
    let mut bodies = Vec::with_capacity(count);
    for i in 0..count {
        let shape = match i % 5 {
            0 => cube(Vec3::splat(0.28)),
            1 => sphere(0.28),
            2 => ShapeDesc3d::new(Shape3d::Capsule(
                Capsule3d::try_from_segment(-Vec3::Y * 0.2, Vec3::Y * 0.2, 0.2).unwrap(),
            )),
            3 => ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.22, 0.28).unwrap())),
            _ => ShapeDesc3d::new(Shape3d::TaperedCapsule(
                TaperedCapsule3d::try_vertical(0.16, 0.24, 0.18).unwrap(),
            )),
        };
        let col = (i % 8) as f32;
        let row = ((i / 8) % 8) as f32;
        let layer = (i / 64) as f32;
        let p = Vec3::new((col - 3.5) * 0.9, 0.45 + layer * 0.85, (row - 3.5) * 0.9);
        let mut desc = BodyDesc3d::dynamic_at(p);
        desc.linear_velocity = Vec3::new(((i % 3) as f32 - 1.) * 0.2, 0., 0.);
        bodies.push(add(&mut w, desc, shape).0);
    }
    let joint_pairs = scale.size(12, 48);
    for j in 0..joint_pairs {
        let a = bodies[(2 * j) % count];
        let b = bodies[(2 * j + 1) % count];
        let frame = JointFrame3d {
            local_anchor_a: Vec3::X * 0.45,
            local_anchor_b: -Vec3::X * 0.45,
            ..Default::default()
        };
        let desc = match j % 4 {
            0 => JointDesc3d::spherical(a, b, frame),
            1 => JointDesc3d::revolute(a, b, frame, Some((-0.4, 0.4)), None),
            2 => JointDesc3d::distance(a, b, frame, 0.7, 1.1),
            _ => JointDesc3d::fixed(a, b, frame),
        };
        w.create_joint(desc).unwrap();
    }
    let n = scale.size(7, 11);
    let asset = Asset::cloth_grid(n, n, 0.22, 0.02, 1e-6, 0.001).unwrap();
    let soft = Soft::new(
        asset,
        BodyPose3d::new(Vec3::new(-1., 4.2, -1.), Quat::IDENTITY),
        Config {
            iterations: 2,
            ..Default::default()
        },
    )
    .unwrap();
    (w, soft, count)
}

pub(super) fn codec(scale: Scale) -> ExtensionRecord {
    let (state_a, _state_a_soft, _) = build_world(scale);
    let state_a_digest = digest(&state_a);
    let mut state_a_bytes = Vec::new();
    state_a.encode_binary_state(&mut state_a_bytes).unwrap();
    let (mut src, mut src_soft, bodies) = build_world(scale);
    let warmup_ticks = scale.size(24, 40);
    for _ in 0..warmup_ticks {
        src_soft
            .prepare_step(&mut src, DT, &InlineScheduler)
            .unwrap();
        src.step(DT).unwrap();
    }
    let expected_digest = digest(&src);
    let mut reference_bytes = Vec::new();
    src.encode_binary_state(&mut reference_bytes).unwrap();
    let byte_len = reference_bytes.len();

    let (mut dst, mut dst_soft, _) = build_world(scale);
    // Warm the receiver path before timing samples.
    dst.decode_binary_state(&reference_bytes).unwrap();

    let mut m = Meter::default();
    m.check(state_a_digest != expected_digest);
    let mut scratch = Vec::with_capacity(byte_len);
    let mut encode_secs = 0.0f64;
    let mut decode_secs = 0.0f64;
    let iterations = scale.size(4, 16);
    for i in 0..iterations {
        let (enc_s, dec_s, expected) = m.sample(|| {
            scratch.clear();
            let t0 = Instant::now();
            let expected = if i % 2 == 0 {
                state_a.encode_binary_state(&mut scratch).unwrap();
                state_a_digest
            } else {
                src.encode_binary_state(&mut scratch).unwrap();
                expected_digest
            };
            let enc = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            dst.decode_binary_state(&scratch).unwrap();
            let dec = t1.elapsed().as_secs_f64();
            (enc, dec, expected)
        });
        encode_secs += enc_s;
        decode_secs += dec_s;
        m.check(digest(&dst) == expected);
    }

    // Verify canonical byte-for-byte re-encode equality from restored world.
    let mut reencoded = Vec::with_capacity(byte_len);
    dst.encode_binary_state(&mut reencoded).unwrap();
    let reencode_diff = reencoded
        .iter()
        .zip(&reference_bytes)
        .filter(|(a, b)| a != b)
        .count()
        + reencoded.len().abs_diff(reference_bytes.len());

    // Pair the world frame with the controller checkpoint before resuming the simulation.
    let mut host = Vec::new();
    src_soft.capture_state(&mut host);
    dst_soft.validate_state(&host).unwrap();
    dst_soft.restore_state(&host).unwrap();
    let replay_ticks = scale.size(20, 60);
    let mut replay_mismatches = 0usize;
    for _ in 0..replay_ticks {
        src_soft
            .prepare_step(&mut src, DT, &InlineScheduler)
            .unwrap();
        src.step(DT).unwrap();
        dst_soft
            .prepare_step(&mut dst, DT, &InlineScheduler)
            .unwrap();
        dst.step(DT).unwrap();
        replay_mismatches += usize::from(
            digest(&src) != digest(&dst) || src_soft.state_digest() != dst_soft.state_digest(),
        );
    }

    let total_mib = (byte_len as f64 * iterations as f64) / (1024.0 * 1024.0);
    let encode_mib_s = if encode_secs > 0. {
        total_mib / encode_secs
    } else {
        0.
    };
    let decode_mib_s = if decode_secs > 0. {
        total_mib / decode_secs
    } else {
        0.
    };

    m.finish(
        "E10",
        byte_len > 1024
            && reencode_diff == 0
            && replay_mismatches == 0
            && encode_mib_s > 0.
            && decode_mib_s > 0.,
        vec![
            ("encoded_bytes", byte_len as f64),
            ("encode_mib_s", encode_mib_s),
            ("decode_mib_s", decode_mib_s),
            ("reencode_diff_bytes", reencode_diff as f64),
            ("replay_mismatches", replay_mismatches as f64),
            ("bodies", bodies as f64),
            ("replay_ticks", replay_ticks as f64),
        ],
    )
}
