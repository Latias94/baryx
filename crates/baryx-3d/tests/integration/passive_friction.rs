use baryx_3d::*;

fn legacy_world() -> World3d {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let c = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.create_joint(JointDesc3d::revolute(a, b, Default::default(), None, None))
        .unwrap();
    w.create_joint(JointDesc3d::swing_twist(
        a,
        c,
        Default::default(),
        Default::default(),
    ))
    .unwrap();
    w
}

#[test]
fn zero_friction_v1_fixture() {
    let w = legacy_world();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let fingerprint = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    // Captured before extending the BARYXWLD v1 joint tags.
    assert_eq!(fingerprint, 8883416609976271758);
    assert_eq!(
        digest,
        [
            78, 18, 137, 74, 140, 156, 186, 230, 178, 94, 201, 9, 12, 88, 223, 152, 125, 65, 25,
            127, 105, 133, 161, 147, 18, 228, 157, 8, 188, 41, 180, 26
        ]
    );
}

#[test]
fn passive_friction_wakes_only_on_change_and_roundtrips() {
    let mut world = World3d::new();
    let a = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    let b = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    for kind in [
        JointKind3d::Revolute(Default::default()),
        JointKind3d::SwingTwist(Default::default()),
        JointKind3d::Fixed,
    ] {
        let d = JointDesc3d::new(a, b, Default::default(), kind);
        let id = world.create_joint(d).unwrap();
        if matches!(kind, JointKind3d::Fixed) {
            assert_eq!(
                world.set_joint_max_friction_torque(id, 1.),
                Err(PhysicsError::InvalidParameter)
            );
            break;
        }
        world.set_body_sleeping(b, true).unwrap();
        let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
        for t in [-0., 1e-25] {
            world.set_joint_max_friction_torque(id, t).unwrap();
        }
        for t in [f32::NAN, f32::INFINITY, -1., -1e-25] {
            let err = if t.is_finite() {
                PhysicsError::InvalidParameter
            } else {
                PhysicsError::NonFinite
            };
            assert_eq!(world.set_joint_max_friction_torque(id, t), Err(err));
            assert_eq!(world.create_joint(d.with_max_friction_torque(t)), Err(err));
        }
        assert_eq!(world.is_body_awake(b), Some(false));
        assert_eq!(
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            digest
        );
        world.set_joint_max_friction_torque(id, 1.25).unwrap();
        assert_eq!(world.is_body_awake(b), Some(true));
        let mut bytes = Vec::new();
        world.encode_binary_state(&mut bytes).unwrap();
        let mut decoded = World3d::new();
        decoded.decode_binary_state(&bytes).unwrap();
        let mut copy = Vec::new();
        decoded.encode_binary_state(&mut copy).unwrap();
        assert_eq!(bytes, copy);
        assert_eq!(
            decoded.joint_desc(id).unwrap().kind,
            d.with_max_friction_torque(1.25).kind
        );
        let exact = world.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            decoded.state_digest(DigestMode::ExactInternal).unwrap(),
            exact
        );
        decoded.set_joint_max_friction_torque(id, 1.5).unwrap();
        assert_ne!(
            decoded.state_digest(DigestMode::ExactInternal).unwrap(),
            exact
        );
        world.destroy_joint(id).unwrap();
    }
}
