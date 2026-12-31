use super::*;
use baryx_3d::{DigestMode, JointFrame3d, World3dSnapshot};
use baryx_core::RollbackParticipant;
use baryx_ragdoll::{
    AdditionalJointDesc3d, RagdollJointLimits3d, RagdollMode, RagdollPool3d, SkeletonMapper,
    StabilizeParams,
};
use core::f32::consts::PI;

const ACTIVE: RagdollMode = RagdollMode::ActiveDrive {
    stiffness: 260.,
    damping: 36.,
    max_torque: 80.,
};
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

#[test]
fn four_hundred_to_one_humanoid_preserves_mass_and_energy_after_reuse() {
    let preset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut bones = preset.bones().to_vec();
    for (i, mass) in [(2, 20.), (4, 0.05), (6, 0.05)] {
        bones[i].density *= mass / preset.mass_properties()[i].mass;
    }
    let raw = RagdollAsset3d::new(bones, preset.disabled_pairs()).unwrap();
    assert!((raw.mass_properties()[2].mass / raw.mass_properties()[4].mass - 400.).abs() < 0.001);
    let total: f32 = raw.mass_properties().iter().map(|m| m.mass).sum();
    let asset = raw.stabilized(Default::default()).unwrap();
    let stable_total: f32 = asset.mass_properties().iter().map(|m| m.mass).sum();
    assert!((stable_total - total).abs() < total * 1e-5);
    for (bone, props) in asset.bones().iter().zip(asset.mass_properties()).skip(1) {
        let ratio = props.mass / asset.mass_properties()[bone.parent.unwrap()].mass;
        assert!((0.79999..=1.20001).contains(&ratio));
    }
    let mut w = World3d::new();
    floor(&mut w);
    let poses = bind(&asset, drop_pose());
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), 1, drop_pose()).unwrap();
    let ids = pool.instance(0).unwrap().body_ids().to_vec();
    for cycle in 0..2 {
        if cycle == 1 {
            pool.park(&mut w, 0).unwrap();
        }
        pool.activate(&mut w, 0, RagdollMode::Dynamic, &poses, &poses, DT)
            .unwrap();
        for mode in [
            RagdollMode::Dynamic,
            RagdollMode::Kinematic,
            ACTIVE,
            RagdollMode::Dynamic,
        ] {
            pool.set_mode(&mut w, 0, mode).unwrap();
            if mode == RagdollMode::Kinematic {
                continue;
            }
            for (&id, m) in ids.iter().zip(asset.mass_properties()) {
                let pose = w.body_transform(id).unwrap();
                assert_eq!(
                    w.inverse_mass_at_point(id, pose.p + pose.q.rotate(m.center), Vec3::X),
                    Some(m.inv_mass)
                );
            }
        }
        let mut landed = false;
        for _ in 0..180 {
            w.step(DT).unwrap();
            landed |= !w.events().contacts.is_empty();
            assert!(w.events().quarantined.is_empty());
            let mut kinetic = 0.;
            for (&id, m) in ids.iter().zip(asset.mass_properties()) {
                let (v, omega) = w.body_velocity(id).unwrap();
                let spin = w.body_transform(id).unwrap().q.inv_rotate(omega);
                kinetic += 0.5 * (m.mass * v.dot(v) + spin.dot(m.inertia.mul_vec3(spin)));
            }
            assert!(kinetic < total * 9.81 * 3.0, "kinetic energy {kinetic}");
        }
        assert!(landed);
    }
}

#[test]
fn principal_floor_preserves_tilt_and_does_not_scale_the_largest_axis() {
    let mut bones = RagdollAsset3d::humanoid_preset().unwrap().bones()[..2].to_vec();
    let rot = Quat::from_axis_angle(Vec3::Z, 0.4);
    bones[0].shape_local_pose.q = rot;
    bones[0].shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.3, 0.03, 0.03)).unwrap());
    bones[1].shape = Shape3d::Box(Box3d::try_new(Vec3::splat(0.4)).unwrap());
    let raw = RagdollAsset3d::new(bones, &[]).unwrap();
    let stable = raw.stabilized(Default::default()).unwrap();
    let a = raw.mass_properties()[0];
    let b = stable.mass_properties()[0];
    for (axis, scale) in [(Vec3::X, 2.), (Vec3::Y, 1.), (Vec3::Z, 1.)] {
        let v = rot.rotate(axis);
        let expected = a.inertia.mul_vec3(v) * (scale * b.mass / a.mass);
        assert!((b.inertia.mul_vec3(v) - expected).length() < 1e-5 * expected.length());
    }
    assert!(
        raw.stabilized(StabilizeParams {
            min_mass_ratio: f32::NAN,
            ..Default::default()
        })
        .is_err()
    );
}

#[test]
fn local_to_world_inverts_readback_and_maps_sparse_render_bones() {
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut poses = bind(&asset, drop_pose());
    poses[5].q = poses[5].q * Quat::from_axis_angle(Vec3::X, -0.42);
    let mut w = World3d::new();
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), 1, drop_pose()).unwrap();
    pool.spawn(&mut w, RagdollMode::Kinematic, &poses, &poses, DT)
        .unwrap();
    let mut local = vec![Transform3::IDENTITY; 14];
    let origin = Vec3::new(1., 2., 3.);
    pool.instance(0)
        .unwrap()
        .read_local_bone_poses_relative_to(&w, origin, &mut local)
        .unwrap();
    let mut out = vec![drop_pose(); 14];
    asset
        .local_to_world_poses(BodyPose3d::new(origin, Quat::IDENTITY), &local, &mut out)
        .unwrap();
    for (a, b) in out.iter().zip(&poses) {
        assert!((a.p - b.p).length() < 1e-5 && a.q.dot(b.q).abs() > 1. - 1e-5);
    }
    let mut render = vec![Transform3::IDENTITY; 60];
    let indices: Vec<_> = (0..14).map(|i| i * 4).collect();
    let mapper = SkeletonMapper::new(&asset, &render, &indices).unwrap();
    let mut physics = asset.bind_poses().to_vec();
    render[20] = local[5];
    render[21] = local[1];
    let expected = render.clone();
    mapper.render_to_physics(&render, &mut physics).unwrap();
    render[20] = Transform3::IDENTITY;
    mapper.physics_to_render(&physics, &mut render).unwrap();
    for (a, b) in render.iter().zip(expected) {
        assert!((a.p - b.p).length() < 1e-5 && a.q.dot(b.q).abs() > 1. - 1e-5);
    }
}

#[test]
fn shoulder_brace_reset_snapshot_and_binary_replay() {
    let raw = RagdollAsset3d::humanoid_preset().unwrap();
    let pivot = raw.bind_poses()[2].p;
    let brace = AdditionalJointDesc3d {
        max_friction_torque: 0.0,
        bone_a: 4,
        bone_b: 6,
        frame: JointFrame3d {
            local_anchor_a: pivot - raw.bind_poses()[4].p,
            local_anchor_b: pivot - raw.bind_poses()[6].p,
            ..Default::default()
        },
        limits: RagdollJointLimits3d::SwingTwist {
            swing: PI,
            twist: (-PI, PI),
        },
    };
    let asset = raw
        .with_additional_joints(&[brace])
        .unwrap()
        .stabilized(Default::default())
        .unwrap();
    let mut w = World3d::new();
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), 1, drop_pose()).unwrap();
    let poses = bind(&asset, drop_pose());
    pool.spawn(&mut w, ACTIVE, &poses, &poses, DT).unwrap();
    let ids = pool.instance(0).unwrap().body_ids().to_vec();
    let joints = pool.instance(0).unwrap().joint_ids().to_vec();
    assert_eq!(joints.len(), 14);
    w.apply_impulse(ids[4], Vec3::Y * 2.).unwrap();
    pool.step(&mut w, DT).unwrap();
    let before = digest(&w);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    pool.capture_state(&mut snap_payload);
    pool.reset_warm_start(&mut w, 0).unwrap();
    let cleared = digest(&w);
    assert_ne!(before, cleared);
    w.restore_snapshot(&snap).unwrap();
    pool.restore_state(&snap_payload).unwrap();
    for joint in joints {
        w.reset_joint_warm_start(joint).unwrap();
    }
    assert_eq!(digest(&w), cleared);
    let prev: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    let mut curr = prev.clone();
    curr[5].q = Quat::from_axis_angle(Vec3::X, -0.07);
    pool.set_active_target_with_velocity(0, &prev, &curr, DT)
        .unwrap();
    w.capture_snapshot(&mut snap);
    let mut snap_payload = Vec::new();
    pool.capture_state(&mut snap_payload);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut bytes_payload = Vec::new();
    pool.capture_state(&mut bytes_payload);
    let advance = |w: &mut World3d, pool: &mut RagdollPool3d| {
        for _ in 0..12 {
            pool.step(w, DT).unwrap();
        }
        let mut poses = vec![Transform3::IDENTITY; 14];
        pool.instance(0)
            .unwrap()
            .read_world_poses(w, &mut poses)
            .unwrap();
        assert!(
            (poses[4].transform_point(brace.frame.local_anchor_a)
                - poses[6].transform_point(brace.frame.local_anchor_b))
            .length()
                < 0.002
        );
        digest(w)
    };
    let expected = advance(&mut w, &mut pool);
    pool.set_active_target(0, &prev).unwrap();
    w.restore_snapshot(&snap).unwrap();
    pool.restore_state(&snap_payload).unwrap();
    assert_eq!(advance(&mut w, &mut pool), expected);
    w.decode_binary_state(&bytes).unwrap();
    pool.restore_state(&bytes_payload).unwrap();
    let mut reencoded = Vec::new();
    w.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
    assert_eq!(advance(&mut w, &mut pool), expected);
}

#[cfg(feature = "std")]
#[test]
fn participant_restores_complete_gain_sets() {
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let poses = bind(&asset, drop_pose());
    let mut w = World3d::new();
    let mut pool = RagdollPool3d::new(&mut w, asset, 1, drop_pose()).unwrap();
    pool.spawn(&mut w, ACTIVE, &poses, &poses, DT).unwrap();
    let mut a = World3dSnapshot::default();
    w.capture_snapshot(&mut a);
    let mut a_payload = Vec::new();
    pool.capture_state(&mut a_payload);
    let other = RagdollMode::ActiveDrive {
        stiffness: 100.,
        damping: 5.,
        max_torque: 60.,
    };
    pool.set_mode(&mut w, 0, other).unwrap();
    let mut b = World3dSnapshot::default();
    w.capture_snapshot(&mut b);
    let mut b_payload = Vec::new();
    pool.capture_state(&mut b_payload);
    for _ in 0..128 {
        w.restore_snapshot(&a).unwrap();
        pool.restore_state(&a_payload).unwrap();
        assert_eq!(pool.instance(0).unwrap().mode(), ACTIVE);
        w.restore_snapshot(&b).unwrap();
        pool.restore_state(&b_payload).unwrap();
        assert_eq!(pool.instance(0).unwrap().mode(), other);
    }
}
