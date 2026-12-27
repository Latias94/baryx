#![forbid(unsafe_code)]
use super::*;
use baryx_3d::{DigestMode, PhysicsError, World3dSnapshot};
use baryx_core::RollbackParticipant;
use baryx_ragdoll::{RagdollMode, RagdollPool3d};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
}

fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

fn target(asset: &RagdollAsset3d, rng: &mut SplitMix64) -> Vec<Transform3> {
    let mut poses: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    poses[5].q = Quat::from_axis_angle(Vec3::X, -0.6 * rng.unit());
    poses
}

#[test]
fn pooled_drive_fall_and_reuse_replay() {
    for seed in 0..3 {
        let mut w = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let origin = drop_pose();
        let start = bind(&asset, origin);
        let mut pool = RagdollPool3d::new(&mut w, asset.clone(), 1, origin).unwrap();
        let ids = pool.instance(0).unwrap().body_ids().to_vec();
        let mut rng = SplitMix64(seed);
        let mut previous = start.clone();
        assert_eq!(
            pool.spawn(&mut w, RagdollMode::Kinematic, &start, &start, DT),
            Ok(0)
        );
        for _ in 0..3 {
            let mut next = previous.clone();
            let dx = Vec3::X * (rng.unit() * DT);
            for bone in &mut next {
                bone.p += dx;
            }
            pool.drive_kinematic(&mut w, 0, &previous, &next, DT)
                .unwrap();
            pool.step(&mut w, DT).unwrap();
            previous = next;
        }
        pool.set_mode(
            &mut w,
            0,
            RagdollMode::ActiveDrive {
                stiffness: 600.,
                damping: 45.,
                max_torque: 160.,
            },
        )
        .unwrap();
        pool.set_active_target(0, &target(&asset, &mut rng))
            .unwrap();
        pool.step(&mut w, DT).unwrap();
        let mut snapshot = World3dSnapshot::default();
        w.capture_snapshot(&mut snapshot);
        let mut snapshot_payload = Vec::new();
        pool.capture_state(&mut snapshot_payload);
        let checkpoint = digest(&w);
        let replay = |w: &mut World3d, pool: &mut RagdollPool3d| {
            let mut rng = SplitMix64(rng.0);
            let mut trace = Vec::new();
            for tick in 0..14 {
                match tick {
                    0..=3 => pool
                        .set_active_target(0, &target(&asset, &mut rng))
                        .unwrap(),
                    4 => pool.set_mode(w, 0, RagdollMode::Dynamic).unwrap(),
                    10 => {
                        pool.park(w, 0).unwrap();
                        assert_eq!(
                            pool.spawn(w, RagdollMode::Dynamic, &start, &start, DT),
                            Ok(0)
                        );
                        assert_eq!(pool.instance(0).unwrap().body_ids(), ids);
                        assert_eq!(w.body_count(), ids.len());
                    }
                    _ => {}
                }
                pool.step(w, DT).unwrap();
                let instance = pool.instance(0).unwrap();
                let mut poses = vec![Transform3::IDENTITY; ids.len()];
                instance
                    .read_world_poses_relative_to(w, origin.p, &mut poses)
                    .unwrap();
                assert_coherent(&asset, &poses, 0.125);
                for (&id, pose) in ids.iter().zip(&poses) {
                    let absolute = w.body_transform(id).unwrap();
                    assert_eq!(pose.p, absolute.p - origin.p);
                    assert_eq!(pose.q, absolute.q);
                }
                assert!(w.events().quarantined.is_empty());
                trace.push((digest(w), poses));
            }
            trace
        };
        let first = replay(&mut w, &mut pool);
        w.restore_snapshot(&snapshot).unwrap();
        pool.restore_state(&snapshot_payload).unwrap();
        assert_eq!(digest(&w), checkpoint);
        assert_eq!(first, replay(&mut w, &mut pool), "seed={seed}");
        // Parking retains the preallocated bodies. Tear down the owned handles explicitly.
        pool.park(&mut w, 0).unwrap();
        for &joint in pool.instance(0).unwrap().joint_ids() {
            w.destroy_joint(joint).unwrap();
        }
        for id in ids {
            w.destroy_body(id).unwrap();
        }
        assert_eq!(w.body_count(), 0);
        assert_eq!(
            pool.spawn(&mut w, RagdollMode::Dynamic, &start, &start, DT),
            Err(PhysicsError::InvalidHandle)
        );
    }
}

#[test]
fn invalid_pose_samples_preserve_live_slot() {
    let mut w = World3d::new();
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let samples = bind(&asset, drop_pose());
    let mut pool = RagdollPool3d::new(&mut w, asset, 1, drop_pose()).unwrap();
    pool.spawn(&mut w, RagdollMode::Kinematic, &samples, &samples, DT)
        .unwrap();
    let mut bad = samples.clone();
    bad.last_mut().unwrap().p.x = f32::NAN;
    let before = digest(&w);
    for (current, dt, error) in [
        (&bad[..], DT, PhysicsError::NonFinite),
        (&samples[1..], DT, PhysicsError::InvalidParameter),
        (&samples[..], 0., PhysicsError::InvalidParameter),
        (&samples[..], -DT, PhysicsError::InvalidParameter),
    ] {
        assert_eq!(
            pool.drive_kinematic(&mut w, 0, &samples, current, dt),
            Err(error)
        );
        assert_eq!(digest(&w), before);
    }
    pool.drive_kinematic(&mut w, 0, &samples, &samples, DT)
        .unwrap();
}

#[cfg(feature = "articulation")]
#[test]
fn articulated_motor_and_impulse_replay() {
    use baryx_ragdoll::{ArticulatedRagdoll3d, RagdollDrive3d};
    let drive = RagdollDrive3d {
        stiffness: 600.,
        damping: 45.,
        max_torque: 170.,
    };
    for seed in 0..3 {
        let mut w = World3d::new();
        let asset = RagdollAsset3d::humanoid_preset().unwrap();
        let mut tree = ArticulatedRagdoll3d::spawn(&mut w, asset.clone(), drop_pose()).unwrap();
        let mut bad = target(&asset, &mut SplitMix64(seed));
        let before = digest(&w);
        assert_eq!(
            tree.set_active_target(&mut w, &bad[1..], drive),
            Err(PhysicsError::InvalidParameter)
        );
        bad.last_mut().unwrap().p.z = f32::NAN;
        assert_eq!(
            tree.set_active_target(&mut w, &bad, drive),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(digest(&w), before);
        let mut snapshot = World3dSnapshot::default();
        let mut trace = Vec::new();
        let mut tree_payload = Vec::new();
        for replay in [false, true] {
            if replay {
                w.restore_snapshot(&snapshot).unwrap();
                tree.restore_state(&tree_payload).unwrap();
            }
            for tick in (if replay { 6 } else { 0 })..16 {
                if !replay && tick == 6 {
                    w.capture_snapshot(&mut snapshot);
                    tree.capture_state(&mut tree_payload);
                }
                let mut rng = SplitMix64(seed * 16 + tick);
                tree.set_active_target(&mut w, &target(&asset, &mut rng), drive)
                    .unwrap();
                let link = tree.link_ids()[rng.next() as usize % tree.link_ids().len()];
                let p = w.articulation_link_pose(link).unwrap().p;
                w.apply_articulation_link_impulse(
                    link,
                    p,
                    Vec3::X * (rng.unit() - 0.5),
                    Vec3::ZERO,
                )
                .unwrap();
                w.step(DT).unwrap();
                let mut poses = vec![Transform3::IDENTITY; tree.link_ids().len()];
                tree.read_world_poses(&w, &mut poses).unwrap();
                assert_coherent(&asset, &poses, 1e-5);
                let frame = (digest(&w), poses);
                if replay {
                    assert_eq!(frame, trace[tick as usize], "seed={seed} tick={tick}");
                } else {
                    trace.push(frame);
                }
            }
        }
        let root = tree.link_ids()[0];
        tree.destroy(&mut w).unwrap();
        assert_eq!(w.body_count(), 0);
        assert_eq!(
            w.apply_articulation_link_impulse(root, Vec3::ZERO, Vec3::X, Vec3::ZERO),
            Err(PhysicsError::InvalidHandle)
        );
    }
}
