//! Physical oracles independent of solver rows and stored motor coefficients.
use baryx_3d::{BodyPose3d, Quat, Transform3, Vec3, World3d};
use baryx_core::RollbackParticipant;
#[cfg(feature = "articulation")]
use baryx_ragdoll::{ArticulatedRagdoll3d, PhysicsControlSettings3d, WorldSpaceControl3d};
use baryx_ragdoll::{RagdollAsset3d, RagdollDrive3d, RagdollMode, RagdollPool3d};

const ACTIVE: RagdollMode = RagdollMode::ActiveDrive {
    stiffness: 1600.,
    damping: 90.,
    max_torque: 320.,
};
const STEPS: [f32; 2] = [1. / 60., 1. / 120.];
fn bind(asset: &RagdollAsset3d, origin: BodyPose3d) -> Vec<BodyPose3d> {
    let mut poses = vec![origin; asset.bones().len()];
    asset.write_bind_poses(origin, &mut poses).unwrap();
    poses
}
fn pooled(asset: &RagdollAsset3d, mode: RagdollMode, dt: f32) -> (World3d, RagdollPool3d) {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let origin = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    let poses = bind(asset, origin);
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), 1, origin).unwrap();
    pool.spawn(&mut w, mode, &poses, &poses, dt).unwrap();
    (w, pool)
}
#[cfg(feature = "articulation")]
fn settings(bone_index: usize) -> PhysicsControlSettings3d {
    PhysicsControlSettings3d {
        enabled: true,
        gravity_compensation: 1.,
        world_controls: vec![WorldSpaceControl3d {
            bone_index,
            ..WorldSpaceControl3d::upright_pelvis()
        }],
        bone_controls: vec![],
    }
}
#[cfg(feature = "articulation")]
fn simulation(
    articulated: bool,
    active: bool,
    bone: usize,
    dt: f32,
    frame: Transform3,
    steps: usize,
    push: Vec3,
) -> (Vec<Transform3>, f32, f32, f32) {
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut w = World3d::new();
    w.set_gravity(frame.q.rotate(Vec3::Y * -9.81)).unwrap();
    let origin = BodyPose3d::new(frame.transform_point(Vec3::Y * 0.88), frame.q);
    let poses = bind(&asset, origin);
    let gains = if active {
        RagdollDrive3d {
            stiffness: 1600.,
            damping: 90.,
            max_torque: 320.,
        }
    } else {
        RagdollDrive3d::default()
    };
    let mut controls = settings(bone);
    if !active {
        controls.gravity_compensation = 0.;
    }
    let mut pool = None;
    let mut art = None;
    if articulated {
        let tree = ArticulatedRagdoll3d::spawn_with_control(
            &mut w,
            asset.clone(),
            origin,
            false,
            &[],
            &[],
            controls,
        )
        .unwrap();
        w.apply_articulation_link_impulse(
            tree.link_ids()[bone],
            poses[bone].p,
            frame.q.rotate(push),
            Vec3::ZERO,
        )
        .unwrap();
        art = Some(tree);
    } else {
        let mut p = RagdollPool3d::new(&mut w, asset.clone(), 1, origin).unwrap();
        p.spawn(
            &mut w,
            if active { ACTIVE } else { RagdollMode::Dynamic },
            &poses,
            &poses,
            dt,
        )
        .unwrap();
        p.set_physics_control(0, controls).unwrap();
        p.set_world_control_poses(0, &poses).unwrap();
        w.apply_impulse(
            p.instance(0).unwrap().body_ids()[bone],
            frame.q.rotate(push),
        )
        .unwrap();
        pool = Some(p);
    }
    let mut out = vec![Transform3::IDENTITY; poses.len()];
    let mut max_w = 0f32;
    let mut peak = 0f32;
    let mut energy = 0.;
    let local: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    for _ in 0..steps {
        if let Some(a) = &mut art {
            a.step_control(&mut w, &local, gains, dt).unwrap();
            a.read_world_poses(&w, &mut out).unwrap();
        }
        if let Some(p) = &mut pool {
            p.step(&mut w, dt).unwrap();
            p.instance(0)
                .unwrap()
                .read_world_poses(&w, &mut out)
                .unwrap();
        }
        energy = 0.;
        for (i, m) in asset.mass_properties().iter().enumerate() {
            let (v, omega) = if let Some(a) = &art {
                let id = a.link_ids()[i];
                let twist = w.articulation_link_velocity(id).unwrap();
                let pivot = w.articulation_link_pose(id).unwrap().p;
                (
                    twist.linear
                        + twist
                            .angular
                            .cross(out[i].transform_point(m.center) - pivot),
                    twist.angular,
                )
            } else {
                w.body_velocity(pool.as_ref().unwrap().instance(0).unwrap().body_ids()[i])
                    .unwrap()
            };
            max_w = baryx_foundation::math::max_f32(max_w, omega.length());
            let local_w = out[i].q.inv_rotate(omega);
            energy +=
                0.5 * (m.mass * v.length_squared() + local_w.dot(m.inertia.mul_vec3(local_w)));
        }
        peak = baryx_foundation::math::max_f32(peak, energy);
    }
    (out, max_w, energy, peak)
}
#[cfg(feature = "articulation")]
#[test]
fn world_space_control_default_60hz_and_chest_monotonic_settling() {
    for dt in STEPS {
        for bone in [0, 2] {
            for art in [false, true] {
                for active in [true, false] {
                    let (out, max_w, energy, peak) = simulation(
                        art,
                        active,
                        bone,
                        dt,
                        Transform3::IDENTITY,
                        (2. / dt) as usize,
                        Vec3::Y * 4.,
                    );
                    let y = out[0].p.y;
                    assert!(
                        y > 0.78
                            && out[bone].q.rotate(Vec3::Y).y > 0.95
                            && max_w < 8.
                            && energy < 0.05
                            && energy < peak,
                        "{dt} art={art} active={active} bone={bone} y={y} w={max_w} ke={energy} peak={peak}"
                    );
                }
            }
        }
    }
}
#[cfg(feature = "articulation")]
#[test]
fn se3_rigid_frame_invariance_arbitrary_137deg_pose() {
    let frame = Transform3 {
        p: Vec3::new(13.7, -4.2, 8.9),
        q: Quat::from_axis_angle(
            Vec3::new(0.42, -0.71, 0.56).normalize_or_zero(),
            137f32.to_radians(),
        ),
    };
    for art in [false, true] {
        let run = |f| simulation(art, true, 2, STEPS[0], f, 30, Vec3::new(2., -4., 3.)).0;
        for (i, (a, b)) in run(Transform3::IDENTITY)
            .into_iter()
            .zip(run(frame))
            .enumerate()
        {
            let error = (frame * a).inv_mul(b);
            let q = error.q;
            let angle =
                2. * baryx_foundation::math::atan2(Vec3::new(q.x, q.y, q.z).length(), q.w.abs());
            assert!(
                error.p.length() < 1e-3 && angle < 1e-3,
                "art={art} bone={i} error={error:?} angle={angle}"
            );
        }
    }
}

use baryx_3d::{DigestMode, Shape3d, Sphere3d, World3dSnapshot};
use baryx_ragdoll::{RagdollBoneDesc3d, RagdollJointDesc3d, RagdollJointLimits3d};
use core::f32::consts::PI;

fn pair(rest: Quat, limits: RagdollJointLimits3d) -> RagdollAsset3d {
    let root = RagdollBoneDesc3d {
        parent: None,
        bind_pose: Transform3::IDENTITY,
        shape: Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()),
        shape_local_pose: Transform3::IDENTITY,
        density: 1000.,
        material: Default::default(),
        joint: None,
    };
    let frame = Transform3 {
        p: Vec3::ZERO,
        q: rest,
    };
    let child = RagdollBoneDesc3d {
        parent: Some(0),
        bind_pose: frame,
        joint: Some(RagdollJointDesc3d {
            max_friction_torque: 0.0,
            parent_frame: frame,
            child_frame: Transform3::IDENTITY,
            limits,
            drive: RagdollDrive3d {
                stiffness: 1600.,
                damping: 90.,
                max_torque: 100.,
            },
        }),
        ..root.clone()
    };
    RagdollAsset3d::new(vec![root, child], &[]).unwrap()
}

#[test]
fn motor_stiffness_damping_dt_and_partial_invariance() {
    let human = RagdollAsset3d::humanoid_preset().unwrap();
    for dt in STEPS {
        for (parent, child, axis) in [(4, 5, Vec3::X), (1, 2, Vec3::Y), (1, 2, Vec3::Z)] {
            let (mut w, mut p) = pooled(
                &human,
                if child == 2 {
                    RagdollMode::Kinematic
                } else {
                    ACTIVE
                },
                dt,
            );
            if child == 2 {
                p.set_subtree_mode(&mut w, 0, 2, ACTIVE).unwrap();
            }
            let ids = p.instance(0).unwrap().body_ids().to_vec();
            let torque = 32.;
            for _ in 0..(1.0 / dt) as usize {
                let tau = w.body_transform(ids[parent]).unwrap().q.rotate(axis) * torque;
                if child == 5 {
                    w.apply_torque(ids[parent], -tau).unwrap();
                }
                w.apply_torque(ids[child], tau).unwrap();
                p.step(&mut w, dt).unwrap();
            }
            let q = w
                .body_transform(ids[parent])
                .unwrap()
                .q
                .inv_mul(w.body_transform(ids[child]).unwrap().q);
            let expected = torque / 1600.;
            let angle = q.twist_angle(axis);
            assert!(
                (angle - expected).abs() < 0.05 * expected,
                "{dt} {parent}->{child} {axis:?} angle={angle} expected={expected}"
            );
        }
        let free = pair(
            Quat::IDENTITY,
            RagdollJointLimits3d::SwingTwist {
                swing: PI,
                twist: (-PI, PI),
            },
        );
        for hit in [false, true] {
            let (mut w, mut p) = pooled(&free, RagdollMode::Kinematic, dt);
            p.set_subtree_mode(
                &mut w,
                0,
                1,
                RagdollMode::ActiveDrive {
                    stiffness: if hit { 1600. } else { 0. },
                    damping: if hit { 1. } else { 0.5 },
                    max_torque: 90.,
                },
            )
            .unwrap();
            let id = p.instance(0).unwrap().body_ids()[1];
            if hit {
                w.set_body_angular_velocity(id, Vec3::X * 10.).unwrap();
                p.apply_hit_reaction(&mut w, 0, 1, Vec3::ZERO, 1., 1.)
                    .unwrap();
            }
            for _ in 0..if hit { 1 } else { (0.4 / dt) as usize } {
                w.apply_torque(id, Vec3::X * 5.).unwrap();
                p.step(&mut w, dt).unwrap();
            }
            let omega = w.body_velocity(id).unwrap().1.x;
            assert!((omega - 10.).abs() < 0.5, "{dt} {hit} w={omega}");
        }
    }
}
#[test]
fn kinematic_to_dynamic_and_partial_subtree_preserves_momentum() {
    let human = RagdollAsset3d::humanoid_preset().unwrap();
    let mut bones = human.bones().to_vec();
    for b in &mut bones {
        b.shape_local_pose.p = Vec3::new(0.052, -0.031, 0.013);
    }
    let asset = RagdollAsset3d::new(bones, human.disabled_pairs()).unwrap();
    for dt in STEPS {
        let (mut w, mut pool) = pooled(&asset, RagdollMode::Kinematic, dt);
        let v = Vec3::X * 6.;
        let omega = Vec3::Z * 8.;
        let mut poses = bind(&asset, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY));
        for pose in &mut poses {
            pose.p += v * dt;
            pose.q = Quat::from_axis_angle(Vec3::Z, 8. * dt);
        }
        pool.drive_kinematic_to(&mut w, 0, &poses, dt).unwrap();
        pool.step(&mut w, dt).unwrap();
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let mut snap_payload = Vec::new();
        pool.capture_state(&mut snap_payload);
        let mut wire = Vec::new();
        w.encode_binary_state(&mut wire).unwrap();
        let mut wire_payload = Vec::new();
        pool.capture_state(&mut wire_payload);
        for partial in [false, true] {
            for mode in [RagdollMode::Dynamic, ACTIVE] {
                if mode == ACTIVE {
                    w.decode_binary_state(&wire).unwrap();
                    pool.restore_state(&wire_payload).unwrap();
                } else {
                    w.restore_snapshot(&snap).unwrap();
                    pool.restore_state(&snap_payload).unwrap();
                }
                if partial {
                    pool.set_subtree_mode(&mut w, 0, 4, mode).unwrap();
                } else {
                    pool.set_mode(&mut w, 0, mode).unwrap();
                }
                for (i, &id) in pool.instance(0).unwrap().body_ids().iter().enumerate() {
                    let (lin, ang) = w.body_velocity(id).unwrap();
                    if partial && i != 4 && i != 5 {
                        assert_eq!((lin, ang), (Vec3::ZERO, Vec3::ZERO));
                        continue;
                    }
                    let expected =
                        v + omega.cross(poses[i].q.rotate(asset.mass_properties()[i].center));
                    assert!(
                        (lin - expected).length() < 1e-2 && (ang - omega).length() < 1e-2,
                        "bone {i} {lin:?} {ang:?}"
                    );
                }
            }
        }
        w.restore_snapshot(&snap).unwrap();
        pool.restore_state(&snap_payload).unwrap();
        pool.step(&mut w, dt).unwrap();
        pool.set_mode(&mut w, 0, RagdollMode::Dynamic).unwrap();
        assert_eq!(
            w.body_velocity(pool.instance(0).unwrap().body_ids()[4])
                .unwrap(),
            (Vec3::ZERO, Vec3::ZERO)
        );
    }
}

#[test]
fn non_axis_aligned_rest_pose_180deg_swing_singularity_and_teleport_zero_spike() {
    let rest = Quat::from_axis_angle(
        Vec3::new(1., 2., -1.).normalize_or_zero(),
        42f32.to_radians(),
    );
    let dt = STEPS[0];
    for locked in [Vec3::Y, Vec3::Z] {
        let (plane_cone, normal_cone, free) = if locked == Vec3::Y {
            (0., PI, Vec3::Z)
        } else {
            (PI, 0., Vec3::Y)
        };
        let asset = pair(
            rest,
            RagdollJointLimits3d::EllipticalSwingTwist {
                plane_cone,
                normal_cone,
                twist: (-0.1, 0.1),
            },
        );
        for degrees in [0f32, 120., 175., 179.5, 179.95] {
            let (mut w, mut pool) = pooled(&asset, RagdollMode::Kinematic, dt);
            pool.set_subtree_mode(&mut w, 0, 1, RagdollMode::Dynamic)
                .unwrap();
            let id = pool.instance(0).unwrap().body_ids()[1];
            let swing = Quat::from_axis_angle(free, degrees.to_radians());
            let q = if degrees > 179.9 {
                swing * Quat::from_axis_angle(Vec3::X, 1.2)
            } else {
                Quat::from_xyzw(
                    0.,
                    swing.y + locked.y * 0.002,
                    swing.z + locked.z * 0.002,
                    swing.w,
                )
                .normalize()
            };
            w.set_body_transform(id, Vec3::ZERO, rest * q).unwrap();
            pool.step(&mut w, dt).unwrap();
            let omega = w.body_velocity(id).unwrap().1;
            assert!(omega.length() < 5., "{degrees} {locked:?} {omega:?}");
            if degrees > 179.9 {
                assert!(omega.length() < 0.01, "{omega:?}");
            } else {
                let after = rest.inv_mul(w.body_transform(id).unwrap().q);
                let residual = after * Quat::from_axis_angle(Vec3::X, -after.twist_angle(Vec3::X));
                assert!(
                    Vec3::new(residual.x, residual.y, residual.z)
                        .dot(locked)
                        .abs()
                        < 0.002,
                    "{degrees} {residual:?}"
                );
            }
        }
    }
    let asset = pair(
        Quat::IDENTITY,
        RagdollJointLimits3d::Revolute {
            angle: (-2.45, 0.12),
        },
    );
    let (mut w, mut p) = pooled(&asset, RagdollMode::Kinematic, dt);
    p.set_subtree_mode(&mut w, 0, 1, ACTIVE).unwrap();
    let id = p.instance(0).unwrap().body_ids()[1];
    w.set_body_transform(id, Vec3::ZERO, Quat::from_axis_angle(Vec3::X, 0.90))
        .unwrap();
    let goal = Transform3 {
        q: Quat::from_axis_angle(Vec3::X, -2.45),
        p: Vec3::ZERO,
    };
    p.set_active_target(0, &[Transform3::IDENTITY, goal])
        .unwrap();
    let mut angle = 0.9;
    let mut crossed = false;
    for _ in 0..40 {
        p.step(&mut w, dt).unwrap();
        angle = w.body_transform(id).unwrap().q.twist_angle(Vec3::X);
        assert!(angle < 0.9);
        crossed |= angle.abs() < 0.5;
    }
    assert!(crossed && angle < -2.35, "elbow {angle}");
    p.set_mode(&mut w, 0, ACTIVE).unwrap();
    w.apply_torque(id, Vec3::X * 50.).unwrap();
    p.step(&mut w, dt).unwrap();
    let poses: Vec<_> = p
        .instance(0)
        .unwrap()
        .body_ids()
        .iter()
        .map(|&body| w.body_transform(body).unwrap())
        .collect();
    p.activate(&mut w, 0, ACTIVE, &poses, &poses, dt).unwrap();
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    p.reset_warm_start(&mut w, 0).unwrap();
    assert_eq!(digest, w.state_digest(DigestMode::ExactInternal).unwrap());
    for &body in p.instance(0).unwrap().body_ids() {
        assert_eq!(w.body_velocity(body).unwrap(), (Vec3::ZERO, Vec3::ZERO));
    }
}
#[cfg(feature = "articulation")]
#[test]
fn articulated_bone_space_ik_hit_droop_and_destroy_no_leak() {
    use baryx_3d::{IkSettings3d, IkTarget3d};
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let mut w = World3d::new();
    let origin = BodyPose3d::new(Vec3::Y * 2., Quat::from_axis_angle(Vec3::X, 1.1));
    let mut art = ArticulatedRagdoll3d::spawn_with_control(
        &mut w,
        asset.clone(),
        origin,
        false,
        &[],
        &[],
        settings(0),
    )
    .unwrap();
    let poses = bind(&asset, origin);
    let mut output = vec![Transform3::IDENTITY; poses.len()];
    #[cfg(feature = "f64-world")]
    {
        use baryx_3d::{DVec3, World3dF64};
        let mut far = World3dF64::new();
        let offset = DVec3::new(1e8 + 0.137, -1e8 + 0.012, 1e8);
        let mut tree = ArticulatedRagdoll3d::spawn(
            &mut far,
            asset.clone(),
            BodyPose3d::new(offset, Quat::IDENTITY),
        )
        .unwrap();
        let target = IkTarget3d::position(5, Vec3::ZERO, asset.bind_poses()[5].p);
        let result = tree
            .solve_ik_relative_to(&far, offset, target, IkSettings3d::default(), &mut output)
            .unwrap();
        assert!(result.position_error < 1e-5 && output[0].p.length() < 1e-5);
    }
    for i in [4, 5] {
        let point = Vec3::new(0.02, -0.08, 0.01);
        let joint = asset.bones()[i].joint.unwrap();
        let pivot = poses[i].p + poses[i].q.rotate(joint.child_frame.p);
        let q = poses[i].q * Quat::from_axis_angle(Vec3::X, -0.24);
        let target = pivot + q.rotate(point - joint.child_frame.p);
        art.solve_ik(
            &w,
            IkTarget3d::pose(i, point, target, q),
            IkSettings3d {
                max_iterations: 64,
                ..Default::default()
            },
            &mut output,
        )
        .unwrap();
        let mut fk = poses.clone();
        asset
            .local_to_world_poses(
                BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
                &output,
                &mut fk,
            )
            .unwrap();
        let actual = fk[i].p + fk[i].q.rotate(point);
        assert!(
            (actual - target).length() < 0.01 && fk[i].q.dot(q).abs() > 0.9999,
            "{i} {actual:?} vs {target:?}"
        );
    }
    let local: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    art.apply_hit_reaction(&mut w, 4, Vec3::ZERO, 1., 4.)
        .unwrap();
    for _ in 0..20 {
        art.step_control(
            &mut w,
            &local,
            RagdollDrive3d {
                stiffness: 100.,
                damping: 3.,
                max_torque: 90.,
            },
            STEPS[0],
        )
        .unwrap();
    }
    art.read_world_poses(&w, &mut output).unwrap();
    assert!(
        output[5].p.y + 0.02 < output[7].p.y,
        "{:?} {:?}",
        output[5],
        output[7]
    );
    art.destroy(&mut w).unwrap();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut sleeper = ArticulatedRagdoll3d::spawn(
        &mut w,
        asset.clone(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
    )
    .unwrap();
    let gains = RagdollDrive3d {
        stiffness: 100.,
        damping: 3.,
        max_torque: 90.,
    };
    for _ in 0..90 {
        sleeper
            .step_control(&mut w, &local, gains, STEPS[0])
            .unwrap();
    }
    assert_eq!(w.is_articulation_sleeping(sleeper.id()), Some(true));
    sleeper
        .prepare_control(&mut w, &local, gains, STEPS[0])
        .unwrap();
    assert_eq!(w.is_articulation_sleeping(sleeper.id()), Some(true));
    sleeper.destroy(&mut w).unwrap();
    let mut bytes = Vec::new();
    let mut size = None;
    let mut snapshot = World3dSnapshot::default();
    for _ in 0..300 {
        let tree = ArticulatedRagdoll3d::spawn(&mut w, asset.clone(), origin).unwrap();
        tree.destroy(&mut w).unwrap();
        bytes.clear();
        w.encode_binary_state(&mut bytes).unwrap();
        w.capture_snapshot(&mut snapshot);
        let now = (snapshot.estimated_tier1_bytes(), bytes.len());
        assert_eq!(*size.get_or_insert(now), now);
    }
}
