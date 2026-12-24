use super::*;
use baryx_3d::{InlineScheduler, Sphere3d};
use baryx_ragdoll::{
    RagdollBoneDesc3d, RagdollDrive3d, RagdollJointDesc3d,
    RagdollJointLimits3d::{self, Revolute, SwingTwist},
    RagdollMode, RagdollPool3d,
};
use core::f32::consts::PI;

const ACTIVE: RagdollMode = RagdollMode::ActiveDrive {
    stiffness: 120.0,
    damping: 15.0,
    max_torque: 80.0,
};

fn pair(limits: RagdollJointLimits3d, rotation: Quat) -> RagdollAsset3d {
    // Concentric, mutually filtered spheres isolate the angular response.
    let root = RagdollBoneDesc3d {
        parent: None,
        bind_pose: Transform3::IDENTITY,
        shape: Shape3d::Sphere(Sphere3d::try_new(0.2).unwrap()),
        shape_local_pose: Transform3::IDENTITY,
        density: 1000.0,
        material: Default::default(),
        joint: None,
    };
    let child = RagdollBoneDesc3d {
        parent: Some(0),
        bind_pose: Transform3 {
            q: rotation,
            ..Transform3::IDENTITY
        },
        joint: Some(RagdollJointDesc3d {
            parent_frame: Transform3::IDENTITY,
            child_frame: Transform3::IDENTITY,
            limits,
            drive: RagdollDrive3d {
                stiffness: 120.0,
                damping: 15.0,
                max_torque: 80.0,
            },
        }),
        ..root.clone()
    };
    RagdollAsset3d::new(vec![root, child], &[]).unwrap()
}

fn start(asset: RagdollAsset3d, mode: RagdollMode) -> (World3d, RagdollPool3d) {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let origin = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
    let poses = bind(&asset, origin);
    let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin).unwrap();
    pool.spawn(&mut world, mode, &poses, &poses, DT).unwrap();
    (world, pool)
}

fn half_turn() -> Quat {
    Quat::from_xyzw(-1.0, 0.0, 0.0, 0.0)
}

fn target(q: Quat) -> [Transform3; 2] {
    [
        Transform3::IDENTITY,
        Transform3 {
            q,
            ..Transform3::IDENTITY
        },
    ]
}

fn track(asset: RagdollAsset3d, q: Quat) -> Quat {
    let (mut world, mut pool) = start(asset, ACTIVE);
    pool.set_active_target(0, &target(q)).unwrap();
    for _ in 0..180 {
        pool.step(&mut world, DT).unwrap();
    }
    let mut poses = [Transform3::IDENTITY; 2];
    pool.instance(0)
        .unwrap()
        .read_local_bone_poses(&world, &mut poses)
        .unwrap();
    poses[1].q
}

#[test]
fn hinge_projects_half_turn_and_nearest_wrapped_stop() {
    let limits = Revolute { angle: (-PI, 0.0) };
    let exact = track(pair(limits, half_turn()), half_turn());
    assert!(exact.x.abs() > 0.9999, "{exact:?}");
    let driven = track(pair(limits, Quat::IDENTITY), half_turn());
    assert!(driven.x.abs() > 0.9999, "{driven:?}");
    let wrapped = track(
        pair(Revolute { angle: (-3.0, 0.0) }, Quat::IDENTITY),
        Quat::from_axis_angle(Vec3::X, -3.15),
    );
    assert!(
        (wrapped.twist_angle(Vec3::X) + 3.0).abs() < 0.01,
        "{wrapped:?}"
    );
}

fn hinges(angle: (f32, f32)) -> [RagdollJointLimits3d; 3] {
    [
        Revolute { angle },
        SwingTwist {
            swing: 0.0,
            twist: angle,
        },
        SwingTwist {
            swing: 1e-30,
            twist: angle,
        },
    ]
}

#[test]
fn wide_hinge_drive_traverses_the_admissible_arc() {
    for limits in hinges((-2.5, 2.5)) {
        let initial = Quat::from_axis_angle(Vec3::X, -2.0);
        let result = track(pair(limits, initial), Quat::from_axis_angle(Vec3::X, 2.0));
        assert!(
            (result.twist_angle(Vec3::X) - 2.0).abs() < 0.01,
            "{limits:?} {result:?}"
        );
    }
}

#[cfg(feature = "articulation")]
#[test]
fn articulated_half_turn_and_wrapped_targets_use_revolute_coordinates() {
    use baryx_ragdoll::ArticulatedRagdoll3d;
    for (angle, initial, goal, expected) in [
        ((-PI, 0.0), half_turn(), half_turn(), -PI),
        ((-PI, 0.0), Quat::IDENTITY, half_turn(), -PI),
        (
            (-3.0, 0.0),
            Quat::IDENTITY,
            Quat::from_axis_angle(Vec3::X, -3.15),
            -3.0,
        ),
    ] {
        for limits in hinges(angle) {
            let mut world = World3d::new();
            world.set_gravity(Vec3::ZERO).unwrap();
            let asset = pair(limits, initial);
            let gains = asset.bones()[1].joint.unwrap().drive;
            let tree = ArticulatedRagdoll3d::spawn(&mut world, asset, drop_pose()).unwrap();
            let child = tree.link_ids()[1];
            let state = world.articulation_joint_state(child).unwrap();
            assert_eq!(
                state.position,
                if initial == half_turn() { -PI } else { 0.0 }
            );
            tree.set_active_target(&mut world, &target(goal), gains)
                .unwrap();
            for _ in 0..180 {
                world.step(DT).unwrap();
            }
            let final_angle = world.articulation_joint_state(child).unwrap().position;
            assert!(
                (final_angle - expected).abs() < 0.01,
                "{limits:?} {final_angle}"
            );
        }
    }
}

#[test]
fn passive_swing_overhang_does_not_wake_sleeping_pair() {
    let asset = pair(
        SwingTwist {
            swing: 0.2,
            twist: (-1.0, 1.0),
        },
        Quat::IDENTITY,
    );
    let (mut world, mut pool) = start(asset, RagdollMode::Dynamic);
    let child = pool.instance(0).unwrap().body_ids()[1];
    world
        .set_body_transform(child, Vec3::ZERO, Quat::from_axis_angle(Vec3::Y, 0.2001))
        .unwrap();
    // Let the native rows settle without running the external cone correction.
    for _ in 0..120 {
        world
            .step_with_filter(DT, &InlineScheduler, pool.collision_filter())
            .unwrap();
    }
    assert_eq!(world.awake_dynamic_body_count(), 0);
    for _ in 0..120 {
        pool.step(&mut world, DT).unwrap();
        assert_eq!(world.awake_dynamic_body_count(), 0);
    }
    world.wake_body(child).unwrap();
    pool.prepare_step(&mut world, DT).unwrap();
    assert!(world.body_velocity(child).unwrap().1.y < 0.0);
}

#[test]
fn finite_huge_damping_torque_is_capped_before_squaring() {
    let asset = pair(Revolute { angle: (-1.0, 1.0) }, Quat::IDENTITY);
    let inertia = asset.bones()[0]
        .shape
        .try_mass_properties(1000.0)
        .unwrap()
        .inertia
        .xx;
    let (mut world, mut pool) = start(asset, ACTIVE);
    let ids = pool.instance(0).unwrap().body_ids();
    let (parent, child) = (ids[0], ids[1]);
    world
        .set_body_angular_velocity(child, Vec3::X * 1e25)
        .unwrap();
    pool.prepare_step(&mut world, DT).unwrap();
    let angular = world.body_velocity(parent).unwrap().1;
    assert!((angular.x * inertia - 80.0 * DT).abs() < 1e-5);
}
