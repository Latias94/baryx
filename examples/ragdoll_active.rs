//! Compare a free fall with a motor-driven pose supported by a host balance spring.

use baryx::{d3::prelude::*, ragdoll::*};

const DT: f32 = 1.0 / 120.0;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let ground = world.create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))?;
    world.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(12.0, 0.25, 6.0))?)),
    )?;
    let asset = RagdollAsset3d::humanoid_preset()?;
    let spawn = BodyPose3d::new(Vec3::Y * 1.65, Quat::from_axis_angle(Vec3::Z, 0.55));
    let mut pool = RagdollPool3d::new(&mut world, asset.clone(), 2, spawn)?;
    for slot in 0..2 {
        let mut origin = spawn;
        origin.p.x = slot as f32 * 4.0 - 2.0;
        let mut pose = vec![origin; asset.bones().len()];
        asset.write_bind_poses(origin, &mut pose)?;
        pool.activate(&mut world, slot, RagdollMode::Dynamic, &pose, &pose, DT)?;
    }
    let [passive, active] = [0, 1].map(|i| pool.instance(i).unwrap().body_ids()[0]);
    let target: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    for tick in 1..=360 {
        if tick == 100 {
            pool.set_mode(
                &mut world,
                1,
                RagdollMode::ActiveDrive {
                    stiffness: 1400.0,
                    damping: 75.0,
                    max_torque: 290.0,
                },
            )?;
            pool.set_active_target(1, &target)?;
        }
        if tick >= 100 {
            // Joint motors handle local rotations. A separate spring supports the floating pelvis.
            let pose = world.body_transform(active).unwrap();
            let (v, w) = world.body_velocity(active).unwrap();
            world.apply_force(
                active,
                (Vec3::new(2.0, 1.12, 0.0) - pose.p) * 2600.0 - v * 390.0,
            )?;
            world.apply_torque(
                active,
                pose.q.rotate(Vec3::Y).cross(Vec3::Y) * 450.0
                    + pose.q.rotate(Vec3::Z).cross(Vec3::Z) * 140.0
                    - w * 21.0,
            )?;
        }
        pool.step(&mut world, DT)?;
        if [99, 180, 360].contains(&tick) {
            println!(
                "tick={tick} passive_pelvis_y={:.3} assisted_pelvis_y={:.3}",
                world.body_transform(passive).unwrap().p.y,
                world.body_transform(active).unwrap().p.y
            );
        }
    }
    assert!(
        world.body_transform(active).unwrap().p.y
            > world.body_transform(passive).unwrap().p.y + 0.5
    );

    // Reduced coordinates use a tree of links instead of separate rigid bodies.
    let mut reduced = World3d::new();
    let tree = ArticulatedRagdoll3d::spawn(&mut reduced, asset, spawn)?;
    reduced.step(DT)?;
    let mut poses = vec![Transform3::IDENTITY; tree.link_ids().len()];
    tree.read_world_poses(&reduced, &mut poses)?;
    println!(
        "articulated_links={} root_y={:.4}",
        poses.len(),
        poses[0].p.y
    );
    Ok(())
}
