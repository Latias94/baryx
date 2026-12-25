//! Float a destructible `MutableCompoundShape3d` pontoon raft on a `BuoyancySurface3d`,
//! detach a damaged pontoon mid-simulation, and observe hydrostatic tilting and rebalancing.

use baryx::d3::prelude::*;

const DT: f32 = 1.0 / 60.0;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();

    // Seabed well below the water plane at y = 0.
    let seabed = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -4.2, 0.0)))?;
    world.attach_shape(
        seabed,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(20.0, 0.2, 20.0))?)),
    )?;

    let mut water = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.0)?;
    water.linear_drag = 2.0;
    water.angular_drag = 2.8;
    water.fluid_velocity = Vec3::new(0.12, 0.0, 0.0);

    // Assemble a 5-part pontoon raft: central deck plus 4 buoyant corner pontoons.
    let mut compound = MutableCompoundShape3d::new();
    let deck_shape = Shape3d::Box(Box3d::try_new(Vec3::new(1.25, 0.14, 0.85))?);
    let pontoon_shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.45, 0.24, 0.40))?);
    compound.add_child(deck_shape, Transform3::IDENTITY, 460.0)?;

    let mut damaged_pontoon = None;
    for (idx, (x, z)) in [(-1.05, -0.65), (1.05, -0.65), (-1.05, 0.65), (1.05, 0.65)]
        .into_iter()
        .enumerate()
    {
        let child = compound.add_child(
            pontoon_shape.clone(),
            Transform3 {
                p: Vec3::new(x, -0.18, z),
                q: Quat::IDENTITY,
            },
            240.0,
        )?;
        if idx == 3 {
            damaged_pontoon = Some((child, Vec3::new(x, -0.18, z)));
        }
    }
    let (damaged_id, damaged_local) = damaged_pontoon.unwrap();

    let raft = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.65, 0.0)))?;
    let raft_handle = world.attach_mutable_compound(raft, &compound)?;

    // Place a wooden cargo crate on the deck.
    let crate_body = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-0.2, 1.15, 0.0)))?;
    let mut crate_desc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.32))?));
    crate_desc.density = 520.0;
    world.attach_shape(crate_body, crate_desc)?;

    let mut bodies = Vec::new();
    let mut apply_water = |world: &mut World3d| -> Result<(), PhysicsError> {
        bodies.clear();
        world.visit_bodies(|id, _| {
            if world.body_type(id) == Some(BodyType::Dynamic) {
                bodies.push(id);
            }
        });
        for &id in &bodies {
            world.apply_buoyancy_impulse(id, &water, DT)?;
        }
        Ok(())
    };

    // Phase 1: settle intact raft on the water surface.
    for _ in 0..120 {
        apply_water(&mut world)?;
        world.step(DT)?;
    }
    let intact_pose = world.body_transform(raft).unwrap();
    let intact_up = intact_pose.q.rotate(Vec3::Y);
    let intact_buoy = world.query_buoyancy(raft, &water)?;

    // Phase 2: detach the front-right pontoon and spawn it as independent buoyant debris.
    let debris_world_pos = intact_pose.p + intact_pose.q.rotate(damaged_local);
    world.remove_compound_child(raft_handle, damaged_id)?;
    let (raft_v, raft_w) = world.body_velocity(raft).unwrap();
    let mut debris_desc = BodyDesc3d::dynamic_at(debris_world_pos);
    debris_desc.rotation = intact_pose.q;
    debris_desc.linear_velocity = raft_v + Vec3::new(0.7, 0.4, 0.6);
    debris_desc.angular_velocity = raft_w;
    let debris = world.create_body(debris_desc)?;
    let mut debris_shape = ShapeDesc3d::new(pontoon_shape);
    debris_shape.density = 240.0;
    world.attach_shape(debris, debris_shape)?;

    // Phase 3: let the asymmetric raft tilt and rebalance hydrostatically.
    for _ in 0..150 {
        apply_water(&mut world)?;
        world.step(DT)?;
    }
    let damaged_pose = world.body_transform(raft).unwrap();
    let damaged_up = damaged_pose.q.rotate(Vec3::Y);
    let damaged_buoy = world.query_buoyancy(raft, &water)?;
    let debris_buoy = world.query_buoyancy(debris, &water)?;

    assert!(intact_buoy.submerged_fraction > 0.15 && intact_buoy.submerged_fraction < 0.85);
    assert!(damaged_buoy.submerged_fraction > 0.15 && damaged_buoy.submerged_fraction < 0.90);
    assert!(damaged_pose.p.y > -1.0 && debris_buoy.submerged_fraction > 0.05);
    assert!(
        damaged_up.y < intact_up.y - 0.005 || (damaged_up - intact_up).length() > 0.04,
        "raft should visibly tilt after losing a corner pontoon"
    );

    println!(
        "intact_submerged={:.3} intact_up_y={:.4} damaged_submerged={:.3} damaged_up=({:.3},{:.3},{:.3}) debris_submerged={:.3}",
        intact_buoy.submerged_fraction,
        intact_up.y,
        damaged_buoy.submerged_fraction,
        damaged_up.x,
        damaged_up.y,
        damaged_up.z,
        debris_buoy.submerged_fraction
    );
    Ok(())
}
