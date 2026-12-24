//! Traverse stairs, a slope, a platform and a mesh using published queries.

use baryx::{
    character::{CharacterSettings3d, CharacterVirtual3d, GroundState3d, UpdateSettings},
    d3::prelude::*,
};

const DT: f32 = 1.0 / 60.0;

fn block(world: &mut World3d, body: BodyDesc3d, half: Vec3) -> Result<BodyId, PhysicsError> {
    let id = world.create_body(body)?;
    world.attach_shape(id, ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half)?)))?;
    Ok(id)
}

fn walk(
    world: &mut World3d,
    start: Vec3,
    ticks: u64,
    speed: f32,
    platform: Option<BodyId>,
    check: impl Fn(&CharacterVirtual3d),
) -> Result<Vec3, PhysicsError> {
    world.sync_queries()?;
    let mut player = CharacterVirtual3d::new(CharacterSettings3d::default(), start)?;
    let mut commands = CommandBuffer3d::default();
    for tick in 0..ticks {
        commands.clear(tick);
        // Publish the platform's pending motion before the character predicts its support.
        if let Some(id) = platform {
            world.set_kinematic_target(
                id,
                Vec3::new((tick + 1) as f32 * DT, -0.25, 0.0),
                Quat::IDENTITY,
            )?;
        }
        player.set_relative_velocity(Vec3::X * speed)?;
        player.extended_update(
            DT,
            -Vec3::Y * 9.81,
            UpdateSettings::default(),
            &world.query_view()?,
            &mut commands,
        )?;
        world.apply_batch_ordered(std::slice::from_mut(&mut commands))?;
        world.step(DT)?;
        check(&player);
    }
    Ok(player.position())
}

fn main() -> Result<(), PhysicsError> {
    let mut stairs = World3d::new();
    block(
        &mut stairs,
        BodyDesc3d::static_at(-Vec3::Y * 0.25),
        Vec3::new(6.0, 0.25, 2.0),
    )?;
    for i in 0..3 {
        let h = 0.125 * (i + 1) as f32;
        block(
            &mut stairs,
            BodyDesc3d::static_at(Vec3::new(i as f32 + 0.5, h, 0.0)),
            Vec3::new(0.5, h, 2.0),
        )?;
    }
    let top = walk(
        &mut stairs,
        Vec3::new(-0.75, 0.82, 0.0),
        96,
        2.0,
        None,
        |_| {},
    )?;
    assert!(top.y > 1.55);
    println!("stairs steps=3 x={:.3} y={:.3}", top.x, top.y);

    let mut ramp = World3d::new();
    let q = Quat::from_axis_angle(Vec3::Z, 0.35);
    let normal = q.rotate(Vec3::Y);
    let mut slope = BodyDesc3d::static_at(normal * -0.25);
    slope.rotation = q;
    block(&mut ramp, slope, Vec3::new(6.0, 0.25, 2.0))?;
    // Default capsule half-segment plus radius and skin projected onto the slope.
    let start = Vec3::Y * (0.5 + 0.315 / normal.y);
    let up = walk(&mut ramp, start, 60, 1.0, None, |_| {})?;
    assert!(up.y > start.y);
    println!("slope rise_m={:.3}", up.y - start.y);

    let mut lift = World3d::new();
    let platform = block(
        &mut lift,
        BodyDesc3d::kinematic_at(-Vec3::Y * 0.25),
        Vec3::new(2.0, 0.25, 2.0),
    )?;
    let ride = walk(&mut lift, Vec3::Y * 0.8, 60, 0.0, Some(platform), |_| {})?;
    assert!(ride.x > 0.95);
    println!("platform relative_speed=0 carried_m={:.3}", ride.x);

    // Cross the diagonal shared by two coplanar triangles. Track vertical motion at every tick.
    let mut mesh = World3d::new();
    let vertices = vec![
        Vec3::ZERO,
        Vec3::Z * 2.0,
        Vec3::X * 4.0,
        Vec3::new(4.0, 0.0, 2.0),
    ];
    let surface = TriMesh3d::try_new(vertices, vec![[0, 1, 3], [0, 3, 2]])?;
    mesh.queue_static_chunk_mount(
        0,
        0,
        1,
        prepare_static_chunk_mesh(surface, DVec3::default())?,
    )?;
    mesh.commit_static_chunks()?;
    let end = walk(
        &mut mesh,
        Vec3::new(0.5, 0.8, 1.0),
        90,
        2.0,
        None,
        |player| {
            assert_eq!(player.ground_state(), GroundState3d::OnGround);
            assert!((player.position().y - 0.8).abs() < 0.002);
        },
    )?;
    assert!(end.x > 3.4 && (end.y - 0.8).abs() < 0.002);
    println!(
        "mesh triangles=2 x={:.3} y={:.3} grounded=true",
        end.x, end.y
    );
    Ok(())
}
