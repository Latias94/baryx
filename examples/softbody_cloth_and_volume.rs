//! Simulate an XPBD cloth sheet (with LRA + wind) alongside a tetrahedral soft-body cube
//! colliding with rigid floor and crate geometry in one deterministic 3D world.

use baryx::d3::prelude::*;
use baryx::softbody::{LraDistanceMode, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};

const DT: f32 = 1.0 / 60.0;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();

    // Rigid static floor and a dynamic crate that both soft bodies can couple with.
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(10.0, 0.25, 10.0))?)),
    )?;
    let crate_body = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.95, 0.36, 0.25)))?;
    let mut crate_shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.35))?));
    crate_shape.density = 1.5;
    world.attach_shape(crate_body, crate_shape)?;

    // 1. Cloth banner: top row pinned, geodesic Long-Range Attachments prevent excessive sag.
    let cloth_asset = SoftBodyAsset3d::cloth_grid(11, 9, 0.22, 0.03, 1e-5, 0.012)?
        .with_generated_lra(LraDistanceMode::Geodesic, 1.05)?;
    let cloth_pose = BodyPose3d::new(Vec3::new(-2.2, 2.4, 0.0), Quat::IDENTITY);
    let mut cloth = SoftBodyController3d::new(
        cloth_asset,
        cloth_pose,
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 2,
            damping: 0.8,
            aerodynamic_drag: 1.2,
            aerodynamic_lift: 0.5,
            ..Default::default()
        },
    )?;

    // 2. Bouncy tetrahedral soft-body cube dropped onto the rigid crate and floor.
    let cube_asset = SoftBodyAsset3d::tetrahedral_box(3, 3, 3, 0.28, 0.08, 2e-5, 4e-5)?;
    let cube_pose = BodyPose3d::new(Vec3::new(0.55, 1.85, -0.12), Quat::IDENTITY);
    let mut cube = SoftBodyController3d::new(
        cube_asset,
        cube_pose,
        SoftBodyConfig3d {
            substeps: 4,
            iterations: 2,
            damping: 0.45,
            restitution: 0.35,
            friction: 0.5,
            ..Default::default()
        },
    )?;

    // Capture a rollback snapshot before stepping to confirm bit-exact extension replay.
    let mut checkpoint = World3dSnapshot::default();
    use baryx::RollbackParticipant;
    world.capture_snapshot(&mut checkpoint);
    let mut first = Vec::new();
    let mut second = Vec::new();
    cloth.capture_state(&mut first);
    cube.capture_state(&mut second);

    let run = |world: &mut World3d,
               cloth: &mut SoftBodyController3d,
               cube: &mut SoftBodyController3d|
     -> Result<([u8; 32], f32, f32), PhysicsError> {
        let mut max_cloth_z = 0.0_f32;
        let mut min_cube_y = f32::INFINITY;
        for tick in 0..120u32 {
            let phase = (tick as f32) * (std::f32::consts::TAU / 120.0);
            let gust = 2.6 + 1.2 * baryx::math::sin_cos(phase).0;
            cloth.set_wind(Vec3::new(0.35, 0.15, gust))?;

            cloth.prepare_step(world, DT, &InlineScheduler)?;
            cube.prepare_step(world, DT, &InlineScheduler)?;
            world.step(DT)?;

            for p in cloth.particle_positions() {
                assert!(p.is_finite());
                if p.z > max_cloth_z {
                    max_cloth_z = p.z;
                }
            }
            for p in cube.particle_positions() {
                assert!(p.is_finite());
                if p.y < min_cube_y {
                    min_cube_y = p.y;
                }
            }
        }
        Ok((
            world.state_digest(DigestMode::ExactInternal)?,
            max_cloth_z,
            min_cube_y,
        ))
    };

    let (digest_a, max_cloth_z, min_cube_y) = run(&mut world, &mut cloth, &mut cube)?;
    let host_digest = (cloth.state_digest(), cube.state_digest());
    cloth.validate_state(&first)?;
    cube.validate_state(&second)?;
    world.restore_snapshot(&checkpoint)?;
    cloth.restore_state(&first)?;
    cube.restore_state(&second)?;
    let (digest_b, _, _) = run(&mut world, &mut cloth, &mut cube)?;

    assert_eq!(digest_a, digest_b);
    assert_eq!(host_digest, (cloth.state_digest(), cube.state_digest()));
    assert!(
        max_cloth_z > 0.25,
        "cloth should billow under wind: max_cloth_z={max_cloth_z}"
    );
    assert!(
        min_cube_y > -0.15,
        "volume cube should stay above floor: min_cube_y={min_cube_y}"
    );

    let crate_pos = world.body_transform(crate_body).unwrap().p;
    println!(
        "cloth_particles={} cube_tets={} max_cloth_z={max_cloth_z:.3} min_cube_y={min_cube_y:.3} crate_xz=({:.3},{:.3}) exact_replay=true",
        cloth.particle_count(),
        cube.asset().volume_constraints().len(),
        crate_pos.x,
        crate_pos.z
    );
    Ok(())
}
