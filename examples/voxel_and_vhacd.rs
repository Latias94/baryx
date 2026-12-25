//! Cook a concave stone arch with `baryx-vhacd` (`FastSimdSat` hulls), mount it onto
//! `VoxelGrid3d` stepped terrain, and roll dynamic convex shapes cleanly through the opening.

use baryx::d3::prelude::*;
use baryx::geom3d::HullDispatchTier;
use baryx::vhacd::{FillMode, VhacdParams, decompose_mesh};
use std::sync::Arc;

const DT: f32 = 1.0 / 60.0;

fn append_box_mesh(verts: &mut Vec<Vec3>, tris: &mut Vec<[u32; 3]>, min: Vec3, max: Vec3) {
    let base = verts.len() as u32;
    verts.extend([
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(max.x, max.y, max.z),
        Vec3::new(min.x, max.y, max.z),
    ]);
    for f in [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ] {
        tris.push([base + f[0], base + f[1], base + f[2]]);
    }
}

fn build_concave_arch_mesh() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    // Left pillar, right pillar, and top lintel enclosing a 1.6 m x 1.6 m central archway.
    append_box_mesh(
        &mut verts,
        &mut tris,
        Vec3::new(-1.5, 0.0, -0.45),
        Vec3::new(-0.8, 2.2, 0.45),
    );
    append_box_mesh(
        &mut verts,
        &mut tris,
        Vec3::new(0.8, 0.0, -0.45),
        Vec3::new(1.5, 2.2, 0.45),
    );
    append_box_mesh(
        &mut verts,
        &mut tris,
        Vec3::new(-1.5, 1.6, -0.45),
        Vec3::new(1.5, 2.3, 0.45),
    );
    (verts, tris)
}

fn build_voxel_corridor() -> Result<VoxelGrid3d, PhysicsError> {
    let (nx, ny, nz) = (10usize, 3usize, 12usize);
    let mut materials = vec![0u16; nx * ny * nz];
    let mut occupied = vec![0u8; materials.len().div_ceil(8)];
    for z in 0..nz {
        for x in 0..nx {
            // Solid floor (y = 0) with raised terraced guide walls along the outer X edges.
            let max_y = if x <= 1 || x >= nx - 2 {
                2
            } else if x == 2 || x == nx - 3 {
                1
            } else {
                0
            };
            for y in 0..=max_y {
                let idx = (z * ny + y) * nx + x;
                occupied[idx / 8] |= 1 << (idx % 8);
                materials[idx] = (y + 1) as u16;
            }
        }
    }
    VoxelGrid3d::try_new(
        [nx as u32, ny as u32, nz as u32],
        Vec3::new(0.8, 0.4, 0.8),
        occupied,
        Some(materials),
    )
}

fn main() -> Result<(), PhysicsError> {
    // 1. Offline deterministic VHACD cooking enforcing FastSimdSat on every convex hull.
    let (verts, tris) = build_concave_arch_mesh();
    let params = VhacdParams {
        resolution: 32,
        max_voxels: 64 * 64 * 64,
        max_convex_hulls: 8,
        concavity: 0.002,
        enforce_fast_sat_tier: true,
        fill_mode: FillMode::FloodFill,
        ..Default::default()
    };
    let cooked = decompose_mesh(&verts, &tris, &params)?;
    assert!(
        cooked.hulls.len() >= 2,
        "concave arch should split into multiple convex hulls"
    );
    for hull in &cooked.hulls {
        assert_eq!(hull.tier(), HullDispatchTier::FastSimdSat);
    }

    // 2. Mount VoxelGrid3d corridor terrain (top of floor at y = 0.0).
    let mut world = World3d::new();
    let terrain_grid = build_voxel_corridor()?;
    let terrain = world.create_body(BodyDesc3d::static_at(Vec3::new(-4.0, -0.4, -4.8)))?;
    world.attach_shape(
        terrain,
        ShapeDesc3d::new(Shape3d::Voxels(Arc::new(terrain_grid))),
    )?;

    // 3. Attach the VHACD hulls as a dynamic MutableCompoundShape3d arch standing on the corridor.
    let arch_compound = MutableCompoundShape3d::from_hulls_with_density(&cooked.hulls, 4.0)?;
    let arch_body = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.02, 0.0)))?;
    world.attach_mutable_compound(arch_body, &arch_compound)?;

    // 4. Roll a dynamic sphere and drop a tapered capsule onto the voxel terrain through the arch.
    let mut ball_desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.42, -3.2));
    ball_desc.linear_velocity = Vec3::new(0.0, 0.0, 5.2);
    let ball = world.create_body(ball_desc)?;
    world.attach_shape(
        ball,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.36)?)),
    )?;

    let pin = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-0.25, 1.4, 2.2)))?;
    world.attach_shape(
        pin,
        ShapeDesc3d::new(Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(
            0.35, 0.24, 0.14,
        )?)),
    )?;

    for _ in 0..120 {
        world.step(DT)?;
    }

    let ball_p = world.body_transform(ball).unwrap().p;
    let arch_p = world.body_transform(arch_body).unwrap().p;
    let pin_p = world.body_transform(pin).unwrap().p;

    assert!(
        ball_p.z > 1.2 && ball_p.y > 0.15,
        "sphere should roll through the open arch tunnel: {ball_p:?}"
    );
    assert!(
        arch_p.y > -0.1 && arch_p.y < 0.25,
        "arch should remain resting on voxel terrain: {arch_p:?}"
    );
    assert!(
        pin_p.y > 0.1,
        "tapered capsule should rest on voxel floor: {pin_p:?}"
    );

    println!(
        "vhacd_hulls={} all_fast_sat=true concavity={:.5} ball_z={:.3} arch_y={:.3} pin_y={:.3}",
        cooked.hulls.len(),
        cooked.total_concavity,
        ball_p.z,
        arch_p.y,
        pin_p.y
    );
    Ok(())
}
