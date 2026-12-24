//! Stream terrain in absolute coordinates and compare two ways to preserve small motion.

use baryx::d3::prelude::*;
use std::sync::Arc;

const OFFSET: f64 = 50_000.0;

// Host-side batch builder. Only immutable blobs cross the thread boundary.
fn prepare_static_batch() -> Result<Vec<Arc<StaticChunkBlob3d>>, PhysicsError> {
    [-2.0, 0.0]
        .map(|x| {
            let grid = HeightField3d::try_new(3, 3, Vec3::splat(1.0), vec![0.0; 9], None, None)?;
            prepare_static_chunk_heightfield(grid, DVec3::new(OFFSET + x, 0.0, -1.0))
        })
        .into_iter()
        .collect()
}

fn main() -> Result<(), PhysicsError> {
    let loading = std::thread::spawn(prepare_static_batch);
    let mut global = World3dF64::new();
    let mut local = World3d::new();
    let a = global.create_body(BodyDesc3d::dynamic_at(DVec3::new(OFFSET, 2.0, 0.0)))?;
    let b = local.create_body(BodyDesc3d::dynamic_at(Vec3::new(OFFSET as f32, 2.0, 0.0)))?;
    let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25)?));
    global.attach_shape(a, sphere.clone())?;
    local.attach_shape(b, sphere)?;

    // Rebase before integrating millimetre-scale inputs. Keep the offset in the host.
    local.shift_origin(Vec3::X * OFFSET as f32)?;
    for (key, chunk) in loading.join().unwrap()?.into_iter().enumerate() {
        global.queue_static_chunk_mount(0, key as u64, 1, chunk)?;
    }
    global.commit_static_chunks()?;
    let v = Vec3::X * 0.06;
    global.set_body_linear_velocity(a, v)?;
    local.set_body_linear_velocity(b, v)?;
    for _ in 0..30 {
        global.step(1.0 / 60.0)?;
        local.step(1.0 / 60.0)?;
    }
    let dx = global.body_transform(a).unwrap().p.x - OFFSET;
    let rebased = local.body_transform(b).unwrap().p.x;
    assert!((dx - f64::from(rebased)).abs() < 1e-6);
    println!(
        "offset_m={OFFSET} tick=30 global_dx_mm={:.3} shifted_dx_mm={:.3}",
        dx * 1000.0,
        rebased * 1000.0
    );
    for _ in 30..120 {
        global.step(1.0 / 60.0)?;
    }
    let y = global.body_transform(a).unwrap().p.y;
    assert!((y - 0.25).abs() < 0.02);
    println!("tick=120 chunks=2 landed_y={y:.4}");
    Ok(())
}
