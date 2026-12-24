//! Build a 3D pyramid and inspect changes published by each tick.

use baryx::d3::prelude::*;

#[derive(Default)]
struct Geometry {
    lines: usize,
    points: usize,
}

impl DebugDraw3d for Geometry {
    fn line(&mut self, _: Vec3, _: Vec3, _: u32) {
        self.lines += 1;
    }
    fn point(&mut self, _: Vec3, _: f32, _: u32) {
        self.points += 1;
    }
}

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    // Shape dimensions are half extents. Put the top of the floor at y = 0.
    let floor = world.create_body(BodyDesc3d::static_at(-Vec3::Y * 0.25))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(6.0, 0.25, 3.0))?)),
    )?;
    for width in 1..=6 {
        for column in 0..width {
            let x = (column as f32 - (width - 1) as f32 * 0.5) * 1.02;
            let y = (6 - width) as f32 * 1.02 + 0.65;
            let id = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(x, y, 0.0)))?;
            world.attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5))?)),
            )?;
        }
    }

    let mut contacts = 0;
    for tick in 1..=120 {
        world.step(1.0 / 60.0)?;
        // Read events before the next step replaces them.
        contacts += world.events().contacts.len();
        if tick % 30 == 0 {
            let mut geometry = Geometry::default();
            world.debug_draw(
                DebugDrawFlags {
                    bodies: true,
                    contacts: true,
                    ..Default::default()
                },
                &mut geometry,
            );
            println!(
                "tick={tick} bodies={} moved={} total_contact_events={contacts} lines={} points={}",
                world.body_count(),
                world.moved_bodies().len(),
                geometry.lines,
                geometry.points
            );
        }
    }
    assert!(contacts > 0);
    Ok(())
}
