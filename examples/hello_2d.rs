//! Build a 2D pyramid and inspect changes published by each tick.

use baryx::d2::prelude::*;

#[derive(Default)]
struct Geometry {
    lines: usize,
    points: usize,
}

impl DebugDraw2d for Geometry {
    fn line(&mut self, _: Vec2, _: Vec2, _: u32) {
        self.lines += 1;
    }
    fn point(&mut self, _: Vec2, _: f32, _: u32) {
        self.points += 1;
    }
}

fn main() -> Result<(), PhysicsError> {
    let mut world = World2d::new();
    // Shape dimensions are half extents. Put the top of the floor at y = 0.
    let floor = world.create_body(BodyDesc2d::static_at(-Vec2::Y * 0.25))?;
    world.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(6.0, 0.25))?)),
    )?;
    for width in 1..=6 {
        for column in 0..width {
            let x = (column as f32 - (width - 1) as f32 * 0.5) * 1.02;
            let y = (6 - width) as f32 * 1.02 + 0.65;
            let id = world.create_body(BodyDesc2d::dynamic_at(Vec2::new(x, y)))?;
            world.attach_shape(
                id,
                ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.5))?)),
            )?;
        }
    }

    let mut contacts = 0;
    for tick in 1..=120 {
        world.step_default(1.0 / 60.0)?;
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
