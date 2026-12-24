use crate::Res;
use baryx_2d::*;

pub struct Tumbler {
    pub world: World2d,
    pub snapshot: World2dSnapshot,
}
impl Tumbler {
    pub fn new() -> Res<Self> {
        let mut world = World2d::new();
        let mut rotor = BodyDesc2d::kinematic_at(Vec2::ZERO);
        rotor.angular_velocity = 0.72;
        let frame = world.create_body(rotor)?;
        for axis in [Vec2::X, Vec2::Y] {
            let half = if axis == Vec2::X {
                Vec2::new(0.15, 4.15)
            } else {
                Vec2::new(4.15, 0.15)
            };
            for side in [-4., 4.] {
                let mut wall = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(half)?));
                wall.local_transform.p = axis * side;
                world.attach_shape(frame, wall)?;
            }
        }
        let mut demo = Self {
            world,
            snapshot: Default::default(),
        };
        for j in 0..6 {
            for i in 0..8 {
                demo.spawn(Vec2::new((i as f32 - 3.5) * 0.8, (j as f32 - 2.5) * 0.94))?;
            }
        }
        Ok(demo)
    }
    pub fn spawn(&mut self, p: Vec2) -> Res {
        let shape = match self.world.body_count() % 3 {
            0 => Shape2d::Circle(Circle2d::try_new(0.32)?),
            1 => Shape2d::Capsule(Capsule2d::try_vertical(0.21, 0.21)?),
            _ => Shape2d::Box(Box2d::try_new(Vec2::splat(0.29))?),
        };
        let id = self.world.create_body(BodyDesc2d::dynamic_at(p))?;
        self.world.attach_shape(id, ShapeDesc2d::new(shape))?;
        Ok(())
    }
}
