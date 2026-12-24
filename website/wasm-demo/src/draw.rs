use baryx_2d::{DebugDraw2d, Vec2};
use baryx_3d::{DebugDraw3d, Vec3, World3d};
use baryx_vehicle::VehicleController3d;

// One record = two xyz triples (or xyz + screen diameter) followed by packed RGBA.
// Store f32 bits in u32 words so colors survive even when they encode NaNs.
#[derive(Default)]
pub struct Geometry {
    pub lines: Vec<[u32; 7]>,
    pub points: Vec<[u32; 5]>,
}

impl DebugDraw3d for Geometry {
    fn line(&mut self, a: Vec3, b: Vec3, color: u32) {
        self.lines.push([
            a.x.to_bits(),
            a.y.to_bits(),
            a.z.to_bits(),
            b.x.to_bits(),
            b.y.to_bits(),
            b.z.to_bits(),
            color,
        ]);
    }
    fn point(&mut self, p: Vec3, size: f32, color: u32) {
        self.points.push([
            p.x.to_bits(),
            p.y.to_bits(),
            p.z.to_bits(),
            size.to_bits(),
            color,
        ]);
    }
}
fn xyz(v: Vec2) -> Vec3 {
    Vec3::new(v.x, v.y, 0.)
}
impl DebugDraw2d for Geometry {
    fn line(&mut self, a: Vec2, b: Vec2, color: u32) {
        DebugDraw3d::line(self, xyz(a), xyz(b), color);
    }
    fn point(&mut self, p: Vec2, size: f32, color: u32) {
        DebugDraw3d::point(self, xyz(p), size, color);
    }
}

impl Geometry {
    // A virtual controller has no rigid fixture. Trace its capsule in two planes.
    pub fn character(&mut self, center: Vec3) {
        let amber = 0xffb040ff;
        for x in [Vec3::X, Vec3::Z] {
            let mut last = center + x * 0.3 - Vec3::Y * 0.5;
            for sign in [1., -1.] {
                for i in 0..=12 {
                    let (s, c) = verim::math::sin_cos(i as f32 * std::f32::consts::PI / 12.);
                    let next = center + (x * (c * 0.3) + Vec3::Y * (0.5 + s * 0.3)) * sign;
                    DebugDraw3d::line(self, last, next, amber);
                    last = next;
                }
            }
        }
    }

    // Virtual wheels live outside rigid fixtures. Trace struts, spinning rims, and tire contacts.
    pub fn vehicle(&mut self, world: &World3d, car: &VehicleController3d) {
        let Some(chassis) = world.body_transform(car.chassis()) else {
            return;
        };
        let amber = 0xffb040ff;
        let mint = 0x45efb5ff;
        let coral = 0xff4660ff;
        for (i, wheel) in car.descriptor().wheels.iter().enumerate() {
            let Ok(pose) = car.wheel_transform(world, i) else {
                continue;
            };
            let hardpoint = chassis.p + chassis.q.rotate(wheel.mount);
            DebugDraw3d::line(self, hardpoint, pose.p, amber);
            let r = wheel.radius;
            let hw = wheel.width * 0.5;
            for side in [-hw, hw] {
                let mut prev = pose.p + pose.q.rotate(Vec3::new(r, side, 0.));
                for step in 1..=12 {
                    let (s, c) = verim::math::sin_cos(step as f32 * std::f32::consts::TAU / 12.);
                    let next = pose.p + pose.q.rotate(Vec3::new(c * r, side, s * r));
                    DebugDraw3d::line(self, prev, next, mint);
                    prev = next;
                }
            }
            // Cross spokes in the local XZ tire plane show wheel spin and steering directly.
            let x_axis = pose.q.rotate(Vec3::X * r);
            let z_axis = pose.q.rotate(Vec3::Z * r);
            DebugDraw3d::line(self, pose.p - x_axis, pose.p + x_axis, mint);
            DebugDraw3d::line(self, pose.p - z_axis, pose.p + z_axis, mint);
            if let Ok(state) = car.wheel_state(i)
                && state.grounded
            {
                DebugDraw3d::point(self, state.contact_point, 4., coral);
            }
        }
    }
}
