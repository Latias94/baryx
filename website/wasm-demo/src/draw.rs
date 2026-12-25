use crate::{Res, scenes::BASIN_ORIGIN};
use baryx_2d::{DebugDraw2d, Vec2};
use baryx_3d::{DebugDraw3d, PhysicsError, Shape3d, ShapeId, Vec3, VoxelGrid3d, World3d};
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

// The grid is the first shape in the basin. Replace its triangle soup with
// a cached wireframe. Each shared edge has two opposite windings.
pub struct Terrain {
    pub shape: ShapeId,
    triangles: usize,
    edges: Geometry,
}
impl Terrain {
    pub fn grid<'a>(&self, world: &'a World3d) -> Res<&'a VoxelGrid3d> {
        match world.shape(self.shape).map(|desc| &desc.shape) {
            Some(Shape3d::Voxels(grid)) => Ok(grid),
            _ => Err(PhysicsError::InvalidHandle),
        }
    }
    pub fn new(world: &World3d, shape: ShapeId) -> Res<Self> {
        let mut terrain = Self {
            shape,
            triangles: 0,
            edges: Geometry::default(),
        };
        let grid = terrain.grid(world)?;
        let limit = grid.dims()[0] as f32;
        grid.visit_triangles(|_, [a, b, c]| {
            terrain.triangles += 1;
            for (p, q) in [(a, b), (b, c), (c, a)] {
                let d = q - p;
                if !((d.x > 0. && d.y == 0. && d.z == 0.)
                    || (d.y > 0. && d.x == 0. && d.z == 0.)
                    || (d.z > 0. && d.x == 0. && d.y == 0.))
                {
                    continue;
                }
                if q.y == 0.
                    && !(p.x == q.x && (p.x == 0. || p.x == limit)
                        || p.z == q.z && (p.z == 0. || p.z == limit))
                {
                    continue;
                }
                let color = if q.y <= grid.voxel_size().y {
                    0x39637c99
                } else if q.y <= 2. * grid.voxel_size().y {
                    0x368bb599
                } else {
                    0x42cfbaa0
                };
                DebugDraw3d::line(
                    &mut terrain.edges,
                    BASIN_ORIGIN + p,
                    BASIN_ORIGIN + q,
                    color,
                );
            }
        });
        Ok(terrain)
    }
}

impl Geometry {
    pub fn space(&mut self, space: &mut crate::Space, tick: u32, flags: baryx_3d::DebugDrawFlags) {
        use crate::scenes::{SIDE, pinned};
        let world = &space.world;
        if let Some(terrain) = &space.terrain {
            // World3d::debug_draw emits COM triads and velocity arrows before shapes.
            // Split those prefix layers so the terrain shape offset is always exact.
            if flags.center_of_mass || flags.velocities {
                world.debug_draw(
                    baryx_3d::DebugDrawFlags {
                        center_of_mass: flags.center_of_mass,
                        velocities: flags.velocities,
                        color_mode: flags.color_mode,
                        ..Default::default()
                    },
                    self,
                );
            }
            let shape_start = self.lines.len();
            world.debug_draw(
                baryx_3d::DebugDrawFlags {
                    center_of_mass: false,
                    velocities: false,
                    ..flags
                },
                self,
            );
            if flags.bodies {
                let start = shape_start + usize::from(flags.aabbs) * 12;
                let end = start + 3 * terrain.triangles;
                if end <= self.lines.len() {
                    let shape_type = flags.color_mode == baryx_3d::DebugColorMode::ShapeType;
                    self.lines.splice(
                        start..end,
                        terrain.edges.lines.iter().copied().map(|mut line| {
                            if shape_type {
                                line[6] = 0xf062_92aa;
                            }
                            line
                        }),
                    );
                }
            }
        } else {
            world.debug_draw(flags, self);
        }
        if let Some(w) = &space.walker {
            if flags.velocities || flags.center_of_mass || flags.contact_impulses {
                w.actor.debug_draw(self);
            } else {
                self.character(w.actor.position());
            }
        }
        if let Some(doll) = &space.doll
            && (flags.center_of_mass || flags.joint_limits || flags.articulations)
        {
            doll.debug_draw(world, self);
        }
        if let Some(car) = &space.vehicle {
            if flags.velocities || flags.contact_impulses || flags.center_of_mass {
                car.debug_draw(world, self);
            } else {
                self.vehicle(world, car);
            }
        }
        if let Some(cloth) = &mut space.cloth {
            if flags.center_of_mass || flags.joint_limits {
                cloth.debug_draw(self);
            } else {
                let nodes = cloth.particle_positions();
                for (i, &p) in nodes.iter().enumerate() {
                    if i % SIDE != 0 {
                        DebugDraw3d::line(self, nodes[i - 1], p, 0x45efb5ff);
                    }
                    if i >= SIDE {
                        DebugDraw3d::line(self, nodes[i - SIDE], p, 0x38dffaff);
                    }
                    if pinned(i) {
                        DebugDraw3d::point(self, p, 5., 0xffb040ff);
                    }
                }
            }
        }
        if let Some(water) = &space.water {
            for (along, across, half, rows) in
                [(Vec3::X, Vec3::Z, 6., 4), (Vec3::Z, Vec3::X, 4., 6)]
            {
                for i in -rows..=rows {
                    let center = across * i as f32;
                    let color = if i == rows || i == -rows {
                        0x4ce2ffdd
                    } else {
                        0x279dff70
                    };
                    DebugDraw3d::line(self, center - along * half, center + along * half, color);
                }
            }
            world.visit_bodies(|id, _| {
                if world.body_type(id) == Some(baryx_3d::BodyType::Dynamic)
                    && let Ok(result) = world.query_buoyancy(id, &water.surface)
                    && result.submerged_volume > 0.
                {
                    let p = result.center_of_buoyancy;
                    DebugDraw3d::point(self, p, 6., 0x42ffc6ff);
                    DebugDraw3d::line(self, p, p + Vec3::Y * result.submerged_fraction, 0x42ffc6ff);
                }
            });
        }
        for fracture in &space.fractures {
            let age = tick.wrapping_sub(fracture.tick);
            if age <= 105 {
                let p = fracture.position;
                let size = 0.12 + 0.12 * (1. - age as f32 / 105.);
                for dx in [-1., 1.] {
                    let delta = Vec3::new(dx, 1., 0.) * size;
                    DebugDraw3d::line(self, p - delta, p + delta, 0xff4660ff);
                }
                DebugDraw3d::point(self, p, 6., 0xff4660ff);
            }
        }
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
