use crate::{Res, scenes::BASIN_ORIGIN};
use baryx_2d::{DebugDraw2d, Vec2};
use baryx_3d::{DebugDraw3d, PhysicsError, Shape3d, ShapeId, Vec3, VoxelGrid3d, World3d};
use baryx_vehicle::VehicleController3d;
use verim::math::{max_f32, sin_cos};

const TRI_EDGE_AUTO: u32 = u32::MAX;
const TRI_EDGE_DOUBLE_SIDED: u32 = 8;
const TRI_EDGE_UNLIT: u32 = 16;

type EdgeEntry = ((i32, i32, i32), (i32, i32, i32), usize, u8, Vec3);

// One record = two xyz triples (or xyz + screen diameter, or three xyz triples + edge_mask)
// followed by packed RGBA (before edge_mask on triangles).
// Store f32 bits in u32 words so colors survive even when they encode NaNs.
#[derive(Default)]
pub struct Geometry {
    pub lines: Vec<[u32; 7]>,
    pub points: Vec<[u32; 5]>,
    pub tris: Vec<[u32; 11]>,
    edge_scratch: Vec<EdgeEntry>,
}

impl Geometry {
    pub fn push_tri(&mut self, a: Vec3, b: Vec3, c: Vec3, color: u32, edge_mask: u32) {
        self.tris.push([
            a.x.to_bits(),
            a.y.to_bits(),
            a.z.to_bits(),
            b.x.to_bits(),
            b.y.to_bits(),
            b.z.to_bits(),
            c.x.to_bits(),
            c.y.to_bits(),
            c.z.to_bits(),
            color,
            edge_mask,
        ]);
    }

    pub fn finalize_tri_edges(&mut self) {
        self.edge_scratch.clear();
        for (tri_idx, tri) in self.tris.iter_mut().enumerate() {
            if tri[10] != TRI_EDGE_AUTO {
                continue;
            }
            tri[10] = 0b111;
            let a = Vec3::new(
                f32::from_bits(tri[0]),
                f32::from_bits(tri[1]),
                f32::from_bits(tri[2]),
            );
            let b = Vec3::new(
                f32::from_bits(tri[3]),
                f32::from_bits(tri[4]),
                f32::from_bits(tri[5]),
            );
            let c = Vec3::new(
                f32::from_bits(tri[6]),
                f32::from_bits(tri[7]),
                f32::from_bits(tri[8]),
            );
            let n = (b - a).cross(c - a).normalize_or_zero();
            let ka = quantize(a);
            let kb = quantize(b);
            let kc = quantize(c);
            for (slot, (k0, k1)) in [(0u8, (ka, kb)), (1u8, (kb, kc)), (2u8, (kc, ka))] {
                if k0 == k1 {
                    tri[10] &= !(1u32 << slot);
                    continue;
                }
                let (lo, hi) = if k0 < k1 { (k0, k1) } else { (k1, k0) };
                self.edge_scratch.push((lo, hi, tri_idx, slot, n));
            }
        }
        if self.edge_scratch.is_empty() {
            return;
        }
        self.edge_scratch
            .sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
        let mut i = 0;
        let len = self.edge_scratch.len();
        while i < len {
            let (lo, hi) = (self.edge_scratch[i].0, self.edge_scratch[i].1);
            let mut j = i + 1;
            while j < len && self.edge_scratch[j].0 == lo && self.edge_scratch[j].1 == hi {
                j += 1;
            }
            if j - i == 2 {
                let (_, _, t0, s0, n0) = self.edge_scratch[i];
                let (_, _, t1, s1, n1) = self.edge_scratch[i + 1];
                if n0.dot(n1) > 0.80 {
                    self.tris[t0][10] &= !(1u32 << s0);
                    self.tris[t1][10] &= !(1u32 << s1);
                }
            }
            i = j;
        }
    }
}

fn quantize(p: Vec3) -> (i32, i32, i32) {
    let q = |v: f32| -> i32 {
        let s = v * 2048.0;
        if s >= 0.0 {
            (s + 0.5) as i32
        } else {
            (s - 0.5) as i32
        }
    };
    (q(p.x), q(p.y), q(p.z))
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
    fn triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, color: u32) {
        self.push_tri(a, b, c, color, TRI_EDGE_AUTO);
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
    fn triangle(&mut self, a: Vec2, b: Vec2, c: Vec2, color: u32) {
        self.push_tri(xyz(a), xyz(b), xyz(c), color, TRI_EDGE_UNLIT);
    }
}

// The grid is the first shape in the basin. Replace its raw triangle soup with
// cached terrace wireframe edges and terrace-tinted solid triangles.
pub struct Terrain {
    pub shape: ShapeId,
    triangles: usize,
    edges: Geometry,
    solid: Vec<[u32; 11]>,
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
            solid: Vec::new(),
        };
        let grid = terrain.grid(world)?;
        let limit = grid.dims()[0] as f32;
        let vs = grid.voxel_size();
        grid.visit_triangles(|_, [a, b, c]| {
            terrain.triangles += 1;
            let max_y = max_f32(a.y, max_f32(b.y, c.y));
            if max_y > 1e-4 {
                let solid_color = if max_y <= vs.y + 1e-4 {
                    0x3963_7cff
                } else if max_y <= 2. * vs.y + 1e-4 {
                    0x368b_b5ff
                } else {
                    0x42cf_baff
                };
                let wa = BASIN_ORIGIN + a;
                let wb = BASIN_ORIGIN + b;
                let wc = BASIN_ORIGIN + c;
                terrain.solid.push([
                    wa.x.to_bits(),
                    wa.y.to_bits(),
                    wa.z.to_bits(),
                    wb.x.to_bits(),
                    wb.y.to_bits(),
                    wb.z.to_bits(),
                    wc.x.to_bits(),
                    wc.y.to_bits(),
                    wc.z.to_bits(),
                    solid_color,
                    TRI_EDGE_AUTO,
                ]);
            }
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
                let color = if q.y <= vs.y {
                    0x39637c99
                } else if q.y <= 2. * vs.y {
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
            let tri_start = self.tris.len();
            world.debug_draw(
                baryx_3d::DebugDrawFlags {
                    center_of_mass: false,
                    velocities: false,
                    ..flags
                },
                self,
            );
            let shape_type = flags.color_mode == baryx_3d::DebugColorMode::ShapeType;
            if flags.bodies && flags.shape_mode.draws_wireframe() {
                let start = shape_start + usize::from(flags.aabbs) * 12;
                let end = start + 3 * terrain.triangles;
                if end <= self.lines.len() {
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
            if flags.bodies && flags.shape_mode.draws_solid() {
                let end = tri_start + terrain.triangles;
                if end <= self.tris.len() {
                    self.tris.splice(
                        tri_start..end,
                        terrain.solid.iter().copied().map(|mut tri| {
                            if shape_type {
                                tri[9] = 0xf062_92ff;
                            }
                            tri
                        }),
                    );
                }
            }
        } else {
            world.debug_draw(flags, self);
        }
        if let Some(w) = &space.walker {
            if flags.bodies && flags.shape_mode.draws_solid() {
                self.character_solid(w.actor.position());
            }
            if flags.velocities || flags.center_of_mass || flags.contact_impulses {
                w.actor.debug_draw(self);
            } else if flags.bodies && flags.shape_mode.draws_wireframe() {
                self.character(w.actor.position());
            }
        }
        if let Some(doll) = &space.doll
            && (flags.center_of_mass || flags.joint_limits || flags.articulations)
        {
            doll.debug_draw(world, self);
        }
        if let Some(car) = &space.vehicle {
            if flags.bodies && flags.shape_mode.draws_solid() {
                self.vehicle_solid(world, car);
            }
            if flags.velocities || flags.contact_impulses || flags.center_of_mass {
                car.debug_draw(world, self);
            } else if flags.bodies {
                self.vehicle(world, car, flags.shape_mode.draws_wireframe());
            }
        }
        if let Some(cloth) = &mut space.cloth {
            if flags.bodies && flags.shape_mode.draws_solid() {
                let nodes = cloth.particle_positions();
                for z in 0..SIDE - 1 {
                    for x in 0..SIDE - 1 {
                        let p00 = nodes[z * SIDE + x];
                        let p10 = nodes[z * SIDE + x + 1];
                        let p11 = nodes[(z + 1) * SIDE + x + 1];
                        let p01 = nodes[(z + 1) * SIDE + x];
                        let color = if (x + z) % 2 == 0 {
                            0x45ef_b5ff
                        } else {
                            0x38df_faff
                        };
                        self.push_tri(p00, p10, p11, color, TRI_EDGE_DOUBLE_SIDED | 1 | 2);
                        self.push_tri(p00, p11, p01, color, TRI_EDGE_DOUBLE_SIDED | 2 | 4);
                    }
                }
                if !(flags.center_of_mass || flags.joint_limits)
                    && !flags.shape_mode.draws_wireframe()
                {
                    for (i, &p) in nodes.iter().enumerate() {
                        if pinned(i) {
                            DebugDraw3d::point(self, p, 5., 0xffb040ff);
                        }
                    }
                }
            }
            if flags.center_of_mass || flags.joint_limits {
                cloth.debug_draw(self);
            } else if flags.bodies && flags.shape_mode.draws_wireframe() {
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
            if flags.bodies && flags.shape_mode.draws_solid() {
                let cols = 6usize;
                let rows = 4usize;
                let dx = 12.0 / cols as f32;
                let dz = 8.0 / rows as f32;
                let water_color = 0x1e90_d658;
                let water_mask = TRI_EDGE_DOUBLE_SIDED | TRI_EDGE_UNLIT;
                for r in 0..rows {
                    let z0 = -4.0 + r as f32 * dz;
                    let z1 = z0 + dz;
                    for c in 0..cols {
                        let x0 = -6.0 + c as f32 * dx;
                        let x1 = x0 + dx;
                        let p00 = Vec3::new(x0, 0.0, z0);
                        let p10 = Vec3::new(x1, 0.0, z0);
                        let p11 = Vec3::new(x1, 0.0, z1);
                        let p01 = Vec3::new(x0, 0.0, z1);
                        self.push_tri(p00, p01, p11, water_color, water_mask);
                        self.push_tri(p00, p11, p10, water_color, water_mask);
                    }
                }
            }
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
                    let (s, c) = sin_cos(i as f32 * std::f32::consts::PI / 12.);
                    let next = center + (x * (c * 0.3) + Vec3::Y * (0.5 + s * 0.3)) * sign;
                    DebugDraw3d::line(self, last, next, amber);
                    last = next;
                }
            }
        }
    }

    // Outward-wound CCW solid capsule matching the virtual character collider (r = 0.3, half_h = 0.5).
    pub fn character_solid(&mut self, center: Vec3) {
        let amber = 0xffb040ff;
        let r = 0.3_f32;
        let half_h = 0.5_f32;
        let a = center - Vec3::Y * half_h;
        let b = center + Vec3::Y * half_h;
        let top_pole = b + Vec3::Y * r;
        let bot_pole = a - Vec3::Y * r;
        let sectors = 12usize;
        let cap_bands = 3usize;
        let dir = |sec: usize| -> Vec3 {
            let (s, c) = sin_cos((sec % sectors) as f32 * (std::f32::consts::TAU / sectors as f32));
            Vec3::new(s, 0.0, c)
        };
        let cap_pt = |origin: Vec3, pole: Vec3, band: usize, sec: usize| -> Vec3 {
            let lat = (band as f32 / cap_bands as f32) * std::f32::consts::FRAC_PI_2;
            let (sl, cl) = sin_cos(lat);
            origin + (dir(sec) * cl + pole * sl) * r
        };
        for sec in 0..sectors {
            let next = (sec + 1) % sectors;
            let a0 = a + dir(sec) * r;
            let a1 = a + dir(next) * r;
            let b0 = b + dir(sec) * r;
            let b1 = b + dir(next) * r;
            DebugDraw3d::triangle(self, a0, a1, b1, amber);
            DebugDraw3d::triangle(self, a0, b1, b0, amber);
            for band in 0..cap_bands {
                let p00 = cap_pt(b, Vec3::Y, band, sec);
                let p01 = cap_pt(b, Vec3::Y, band, next);
                if band + 1 == cap_bands {
                    DebugDraw3d::triangle(self, p00, p01, top_pole, amber);
                } else {
                    let p10 = cap_pt(b, Vec3::Y, band + 1, sec);
                    let p11 = cap_pt(b, Vec3::Y, band + 1, next);
                    DebugDraw3d::triangle(self, p00, p01, p11, amber);
                    DebugDraw3d::triangle(self, p00, p11, p10, amber);
                }
            }
            for band in 0..cap_bands {
                let hi0 = cap_pt(a, -Vec3::Y, band, sec);
                let hi1 = cap_pt(a, -Vec3::Y, band, next);
                if band + 1 == cap_bands {
                    DebugDraw3d::triangle(self, bot_pole, hi1, hi0, amber);
                } else {
                    let lo0 = cap_pt(a, -Vec3::Y, band + 1, sec);
                    let lo1 = cap_pt(a, -Vec3::Y, band + 1, next);
                    DebugDraw3d::triangle(self, lo0, lo1, hi1, amber);
                    DebugDraw3d::triangle(self, lo0, hi1, hi0, amber);
                }
            }
        }
    }

    // Outward-wound CCW cylindrical tires matching the virtual vehicle wheel poses (local axle = Y).
    pub fn vehicle_solid(&mut self, world: &World3d, car: &VehicleController3d) {
        let mint = 0x45efb5ff;
        let sectors = 12usize;
        for (i, wheel) in car.descriptor().wheels.iter().enumerate() {
            let Ok(pose) = car.wheel_transform(world, i) else {
                continue;
            };
            let r = wheel.radius;
            let hw = wheel.width * 0.5;
            let top = pose.p + pose.q.rotate(Vec3::new(0., hw, 0.));
            let bot = pose.p + pose.q.rotate(Vec3::new(0., -hw, 0.));
            let ring_pt = |y: f32, sec: usize| -> Vec3 {
                let (s, c) =
                    sin_cos((sec % sectors) as f32 * (std::f32::consts::TAU / sectors as f32));
                pose.p + pose.q.rotate(Vec3::new(c * r, y, s * r))
            };
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let b0 = ring_pt(-hw, sec);
                let b1 = ring_pt(-hw, next);
                let t0 = ring_pt(hw, sec);
                let t1 = ring_pt(hw, next);
                DebugDraw3d::triangle(self, b0, t0, t1, mint);
                DebugDraw3d::triangle(self, b0, t1, b1, mint);
                DebugDraw3d::triangle(self, top, t1, t0, mint);
                DebugDraw3d::triangle(self, bot, b0, b1, mint);
            }
        }
    }

    // Virtual wheels live outside rigid fixtures. Trace struts, spinning rims, and tire contacts.
    pub fn vehicle(&mut self, world: &World3d, car: &VehicleController3d, draw_rims: bool) {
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
            if draw_rims {
                let hw = wheel.width * 0.5;
                for side in [-hw, hw] {
                    let mut prev = pose.p + pose.q.rotate(Vec3::new(r, side, 0.));
                    for step in 1..=12 {
                        let (s, c) = sin_cos(step as f32 * std::f32::consts::TAU / 12.);
                        let next = pose.p + pose.q.rotate(Vec3::new(c * r, side, s * r));
                        DebugDraw3d::line(self, prev, next, mint);
                        prev = next;
                    }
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
