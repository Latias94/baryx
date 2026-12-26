use crate::{
    Res,
    car2d::Car2d,
    scenes::{
        Anime, BASIN_ORIGIN, HAIR_LOCK_SEGS, HAIR_TWIN_SEGS, SKIRT_COLS, SKIRT_LAYER_VERTS,
        SKIRT_ROWS, anime_leg_joints,
    },
};
use baryx_2d::{DebugDraw2d, Vec2};
use baryx_3d::{DebugDraw3d, PhysicsError, Quat, Shape3d, ShapeId, Vec3, VoxelGrid3d, World3d};
use baryx_vehicle::VehicleController3d;
use verim::math::{abs_f32, max_f32, sin_cos};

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
        if let Some(anime) = &mut space.anime {
            self.anime(anime, tick, flags);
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

    pub fn car2d(&mut self, car: &Car2d, tick: u32, flags: baryx_2d::DebugDrawFlags) {
        car.world.debug_draw(flags, self);

        if flags.bodies {
            // Highlight smooth rolling Chain2d terrain ridge + subtle ground ribs.
            let ridge = 0x42cf_baff;
            let rib = 0x265b_7288;
            for seg in car.terrain_pts.windows(2) {
                DebugDraw2d::line(self, seg[0], seg[1], ridge);
                if flags.shape_mode.draws_solid() {
                    let mid = (seg[0] + seg[1]) * 0.5;
                    DebugDraw2d::line(self, mid, mid - Vec2::Y * 0.45, rib);
                }
            }

            // Suspension zig-zag coil springs & spinning wheel spokes.
            let spring_color = 0xffb0_40ff;
            let spoke_color = 0x45ef_b5ff;
            if let Some(tf_c) = car.world.body_transform(car.chassis) {
                for i in 0..2 {
                    let mount = tf_c.transform_point(car.wheel_mounts[i]);
                    let Some(tf_w) = car.world.body_transform(car.wheels[i]) else {
                        continue;
                    };
                    let axis = tf_w.p - mount;
                    let len = axis.length();
                    if len > 1e-3 {
                        let dir = axis * (1.0 / len);
                        let perp = Vec2::new(-dir.y, dir.x);
                        let mut prev = mount;
                        let coils = 6usize;
                        for k in 1..coils {
                            let frac = k as f32 / coils as f32;
                            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                            let next = mount + axis * frac + perp * (0.09 * sign);
                            DebugDraw2d::line(self, prev, next, spring_color);
                            prev = next;
                        }
                        DebugDraw2d::line(self, prev, tf_w.p, spring_color);
                    }
                    // Cross spokes show wheel spin clearly.
                    let rx = tf_w.q.rotate(Vec2::X * 0.40);
                    let ry = tf_w.q.rotate(Vec2::Y * 0.40);
                    DebugDraw2d::line(self, tf_w.p - rx, tf_w.p + rx, spoke_color);
                    DebugDraw2d::line(self, tf_w.p - ry, tf_w.p + ry, spoke_color);
                    DebugDraw2d::point(self, tf_w.p, 4.5, spring_color);
                }
            }
        }

        // Expanding concentric shockwave rings + radial sparks on explode_2d blasts.
        for blast in &car.blasts {
            let age = tick.wrapping_sub(blast.tick);
            if age <= 28 {
                let frac = age as f32 / 28.0;
                let r_outer = 0.65 + frac * 2.55;
                let r_inner = r_outer * 0.64;
                let outer_col = if age < 10 {
                    0xffe0_66ff
                } else if age < 20 {
                    0xffd1_66ff
                } else {
                    0xff7b_29ff
                };
                let inner_col = if age < 12 { 0xffb0_40ff } else { 0xff46_60ff };
                let segs = 24usize;
                let mut prev_out = blast.pos + Vec2::new(r_outer, 0.0);
                let mut prev_in = blast.pos + Vec2::new(r_inner, 0.0);
                for k in 1..=segs {
                    let (s, c) = sin_cos(k as f32 * core::f32::consts::TAU / segs as f32);
                    let cur_out = blast.pos + Vec2::new(c * r_outer, s * r_outer);
                    let cur_in = blast.pos + Vec2::new(c * r_inner, s * r_inner);
                    DebugDraw2d::line(self, prev_out, cur_out, outer_col);
                    DebugDraw2d::line(self, prev_in, cur_in, inner_col);
                    prev_out = cur_out;
                    prev_in = cur_in;
                }
                let spark_count = 8usize;
                let spark_start = r_outer * 0.42;
                let spark_end = r_outer * 1.18;
                let spark_phase = frac * 0.35;
                for s_idx in 0..spark_count {
                    let ang =
                        spark_phase + s_idx as f32 * core::f32::consts::TAU / spark_count as f32;
                    let (sa, ca) = sin_cos(ang);
                    let dir = Vec2::new(ca, sa);
                    let tip = blast.pos + dir * spark_end;
                    DebugDraw2d::line(self, blast.pos + dir * spark_start, tip, outer_col);
                    DebugDraw2d::point(self, tip, 4.5 * (1.0 - frac * 0.5), inner_col);
                }
                DebugDraw2d::point(self, blast.pos, 7.5 * (1.0 - frac * 0.55), 0xff46_60ff);
            }
        }
    }

    fn ortho_pair(axis: Vec3) -> (Vec3, Vec3) {
        let n = axis.normalize_or_zero();
        let up = if abs_f32(n.y) < 0.9 { Vec3::Y } else { Vec3::X };
        let u = n.cross(up).normalize_or_zero();
        let v = n.cross(u);
        (u, v)
    }

    pub(crate) fn tapered_capsule_solid(&mut self, a: Vec3, b: Vec3, ra: f32, rb: f32, color: u32) {
        let axis = b - a;
        let (u, v, n) = if axis.length_squared() > 1e-8 {
            let n = axis.normalize_or_zero();
            let (u, v) = Self::ortho_pair(n);
            (u, v, n)
        } else {
            (Vec3::Z, Vec3::X, Vec3::Y)
        };
        let sectors = 10usize;
        let ring = |c: Vec3, r: f32, sec: usize| -> Vec3 {
            let (s, cs) =
                sin_cos((sec % sectors) as f32 * (core::f32::consts::TAU / sectors as f32));
            c + (u * cs + v * s) * r
        };
        let pole_a = a - n * ra;
        let pole_b = b + n * rb;
        for sec in 0..sectors {
            let next = (sec + 1) % sectors;
            let a0 = ring(a, ra, sec);
            let a1 = ring(a, ra, next);
            let b0 = ring(b, rb, sec);
            let b1 = ring(b, rb, next);
            DebugDraw3d::triangle(self, a0, a1, b1, color);
            DebugDraw3d::triangle(self, a0, b1, b0, color);
            DebugDraw3d::triangle(self, pole_b, b0, b1, color);
            DebugDraw3d::triangle(self, pole_a, a1, a0, color);
        }
    }

    fn tapered_capsule_wire(&mut self, a: Vec3, b: Vec3, ra: f32, rb: f32, color: u32) {
        let axis = b - a;
        let (u, v) = if axis.length_squared() > 1e-8 {
            Self::ortho_pair(axis)
        } else {
            (Vec3::X, Vec3::Z)
        };
        let segs = 12usize;
        let mut draw_ring = |c: Vec3, r: f32| {
            let mut prev = c + u * r;
            for k in 1..=segs {
                let (s, cs) = sin_cos(k as f32 * core::f32::consts::TAU / segs as f32);
                let cur = c + (u * cs + v * s) * r;
                DebugDraw3d::line(self, prev, cur, color);
                prev = cur;
            }
        };
        draw_ring(a, ra);
        draw_ring(b, rb);
        for d in [u, -u, v, -v] {
            DebugDraw3d::line(self, a + d * ra, b + d * rb, color);
        }
    }

    pub(crate) fn sphere_solid(&mut self, center: Vec3, r: f32, color: u32) {
        let sectors = 12usize;
        let bands = 6usize;
        let pt = |band: usize, sec: usize| -> Vec3 {
            let lat = -core::f32::consts::FRAC_PI_2
                + (band as f32 / bands as f32) * core::f32::consts::PI;
            let lon = (sec % sectors) as f32 * (core::f32::consts::TAU / sectors as f32);
            let (sl, cl) = sin_cos(lat);
            let (so, co) = sin_cos(lon);
            center + Vec3::new(cl * co, sl, cl * so) * r
        };
        for band in 0..bands {
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let p00 = pt(band, sec);
                let p01 = pt(band, next);
                let p10 = pt(band + 1, sec);
                let p11 = pt(band + 1, next);
                if band > 0 {
                    DebugDraw3d::triangle(self, p00, p11, p01, color);
                }
                if band + 1 < bands {
                    DebugDraw3d::triangle(self, p00, p10, p11, color);
                }
            }
        }
    }

    fn anime(&mut self, anime: &mut Anime, tick: u32, flags: baryx_3d::DebugDrawFlags) {
        let tf = anime.frame;
        let world_pt = |p: Vec3| tf.p + tf.q.rotate(p);

        if flags.bodies {
            let draw_solid = flags.shape_mode.draws_solid();
            let draw_wire = flags.shape_mode.draws_wireframe();

            // Palette: crisp stylized anime sailor-idol silhouette.
            let skin = 0xffe3_d3ff;
            let blouse = 0xf4f7_ffff;
            let navy = 0x243b_6bff;
            let bow_coral = 0xff54_7cff;
            let hair_cap = 0x30d4_e8ff;
            let hair_bang = 0x4ae6_f6ff;
            let eye_navy = 0x1e2e_5cff;
            let sock_white = 0xf0f4_ffff;
            let shoe_navy = 0x2434_54ff;
            let wire_col = 0x89b0_ccff;

            let draw_limb = |g: &mut Self, a: Vec3, b: Vec3, ra: f32, rb: f32, col: u32| {
                let (wa, wb) = (world_pt(a), world_pt(b));
                if draw_solid {
                    g.tapered_capsule_solid(wa, wb, ra, rb, col);
                }
                if draw_wire {
                    g.tapered_capsule_wire(wa, wb, ra, rb, wire_col);
                }
            };

            // 1. Stylized torso: cinched waist + sailor blouse + navy sailor collar + chest bow + neck.
            draw_limb(
                self,
                Vec3::new(0.0, 0.01, 0.0),
                Vec3::new(0.0, 0.21, 0.0),
                0.086,
                0.072,
                blouse,
            );
            draw_limb(
                self,
                Vec3::new(0.0, 0.21, 0.0),
                Vec3::new(0.0, 0.42, 0.0),
                0.074,
                0.098,
                blouse,
            );
            // Sailor shoulder yoke / collar.
            draw_limb(
                self,
                Vec3::new(-0.115, 0.40, -0.01),
                Vec3::new(0.115, 0.40, -0.01),
                0.044,
                0.044,
                navy,
            );
            // Back sailor collar flap + front coral sailor ribbon bow.
            if draw_solid {
                let c_tl = world_pt(Vec3::new(0.11, 0.42, -0.06));
                let c_tr = world_pt(Vec3::new(-0.11, 0.42, -0.06));
                let c_bl = world_pt(Vec3::new(0.10, 0.27, -0.105));
                let c_br = world_pt(Vec3::new(-0.10, 0.27, -0.105));
                self.push_tri(c_tl, c_tr, c_br, navy, TRI_EDGE_DOUBLE_SIDED | 1 | 2);
                self.push_tri(c_tl, c_br, c_bl, navy, TRI_EDGE_DOUBLE_SIDED | 2 | 4);
                // Front sailor V-collar accent + coral chest bow.
                let v_l = world_pt(Vec3::new(0.085, 0.42, 0.085));
                let v_r = world_pt(Vec3::new(-0.085, 0.42, 0.085));
                let v_mid = world_pt(Vec3::new(0.0, 0.30, 0.112));
                self.push_tri(v_l, v_r, v_mid, navy, TRI_EDGE_DOUBLE_SIDED | 1 | 2);
                let b_c = world_pt(Vec3::new(0.0, 0.31, 0.118));
                let b_lt = world_pt(Vec3::new(0.065, 0.34, 0.125));
                let b_lb = world_pt(Vec3::new(0.055, 0.24, 0.122));
                let b_rt = world_pt(Vec3::new(-0.065, 0.34, 0.125));
                let b_rb = world_pt(Vec3::new(-0.055, 0.24, 0.122));
                self.push_tri(b_c, b_lt, b_lb, bow_coral, TRI_EDGE_DOUBLE_SIDED | 1 | 2);
                self.push_tri(b_c, b_rb, b_rt, bow_coral, TRI_EDGE_DOUBLE_SIDED | 1 | 2);
            }
            // Slender porcelain neck.
            draw_limb(
                self,
                Vec3::new(0.0, 0.43, 0.0),
                Vec3::new(0.0, 0.52, 0.0),
                0.035,
                0.031,
                skin,
            );

            // 2. Head, sculpted cyan hair crown + bangs + front anime eyes + coral-gold hair ties.
            let head_c = Vec3::new(0.0, 0.62, 0.0);
            let w_head = world_pt(head_c);
            if draw_solid {
                self.sphere_solid(w_head, 0.116, skin);
                // Stylized cyan hair cap (slightly offset up & back so porcelain face shines on +Z).
                self.sphere_solid(world_pt(Vec3::new(0.0, 0.648, -0.024)), 0.122, hair_cap);
                // Sculpted front fringe bangs framing the forehead.
                for &(bx, by_tip, bw) in &[
                    (-0.062_f32, 0.625_f32, 0.032_f32),
                    (-0.020, 0.615, 0.030),
                    (0.022, 0.618, 0.030),
                    (0.062, 0.628, 0.032),
                ] {
                    let top_l = world_pt(Vec3::new(bx - bw * 0.65, 0.728, 0.088));
                    let top_r = world_pt(Vec3::new(bx + bw * 0.65, 0.728, 0.088));
                    let tip = world_pt(Vec3::new(bx, by_tip, 0.122));
                    self.push_tri(top_l, top_r, tip, hair_bang, TRI_EDGE_DOUBLE_SIDED | 1 | 2);
                }
                // Crisp front-facing anime eyes + twin-tail scrunchies.
                for side in [-1.0_f32, 1.0_f32] {
                    self.sphere_solid(
                        world_pt(Vec3::new(0.042 * side, 0.608, 0.106)),
                        0.017,
                        eye_navy,
                    );
                    self.sphere_solid(
                        world_pt(Vec3::new(0.046 * side, 0.614, 0.119)),
                        0.006,
                        0xffff_ffff,
                    );
                    // Coral-pink scrunchie at each twin-tail root.
                    self.sphere_solid(
                        world_pt(Vec3::new(0.124 * side, 0.672, -0.042)),
                        0.034,
                        bow_coral,
                    );
                }
            }
            if draw_wire {
                self.tapered_capsule_wire(w_head, w_head, 0.116, 0.116, wire_col);
            }

            // 3. Articulated arms (puff-sleeve upper arm + slender skin forearm) & slender legs
            //    (strictly inside the wider physics leg capsules -> guaranteed zero skirt clipping).
            for (side, pitch) in [
                (1.0_f32, anime.left_leg_pitch),
                (-1.0_f32, anime.right_leg_pitch),
            ] {
                let (hip, knee, ankle) = anime_leg_joints(side, pitch);
                // Split thigh into 2 segments so Canvas 2D centroid depth-sorting stays razor-sharp.
                let mid_thigh = hip.lerp(knee, 0.5);
                draw_limb(self, hip, mid_thigh, 0.048, 0.042, skin);
                draw_limb(self, mid_thigh, knee, 0.042, 0.036, skin);
                // Upper shin skin + white knee-high sock + navy Mary-Jane shoe.
                let sock_top = knee.lerp(ankle, 0.24);
                draw_limb(self, knee, sock_top, 0.035, 0.033, skin);
                draw_limb(self, sock_top, ankle, 0.033, 0.025, sock_white);
                let toe = ankle + Vec3::new(0.0, -0.022, 0.068);
                draw_limb(
                    self,
                    ankle + Vec3::new(0.0, -0.018, -0.018),
                    toe,
                    0.029,
                    0.025,
                    shoe_navy,
                );

                // Articulated swinging arm (white puff sleeve + graceful elbow bend + hand).
                let shoulder = Vec3::new(0.140 * side, 0.405, 0.0);
                let arm_ang = -side * anime.arm_swing;
                let (sa, ca) = sin_cos(arm_ang);
                let elbow = shoulder + Vec3::new(0.045 * side, -ca * 0.23, sa * 0.23);
                let (sf, cf) = sin_cos(arm_ang + 0.32);
                let hand = elbow + Vec3::new(0.025 * side, -cf * 0.22, sf * 0.22);
                draw_limb(self, shoulder, elbow, 0.038, 0.028, blouse);
                draw_limb(self, elbow, hand, 0.026, 0.020, skin);
            }

            // 4. 2-layer pleated skirt (inner cream petticoat + outer sakura pleated skirt + white hem).
            let skirt_faces = anime.skirt.asset().faces().to_vec();
            let skirt_pos = anime.skirt.particle_positions().to_vec();
            let hem_row_start = (SKIRT_ROWS - 2) * SKIRT_COLS;
            if draw_solid {
                for (fi, &[a, b, c]) in skirt_faces.iter().enumerate() {
                    let is_outer = a >= SKIRT_LAYER_VERTS;
                    let col = if !is_outer {
                        0xfff0_f6ff
                    } else {
                        let local_v = a - SKIRT_LAYER_VERTS;
                        if local_v >= hem_row_start {
                            // Crisp pastel-white hem stripe highlighting skirt silhouette & folds.
                            0xffe6_f2ff
                        } else if (local_v % SKIRT_COLS + (fi & 1)).is_multiple_of(2) {
                            0xff6e_9eff
                        } else {
                            0xff99_bdff
                        }
                    };
                    self.push_tri(
                        skirt_pos[a],
                        skirt_pos[b],
                        skirt_pos[c],
                        col,
                        TRI_EDGE_DOUBLE_SIDED | 1 | 2,
                    );
                }
            }
            if draw_wire {
                for e in anime.skirt.asset().distance_constraints() {
                    let [a, b] = e.vertices;
                    let col = if a >= SKIRT_LAYER_VERTS {
                        0xff7a_a8ff
                    } else {
                        0xd8cc_ffff
                    };
                    DebugDraw3d::line(self, skirt_pos[a], skirt_pos[b], col);
                }
            }

            // 5. Anisotropic flowing golden-coral back waist ribbon (`cloth_anisotropic`).
            let ribbon_faces = anime.ribbon.asset().faces().to_vec();
            let ribbon_pos = anime.ribbon.particle_positions().to_vec();
            if draw_solid {
                for &[a, b, c] in &ribbon_faces {
                    self.push_tri(
                        ribbon_pos[a],
                        ribbon_pos[b],
                        ribbon_pos[c],
                        0xffbe_55ff,
                        TRI_EDGE_DOUBLE_SIDED | 1 | 2,
                    );
                }
            }
            if draw_wire {
                for e in anime.ribbon.asset().distance_constraints() {
                    let [a, b] = e.vertices;
                    DebugDraw3d::line(self, ribbon_pos[a], ribbon_pos[b], 0xffbe_55ff);
                }
            }

            // 6. Cosserat rod twin-tails, cheek side-locks & back hair rendered as volumetric
            //    3D V-folded tapered strands using Bishop frames (visible from every orbit angle).
            let rods = anime.hair.asset().rod_stretch_shear_constraints().to_vec();
            let hair_pos = anime.hair.particle_positions().to_vec();
            let mut rod_rots = vec![Quat::IDENTITY; rods.len()];
            let _ = anime.hair.read_rod_rotations(&mut rod_rots);

            let twin_end = HAIR_TWIN_SEGS * 2;
            let lock_end = twin_end + HAIR_LOCK_SEGS * 2;
            for (ri, rod) in rods.iter().enumerate() {
                let [v0, v1] = rod.vertices;
                let p0 = hair_pos[v0];
                let p1 = hair_pos[v1];
                let (seg_idx, seg_total, base_w, ridge_h, col) = if ri < twin_end {
                    let local_i = ri % HAIR_TWIN_SEGS;
                    let frac = local_i as f32 / HAIR_TWIN_SEGS as f32;
                    let c = if frac < 0.35 {
                        0x38e4_f4ff
                    } else if frac < 0.72 {
                        0x49ee_f8ff
                    } else {
                        0x7ce8_ffff
                    };
                    (local_i, HAIR_TWIN_SEGS, 0.048_f32, 0.022_f32, c)
                } else if ri < lock_end {
                    let local_i = (ri - twin_end) % HAIR_LOCK_SEGS;
                    (local_i, HAIR_LOCK_SEGS, 0.026, 0.011, 0x52e6_f8ff)
                } else {
                    let local_i = ri - lock_end;
                    let total = rods.len() - lock_end;
                    (local_i, total.max(1), 0.052, 0.016, 0x2ec8_e0ff)
                };

                if draw_solid {
                    let f0 = seg_idx as f32 / seg_total as f32;
                    let f1 = (seg_idx + 1) as f32 / seg_total as f32;
                    // Smooth taper down to a crisp pointed anime hair tip.
                    let t0 = 1.0 - 0.82 * f0 * f0;
                    let t1 = 1.0 - 0.88 * f1 * f1;
                    let side = rod_rots[ri].rotate(Vec3::X);
                    let up = rod_rots[ri].rotate(Vec3::Y);
                    let w0 = base_w * t0;
                    let w1 = base_w * t1;
                    let h0 = ridge_h * t0;
                    let h1 = ridge_h * t1;

                    let l0 = p0 - side * w0 - up * (h0 * 0.35);
                    let r0 = p0 + side * w0 - up * (h0 * 0.35);
                    let m0 = p0 + up * h0;
                    let l1 = p1 - side * w1 - up * (h1 * 0.35);
                    let r1 = p1 + side * w1 - up * (h1 * 0.35);
                    let m1 = p1 + up * h1;

                    // Left facet + right facet of the 3D V-folded strand so it never vanishes edge-on.
                    self.push_tri(l0, m0, m1, col, TRI_EDGE_DOUBLE_SIDED | 1 | 2);
                    self.push_tri(l0, m1, l1, col, TRI_EDGE_DOUBLE_SIDED | 2 | 4);
                    self.push_tri(m0, r0, r1, col, TRI_EDGE_DOUBLE_SIDED | 1 | 2);
                    self.push_tri(m0, r1, m1, col, TRI_EDGE_DOUBLE_SIDED | 2 | 4);
                }
                if draw_wire {
                    DebugDraw3d::line(self, p0, p1, col);
                }
            }
            // Golden accents centered on the two twin-tail scrunchies.
            let left_root = 0usize;
            let right_root = HAIR_TWIN_SEGS + 1;
            for root_idx in [left_root, right_root] {
                if let Some(&p) = hair_pos.get(root_idx) {
                    DebugDraw3d::point(self, p, 5.5, 0xffd2_5aff);
                }
            }
        }

        // Swirling wind streamlines when Spin Gust or a wind pulse is active.
        if anime.spin_gust || anime.gust_ticks > 0 {
            let phase = (tick as f32) * 0.14;
            for ring_i in 0..3usize {
                let y = 0.45 + ring_i as f32 * 0.42;
                let r = 0.72 + ring_i as f32 * 0.14;
                let base_ang = phase + ring_i as f32 * 2.1;
                for seg in 0..6 {
                    let a0 = base_ang + seg as f32 * 0.24;
                    let a1 = a0 + 0.22;
                    let (s0, c0) = sin_cos(a0);
                    let (s1, c1) = sin_cos(a1);
                    let p0 = Vec3::new(tf.p.x + c0 * r, y, tf.p.z + s0 * r);
                    let p1 = Vec3::new(tf.p.x + c1 * r, y + 0.03, tf.p.z + s1 * r);
                    DebugDraw3d::line(self, p0, p1, 0x72ea_f4bb);
                }
            }
        }

        if flags.center_of_mass || flags.joint_limits {
            anime.skirt.debug_draw(self);
            anime.hair.debug_draw(self);
        }
    }
}
