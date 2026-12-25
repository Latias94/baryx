use crate::{DT, Res};
use baryx_3d::*;
use baryx_character::{CharacterVirtual3d, UpdateSettings};
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use baryx_softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
use baryx_vehicle::{
    DifferentialDesc, DifferentialKind, Gear, SteeringSettings, VehicleController3d, VehicleDesc3d,
    VehicleInput, WheelDesc3d,
};
use verim::math::{clamp_f32, sin_cos};

pub struct Space {
    pub scene: u32,
    pub world: World3d,
    pub snapshot: World3dSnapshot,
    pub walker: Option<Walker>,
    pub doll: Option<RagdollPool3d>,
    pub vehicle: Option<VehicleController3d>,
    pub cloth: Option<SoftBodyController3d>,
    pub water: Option<Water>,
    pub terrain: Option<crate::draw::Terrain>,
    pub fractures: Vec<Fracture>,
    saved_fractures: Vec<Fracture>,
}

pub struct Water {
    pub surface: BuoyancySurface3d,
    bodies: Vec<BodyId>,
}

#[derive(Clone, Copy)]
pub struct Fracture {
    pub position: Vec3,
    pub tick: u32,
}

pub struct Walker {
    pub actor: CharacterVirtual3d,
    pub saved: Vec<u8>,
    platform: BodyId,
    commands: CommandBuffer3d,
}

fn block(world: &mut World3d, body: BodyDesc3d, half: Vec3) -> Res<BodyId> {
    let id = world.create_body(body)?;
    world.attach_shape(id, ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half)?)))?;
    Ok(id)
}

impl Space {
    pub fn new(scene: u32) -> Res<Self> {
        let mut world = World3d::new();
        let mut walker = None;
        let mut doll = None;
        let mut vehicle = None;
        let mut cloth = None;
        let mut water = None;
        let mut terrain = None;
        let floor_half = if scene == 6 {
            Vec3::new(9., 0.2, 12.)
        } else {
            Vec3::new(9., 0.2, 7.)
        };
        if scene != 11 {
            let floor = if scene == 9 { -3. } else { 0. };
            block(
                &mut world,
                BodyDesc3d::static_at(Vec3::Y * (floor - 0.2)),
                floor_half,
            )?;
        }
        match scene {
            1 => {
                world.set_config(SolverConfig {
                    substeps: 8,
                    ..Default::default()
                })?;
                for i in 0..50 {
                    block(
                        &mut world,
                        BodyDesc3d::dynamic_at(Vec3::Y * (0.2 + i as f32 * 0.4)),
                        Vec3::new(0.92, 0.2, 0.92),
                    )?;
                }
            }
            3 => {
                for i in 0..6 {
                    let h = (i + 1) as f32 * 0.1;
                    block(
                        &mut world,
                        BodyDesc3d::static_at(Vec3::new(-3.5 + i as f32, h, 0.)),
                        Vec3::new(0.5, h, 1.2),
                    )?;
                }
                let platform = block(
                    &mut world,
                    BodyDesc3d::kinematic_at(Vec3::new(3.5, 1., 0.)),
                    Vec3::new(1.5, 0.2, 1.2),
                )?;
                walker = Some(Walker {
                    actor: Walker::start()?,
                    platform,
                    saved: Vec::new(),
                    commands: CommandBuffer3d::new(0, 0, 1),
                });
            }
            4 => {
                let asset = RagdollAsset3d::humanoid_preset()?;
                let origin = BodyPose3d::new(Vec3::Y * 2.2, Quat::from_axis_angle(Vec3::Z, 0.4));
                let mut animation = vec![origin; asset.bones().len()];
                asset.write_bind_poses(origin, &mut animation)?;
                let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin)?;
                pool.spawn(&mut world, RagdollMode::Dynamic, &animation, &animation, DT)?;
                doll = Some(pool);
            }
            6 => {
                // Four low speed bumps along Z to exercise independent wheel suspension.
                for z in [-3.0, -1.0, 1.0, 3.0] {
                    block(
                        &mut world,
                        BodyDesc3d::static_at(Vec3::new(0., 0.04, z)),
                        Vec3::new(3.6, 0.04, 0.35),
                    )?;
                }
                let chassis =
                    world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0., 0.9, -5.0)))?;
                let half = Vec3::new(0.8, 0.22, 1.45);
                let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half)?));
                hull.density = 1200.0 / (8.0 * half.x * half.y * half.z);
                world.attach_shape(chassis, hull)?;

                let wheels =
                    [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)].map(|(x, z)| {
                        let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
                        wheel.steer = z > 0.0;
                        wheel
                    });
                let mut desc = VehicleDesc3d::new(wheels.into());
                desc.steering = SteeringSettings::Ackermann {
                    max_angle: 0.55,
                    wheelbase: 2.5,
                };
                desc.differentials.push(DifferentialDesc {
                    left: 2,
                    right: 3,
                    kind: DifferentialKind::Open,
                    torque_share: 1.0,
                });
                vehicle = Some(VehicleController3d::register(&mut world, 1, chassis, desc)?);
            }
            8 => cloth = Some(trampoline(&mut world)?),
            9 => water = Some(Water::new(&mut world)?),
            11 => terrain = Some(basin(&mut world)?),
            7 | 10 => {
                // Pre-sagged eight-plank revolute suspension bridge with natural slack and damping.
                world.set_config(SolverConfig {
                    substeps: 8,
                    ..Default::default()
                })?;
                let angles = [-0.28_f32, -0.20, -0.12, -0.04, 0.04, 0.12, 0.20, 0.28];
                let half_span: f32 = angles.iter().map(|a| sin_cos(*a).1).sum::<f32>() * 0.5;
                let pillar_y = 1.3;
                let anchor_y = 2.48;
                let left = block(
                    &mut world,
                    BodyDesc3d::static_at(Vec3::new(-half_span - 0.5, pillar_y, 0.)),
                    Vec3::new(0.5, pillar_y, 1.1),
                )?;
                let right = block(
                    &mut world,
                    BodyDesc3d::static_at(Vec3::new(half_span + 0.5, pillar_y, 0.)),
                    Vec3::new(0.5, pillar_y, 1.1),
                )?;
                let hinge_rot = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
                let mut prev = left;
                let mut cursor = Vec3::new(-half_span, anchor_y, 0.);
                for (i, &angle) in angles.iter().enumerate() {
                    let (s, c) = sin_cos(angle);
                    let dir = Vec3::new(c, s, 0.);
                    let mut desc = BodyDesc3d::dynamic_at(cursor + dir * 0.5);
                    desc.rotation = Quat::from_axis_angle(Vec3::Z, angle);
                    desc.linear_damping = 0.4;
                    desc.angular_damping = 1.5;
                    let plank = world.create_body(desc)?;
                    let mut shape =
                        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(0.46, 0.08, 0.9))?));
                    shape.density = 1.6;
                    world.attach_shape(plank, shape)?;
                    let anchor_a = if i == 0 {
                        Vec3::new(0.5, anchor_y - pillar_y, 0.)
                    } else {
                        Vec3::new(0.5, 0., 0.)
                    };
                    let hinge = JointDesc3d::revolute(
                        prev,
                        plank,
                        JointFrame3d {
                            local_anchor_a: anchor_a,
                            local_anchor_b: Vec3::new(-0.5, 0., 0.),
                            local_rot_a: hinge_rot,
                            local_rot_b: hinge_rot,
                        },
                        None,
                        None,
                    );
                    // Leave the abutments intact. The middle pin is the weakest link, with
                    // stronger outer pins so the boulder snaps the center first and cascades outward.
                    world.create_joint(if scene == 10 && i > 0 {
                        hinge.with_break_force(if i == 4 {
                            230.
                        } else if i == 3 || i == 5 {
                            900.
                        } else {
                            1600.
                        })
                    } else {
                        hinge
                    })?;
                    prev = plank;
                    cursor += dir;
                }
                world.create_joint(JointDesc3d::revolute(
                    prev,
                    right,
                    JointFrame3d {
                        local_anchor_a: Vec3::new(0.5, 0., 0.),
                        local_anchor_b: Vec3::new(-0.5, anchor_y - pillar_y, 0.),
                        local_rot_a: hinge_rot,
                        local_rot_b: hinge_rot,
                    },
                    None,
                    None,
                ))?;
                for i in 0..3 {
                    block(
                        &mut world,
                        BodyDesc3d::dynamic_at(Vec3::new((i as f32 - 1.0) * 1.1, 2.55, 0.)),
                        Vec3::splat(0.36),
                    )?;
                }
            }
            _ => {
                let rows = if scene == 0 { 9 } else { 5 };
                for row in 0..rows {
                    let width = rows - row;
                    for i in 0..width {
                        let p = Vec3::new(
                            (i as f32 - (width - 1) as f32 * 0.5) * 1.08,
                            row as f32 + 0.5,
                            0.,
                        );
                        block(&mut world, BodyDesc3d::dynamic_at(p), Vec3::splat(0.5))?;
                    }
                }
            }
        }
        Ok(Self {
            scene,
            world,
            snapshot: World3dSnapshot::default(),
            walker,
            doll,
            vehicle,
            cloth,
            water,
            terrain,
            fractures: Vec::new(),
            saved_fractures: Vec::new(),
        })
    }
    pub fn capture(&mut self) {
        // WorldExtension includes the registered cloth, pins and XPBD state.
        self.world.capture_snapshot(&mut self.snapshot);
        if let Some(w) = &mut self.walker {
            w.actor.capture_state(&mut w.saved);
        }
        self.saved_fractures.clone_from(&self.fractures);
    }
    pub fn restore(&mut self) -> Res {
        self.world.restore_snapshot(&self.snapshot)?;
        if let Some(w) = &mut self.walker {
            w.actor.restore_state(&w.saved)?;
        }
        self.fractures.clone_from(&self.saved_fractures);
        if let Some(terrain) = &mut self.terrain {
            *terrain = crate::draw::Terrain::new(&self.world, terrain.shape)?;
        }
        Ok(())
    }
    pub fn step(&mut self, tick: u32) -> Res {
        if let Some(cloth) = &mut self.cloth {
            let breeze = sin_cos((tick % 240) as f32 * (std::f32::consts::TAU / 240.)).0;
            cloth.set_wind(Vec3::new(0.6, 1.8, 0.4) * breeze)?;
            return cloth.step(&mut self.world, DT);
        }
        if let Some(water) = &mut self.water {
            water.apply(&mut self.world)?;
        }
        if let Some(walker) = &mut self.walker {
            walker.update(&mut self.world, tick)?;
        }
        if let Some(car) = &mut self.vehicle {
            let phase = tick % 440;
            let x = self
                .world
                .body_transform(car.chassis())
                .map_or(0.0, |pose| pose.p.x);
            let center_steer = clamp_f32(-x * 0.14, -0.35, 0.35);
            let input = if phase < 25 {
                VehicleInput {
                    brake: 0.25,
                    ..Default::default()
                }
            } else if phase < 185 {
                VehicleInput {
                    throttle: 0.55,
                    steer: center_steer,
                    gear: Some(Gear::Forward(1)),
                    ..Default::default()
                }
            } else if phase < 235 {
                VehicleInput {
                    brake: 1.0,
                    ..Default::default()
                }
            } else if phase < 395 {
                VehicleInput {
                    throttle: 0.55,
                    steer: -center_steer,
                    gear: Some(Gear::Reverse),
                    ..Default::default()
                }
            } else {
                VehicleInput {
                    brake: 1.0,
                    ..Default::default()
                }
            };
            car.step(&mut self.world, DT, input)
        } else if let Some(pool) = &mut self.doll {
            pool.step(&mut self.world, DT)
        } else {
            self.world.step(DT)?;
            for event in self.world.broken_joints() {
                // Breakable links all start at the positive end of a one-metre plank.
                if let Some(pose) = self.world.body_transform(event.body_a) {
                    self.fractures.push(Fracture {
                        position: pose.p + pose.q.rotate(Vec3::X * 0.5),
                        tick,
                    });
                }
            }
            Ok(())
        }
    }
    pub fn active(&self) -> bool {
        self.doll
            .as_ref()
            .and_then(|p| p.instance(0))
            .is_some_and(|i| matches!(i.mode(), RagdollMode::ActiveDrive { .. }))
    }
    pub fn toggle(&mut self) -> Res {
        let mode = if self.active() {
            RagdollMode::Dynamic
        } else {
            RagdollMode::ActiveDrive {
                stiffness: 1400.,
                damping: 75.,
                max_torque: 290.,
            }
        };
        if let Some(pool) = &mut self.doll {
            pool.set_mode(&mut self.world, 0, mode)?;
            if matches!(mode, RagdollMode::ActiveDrive { .. }) {
                let mut target: Vec<_> = pool.asset().bones().iter().map(|b| b.bind_pose).collect();
                target[5].q = Quat::from_axis_angle(Vec3::X, -0.85);
                pool.set_active_target(0, &target)?;
            }
        }
        Ok(())
    }
    pub fn launch(&mut self, target: Vec3, direction: Vec3) -> Res {
        if (8..=10).contains(&self.scene) {
            let (width, depth, height, speed, density, shape) = match self.scene {
                8 => (
                    1.55,
                    1.55,
                    5.4,
                    5.,
                    2.,
                    Shape3d::Sphere(Sphere3d::try_new(0.42)?),
                ),
                9 => (
                    4.5,
                    2.6,
                    3.2,
                    0.,
                    500.,
                    Shape3d::Box(Box3d::try_new(Vec3::splat(0.38))?),
                ),
                _ => (
                    2.6,
                    0.35,
                    6.,
                    2.,
                    30.,
                    Shape3d::Box(Box3d::try_new(Vec3::new(0.62, 0.48, 0.55))?),
                ),
            };
            let mut desc = BodyDesc3d::dynamic_at(Vec3::new(
                clamp_f32(target.x, -width, width),
                height,
                clamp_f32(target.z, -depth, depth),
            ));
            desc.linear_velocity = -Vec3::Y * speed;
            attach(&mut self.world, desc, shape, density)?;
            return Ok(());
        }
        let mut body = BodyDesc3d::dynamic_at(target - direction * 6.);
        body.is_bullet = true;
        let id = self.world.create_body(body)?;
        let mut sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.46)?));
        sphere.density = 4.;
        self.world.attach_shape(id, sphere)?;
        self.world.apply_impulse(id, direction * 35. + Vec3::Y * 2.)
    }
}

fn attach(world: &mut World3d, body: BodyDesc3d, shape: Shape3d, density: f32) -> Res<BodyId> {
    let id = world.create_body(body)?;
    let mut desc = ShapeDesc3d::new(shape);
    desc.density = density;
    world.attach_shape(id, desc)?;
    Ok(id)
}

pub const SIDE: usize = 11;
pub fn pinned(i: usize) -> bool {
    let (x, z) = (i % SIDE, i / SIDE);
    x == 0 || z == 0 || x == SIDE - 1 || z == SIDE - 1
}

fn trampoline(world: &mut World3d) -> Res<SoftBodyController3d> {
    let asset = SoftBodyAsset3d::cloth_grid(SIDE, SIDE, 0.5, 0.045, 0.0004, 0.08)?;
    let pose = BodyPose3d::new(
        Vec3::new(-2.5, 2.4, -2.5),
        Quat::from_axis_angle(Vec3::X, -std::f32::consts::FRAC_PI_2),
    );
    let mut cloth = SoftBodyController3d::register(
        world,
        1,
        asset,
        pose,
        SoftBodyConfig3d {
            substeps: 3,
            damping: 1.2,
            restitution: 0.15,
            ..Default::default()
        },
    )?;
    for i in SIDE..SIDE * SIDE {
        if pinned(i) {
            let p = cloth.particle_positions()[i];
            cloth.set_particle_pin(i, p)?;
        }
    }
    attach(
        world,
        BodyDesc3d::dynamic_at(Vec3::Y * 5.),
        Shape3d::Sphere(Sphere3d::try_new(0.53)?),
        2.,
    )?;
    Ok(cloth)
}

impl Water {
    fn new(world: &mut World3d) -> Res<Self> {
        let mut surface = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.)?;
        surface.linear_drag = 2.2;
        surface.angular_drag = 2.8;
        let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5))?);
        for (position, shape, density, tilt) in [
            (Vec3::new(-3.4, 1.6, 0.8), cube.clone(), 500., 0.),
            (
                Vec3::new(-1.6, 2.6, -1.1),
                Shape3d::Sphere(Sphere3d::try_new(0.52)?),
                250.,
                0.,
            ),
            (
                Vec3::new(2.9, 1., -1.2),
                Shape3d::Cylinder(Cylinder3d::try_new(0.61, 0.46)?),
                700.,
                0.18,
            ),
            (
                Vec3::new(0.6, 1.2, 1.5),
                Shape3d::Box(Box3d::try_new(Vec3::new(1.45, 0.18, 0.65))?),
                420.,
                -0.32,
            ),
            (Vec3::new(3.3, 2., 1.4), cube, 2200., 0.),
        ] {
            let mut body = BodyDesc3d::dynamic_at(position);
            body.rotation = Quat::from_axis_angle(Vec3::Z, tilt);
            attach(world, body, shape, density)?;
        }
        Ok(Self {
            surface,
            bodies: Vec::new(),
        })
    }
    fn apply(&mut self, world: &mut World3d) -> Res {
        // A reversing current keeps the floats near the camera over long runs.
        let phase = (world.step_index() % 480) as f32 * (std::f32::consts::TAU / 480.);
        self.surface.fluid_velocity = Vec3::X * (0.12 * sin_cos(phase).0);
        self.bodies.clear();
        world.visit_bodies(|id, _| {
            if world.body_type(id) == Some(BodyType::Dynamic) {
                self.bodies.push(id);
            }
        });
        for &id in &self.bodies {
            world.apply_buoyancy_impulse(id, &self.surface, DT)?;
        }
        Ok(())
    }
}

const N: usize = 11;
pub const BASIN_ORIGIN: Vec3 = Vec3::new(-5.5, -0.65, -5.5);

fn grid_from_cells(mut solid: impl FnMut(usize, usize, usize) -> bool) -> Res<Shape3d> {
    let mut materials = vec![0; N * 3 * N];
    let mut occupied = vec![0; materials.len().div_ceil(8)];
    for z in 0..N {
        for x in 0..N {
            for y in 0..3 {
                if solid(x, y, z) {
                    let i = (z * 3 + y) * N + x;
                    occupied[i / 8] |= 1 << (i % 8);
                    materials[i] = y as u16 + 1;
                }
            }
        }
    }
    let grid = VoxelGrid3d::try_new(
        [N as u32, 3, N as u32],
        Vec3::new(1., 0.65, 1.),
        occupied,
        Some(materials),
    )?;
    Ok(Shape3d::Voxels(grid.into()))
}

impl Space {
    pub fn excavate(&mut self, origin: Vec3, dir: Vec3) -> Res {
        let terrain = self
            .terrain
            .as_mut()
            .ok_or(PhysicsError::InvalidParameter)?;
        self.world.sync_queries()?;
        let ray = Ray3d {
            origin,
            dir,
            max_t: 200.,
        };
        let filter = QueryFilter3d {
            body_types: 1,
            ..QueryFilter3d::ALL
        };
        let Some(hit) = self.world.query_view()?.cast_ray(ray, filter)? else {
            return Ok(());
        };
        let grid = terrain.grid(&self.world)?;
        let (x, y, z, _, _) = grid
            .decode_subshape_id(hit.subshape_id)
            .ok_or(PhysicsError::InvalidParameter)?;
        // Preserve the foundation and remove any overhang above a side hit.
        if y == 0 {
            return Ok(());
        }
        let shape = grid_from_cells(|i, j, k| {
            grid.is_solid(i as u32, j as u32, k as u32)
                && (i != x as usize || k != z as usize || j < y as usize)
        })?;
        self.world.replace_shape(terrain.shape, shape)?;
        *terrain = crate::draw::Terrain::new(&self.world, terrain.shape)?;
        Ok(())
    }
}

fn basin(world: &mut World3d) -> Res<crate::draw::Terrain> {
    let shape = grid_from_cells(|x, y, z| {
        let ring = x.abs_diff(N / 2).max(z.abs_diff(N / 2));
        y <= ring.saturating_sub(3)
    })?;
    let ground = world.create_body(BodyDesc3d::static_at(BASIN_ORIGIN))?;
    let mut floor = ShapeDesc3d::new(shape);
    floor.rolling_resistance = 0.04;
    let id = world.attach_shape(ground, floor)?;
    let terrain = crate::draw::Terrain::new(world, id)?;
    for i in 0..12 {
        let x = (i % 4) as f32 * 1.55 - 2.325;
        let z = (i / 4) as f32 * 1.6 - 1.6;
        let mut body = BodyDesc3d::dynamic_at(Vec3::new(x, 2. + (i % 5) as f32 * 0.55, z));
        body.angular_velocity = Vec3::new(0.35, 0., 1.2);
        body.angular_damping = 1.2;
        body.linear_damping = 0.45;
        let shape = match i % 4 {
            0 => Shape3d::Sphere(Sphere3d::try_new(0.43)?),
            3 => {
                body.rotation = Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2);
                body.angular_velocity = Vec3::Y * 1.5;
                body.position.x = 2.;
                body.position.z = (i / 4) as f32 * 2. - 2.;
                Shape3d::Capsule(Capsule3d::try_vertical(0.29, 0.33)?)
            }
            _ => Shape3d::Box(Box3d::try_new(Vec3::splat(0.44))?),
        };
        let id = world.create_body(body)?;
        let mut desc = ShapeDesc3d::new(shape);
        desc.rolling_resistance = 0.04;
        world.attach_shape(id, desc)?;
    }
    Ok(terrain)
}

impl Walker {
    fn start() -> Res<CharacterVirtual3d> {
        CharacterVirtual3d::new(Default::default(), Vec3::new(-5.5, 0.8, 0.))
    }
    fn update(&mut self, world: &mut World3d, tick: u32) -> Res {
        // Walk 9 m, then ride the lift for one complete cycle.
        let phase = tick % 480;
        if phase == 0 {
            self.actor = Self::start()?;
        }
        let lift = (phase.saturating_sub(270) + 1) as f32 / 210.;
        let y = if phase < 270 {
            1.
        } else {
            2. - sin_cos(lift * std::f32::consts::TAU).1
        };
        world.set_kinematic_target(self.platform, Vec3::new(3.5, y, 0.), Quat::IDENTITY)?;
        world.sync_queries()?;
        self.commands.clear(tick as u64);
        self.actor.set_relative_velocity(if phase < 270 {
            Vec3::X * 2.
        } else {
            Vec3::ZERO
        })?;
        self.actor.extended_update(
            DT,
            -Vec3::Y * 9.81,
            UpdateSettings::default(),
            &world.query_view()?,
            &mut self.commands,
        )?;
        world.apply_batch_ordered(std::slice::from_mut(&mut self.commands))
    }
}
