use crate::{DT, Res};
use baryx_3d::*;
use baryx_character::{CharacterVirtual3d, UpdateSettings};
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use baryx_softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
use baryx_vehicle::{
    DifferentialDesc, DifferentialKind, Gear, SteeringSettings, TrackedVehicleController3d,
    TrackedVehicleDesc3d, TrackedVehicleInput3d, VehicleController3d, VehicleDesc3d, VehicleInput,
    WheelDesc3d,
};
use verim::math::{abs_f32, clamp_f32, sin_cos};

/// Scene selectors used by the playground's numeric WASM interface.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum SceneId {
    #[default]
    Pyramid = 0,
    Tower = 1,
    Tumbler = 2,
    Character = 3,
    Ragdoll = 4,
    Rollback = 5,
    Vehicle = 6,
    JointBridge = 7,
    Cloth = 8,
    Buoyancy = 9,
    BreakableBridge = 10,
    VoxelTerrain = 11,
    AnimeCloth = 12,
    SuspensionCar = 13,
    StressCitadel = 14,
    PhysicsAreas = 15,
    CableCrane = 16,
    TrackedRamp = 17,
}

impl SceneId {
    pub fn from_raw(id: u32) -> Option<Self> {
        use SceneId::*;
        const SCENES: [SceneId; 18] = [
            Pyramid,
            Tower,
            Tumbler,
            Character,
            Ragdoll,
            Rollback,
            Vehicle,
            JointBridge,
            Cloth,
            Buoyancy,
            BreakableBridge,
            VoxelTerrain,
            AnimeCloth,
            SuspensionCar,
            StressCitadel,
            PhysicsAreas,
            CableCrane,
            TrackedRamp,
        ];
        SCENES.get(id as usize).copied()
    }

    pub fn drop_at_pointer(self) -> bool {
        matches!(
            self,
            Self::Cloth
                | Self::Buoyancy
                | Self::BreakableBridge
                | Self::StressCitadel
                | Self::PhysicsAreas
        )
    }

    pub fn target_height(self) -> f32 {
        use SceneId::*;
        match self {
            Pyramid => 4.,
            Tower => 10.,
            Tumbler => 0.,
            Character => 1.5,
            Ragdoll => 1.,
            Rollback => 2.3,
            Vehicle => 1.,
            JointBridge => 2.2,
            Cloth => 2.4,
            Buoyancy => 0.,
            BreakableBridge => 2.2,
            VoxelTerrain => 1.,
            AnimeCloth => 0.96,
            SuspensionCar => 1.1,
            StressCitadel => 2.8,
            PhysicsAreas => 3.0,
            CableCrane => 3.0,
            TrackedRamp => 1.2,
        }
    }
}

pub enum SpaceActivity {
    Rigid,
    Walker(Walker),
    Ragdoll {
        pool: Box<RagdollPool3d>,
        saved: Vec<u8>,
    },
    Vehicle(VehicleDemo),
    Tracked(TrackedDemo),
    Cloth {
        controller: SoftBodyController3d,
        saved: Vec<u8>,
    },
    Water(Water),
    Areas(AreasDemo),
    Cable(CableDemo),
    Terrain(crate::draw::Terrain),
}

pub struct VehicleDemo {
    pub controller: VehicleController3d,
    pub phase: u8,
    pub brake_ticks: u16,
    saved: (u8, u16),
}

pub struct Space {
    pub scene: SceneId,
    pub world: World3d,
    snapshot: World3dSnapshot,
    pub activity: SpaceActivity,
    pub fractures: Vec<Fracture>,
    saved_fractures: Vec<Fracture>,
    pub blasts: Vec<Blast3d>,
    saved_blasts: Vec<Blast3d>,
    pub stress_wave_seq: u32,
    saved_stress_wave_seq: u32,
}

#[derive(Clone, Copy)]
pub struct Blast3d {
    pub position: Vec3,
    pub tick: u32,
}

pub struct AreasDemo {
    pub system: PhysicsAreaSystem3d,
    pub saved: PhysicsAreaState3d,
    pub core_id: PhysicsAreaId,
    pub inverted: bool,
    saved_inverted: bool,
}

pub struct CableDemo {
    pub handle: Cable3d,
    pub ball: BodyId,
    pub reel_in: bool,
    saved_reel_in: bool,
}

pub struct TrackedDemo {
    pub controller: TrackedVehicleController3d,
    pub dir: i8,
    pub pivot: bool,
    pub brake_ticks: u16,
    saved_dir: i8,
    saved_pivot: bool,
    saved_brake_ticks: u16,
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
    pub fn new(scene: SceneId) -> Res<Self> {
        use SceneId::*;
        let mut world = World3d::new();
        let floor_half = match scene {
            Vehicle => Vec3::new(9., 0.2, 12.),
            StressCitadel => Vec3::new(16., 0.2, 16.),
            PhysicsAreas => Vec3::new(11., 0.2, 8.),
            CableCrane => Vec3::new(16., 0.2, 10.),
            TrackedRamp => Vec3::new(10., 0.2, 13.),
            _ => Vec3::new(9., 0.2, 7.),
        };
        if scene != VoxelTerrain {
            let floor = if scene == Buoyancy { -3. } else { 0. };
            block(
                &mut world,
                BodyDesc3d::static_at(Vec3::Y * (floor - 0.2)),
                floor_half,
            )?;
        }
        let activity = match scene {
            Tower => {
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
                SpaceActivity::Rigid
            }
            Character => {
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
                SpaceActivity::Walker(Walker {
                    actor: Walker::start()?,
                    platform,
                    saved: Vec::new(),
                    commands: CommandBuffer3d::new(0, 0, 1),
                })
            }
            Ragdoll => {
                let asset = RagdollAsset3d::humanoid_preset()?;
                let origin = BodyPose3d::new(Vec3::Y * 2.2, Quat::from_axis_angle(Vec3::Z, 0.4));
                let mut animation = vec![origin; asset.bones().len()];
                asset.write_bind_poses(origin, &mut animation)?;
                let mut pool = RagdollPool3d::new(&mut world, asset, 1, origin)?;
                pool.spawn(&mut world, RagdollMode::Dynamic, &animation, &animation, DT)?;
                SpaceActivity::Ragdoll {
                    pool: Box::new(pool),
                    saved: Vec::new(),
                }
            }
            Vehicle => {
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
                SpaceActivity::Vehicle(VehicleDemo {
                    controller: VehicleController3d::register(&mut world, 1, chassis, desc)?,
                    phase: 0,
                    brake_ticks: 0,
                    saved: (0, 0),
                })
            }
            Cloth => SpaceActivity::Cloth {
                controller: trampoline(&mut world)?,
                saved: Vec::new(),
            },
            Buoyancy => SpaceActivity::Water(Water::new(&mut world)?),
            VoxelTerrain => SpaceActivity::Terrain(basin(&mut world)?),
            // Scene 12 (Anime Hair & Skirt) is driven exclusively by the Three.js VRM stage +
            // `vrm_bridge.rs`; no legacy geometric fallback doll is instantiated here.
            AnimeCloth => SpaceActivity::Rigid,
            StressCitadel => {
                build_stress_citadel(&mut world)?;
                SpaceActivity::Rigid
            }
            PhysicsAreas => SpaceActivity::Areas(AreasDemo::new(&mut world)?),
            CableCrane => SpaceActivity::Cable(CableDemo::new(&mut world)?),
            TrackedRamp => SpaceActivity::Tracked(TrackedDemo::new(&mut world)?),
            JointBridge | BreakableBridge => {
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
                    world.create_joint(if scene == BreakableBridge && i > 0 {
                        hinge.with_break_force(if i == 4 {
                            230.
                        } else if i == 3 || i == 5 {
                            600.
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
                SpaceActivity::Rigid
            }
            Pyramid | Rollback => {
                let rows = if scene == Pyramid { 9 } else { 5 };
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
                SpaceActivity::Rigid
            }
            Tumbler | SuspensionCar => return Err(PhysicsError::InvalidParameter),
        };
        Ok(Self {
            scene,
            world,
            snapshot: World3dSnapshot::default(),
            activity,
            fractures: Vec::new(),
            saved_fractures: Vec::new(),
            blasts: Vec::new(),
            saved_blasts: Vec::new(),
            stress_wave_seq: 0,
            saved_stress_wave_seq: 0,
        })
    }

    pub fn capture(&mut self) {
        self.world.capture_snapshot(&mut self.snapshot);
        match &mut self.activity {
            SpaceActivity::Cloth { controller, saved } => {
                saved.clear();
                controller.capture_state(saved);
            }
            SpaceActivity::Ragdoll { pool, saved } => {
                saved.clear();
                pool.capture_state(saved);
            }
            SpaceActivity::Walker(w) => {
                w.saved.clear();
                w.actor.capture_state(&mut w.saved);
            }
            SpaceActivity::Areas(a) => a.capture(),
            SpaceActivity::Cable(c) => c.saved_reel_in = c.reel_in,
            SpaceActivity::Tracked(t) => t.capture(),
            SpaceActivity::Vehicle(v) => v.saved = (v.phase, v.brake_ticks),
            _ => {}
        }
        self.saved_fractures.clone_from(&self.fractures);
        self.saved_blasts.clone_from(&self.blasts);
        self.saved_stress_wave_seq = self.stress_wave_seq;
    }

    pub fn restore(&mut self) -> Res {
        match &self.activity {
            SpaceActivity::Walker(w) => w.actor.validate_state(&w.saved)?,
            SpaceActivity::Cloth { controller, saved } => controller.validate_state(saved)?,
            SpaceActivity::Ragdoll { pool, saved } => pool.validate_state(saved)?,
            _ => {}
        }
        self.world.restore_snapshot(&self.snapshot)?;
        match &mut self.activity {
            SpaceActivity::Cloth { controller, saved } => controller.restore_state(saved)?,
            SpaceActivity::Ragdoll { pool, saved } => pool.restore_state(saved)?,
            SpaceActivity::Walker(w) => w.actor.restore_state(&w.saved)?,
            SpaceActivity::Areas(a) => a.restore()?,
            SpaceActivity::Cable(c) => c.reel_in = c.saved_reel_in,
            SpaceActivity::Tracked(t) => t.restore(),
            SpaceActivity::Vehicle(v) => (v.phase, v.brake_ticks) = v.saved,
            SpaceActivity::Terrain(terrain) => {
                *terrain = crate::draw::Terrain::new(&self.world, terrain.shape)?
            }
            _ => {}
        }
        self.fractures.clone_from(&self.saved_fractures);
        self.blasts.clone_from(&self.saved_blasts);
        self.stress_wave_seq = self.saved_stress_wave_seq;
        Ok(())
    }

    pub fn step(&mut self, tick: u32) -> Res {
        match &mut self.activity {
            SpaceActivity::Cloth { controller, .. } => {
                let breeze = sin_cos((tick % 240) as f32 * (std::f32::consts::TAU / 240.)).0;
                controller.set_wind(Vec3::new(0.6, 1.8, 0.4) * breeze)?;
                return controller.step(&mut self.world, DT);
            }
            SpaceActivity::Water(water) => water.apply(&mut self.world)?,
            SpaceActivity::Areas(areas) => {
                areas.system.apply(&mut self.world, DT)?;
            }
            SpaceActivity::Walker(walker) => walker.update(&mut self.world, tick)?,
            SpaceActivity::Cable(cable) => {
                self.world
                    .update_cable_wrapping(cable.handle.constraint_id())?;
            }
            SpaceActivity::Tracked(tracked) => return tracked.step(&mut self.world),
            SpaceActivity::Vehicle(vehicle) => return vehicle.step(&mut self.world),
            SpaceActivity::Ragdoll { pool, .. } => return pool.step(&mut self.world, DT),
            _ => {}
        }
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
        self.blasts.retain(|b| tick.wrapping_sub(b.tick) <= 45);
        Ok(())
    }

    pub fn active(&self) -> bool {
        match &self.activity {
            SpaceActivity::Areas(a) => a.inverted,
            SpaceActivity::Cable(c) => c.reel_in,
            SpaceActivity::Tracked(t) => t.pivot,
            SpaceActivity::Ragdoll { pool, .. } => pool
                .instance(0)
                .is_some_and(|i| matches!(i.mode(), RagdollMode::ActiveDrive { .. })),
            _ => false,
        }
    }

    pub fn toggle(&mut self, tick: u32) -> Res {
        if self.scene == SceneId::StressCitadel {
            let center = Vec3::new(0.0, 2.2, 0.0);
            let _ = self
                .world
                .explode(ExplosionDesc3d::new(center, 9.0, 4.5, 42.0))?;
            if self.blasts.len() >= 6 {
                self.blasts.remove(0);
            }
            self.blasts.push(Blast3d {
                position: center,
                tick,
            });
            return Ok(());
        }
        if let SpaceActivity::Areas(a) = &mut self.activity {
            return a.toggle();
        }
        if let SpaceActivity::Cable(c) = &mut self.activity {
            c.reel_in = !c.reel_in;
            let speed = if c.reel_in { -1.15 } else { 1.15 };
            return c.handle.set_reel(&mut self.world, speed, 2.2, 5.8);
        }
        if let SpaceActivity::Tracked(t) = &mut self.activity {
            t.pivot = !t.pivot;
            return Ok(());
        }
        let mode = if self.active() {
            RagdollMode::Dynamic
        } else {
            RagdollMode::ActiveDrive {
                stiffness: 1400.,
                damping: 75.,
                max_torque: 290.,
            }
        };
        if let SpaceActivity::Ragdoll { pool, .. } = &mut self.activity {
            pool.set_mode(&mut self.world, 0, mode)?;
            if matches!(mode, RagdollMode::ActiveDrive { .. }) {
                let mut target: Vec<_> = pool.asset().bones().iter().map(|b| b.bind_pose).collect();
                target[5].q = Quat::from_axis_angle(Vec3::X, -0.85);
                pool.set_active_target(0, &target)?;
            }
        }
        Ok(())
    }

    pub fn launch(&mut self, target: Vec3, direction: Vec3, tick: u32) -> Res {
        if self.scene == SceneId::StressCitadel {
            // Stress-test Drop Wave: spawns +12 dynamic shapes in a compact overhead ring (cap 360).
            let cx = clamp_f32(target.x, -6.0, 6.0);
            let cz = clamp_f32(target.z, -6.0, 6.0);
            let seq = self.stress_wave_seq;
            self.stress_wave_seq = self.stress_wave_seq.wrapping_add(1);
            for k in 0..12u32 {
                if self.world.body_count() >= 360 {
                    break;
                }
                let ang = (k as f32 + seq as f32 * 0.37) * (std::f32::consts::TAU / 12.0);
                let (s, c) = sin_cos(ang);
                let r = 0.8 + (k % 3) as f32 * 0.7;
                let y = 7.4 + (k / 4) as f32 * 1.15;
                let mut desc = BodyDesc3d::dynamic_at(Vec3::new(cx + c * r, y, cz + s * r));
                desc.linear_velocity = Vec3::new(0.0, -3.5, 0.0);
                let shape = match (k + seq) % 3 {
                    0 => Shape3d::Box(Box3d::try_new(Vec3::splat(0.42))?),
                    1 => Shape3d::Sphere(Sphere3d::try_new(0.42)?),
                    _ => Shape3d::Cylinder(Cylinder3d::try_new(0.42, 0.36)?),
                };
                attach(&mut self.world, desc, shape, 1.4)?;
            }
            return Ok(());
        }
        if self.scene == SceneId::PhysicsAreas {
            // Drop a shape right into whichever PhysicsArea the user clicked.
            let px = clamp_f32(target.x, -6.2, 6.2);
            let pz = clamp_f32(target.z, -3.6, 3.6);
            let mut desc = BodyDesc3d::dynamic_at(Vec3::new(px, 4.6, pz));
            if px > 0.0 {
                // Give satellites in the planetary core a gentle tangential orbit kick.
                desc.linear_velocity = Vec3::new(0.0, 0.0, 4.0);
            }
            let shape = match tick % 3 {
                0 => Shape3d::Box(Box3d::try_new(Vec3::splat(0.36))?),
                1 => Shape3d::Sphere(Sphere3d::try_new(0.38)?),
                _ => Shape3d::Capsule(Capsule3d::try_vertical(0.24, 0.28)?),
            };
            attach(&mut self.world, desc, shape, 1.0)?;
            return Ok(());
        }
        if self.scene == SceneId::CableCrane {
            // Give the heavy wrecking ball a clean swing impulse toward the crate tower.
            if let SpaceActivity::Cable(c) = &self.activity {
                self.world
                    .apply_impulse(c.ball, Vec3::new(1100.0, 120.0, 0.0))?;
            }
            return Ok(());
        }
        if matches!(
            self.scene,
            SceneId::Cloth | SceneId::Buoyancy | SceneId::BreakableBridge
        ) {
            let (width, depth, height, speed, density, shape) = match self.scene {
                SceneId::Cloth => (
                    1.55,
                    1.55,
                    5.4,
                    5.,
                    2.,
                    Shape3d::Sphere(Sphere3d::try_new(0.42)?),
                ),
                SceneId::Buoyancy => (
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

impl VehicleDemo {
    fn step(&mut self, world: &mut World3d) -> Res {
        // Closed-loop Z-shuttle between z = -5.0 and z = +5.0 with Lyapunov-stable
        // yaw-damped PD lane-centering for both Forward and Reverse gears.
        let chassis = self.controller.chassis();
        let pose = world
            .body_transform(chassis)
            .unwrap_or(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY));
        let (lin_v, ang_v) = world
            .body_velocity(chassis)
            .unwrap_or((Vec3::ZERO, Vec3::ZERO));
        let fwd = pose.q.rotate(Vec3::Z);

        match self.phase {
            0 => {
                self.brake_ticks = self.brake_ticks.saturating_add(1);
                if self.brake_ticks >= 20 {
                    self.phase = 1;
                    self.brake_ticks = 0;
                }
            }
            1 => {
                if pose.p.z >= 3.8 {
                    self.phase = 2;
                    self.brake_ticks = 0;
                }
            }
            2 => {
                self.brake_ticks = self.brake_ticks.saturating_add(1);
                if (abs_f32(lin_v.z) < 0.25 && self.brake_ticks >= 18) || self.brake_ticks >= 60 {
                    self.phase = 3;
                    self.brake_ticks = 0;
                }
            }
            3 => {
                if pose.p.z <= -3.8 {
                    self.phase = 4;
                    self.brake_ticks = 0;
                }
            }
            _ => {
                self.brake_ticks = self.brake_ticks.saturating_add(1);
                if (abs_f32(lin_v.z) < 0.25 && self.brake_ticks >= 18) || self.brake_ticks >= 60 {
                    self.phase = 1;
                    self.brake_ticks = 0;
                }
            }
        }

        let input = match self.phase {
            0 => VehicleInput {
                brake: 0.25,
                ..Default::default()
            },
            1 => {
                let steer = clamp_f32(
                    -(0.22 * pose.p.x + 0.90 * fwd.x + 0.25 * ang_v.y),
                    -0.45,
                    0.45,
                );
                let throttle = if lin_v.z < 5.2 { 0.48 } else { 0.0 };
                VehicleInput {
                    throttle,
                    steer,
                    gear: Some(Gear::Forward(1)),
                    ..Default::default()
                }
            }
            3 => {
                let steer = clamp_f32(
                    -(0.22 * pose.p.x - 0.90 * fwd.x - 0.25 * ang_v.y),
                    -0.45,
                    0.45,
                );
                let throttle = if lin_v.z > -5.2 { 0.48 } else { 0.0 };
                VehicleInput {
                    throttle,
                    steer,
                    gear: Some(Gear::Reverse),
                    ..Default::default()
                }
            }
            _ => VehicleInput {
                brake: 1.0,
                ..Default::default()
            },
        };
        self.controller.step(world, DT, input)
    }
}

fn attach(world: &mut World3d, body: BodyDesc3d, shape: Shape3d, density: f32) -> Res<BodyId> {
    let id = world.create_body(body)?;
    let mut desc = ShapeDesc3d::new(shape);
    desc.density = density;
    world.attach_shape(id, desc)?;
    Ok(id)
}

/// Builds a 180-dynamic-body interlocking 3D citadel for live WASM stress testing:
/// - 96 perimeter citadel wall bricks (6 floors x 16 alternating bricks)
/// - 48 corner watchtower blocks (4 corners x 12 tiers)
/// - 36 mixed courtyard / battlement props (boxes, spheres, cylinders)
fn build_stress_citadel(world: &mut World3d) -> Res {
    // 1. Central 6-story octagonal brick ring: 6 * 16 = 96 bricks.
    let brick_half = Vec3::new(0.56, 0.32, 0.32);
    let ring_r = 3.25_f32;
    for level in 0..6usize {
        let y = 0.32 + level as f32 * 0.645;
        let phase = if level % 2 == 0 {
            0.0
        } else {
            std::f32::consts::PI / 16.0
        };
        for i in 0..16usize {
            let ang = phase + i as f32 * (std::f32::consts::TAU / 16.0);
            let (s, c) = sin_cos(ang);
            let mut desc = BodyDesc3d::dynamic_at(Vec3::new(c * ring_r, y, s * ring_r));
            // Align brick long X-axis tangent to the ring.
            desc.rotation = Quat::from_axis_angle(Vec3::Y, -ang + std::f32::consts::FRAC_PI_2);
            attach(world, desc, Shape3d::Box(Box3d::try_new(brick_half)?), 1.2)?;
        }
    }

    // 2. Four corner watchtowers (4 * 12 = 48 blocks).
    let tower_half = Vec3::new(0.48, 0.30, 0.48);
    for &(tx, tz) in &[(-5.6_f32, -5.6_f32), (5.6, -5.6), (-5.6, 5.6), (5.6, 5.6)] {
        for tier in 0..12usize {
            let y = 0.30 + tier as f32 * 0.605;
            let mut desc = BodyDesc3d::dynamic_at(Vec3::new(tx, y, tz));
            if tier % 2 == 1 {
                desc.rotation = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_4);
            }
            attach(world, desc, Shape3d::Box(Box3d::try_new(tower_half)?), 1.1)?;
        }
    }

    // 3. Central 3-tier pyramid of 36 mixed boxes, spheres & cylinders inside the citadel.
    let mut placed = 0usize;
    for layer in 0..3usize {
        let y = 0.42 + layer as f32 * 0.88;
        let side = 4 - layer;
        for iz in 0..side {
            for ix in 0..side {
                if placed >= 36 {
                    break;
                }
                let x = (ix as f32 - (side - 1) as f32 * 0.5) * 0.92;
                let z = (iz as f32 - (side - 1) as f32 * 0.5) * 0.92;
                let shape = match placed % 3 {
                    0 => Shape3d::Box(Box3d::try_new(Vec3::splat(0.38))?),
                    1 => Shape3d::Cylinder(Cylinder3d::try_new(0.38, 0.34)?),
                    _ => Shape3d::Sphere(Sphere3d::try_new(0.38)?),
                };
                attach(
                    world,
                    BodyDesc3d::dynamic_at(Vec3::new(x, y, z)),
                    shape,
                    1.0,
                )?;
                placed += 1;
            }
        }
    }
    // Fill remaining props around the inner courtyard up to exact 180 dynamic bodies.
    while placed < 36 {
        let k = placed - 29;
        let ang = k as f32 * (std::f32::consts::TAU / 7.0);
        let (s, c) = sin_cos(ang);
        let pos = Vec3::new(c * 5.2, 0.45, s * 5.2);
        let shape = if placed % 2 == 0 {
            Shape3d::Sphere(Sphere3d::try_new(0.42)?)
        } else {
            Shape3d::Cylinder(Cylinder3d::try_new(0.44, 0.36)?)
        };
        attach(world, BodyDesc3d::dynamic_at(pos), shape, 1.2)?;
        placed += 1;
    }
    Ok(())
}

impl AreasDemo {
    pub const ZERO_G_CENTER: Vec3 = Vec3::new(-3.2, 3.2, 0.0);
    pub const ZERO_G_HALF: Vec3 = Vec3::new(2.9, 3.0, 3.2);
    pub const CORE_CENTER: Vec3 = Vec3::new(3.1, 3.3, 0.0);
    pub const CORE_RADIUS: f32 = 3.8;

    fn new(world: &mut World3d) -> Res<Self> {
        // Low perimeter curbs keep floating/orbiting bodies comfortably framed.
        for (p, half) in [
            (Vec3::new(0.0, 0.45, -7.6), Vec3::new(11.0, 0.45, 0.4)),
            (Vec3::new(0.0, 0.45, 7.6), Vec3::new(11.0, 0.45, 0.4)),
            (Vec3::new(-10.6, 0.45, 0.0), Vec3::new(0.4, 0.45, 7.2)),
            (Vec3::new(10.6, 0.45, 0.0), Vec3::new(0.4, 0.45, 7.2)),
        ] {
            block(world, BodyDesc3d::static_at(p), half)?;
        }

        let mut system = PhysicsAreaSystem3d::with_capacity(4);
        // 1. Left Zero-G Updraft Chamber.
        system.add_area(PhysicsAreaDesc3d {
            pose: BodyPose3d::new(Self::ZERO_G_CENTER, Quat::IDENTITY),
            shape: PhysicsAreaShape3d::Box {
                half_extents: Self::ZERO_G_HALF,
            },
            priority: 5,
            gravity: AreaGravityMode3d::Override(Vec3::new(0.0, 0.35, 0.0)),
            linear_damping: 0.45,
            angular_damping: 0.25,
            wind: Some(AreaWind3d {
                velocity: Vec3::new(0.0, 2.4, 0.0),
                air_density: 1.2,
                drag_coefficient: 1.0,
                gust_amplitude: Vec3::new(1.4, 0.9, 1.4),
            }),
            ..Default::default()
        })?;

        // 2. Right Planetary Zero-G Shell (cancels world gravity inside orbital sphere).
        system.add_area(PhysicsAreaDesc3d {
            pose: BodyPose3d::new(Self::CORE_CENTER, Quat::IDENTITY),
            shape: PhysicsAreaShape3d::Sphere {
                radius: Self::CORE_RADIUS,
            },
            priority: 10,
            gravity: AreaGravityMode3d::Override(Vec3::ZERO),
            linear_damping: 0.08,
            angular_damping: 0.10,
            ..Default::default()
        })?;

        // 3. Right Planetary Point-Gravity Core (toggleable to upward anti-gravity pulse).
        let core_id = system.add_area(Self::core_desc(false))?;

        // 10 weightless shapes in the left Zero-G chamber.
        for i in 0..10usize {
            let ang = i as f32 * (std::f32::consts::TAU / 10.0);
            let (s, c) = sin_cos(ang);
            let pos = Self::ZERO_G_CENTER + Vec3::new(c * 1.45, (i as f32 - 4.5) * 0.32, s * 1.45);
            let mut desc = BodyDesc3d::dynamic_at(pos);
            desc.angular_velocity = Vec3::new(0.5, 0.8, -0.4);
            let shape = match i % 3 {
                0 => Shape3d::Box(Box3d::try_new(Vec3::splat(0.34))?),
                1 => Shape3d::Sphere(Sphere3d::try_new(0.36)?),
                _ => Shape3d::Capsule(Capsule3d::try_vertical(0.22, 0.26)?),
            };
            attach(world, desc, shape, 1.0)?;
        }

        // 10 orbital satellites circling the right Planetary Core.
        for i in 0..10usize {
            let ang = i as f32 * (std::f32::consts::TAU / 10.0);
            let (s, c) = sin_cos(ang);
            let r = 1.9 + (i % 2) as f32 * 0.55;
            let elev = ((i % 3) as f32 - 1.0) * 0.55;
            let pos = Self::CORE_CENTER + Vec3::new(c * r, elev, s * r);
            let tangent = Vec3::new(-s, 0.18 * c, c).normalize_or_zero();
            let mut desc = BodyDesc3d::dynamic_at(pos);
            desc.linear_velocity = tangent * 4.9;
            desc.angular_velocity = Vec3::new(0.4, 0.6, 0.3);
            let shape = if i % 2 == 0 {
                Shape3d::Sphere(Sphere3d::try_new(0.32)?)
            } else {
                Shape3d::Box(Box3d::try_new(Vec3::splat(0.30))?)
            };
            attach(world, desc, shape, 1.0)?;
        }

        let mut saved = PhysicsAreaState3d::default();
        system.capture_state(&mut saved);
        Ok(Self {
            system,
            saved,
            core_id,
            inverted: false,
            saved_inverted: false,
        })
    }

    fn core_desc(inverted: bool) -> PhysicsAreaDesc3d {
        PhysicsAreaDesc3d {
            pose: BodyPose3d::new(Self::CORE_CENTER, Quat::IDENTITY),
            shape: PhysicsAreaShape3d::Sphere {
                radius: Self::CORE_RADIUS,
            },
            priority: 10,
            gravity: if inverted {
                AreaGravityMode3d::Additive(Vec3::new(0.0, 12.0, 0.0))
            } else {
                AreaGravityMode3d::PointGravity {
                    center_local: Vec3::ZERO,
                    acceleration: 14.0,
                    falloff_radius: 2.0,
                    max_acceleration: 24.0,
                }
            },
            ..Default::default()
        }
    }

    fn toggle(&mut self) -> Res {
        self.inverted = !self.inverted;
        self.system
            .set_area_desc(self.core_id, Self::core_desc(self.inverted))
    }

    fn capture(&mut self) {
        self.system.capture_state(&mut self.saved);
        self.saved_inverted = self.inverted;
    }

    fn restore(&mut self) -> Res {
        self.system.restore_state(&self.saved)?;
        self.inverted = self.saved_inverted;
        Ok(())
    }
}

impl CableDemo {
    fn new(world: &mut World3d) -> Res<Self> {
        // Static crane pylon well clear on the left + horizontal cantilever boom.
        block(
            world,
            BodyDesc3d::static_at(Vec3::new(-6.2, 3.3, 0.0)),
            Vec3::new(0.28, 3.3, 0.28),
        )?;
        block(
            world,
            BodyDesc3d::static_at(Vec3::new(-4.0, 6.45, 0.0)),
            Vec3::new(2.4, 0.18, 0.24),
        )?;
        // Obstacle wrap guide bar placed directly in the pendulum's forward sweep so the cable
        // visibly bends/wraps around it and whips the heavy ball into the crate stack!
        block(
            world,
            BodyDesc3d::static_at(Vec3::new(-0.75, 4.25, 0.0)),
            Vec3::new(0.26, 0.26, 1.5),
        )?;

        // Heavy 200+ kg wrecking ball (500:1 mass ratio vs crates) starting cleanly inside gantry.
        let mut ball_desc = BodyDesc3d::dynamic_at(Vec3::new(-4.85, 4.35, 0.0));
        ball_desc.linear_velocity = Vec3::new(3.2, -0.8, 0.0);
        let ball = attach(
            world,
            ball_desc,
            Shape3d::Sphere(Sphere3d::try_new(0.65)?),
            180.0,
        )?;

        let mut desc = CableDesc3d::new(
            CableEndpoint3d::World(Vec3::new(-2.0, 6.25, 0.0)),
            CableEndpoint3d::Body {
                body: ball,
                local_anchor: Vec3::new(0.0, 0.65, 0.0),
            },
            3.65,
        );
        desc.min_length = 2.0;
        desc.max_reel_length = 5.6;
        desc.damping = 0.06;
        desc.wrap_offset = 0.04;
        let handle = world.create_cable(desc)?;

        // Target 3x4 stack of light crates right in the wrapped whip arc.
        for row in 0..4usize {
            for col in 0..3usize {
                let x = 0.75 + col as f32 * 0.88;
                let y = 0.42 + row as f32 * 0.86;
                let mut crate_desc = BodyDesc3d::dynamic_at(Vec3::new(x, y, 0.0));
                crate_desc.linear_damping = 0.35;
                block(world, crate_desc, Vec3::splat(0.41))?;
            }
        }

        Ok(Self {
            handle,
            ball,
            reel_in: false,
            saved_reel_in: false,
        })
    }
}

impl TrackedDemo {
    fn new(world: &mut World3d) -> Res<Self> {
        // Flush dual-slope ramp bridge (meets y = 0.0 seamlessly at z = +-5.8, crest y = 0.744 m).
        let mut up = BodyDesc3d::static_at(Vec3::new(0.0, 0.222, -3.3));
        up.rotation = Quat::from_axis_angle(Vec3::X, -0.15);
        block(world, up, Vec3::new(2.8, 0.15, 2.5))?;

        block(
            world,
            BodyDesc3d::static_at(Vec3::new(0.0, 0.594, 0.0)),
            Vec3::new(2.8, 0.15, 1.05),
        )?;

        let mut down = BodyDesc3d::static_at(Vec3::new(0.0, 0.222, 3.3));
        down.rotation = Quat::from_axis_angle(Vec3::X, 0.15);
        block(world, down, Vec3::new(2.8, 0.15, 2.5))?;

        // Tracked vehicle chassis (2,800 kg) with 2 banks x 4 roadwheels.
        let chassis = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.92, -7.4)))?;
        let half = Vec3::new(1.02, 0.34, 1.65);
        let mut hull = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half)?));
        hull.density = 2800.0 / (8.0 * half.x * half.y * half.z);
        world.attach_shape(chassis, hull)?;

        let mut desc = TrackedVehicleDesc3d::new(4, 1.85, 2.7);
        desc.drive_torque = 2800.0;
        let controller = TrackedVehicleController3d::register(world, 2, chassis, desc)?;
        Ok(Self {
            controller,
            dir: 1,
            pivot: false,
            brake_ticks: 20,
            saved_dir: 1,
            saved_pivot: false,
            saved_brake_ticks: 20,
        })
    }

    fn step(&mut self, world: &mut World3d) -> Res {
        let chassis = self.controller.chassis();
        let pose = world
            .body_transform(chassis)
            .unwrap_or(BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY));
        let (lin_v, ang_v) = world
            .body_velocity(chassis)
            .unwrap_or((Vec3::ZERO, Vec3::ZERO));
        let fwd = pose.q.rotate(Vec3::Z);

        let input = if self.pivot {
            TrackedVehicleInput3d::from_throttle_steer(0.0, 0.78)
        } else {
            if self.dir > 0 && pose.p.z >= 7.0 {
                self.dir = -1;
                self.brake_ticks = 26;
            } else if self.dir < 0 && pose.p.z <= -7.0 {
                self.dir = 1;
                self.brake_ticks = 26;
            }
            if self.brake_ticks > 0 {
                self.brake_ticks -= 1;
                TrackedVehicleInput3d {
                    left_brake: 0.9,
                    right_brake: 0.9,
                    ..Default::default()
                }
            } else {
                let speed_fwd = lin_v.dot(fwd);
                let throttle = if self.dir > 0 {
                    if speed_fwd < 4.2 { 0.62 } else { 0.15 }
                } else if speed_fwd > -4.2 {
                    -0.62
                } else {
                    -0.15
                };
                // Gentle differential track steer keeps the tank aligned down the ramp lane.
                let steer = if self.dir > 0 {
                    clamp_f32(
                        -(0.18 * pose.p.x + 0.75 * fwd.x + 0.20 * ang_v.y),
                        -0.35,
                        0.35,
                    )
                } else {
                    clamp_f32(0.18 * pose.p.x - 0.75 * fwd.x - 0.20 * ang_v.y, -0.35, 0.35)
                };
                TrackedVehicleInput3d::from_throttle_steer(throttle, steer)
            }
        };
        self.controller.step(world, DT, input)
    }

    fn capture(&mut self) {
        self.saved_dir = self.dir;
        self.saved_pivot = self.pivot;
        self.saved_brake_ticks = self.brake_ticks;
    }

    fn restore(&mut self) {
        self.dir = self.saved_dir;
        self.pivot = self.saved_pivot;
        self.brake_ticks = self.saved_brake_ticks;
    }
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
    let mut cloth = SoftBodyController3d::new(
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
        let SpaceActivity::Terrain(terrain) = &mut self.activity else {
            return Err(PhysicsError::InvalidParameter);
        };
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
