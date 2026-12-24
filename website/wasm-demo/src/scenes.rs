use crate::{DT, Res};
use baryx_3d::*;
use baryx_character::{CharacterVirtual3d, UpdateSettings};
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use verim::math::sin_cos;

pub struct Space {
    pub world: World3d,
    pub snapshot: World3dSnapshot,
    pub walker: Option<Walker>,
    pub doll: Option<RagdollPool3d>,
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
        block(
            &mut world,
            BodyDesc3d::static_at(-Vec3::Y * 0.2),
            Vec3::new(9., 0.2, 7.),
        )?;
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
            world,
            snapshot: World3dSnapshot::default(),
            walker,
            doll,
        })
    }
    pub fn step(&mut self, tick: u32) -> Res {
        if let Some(walker) = &mut self.walker {
            walker.update(&mut self.world, tick)?;
        }
        if let Some(pool) = &mut self.doll {
            pool.step(&mut self.world, DT)
        } else {
            self.world.step(DT)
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
        let mut body = BodyDesc3d::dynamic_at(target - direction * 6.);
        body.is_bullet = true;
        let id = self.world.create_body(body)?;
        let mut sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.46)?));
        sphere.density = 4.;
        self.world.attach_shape(id, sphere)?;
        self.world.apply_impulse(id, direction * 35. + Vec3::Y * 2.)
    }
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
