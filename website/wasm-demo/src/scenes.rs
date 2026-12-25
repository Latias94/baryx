use crate::{DT, Res};
use baryx_3d::*;
use baryx_character::{CharacterVirtual3d, UpdateSettings};
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use baryx_softbody::{
    DihedralBendConstraint3d, DistanceConstraint3d, HairStrandDesc3d, LocalCollider3d,
    LocalSpaceConfig3d, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d, StrandGradient3d,
    VertexWeightMap3d, WindZone3d,
};
use baryx_vehicle::{
    DifferentialDesc, DifferentialKind, Gear, SteeringSettings, VehicleController3d, VehicleDesc3d,
    VehicleInput, WheelDesc3d,
};
use verim::math::{abs_f32, atan2, clamp_f32, cos, sin, sin_cos};

pub struct Space {
    pub scene: u32,
    pub world: World3d,
    pub snapshot: World3dSnapshot,
    pub walker: Option<Walker>,
    pub doll: Option<RagdollPool3d>,
    pub vehicle: Option<VehicleController3d>,
    pub cloth: Option<SoftBodyController3d>,
    pub anime: Option<Anime>,
    pub water: Option<Water>,
    pub terrain: Option<crate::draw::Terrain>,
    pub fractures: Vec<Fracture>,
    saved_fractures: Vec<Fracture>,
}

pub const SKIRT_COLS: usize = 14;
pub const SKIRT_ROWS: usize = 5;
pub const SKIRT_LAYER_VERTS: usize = SKIRT_COLS * SKIRT_ROWS;
pub const RIBBON_NX: usize = 5;
pub const RIBBON_NY: usize = 5;

pub struct Anime {
    pub skirt: SoftBodyController3d,
    pub ribbon: SoftBodyController3d,
    pub hair: SoftBodyController3d,
    pub frame: BodyPose3d,
    pub proxies: [LocalCollider3d; 5],
    pub left_leg_pitch: f32,
    pub right_leg_pitch: f32,
    pub arm_swing: f32,
    pub spin_gust: bool,
    pub gust_ticks: u32,
    pub spin_angle: f32,
    saved_frame: BodyPose3d,
    saved_proxies: [LocalCollider3d; 5],
    saved_left_leg_pitch: f32,
    saved_right_leg_pitch: f32,
    saved_arm_swing: f32,
    saved_spin_gust: bool,
    saved_gust_ticks: u32,
    saved_spin_angle: f32,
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
        let mut anime = None;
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
            12 => anime = Some(Anime::new(&mut world)?),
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
            anime,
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
        if let Some(a) = &mut self.anime {
            a.capture();
        }
        self.saved_fractures.clone_from(&self.fractures);
    }
    pub fn restore(&mut self) -> Res {
        self.world.restore_snapshot(&self.snapshot)?;
        if let Some(w) = &mut self.walker {
            w.actor.restore_state(&w.saved)?;
        }
        if let Some(a) = &mut self.anime {
            a.restore();
        }
        self.fractures.clone_from(&self.saved_fractures);
        if let Some(terrain) = &mut self.terrain {
            *terrain = crate::draw::Terrain::new(&self.world, terrain.shape)?;
        }
        Ok(())
    }
    pub fn step(&mut self, tick: u32) -> Res {
        if let Some(anime) = &mut self.anime {
            return anime.step(&mut self.world, tick);
        }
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
        if let Some(a) = &self.anime {
            return a.spin_gust;
        }
        self.doll
            .as_ref()
            .and_then(|p| p.instance(0))
            .is_some_and(|i| matches!(i.mode(), RagdollMode::ActiveDrive { .. }))
    }
    pub fn toggle(&mut self) -> Res {
        if let Some(a) = &mut self.anime {
            a.spin_gust = !a.spin_gust;
            return a.apply_wind();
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
        if let Some(a) = &mut self.anime {
            a.gust_ticks = 90;
            return a.apply_wind();
        }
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

fn build_pleated_skirt_asset() -> Res<SoftBodyAsset3d> {
    let cols = SKIRT_COLS;
    let rows = SKIRT_ROWS;
    let layer_verts = SKIRT_LAYER_VERTS;
    let total_verts = layer_verts * 2;
    let height = 0.40_f32;
    let dy = height / (rows - 1) as f32;
    let inv_mass = 1.0 / 0.015;

    let mut rest = Vec::with_capacity(total_verts);
    let mut weights = Vec::with_capacity(total_verts);
    let mut radii = Vec::with_capacity(total_verts);
    let mut distances = Vec::new();
    let mut faces = Vec::new();
    let mut bends = Vec::new();
    let mut wm = VertexWeightMap3d::uniform(total_verts);

    for layer in 0..2usize {
        let base_r = if layer == 0 { 0.165 } else { 0.215 };
        let v_offset = layer * layer_verts;
        for r in 0..rows {
            let v_frac = r as f32 / (rows - 1) as f32;
            let flare = 1.0 + 0.42 * v_frac;
            let y = -(r as f32) * dy;
            for c in 0..cols {
                let theta = (c as f32 / cols as f32) * std::f32::consts::TAU;
                let pleat = if layer == 1 {
                    0.016 * v_frac * cos(theta * 7.0)
                } else {
                    0.0
                };
                let rad = base_r * flare + pleat;
                let idx = v_offset + r * cols + c;
                rest.push(Vec3::new(rad * cos(theta), y, rad * sin(theta)));
                weights.push(if r == 0 { 0.0 } else { inv_mass });
                radii.push(0.01);
                wm.cloth_layer[idx] = layer as u8;
                wm.world_transform_influence[idx] = 0.22 + 0.68 * v_frac;
                wm.damping[idx] = 1.4;
                wm.drag[idx] = if layer == 1 { 1.35 } else { 0.9 };
                wm.lift[idx] = if layer == 1 { 0.85 } else { 0.4 };
            }
        }
        let mut tri_edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let a = v_offset + r * cols + c;
                let b = v_offset + r * cols + ((c + 1) % cols);
                // Softer horizontal weft lets pleats flare naturally.
                distances.push(DistanceConstraint3d::new(
                    [a, b],
                    (rest[b] - rest[a]).length(),
                    2.5e-4,
                ));
                if r + 1 < rows {
                    let c_down = v_offset + (r + 1) * cols + c;
                    let d_diag = v_offset + (r + 1) * cols + ((c + 1) % cols);
                    // Stiff vertical warp prevents skirt sagging.
                    distances.push(DistanceConstraint3d::new(
                        [a, c_down],
                        (rest[c_down] - rest[a]).length(),
                        1.0e-6,
                    ));
                    distances.push(DistanceConstraint3d::new(
                        [a, d_diag],
                        (rest[d_diag] - rest[a]).length(),
                        6.0e-5,
                    ));
                    distances.push(DistanceConstraint3d::new(
                        [b, c_down],
                        (rest[c_down] - rest[b]).length(),
                        6.0e-5,
                    ));
                    let f0 = [a, b, d_diag];
                    let f1 = [a, d_diag, c_down];
                    faces.push(f0);
                    faces.push(f1);
                    for [i, j, k] in [f0, f1] {
                        for [u, v, w] in [[i, j, k], [j, k, i], [k, i, j]] {
                            tri_edges.push((u.min(v), u.max(v), w));
                        }
                    }
                }
            }
        }
        tri_edges.sort_unstable();
        for group in tri_edges.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
            let (i, j, k) = group[0];
            if let Some(&(_, _, l)) = group.get(1) {
                let is_warp = (i % cols) == (j % cols);
                let bend_comp = if is_warp { 8.0e-4 } else { 3.2e-3 };
                if let Ok(bend) =
                    DihedralBendConstraint3d::from_rest([i, j, k, l], &rest, bend_comp)
                {
                    bends.push(bend);
                }
            }
        }
    }

    SoftBodyAsset3d::try_new(rest, weights, radii, distances, bends, Vec::new())?
        .with_faces(faces)?
        .with_vertex_weight_map(wm)
}

fn build_hair_asset() -> Res<SoftBodyAsset3d> {
    let make_strand = |root: Vec3, segs: usize, seg_len: f32, dir: Vec3, spread: f32| {
        let d = dir.normalize_or_zero();
        let positions: Vec<Vec3> = (0..=segs)
            .map(|k| {
                let frac = k as f32 / segs as f32;
                let curve = Vec3::new(spread * frac * frac, 0.0, -0.05 * frac * frac);
                root + d * (k as f32 * seg_len) + curve
            })
            .collect();
        let mut desc = HairStrandDesc3d::new(positions, 0.012);
        desc.material.gravity_factor = StrandGradient3d::new(0.25, 1.0, 0.0, 1.0);
        desc.material.bend_compliance = 3.2e-4;
        desc.material.bend_compliance_multiplier = [0.55, 1.4, 2.6, 1.1];
        desc.material.stretch_compliance = 1.0e-7;
        desc.material.global_pose_stiffness = StrandGradient3d::new(0.06, 0.0, 0.0, 0.35);
        desc.material.gravity_preload_factor = 0.72;
        desc.material.radius = StrandGradient3d::new(0.012, 0.008, 0.0, 1.0);
        desc.material.world_transform_influence = StrandGradient3d::new(0.15, 0.85, 0.0, 1.0);
        desc.material.angle_limit = Some(1.18);
        desc.material.enable_lra = true;
        desc
    };

    let left_tail = make_strand(
        Vec3::new(-0.12, 0.62, -0.04),
        9,
        0.085,
        Vec3::new(-0.22, -0.95, -0.22),
        -0.06,
    );
    let right_tail = make_strand(
        Vec3::new(0.12, 0.62, -0.04),
        9,
        0.085,
        Vec3::new(0.22, -0.95, -0.22),
        0.06,
    );
    let left_lock = make_strand(
        Vec3::new(-0.10, 0.61, 0.06),
        5,
        0.068,
        Vec3::new(-0.12, -0.98, 0.14),
        -0.02,
    );
    let right_lock = make_strand(
        Vec3::new(0.10, 0.61, 0.06),
        5,
        0.068,
        Vec3::new(0.12, -0.98, 0.14),
        0.02,
    );
    SoftBodyAsset3d::hair_strands(&[left_tail, right_tail, left_lock, right_lock])
}

fn anime_proxies(left_pitch: f32, right_pitch: f32) -> [LocalCollider3d; 5] {
    let torso = LocalCollider3d::tapered_capsule(
        Vec3::new(0.0, 0.02, 0.0),
        Vec3::new(0.0, 0.44, 0.0),
        0.135,
        0.115,
    );
    let head = LocalCollider3d::sphere(Vec3::new(0.0, 0.60, 0.0), 0.11);
    let r_hip = Vec3::new(0.08, -0.02, 0.0);
    let r_dir = Vec3::new(0.0, -cos(right_pitch), sin(right_pitch));
    let right_thigh = LocalCollider3d::tapered_capsule(r_hip, r_hip + r_dir * 0.40, 0.075, 0.055);
    let l_hip = Vec3::new(-0.08, -0.02, 0.0);
    let l_dir = Vec3::new(0.0, -cos(left_pitch), sin(left_pitch));
    let left_thigh = LocalCollider3d::tapered_capsule(l_hip, l_hip + l_dir * 0.40, 0.075, 0.055);
    let floor_plane = LocalCollider3d::plane(Vec3::Y, -0.88);
    [torso, head, right_thigh, left_thigh, floor_plane]
}

fn anime_motion(tick: u32, spin_angle: f32) -> (BodyPose3d, f32, f32, f32) {
    let t = tick as f32 * DT;
    // Rhythmic runway figure-8 stride that stays tightly framed near the origin.
    let omega = 0.85_f32;
    let x = 1.05 * sin(omega * t);
    let z = 0.62 * sin(2.0 * omega * t);
    let dx = 1.05 * omega * cos(omega * t);
    let dz = 1.24 * omega * cos(2.0 * omega * t);
    let heading = atan2(dx, dz);
    let stride = 6.2 * t;
    let bounce = 0.055 * abs_f32(sin(stride));
    let left_pitch = 0.62 * sin(stride);
    let right_pitch = -0.62 * sin(stride);
    let arm_swing = 0.55 * sin(stride);
    let rot = Quat::from_axis_angle(Vec3::Y, heading + spin_angle);
    (
        BodyPose3d::new(Vec3::new(x, 0.96 + bounce, z), rot),
        left_pitch,
        right_pitch,
        arm_swing,
    )
}

impl Anime {
    fn new(world: &mut World3d) -> Res<Self> {
        let local_space = LocalSpaceConfig3d {
            linear_inertia_scale: 0.35,
            angular_inertia_scale: 0.32,
            max_frame_linear_velocity: 14.0,
            max_frame_angular_velocity: 14.0,
            induced_wind_scale: 0.25,
        };
        let (frame, left_leg_pitch, right_leg_pitch, arm_swing) = anime_motion(0, 0.0);
        let proxies = anime_proxies(left_leg_pitch, right_leg_pitch);

        let skirt_asset = build_pleated_skirt_asset()?;
        let skirt_cfg = SoftBodyConfig3d {
            substeps: 4,
            iterations: 3,
            damping: 1.8,
            enable_rigid_coupling: false,
            enable_self_collision: true,
            enable_surface_self_collision: true,
            local_space,
            ..Default::default()
        };
        let mut skirt = SoftBodyController3d::register(world, 1, skirt_asset, frame, skirt_cfg)?;
        skirt.set_local_colliders(&proxies)?;

        // Flowing back waist sash built directly with `cloth_anisotropic` + `VertexWeightMap3d`.
        let mut ribbon_wm = VertexWeightMap3d::uniform(RIBBON_NX * RIBBON_NY);
        for i in 0..(RIBBON_NX * RIBBON_NY) {
            let row = i / RIBBON_NX;
            let frac = row as f32 / (RIBBON_NY - 1) as f32;
            ribbon_wm.world_transform_influence[i] = 0.2 + 0.75 * frac;
            ribbon_wm.drag[i] = 1.6;
            ribbon_wm.lift[i] = 1.0;
        }
        let ribbon_asset = SoftBodyAsset3d::cloth_anisotropic(
            RIBBON_NX, RIBBON_NY, 0.055, 0.085, 0.012, 1.0e-6, 4.0e-4, 8.0e-5, 6.0e-4, 3.0e-3, None,
        )?
        .with_vertex_weight_map(ribbon_wm)?;
        let ribbon_pose = BodyPose3d::new(
            frame.p + frame.q.rotate(Vec3::new(-0.11, 0.02, -0.23)),
            frame.q,
        );
        let ribbon_cfg = SoftBodyConfig3d {
            substeps: 4,
            iterations: 3,
            damping: 1.5,
            enable_rigid_coupling: false,
            local_space,
            ..Default::default()
        };
        let mut ribbon =
            SoftBodyController3d::register(world, 2, ribbon_asset, ribbon_pose, ribbon_cfg)?;
        ribbon.set_local_colliders(&[LocalCollider3d::plane(Vec3::Y, -0.88)])?;

        let hair_asset = build_hair_asset()?;
        let hair_cfg = SoftBodyConfig3d {
            substeps: 4,
            iterations: 3,
            damping: 1.7,
            enable_rigid_coupling: false,
            local_space,
            ..Default::default()
        };
        let mut hair = SoftBodyController3d::register(world, 3, hair_asset, frame, hair_cfg)?;
        hair.set_local_colliders(&proxies)?;

        let mut anime = Self {
            skirt,
            ribbon,
            hair,
            frame,
            proxies,
            left_leg_pitch,
            right_leg_pitch,
            arm_swing,
            spin_gust: false,
            gust_ticks: 0,
            spin_angle: 0.0,
            saved_frame: frame,
            saved_proxies: proxies,
            saved_left_leg_pitch: left_leg_pitch,
            saved_right_leg_pitch: right_leg_pitch,
            saved_arm_swing: arm_swing,
            saved_spin_gust: false,
            saved_gust_ticks: 0,
            saved_spin_angle: 0.0,
        };
        anime.apply_wind()?;
        Ok(anime)
    }

    pub fn apply_wind(&mut self) -> Res {
        let gust_active = self.spin_gust || self.gust_ticks > 0;
        let zones = if gust_active {
            [
                WindZone3d::Directional {
                    velocity: Vec3::new(3.2, 0.9, 1.4),
                },
                WindZone3d::Vortex {
                    center: self.frame.p,
                    axis: Vec3::Y,
                    tangential_speed: 6.5,
                    inward_pull: -1.4,
                    radius: 0.9,
                },
                WindZone3d::Turbulence {
                    strength: 2.2,
                    frequency: 2.4,
                    speed: 3.5,
                    seed: 42,
                },
            ]
        } else {
            [
                WindZone3d::Directional {
                    velocity: Vec3::new(1.5, 0.15, 0.5),
                },
                WindZone3d::Turbulence {
                    strength: 0.9,
                    frequency: 1.8,
                    speed: 2.2,
                    seed: 7,
                },
                WindZone3d::Directional {
                    velocity: Vec3::ZERO,
                },
            ]
        };
        let slice = if gust_active { &zones[..] } else { &zones[..2] };
        self.skirt.set_wind_zones(slice)?;
        self.ribbon.set_wind_zones(slice)?;
        self.hair.set_wind_zones(slice)?;
        Ok(())
    }

    fn step(&mut self, world: &mut World3d, tick: u32) -> Res {
        let gust_active = self.spin_gust || self.gust_ticks > 0;
        if gust_active {
            let omega_spin = if self.spin_gust { 5.2 } else { 7.4 };
            self.spin_angle += omega_spin * DT;
            if self.spin_angle > std::f32::consts::TAU {
                self.spin_angle -= std::f32::consts::TAU;
            }
        }
        if self.gust_ticks > 0 {
            self.gust_ticks -= 1;
        }
        let (frame, left_pitch, right_pitch, arm_swing) = anime_motion(tick + 1, self.spin_angle);
        self.frame = frame;
        self.left_leg_pitch = left_pitch;
        self.right_leg_pitch = right_pitch;
        self.arm_swing = arm_swing;
        self.proxies = anime_proxies(left_pitch, right_pitch);

        self.skirt.set_reference_frame(frame, DT)?;
        let ribbon_pose = BodyPose3d::new(
            frame.p + frame.q.rotate(Vec3::new(-0.11, 0.02, -0.23)),
            frame.q,
        );
        self.ribbon.set_reference_frame(ribbon_pose, DT)?;
        self.hair.set_reference_frame(frame, DT)?;
        self.apply_wind()?;

        for (idx, p) in self.proxies.iter().enumerate() {
            self.skirt.update_local_collider_pose(idx, p.shape)?;
            self.hair.update_local_collider_pose(idx, p.shape)?;
        }

        self.skirt.prepare_step(world, DT, &InlineScheduler)?;
        self.ribbon.prepare_step(world, DT, &InlineScheduler)?;
        self.hair.step(world, DT)
    }

    fn capture(&mut self) {
        self.saved_frame = self.frame;
        self.saved_proxies = self.proxies;
        self.saved_left_leg_pitch = self.left_leg_pitch;
        self.saved_right_leg_pitch = self.right_leg_pitch;
        self.saved_arm_swing = self.arm_swing;
        self.saved_spin_gust = self.spin_gust;
        self.saved_gust_ticks = self.gust_ticks;
        self.saved_spin_angle = self.spin_angle;
    }

    fn restore(&mut self) {
        self.frame = self.saved_frame;
        self.proxies = self.saved_proxies;
        self.left_leg_pitch = self.saved_left_leg_pitch;
        self.right_leg_pitch = self.saved_right_leg_pitch;
        self.arm_swing = self.saved_arm_swing;
        self.spin_gust = self.saved_spin_gust;
        self.gust_ticks = self.saved_gust_ticks;
        self.spin_angle = self.saved_spin_angle;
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
