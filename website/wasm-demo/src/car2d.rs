use crate::{DT, Res};
use baryx::foundation::hash::CanonicalHasher;
use baryx_2d::*;
use verim::math::{abs_f32, clamp_f32, max_f32, sin_cos};

pub const CAR2D_TARGET_Y: f32 = 1.1;
pub const MAX_BLASTS: usize = 8;
const MAX_BLAST_LIN_SPEED: f32 = 15.0;
const MAX_BLAST_ANG_SPEED: f32 = 16.0;

#[derive(Clone, Copy)]
pub struct Blast2d {
    pub pos: Vec2,
    pub tick: u32,
}

pub struct Car2d {
    pub world: World2d,
    pub snapshot: World2dSnapshot,
    pub chassis: BodyId,
    pub wheels: [BodyId; 2],
    pub wheel_mounts: [Vec2; 2],
    pub wheel_joints: [JointId; 2],
    pub terrain_pts: Vec<Vec2>,
    pub dir: i8,
    pub boost: bool,
    pub blasts: Vec<Blast2d>,
    pub stall_ticks: u16,
    pub tilt_ticks: u16,
    saved_dir: i8,
    saved_boost: bool,
    saved_blasts: Vec<Blast2d>,
    saved_stall_ticks: u16,
    saved_tilt_ticks: u16,
}

fn terrain_height(x: f32) -> f32 {
    let (s1, _) = sin_cos(x * 0.38);
    let (_, c2) = sin_cos(x * 0.76);
    let base = 0.44 * s1 + 0.20 * c2;
    let abs_x = abs_f32(x);
    let rim = if abs_x > 7.6 {
        let u = abs_x - 7.6;
        0.62 * u * u
    } else {
        0.0
    };
    base + rim
}

impl Car2d {
    pub fn new() -> Res<Self> {
        let cfg = SolverConfig {
            substeps: 6,
            ..Default::default()
        };
        let mut world = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg)?;

        // Rolling ghost-free Chain2d hills bounded by curved upward half-pipe end curbs.
        let ground = world.create_body(BodyDesc2d::static_at(Vec2::ZERO))?;
        let mut terrain_pts = Vec::with_capacity(67);
        let y_left = terrain_height(-10.4);
        let y_right = terrain_height(10.4);
        let curb_top = 8.4_f32;
        // Left curved upward curb + subtle inward top lip (left-to-right winding keeps normals inward).
        terrain_pts.push(Vec2::new(-10.05, curb_top));
        terrain_pts.push(Vec2::new(-10.72, curb_top - 0.55));
        terrain_pts.push(Vec2::new(-11.02, curb_top - 1.35));
        terrain_pts.push(Vec2::new(
            -10.96,
            y_left + (curb_top - 1.35 - y_left) * 0.52,
        ));
        terrain_pts.push(Vec2::new(-10.72, y_left + 0.58));
        for i in 0..=54 {
            let x = -10.4 + (i as f32 / 54.0) * 20.8;
            terrain_pts.push(Vec2::new(x, terrain_height(x)));
        }
        // Right curved upward curb + subtle inward top lip.
        terrain_pts.push(Vec2::new(10.72, y_right + 0.58));
        terrain_pts.push(Vec2::new(
            10.96,
            y_right + (curb_top - 1.35 - y_right) * 0.52,
        ));
        terrain_pts.push(Vec2::new(11.02, curb_top - 1.35));
        terrain_pts.push(Vec2::new(10.72, curb_top - 0.55));
        terrain_pts.push(Vec2::new(10.05, curb_top));

        let ground_mat = ChainMaterial2d {
            friction: 1.35,
            restitution: 0.05,
            ..Default::default()
        };
        world.attach_chain(
            ground,
            &ChainDesc2d::open(terrain_pts.clone()).with_material(ground_mat),
        )?;

        // Wide low-CG 2-part dynamic off-road buggy (heavy lower skidplate + light roll-cage cabin).
        let start_x = -5.6_f32;
        let start_y = terrain_height(start_x) + 1.15;
        let mut chassis_desc = BodyDesc2d::dynamic_at(Vec2::new(start_x, start_y));
        chassis_desc.linear_damping = 0.10;
        chassis_desc.angular_damping = 0.75;
        let chassis = world.create_body(chassis_desc)?;

        let mut lower = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.32, 0.22))?));
        lower.density = 3.2;
        lower.friction = 0.35;
        world.attach_shape(chassis, lower)?;

        let mut cabin = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.56, 0.18))?));
        cabin.local_transform.p = Vec2::new(-0.14, 0.34);
        cabin.density = 0.26;
        cabin.friction = 0.30;
        world.attach_shape(chassis, cabin)?;

        let wheel_mounts = [Vec2::new(-0.92, -0.44), Vec2::new(0.92, -0.44)];
        let mut wheels = [chassis, chassis];
        let mut wheel_joints = [JointId::NULL, JointId::NULL];
        for (idx, &mount) in wheel_mounts.iter().enumerate() {
            let mut w_desc =
                BodyDesc2d::dynamic_at(Vec2::new(start_x + mount.x, start_y + mount.y));
            w_desc.angular_damping = 0.15;
            let wheel = world.create_body(w_desc)?;
            let mut tire = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.44)?));
            tire.density = 1.4;
            tire.friction = 1.70;
            tire.restitution = 0.08;
            world.attach_shape(wheel, tire)?;

            let mut jdesc = JointDesc2d::wheel(chassis, wheel, mount, Vec2::ZERO, Vec2::Y);
            if let JointKind2d::Wheel {
                spring_hertz,
                spring_damping_ratio,
                ..
            } = &mut jdesc.kind
            {
                *spring_hertz = 4.6;
                *spring_damping_ratio = 0.58;
            }
            let jid = world.create_joint(jdesc)?;
            world.set_joint_limits(jid, Some((-0.42, 0.28)))?;
            wheels[idx] = wheel;
            wheel_joints[idx] = jid;
        }

        // Light, spaced-out smashable props (sized under tire radius so wheels roll smoothly over them).
        for &(px, is_crate) in &[
            (-3.0_f32, true),
            (-0.9, false),
            (1.2, true),
            (3.1, false),
            (5.0, true),
            (6.5, false),
        ] {
            let py = terrain_height(px) + 0.45;
            let mut prop = BodyDesc2d::dynamic_at(Vec2::new(px, py));
            prop.linear_damping = 0.20;
            prop.angular_damping = 1.4;
            let id = world.create_body(prop)?;
            let shape = if is_crate {
                Shape2d::Box(Box2d::try_new(Vec2::splat(0.21))?)
            } else {
                Shape2d::Circle(Circle2d::try_new(0.23)?)
            };
            let mut sd = ShapeDesc2d::new(shape);
            sd.density = 0.42;
            sd.friction = 0.45;
            sd.restitution = 0.24;
            world.attach_shape(id, sd)?;
        }

        let mut car = Self {
            world,
            snapshot: World2dSnapshot::default(),
            chassis,
            wheels,
            wheel_mounts,
            wheel_joints,
            terrain_pts,
            dir: 1,
            boost: false,
            blasts: Vec::new(),
            stall_ticks: 0,
            tilt_ticks: 0,
            saved_dir: 1,
            saved_boost: false,
            saved_blasts: Vec::new(),
            saved_stall_ticks: 0,
            saved_tilt_ticks: 0,
        };
        car.apply_motor()?;
        Ok(car)
    }

    fn apply_motor(&mut self) -> Res {
        // Negative omega spins CW, propelling the car in +X.
        let base_speed = if self.boost { 21.5 } else { 13.5 };
        let max_effort = if self.boost { 85.0 } else { 48.0 };
        let omega = -(self.dir as f32) * base_speed;
        for &jid in &self.wheel_joints {
            self.world.set_joint_drive(
                jid,
                Some(JointDrive2d {
                    speed: omega,
                    max_effort,
                }),
            )?;
        }
        Ok(())
    }

    pub fn step(&mut self, tick: u32) -> Res {
        if let Some(pose) = self.world.body_transform(self.chassis) {
            let turn_x = if self.boost { 5.4 } else { 6.4 };
            if pose.p.x > turn_x && self.dir > 0 {
                self.dir = -1;
                self.apply_motor()?;
            } else if pose.p.x < -turn_x && self.dir < 0 {
                self.dir = 1;
                self.apply_motor()?;
            }
            let (lin_v, ang_v) = self
                .world
                .body_velocity(self.chassis)
                .unwrap_or((Vec2::ZERO, 0.0));

            // Proportional tilt righting whenever pitched beyond ~44 deg (including 90 deg vertical stands).
            if pose.q.cos < 0.72 {
                if pose.q.cos < 0.0 {
                    let sign = if pose.q.sin >= 0.0 { -1.0 } else { 1.0 };
                    let torque = sign * 72.0 - ang_v * 4.0;
                    self.world
                        .apply_angular_impulse(self.chassis, torque * DT)?;
                } else {
                    let torque = -44.0 * pose.q.sin - ang_v * 4.5;
                    self.world
                        .apply_angular_impulse(self.chassis, torque * DT)?;
                }
            }

            // Crisp self-righting jack pulse if pitched past ~70 deg for 0.42 s (breaks roof friction / 90 deg balance).
            if pose.q.cos < 0.35 {
                self.tilt_ticks = self.tilt_ticks.saturating_add(1);
                if self.tilt_ticks >= 25 {
                    let sign = if pose.q.sin >= 0.0 { -1.0 } else { 1.0 };
                    self.world
                        .apply_impulse(self.chassis, Vec2::new(-pose.p.x * 0.25, 13.5))?;
                    self.world
                        .apply_angular_impulse(self.chassis, sign * 11.5)?;
                    self.tilt_ticks = 0;
                }
            } else {
                self.tilt_ticks = 0;
            }

            // Anti-stall recovery: if horizontal speed stalls for 0.75 s, unstick & reverse direction.
            if abs_f32(lin_v.x) < 0.45 {
                self.stall_ticks = self.stall_ticks.saturating_add(1);
                if self.stall_ticks >= 45 {
                    self.dir = if pose.p.x > 4.0 {
                        -1
                    } else if pose.p.x < -4.0 {
                        1
                    } else {
                        -self.dir
                    };
                    self.apply_motor()?;
                    let hop = Vec2::new(self.dir as f32 * 5.0, 4.8);
                    self.world.apply_impulse(self.chassis, hop)?;
                    if pose.q.cos < 0.85 {
                        let sign = if pose.q.sin >= 0.0 { -1.0 } else { 1.0 };
                        self.world.apply_angular_impulse(self.chassis, sign * 9.5)?;
                    }
                    self.stall_ticks = 0;
                }
            } else {
                self.stall_ticks = 0;
            }
        }
        self.world.step_with_scheduler(DT, &InlineScheduler)?;
        self.blasts.retain(|b| tick.wrapping_sub(b.tick) <= 28);
        Ok(())
    }

    pub fn toggle_boost(&mut self) -> Res {
        self.boost = !self.boost;
        self.apply_motor()?;
        // Add a brisk horizontal kick so the boost feels immediately responsive.
        if self.boost {
            let kick = Vec2::new(self.dir as f32 * 4.2, 0.8);
            self.world.apply_impulse(self.chassis, kick)?;
        }
        Ok(())
    }

    fn apply_blast(&mut self, pos: Vec2, tick: u32) -> Res {
        let desc = ExplosionDesc2d::new(pos, 2.2, 2.2, 5.2);
        let _ = self.world.explode(desc)?;
        // Clamp dynamic velocities so stacked Boost + Blast clicks stay dramatic yet contained.
        let mut clamped = [(BodyId::NULL, Vec2::ZERO, 0.0_f32); 16];
        let mut clamp_count = 0usize;
        self.world.visit_bodies(|id, _| {
            if self.world.body_type(id) == Some(BodyType::Dynamic)
                && let Some((v, w)) = self.world.body_velocity(id)
            {
                let speed = v.length();
                let next_v = if speed > MAX_BLAST_LIN_SPEED {
                    v * (MAX_BLAST_LIN_SPEED / speed)
                } else {
                    v
                };
                let next_w = clamp_f32(w, -MAX_BLAST_ANG_SPEED, MAX_BLAST_ANG_SPEED);
                if (speed > MAX_BLAST_LIN_SPEED || abs_f32(w) > MAX_BLAST_ANG_SPEED)
                    && clamp_count < clamped.len()
                {
                    clamped[clamp_count] = (id, next_v, next_w);
                    clamp_count += 1;
                }
            }
        });
        for &(id, v, w) in &clamped[..clamp_count] {
            self.world.set_body_velocity(id, v, w)?;
        }
        if self.blasts.len() >= MAX_BLASTS {
            self.blasts.remove(0);
        }
        self.blasts.push(Blast2d { pos, tick });
        Ok(())
    }

    pub fn explode_near_car(&mut self, tick: u32) -> Res {
        let pos = self
            .world
            .body_transform(self.chassis)
            .map_or(Vec2::new(0.0, 0.5), |tf| {
                let bx = clamp_f32(tf.p.x + self.dir as f32 * 0.9, -9.2, 9.2);
                let by = max_f32(tf.p.y - 0.55, terrain_height(bx) - 0.25);
                Vec2::new(bx, by)
            });
        self.apply_blast(pos, tick)
    }

    pub fn explode_at(&mut self, screen_x: f32, screen_y: f32, dist: f32, tick: u32) -> Res {
        let wx = clamp_f32(screen_x * dist, -9.8, 9.8);
        let wy = clamp_f32(CAR2D_TARGET_Y + screen_y * dist, -1.2, 6.5);
        let pos = Vec2::new(wx, max_f32(wy, terrain_height(wx) - 0.3));
        self.apply_blast(pos, tick)
    }

    pub fn capture(&mut self) {
        self.world.capture_snapshot(&mut self.snapshot);
        self.saved_dir = self.dir;
        self.saved_boost = self.boost;
        self.saved_blasts.clone_from(&self.blasts);
        self.saved_stall_ticks = self.stall_ticks;
        self.saved_tilt_ticks = self.tilt_ticks;
    }

    pub fn restore(&mut self) -> Res {
        self.world.restore_snapshot(&self.snapshot)?;
        self.dir = self.saved_dir;
        self.boost = self.saved_boost;
        self.blasts.clone_from(&self.saved_blasts);
        self.stall_ticks = self.saved_stall_ticks;
        self.tilt_ticks = self.saved_tilt_ticks;
        Ok(())
    }

    pub fn digest(&self) -> Res<[u8; 32]> {
        let world = self.world.canonical_digest(DigestMode::ExactInternal)?;
        let mut h = CanonicalHasher::new("baryx.playground.car2d.v1");
        for chunk in world.as_chunks::<4>().0 {
            h.push_u32(u32::from_le_bytes(*chunk));
        }
        h.push_u32(u32::from(self.boost));
        h.push_u32(if self.dir > 0 { 1 } else { 0 });
        h.push_u32(u32::from(self.stall_ticks));
        h.push_u32(u32::from(self.tilt_ticks));
        Ok(h.finalize())
    }
}
