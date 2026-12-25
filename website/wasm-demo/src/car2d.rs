use crate::{DT, Res};
use baryx::foundation::hash::CanonicalHasher;
use baryx_2d::*;
use verim::math::{abs_f32, clamp_f32, max_f32, sin_cos};

pub const CAR2D_TARGET_Y: f32 = 1.1;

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
    saved_dir: i8,
    saved_boost: bool,
    saved_blasts: Vec<Blast2d>,
}

fn terrain_height(x: f32) -> f32 {
    let (s1, _) = sin_cos(x * 0.42);
    let (_, c2) = sin_cos(x * 0.88);
    let base = 0.55 * s1 + 0.28 * c2;
    let abs_x = abs_f32(x);
    let rim = if abs_x > 8.2 {
        let u = abs_x - 8.2;
        0.48 * u * u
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

        // Rolling ghost-free Chain2d hills bounded by banked turn-around walls.
        let ground = world.create_body(BodyDesc2d::static_at(Vec2::ZERO))?;
        let mut terrain_pts = Vec::with_capacity(57);
        terrain_pts.push(Vec2::new(-11.4, 5.2));
        for i in 0..=54 {
            let x = -11.0 + (i as f32 / 54.0) * 22.0;
            terrain_pts.push(Vec2::new(x, terrain_height(x)));
        }
        terrain_pts.push(Vec2::new(11.4, 5.2));

        let ground_mat = ChainMaterial2d {
            friction: 1.25,
            restitution: 0.05,
            ..Default::default()
        };
        world.attach_chain(
            ground,
            &ChainDesc2d::open(terrain_pts.clone()).with_material(ground_mat),
        )?;

        // Sleek 2-part dynamic chassis (lower frame + upper cabin).
        let start_x = -5.6_f32;
        let start_y = terrain_height(start_x) + 1.18;
        let mut chassis_desc = BodyDesc2d::dynamic_at(Vec2::new(start_x, start_y));
        chassis_desc.linear_damping = 0.12;
        chassis_desc.angular_damping = 0.6;
        let chassis = world.create_body(chassis_desc)?;

        let mut lower = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(1.18, 0.26))?));
        lower.density = 1.8;
        lower.friction = 0.4;
        world.attach_shape(chassis, lower)?;

        let mut cabin = ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(0.56, 0.20))?));
        cabin.local_transform.p = Vec2::new(-0.12, 0.42);
        cabin.density = 0.7;
        cabin.friction = 0.35;
        world.attach_shape(chassis, cabin)?;

        let wheel_mounts = [Vec2::new(-0.84, -0.44), Vec2::new(0.84, -0.44)];
        let mut wheels = [chassis, chassis];
        let mut wheel_joints = [JointId::NULL, JointId::NULL];
        for (idx, &mount) in wheel_mounts.iter().enumerate() {
            let mut w_desc =
                BodyDesc2d::dynamic_at(Vec2::new(start_x + mount.x, start_y + mount.y));
            w_desc.angular_damping = 0.15;
            let wheel = world.create_body(w_desc)?;
            let mut tire = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.40)?));
            tire.density = 1.4;
            tire.friction = 1.55;
            tire.restitution = 0.08;
            world.attach_shape(wheel, tire)?;

            let mut jdesc = JointDesc2d::wheel(chassis, wheel, mount, Vec2::ZERO, Vec2::Y);
            if let JointKind2d::Wheel {
                spring_hertz,
                spring_damping_ratio,
                ..
            } = &mut jdesc.kind
            {
                *spring_hertz = 5.4;
                *spring_damping_ratio = 0.68;
            }
            let jid = world.create_joint(jdesc)?;
            world.set_joint_limits(jid, Some((-0.34, 0.28)))?;
            wheels[idx] = wheel;
            wheel_joints[idx] = jid;
        }

        // Dynamic props (crates and boulders) resting on the hills for suspension + blast play.
        for &(px, is_crate) in &[
            (-2.1_f32, true),
            (-1.2, false),
            (0.6, true),
            (1.4, true),
            (3.6, false),
            (5.4, true),
        ] {
            let py = terrain_height(px) + 0.55;
            let mut prop = BodyDesc2d::dynamic_at(Vec2::new(px, py));
            prop.linear_damping = 0.15;
            prop.angular_damping = 0.25;
            let id = world.create_body(prop)?;
            let shape = if is_crate {
                Shape2d::Box(Box2d::try_new(Vec2::splat(0.28))?)
            } else {
                Shape2d::Circle(Circle2d::try_new(0.27)?)
            };
            let mut sd = ShapeDesc2d::new(shape);
            sd.density = 0.45;
            sd.friction = 0.6;
            sd.restitution = 0.2;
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
            saved_dir: 1,
            saved_boost: false,
            saved_blasts: Vec::new(),
        };
        car.apply_motor()?;
        Ok(car)
    }

    fn apply_motor(&mut self) -> Res {
        // Negative omega spins CW, propelling the car in +X.
        let base_speed = if self.boost { 22.0 } else { 13.5 };
        let max_effort = if self.boost { 88.0 } else { 46.0 };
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
            if pose.p.x > 6.8 && self.dir > 0 {
                self.dir = -1;
                self.apply_motor()?;
            } else if pose.p.x < -6.8 && self.dir < 0 {
                self.dir = 1;
                self.apply_motor()?;
            }
            // Gentle righting torque if a blast flips the buggy upside down.
            if pose.q.cos < -0.15 {
                let torque = if pose.q.sin >= 0.0 { -16.0 } else { 16.0 };
                self.world
                    .apply_angular_impulse(self.chassis, torque * DT)?;
            }
        }
        self.world.step(DT, &InlineScheduler)?;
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

    pub fn explode_at(&mut self, screen_x: f32, screen_y: f32, dist: f32, tick: u32) -> Res {
        let pos = if abs_f32(screen_x) < 1e-4 && abs_f32(screen_y) < 1e-4 {
            // Toolbar "Blast" button fires directly under/ahead of the car.
            self.world
                .body_transform(self.chassis)
                .map_or(Vec2::new(0.0, 0.5), |tf| {
                    tf.p + Vec2::new(self.dir as f32 * 1.2, -0.55)
                })
        } else {
            let wx = clamp_f32(screen_x * dist, -10.5, 10.5);
            let wy = clamp_f32(CAR2D_TARGET_Y + screen_y * dist, -1.5, 6.0);
            Vec2::new(wx, max_f32(wy, terrain_height(wx) - 0.3))
        };
        let desc = ExplosionDesc2d::new(pos, 2.4, 2.4, 15.0);
        let _ = self.world.explode(desc)?;
        self.blasts.push(Blast2d { pos, tick });
        Ok(())
    }

    pub fn capture(&mut self) {
        self.world.capture_snapshot(&mut self.snapshot);
        self.saved_dir = self.dir;
        self.saved_boost = self.boost;
        self.saved_blasts.clone_from(&self.blasts);
    }

    pub fn restore(&mut self) -> Res {
        self.world.restore_snapshot(&self.snapshot)?;
        self.dir = self.saved_dir;
        self.boost = self.saved_boost;
        self.blasts.clone_from(&self.saved_blasts);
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
        Ok(h.finalize())
    }
}
