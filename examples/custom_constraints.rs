//! Build custom mechanical constraints (gear, counterweight pulley, and rack-and-pinion)
//! using `UserConstraint3d` and verify exact analytical coupling plus deterministic rollback.

use baryx::d3::prelude::*;
use baryx::foundation::hash::CanonicalHasher;
use baryx::math::{abs_f32, clamp_f32};

/// Couples two bodies rotating around world `+Z`: `omega_a.z + ratio * omega_b.z = 0`.
#[derive(Clone)]
struct GearConstraint {
    bodies: [BodyId; 2],
    ratio: f32,
    effective_mass: f32,
}

impl GearConstraint {
    fn new(body_a: BodyId, body_b: BodyId, inv_izz_a: f32, inv_izz_b: f32, ratio: f32) -> Self {
        let inv_k = inv_izz_a + ratio * ratio * inv_izz_b;
        Self {
            bodies: [body_a, body_b],
            ratio,
            effective_mass: 1.0 / inv_k,
        }
    }
}

impl UserConstraint for GearConstraint {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = self.effective_mass;
        row.min_impulse = -1.0e5;
        row.max_impulse = 1.0e5;
    }
}

impl UserConstraint3d for GearConstraint {
    fn sequential_rows(&self) -> bool {
        true
    }

    fn solve_row(&mut self, _row: usize, velocity: f32, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.impulse = clamp_f32(
            row.impulse - row.effective_mass * velocity,
            row.min_impulse,
            row.max_impulse,
        );
    }

    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec3, Vec3) {
        if body == self.bodies[0] {
            (Vec3::ZERO, Vec3::Z)
        } else if body == self.bodies[1] {
            (Vec3::ZERO, Vec3::Z * self.ratio)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(1);
        h.push_f32(self.ratio)?;
        h.push_f32(self.effective_mass)
    }
}

/// Couples two vertically guided bodies over an ideal pulley: `v_a.y + ratio * v_b.y = 0`.
#[derive(Clone)]
struct PulleyConstraint {
    bodies: [BodyId; 2],
    ratio: f32,
    effective_mass: f32,
}

impl PulleyConstraint {
    fn new(body_a: BodyId, body_b: BodyId, inv_mass_a: f32, inv_mass_b: f32, ratio: f32) -> Self {
        let inv_k = inv_mass_a + ratio * ratio * inv_mass_b;
        Self {
            bodies: [body_a, body_b],
            ratio,
            effective_mass: 1.0 / inv_k,
        }
    }
}

impl UserConstraint for PulleyConstraint {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = self.effective_mass;
        row.min_impulse = -1.0e5;
        row.max_impulse = 1.0e5;
    }
}

impl UserConstraint3d for PulleyConstraint {
    fn sequential_rows(&self) -> bool {
        true
    }

    fn solve_row(&mut self, _row: usize, velocity: f32, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.impulse = clamp_f32(
            row.impulse - row.effective_mass * velocity,
            row.min_impulse,
            row.max_impulse,
        );
    }

    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec3, Vec3) {
        if body == self.bodies[0] {
            (Vec3::Y, Vec3::ZERO)
        } else if body == self.bodies[1] {
            (Vec3::Y * self.ratio, Vec3::ZERO)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(2);
        h.push_f32(self.ratio)?;
        h.push_f32(self.effective_mass)
    }
}

/// Couples a sliding rack (`+X`) to a rotating pinion (`+Z` axis, pitch radius `radius`):
/// `v_rack.x - radius * omega_pinion.z = 0`.
#[derive(Clone)]
struct RackAndPinionConstraint {
    bodies: [BodyId; 2],
    radius: f32,
    effective_mass: f32,
}

impl RackAndPinionConstraint {
    fn new(
        rack: BodyId,
        pinion: BodyId,
        inv_mass_rack: f32,
        inv_izz_pinion: f32,
        radius: f32,
    ) -> Self {
        let inv_k = inv_mass_rack + radius * radius * inv_izz_pinion;
        Self {
            bodies: [rack, pinion],
            radius,
            effective_mass: 1.0 / inv_k,
        }
    }
}

impl UserConstraint for RackAndPinionConstraint {
    fn bodies(&self) -> &[BodyId] {
        &self.bodies
    }

    fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.effective_mass = self.effective_mass;
        row.min_impulse = -1.0e5;
        row.max_impulse = 1.0e5;
    }
}

impl UserConstraint3d for RackAndPinionConstraint {
    fn sequential_rows(&self) -> bool {
        true
    }

    fn solve_row(&mut self, _row: usize, velocity: f32, ctx: &mut ConstraintStageContext<'_>) {
        let row = &mut ctx.rows_mut()[0];
        row.impulse = clamp_f32(
            row.impulse - row.effective_mass * velocity,
            row.min_impulse,
            row.max_impulse,
        );
    }

    fn jacobian(&self, _row: usize, body: BodyId) -> (Vec3, Vec3) {
        if body == self.bodies[0] {
            (Vec3::X, Vec3::ZERO)
        } else if body == self.bodies[1] {
            (Vec3::ZERO, -Vec3::Z * self.radius)
        } else {
            (Vec3::ZERO, Vec3::ZERO)
        }
    }

    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(3);
        h.push_f32(self.radius)?;
        h.push_f32(self.effective_mass)
    }
}

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let dt = 1.0 / 60.0;
    let hinge_z = Quat::from_axis_angle(Vec3::Y, -std::f32::consts::FRAC_PI_2);
    let slide_y = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2);

    // 1. 2:1 Gear train around world +Z: motor drives gear A at +4 rad/s -> gear B spins at -2 rad/s.
    let frame = world.create_body(BodyDesc3d::static_at(Vec3::new(-6.0, 2.0, 0.0)))?;
    let mut gear_a_desc = BodyDesc3d::dynamic_at(Vec3::new(-6.0, 2.0, 0.0));
    gear_a_desc.gravity_scale = 0.0;
    let gear_a = world.create_body(gear_a_desc)?;
    let mut gear_b_desc = BodyDesc3d::dynamic_at(Vec3::new(-4.0, 2.0, 0.0));
    gear_b_desc.gravity_scale = 0.0;
    let gear_b = world.create_body(gear_b_desc)?;
    let disk = Shape3d::Box(Box3d::try_new(Vec3::new(0.5, 0.5, 0.1))?);
    let disk_mass = disk.compute_mass_properties(1.0);
    world.attach_shape(gear_a, ShapeDesc3d::new(disk.clone()))?;
    world.attach_shape(gear_b, ShapeDesc3d::new(disk))?;

    world.create_joint(JointDesc3d::revolute(
        frame,
        gear_a,
        JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            local_rot_a: hinge_z,
            local_rot_b: hinge_z,
        },
        None,
        Some(JointDrive3d {
            speed: 4.0,
            max_effort: 60.0,
        }),
    ))?;
    world.create_joint(JointDesc3d::revolute(
        frame,
        gear_b,
        JointFrame3d {
            local_anchor_a: Vec3::new(2.0, 0.0, 0.0),
            local_anchor_b: Vec3::ZERO,
            local_rot_a: hinge_z,
            local_rot_b: hinge_z,
        },
        None,
        None,
    ))?;
    world.register_user_constraint(GearConstraint::new(
        gear_a,
        gear_b,
        disk_mass.inv_inertia.zz,
        disk_mass.inv_inertia.zz,
        2.0,
    ))?;

    // 2. Atwood counterweight pulley (3 kg vs 1 kg) -> exact acceleration a = (3 - 1)/(3 + 1) * g = 0.5g.
    let shaft = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, 4.0, 0.0)))?;
    let weight_a = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(-0.8, 4.0, 0.0)))?;
    let elevator_b = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.8, 4.0, 0.0)))?;
    let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5))?);
    let mut heavy = ShapeDesc3d::new(cube.clone());
    heavy.density = 3.0;
    let mut light = ShapeDesc3d::new(cube);
    light.density = 1.0;
    world.attach_shape(weight_a, heavy)?;
    world.attach_shape(elevator_b, light)?;

    for (body, x_off) in [(weight_a, -0.8), (elevator_b, 0.8)] {
        world.create_joint(JointDesc3d::prismatic(
            shaft,
            body,
            JointFrame3d {
                local_anchor_a: Vec3::new(x_off, 0.0, 0.0),
                local_anchor_b: Vec3::ZERO,
                local_rot_a: slide_y,
                local_rot_b: slide_y,
            },
            None,
            None,
        ))?;
    }
    world.register_user_constraint(PulleyConstraint::new(
        weight_a,
        elevator_b,
        1.0 / 3.0,
        1.0,
        1.0,
    ))?;

    // 3. Rack-and-pinion: pinion (R = 0.5 m) driven at +4 rad/s translates rack along +X at +2 m/s.
    let mount = world.create_body(BodyDesc3d::static_at(Vec3::new(6.0, 2.0, 0.0)))?;
    let mut pinion_desc = BodyDesc3d::dynamic_at(Vec3::new(6.0, 2.0, 0.0));
    pinion_desc.gravity_scale = 0.0;
    let pinion = world.create_body(pinion_desc)?;
    let mut rack_desc = BodyDesc3d::dynamic_at(Vec3::new(6.0, 3.0, 0.0));
    rack_desc.gravity_scale = 0.0;
    let rack = world.create_body(rack_desc)?;
    let pinion_shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.4, 0.4, 0.1))?);
    let pinion_mass = pinion_shape.compute_mass_properties(1.0);
    let rack_shape = Shape3d::Box(Box3d::try_new(Vec3::new(1.0, 0.15, 0.15))?);
    let rack_mass = rack_shape.compute_mass_properties(1.0);
    world.attach_shape(pinion, ShapeDesc3d::new(pinion_shape))?;
    world.attach_shape(rack, ShapeDesc3d::new(rack_shape))?;

    world.create_joint(JointDesc3d::revolute(
        mount,
        pinion,
        JointFrame3d {
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            local_rot_a: hinge_z,
            local_rot_b: hinge_z,
        },
        None,
        Some(JointDrive3d {
            speed: 4.0,
            max_effort: 60.0,
        }),
    ))?;
    world.create_joint(JointDesc3d::prismatic(
        mount,
        rack,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.0, 1.0, 0.0),
            local_anchor_b: Vec3::ZERO,
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
        },
        None,
        None,
    ))?;
    world.register_user_constraint(RackAndPinionConstraint::new(
        rack,
        pinion,
        rack_mass.inv_mass,
        pinion_mass.inv_inertia.zz,
        0.5,
    ))?;

    // Advance 30 ticks, capture rollback checkpoint, run 30 more ticks, then restore and replay.
    for _ in 0..30 {
        world.step(dt)?;
    }
    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    for _ in 0..30 {
        world.step(dt)?;
    }
    let digest_first = world.state_digest(DigestMode::ExactInternal)?;

    let gear_wz_a = world.body_velocity(gear_a).unwrap().1.z;
    let gear_wz_b = world.body_velocity(gear_b).unwrap().1.z;
    let dy_a = world.body_transform(weight_a).unwrap().p.y - 4.0;
    let dy_b = world.body_transform(elevator_b).unwrap().p.y - 4.0;
    let rack_vx = world.body_velocity(rack).unwrap().0.x;
    let pinion_wz = world.body_velocity(pinion).unwrap().1.z;

    world.restore_snapshot(&snapshot)?;
    for _ in 0..30 {
        world.step(dt)?;
    }
    let digest_replay = world.state_digest(DigestMode::ExactInternal)?;

    println!(
        "gear=({gear_wz_a:.2}, {gear_wz_b:.2}) rad/s | pulley_dy=({dy_a:.3}, {dy_b:.3}) m | rack_vx={rack_vx:.2} m/s (pinion_wz={pinion_wz:.2}) | rollback_exact={}",
        digest_first == digest_replay
    );

    assert!(abs_f32(gear_wz_a + 2.0 * gear_wz_b) < 1.0e-2);
    assert!(abs_f32(gear_wz_b - (-2.0)) < 0.1);
    assert!(dy_a < -2.0 && abs_f32(dy_a + dy_b) < 0.05);
    assert!(abs_f32(rack_vx - 0.5 * pinion_wz) < 1.0e-2);
    assert!(abs_f32(rack_vx - 2.0) < 0.1);
    assert_eq!(digest_first, digest_replay);
    Ok(())
}
