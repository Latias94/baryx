use super::super::wire::{
    read_body_motion, read_filter, read_flags, read_joint_bodies, read_vec, write_body_motion,
    write_filter, write_flags, write_joint_bodies, write_vec,
};
use super::super::{
    body_type_from_u8, body_type_to_u8, read_bool, read_opt_combine_rule, read_opt_f32, write_bool,
    write_opt_combine_rule, write_opt_f32,
};
use alloc::sync::Arc;
#[cfg(test)]
use alloc::vec::Vec;
use baryx_2d::{
    BodyDesc2d, Box2d, Capsule2d, ChainSegment2d, Circle2d, CoefficientCombineRule,
    ConvexPolygon2d, JointDesc2d, JointKind2d, LimitSpring2d, LockedAxes2d, Rot2, ScaledShape2d,
    Segment2d, Shape2d, ShapeDesc2d, Transform2, Vec2,
};
use baryx_foundation::binary::{BinaryReader, BinaryWriter};
use baryx_foundation::error::PhysicsError;

pub(super) fn write_vec2(w: &mut BinaryWriter<'_>, v: Vec2) -> Result<(), PhysicsError> {
    write_vec(w, [v.x, v.y])
}

pub(super) fn read_vec2(r: &mut BinaryReader<'_>) -> Result<Vec2, PhysicsError> {
    let [x, y] = read_vec(r)?;
    Ok(Vec2::new(x, y))
}

#[cfg(feature = "f64-world")]
pub(super) fn write_dvec2(
    w: &mut BinaryWriter<'_>,
    v: baryx_2d::DVec2,
) -> Result<(), PhysicsError> {
    w.finite_f64(v.x)?;
    w.finite_f64(v.y)
}

#[cfg(feature = "f64-world")]
pub(super) fn read_dvec2(r: &mut BinaryReader<'_>) -> Result<baryx_2d::DVec2, PhysicsError> {
    Ok(baryx_2d::DVec2::new(r.finite_f64()?, r.finite_f64()?))
}

pub(super) fn write_rot2(w: &mut BinaryWriter<'_>, q: Rot2) -> Result<(), PhysicsError> {
    w.finite_f32(q.cos)?;
    w.finite_f32(q.sin)
}

pub(super) fn read_rot2(r: &mut BinaryReader<'_>) -> Result<Rot2, PhysicsError> {
    Ok(Rot2 {
        cos: r.finite_f32()?,
        sin: r.finite_f32()?,
    })
}

pub(super) fn write_tf2(w: &mut BinaryWriter<'_>, tf: Transform2) -> Result<(), PhysicsError> {
    write_vec2(w, tf.p)?;
    write_rot2(w, tf.q)
}

pub(super) fn read_tf2(r: &mut BinaryReader<'_>) -> Result<Transform2, PhysicsError> {
    Ok(Transform2 {
        p: read_vec2(r)?,
        q: read_rot2(r)?,
    })
}

#[cfg(feature = "f64-world")]
pub(super) fn write_tf2_f64(
    w: &mut BinaryWriter<'_>,
    tf: baryx_2d::WorldTransform2F64,
) -> Result<(), PhysicsError> {
    write_dvec2(w, tf.p)?;
    write_rot2(w, tf.q)
}
#[cfg(feature = "f64-world")]
pub(super) fn read_tf2_f64(
    r: &mut BinaryReader<'_>,
) -> Result<baryx_2d::WorldTransform2F64, PhysicsError> {
    Ok(baryx_2d::WorldTransform2F64 {
        p: read_dvec2(r)?,
        q: read_rot2(r)?,
    })
}

pub(super) fn write_body_desc_2d(
    w: &mut BinaryWriter<'_>,
    d: &BodyDesc2d,
) -> Result<(), PhysicsError> {
    w.u8(body_type_to_u8(d.body_type))?;
    write_vec2(w, d.position)?;
    write_rot2(w, d.rotation)?;
    write_vec2(w, d.linear_velocity)?;
    w.finite_f32(d.angular_velocity)?;
    write_body_motion(
        w,
        [d.linear_damping, d.angular_damping, d.gravity_scale],
        [d.enable_sleep, d.start_asleep],
    )?;
    // Preserve the legacy boolean in bit zero and the independent descriptor in bits 1..3.
    if d.locked_axes.0 > LockedAxes2d::ALL_LOCKED.0 {
        return Err(PhysicsError::InvalidParameter);
    }
    let extended = d.max_linear_velocity != f32::MAX
        || d.max_angular_velocity != f32::MAX
        || d.extra_substeps != 0
        || d.extra_solver_iterations != 0;
    w.u8(u8::from(d.fixed_rotation) | (d.locked_axes.0 << 1) | (u8::from(extended) << 4))?;
    if extended {
        w.finite_f32(d.max_linear_velocity)?;
        w.finite_f32(d.max_angular_velocity)?;
        w.u8(d.extra_substeps)?;
        w.u8(d.extra_solver_iterations)?;
    }
    write_bool(w, d.is_bullet)?;
    w.u64(d.user_data)
}

pub(super) fn read_body_desc_2d(r: &mut BinaryReader<'_>) -> Result<BodyDesc2d, PhysicsError> {
    let body_type = body_type_from_u8(r.u8()?)?;
    let position = read_vec2(r)?;
    let rotation = read_rot2(r)?;
    let linear_velocity = read_vec2(r)?;
    let angular_velocity = r.finite_f32()?;
    let ([linear_damping, angular_damping, gravity_scale], [enable_sleep, start_asleep]) =
        read_body_motion(r)?;
    let locks = r.u8()?;
    if locks > 31 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let (max_linear_velocity, max_angular_velocity, extra_substeps, extra_solver_iterations) =
        if locks & 16 != 0 {
            (r.finite_f32()?, r.finite_f32()?, r.u8()?, r.u8()?)
        } else {
            (f32::MAX, f32::MAX, 0, 0)
        };
    Ok(BodyDesc2d {
        max_linear_velocity,
        max_angular_velocity,
        extra_substeps,
        extra_solver_iterations,
        body_type,
        position,
        rotation,
        linear_velocity,
        angular_velocity,
        linear_damping,
        angular_damping,
        gravity_scale,
        enable_sleep,
        start_asleep,
        fixed_rotation: locks & 1 != 0,
        locked_axes: LockedAxes2d((locks >> 1) & 7),
        is_bullet: read_bool(r)?,
        user_data: r.u64()?,
    })
}

fn write_shape_2d(w: &mut BinaryWriter<'_>, s: &Shape2d) -> Result<(), PhysicsError> {
    match s {
        Shape2d::Circle(c) => {
            w.u8(0)?;
            write_vec2(w, c.center)?;
            w.finite_f32(c.radius)
        }
        Shape2d::Box(b) => {
            w.u8(1)?;
            write_vec2(w, b.half_extents)
        }
        Shape2d::Capsule(c) => {
            w.u8(2)?;
            write_vec2(w, c.a)?;
            write_vec2(w, c.b)?;
            w.finite_f32(c.radius)
        }
        Shape2d::Segment(seg) => {
            w.u8(3)?;
            write_vec2(w, seg.a)?;
            write_vec2(w, seg.b)
        }
        Shape2d::ChainSegment(ch) => {
            w.u8(4)?;
            write_vec2(w, ch.ghost1)?;
            write_vec2(w, ch.a)?;
            write_vec2(w, ch.b)?;
            write_vec2(w, ch.ghost2)
        }
        Shape2d::Polygon(poly) => {
            w.u8(5)?;
            w.u8(poly.count)?;
            w.finite_f32(poly.radius)?;
            for &v in &poly.vertices {
                write_vec2(w, v)?;
            }
            for &n in &poly.normals {
                write_vec2(w, n)?;
            }
            Ok(())
        }
        Shape2d::Scaled(sc) => {
            w.u8(6)?;
            write_vec2(w, sc.scale())?;
            write_shape_2d(w, sc.shape())
        }
    }
}

fn read_shape_2d(r: &mut BinaryReader<'_>) -> Result<Shape2d, PhysicsError> {
    read_shape_2d_inner(r, true)
}

fn read_shape_2d_inner(
    r: &mut BinaryReader<'_>,
    allow_scaled: bool,
) -> Result<Shape2d, PhysicsError> {
    let shape = match r.u8()? {
        0 => {
            let center = read_vec2(r)?;
            let radius = r.finite_f32()?;
            Shape2d::Circle(Circle2d::try_new_at(center, radius)?)
        }
        1 => Shape2d::Box(Box2d::try_new(read_vec2(r)?)?),
        2 => {
            let a = read_vec2(r)?;
            let b = read_vec2(r)?;
            let radius = r.finite_f32()?;
            Shape2d::Capsule(Capsule2d::try_from_segment(a, b, radius)?)
        }
        3 => {
            let a = read_vec2(r)?;
            let b = read_vec2(r)?;
            Shape2d::Segment(Segment2d::try_new(a, b)?)
        }
        4 => {
            let g1 = read_vec2(r)?;
            let a = read_vec2(r)?;
            let b = read_vec2(r)?;
            let g2 = read_vec2(r)?;
            Shape2d::ChainSegment(ChainSegment2d::try_new(g1, a, b, g2)?)
        }
        5 => {
            let count = r.u8()?;
            if !(3..=8).contains(&count) {
                return Err(PhysicsError::BinaryMalformed);
            }
            let radius = r.finite_f32()?;
            let mut vertices = [Vec2::ZERO; 8];
            let mut normals = [Vec2::ZERO; 8];
            for p in &mut vertices {
                *p = read_vec2(r)?;
            }
            for n in &mut normals {
                *n = read_vec2(r)?;
            }
            Shape2d::Polygon(ConvexPolygon2d {
                count,
                vertices,
                normals,
                radius,
            })
        }
        6 if allow_scaled => {
            let scale = read_vec2(r)?;
            let baked = read_shape_2d_inner(r, false)?;
            Shape2d::Scaled(Arc::new(ScaledShape2d::from_baked(baked, scale)?))
        }
        _ => return Err(PhysicsError::BinaryMalformed),
    };
    shape.validate()?;
    Ok(shape)
}

pub(super) fn write_shape_desc_2d(
    w: &mut BinaryWriter<'_>,
    d: &ShapeDesc2d,
) -> Result<(), PhysicsError> {
    write_shape_2d(w, &d.shape)?;
    w.u16(d.material_id)?;
    write_tf2(w, d.local_transform)?;
    w.finite_f32(d.density)?;
    w.finite_f32(d.friction)?;
    w.finite_f32(d.restitution)?;
    write_opt_combine_rule(
        w,
        (d.friction_combine_rule != CoefficientCombineRule::DEFAULT_FRICTION)
            .then_some(d.friction_combine_rule),
    )?;
    write_opt_combine_rule(
        w,
        (d.restitution_combine_rule != CoefficientCombineRule::DEFAULT_RESTITUTION)
            .then_some(d.restitution_combine_rule),
    )?;
    w.finite_f32(d.rolling_resistance)?;
    w.finite_f32(d.tangent_speed)?;
    write_filter(w, d.filter)?;
    write_bool(w, d.is_sensor)?;
    w.u8(u8::from(d.enable_hit_events) | (u8::from(d.enable_contact_hooks) << 1))?;
    w.u64(d.user_data)
}

pub(super) fn read_shape_desc_2d(r: &mut BinaryReader<'_>) -> Result<ShapeDesc2d, PhysicsError> {
    let shape = read_shape_2d(r)?;
    let material = r.u16()?;
    let local_transform = read_tf2(r)?;
    let density = r.finite_f32()?;
    let friction = r.finite_f32()?;
    let restitution = r.finite_f32()?;
    let friction_combine_rule = read_opt_combine_rule(r)?;
    let restitution_combine_rule = read_opt_combine_rule(r)?;
    let rolling_resistance = r.finite_f32()?;
    let tangent_speed = r.finite_f32()?;
    let filter = read_filter(r)?;
    let is_sensor = read_bool(r)?;
    let flags = r.u8()?;
    if flags & !0x03 != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let enable_hit_events = flags & 1 != 0;
    let enable_contact_hooks = flags & 2 != 0;
    let user_data = r.u64()?;
    let mut d = ShapeDesc2d::new(shape);
    d.material_id = material;
    d.local_transform = local_transform;
    d.density = density;
    d.friction = friction;
    d.restitution = restitution;
    d.friction_combine_rule =
        friction_combine_rule.unwrap_or(CoefficientCombineRule::DEFAULT_FRICTION);
    d.restitution_combine_rule =
        restitution_combine_rule.unwrap_or(CoefficientCombineRule::DEFAULT_RESTITUTION);
    d.rolling_resistance = rolling_resistance;
    d.tangent_speed = tangent_speed;
    d.filter = filter;
    d.is_sensor = is_sensor;
    d.enable_hit_events = enable_hit_events;
    d.enable_contact_hooks = enable_contact_hooks;
    d.user_data = user_data;
    Ok(d)
}

const JOINT_EXTENSION_BIT: u8 = 1 << 1;
const REVOLUTE_FRICTION_TAG: u8 = 0x80;

pub(super) fn write_joint_desc_2d(
    w: &mut BinaryWriter<'_>,
    d: &JointDesc2d,
) -> Result<(), PhysicsError> {
    write_joint_bodies(w, d.body_a, d.body_b)?;
    match d.kind {
        JointKind2d::Revolute {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
            enable_limit,
            lower_angle,
            upper_angle,
            enable_motor,
            motor_speed,
            max_motor_torque,
            max_friction_torque,
        } => {
            if !max_friction_torque.is_finite() {
                return Err(PhysicsError::NonFinite);
            }
            let has_friction = max_friction_torque != 0.0;
            w.u8(if has_friction {
                REVOLUTE_FRICTION_TAG
            } else {
                0
            })?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            w.finite_f32(reference_angle)?;
            write_bool(w, enable_limit)?;
            w.finite_f32(lower_angle)?;
            w.finite_f32(upper_angle)?;
            write_bool(w, enable_motor)?;
            w.finite_f32(motor_speed)?;
            w.finite_f32(max_motor_torque)?;
            if has_friction {
                w.finite_f32(max_friction_torque)?;
            }
        }
        JointKind2d::Distance {
            local_anchor_a,
            local_anchor_b,
            length,
            min_length,
            max_length,
        } => {
            w.u8(1)?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            w.finite_f32(length)?;
            w.finite_f32(min_length)?;
            w.finite_f32(max_length)?;
        }
        JointKind2d::Weld {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
        } => {
            w.u8(2)?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            w.finite_f32(reference_angle)?;
        }
        JointKind2d::Prismatic {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            reference_angle,
            enable_limit,
            lower_translation,
            upper_translation,
            enable_motor,
            motor_speed,
            max_motor_force,
        } => {
            w.u8(3)?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            write_vec2(w, local_axis_a)?;
            w.finite_f32(reference_angle)?;
            write_bool(w, enable_limit)?;
            w.finite_f32(lower_translation)?;
            w.finite_f32(upper_translation)?;
            write_bool(w, enable_motor)?;
            w.finite_f32(motor_speed)?;
            w.finite_f32(max_motor_force)?;
        }
        JointKind2d::Motor {
            linear_offset,
            angular_offset,
            max_force,
            max_torque,
            correction_factor,
        } => {
            w.u8(4)?;
            write_vec2(w, linear_offset)?;
            w.finite_f32(angular_offset)?;
            w.finite_f32(max_force)?;
            w.finite_f32(max_torque)?;
            w.finite_f32(correction_factor)?;
        }
        JointKind2d::Wheel {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            enable_limit,
            lower_translation,
            upper_translation,
            enable_motor,
            motor_speed,
            max_motor_torque,
            spring_hertz,
            spring_damping_ratio,
        } => {
            w.u8(5)?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            write_vec2(w, local_axis_a)?;
            write_bool(w, enable_limit)?;
            w.finite_f32(lower_translation)?;
            w.finite_f32(upper_translation)?;
            write_bool(w, enable_motor)?;
            w.finite_f32(motor_speed)?;
            w.finite_f32(max_motor_torque)?;
            w.finite_f32(spring_hertz)?;
            w.finite_f32(spring_damping_ratio)?;
        }
        JointKind2d::Filter => w.u8(6)?,
        JointKind2d::Mover {
            target_linear_velocity,
            max_force,
        } => {
            w.u8(7)?;
            write_vec2(w, target_linear_velocity)?;
            write_vec2(w, max_force)?;
        }
        JointKind2d::Pogo {
            local_anchor_a,
            local_anchor_b,
            local_axis_a,
            rest_length,
            spring_hertz,
            spring_damping_ratio,
        } => {
            w.u8(8)?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            write_vec2(w, local_axis_a)?;
            w.finite_f32(rest_length)?;
            w.finite_f32(spring_hertz)?;
            w.finite_f32(spring_damping_ratio)?;
        }
    }
    w.finite_f32(d.hertz)?;
    w.finite_f32(d.damping_ratio)?;
    let extended = d.break_impulse.is_some() || d.limit_spring.is_some();
    write_flags(w, d.collide_connected, extended, JOINT_EXTENSION_BIT)?;
    if extended {
        write_opt_f32(w, d.break_impulse)?;
        match d.limit_spring {
            None => w.u8(0)?,
            Some(sp) => {
                w.u8(1)?;
                w.finite_f32(sp.hertz)?;
                w.finite_f32(sp.damping_ratio)?;
            }
        }
    }
    w.u64(d.user_data)?;
    write_opt_f32(w, d.break_force)?;
    write_opt_f32(w, d.break_torque)
}

pub(super) fn read_joint_desc_2d(r: &mut BinaryReader<'_>) -> Result<JointDesc2d, PhysicsError> {
    let (body_a, body_b) = read_joint_bodies(r)?;
    let kind = match r.u8()? {
        tag @ (0 | REVOLUTE_FRICTION_TAG) => JointKind2d::Revolute {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            reference_angle: r.finite_f32()?,
            enable_limit: read_bool(r)?,
            lower_angle: r.finite_f32()?,
            upper_angle: r.finite_f32()?,
            enable_motor: read_bool(r)?,
            motor_speed: r.finite_f32()?,
            max_motor_torque: r.finite_f32()?,
            max_friction_torque: if tag == REVOLUTE_FRICTION_TAG {
                let friction = r.finite_f32()?;
                if friction == 0.0 {
                    return Err(PhysicsError::BinaryMalformed);
                }
                friction
            } else {
                0.0
            },
        },
        1 => JointKind2d::Distance {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            length: r.finite_f32()?,
            min_length: r.finite_f32()?,
            max_length: r.finite_f32()?,
        },
        2 => JointKind2d::Weld {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            reference_angle: r.finite_f32()?,
        },
        3 => JointKind2d::Prismatic {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            local_axis_a: read_vec2(r)?,
            reference_angle: r.finite_f32()?,
            enable_limit: read_bool(r)?,
            lower_translation: r.finite_f32()?,
            upper_translation: r.finite_f32()?,
            enable_motor: read_bool(r)?,
            motor_speed: r.finite_f32()?,
            max_motor_force: r.finite_f32()?,
        },
        4 => JointKind2d::Motor {
            linear_offset: read_vec2(r)?,
            angular_offset: r.finite_f32()?,
            max_force: r.finite_f32()?,
            max_torque: r.finite_f32()?,
            correction_factor: r.finite_f32()?,
        },
        5 => JointKind2d::Wheel {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            local_axis_a: read_vec2(r)?,
            enable_limit: read_bool(r)?,
            lower_translation: r.finite_f32()?,
            upper_translation: r.finite_f32()?,
            enable_motor: read_bool(r)?,
            motor_speed: r.finite_f32()?,
            max_motor_torque: r.finite_f32()?,
            spring_hertz: r.finite_f32()?,
            spring_damping_ratio: r.finite_f32()?,
        },
        6 => JointKind2d::Filter,
        7 => JointKind2d::Mover {
            target_linear_velocity: read_vec2(r)?,
            max_force: read_vec2(r)?,
        },
        8 => JointKind2d::Pogo {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            local_axis_a: read_vec2(r)?,
            rest_length: r.finite_f32()?,
            spring_hertz: r.finite_f32()?,
            spring_damping_ratio: r.finite_f32()?,
        },
        _ => return Err(PhysicsError::BinaryMalformed),
    };
    let hertz = r.finite_f32()?;
    let damping_ratio = r.finite_f32()?;
    let (collide_connected, extended) = read_flags(r, JOINT_EXTENSION_BIT)?;
    let (break_impulse, limit_spring) = if extended {
        let break_impulse = read_opt_f32(r)?;
        let limit_spring = match r.u8()? {
            0 => None,
            1 => Some(LimitSpring2d::new(r.finite_f32()?, r.finite_f32()?)),
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        if break_impulse.is_none() && limit_spring.is_none() {
            return Err(PhysicsError::BinaryMalformed);
        }
        (break_impulse, limit_spring)
    } else {
        (None, None)
    };
    let user_data = r.u64()?;
    let break_force = read_opt_f32(r)?;
    let break_torque = read_opt_f32(r)?;
    Ok(JointDesc2d {
        body_a,
        body_b,
        kind,
        hertz,
        damping_ratio,
        collide_connected,
        user_data,
        break_force,
        break_torque,
        limit_spring,
        break_impulse,
    })
}

#[test]
fn recorded_joint_2d_preserves_limit_spring_and_break_impulse_and_legacy_wire() {
    let a = baryx_2d::BodyId::from_raw(0, 1);
    let b = baryx_2d::BodyId::from_raw(1, 1);
    let legacy: JointDesc2d = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.5);
    let mut legacy_bytes = Vec::new();
    write_joint_desc_2d(&mut BinaryWriter::new(&mut legacy_bytes), &legacy).unwrap();
    assert_eq!(
        read_joint_desc_2d(&mut BinaryReader::new(&legacy_bytes)).unwrap(),
        legacy
    );

    let full = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.5)
        .with_break_force(120.0)
        .with_limit_spring(LimitSpring2d::new(6.0, 0.7))
        .with_break_impulse(42.0);
    let mut full_bytes = Vec::new();
    write_joint_desc_2d(&mut BinaryWriter::new(&mut full_bytes), &full).unwrap();
    assert_eq!(
        read_joint_desc_2d(&mut BinaryReader::new(&full_bytes)).unwrap(),
        full
    );
}

#[test]
fn recorded_body_preserves_legacy_rotation_and_independent_locks() {
    for fixed_rotation in [false, true] {
        for bits in 0..=7 {
            let desc = BodyDesc2d {
                fixed_rotation,
                locked_axes: LockedAxes2d(bits),
                ..Default::default()
            };
            let mut bytes = Vec::new();
            write_body_desc_2d(&mut BinaryWriter::new(&mut bytes), &desc).unwrap();
            assert_eq!(
                bytes[bytes.len() - 10],
                u8::from(fixed_rotation) | (bits << 1)
            );
            assert_eq!(
                read_body_desc_2d(&mut BinaryReader::new(&bytes)).unwrap(),
                desc
            );
        }
    }
}

#[test]
fn recorded_shape_hook_and_hit_flags_are_independent() {
    for flags in 0_u8..4 {
        let mut desc = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
        desc.enable_hit_events = flags & 1 != 0;
        desc.enable_contact_hooks = flags & 2 != 0;
        let mut bytes = Vec::new();
        write_shape_desc_2d(&mut BinaryWriter::new(&mut bytes), &desc).unwrap();
        let offset = bytes.len() - 9; // Flags precede the trailing user_data.
        assert_eq!(bytes[offset], flags);
        let decoded = read_shape_desc_2d(&mut BinaryReader::new(&bytes)).unwrap();
        assert_eq!(decoded.enable_contact_hooks, desc.enable_contact_hooks);
        assert_eq!(decoded.enable_hit_events, desc.enable_hit_events);
        bytes[offset] |= 4;
        assert!(matches!(
            read_shape_desc_2d(&mut BinaryReader::new(&bytes)),
            Err(PhysicsError::BinaryMalformed)
        ));
    }
}
