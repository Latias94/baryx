use super::super::MAX_SHAPES_PER_CREATE;
use super::super::{
    body_type_from_u8, body_type_to_u8, read_body_id, read_bool, read_opt_combine_rule,
    read_opt_f32, write_body_id, write_bool, write_opt_combine_rule, write_opt_f32,
};
use alloc::{sync::Arc, vec::Vec};
use baryx_2d::{
    BodyDesc2d, Box2d, BreakableJointDesc2d, Capsule2d, ChainSegment2d, Circle2d, CollisionFilter,
    ConvexPolygon2d, JointDesc2d, JointKind2d, JointOptions2d, LimitSpring2d, LockedAxes2d, Rot2,
    ScaledShape2d, Segment2d, Shape2d, ShapeDesc2d, Transform2, Vec2,
};
use baryx_foundation::binary::{BinaryReader, BinaryWriter};
use baryx_foundation::error::PhysicsError;

pub(super) fn write_vec2(w: &mut BinaryWriter<'_>, v: Vec2) -> Result<(), PhysicsError> {
    w.finite_f32(v.x)?;
    w.finite_f32(v.y)
}

pub(super) fn read_vec2(r: &mut BinaryReader<'_>) -> Result<Vec2, PhysicsError> {
    Ok(Vec2::new(r.finite_f32()?, r.finite_f32()?))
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

pub(super) fn write_creation(
    w: &mut BinaryWriter<'_>,
    desc: &BodyDesc2d,
    shapes: &[ShapeDesc2d],
) -> Result<(), PhysicsError> {
    if shapes.len() > MAX_SHAPES_PER_CREATE {
        return Err(PhysicsError::CapacityExceeded);
    }
    write_body_desc_2d(w, desc)?;
    w.u16(shapes.len() as u16)?;
    for shape in shapes {
        write_shape_desc_2d(w, shape)?;
    }
    Ok(())
}

pub(super) fn read_creation(
    r: &mut BinaryReader<'_>,
) -> Result<(BodyDesc2d, Vec<ShapeDesc2d>), PhysicsError> {
    let desc = read_body_desc_2d(r)?;
    let count = r.u16()? as usize;
    if count > MAX_SHAPES_PER_CREATE {
        return Err(PhysicsError::CapacityExceeded);
    }
    let mut shapes = Vec::new();
    shapes
        .try_reserve(count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..count {
        shapes.push(read_shape_desc_2d(r)?);
    }
    Ok((desc, shapes))
}

fn write_body_desc_2d(w: &mut BinaryWriter<'_>, d: &BodyDesc2d) -> Result<(), PhysicsError> {
    w.u8(body_type_to_u8(d.body_type))?;
    write_vec2(w, d.position)?;
    write_rot2(w, d.rotation)?;
    write_vec2(w, d.linear_velocity)?;
    w.finite_f32(d.angular_velocity)?;
    w.finite_f32(d.linear_damping)?;
    w.finite_f32(d.angular_damping)?;
    w.finite_f32(d.gravity_scale)?;
    write_bool(w, d.enable_sleep)?;
    write_bool(w, d.start_asleep)?;
    // Preserve the legacy boolean in bit zero and the independent descriptor in bits 1..3.
    if d.locked_axes.0 > LockedAxes2d::ALL_LOCKED.0 {
        return Err(PhysicsError::InvalidParameter);
    }
    w.u8(u8::from(d.fixed_rotation) | (d.locked_axes.0 << 1))?;
    write_bool(w, d.is_bullet)?;
    w.u64(d.user_data)
}

fn read_body_desc_2d(r: &mut BinaryReader<'_>) -> Result<BodyDesc2d, PhysicsError> {
    let locks;
    Ok(BodyDesc2d {
        body_type: body_type_from_u8(r.u8()?)?,
        position: read_vec2(r)?,
        rotation: read_rot2(r)?,
        linear_velocity: read_vec2(r)?,
        angular_velocity: r.finite_f32()?,
        linear_damping: r.finite_f32()?,
        angular_damping: r.finite_f32()?,
        gravity_scale: r.finite_f32()?,
        enable_sleep: read_bool(r)?,
        start_asleep: read_bool(r)?,
        fixed_rotation: {
            locks = r.u8()?;
            if locks > 15 {
                return Err(PhysicsError::BinaryMalformed);
            }
            locks & 1 != 0
        },
        locked_axes: LockedAxes2d(locks >> 1),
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
    w.u16(d.material)?;
    write_tf2(w, d.local_transform)?;
    w.finite_f32(d.density)?;
    w.finite_f32(d.friction)?;
    w.finite_f32(d.restitution)?;
    write_opt_combine_rule(w, d.friction_combine_rule)?;
    write_opt_combine_rule(w, d.restitution_combine_rule)?;
    w.finite_f32(d.rolling_resistance)?;
    w.finite_f32(d.tangent_speed)?;
    w.u32(d.filter.memberships)?;
    w.u32(d.filter.filters)?;
    write_bool(w, d.is_sensor)?;
    write_bool(w, d.enable_hit_events)?;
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
    let memberships = r.u32()?;
    let filters = r.u32()?;
    let is_sensor = read_bool(r)?;
    let enable_hit_events = read_bool(r)?;
    let user_data = r.u64()?;
    Ok(ShapeDesc2d {
        shape,
        material,
        local_transform,
        density,
        friction,
        restitution,
        friction_combine_rule,
        restitution_combine_rule,
        rolling_resistance,
        tangent_speed,
        filter: CollisionFilter {
            memberships,
            filters,
        },
        is_sensor,
        enable_hit_events,
        user_data,
    })
}

pub(super) fn write_joint_desc_2d(
    w: &mut BinaryWriter<'_>,
    d: &JointOptions2d,
) -> Result<(), PhysicsError> {
    write_body_id(w, d.joint.body_a)?;
    write_body_id(w, d.joint.body_b)?;
    match d.joint.kind {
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
        } => {
            w.u8(0)?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            w.finite_f32(reference_angle)?;
            write_bool(w, enable_limit)?;
            w.finite_f32(lower_angle)?;
            w.finite_f32(upper_angle)?;
            write_bool(w, enable_motor)?;
            w.finite_f32(motor_speed)?;
            w.finite_f32(max_motor_torque)?;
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
    w.finite_f32(d.joint.hertz)?;
    w.finite_f32(d.joint.damping_ratio)?;
    let extended = d.break_impulse.is_some() || d.limit_spring.is_some();
    w.u8(u8::from(d.joint.collide_connected) | (u8::from(extended) << 1))?;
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
    w.u64(d.joint.user_data)?;
    write_opt_f32(w, d.break_force)?;
    write_opt_f32(w, d.break_torque)
}

pub(super) fn read_joint_desc_2d(r: &mut BinaryReader<'_>) -> Result<JointOptions2d, PhysicsError> {
    let body_a = read_body_id(r)?;
    let body_b = read_body_id(r)?;
    let kind = match r.u8()? {
        0 => JointKind2d::Revolute {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            reference_angle: r.finite_f32()?,
            enable_limit: read_bool(r)?,
            lower_angle: r.finite_f32()?,
            upper_angle: r.finite_f32()?,
            enable_motor: read_bool(r)?,
            motor_speed: r.finite_f32()?,
            max_motor_torque: r.finite_f32()?,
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
    let flags = r.u8()?;
    if flags > 3 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let collide_connected = (flags & 1) != 0;
    let (break_impulse, limit_spring) = if (flags & 2) != 0 {
        let break_impulse = read_opt_f32(r)?;
        let limit_spring = match r.u8()? {
            0 => None,
            1 => Some(LimitSpring2d::new(r.finite_f32()?, r.finite_f32()?)),
            _ => return Err(PhysicsError::BinaryMalformed),
        };
        (break_impulse, limit_spring)
    } else {
        (None, None)
    };
    let user_data = r.u64()?;
    let break_force = read_opt_f32(r)?;
    let break_torque = read_opt_f32(r)?;
    Ok(JointOptions2d {
        descriptor: BreakableJointDesc2d {
            joint: JointDesc2d {
                body_a,
                body_b,
                kind,
                hertz,
                damping_ratio,
                collide_connected,
                user_data,
            },
            break_force,
            break_torque,
        },
        limit_spring,
        break_impulse,
    })
}

#[test]
fn recorded_joint_2d_preserves_limit_spring_and_break_impulse_and_legacy_wire() {
    let a = baryx_2d::BodyId::from_raw(0, 1);
    let b = baryx_2d::BodyId::from_raw(1, 1);
    let legacy: JointOptions2d = JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.5).into();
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
