use super::*;
use baryx_geom2d::{FeatureId, Manifold2d, ManifoldPoint2d};

const HAS_FRICTION_2D: u8 = 0x80;

fn kind_write(w: &mut BinaryWriter<'_>, k: JointKind2d) -> Result<(), PhysicsError> {
    match k {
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
            w.u8(if max_friction_torque > 0. {
                HAS_FRICTION_2D
            } else {
                0
            })?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            w.finite_f32(reference_angle)?;
            w.u8(enable_limit as u8)?;
            w.finite_f32(lower_angle)?;
            w.finite_f32(upper_angle)?;
            w.u8(enable_motor as u8)?;
            w.finite_f32(motor_speed)?;
            w.finite_f32(max_motor_torque)?;
            if max_friction_torque > 0. {
                w.finite_f32(max_friction_torque)?;
            }
            Ok(())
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
            w.finite_f32(max_length)
        }
        JointKind2d::Weld {
            local_anchor_a,
            local_anchor_b,
            reference_angle,
        } => {
            w.u8(2)?;
            write_vec2(w, local_anchor_a)?;
            write_vec2(w, local_anchor_b)?;
            w.finite_f32(reference_angle)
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
            w.u8(enable_limit as u8)?;
            w.finite_f32(lower_translation)?;
            w.finite_f32(upper_translation)?;
            w.u8(enable_motor as u8)?;
            w.finite_f32(motor_speed)?;
            w.finite_f32(max_motor_force)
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
            w.finite_f32(correction_factor)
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
            w.u8(enable_limit as u8)?;
            w.finite_f32(lower_translation)?;
            w.finite_f32(upper_translation)?;
            w.u8(enable_motor as u8)?;
            w.finite_f32(motor_speed)?;
            w.finite_f32(max_motor_torque)?;
            w.finite_f32(spring_hertz)?;
            w.finite_f32(spring_damping_ratio)
        }
        JointKind2d::Filter => w.u8(6),
        JointKind2d::Mover {
            target_linear_velocity,
            max_force,
        } => {
            w.u8(7)?;
            write_vec2(w, target_linear_velocity)?;
            write_vec2(w, max_force)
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
            w.finite_f32(spring_damping_ratio)
        }
    }
}
fn kind_read(r: &mut BinaryReader<'_>) -> Result<JointKind2d, PhysicsError> {
    Ok(match r.u8()? {
        tag @ (0 | HAS_FRICTION_2D) => JointKind2d::Revolute {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            reference_angle: r.finite_f32()?,
            enable_limit: read_bool(r)?,
            lower_angle: r.finite_f32()?,
            upper_angle: r.finite_f32()?,
            enable_motor: read_bool(r)?,
            motor_speed: r.finite_f32()?,
            max_motor_torque: r.finite_f32()?,
            max_friction_torque: if tag == HAS_FRICTION_2D {
                let torque = r.finite_f32()?;
                if flush_subnormal_f32(torque) <= 0. {
                    return Err(PhysicsError::BinaryMalformed);
                }
                torque
            } else {
                0.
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
    })
}
fn manifold_write(w: &mut BinaryWriter<'_>, m: Manifold2d) -> Result<(), PhysicsError> {
    write_vec2(w, m.normal)?;
    w.u8(m.point_count)?;
    w.finite_f32(m.rolling_impulse)?;
    for p in m.points {
        write_vec2(w, p.local_anchor_a)?;
        write_vec2(w, p.local_anchor_b)?;
        write_vec2(w, p.point)?;
        w.finite_f32(p.separation)?;
        w.finite_f32(p.normal_impulse)?;
        w.finite_f32(p.tangent_impulse)?;
        w.u16(p.feature_id.0)?;
    }
    Ok(())
}
fn manifold_read(r: &mut BinaryReader<'_>) -> Result<Manifold2d, PhysicsError> {
    let normal = read_vec2(r)?;
    let point_count = r.u8()?;
    if point_count > 2 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let rolling_impulse = r.finite_f32()?;
    let mut points = [ManifoldPoint2d::default(); 2];
    for p in &mut points {
        *p = ManifoldPoint2d {
            local_anchor_a: read_vec2(r)?,
            local_anchor_b: read_vec2(r)?,
            point: read_vec2(r)?,
            separation: r.finite_f32()?,
            normal_impulse: r.finite_f32()?,
            tangent_impulse: r.finite_f32()?,
            feature_id: FeatureId(r.u16()?),
        };
    }
    Ok(Manifold2d {
        normal,
        point_count,
        points,
        rolling_impulse,
    })
}
fn contact_write(w: &mut BinaryWriter<'_>, c: &ContactRecord2d) -> Result<(), PhysicsError> {
    w.u8(c.retired as u8)?;
    w.u32(c.key.shape_a)?;
    w.u32(c.key.shape_b)?;
    w.u64(c.shape_a.raw())?;
    w.u64(c.shape_b.raw())?;
    w.u64(c.body_a.raw())?;
    w.u64(c.body_b.raw())?;
    manifold_write(w, c.manifold)?;
    for v in [
        c.friction,
        c.restitution,
        c.rolling_resistance,
        c.tangent_speed,
        c.max_approach_speed,
        c.total_normal_impulse,
    ] {
        w.finite_f32(v)?;
    }
    for v in [
        c.has_manifold,
        c.touching,
        c.was_touching,
        c.is_sensor,
        c.sensor_is_b,
        c.enable_hit_events,
    ] {
        w.u8(v as u8)?;
    }
    w.finite_f32(c.last_h)
}
// Zero means the row has never been solved, even after the world has stepped.
fn read_duration(r: &mut BinaryReader<'_>) -> Result<f32, PhysicsError> {
    let h = r.finite_f32()?;
    if h < 0. {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(h)
}
fn contact_read(r: &mut BinaryReader<'_>) -> Result<ContactRecord2d, PhysicsError> {
    let retired = read_bool(r)?;
    let key = ContactKey2d {
        shape_a: r.u32()?,
        shape_b: r.u32()?,
    };
    let shape_a = shape_handle(r.u64()?);
    let shape_b = shape_handle(r.u64()?);
    let body_a = body_handle(r.u64()?);
    let body_b = body_handle(r.u64()?);
    let manifold = manifold_read(r)?;
    let friction = r.finite_f32()?;
    let restitution = r.finite_f32()?;
    let rolling_resistance = r.finite_f32()?;
    let tangent_speed = r.finite_f32()?;
    let max_approach_speed = r.finite_f32()?;
    let total_normal_impulse = r.finite_f32()?;
    let has_manifold = read_bool(r)?;
    let touching = read_bool(r)?;
    let was_touching = read_bool(r)?;
    let is_sensor = read_bool(r)?;
    let sensor_is_b = read_bool(r)?;
    let enable_hit_events = read_bool(r)?;
    Ok(ContactRecord2d {
        mass_scale: Default::default(),
        last_h: read_duration(r)?,
        retired,
        key,
        shape_a,
        shape_b,
        body_a,
        body_b,
        manifold,
        #[cfg(feature = "f64-world")]
        point_error: Default::default(),
        friction,
        restitution,
        rolling_resistance,
        tangent_speed,
        has_manifold,
        touching,
        was_touching,
        is_sensor,
        sensor_is_b,
        enable_hit_events,
        max_approach_speed,
        total_normal_impulse,
    })
}
fn joint_write(w: &mut BinaryWriter<'_>, j: &JointRecord2d) -> Result<(), PhysicsError> {
    w.u8(j.alive as u8)?;
    w.u64(j.desc.body_a.raw())?;
    w.u64(j.desc.body_b.raw())?;
    kind_write(w, j.desc.kind)?;
    w.finite_f32(j.desc.hertz)?;
    w.finite_f32(j.desc.damping_ratio)?;
    w.u8(j.desc.collide_connected as u8)?;
    w.u64(j.desc.user_data)?;
    write_vec2(w, j.linear_impulse)?;
    w.finite_f32(j.angular_impulse)?;
    w.finite_f32(j.motor_impulse)?;
    w.finite_f32(j.limit_impulse)?;
    w.finite_f32(j.last_h)?;
    w.u8(j.spring.is_some() as u8)?;
    if let Some(sp) = j.spring {
        w.finite_f32(sp.hertz)?;
        w.finite_f32(sp.damping_ratio)?;
        w.finite_f32(sp.target)?;
        w.u8(sp.max_effort.is_some() as u8)?;
        if let Some(m) = sp.max_effort {
            w.finite_f32(m)?;
        }
    }
    w.finite_f32(j.spring_impulse)
}
fn joint_read(r: &mut BinaryReader<'_>) -> Result<JointRecord2d, PhysicsError> {
    let alive = read_bool(r)?;
    let body_a = body_handle(r.u64()?);
    let body_b = body_handle(r.u64()?);
    let kind = kind_read(r)?;
    let hertz = r.finite_f32()?;
    let damping_ratio = r.finite_f32()?;
    let collide_connected = read_bool(r)?;
    let user_data = r.u64()?;
    let linear_impulse = read_vec2(r)?;
    let angular_impulse = r.finite_f32()?;
    let motor_impulse = r.finite_f32()?;
    let limit_impulse = r.finite_f32()?;
    let last_h = read_duration(r)?;
    let spring = if read_bool(r)? {
        let sp = crate::joint::JointSpring2d {
            hertz: r.finite_f32()?,
            damping_ratio: r.finite_f32()?,
            target: r.finite_f32()?,
            max_effort: if read_bool(r)? {
                Some(r.finite_f32()?)
            } else {
                None
            },
        };
        let is_distance = match kind {
            JointKind2d::Revolute { .. } | JointKind2d::Prismatic { .. } => false,
            JointKind2d::Distance { .. } => true,
            _ => return Err(PhysicsError::InvalidParameter),
        };
        sp.validate(is_distance)?;
        Some(sp)
    } else {
        None
    };
    let spring_impulse = r.finite_f32()?;
    let mut checked = (linear_impulse, angular_impulse, motor_impulse);
    kind.clear_disabled_motors(&mut checked.0, &mut checked.1, &mut checked.2);
    let implicit_spring = hertz > 0. && kind.ranged_distance().is_some();
    if checked != (linear_impulse, angular_impulse, motor_impulse)
        || (spring.is_none() && !implicit_spring && spring_impulse != 0.0)
    {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(JointRecord2d {
        last_h,
        alive,
        desc: JointDesc2d {
            break_force: None,
            break_torque: None,
            break_impulse: None,
            limit_spring: None,
            body_a,
            body_b,
            kind,
            hertz,
            damping_ratio,
            collide_connected,
            user_data,
        },
        linear_impulse,
        angular_impulse,
        motor_impulse,
        limit_impulse,
        spring,
        spring_impulse,
    })
}

pub(super) fn encode(
    world: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    write_len(&mut w, world.joints.len())?;
    for j in &world.joints {
        joint_write(&mut w, j)?;
    }
    for stream in [&world.contacts, &world.sleeping_contacts] {
        let live = stream.iter().filter(|c| !c.retired);
        write_len(&mut w, live.clone().count())?;
        for c in live {
            contact_write(&mut w, c)?;
        }
    }
    write_len(&mut w, world.latches.len())?;
    for l in &world.latches {
        w.u64(l.a.raw())?;
        w.u64(l.b.raw())?;
        w.u32(l.value as u32)?;
    }
    write_len(&mut w, world.passages.len())?;
    for p in &world.passages {
        w.u8(p.trigger.is_some() as u8)?;
        if let Some(id) = p.trigger {
            w.u64(id.raw())?;
        }
        w.u64(p.body.raw())?;
        w.u64(p.surface.raw())?;
        w.u8(p.pending as u8)?;
    }
    write_len(&mut w, world.pending_lifecycle_events.contacts().len())?;
    for e in world.pending_lifecycle_events.contacts() {
        w.u64(e.shape_a.raw())?;
        w.u64(e.shape_b.raw())?;
        w.u64(e.body_a.raw())?;
        w.u64(e.body_b.raw())?;
    }
    write_len(&mut w, world.pending_lifecycle_events.sensors().len())?;
    for e in world.pending_lifecycle_events.sensors() {
        w.u64(e.sensor_shape.raw())?;
        w.u64(e.visitor_shape.raw())?;
        w.u64(e.sensor_body.raw())?;
        w.u64(e.visitor_body.raw())?;
        w.u8(e.entered as u8)?;
    }
    // Legacy frames end here. Extend only frames carrying new pending state.
    let wide = world.latches.iter().any(|l| l.value > u64::from(u32::MAX));
    if wide || !world.pending_sleep.is_empty() {
        w.u32(u32::from_le_bytes(*b"EXT2"))?;
        write_len(&mut w, world.pending_sleep.len())?;
        for id in &world.pending_sleep {
            w.u64(id.raw())?;
        }
    }
    if wide {
        for l in &world.latches {
            w.u32((l.value >> 32) as u32)?;
        }
    }
    Ok(())
}

pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2dCore<impl WorldPos2>,
    budget: &BinaryBudget,
) -> Result<(), PhysicsError> {
    let limits = budget.limits();
    let mut r = BinaryReader::new(bytes);
    let joints = r.limited_records(BinaryLimitKind::Joints, limits.max_joints, 64)?;
    if joints != world.joint_ids.high_water_mark() {
        return Err(PhysicsError::BinaryMalformed);
    }
    world
        .joints
        .try_reserve(joints)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..joints {
        world.joints.push(joint_read(&mut r)?);
    }
    let pairs = limits.max_shapes.saturating_mul(limits.max_shapes);
    let contact_cap = pairs.min(limits.max_total_bytes / 164);
    let contacts = count(&mut r, contact_cap, 164)?;
    world
        .contacts
        .try_reserve(contacts)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..contacts {
        world.contacts.push(contact_read(&mut r)?);
    }
    let sleeping = count(&mut r, contact_cap - contacts, 164)?;
    world
        .sleeping_contacts
        .try_reserve(sleeping)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..sleeping {
        world.sleeping_contacts.push(contact_read(&mut r)?);
    }
    let latches = count(&mut r, pairs.min(limits.max_total_bytes / 20), 20)?;
    world
        .latches
        .try_reserve(latches)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..latches {
        world.latches.push(hooks::ContactLatch {
            a: shape_handle(r.u64()?),
            b: shape_handle(r.u64()?),
            value: u64::from(r.u32()?),
        });
    }
    let passages = count(&mut r, limits.max_total_bytes / 18, 18)?;
    world
        .passages
        .try_reserve(passages)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..passages {
        let trigger = if read_bool(&mut r)? {
            Some(shape_handle(r.u64()?))
        } else {
            None
        };
        world.passages.push(Passage {
            trigger,
            body: body_handle(r.u64()?),
            surface: shape_handle(r.u64()?),
            pending: read_bool(&mut r)?,
        });
    }
    let pending_contacts = count(&mut r, limits.max_total_bytes / 32, 32)?;
    for _ in 0..pending_contacts {
        world.pending_lifecycle_events.push_contact_end(
            shape_handle(r.u64()?),
            shape_handle(r.u64()?),
            body_handle(r.u64()?),
            body_handle(r.u64()?),
        );
    }
    let pending_sensors = count(&mut r, limits.max_total_bytes / 33, 33)?;
    for _ in 0..pending_sensors {
        world.pending_lifecycle_events.push_sensor_exit(
            shape_handle(r.u64()?),
            shape_handle(r.u64()?),
            body_handle(r.u64()?),
            body_handle(r.u64()?),
        );
        if read_bool(&mut r)? {
            return Err(PhysicsError::BinaryMalformed);
        }
    }
    if r.remaining() != 0 {
        if r.u32()? != u32::from_le_bytes(*b"EXT2") {
            return Err(PhysicsError::BinaryMalformed);
        }
        let n = count(&mut r, world.body_ids.live_count(), 8)?;
        for _ in 0..n {
            let id = body_handle(r.u64()?);
            if !world.body_ids.is_valid(id.index, id.generation)
                || world.body_type(id) != Some(BodyType::Dynamic)
                || world.is_body_enabled(id) != Some(true)
                || world
                    .pending_sleep
                    .last()
                    .is_some_and(|prev| prev.raw() >= id.raw())
            {
                return Err(PhysicsError::BinaryMalformed);
            }
            world.pending_sleep.push(id);
        }
        if n > 0 && r.remaining() == 0 {
            return Ok(());
        }

        for l in &mut world.latches {
            l.value |= u64::from(r.u32()?) << 32;
        }
        if world.latches.iter().all(|l| l.value <= u64::from(u32::MAX)) {
            return Err(PhysicsError::BinaryMalformed);
        }
    }
    finish(&r)
}

#[test]
fn friction_tag_is_optional_and_canonical() {
    let desc = JointDesc2d::revolute(
        BodyId::from_raw(0, 1),
        BodyId::from_raw(1, 1),
        Vec2::ZERO,
        Vec2::ZERO,
    );
    let mut bytes = Vec::new();
    kind_write(&mut BinaryWriter::new(&mut bytes), desc.kind).unwrap();
    assert_eq!(bytes, [0; 39]);
    bytes[0] = HAS_FRICTION_2D;
    assert!(kind_read(&mut BinaryReader::new(&bytes)).is_err());
    for value in [
        0.,
        -0.,
        -1.,
        1.0e-25_f32,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.,
    ] {
        bytes.truncate(39);
        bytes.extend_from_slice(&value.to_le_bytes());
        for tag in [0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0xff] {
            bytes[0] = tag;
            let result = kind_read(&mut BinaryReader::new(&bytes));
            assert_eq!(result.is_ok(), tag == 0x80 && value == 1.);
        }
    }
}
