use super::*;
use alloc::sync::Arc;
use baryx_geom2d::{
    Box2d, Capsule2d, ChainSegment2d, Circle2d, ConvexPolygon2d, ScaledShape2d, Segment2d,
};

fn shape_write(w: &mut BinaryWriter<'_>, s: &Shape2d) -> Result<(), PhysicsError> {
    match s {
        Shape2d::Circle(v) => {
            w.u8(0)?;
            write_vec2(w, v.center)?;
            w.finite_f32(v.radius)
        }
        Shape2d::Box(v) => {
            w.u8(1)?;
            write_vec2(w, v.half_extents)
        }
        Shape2d::Capsule(v) => {
            w.u8(2)?;
            write_vec2(w, v.a)?;
            write_vec2(w, v.b)?;
            w.finite_f32(v.radius)
        }
        Shape2d::Segment(v) => {
            w.u8(3)?;
            write_vec2(w, v.a)?;
            write_vec2(w, v.b)
        }
        Shape2d::ChainSegment(v) => {
            w.u8(4)?;
            write_vec2(w, v.ghost1)?;
            write_vec2(w, v.a)?;
            write_vec2(w, v.b)?;
            write_vec2(w, v.ghost2)
        }
        Shape2d::Polygon(v) => {
            w.u8(5)?;
            w.u8(v.count)?;
            w.finite_f32(v.radius)?;
            for p in v.vertices {
                write_vec2(w, p)?;
            }
            for n in v.normals {
                write_vec2(w, n)?;
            }
            Ok(())
        }
        Shape2d::Scaled(v) => {
            w.u8(6)?;
            write_vec2(w, v.scale())?;
            shape_write(w, v.shape())
        }
    }
}
fn shape_read(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
    allow_scaled: bool,
) -> Result<Shape2d, PhysicsError> {
    let tag = r.u8()?;
    let s = match tag {
        0 => Shape2d::Circle(Circle2d {
            center: read_vec2(r)?,
            radius: r.finite_f32()?,
        }),
        1 => Shape2d::Box(Box2d {
            half_extents: read_vec2(r)?,
        }),
        2 => Shape2d::Capsule(Capsule2d {
            a: read_vec2(r)?,
            b: read_vec2(r)?,
            radius: r.finite_f32()?,
        }),
        3 => Shape2d::Segment(Segment2d {
            a: read_vec2(r)?,
            b: read_vec2(r)?,
        }),
        4 => Shape2d::ChainSegment(ChainSegment2d {
            ghost1: read_vec2(r)?,
            a: read_vec2(r)?,
            b: read_vec2(r)?,
            ghost2: read_vec2(r)?,
        }),
        5 => {
            let count = r.u8()?;
            budget.charge(BinaryLimitKind::Vertices, count as usize)?;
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
            let baked = shape_read(r, budget, false)?;
            Shape2d::Scaled(Arc::new(ScaledShape2d::from_baked(baked, scale)?))
        }
        _ => return Err(PhysicsError::BinaryMalformed),
    };

    Ok(s)
}
fn record_write(w: &mut BinaryWriter<'_>, s: &ShapeRecord2d) -> Result<(), PhysicsError> {
    w.u8(s.alive as u8)?;
    w.u64(s.body_id.raw())?;
    w.u32(s.next_body_shape)?;
    shape_write(w, &s.shape)?;
    w.u16(s.material)?;
    w.u8(s.one_way.is_some() as u8)?;
    if let Some(p) = s.one_way {
        write_vec2(w, p.normal)?;
        w.finite_f32(p.tolerance)?;
    }
    write_transform(w, s.local_transform)?;
    for v in [
        s.density,
        s.friction,
        s.restitution,
        s.rolling_resistance,
        s.tangent_speed,
    ] {
        w.finite_f32(v)?;
    }
    w.u8(s.friction_combine_rule as u8)?;
    w.u8(s.restitution_combine_rule as u8)?;
    w.u32(s.filter.memberships)?;
    w.u32(s.filter.filters)?;
    w.u8(s.is_sensor as u8)?;
    w.u8((s.enable_hit_events as u8) | ((s.enable_contact_hooks as u8) << 1))?;
    w.u64(s.user_data)
}
fn record_read(
    r: &mut BinaryReader<'_>,
    budget: &mut BinaryBudget,
) -> Result<ShapeRecord2d, PhysicsError> {
    let alive = read_bool(r)?;
    let body_id = body_handle(r.u64()?);
    let next_body_shape = r.u32()?;
    let shape = ValidatedShape2d::try_new(shape_read(r, budget, true)?)?;
    let material = r.u16()?;
    let one_way = if read_bool(r)? {
        Some(OneWaySurface2d {
            normal: read_vec2(r)?,
            tolerance: r.finite_f32()?,
        })
    } else {
        None
    };
    let local_transform = read_transform(r)?;
    let density = r.finite_f32()?;
    let friction = r.finite_f32()?;
    let restitution = r.finite_f32()?;
    let rolling_resistance = r.finite_f32()?;
    let tangent_speed = r.finite_f32()?;
    let friction_combine_rule = baryx_core::CoefficientCombineRule::from_u8(r.u8()?)
        .ok_or(PhysicsError::BinaryMalformed)?;
    let restitution_combine_rule = baryx_core::CoefficientCombineRule::from_u8(r.u8()?)
        .ok_or(PhysicsError::BinaryMalformed)?;
    let filter = CollisionFilter {
        memberships: r.u32()?,
        filters: r.u32()?,
    };
    let is_sensor = read_bool(r)?;
    let flags = r.u8()?;
    if flags & !0x03 != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    let enable_hit_events = flags & 1 != 0;
    let enable_contact_hooks = flags & 2 != 0;
    let user_data = r.u64()?;
    Ok(ShapeRecord2d {
        attached_at: 0,
        one_way,
        alive,
        body_id,
        shape,
        material,
        local_transform,
        density,
        friction,
        sqrt_friction: baryx_foundation::math::sqrt_f32(friction),
        restitution,
        friction_combine_rule,
        restitution_combine_rule,
        rolling_resistance,
        tangent_speed,
        filter,
        is_sensor,
        enable_hit_events,
        enable_contact_hooks,
        user_data,
        aabb: Aabb2::EMPTY,
        next_body_shape,
    })
}
pub(super) fn encode(
    world: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    write_len(&mut w, world.shapes.len())?;
    for s in &world.shapes {
        record_write(&mut w, s)?;
    }
    baryx_core::binary::encode_shape_order(&mut w, &world.shape_order_ranks())?;
    Ok(())
}
pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2dCore<impl WorldPos2>,
    budget: &mut BinaryBudget,
) -> Result<(), PhysicsError> {
    let mut r = BinaryReader::new(bytes);
    let n = r.limited_records(BinaryLimitKind::Shapes, budget.limits().max_shapes, 81)?;
    if n != world.shape_ids.high_water_mark() {
        return Err(PhysicsError::BinaryMalformed);
    }
    world
        .shapes
        .try_reserve(n)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    let mut live = 0u32;
    for _ in 0..n {
        let mut shape = record_read(&mut r, budget)?;
        if shape.alive {
            live += 1;
            shape.attached_at = u64::from(live);
        }
        world.shapes.push(shape);
    }
    let mut ranks = Vec::new();
    if baryx_core::binary::decode_shape_order_suffix(
        &mut r,
        live as usize,
        world.shape_ids.epoch(),
        &mut ranks,
    )? {
        for (shape, rank) in world.shapes.iter_mut().filter(|s| s.alive).zip(ranks) {
            shape.attached_at = u64::from(rank);
        }
    }
    finish(&r)
}

#[test]
fn shape_flags_retain_legacy_hit_bytes_and_reject_reserved_bits() {
    for flags in 0..=3 {
        let shape = ShapeRecord2d {
            shape: ValidatedShape2d::try_new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
                .unwrap(),
            enable_hit_events: flags & 1 != 0,
            enable_contact_hooks: flags & 2 != 0,
            ..Default::default()
        };
        let mut bytes = Vec::new();
        record_write(&mut BinaryWriter::new(&mut bytes), &shape).unwrap();
        let offset = bytes.len() - 9;
        assert_eq!(bytes[offset], flags);
        let read = |bytes: &[u8]| {
            record_read(
                &mut BinaryReader::new(bytes),
                &mut BinaryBudget::new(BinaryLimits::default()),
            )
        };
        let restored = read(&bytes).unwrap();
        assert_eq!(restored.enable_hit_events, shape.enable_hit_events);
        assert_eq!(restored.enable_contact_hooks, shape.enable_contact_hooks);
        bytes[offset] |= 4;
        assert!(matches!(read(&bytes), Err(PhysicsError::BinaryMalformed)));
    }
}
