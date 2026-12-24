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
    vertices_left: &mut usize,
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
            *vertices_left = vertices_left
                .checked_sub(count as usize)
                .ok_or(PhysicsError::CapacityExceeded)?;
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
            let baked = shape_read(r, vertices_left, false)?;

            let source = unscale(&baked, scale)?;
            let scaled = ScaledShape2d::try_new(source, scale)?;
            if scaled.shape() != &baked {
                return Err(PhysicsError::InvalidParameter);
            }
            Shape2d::Scaled(Arc::new(scaled))
        }
        _ => return Err(PhysicsError::BinaryMalformed),
    };
    s.validate()?;
    Ok(s)
}
fn unscale(s: &Shape2d, scale: Vec2) -> Result<Shape2d, PhysicsError> {
    if scale.x == 0.0 || scale.y == 0.0 || !scale.is_finite() {
        return Err(PhysicsError::InvalidParameter);
    }
    // Only the baked primitive is public. Undo the winding change before
    // passing it back through the checked constructor, then verify the bake.
    let mirror = (scale.x < 0.) ^ (scale.y < 0.);
    let inv = |p: Vec2| Vec2::new(p.x / scale.x, p.y / scale.y);
    let absx = scale.x.abs();
    let absy = scale.y.abs();
    // At minimum thickness division can round down by one ulp. The final
    // equality check still requires the reconstructed size to bake exactly.
    let size =
        |v: f32, factor: f32| max_f32(v / factor, baryx_geom2d::MIN_SHAPE_THICKNESS_2D * 0.5);
    Ok(match s {
        Shape2d::Circle(v) => Shape2d::Circle(Circle2d {
            center: inv(v.center),
            radius: size(v.radius, absx),
        }),
        Shape2d::Box(v) => Shape2d::Box(Box2d {
            half_extents: Vec2::new(size(v.half_extents.x, absx), size(v.half_extents.y, absy)),
        }),
        Shape2d::Capsule(v) => Shape2d::Capsule(Capsule2d {
            a: inv(v.a),
            b: inv(v.b),
            radius: size(v.radius, absx),
        }),
        Shape2d::Segment(v) => Shape2d::Segment(Segment2d {
            a: inv(if mirror { v.b } else { v.a }),
            b: inv(if mirror { v.a } else { v.b }),
        }),
        Shape2d::ChainSegment(v) => Shape2d::ChainSegment(ChainSegment2d {
            ghost1: inv(if mirror { v.ghost2 } else { v.ghost1 }),
            a: inv(if mirror { v.b } else { v.a }),
            b: inv(if mirror { v.a } else { v.b }),
            ghost2: inv(if mirror { v.ghost1 } else { v.ghost2 }),
        }),
        Shape2d::Polygon(v) => {
            let mut p = *v;
            for x in &mut p.vertices[..p.count as usize] {
                *x = inv(*x);
            }
            let n = p.count as usize;
            if mirror {
                p.vertices[1..n].reverse();
            }
            for i in 0..n {
                let e = p.vertices[(i + 1) % n] - p.vertices[i];
                p.normals[i] = Vec2::new(e.y, -e.x).normalize_or_zero();
            }
            p.radius /= absx;
            Shape2d::Polygon(p)
        }
        Shape2d::Scaled(_) => return Err(PhysicsError::BinaryMalformed),
    })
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
    w.u32(s.filter.memberships)?;
    w.u32(s.filter.filters)?;
    w.u8(s.is_sensor as u8)?;
    w.u8(s.enable_hit_events as u8)?;
    w.u64(s.user_data)
}
fn record_read(
    r: &mut BinaryReader<'_>,
    vertices_left: &mut usize,
) -> Result<ShapeRecord2d, PhysicsError> {
    let alive = read_bool(r)?;
    let body_id = body_handle(r.u64()?);
    let next_body_shape = r.u32()?;
    let shape = shape_read(r, vertices_left, true)?;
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
    let filter = CollisionFilter {
        memberships: r.u32()?,
        filters: r.u32()?,
    };
    let is_sensor = read_bool(r)?;
    let enable_hit_events = read_bool(r)?;
    let user_data = r.u64()?;
    Ok(ShapeRecord2d {
        one_way,
        alive,
        body_id,
        shape,
        material,
        local_transform,
        density,
        friction,
        restitution,
        rolling_resistance,
        tangent_speed,
        filter,
        is_sensor,
        enable_hit_events,
        user_data,
        aabb: Aabb2::EMPTY,
        next_body_shape,
    })
}
pub(super) fn encode(world: &World2d, out: &mut Vec<u8>) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    write_len(&mut w, world.shapes.len())?;
    for s in &world.shapes {
        record_write(&mut w, s)?;
    }
    Ok(())
}
pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2d,
    limits: BinaryLimits,
) -> Result<(), PhysicsError> {
    let mut r = BinaryReader::new(bytes);
    let mut vertices_left = limits.max_vertices;
    let n = count(&mut r, limits.max_shapes, 79)?;
    if n != world.shape_ids.high_water_mark() {
        return Err(PhysicsError::BinaryMalformed);
    }
    world
        .shapes
        .try_reserve(n)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..n {
        world.shapes.push(record_read(&mut r, &mut vertices_left)?);
    }
    finish(&r)
}
