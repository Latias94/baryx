//! Last published outputs can reference generations retired after the last step.
use super::*;

#[derive(Default)]
pub(super) struct Hybrid {
    #[cfg(feature = "f64-world")]
    pub previous: Vec<DVec2>,
    #[cfg(feature = "f64-world")]
    pub moves: Vec<BodyMoveRecord2d<WorldTransform2F64>>,
}

pub(super) fn encode(
    world: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
    #[cfg(feature = "f64-world")] hybrid: Option<&World2dF64>,
) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    w.u64(world.epoch)?;
    w.u8((world.epoch_kind == QueryEpoch2d::Synced) as u8)?;
    let events = &world.events;
    write_len(&mut w, events.contacts.len())?;
    for e in &events.contacts {
        for id in [
            e.shape_a.raw(),
            e.shape_b.raw(),
            e.body_a.raw(),
            e.body_b.raw(),
        ] {
            w.u64(id)?;
        }
        match e.kind {
            ContactEventKind::Begin => w.u8(0)?,
            ContactEventKind::End => w.u8(1)?,
            ContactEventKind::Hit {
                normal_impulse,
                approach_speed,
            } => {
                w.u8(2)?;
                w.finite_f32(normal_impulse)?;
                w.finite_f32(approach_speed)?;
            }
        }
    }
    write_len(&mut w, events.sensors.len())?;
    for e in &events.sensors {
        for id in [
            e.sensor_shape.raw(),
            e.visitor_shape.raw(),
            e.sensor_body.raw(),
            e.visitor_body.raw(),
        ] {
            w.u64(id)?;
        }
        w.u8(e.entered as u8)?;
    }
    // Broken joints are stored in the optional topology section.
    write_len(&mut w, events.quarantined.len())?;
    for e in &events.quarantined {
        w.u64(e.body_id.raw())?;
    }
    write_len(&mut w, world.last_log.entries().len())?;
    for entry in world.last_log.entries() {
        w.u64(entry.step_index)?;
        w.u8(entry.stage as u8)?;
        w.bytes(&entry.digest)?;
    }
    write_len(&mut w, world.moved_bodies.len())?;
    for m in &world.moved_bodies {
        w.u64(m.body_id.raw())?;
        w.u64(m.user_data)?;
        write_transform(&mut w, m.prev_transform)?;
        write_transform(&mut w, m.transform)?;
        write_vec2(&mut w, m.linear_velocity)?;
        w.finite_f32(m.angular_velocity)?;
        w.u8(m.fell_asleep as u8)?;
        w.u8((m.teleported as u8) | ((m.woke_up as u8) << 1))?;
    }
    #[cfg(feature = "f64-world")]
    if let Some(h) = hybrid {
        write_len(&mut w, h.bodies.len())?;
        for i in 0..h.bodies.len() {
            let p = h.bodies.previous(i);
            // V1 left the history of unmoved static bodies zero-filled. Their
            // position is already stored at full precision in the body section.
            let redundant = world
                .body_slots
                .get(i)
                .is_some_and(|slot| slot.body_type() == BodyType::Static)
                && h.bodies.position(i) == p;
            write_dvec2(&mut w, if redundant { DVec2::ZERO } else { p })?;
        }
        write_len(&mut w, h.moves.len())?;
        for m in &h.moves {
            write_dvec2(&mut w, m.prev_transform.p)?;
            write_dvec2(&mut w, m.transform.p)?;
        }
    }
    Ok(())
}

pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2dCore<impl WorldPos2>,
    _f64_world: bool,
    budget: &BinaryBudget,
) -> Result<Hybrid, PhysicsError> {
    let limits = budget.limits();
    let mut r = BinaryReader::new(bytes);
    world.epoch = r.u64()?;
    world.epoch_kind = if read_bool(&mut r)? {
        QueryEpoch2d::Synced
    } else {
        QueryEpoch2d::Committed
    };
    for _ in 0..count(&mut r, limits.max_total_bytes / 33, 33)? {
        let e = ContactEvent {
            shape_a: shape_handle(r.u64()?),
            shape_b: shape_handle(r.u64()?),
            body_a: body_handle(r.u64()?),
            body_b: body_handle(r.u64()?),
            kind: match r.u8()? {
                0 => ContactEventKind::Begin,
                1 => ContactEventKind::End,
                2 => ContactEventKind::Hit {
                    normal_impulse: r.finite_f32()?,
                    approach_speed: r.finite_f32()?,
                },
                _ => return Err(PhysicsError::BinaryMalformed),
            },
        };
        validate::event(world, e.shape_a, e.shape_b, e.body_a, e.body_b, false)?;
        world.events.contacts.push(e);
    }
    for _ in 0..count(&mut r, limits.max_total_bytes / 33, 33)? {
        let e = SensorEvent {
            sensor_shape: shape_handle(r.u64()?),
            visitor_shape: shape_handle(r.u64()?),
            sensor_body: body_handle(r.u64()?),
            visitor_body: body_handle(r.u64()?),
            entered: read_bool(&mut r)?,
        };
        validate::event(
            world,
            e.sensor_shape,
            e.visitor_shape,
            e.sensor_body,
            e.visitor_body,
            true,
        )?;
        world.events.sensors.push(e);
    }
    for _ in 0..count(&mut r, world.bodies.len(), 8)? {
        let body_id = body_handle(r.u64()?);
        validate::historical(&world.body_ids, body_id.index, body_id.generation)?;
        world.events.quarantined.push(QuarantineEvent {
            body_id,
            reason: PhysicsError::NonFinite,
        });
    }
    use DeterminismStage::*;
    let stages = [
        BroadPhasePairs,
        NarrowPhaseManifolds,
        IslandsAndColoring,
        PostWarmStart,
        PostIntegration,
        PostSleepAndEvents,
    ];
    for &stage in stages.iter().take(count(&mut r, 6, 41)?) {
        if r.u64()? != world.step_index || r.u8()? != stage as u8 {
            return Err(PhysicsError::BinaryMalformed);
        }
        world.last_log.record(
            world.step_index,
            stage,
            r.bytes(32)?
                .try_into()
                .map_err(|_| PhysicsError::BinaryMalformed)?,
        );
    }
    for _ in 0..count(&mut r, world.bodies.len(), 62)? {
        let body_id = body_handle(r.u64()?);
        validate::historical(&world.body_ids, body_id.index, body_id.generation)?;
        let user_data = r.u64()?;
        let prev_transform = read_transform(&mut r)?;
        let transform = read_transform(&mut r)?;
        let linear_velocity = read_vec2(&mut r)?;
        let angular_velocity = r.finite_f32()?;
        let fell_asleep = read_bool(&mut r)?;
        let flags = r.u8()?;
        if flags & !0x03 != 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        world.moved_bodies.push(BodyMoveRecord2d {
            body_id,
            user_data,
            prev_transform,
            transform,
            linear_velocity,
            angular_velocity,
            fell_asleep,
            teleported: (flags & 0x01) != 0,
            woke_up: (flags & 0x02) != 0,
        });
    }
    #[cfg(feature = "f64-world")]
    if _f64_world {
        let mut hybrid = Hybrid::default();
        for _ in 0..r.limited_records(BinaryLimitKind::Bodies, limits.max_bodies, 16)? {
            hybrid.previous.push(read_dvec2(&mut r)?);
        }
        if count(&mut r, world.moved_bodies.len(), 32)? != world.moved_bodies.len() {
            return Err(PhysicsError::BinaryMalformed);
        }
        for m in &world.moved_bodies {
            if m.body_id.index as usize >= hybrid.previous.len() {
                return Err(PhysicsError::InvalidHandle);
            }
            hybrid.moves.push(BodyMoveRecord2d {
                body_id: m.body_id,
                user_data: m.user_data,
                prev_transform: WorldTransform2F64 {
                    p: read_dvec2(&mut r)?,
                    q: m.prev_transform.q,
                },
                transform: WorldTransform2F64 {
                    p: read_dvec2(&mut r)?,
                    q: m.transform.q,
                },
                linear_velocity: m.linear_velocity,
                angular_velocity: m.angular_velocity,
                fell_asleep: m.fell_asleep,
                teleported: m.teleported,
                woke_up: m.woke_up,
            });
        }
        finish(&r)?;
        return Ok(hybrid);
    }
    finish(&r)?;
    Ok(Hybrid::default())
}
