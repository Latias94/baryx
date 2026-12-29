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
            write_dvec2(&mut w, h.bodies.previous(i))?;
        }
        write_len(&mut w, h.moves.len())?;
        for m in &h.moves {
            write_dvec2(&mut w, m.prev_transform.p)?;
            write_dvec2(&mut w, m.transform.p)?;
        }
        // Sparse low parts in body, target, active and sleeping contact order.
        let bodies = (0..h.bodies.len()).map(|i| {
            let row = h.bodies.history(i);
            row.errors()
        });
        let targets = h.targets.iter().map(|t| [t.error, DVec2::ZERO]);
        let contacts = h
            .contacts
            .iter()
            .chain(&h.sleeping_contacts)
            .filter(|c| !c.retired)
            .map(|c| c.point_error);
        let records = bodies
            .chain(targets)
            .chain(contacts)
            .chain(h.move_errors.iter().copied())
            .enumerate()
            .filter(|(_, errors)| *errors != [DVec2::ZERO; 2]);
        write_len(&mut w, records.clone().count())?;
        for (i, errors) in records {
            write_len(&mut w, i)?;
            for e in errors {
                write_dvec2(&mut w, e)?;
            }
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
        let slots = r.limited_records(BinaryLimitKind::Bodies, limits.max_bodies, 16)?;
        if slots != world.bodies.len() {
            return Err(PhysicsError::BinaryMalformed);
        }
        for _ in 0..slots {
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
        let first_contact = slots.saturating_add(world.targets.len());
        let first_sleeping = first_contact.saturating_add(world.contacts.len());
        let first_move = first_sleeping.saturating_add(world.sleeping_contacts.len());
        let limit = first_move.saturating_add(hybrid.moves.len());
        world
            .move_errors
            .resize(hybrid.moves.len(), [DVec2::ZERO; 2]);
        let mut next = 0;
        for _ in 0..count(&mut r, limit, 40)? {
            let i = read_len(&mut r, limit)?;
            let errors = [read_dvec2(&mut r)?, read_dvec2(&mut r)?];
            if i < next || errors == [DVec2::ZERO; 2] {
                return Err(PhysicsError::BinaryMalformed);
            }
            if i < slots {
                if !world.body_slots.get(i).is_some_and(|s| s.is_alive()) {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let h = world.bodies.history_mut(i);
                [h.current.lo, h.previous.lo] = errors;
            } else if i < first_contact {
                let t = world
                    .targets
                    .get_mut(i - slots)
                    .ok_or(PhysicsError::BinaryMalformed)?;
                if errors[1] != DVec2::ZERO || t.world + errors[0] != t.world {
                    return Err(PhysicsError::BinaryMalformed);
                }
                t.error = errors[0];
            } else if i >= first_move {
                let j = i - first_move;
                let m = hybrid.moves.get(j).ok_or(PhysicsError::BinaryMalformed)?;
                if m.transform.p + errors[0] != m.transform.p
                    || m.prev_transform.p + errors[1] != m.prev_transform.p
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
                world.move_errors[j] = errors;
            } else {
                let c = if i < first_sleeping {
                    world.contacts.get_mut(i - first_contact)
                } else {
                    world.sleeping_contacts.get_mut(i - first_sleeping)
                }
                .ok_or(PhysicsError::BinaryMalformed)?;
                for (j, &e) in errors.iter().enumerate() {
                    let valid = c.manifold.points().get(j).map_or(e == DVec2::ZERO, |p| {
                        (DVec2::from(p.point) + e).sub_to_f32(DVec2::ZERO) == p.point
                    });
                    if !valid {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                }
                c.point_error = errors;
            }
            next = i + 1;
        }
        finish(&r)?;
        return Ok(hybrid);
    }
    finish(&r)?;
    Ok(Hybrid::default())
}

#[cfg(all(test, feature = "f64-world"))]
#[test]
fn hybrid_history_requires_one_position_per_slot() {
    let mut w = World2dF64::try_with_origin(DVec2::ZERO, Vec2::ZERO, Default::default()).unwrap();
    let p = DVec2::new(12.25, 3.);
    w.create_body_f64(p, BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    let mut bytes = Vec::new();
    encode(&w, &mut bytes, Some(&w)).unwrap();
    let budget = BinaryBudget::new(BinaryLimits::default());
    let decoded = decode(&bytes, &mut w, true, &budget).unwrap();
    assert_eq!(decoded.previous, [p]);
    // No moves. Replace just the length-prefixed position array with a valid
    // shorter or longer array, retaining the zero move and error counts.
    let start = bytes.len() - 8 - 16 - 16;
    for count in [0u64, 2] {
        bytes.truncate(start);
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes.resize(bytes.len() + 16 * count as usize + 16, 0);
        assert!(matches!(
            decode(&bytes, &mut w, true, &budget),
            Err(PhysicsError::BinaryMalformed)
        ));
    }
}
