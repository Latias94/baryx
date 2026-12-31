//! Published events refer to historical generations, including retired joints.
use super::*;
pub(super) fn write_moves<'a, P: WorldPos3 + 'a>(
    w: &mut BinaryWriter<'_>,
    len: usize,
    moves: impl Iterator<Item = &'a BodyMoveRecord3d<P>>,
) -> Res {
    w.u64(len as u64)?;
    for m in moves {
        idw(w, m.body_id.raw())?;
        posw(w, m.prev_pose.p)?;
        qw(w, m.prev_pose.q)?;
        w.u64(m.user_data)?;
        posw(w, m.pose.p)?;
        qw(w, m.pose.q)?;
        v3w(w, m.linear_velocity)?;
        v3w(w, m.angular_velocity)?;
        w.u8(m.went_to_sleep as u8)?;
        w.u8(m.woke_up as u8)?;
        w.u8(m.teleported as u8)?;
    }
    Ok(())
}
pub(super) fn read_moves<P: WorldPos3>(
    r: &mut BinaryReader<'_>,
    l: BinaryLimits,
) -> Res<Vec<BodyMoveRecord3d<P>>> {
    let move_n = r.limited_records(BinaryLimitKind::Bodies, l.max_bodies, 99)?;
    let mut pending_moves = vec_reserve(move_n)?;
    for _ in 0..move_n {
        let id = body(r)?;
        let p = posr(r)?;
        let q = qr(r)?;
        pending_moves.push(BodyMoveRecord3d {
            body_id: id,
            user_data: r.u64()?,
            prev_pose: BodyPose3d { p, q },
            pose: BodyPose3d {
                p: posr(r)?,
                q: qr(r)?,
            },
            linear_velocity: v3r(r)?,
            angular_velocity: v3r(r)?,
            went_to_sleep: flag(r)?,
            woke_up: flag(r)?,
            teleported: flag(r)?,
        });
    }
    Ok(pending_moves)
}
pub(super) fn encode<P: WorldPos3>(world: &World3dCore<P>) -> Res<Vec<u8>> {
    let mut out = Vec::new();
    let mut w = BinaryWriter::new(&mut out);
    w.u64(world.epoch)?;
    w.u8((world.epoch_kind == QueryEpoch3d::Synced) as u8)?;
    let events = &world.events;
    w.u64(events.contacts.len() as u64)?;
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
    w.u64(events.sensors.len() as u64)?;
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
    w.u64(events.broken_joints.len() as u64)?;
    for e in &events.broken_joints {
        w.u64(e.joint_id.raw())?;
        w.u64(e.body_a.raw())?;
        w.u64(e.body_b.raw())?;
        w.finite_f32(e.force)?;
        w.finite_f32(e.torque)?;
    }
    w.u64(events.quarantined.len() as u64)?;
    for e in &events.quarantined {
        w.u64(e.body_id.raw())?;
    }
    // Transient DeterminismLog diagnostic output is excluded from binary checkpoints
    // (symmetric across 2D and 3D) and cleared unconditionally on decode.
    write_moves(&mut w, world.moves.len(), world.moves.iter())?;
    Ok(out)
}
pub(super) fn decode<P: WorldPos3>(
    bytes: &[u8],
    world: &mut World3dCore<P>,
    limits: BinaryLimits,
) -> Res {
    let mut r = BinaryReader::new(bytes);
    let historical = |pool: &IdPool, index: u32, generation: u32| -> Res {
        let current = pool.generation_of(index).ok_or(BAD)?;
        if generation & 1 == 0 || (current != 0 && generation > current) {
            return Err(BAD);
        }
        Ok(())
    };
    let body_event = |id: BodyId| {
        #[cfg(feature = "articulation")]
        if id.generation & 1 == 0 {
            return historical(world.s.trees.event_pools().0, id.index, !id.generation);
        }
        historical(&world.s.ids.body, id.index, id.generation)
    };
    let shape_event = |id: ShapeId| {
        #[cfg(feature = "articulation")]
        if id.generation & 1 == 0 {
            return historical(world.s.trees.event_pools().1, id.index, !id.generation);
        }
        historical(&world.s.ids.shape, id.index, id.generation)
    };
    world.epoch = r.u64()?;
    world.epoch_kind = if flag(&mut r)? {
        QueryEpoch3d::Synced
    } else {
        QueryEpoch3d::Committed
    };
    for _ in 0..records(&mut r, limits.max_total_bytes / 33, 33)? {
        let e = ContactEvent {
            shape_a: shape_id(&mut r)?,
            shape_b: shape_id(&mut r)?,
            body_a: body(&mut r)?,
            body_b: body(&mut r)?,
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
        body_event(e.body_a)?;
        body_event(e.body_b)?;
        shape_event(e.shape_a)?;
        shape_event(e.shape_b)?;
        world.events.contacts.push(e);
    }
    for _ in 0..records(&mut r, limits.max_total_bytes / 33, 33)? {
        let e = SensorEvent {
            sensor_shape: shape_id(&mut r)?,
            visitor_shape: shape_id(&mut r)?,
            sensor_body: body(&mut r)?,
            visitor_body: body(&mut r)?,
            entered: flag(&mut r)?,
        };
        body_event(e.sensor_body)?;
        body_event(e.visitor_body)?;
        shape_event(e.sensor_shape)?;
        shape_event(e.visitor_shape)?;
        world.events.sensors.push(e);
    }
    for _ in 0..r.limited_records(BinaryLimitKind::Joints, limits.max_joints, 32)? {
        let e = JointBrokenEvent {
            joint_id: joint_id(&mut r)?,
            body_a: body(&mut r)?,
            body_b: body(&mut r)?,
            force: r.finite_f32()?,
            torque: r.finite_f32()?,
        };
        historical(&world.s.ids.joint, e.joint_id.index, e.joint_id.generation)?;
        body_event(e.body_a)?;
        body_event(e.body_b)?;
        world.events.broken_joints.push(e);
    }
    for _ in 0..r.limited_records(BinaryLimitKind::Bodies, limits.max_bodies, 8)? {
        let body_id = body(&mut r)?;

        body_event(body_id)?;
        world.events.quarantined.push(QuarantineEvent {
            body_id,
            reason: PhysicsError::NonFinite,
        });
    }
    world.log.clear();
    world.moves = read_moves(&mut r, limits)?;
    for m in &world.moves {
        historical(&world.s.ids.body, m.body_id.index, m.body_id.generation)?;
    }
    check(r.remaining() == 0)
}
