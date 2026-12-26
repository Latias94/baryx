//! Published events refer to historical generations, including retired joints.
use super::*;
pub(super) fn write_moves<P: WorldPos3>(
    w: &mut BinaryWriter<'_>,
    moves: &[BodyMoveRecord3d<P>],
) -> Res {
    w.u64(moves.len() as u64)?;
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
    w.u64(world.log.entries().len() as u64)?;
    for entry in world.log.entries() {
        w.u64(entry.step_index)?;
        w.u8(entry.stage as u8)?;
        w.bytes(&entry.digest)?;
    }
    write_moves(&mut w, &world.moves)?;
    Ok(out)
}
pub(super) fn decode<P: WorldPos3>(
    bytes: &[u8],
    world: &mut World3dCore<P>,
    limits: BinaryLimits,
) -> Res {
    let mut r = BinaryReader::new(bytes);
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
        world.events.sensors.push(e);
    }
    for _ in 0..r.limited_records(BinaryLimitKind::Joints, limits.max_joints, 32)? {
        world.events.broken_joints.push(JointBrokenEvent {
            joint_id: joint_id(&mut r)?,
            body_a: body(&mut r)?,
            body_b: body(&mut r)?,
            force: r.finite_f32()?,
            torque: r.finite_f32()?,
        });
    }
    for _ in 0..r.limited_records(BinaryLimitKind::Bodies, limits.max_bodies, 8)? {
        let body_id = body(&mut r)?;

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
    for &stage in stages.iter().take(records(&mut r, 6, 41)?) {
        if r.u64()? != world.s.tick || r.u8()? != stage as u8 {
            return Err(PhysicsError::BinaryMalformed);
        }
        world.log.record(
            world.s.tick,
            stage,
            r.bytes(32)?
                .try_into()
                .map_err(|_| PhysicsError::BinaryMalformed)?,
        );
    }
    world.moves = read_moves(&mut r, limits)?;
    check(r.remaining() == 0)
}
