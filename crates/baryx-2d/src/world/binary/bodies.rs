use super::*;

fn body_data(w: &mut BinaryWriter<'_>, b: &BodyData2d) -> Result<(), PhysicsError> {
    write_transform(w, b.transform)?;
    write_transform(w, b.prev_transform)?;
    write_vec2(w, b.lin_vel)?;
    w.finite_f32(b.ang_vel)?;
    write_vec2(w, b.force)?;
    w.finite_f32(b.torque)?;
    write_vec2(w, b.local_center)?;
    write_vec2(w, b.world_center)?;
    for v in [
        b.mass,
        b.inv_mass,
        b.inertia,
        b.inv_inertia,
        b.linear_damping,
        b.angular_damping,
        b.gravity_scale,
        b.sleep_time,
    ] {
        w.finite_f32(v)?;
    }
    for v in [b.awake, b.disabled] {
        w.u8(v as u8)?;
    }
    w.u32(b.island_root)?;
    w.u32(b.sleep_next)?;
    for v in [b.teleported, b.quarantined] {
        w.u8(v as u8)?;
    }
    w.u32(b.first_shape)?;
    w.u32(b.non_colliding_joint_count)
}
fn read_body(r: &mut BinaryReader<'_>) -> Result<BodyData2d, PhysicsError> {
    Ok(BodyData2d {
        transform: read_transform(r)?,
        prev_transform: read_transform(r)?,
        lin_vel: read_vec2(r)?,
        ang_vel: r.finite_f32()?,
        force: read_vec2(r)?,
        torque: r.finite_f32()?,
        local_center: read_vec2(r)?,
        world_center: read_vec2(r)?,
        mass: r.finite_f32()?,
        inv_mass: r.finite_f32()?,
        inertia: r.finite_f32()?,
        inv_inertia: r.finite_f32()?,
        linear_damping: r.finite_f32()?,
        angular_damping: r.finite_f32()?,
        gravity_scale: r.finite_f32()?,
        sleep_time: r.finite_f32()?,
        awake: read_bool(r)?,
        disabled: read_bool(r)?,
        island_root: r.u32()?,
        sleep_next: r.u32()?,
        teleported: read_bool(r)?,
        woke_up: false,
        quarantined: read_bool(r)?,
        first_shape: r.u32()?,
        non_colliding_joint_count: r.u32()?,
        max_extent: 0.0,
    })
}

pub(super) fn encode(
    world: &World2d,
    out: &mut Vec<u8>,
    positions: Option<&[DVec2]>,
) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    write_len(&mut w, world.body_slots.len())?;
    for i in 0..world.body_slots.len() {
        let s = *world
            .body_slots
            .get(i)
            .ok_or(PhysicsError::BinaryMalformed)?;
        w.u32(s.set_index)?;
        w.u32(s.local_index)?;
        w.u32(s.type_and_flags)?;
        w.u32(s.shape_count)?;
    }
    write_len(&mut w, world.body_user_data.len())?;
    for i in 0..world.body_user_data.len() {
        w.u64(
            *world
                .body_user_data
                .get(i)
                .ok_or(PhysicsError::BinaryMalformed)?,
        )?;
    }
    write_len(&mut w, world.bodies.len())?;
    for b in &world.bodies {
        body_data(&mut w, b)?;
    }
    write_len(&mut w, world.targets.len())?;
    for t in &world.targets {
        w.u64(t.id.raw())?;
        write_transform(&mut w, t.local)?;
        write_dvec2(&mut w, t.world)?;
        write_vec2(&mut w, t.displacement)?;
    }
    let ignored = world.ignored.entries();
    write_len(&mut w, ignored.len())?;
    for &(a, b) in ignored {
        w.u64(a.raw())?;
        w.u64(b.raw())?;
    }
    write_len(&mut w, world.active.len())?;
    for &i in &world.active {
        w.u64(u64::try_from(i).map_err(|_| PhysicsError::CapacityExceeded)?)?;
    }
    write_len(&mut w, world.changed_statics.len())?;
    for &i in &world.changed_statics {
        w.u64(u64::try_from(i).map_err(|_| PhysicsError::CapacityExceeded)?)?;
    }
    write_len(&mut w, world.unstepped_start_asleep.len())?;
    for &index in &world.unstepped_start_asleep {
        w.u32(index)?;
    }
    w.u8(positions.is_some() as u8)?;
    if let Some(values) = positions {
        write_len(&mut w, values.len())?;
        for &p in values {
            write_dvec2(&mut w, p)?;
        }
    }
    Ok(())
}

pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2d,
    budget: &BinaryBudget,
    f64_world: bool,
) -> Result<Vec<DVec2>, PhysicsError> {
    let limits = budget.limits();
    let mut r = BinaryReader::new(bytes);
    let slots = r.limited_records(BinaryLimitKind::Bodies, limits.max_bodies, 16)?;
    if slots != world.body_ids.high_water_mark() {
        return Err(PhysicsError::BinaryMalformed);
    }
    for _ in 0..slots {
        world.body_slots.push(BodySlot {
            set_index: r.u32()?,
            local_index: r.u32()?,
            type_and_flags: r.u32()?,
            shape_count: r.u32()?,
        });
    }
    let users = r.limited_records(BinaryLimitKind::Bodies, limits.max_bodies, 8)?;
    if users != slots {
        return Err(PhysicsError::BinaryMalformed);
    }
    for _ in 0..users {
        world.body_user_data.push(r.u64()?);
    }
    let body_len = count(&mut r, slots, 124)?;
    if body_len != slots {
        return Err(PhysicsError::BinaryMalformed);
    }
    world
        .bodies
        .try_reserve(body_len)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..body_len {
        world.bodies.push(read_body(&mut r)?);
    }
    let targets = count(&mut r, slots, 48)?;
    world
        .targets
        .try_reserve(targets)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..targets {
        world.targets.push(KinematicTarget {
            id: body_handle(r.u64()?),
            local: read_transform(&mut r)?,
            world: read_dvec2(&mut r)?,
            displacement: read_vec2(&mut r)?,
        });
    }
    let ignored = count(&mut r, slots.saturating_mul(slots), 16)?;
    let mut previous = None;
    for _ in 0..ignored {
        let a = body_handle(r.u64()?);
        let b = body_handle(r.u64()?);
        if !world.body_ids.is_valid(a.index, a.generation)
            || !world.body_ids.is_valid(b.index, b.generation)
            || a >= b
        {
            return Err(PhysicsError::InvalidHandle);
        }
        if previous.is_some_and(|key| key >= (a, b)) {
            return Err(PhysicsError::BinaryMalformed);
        }
        previous = Some((a, b));
        world.ignored.set(a, b, true);
    }
    let active = count(&mut r, slots, 8)?;
    world
        .active
        .try_reserve(active)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..active {
        let i = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        if i >= slots {
            return Err(PhysicsError::InvalidHandle);
        }
        world.active.push(i);
    }
    let changed = count(&mut r, limits.max_total_bytes / 8, 8)?;
    world
        .changed_statics
        .try_reserve(changed)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..changed {
        let i = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
        if i >= slots {
            return Err(PhysicsError::InvalidHandle);
        }
        world.changed_statics.push(i);
    }
    let pending = count(&mut r, slots, 4)?;
    let mut seen = Vec::new();
    if pending > 0 {
        seen.try_reserve(slots)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        seen.resize(slots, false);
        world
            .unstepped_start_asleep
            .try_reserve(pending)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
    }
    for _ in 0..pending {
        let index = r.u32()?;
        let i = index as usize;
        let b = world.bodies.get(i).ok_or(PhysicsError::BinaryMalformed)?;
        if seen[i]
            || b.awake
            || b.disabled
            || b.quarantined
            || !world
                .body_slots
                .get(i)
                .is_some_and(|slot| slot.is_alive() && slot.body_type() == BodyType::Dynamic)
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        seen[i] = true;
        world.unstepped_start_asleep.push(index);
    }
    if read_bool(&mut r)? != f64_world {
        return Err(PhysicsError::BinaryMalformed);
    }
    let positions = if f64_world {
        let n = r.limited_records(BinaryLimitKind::Bodies, limits.max_bodies, 16)?;
        if n != slots {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut p = Vec::new();
        p.try_reserve(n)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        for _ in 0..n {
            p.push(read_dvec2(&mut r)?);
        }
        p
    } else {
        Vec::new()
    };
    finish(&r)?;
    Ok(positions)
}
