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
    // A host edit may wake a sleeping body before the next move publication.
    // Use the same two event bits as the move record for extended bodies.
    w.u8(b.motion_flags_v1())?;
    w.u8(u8::from(b.quarantined))?;
    w.u32(b.first_shape)?;
    w.u32(b.non_colliding_joint_count)
}
fn read_body(r: &mut BinaryReader<'_>) -> Result<BodyData2d, PhysicsError> {
    let flags;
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
        linear_locks: LockedAxes2d::NONE,
        velocity_limits: BodyData2d::UNLIMITED,
        inertia: r.finite_f32()?,
        inv_inertia: r.finite_f32()?,
        linear_damping: r.finite_f32()?,
        angular_damping: r.finite_f32()?,
        gravity_scale: r.finite_f32()?,
        extra_substeps: 0,
        extra_solver_iterations: 0,
        sleep_time: r.finite_f32()?,
        sleep_drift: [Vec2::ZERO; 2],
        awake: read_bool(r)?,
        disabled: read_bool(r)?,
        island_root: r.u32()?,
        sleep_next: r.u32()?,
        teleported: {
            flags = r.u8()?;
            if flags > 3 {
                return Err(PhysicsError::BinaryMalformed);
            }
            flags & 1 != 0
        },
        woke_up: flags & 2 != 0,
        quarantined: read_bool(r)?,
        first_shape: r.u32()?,
        non_colliding_joint_count: r.u32()?,
        max_extent: 0.0,
        sweep_threshold: f32::INFINITY,
    })
}

pub(super) fn encode(
    world: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
    hybrid: bool,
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
    for b in world.bodies.iter() {
        body_data(&mut w, b)?;
    }
    write_len(&mut w, world.targets.len())?;
    for t in &world.targets {
        w.u64(t.id.raw())?;
        write_transform(&mut w, t.local)?;
        write_dvec2(&mut w, t.world)?;
        write_vec2(&mut w, t.displacement)?;
    }
    world.ignored.encode_binary(&mut w)?;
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
    let capped = world
        .bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| b.velocity_limits != BodyData2d::UNLIMITED);
    let n = capped.clone().count();
    // Keep the v1 layout byte-identical when no body requests extra work.
    let budgets = world
        .bodies
        .iter()
        .enumerate()
        .filter(|(_, b)| b.extra_substeps != 0 || b.extra_solver_iterations != 0);
    let budget_count = budgets.clone().count();
    w.u8(u8::from(hybrid) | (u8::from(n != 0) << 1) | (u8::from(budget_count != 0) << 2))?;
    if hybrid {
        write_len(&mut w, world.bodies.len())?;
        for i in 0..world.bodies.len() {
            let p = world.bodies.position(i);
            write_dvec2(&mut w, p)?;
        }
    }
    if n != 0 {
        write_len(&mut w, n)?;
        for (i, b) in capped {
            w.u32(i as u32)?;
            w.finite_f32(b.velocity_limits.0)?;
            w.finite_f32(b.velocity_limits.1)?;
        }
    }
    if budget_count != 0 {
        write_len(&mut w, budget_count)?;
        for (i, b) in budgets {
            w.u32(i as u32)?;
            w.u8(b.extra_substeps)?;
            w.u8(b.extra_solver_iterations)?;
        }
    }
    Ok(())
}

pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2dCore<impl WorldPos2>,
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
    for i in 0..body_len {
        let mut b = read_body(&mut r)?;
        b.linear_locks = LockedAxes2d(
            world
                .body_slots
                .get(i)
                .ok_or(PhysicsError::BinaryMalformed)?
                .locked_axes()
                .0,
        );
        // The runtime membership index uses this slot before full topology validation.
        if b.island_root != u32::MAX && b.island_root as usize >= slots {
            return Err(PhysicsError::InvalidHandle);
        }
        world.bodies.assign(
            i,
            b,
            world
                .body_slots
                .get(i)
                .ok_or(PhysicsError::InvalidHandle)?
                .body_type(),
        );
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
            error: DVec2::ZERO,
            displacement: read_vec2(&mut r)?,
        });
    }
    let ignored = count(&mut r, slots.saturating_mul(slots), 16)?;
    let mut previous = None;
    for _ in 0..ignored {
        let a = body_handle(r.u64()?);
        let b = body_handle(r.u64()?);
        let (a, b, mask) = baryx_core::IgnoredPairs::decode_pair(a, b, &mut r)?;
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
        world.ignored.set_mask(a, b, mask);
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
    let flags = r.u8()?;
    if flags & !7 != 0 || (flags & 1 != 0) != f64_world {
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
    if flags & 2 != 0 {
        let n = count(&mut r, slots, 12)?;
        if n == 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut prev = None;
        for _ in 0..n {
            let i = r.u32()? as usize;
            let caps = (r.finite_f32()?, r.finite_f32()?);
            if prev.is_some_and(|p| p >= i)
                || !world.body_slots.get(i).is_some_and(|s| s.is_alive())
                || caps.0 < 0.
                || caps.1 < 0.
                || caps == BodyData2d::UNLIMITED
            {
                return Err(PhysicsError::BinaryMalformed);
            }
            world.bodies[i].velocity_limits = caps;
            prev = Some(i);
        }
    }
    if flags & 4 != 0 {
        let n = count(&mut r, slots, 6)?;
        if n == 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut prev = None;
        for _ in 0..n {
            let i = r.u32()? as usize;
            let steps = r.u8()?;
            let iterations = r.u8()?;
            if prev.is_some_and(|p| p >= i)
                || !world.body_slots.get(i).is_some_and(|s| s.is_alive())
                || steps > 64
                || iterations > 64
                || (steps == 0 && iterations == 0)
            {
                return Err(PhysicsError::BinaryMalformed);
            }
            world.bodies[i].extra_substeps = steps;
            world.bodies[i].extra_solver_iterations = iterations;
            prev = Some(i);
        }
    }
    finish(&r)?;
    Ok(positions)
}
