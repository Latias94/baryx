//! Cross-record invariants checked before any traversal by the engine.
use super::*;
use PhysicsError::{BinaryMalformed, InvalidHandle, InvalidParameter};

// Published events and queued exits retain their original generations on reuse.
pub(super) fn historical(pool: &IdPool, index: u32, generation: u32) -> Result<(), PhysicsError> {
    let current = pool.generation_of(index).ok_or(InvalidHandle)?;
    if generation & 1 == 0 || (current != 0 && generation > current) {
        return Err(InvalidHandle);
    }
    Ok(())
}
pub(super) fn event(
    w: &World2dCore<impl WorldPos2>,
    a: ShapeId,
    b: ShapeId,
    x: BodyId,
    y: BodyId,
    sensor: bool,
) -> Result<(), PhysicsError> {
    if a.index == b.index || x.index == y.index || (!sensor && a > b) {
        return Err(InvalidHandle);
    }
    for (s, id) in [(a, x), (b, y)] {
        historical(&w.body_ids, id.index, id.generation)?;
        historical(&w.shape_ids, s.index, s.generation)?;
        if w.shape_ids.is_valid(s.index, s.generation) && w.shapes[s.index as usize].body_id != id {
            return Err(InvalidHandle);
        }
    }
    Ok(())
}
fn shape(w: &World2dCore<impl WorldPos2>, id: ShapeId) -> Result<&ShapeRecord2d, PhysicsError> {
    if !w.shape_ids.is_valid(id.index, id.generation) {
        return Err(InvalidHandle);
    }
    w.shapes.get(id.index as usize).ok_or(InvalidHandle)
}
fn contacts(w: &World2dCore<impl WorldPos2>) -> Result<(), PhysicsError> {
    for stream in [&w.contacts, &w.sleeping_contacts] {
        if !stream.is_sorted_by(|a, b| a.key < b.key) {
            return Err(BinaryMalformed);
        }
        for c in stream {
            let a = shape(w, c.shape_a)?;
            let b = shape(w, c.shape_b)?;
            if c.retired
                || c.shape_a.index >= c.shape_b.index
                || c.key != ContactKey2d::new(c.shape_a.index, c.shape_b.index)
                || c.body_a == c.body_b
                || c.body_a != a.body_id
                || c.body_b != b.body_id
            {
                return Err(InvalidHandle);
            }
            if !c.has_manifold
                || c.manifold.point_count == 0
                || c.friction < 0.
                || c.rolling_resistance < 0.
                || !(0.0..=1.).contains(&c.restitution)
                || c.is_sensor != (a.is_sensor || b.is_sensor)
                || c.sensor_is_b != w.sensor_is_b(c.key)
                || (c.is_sensor && !c.touching)
                || c.enable_hit_events != (a.enable_hit_events || b.enable_hit_events)
            {
                return Err(BinaryMalformed);
            }
        }
    }
    if w.sleeping_contacts
        .iter()
        .any(|c| w.contacts.binary_search_by_key(&c.key, |v| v.key).is_ok())
    {
        return Err(BinaryMalformed);
    }
    if !w.latches.is_sorted_by(|a, b| (a.a, a.b) < (b.a, b.b))
        || !w
            .passages
            .is_sorted_by(|a, b| (a.body, a.surface) < (b.body, b.surface))
    {
        return Err(BinaryMalformed);
    }
    for l in &w.latches {
        if l.a >= l.b || l.value == 0 || shape(w, l.a)?.body_id == shape(w, l.b)?.body_id {
            return Err(InvalidHandle);
        }
    }
    for p in &w.passages {
        let surface = shape(w, p.surface)?;
        if w.body_type(p.body).is_none() || surface.one_way.is_none() || surface.body_id == p.body {
            return Err(InvalidHandle);
        }
        if let Some(id) = p.trigger
            && (shape(w, id)?.body_id != p.body || p.pending)
        {
            return Err(InvalidHandle);
        }
    }
    for e in w.pending_lifecycle_events.contacts() {
        event(w, e.shape_a, e.shape_b, e.body_a, e.body_b, false)?;
    }
    for e in w.pending_lifecycle_events.sensors() {
        event(
            w,
            e.sensor_shape,
            e.visitor_shape,
            e.sensor_body,
            e.visitor_body,
            true,
        )?;
    }
    Ok(())
}

fn fixtures(
    w: &World2dCore<impl WorldPos2>,
    origin: Option<DVec2>,
    positions: &[DVec2],
) -> Result<(), PhysicsError> {
    let mut seen = alloc::vec![false; w.shapes.len()];
    for (i, b) in w.bodies.iter().enumerate() {
        let slot = w.body_slots.get(i).ok_or(InvalidHandle)?;
        let mut link = b.first_shape;
        let mut n = 0;
        while link != u32::MAX {
            let j = link as usize;
            let s = w.shapes.get(j).ok_or(InvalidHandle)?;
            if core::mem::replace(&mut seen[j], true)
                || !s.alive
                || s.body_id.index as usize != i
                || !w.body_ids.is_valid(s.body_id.index, s.body_id.generation)
            {
                return Err(InvalidHandle);
            }
            if s.density < 0.
                || s.friction < 0.
                || s.rolling_resistance < 0.
                || !(0.0..=1.).contains(&s.restitution)
                || s.one_way.is_some_and(|p| {
                    slot.body_type() == BodyType::Dynamic
                        || s.is_sensor
                        || p.tolerance < 0.
                        || !(0.98..=1.02).contains(&p.normal.length_squared())
                })
                || (slot.body_type() == BodyType::Dynamic
                    && matches!(
                        s.shape.primitive(),
                        Shape2d::Segment(_) | Shape2d::ChainSegment(_)
                    ))
            {
                return Err(InvalidParameter);
            }
            // The decoded positions are staged separately until validation finishes.
            let frame = precision::FixtureFrame {
                body: b.transform,
                precise: origin.map(|o| {
                    (
                        precision::WidePosition2d {
                            hi: positions[i],
                            lo: w.bodies.history(i).current.lo,
                        },
                        o,
                    )
                }),
            };
            let bounds = s.shape.compute_aabb(frame.compose(s.local_transform));
            if !b.quarantined && (!bounds.min.is_finite() || !bounds.max.is_finite()) {
                return Err(PhysicsError::NonFinite);
            }
            n += 1;
            link = s.next_body_shape;
        }
        if n != slot.shape_count {
            return Err(InvalidHandle);
        }
    }
    for (i, s) in w.shapes.iter().enumerate() {
        if seen[i] != s.alive || s.alive != (w.shape_ids.generations()[i] & 1 != 0) {
            return Err(InvalidHandle);
        }
        if !s.alive {
            // Detach retains the former owner and successor. Destroy resets both.
            if s.body_id != BodyId::NULL {
                historical(&w.body_ids, s.body_id.index, s.body_id.generation)?;
            }
            if s.one_way.is_some()
                || (s.next_body_shape != u32::MAX
                    && (s.next_body_shape as usize >= seen.len()
                        || s.next_body_shape as usize == i
                        || s.body_id == BodyId::NULL))
            {
                return Err(InvalidHandle);
            }
        }
    }
    Ok(())
}

pub(super) fn topology(
    w: &World2dCore<impl WorldPos2>,
    origin: Option<DVec2>,
    positions: &[DVec2],
) -> Result<(), PhysicsError> {
    let n = w.bodies.len();
    let mut active = alloc::vec![false; n];
    for &i in &w.active {
        if core::mem::replace(active.get_mut(i).ok_or(InvalidHandle)?, true) {
            return Err(InvalidHandle);
        }
    }
    let mut joint_counts = alloc::vec![0u32; n];
    for (i, j) in w.joints.iter().enumerate() {
        if j.alive != (w.joint_ids.generations()[i] & 1 != 0) {
            return Err(InvalidHandle);
        }
        let d = &j.desc;
        if d.body_a == d.body_b {
            return Err(InvalidHandle);
        }
        for id in [d.body_a, d.body_b] {
            historical(&w.body_ids, id.index, id.generation)?;
            if j.alive {
                if w.body_type(id).is_none() {
                    return Err(InvalidHandle);
                }
                joint_counts[id.index as usize] += u32::from(!d.collide_connected);
            }
        }
        if d.hertz < 0.
            || d.damping_ratio < 0.
            || (matches!(d.kind, JointKind2d::Filter) && d.collide_connected)
        {
            return Err(InvalidParameter);
        }
        validate_joint_kind(&d.kind)?;
    }
    let mut visited = alloc::vec![false; n];
    for (i, b) in w.bodies.iter().enumerate() {
        let slot = *w.body_slots.get(i).ok_or(InvalidHandle)?;
        if slot.is_alive() != (w.body_ids.generations()[i] & 1 != 0)
            || slot.type_and_flags & 3 == 3
            || slot.flags()
                & !(body_flags::ENABLE_SLEEP
                    | body_flags::IS_BULLET
                    | body_flags::FIXED_ROTATION
                    | body_flags::MASS_OVERRIDE)
                != 0
            || b.woke_up != (b.motion_flags_v1() & 2 != 0)
            || slot.locked_axes().0 > LockedAxes2d::TRANSLATION_LOCKED.0
            || b.linear_locks.mask(b.lin_vel) != b.lin_vel
            || slot.set_index != 0
            || slot.local_index != u32::MAX
            || b.non_colliding_joint_count != joint_counts[i]
        {
            return Err(InvalidHandle);
        }
        if slot.is_alive() {
            if slot.body_type() != BodyType::Dynamic {
                if b.mass != 0. || b.inv_mass != 0. || b.inertia != 0. || b.inv_inertia != 0. {
                    return Err(InvalidParameter);
                }
            } else if b.mass < 0.
                || b.inv_mass < 0.
                || b.inertia < 0.
                || b.inv_inertia < 0.
                || (b.mass > 0.) != (b.inv_mass > 0.)
                || (b.inv_inertia > 0. && b.inertia <= 0.)
            {
                return Err(InvalidParameter);
            }
        }
        let enabled = slot.is_alive()
            && !b.disabled
            && !b.quarantined
            && slot.body_type() != BodyType::Static;
        if active[i] != b.awake
            || (b.awake && !enabled)
            || (!slot.is_alive() && *b != BodyData2d::default())
        {
            return Err(InvalidHandle);
        }
        if [
            b.mass,
            b.inv_mass,
            b.inertia,
            b.inv_inertia,
            b.linear_damping,
            b.angular_damping,
            b.sleep_time,
        ]
        .iter()
        .any(|&x| x < 0.)
        {
            return Err(InvalidParameter);
        }
        if let Some(o) = origin
            && slot.is_alive()
            && !b.quarantined
            && (precision::WidePosition2d {
                hi: positions[i],
                lo: w.bodies.history(i).current.lo,
            })
            .local(o)
                != b.transform.p
        {
            return Err(InvalidParameter);
        }
        // A corrupt chain could otherwise loop forever during wake propagation.
        if enabled && !b.awake {
            if slot.body_type() != BodyType::Dynamic {
                return Err(InvalidHandle);
            }
            if visited[i] {
                continue;
            }
            let mut j = i;
            let mut has_root = false;
            loop {
                let member = w.bodies.get(j).ok_or(InvalidHandle)?;
                if visited[j] || member.island_root != b.island_root || member.awake {
                    return Err(InvalidHandle);
                }
                visited[j] = true;
                has_root |= j == b.island_root as usize;
                j = member.sleep_next as usize;
                if j == i {
                    break;
                }
            }
            if !has_root {
                return Err(InvalidHandle);
            }
        } else if b.sleep_next != u32::MAX {
            return Err(InvalidHandle);
        }
    }
    for &i in &w.changed_statics {
        if !w
            .body_slots
            .get(i)
            .is_some_and(|s| s.is_alive() && s.body_type() == BodyType::Static)
        {
            return Err(InvalidHandle);
        }
    }
    if !w.targets.is_sorted_by(|a, b| a.id.index < b.id.index) {
        return Err(BinaryMalformed);
    }
    for t in &w.targets {
        if w.body_type(t.id) != Some(BodyType::Kinematic)
            || w.is_body_enabled(t.id) != Some(true)
            || (precision::WidePosition2d {
                hi: t.world,
                lo: t.error,
            })
            .local(origin.unwrap_or(DVec2::ZERO))
                != t.local.p
            || w.bodies[t.id.index as usize]
                .linear_locks
                .mask(t.displacement)
                != t.displacement
        {
            return Err(InvalidHandle);
        }
    }
    fixtures(w, origin, positions)?;
    contacts(w)
}
