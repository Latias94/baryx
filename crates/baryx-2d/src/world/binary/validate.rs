//! Cross-record invariants shared by binary decoding and live runtime validation.
use super::*;
use PhysicsError::{BinaryMalformed, InvalidHandle, InvalidParameter};

#[derive(Clone, Copy)]
enum Mode<'a> {
    Decoded {
        origin: Option<DVec2>,
        positions: &'a [DVec2],
    },
    Live,
}

impl Mode<'_> {
    fn allow_retired_contacts(self, w: &World2dCore<impl WorldPos2>) -> bool {
        matches!(self, Self::Live) && w.removals.retired
    }

    fn origin<Pos: WorldPos2>(self, w: &World2dCore<Pos>) -> Option<DVec2> {
        match self {
            Self::Decoded { origin, .. } => origin,
            Self::Live => Pos::DOUBLE.then(|| w.origin.to_dvec2()),
        }
    }

    fn position<Pos: WorldPos2>(self, w: &World2dCore<Pos>, i: usize) -> DVec2 {
        match self {
            Self::Decoded { positions, .. } => positions[i],
            Self::Live => w.bodies.position(i),
        }
    }
}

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
fn contacts(w: &World2dCore<impl WorldPos2>, mode: Mode<'_>) -> Result<(), PhysicsError> {
    let allow_retired = mode.allow_retired_contacts(w);
    let mut live_sleeping_contacts = 0usize;
    let mut live_sleeping_points = 0usize;
    for (stream_idx, stream) in [&w.contacts, &w.sleeping_contacts].into_iter().enumerate() {
        if !stream.is_sorted_by(|a, b| a.key < b.key) {
            return Err(BinaryMalformed);
        }
        for c in stream {
            if stream_idx == 1 && c.is_sensor {
                return Err(BinaryMalformed);
            }
            if c.retired {
                if !allow_retired {
                    return Err(InvalidHandle);
                }
                continue;
            }
            let a = shape(w, c.shape_a)?;
            let b = shape(w, c.shape_b)?;
            if c.shape_a.index >= c.shape_b.index
                || c.key != ContactKey2d::new(c.shape_a.index, c.shape_b.index)
                || c.body_a == c.body_b
                || c.body_a != a.body_id
                || c.body_b != b.body_id
            {
                return Err(InvalidHandle);
            }
            // Hook overlaps retain geometric witnesses for lifecycle and rollback only.
            let hook_sensor = !c.has_manifold && c.is_sensor && !a.is_sensor && !b.is_sensor;
            if (!c.has_manifold && !hook_sensor)
                || (hook_sensor
                    && (c.last_h != 0.
                        || c.total_normal_impulse != 0.
                        || c.max_approach_speed != 0.
                        || c.manifold.rolling_impulse != 0.
                        || !c.manifold.points().iter().any(|p| p.separation <= 0.)
                        || c.manifold
                            .points()
                            .iter()
                            .any(|p| p.normal_impulse != 0. || p.tangent_impulse != 0.)))
                || c.manifold.point_count == 0
                || c.friction < 0.
                || c.rolling_resistance < 0.
                || !(0.0..=1.).contains(&c.restitution)
                || c.is_sensor != (a.is_sensor || b.is_sensor || hook_sensor)
                || c.sensor_is_b != w.sensor_is_b(c.key)
                || (c.is_sensor && !c.touching)
                || c.enable_hit_events != (a.enable_hit_events || b.enable_hit_events)
            {
                return Err(BinaryMalformed);
            }
            if stream_idx == 1 {
                live_sleeping_contacts += 1;
                live_sleeping_points += c.manifold.points().len();
            }
        }
    }
    if matches!(mode, Mode::Live)
        && w.sleeping_totals != (live_sleeping_contacts, live_sleeping_points)
    {
        return Err(BinaryMalformed);
    }
    if w.sleeping_contacts.iter().any(|c| {
        !c.retired
            && w.contacts
                .binary_search_by_key(&c.key, |v| v.key)
                .is_ok_and(|idx| !w.contacts[idx].retired)
    }) {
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

fn fixtures<Pos: WorldPos2>(w: &World2dCore<Pos>, mode: Mode<'_>) -> Result<(), PhysicsError> {
    let origin = mode.origin(w);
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
            if !s.density.is_finite()
                || !s.friction.is_finite()
                || !s.restitution.is_finite()
                || !s.rolling_resistance.is_finite()
                || !s.tangent_speed.is_finite()
                || s.density < 0.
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
                            hi: mode.position(w, i),
                            lo: w.bodies.history(i).current.lo,
                        },
                        o,
                    )
                }),
            };
            let bounds =
                baryx_geom2d::compute_validated_aabb_2d(&s.shape, frame.compose(s.local_transform));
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

fn core_topology<Pos: WorldPos2>(w: &World2dCore<Pos>, mode: Mode<'_>) -> Result<(), PhysicsError> {
    let origin = mode.origin(w);
    let n = w.bodies.len();
    let mut active = alloc::vec![false; n];
    for &i in &w.active {
        if core::mem::replace(active.get_mut(i).ok_or(InvalidHandle)?, true) {
            return Err(InvalidHandle);
        }
    }
    let mut joint_counts = alloc::vec![0u32; n];
    let mut live_joints = 0usize;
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
        live_joints += usize::from(j.alive);
        d.validate_limits()?;
        if !d.hertz.is_finite() || !d.damping_ratio.is_finite() {
            return Err(PhysicsError::NonFinite);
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
    let mut live_bodies = 0usize;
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
            || (matches!(mode, Mode::Decoded { .. }) && b.woke_up != (b.motion_flags_v1() & 2 != 0))
            || slot.locked_axes().0 > LockedAxes2d::TRANSLATION_LOCKED.0
            || b.linear_locks.mask(b.lin_vel) != b.lin_vel
            || slot.set_index != 0
            || slot.local_index != u32::MAX
            || b.non_colliding_joint_count != joint_counts[i]
        {
            return Err(InvalidHandle);
        }
        if slot.is_alive() {
            live_bodies += 1;
            if b.extra_substeps > 64 || b.extra_solver_iterations > 64 {
                return Err(InvalidParameter);
            }
            if !b.transform.p.is_finite()
                || !b.transform.q.is_finite()
                || !b.lin_vel.is_finite()
                || !b.ang_vel.is_finite()
                || !b.sleep_drift[0].is_finite()
                || !b.sleep_drift[1].is_finite()
            {
                return Err(PhysicsError::NonFinite);
            }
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
        .any(|&x| x < 0. || !x.is_finite())
        {
            return Err(InvalidParameter);
        }
        if let Some(o) = origin
            && slot.is_alive()
            && !b.quarantined
            && (precision::WidePosition2d {
                hi: mode.position(w, i),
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
    if live_bodies != w.body_ids.live_count() || live_joints != w.joint_ids.live_count() {
        return Err(InvalidHandle);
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
    fixtures(w, mode)?;
    contacts(w, mode)
}

pub(super) fn topology(
    w: &World2dCore<impl WorldPos2>,
    origin: Option<DVec2>,
    positions: &[DVec2],
) -> Result<(), PhysicsError> {
    core_topology(w, Mode::Decoded { origin, positions })
}

fn live_aux<Pos: WorldPos2>(w: &World2dCore<Pos>) -> Result<(), PhysicsError> {
    if !w.gravity.is_finite() || !w.prev_substep_h.is_finite() || w.prev_substep_h < 0.0 {
        return Err(PhysicsError::NonFinite);
    }
    if w.shapes.iter().filter(|s| s.alive).count() != w.shape_ids.live_count() {
        return Err(InvalidHandle);
    }
    for &id in &w.pending_sleep {
        if w.body_type(id) != Some(BodyType::Dynamic) {
            return Err(InvalidHandle);
        }
        let b = &w.bodies[id.index as usize];
        if b.disabled || b.quarantined {
            return Err(InvalidHandle);
        }
    }
    for idx in w.unstepped_start_asleep.iter() {
        let slot = *w.body_slots.get(idx as usize).ok_or(InvalidHandle)?;
        let b = w.bodies.get(idx as usize).ok_or(InvalidHandle)?;
        if !slot.is_alive()
            || slot.body_type() != BodyType::Dynamic
            || b.awake
            || b.disabled
            || b.quarantined
        {
            return Err(InvalidHandle);
        }
    }
    let mut prev_pair = None;
    for (&(a, b), &mask) in w.ignored.entries().iter().zip(w.ignored.masks()) {
        if a >= b
            || mask == 0
            || prev_pair.is_some_and(|p| p >= (a, b))
            || !w.body_ids.is_valid(a.index, a.generation)
            || !w.body_ids.is_valid(b.index, b.generation)
        {
            return Err(InvalidHandle);
        }
        prev_pair = Some((a, b));
    }
    let mut bound = alloc::vec![false; w.shapes.len()];
    let mut prev_handle: Option<CompoundHandle2d> = None;
    for b in &w.compounds.0 {
        if !w
            .body_ids
            .is_valid(b.handle.body.index, b.handle.body.generation)
            || prev_handle.is_some_and(|prev| prev >= b.handle)
            || b.shapes.len() != b.ids.generations().len()
        {
            return Err(InvalidHandle);
        }
        for (&g, &sid) in b.ids.generations().iter().zip(&b.shapes) {
            if (g & 1 == 0) != sid.is_none() {
                return Err(InvalidHandle);
            }
            if let Some(id) = sid {
                let s = shape(w, id)?;
                if s.body_id != b.handle.body
                    || core::mem::replace(&mut bound[id.index as usize], true)
                {
                    return Err(InvalidHandle);
                }
            }
        }
        prev_handle = Some(b.handle);
    }
    Ok(())
}

impl<Pos: WorldPos2> World2dCore<Pos> {
    /// Verifies internal topology, solver-set storage, broadphase BVH4, proxy ownership,
    /// contact/joint graph, and handle-generation invariants without mutating the world.
    pub fn validate_invariants(&self) -> Result<(), PhysicsError> {
        if self.body_ids.generations().len() < self.bodies.len()
            || self.shape_ids.generations().len() < self.shapes.len()
            || self.joint_ids.generations().len() < self.joints.len()
        {
            return Err(InvalidHandle);
        }
        self.bodies
            .validate_invariants(&self.body_slots, &self.active)?;
        core_topology(self, Mode::Live)?;
        self.validate_proxies()?;
        live_aux(self)
    }
}

#[cfg(test)]
mod invariant_tests {
    use super::*;
    use baryx_geom2d::{Box2d, Circle2d};

    #[test]
    fn nonfinite_fixture_materials_are_invalid() {
        let mut w = World2d::new();
        let body = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
        let shape = w
            .attach_shape(
                body,
                ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
            )
            .unwrap();
        w.validate_invariants().unwrap();
        let i = shape.index as usize;
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for field in 0..5 {
                let s = &mut w.shapes[i];
                let old = s.clone();
                match field {
                    0 => s.density = value,
                    1 => s.friction = value,
                    2 => s.restitution = value,
                    3 => s.rolling_resistance = value,
                    _ => s.tangent_speed = value,
                }
                assert_eq!(w.validate_invariants(), Err(InvalidParameter));
                w.shapes[i] = old;
            }
        }
    }

    #[test]
    fn live_validate_invariants_accepts_healthy_and_rejects_corrupted_state() {
        let mut w = World2d::new();
        let floor = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(10.0, 0.5)).unwrap())),
        )
        .unwrap();
        let dyn_body = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5)))
            .unwrap();
        w.attach_shape(
            dyn_body,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
        )
        .unwrap();
        let sensor_body = w
            .create_body(BodyDesc2d::static_at(Vec2::new(0.0, 0.5)))
            .unwrap();
        let mut sd = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.6).unwrap()));
        sd.is_sensor = true;
        w.attach_shape(sensor_body, sd).unwrap();

        w.validate_invariants().unwrap();
        w.step(1.0 / 60.0).unwrap();
        w.validate_invariants().unwrap();
        w.destroy_body(dyn_body).unwrap();
        // Retired contact before next step must still pass live invariant validation.
        w.validate_invariants().unwrap();
        w.step(1.0 / 60.0).unwrap();
        w.validate_invariants().unwrap();

        // Corrupt sensor counter -> must fail.
        let orig = w.sensor_count;
        w.sensor_count = orig + 1;
        assert!(w.validate_invariants().is_err());
        w.sensor_count = orig;

        // Corrupt active proxy mapping -> must fail.
        let saved_proxy = w.shape_proxies[0].take();
        assert!(w.validate_invariants().is_err());
        w.shape_proxies[0] = saved_proxy;
        w.validate_invariants().unwrap();

        // Stale proxy bounds after moving a body without proxy update -> must fail cleanly.
        let saved_p = w.bodies[floor.index as usize].transform.p;
        w.bodies[floor.index as usize].transform.p = saved_p + Vec2::new(5.0, 0.0);
        assert!(w.validate_invariants().is_err());
        w.bodies[floor.index as usize].transform.p = saved_p;
        w.validate_invariants().unwrap();

        // Corrupt sleeping set directory index -> must return Err rather than panicking.
        let sleeper = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::new(0.0, 4.0))
            })
            .unwrap();
        w.attach_shape(
            sleeper,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
        )
        .unwrap();
        w.validate_invariants().unwrap();
        let (old_set, old_local) = w.bodies.swap_location_for_test(
            sleeper.index as usize,
            baryx_core::solver_sets::FIRST_SLEEPING_SET + 99,
            0,
        );
        assert!(w.validate_invariants().is_err());
        w.bodies
            .swap_location_for_test(sleeper.index as usize, old_set, old_local);
        w.validate_invariants().unwrap();
    }
}
