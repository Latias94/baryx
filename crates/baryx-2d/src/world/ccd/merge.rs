//! Resolve accepted impacts and publish a canonical contact stream.
use super::*;

// Append in TOI order while keeping a searchable index of unique keys. The
// sorted runs correspond to the set bits of the length, largest first.
fn find_staged<T: Copy>(mut entries: &[(ContactKey2d, T)], key: ContactKey2d) -> Option<T> {
    while !entries.is_empty() {
        let (run, tail) = entries.split_at(1usize << entries.len().ilog2());
        if let Ok(i) = run.binary_search_by_key(&key, |e| e.0) {
            return Some(run[i].1);
        }
        entries = tail;
    }
    None
}

fn stage<T>(entries: &mut Vec<(ContactKey2d, T)>, start: usize, key: ContactKey2d, value: T) {
    entries.push((key, value));
    let n = entries.len() - start;
    let run = 1usize << n.trailing_zeros();
    entries[start + n - run..].sort_unstable_by_key(|e| e.0);
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    // Only run these callbacks once a pair reaches the front of the TOI queue
    // or a carried pair actually intersects at the end of the sweep.
    pub(super) fn run_impact_hooks(
        &mut self,
        hooks: &dyn PhysicsHooks2d,
        pair: ContactContext2d,
        out: &mut SolverContact2d,
    ) -> Result<(), PhysicsError> {
        let (a, b) = (pair.a.0, pair.b.0);
        out.latch_state = hooks::latch_value(&self.latches, a, b);
        hooks.modify_solver_contacts(pair, out);
        out.validate()?;
        out.finish(hooks, pair, &self.bodies)?;
        hooks::set_latch(&mut self.latches, a, b, out.latch_state);
        Ok(())
    }

    // Discrete decisions form a sorted prefix before the staged CCD decisions.
    // Repeated TOIs must reuse vetoes as well as accepted materials.
    pub(super) fn cached_material(&self, key: ContactKey2d) -> Option<SolverContact2d> {
        let (discrete, pending) = self.hook_cache.split_at(self.ccd_hook_start);
        if let Ok(i) = discrete.binary_search_by_key(&key, |e| e.0) {
            return Some(discrete[i].1);
        }
        find_staged(pending, key)
    }

    fn stage_material(&mut self, key: ContactKey2d, material: SolverContact2d) {
        stage(&mut self.hook_cache, self.ccd_hook_start, key, material);
    }

    // Resolve equal-time rear passages before choosing a blocking fixture.
    pub(super) fn accept_impact(
        &mut self,
        mut impact: Impact,
        hooks: Option<&dyn PhysicsHooks2d>,
    ) -> Result<Option<Impact>, PhysicsError> {
        impact.material.validate_material()?;
        let s = impact.surface;
        let owner = self.shapes[impact.trigger.index as usize].body_id;
        if hooks::passing(&self.passages, owner, s) {
            return Ok(None);
        }
        if impact.rear {
            self.latch(owner, s, Some(impact.trigger));
            return Ok(None);
        }
        let (a, b) = (impact.a, impact.b);
        let key = ContactKey2d::new(a.index, b.index);
        if let Some(h) = hooks
            && hooks::dispatch(h.hook_scope(), &self.shapes, key)
        {
            match self.cached_material(key) {
                Some(material) => impact.material = material,
                None => {
                    let pair = ContactContext2d {
                        a: (a, self.shapes[a.index as usize].body_id),
                        b: (b, self.shapes[b.index as usize].body_id),
                        normal: impact.normal(),
                        continuous: true,
                    };
                    self.run_impact_hooks(h, pair, &mut impact.material)?;
                    self.stage_material(key, impact.material);
                }
            }
            if impact.material.mode == ContactResponseMode::Sensor {
                let mut hit = self.hook_sensor_hit(a, b, impact.hit.fraction);
                hit.verify_transit = impact.hit.status == ShapeCastStatus2d::IterationCap;
                self.sweep_sensor_hits.push(hit);
            }
            if !impact.material.solves() {
                return Ok(None);
            }
        }
        Ok(Some(impact))
    }

    pub(super) fn hook_sensor_hit(&self, a: ShapeId, b: ShapeId, toi: f32) -> SensorSweepHit {
        SensorSweepHit {
            verify_transit: false,
            hook_normal: None,
            toi,
            sensor_shape: a,
            visitor_shape: b,
            sensor_idx: a.index,
            visitor_idx: b.index,
            sensor_body: self.shapes[a.index as usize].body_id,
            visitor_body: self.shapes[b.index as usize].body_id,
        }
    }
    pub(super) fn record_ccd_contact(
        &mut self,
        impact: Impact,
        impulse: f32,
        friction: f32,
        approach: f32,
        unique_static: bool,
    ) -> Result<(), PhysicsError> {
        let key = ContactKey2d::new(impact.a.index, impact.b.index);
        if impact.material.report_solved {
            let pair = ContactContext2d {
                a: (impact.a, self.shapes[impact.a.index as usize].body_id),
                b: (impact.b, self.shapes[impact.b.index as usize].body_id),
                normal: impact.normal(),
                continuous: true,
            };
            self.recasts.extra.solved.push((
                pair,
                Some(ContactImpulse2d {
                    normal: pair.normal,
                    load: impulse,
                    point_loads: [impulse, 0.],
                    friction,
                    rolling: 0.,
                }),
            ));
        }
        match self.contacts.binary_search_by_key(&key, |c| c.key) {
            Ok(idx) => {
                let c = &mut self.contacts[idx];
                c.touching = true;
                c.total_normal_impulse += impulse;
                c.max_approach_speed = max_f32(c.max_approach_speed, approach);
            }
            Err(_) => {
                let (sa, sb) = (
                    &self.shapes[impact.a.index as usize],
                    &self.shapes[impact.b.index as usize],
                );
                let was_touching = self
                    .next_contacts
                    .binary_search_by_key(&key, |c| c.key)
                    .ok()
                    .is_some_and(|prev| {
                        self.next_contacts[prev].touching && !self.next_contacts[prev].is_sensor
                    });
                let mut manifold = impact.manifold();
                // These impulses describe the impact only. A zero duration excludes
                // them from the next discrete warm start.
                manifold.points[0].normal_impulse = impulse;
                manifold.points[0].tangent_impulse = friction;
                let contact = ContactRecord2d {
                    mass_scale: Default::default(),
                    last_h: 0.0,
                    retired: false,
                    key,
                    shape_a: impact.a,
                    shape_b: impact.b,
                    body_a: sa.body_id,
                    body_b: sb.body_id,
                    manifold,
                    #[cfg(feature = "f64-world")]
                    point_error: Default::default(),
                    friction: impact.material.friction,
                    restitution: impact.material.restitution,
                    rolling_resistance: max_f32(sa.rolling_resistance, sb.rolling_resistance),
                    tangent_speed: impact.material.tangent_velocity,
                    has_manifold: true,
                    touching: true,
                    was_touching,
                    is_sensor: false,
                    sensor_is_b: false,
                    enable_hit_events: sa.enable_hit_events || sb.enable_hit_events,
                    max_approach_speed: approach,
                    total_normal_impulse: impulse,
                };
                if unique_static {
                    self.append_ccd_contact(contact, true)?;
                } else {
                    self.stage_ccd_contact(contact)?;
                }
            }
        }
        Ok(())
    }

    // Only keys absent from the discrete stream enter this staging area.
    pub(super) fn stage_ccd_contact(
        &mut self,
        contact: ContactRecord2d,
    ) -> Result<(), PhysicsError> {
        let order = &mut self.recasts.extra.contact_order;
        if let Some(index) = find_staged(order, contact.key) {
            // Keep the first manifold and accumulate repeated impacts in TOI order.
            let first = &mut self.ccd_contacts[index];
            first.manifold.points[0].normal_impulse += contact.total_normal_impulse;
            first.manifold.points[0].tangent_impulse += contact.manifold.points[0].tangent_impulse;
            first.total_normal_impulse += contact.total_normal_impulse;
            first.max_approach_speed =
                max_f32(first.max_approach_speed, contact.max_approach_speed);
            return Ok(());
        }
        self.append_ccd_contact(contact, false)
    }

    // Unordered appends are exclusive to a complete, proven-unique batch.
    // No run lookup may observe it before merge_ccd_contacts drains it.
    fn append_ccd_contact(
        &mut self,
        contact: ContactRecord2d,
        unique: bool,
    ) -> Result<(), PhysicsError> {
        let order = &mut self.recasts.extra.contact_order;
        if self
            .limits
            .is_some_and(|(_, _, limit)| self.contacts.len() + order.len() >= limit)
        {
            return Err(PhysicsError::CapacityExceeded);
        }
        if unique {
            order.push((contact.key, self.ccd_contacts.len()));
        } else {
            stage(order, 0, contact.key, self.ccd_contacts.len());
        }
        self.ccd_contacts.push(contact);
        Ok(())
    }

    pub(super) fn merge_ccd_contacts(&mut self) {
        let pending = &mut self.ccd_contacts;
        if pending.is_empty() {
            return;
        }
        let order = &mut self.recasts.extra.contact_order;
        if !order.is_sorted() {
            order.sort_unstable();
        } else if self.contacts.is_empty()
            && order.iter().enumerate().all(|(i, &(_, index))| i == index)
        {
            self.contacts.append(pending);
            order.clear();
            return;
        }
        // New keys are absent from the original sorted stream. Merge from the back.
        let mut old = self.contacts.len();
        self.contacts
            .resize(old + order.len(), ContactRecord2d::default());
        while let Some((key, index)) = order.pop() {
            while old > 0 && self.contacts[old - 1].key > key {
                self.contacts[old + order.len()] = self.contacts[old - 1];
                old -= 1;
            }
            self.contacts[old + order.len()] = pending[index];
        }
        pending.clear();
    }
}

impl Impact {
    fn normal(&self) -> Vec2 {
        if self.a == self.surface {
            self.hit.contact_normal
        } else {
            -self.hit.contact_normal
        }
    }

    fn manifold(&self) -> baryx_geom2d::Manifold2d {
        let (local_anchor_a, local_anchor_b) = if self.a == self.trigger {
            (self.local_query, self.local_target)
        } else {
            (self.local_target, self.local_query)
        };
        let point = baryx_geom2d::ManifoldPoint2d {
            local_anchor_a,
            local_anchor_b,
            point: self.hit.witness_query * 0.5 + self.hit.witness_target * 0.5,
            separation: self.hit.separation,
            feature_id: self.hit.feature,
            ..Default::default()
        };
        baryx_geom2d::Manifold2d {
            normal: self.normal(),
            point_count: 1,
            points: [point, Default::default()],
            ..Default::default()
        }
    }

    // CCD solves in moving/target order, which may reverse the hook's A/B order.
    pub(super) fn moving_scale(&self) -> ContactMassScale2d {
        if self.trigger == self.a {
            self.material.mass_scale
        } else {
            self.material.mass_scale.reversed()
        }
    }

    pub(super) fn apply_static(
        self,
        a: &BodyData2d,
        sa: &mut BodyState2d,
        b: &BodyData2d,
        threshold: f32,
        centered: bool,
    ) -> Option<(f32, f32, f32)> {
        let n = self.hit.contact_normal;
        // Exact axis and arm tests only. Even a tiny tangential residual must
        // reach the general solver, including oblique or off-center strikes.
        if centered
            && sa.ang_vel == 0.
            && self.material.tangent_velocity == 0.
            && ((n.x.abs() == 1. && n.y == 0. && self.arm.y == 0. && sa.lin_vel.y == 0.)
                || (n.y.abs() == 1. && n.x == 0. && self.arm.x == 0. && sa.lin_vel.x == 0.))
            && self.material.mass_scale.is_identity()
        {
            let vn = sa.lin_vel.dot(n);
            let mass = crate::body::projected_mass(a.mobility(), n);
            if vn < 0. && mass > 0. {
                let e = if -vn >= threshold {
                    self.material.restitution
                } else {
                    0.
                };
                let impulse = -(1. + e) * vn / mass;
                let delta = a.linear_locks.mask(n) * (a.inv_mass * impulse);
                if delta.is_finite() {
                    sa.lin_vel += delta;
                    return Some((impulse, 0., -vn));
                }
            }
        }
        self.apply(a, sa, b, &mut BodyState2d::default(), threshold)
    }

    pub(super) fn apply(
        self,
        a: &BodyData2d,
        sa: &mut BodyState2d,
        b: &BodyData2d,
        sb: &mut BodyState2d,
        threshold: f32,
    ) -> Option<(f32, f32, f32)> {
        let scale = self.moving_scale();
        let ma = a.inv_mass * scale.inv_mass[0];
        let mb = b.inv_mass * scale.inv_mass[1];
        let ia = a.inv_inertia * scale.inv_inertia[0];
        let ib = b.inv_inertia * scale.inv_inertia[1];
        let n = self.hit.contact_normal;
        let (r, rt) = (self.arm, self.target_arm);
        let speed = |sa: &BodyState2d, sb: &BodyState2d| {
            sa.lin_vel + spin(r, sa.ang_vel) - (sb.lin_vel + spin(rt, sb.ang_vel))
        };
        let mass = |v: Vec2| {
            let (x, y) = (r.perp_dot(v), rt.perp_dot(v));
            crate::body::projected_mass(a.linear_locks.mask(Vec2::splat(ma)), v)
                + crate::body::projected_mass(b.linear_locks.mask(Vec2::splat(mb)), v)
                + ia * x * x
                + ib * y * y
        };
        let apply = |sa: &mut BodyState2d, sb: &mut BodyState2d, axis: Vec2, impulse: f32| {
            sa.lin_vel += a.linear_locks.mask(axis) * (ma * impulse);
            sa.ang_vel += r.perp_dot(axis) * ia * impulse;
            sb.lin_vel -= b.linear_locks.mask(axis) * (mb * impulse);
            sb.ang_vel -= rt.perp_dot(axis) * ib * impulse;
        };
        let vn = speed(sa, sb).dot(n);
        if vn >= 0. {
            return None;
        }
        let normal_mass = mass(n);
        if vn < 0. && normal_mass > 0. {
            let e = if -vn >= threshold {
                self.material.restitution
            } else {
                0.
            };
            let impulse = -(1. + e) * vn / normal_mass;
            apply(sa, sb, n, impulse);
            let tangent = Vec2::new(n.y, -n.x);
            let limit = self.material.friction * impulse;
            let tangent_mass = mass(tangent);
            if tangent_mass == 0. {
                return Some((impulse, 0., -vn));
            }
            let jt = clamp_f32(
                (self.material.tangent_velocity - speed(sa, sb).dot(tangent)) / tangent_mass,
                -limit,
                limit,
            );
            apply(sa, sb, tangent, jt);
            return Some((impulse, jt, -vn));
        }
        None
    }
}

#[test]
fn staged_impacts_preserve_first_manifold_and_accumulation_order() {
    let mut world = World2d::new();
    let contact = |i, impulse| ContactRecord2d {
        key: ContactKey2d::new(i, i + 1),
        total_normal_impulse: impulse,
        max_approach_speed: impulse,
        friction: impulse,
        ..Default::default()
    };
    world.reserve_rollback_capacity(0, 0, 5, 0).unwrap();
    let capacities = |w: &World2d| {
        (
            w.contacts.capacity(),
            w.ccd_contacts.capacity(),
            w.recasts.extra.contact_order.capacity(),
        )
    };
    let reserved = capacities(&world);
    // A sorted index run does not imply the backing contacts are sorted.
    world.stage_ccd_contact(contact(4, 1.)).unwrap();
    world.stage_ccd_contact(contact(2, 3.)).unwrap();
    world.merge_ccd_contacts();
    assert_eq!(world.contacts[0].key.shape_a, 2);
    world.contacts.clear();
    world.contacts.extend([contact(2, 3.), contact(4, 1.)]);
    for (i, impulse) in [(5, 2.), (3, 1.), (1, 7.), (3, 4.), (3, 2.)] {
        world.stage_ccd_contact(contact(i, impulse)).unwrap();
    }
    assert_eq!(
        world.stage_ccd_contact(contact(6, 1.)),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(world.ccd_contacts.len(), 3);
    world.merge_ccd_contacts();
    assert_eq!(capacities(&world), reserved);
    assert!(world.ccd_contacts.is_empty());
    assert_eq!(world.contacts.len(), 5);
    for (i, c) in world.contacts.iter().enumerate() {
        assert_eq!(c.key.shape_a, i as u32 + 1);
    }
    let c = &world.contacts[2];
    assert_eq!(
        (c.friction, c.total_normal_impulse, c.max_approach_speed),
        (1., 7., 4.)
    );
}

#[test]
fn repeated_toi_finds_cached_decisions_across_sorted_runs() {
    let mut world = World2d::new();
    let key = |i| ContactKey2d::new(0, i);
    for i in (1..=35).rev() {
        let material = SolverContact2d {
            friction: 0.,
            restitution: 0.,
            tangent_velocity: 0.,
            enabled: i % 2 == 0,
            latch_state: i.into(),
            ..Default::default()
        };
        world.stage_material(key(i), material);
        for j in i..=35 {
            assert_eq!(
                world.cached_material(key(j)).unwrap().latch_state,
                u64::from(j)
            );
        }
        assert!(world.cached_material(key(36)).is_none());
    }
}
