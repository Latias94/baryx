use super::*;

const DT: f32 = 1. / 60.;

fn scene(children: usize, mixed: bool, sensor: bool) -> (World3d, [BodyId; 2]) {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: SimdMode::Scalar4,
            enable_sleeping: false,
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    let a = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    let b = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    for i in 0..children {
        let order = if mixed && i % 2 == 1 { [b, a] } else { [a, b] };
        for body in order {
            let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
            shape.local_transform.p = Vec3::X * (i as f32 - (children - 1) as f32 * 0.5) * 1.5;
            shape.friction = if i == 0 { 0.25 } else { 1. };
            shape.tangent_speed = if body == a { 0.25 } else { 0. };
            shape.rolling_resistance = 0.02;
            shape.twist_resistance = 0.03;
            shape.enable_hit_events = true;
            shape.is_sensor = sensor && i == children - 1 && body == b;
            world.attach_shape(body, shape).unwrap();
        }
    }
    world
        .set_body_velocity(b, Vec3::new(0.5, -3., 0.3), Vec3::new(0.1, 0.25, -0.1))
        .unwrap();
    (world, [a, b])
}

struct Edit {
    a: BodyId,
    limit: u32,
}
impl PhysicsHooks3d for Edit {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        let child = c.shapes[0].index / 2;
        if child >= self.limit {
            c.enabled = false;
            return;
        }
        if child == 1 {
            let sign = if c.bodies[0] == self.a { 1. } else { -1. };
            c.friction = 0.75;
            c.restitution = 0.2;
            c.mass_scale.inv_mass = [0.75, 1.25];
            c.mass_scale.inv_inertia = [0.5, 1.];
            if sign < 0. {
                c.mass_scale.inv_mass.reverse();
                c.mass_scale.inv_inertia.reverse();
            }
            c.surface_motion.linear = Vec3::Z * (0.2 * sign);
            c.surface_motion.angular = Vec3::Y * (0.125 * sign);
        }
    }
}

#[test]
fn flipped_children_keep_warm_vectors_materials_and_events_in_shape_order() {
    fn run(mixed: bool) -> Vec<u32> {
        let (mut w, [a, b]) = scene(5, mixed, true);
        let hook = Edit { a, limit: 5 };
        let mut trace = Vec::new();
        for step in 0..3 {
            w.step_with_hooks(DT, &baryx_core::scheduler::InlineScheduler, &hook)
                .unwrap();
            assert!(w.events.quarantined.is_empty());
            let groups = &w.solver.prepared.topology.groups;
            assert_eq!(groups.edges.len(), 1);
            let edge = &groups.edges[0];
            assert_eq!(edge.patches, 4);
            let storage = &w.solver.w4.islands.groups[0].contacts;
            let batch = &storage.items[0];
            let extra = &w.solver.w4.extra.extra_patches[batch.data.range()];
            let cold = &w.solver.w4.extra.extra_cold[batch.data.range()];
            assert_eq!(batch.len, 1);
            assert_eq!(batch.data.first.friction.0[0], 0.25);
            assert_eq!(extra[0].friction.0[0], 0.75);
            assert_eq!(extra[1].friction.0[0], 1.);
            let edited = &cold[0];
            assert_eq!(edited.restitution.0[0], 0.2);
            assert_eq!(edited.mass_scale[0].0[0], 0.75);
            assert_eq!(edited.inertia_scale[1].0[0], 1.);
            assert!(!extra[1].scaled);
            if step == 0 {
                assert!(
                    w.events
                        .sensors
                        .iter()
                        .any(|e| e.entered && e.sensor_body == b)
                );
                assert!(
                    w.events
                        .contacts
                        .iter()
                        .any(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                );
            }
            for m in groups.members(edge) {
                let p = &w.s.contacts.pairs[m.pair];
                assert_eq!(m.flipped, mixed && m.first_patch % 2 == 1);
                let cache = &w.s.contacts.warm(p)[0];
                let patch = if m.first_patch == 0 {
                    &batch.data.first
                } else {
                    &extra[m.first_patch - 1]
                };
                let mut expected = Warm::default();
                assert!(patch.write_warm(
                    if m.first_patch == 0 {
                        &storage.arena.first_cold[0]
                    } else {
                        &cold[m.first_patch - 1]
                    },
                    0,
                    batch.h.0[0],
                    &mut expected
                ));
                assert_eq!(cache.lambda, expected.lambda);
                assert_eq!(cache.spin, expected.spin);
                let sign = if m.flipped { -1. } else { 1. };
                assert_eq!(cache.slide, expected.slide * sign);
                assert_eq!(cache.roll, expected.roll * sign);
                assert_eq!(
                    cache.ids[0],
                    w.broad.manifold(p.start).points[0].feature_id.0
                );
                if step == 0 {
                    assert!(
                        w.events
                            .contacts
                            .iter()
                            .any(|e| [e.shape_a, e.shape_b] == p.shapes
                                && [e.body_a, e.body_b] == p.bodies
                                && e.kind == ContactEventKind::Begin)
                    );
                    let hit = w.events.contacts.iter().find_map(|e| match e.kind {
                        ContactEventKind::Hit { normal_impulse, .. }
                            if [e.shape_a, e.shape_b] == p.shapes =>
                        {
                            Some(normal_impulse)
                        }
                        _ => None,
                    });
                    assert_eq!(hit.unwrap_or(0.), patch.peak.0[0]);
                }
                trace.extend(cache.lambda.map(f32::to_bits));
                trace.push(cache.spin.to_bits());
                for v in [expected.slide, expected.roll] {
                    trace.extend([v.x, v.y, v.z].map(f32::to_bits));
                }
            }
            for id in [a, b] {
                let (v, r) = w.body_velocity(id).unwrap();
                trace.extend([v.x, v.y, v.z, r.x, r.y, r.z].map(f32::to_bits));
            }
        }
        trace
    }
    assert_eq!(run(false), run(true));
}

#[test]
fn child_growth_and_shrink_repack_but_reuse_color() {
    let (mut w, [a, b]) = scene(3, true, false);
    w.set_body_velocity(b, Vec3::ZERO, Vec3::ZERO).unwrap();
    for (step, limit) in [1, 3, 1].into_iter().enumerate() {
        w.step_with_hooks(
            DT,
            &baryx_core::scheduler::InlineScheduler,
            &Edit { a, limit },
        )
        .unwrap();
        let groups = &w.solver.prepared.topology.groups;
        assert_eq!(groups.edges.len(), 1);
        assert_eq!(groups.edges[0].patches, limit as usize);
        assert!(!w.profile.reused_solver_plan);
        if step > 0 {
            assert_eq!(w.profile.reused_color_rows, 1);
        }
        let pack = &w.solver.w4;
        assert_eq!(pack.islands.groups[0].contacts.active, 1);
        assert_eq!(
            pack.islands.groups[0].contacts.items[0].data.extra_len,
            limit - 1
        );
        assert_eq!(pack.islands.contact_order.len(), limit as usize);
        for (index, &k) in pack.islands.contact_order.iter().enumerate() {
            assert_eq!(pack.reverse[k].first_patch, index);
            assert_eq!(pack.reverse[k].flipped, index == 1);
        }
    }
}

#[test]
fn twelve_children_share_one_lane_and_replay_all_patches() {
    let (mut w, _) = scene(12, true, false);
    w.step(DT).unwrap();
    let pack = &w.solver.w4;
    assert_eq!(pack.islands.groups[0].contacts.active, 1);
    assert_eq!(pack.islands.groups[0].contacts.items[0].data.extra_len, 11);
    assert_eq!(pack.reverse.len(), 12);
    for (k, slot) in pack.reverse.iter().enumerate() {
        assert_eq!(
            (slot.batch, slot.lane, slot.first_patch, slot.patch_count),
            (0, 0, k, 1)
        );
        assert!(w.s.contacts.warm(&w.s.contacts.pairs[k])[0].last_h > 0.);
    }
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    w.step(DT).unwrap();
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.restore_snapshot(&snapshot).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
}

#[cfg(feature = "std")]
#[test]
fn compound_pile_is_exact_across_widths_and_all_worker_counts() {
    fn run(mode: SimdMode, scheduler: &dyn TaskScheduler) -> Vec<[u8; 32]> {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                enable_sleeping: false,
                min_parallel_color_constraints: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(64., 0.5, 4.)).unwrap(),
            )),
        )
        .unwrap();
        for x in 0..24 {
            let mut bodies = Vec::new();
            for y in 0..6 {
                let mut d = BodyDesc3d::dynamic_at(Vec3::new(x as f32 * 2., y as f32 + 0.5, 0.));
                d.angular_velocity = Vec3::X * 0.04;
                bodies.push(w.create_body(d).unwrap());
            }
            for i in 0..(1 + x % 4) {
                bodies.reverse();
                for &body in &bodies {
                    let mut shape = ShapeDesc3d::new(Shape3d::Box(
                        Box3d::try_new(Vec3::new(0.15, 0.5, 0.4)).unwrap(),
                    ));
                    shape.local_transform.p = Vec3::X * (i as f32 - 0.5 * (x % 4) as f32) * 0.4;
                    shape.friction = 0.2 + i as f32 * 0.1;
                    if i == 2 {
                        shape.rolling_resistance = 0.02;
                    }
                    w.attach_shape(body, shape).unwrap();
                }
            }
        }
        let mut trace = Vec::new();
        for step in 0..4 {
            w.step_with_scheduler(DT, scheduler).unwrap();
            if step == 0 {
                assert_eq!(w.solver.prepared.topology.groups.edges.len(), 144);
            }
            assert!(w.events.quarantined.is_empty());
            trace.push(w.state_digest(DigestMode::ExactInternal).unwrap());
        }
        trace
    }
    let expected = run(SimdMode::Scalar4, &baryx_core::scheduler::InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(run(mode, &pool), expected, "{mode:?} workers={workers}");
        }
    }
}

#[test]
fn global_colors_split_singletons_and_keep_overflow_members_together() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: SimdMode::Scalar4,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let fixed = world
        .create_body(BodyDesc3d::kinematic_at(Vec3::ZERO))
        .unwrap();
    let mut child = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    for i in 0..16 {
        let x = Vec3::X * (i as f32 * 12.);
        let b = world
            .create_body(BodyDesc3d::dynamic_at(x + Vec3::Y))
            .unwrap();
        for k in 0..if i == 3 { 6 } else { 1 } {
            let p = Vec3::X * (k as f32 * 1.5);
            child.local_transform.p = p;
            world.attach_shape(b, child.clone()).unwrap();
            child.local_transform.p = x + p;
            world.attach_shape(fixed, child.clone()).unwrap();
        }
    }
    // This component spills into serial overflow after exhausting the colors.
    let hub = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::Z * 10.))
        .unwrap();
    for i in 0..36 {
        let x = Vec3::X * (i as f32 * 4.);
        let b = world
            .create_body(BodyDesc3d::dynamic_at(x + Vec3::Y + Vec3::Z * 10.))
            .unwrap();
        for p in [Vec3::ZERO, Vec3::X * 1.5] {
            child.local_transform.p = p;
            world.attach_shape(b, child.clone()).unwrap();
            child.local_transform.p = x + p;
            world.attach_shape(hub, child.clone()).unwrap();
        }
    }
    world.step(DT).unwrap();
    let edges = &world.solver.prepared.topology.groups.edges;
    let pack = &world.solver.w4;
    assert_eq!(edges.len(), 52);
    assert_eq!(pack.contacts.active, 52);
    assert!(!world.solver.graph.dynamic_overflow().contacts.is_empty());
    for b in &pack.contacts.items[..pack.contacts.len] {
        for &id in &b.ids[..b.len] {
            assert_eq!(edges[id].patches, 1 + b.data.extra_len as usize);
        }
        if b.data.extra_len == 5 {
            assert_eq!(b.len, 1);
        }
    }
    for &id in &world.solver.graph.dynamic_overflow().contacts {
        let members = world
            .solver
            .prepared
            .topology
            .groups
            .members(&edges[id as usize]);
        assert_eq!(members.len(), 2);
        let x = pack.reverse[members[0].pair];
        let y = pack.reverse[members[1].pair];
        assert_eq!((x.batch, x.lane), (y.batch, y.lane));
        assert_eq!((x.first_patch, y.first_patch), (0, 1));
    }
}

#[test]
fn failed_layout_restores_contacts_sensors_and_begin_on_retry() {
    for sensor in [false, true] {
        let make = || {
            let (mut w, _) = scene(3, false, sensor);
            if !sensor {
                w.reserve_rollback_capacity(4, 8, 32, 16).unwrap();
            }
            w
        };
        let mut w = make();
        let mut clean = make();
        clean.step(DT).unwrap();
        let [a, b] = clean.s.contacts.pairs[0].shapes;
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        assert!(!w.needs_step_journal(DT, None));
        let mut before = Vec::new();
        w.encode_binary_state(&mut before).unwrap();
        assert!(w.contact_impulse(a, b, 0).is_none());
        fail_next(Fault::Buffer);
        assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
        assert!(w.contact_impulse(a, b, 0).is_none());
        assert!(w.events.contacts.is_empty() && w.events.sensors.is_empty());
        assert!(w.s.sensors.prev.is_empty());
        let mut after = Vec::new();
        w.encode_binary_state(&mut after).unwrap();
        assert_eq!(after, before);
        w.step(DT).unwrap();
        assert!(
            w.events
                .contacts
                .iter()
                .any(|e| e.kind == ContactEventKind::Begin)
        );
        assert_eq!(w.events.contacts, clean.events.contacts);
        assert_eq!(w.events.sensors, clean.events.sensors);
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            clean.state_digest(DigestMode::ExactInternal).unwrap()
        );
        assert_eq!(
            w.last_determinism_log().entries(),
            clean.last_determinism_log().entries()
        );
    }
}

#[test]
fn twelve_patch_buffer_and_cold_allocation_failures_are_retryable() {
    for fault in [Fault::Cold, Fault::Buffer] {
        let (mut w, _) = scene(12, true, false);
        fail_next(fault);
        assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
        let storage = &w.solver.w4.islands.groups[0].contacts;
        assert!(storage.items.iter().all(|b| b.data.extra_len == 0));
        w.step(DT).unwrap();
        let data = &w.solver.w4.islands.groups[0].contacts.items[0].data;
        assert_eq!(data.extra_len, 11);
        let arena = &w.solver.w4.extra;
        assert_eq!(arena.extra_patches[data.range()].len(), 11);
        assert_eq!(arena.extra_cold[data.range()].len(), 11);
    }
}

fn mixed_local_world(mode: SimdMode, lanes: usize) -> World3d {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for i in 0..lanes {
        let x = Vec3::X * (5. * i as f32);
        let a = w.create_body(BodyDesc3d::dynamic_at(x)).unwrap();
        let b = w.create_body(BodyDesc3d::dynamic_at(x + Vec3::Y)).unwrap();
        for body in [a, b] {
            for side in [-1., 1.] {
                let mut child = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
                child.local_transform.p = Vec3::X * side;
                w.attach_shape(body, child).unwrap();
            }
        }
        let frame = |p| JointFrame3d {
            local_anchor_a: p,
            ..Default::default()
        };
        w.create_joint(JointDesc3d::spherical(ground, a, frame(x)))
            .unwrap();
        w.create_joint(JointDesc3d::fixed(ground, b, frame(x + Vec3::Y)))
            .unwrap();
        w.set_body_velocity(a, Vec3::ZERO, Vec3::new(0.13, 0.25, -0.08))
            .unwrap();
        w.set_body_velocity(b, -Vec3::Y, Vec3::X).unwrap();
    }
    w
}

#[test]
fn failed_full_local_batches_rebuild_once_with_mixed_joints() {
    fn check<const W: usize>(pack: &Pack<W>, failed: bool) {
        let g = &pack.islands.groups[0];
        assert_eq!(
            (g.contacts.active, g.spherical.active, g.joints.active),
            (W, W, W)
        );
        assert_eq!((g.contacts.len, g.spherical.len, g.joints.len), (1, 1, 1));
        assert_eq!(g.runs.iter().map(|r| r.count).sum::<usize>(), 3 * W);
        assert_eq!(pack.planned, !failed);
        assert_eq!(pack.islands.built, !failed);
    }
    for mode in [
        SimdMode::Scalar4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        let wide = SimdLevel::resolve(mode).lanes() == 8;
        let make = || mixed_local_world(mode, if wide { 8 } else { 4 });
        let mut w = make();
        let mut clean = make();
        clean.step(DT).unwrap();
        for failed in [true, true, false] {
            if failed {
                fail_next(Fault::Buffer);
            }
            assert_eq!(
                w.step(DT),
                if failed {
                    Err(PhysicsError::CapacityExceeded)
                } else {
                    Ok(())
                }
            );
            assert_eq!(w.solver.prepared.topology.valid, !failed);
            if wide {
                check(&w.solver.w8, failed)
            } else {
                check(&w.solver.w4, failed)
            }
        }
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            clean.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[cfg(feature = "std")]
#[test]
fn sliding_compound_reuses_one_extra_buffer_without_allocating() {
    extern crate std;
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: SimdMode::Scalar4,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
    let add = |w: &mut World3d, x: f32, count: usize| {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::X * x + Vec3::Y))
            .unwrap();
        for i in 0..count {
            let mut child = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
            child.local_transform.p = Vec3::Z * (i as f32 * 1.5);
            w.attach_shape(b, child.clone()).unwrap();
            child.local_transform.p += Vec3::X * x;
            w.attach_shape(ground, child).unwrap();
        }
    };
    add(&mut w, 0., 12);
    let mut address = None;
    let mut cold_address = None;
    for slot in 0..=32 {
        if slot > 0 {
            for i in 0..4 {
                add(&mut w, (4 * slot + i) as f32 * 2., 1);
            }
        }
        w.step(DT).unwrap();
        let storage = &mut w.solver.w4.contacts;
        let data = &storage.items[slot].data;
        assert_eq!(data.extra_len, 11);
        let hot = w.solver.w4.extra.extra_patches[data.range()].as_ptr();
        let cold = w.solver.w4.extra.extra_cold[data.range()].as_ptr();
        assert_eq!(*address.get_or_insert(hot), hot);
        assert_eq!(*cold_address.get_or_insert(cold), cold);
        assert!(w.solver.w4.extra.extra_patches.capacity() <= 22);
        assert!(w.solver.w4.extra.extra_cold.capacity() <= 22);
        let before = COUNTER.counts();
        // Isolate the layout cost of moving the compound lane from the
        // unrelated allocations needed to create bodies and new batches.
        if slot > 0 {
            for target in [slot - 1, slot] {
                let (left, right) = w.solver.w4.contacts.items.split_at_mut(slot);
                let (prev, last) = (&mut left[slot - 1], &mut right[0]);
                ::core::mem::swap(&mut prev.ids, &mut last.ids);
                ::core::mem::swap(&mut prev.len, &mut last.len);
                w.solver
                    .w4
                    .layout(&w.solver.prepared.topology.groups.edges)
                    .unwrap();
                let storage = &w.solver.w4.contacts;
                assert_eq!(storage.items[target].data.extra_len, 11);
                let span = storage.items[target].data.range();
                assert_eq!(
                    Some(w.solver.w4.extra.extra_patches[span.clone()].as_ptr()),
                    address
                );
                assert_eq!(
                    Some(w.solver.w4.extra.extra_cold[span].as_ptr()),
                    cold_address
                );
            }
        }
        if isolated {
            assert_eq!(COUNTER.counts(), before);
        }
    }
    for _ in 0..3 {
        w.step(DT).unwrap();
    }
    let before = COUNTER.counts();
    for _ in 0..4 {
        w.step(DT).unwrap();
    }
    if isolated {
        assert_eq!(COUNTER.counts(), before);
    }
}

#[test]
fn angular_surface_samples_original_anchor_under_flip() {
    struct Motion {
        y: f32,
        linear: Option<f32>,
    }
    impl PhysicsHooks3d for Motion {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.friction = 1.;
            c.surface_motion.reference_offset = Vec3::Y * self.y;
            if let Some(z) = self.linear {
                c.surface_motion.linear = Vec3::Z * z;
            } else {
                c.surface_motion.angular = Vec3::X;
            }
        }
    }
    fn run<P: WorldPos3>(
        y: f32,
        reverse: bool,
        plane: bool,
        fixed: bool,
        right: bool,
        linear: bool,
    ) -> Vec<u32> {
        let mut w = World3dCore::<P>::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 1,
                enable_sleeping: false,
                simd_mode: SimdMode::Scalar4,
                ..Default::default()
            },
        )
        .unwrap();
        let offset = if fixed && !plane {
            Vec3::X * 4.
        } else {
            Vec3::ZERO
        };
        let low = if fixed {
            BodyDesc3d::static_at(P::default().add_f32(-offset))
        } else {
            BodyDesc3d::dynamic_at(P::default())
        };
        let high = BodyDesc3d::dynamic_at(P::default().add_f32(Vec3::Y * y));
        let (a, b) = if reverse {
            let b = w.create_body(high).unwrap();
            (w.create_body(low).unwrap(), b)
        } else {
            (w.create_body(low).unwrap(), w.create_body(high).unwrap())
        };
        let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
        let mut floor = ShapeDesc3d::new(if plane {
            Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 0.5).unwrap())
        } else {
            cube.clone()
        });
        floor.local_transform.p = offset;
        let mut order = [(a, floor), (b, ShapeDesc3d::new(cube))];
        if right {
            order.reverse();
        }
        for (id, shape) in order {
            w.attach_shape(id, shape).unwrap();
        }
        w.set_body_velocity(b, -Vec3::Y * 4., Vec3::ZERO).unwrap();
        // Equal gaps give four identical weights. Preserve f32 rounding of the
        // weighted centroid and subtract the pivot before adding the local arm.
        let weight = 1. / (1. + max_f32(y - 1., 0.) * 1000.);
        let arm = (0.5 * weight) * (1. / weight);
        let speed = if fixed || right {
            y * 0.5 - arm
        } else {
            arm - y * 0.5
        };
        let hook = Motion {
            y: y * 0.5,
            linear: linear.then_some(speed),
        };
        w.step_with_hooks(DT, &baryx_core::scheduler::InlineScheduler, &hook)
            .unwrap();
        let p = &w.s.contacts.pairs[0];
        let impulse = w.contact_impulse(p.shapes[0], p.shapes[1], 0).unwrap();
        assert_ne!(
            impulse.friction.z, 0.,
            "{y} {reverse} {plane} {fixed} {right} {linear} {impulse:?}"
        );
        let mut bits = Vec::new();
        let mut record = |v: Vec3| bits.extend([v.x, v.y, v.z].map(f32::to_bits));
        record(impulse.friction);
        for id in [a, b] {
            let (v, r) = w.body_velocity(id).unwrap();
            record(v);
            record(r);
        }
        bits
    }
    for y in [0.875, 1.0078125] {
        let reference = run::<Vec3>(y, false, false, false, false, true);
        for reverse in [false, true] {
            assert_eq!(
                run::<Vec3>(y, reverse, false, false, false, false),
                reference,
                "y={y} reverse={reverse}"
            );
            for right in [false, true] {
                assert_eq!(
                    run::<Vec3>(y, reverse, true, true, right, false),
                    run::<Vec3>(y, false, true, true, right, true)
                );
                #[cfg(feature = "f64-world")]
                assert_eq!(
                    run::<DVec3>(y, reverse, false, true, right, false),
                    run::<DVec3>(y, false, false, true, right, true)
                );
            }
        }
    }
}

#[test]
fn persistent_refresh_failure_restores_warm_impulses() {
    let make = || {
        let (mut w, _) = scene(3, false, false);
        w.step(DT).unwrap();
        assert_eq!(w.profile.candidates, 3);
        w
    };
    let mut w = make();
    let mut clean = make();
    clean.step(DT).unwrap();
    assert!(clean.broad.persistent_contacts);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let pair = w.s.contacts.pairs[0];
    let [a, b] = pair.shapes;
    let impulse = w.contact_impulse(a, b, 0).unwrap();
    w.solver.w4.islands.groups[0].contacts.arena.first_cold = Vec::new();
    fail_next(Fault::Cold);
    assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    let restored = w.contact_impulse(a, b, 0).unwrap();
    assert_eq!(impulse.point_loads, restored.point_loads);
    assert_eq!(impulse.friction, restored.friction);
    w.step(DT).unwrap();
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        clean.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(w.events.contacts, clean.events.contacts);
}

#[test]
fn failed_edge_replacement_restores_islands_and_replays_end() {
    struct Skip(BodyId);
    impl PureParallelContactFilter for Skip {
        fn should_collide(
            &self,
            _: ShapeId,
            a: BodyId,
            _: u64,
            _: ShapeId,
            b: BodyId,
            _: u64,
        ) -> bool {
            ![a, b].contains(&self.0)
        }
    }
    let make = || {
        let (mut w, [a, b]) = scene(1, false, false);
        w.step(DT).unwrap();
        let mut new = Vec::new();
        for y in [0., 1.] {
            let id = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(8., y, 0.)))
                .unwrap();
            new.push(id);
            for x in [-1., 1.] {
                let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
                d.local_transform.p = Vec3::X * x;
                w.attach_shape(id, d).unwrap();
            }
        }
        (w, [a, b, new[0], new[1]])
    };
    let (mut w, [a, b, c, d]) = make();
    let (mut clean, _) = make();
    let step =
        |w: &mut World3d| w.step_with_filter(DT, &baryx_core::scheduler::InlineScheduler, &Skip(a));
    step(&mut clean).unwrap();
    fail_next(Fault::Buffer);
    assert_eq!(step(&mut w), Err(PhysicsError::CapacityExceeded));
    assert_eq!(w.islands.island_of(a.index), w.islands.island_of(b.index));
    assert_ne!(w.islands.island_of(c.index), w.islands.island_of(d.index));
    step(&mut w).unwrap();
    assert!(
        w.events
            .contacts
            .iter()
            .any(|e| e.kind == ContactEventKind::End)
    );
    assert_eq!(w.events.contacts, clean.events.contacts);
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        clean.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(w.log.entries(), clean.log.entries());
}

#[test]
fn arena_layout_accepts_more_than_u16_patches_and_retries_smaller() {
    let (mut w, _) = scene(2, false, false);
    w.step(DT).unwrap();
    let pack = &mut w.solver.w4;
    let edges = &mut w.solver.prepared.topology.groups.edges;
    for fault in [Fault::Buffer, Fault::Cold] {
        edges[0].capacity = 128;
        edges[0].patches = 128;
        fail_next(fault);
        assert_eq!(pack.layout(edges), Err(PhysicsError::CapacityExceeded));
        assert_eq!(pack.islands.groups[0].contacts.items[0].data.range(), 0..1);
        edges[0].capacity = 2;
        edges[0].patches = 2;
        pack.layout(edges).unwrap();
    }
    // Reserve the largest span once, as for a concave edge with spare columns.
    edges[0].capacity = 257 * 257;
    for count in [65_535, 65_536, 65_537, 257 * 257] {
        edges[0].patches = count;
        pack.layout(edges).unwrap();
        let storage = &mut pack.islands.groups[0].contacts;
        assert_eq!(storage.items[0].data.range(), 0..count - 1);
        let work = storage.work_in(0..1, pack.extra.slices()).next().unwrap();
        assert_eq!(work.cols.extra.len(), count - 1);
        assert_eq!(work.cols.cold.len(), count - 1);
    }
    edges[0].capacity = 1;
    assert_eq!(pack.layout(edges), Err(PhysicsError::CapacityExceeded));
    edges[0].capacity = usize::MAX;
    assert_eq!(pack.layout(edges), Err(PhysicsError::CapacityExceeded));
}

#[test]
fn arena_fault_then_smaller_step_matches_clean_world() {
    let make = || {
        let (mut w, [a, _]) = scene(12, true, false);
        w.reserve_rollback_capacity(4, 32, 32, 16).unwrap();
        (w, Edit { a, limit: 3 })
    };
    let scheduler = baryx_core::scheduler::InlineScheduler;
    let (mut clean, edit) = make();
    clean.step_with_hooks(DT, &scheduler, &edit).unwrap();
    for fault in [Fault::Buffer, Fault::Cold] {
        let (mut w, edit) = make();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        fail_next(fault);
        assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        w.step_with_hooks(DT, &scheduler, &edit).unwrap();
        assert_eq!(w.solver.w4.islands.groups[0].contacts.arena.count, 2);
        assert_eq!(w.events.contacts, clean.events.contacts);
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            clean.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[cfg(feature = "std")]
#[test]
fn local_arena_slides_across_sixteen_groups_without_allocating() {
    extern crate std;
    const GROUPS: usize = 16;
    const PATCHES: usize = 12;
    struct Slide(usize);
    impl PhysicsHooks3d for Slide {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            let child = c.shapes[0].index as usize / 2;
            c.enabled = child.is_multiple_of(PATCHES) || child / PATCHES == self.0;
        }
    }
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: SimdMode::Scalar4,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for group in 0..GROUPS {
        let x = Vec3::X * (group as f32 * 4.);
        let b = w.create_body(BodyDesc3d::dynamic_at(x + Vec3::Y)).unwrap();
        for i in 0..PATCHES {
            let mut child = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
            child.local_transform.p = Vec3::Z * (i as f32 * 1.5);
            w.attach_shape(b, child.clone()).unwrap();
            child.local_transform.p += x;
            w.attach_shape(ground, child).unwrap();
        }
        for _ in 1..MAX_ISLAND_GROUP_BODIES {
            w.create_body(BodyDesc3d::dynamic_at(x)).unwrap();
        }
    }
    let mut slide = |target| {
        w.step_with_hooks(DT, &baryx_core::scheduler::InlineScheduler, &Slide(target))
            .unwrap();
        let pack = &w.solver.w4;
        assert_eq!(pack.islands.count, GROUPS);
        for (index, g) in pack.islands.groups[..GROUPS].iter().enumerate() {
            let arena = &g.contacts.arena;
            assert_eq!(arena.start, usize::from(index > target) * (PATCHES - 1));
            assert_eq!(arena.count, usize::from(index == target) * (PATCHES - 1));
            assert_eq!(
                (arena.extra_patches.capacity(), arena.extra_cold.capacity()),
                (0, 0)
            );
        }
        let buffers = ::core::iter::once(&pack.extra).chain(&pack.fused_scratch);
        let limit = 2 * (PATCHES - 1);
        assert!(
            buffers
                .clone()
                .map(|b| b.extra_patches.capacity())
                .sum::<usize>()
                <= limit
        );
        assert!(buffers.map(|b| b.extra_cold.capacity()).sum::<usize>() <= limit);
    };
    // Warm both the reused plan and the topology-change path before measuring.
    for target in [0, 0, 1, 0] {
        slide(target);
    }
    let before = COUNTER.counts();
    for target in (0..GROUPS).chain((0..GROUPS).rev()) {
        slide(target);
    }
    if isolated {
        assert_eq!(COUNTER.counts(), before);
    }
}

#[cfg(feature = "std")]
#[test]
fn local_refresh_multi_batch_matches_widths_without_allocating() {
    extern crate std;
    fn check<const W: usize>(pack: &Pack<W>) {
        assert_eq!(pack.islands.count, 1);
        let g = &pack.islands.groups[0];
        assert!(g.contacts.len >= 3 && g.spherical.len >= 3 && g.joints.len >= 3);
        assert!(
            g.budgets
                .iter()
                .filter(|r| r.rot_epoch == r.steps && r.steps > 1)
                .count()
                >= 17
        );
    }
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let run = |mode| {
        let mut w = mixed_local_world(mode, 19);
        for _ in 0..3 {
            w.step(DT).unwrap();
        }
        let before = COUNTER.counts();
        for _ in 0..4 {
            w.step(DT).unwrap();
            if SimdLevel::resolve(mode).lanes() == 8 {
                check(&w.solver.w8);
            } else {
                check(&w.solver.w4);
            }
        }
        if isolated {
            assert_eq!(COUNTER.counts(), before);
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let expected = run(SimdMode::Scalar4);
    assert_eq!(run(SimdMode::Wide4), expected);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(run(SimdMode::Avx2), expected);
}
