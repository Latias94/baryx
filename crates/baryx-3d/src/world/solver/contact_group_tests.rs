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
            let batch = &w.solver.w4.islands.groups[0].contacts.items[0];
            assert_eq!(batch.len, 1);
            assert_eq!(batch.data.first.friction.0[0], 0.25);
            assert_eq!(batch.data.extra[0].friction.0[0], 0.75);
            assert_eq!(batch.data.extra[1].friction.0[0], 1.);
            let edited = batch.data.extra[0].cold.as_ref().unwrap();
            assert_eq!(edited.restitution.0[0], 0.2);
            assert_eq!(edited.mass_scale[0].0[0], 0.75);
            assert_eq!(edited.inertia_scale[1].0[0], 1.);
            assert!(!batch.data.extra[1].scaled);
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
                    &batch.data.extra[m.first_patch - 1]
                };
                let mut expected = Warm::default();
                assert!(patch.write_warm(0, batch.h.0[0], &mut expected));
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
            limit as usize - 1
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
            assert_eq!(edges[id].patches, 1 + b.data.extra_len);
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
