use super::*;

fn compound_body(w: &mut World3d, n: usize) -> BodyId {
    let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    for i in 0..n {
        w.attach_shape(a, cube(i as f32)).unwrap();
    }
    a
}

#[test]
fn aborted_runtime_teardown_repairs_shared_and_partially_split_roots() {
    for sleeping in [false, true] {
        for split in [false, true] {
            let mut w = World3d::new();
            let body = compound_body(&mut w, 3);
            if sleeping {
                w.set_body_sleeping(body, true).unwrap();
            }
            w.reserve_rollback_capacity(1, 3, 1, usize::from(split))
                .unwrap();
            w.sync_queries().unwrap();
            let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
            let result = w.try_core_transaction(&mut World3dCoreCheckpoint::default(), |w| {
                let sim = *w.s.sim(w.s.slot(body)?);
                if split {
                    w.shape_mut(sim.head.unwrap())?;
                }
                w.unlink_moving(&sim)?;
                Err::<(), _>(PhysicsError::InvalidParameter)
            });
            assert_eq!(result, Err(PhysicsError::InvalidParameter));
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
            w.validate_invariants().unwrap();
        }
    }
}

#[test]
fn failed_slab_reservation_preserves_the_live_publication() {
    let mut target = World3d::new();
    let body = compound_body(&mut target, 17);
    target.set_body_sleeping(body, true).unwrap();
    let mut snap = World3dSnapshot::default();
    target.capture_snapshot(&mut snap);
    let mut w = World3d::new();
    let old = compound_body(&mut w, 2);
    w.sync_queries().unwrap();
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.layers.aggregates.fail_reserve = Some(old.index);
    assert_eq!(
        w.restore_snapshot(&snap),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    w.query_view().unwrap();
    w.validate_invariants().unwrap();
    w.layers.aggregates.fail_reserve = None;
    w.restore_snapshot(&snap).unwrap();
    w.validate_invariants().unwrap();
}

#[test]
fn parked_sensor_pair_consumes_one_slot_and_cannot_propagate_wake() {
    let mut w = World3d::new();
    let mut add = |x, sleeping, sensor| {
        let mut d = BodyDesc3d::dynamic_at(Vec3::X * x);
        d.start_asleep = sleeping;
        let body = w.create_body(d).unwrap();
        let mut sh = cube(0.);
        sh.is_sensor = sensor;
        w.attach_shape(body, sh).unwrap();
        body
    };
    let sleeper = add(0., true, false);
    let sensor = add(0.35, true, true);
    add(-0.35, false, false);
    w.reserve_rollback_capacity(3, 3, 2, 2).unwrap();
    w.sync_queries().unwrap();
    assert_eq!(w.broad.parked_sensors.len(), 1);
    detect(&mut w);
    assert_eq!(w.broad.candidates.len(), 2);
    assert_eq!(w.is_body_awake(sleeper), Some(true));
    assert_eq!(w.is_body_awake(sensor), Some(false));
    w.validate_invariants().unwrap();
}

#[test]
fn waking_a_solid_does_not_wake_its_sensors_physical_neighbor() {
    let mut w = World3d::new();
    let [sleeper, neighbor] = [0., 2.35].map(|x| {
        let mut d = BodyDesc3d::dynamic_at(Vec3::X * x);
        d.start_asleep = true;
        let body = w.create_body(d).unwrap();
        w.attach_shape(body, cube(0.)).unwrap();
        body
    });
    let mut sensor = cube(2.);
    sensor.is_sensor = true;
    w.attach_shape(sleeper, sensor).unwrap();
    let visitor = w
        .create_body(BodyDesc3d::dynamic_at(-Vec3::X * 0.35))
        .unwrap();
    w.attach_shape(visitor, cube(0.)).unwrap();
    w.reserve_rollback_capacity(3, 4, 2, 2).unwrap();
    w.sync_queries().unwrap();
    assert_eq!(w.broad.parked_sensors.len(), 1);
    detect(&mut w);
    assert_eq!(w.broad.candidates.len(), 2);
    assert_eq!(w.is_body_awake(sleeper), Some(true));
    assert_eq!(w.is_body_awake(neighbor), Some(false));
    w.validate_invariants().unwrap();
}

#[test]
fn sleeping_restore_queues_a_large_compound_only_once() {
    let mut w = World3d::new();
    let body = compound_body(&mut w, 64);
    w.reserve_rollback_capacity(1, 64, 2, 4).unwrap();
    w.set_body_sleeping(body, true).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let capacity = w.broad.members.capacity();
    #[cfg(feature = "std")]
    let isolated = {
        extern crate std;
        std::env::args().any(|arg| arg == "--exact")
    };
    for _round in 0..8 {
        w.wake_body(body).unwrap();
        #[cfg(feature = "std")]
        let before = COUNTER.counts();
        w.restore_snapshot(&snap).unwrap();
        #[cfg(feature = "std")]
        if isolated && _round >= 4 {
            assert_eq!(COUNTER.counts(), before);
        }
        assert_eq!(w.broad.members.capacity(), capacity);
        assert!(w.broad.members.len() <= w.body_count());
        w.validate_invariants().unwrap();
    }
}

#[cfg(feature = "std")]
#[test]
fn moving_sensors_never_collect_their_own_compound() {
    extern crate std;
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    for _ in 0..16 {
        let mut d = cube(0.);
        d.is_sensor = true;
        w.attach_shape(a, d).unwrap();
    }
    w.set_body_linear_velocity(a, Vec3::X * 80.).unwrap();
    w.reserve_rollback_capacity(1, 16, 2, 4).unwrap();
    let capacity = w.broad.ccd.sensor_scratch().3;
    let mut run = || {
        w.step(DT).unwrap();
        assert_eq!(w.broad.ccd.sensor_scratch(), (16, 1, 0, capacity));
        assert!(w.events.sensors.is_empty());
    };
    for _ in 0..4 {
        run();
    }
    let before = COUNTER.counts();
    for _ in 0..4 {
        run();
    }
    if isolated {
        assert_eq!(COUNTER.counts(), before);
    }
}

#[test]
fn slab_tail_must_be_canonical_even_after_a_sentinel() {
    let mut w = World3d::new();
    let body = compound_body(&mut w, 2).index as usize;
    let original = w.layers.aggregates.bodies[body][0];
    for corruption in 0..7 {
        let mut slab = original;
        match corruption {
            0 => slab.ids[3] = 0,
            1..=3 => slab.lo[corruption - 1][3] = 0.,
            _ => slab.hi[corruption - 4][3] = 0.,
        }
        w.layers.aggregates.bodies[body][0] = slab;
        assert!(w.validate_invariants().is_err());
    }
}

#[test]
fn unused_aggregate_slots_cannot_hide_live_slabs() {
    let mut w = World3d::new();
    compound_body(&mut w, 2);
    w.layers.aggregates.bodies.push(alloc::vec![Slab::EMPTY]);
    assert!(w.validate_invariants().is_err());
}

#[test]
fn slab_mask_excludes_sentinels_with_overlapping_bounds() {
    let mut slab = Slab::EMPTY;
    let area = Aabb3::new(Vec3::ZERO, Vec3::ONE);
    slab.put(0, 12, area);
    slab.put(3, u32::MAX, area);
    assert_eq!(slab.mask(baryx_foundation::simd::Scalar4Token, area), 1);
}

const DT: f32 = 1. / 60.;
fn cuboid(half: Vec3, p: Vec3) -> ShapeDesc3d {
    let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
    d.local_transform.p = p;
    d
}
fn cube(x: f32) -> ShapeDesc3d {
    cuboid(Vec3::splat(0.2), Vec3::X * x)
}
fn detect(w: &mut World3d) {
    w.detect(DT, &InlineScheduler, &AllowAllContactFilter, None)
        .unwrap();
}

#[test]
fn excluded_roots_skip_child_expansion_and_resume_in_key_order() {
    let mut world = World3d::new();
    let left = compound_body(&mut world, 6);
    let right = compound_body(&mut world, 6);
    detect(&mut world);
    let keys = world.broad.candidates.clone();
    assert_eq!(keys.len(), 6);
    assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
    world.ignore_body_pair(left, right).unwrap();
    detect(&mut world);
    assert!(world.broad.candidates.is_empty());
    world.remove_ignored_body_pair(left, right).unwrap();
    detect(&mut world);
    assert_eq!(world.broad.candidates, keys);
    world.broad.suppressed.push(sorted(left, right));
    world.refine_roots(0, &InlineScheduler).unwrap();
    assert!(world.broad.candidates.is_empty());
}

#[test]
fn contained_l_rotation_refines_the_unmoved_root_on_the_first_touching_tick() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            speculative_distance: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let tip = w
        .attach_shape(a, cuboid(Vec3::new(1., 0.1, 0.1), Vec3::X))
        .unwrap();
    w.attach_shape(a, cuboid(Vec3::new(0.1, 0.5, 0.1), Vec3::Y * 0.5))
        .unwrap();
    let b = w
        .create_body(BodyDesc3d::static_at(Vec3::new(1.9, 0.13, 0.)))
        .unwrap();
    let wall = w
        .attach_shape(b, cuboid(Vec3::new(0.05, 0.01, 0.5), Vec3::ZERO))
        .unwrap();
    detect(&mut w);
    assert_eq!(w.broad.table.len(), 1);
    let p = w.proxies_by_shape[tip.index as usize].unwrap();
    let fat = w.layers.awake.proxy(p).unwrap().fat_aabb;
    let slot = w.s.slot(a).unwrap();
    for tick in 1..=3 {
        // Use the exact integrated pose without teleport invalidation or CCD.
        w.sim_mut(slot).rotation = Quat::from_axis_angle(Vec3::Z, 0.004 * tick as f32);
        let sim = *w.s.sim(slot);
        assert!(
            !w.refit_moving(&sim, ProxyOwner::Awake, Vec3::ZERO, false)
                .unwrap()
        );
        assert_eq!(w.layers.awake.proxy(p).unwrap().fat_aabb, fat);
        assert!(!w.layers.awake.has_pending());
        detect(&mut w);
        assert_eq!(
            w.broad
                .candidates
                .contains(&PairKey::new(tip.index, wall.index)),
            tick == 3
        );
        assert_eq!(w.manifold_count(tip, wall) > 0, tick == 3);
    }
}

#[test]
fn root_masks_are_unions_and_child_filters_still_apply() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.3))
        .unwrap();
    let mut attach = |body, group| {
        let mut d = cube(0.);
        d.filter = CollisionFilter::new(group, group);
        w.attach_shape(body, d).unwrap()
    };
    let yes = attach(a, 2);
    let no = attach(a, 1);
    let against = attach(b, 2);
    detect(&mut w);
    let root = w
        .layers
        .awake
        .proxy(w.proxies_by_shape[no.index as usize].unwrap())
        .unwrap();
    assert_eq!(root.filter, CollisionFilter::new(3, 3));
    assert_eq!(w.broad.candidates, [PairKey::new(yes.index, against.index)]);
    assert_eq!(w.manifold_count(no, against), 0);
    assert!(w.manifold_count(yes, against) > 0);
}

#[test]
fn multiple_slabs_match_brute_force_tight_shapes_and_bounded_retry() {
    let mut w = World3d::new();
    let mut groups = [Vec::new(), Vec::new()];
    for (i, group) in groups.iter_mut().enumerate() {
        let body = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::Y * (i as f32 * 0.3)))
            .unwrap();
        for j in 0..11 {
            let mut d = cube(j as f32 * 0.37);
            d.filter = CollisionFilter::new(1 << (j % 3), 0b101);
            group.push(w.attach_shape(body, d).unwrap());
        }
    }
    let mut expected = Vec::new();
    for &x in &groups[0] {
        for &y in &groups[1] {
            let (a, b) = (w.s.shape(x).unwrap(), w.s.shape(y).unwrap());
            if a.data().filter.matches(b.data().filter) && w.s.bounds(a).intersects(w.s.bounds(b)) {
                expected.push(PairKey::new(x.index, y.index));
            }
        }
    }
    expected.sort_unstable();
    detect(&mut w);
    assert_eq!(w.broad.table.len(), 1);
    assert_eq!(w.broad.candidates, expected);
    w.validate_invariants().unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.restore_snapshot(&snap).unwrap();
    w.reserve_rollback_capacity(2, 22, expected.len() - 1, 2)
        .unwrap();
    assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
    w.validate_invariants().unwrap();
}

#[cfg(feature = "std")]
#[test]
fn two_thousand_three_box_bodies_publish_two_thousand_roots() {
    let mut w = World3d::new();
    let mut compound = MutableCompoundShape3d::new();
    for x in [-0.4, 0., 0.4] {
        let d = cube(x);
        compound.add_child(d.shape, d.local_transform, 1.).unwrap();
    }
    for i in 0..2000 {
        let body = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                (i % 50) as f32 * 2.,
                (i / 50) as f32,
                0.,
            )))
            .unwrap();
        w.attach_mutable_compound(body, &compound).unwrap();
    }
    w.step_with_scheduler(DT, &ResidentThreadPool::new(8))
        .unwrap();
    assert_eq!(w.s.ids.shape.live_count(), 6000);
    assert_eq!(w.layers.awake.active_count(), 2000);
    assert_eq!(w.layers.awake.committed().leaf_count(), 2000);
    assert_eq!(w.layers.aggregates.count(), 2000);

    w.validate_invariants().unwrap();
}

#[cfg(feature = "std")]
#[test]
fn rollback_rebuilds_lanes_and_warm_restore_step_and_ray_are_allocation_free() {
    extern crate std;
    let isolated = std::env::args().any(|arg| arg == "--exact");
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let first = w.attach_shape(a, cube(0.)).unwrap();
    w.attach_shape(a, cube(1.)).unwrap();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.4))
        .unwrap();
    w.attach_shape(floor, cube(0.)).unwrap();
    w.reserve_rollback_capacity(4, 8, 16, 4).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut decoded = World3d::new();
    decoded.decode_binary_state(&bytes).unwrap();
    decoded.validate_invariants().unwrap();
    let mut roundtrip = Vec::new();
    decoded.encode_binary_state(&mut roundtrip).unwrap();
    assert_eq!(bytes, roundtrip);
    let result = w.try_core_transaction(&mut World3dCoreCheckpoint::default(), |w| {
        w.detach_shape(first)?;
        w.sync_queries()?;
        Err::<(), _>(BAD)
    });
    assert_eq!(result, Err(BAD));
    w.validate_invariants().unwrap();
    assert_eq!(digest, w.state_digest(DigestMode::ExactInternal).unwrap());
    let ray = Ray3d {
        origin: Vec3::Y,
        dir: -Vec3::Y,
        max_t: 2.,
    };
    let mut run = || {
        w.capture_snapshot(&mut snap);
        w.step(DT).unwrap();
        assert_eq!(
            w.cast_ray(ray, QueryFilter3d::ALL)
                .unwrap()
                .unwrap()
                .shape_id,
            first
        );
        w.restore_snapshot(&snap).unwrap();
    };
    for _ in 0..8 {
        run();
    }
    let before = COUNTER.counts();
    for _ in 0..4 {
        run();
    }
    if isolated {
        assert_eq!(COUNTER.counts(), before);
    }
    assert_eq!(digest, w.state_digest(DigestMode::ExactInternal).unwrap());
}

#[test]
fn empty_siblings_and_planes_never_expand_finite_roots() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let empty = Shape3d::Empty(EmptyShape3d::try_new(Vec3::ZERO).unwrap());
    let one = w.attach_shape(a, cube(0.)).unwrap();
    let two = w.attach_shape(a, ShapeDesc3d::new(empty.clone())).unwrap();
    w.sync_queries().unwrap();
    assert_eq!(w.layers.awake.committed().leaves()[0].leaf_id, one.index);
    assert!(!w.layers.aggregates.any());
    w.replace_shape(two, cube(1.).shape).unwrap();
    w.validate_invariants().unwrap();
    assert!(w.layers.aggregates.has(a.index));
    w.replace_shape(two, empty).unwrap();
    w.validate_invariants().unwrap();
    assert!(!w.layers.aggregates.any());
    let level = w.create_body(BodyDesc3d::static_at(-Vec3::Y * 5.)).unwrap();
    for x in [-100., 100.] {
        w.attach_shape(level, cube(x)).unwrap();
    }
    w.attach_shape(
        level,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
        )),
    )
    .unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.layers.static_tree.active_count(), 2);
    assert_eq!(w.layers.awake.active_count(), 1);
    w.validate_invariants().unwrap();
}

#[cfg(feature = "std")]
#[test]
fn parallel_root_expansion_matches_canonical_child_pairs_on_each_tick() {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            min_parallel_color_constraints: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let pool = ResidentThreadPool::new(4);
    let mut ids = Vec::new();
    for i in 0..96 {
        let p = Vec3::new((i % 12) as f32 * 1.15, (i / 12) as f32 * 0.395, 0.);
        let body = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
        for x in [-0.4, 0., 0.4] {
            ids.push(w.attach_shape(body, cube(x)).unwrap());
        }
        w.set_body_angular_velocity(body, Vec3::Z * (i % 5) as f32)
            .unwrap();
    }
    for _ in 0..4 {
        let mut expected = Vec::new();
        let shapes: Vec<_> = ids
            .iter()
            .map(|&id| {
                let sh = w.s.shape(id).unwrap();
                (id.index, sh.owner, w.s.bounds(sh))
            })
            .collect();
        for (i, &(x, a, ax)) in shapes.iter().enumerate() {
            for &(y, b, ay) in &shapes[..i] {
                if a != b && ax.intersects(ay) {
                    expected.push(PairKey::new(x, y));
                }
            }
        }
        expected.sort_unstable();
        w.detect(DT, &pool, &AllowAllContactFilter, None).unwrap();
        assert!(w.broad.keys.len() >= 256);
        assert_eq!(w.broad.candidates, expected);
        w.step_with_scheduler(DT, &pool).unwrap();
    }
}
