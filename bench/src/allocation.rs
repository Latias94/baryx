use super::*;
use baryx::core::disjoint::CountingSystem;
/// Process-wide counters include resident worker allocations.
#[global_allocator]
pub static ALLOCATOR: CountingSystem = CountingSystem::new();

/// Exercise D7 or D8 in isolation. Other threads must be idle during the audit.
pub fn allocation_gate(lifecycle: bool, mode: SimdMode) -> bool {
    let pool = ResidentThreadPool::new(8);
    let mut valid = pool.worker_count() == 8;
    for s in [&InlineScheduler as &dyn TaskScheduler, &pool] {
        let mut w = World3d::try_with_config(
            if lifecycle {
                Vec3::ZERO
            } else {
                -Vec3::Y * 9.81
            },
            SolverConfig {
                simd_mode: mode,
                enable_sleeping: lifecycle,
                sleep_time_threshold: DT * 3.,
                ..Default::default()
            },
        )
        .unwrap();
        floor(&mut w);
        for i in 0..64 {
            let mut d = BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 2., 0.5, 0.));
            d.enable_sleep = false;
            add(&mut w, d, unit());
        }
        let groups = [1, 2, 4, 8].map(|n| (Vec3::X * (3. * n as f32), n));
        let base = Vec3::Y * 6.;
        let mut cycle = None;
        if lifecycle {
            let a = add(
                &mut w,
                BodyDesc3d::dynamic_at(Vec3::new(-3., 0.5, 0.)),
                unit(),
            )
            .0;
            let b = add(
                &mut w,
                BodyDesc3d::dynamic_at(Vec3::new(-3., 1.5, 0.)),
                unit(),
            )
            .0;
            // Keep both shape handles fixed across the entire slab transition.
            let mesh = add(
                &mut w,
                BodyDesc3d::static_at(base),
                ShapeDesc3d::new(plane_groups(&groups)),
            )
            .1;
            let mut desc = BodyDesc3d::dynamic_at(Vec3::Y * 6.);
            desc.enable_sleep = false;
            let (id, sh) = add(&mut w, desc, ball());
            cycle = Some((a, b, id, sh, mesh));
        }
        let count = w.body_count();
        w.reserve_rollback_capacity(count, count, 256, 64).unwrap();
        assert_eq!(
            w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)),
            Err(PhysicsError::CapacityExceeded)
        );
        let mut ring = RollbackRing::<World3dSnapshot>::with_capacity(16);
        let ray = Ray3d {
            origin: Vec3::Y * 3.,
            dir: -Vec3::Y,
            max_t: 10.,
        };
        let mut hits = Vec::with_capacity(count);
        let mut step = |t: usize| {
            let k = [0, 1, 2, 3, 2, 1, 0, 4, 4][t % 9];
            if let Some((a, b, id, _, _)) = cycle {
                if t.is_multiple_of(5) {
                    if t != 0 {
                        assert_eq!(w.is_body_awake(b), Some(false));
                    }
                    w.wake_body(a).unwrap();
                    assert_eq!(w.is_body_awake(b), Some(true));
                }
                w.set_body_transform(
                    id,
                    groups.get(k).map_or(base, |x| base + x.0),
                    Quat::IDENTITY,
                )
                .unwrap();
                w.set_body_linear_velocity(id, Vec3::ZERO).unwrap();
            }
            w.step_with_scheduler(DT, s).unwrap();
            assert!(w.events().quarantined.is_empty());
            if let Some((_, _, _, sh, mesh)) = cycle {
                assert_eq!(w.manifold_count(sh, mesh), groups.get(k).map_or(0, |x| x.1));
            }
            let tick = w.step_index();
            w.capture_snapshot(ring.capture_slot_for_step(tick));
            w.restore_snapshot(ring.find_step(tick).unwrap()).unwrap();
            assert!(w.cast_ray(ray, QueryFilter3d::ALL).unwrap().is_some());
            w.query_aabb(
                Aabb3::new(-Vec3::Y, Vec3::splat(2.)),
                CollisionFilter::ALL,
                &mut hits,
            )
            .unwrap();
            assert!(!hits.is_empty());
            w.overlap_point(Vec3::Y * 0.5, CollisionFilter::ALL, &mut hits)
                .unwrap();
            assert!(!hits.is_empty());
        };
        // Cover each ring slot at every phase of the 9-tick mesh and 5-tick sleep cycles.
        let warm = if lifecycle { 720 } else { 64 };
        for t in 0..warm {
            step(t);
        }
        let before = ALLOCATOR.counts();
        for t in warm..warm + 1000 {
            step(t);
        }
        let after = ALLOCATOR.counts();
        let counts = (after.0 - before.0, after.1 - before.1);
        valid &= counts == (0, 0);
        println!(
            "{} {:?} {}T ticks=1000 alloc={} realloc={}",
            if lifecycle { "d8" } else { "d7" },
            w.provenance().simd_level,
            s.worker_count(),
            counts.0,
            counts.1
        );
    }
    valid
}
