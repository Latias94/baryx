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
        if lifecycle {
            valid &= alternating_limits(mode);
            valid &= first_promotion(mode, s);
            valid &= continuous(mode, s);
        }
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
        let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16).unwrap();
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

fn alternating_limits(mode: SimdMode) -> bool {
    let snapshots = [8, 16].map(|limit| {
        let mut w = world(Vec3::ZERO, mode);
        w.reserve_rollback_capacity(limit, limit, limit, 1).unwrap();
        add(&mut w, BodyDesc3d::default(), unit());
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        snap
    });
    let mut w = world(Vec3::ZERO, mode);
    let mut cycle = || {
        for snap in &snapshots {
            w.restore_snapshot(snap).unwrap();
        }
    };
    for _ in 0..8 {
        cycle();
    }
    let before = ALLOCATOR.counts();
    for _ in 0..128 {
        cycle();
    }
    let after = ALLOCATOR.counts();
    println!(
        "d8 alternating_limits restores=256 alloc={} realloc={}",
        after.0 - before.0,
        after.1 - before.1
    );
    before == after
}

fn first_promotion(mode: SimdMode, s: &dyn TaskScheduler) -> bool {
    let mut w = world(Vec3::ZERO, mode);
    let groups = [1, 2, 4, 8].map(|n| (Vec3::X * (3. * n as f32), n));
    let (_, mesh) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(plane_groups(&groups)),
    );
    let (id, sh) = add(&mut w, BodyDesc3d::dynamic_at(groups[0].0), ball());
    w.reserve_rollback_capacity(2, 2, 1, 1).unwrap();
    let mut place = |p, n| {
        w.set_body_transform(id, p, Quat::IDENTITY).unwrap();
        w.set_body_linear_velocity(id, Vec3::ZERO).unwrap();
        w.step_with_scheduler(DT, s).unwrap();
        w.manifold_count(sh, mesh) == n && w.events().quarantined.is_empty()
    };
    // Warm the scheduler, BVH and inline path only. Neither contact buffer
    // has held a slab at the start of the measured window.
    let mut valid = true;
    for i in 0..16 {
        // Move along the same triangle to exercise BVH refit as well as rebuild.
        valid &= place(groups[0].0 + Vec3::Y * (0.08 * (i % 2) as f32), 1);
    }
    let before = ALLOCATOR.counts();
    for &(p, n) in &groups[1..] {
        valid &= place(p, n);
    }
    let after = ALLOCATOR.counts();
    println!(
        "d8 first-promotion {}T slabs=2,4,8 alloc={} realloc={}",
        s.worker_count(),
        after.0 - before.0,
        after.1 - before.1
    );
    valid && before == after
}

// A loaded axial rail persists while seven staggered faces enter and leave
// speculative range. Only reverse the velocity at the ends of the track.
fn continuous(mode: SimdMode, s: &dyn TaskScheduler) -> bool {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for i in 0..8 {
        let n =
            Quat::from_axis_angle(Vec3::Y, i as f32 * std::f32::consts::FRAC_PI_4).rotate(Vec3::X);
        let start = if i == 0 { -3. } else { -0.7 + 0.2 * i as f32 };
        let p = n * if i == 0 { -0.5 } else { -0.515 };
        let edge = n.cross(Vec3::Y);
        let k = vertices.len() as u32;
        vertices.extend([
            p + Vec3::Y * start - edge,
            p + Vec3::Y * start + edge,
            p + Vec3::Y * 4.,
        ]);
        triangles.push([k, k + 1, k + 2]);
    }
    let mut w = world(-Vec3::X * 9.81, mode);
    let track = TriMesh3d::try_new(vertices, triangles).unwrap();
    let (_, mesh) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::TriMesh(track.into())),
    );
    let mut desc = BodyDesc3d::dynamic_at(-Vec3::Y);
    desc.linear_velocity = Vec3::Y * 1.2;
    let mut slider = ball();
    slider.friction = 0.;
    let (id, sh) = add(&mut w, desc, slider);
    w.reserve_rollback_capacity(2, 2, 1, 16).unwrap();
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(16).unwrap();
    let mut last = 0usize;
    let mut step = |t: usize| {
        if t > 0 && t.is_multiple_of(100) {
            w.set_body_linear_velocity(
                id,
                Vec3::Y * if t.is_multiple_of(200) { 1.2 } else { -1.2 },
            )
            .unwrap();
        }
        w.step_with_scheduler(DT, s).unwrap();
        assert!(w.events().quarantined.is_empty());
        assert_eq!(w.events().contacts.len(), usize::from(t == 0));
        let count = w.manifold_count(sh, mesh);
        assert!((1..=8).contains(&count));
        assert!((0..count).any(|i| {
            w.contact_impulse(sh, mesh, i)
                .is_some_and(|c| c.normal.x > 0.99 && c.load > 0.)
        }));
        let transition = if last != 0 && count != last {
            assert!(
                w.step_profile().warm_transfers > 0,
                "lost rail load at tick {t}"
            );
            (count.next_power_of_two().cmp(&last.next_power_of_two()), 1)
        } else {
            (std::cmp::Ordering::Equal, 0)
        };
        last = count;
        w.capture_snapshot(ring.capture_slot_for_step(w.step_index()));
        (count, transition)
    };
    for t in 0..400 {
        step(t);
    }
    let (mut seen, mut up, mut down) = (0u16, 0, 0);
    let mut transfers = 0;
    let before = ALLOCATOR.counts();
    for t in 400..1400 {
        let (n, (change, loaded)) = step(t);
        transfers += loaded;
        seen |= 1 << n;
        up += usize::from(change.is_gt());
        down += usize::from(change.is_lt());
    }
    let after = ALLOCATOR.counts();
    println!(
        "d8 continuous {}T ticks=1000 promotions={up} demotions={down} loaded_transfers={} alloc={} realloc={}",
        s.worker_count(),
        transfers,
        after.0 - before.0,
        after.1 - before.1
    );
    before == after && seen == 0x1fe && up >= 15 && down >= 15 && transfers >= 70
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinned_pages_and_directories_fail_atomically() {
        for (budget, available) in [(0, 0), (1, 1), (32, 17)] {
            let mut w = world(Vec3::ZERO, SimdMode::Scalar4);
            let id = w.create_body(BodyDesc3d::default()).unwrap();
            w.reserve_rollback_capacity(1, 1, 1, budget).unwrap();
            let mut pinned = Vec::new();
            for i in 0..=available {
                let mut snap = World3dSnapshot::default();
                w.capture_snapshot(&mut snap);
                pinned.push(snap);
                let before = digest(&w);
                let result = w.set_body_locked_axes(id, LockedAxes3d(1 + i % 2));
                if i == available {
                    assert_eq!(result, Err(PhysicsError::CapacityExceeded));
                    assert_eq!(digest(&w), before);
                } else {
                    result.unwrap();
                }
            }
        }
    }
    #[test]
    fn live_shape_and_tight_pair_limits_are_hard() {
        let mut w = world(Vec3::ZERO, SimdMode::Scalar4);
        w.reserve_rollback_capacity(2, 2, 0, 4).unwrap();
        floor(&mut w);
        let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), unit());
        let before = digest(&w);
        assert_eq!(
            w.attach_shape(id, ball()),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
        assert_eq!(before, digest(&w));
    }
}
