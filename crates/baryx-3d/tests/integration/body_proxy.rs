use baryx_3d::*;

#[test]
fn awake_teleport_and_aborted_edit_need_no_shared_shape_writes() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    for x in [0., 1.] {
        w.attach_shape(a, cuboid(Vec3::splat(0.2), Vec3::X * x))
            .unwrap();
    }
    w.reserve_rollback_capacity(1, 2, 2, 0).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let result = w.try_core_transaction(&mut World3dCoreCheckpoint::default(), |w| {
        w.set_body_transform(a, Vec3::Y, Quat::IDENTITY)?;
        w.sync_queries()?;
        Err::<(), _>(PhysicsError::InvalidParameter)
    });
    assert_eq!(result, Err(PhysicsError::InvalidParameter));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    w.validate_invariants().unwrap();
    w.set_body_transform(a, Vec3::X, Quat::IDENTITY).unwrap();
    w.validate_invariants().unwrap();
    w.restore_snapshot(&snap).unwrap();
    w.validate_invariants().unwrap();
}

#[test]
fn cross_page_attach_only_splits_the_new_child_page() {
    for (parked, wake) in [(false, false), (true, false), (false, true)] {
        let mut w = World3d::new();
        let mut desc = BodyDesc3d::dynamic_at(Vec3::ZERO);
        desc.start_asleep = parked;
        let a = w.create_body(desc).unwrap();
        let filler = w.create_body(BodyDesc3d::static_at(Vec3::Y * 10.)).unwrap();
        let fixture = |x| cuboid(Vec3::splat(0.2), Vec3::X * x);
        assert_eq!(w.attach_shape(a, fixture(0.)).unwrap().index, 0);
        for i in 1..256 {
            w.attach_shape(filler, fixture(i as f32)).unwrap();
        }
        if wake {
            w.set_body_sleeping(a, true).unwrap();
        }
        w.reserve_rollback_capacity(2, 257, 4, 1).unwrap();
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        if wake {
            // Waking also changes the layer of the existing child on page 0.
            let before = w.state_digest(DigestMode::ExactInternal).unwrap();
            let result = w.try_core_transaction(&mut World3dCoreCheckpoint::default(), |w| {
                w.attach_shape(a, fixture(1.))
            });
            assert_eq!(result, Err(PhysicsError::CapacityExceeded));
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
            assert_eq!(w.is_body_awake(a), Some(false));
            w.validate_invariants().unwrap();
            w.reserve_rollback_capacity(2, 257, 4, 2).unwrap();
            w.capture_snapshot(&mut snap);
        }
        let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        let result = w.try_core_transaction(&mut World3dCoreCheckpoint::default(), |w| {
            assert_eq!(w.attach_shape(a, fixture(1.))?.index, 256);
            assert_eq!(w.is_body_awake(a), Some(!parked));
            w.sync_queries()?;
            w.validate_invariants()?;
            Err::<(), _>(PhysicsError::InvalidParameter)
        });
        assert_eq!(
            result,
            Err(PhysicsError::InvalidParameter),
            "parked={parked} wake={wake}"
        );
        w.validate_invariants().unwrap();
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
        assert_eq!(w.attach_shape(a, fixture(1.)).unwrap().index, 256);
        w.validate_invariants().unwrap();
        w.restore_snapshot(&snap).unwrap();
        w.validate_invariants().unwrap();
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn cancelling_offsets_keep_live_and_frozen_aabbs_exact() {
    for sign in [-1., 1.] {
        let mut w = World3dF64::new();
        let offset = sign * 1_000_000.;
        let body = w
            .create_body(BodyDesc3d::kinematic_at(DVec3::new(offset, 0., 0.)))
            .unwrap();
        let fixture = |x| cuboid(Vec3::splat(0.1), Vec3::X * x);
        let near = w.attach_shape(body, fixture(-offset as f32)).unwrap();
        w.attach_shape(body, fixture(-offset as f32 + 1.)).unwrap();
        let pending = w.capture_query_snapshot();
        for sync in [false, true] {
            if sync {
                w.sync_queries().unwrap();
            }
            let frozen = w.capture_query_snapshot();
            for (x, expected) in [(0.099, vec![near]), (0.12, vec![]), (-0.12, vec![])] {
                let p = Vec3::X * x;
                let area = Aabb3::new(p, p);
                let mut hits = Vec::new();
                w.query_aabb(area, QueryFilter3d::ALL, &mut hits).unwrap();
                assert_eq!(hits, expected);
                for snapshot in [&pending, &frozen] {
                    snapshot
                        .query_aabb(area, QueryFilter3d::ALL, &mut hits)
                        .unwrap();
                    assert_eq!(hits, expected);
                }
            }
        }
    }
}

fn cuboid(half: Vec3, offset: Vec3) -> ShapeDesc3d {
    let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
    d.local_transform.p = offset;
    d
}

fn pile(mode: SimdMode, scheduler: &dyn TaskScheduler) -> [u8; 32] {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 10.,
        SolverConfig {
            simd_mode: mode,
            min_parallel_color_constraints: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    w.attach_shape(floor, cuboid(Vec3::new(10., 0.5, 10.), Vec3::ZERO))
        .unwrap();
    for i in 0..72 {
        let p = Vec3::new(
            (i % 4) as f32 * 1.19,
            0.2 + (i / 16) as f32 * 0.412,
            (i / 4 % 4) as f32 * 0.41,
        );
        let mut desc = BodyDesc3d::dynamic_at(p);
        desc.angular_velocity = Vec3::new(0.5, 0.7, 0.1) * (1. + (i % 3) as f32);
        let b = w.create_body(desc).unwrap();
        for j in 0..if i < 64 { 3 } else { 1 } {
            w.attach_shape(
                b,
                cuboid(Vec3::splat(0.2), Vec3::X * ((j as f32 - 1.) * 0.4)),
            )
            .unwrap();
        }
    }
    for _ in 0..6 {
        w.step_with_scheduler(1. / 60., scheduler).unwrap();
    }
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

// Frozen under canonical body-pair solver grouping + aggregate body broadphase
// (must stay bit-identical across Scalar4/Wide4/Avx2 and 1..=16 workers).
const BASELINE: [u8; 32] = [
    184, 54, 248, 255, 242, 104, 105, 254, 27, 231, 163, 16, 48, 186, 216, 198, 255, 80, 133, 228,
    34, 239, 229, 63, 188, 200, 166, 155, 231, 87, 49, 222,
];
#[test]
fn compound_pile_matches_per_shape_baseline() {
    assert_eq!(pile(SimdMode::Scalar4, &InlineScheduler), BASELINE);
}
#[cfg(feature = "std")]
macro_rules! workers {
    ($($name:ident: $range:expr),*) => {$(
        #[test]
        fn $name() {
            for n in $range {
                let pool = ResidentThreadPool::new(n);
                for mode in [SimdMode::Scalar4, SimdMode::Wide4, #[cfg(target_arch="x86_64")] SimdMode::Avx2] {
                    assert_eq!(pile(mode, &pool), BASELINE, "{mode:?} {n}");
                }
            }
        }
    )*};
}
#[cfg(feature = "std")]
workers!(worker_parity_1_4: 1..=4, worker_parity_5_8: 5..=8, worker_parity_9_12: 9..=12, worker_parity_13_16: 13..=16);

// All boxes are axis aligned and separated along X. Check each location
// independently as well as the full result set before and after publication.
fn check_queries(w: &mut World3d, expected: &[(i32, ShapeId)]) {
    let filter = QueryFilter3d::ALL;
    let sphere = Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap());
    let mut ids = expected.iter().map(|x| x.1).collect::<Vec<_>>();
    ids.sort_unstable();
    for publish in [false, true] {
        if publish {
            w.sync_queries().unwrap();
        }
        w.validate_invariants().unwrap();
        let snapshot = w.capture_query_snapshot();
        let area = Aabb3::new(Vec3::splat(-10.), Vec3::splat(10.));
        let mut hits = Vec::new();
        w.query_aabb(area, filter, &mut hits).unwrap();
        assert_eq!(hits, ids);
        snapshot.query_aabb(area, filter, &mut hits).unwrap();
        assert_eq!(hits, ids);
        for x in 0..4 {
            let want = expected.iter().find(|e| e.0 == x).map(|e| e.1);
            let origin = Vec3::new(x as f32, 1., 0.);
            let ray = Ray3d {
                origin,
                dir: -Vec3::Y,
                max_t: 2.,
            };
            let start = Transform3 {
                p: origin,
                q: Quat::IDENTITY,
            };
            let delta = -Vec3::Y * 2.;
            let live = w.cast_ray(ray, filter).unwrap();
            assert_eq!(live.map(|h| h.shape_id), want);
            let key = |h: WorldRayHit3d| (h.shape_id, h.t.to_bits());
            assert_eq!(
                snapshot.cast_ray(ray, filter).unwrap().map(key),
                live.map(key)
            );
            let sweep = w.cast_shape(&sphere, start, delta, filter).unwrap();
            assert_eq!(sweep.map(|h| h.shape), want);
            assert_eq!(
                snapshot.cast_shape(&sphere, start, delta, filter).unwrap(),
                sweep
            );
            if let (Some(ray), Some(sweep)) = (live, sweep) {
                assert!((ray.t - 0.8).abs() < 1e-6);
                assert!((sweep.fraction - 0.35).abs() < 0.002);
            }
        }
    }
}

#[test]
fn edits_pending_and_frozen_queries_follow_live_generations() {
    let mut w = World3d::new();
    let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let fixture = |x: f32| cuboid(Vec3::splat(0.2), Vec3::X * x);
    check_queries(&mut w, &[]);
    let first = w.attach_shape(body, fixture(0.)).unwrap();
    check_queries(&mut w, &[(0, first)]);
    let handle = w
        .attach_mutable_compound(body, &MutableCompoundShape3d::new())
        .unwrap();
    let child = w.add_compound_child(handle, fixture(1.)).unwrap();
    let second = w.compound_child_shape_id(handle, child).unwrap();
    check_queries(&mut w, &[(0, first), (1, second)]);
    let third = w.attach_shape(body, fixture(2.)).unwrap();
    let frozen = w.capture_query_snapshot();
    let three = [(0, first), (1, second), (2, third)];
    check_queries(&mut w, &three);
    w.set_body_sleeping(body, true).unwrap();
    check_queries(&mut w, &three);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.set_body_sleeping(body, false).unwrap();
    check_queries(&mut w, &three);
    for ty in [BodyType::Static, BodyType::Kinematic, BodyType::Dynamic] {
        w.set_body_type(body, ty).unwrap();
        check_queries(&mut w, &three);
    }
    w.set_body_enabled(body, false).unwrap();
    check_queries(&mut w, &[]);
    w.set_body_enabled(body, true).unwrap();
    check_queries(&mut w, &three);
    w.remove_compound_child(handle, child).unwrap();
    check_queries(&mut w, &[(0, first), (2, third)]);
    w.detach_shape(third).unwrap();
    check_queries(&mut w, &[(0, first)]);
    w.detach_shape(first).unwrap();
    check_queries(&mut w, &[]);
    let recycled = w.attach_shape(body, fixture(3.)).unwrap();
    assert!(
        three
            .iter()
            .any(|&(_, id)| id.index == recycled.index && id != recycled)
    );
    check_queries(&mut w, &[(3, recycled)]);
    let mut hits = Vec::new();
    frozen
        .query_aabb(
            Aabb3::new(Vec3::splat(-5.), Vec3::splat(5.)),
            QueryFilter3d::ALL,
            &mut hits,
        )
        .unwrap();
    assert_eq!(hits, [first, second, third]);
    w.restore_snapshot(&snap).unwrap();
    check_queries(&mut w, &three);
}

#[test]
fn rotating_l_hits_a_thin_wall_between_clear_endpoints() {
    for angle in [std::f32::consts::PI, std::f32::consts::TAU] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let wall = w.create_body(BodyDesc3d::static_at(Vec3::Y * 0.9)).unwrap();
        w.attach_shape(wall, cuboid(Vec3::new(2., 0.005, 0.5), Vec3::ZERO))
            .unwrap();
        let rotor = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let arm = cuboid(Vec3::new(0.5, 0.05, 0.05), Vec3::X * 0.5);
        for a in [0., angle] {
            let q = Quat::from_axis_angle(Vec3::Z, a);
            assert!(
                arm.shape
                    .compute_aabb(Transform3 {
                        q,
                        p: q.rotate(arm.local_transform.p)
                    })
                    .max
                    .y
                    + 0.02
                    < 0.895
            );
        }
        w.attach_shape(rotor, arm).unwrap();
        w.attach_shape(rotor, cuboid(Vec3::new(0.05, 0.15, 0.05), Vec3::Y * 0.15))
            .unwrap();
        w.set_body_mass_properties(rotor, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();
        w.set_body_bullet(rotor, true).unwrap();
        let dt = 0.1;
        w.set_body_velocity(rotor, Vec3::Y * 0.2, Vec3::Z * (angle / dt))
            .unwrap();
        w.step(dt).unwrap();
        let pose = w.body_transform(rotor).unwrap();
        let tip = pose.p + pose.q.rotate(Vec3::X);
        assert!(
            tip.x > 0.3 && tip.y > 0.75 && tip.y < 0.9,
            "{angle} {tip:?}"
        );
        w.validate_invariants().unwrap();
    }
}
