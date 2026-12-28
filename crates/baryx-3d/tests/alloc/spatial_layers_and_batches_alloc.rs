//! Publication, ingestion and streaming contracts.
use baryx_3d::*;
use std::sync::Arc;
const DT: f32 = 1. / 60.;
const ALL: QueryFilter3d = QueryFilter3d::ALL;
fn ball() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap()))
}
fn add(w: &mut World3d, d: BodyDesc3d, shape: ShapeDesc3d) -> (BodyId, ShapeId) {
    let b = w.create_body(d).unwrap();
    (b, w.attach_shape(b, shape).unwrap())
}
fn zero() -> World3d {
    World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap()
}
fn ray() -> Ray3d {
    Ray3d {
        origin: -Vec3::X * 4.,
        dir: Vec3::X,
        max_t: 30.,
    }
}
fn steady(mut f: impl FnMut()) {
    for _ in 0..5 {
        f();
    }

    let before = crate::ALLOC.counts();
    for _ in 0..4 {
        f();
    }
    let after = crate::ALLOC.counts();
    assert_eq!(before, after);
}
#[test]
fn g14_static_layer_survives_sleep_wake_and_sparse_restore() {
    crate::measure();
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            sleep_time_threshold: DT * 0.5,
            ..Default::default()
        },
    )
    .unwrap();
    let fixtures = [ball()];
    let items: Vec<_> = (0..50500)
        .map(|i| BodyBatchItem3d {
            body: if i < 50000 {
                BodyDesc3d::static_at(Vec3::new((i % 250) as f32 * 2., 10., (i / 250) as f32 * 2.))
            } else {
                BodyDesc3d::dynamic_at(Vec3::Z * ((i - 50000) as f32 * 2.))
            },
            shapes: &fixtures,
            enabled: true,
        })
        .collect();
    let mut ids = Vec::new();
    w.create_bodies_batch(&items, &mut ids).unwrap();
    w.sync_queries().unwrap();
    let builds = w.static_tree_rebuilds();
    assert!(builds > 0);
    w.reserve_rollback_capacity(50500, 50500, 1024, 512)
        .unwrap();
    let mut snap = World3dSnapshot::default();
    steady(|| {
        w.capture_snapshot(&mut snap);
        w.step(DT).unwrap();
        assert!(
            ids[50000..]
                .iter()
                .all(|&b| w.is_body_awake(b) == Some(false))
        );
        assert_eq!(w.cast_ray(ray(), ALL).unwrap().unwrap().body_id, ids[50000]);
        for &b in &ids[50000..] {
            w.wake_body(b).unwrap();
        }
        w.sync_queries().unwrap();
        w.restore_snapshot(&snap).unwrap();
        assert!(
            ids[50000..]
                .iter()
                .all(|&b| w.is_body_awake(b) == Some(true))
        );
        assert_eq!(w.static_tree_rebuilds(), builds);
    });
    w.step(DT).unwrap();
    w.capture_snapshot(&mut snap);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.set_body_type(ids[50000], BodyType::Static).unwrap();
    w.set_body_type(ids[49999], BodyType::Dynamic).unwrap();
    w.set_body_sleeping(ids[49999], true).unwrap();
    w.sync_queries().unwrap();
    let static_only = QueryFilter3d {
        body_types: 1,
        ..ALL
    };
    assert_eq!(
        w.cast_ray(ray(), static_only).unwrap().unwrap().body_id,
        ids[50000]
    );
    w.restore_snapshot(&snap).unwrap();
    assert!(w.cast_ray(ray(), static_only).unwrap().is_none());
    assert_eq!(w.cast_ray(ray(), ALL).unwrap().unwrap().body_id, ids[50000]);
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    assert_eq!(w.static_tree_rebuilds(), builds);
}
#[test]
fn moving_sensor_passes_are_unique_and_do_not_wake() {
    crate::measure();
    let mut w = zero();
    let mut sensor = ball();
    sensor.is_sensor = true;
    let (_, fixed) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), sensor.clone());
    let mut asleep = BodyDesc3d::dynamic_at(Vec3::ZERO);
    asleep.start_asleep = true;
    let (sleeper, visitor) = add(&mut w, asleep, ball());
    let (_, wall) = add(&mut w, BodyDesc3d::static_at(Vec3::X * 2.), ball());
    let (kin, mobile) = add(&mut w, BodyDesc3d::kinematic_at(-Vec3::X * 4.), sensor);
    w.step(DT).unwrap();
    let events = &w.events().sensors;
    assert_eq!(events.len(), 1);
    assert!(events[0].entered);
    assert_eq!(
        (events[0].sensor_shape, events[0].visitor_shape),
        (fixed, visitor)
    );
    let mut sign = 1.;
    steady(|| {
        w.set_kinematic_target(kin, Vec3::X * (4. * sign), Quat::IDENTITY)
            .unwrap();
        sign = -sign;
        w.step(DT).unwrap();
        let events = &w.events().sensors;
        assert_eq!(events.len(), 6, "{events:?}");
        for (x, y) in [(fixed, mobile), (mobile, visitor), (mobile, wall)] {
            let mut hits = events
                .iter()
                .filter(|e| (e.sensor_shape, e.visitor_shape) == (x, y));
            assert!(hits.next().unwrap().entered);
            assert!(!hits.next().unwrap().entered);
            assert!(hits.next().is_none());
        }
        assert_eq!(w.is_body_awake(sleeper), Some(false));
    });
}
#[test]
fn detached_queries_match_the_pre_step_view() {
    crate::measure();
    fn sharing<T: Send + Sync + Clone>() {}
    sharing::<ReadOnlyQuerySnapshot3d>();
    let mut w = zero();
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.linear_velocity = Vec3::Y * 10.;
    let (id, shape) = add(&mut w, d, ball());
    d.start_asleep = true;
    d.position = Vec3::X * 3.;
    add(&mut w, d, ball());
    add(&mut w, BodyDesc3d::static_at(Vec3::X * 6.), ball());
    #[cfg(feature = "articulation")]
    {
        let tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(0.1))),
            Transform3 {
                p: -Vec3::X * 2.,
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let a = w.create_articulation(tree).unwrap();
        let l = w.articulation_link(a, 0).unwrap();
        w.attach_articulation_shape(l, ball()).unwrap();
    }
    let bounds = Aabb3::new(-Vec3::splat(8.), Vec3::splat(8.));
    let start = BodyPose3d::new(ray().origin, Quat::IDENTITY);
    let delta = Vec3::X * 15.;
    let probe = ball().shape;
    macro_rules! read {
        ($q:expr) => {{
            let q = &$q;
            let mut a = Vec::new();
            let mut b = Vec::new();
            let mut c = Vec::new();
            let mut contacts = Vec::new();
            q.query_aabb(bounds, ALL, &mut a).unwrap();
            q.overlap_point(Vec3::ZERO, ALL, &mut b).unwrap();
            q.overlap_shape(&probe, Transform3::default(), ALL, &mut c)
                .unwrap();
            q.collide_shape(&probe, Transform3::default(), 0., ALL, &mut contacts)
                .unwrap();
            let r = q.cast_ray(ray(), ALL).unwrap().unwrap();
            let p = q.project_point(Vec3::Y, 10., ALL).unwrap().unwrap();
            let h = q.cast_shape(&probe, start, delta, ALL).unwrap().unwrap();
            let bits = |v: Vec3| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()];
            #[cfg(feature = "articulation")]
            let links = {
                let mut owners = Vec::new();
                q.query_aabb_all_targets(bounds, ALL, &mut owners).unwrap();
                let mut point = Vec::new();
                let mut overlap = Vec::new();
                q.overlap_point_all_targets(Vec3::ZERO, ALL, &mut point)
                    .unwrap();
                q.overlap_shape_all_targets(&probe, Transform3::default(), ALL, &mut overlap)
                    .unwrap();
                let ray_hit = q.cast_ray_all_targets(ray(), ALL).unwrap().unwrap();
                assert_eq!(
                    q.cast_ray_f64_all_targets(ray().origin.to_dvec3(), ray().dir, 30., ALL)
                        .unwrap(),
                    Some(ray_hit)
                );
                assert!(matches!(ray_hit.target, QueryTarget3d::ArticulationLink(_)));
                (
                    owners,
                    point,
                    overlap,
                    ray_hit,
                    q.shape_owner(ray_hit.shape_id),
                    q.cast_shape_all_targets(&probe, start, delta, ALL).unwrap(),
                )
            };
            #[cfg(not(feature = "articulation"))]
            let links = None::<BodyId>;
            (
                a,
                b,
                c,
                contacts,
                (
                    r.t.to_bits(),
                    bits(r.point),
                    bits(r.normal),
                    r.shape_id,
                    r.body_id,
                ),
                (p.distance.to_bits(), bits(p.point), bits(p.normal), p.shape),
                (h, h.precise_fraction.to_bits(), bits(h.witness_target)),
                links,
                q.shape_owner(shape),
            )
        }};
    }
    let expected = read!(w.sync_queries().unwrap());
    assert_eq!(expected.0.len(), 3);
    assert_eq!(expected.8, Some(id));
    let mut snapshot = w.capture_query_snapshot();
    let old = snapshot.clone();
    let barrier = std::sync::Barrier::new(5);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                barrier.wait();
                for _ in 0..32 {
                    assert_eq!(read!(old), expected);
                }
            });
        }
        barrier.wait();
        for _ in 0..12 {
            w.step(DT).unwrap();
        }
        w.destroy_body(id).unwrap();
        w.capture_query_snapshot_into(&mut snapshot);
    });
    assert_eq!(snapshot.shape_owner(shape), None);
    assert_eq!(read!(old), expected);
    steady(|| w.capture_query_snapshot_into(&mut snapshot));
}
#[test]
fn debris_burst_equals_scalar_and_rolls_back_mid_batch() {
    crate::measure();
    let make = || {
        let mut w = zero();
        let pool =
            DebrisPool3d::prewarm(&mut w, 200, Vec3::ZERO, &ball(), CollisionFilter::ALL).unwrap();
        assert_eq!(w.stats().disabled_body_count, 200);
        (w, pool)
    };
    let (mut a, mut pa) = make();
    let (mut b, mut pb) = make();
    let mut items: Vec<_> = (0..200)
        .map(|i| {
            let mut d = BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 0.78));
            d.linear_velocity = Vec3::Y * (i % 4) as f32;
            d.user_data = i as u64;
            (i, d, ball())
        })
        .collect();
    let mut handles = Vec::new();
    let mut events = Vec::new();
    pa.spawn_batch(&mut a, &items, &mut handles, &mut events)
        .unwrap();
    assert_eq!(handles.len(), 200);
    assert!(events.is_empty());
    for (i, (key, d, fixture)) in items.iter().cloned().enumerate() {
        assert_eq!(
            pb.spawn(&mut b, key, d, fixture).unwrap(),
            (handles[i], None)
        );
    }
    for _ in 0..4 {
        a.step(DT).unwrap();
        b.step(DT).unwrap();
        assert_eq!(
            a.state_digest(DigestMode::ExactInternal).unwrap(),
            b.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
    let digest = a.state_digest(DigestMode::ExactInternal).unwrap();
    items[123].2.density = -1.;
    assert!(
        pa.spawn_batch(&mut a, &items, &mut handles, &mut events)
            .is_err()
    );
    assert_eq!(handles.len(), 200);
    assert!(events.is_empty());
    assert!(handles.iter().all(|&h| pa.body(h).is_some()));
    assert_eq!(a.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    let ids: Vec<_> = handles.iter().map(|&h| pa.body(h).unwrap()).collect();
    assert!(a.destroy_bodies_batch(&[ids[0], ids[0]]).is_err());
    assert_eq!(a.body_count(), 200);
    a.destroy_bodies_batch(&ids).unwrap();
    assert_eq!(a.body_count(), 0);
}

fn tile(origin: DVec3) -> Arc<StaticChunkBlob3d> {
    let x = Vec3::X * 2.;
    let z = Vec3::Z * 2.;
    let o = Vec3::ZERO;
    let mesh = TriMesh3d::try_new_with_ghost_halo(
        vec![o, z, x + z, x],
        vec![[0, 1, 2], [0, 2, 3]],
        vec![
            [o - x, z, o],
            [x, x + z, x * 2. + z],
            [o - z, o, x],
            [z, x + z * 2., x + z],
        ],
    )
    .unwrap();
    prepare_static_chunk_mesh(mesh, origin).unwrap()
}
fn mesh_at(w: &World3d, p: Vec3) -> Arc<TriMesh3d> {
    let hit = w
        .cast_ray(
            Ray3d {
                origin: p + Vec3::Y,
                dir: -Vec3::Y,
                max_t: 2.,
            },
            QueryFilter3d {
                body_types: 1,
                ..ALL
            },
        )
        .unwrap()
        .unwrap();
    let Shape3d::TriMesh(m) = &w.shape(hit.shape_id).unwrap().shape else {
        panic!("missing tile")
    };
    m.clone()
}
#[test]
fn nine_tiles_match_worker_halos_and_leave_distant_source_untouched() {
    crate::measure();
    let tiles: Vec<_> = (0..9)
        .map(|i| tile(DVec3::new((i % 3) as f64 * 2., 0., (i / 3) as f64 * 2.)))
        .collect();
    let patches = std::thread::scope(|scope| {
        let jobs: Vec<_> = tiles
            .iter()
            .map(|target| {
                scope.spawn(|| {
                    let neighbors: Vec<_> = tiles
                        .iter()
                        .filter(|n| !Arc::ptr_eq(target, n))
                        .map(Arc::as_ref)
                        .collect();
                    prepare_static_chunk_halo(target, &neighbors).unwrap()
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap())
            .collect::<Vec<_>>()
    });
    let build = |worker: bool| {
        let mut w = World3d::new();
        let far = Vec3::new(101., 0., 101.);
        w.queue_static_chunk_mount(0, 0, 1, tile(DVec3::new(100., 0., 100.)))
            .unwrap();
        w.commit_static_chunks().unwrap();
        w.sync_queries().unwrap();
        let untouched = mesh_at(&w, far);
        for (i, t) in tiles.iter().enumerate() {
            w.queue_static_chunk_mount(0, i as u64 + 1, 1, t.clone())
                .unwrap();
        }
        if worker {
            w.commit_static_chunks_with_halos(&patches).unwrap();
            steady(|| w.apply_prepared_halo_patches(&patches).unwrap());
        } else {
            w.commit_static_chunks().unwrap();
        }
        w.sync_queries().unwrap();
        assert!(Arc::ptr_eq(&untouched, &mesh_at(&w, far)));
        w
    };
    let (mut a, mut b) = (build(false), build(true));
    for i in 0..9 {
        let p = Vec3::new((i % 3) as f32 * 2. + 1., 0., (i / 3) as f32 * 2. + 1.);
        let (x, y) = (mesh_at(&a, p), mesh_at(&b, p));
        assert_eq!(x.ghost_halo(), y.ghost_halo());
        assert_eq!(x.edge_angles(), y.edge_angles());
        assert_eq!(
            x.ghost_halo().len(),
            2 + usize::from(i % 3 == 1) + usize::from(i / 3 == 1)
        );
    }
    let mut d = BodyDesc3d::dynamic_at(Vec3::new(1., 0.4, 3.));
    d.linear_velocity = Vec3::X * 4.;
    let mut sphere = ball();
    sphere.friction = 0.;
    let (id, _) = add(&mut a, d, sphere.clone());
    add(&mut b, d, sphere);
    for _ in 0..60 {
        a.step(DT).unwrap();
        b.step(DT).unwrap();
        assert_eq!(
            a.state_digest(DigestMode::ExactInternal).unwrap(),
            b.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
    assert!(a.body_transform(id).unwrap().p.x > 4.9);
    b.queue_static_chunk_unmount(60, 5, 2).unwrap();
    b.commit_static_chunks().unwrap();
    assert!(b.apply_prepared_halo_patches(&patches).is_err());
    assert_eq!(mesh_at(&b, Vec3::new(1., 0., 3.)).ghost_halo().len(), 2);
}

#[test]
fn mixed_batch_is_atomic_and_initializes_compound_mass() {
    crate::measure();
    let mut w = zero();
    let mut single = zero();
    let mut right = ball();
    right.local_transform.p = Vec3::X;
    right.density = 2.;
    let fixtures = [ball(), right];
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.angular_velocity = Vec3::Z;
    let batch = [
        BodyBatchItem3d {
            body: d,
            shapes: &fixtures,
            enabled: true,
        },
        BodyBatchItem3d {
            body: BodyDesc3d::static_at(Vec3::Y * 8.),
            shapes: &fixtures,
            enabled: true,
        },
        BodyBatchItem3d {
            body: BodyDesc3d::dynamic_at(Vec3::Y * 4.),
            shapes: &fixtures,
            enabled: false,
        },
        BodyBatchItem3d {
            body: {
                let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 12.);
                d.start_asleep = true;
                d
            },
            shapes: &fixtures,
            enabled: true,
        },
    ];
    let mut ids = Vec::new();
    w.create_bodies_batch(&batch, &mut ids).unwrap();
    let body = single.create_body(d).unwrap();
    for sh in &fixtures {
        single.attach_shape(body, sh.clone()).unwrap();
    }
    assert_eq!(
        w.body_mobility_world(ids[0]),
        single.body_mobility_world(body)
    );
    assert_eq!(w.body_velocity(ids[0]), single.body_velocity(body));
    assert_eq!(w.stats().disabled_body_count, 1);
    assert_eq!(w.stats().sleeping_dynamic_body_count, 1);
    let mut saved = World3dSnapshot::default();
    w.capture_snapshot(&mut saved);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut invalid = batch;
    invalid[2].body.linear_velocity.x = f32::NAN;
    assert!(w.create_bodies_batch(&invalid, &mut ids).is_err());
    assert_eq!(ids.len(), 4);
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    w.destroy_bodies_batch(&ids).unwrap();
    assert_eq!(w.body_count(), 0);
    assert_eq!(w.stats().shape_count, 0);
    w.restore_snapshot(&saved).unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}
#[test]
fn parked_halfspace_sensor_tracks_pose_and_restore() {
    crate::measure();
    let mut w = zero();
    let mut plane = ShapeDesc3d::new(Shape3d::HalfSpace(
        HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
    ));
    plane.is_sensor = true;
    let mut d = BodyDesc3d::dynamic_at(-Vec3::Y);
    d.start_asleep = true;
    let (sleeper, _) = add(&mut w, d, ball());
    w.step(DT).unwrap();
    let (ground, _) = add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), plane);
    w.step(DT).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(w.events().sensors[0].entered);
    assert_eq!(w.is_body_awake(sleeper), Some(false));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.set_body_transform(ground, -Vec3::Y * 5., Quat::IDENTITY)
        .unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(!w.events().sensors[0].entered);
    w.restore_snapshot(&snap).unwrap();
    steady(|| {
        w.step(DT).unwrap();
        assert!(w.events().sensors.is_empty());
        assert_eq!(w.is_body_awake(sleeper), Some(false));
    });
}

#[test]
fn query_publication_recycles_one_reserved_page() {
    crate::measure();
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::default()).unwrap();
    w.reserve_rollback_capacity(1, 1, 1, 1).unwrap();
    let mut snapshot = w.capture_query_snapshot();
    steady(|| {
        for bits in [1, 0] {
            w.capture_query_snapshot_into(&mut snapshot);
            w.set_body_locked_axes(id, LockedAxes3d(bits)).unwrap();
        }
    });
}

#[test]
fn query_pages_remain_pinned_until_the_last_snapshot_reader_leaves() {
    crate::measure();
    let mut w = zero();
    let (body, shape) = add(&mut w, BodyDesc3d::default(), ball());
    w.reserve_rollback_capacity(1, 1, 1, 1).unwrap();
    let mut snapshot = w.capture_query_snapshot();
    let reader = snapshot.clone();
    w.set_shape_tangent_speed(shape, 1.).unwrap();
    w.capture_query_snapshot_into(&mut snapshot);
    assert_eq!(
        w.set_shape_tangent_speed(shape, 2.),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(reader.shape_owner(shape), Some(body));
    drop(reader);
    w.set_shape_tangent_speed(shape, 2.).unwrap();
    for _ in 0..32 {
        w.capture_query_snapshot_into(&mut snapshot);
        w.set_body_sleeping(body, true).unwrap();
        w.capture_query_snapshot_into(&mut snapshot);
        w.wake_body(body).unwrap();
    }
}
