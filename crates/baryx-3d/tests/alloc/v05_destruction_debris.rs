//! Destruction replay, conservation and steady-state allocation gates.
use baryx_3d::*;
use std::sync::Arc;

#[cfg(feature = "std")]
fn assert_steady(mut run: impl FnMut()) {
    for _ in 0..6 {
        run();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..16 {
        run();
    }
    let after = crate::ALLOC.counts();
    assert_eq!(after, before);
}

fn cube(p: Vec3) -> ShapeDesc3d {
    let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    d.local_transform.p = p;
    d
}

fn bridge() -> Arc<FractureAsset3d> {
    // Piers 0 and 4 support the load through the two weak joints of support 2.
    // The hanging span (5, 6) must remain joined to 2 when those joints fail.
    let points = [
        -Vec3::X * 2.,
        -Vec3::X,
        Vec3::ZERO,
        Vec3::X,
        Vec3::X * 2.,
        -Vec3::Y,
        -Vec3::Y * 2.,
    ];
    let chunks = points
        .iter()
        .enumerate()
        .map(|(i, &p)| FractureChunkDesc3d {
            shape: cube(p),
            anchored: i == 0 || i == 4,
        })
        .collect();
    let bonds = [(5, 6), (3, 4), (2, 5), (2, 3), (1, 2), (0, 1)]
        .into_iter()
        .map(|(a, b)| FractureBondDesc3d {
            a: a as u32,
            b: b as u32,
            centroid: (points[a] + points[b]) * 0.5,
            normal: points[b] - points[a],
            area: 1.,
            strength: if (a, b) == (1, 2) || (a, b) == (2, 3) {
                2.
            } else {
                10.
            },
            impulse_threshold: 0.5,
        })
        .collect();
    let asset = FractureAsset3d::new(chunks, bonds).unwrap();
    assert_eq!(asset.graph().incident_bonds(2), Some(&[1, 2, 3][..]));
    assert_eq!(asset.graph().incident_bonds(u32::MAX), None);
    Arc::new(asset)
}

fn hit() -> FractureDamageEvent3d {
    FractureDamageEvent3d {
        chunk: 2,
        point: Vec3::ZERO,
        impulse: Vec3::Y * 1.5,
        radius: 0.,
    }
}

fn break_bridge<P: WorldPos3>(
    w: &mut World3dCore<P>,
    sys: &mut FractureSystem3d,
    parent: BodyId,
) -> BodyId {
    assert_eq!(sys.apply_damage(w, &mut [hit()]).unwrap(), 0);
    assert!(sys.events().is_empty());
    assert_eq!(sys.apply_damage(w, &mut [hit()]).unwrap(), 1);
    let owner = sys.chunk_owner_body(2).unwrap();
    assert_ne!(owner, parent);
    for chunk in [0, 1, 3, 4] {
        assert_eq!(sys.chunk_owner_body(chunk), Some(parent));
    }
    for chunk in [2, 5, 6] {
        assert_eq!(sys.chunk_owner_body(chunk), Some(owner));
    }
    use FractureEvent3d::*;
    assert_eq!(
        sys.events(),
        &[
            BondBroken(1),
            BondBroken(2),
            ChunkReleased {
                chunk: 2,
                body: owner
            },
            ChunkReleased {
                chunk: 5,
                body: owner
            },
            ChunkReleased {
                chunk: 6,
                body: owner
            }
        ]
    );
    assert_eq!(w.body_count(), 2);
    owner
}

#[test]
fn anchored_bridge_rolls_back_failed_split_and_accumulated_damage() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let parent = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut sys = FractureSystem3d::attach(&mut w, parent, bridge()).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut state = FractureState3d::default();
    w.capture_snapshot(&mut snap);
    sys.capture_snapshot(&mut state);
    w.reserve_rollback_capacity(1, 8, 16, 8).unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        sys.apply_damage(&mut w, &mut [hit(), hit()]),
        Err(PhysicsError::CapacityExceeded)
    );
    assert!(sys.events().is_empty());
    let mut actual = FractureState3d::default();
    sys.capture_snapshot(&mut actual);
    assert_eq!(actual.digest(), state.digest());
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    w.restore_snapshot(&snap).unwrap();
    break_bridge(&mut w, &mut sys, parent);
}

#[cfg(feature = "f64-world")]
#[test]
fn distant_bridge_keeps_local_blast_and_component_precision() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3dF64::new();
    let p = DVec3::new(1e9 + 0.25, 0., 0.);
    let parent = w.create_body(BodyDesc3d::static_at(p)).unwrap();
    let mut sys = FractureSystem3d::attach(&mut w, parent, bridge()).unwrap();
    let mut scratch = ExplosionScratch3d::default();
    scratch.set_collect_damage(true);
    let desc = ExplosionDesc3d::new(p.offset(Vec3::Z * 1.5), 1.1, 0., 1.);
    w.explode_with_scratch(desc, &mut scratch).unwrap();
    let sample = scratch.damage_samples()[0];
    let event = sys.blast_damage(&w, sample, 0.).unwrap();
    assert_eq!(event.chunk, 2);
    assert_eq!(event.point, Vec3::Z * 0.5);
    let mut snap = World3dF64Snapshot::default();
    let mut state = FractureState3d::default();
    w.capture_snapshot(&mut snap);
    sys.capture_snapshot(&mut state);
    let child = break_bridge(&mut w, &mut sys, parent);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    w.restore_snapshot(&snap).unwrap();
    sys.restore_snapshot(&state).unwrap();
    assert_eq!(break_bridge(&mut w, &mut sys, parent), child);
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    assert_eq!(w.body_transform(child).unwrap().p, p);
    assert!(sys.blast_damage(&w, sample, 0.).is_none());
}

#[cfg(feature = "std")]
#[test]
fn cow_replay_is_bit_exact_for_all_backends_and_workers() {
    crate::measure();
    let asset = bridge();
    let mut reference = None;
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            let mut w = World3d::try_with_config(
                -Vec3::Y,
                SolverConfig {
                    simd_mode: mode,
                    ..Default::default()
                },
            )
            .unwrap();
            let parent = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
            let mut sys = FractureSystem3d::attach(&mut w, parent, asset.clone()).unwrap();
            let mut snap = World3dSnapshot::default();
            let mut state = FractureState3d::default();
            w.capture_snapshot(&mut snap);
            sys.capture_snapshot(&mut state);
            for _ in 0..2 {
                let child = break_bridge(&mut w, &mut sys, parent);
                assert_eq!(
                    w.explode(ExplosionDesc3d::new(-Vec3::Z * 2., 3., 1., 0.75))
                        .unwrap(),
                    1
                );
                w.step_with_scheduler(1. / 60., &pool).unwrap();
                let mut current = FractureState3d::default();
                sys.capture_snapshot(&mut current);
                let result = (
                    w.state_digest(DigestMode::ExactInternal).unwrap(),
                    current.digest(),
                    sys.events().to_vec(),
                );
                assert_eq!(
                    &result,
                    reference.get_or_insert_with(|| result.clone()),
                    "{mode:?}, workers={workers}"
                );
                w.restore_snapshot(&snap).unwrap();
                sys.restore_snapshot(&state).unwrap();
                assert!(sys.events().is_empty());
                assert!(w.body_transform(child).is_none());
            }
        }
    }
}

fn spinning() -> (World3d, CompoundHandle3d, [CompoundChildId; 3]) {
    let mut w = World3d::new();
    let mut d = BodyDesc3d::dynamic_at(Vec3::new(2., -1., 0.5));
    d.rotation = Quat::from_axis_angle(Vec3::Y, 0.7);
    let parent = w.create_body(d).unwrap();
    let mut c = MutableCompoundShape3d::new();
    let ids = [(-Vec3::X, 1.), (Vec3::Y, 2.), (Vec3::X * 2., 3.)].map(|(p, density)| {
        let sh = cube(p);
        c.add_child(sh.shape, sh.local_transform, density).unwrap()
    });
    let h = w.attach_mutable_compound(parent, &c).unwrap();
    w.set_body_velocity(parent, Vec3::new(1., 2., -0.5), Vec3::new(0.5, -1., 2.))
        .unwrap();
    (w, h, ids)
}

#[test]
fn eccentric_split_preserves_spatial_momentum() {
    #[cfg(feature = "std")]
    crate::measure();
    for count in 1..=2 {
        let (mut w, h, ids) = spinning();
        let (origin, _, _) = w.body_mobility_world(h.body).unwrap();
        let (v, omega) = w.body_velocity(h.body).unwrap();
        let momentum = |world: &World3d, id| {
            let (center, inv, inertia) = world.body_mobility_world(id).unwrap();
            let (linear, angular) = world.body_velocity(id).unwrap();
            let r = center - origin;
            assert!((linear - (v + omega.cross(r))).length() < 2e-6);
            assert_eq!(angular, omega);
            let p = linear * (1. / inv.x);
            (p, inertia.inverse_or_zero().mul_vec3(angular) + r.cross(p))
        };
        let before = momentum(&w, h.body);
        let split = if count == 1 {
            w.detach_compound_child_to_body(h, ids[0])
        } else {
            w.split_compound_with_spares(h, &ids[..count])
        }
        .unwrap();
        let a = momentum(&w, h.body);
        let b = momentum(&w, split);
        assert!((a.0 + b.0 - before.0).length() < 5e-6);
        assert!((a.1 + b.1 - before.1).length() < 1e-5);
        assert!(w.compound_child_shape_id(h, ids[0]).is_err());
        assert!(w.compound_child_shape_id(h, ids[2]).is_ok());
    }
}

#[cfg(feature = "std")]
#[test]
fn compound_edits_reuse_spare_ids_across_replays() {
    crate::measure();
    let (mut w, h, ids) = spinning();
    let mut out = Vec::with_capacity(2);
    assert!(
        w.detach_compound_children_into(h, &[ids[0], ids[0]], &mut out)
            .is_err()
    );
    assert!(out.is_empty());
    w.reserve_rollback_capacity(4, 8, 16, 8).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    assert_steady(|| {
        w.restore_snapshot(&snap).unwrap();
        out.clear();
        w.detach_compound_children_into(h, &ids[..2], &mut out)
            .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].density, 1.);
        assert_eq!(out[1].density, 2.);
    });
    assert_steady(|| {
        w.restore_snapshot(&snap).unwrap();
        w.split_compound_with_spares(h, &ids[..2]).unwrap();
    });
}

#[cfg(feature = "std")]
#[test]
fn scratch_blast_orders_local_samples_and_reuses_storage() {
    crate::measure();
    let mut w = World3d::new();
    let mut d = BodyDesc3d::dynamic_at(Vec3::X * 1.5);
    d.rotation = Quat {
        x: 0.,
        y: 1.,
        z: 0.,
        w: 0.,
    };
    let body = w.create_body(d).unwrap();
    let a = w.attach_shape(body, cube(-Vec3::X * 2.)).unwrap();
    let b = w.attach_shape(body, cube(Vec3::ZERO)).unwrap();
    let fixed = w.create_body(BodyDesc3d::static_at(-Vec3::X * 2.)).unwrap();
    let c = w.attach_shape(fixed, cube(Vec3::ZERO)).unwrap();
    let mut scratch = ExplosionScratch3d::default();
    scratch.reserve(3, 1).unwrap();
    scratch.set_collect_damage(true);
    let desc = ExplosionDesc3d::new(Vec3::ZERO, 1., 4., 2.);
    assert_steady(|| {
        let report = w.explode_with_scratch(desc, &mut scratch).unwrap();
        assert_eq!((report.affected_bodies, report.damage_samples), (1, 3));
        let s = scratch.damage_samples();
        assert_eq!([s[0].shape, s[1].shape, s[2].shape], [a, b, c]);
        assert_eq!((s[0].distance, s[0].falloff), (3., 0.5));
        assert_eq!(s[0].local_point, -Vec3::X * 1.5);
        assert_eq!(s[0].local_impulse, -Vec3::X);
        assert_eq!(s[1].impulse, Vec3::X * 2.);
    });
    assert!(
        w.explode_with_scratch(ExplosionDesc3d::new(Vec3::ZERO, -1., 1., 1.), &mut scratch)
            .is_err()
    );
    assert!(scratch.damage_samples().is_empty());
}

#[cfg(feature = "std")]
#[test]
fn debris_storm_evicts_oldest_generation_and_recycles_without_allocations() {
    crate::measure();
    let mut w = World3d::new();
    let sh = cube(Vec3::ZERO);
    let mut pool =
        DebrisPool3d::prewarm(&mut w, 4, Vec3::ZERO, &sh, CollisionFilter::new(2, 2)).unwrap();
    let mut events = Vec::with_capacity(4);
    let mut chunk = 0;
    assert_steady(|| {
        for i in 0..32 {
            let mut d = BodyDesc3d::dynamic_at(Vec3::X * i as f32);
            d.user_data = u64::from(chunk);
            let mut sh = sh.clone();
            sh.filter = CollisionFilter::new(1 << (i / 4 % 2), 3);
            let (handle, event) = pool.spawn(&mut w, chunk, d, sh).unwrap();
            assert_eq!(
                w.body_user_data(pool.body(handle).unwrap()),
                Some(d.user_data)
            );
            if i < 4 {
                assert!(event.is_none());
            } else {
                let old = event.unwrap();
                assert_eq!(old.chunk, chunk - 4);
                assert!(pool.body(old.handle).is_none());
            }
            chunk += 1;
        }
        events.clear();
        for _ in 0..3 {
            pool.advance(&mut w, [1, 2, 3], &mut events).unwrap();
        }
        assert_eq!(events.len(), 4);
        assert_eq!(w.body_count(), 4);
        for e in &events {
            assert!(pool.body(e.handle).is_none());
        }
    });
}

#[test]
fn multiple_components_cross_bitset_words_and_ignore_input_permutation() {
    #[cfg(feature = "std")]
    crate::measure();
    let chunks = (0..70)
        .map(|i| FractureChunkDesc3d {
            shape: cube(Vec3::X * i as f32),
            anchored: i == 0 || i == 69,
        })
        .collect();
    let bonds = (0..69)
        .map(|a| FractureBondDesc3d {
            a,
            b: a + 1,
            centroid: Vec3::X * (a as f32 + 0.5),
            normal: Vec3::X,
            area: 1.,
            strength: 1.,
            impulse_threshold: 0.,
        })
        .collect();
    let asset = Arc::new(FractureAsset3d::new(chunks, bonds).unwrap());
    let mut w = World3d::new();
    let parent = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut sys = FractureSystem3d::attach(&mut w, parent, asset).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut state = FractureState3d::default();
    w.capture_snapshot(&mut snap);
    sys.capture_snapshot(&mut state);
    let mut hits = [1, 68].map(|chunk| FractureDamageEvent3d { chunk, ..hit() });
    // Fail after the first component has already moved, then retry from the same state.
    w.reserve_rollback_capacity(2, 70, 32, 16).unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(
        sys.apply_damage(&mut w, &mut hits),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    assert!(sys.events().is_empty());
    let mut expected = None;
    for _ in 0..2 {
        w.restore_snapshot(&snap).unwrap();
        sys.restore_snapshot(&state).unwrap();
        assert_eq!(sys.apply_damage(&mut w, &mut hits).unwrap(), 3);
        let owners = [1, 2, 68].map(|i| sys.chunk_owner_body(i).unwrap());
        assert!(owners[0] < owners[1] && owners[1] < owners[2]);
        for i in 2..68 {
            assert_eq!(sys.chunk_owner_body(i), Some(owners[1]));
        }
        for i in [0, 69] {
            assert_eq!(sys.chunk_owner_body(i), Some(parent));
        }
        let result = (
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            sys.events().to_vec(),
        );
        assert_eq!(&result, expected.get_or_insert_with(|| result.clone()));
        hits.reverse();
    }
}

#[test]
fn pool_parks_low_priority_slots_and_rejects_failed_activations() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    let sh = cube(Vec3::ZERO);
    let mut pool =
        DebrisPool3d::prewarm(&mut w, 2, Vec3::ZERO, &sh, CollisionFilter::new(2, 2)).unwrap();
    let mut events = Vec::with_capacity(2);
    let d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    let (old, _) = pool.spawn(&mut w, 10, d, sh.clone()).unwrap();
    pool.advance(&mut w, [1, 2, 4], &mut events).unwrap();
    assert_eq!(pool.lod(old), Some(DebrisLod3d::DebrisOnly));
    let (recent, _) = pool.spawn(&mut w, 11, d, sh.clone()).unwrap();
    pool.advance(&mut w, [1, 2, 4], &mut events).unwrap();
    assert_eq!(pool.lod(old), Some(DebrisLod3d::Sleeping));
    let parked = pool.body(old).unwrap();
    assert_eq!(w.is_body_awake(parked), Some(false));
    let mut invalid = sh.clone();
    invalid.density = -1.;
    assert!(pool.spawn(&mut w, 12, d, invalid).is_err());
    assert_eq!(pool.body(old), Some(parked));
    let (new, evicted) = pool.spawn(&mut w, 12, d, sh).unwrap();
    assert_eq!(evicted.unwrap().handle, old);
    assert_eq!(pool.body(new), Some(parked));
    assert_eq!(pool.body(old), None);
    assert!(pool.body(recent).is_some());
    assert_eq!(pool.lod(new), Some(DebrisLod3d::FullRigid));
    assert_eq!(
        pool.advance(&mut w, [0; 3], &mut Vec::new()),
        Err(PhysicsError::CapacityExceeded)
    );
    assert!(pool.body(new).is_some());
}

#[cfg(feature = "std")]
#[test]
fn debris_offset_velocity() {
    crate::measure();
    let mut w = World3d::new();
    let sh = cube(Vec3::X);
    let mut pool = DebrisPool3d::prewarm(&mut w, 1, Vec3::ZERO, &sh, CollisionFilter::ALL).unwrap();
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.angular_velocity = Vec3::Z;
    let (h, _) = pool.spawn(&mut w, 1, d, sh).unwrap();
    assert_eq!(w.body_velocity(pool.body(h).unwrap()).unwrap().0, Vec3::Y);
}

#[cfg(feature = "std")]
#[test]
fn debris_static_world_allocation_bound() {
    crate::measure();
    let mut w = World3d::new();
    for _ in 0..2048 {
        w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    }
    let sh = cube(Vec3::ZERO);
    let mut pool = DebrisPool3d::prewarm(&mut w, 2, Vec3::ZERO, &sh, CollisionFilter::ALL).unwrap();
    assert_steady(|| {
        pool.spawn(&mut w, 0, BodyDesc3d::dynamic_at(Vec3::ZERO), sh.clone())
            .unwrap();
    });
}
#[cfg(feature = "std")]
#[test]
fn reserved_sensor_sleep_step_allocations() {
    crate::measure();
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut sensor = cube(Vec3::ZERO);
    sensor.is_sensor = true;
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(a, sensor.clone()).unwrap();
    let mut ids = Vec::new();
    for _ in 0..4 {
        let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        for _ in 0..2 {
            w.attach_shape(b, sensor.clone()).unwrap();
        }
        ids.push(b);
    }
    w.reserve_rollback_capacity(8, 16, 36, 4).unwrap();
    assert_steady(|| {
        for &id in &ids {
            w.set_body_sleeping(id, true).unwrap();
        }
        w.step(1. / 60.).unwrap();
        for &id in &ids {
            w.wake_body(id).unwrap();
        }
        w.step(1. / 60.).unwrap();
    });
}

#[cfg(feature = "std")]
#[test]
fn recycled_order_logged_step_allocations() {
    crate::measure();
    let mut w = World3d::new();
    let mut cfg = *w.config();
    cfg.enable_determinism_log = true;
    w.set_config(cfg).unwrap();
    let id = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let tmp = w.attach_shape(id, cube(Vec3::ZERO)).unwrap();
    w.attach_shape(id, cube(Vec3::X)).unwrap();
    w.detach_shape(tmp).unwrap();
    w.attach_shape(id, cube(Vec3::ZERO)).unwrap();
    w.reserve_rollback_capacity(4, 4, 8, 2).unwrap();
    assert_steady(|| w.step(1. / 60.).unwrap());
}

#[cfg(feature = "std")]
#[test]
fn independent_sleeping_slabs_recycle_across_restore() {
    crate::measure();
    let dt = 1. / 64.;
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            sleep_time_threshold: dt,
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    w.reserve_rollback_capacity(64, 64, 128, 4).unwrap();
    for i in 0..64 {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::X * (i as f32 * 3.)))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    assert_steady(|| {
        w.step(dt).unwrap();
        assert_eq!(w.awake_dynamic_body_count(), 0);
        w.restore_snapshot(&snap).unwrap();
    });
}

#[cfg(feature = "std")]
#[test]
fn debris_activation_reuses_disabled_storage_while_snapshot_is_pinned() {
    crate::measure();
    let mut w = World3d::new();
    let sh = cube(Vec3::ZERO);
    let mut pool = DebrisPool3d::prewarm(&mut w, 4, Vec3::ZERO, &sh, CollisionFilter::ALL).unwrap();
    w.reserve_rollback_capacity(8, 8, 32, 8).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut state = DebrisPoolState3d::default();
    pool.capture_snapshot(&mut state);
    w.capture_snapshot(&mut snap);
    assert_steady(|| {
        pool.spawn(&mut w, 0, BodyDesc3d::dynamic_at(Vec3::Y), sh.clone())
            .unwrap();
        pool.restore_snapshot(&state).unwrap();
        w.restore_snapshot(&snap).unwrap();
    });
}

#[cfg(all(feature = "std", feature = "articulation"))]
#[test]
fn link_publications_recycle_across_query_and_world_restore() {
    crate::measure();
    let mut w = World3d::new();
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE));
    let tree = ArticulationTree::new(base, Transform3::IDENTITY).unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, cube(Vec3::ZERO)).unwrap();
    w.reserve_rollback_capacity(8, 8, 32, 8).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut query = w.capture_query_snapshot();
    assert_steady(|| {
        w.step(1. / 60.).unwrap();
        w.capture_query_snapshot_into(&mut query);
        w.restore_snapshot(&snap).unwrap();
    });
}
