use super::*;
use baryx_geom2d::Box2d;

const DT: f32 = 1. / 60.;
fn polygon(x: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Polygon(
        Box2d::try_new(Vec2::new(x, 0.5)).unwrap().to_polygon(),
    ))
}

#[cfg(feature = "std")]
#[test]
fn mixed_shared_endpoints_match_39b31ec() {
    use baryx_core::scheduler::ResidentThreadPool;
    use baryx_foundation::simd::SimdMode;
    let run = |simd_mode, workers| {
        let mut w = World2d::try_with_config(
            -Vec2::Y * 9.81,
            SolverConfig {
                simd_mode,
                min_parallel_color_constraints: 1,
                ..Default::default()
            },
        )
        .unwrap();
        for row in 0..2 {
            let p = Vec2::Y * (row as f32 * 4. - 0.5);
            let floor = w
                .create_body(if row == 0 {
                    BodyDesc2d::static_at(p)
                } else {
                    BodyDesc2d {
                        linear_velocity: Vec2::X * 0.2,
                        ..BodyDesc2d::kinematic_at(p)
                    }
                })
                .unwrap();
            w.attach_shape(floor, polygon(42.)).unwrap();
            for i in 0..40 {
                let b = w
                    .create_body(BodyDesc2d {
                        linear_velocity: Vec2::new(0.1 * (i % 5) as f32, -1.5),
                        ..BodyDesc2d::dynamic_at(p + Vec2::new(i as f32 * 2. - 39., 0.995))
                    })
                    .unwrap();
                let mut shape = if i % 2 == 0 {
                    polygon(0.5)
                } else {
                    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
                };
                shape.rolling_resistance = 0.01;
                shape.restitution = 0.15;
                w.attach_shape(b, shape).unwrap();
            }
        }
        let pool = ResidentThreadPool::new(workers);
        let mut trace = Vec::new();
        for tick in 0..6 {
            w.step_with_scheduler(DT, &pool).unwrap();
            if tick == 0 {
                assert_eq!(w.contacts.len(), 80);
                for (i, c) in w.contacts.iter().enumerate() {
                    assert_eq!(c.manifold.point_count, 2 - (i % 2) as u8);
                }
            }
            let mut impulses = Vec::new();
            for c in &w.contacts {
                for pt in c.manifold.points() {
                    impulses.push((
                        c.key,
                        pt.feature_id,
                        pt.normal_impulse.to_bits(),
                        pt.tangent_impulse.to_bits(),
                        c.manifold.rolling_impulse.to_bits(),
                    ));
                }
            }
            trace.push((
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                w.events.contacts.clone(),
                impulses,
            ));
        }
        trace
    };
    let baseline = run(SimdMode::Scalar4, 1);
    // Frozen from 39b31ec before changing either packing or collision detection.
    let mut signature = 0xcbf29ce484222325u64;
    for (digest, _, _) in &baseline {
        for &byte in digest {
            signature = (signature ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    assert_eq!(signature, 9692653791485938277);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for workers in 1..=16 {
            for (tick, (actual, expected)) in run(mode, workers).iter().zip(&baseline).enumerate() {
                assert_eq!(
                    actual.0, expected.0,
                    "digest {mode:?} {workers} tick {tick}"
                );
                assert_eq!(
                    actual.1, expected.1,
                    "events {mode:?} {workers} tick {tick}"
                );
                assert_eq!(
                    actual.2, expected.2,
                    "impulses {mode:?} {workers} tick {tick}"
                );
            }
        }
    }
}

fn dynamic_circle(w: &mut World2d, x: f32) -> (BodyId, ShapeId) {
    let body = w.create_body(BodyDesc2d::dynamic_at(Vec2::X * x)).unwrap();
    let circle = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()));
    (body, w.attach_shape(body, circle).unwrap())
}

fn check_awake_margin_expansion(restore: bool) {
    let config = SolverConfig {
        enable_sleeping: false,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::ZERO, config).unwrap();
    let (body_a, shape_a) = dynamic_circle(&mut w, 0.);
    let (body_b, shape_b) = dynamic_circle(&mut w, 1.15);
    w.step(DT).unwrap();
    assert!(w.pair_table.is_empty() && w.changed_shapes.is_empty());
    let expanded = SolverConfig {
        speculative_distance: 0.2,
        ..config
    };
    if restore {
        // Keep the destination's small fat bounds and empty pair table intact.
        let mut source = w.clone();
        source.set_config(expanded).unwrap();
        let mut snapshot = World2dSnapshot::default();
        source.capture_snapshot(&mut snapshot);
        w.restore_snapshot(&snapshot).unwrap();
    } else {
        w.set_config(expanded).unwrap();
    }
    w.set_body_transform(
        body_b,
        Transform2 {
            p: Vec2::X * 0.99,
            q: Rot2::IDENTITY,
        },
    )
    .unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut cold = World2d::try_with_config(Vec2::ZERO, config).unwrap();
    cold.decode_binary_state(&bytes).unwrap();
    w.step(DT).unwrap();
    cold.step(DT).unwrap();
    assert_eq!(w.contacts.len(), 1);
    let points = w.contacts[0].manifold.points();
    assert_eq!(points.len(), 1);
    assert_eq!(points[0].separation, 0.99 - 1.0);
    assert_eq!(w.contacts, cold.contacts);
    assert_eq!(
        w.events.contacts,
        [ContactEvent {
            shape_a,
            shape_b,
            body_a,
            body_b,
            kind: ContactEventKind::Begin,
        }]
    );
    assert_eq!(w.events.contacts, cold.events.contacts);
    assert_eq!(
        w.state_digest(DigestMode::ExactInternal).unwrap(),
        cold.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[test]
fn set_config_rediscovers_pairs_after_awake_margin_expansion() {
    check_awake_margin_expansion(false);
}

#[test]
fn restore_snapshot_rediscovers_pairs_after_awake_margin_expansion() {
    check_awake_margin_expansion(true);
}

#[test]
fn merge_reserve_failure_reuses_raw_pairs_and_finishes_step() {
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    for i in 0..129 {
        let x = 4. * i as f32;
        dynamic_circle(&mut w, x);
        dynamic_circle(&mut w, x + 1.08);
    }
    w.step(DT).unwrap();
    assert!(w.islands.complete_pairs);
    assert_eq!(w.islands.stream.raw.len(), 129);
    let raw = w.islands.stream.raw.as_ptr();
    let expected = w.islands.stream.raw[1..].to_vec();
    let first = w.shapes[0].body_id;
    w.set_body_transform(
        first,
        Transform2 {
            p: -Vec2::X,
            q: Rot2::IDENTITY,
        },
    )
    .unwrap();
    // Force a real try_reserve error without exhausting the process allocator.
    w.islands.stream.merge_reserve_override = Some(usize::MAX);
    w.step(DT).unwrap();
    assert!(w.islands.stream.merge_reserve_override.is_none());
    assert!(w.islands.complete_pairs);
    assert_eq!(w.islands.stream.raw.as_ptr(), raw);
    assert_eq!(w.islands.stream.raw, expected);
    w.validate_invariants().unwrap();
}

fn check_against_rebuild(w: &mut World2d) {
    w.publish_edits();
    w.gather_pairs().unwrap();
    assert!(w.islands.complete_pairs);
    w.validate_invariants().unwrap();
    // Preserve the exact historical fat bounds but rediscover every edge.
    let mut cold = w.clone();
    cold.pair_table = Default::default();
    cold.islands.complete_pairs = false;
    cold.changed_shapes = (0..cold.shape_proxies.len() as u32).collect();
    cold.moved_mask.fill(contacts::Movement::Moved);
    cold.gather_pairs().unwrap();
    assert_eq!(w.islands.stream.raw, cold.islands.stream.raw);
    assert_eq!(w.candidate_pairs, cold.candidate_pairs);
    for i in 0..w.bodies.len() {
        let adjacent = |world: &World2d| {
            let mut keys = Vec::new();
            world
                .pair_table
                .visit_body_pairs(i as u32, |k| keys.push(k));
            keys.sort_unstable();
            keys
        };
        assert_eq!(adjacent(w), adjacent(&cold));
    }
}

#[test]
fn retained_pairs_and_sorted_deltas_match_full_discovery() {
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let mut ids = Vec::new();
    for i in 0..9 {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::X * i as f32 * 0.8))
            .unwrap();
        ids.push((b, w.attach_shape(b, polygon(0.5)).unwrap()));
    }
    check_against_rebuild(&mut w);
    let move_to = |w: &mut World2d, id, x| {
        w.set_body_transform(
            id,
            Transform2 {
                p: Vec2::X * x,
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
    };
    move_to(&mut w, ids[3].0, 2.5);
    assert!(!w.changed_shapes.is_empty());
    check_against_rebuild(&mut w);
    assert!(w.islands.stream.removed.is_empty() && w.islands.stream.inserted.is_empty());
    for (i, x) in [(2, 5.5), (6, 1.2), (3, 5.7)] {
        move_to(&mut w, ids[i].0, x);
    }
    check_against_rebuild(&mut w);
    assert!(w.islands.stream.removed.len() > 1 && w.islands.stream.inserted.len() > 1);
    w.set_shape_filter(ids[3].1, CollisionFilter::NONE).unwrap();
    check_against_rebuild(&mut w);
    w.set_shape_filter(ids[3].1, CollisionFilter::ALL).unwrap();
    w.set_body_sleeping(ids[3].0, true).unwrap();
    w.set_body_sleeping(ids[2].0, true).unwrap();
    check_against_rebuild(&mut w);
    w.wake_body(ids[2].0).unwrap();
    check_against_rebuild(&mut w);
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    w.destroy_body(ids[2].0).unwrap();
    let replacement = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::X * 5.5))
        .unwrap();
    let shape = w.attach_shape(replacement, polygon(0.5)).unwrap();
    assert_eq!(shape.index, ids[2].1.index);
    check_against_rebuild(&mut w);
    w.restore_snapshot(&snapshot).unwrap();
    assert!(!w.islands.complete_pairs);
    check_against_rebuild(&mut w);
    let exact = w.candidate_pairs.clone();
    w.decode_binary_state(&bytes).unwrap();
    check_against_rebuild(&mut w);
    assert_eq!(w.candidate_pairs, exact);
}

#[test]
fn separated_faces_replay_from_cold_storage_and_clear_on_edit() {
    let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
    let floor = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    w.attach_shape(floor, polygon(16.)).unwrap();
    let mut ids = Vec::new();
    for i in 0..12 {
        let b = w
            .create_body(BodyDesc2d::dynamic_at(Vec2::new(2. * i as f32 - 11., 1.03)))
            .unwrap();
        ids.push((b, w.attach_shape(b, polygon(0.5)).unwrap()));
    }
    w.step(DT).unwrap();
    let hints = w.islands.box_cache.axes.faces.clone();
    assert_eq!(hints.len(), 12);
    assert!(hints.iter().all(|v| (1..=8).contains(v)));
    assert!(w.contacts.is_empty());
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let run = |w: &mut World2d| {
        let mut trace = Vec::new();
        for tick in 0..6 {
            if tick == 2 {
                // Shift candidate ordinals and turn a previously separated face into a hit.
                for (i, y) in [(0, 2.), (5, 0.99)] {
                    w.set_body_transform(
                        ids[i].0,
                        Transform2 {
                            p: Vec2::new(2. * i as f32 - 11., y),
                            q: Rot2::IDENTITY,
                        },
                    )
                    .unwrap();
                }
            }
            w.step(DT).unwrap();
            if tick < 2 {
                assert_eq!(w.islands.box_cache.axes.faces, hints);
            }
            if tick == 2 {
                assert_eq!(w.contacts.len(), 1);
                assert_eq!(w.islands.box_cache.axes.faces[4], 0);
            }
            w.validate_invariants().unwrap();
            trace.push(w.state_digest(DigestMode::ExactInternal).unwrap());
        }
        trace
    };
    let hot = run(&mut w);
    w.restore_snapshot(&snapshot).unwrap();
    assert!(w.islands.box_cache.axes.faces.is_empty());
    assert_eq!(run(&mut w), hot);
    w.decode_binary_state(&bytes).unwrap();
    assert!(w.islands.box_cache.axes.faces.is_empty());
    assert_eq!(run(&mut w), hot);
    w.replace_shape(ids[1].1, polygon(0.45).shape).unwrap();
    assert!(w.islands.box_cache.axes.faces.is_empty());
}

#[cfg(feature = "f64-world")]
#[test]
fn hybrid_polygon_axes_preserve_rebased_contacts() {
    use baryx_foundation::simd::SimdMode;
    let origin = DVec2::new(1.0e9, -1.0e9);
    let mut expected = None;
    for simd_mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        let mut w = World2dF64::try_with_origin(
            origin,
            Vec2::ZERO,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body_f64(origin, BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        w.attach_shape(floor, polygon(15.)).unwrap();
        for (i, n) in [4, 6, 8].into_iter().enumerate() {
            let ring: [Vec2; 8] = core::array::from_fn(|j| {
                Rot2::from_radians(core::f32::consts::TAU * j as f32 / n as f32)
                    .rotate(Vec2::Y * 0.5)
            });
            let poly = baryx_geom2d::ConvexPolygon2d::try_from_points(&ring[..n], 0.).unwrap();
            for y in [0.995, 1.03] {
                let pos = origin + DVec2::new(4. * i as f64 + if y > 1. { 2. } else { 0. }, y);
                let body = w
                    .create_body_f64(pos, BodyDesc2d::dynamic_at(Vec2::ZERO))
                    .unwrap();
                w.attach_shape(body, ShapeDesc2d::new(Shape2d::Polygon(poly)))
                    .unwrap();
            }
        }
        w.step(DT).unwrap();
        assert_eq!(w.contacts.len(), 3);
        assert_eq!(
            w.islands
                .box_cache
                .axes
                .faces
                .iter()
                .filter(|&&h| h != 0)
                .count(),
            3
        );
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        w.step(DT).unwrap();
        let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(*expected.get_or_insert(digest), digest);
        w.decode_binary_state(&bytes).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    }
}
