use super::*;

const CARRY_DT: f32 = 1. / 60.;

fn wall_at(world: &mut World2d, face: f32, travel: f32, count: usize) -> BodyId {
    let wall = world
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::X * (travel / CARRY_DT),
            ..BodyDesc2d::kinematic_at(Vec2::X * (face - 0.1))
        })
        .unwrap();
    let mut slab = ShapeDesc2d::new(Shape2d::Box(
        baryx_geom2d::Box2d::try_new(Vec2::new(0.1, 5.)).unwrap(),
    ));
    slab.filter = CollisionFilter::new(1, 1);
    for _ in 0..count {
        world.attach_shape(wall, slab.clone()).unwrap();
    }
    wall
}

fn carry_disc(world: &mut World2d, p: Vec2, travel: f32, layer: u32) -> BodyId {
    let id = world
        .create_body(BodyDesc2d {
            linear_velocity: Vec2::X * (travel / CARRY_DT),
            ..BodyDesc2d::dynamic_at(p)
        })
        .unwrap();
    let mut disc = ShapeDesc2d::new(Shape2d::Circle(
        baryx_geom2d::Circle2d::try_new(0.1).unwrap(),
    ));
    disc.filter = CollisionFilter::new(layer, layer);
    world.attach_shape(id, disc).unwrap();
    id
}

#[test]
fn closing_discs_recheck_receding_wall_without_an_initial_carry() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let wall = wall_at(&mut world, 0., -0.001, 1);
    let a = carry_disc(&mut world, Vec2::X * 0.13, 0., 1);
    let b = carry_disc(&mut world, Vec2::X * 0.36, -0.18, 1);
    world.step(CARRY_DT).unwrap();
    let x = world.body_transform(a).unwrap().p.x;
    let face = world.body_transform(wall).unwrap().p.x + 0.1;
    // Compare center clearance directly to avoid cancellation at exactly 5 mm.
    assert!(x - face >= 0.1 - 0.005, "wall face {face}, disc center {x}");
    assert!(world.body_transform(b).unwrap().p.x - x >= 0.185);
}

#[test]
fn carried_body_between_distant_walls_does_not_project_isolated_discs() {
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    wall_at(&mut world, -10., 0.1, 1);
    wall_at(&mut world, 10., -0.001, 1);
    let carried = carry_disc(&mut world, Vec2::X * -9.87, 0., 1);
    let a = carry_disc(&mut world, Vec2::ZERO, 0., 2);
    let b = carry_disc(&mut world, Vec2::X * 0.23, -0.18, 2);
    world.step(CARRY_DT).unwrap();
    assert!(world.body_transform(carried).unwrap().p.x > -9.81);
    assert_eq!(world.body_transform(a).unwrap().p, Vec2::ZERO);
    assert!((world.body_transform(b).unwrap().p.x - 0.05).abs() < 1e-6);
}

#[test]
fn carried_compound_wall_stores_boundary_discs_once() {
    const K: usize = 32;
    const N: usize = 24;
    let mut world = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    wall_at(&mut world, 0., -0.001, K);
    let discs = core::array::from_fn::<_, N, _>(|i| {
        carry_disc(&mut world, Vec2::new(0.13, i as f32 * 0.3 - 3.5), 0., 1)
    });
    let mut capacity = None;
    for _ in 0..2 {
        world.step(CARRY_DT).unwrap();
        let state = &world.recasts.extra.carried;
        assert!(state.wall_pairs.is_empty());
        assert_eq!(state.closure_visitors.len(), N);
        let slots = state.closure_visitors.capacity();
        assert!(slots < K * N);
        assert_eq!(*capacity.get_or_insert(slots), slots);
        for id in discs {
            assert_eq!(world.body_transform(id).unwrap().p.x, 0.13);
        }
    }

    struct RejectAll;
    impl PureParallelContactFilter for RejectAll {
        fn should_collide(
            &self,
            _: ShapeId,
            _: BodyId,
            _: u64,
            _: ShapeId,
            _: BodyId,
            _: u64,
        ) -> bool {
            false
        }
    }
    world
        .step_with_filter(CARRY_DT, &crate::InlineScheduler, &RejectAll)
        .unwrap();
    assert!(world.recasts.extra.carried.closure_visitors.is_empty());
}

#[cfg(feature = "std")]
#[test]
fn filtered_static_impacts_preserve_threshold_and_worker_replay() {
    use baryx_core::scheduler::ScopedThreadScheduler;
    use baryx_foundation::simd::SimdMode;
    let mut expected = None;
    for workers in 1..=16 {
        let modes = [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ];
        let mut world = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                simd_mode: modes[(workers - 1) % modes.len()],
                restitution_threshold: 120.,
                enable_dynamic_ccd: true,
                min_parallel_color_constraints: 64,
                ..Default::default()
            },
        )
        .unwrap();
        let wall = world
            .create_body(BodyDesc2d::static_at(Vec2::ZERO))
            .unwrap();
        let mut slab = ShapeDesc2d::new(Shape2d::Box(
            baryx_geom2d::Box2d::try_new(Vec2::new(0.01, 160.)).unwrap(),
        ));
        slab.enable_hit_events = true;
        slab.restitution = 1.;
        slab.filter = CollisionFilter::new(1, 2);
        world.attach_shape(wall, slab).unwrap();
        let mut ids = Vec::new();
        for i in 0..256 {
            let id = world
                .create_body(BodyDesc2d {
                    is_bullet: true,
                    linear_velocity: Vec2::X * if i % 2 == 0 { 120. } else { 240. },
                    ..BodyDesc2d::dynamic_at(-Vec2::X + Vec2::Y * (i as f32 - 128.))
                })
                .unwrap();
            let mut shape = ShapeDesc2d::new(Shape2d::Circle(
                baryx_geom2d::Circle2d::try_new(0.05).unwrap(),
            ));
            shape.restitution = 1.;
            shape.filter = CollisionFilter::new(2, 1);
            world.attach_shape(id, shape).unwrap();
            ids.push(id);
        }
        let mut snapshot = World2dSnapshot::default();
        world.capture_snapshot(&mut snapshot);
        for replay in 0..2 {
            if replay == 1 {
                world.restore_snapshot(&snapshot).unwrap();
            }
            world
                .step_with_scheduler(1. / 60., &ScopedThreadScheduler::new(workers))
                .unwrap();
            assert!(world.sweep_leaves.is_empty());
            for (i, &id) in ids.iter().enumerate() {
                let x = world.body_transform(id).unwrap().p.x;
                assert!((-0.07..-0.05).contains(&x), "{i} {x}");
                let vx = world.body_velocity(id).unwrap().0.x;
                let wanted = if i % 2 == 0 { -120. } else { -240. };
                assert!((vx - wanted).abs() < 0.001, "{i} {vx}");
            }
            let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
            if workers == 1 && replay == 1 {
                // No-op hooks force the general queue and scalar response.
                struct Hooks;
                impl PhysicsHooks2d for Hooks {}
                assert!(world.recasts.extra.impacts.is_empty());
                let events = world.events.contacts.clone();
                assert_eq!(
                    events
                        .iter()
                        .filter(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
                        .count(),
                    ids.len()
                );
                world.restore_snapshot(&snapshot).unwrap();
                world
                    .step_with_hooks(1. / 60., &crate::InlineScheduler, &Hooks)
                    .unwrap();
                assert_eq!(events, world.events.contacts);
                assert_eq!(
                    world.state_digest(DigestMode::ExactInternal).unwrap(),
                    digest
                );
            }
            assert_eq!(*expected.get_or_insert(digest), digest);
        }
    }
}

#[test]
fn compound_filter_keeps_the_only_matching_dynamic_target() {
    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_dynamic_ccd: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut shape = ShapeDesc2d::new(Shape2d::Circle(
        baryx_geom2d::Circle2d::try_new(0.1).unwrap(),
    ));
    shape.filter = CollisionFilter::new(2, 1);
    let mut first = None;
    for i in 0..10_000 {
        let id = world
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::X * 240.,
                ..BodyDesc2d::dynamic_at(Vec2::Y * i as f32 - Vec2::X * 2.)
            })
            .unwrap();
        world.attach_shape(id, shape.clone()).unwrap();
        first.get_or_insert(id);
    }
    let target = world
        .create_body(BodyDesc2d::dynamic_at(Vec2::ZERO))
        .unwrap();
    let mut allowed = shape.clone();
    allowed.filter = CollisionFilter::new(1, 2);
    world.attach_shape(target, allowed).unwrap();
    // A disjoint head fixture cannot hide the allowed sibling.
    shape.local_transform.p = -Vec2::Y;
    world.attach_shape(target, shape).unwrap();
    world.step(1. / 60.).unwrap();
    assert!(world.body_transform(first.unwrap()).unwrap().p.x < -0.19);
    assert!(world.body_velocity(target).unwrap().0.x > 0.);
}

#[test]
fn cascade_of_parked_bullets_blocks_each_follower() {
    let mut world = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            enable_dynamic_ccd: true,
            ..Default::default()
        },
    )
    .unwrap();
    let wall = world
        .create_body(BodyDesc2d::static_at(Vec2::ZERO))
        .unwrap();
    world
        .attach_shape(
            wall,
            ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::splat(0.02)).unwrap(),
            )),
        )
        .unwrap();
    let mut ids = Vec::new();
    for offset in [1., 2., 3.] {
        let id = world
            .create_body(BodyDesc2d {
                is_bullet: true,
                linear_velocity: Vec2::X * 240.,
                ..BodyDesc2d::dynamic_at(-Vec2::X * offset)
            })
            .unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc2d::new(Shape2d::Circle(
                    baryx_geom2d::Circle2d::try_new(0.1).unwrap(),
                )),
            )
            .unwrap();
        ids.push(id);
    }
    world.step(1. / 60.).unwrap();
    for (i, id) in ids.into_iter().enumerate() {
        let x = world.body_transform(id).unwrap().p.x;
        assert!((x + 0.12 + i as f32 * 0.2).abs() < 0.01, "{i} {x}");
    }
}

#[test]
fn circle_face_cast_handles_both_axes_and_rejects_corner_extrapolation() {
    let disk = Shape2d::Circle(baryx_geom2d::Circle2d::try_new(0.25).unwrap());
    let rect = Shape2d::Box(baryx_geom2d::Box2d::try_new(Vec2::splat(0.5)).unwrap());
    let cast = |offset, delta| {
        cast_relative_2d(
            &disk,
            Transform2::default(),
            Vec2::ZERO,
            delta,
            0.,
            &rect,
            offset,
            Rot2::IDENTITY,
            Vec2::ZERO,
            0.,
            1.,
            128,
        )
    };
    for axis in [Vec2::X, Vec2::Y, -Vec2::X, -Vec2::Y] {
        let tangent = Vec2::new(-axis.y, axis.x);
        let hit = cast((axis * 2.).into(), axis * 3. + tangent * 0.25).unwrap();
        assert_eq!(hit.status, ShapeCastStatus2d::Hit);
        assert_eq!(hit.contact_normal, -axis);
        assert!((0.4166666..=0.4166667).contains(&hit.fraction));
        assert!(f64::from(hit.fraction) <= 1.25 / 3.);
        assert_eq!(hit.witness_query, hit.witness_target);
        let corner = cast((axis * 2. + tangent * 0.65).into(), axis * 3.).unwrap();
        assert!(corner.fraction > hit.fraction && corner.contact_normal.dot(tangent) < -0.5);
        assert!(cast((axis * 2. + tangent * 0.76).into(), axis * 3.).is_none());
        assert_eq!(
            cast((axis * 0.7).into(), axis).unwrap().status,
            ShapeCastStatus2d::InitialOverlap
        );
    }
}

#[test]
fn static_sweep_threshold_scales_with_shape_width_and_preserves_thin_wall_and_bvh_margin_sync() {
    let rect = Shape2d::Box(baryx_geom2d::Box2d::try_new(Vec2::new(0.5, 0.3)).unwrap());
    assert_eq!(super::sweep_threshold_2d(&rect), 0.15);
    let disk = Shape2d::Circle(baryx_geom2d::Circle2d::try_new(0.25).unwrap());
    assert_eq!(super::sweep_threshold_2d(&disk), 0.125);
    let cap = Shape2d::Capsule(
        baryx_geom2d::Capsule2d::try_from_segment(Vec2::new(0., -0.2), Vec2::new(0., 0.2), 0.1)
            .unwrap(),
    );
    assert_eq!(super::sweep_threshold_2d(&cap), 0.05);
    let poly = Shape2d::Polygon(
        baryx_geom2d::Box2d::try_new(Vec2::new(0.4, 0.2))
            .unwrap()
            .to_polygon(),
    );
    assert!((super::sweep_threshold_2d(&poly) - 0.1).abs() < 1e-6);

    // Small, threshold-speed, bullet, and moving-wall cases all catch a 10 mm thin wall.
    for (radius, travel, bullet, moving) in [
        (0.25, 0.13, false, false),
        (0.015, 0.0625, false, false),
        (0.25, 0.0625, true, false),
        (0.25, 0.0625, false, true),
    ] {
        let mut w = World2d::try_with_config(
            Vec2::ZERO,
            SolverConfig {
                speculative_distance: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(w.awake_bvh.margin(), 0.04);
        let id = w
            .create_body(BodyDesc2d {
                is_bullet: bullet,
                linear_velocity: if moving {
                    Vec2::ZERO
                } else {
                    Vec2::X * (travel * 64.0)
                },
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        w.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Circle(
                baryx_geom2d::Circle2d::try_new(radius).unwrap(),
            )),
        )
        .unwrap();
        let wall_x = radius + 0.03;
        let wall = w
            .create_body(if moving {
                BodyDesc2d {
                    linear_velocity: -Vec2::X * (travel * 64.0),
                    ..BodyDesc2d::kinematic_at(Vec2::X * wall_x)
                }
            } else {
                BodyDesc2d::static_at(Vec2::X * wall_x)
            })
            .unwrap();
        w.attach_shape(
            wall,
            ShapeDesc2d::new(Shape2d::Box(
                baryx_geom2d::Box2d::try_new(Vec2::new(0.005, 1.0)).unwrap(),
            )),
        )
        .unwrap();
        w.step(1.0 / 64.0).unwrap();
        let gap = w.body_transform(wall).unwrap().p.x - w.body_transform(id).unwrap().p.x - radius;
        assert!(gap >= -0.001, "{radius} {bullet} {moving}: {gap}");
    }

    // Awake BVH margin tracks speculative_distance across set_config and rollback.
    let mut w = World2d::new();
    let mut before = World2dSnapshot::default();
    w.capture_snapshot(&mut before);
    w.set_config(SolverConfig {
        speculative_distance: 0.1,
        ..*w.config()
    })
    .unwrap();
    assert_eq!(w.awake_bvh.margin(), 0.2);
    w.restore_snapshot(&before).unwrap();
    assert_eq!(w.awake_bvh.margin(), 0.04);
}
