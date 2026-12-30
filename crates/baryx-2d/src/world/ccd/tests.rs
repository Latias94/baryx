use super::*;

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
