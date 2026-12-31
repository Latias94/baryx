use super::*;

#[cfg(test)]
#[test]
fn static_overlap_rebinds_edits_reuse_and_restore() {
    let mut w = World2d::new();
    let rect = |r| Shape2d::Box(baryx_geom2d::Box2d::try_new(Vec2::splat(r)).unwrap());
    let position = Vec2::X * 1.5;
    let b = w.create_body(BodyDesc2d::static_at(position)).unwrap();
    let id = w.attach_shape(b, ShapeDesc2d::new(rect(1.))).unwrap();
    let check = |w: &World2d, expected: &[ShapeId]| {
        let mut hits = Vec::new();
        w.overlap_shape(
            &rect(0.75),
            Transform2::IDENTITY,
            QueryFilter2d::ALL,
            &mut hits,
        )
        .unwrap();
        assert_eq!(hits, expected);
    };
    w.sync_queries().unwrap();
    check(&w, &[id]);
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    w.replace_shape(id, rect(0.25)).unwrap();
    check(&w, &[]);
    w.sync_queries().unwrap();
    check(&w, &[]);
    w.destroy_body(b).unwrap();
    w.sync_queries().unwrap();
    check(&w, &[]);
    let b = w.create_body(BodyDesc2d::static_at(position)).unwrap();
    let other = w.attach_shape(b, ShapeDesc2d::new(rect(1.))).unwrap();
    assert_eq!(id.index, other.index);
    assert_ne!(id, other);
    w.sync_queries().unwrap();
    check(&w, &[other]);
    w.restore_snapshot(&snapshot).unwrap();
    check(&w, &[id]);
    w.sync_queries().unwrap();
    check(&w, &[id]);
    w.set_shape_filter(id, CollisionFilter::NONE).unwrap();
    w.sync_queries().unwrap();
    check(&w, &[]);
}

#[test]
fn unplaced_awake_proxy_returns_after_kinematic_overflow() {
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::kinematic_at(Vec2::ZERO)).unwrap();
    let id = w
        .attach_shape(
            b,
            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.5e38).unwrap())),
        )
        .unwrap();
    w.set_kinematic_target(b, Vec2::new(2e38, 0.), Rot2::IDENTITY)
        .unwrap();
    w.step_with_scheduler(1., &InlineScheduler).unwrap();
    assert_eq!(w.awake_bvh.active_count(), 0);
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    for replay in [false, true] {
        if replay {
            w.restore_snapshot(&snapshot).unwrap();
        }
        w.set_kinematic_target(b, Vec2::ZERO, Rot2::IDENTITY)
            .unwrap();
        w.step_with_scheduler(1., &InlineScheduler).unwrap();
        assert_eq!(w.awake_bvh.active_count(), 1);
        assert!(!w.has_unplaced_awake_proxies);
        let mut hits = Vec::new();
        w.query_aabb(
            Aabb2::new(-Vec2::ONE, Vec2::ONE),
            QueryFilter2d::ALL,
            &mut hits,
        )
        .unwrap();
        assert_eq!(hits, [id]);
    }
}

#[test]
fn rotated_offset_capsule_matches_corner_oracle() {
    use baryx_geom2d::{Box2d, Capsule2d, LinearRoundedBoxSweep2d};
    let q = Rot2 {
        cos: core::f32::consts::FRAC_1_SQRT_2,
        sin: core::f32::consts::FRAC_1_SQRT_2,
    };
    let cap = Shape2d::Capsule(
        Capsule2d::try_from_segment(
            Vec2::new(100000., -100000.),
            Vec2::new(100002., -99998.),
            0.498,
        )
        .unwrap(),
    );
    let d = -Vec2::Y * 8.;
    let sweep = LinearRoundedBoxSweep2d::new(&cap, q, d).unwrap();
    // The lower cap travels down x = 200000 cos(45°) from y = 0.
    // Intersect its center line with the circle around the top right corner.
    let x = 200000. * f64::from(q.cos);
    let r = f64::from(0.498_f32);
    let rect = Box2d::try_new(Vec2::ONE).unwrap();
    assert!(f64::from(sweep.bounds().min.x) <= x - r);
    assert!(f64::from(sweep.bounds().max.x) >= x + r);
    let center = Vec2::new(141_419.86, -4.);
    let side = x - f64::from(center.x) - 1.;
    let expected = (3. - baryx_foundation::math::sqrt_f64(r * r - side * side)) / 8.;
    let mut w = World2d::new();
    let b = w.create_body(BodyDesc2d::static_at(center)).unwrap();
    w.attach_shape(b, ShapeDesc2d::new(Shape2d::Box(rect)))
        .unwrap();
    for synced in [false, true] {
        if synced {
            w.sync_queries().unwrap();
        }
        let hit = w
            .cast_shape(&cap, Transform2 { p: Vec2::ZERO, q }, d, QueryFilter2d::ALL)
            .unwrap()
            .unwrap();
        assert!((f64::from(hit.fraction) - expected).abs() < 1.0e-7);
        assert!((f64::from(hit.contact_normal.x) - side / r).abs() < 1.0e-6);
    }
    for margin in [-1e-4, -1e-8, 0., 1e-8, 1e-4] {
        let offset = DVec2::new(x - 1. - r + margin, -4.);
        let result = sweep.cast_box(rect, offset);
        if margin.abs() < 1e-6 {
            assert!(result.is_none());
        } else if margin < 0. {
            assert_eq!(result, Some(None));
        } else {
            let reach = baryx_foundation::math::sqrt_f64(r * r - (r - margin) * (r - margin));
            let hit = result.unwrap().unwrap();
            assert!((f64::from(hit.fraction) - (3. - reach) / 8.).abs() < 1e-7);
        }
    }
}

#[test]
fn recycled_roots_transaction_and_aborted_step() {
    let mut w = World2d::new();
    let mut snap = World2dSnapshot::default();
    assert_eq!(
        w.restore_snapshot(&snap),
        Err(PhysicsError::InvalidParameter)
    );
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, circle()).unwrap();
    let mut joints = Arc::default();
    w.joints.capture_into(&mut joints);
    let mut contacts = Arc::default();
    w.sleeping_contacts.capture_into(&mut contacts);
    w.capture_snapshot(&mut snap);
    assert_eq!(Arc::strong_count(&joints), 3);
    assert_eq!(Arc::strong_count(&contacts), 3);
    w.recycle_snapshot(&mut snap);
    assert_eq!(Arc::strong_count(&joints), 2);
    assert_eq!(Arc::strong_count(&contacts), 2);
    assert_eq!(Arc::strong_count(&w.compounds), 1);
    let other = w.create_body(BodyDesc2d::static_at(Vec2::X * 0.9)).unwrap();
    w.attach_shape(other, circle()).unwrap();
    w.step(1. / 60.).unwrap();
    let candidates = w.candidate_pairs.clone();
    assert!(!candidates.is_empty());
    assert!(
        w.try_sync_transaction(|world| {
            world.candidate_pairs.clear();
            Err::<(), _>(())
        })
        .is_err()
    );
    assert_eq!(w.candidate_pairs, candidates);
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut step = w.begin_step(1. / 60.).unwrap();
    assert!(step.continue_step_batched(0).unwrap());
    step.abort_step().unwrap();
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}

#[test]
fn material_geometry_and_checked_mobility() {
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let mut d = circle();
    d.user_data = u64::MAX;
    d.local_transform.p = Vec2::X;
    d.material_id = 9;
    let shape = w.attach_shape(id, d).unwrap();
    assert!(matches!(
        w.query_view(),
        Err(PhysicsError::InvalidParameter)
    ));
    w.sync_queries().unwrap();
    w.query_view().unwrap();
    w.set_shape_tangent_speed(shape, 4.).unwrap();
    w.set_shape_material(shape, 0.5, 0.2, 0.3).unwrap();
    w.replace_shape(shape, Shape2d::Circle(Circle2d::try_new(1.).unwrap()))
        .unwrap();
    let d = w.shape(shape).unwrap();
    assert_eq!(
        (
            d.friction,
            d.restitution,
            d.rolling_resistance,
            d.tangent_speed
        ),
        (0.5, 0.2, 0.3, 4.)
    );
    assert_eq!(
        (d.local_transform.p, d.user_data, d.material_id),
        (Vec2::X, u64::MAX, 9)
    );
    assert!(w.query_view().is_err());
    assert_eq!(
        w.inverse_mass_at_point(id, Vec2::X, Vec2::X * 3.),
        w.inverse_mass_at_point(id, Vec2::X, Vec2::X)
    );
    assert_eq!(
        w.try_inverse_mass_at_point(id, Vec2::ZERO, Vec2::ZERO),
        Err(PhysicsError::InvalidParameter)
    );
    w.set_body_sleeping(id, true).unwrap();
    assert_eq!(w.body_sleep_time(id), Some(w.config.sleep_time_threshold));
    w.step(1. / 60.).unwrap();
    assert!(
        w.moved_bodies()
            .iter()
            .any(|m| m.body_id == id && m.went_to_sleep)
    );
    w.set_body_velocity(id, Vec2::ZERO, 0.).unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
    let semantic = |w: &World2d| w.state_digest(DigestMode::Semantic).unwrap();
    let before = semantic(&w);
    w.set_gravity(Vec2::X).unwrap();
    assert_ne!(before, semantic(&w));
    let before = semantic(&w);
    w.set_body_type(id, BodyType::Kinematic).unwrap();
    assert_ne!(before, semantic(&w));
    for kind in [BodyType::Kinematic, BodyType::Static, BodyType::Dynamic] {
        w.set_body_type(id, kind).unwrap();
        if kind == BodyType::Dynamic {
            w.set_body_enabled(id, false).unwrap();
        }
        let err = Err(PhysicsError::InvalidParameter);
        if kind != BodyType::Kinematic {
            assert_eq!(w.set_body_velocity(id, Vec2::X, 0.), err);
        }
        assert_eq!(w.apply_force(id, Vec2::X), err);
        assert_eq!(w.apply_impulse(id, Vec2::X), err);
        assert_eq!(w.apply_force_at_point(id, Vec2::X, Vec2::ZERO), err);
        assert_eq!(w.apply_impulse_at_point(id, Vec2::X, Vec2::ZERO), err);
        assert_eq!(w.apply_torque(id, 1.), err);
        assert_eq!(w.apply_angular_impulse(id, 1.), err);
        assert_eq!(w.set_body_gravity_scale(id, 1.), err);
        assert_eq!(w.set_body_damping(id, 0., 0.), err);
        assert_eq!(w.set_body_bullet(id, true), err);
        assert_eq!(w.set_body_can_sleep(id, true), err);
        assert_eq!(w.set_body_mass_properties(id, 1., Vec2::ZERO, 1.), err);
    }
}

#[test]
fn soft_sleep_correction_enters_awake_sensor() {
    let mut w = World2d::new();
    let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(id, circle()).unwrap();
    let sensor = w
        .create_body(BodyDesc2d::kinematic_at(Vec2::X * 1.02))
        .unwrap();
    let mut d = circle();
    d.is_sensor = true;
    w.attach_shape(sensor, d).unwrap();
    w.set_body_sleeping(id, true).unwrap();
    w.sync_queries().unwrap();
    w.reconcile_body_state(
        id,
        Transform2 {
            p: Vec2::X * 0.05,
            q: Rot2::IDENTITY,
        },
        Vec2::ZERO,
        0.,
        Default::default(),
    )
    .unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
}

#[test]
fn checked_combiner_and_wide_hook_latch() {
    struct Hook;
    impl PhysicsHooks2d for Hook {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn ordered_pre_solve(&self, _: ContactContext2d, _: &mut SolverContact2d, latch: &mut u64) {
            *latch = u64::MAX;
        }
    }
    let mut w = World2d::new();
    let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::static_at(Vec2::X * 0.9)).unwrap();
    let mut d = circle();
    d.user_data = u64::MAX;
    let x = w.attach_shape(a, d).unwrap();
    let y = w.attach_shape(b, circle()).unwrap();
    w.set_friction_combiner(Some(|_, a, _, b| {
        assert_eq!((a, b), (u64::MAX, 0));
        f32::NAN
    }))
    .unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(w.step(1. / 60.), Err(PhysicsError::NonFinite));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    w.set_friction_combiner(Some(|_, _, _, _| -1.)).unwrap();
    assert_eq!(w.step(1. / 60.), Err(PhysicsError::InvalidParameter));
    w.set_friction_combiner(None).unwrap();
    w.set_restitution_combiner(Some(|_, _, _, _| 1.1)).unwrap();
    assert_eq!(w.step(1. / 60.), Err(PhysicsError::InvalidParameter));
    w.set_restitution_combiner(None).unwrap();
    w.step_with_hooks(1. / 60., &InlineScheduler, &Hook)
        .unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut dst = World2d::new();
    dst.decode_binary_state(&bytes).unwrap();
    assert_eq!(dst.one_way_latch(x, y), u64::MAX);
}
