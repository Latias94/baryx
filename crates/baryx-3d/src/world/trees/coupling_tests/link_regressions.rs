use super::*;

#[cfg(feature = "f64-world")]
#[test]
fn link_contact_cancels_large_rigid_fixture_translation_before_narrowing() {
    let mut w = World3dF64::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let b = w
        .create_body(BodyDesc3d::static_at(DVec3::X * (-99_999_997.)))
        .unwrap();
    let shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    let mut d = shape.clone();
    d.local_transform.p = Vec3::X * 100_000_000.;
    w.attach_shape(b, d).unwrap();
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE));
    let id = w
        .create_articulation_at(
            ArticulationTree::new(base, Transform3::IDENTITY).unwrap(),
            DVec3::X * 3.75,
        )
        .unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, shape).unwrap();
    struct InitialGap(::core::cell::Cell<Option<f32>>);
    impl PhysicsHooks3d for InitialGap {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            if self.0.get().is_none() {
                self.0.set(Some(c.separation));
            }
        }
    }
    let hook = InitialGap(Default::default());
    w.step_with_hooks(1. / 60., &InlineScheduler, &hook)
        .unwrap();
    assert_eq!(hook.0.get(), Some(-0.25));
    assert!(w.articulation_link_pose(link).unwrap().p.x > 3.75);
}

#[test]
fn rigid_bridge_rolls_back_all_connected_trees_only() {
    let mut w = world();
    for x in [-1., 1., 8.] {
        moving_link(&mut w, Vec3::X * x, Vec3::ZERO, Vec3::ZERO, ball(0.5));
    }
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.attach_shape(id, ball(0.5)).unwrap();
    w.step(0.01).unwrap();
    let t = &mut w.s.trees;
    assert_eq!(t.order.len(), 2);
    for e in &mut t.entries {
        e.tree.checkpoint_step();
        e.tree
            .apply_external_impulse(0, Vec3::ZERO, Vec3::X, Vec3::ZERO)
            .unwrap();
    }
    let mut states = [BodyState3d::default()];
    t.transaction.rigid[0] = Some(states[0]);
    states[0].lin_vel = Vec3::Y;
    t.entries[0].quarantine(&mut w.events);
    t.transaction
        .rollback(0, &mut t.entries, &mut states, &mut t.late);
    assert_eq!(states[0].lin_vel, Vec3::ZERO);
    assert_eq!(
        t.entries[1].tree.link_velocity(0).unwrap().linear,
        Vec3::ZERO
    );
    assert!(!t.entries[1].quarantined);
    assert_eq!(t.entries[2].tree.link_velocity(0).unwrap().linear, Vec3::X);
}
#[test]
fn quarantined_links_are_absent_from_live_and_frozen_queries() {
    let mut w = world();
    let mut shape = ball(0.5);
    shape.is_sensor = true;
    let link = moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, shape);
    let ray = Ray3d {
        origin: -Vec3::X,
        dir: Vec3::X,
        max_t: 2.,
    };
    let filter = CollisionFilter::default();
    let hit = w.cast_ray_all_targets(ray, filter).unwrap().unwrap();
    assert!(hit.is_sensor);
    let index = w.s.trees.index(link.0).unwrap();
    w.s.trees.entries[index].quarantined = true;
    let frozen = w.capture_query_snapshot();
    assert_eq!(w.shape_owner(hit.shape_id), None);
    assert_eq!(frozen.shape_owner(hit.shape_id), None);
    assert!(w.cast_ray_all_targets(ray, filter).unwrap().is_none());
    assert!(frozen.cast_ray_all_targets(ray, filter).unwrap().is_none());
    let mut count = 0;
    w.visit_articulation_shapes_in_aabb(
        Vec3::ZERO,
        Aabb3::new(-Vec3::ONE, Vec3::ONE),
        filter,
        |_, _, _, _| count += 1,
    )
    .unwrap();
    assert_eq!(count, 0);
}
#[test]
fn large_link_pivot_retains_half_meter_load_arm() {
    let pivot = Vec3::X * 16_777_216.;
    let mut target = TreeStep::Coupled([0.; 6]);
    target
        .add_load(pivot, pivot, Vec3::X * 0.5, Vec3::Y, Vec3::ZERO)
        .unwrap();
    assert!(matches!(
        target,
        TreeStep::Coupled([0., 0., 0.5, 0., 1., 0.])
    ));
}

#[test]
fn failed_bounds_restore_rebased_peer_and_published_rigid() {
    let mut w = world();
    for x in [-1., 1.] {
        moving_link(&mut w, Vec3::X * x, Vec3::ZERO, Vec3::ZERO, ball(0.5));
    }
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.attach_shape(id, ball(0.5)).unwrap();
    w.step(0.01).unwrap();
    let t = &mut w.s.trees;
    let origin = t.entries[0].origin;
    let pose = t.entries[0].tree.link_world_pose(0).unwrap();
    for e in &mut t.entries {
        e.tree.checkpoint_step();
    }
    t.entries[0].tree.states[0].world.p.x = 32.;
    t.entries[1].tree.states[0].world.p.x = f32::NAN;
    let mut states = [BodyState3d::default()];
    t.transaction.rigid[0] = Some(states[0]);
    states[0].delta_pos = Vec3::Y;
    t.finish_tick(0.01, w.s.config, Vec3::ZERO, &mut w.events, &mut states)
        .unwrap();
    assert!(t.entries[1].quarantined);
    assert_eq!(t.entries[0].origin, origin);
    assert_eq!(t.entries[0].tree.link_world_pose(0).unwrap(), pose);
    assert_eq!(states[0].delta_pos, Vec3::ZERO);
    assert_eq!(t.restored_rigids(), &[0]);
}
#[test]
fn concentric_hinges_keep_early_curvature_for_eccentric_fixture() {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    for (parent, axis) in [Vec3::Z, Vec3::Y].into_iter().enumerate() {
        tree.add_link(
            parent,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Revolute {
                axis,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    }
    let mut path = ArticulationSweep::default();
    path.record(&tree, DVec3::ZERO, true).unwrap();
    for link in 1..=2 {
        tree.set_joint_state(
            link,
            JointState {
                position: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
    }
    path.record(&tree, DVec3::ZERO, false).unwrap();
    let error = path.chord_error(2, 10.).unwrap();
    assert!(error > 1.25);
    assert_eq!(path.chord_error(2, 0.).unwrap(), 0.);
    path.record(&tree, DVec3::ZERO, false).unwrap();
    assert_eq!(path.chord_error(2, 10.).unwrap(), error);
    path.prepare_grid(&tree, 64).unwrap();
    let actual = path.pivot(&tree, 2, 0.25).unwrap().q.rotate(Vec3::X * 10.);
    let expected = Quat::from_axis_angle(Vec3::Z, 0.25)
        .rotate(Quat::from_axis_angle(Vec3::Y, 0.25).rotate(Vec3::X * 10.));
    assert!((actual - expected).length() < 1e-4);
}

#[test]
fn unloading_stop_response_matches_velocity_scatter() {
    let (mut tree, link) = slider_at_stop();
    let end = (link, Vec3::ZERO);
    tree.apply_contact_impulse(end, None, -Vec3::X * 1.5, Vec3::ZERO)
        .unwrap();
    for expected in [0., 0.5] {
        let response = tree.contact_response(end, None, Vec3::X, false).unwrap();
        let before = tree.link_velocity(link).unwrap().linear.x;
        tree.apply_contact_impulse(end, None, Vec3::X, Vec3::ZERO)
            .unwrap();
        let after = tree.link_velocity(link).unwrap().linear.x;
        assert_eq!(after - before, response);
        assert_eq!(response, expected);
    }
}
#[test]
fn failed_second_tree_stage_does_not_publish_first_impulse() {
    let mut w = world();
    for x in [0., 1.] {
        moving_link(&mut w, Vec3::X * x, Vec3::ZERO, Vec3::ZERO, ball(0.5));
    }
    w.step(0.01).unwrap();
    let t = &mut w.s.trees;
    let row = &mut t.rows[0];
    let End::Link {
        arm, tree: second, ..
    } = &mut row.ends[1]
    else {
        unreachable!()
    };
    *arm = Vec3::splat(f32::NAN);
    let second = *second;
    t.transaction.response.invalidate();
    let mut v = Velocities {
        scratch: &mut t.transaction.response,
        row: 0,
        entries: &mut t.entries,
        targets: &mut t.targets,
        awake: &mut [],
        late: &mut [],
        failed_tree: None,
    };
    assert!(row.apply(&mut v, Vec3::X, Vec3::ZERO).is_err());
    assert_eq!(v.failed_tree, Some(second));
    for e in v.entries.iter() {
        assert_eq!(e.tree.link_velocity(0).unwrap().linear, Vec3::ZERO);
    }
}

#[test]
fn stopped_floating_link_invalidates_old_hits_and_intercepts_later_crossing_bullet() {
    for (x, expected) in [(2., -0.5), (8., 2.)] {
        let mut w = world();
        let link = moving_link(&mut w, Vec3::ZERO, Vec3::X * 100., Vec3::ZERO, ball(0.4));
        // The head-on impact stops the root at x=2, t=0.2. The crossing is at t=0.8.
        // The small bullets have disjoint swept boxes after the first stop.
        bullet(&mut w, Vec3::X * 4.5, -Vec3::X * 100., 0.1);
        let later = bullet(&mut w, Vec3::new(x, -8., 0.), Vec3::Y * 100., 0.1);
        w.step(0.1).unwrap();
        assert!(w.events.quarantined.is_empty());
        let root = w.articulation_link_pose(link).unwrap().p;
        assert!((root.x - 2.).abs() < 1e-3, "{root:?}");
        let p = w.body_transform(later).unwrap().p;
        assert!((p.y - expected).abs() < 1e-3, "{p:?}");
    }
}

#[test]
fn bullet_stop_restores_continuous_spherical_twist_for_binary_replay() {
    for initial in [0., 3.05] {
        let mut w = world();
        let body = LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE);
        let mut tree = ArticulationTree::new(Base::Floating(body), Transform3::IDENTITY).unwrap();
        tree.add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Spherical {
                swing_limit: None,
                twist_limit: Some((-1., 3.13)),
                drive: None,
            },
            JointState {
                orientation: Quat::from_axis_angle(Vec3::X, initial),
                velocity: Vec3::X * 4.,
                ..Default::default()
            },
        )
        .unwrap();
        tree.set_joint_soft_limit(1, crate::ArticulationSoftLimit::new(0.001, 0.))
            .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let root = w.articulation_link(id, 0).unwrap();
        w.attach_articulation_shape(root, ball(0.25)).unwrap();
        bullet(&mut w, -Vec3::X * 2.5, Vec3::X * 40., 0.25);
        w.step(0.1).unwrap();
        assert!(w.events.quarantined.is_empty());
        let t = &w.s.trees.entries[0].tree;
        let angle = t.soft_twist_branch[1].unwrap();
        assert!((angle - (initial + 0.2)).abs() < 1e-3, "{angle}");
        assert!(crate::articulation::verify_soft_twist_branch_matches(
            t.states[1].joint.orientation,
            angle
        ));
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut copy = world();
        copy.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            copy.state_digest(DigestMode::ExactInternal).unwrap(),
            w.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[test]
fn oversized_link_sensor_cannot_hold_one_way_passage_open() {
    let mut w = world();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let platform = w
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
            )),
        )
        .unwrap();
    w.set_one_way_surface(platform, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    let link = moving_link(&mut w, Vec3::Y, Vec3::ZERO, Vec3::ZERO, ball(0.5));
    let mut sensor = ball(2.);
    sensor.is_sensor = true;
    w.attach_articulation_shape(link, sensor).unwrap();
    w.request_articulation_drop_through(link, platform).unwrap();
    w.step(0.01).unwrap();
    assert!(w.s.passage.links.is_empty());
}

#[test]
fn unrelated_extra_substeps_preserve_finished_link_warm_start() {
    let run = |extra| {
        let mut w = world();
        let floor = w.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
        w.attach_shape(floor, ball(0.5)).unwrap();
        moving_link(&mut w, Vec3::ZERO, -Vec3::Y * 2., Vec3::ZERO, ball(0.5));
        let mut d = BodyDesc3d::dynamic_at(Vec3::X * 10.);
        d.extra_substeps = extra;
        let other = w.create_body(d).unwrap();
        w.attach_shape(other, ball(0.5)).unwrap();
        w.step(0.01).unwrap();
        assert_eq!(w.s.trees.entries[0].steps, 1);
        assert_eq!(w.s.trees.cache.len(), 1);
        let c = w.s.trees.cache[0];
        assert!(c.lambda > 0.);
        (c.lambda, c.last_h, c.tangent, c.angular)
    };
    assert_eq!(run(0), run(4));
}

#[test]
fn late_link_bounds_failure_discards_only_rolled_back_solved_callbacks() {
    #[derive(Default)]
    struct Hook(::core::cell::RefCell<Vec<[BodyId; 2]>>);
    impl PhysicsHooks3d for Hook {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.report_solved = true;
        }
        fn on_contact_solved(&self, pair: ContactContext3d, _: ContactImpulse3d) {
            self.0.borrow_mut().push([pair.a.1, pair.b.1]);
        }
    }
    let hook = Hook::default();
    let mut w = world();
    let links = [0., 5.].map(|x| {
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::X * x - Vec3::Y))
            .unwrap();
        w.attach_shape(floor, ball(0.5)).unwrap();
        moving_link(&mut w, Vec3::X * x, -Vec3::Y * 2., Vec3::ZERO, ball(0.5))
    });
    let dt = 0.01;
    w.prepare_step_stages(dt).unwrap();
    for stage in [
        TaskKind::BroadPhasePairs,
        TaskKind::NarrowPhaseCollide,
        TaskKind::SolverGang,
    ] {
        w.execute_step_stage(
            stage,
            dt,
            &InlineScheduler,
            &AllowAllContactFilter,
            Some(&hook),
        )
        .unwrap();
    }
    assert_eq!(w.s.trees.solved.len(), 2);
    w.s.trees.entries[0].tree.states[0].world.p.x = f32::NAN;
    w.execute_step_stage(
        TaskKind::FinalizeBodies,
        dt,
        &InlineScheduler,
        &AllowAllContactFilter,
        Some(&hook),
    )
    .unwrap();
    w.commit_step_stages(Some(&hook)).unwrap();
    assert_eq!(w.events.quarantined[0].body_id, links[0].0.body());
    let calls = hook.0.borrow();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].contains(&links[1].0.body()));
}

#[test]
fn link_shape_opt_in_and_solved_requests_are_independent() {
    #[derive(Default)]
    struct Hook(::core::cell::Cell<usize>, ::core::cell::Cell<usize>, bool);
    impl PhysicsHooks3d for Hook {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            assert!(c.articulation_links.iter().any(Option::is_some));
            self.0.set(self.0.get() + 1);
            c.report_solved = self.2;
        }
        fn on_contact_solved(&self, _: ContactContext3d, load: ContactImpulse3d) {
            assert!(load.load > 0.);
            self.1.set(self.1.get() + 1);
        }
    }
    for report in [false, true] {
        let mut w = world();
        for i in 0..3 {
            let p = Vec3::X * (i as f32 * 4.);
            let floor = w.create_body(BodyDesc3d::static_at(p - Vec3::Y)).unwrap();
            let mut rigid = ball(0.5);
            rigid.enable_contact_hooks = i == 1;
            w.attach_shape(floor, rigid).unwrap();
            let mut shape = ball(0.5);
            shape.enable_contact_hooks = i == 2;
            moving_link(&mut w, p, -Vec3::Y * 2., Vec3::ZERO, shape);
        }
        let h = Hook(Default::default(), Default::default(), report);
        w.step_with_hooks(0.01, &InlineScheduler, &h).unwrap();
        assert_eq!(h.0.get(), 2);
        assert_eq!(h.1.get(), if report { 2 } else { 0 });
        assert_eq!(w.s.trees.solved.len(), h.1.get());
    }
}

#[test]
fn mid_substep_link_sensor_distinguishes_pass_and_overlap() {
    struct Sensor;
    impl PhysicsHooks3d for Sensor {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.mode = ContactResponseMode::Sensor;
        }
    }
    for pass in [true, false] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 8,
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let wall = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut rigid = ball(0.2);
        rigid.enable_contact_hooks = true;
        let sid = w.attach_shape(wall, rigid).unwrap();
        let speed = if pass { 120. } else { 60. };
        let link = moving_link(&mut w, -Vec3::X, Vec3::X * speed, Vec3::ZERO, ball(0.15));
        w.step_with_hooks(1. / 60., &InlineScheduler, &Sensor)
            .unwrap();
        let events = &w.events().sensors;
        assert_eq!(events.len(), if pass { 2 } else { 1 }, "pass={pass}");
        assert!(events[0].entered);
        assert!([events[0].sensor_shape, events[0].visitor_shape].contains(&sid));
        assert!([events[0].sensor_body, events[0].visitor_body].contains(&link.0.body()));
        if pass {
            assert_eq!(
                events[1],
                SensorEvent {
                    entered: false,
                    ..events[0]
                }
            );
        }
        assert_eq!(w.s.sensors.prev.len(), usize::from(!pass));
        w.step_with_hooks(1. / 60., &InlineScheduler, &Sensor)
            .unwrap();
        assert!(w.events().sensors.is_empty());
    }
}

#[test]
fn zero_mass_ccd_probe_does_not_report_a_link_impulse() {
    #[derive(Default)]
    struct Hook(::core::cell::Cell<bool>, ::core::cell::Cell<bool>);
    impl PhysicsHooks3d for Hook {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            self.0.set(true);
            c.mass_scale.inv_mass = [0.; 2];
            c.mass_scale.inv_inertia = [0.; 2];
            c.report_solved = true;
        }
        fn on_contact_solved(&self, _: ContactContext3d, _: ContactImpulse3d) {
            self.1.set(true);
        }
    }
    let mut w = world();
    let mut desc = ball(0.3);
    desc.enable_contact_hooks = true;
    let link = moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, desc);
    let body = bullet(&mut w, -Vec3::X * 2., Vec3::X * 240., 0.1);
    let h = Hook::default();
    w.step_with_hooks(1. / 60., &InlineScheduler, &h).unwrap();
    assert!(h.0.get());
    assert!(!h.1.get());
    assert!(w.events().quarantined.is_empty());
    assert_eq!(
        w.articulation_link_velocity(link).unwrap().linear,
        Vec3::ZERO
    );
    assert_eq!(w.body_velocity(body).unwrap().0, Vec3::X * 240.);
}

#[test]
fn link_collider_hook_flag_has_a_structured_diff() {
    let [a, b] = [false, true].map(|enabled| {
        let mut w = world();
        let mut d = ball(0.25);
        d.enable_contact_hooks = enabled;
        moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, d);
        w
    });
    assert!(matches!(
        crate::diff_world_state_3d(&a, &b),
        Some(crate::WorldStateDiff3d::ArticulationField {
            link: 0,
            field: "collider.enable_contact_hooks",
            a_bits: 0,
            b_bits: 1,
            ..
        })
    ));
}

#[test]
fn awake_link_rigid_and_link_link_pairs_share_the_rollback_budget() {
    let mut w = world();
    let floor = w.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
    w.attach_shape(floor, ball(0.5)).unwrap();
    for p in [Vec3::ZERO, Vec3::Y] {
        moving_link(&mut w, p, Vec3::ZERO, Vec3::ZERO, ball(0.5));
    }
    for _ in 0..2 {
        assert_eq!(w.count_awake_candidate_pairs_up_to(2), Ok(2));
        assert_eq!(
            w.validate_rollback_capacity(4, 4, 1, 2),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(w.validate_rollback_capacity(4, 4, 2, 2), Ok(()));
        w.sync_queries().unwrap();
    }
    w.reserve_rollback_capacity(4, 4, 1, 2).unwrap();
    assert_eq!(w.step(0.01), Err(PhysicsError::CapacityExceeded));
    w.reserve_rollback_capacity(4, 4, 2, 2).unwrap();
    w.step(0.01).unwrap();
}

#[test]
fn zero_link_response_discards_cached_load_and_hit() {
    #[derive(Default)]
    struct Zero(::core::cell::Cell<Option<f32>>);
    impl PhysicsHooks3d for Zero {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.mass_scale.inv_mass = [0.; 2];
            c.mass_scale.inv_inertia = [0.; 2];
            c.report_solved = true;
        }
        fn on_contact_solved(&self, _: ContactContext3d, impulse: ContactImpulse3d) {
            self.0.set(Some(impulse.load));
        }
    }
    let mut w = world();
    let floor = w.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
    let mut sh = ball(0.5);
    sh.enable_hit_events = true;
    w.attach_shape(floor, sh).unwrap();
    let link = moving_link(&mut w, Vec3::ZERO, -Vec3::Y * 2., Vec3::ZERO, ball(0.5));
    w.step(0.01).unwrap();
    assert!(w.s.trees.cache[0].lambda > 0.);
    w.apply_articulation_link_impulse(link, Vec3::ZERO, -Vec3::Y * 3., Vec3::ZERO)
        .unwrap();
    let h = Zero::default();
    w.step_with_hooks(0.01, &InlineScheduler, &h).unwrap();
    assert_eq!(w.s.trees.cache[0].lambda, 0.);
    assert_eq!(h.0.get(), Some(0.));
    assert!(
        !w.events()
            .contacts
            .iter()
            .any(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
    );
}

#[test]
fn normal_impulse_on_eccentric_link_creates_tangential_slip() {
    let mut w = world();
    let mut target = ball(0.5);
    target.local_transform.p = Vec3::Y;
    target.friction = 1.;
    let link = moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, target);
    let source = bullet(&mut w, Vec3::new(-2., 1., 0.), Vec3::X * 240., 0.5);
    w.step(1. / 60.).unwrap();
    let (v, omega) = w.body_velocity(source).unwrap();
    let t = w.articulation_link_velocity(link).unwrap();
    // Initial y slip is zero. Normal torque on the link alone produces slip.
    assert!(v.y > 0. && t.linear.y < 0., "{v:?} {t:?}");
    assert!((v.y + 0.5 * omega.z - (t.linear.y - 0.5 * t.angular.z)).abs() < 1e-3);
}

#[test]
fn scaled_link_load_is_reported_but_cannot_seed_identity_response() {
    struct Scale;
    impl PhysicsHooks3d for Scale {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.mass_scale.inv_mass = [1. / 1024.; 2];
        }
    }
    let run = |enable_warm_starting| {
        let mut w = world();
        w.set_config(SolverConfig {
            enable_warm_starting,
            ..*w.config()
        })
        .unwrap();
        w.set_gravity(-Vec3::Y * 8.).unwrap();
        let floor = w.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
        w.attach_shape(floor, ball(0.5)).unwrap();
        let link = moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, ball(0.5));
        w.step_with_hooks(1. / 64., &InlineScheduler, &Scale)
            .unwrap();
        let cache = w.s.trees.cache[0];
        assert!(cache.lambda > 0.);
        assert_eq!(cache.last_h, 0.);
        w.step(1. / 64.).unwrap();
        (
            w.articulation_link_pose(link).unwrap().p,
            w.articulation_link_velocity(link).unwrap().linear,
        )
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn tree_iterations_follow_only_the_contact_endpoint() {
    let run = |extra, near, distance| {
        let mut w = world();
        let link = moving_link(
            &mut w,
            Vec3::ZERO,
            Vec3::new(1., -3., 0.),
            Vec3::Z * 2.,
            ball(0.5),
        );
        let mut d = BodyDesc3d::dynamic_at(-Vec3::Y * 0.94);
        d.extra_solver_iterations = near;
        let id = w.create_body(d).unwrap();
        w.attach_shape(id, ball(0.5)).unwrap();
        let mut far = BodyDesc3d::dynamic_at(Vec3::X * distance);
        far.extra_solver_iterations = extra;
        let other = w.create_body(far).unwrap();
        w.attach_shape(other, ball(0.5)).unwrap();
        w.step(0.01).unwrap();
        let t = &w.s.trees;
        assert_eq!(
            t.transaction.response.rows[0].iters,
            1 + near.max(w.s.config.extra_solver_iterations)
        );
        let c = t.cache[0];
        assert!(c.lambda > 0.);
        (
            c.lambda,
            c.tangent,
            w.body_velocity(id),
            w.articulation_link_velocity(link).unwrap(),
            w.articulation_link_pose(link).unwrap(),
        )
    };
    // The global pass limit grows for the first unrelated island. The
    // second island runs its iterations in a separate local group.
    for distance in [4., 100.] {
        assert_eq!(run(0, 0, distance), run(9, 0, distance));
        assert_eq!(run(0, 3, distance), run(9, 3, distance));
    }
}

#[test]
fn relax_rotates_anisotropic_rigid_inertia_with_the_contact_arm() {
    let mut w = world();
    moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, ball(0.5));
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y);
    d.angular_velocity = Vec3::Z * 100.;
    let body = w.create_body(d).unwrap();
    w.attach_shape(body, ball(0.5)).unwrap();
    let diagonal = Vec3::new(1., 4., 9.);
    w.set_body_mass_properties(body, 1., Vec3::ZERO, SymMat3::from_diagonal(diagonal))
        .unwrap();
    w.step(0.01).unwrap();
    let q = w.body_transform(body).unwrap().q;
    let (inertia, arm) = w.s.trees.rows[0]
        .ends
        .iter()
        .find_map(|e| match e {
            End::Body { inertia, arm, .. } => Some((*inertia, *arm)),
            _ => None,
        })
        .unwrap();
    assert!(abs_f32(inertia.xy) > 0.25);
    assert!((arm - q.rotate(-Vec3::Y * 0.5)).length() < 1e-6);
    for (axis, moment) in [(Vec3::X, 1.), (Vec3::Y, 4.), (Vec3::Z, 9.)] {
        let n = q.rotate(axis);
        assert!((inertia.mul_vec3(n) - n * (1. / moment)).length() < 1e-6);
    }
}

#[test]
fn stable_custom_tree_support_keeps_distant_rigid_plan() {
    let mut w = world();
    supported_chassis(&mut w);
    let far = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::X * 100.))
        .unwrap();
    w.attach_shape(far, ball(0.5)).unwrap();
    for _ in 0..3 {
        w.step(0.001).unwrap();
    }
    assert!(w.step_profile().reused_solver_plan);
    assert_eq!(w.step_profile().island_groups, 1);
}

fn slider_at_stop() -> (ArticulationTree, usize) {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let link = tree
        .add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Prismatic {
                axis: Vec3::X,
                limits: Some((0., 1.)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    (tree, link)
}

#[test]
fn world_row_recomputes_response_after_each_stop_reaction() {
    let mut w = world();
    let (tree, link) = slider_at_stop();
    let id = w.create_articulation(tree).unwrap();
    let slider = w.articulation_link(id, link).unwrap();
    w.attach_articulation_shape(slider, ball(0.5)).unwrap();
    let wall = w.create_body(BodyDesc3d::static_at(-Vec3::X)).unwrap();
    w.attach_shape(wall, ball(0.5)).unwrap();
    w.step(0.01).unwrap();
    let t = &mut w.s.trees;
    let row = &t.rows[0];
    let dir = if matches!(row.ends[0], End::Link { .. }) {
        Vec3::X
    } else {
        -Vec3::X
    };
    let mut v = Velocities {
        scratch: &mut t.transaction.response,
        row: 0,
        entries: &mut t.entries,
        targets: &mut t.targets,
        awake: &mut [],
        late: &mut [],
        failed_tree: None,
    };
    row.apply(&mut v, dir * (-1.5), Vec3::ZERO).unwrap();
    for expected in [0., 0.5] {
        let k = row.inverse(&mut v, dir, false).unwrap();
        assert_eq!(k, expected);
        let before = row.relative(&mut v, false).unwrap();
        row.apply(&mut v, dir, Vec3::ZERO).unwrap();
        let after = row.relative(&mut v, false).unwrap();
        assert_eq!((after - before).dot(dir), expected);
    }
}

#[test]
fn grouped_support_scatter_preserves_small_rate_and_stages_all_trees() {
    let mut w = world();
    let [a, b] = hinged_pair(&mut w, 2., 0., 1.);
    let other = moving_link(&mut w, Vec3::Y * 5., Vec3::ZERO, Vec3::ZERO, ball(0.5));
    let t = &mut w.s.trees;
    t.targets.resize(2, TreeStep::Coupled([0.; 6]));
    // Equal and opposite torques must cancel before rounding to f32.
    let loads = |link| {
        (
            Vec3::ZERO,
            if link == a {
                Vec3::Z * 1e9
            } else {
                -Vec3::Z * 1e9
            },
        )
    };
    t.scatter_supports(&[(0, a), (0, b)], loads).unwrap();
    assert_eq!(t.entries[0].tree.joint_state(a.1).unwrap().velocity.x, 1.);
    let failed = t.scatter_supports(&[(0, a), (1, other)], |link| {
        if link == other {
            (Vec3::splat(f32::NAN), Vec3::ZERO)
        } else {
            loads(link)
        }
    });
    assert!(failed.is_err());
    assert_eq!(t.entries[0].tree.joint_state(a.1).unwrap().velocity.x, 1.);
    assert!(matches!(t.targets[0], TreeStep::Coupled(x) if x == [0.; 6]));
}
