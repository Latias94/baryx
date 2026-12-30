use super::*;
use crate::{Base, LinkBody, World3d};
fn ball(r: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
}
fn world() -> World3d {
    World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            enable_sleeping: false,
            enable_dynamic_ccd: true,
            ..Default::default()
        },
    )
    .unwrap()
}
fn floating_tree(w: &mut World3d) -> ArticulationId {
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(1.)));
    w.create_articulation(ArticulationTree::new(base, Transform3::default()).unwrap())
        .unwrap()
}

fn moving_sphere_world() -> World3d {
    let mut source = world();
    let id = floating_tree(&mut source);
    let link = source.articulation_link(id, 0).unwrap();
    source.attach_articulation_shape(link, ball(0.5)).unwrap();
    source
        .apply_articulation_link_impulse(link, Vec3::ZERO, Vec3::X, Vec3::ZERO)
        .unwrap();
    source
}

#[test]
fn pinned_link_publications_cannot_exhaust_recycling_storage() {
    let mut w = moving_sphere_world();
    let original = Arc::clone(&w.s.trees.link_bvh);
    let mut snapshots = Vec::new();
    for _ in 0..recycle_limit(0) + 8 {
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        snapshots.push(snap);
        w.step(0.01).unwrap();
        assert!(w.s.trees.link_buffers.len() <= recycle_limit(0));
    }
    w.restore_snapshot(&snapshots[0]).unwrap();
    assert!(Arc::ptr_eq(&original, &w.s.trees.link_bvh));
}

#[test]
fn cross_world_snapshot_reuse_keeps_link_buffers_bounded() {
    let mut source = moving_sphere_world();
    let mut replica = world();
    let mut snap = World3dSnapshot::default();
    for _ in 0..64 {
        source.capture_snapshot(&mut snap);
        replica.restore_snapshot(&snap).unwrap();
        assert!(Arc::ptr_eq(
            &source.s.trees.link_bvh,
            &replica.s.trees.link_bvh
        ));
        source.step(0.01).unwrap();
        assert!(!Arc::ptr_eq(
            &source.s.trees.link_bvh,
            &replica.s.trees.link_bvh
        ));
        assert!(source.s.trees.link_buffers.len() <= 2);
        assert!(replica.s.trees.link_buffers.len() <= 1);
    }
}

#[test]
fn alternating_link_ccd_exposes_only_current_samples() {
    let mut w = moving_sphere_world();
    let link = w.articulation_link(w.s.trees.entries[0].id, 0).unwrap();
    for enabled in [true, false, true] {
        w.set_config(SolverConfig {
            enable_dynamic_ccd: enabled,
            ..*w.config()
        })
        .unwrap();
        let start = w.articulation_link_pose(link).unwrap().p;
        w.step(0.125).unwrap();
        let mut seen = 0;
        w.s.trees
            .ccd_link_sweeps(Aabb3::new(-Vec3::ONE, Vec3::ONE), |_, _, _, path| {
                seen += 1;
                assert_eq!(path.origin().offset(path.at(0.)?.p), start.to_dvec3());
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, usize::from(enabled));
        assert_eq!(w.s.trees.sweeps.len(), 1);
    }
}

#[test]
fn unchanged_and_sleeping_links_share_the_published_bvh() {
    let mut w = world();
    let id = floating_tree(&mut w);
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, ball(0.5)).unwrap();
    let published = Arc::clone(&w.s.trees.link_bvh);
    w.step(0.01).unwrap();
    assert!(Arc::ptr_eq(&published, &w.s.trees.link_bvh));
    w.s.trees.entries[0].sleeping = true;
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.step(0.01).unwrap();
    assert!(Arc::ptr_eq(&published, &w.s.trees.link_bvh));
    w.apply_articulation_link_impulse(link, Vec3::ZERO, Vec3::X, Vec3::ZERO)
        .unwrap();
    w.step(0.01).unwrap();
    assert!(!Arc::ptr_eq(&published, &w.s.trees.link_bvh));
    assert_ne!(published.root_bounds(), w.s.trees.link_bvh.root_bounds());
    w.s.trees.links_dirty = true;
    w.restore_snapshot(&snap).unwrap();
    assert!(!w.s.trees.links_dirty);
    w.step(0.01).unwrap();
    assert!(Arc::ptr_eq(&published, &w.s.trees.link_bvh));
}

#[test]
fn midstep_tree_failure_restores_rigid_and_remains_isolated() {
    check_midstep_rollback(false);
}
#[test]
fn translation_locked_rotor_rolls_back_eccentric_link_impulse() {
    check_midstep_rollback(true);
}
fn check_midstep_rollback(rotor: bool) {
    let mut w = world();
    let id = floating_tree(&mut w);
    let link = w.articulation_link(id, 0).unwrap();
    let mut shape = ball(0.5);
    shape.enable_hit_events = true;
    w.attach_articulation_shape(link, shape).unwrap();
    let mut body = BodyDesc3d::dynamic_at(Vec3::X);
    body.linear_velocity = -Vec3::X * 2.;
    let b = w.create_body(body).unwrap();
    w.attach_shape(b, ball(0.5)).unwrap();
    if rotor {
        w.set_body_mass_properties(b, 1., Vec3::Y, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();
        w.set_body_locked_axes(b, LockedAxes3d::TRANSLATION_LOCKED)
            .unwrap();
        w.apply_articulation_link_impulse(link, Vec3::ZERO, Vec3::X * 2., Vec3::ZERO)
            .unwrap();
    }
    w.step(0.01).unwrap();
    assert!(
        w.events
            .contacts
            .iter()
            .any(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
    );
    let cfg = w.s.config;
    let t = &mut w.s.trees;
    let e = &mut t.entries[0];
    e.tree.checkpoint_step();
    e.cached_aabb = Aabb3::new(Vec3::ZERO, Vec3::ZERO);
    let mut states = [BodyState3d::default()];
    t.rows[0].cache.lambda = 2.;
    t.run_until(
        &mut 0,
        usize::MAX,
        &mut states,
        cfg,
        solver::Pass::Warm,
        0,
        &mut w.events,
    )
    .unwrap();
    if rotor {
        assert_eq!(states[0].lin_vel, Vec3::ZERO);
        assert_ne!(states[0].ang_vel, Vec3::ZERO);
    } else {
        assert_ne!(states[0].lin_vel, Vec3::ZERO);
    }
    // A later response fails after successful rigid scatter in the same substep.
    for end in &mut t.rows[0].ends {
        if let End::Link { arm, .. } = end {
            arm.x = f32::NAN;
        }
    }
    t.run_until(
        &mut 0,
        usize::MAX,
        &mut states,
        cfg,
        solver::Pass::Push,
        0,
        &mut w.events,
    )
    .unwrap();
    assert!(t.entries[0].quarantined);
    assert_eq!(states[0].lin_vel, Vec3::ZERO);
    assert_eq!(states[0].ang_vel, Vec3::ZERO);
    t.dedup_hits(w.s.config, &mut w.events);
    t.finish_tick(0.01, cfg, Vec3::ZERO, &mut w.events, &mut states)
        .unwrap();
    assert!(
        !w.events
            .contacts
            .iter()
            .any(|e| matches!(e.kind, ContactEventKind::Hit { .. }))
    );
    let e = &t.entries[0];
    assert_eq!(
        e.cached_aabb,
        Entry::bounds(&e.tree, &e.shapes, e.origin, cfg.speculative_distance).unwrap()
    );
    w.step(0.01).unwrap();
    assert!(w.s.trees.entries[0].quarantined);
    assert!(w.events.quarantined.is_empty());
}
#[test]
fn bad_wrench_and_singular_inverse_are_isolated_to_their_trees() {
    let mut w = world();
    let bad = floating_tree(&mut w);
    let singular = floating_tree(&mut w);
    let good = floating_tree(&mut w);
    let link = w.articulation_link(good, 0).unwrap();
    w.apply_articulation_link_impulse(link, Vec3::ZERO, Vec3::X, Vec3::ZERO)
        .unwrap();
    // Bypass the public validation boundary to simulate corrupted in-step data.
    w.s.trees.get_mut(bad).unwrap().tree.wrenches[0].linear.x = f32::NAN;
    Arc::make_mut(&mut w.s.trees.get_mut(singular).unwrap().tree.links)[0].inertia =
        Default::default();
    w.step(0.01).unwrap();
    assert_eq!(w.events().quarantined.len(), 2);
    for id in [bad, singular] {
        assert!(
            w.events()
                .quarantined
                .iter()
                .any(|event| event.body_id == id.body() && event.reason == PhysicsError::NonFinite)
        );
        let tree = &w.s.trees.get(id).unwrap().tree;
        assert!(!tree.has_external_wrench());
        assert_eq!(tree.link_velocity(0).unwrap(), SpatialVec6::default());
    }
    assert!(w.articulation_link_pose(link).unwrap().p.x > 0.);
}

#[test]
fn ccd_quarantines_failed_response_or_scatter_once_at_the_committed_pose() {
    for response in [true, false] {
        let mut w = world();
        let id = floating_tree(&mut w);
        let link = w.articulation_link(id, 0).unwrap();
        w.apply_articulation_link_impulse(link, Vec3::ZERO, Vec3::X, Vec3::ZERO)
            .unwrap();
        w.step(0.01).unwrap();
        let pose = w.articulation_link_pose(link).unwrap();
        assert!(pose.p.x > 0.);
        if response {
            let tree = &mut w.s.trees.get_mut(id).unwrap().tree;
            Arc::make_mut(&mut tree.links)[0].inertia = Default::default();
            tree.checkpoint_step();
            tree.restore_step_checkpoint();
        }
        for _ in 0..2 {
            let committed =
                w.s.trees
                    .solve_ccd_contact(link, 1., Vec3::ZERO, &mut w.events, |tree, p| {
                        tree.lever_response(0, p, Vec3::X)?;
                        assert!(!response);
                        Ok(Some(Vec3::splat(f32::NAN)))
                    })
                    .unwrap();
            assert!(!committed);
        }
        assert_eq!(w.events().quarantined.len(), 1);
        assert_eq!(w.events().quarantined[0].body_id, id.body());
        assert_eq!(w.articulation_link_pose(link).unwrap(), pose);
        assert_eq!(
            w.articulation_link_velocity(link).unwrap(),
            SpatialVec6::default()
        );
    }
}

#[test]
fn late_wake_caps_rotation_and_skips_nonfinite_speed() {
    let mut trees = Trees::<Vec3> {
        dt: 1.,
        ..Default::default()
    };
    for speed in [100., f32::MAX, f32::INFINITY] {
        trees.late.push((
            BodyId::NULL,
            BodyState3d {
                ang_vel: Vec3::new(speed, 0., 0.),
                ..Default::default()
            },
            1,
        ));
    }
    trees
        .integrate_poses(0, &mut [], &mut StepEvents::default())
        .unwrap();
    assert!((trees.late[0].1.delta_rot.rotate(Vec3::Y) - Vec3::Z).length() < 1e-5);
    assert!((trees.late[1].1.delta_rot.rotate(Vec3::Y) - Vec3::Z).length() < 1e-5);
    assert_eq!(trees.late[2].1.delta_rot, Quat::IDENTITY);
}
#[test]
fn tree_synchronization_propagates_only_substeps() {
    let mut w = world();
    for x in [0., 2., 4.] {
        let tree = ArticulationTree::new(
            Base::Fixed,
            Transform3 {
                p: Vec3::X * x,
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(id, 0).unwrap();
        w.attach_articulation_shape(link, ball(0.5)).unwrap();
    }
    let bodies = [1., 3.].map(|x| {
        let mut d = BodyDesc3d::dynamic_at(Vec3::X * x);
        if x == 3. {
            d.extra_substeps = 4;
            d.extra_solver_iterations = 2;
        }
        let b = w.create_body(d).unwrap();
        w.attach_shape(b, ball(0.5)).unwrap();
        b
    });
    w.step(0.0125).unwrap();
    let g = &mut w.islands;
    let ids = bodies.map(|b| g.island_of(b.index).unwrap());
    assert_ne!(ids[0], ids[1]);

    let t = &mut w.s.trees;
    assert_eq!(t.rows.len(), 4);

    assert_eq!(t.steps, 5);
    for e in &t.entries {
        assert_eq!(e.steps, 5);
        assert_eq!(e.h, 0.0125 / 5.);
    }
    assert_eq!(w.solver.test_budgets(0), (4, 0));
    assert_eq!(w.solver.test_budgets(1), (4, 2));
}
#[test]
fn p2_6_ccd_link_sweeps_include_crossing_and_offset_rotation() {
    for rotating in [false, true] {
        let mut w = world();
        let start = Transform3 {
            p: if rotating { Vec3::ZERO } else { -Vec3::Y },
            q: Quat::IDENTITY,
        };
        let mut tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(1.25, Vec3::ZERO, Vec3::splat(0.75))),
            start,
        )
        .unwrap();
        let v = if rotating {
            SpatialVec6 {
                linear: Vec3::ZERO,
                angular: Vec3::Z * (60. * ::core::f32::consts::PI),
            }
        } else {
            SpatialVec6 {
                linear: Vec3::Y * 120.,
                angular: Vec3::ZERO,
            }
        };
        tree.set_base_state(start, v).unwrap();
        let id = w.create_articulation(tree).unwrap();
        let l = w.articulation_link(id, 0).unwrap();
        let mut d = ball(0.1);
        if rotating {
            d.local_transform.p = Vec3::X;
        }
        let local = d.local_transform;
        w.attach_articulation_shape(l, d).unwrap();
        w.step(1. / 60.).unwrap();
        let center = if rotating { Vec3::Y } else { Vec3::ZERO };
        let extent = Vec3::splat(0.125);
        let area = Aabb3::new(center - extent, center + extent);
        assert!(!area.intersects(w.s.trees.entries[0].cached_aabb));
        let origin = Vec3::new(0.25, -0.375, 0.125);
        let mut seen = 0;
        w.s.trees
            .ccd_link_sweeps(area, |link, _, _, path| {
                let frame = |local: Transform3| Transform3 {
                    p: compensated_offset_3d(path.origin(), local.p, origin.to_dvec3())
                        .sub_to_f32(DVec3::ZERO),
                    q: local.q,
                };
                let a = frame(path.at(0.)?);
                let b = frame(path.at(1.)?);
                seen += 1;
                assert_eq!(link, l);
                assert_eq!(a.p, start.p - origin);
                assert_eq!((a * local).p, (start * local).p - origin);
                assert_eq!(a.q, start.q);
                let end = w.articulation_link_pose(l)?;
                for axis in [Vec3::X, Vec3::Y] {
                    assert!((b.q.rotate(axis) - end.q.rotate(axis)).length() < 1e-6);
                }
                assert!((b.p - (end.p - origin)).length() < 1e-6);
                assert!(((b * local).p - (end.p + end.q.rotate(local.p) - origin)).length() < 1e-6);
                if !rotating {
                    assert_eq!(b.p, Vec3::Y - origin);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, 1);
    }
}

fn moving_link(
    w: &mut World3d,
    p: Vec3,
    linear: Vec3,
    angular: Vec3,
    shape: ShapeDesc3d,
) -> ArticulationLinkId {
    let pose = Transform3 {
        p,
        q: Quat::IDENTITY,
    };
    let mut tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
        pose,
    )
    .unwrap();
    tree.set_base_state(pose, SpatialVec6 { linear, angular })
        .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, shape).unwrap();
    link
}
fn bullet(w: &mut World3d, p: Vec3, v: Vec3, r: f32) -> BodyId {
    let mut body = BodyDesc3d::dynamic_at(p);
    body.is_bullet = true;
    body.linear_velocity = v;
    let id = w.create_body(body).unwrap();
    w.attach_shape(id, ball(r)).unwrap();
    w.set_body_mass_properties(id, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    id
}
fn hinged_pair(w: &mut World3d, length: f32, angle: f32, rate: f32) -> [ArticulationLinkId; 2] {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(0.125, Vec3::ZERO, Vec3::splat(0.25));
    let a = tree
        .add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                position: angle,
                velocity: Vec3::X * rate,
                ..Default::default()
            },
        )
        .unwrap();
    let b = tree
        .add_link(
            a,
            Transform3 {
                p: Vec3::X * length,
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Fixed,
            JointState::default(),
        )
        .unwrap();
    let id = w.create_articulation(tree).unwrap();
    [a, b].map(|i| w.articulation_link(id, i).unwrap())
}

#[test]
fn eccentric_hinge_directed_blocks_form_rank_one_gram_matrix() {
    let mut w = world();
    let [a, b] = hinged_pair(&mut w, 2., 0., 0.);
    let (p, q) = (Vec3::ZERO, Vec3::X * 2.);
    let ba = w.articulation_cross_spatial_response(a, p, b, q).unwrap();
    let ab = w.articulation_cross_spatial_response(b, q, a, p).unwrap();
    let aa = w.articulation_link_spatial_response(a, p).unwrap();
    let bb = w.articulation_link_spatial_response(b, q).unwrap();
    let yz = |k: [[f64; 6]; 6]| [1, 5].map(|i| [k[i][1], k[i][5]]);
    assert_eq!(yz(ba), [[0., 2.], [0., 1.]]);
    assert_eq!(yz(ab), [[0., 0.], [2., 1.]]);
    // Izz = 2 * 0.25 + 0.125 * 2^2 = 1. Exact outer-product
    // equality proves symmetry and PSD for every coupled wrench.
    let blocks = [[aa, ab], [ba, bb]];
    let j = [0., 0., 0., 0., 0., 1., 0., 2., 0., 0., 0., 1.];
    for i in 0..12 {
        for k in 0..12 {
            assert_eq!(blocks[i / 6][k / 6][i % 6][k % 6], j[i] * j[k]);
        }
    }
}
#[test]
fn impact_arm_survives_large_pivot_translation() {
    let mut w = world();
    let link = moving_link(
        &mut w,
        Vec3::X * 8388608.,
        Vec3::ZERO,
        Vec3::ZERO,
        ball(0.5),
    );
    let lever = Vec3::X * 0.5;
    w.s.trees
        .solve_ccd_contact(link, 0.5, lever, &mut w.events, |tree, arm| {
            assert_eq!(tree.lever_response(0, arm, Vec3::Y)?, 1.25);
            Ok(Some(Vec3::Y))
        })
        .unwrap();
    assert_eq!(
        w.articulation_link_velocity(link).unwrap().angular,
        Vec3::Z * 0.5
    );
}

#[test]
fn spinning_floating_sphere_preserves_world_linear_momentum_at_impact() {
    let mut w = world();
    let mut d = ball(0.5);
    d.friction = 0.;
    d.restitution = 0.;
    let link = moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::Z * 4., d);
    let id = bullet(&mut w, -Vec3::X * 2., Vec3::X * 32., 0.5);
    w.step(1. / 16.).unwrap();
    let v = w.body_velocity(id).unwrap().0;
    let u = w.articulation_link_velocity(link).unwrap().linear;
    assert!((v - Vec3::X * 16.).length() < 1e-4, "{v:?}");
    assert!((v + u - Vec3::X * 32.).length() < 1e-5, "{v:?} {u:?}");
}
#[test]
fn parent_hinge_sweeps_child_pivot_through_midpoint() {
    let mut w = world();
    let [_, link] = hinged_pair(&mut w, 20., -0.05, 1.6);
    w.attach_articulation_shape(link, ball(0.005)).unwrap();
    let id = bullet(&mut w, Vec3::X * 20. - Vec3::Z, Vec3::Z * 32., 0.005);
    w.step(1. / 16.).unwrap();
    assert_eq!(w.s.trees.motions[0].steps(), 1);
    assert!(w.body_velocity(id).unwrap().0.z < 32.);
    assert!(w.body_transform(id).unwrap().p.z < 0.);
}
#[test]
fn large_cancelling_fixture_offset_keeps_bullet_clear() {
    let mut w = world();
    let pivot = Vec3::X * 8388608.;
    let mut shape = ball(0.05);
    shape.local_transform.p = -pivot;
    moving_link(&mut w, pivot, Vec3::ZERO, Vec3::ZERO, shape);
    let id = bullet(&mut w, Vec3::new(0.2, 0., -1.), Vec3::Z * 32., 0.05);
    w.step(1. / 16.).unwrap();
    assert_eq!(w.body_velocity(id).unwrap().0, Vec3::Z * 32.);
    assert_eq!(w.body_transform(id).unwrap().p, Vec3::new(0.2, 0., 1.));
}
#[test]
fn translating_head_on_impact_uses_instantaneous_link_arm_and_hook_point() {
    struct Hook {
        sensor: bool,
        point: ::core::cell::Cell<Option<DVec3>>,
    }
    impl PhysicsHooks3d for Hook {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            self.point.set(Some(c.positions[0]));
            if self.sensor {
                c.mode = ContactResponseMode::Sensor;
            }
        }
    }
    for sensor in [false, true] {
        let mut w = world();
        let link = moving_link(
            &mut w,
            Vec3::X * 2.,
            Vec3::new(-48., 8., 0.),
            Vec3::ZERO,
            ball(0.5),
        );
        let id = bullet(&mut w, -Vec3::X * 2., Vec3::new(48., 8., 0.), 0.5);
        let hook = Hook {
            sensor,
            point: Default::default(),
        };
        w.step_with_hooks(1. / 16., &InlineScheduler, &hook)
            .unwrap();
        let point = hook.point.get().unwrap();
        assert!(
            point.x.abs() < 1e-4 && (point.y - 0.25).abs() < 1e-4,
            "{point:?}"
        );
        let v = w.articulation_link_velocity(link).unwrap();
        let (linear, angular) = w.body_velocity(id).unwrap();
        assert!(
            v.angular.length() < 1e-4 && angular.length() < 1e-4,
            "{v:?} {angular:?}"
        );
        if sensor {
            assert_eq!(linear.x, 48.);
            assert_eq!(
                w.events
                    .sensors
                    .iter()
                    .map(|e| e.entered)
                    .collect::<Vec<_>>(),
                [true, false]
            );
        } else {
            let a = w.body_transform(id).unwrap().p;
            let b = w.articulation_link_pose(link).unwrap().p;
            assert!((b - Vec3::new(0.5, 0.25, 0.)).length() < 1e-4, "{b:?}");
            assert!(b.x - a.x >= 0.9999);
            let angular_momentum = a.cross(linear) + b.cross(v.linear) + angular + v.angular;
            assert!(angular_momentum.length() < 1e-3, "{angular_momentum:?}");
            assert!(
                linear.x.abs() < 1e-3 && v.linear.x.abs() < 1e-3,
                "{linear:?} {v:?}"
            );
        }
    }
}
#[test]
fn eccentric_link_hits_bullet_outside_endpoint_chord() {
    for (angle, mid) in [
        (
            ::core::f32::consts::FRAC_PI_2,
            (Vec3::X + Vec3::Y).normalize_or_zero(),
        ),
        (::core::f32::consts::TAU, -Vec3::X),
    ] {
        let mut w = world();
        let mut d = ball(0.08);
        d.local_transform.p = Vec3::X;
        let link = moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::Z * (16. * angle), d);

        let id = bullet(&mut w, mid - Vec3::Z, Vec3::Z * 32., 0.08);
        w.step(1. / 16.).unwrap();
        assert!(w.body_velocity(id).unwrap().0.z < 32.);
        assert!(w.articulation_link_velocity(link).unwrap().linear.z > 0.);
    }
}
#[test]
fn hit_threshold_applies_to_peak_speed_after_summing_substep_loads() {
    let mut w = world();
    let mut shape = ball(0.5);
    shape.enable_hit_events = true;
    let floor = w.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
    w.attach_shape(floor, shape).unwrap();
    moving_link(&mut w, Vec3::ZERO, -Vec3::Y * 2., Vec3::ZERO, ball(0.5));
    w.step(1. / 60.).unwrap();
    let t = &mut w.s.trees;
    let mut events = StepEvents::default();
    t.hit_start = 0;
    for (speed, load) in [(2., 3.), (0.5, 4.)] {
        let row = &mut t.rows[0];
        row.hit.as_mut().unwrap().1 = speed;
        row.cache.lambda = load;
        row.extra_load = 0.;
        t.commit_substep(0, 1, &mut events).unwrap();
    }
    t.dedup_hits(w.s.config, &mut events);
    assert_eq!(events.contacts.len(), 1);
    assert!(matches!(
        events.contacts[0].kind,
        ContactEventKind::Hit {
            normal_impulse: 7.,
            approach_speed: 2.
        }
    ));
}
#[test]
fn quarantined_articulation_roundtrips_and_rejects_impulses() {
    let mut w = world();
    let id = floating_tree(&mut w);
    let link = w.articulation_link(id, 0).unwrap();
    w.s.trees.entries[0].quarantined = true;
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut copy = world();
    copy.decode_binary_state(&bytes).unwrap();
    assert!(
        copy.apply_articulation_link_impulse(link, Vec3::ZERO, Vec3::X, Vec3::ZERO)
            .is_err()
    );
    assert_eq!(
        copy.state_digest(DigestMode::ExactInternal).unwrap(),
        digest
    );
    let mut encoded = Vec::new();
    copy.encode_binary_state(&mut encoded).unwrap();
    assert_eq!(bytes, encoded);
}
#[test]
fn single_tree_restore_preserves_saved_quarantine() {
    let mut w = world();
    let id = floating_tree(&mut w);
    let link = w.articulation_link(id, 0).unwrap();
    let mut saved = w.s.trees.entries[0].tree.clone();
    w.s.trees.entries[0].quarantined = true;
    let (sleeping, time) = w.save_articulation_state(id, &mut saved).unwrap();
    w.s.trees.entries[0].quarantined = false;
    w.restore_articulation_state(id, &saved, sleeping, time)
        .unwrap();
    assert!(w.s.trees.live_link(link).is_err());
    assert!(
        w.s.trees
            .validate_impulses(
                &mut None,
                [(link, Vec3::ZERO, Vec3::X, Vec3::ZERO)].into_iter()
            )
            .is_err()
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn distant_pivot_preserves_directional_spatial_and_point_velocity_response() {
    let mut w = World3dCore::<DVec3>::new();
    let pivot = Vec3::X * 16_777_216.;
    let root = Transform3 {
        p: pivot,
        q: Quat::IDENTITY,
    };
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE));
    let tree = ArticulationTree::new(base, root).unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    let p = DVec3::from(pivot) + DVec3::X;
    let mut scratch = crate::ArticulationResponseScratch::default();
    let k = w.articulation_link_spatial_response(link, p).unwrap();
    assert_eq!(k[1][1], 2.);
    assert_eq!(
        k,
        w.articulation_cross_spatial_response(link, p, link, p)
            .unwrap()
    );
    assert_eq!(
        k,
        w.articulation_link_spatial_response_with_scratch(link, p, &mut scratch)
            .unwrap()
    );
    let response = w
        .articulation_link_impulse_response(link, p, Vec3::Y)
        .unwrap();
    assert_eq!(f64::from(response), k[1][1]);
    assert_eq!(
        response,
        w.articulation_link_impulse_response_with_scratch(link, p, Vec3::Y, &mut scratch)
            .unwrap()
    );
    use crate::{ImpulseTarget3d, PointImpulse3d};
    let target = ImpulseTarget3d::Link(link);
    let before = w.point_velocity_target(target, p).unwrap();
    w.apply_articulation_link_impulse(link, p, Vec3::Y, Vec3::ZERO)
        .unwrap();
    let after = w.point_velocity_target(target, p).unwrap();
    assert_eq!(after - before, Vec3::Y * response);
    // Stage two signed loads on the same link. The net force is zero,
    // leaving just the moment about the pivot.
    w.apply_paired_impulse(
        (target, p, -Vec3::Y, Vec3::ZERO),
        (target, DVec3::from(pivot), Vec3::Y, Vec3::ZERO),
    )
    .unwrap();
    let twist = w.articulation_link_velocity(link).unwrap();
    assert_eq!(twist.linear, Vec3::Y);
    assert_eq!(twist.angular, Vec3::ZERO);
}

#[cfg(feature = "f64-world")]
fn distant_hinge(
    w: &mut World3dCore<DVec3>,
    mass: f32,
) -> (ArticulationLinkId, ArticulationLinkId) {
    let pose = Transform3 {
        p: Vec3::X * 16_777_216.,
        q: Quat::IDENTITY,
    };
    let mut tree = ArticulationTree::new(Base::Fixed, pose).unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        LinkBody::from_diagonal(mass, Vec3::X, Vec3::splat(mass)),
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: None,
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    (
        w.articulation_link(id, 0).unwrap(),
        w.articulation_link(id, 1).unwrap(),
    )
}

#[cfg(feature = "f64-world")]
#[test]
fn distant_pivot_paired_response_matches_applied_impulse() {
    let mut w = World3dCore::<DVec3>::new();
    let (base, child) = distant_hinge(&mut w, 0.5);
    let p = DVec3::X * 16_777_217.;
    let k = w
        .articulation_paired_spatial_response(child, p, base, p)
        .unwrap();
    assert_eq!(k[1][1], 1.);
    let response = w
        .articulation_paired_impulse_response(child, p, base, p, Vec3::Y)
        .unwrap();
    assert_eq!(f64::from(response), k[1][1]);
    w.apply_articulation_paired_impulse(child, p, base, p, Vec3::Y, Vec3::ZERO)
        .unwrap();
    let relative =
        w.s.trees.point_velocity(child, p).unwrap() - w.s.trees.point_velocity(base, p).unwrap();
    assert_eq!(relative, Vec3::Y * response);
}

#[cfg(feature = "f64-world")]
#[test]
fn distant_pivot_overflow_rejects_explosion_and_area_before_any_target_changes() {
    for blast in [true, false] {
        let mut w =
            World3dCore::<DVec3>::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        let p = DVec3::X * 16_777_217.;
        let origin = p - DVec3::Y * 2.;
        let rigid = w
            .create_body(BodyDesc3d::dynamic_at(origin - DVec3::Y))
            .unwrap();
        w.attach_shape(rigid, ball(0.5)).unwrap();
        let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE));
        let first = w
            .create_articulation_at(
                ArticulationTree::new(base, Transform3::IDENTITY).unwrap(),
                origin - DVec3::X,
            )
            .unwrap();
        let first = w.articulation_link(first, 0).unwrap();
        w.attach_articulation_shape(first, ball(0.5)).unwrap();
        // A load through the pivot is harmless. One metre away the same load
        // exceeds f32 joint rates, even though its linear impulse is finite.
        let (_, last) = distant_hinge(&mut w, 0.005);
        let mut shape = ball(0.5);
        shape.local_transform.p = Vec3::X;
        w.attach_articulation_shape(last, shape).unwrap();
        w.sync_queries().unwrap();
        let mut areas = PhysicsAreaSystem3d::new();
        let mut apply = |w: &mut World3dCore<DVec3>, load| {
            if blast {
                w.explode(ExplosionDesc3d::new(origin, 5., 0., load))
            } else {
                let id = areas
                    .add_area(PhysicsAreaDesc3d {
                        pose: BodyPose3d::new(origin, Quat::IDENTITY),
                        shape: PhysicsAreaShape3d::Sphere { radius: 5. },
                        linear_force: Vec3::Y * load,
                        ..Default::default()
                    })
                    .unwrap();
                let result = areas.apply(w, 1.);
                areas.remove_area(id).unwrap();
                result
            }
        };
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(apply(&mut w, 1.0e37), Err(PhysicsError::NonFinite));
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        assert_eq!(apply(&mut w, 1.), Ok(3));
        assert!(w.articulation_link_velocity(last).unwrap().angular.z > 0.);
    }
}

#[derive(Clone)]
struct ChassisSupport([BodyId; 1], Option<ArticulationLinkId>);
impl UserConstraint for ChassisSupport {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
}
impl UserConstraint3d for ChassisSupport {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::Y, Vec3::ZERO)
    }
    fn articulation_support_links(&self, out: &mut Vec<ArticulationLinkId>) {
        out.extend(self.1);
    }
    fn sync_live_articulation_supports(&mut self, live: &[ArticulationLinkId]) {
        self.1 = live.first().copied();
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Res {
        if let Some(link) = self.1 {
            link.hash(h);
        }
        Ok(())
    }
}
fn supported_chassis(w: &mut World3d) -> (BodyId, ArticulationLinkId, UserConstraintId) {
    let link = moving_link(w, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, ball(0.25));
    let body = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y * 5.)).unwrap();
    w.attach_shape(body, ball(0.25)).unwrap();
    let handle = w
        .register_user_constraint(ChassisSupport([body], Some(link)))
        .unwrap();
    (body, link, handle)
}
#[test]
fn disabled_chassis_support_clears_on_tree_quarantine() {
    let mut w = world();
    let (body, link, handle) = supported_chassis(&mut w);
    w.set_body_enabled(body, false).unwrap();
    w.s.trees.entries[0].tree.wrenches[0].linear.x = f32::NAN;
    w.step(1. / 64.).unwrap();
    assert_eq!(w.events.quarantined[0].body_id, link.0.body());
    assert_eq!(w.user_constraint::<ChassisSupport>(handle).unwrap().1, None);
}
#[test]
fn late_ccd_quarantine_clears_chassis_support_before_publication() {
    let mut w = world();
    let (_, link, handle) = supported_chassis(&mut w);
    bullet(&mut w, -Vec3::X * 2., Vec3::X * 64., 0.125);
    let dt = 1. / 16.;
    w.prepare_step_stages(dt).unwrap();
    for stage in [
        TaskKind::BroadPhasePairs,
        TaskKind::NarrowPhaseCollide,
        TaskKind::SolverGang,
    ] {
        w.execute_step_stage(stage, dt, &InlineScheduler, &AllowAllContactFilter, None)
            .unwrap();
    }
    assert!(w.events.quarantined.is_empty());
    assert_eq!(
        w.user_constraint::<ChassisSupport>(handle).unwrap().1,
        Some(link)
    );
    // Force a failed ABA response only after the solver's finish_tick.
    let tree = &mut w.s.trees.entries[0].tree;
    for i in 0..6 {
        Arc::make_mut(&mut tree.links)[0].inertia.0[i][i] = 1.0e-40;
    }
    tree.checkpoint_step();
    tree.restore_step_checkpoint();
    w.execute_step_stage(
        TaskKind::FinalizeBodies,
        dt,
        &InlineScheduler,
        &AllowAllContactFilter,
        None,
    )
    .unwrap();
    assert_eq!(w.events.quarantined[0].body_id, link.0.body());
    assert_eq!(w.user_constraint::<ChassisSupport>(handle).unwrap().1, None);
}
fn mixed_load_targets() -> (World3d, BodyId, ArticulationLinkId) {
    let mut w = world();
    let id = w
        .create_body(BodyDesc3d::dynamic_at(-Vec3::X * 2.))
        .unwrap();
    w.attach_shape(id, ball(0.5)).unwrap();
    let link = moving_link(&mut w, Vec3::X * 2., Vec3::ZERO, Vec3::ZERO, ball(0.5));
    w.s.trees.entries[0].quarantined = true;
    (w, id, link)
}
#[test]
fn explosion_excludes_quarantined_link_before_rigid_commit() {
    let (mut w, id, link) = mixed_load_targets();
    assert_eq!(
        w.explode(ExplosionDesc3d::new(Vec3::ZERO, 5., 0., 1.)),
        Ok(1)
    );
    assert!(w.body_velocity(id).unwrap().0.x < 0.);
    assert_eq!(
        w.articulation_link_velocity(link).unwrap().linear,
        Vec3::ZERO
    );
}
#[test]
fn area_excludes_quarantined_link_before_rigid_commit() {
    let (mut w, id, link) = mixed_load_targets();
    let mut areas = PhysicsAreaSystem3d::new();
    areas
        .add_area(PhysicsAreaDesc3d {
            shape: PhysicsAreaShape3d::Sphere { radius: 5. },
            linear_force: Vec3::Y,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(areas.apply(&mut w, 1. / 64.), Ok(1));
    w.step(1. / 64.).unwrap();
    assert!(w.body_velocity(id).unwrap().0.y > 0.);
    assert_eq!(
        w.articulation_link_velocity(link).unwrap().linear,
        Vec3::ZERO
    );
}
#[test]
fn one_way_link_passage_is_invariant_under_plane_offset_cancellation() {
    for offset in [0., 1048576.] {
        let mut w = world();
        let floor = w
            .create_body(BodyDesc3d::static_at(-Vec3::Y * offset))
            .unwrap();
        let platform = w
            .attach_shape(
                floor,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, offset).unwrap(),
                )),
            )
            .unwrap();
        w.set_one_way_surface(platform, Some(OneWaySurface3d { normal: Vec3::Y }))
            .unwrap();
        let link = moving_link(&mut w, Vec3::Y * 0.25, Vec3::ZERO, Vec3::ZERO, ball(0.5));
        w.step(1. / 64.).unwrap();
        assert_eq!(w.s.passage.links, [(platform, link)]);
        assert_eq!(
            w.articulation_link_velocity(link).unwrap().linear,
            Vec3::ZERO
        );
    }
}
#[test]
fn one_way_plane_blocks_frontal_link_after_speculative_gap() {
    for q in [
        Quat::IDENTITY,
        Quat::from_axis_angle(Vec3::Z, ::core::f32::consts::FRAC_PI_2),
    ] {
        let mut w = world();
        w.s.config.substeps = 4;
        let n = q.rotate(Vec3::Y);
        let center = -n * 4.;
        let mut floor = BodyDesc3d::static_at(center);
        floor.rotation = q;
        let body = w.create_body(floor).unwrap();
        let platform = w
            .attach_shape(
                body,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
                )),
            )
            .unwrap();
        w.set_one_way_surface(platform, Some(OneWaySurface3d { normal: Vec3::Y }))
            .unwrap();
        let link = moving_link(&mut w, center + n * 0.525, -n * 10., Vec3::ZERO, ball(0.5));
        w.step(1. / 60.).unwrap();
        assert!(w.s.passage.links.is_empty());
        assert!(w.articulation_link_velocity(link).unwrap().linear.dot(n) > -1.);
    }
}
#[test]
fn dynamic_link_constraint_precedes_ground_without_rigid_batches() {
    #[derive(Clone)]
    struct Press([BodyId; 1], ArticulationLinkId, bool);
    impl UserConstraint for Press {
        fn bodies(&self) -> &[BodyId] {
            &self.0
        }
        fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            assert_eq!(self.2, ctx.step == 0);
            ctx.rows_mut()[0].max_impulse = 1.;
        }
        fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            ctx.rows_mut()[0].impulse = 1.;
        }
    }
    impl UserConstraint3d for Press {
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
            (Vec3::Y, Vec3::ZERO)
        }
        fn articulation_support_links(&self, out: &mut Vec<ArticulationLinkId>) {
            out.extend([self.1, self.1]);
        }
        fn sync_live_articulation_supports(&mut self, live: &[ArticulationLinkId]) {
            self.2 = live == [self.1];
        }
        fn link_jacobian(&self, _: usize, _: ArticulationLinkId) -> (Vec3, Vec3) {
            (-Vec3::Y, Vec3::ZERO)
        }
        fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Res {
            Ok(())
        }
    }
    let mut w = world();
    let floor = w.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
    w.attach_shape(floor, ball(0.5)).unwrap();
    let link = moving_link(&mut w, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, ball(0.5));
    let rigid = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y * 5.)).unwrap();
    w.set_body_mass_properties(rigid, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    w.register_user_constraint(Press([rigid], link, false))
        .unwrap();
    w.step(1. / 60.).unwrap();
    assert!(w.body_velocity(rigid).unwrap().0.y > 0.);
    assert!(w.articulation_link_pose(link).unwrap().p.y > -0.01);
    w.s.trees.entries[0].quarantined = true;
    w.step(1. / 60.).unwrap();
    w.destroy_articulation(link.articulation()).unwrap();
    w.step(1. / 60.).unwrap();
}

fn rebase_hits<P: WorldPos3>(base: P, count: usize) {
    let mut w = World3dCore::<P>::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            substeps: 1,
            enable_sleeping: false,
            enable_dynamic_ccd: true,
            ..Default::default()
        },
    )
    .unwrap();
    let pose = Transform3 {
        p: Vec3::X * 20.,
        ..Transform3::IDENTITY
    };
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
        pose,
    )
    .unwrap();
    let id = w.create_articulation_at(tree, base).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, ball(0.25)).unwrap();
    for i in 0..count {
        if i > 0 {
            let mut next = w.s.trees.entries[0].tree.clone();
            next.set_base_state(pose, SpatialVec6::default()).unwrap();
            w.restore_articulation_state(id, &next, false, 0.).unwrap();
        }
        let x = 20. * (i + 1) as f32;
        let mut d = BodyDesc3d::dynamic_at(base.add_f32(Vec3::X * (x - 2.)));
        d.is_bullet = true;
        d.linear_velocity = Vec3::X * 64.;
        let b = w.create_body(d).unwrap();
        w.attach_shape(b, ball(0.125)).unwrap();
        w.step(1. / 16.).unwrap();
        assert_eq!(w.s.trees.entries[0].origin.sub_to_f32(base), Vec3::X * x);
        assert!(w.body_velocity(b).unwrap().0.x < 64.);
        assert!(w.articulation_link_velocity(link).unwrap().linear.x > 0.);
        w.destroy_body(b).unwrap();
    }
}
#[test]
fn bullet_hits_floating_root_on_first_and_repeated_rebases() {
    rebase_hits(Vec3::ZERO, 3);
}
#[cfg(feature = "f64-world")]
#[test]
fn bullet_hits_rebased_root_in_double_precision_world() {
    rebase_hits(DVec3::X * 100_000_000.25, 2);
}
fn eccentric_rotor() -> ArticulationTree {
    let mut tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::X, Vec3::ONE)),
        Transform3::IDENTITY,
    )
    .unwrap();
    tree.set_base_state(
        Transform3::IDENTITY,
        SpatialVec6 {
            linear: -Vec3::Y * 5.44,
            angular: Vec3::Z * 5.44,
        },
    )
    .unwrap();
    tree
}
#[test]
fn bullet_intersects_eccentric_root_at_mid_arc() {
    let mut w = world();
    let id = w.create_articulation(eccentric_rotor()).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, ball(0.005)).unwrap();
    let (sin, cos) = sin_cos(0.17);
    let b = bullet(&mut w, Vec3::new(1. - cos, -sin, -1.), Vec3::Z * 32., 0.005);
    w.step(1. / 16.).unwrap();
    assert_eq!(w.s.trees.motions[0].steps(), 1);
    assert!(w.body_velocity(b).unwrap().0.z < 32.);
    assert!(w.body_transform(b).unwrap().p.z < 0.);
}
#[cfg(feature = "std")]
#[test]
fn rebased_rotor_impact_digest_is_width_and_worker_invariant() {
    let run = |simd_mode, workers| {
        let mut w = world();
        w.set_config(SolverConfig {
            simd_mode,
            ..*w.config()
        })
        .unwrap();
        let mut tree = eccentric_rotor();
        let start = Transform3 {
            p: Vec3::X * 20.,
            ..Transform3::IDENTITY
        };
        tree.set_base_state(start, tree.link_velocity(0).unwrap())
            .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(id, 0).unwrap();
        w.attach_articulation_shape(link, ball(0.005)).unwrap();
        let (sin, cos) = sin_cos(0.17);
        let b = bullet(
            &mut w,
            Vec3::new(21. - cos, -sin, -1.),
            Vec3::Z * 32.,
            0.005,
        );
        w.step_with_scheduler(1. / 16., &ScopedThreadScheduler::new(workers))
            .unwrap();
        assert!(w.body_velocity(b).unwrap().0.z < 32.);
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let expected = run(SimdMode::Scalar4, 1);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for workers in 1..=16 {
            assert_eq!(run(mode, workers), expected, "{mode:?} {workers}");
        }
    }
}
#[test]
fn impact_commits_toi_pose_and_conserves_world_angular_momentum() {
    for arm in [Vec3::ZERO, Vec3::X * 0.5] {
        let mut tree = eccentric_rotor();
        let mut path = ArticulationSweep::default();
        path.record(&tree, DVec3::ZERO, true).unwrap();
        tree.substep(1. / 16., Vec3::ZERO).unwrap();
        path.record(&tree, DVec3::ZERO, false).unwrap();
        tree.checkpoint_step();
        let end = tree.link_world_pose(0).unwrap();
        path.commit_at(&mut tree, 0.5).unwrap();
        let impact = tree.link_world_pose(0).unwrap();
        assert_ne!(impact, end);
        let com = tree.link_world_pose(0).unwrap().transform_point(Vec3::X);
        let j = Vec3::Y * 2.;
        tree.apply_external_impulse(0, com + arm, j, Vec3::ZERO)
            .unwrap();
        assert_eq!(tree.link_world_pose(0).unwrap(), impact);
        let p = tree.total_spatial_momentum(Vec3::ZERO).unwrap();
        assert!((p.linear - j).length() < 3e-6, "{p:?}");
        assert!(
            (p.angular - (Vec3::Z * 5.44 + (com + arm).cross(j))).length() < 3e-6,
            "{p:?}"
        );
    }
}
#[test]
fn orthogonal_torque_cannot_mask_unit_hinge_projection() {
    let mut w = world();
    let [a, b] = hinged_pair(&mut w, 2., 0., 0.);
    let p = Vec3::new(1., 0., 2_097_152.);
    let k = w
        .articulation_cross_spatial_response(a, p, b, Vec3::X * 2.)
        .unwrap();
    assert_eq!(k[1][1], 2.);
}
#[test]
fn com_relative_responses_keep_half_meter_at_large_origin() {
    let mut w = world();
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::X * 0.5, Vec3::ONE));
    let origin = Vec3::X * 8_388_608.;
    let id = w
        .create_articulation_at(
            ArticulationTree::new(base, Transform3::IDENTITY).unwrap(),
            origin,
        )
        .unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    let offset = Vec3::X * 0.5;
    let k = w
        .articulation_link_spatial_response_at_com_offset(link, offset)
        .unwrap();
    assert_eq!(k[1][1], 1.25);
    assert_eq!(
        w.articulation_cross_spatial_response_at_com_offset(link, offset, link, offset)
            .unwrap(),
        k
    );
    assert_eq!(
        w.articulation_link_spatial_response_at_com_offset(link, Vec3::ZERO)
            .unwrap()[1][1],
        1.
    );
    w.apply_articulation_link_impulse_at_com_offset(link, offset, Vec3::Y, Vec3::ZERO)
        .unwrap();
    let v = w.articulation_link_velocity(link).unwrap();
    assert_eq!(v.angular, Vec3::Z * 0.5);
    assert_eq!(v.linear + v.angular.cross(Vec3::X), Vec3::Y * 1.25);
}
#[test]
fn restoring_quarantined_tree_does_not_wake_overlapping_sleeper() {
    let mut w = World3d::new();
    let id = floating_tree(&mut w);
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, ball(0.5)).unwrap();
    w.s.trees.entries[0].quarantined = true;
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.attach_shape(b, ball(0.5)).unwrap();
    w.set_body_sleeping(b, true).unwrap();
    w.sync_queries().unwrap();
    let mut saved = w.s.trees.entries[0].tree.clone();
    let (sleeping, time) = w.save_articulation_state(id, &mut saved).unwrap();
    w.restore_articulation_state(id, &saved, sleeping, time)
        .unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    saved.saved_world_state = Some((DVec3::ZERO, false));
    w.restore_articulation_state(id, &saved, sleeping, time)
        .unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
}
#[test]
fn quarantined_tree_rejects_external_wrench_atomically() {
    let (mut w, _, link) = mixed_load_targets();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert!(
        w.set_articulation_link_external_wrench(
            link,
            SpatialVec6 {
                linear: Vec3::Y,
                angular: Vec3::Z
            }
        )
        .is_err()
    );
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}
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
    let mut v = Velocities {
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
        fn modify_solver_contacts(&self, _: &mut SolverContact3d) {}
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
