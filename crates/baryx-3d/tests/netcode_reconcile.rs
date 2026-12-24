//! Mixed-target precision and authoritative correction regressions.
#![forbid(unsafe_code)]
use baryx_3d::*;
fn sphere(r: f32) -> Shape3d {
    Shape3d::Sphere(Sphere3d::try_new(r).unwrap())
}

fn soft_contact_and_sleep_survive_until_snap() {
    let mut w = World3d::new();
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let id = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.99))
        .unwrap();
    let [a, b] = [ground, id].map(|owner| {
        w.attach_shape(owner, ShapeDesc3d::new(sphere(0.5)))
            .unwrap()
    });
    w.step(1. / 60.).unwrap();
    let impulse = w.contact_impulse(a, b, 0).unwrap().load;
    assert!(impulse > 0.);
    let policy = ReconcilePolicy::default();
    let mut p = w.body_transform(id).unwrap();
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    assert!(
        w.reconcile_body_state(ground, p, Vec3::ZERO, Vec3::ZERO, policy)
            .is_err()
    );
    assert!(
        w.reconcile_body_state(
            id,
            BodyPose3d::new(p.p, Quat::from_xyzw(0., 0., 0., 0.)),
            Vec3::ZERO,
            Vec3::ZERO,
            policy
        )
        .is_err()
    );
    assert!(
        w.reconcile_body_state(id, p, Vec3::splat(f32::NAN), Vec3::ZERO, policy)
            .is_err()
    );
    assert_eq!(before, w.state_digest(DigestMode::ExactInternal).unwrap());
    p.p.x += 0.001;
    assert_eq!(
        w.reconcile_body_state(id, p, Vec3::ZERO, Vec3::ZERO, policy),
        Ok(ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(w.contact_impulse(a, b, 0).unwrap().load, impulse);
    assert_eq!(
        w.reconcile_body_state(id, p, Vec3::ZERO, Vec3::ZERO, policy),
        Ok(ReconcileOutcome::Skipped)
    );
    w.step(1. / 60.).unwrap();
    assert!(w.moved_bodies().iter().all(|m| !m.teleported));
    w.set_body_sleeping(id, true).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    assert_eq!(snap.tick(), w.step_index());
    let saved = w.body_transform(id).unwrap();
    p.p = saved.p + Vec3::X * 0.05;
    assert_eq!(
        w.reconcile_body_state(id, p, Vec3::ZERO, Vec3::ZERO, policy),
        Ok(ReconcileOutcome::SoftReconciled)
    );
    assert_eq!(w.is_body_awake(id), Some(false));
    assert_eq!(
        w.reconcile_body_state(id, p, Vec3::X * 0.001, Vec3::ZERO, policy),
        Ok(ReconcileOutcome::Skipped)
    );
    assert_eq!(w.is_body_awake(id), Some(false));
    let witness = p.p + Vec3::X * 0.49;
    let mut out = Vec::new();
    w.sync_queries()
        .unwrap()
        .overlap_point(witness, QueryFilter3d::ALL, &mut out)
        .unwrap();
    assert!(out.contains(&b));
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.body_transform(id), Some(saved));
    w.overlap_point(witness, QueryFilter3d::ALL, &mut out)
        .unwrap();
    assert!(!out.contains(&b));
    w.reconcile_body_state(id, saved, Vec3::X, Vec3::ZERO, policy)
        .unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
    assert!(w.contact_impulse(a, b, 0).is_some());
    p.q = Quat::from_axis_angle(Vec3::X, 0.2);
    assert_eq!(
        w.reconcile_body_state(id, p, Vec3::ZERO, Vec3::ZERO, policy),
        Ok(ReconcileOutcome::Teleported)
    );
    assert!(w.contact_impulse(a, b, 0).is_none());
    w.step(1. / 60.).unwrap();
    assert!(
        w.moved_bodies()
            .iter()
            .any(|m| m.body_id == id && m.teleported)
    );
}

#[cfg(all(feature = "articulation", feature = "f64-world"))]
fn precise_targets_at_100km() {
    let mut w = World3dF64::new();
    let center = DVec3::new(100_000.003, 0., 0.);
    let tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let tree = w.create_articulation_at(tree, center).unwrap();
    let link = w.articulation_link(tree, 0).unwrap();
    w.attach_articulation_shape(link, ShapeDesc3d::new(sphere(0.5)))
        .unwrap();
    let body = w
        .create_body(BodyDesc3d::static_at(center.offset(-Vec3::Y * 2.)))
        .unwrap();
    w.attach_shape(body, ShapeDesc3d::new(sphere(0.5))).unwrap();
    w.sync_queries().unwrap();
    let origin = center.offset(Vec3::Y * 2.);
    let filter = QueryFilter3d::ALL;
    let ray = w
        .cast_ray_f64_all_targets(origin, -Vec3::Y, 5., filter)
        .unwrap()
        .unwrap();
    assert_eq!(ray.target, QueryTarget3d::ArticulationLink(link));
    let mut rigid_only = filter;
    rigid_only.exclude_shape = Some(ray.shape_id);
    let rigid = w
        .cast_ray_f64_all_targets(origin, -Vec3::Y, 5., rigid_only)
        .unwrap()
        .unwrap();
    assert_eq!(rigid.target, QueryTarget3d::RigidBody(body));
    assert_eq!(rigid.point.x, center.x);
    assert!(
        w.cast_ray_f64_all_targets(origin, -Vec3::Y, 1.499_999_999, filter)
            .unwrap()
            .is_none()
    );
    assert!((ray.point.x - center.x).abs() < 1e-4);
    assert!((ray.point.y - 0.5).abs() < 1e-4);
    assert!((ray.t - 1.5).abs() < 1e-4);
    let long = w
        .cast_ray_f64_all_targets(DVec3::ZERO, Vec3::X, 100_001., filter)
        .unwrap()
        .unwrap();
    assert!((long.t - (center.x - 0.5)).abs() < 1e-4);
    eprintln!(
        "100 km link ray errors (m) x={} y={} long_t={}",
        ray.point.x - center.x,
        ray.point.y - 0.5,
        long.t - (center.x - 0.5)
    );
    for (start, owner) in [
        (origin, QueryTarget3d::ArticulationLink(link)),
        (center.offset(-Vec3::Y), QueryTarget3d::RigidBody(body)),
    ] {
        let h = w
            .cast_shape_all_targets(
                &sphere(0.25),
                BodyPose3d::new(start, Quat::IDENTITY),
                -Vec3::Y * 4.,
                filter,
            )
            .unwrap()
            .unwrap();
        assert_eq!(h.target, owner);
        assert!((h.witness_target.x - center.x).abs() < 1e-4);
        assert!((h.witness_query.x - center.x).abs() < 1e-4);
    }
}

#[cfg(feature = "std")]
#[global_allocator]
static COUNTER: core::disjoint::CountingSystem = core::disjoint::CountingSystem::new();

// Isolate the process-wide allocation counter under both cargo test and nextest.
#[test]
fn netcode_reconcile() {
    soft_contact_and_sleep_survive_until_snap();
    #[cfg(all(feature = "articulation", feature = "f64-world"))]
    precise_targets_at_100km();
    fixed_budget(Vec3::ZERO);
    #[cfg(feature = "f64-world")]
    fixed_budget(DVec3::new(100_000.003, 0., 0.));
}

fn fixed_budget<P: WorldPos3>(p: P) {
    let mut w = World3dCore::<P>::new();
    w.reserve_rollback_capacity(4, 4, 8, 1).unwrap();
    let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
    w.attach_shape(id, ShapeDesc3d::new(sphere(0.5))).unwrap();
    w.step(1. / 60.).unwrap();
    let mut snap = Snapshot::<P>::default();
    w.capture_snapshot(&mut snap);
    assert_eq!(snap.tick(), 1);
    assert_eq!(snap.body_transform(id), w.body_transform(id));
    assert_eq!(snap.body_velocity(id), w.body_velocity(id));
    assert_eq!(snap.is_body_awake(id), Some(true));
    w.set_body_velocity(id, Vec3::X, Vec3::ZERO).unwrap();
    assert_eq!(snap.body_change_flags(&w, id), BodyChangeFlags::VELOCITY);
    w.recycle_snapshot(&mut snap);
    let mut cycle = |enabled| {
        w.capture_snapshot(&mut snap);
        // Splits both the slot page and the attached collider page under a one-page budget.
        w.set_body_can_sleep(id, enabled).unwrap();
        w.recycle_snapshot(&mut snap);
        assert_eq!(snap.tick(), 0);
        assert_eq!(snap.body_transform(id), None);
        assert!(w.restore_snapshot(&snap).is_err());
    };
    cycle(false);
    #[cfg(feature = "std")]
    let before = COUNTER.counts();
    for i in 0..100 {
        cycle(i % 2 == 0);
    }
    #[cfg(feature = "std")]
    assert_eq!(COUNTER.counts(), before);
    #[cfg(feature = "std")]
    eprintln!(
        "{}: 100 evictions with 1 page, alloc/realloc delta = (0, 0)",
        std::any::type_name::<P>()
    );
    w.capture_snapshot(&mut snap);
    w.destroy_body(id).unwrap();
    let new = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
    assert_eq!(
        snap.body_change_flags(&w, id),
        BodyChangeFlags::TOPOLOGY | BodyChangeFlags::DESTROYED
    );
    assert_eq!(
        snap.body_change_flags(&w, new),
        BodyChangeFlags::TOPOLOGY | BodyChangeFlags::CREATED
    );
}

#[cfg(feature = "articulation")]
#[test]
fn link_ray_respects_double_precision_slab_limit() {
    let mut w = World3d::new();
    let tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let tree = w.create_articulation_at(tree, Vec3::X * 2.).unwrap();
    let link = w.articulation_link(tree, 0).unwrap();
    w.attach_articulation_shape(
        link,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.3)).unwrap())),
    )
    .unwrap();
    let ray = |t| {
        w.cast_ray_f64_all_targets(DVec3::ZERO, Vec3::X, t, QueryFilter3d::ALL)
            .unwrap()
    };
    assert!(ray(1.69999998).is_none());
    let entry = 2. - f64::from(0.3f32);
    assert_eq!(ray(entry).unwrap().t, entry);
}

#[cfg(feature = "f64-world")]
#[test]
fn far_plane_keeps_millimetre_query_and_contact_gaps() {
    for plane_first in [true, false] {
        let mut w = World3dF64::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                speculative_distance: 0.,
                linear_slop: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        let h = w.create_body(BodyDesc3d::static_at(DVec3::ZERO)).unwrap();
        let center = DVec3::Y * 100_000.499;
        let b = w.create_body(BodyDesc3d::dynamic_at(center)).unwrap();
        let plane = |w: &mut World3dF64| {
            w.attach_shape(
                h,
                ShapeDesc3d::new(Shape3d::HalfSpace(
                    HalfSpace3d::try_new(Vec3::Y, 100_000.).unwrap(),
                )),
            )
            .unwrap()
        };
        let ball = |w: &mut World3dF64| w.attach_shape(b, ShapeDesc3d::new(sphere(0.5))).unwrap();
        let (pid, sid) = if plane_first {
            (plane(&mut w), ball(&mut w))
        } else {
            let s = ball(&mut w);
            (plane(&mut w), s)
        };
        let mut filter = QueryFilter3d::ALL;
        filter.exclude_body = Some(b);
        let mut out = Vec::new();
        let p = DVec3::Y * 100_000.001;
        w.overlap_point(p, filter, &mut out).unwrap();
        assert!(out.is_empty());
        let hit = w.project_point(p, 0.01, filter).unwrap().unwrap();
        assert!(!hit.inside && (hit.distance - 0.001).abs() < 1e-7);
        assert!((hit.point.y - 100_000.).abs() < 1e-7);
        let pose = |y| BodyPose3d::new(DVec3::Y * y, Quat::IDENTITY);
        w.overlap_shape(&sphere(0.5), pose(100_000.501), filter, &mut out)
            .unwrap();
        assert!(out.is_empty());
        let mut hits = Vec::new();
        w.collide_shape(&sphere(0.5), pose(center.y), 0., filter, &mut hits)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!((hits[0].separation + 0.001).abs() < 1e-7);
        assert!((hits[0].witness_target.y - 100_000.).abs() < 1e-7);
        w.step(1. / 60.).unwrap();
        assert_eq!(w.manifold_count(pid, sid), 1);
        assert!((w.step_profile().penetration - 0.001).abs() < 1e-7);
        assert!(w.body_transform(b).unwrap().p.y > center.y);
    }
}

#[test]
fn soft_pose_edits_publish_new_epoch_and_only_real_sleep_transitions() {
    for sleeping in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let id = w.create_body(BodyDesc3d::default()).unwrap();
        w.attach_shape(id, ShapeDesc3d::new(sphere(0.5))).unwrap();
        if sleeping {
            w.set_body_sleeping(id, true).unwrap();
        }
        w.step(1. / 60.).unwrap();
        let epoch = w.sync_queries().unwrap().epoch;
        let p = BodyPose3d::new(Vec3::X * 0.001, Quat::IDENTITY);
        w.reconcile_body_state(id, p, Vec3::ZERO, Vec3::ZERO, ReconcilePolicy::default())
            .unwrap();
        assert!(w.query_view().is_err());
        assert!(w.sync_queries().unwrap().epoch > epoch);
        w.step(1. / 60.).unwrap();
        assert_eq!(w.moved_bodies().len(), 1);
        let m = w.moved_bodies()[0];
        assert_eq!(m.pose, p);
        assert_eq!(m.prev_pose.p, Vec3::ZERO);
        assert!(!m.went_to_sleep && !m.woke_up && !m.teleported);
        assert_eq!(w.is_body_awake(id), Some(!sleeping));
    }
}
