use super::*;
use std::sync::Arc;
struct Edit(fn(&mut SolverContact3d));
impl PhysicsHooks3d for Edit {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        (self.0)(c);
    }
}
fn edited_pair() -> (World3d, BodyId) {
    let mut w = world(Vec3::ZERO);
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), unit());
    let mut d = BodyDesc3d::dynamic_at(Vec3::X * 0.99);
    d.locked_axes = LockedAxes3d(2);
    let mut shape = unit();
    shape.density = 10.;
    let (id, _) = add(&mut w, d, shape);
    (w, id)
}
#[test]
fn extreme_hook_edits_are_atomic_on_locked_axes() {
    for edit in [
        Edit(|c| c.separation = -1e38),
        Edit(|c| c.separations[0] = -1e38),
        Edit(|c| c.friction = f32::MAX),
        Edit(|c| {
            c.separations[0] = -1e38;
            c.friction = f32::MAX;
        }),
        Edit(|c| c.mass_scale.inv_mass[0] = f32::MAX),
        Edit(|c| c.tangent_velocity = f32::MAX),
        Edit(|c| c.mass_scale.inv_inertia[1] = f32::MAX),
        Edit(|c| c.rolling_resistance = f32::MAX),
        Edit(|c| c.twist_resistance = f32::MAX),
    ] {
        let (mut w, id) = edited_pair();
        let before = digest(&w);
        assert!(
            w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &edit)
                .is_err()
        );
        assert_eq!(digest(&w), before);
        assert!(pos(&w, id).is_finite());
    }
}
#[test]
fn edited_normal_has_canonical_warm_bytes() {
    let run = |edit| {
        let (mut w, _) = edited_pair();
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Edit(edit))
            .unwrap();
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut r = World3d::new();
        r.decode_binary_state(&bytes).unwrap();
        assert_eq!(digest(&w), digest(&r));
        (digest(&w), bytes)
    };
    let clean = run(|c| c.normal = Vec3::X);
    let tiny = run(|c| c.normal = Vec3::new(1., 1e-30, -0.));
    assert_eq!(clean.0, tiny.0);
    assert_eq!(clean.1, tiny.1);
}
#[test]
fn explicit_motion_caps_override_default_travel_limits() {
    for custom in [false, true] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
        d.linear_velocity = Vec3::X * 900.;
        d.angular_velocity = Vec3::Y * 75.;
        if custom {
            d.max_linear_velocity = 1000.;
            d.max_angular_velocity = 100.;
        }
        let (id, _) = add(&mut w, d, unit());
        w.step(1. / 30.).unwrap();
        let (v, s) = w.body_velocity(id).unwrap();
        if custom {
            assert_eq!((v.x, s.y), (900., 75.));
            assert!((pos(&w, id).x - 30.).abs() < 1e-4);
            assert!(w.body_transform(id).unwrap().q.w.abs() < 0.4);
        } else {
            assert!(v.x <= 400.01 && s.y < 48.);
        }
    }
}
fn spring_world(mode: SimdMode, path: bool, soft: bool) -> (World3d, BodyId) {
    let mut w = World3d::try_with_config(
        Vec3::X * 10.,
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X), unit());
    let frame = JointFrame3d::default();
    let mut joint = if path {
        let line = PathConstraintPathHermite3d::try_new(
            vec![
                PathHermitePoint3d::new(Vec3::ZERO, Vec3::X, Vec3::Y),
                PathHermitePoint3d::new(Vec3::X, Vec3::X, Vec3::Y),
            ],
            false,
        )
        .unwrap();
        let pid = w.register_path(Arc::new(line)).unwrap();
        JointDesc3d::path(a, b, frame, PathConstraint3d::new(pid))
    } else {
        JointDesc3d::distance(a, b, frame, 0., 1.)
    };
    if soft {
        joint = joint.with_limit_spring(LimitSpring3d::new(2., 1.));
    }
    w.create_joint(joint).unwrap();
    (w, b)
}
#[test]
fn distance_and_path_springs_deflect_identically_across_widths() {
    for path in [false, true] {
        let run = |mode, soft| {
            let (mut w, b) = spring_world(mode, path, soft);
            tick(&mut w, 30);
            (pos(&w, b).x, digest(&w))
        };
        let soft = run(SimdMode::Scalar4, true);
        assert!(
            soft.0 > run(SimdMode::Scalar4, false).0 + 0.02,
            "{path} {soft:?}"
        );
        for mode in [
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(soft, run(mode, true));
        }
    }
}
#[test]
fn deflected_limit_at_equilibrium_sleeps() {
    let (mut w, b) = spring_world(SimdMode::Scalar4, false, true);
    tick(&mut w, 180);
    assert!(pos(&w, b).x > 1.02);
    assert_eq!(w.is_body_awake(b), Some(false));
}

#[cfg(feature = "articulation")]
#[test]
fn link_shape_inspection_preserves_identity_and_relative_pose() {
    macro_rules! verify {
        ($world:ty,$origin:expr) => {{
            let mut w = <$world>::new();
            let origin = $origin;
            let tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
            let id = w.create_articulation_at(tree, origin).unwrap();
            let link = w.articulation_link(id, 0).unwrap();
            assert_eq!(link.articulation(), id);
            assert_eq!(link.link_index(), 0);
            let mut shape = unit();
            shape.material_id = 72;
            shape.user_data = 42;
            shape.local_transform.p = Vec3::Y;
            w.attach_articulation_shape(link, shape.clone()).unwrap();
            let area = Aabb3::new(Vec3::new(49999., 0., -1.), Vec3::new(50001., 2., 1.));
            let mut found = None;
            w.visit_articulation_shapes_in_aabb(
                origin,
                area,
                CollisionFilter::ALL,
                |l, s, d, t| {
                    assert_eq!(l, link);
                    assert_eq!(d.material_id, 72);
                    assert_eq!(d.user_data, 42);
                    assert_eq!(t, shape.local_transform);
                    let (owner, record) = w.articulation_shape(s).unwrap();
                    assert_eq!(owner, l);
                    assert!(std::ptr::eq(d, record));
                    found = Some(s);
                },
            )
            .unwrap();
            let s = found.unwrap();
            let frozen = w.capture_query_snapshot();
            w.destroy_articulation(id).unwrap();
            assert!(w.articulation_shape(s).is_none());
            let (owner, saved) = frozen.articulation_shape(s).unwrap();
            assert_eq!(owner, link);
            assert_eq!(saved.material_id, 72);
            let mut visits = 0;
            frozen
                .visit_articulation_shapes_in_aabb(
                    origin,
                    area,
                    CollisionFilter::ALL,
                    |l, shape_id, desc, pose| {
                        assert_eq!((l, shape_id, pose), (link, s, shape.local_transform));
                        assert!(std::ptr::eq(desc, saved));
                        visits += 1;
                    },
                )
                .unwrap();
            assert_eq!(visits, 1);
        }};
    }
    verify!(World3d, Vec3::X * 50000.);
    #[cfg(feature = "f64-world")]
    verify!(World3dF64, DVec3::new(50000.00001, 0., 0.));
}

fn hit_load(w: &World3d) -> f32 {
    w.events()
        .contacts
        .iter()
        .find_map(|e| match e.kind {
            ContactEventKind::Hit { normal_impulse, .. } => Some(normal_impulse),
            _ => None,
        })
        .unwrap_or_default()
}
#[derive(Default)]
struct Loads(std::cell::Cell<f32>);
impl PhysicsHooks3d for Loads {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        c.report_solved = true;
    }
    fn on_contact_solved(&self, _: ContactContext3d, i: ContactImpulse3d) {
        self.0.set(self.0.get() + i.load);
    }
}
#[test]
fn substep_hit_and_solved_load_balance_momentum() {
    for g in [-60., 60.] {
        let mut w = world(Vec3::Y * g);
        let (_, floor) = add(&mut w, BodyDesc3d::static_at(-Vec3::Y * 0.5), unit());
        let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 0.5);
        d.linear_velocity = -Vec3::Y * 5.;
        let mut shape = unit();
        shape.enable_hit_events = true;
        let (id, s) = add(&mut w, d, shape);
        let h = Loads::default();
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
            .unwrap();
        let expected = w.body_velocity(id).unwrap().0.y + 5. - g * DT;
        let load = w.contact_impulse(floor, s, 0).unwrap().load;
        assert!(expected > 4.);
        for actual in [hit_load(&w), load, h.0.get()] {
            assert!(
                (actual - expected).abs() < 0.01,
                "{g}: {actual} vs {expected}"
            );
        }
    }
}
#[cfg(feature = "articulation")]
#[test]
fn elastic_link_preserves_first_substep_and_patch_sum() {
    for cube in [false, true] {
        let mut w = world(Vec3::ZERO);
        assert!(w.config().substeps >= 4);
        floor(&mut w);
        let p = Vec3::Y * 0.5;
        let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(1.)));
        let id = w
            .create_articulation(
                ArticulationTree::new(
                    base,
                    Transform3 {
                        p,
                        q: Quat::IDENTITY,
                    },
                )
                .unwrap(),
            )
            .unwrap();
        let l = w.articulation_link(id, 0).unwrap();
        let mut d = if cube { unit() } else { ball() };
        d.enable_hit_events = true;
        d.restitution = 1.;
        w.attach_articulation_shape(l, d).unwrap();
        w.apply_articulation_link_impulse(l, p, -Vec3::Y * 12., Vec3::ZERO)
            .unwrap();
        let h = Loads::default();
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &h)
            .unwrap();
        let expected = w.articulation_link_velocity(l).unwrap().linear.y + 12.;
        assert!(expected > 12.);
        assert!(
            (h.0.get() - expected).abs() < 0.05,
            "{cube} {} vs {expected}",
            h.0.get()
        );
        assert!(
            (hit_load(&w) - expected).abs() < 0.05,
            "{cube} {} vs {expected}",
            hit_load(&w)
        );
    }
}
#[cfg(feature = "articulation")]
#[test]
fn link_ccd_filters_and_reports_both_shape_orders() {
    struct Ordered;
    impl PureParallelContactFilter for Ordered {
        fn should_collide(
            &self,
            a: ShapeId,
            _: BodyId,
            _: u64,
            b: ShapeId,
            _: BodyId,
            _: u64,
        ) -> bool {
            assert!(a <= b);
            true
        }
    }
    for link_first in [true, false] {
        let mut w = world(Vec3::ZERO);
        let id = w
            .create_articulation(ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap())
            .unwrap();
        let l = w.articulation_link(id, 0).unwrap();
        if link_first {
            add(&mut w, BodyDesc3d::static_at(Vec3::Y * 10.), unit());
        } else {
            let mut dummy = unit();
            dummy.local_transform.p = Vec3::Y * 10.;
            w.attach_articulation_shape(l, dummy).unwrap();
        }
        let mut d = unit();
        d.enable_hit_events = true;
        w.attach_articulation_shape(l, d).unwrap();
        let (_, s) = bullet(&mut w);
        w.step_with_filter(DT, &InlineScheduler, &Ordered).unwrap();
        let event = w
            .events()
            .contacts
            .iter()
            .find(
                |e| matches!(e.kind,ContactEventKind::Hit{normal_impulse,..} if normal_impulse>0.),
            )
            .unwrap();
        assert!(event.shape_a < event.shape_b);
        assert_eq!(event.shape_b == s, link_first);
    }
}
#[cfg(feature = "articulation")]
fn bullet(w: &mut World3d) -> (BodyId, ShapeId) {
    let mut d = BodyDesc3d::dynamic_at(-Vec3::X * 3.);
    d.is_bullet = true;
    d.linear_velocity = Vec3::X * 300.;
    add(w, d, ball())
}
#[test]
fn ccd_wake_is_published_on_impact_only() {
    let mut w = World3d::try_with_config(Vec3::ZERO, Default::default()).unwrap();
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), unit());
    w.set_body_sleeping(id, true).unwrap();
    tick(&mut w, 1);
    let mut d = BodyDesc3d::dynamic_at(-Vec3::X * 3.);
    d.is_bullet = true;
    let (b, _) = add(&mut w, d, unit());
    w.apply_force(b, Vec3::X * 24000.).unwrap();
    tick(&mut w, 1);
    assert_eq!(w.is_body_awake(id), Some(true));
    let woke = |w: &World3d| {
        w.moved_bodies()
            .iter()
            .filter(|m| m.body_id == id && m.woke_up)
            .count()
    };
    assert_eq!(woke(&w), 1);
    tick(&mut w, 1);
    assert_eq!(woke(&w), 0);
}
fn suspended(kinematic: bool) -> (World3d, BodyId, BodyId) {
    let mut w = World3d::new();
    let anchor = w
        .create_body(if kinematic {
            BodyDesc3d::kinematic_at(Vec3::Y * 3.)
        } else {
            BodyDesc3d::static_at(Vec3::Y * 3.)
        })
        .unwrap();
    let (body, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::ZERO), unit());
    let end = |body| CableEndpoint3d::Body {
        body,
        local_anchor: Vec3::ZERO,
    };
    w.create_cable(CableDesc3d::new(end(anchor), end(body), 3.))
        .unwrap();
    w.set_body_sleeping(body, true).unwrap();
    (w, anchor, body)
}
#[test]
fn sleeping_cable_releases_on_anchor_changes() {
    for change in 0..4 {
        let (mut w, a, b) = suspended(change == 3);
        tick(&mut w, 1);
        assert_eq!(w.is_body_awake(b), Some(false));
        match change {
            0 => w.destroy_body(a),
            1 => w.set_body_enabled(a, false),
            2 => w.set_body_transform(a, Vec3::Y * 2., Quat::IDENTITY),
            _ => w.set_body_linear_velocity(a, -Vec3::Y),
        }
        .unwrap();
        tick(&mut w, 2);
        assert_eq!(w.is_body_awake(b), Some(true), "{change}");
        assert!(pos(&w, b).y < 0., "{change}");
    }
}
#[test]
fn sleeping_custom_block_keeps_solver_plan() {
    let (mut w, _, b) = suspended(false);
    let other = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 10.), unit()).0;
    tick(&mut w, 4);
    assert_eq!(w.is_body_awake(b), Some(false));
    assert!(pos(&w, other).y < 0.);
    assert!(w.step_profile().reused_solver_plan);
}
