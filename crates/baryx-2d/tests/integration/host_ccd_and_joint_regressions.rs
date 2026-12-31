//! Regression coverage for host edits, continuous contacts and singular joint rows.
use baryx_2d::*;
use std::cell::Cell;

const DT: f32 = 1.0 / 60.0;
fn world() -> World2d {
    World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap()
}
fn circle(r: f32) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(r).unwrap()))
}
fn at(p: Vec2) -> Transform2 {
    Transform2 {
        p,
        q: Rot2::IDENTITY,
    }
}
fn bullet_scene(wall_first: bool) -> (World2d, BodyId) {
    let mut w = world();
    let wall = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let bullet = w
        .create_body(BodyDesc2d {
            is_bullet: true,
            linear_velocity: Vec2::X * 120.,
            ..BodyDesc2d::dynamic_at(-Vec2::X)
        })
        .unwrap();
    for b in if wall_first {
        [wall, bullet]
    } else {
        [bullet, wall]
    } {
        w.attach_shape(b, circle(0.1)).unwrap();
    }
    (w, bullet)
}

#[test]
fn continuous_only_contact_round_trips_and_ends_once_in_either_shape_order() {
    for wall_first in [false, true] {
        let (mut w, b) = bullet_scene(wall_first);
        w.step(DT).unwrap();
        assert_eq!(w.events().contacts.len(), 1);
        assert_eq!(w.events().contacts[0].kind, ContactEventKind::Begin);
        let mut count = 0;
        w.visit_contact_manifolds(|a, b, m| {
            count += 1;
            assert!(a.index < b.index);
            assert_eq!(m.point_count, 1);
            let normal = if wall_first { -Vec2::X } else { Vec2::X };
            assert!(m.normal.dot(normal) > 0.999);
            let p = m.points[0];
            assert!((p.local_anchor_a - normal * 0.1).length() < 1e-4);
            assert!((p.local_anchor_b + normal * 0.1).length() < 1e-4);
            assert!((p.point + Vec2::X * 0.1).length() < 1e-4);
            assert!(p.separation.abs() < 1e-4);
        });
        assert_eq!(count, 1);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut restored = World2d::new();
        restored.decode_binary_state(&bytes).unwrap();
        assert_eq!(diff_world_state_2d(&w, &restored), None);
        for peer in [&mut w, &mut restored] {
            peer.set_body_transform(b, at(-Vec2::X)).unwrap();
            peer.step(DT).unwrap();
            assert_eq!(peer.events().contacts.len(), 1);
            assert_eq!(peer.events().contacts[0].kind, ContactEventKind::End);
            peer.step(DT).unwrap();
            assert!(peer.events().contacts.is_empty());
        }
        assert_eq!(diff_world_state_2d(&w, &restored), None);
    }
}

#[derive(Default)]
struct ImpactHooks {
    modified: Cell<u32>,
    ordered: Cell<u32>,
    suppress: bool,
}
impl PhysicsHooks2d for ImpactHooks {
    fn hook_scope(&self) -> baryx_2d::ContactHookScope {
        baryx_2d::ContactHookScope::All
    }
    fn modify_solver_contacts(&self, pair: ContactContext2d, out: &mut SolverContact2d) {
        assert!(pair.continuous);
        assert!(pair.normal.x < -0.99);
        self.modified.set(self.modified.get() + 1);
        out.latch_state = 7;
    }
    fn ordered_pre_solve(
        &self,
        pair: ContactContext2d,
        out: &mut SolverContact2d,
        latch: &mut u64,
    ) {
        assert!(pair.continuous);
        assert_eq!(*latch, 7);
        self.ordered.set(self.ordered.get() + 1);
        *latch += 1;
        out.enabled = !self.suppress;
    }
}
#[test]
fn ordered_hook_controls_impact_and_never_runs_for_a_blocked_later_hit() {
    for suppress in [false, true] {
        let (mut w, b) = bullet_scene(true);
        if !suppress {
            let later = w.create_body(BodyDesc2d::static_at(Vec2::X * 0.6)).unwrap();
            w.attach_shape(later, circle(0.1)).unwrap();
        }
        let hooks = ImpactHooks {
            suppress,
            ..Default::default()
        };
        w.step_with_hooks(DT, &InlineScheduler, &hooks).unwrap();
        assert_eq!((hooks.modified.get(), hooks.ordered.get()), (1, 1));
        assert_eq!(w.body_transform(b).unwrap().p.x > 0., suppress);
        assert_eq!(w.events().contacts.is_empty(), suppress);
    }
}

#[test]
fn carried_pairs_use_swept_poses_and_reuse_the_discrete_result() {
    struct Count(Cell<u32>, Cell<u32>, bool);
    impl PhysicsHooks2d for Count {
        fn hook_scope(&self) -> baryx_2d::ContactHookScope {
            baryx_2d::ContactHookScope::All
        }
        fn modify_solver_contacts(&self, pair: ContactContext2d, out: &mut SolverContact2d) {
            assert!(!pair.continuous);
            self.0.set(self.0.get() + 1);
            out.latch_state += 1;
        }
        fn ordered_pre_solve(
            &self,
            _: ContactContext2d,
            out: &mut SolverContact2d,
            latch: &mut u64,
        ) {
            self.1.set(self.1.get() + 1);
            assert_eq!(*latch, 1);
            out.enabled = !self.2;
        }
    }
    for swept in [false, true] {
        let mut w = world();
        let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d::dynamic_at(
                Vec2::X * if swept { 1.1 } else { 1.0 },
            ))
            .unwrap();
        for id in [a, b] {
            w.attach_shape(id, circle(0.5)).unwrap();
        }
        if swept {
            w.set_body_velocity(a, Vec2::X * 12., 0.).unwrap();
        }
        // A nearby moving support activates the carried-pair pass without touching either disk.
        let k = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::Y * 0.7))
            .unwrap();
        w.attach_shape(k, circle(0.1)).unwrap();
        w.set_body_velocity(k, Vec2::Y * 12., 0.).unwrap();
        let h = Count(Cell::new(0), Cell::new(0), swept);
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!((h.0.get(), h.1.get()), (1, 1), "swept={swept}");
        if swept {
            assert!(w.body_transform(a).unwrap().p.x > 0.19);
        }
    }
}

fn park(w: &mut World2d, p: Vec2) -> BodyId {
    let b = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(p)
        })
        .unwrap();
    w.attach_shape(b, circle(0.5)).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    b
}
#[test]
fn editing_a_support_wakes_unstepped_sleepers_only_near_its_footprint() {
    for desc in [
        BodyDesc2d::kinematic_at(Vec2::ZERO),
        BodyDesc2d::dynamic_at(Vec2::ZERO),
        BodyDesc2d::static_at(Vec2::ZERO),
    ] {
        for op in 0..7 {
            let mut w = world();
            let support = w.create_body(desc).unwrap();
            let s = w.attach_shape(support, circle(0.5)).unwrap();
            let near = park(&mut w, Vec2::Y);
            let far = park(&mut w, Vec2::X * 10.);
            match op {
                0 => w.destroy_body(support),
                1 => w.set_body_enabled(support, false),
                2 => w.set_body_transform(support, at(-Vec2::Y * 5.)),
                3 => w.set_body_type(
                    support,
                    if desc.body_type == BodyType::Static {
                        BodyType::Kinematic
                    } else {
                        BodyType::Static
                    },
                ),
                4 => w.set_shape_material(s, 0.1, 0.8, 0.),
                5 => w.set_shape_combine_rules(
                    s,
                    CoefficientCombineRule::Max,
                    CoefficientCombineRule::Min,
                ),
                _ => w.wake_touching(support),
            }
            .unwrap();
            assert_eq!(w.is_body_awake(near), Some(true), "op={op}");
            assert_eq!(w.is_body_awake(far), Some(false));
        }
    }
}
#[test]
fn detach_uses_live_pose_and_chain_material_uses_segment_footprint() {
    let mut w = world();
    let support = w.create_body(BodyDesc2d::static_at(Vec2::X * 10.)).unwrap();
    let s = w.attach_shape(support, circle(0.5)).unwrap();
    w.sync_queries().unwrap();
    w.set_body_transform(support, at(Vec2::ZERO)).unwrap();
    let near = park(&mut w, Vec2::Y);
    w.detach_shape(s).unwrap();
    assert_eq!(w.is_body_awake(near), Some(true));
    let chain = w
        .attach_chain(support, &ChainDesc2d::open([Vec2::X, -Vec2::X]))
        .unwrap();
    let on_chain = park(&mut w, -Vec2::Y * 0.5);
    w.set_chain_segment_material(
        &chain,
        0,
        ChainMaterial2d {
            friction: 0.1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(w.is_body_awake(on_chain), Some(true));
}

#[test]
fn locked_prismatic_row_constrains_translation_without_breaking_on_torque() {
    let mut w = world();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w
        .create_body(BodyDesc2d {
            fixed_rotation: true,
            linear_velocity: Vec2::Y,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    w.attach_shape(b, circle(0.5)).unwrap();
    let mut joint = JointDesc2d::prismatic(a, b, Vec2::ZERO, Vec2::ZERO, Vec2::X);
    if let JointKind2d::Prismatic {
        reference_angle, ..
    } = &mut joint.kind
    {
        *reference_angle = 0.3;
    }
    let j = w.create_joint(joint).unwrap();
    w.set_joint_break_limits(j, None, Some(0.001)).unwrap();
    w.step(DT).unwrap();
    assert!(w.joint_desc(j).is_some());
    assert!(w.body_velocity(b).unwrap().0.y.abs() < 0.01);
}
#[test]
fn enormous_inertia_skips_revolute_weld_and_wheel_angular_rows() {
    for kind in 0..3 {
        let mut w = world();
        let z = Vec2::ZERO;
        let a = w.create_body(BodyDesc2d::static_at(z)).unwrap();
        let b = w.create_body(BodyDesc2d::dynamic_at(z)).unwrap();
        w.attach_shape(b, circle(0.5)).unwrap();
        w.set_body_mass_properties(b, 1., z, 1.0e25).unwrap();
        w.set_body_velocity(b, z, 1.).unwrap();
        let mut desc = match kind {
            0 => JointDesc2d::revolute(a, b, z, z),
            1 => JointDesc2d::weld(a, b, z, z),
            _ => JointDesc2d::wheel(a, b, z, z, Vec2::Y),
        };
        if let JointKind2d::Revolute {
            enable_motor,
            max_motor_torque,
            ..
        }
        | JointKind2d::Wheel {
            enable_motor,
            max_motor_torque,
            ..
        } = &mut desc.kind
        {
            *enable_motor = true;
            *max_motor_torque = 100.;
        }
        let j = w.create_joint(desc).unwrap();
        w.set_joint_break_limits(j, None, Some(0.01)).unwrap();
        w.step(DT).unwrap();
        assert!(w.joint_desc(j).is_some(), "kind={kind}");
        assert!(w.body_velocity(b).unwrap().1 > 0.99);
    }
}
#[test]
fn detached_dynamic_wakes_on_velocity_but_ignores_loads() {
    let mut w = world();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    let shape = w.attach_shape(b, circle(0.5)).unwrap();
    w.detach_shape(shape).unwrap();
    w.set_body_sleeping(b, true).unwrap();

    w.set_body_velocity(b, Vec2::Y, 1.).unwrap();
    w.reconcile_body_state(b, at(Vec2::ZERO), Vec2::X, 2., ReconcilePolicy::default())
        .unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    w.set_body_sleeping(b, true).unwrap();
    let before = w.clone();
    w.apply_force(b, Vec2::X).unwrap();
    w.apply_torque(b, 3.).unwrap();
    w.apply_impulse(b, Vec2::Y).unwrap();
    w.apply_angular_impulse(b, 4.).unwrap();
    assert_eq!(w.body_velocity(b), Some((Vec2::ZERO, 0.)));
    assert_eq!(w.is_body_awake(b), Some(false));
    assert_eq!(diff_world_state_2d(&before, &w), None);
}
#[test]
fn explosion_walls_respect_masks_shape_and_all_five_body_exclusions() {
    let mut w = world();
    let wall = w.create_body(BodyDesc2d::static_at(Vec2::X)).unwrap();
    let s = w
        .attach_shape(wall, {
            let mut desc = circle(0.25);
            desc.filter = CollisionFilter::new(2, u32::MAX);
            desc
        })
        .unwrap();
    let target = w.create_body(BodyDesc2d::dynamic_at(Vec2::X * 2.)).unwrap();
    w.attach_shape(target, circle(0.25)).unwrap();
    let mut blast = ExplosionDesc2d::new(Vec2::ZERO, 3., 0., 1.);
    assert_eq!(w.explode(blast), Ok(0));
    let ids: [BodyId; 16] =
        ::core::array::from_fn(|_| w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap());
    w.sync_queries().unwrap();
    for filter in [
        QueryFilter2d {
            collision: CollisionFilter::new(1, 1),
            ..QueryFilter2d::ALL
        },
        QueryFilter2d {
            exclude_shape: Some(s),
            ..QueryFilter2d::ALL
        },
        QueryFilter2d {
            exclude_body: Some(wall),
            excluded_bodies: &ids,
            ..QueryFilter2d::ALL
        },
        QueryFilter2d {
            excluded_bodies: ::core::slice::from_ref(&wall),
            ..QueryFilter2d::ALL
        },
    ] {
        blast.filter = filter;
        assert_eq!(w.explode(blast), Ok(1));
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn signed_zero_is_canonical_for_origin_and_authoritative_positions() {
    let make = |x| {
        let v = DVec2::new(x, x);
        let mut w = World2dF64::try_with_origin(v, Vec2::ZERO, Default::default()).unwrap();
        let b = w.create_body_f64(v, BodyDesc2d::default()).unwrap();
        assert_eq!(w.origin().x.to_bits(), 0);
        assert_eq!(w.body_transform_f64(b).unwrap().p.y.to_bits(), 0);
        w
    };
    assert_eq!(diff_world_state_2d_f64(&make(-0.), &make(0.)), None);
}

#[test]
fn kinematic_sweep_and_carry_share_a_single_hook_decision() {
    struct Count(Cell<u32>);
    impl PhysicsHooks2d for Count {
        fn hook_scope(&self) -> baryx_2d::ContactHookScope {
            baryx_2d::ContactHookScope::All
        }
        fn ordered_pre_solve(&self, _: ContactContext2d, _: &mut SolverContact2d, latch: &mut u64) {
            self.0.set(self.0.get() + 1);
            *latch += 1;
        }
    }
    for gap in [0., 0.1] {
        let mut w = world();
        let a = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
        let b = w
            .create_body(BodyDesc2d::kinematic_at(Vec2::X * (1. + gap)))
            .unwrap();
        for id in [a, b] {
            w.attach_shape(id, circle(0.5)).unwrap();
        }
        w.set_body_velocity(b, -Vec2::X * 12., 0.).unwrap();
        let h = Count(Cell::new(0));
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(h.0.get(), 1, "gap={gap}");
    }
}
