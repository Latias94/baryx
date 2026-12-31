//! Regression oracles for contact patches, sleeping, streaming and destruction.
use baryx_3d::*;
use std::cell::Cell;
use std::sync::Arc;
const DT: f32 = 1. / 60.;
const O: Vec3 = Vec3::ZERO;
const X: Vec3 = Vec3::X;
const Y: Vec3 = Vec3::Y;
const Z: Vec3 = Vec3::Z;
fn cube() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()))
}
fn add(w: &mut World3d, desc: BodyDesc3d) -> (BodyId, ShapeId) {
    let b = w.create_body(desc).unwrap();
    (b, w.attach_shape(b, cube()).unwrap())
}
fn parked(w: &mut World3d, p: Vec3) -> BodyId {
    let mut d = BodyDesc3d::dynamic_at(p);
    d.start_asleep = true;
    let id = add(w, d).0;
    assert_eq!(w.is_body_awake(id), Some(false));
    id
}
fn encoded(w: &World3d) -> Vec<u8> {
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    bytes
}
struct Hook<F: Fn(&mut SolverContact3d)>(F);
impl<F: Fn(&mut SolverContact3d)> PhysicsHooks3d for Hook<F> {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        (self.0)(c)
    }
}

#[test]
fn scaled_patch_cannot_disable_the_following_material() {
    let mut w = World3d::new();
    let mesh = TriMesh3d::try_new(
        vec![(-X - Z) * 4., (Z - X) * 4., (X + Z) * 4., (X - Z) * 4.],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap()
    .with_triangle_materials(vec![1, 2])
    .unwrap();
    let a = w.create_body(BodyDesc3d::static_at(O)).unwrap();
    let floor = w
        .attach_shape(a, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
        .unwrap();
    let mut d = BodyDesc3d::dynamic_at(Y * 0.5);
    d.linear_velocity = -Y * 3.;
    let (b, shape) = add(&mut w, d);
    let calls = Cell::new(0);
    w.step_with_hooks(
        DT,
        &baryx_3d::InlineScheduler,
        &Hook(|c| {
            if calls.replace(calls.get() + 1) == 0 {
                c.mass_scale = ContactMassScale3d::new(1., 0., 1., 0.);
            }
        }),
    )
    .unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(w.manifold_count(floor, shape), 2);
    assert_eq!(w.contact_impulse(floor, shape, 0).unwrap().load, 0.);
    assert!(w.contact_impulse(floor, shape, 1).unwrap().load > 0.);
    assert!(w.body_velocity(b).unwrap().0.y > -1.);
}

#[test]
fn six_dof_warm_start_stays_bounded_across_the_swing_pole() {
    for axis in [JointAxis3d::Locked, JointAxis3d::Limited(-0.02, 0.)] {
        for (index, spin, pole) in [(3, X, Y), (4, Y, Z), (5, Z, Y)] {
            let mut w = World3d::try_with_config(
                O,
                SolverConfig {
                    substeps: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            let a = w.create_body(BodyDesc3d::static_at(O)).unwrap();
            let b = add(&mut w, BodyDesc3d::dynamic_at(O)).0;
            let mut axes = [JointAxis3d::Free; 6];
            axes[index] = axis;
            w.create_joint(JointDesc3d::generic_6dof(a, b, Default::default(), axes))
                .unwrap();
            for offset in [0.004, 0.0001, 0., -0.0001, -0.004] {
                let q = Quat::from_axis_angle(pole, std::f32::consts::PI - offset);
                w.sync_body_transform(b, O, q, false).unwrap();
                w.set_body_angular_velocity(b, spin * 2. + X + Y + Z)
                    .unwrap();
                w.step(DT).unwrap();
                let speed = w.body_velocity(b).unwrap().1.length();
                assert!(speed < 12., "{axis:?} {index} {offset} {speed}");
                assert!(w.events().quarantined.is_empty());
            }
        }
    }
}
fn cycle() -> Arc<FractureAsset3d> {
    let chunks = (0..3)
        .map(|i| {
            let mut shape = cube();
            shape.local_transform.p = X * i as f32;
            FractureChunkDesc3d {
                shape,
                anchored: false,
            }
        })
        .collect();
    let bonds = [(0, 1, 1.), (0, 2, 3.), (1, 2, 5.)].map(|(a, b, strength)| FractureBondDesc3d {
        a,
        b,
        normal: X,
        centroid: O,
        area: 1.,
        strength,
        impulse_threshold: 0.,
    });
    Arc::new(FractureAsset3d::new(chunks, bonds.to_vec()).unwrap())
}
#[test]
fn unanchored_cycle_keeps_parent_and_remaining_bonds_live() {
    let mut w = World3d::new();
    let parent = w.create_body(BodyDesc3d::dynamic_at(O)).unwrap();
    w.set_body_locked_axes(parent, LockedAxes3d(1)).unwrap();
    assert!(FractureSystem3d::attach(&mut w, parent, cycle()).is_err());
    assert_eq!(w.stats().shape_count, 0);
    w.set_body_locked_axes(parent, LockedAxes3d(0)).unwrap();
    let mut f = FractureSystem3d::attach(&mut w, parent, cycle()).unwrap();
    let hit = |chunk, force| FractureDamageEvent3d {
        chunk,
        point: O,
        impulse: X * force,
        radius: 0.,
    };
    assert_eq!(f.apply_damage(&mut w, &mut [hit(0, 1.)]).unwrap(), 0);
    assert_eq!(f.events(), [FractureEvent3d::BondBroken(0)]);
    assert_eq!(w.body_count(), 1);
    assert_eq!(f.apply_damage(&mut w, &mut [hit(0, 2.)]).unwrap(), 1);
    assert_ne!(f.chunk_owner_body(0), Some(parent));
    assert_eq!(f.chunk_owner_body(1), Some(parent));
    assert_eq!(f.chunk_owner_body(2), Some(parent));
    assert_eq!(f.apply_damage(&mut w, &mut [hit(1, 5.)]).unwrap(), 1);
    assert_eq!(f.chunk_owner_body(1), Some(parent));
    assert_ne!(f.chunk_owner_body(2), Some(parent));
}
#[test]
fn sparse_material_is_one_budgeted_record_and_diff_reports_key() {
    let mut w = World3d::new();
    let mut peer = World3d::new();
    let baseline = encoded(&w);
    let key = u16::MAX;
    let m = PhysicsMaterial3d {
        friction: 1e-24,
        restitution: -0.,
        rolling_resistance: 1e-25,
        twist_resistance: -0.,
        ..Default::default()
    };
    w.register_material(key, m).unwrap();
    let mat = w.material(key).unwrap();
    for value in [
        mat.friction,
        mat.restitution,
        mat.rolling_resistance,
        mat.twist_resistance,
    ] {
        assert_eq!(value.to_bits(), 0);
    }
    assert!(matches!(
        diff_world_state_3d(&w, &peer),
        Some(WorldStateDiff3d::Material {
            id: MaterialId(u16::MAX),
            a: Some(_),
            b: None
        })
    ));
    let bytes = encoded(&w);
    // One v1 section header, one count and one material record.
    assert_eq!(bytes.len(), baseline.len() + 16 + 8 + 28);
    let mut limits = BinaryLimits {
        max_shapes: 0,
        max_total_bytes: bytes.len(),
        ..Default::default()
    };
    assert!(matches!(
        peer.decode_binary_state_with_limits(&bytes, limits),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: BinaryLimitKind::Shapes,
            ..
        })
    ));
    limits.max_shapes = 1;
    peer.decode_binary_state_with_limits(&bytes, limits)
        .unwrap();
    assert_eq!(encoded(&peer), bytes);
    assert_eq!(diff_world_state_3d(&w, &peer), None);
    w.remove_material(key).unwrap();
    assert_eq!(encoded(&w), baseline);
    let b = parked(&mut w, O);
    w.register_material(key, m).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    w.set_body_sleeping(b, true).unwrap();
    w.register_material(key, mat).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    w.remove_material(key).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
}
#[test]
fn starting_sleepers_wake_on_either_static_footprint_and_receding_lift() {
    for action in 0..8 {
        let mut w = World3d::new();
        let (a, shape) = add(
            &mut w,
            if action == 7 {
                BodyDesc3d::kinematic_at(O)
            } else {
                BodyDesc3d::static_at(O)
            },
        );
        let b = parked(&mut w, Y);
        let far = parked(&mut w, X * 10. + Y);
        match action {
            0 => w.set_body_enabled(a, false),
            1 => w.set_body_type(a, BodyType::Dynamic),
            2 => w.set_body_type(a, BodyType::Kinematic),
            3 => w.set_body_transform(a, X * 10., Quat::IDENTITY),
            4 => w.set_shape_material(shape, 0.3, 0., 0.),
            5 => w.set_shape_tangent_speed(shape, 3.),
            6 => w.set_shape_combine_rules(
                shape,
                CoefficientCombineRule::DEFAULT_FRICTION,
                CoefficientCombineRule::DEFAULT_RESTITUTION,
            ),
            _ => {
                w.set_kinematic_target(a, -Y, Quat::IDENTITY).unwrap();
                w.step(DT).map(|_| ())
            }
        }
        .unwrap();
        assert_eq!(w.is_body_awake(b), Some(true), "case {action}");
        assert_eq!(w.is_body_awake(far), Some(action == 3));
    }
}
#[test]
fn soft_reconciliation_detects_new_sleeping_dynamic_overlap() {
    let mut w = World3d::new();
    let a = parked(&mut w, O);
    let b = parked(&mut w, X * 1.02);
    let mut pose = w.body_transform(a).unwrap();
    pose.p = X * 0.04;
    w.reconcile_body_state(a, pose, O, O, ReconcilePolicy::default())
        .unwrap();
    assert_eq!(w.is_body_awake(a), Some(true));
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
}

#[test]
fn spin_at_patch_center_matches_across_simd_and_workers() {
    let run = |mode, exec: &dyn TaskScheduler| {
        let mut w = World3d::try_with_config(
            -Y * 10.,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bodies = Vec::new();
        for i in 0..17 {
            let p = X * (i as f32 * 3.);
            add(&mut w, BodyDesc3d::static_at(p));
            bodies.push(add(&mut w, BodyDesc3d::dynamic_at(p + Y)).0);
        }
        let hook = Hook(|c| {
            c.surface_motion.angular = Y * 0.5;
            c.surface_motion.reference_offset = X * ((c.bodies[0].index / 2) as f32 * 3.);
            c.twist_resistance = 1.;
        });
        for _ in 0..3 {
            w.step_with_options(DT, exec, &AllowAllContactFilter, Some(&hook))
                .unwrap();
        }
        for b in bodies {
            let (v, spin) = w.body_velocity(b).unwrap();
            assert!(spin.y > 0.35 && v.x.abs() < 0.02, "{v:?} {spin:?}");
        }
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };
    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(run(mode, &InlineScheduler), reference);
        #[cfg(feature = "std")]
        for workers in 1..=16 {
            assert_eq!(run(mode, &ResidentThreadPool::new(workers)), reference);
        }
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn surface_pivot_preserves_fractional_world_offset() {
    let run = |x| {
        let mut w = World3dF64::new();
        let pivot = DVec3::new(x, 0., 0.);
        let a = w.create_body(BodyDesc3d::static_at(pivot)).unwrap();
        w.attach_shape(a, cube()).unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(pivot + DVec3::new(0., 1., 0.)))
            .unwrap();
        w.attach_shape(b, cube()).unwrap();
        w.step_with_hooks(
            DT,
            &baryx_3d::InlineScheduler,
            &Hook(|c| {
                c.surface_motion.angular = Y;
                c.reference_offset_f64 = Some(pivot + DVec3::new(0.25, 0., 0.));
            }),
        )
        .unwrap();
        w.body_velocity(b).unwrap()
    };
    let near = run(0.);
    assert!(near.0.z > 0.);
    assert_eq!(near, run(100_000_000.));
    let _: Option<(
        PreparedPhysicsCell3dF64,
        PreparedBody3dF64,
        ExplosionDamageSample3dF64,
        ExplosionScratch3dF64,
    )> = None;
}
#[test]
fn shifted_stream_matches_a_fresh_mount_and_roundtrips() {
    let mount = |origin| {
        let mut w = World3d::new();
        let field = HeightField3d::try_new(2, 2, Vec3::ONE, vec![0.; 4], None, None).unwrap();
        w.queue_static_chunk_mount(
            0,
            42,
            1,
            prepare_static_chunk_heightfield(field, origin).unwrap(),
        )
        .unwrap();
        w.commit_static_chunks().unwrap();
        w
    };
    let mut shifted = mount(DVec3::new(100., 0., 0.));
    let before = shifted.state_digest(DigestMode::ExactInternal).unwrap();
    let mut snap = World3dSnapshot::default();
    shifted.capture_snapshot(&mut snap);
    shifted.shift_origin(X * 100.).unwrap();
    let bytes = encoded(&shifted);
    let mut peer = World3d::new();
    peer.decode_binary_state(&bytes).unwrap();
    assert_eq!(encoded(&peer), bytes);
    let mut fresh = mount(DVec3::ZERO);
    fresh.shift_origin(O).unwrap();
    let direct = encoded(&fresh);
    assert_eq!(bytes, direct);
    shifted.restore_snapshot(&snap).unwrap();
    assert_eq!(
        shifted.state_digest(DigestMode::ExactInternal).unwrap(),
        before
    );
}
#[test]
fn unload_skips_broken_joint_and_reused_body_and_shape_indices() {
    let mut w = World3d::new();
    let cell = PreparedPhysicsCell3d {
        key: CellKey3d(5),
        bodies: [O, X * 3.]
            .map(|p| PreparedBody3d {
                body: BodyDesc3d::dynamic_at(p),
                shapes: vec![cube()],
            })
            .to_vec(),
        joints: vec![PreparedJoint3d {
            body_a: LocalBodyId(0),
            body_b: LocalBodyId(1),
            joint: JointDesc3d::fixed(BodyId::NULL, BodyId::NULL, Default::default())
                .with_break_force(0.001),
        }],
    };
    let mount = w.commit_prepared_cell(&cell).unwrap();
    w.step(DT).unwrap();
    assert!(w.joint_desc(mount.joints[0]).is_none());
    w.destroy_body(mount.bodies[0]).unwrap();
    let (other, shape) = add(&mut w, BodyDesc3d::dynamic_at(Z * 8.));
    w.unload_cell(&mount).unwrap();
    assert_eq!(w.body_count(), 1);
    assert!(w.body_transform(other).is_some());
    assert!(w.shape(shape).is_some());
}
#[test]
fn debris_restore_and_recreate_after_external_retirement() {
    let mut w = World3d::new();
    let mut pool = DebrisPool3d::prewarm(&mut w, 1, O, &cube(), CollisionFilter::ALL).unwrap();
    let desc = BodyDesc3d::dynamic_at(O);
    let h = pool.spawn(&mut w, 7, desc, cube()).unwrap().0;
    let original = pool.body(h).unwrap();
    let mut state = DebrisPoolState3d::default();
    let mut snap = World3dSnapshot::default();
    pool.capture_snapshot(&mut state);
    w.capture_snapshot(&mut snap);
    let mut events = Vec::with_capacity(1);
    for shape_only in [false, true] {
        if shape_only {
            let mut shape = None;
            w.visit_shapes(|id, b, _| {
                if b == original {
                    shape = Some(id)
                }
            });
            w.detach_shape(shape.unwrap()).unwrap();
        } else {
            w.destroy_body(original).unwrap();
        }
        assert_eq!(
            pool.advance(&mut w, [5, 6, 7], &mut Vec::new()),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(pool.body(h), Some(original));
        events.clear();
        pool.advance(&mut w, [5, 6, 7], &mut events).unwrap();
        assert_eq!(events[0].handle, h);
        assert_eq!(pool.body(h), None);
        let next = pool.spawn(&mut w, 8, desc, cube()).unwrap().0;
        assert_ne!(h, next);
        assert_eq!(w.body_count(), 1);
        assert_eq!(w.stats().shape_count, 1);
        w.restore_snapshot(&snap).unwrap();
        pool.restore_snapshot(&state).unwrap();
        assert_eq!(pool.body(h), Some(original));
        assert_eq!(pool.body(next), None);
    }
}
#[test]
fn occluder_exclusions_and_mounted_chunk_damage() {
    let mut w = World3d::new();
    let (wall, shape) = add(&mut w, BodyDesc3d::static_at(X * 2.));
    add(&mut w, BodyDesc3d::dynamic_at(X * 4.));
    let mut blast = ExplosionDesc3d::new(O, 6., 0., 1.);
    assert_eq!(w.explode(blast).unwrap(), 0);
    for i in 0..3 {
        blast.filter = QueryFilter3d::ALL;
        match i {
            0 => blast.filter.exclude_body = Some(wall),
            1 => blast.filter.excluded_bodies = ::core::slice::from_ref(&wall),
            _ => blast.filter.exclude_shape = Some(shape),
        }
        assert_eq!(w.explode(blast).unwrap(), 1);
    }
    let mut w = World3d::new();
    w.mount_static_chunk(StaticChunkBvh4_3d::prepare(
        DVec3::ZERO,
        vec![foundation::bvh::Bvh4Leaf3d {
            bounds: Aabb3::new(X - Vec3::splat(0.25), X + Vec3::splat(0.25)),
            leaf_id: 3,
            tie_key: 7,
            filter: CollisionFilter::ALL,
        }],
    ))
    .unwrap();
    let mut scratch = ExplosionScratch3d::default();
    scratch.set_collect_damage(true);
    blast.filter = QueryFilter3d::ALL;
    let report = w.explode_with_scratch(blast, &mut scratch).unwrap();
    assert_eq!(report.affected_bodies, 0);
    assert_eq!(report.damage_samples, 1);
    assert!(scratch.damage_samples()[0].local_impulse.x > 0.);
}
#[test]
fn pulley_edit_validates_and_full_loop_has_no_seam_limit() {
    let mut w = World3d::new();
    let a = add(&mut w, BodyDesc3d::static_at(O)).0;
    let b = add(&mut w, BodyDesc3d::dynamic_at(X * 2.)).0;
    let id = w
        .create_joint(JointDesc3d::pulley(a, b, Y, Y + X * 2., O, O, 1., 2., true))
        .unwrap();
    for length in [-1., f32::NAN] {
        assert!(w.set_pulley_max_length(id, length).is_err());
    }
    w.set_body_sleeping(b, true).unwrap();
    w.set_pulley_max_length(id, 1.5).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    assert!(matches!(w.joint_desc(id).unwrap().kind,JointKind3d::Pulley(p) if p.max_length==1.5));
    let path = PathConstraintPathHermite3d::try_new(
        [(X, Z), (Z, -X), (-X, -Z), (-Z, X)]
            .map(|(p, t)| PathHermitePoint3d::new(p, t, Y))
            .to_vec(),
        true,
    )
    .unwrap();
    let end = path.max_fraction();
    let path = w.register_path(Arc::new(path)).unwrap();
    let rail = w
        .create_joint(JointDesc3d::path(
            a,
            b,
            Default::default(),
            PathConstraint3d::new(path).with_limits(0., end),
        ))
        .unwrap();
    assert!(matches!(w.joint_desc(rail).unwrap().kind,JointKind3d::Path(p) if p.limits.is_none()));
    assert!(w.set_pulley_max_length(rail, 3.).is_err());
}

#[cfg(feature = "articulation")]
mod trees {
    use super::*;
    fn mass() -> LinkBody {
        LinkBody::from_diagonal(1., O, Vec3::splat(0.1))
    }
    fn ball(r: f32) -> ShapeDesc3d {
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
    }
    fn floating(w: &mut World3d, p: Vec3, r: f32) -> (ArticulationId, ArticulationLinkId) {
        let tree = ArticulationTree::new(
            Base::Floating(mass()),
            Transform3 {
                p,
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(id, 0).unwrap();
        w.attach_articulation_shape(link, ball(r)).unwrap();
        (id, link)
    }
    #[test]
    fn link_twist_tracks_centered_turntable() {
        let mut w = World3d::new();
        let (floor, _) = add(&mut w, BodyDesc3d::static_at(O));
        let (_, l) = floating(&mut w, Y, 0.5);
        for _ in 0..8 {
            w.step_with_hooks(
                DT,
                &baryx_3d::InlineScheduler,
                &Hook(|c| {
                    c.twist_resistance = 1.;
                    c.surface_motion.angular = if c.bodies[0] == floor { Y } else { -Y };
                }),
            )
            .unwrap();
        }
        let v = w.articulation_link_velocity(l).unwrap();
        assert!((v.angular.y - 1.).abs() < 0.01, "{v:?}");
    }
    #[test]
    fn bullet_link_ccd_transmits_tangential_motion() {
        let run = |speed| {
            let mut w = World3d::try_with_config(
                O,
                SolverConfig {
                    substeps: 1,
                    enable_dynamic_ccd: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let (_, l) = floating(&mut w, O, 0.1);
            let mut d = BodyDesc3d::dynamic_at(-X);
            d.linear_velocity = X * 120.;
            d.is_bullet = true;
            let b = w.create_body(d).unwrap();
            w.attach_shape(b, ball(0.1)).unwrap();
            w.step_with_hooks(
                DT,
                &baryx_3d::InlineScheduler,
                &Hook(|c| {
                    c.friction = 1.;
                    c.surface_motion.linear = if c.bodies[0] == b {
                        -Y * speed
                    } else {
                        Y * speed
                    };
                }),
            )
            .unwrap();
            let v = w.body_velocity(b).unwrap().0;
            assert!(v.x < 10.);
            (v.y, w.articulation_link_velocity(l).unwrap().linear.y)
        };
        assert_eq!(run(0.), (0., 0.));
        let (bullet, link) = run(4.);
        assert!(bullet > 0.1 && link < 0., "{bullet} {link}");
    }
    #[test]
    fn sleeping_link_sensor_has_one_enter_and_one_real_exit() {
        let mut w = World3d::new();
        w.set_gravity(O).unwrap();
        let (floor, _) = add(&mut w, BodyDesc3d::static_at(O));
        let (tree, _) = floating(&mut w, Y * 0.99, 0.5);
        let hook = Hook(|c| c.mode = ContactResponseMode::Sensor);
        for i in 0..100 {
            w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &hook)
                .unwrap();
            if i == 0 {
                assert!(w.events().sensors[0].entered);
            } else {
                assert!(w.events().sensors.is_empty(), "{i}");
            }
        }
        assert_eq!(w.is_articulation_sleeping(tree), Some(true));
        w.sync_body_transform(floor, -Y, Quat::IDENTITY, false)
            .unwrap();
        assert_eq!(w.is_articulation_sleeping(tree), Some(false));
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &hook)
            .unwrap();
        assert_eq!(w.events().sensors.len(), 1);
        assert!(!w.events().sensors[0].entered);
    }
    #[test]
    fn sleeping_support_hook_runs_once_when_it_wakes_a_tree() {
        #[derive(Default)]
        struct Ignore(Cell<usize>, Cell<usize>);
        impl PhysicsHooks3d for Ignore {
            fn hook_scope(&self) -> ContactHookScope {
                ContactHookScope::All
            }
            fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
                self.0.set(self.0.get() + 1);
                c.enabled = false;
            }
            fn pre_solve(&self, _: &SolverContact3d) {
                self.1.set(self.1.get() + 1);
            }
        }
        let mut w = World3d::new();
        let (_, shape) = add(&mut w, BodyDesc3d::static_at(O));
        let (tree, _) = floating(&mut w, Y, 0.5);
        for _ in 0..120 {
            w.step(DT).unwrap();
        }
        assert_eq!(w.is_articulation_sleeping(tree), Some(true));
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        w.set_shape_tangent_speed(shape, 1.).unwrap();
        assert_eq!(w.is_articulation_sleeping(tree), Some(false));
        w.restore_snapshot(&snap).unwrap();
        w.register_material(3, PhysicsMaterial3d::default())
            .unwrap();
        assert_eq!(w.is_articulation_sleeping(tree), Some(false));
        w.restore_snapshot(&snap).unwrap();
        let hook = Ignore::default();
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &hook)
            .unwrap();
        assert_eq!((hook.0.get(), hook.1.get()), (1, 1));
        assert_eq!(w.is_articulation_sleeping(tree), Some(false));
    }
    #[test]
    fn locked_swing_does_not_consume_the_twist_drive_budget() {
        let run = |target_vel| {
            let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
            let drive = Drive {
                damping: 100.,
                target_vel,
                max_force: 1.,
                ..Default::default()
            };
            tree.add_link(
                0,
                Transform3::IDENTITY,
                mass(),
                ArticulationJoint::Spherical {
                    swing_limit: Some(0.),
                    twist_limit: None,
                    drive: Some(drive),
                },
                JointState::default(),
            )
            .unwrap();
            tree.substep(DT, O).unwrap();
            tree.joint_state(1).unwrap().velocity
        };
        let twist = run(X);
        assert!(twist.x > 0.);
        assert_eq!(twist, run(X + Y * 1000.));
    }
    #[test]
    fn locked_ik_column_cannot_absorb_reachable_motion() {
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        for (parent, limits) in [(0, Some((0., 0.))), (1, None)] {
            tree.add_link(
                parent,
                Transform3::IDENTITY,
                mass(),
                ArticulationJoint::Prismatic {
                    axis: X,
                    limits,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        }
        let mut delta = [0.; 2];
        let result = tree
            .solve_ik_target(
                IkTarget3d::position(2, O, X * 0.1),
                IkSettings3d {
                    max_iterations: 1,
                    damping: 0.001,
                    max_step: 1.,
                    position_tolerance: 1e-4,
                    ..Default::default()
                },
                Some(&mut delta),
            )
            .unwrap();
        assert!(result.converged, "{result:?}");
        assert_eq!(delta[0], 0.);
        assert!((delta[1] - 0.1).abs() < 1e-4);
    }
}

#[test]
fn massless_physical_fixtures_are_rejected_before_attachment() {
    let mut shape = cube();
    shape.density = 0.;
    let chunk = FractureChunkDesc3d {
        shape,
        anchored: false,
    };
    assert!(matches!(
        FractureAsset3d::new(vec![chunk], vec![]),
        Err(PhysicsError::InvalidParameter)
    ));
}

#[test]
fn streamed_terrain_damage_uses_the_nearest_projected_triangle() {
    let mut w = World3d::new();
    let field = HeightField3d::try_new(2, 2, Vec3::ONE, vec![0.; 4], None, None).unwrap();
    w.queue_static_chunk_mount(
        0,
        42,
        1,
        prepare_static_chunk_heightfield(field, DVec3::ZERO).unwrap(),
    )
    .unwrap();
    w.commit_static_chunks().unwrap();
    let mut scratch = ExplosionScratch3d::default();
    scratch.set_collect_damage(true);
    let blast = ExplosionDesc3d::new(Vec3::new(0.25, 1., 0.25), 2., 0., 2.);
    let report = w.explode_with_scratch(blast, &mut scratch).unwrap();
    assert_eq!(report.affected_bodies, 0);
    assert_eq!(report.damage_samples, 1);
    assert_eq!(scratch.damage_samples()[0].impulse, -Y);
}

#[test]
fn overflow_in_a_surface_field_rejects_the_whole_step() {
    let mut w = World3d::new();
    add(&mut w, BodyDesc3d::static_at(O));
    add(&mut w, BodyDesc3d::dynamic_at(Y));
    let before = w.state_digest(DigestMode::ExactInternal).unwrap();
    let result = w.step_with_hooks(
        DT,
        &baryx_3d::InlineScheduler,
        &Hook(|c| {
            c.surface_motion.angular = Y * f32::MAX;
            c.surface_motion.reference_offset = X * 10.;
        }),
    );
    assert_eq!(result, Err(PhysicsError::NonFinite));
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
}

#[test]
fn rotated_watchtower_45_degree_stack_stays_upright_across_simd_modes() {
    let run = |mode: SimdMode| {
        let mut w = World3d::new();
        w.set_config(SolverConfig {
            simd_mode: mode,
            ..Default::default()
        })
        .unwrap();
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::Y * -0.2))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(16., 0.2, 16.)).unwrap(),
            )),
        )
        .unwrap();

        let half = Vec3::new(0.48, 0.30, 0.48);
        let mut ids = Vec::with_capacity(12);
        for tier in 0..12usize {
            let mut desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.30 + tier as f32 * 0.605, 0.0));
            if tier % 2 == 1 {
                desc.rotation = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_4);
            }
            let id = w.create_body(desc).unwrap();
            let mut sd = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()));
            sd.density = 1.1;
            w.attach_shape(id, sd).unwrap();
            ids.push(id);
        }
        for _ in 0..240 {
            w.step(DT).unwrap();
        }
        let ys: Vec<f32> = ids
            .iter()
            .map(|&id| w.body_transform(id).unwrap().p.y)
            .collect();
        let min_dy = ys
            .windows(2)
            .map(|p| p[1] - p[0])
            .fold(f32::INFINITY, |a, b| if b < a { b } else { a });
        assert!(
            min_dy >= 0.590 && ys[11] >= 6.85,
            "45-degree watchtower sagged under mode={mode:?}: top={:.4} min_dy={:.4}",
            ys[11],
            min_dy
        );
        w.state_digest(DigestMode::ExactInternal).unwrap()
    };

    let reference = run(SimdMode::Scalar4);
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(run(mode), reference, "digest mismatch for {mode:?}");
    }
}

#[test]
fn debug_draw_bvh_skips_empty_subtrees_after_all_dynamic_bodies_sleep() {
    struct FiniteSink {
        lines: usize,
        nonfinite: usize,
    }
    impl DebugDraw3d for FiniteSink {
        fn line(&mut self, a: Vec3, b: Vec3, _color: u32) {
            self.lines += 1;
            if !a.is_finite() || !b.is_finite() {
                self.nonfinite += 1;
            }
        }
        fn point(&mut self, p: Vec3, _size: f32, _color: u32) {
            if !p.is_finite() {
                self.nonfinite += 1;
            }
        }
        fn triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, _color: u32) {
            if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                self.nonfinite += 1;
            }
        }
    }

    let mut w = World3d::new();
    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::Y * -0.5))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(16., 0.5, 16.)).unwrap(),
        )),
    )
    .unwrap();
    for x in 0..8 {
        for z in 0..4 {
            add(
                &mut w,
                BodyDesc3d::dynamic_at(Vec3::new(x as f32 * 1.5 - 5.0, 0.5, z as f32 * 1.5 - 2.0)),
            );
        }
    }
    for _ in 0..180 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.stats().awake_dynamic_body_count, 0);
    let mut sink = FiniteSink {
        lines: 0,
        nonfinite: 0,
    };
    w.debug_draw(
        DebugDrawFlags {
            bvh: true,
            ..Default::default()
        },
        &mut sink,
    );
    assert!(sink.lines > 0);
    assert_eq!(sink.nonfinite, 0);
}

#[test]
fn batch_preserves_sibling_sleep() {
    for rev in [false, true] {
        let mut w = World3d::new();
        w.step(DT).unwrap();
        let mut d = BodyDesc3d::dynamic_at(Y);
        d.start_asleep = true;
        let sh = [cube()];
        let mut items = [d, BodyDesc3d::static_at(O)].map(|body| BodyBatchItem3d {
            body,
            shapes: &sh,
            enabled: true,
        });
        if rev {
            items.reverse();
        }
        let mut ids = Vec::new();
        w.create_bodies_batch(&items, &mut ids).unwrap();
        assert_eq!(w.is_body_awake(ids[rev as usize]), Some(false));
    }
}
#[test]
fn static_sensor_edits_preserve_sleep() {
    for detach in [false, true] {
        let mut w = World3d::new();
        let b = w.create_body(BodyDesc3d::static_at(O)).unwrap();
        let mut d = cube();
        d.is_sensor = true;
        let sh = w.attach_shape(b, d).unwrap();
        let visitor = parked(&mut w, O);
        w.step(DT).unwrap();
        if detach {
            w.detach_shape(sh).unwrap();
        } else {
            w.set_shape_filter(sh, CollisionFilter::new(2, 0)).unwrap();
        }
        assert_eq!(w.is_body_awake(visitor), Some(false));
    }
}
#[test]
fn discrete_one_way_landing() {
    for gap in [0.025, 0.045, 0.06, 0.12, 0.2, 0.3] {
        let mut w = World3d::new();
        let mut cfg = *w.config();
        cfg.speculative_distance = 0.01;
        w.set_config(cfg).unwrap();
        let (_, sh) = add(&mut w, BodyDesc3d::static_at(O));
        w.set_one_way_surface(sh, Some(OneWaySurface3d { normal: Y }))
            .unwrap();
        let mut d = BodyDesc3d::dynamic_at(Y * (1. + gap));
        d.linear_velocity = -Y * 5.;
        let b = w.create_body(d).unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        for _ in 0..30 {
            w.step(DT).unwrap();
        }
        assert!(w.body_transform(b).unwrap().p.y > 0.96, "{gap}");
    }
}
#[test]
fn vertical_drop_on_split_mesh() {
    let mut w = World3d::new();
    let mesh = TriMesh3d::try_new(
        vec![-X - Z, Z - X, X + Z, X - Z],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap();
    let a = w.create_body(BodyDesc3d::static_at(O)).unwrap();
    w.attach_shape(a, ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())))
        .unwrap();
    let mut d = BodyDesc3d::dynamic_at(Y * 0.495 + X * 0.08);
    d.linear_velocity = -Y * 5.;
    d.enhanced_internal_edge_removal = true;
    let b = w.create_body(d).unwrap();
    w.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w.step(DT).unwrap();
    let v = w.body_velocity(b).unwrap().0;
    assert_eq!((v.x, v.z), (0., 0.));
}

#[test]
fn hook_sensor_uses_edited_gap() {
    let mut w = World3d::new();
    add(&mut w, BodyDesc3d::static_at(O));
    add(&mut w, BodyDesc3d::dynamic_at(Y * 0.98));
    let hook = Hook(|c| {
        c.mode = ContactResponseMode::Sensor;
        c.separation = 0.1;
    });
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &hook)
        .unwrap();
    assert!(w.events().sensors.is_empty());
}

#[test]
fn bullet_glides_to_real_wall() {
    for enhanced in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(O).unwrap();
        for p in [-X * 0.5, X * 0.5, X * 1.5 + Y] {
            let b = w.create_body(BodyDesc3d::static_at(p)).unwrap();
            let mut d = cube();
            d.friction = 0.;
            w.attach_shape(b, d).unwrap();
        }
        let mut d = BodyDesc3d::dynamic_at(Vec3::new(-0.7, 0.99, 0.));
        d.is_bullet = true;
        d.enhanced_internal_edge_removal = enhanced;
        d.linear_velocity = X * 60.;
        let b = w.create_body(d).unwrap();
        let mut ball = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        ball.friction = 0.;
        w.attach_shape(b, ball).unwrap();
        w.step(DT).unwrap();
        assert!(
            w.body_velocity(b).unwrap().0.x > 59.9,
            "{:?}",
            w.body_velocity(b)
        );
        w.step(DT).unwrap();
        assert!(w.body_transform(b).unwrap().p.x <= 0.501);
    }
}

#[test]
fn discrete_crossing_uses_previous_support() {
    let mut w = World3d::new();
    let (_, sh) = add(&mut w, BodyDesc3d::static_at(O));
    w.set_one_way_surface(sh, Some(OneWaySurface3d { normal: Y }))
        .unwrap();
    let mut d = BodyDesc3d::dynamic_at(Y * 1.04);
    d.linear_velocity = -Y * 5.;
    let b = w.create_body(d).unwrap();
    w.attach_shape(
        b,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w.sync_body_transform(b, Y * (1.04 - 5. * DT), Quat::IDENTITY, false)
        .unwrap();
    w.step(DT).unwrap();
    assert!(w.body_velocity(b).unwrap().0.y > -1.);
}

#[cfg(feature = "f64-world")]
#[test]
fn edited_plane_far_origin() {
    fn solve(y: f64) -> Vec3 {
        let mut w = World3dF64::new();
        let a = w.create_body(BodyDesc3d::static_at(DVec3::Y * y)).unwrap();
        let h = HalfSpace3d::try_new(Y, -y as f32).unwrap();
        w.attach_shape(a, ShapeDesc3d::new(Shape3d::HalfSpace(h)))
            .unwrap();
        let b = w
            .create_body(BodyDesc3d::dynamic_at(DVec3::Y * 0.49))
            .unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
        w.set_body_linear_velocity(b, -Y).unwrap();
        w.step_with_hooks(
            DT,
            &baryx_3d::InlineScheduler,
            &Hook(|c| c.separation = 0.01),
        )
        .unwrap();
        w.body_velocity(b).unwrap().0
    }
    assert_eq!(solve(0.), solve(1_048_576.));
    assert_eq!(solve(0.), solve(1_073_741_824.));
}

#[test]
fn glide_across_t_junction_and_chunks() {
    for kind in 0..5 {
        let mut w = World3d::new();
        let mut ground = |p, shape| {
            let id = w.create_body(BodyDesc3d::static_at(p)).unwrap();
            let mut d = ShapeDesc3d::new(shape);
            d.friction = 0.;
            w.attach_shape(id, d).unwrap();
        };
        let grid = || {
            Shape3d::Voxels(
                VoxelGrid3d::try_new([1; 3], Vec3::new(2., 1., 2.), vec![1], None)
                    .unwrap()
                    .into(),
            )
        };
        if kind <= 1 {
            let mut vertices = vec![-X * 2. - Z, -X * 2. + Z, Z, -Z];
            let mut indices = vec![[0, 1, 2], [0, 2, 3]];
            if kind == 0 {
                vertices.extend([O, X * 2. - Z, X * 2. + Z]);
                indices.extend([[3, 4, 5], [4, 2, 6], [4, 6, 5]]);
            }
            ground(
                O,
                Shape3d::TriMesh(TriMesh3d::try_new(vertices, indices).unwrap().into()),
            );
        } else if kind == 2 {
            ground(
                -X * 2. - Z,
                Shape3d::HeightField(
                    HeightField3d::try_new(2, 2, Vec3::new(2., 1., 2.), vec![0.; 4], None, None)
                        .unwrap()
                        .into(),
                ),
            );
        } else if kind == 3 {
            ground(O, Shape3d::HalfSpace(HalfSpace3d::try_new(Y, 0.).unwrap()));
        } else {
            ground(-X * 2. - Y - Z, grid());
        }
        if kind == 4 {
            ground(-Y - Z, grid());
        } else if kind != 0 {
            ground(
                X - Y * 0.5,
                Shape3d::Box(Box3d::try_new(Vec3::new(1., 0.5, 1.)).unwrap()),
            );
        }
        let mut d = BodyDesc3d::dynamic_at(-X * 0.65 + Y * 0.495 + Z * 0.01);
        d.linear_velocity = X * 3.;
        d.enhanced_internal_edge_removal = true;
        let body = w.create_body(d).unwrap();
        let mut sh = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        sh.friction = 0.;
        w.attach_shape(body, sh).unwrap();
        for _ in 0..26 {
            w.step(DT).unwrap();
            let v = w.body_velocity(body).unwrap().0;
            assert!(
                (v.x - 3.).abs() < 0.001 && v.z.abs() < 0.001,
                "{kind}: {v:?}"
            );
        }
        assert!(w.body_transform(body).unwrap().p.y > 0.48);
    }
}

#[test]
fn recycled_shape_order_and_material_section_round_trip_together() {
    for count in [3, 70] {
        let mut w = World3d::new();
        let (b, first) = add(&mut w, BodyDesc3d::static_at(O));
        for i in 1..count {
            add(&mut w, BodyDesc3d::static_at(X * (i as f32 * 2.)));
        }
        w.detach_shape(first).unwrap();
        w.attach_shape(b, cube()).unwrap();
        w.register_material(9, PhysicsMaterial3d::default())
            .unwrap();
        let bytes = encoded(&w);
        let mut other = World3d::new();
        other.decode_binary_state(&bytes).unwrap();
        assert_eq!(diff_world_state_3d(&w, &other), None);
        assert_eq!(encoded(&other), bytes);
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal),
            other.state_digest(DigestMode::ExactInternal)
        );
    }
}
