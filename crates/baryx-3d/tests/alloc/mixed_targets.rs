//! Public controller seams, including replay and allocation regressions.
use ImpulseTarget3d::Rigid;
use baryx_3d::{foundation::bvh::Bvh4Leaf3d, query::QueryTarget3d as Target, *};

fn unit_body(w: &mut World3d) -> BodyId {
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.set_body_mass_properties(id, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    id
}
fn sphere() -> ShapeDesc3d {
    let mut d = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
    d.material_id = 9;
    d
}
#[test]
fn collider_targets_and_primitive_material_overrides() {
    crate::measure();
    let mut w = World3d::new();
    let b = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mesh = TriMesh3d::try_new(
        vec![Vec3::ZERO, Vec3::Z, Vec3::X + Vec3::Z, Vec3::X],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap()
    .with_triangle_materials(vec![0, 7])
    .unwrap();
    let field =
        HeightField3d::try_new(3, 2, Vec3::ONE, vec![0.; 6], None, Some(vec![0, 7])).unwrap();
    let voxels = VoxelGrid3d::try_new([2, 1, 1], Vec3::ONE, vec![3], Some(vec![0, 7])).unwrap();
    for (geom, stride) in [
        (Shape3d::TriMesh(mesh.into()), 1),
        (Shape3d::HeightField(field.into()), 2),
        (Shape3d::Voxels(voxels.into()), 12),
    ] {
        let mut desc = ShapeDesc3d::new(geom);
        desc.material_id = 9;
        let shape = w.attach_shape(b, desc).unwrap();
        let target = Some(Target::Rigid { body: b, shape });
        assert_eq!(w.resolve_query_target(shape), target);
        assert_eq!(w.shape_sub_material_id(shape, 0), Some(9));
        let view = w.sync_queries().unwrap();
        assert_eq!(view.resolve_query_target(shape), target);
        assert_eq!(view.shape_sub_material_id(shape, stride), Some(7));
        let snapshot = view.capture_query_snapshot();
        assert_eq!(snapshot.resolve_query_target(shape), target);
        assert_eq!(snapshot.shape_sub_material_id(shape, stride), Some(7));
    }
    let shape = w.attach_shape(b, sphere()).unwrap();
    assert_eq!(w.shape_sub_material_id(shape, u32::MAX), Some(9));
    w.destroy_body(b).unwrap();
    let chunk = w
        .mount_static_chunk(StaticChunkBvh4_3d::prepare(
            DVec3::ZERO,
            vec![Bvh4Leaf3d {
                leaf_id: 0,
                bounds: Aabb3::new(-Vec3::ONE, Vec3::ONE),
                filter: CollisionFilter::ALL,
                tie_key: 1,
            }],
        ))
        .unwrap();
    let mut hits = vec![];
    w.sync_queries()
        .unwrap()
        .query_aabb(
            Aabb3::new(-Vec3::ONE, Vec3::ONE),
            QueryFilter3d::ALL,
            &mut hits,
        )
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(w.resolve_query_target(shape), None);
    assert_eq!(w.shape_sub_material_id(shape, 0), None);
    let shape = hits[0];
    assert_eq!(
        w.resolve_query_target(shape),
        Some(Target::Rigid {
            body: w.shape_owner(shape).unwrap(),
            shape
        })
    );
    w.unmount_static_chunk(chunk).unwrap();
    assert_eq!(w.resolve_query_target(shape), None);
}

#[test]
fn rigid_impulse_pair_validates_both_endpoints_before_waking() {
    crate::measure();
    let mut w = World3d::new();
    let a = unit_body(&mut w);
    let b = unit_body(&mut w);
    let z = Vec3::ZERO;
    let load = (Rigid(a), Vec3::Y, Vec3::X, Vec3::Z);
    w.apply_paired_impulse(load, (Rigid(b), z, -Vec3::X, z))
        .unwrap();
    assert_eq!(w.point_velocity_target(Rigid(a), Vec3::Y), Ok(Vec3::X));
    assert_eq!(w.point_velocity_target(Rigid(b), z), Ok(-Vec3::X));
    assert_eq!(
        w.point_impulse_response_target(Rigid(a), Vec3::Y, Vec3::X * 2.),
        Ok(2.)
    );
    for desc in [BodyDesc3d::static_at(z), BodyDesc3d::kinematic_at(z)] {
        let fixed = Rigid(w.create_body(desc).unwrap());
        assert_eq!(w.point_impulse_response_target(fixed, z, Vec3::X), Ok(0.));
    }
    w.set_body_sleeping(a, true).unwrap();
    let bad = (Rigid(b), z, Vec3::splat(f32::NAN), z);
    for stage in 0..3 {
        if stage == 1 {
            w.set_body_enabled(b, false).unwrap();
        }
        if stage == 2 {
            w.destroy_body(b).unwrap();
        }
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        let other = if stage == 0 {
            bad
        } else {
            (Rigid(b), z, Vec3::X, z)
        };
        assert!(w.apply_paired_impulse(load, other).is_err());
        assert_eq!(w.is_body_awake(a), Some(false));
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    }
}

#[cfg(feature = "articulation")]
mod articulated {
    use super::*;
    use ImpulseTarget3d::Link;
    use baryx_3d::foundation::hash::CanonicalHasher;
    const DT: f32 = 1. / 60.;
    fn tree() -> ArticulationTree {
        ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
            Transform3::IDENTITY,
        )
        .unwrap()
    }
    fn insert(w: &mut World3d, tree: ArticulationTree) -> ArticulationLinkId {
        let id = w.create_articulation(tree).unwrap();
        w.articulation_link(id, 0).unwrap()
    }
    #[test]
    fn live_and_frozen_link_targets_keep_the_collider_and_material() {
        crate::measure();
        let mut w = World3d::new();
        let link = insert(&mut w, tree());
        w.attach_articulation_shape(link, sphere()).unwrap();
        let view = w.sync_queries().unwrap();
        let mut shape = ShapeId::NULL;
        view.visit_articulation_shapes_in_aabb(
            Vec3::ZERO,
            Aabb3::new(-Vec3::ONE, Vec3::ONE),
            QueryFilter3d::ALL,
            |_, s, _, _| shape = s,
        )
        .unwrap();
        let target = Some(Target::ArticulationLink { link, shape });
        assert_eq!(view.resolve_query_target(shape), target);
        assert_eq!(view.shape_sub_material_id(shape, 0), Some(9));
        let snapshot = view.capture_query_snapshot();
        w.destroy_articulation(link.articulation()).unwrap();
        assert_eq!(w.resolve_query_target(shape), None);
        assert_eq!(snapshot.resolve_query_target(shape), target);
        assert_eq!(snapshot.shape_sub_material_id(shape, 0), Some(9));
    }
    #[test]
    fn link_impulse_pairs_use_coupled_aba_and_commit_only_after_both_trials() {
        crate::measure();
        let mut w = World3d::new();
        let z = Vec3::ZERO;
        let a = insert(&mut w, tree());
        let b = insert(&mut w, tree());
        let body = unit_body(&mut w);
        w.set_body_sleeping(body, true).unwrap();
        let load = (Link(a), z, Vec3::X, z);
        w.apply_paired_impulse(load, (Rigid(body), z, -Vec3::X, z))
            .unwrap();
        assert_eq!(w.point_velocity_target(Rigid(body), z), Ok(-Vec3::X));
        assert_eq!(w.point_velocity_target(Link(a), z), Ok(Vec3::X));
        w.apply_paired_impulse(load, (Link(b), z, -Vec3::X, z))
            .unwrap();
        assert_eq!(w.point_velocity_target(Link(a), z), Ok(Vec3::X * 2.));
        assert_eq!(w.point_velocity_target(Link(b), z), Ok(-Vec3::X));
        assert_eq!(
            w.point_impulse_response_target(Link(a), Vec3::Y, Vec3::X),
            Ok(2.)
        );
        let fixed = insert(
            &mut w,
            ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap(),
        );
        assert_eq!(
            w.point_impulse_response_target(Link(fixed), z, Vec3::X),
            Ok(0.)
        );
        let mut model = tree();
        model
            .add_link(
                0,
                Transform3::IDENTITY,
                LinkBody::from_diagonal(1., z, Vec3::ONE),
                ArticulationJoint::Spherical {
                    swing_limit: None,
                    twist_limit: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        let root = insert(&mut w, model.clone());
        let child = w.articulation_link(root.articulation(), 1).unwrap();
        model
            .apply_paired_impulse(0, Vec3::X, 1, Vec3::Y, Vec3::Z, Vec3::X)
            .unwrap();
        w.apply_paired_impulse(
            (Link(root), Vec3::X, Vec3::Z, Vec3::X),
            (Link(child), Vec3::Y, -Vec3::Z, -Vec3::X),
        )
        .unwrap();
        for id in [root, child] {
            assert_eq!(
                w.articulation_link_velocity(id),
                model.link_velocity(id.link_index())
            );
        }
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        for p in [Vec3::splat(f32::NAN), Vec3::splat(f32::MAX)] {
            assert!(
                w.apply_paired_impulse(load, (Link(b), p, Vec3::X * 8., z))
                    .is_err()
            );
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        }
        w.destroy_articulation(b.articulation()).unwrap();
        assert!(w.apply_paired_impulse(load, (Link(b), z, z, z)).is_err());
        assert_eq!(w.point_velocity_target(Link(a), z), Ok(Vec3::X * 2.));
    }

    // Equal unit masses, with a damper on the relative X velocity. Repeated
    // reports of the same support must not double its momentum or mobility.
    #[derive(Clone)]
    struct Damper {
        body: [BodyId; 1],
        link: ArticulationLinkId,
        warm: u32,
        stored: u32,
        reused: bool,
        velocity: f32,
        fail: Option<bool>,
    }
    impl UserConstraint for Damper {
        fn bodies(&self) -> &[BodyId] {
            &self.body
        }
        fn prepare_substep(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            for row in ctx.rows_mut() {
                row.effective_mass = 0.5;
                row.min_impulse = -100.;
                row.max_impulse = 100.;
                row.softness = baryx_3d::core::solver_sets::Softness::RIGID;
            }
        }
        fn warm_start(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            self.warm += 1;
            self.reused |= ctx.rows()[0].impulse != 0.;
        }
        fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            let bias = ctx.use_bias;
            solve_tgs_row(&mut ctx.rows_mut()[0], self.velocity, bias);
        }
        fn store_impulses(&mut self, _: &ConstraintStageContext<'_>) {
            self.stored += 1;
        }
    }
    impl UserConstraint3d for Damper {
        fn articulation_support_links(&self, out: &mut Vec<ArticulationLinkId>) {
            out.extend([self.link, self.link]);
        }
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
            (Vec3::X, Vec3::ZERO)
        }
        fn link_jacobian(&self, _: usize, link: ArticulationLinkId) -> (Vec3, Vec3) {
            assert_eq!(link, self.link);
            (-Vec3::X, Vec3::ZERO)
        }
        fn row_velocity(&mut self, _: usize, v: f32) {
            self.velocity = v;
        }
        fn sequential_rows(&self) -> bool {
            self.fail.is_some()
        }
        fn row_count(&self) -> usize {
            1 + usize::from(self.fail.is_some())
        }
        fn quarantine_on_solver_error(&self) -> bool {
            self.fail == Some(true)
        }
        fn solve_row(&mut self, i: usize, v: f32, ctx: &mut ConstraintStageContext<'_>) {
            if i == 1 {
                ctx.rows_mut()[i].impulse = f32::NAN;
                return;
            }
            let bias = ctx.use_bias;
            solve_tgs_row(&mut ctx.rows_mut()[i], v, bias);
        }
        fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
            h.push_u64(self.link.articulation().raw());
            h.push_u64(self.link.link_index() as u64);
            h.push_f32(self.velocity)?;
            h.push_u32(self.warm);
            h.push_u32(self.stored);
            h.push_u32(self.reused as u32);
            h.push_u32(self.fail.map_or(0, |q| 1 + u32::from(q)));
            Ok(())
        }
    }
    fn coupled(
        mode: SimdMode,
        fail: Option<bool>,
    ) -> (World3d, BodyId, ArticulationLinkId, UserConstraintId) {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: mode,
                substeps: 4,
                enable_warm_starting: true,
                ..Default::default()
            },
        )
        .unwrap();
        let link = insert(&mut w, tree());
        let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
        d.extra_substeps = 2;
        d.linear_velocity = Vec3::X * 2.;
        let body = w.create_body(d).unwrap();
        w.set_body_mass_properties(body, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
            .unwrap();
        let id = w
            .register_user_constraint(Damper {
                body: [body],
                link,
                warm: 0,
                stored: 0,
                reused: false,
                velocity: 0.,
                fail,
            })
            .unwrap();
        (w, body, link, id)
    }
    #[test]
    fn damper_preserves_momentum_across_substeps_warm_start_and_support_removal() {
        crate::measure();
        let (mut w, body, link, id) = coupled(SimdMode::Scalar4, None);
        w.step(DT).unwrap();
        let damper = w.user_constraint::<Damper>(id).unwrap();
        assert_eq!((damper.warm, damper.stored), (6, 6));
        assert!(damper.reused);
        for _ in 0..60 {
            for endpoint in [Rigid(body), Link(link)] {
                assert_eq!(w.point_velocity_target(endpoint, Vec3::ZERO), Ok(Vec3::X));
            }
            w.step(DT).unwrap();
        }
        w.destroy_articulation(link.articulation()).unwrap();
        let other = insert(&mut w, tree());
        w.step(DT).unwrap();
        assert_eq!(w.custom_constraint_count(), 1);
        assert_eq!(
            w.point_velocity_target(Link(other), Vec3::ZERO),
            Ok(Vec3::ZERO)
        );
    }
    #[test]
    fn off_center_hinge_receives_the_com_reaction_and_reports_live_velocity() {
        crate::measure();
        let (mut w, body, old, id) = coupled(SimdMode::Auto, None);
        w.destroy_articulation(old.articulation()).unwrap();
        let mut model = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        model
            .add_link(
                0,
                Transform3::IDENTITY,
                LinkBody::from_diagonal(1., Vec3::Y, Vec3::ONE),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
        let root = insert(&mut w, model);
        let plank = w.articulation_link(root.articulation(), 1).unwrap();
        w.user_constraint_mut::<Damper>(id).unwrap().link = plank;
        // A one-metre arm adds one kg m² to the unit central inertia.
        assert_eq!(
            w.point_impulse_response_target(Link(plank), Vec3::Y, Vec3::X),
            Ok(0.5)
        );
        w.step(DT).unwrap();
        let omega = w.articulation_link_velocity(plank).unwrap().angular.z;
        let speed = w.point_velocity_target(Rigid(body), Vec3::ZERO).unwrap().x;
        assert!((omega + 2. / 3.).abs() < 0.002, "{omega}");
        assert!((speed + omega).abs() < 0.002, "{speed}");
        assert!(w.user_constraint::<Damper>(id).unwrap().velocity.abs() < 0.002);
    }
    #[test]
    fn support_tree_wakes_without_contact_rows_and_stays_in_the_solver() {
        crate::measure();
        let (mut w, body, link, id) = coupled(SimdMode::Auto, None);
        w.set_body_enabled(body, false).unwrap();
        for _ in 0..120 {
            w.step(DT).unwrap();
        }
        assert_eq!(w.is_articulation_sleeping(link.articulation()), Some(true));
        assert!(w.user_constraint::<Damper>(id).is_some());
        w.set_body_enabled(body, true).unwrap();
        w.set_body_linear_velocity(body, Vec3::X * 2.).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.is_articulation_sleeping(link.articulation()), Some(false));
        assert_eq!(w.point_velocity_target(Link(link), Vec3::ZERO), Ok(Vec3::X));
    }
    #[test]
    fn later_row_failure_restores_aba_state_for_quarantine_and_journal() {
        crate::measure();
        for quarantine in [true, false] {
            let (mut w, _, link, _) = coupled(SimdMode::Auto, Some(quarantine));
            let before = w.state_digest(DigestMode::ExactInternal).unwrap();
            if quarantine {
                w.step(DT).unwrap();
            } else {
                assert!(w.step(DT).is_err());
                assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
            }
            assert_eq!(
                w.point_velocity_target(Link(link), Vec3::ZERO),
                Ok(Vec3::ZERO)
            );
        }
    }
    struct Workers(usize);
    impl TaskScheduler for Workers {
        fn worker_count(&self) -> usize {
            self.0
        }
        fn scope_workers(&self, _: TaskKind, n: usize, body: &(dyn Fn(usize) + Send + Sync)) {
            if n <= 1 {
                body(0);
                return;
            }
            std::thread::scope(|scope| {
                for i in 0..n.min(self.0) {
                    scope.spawn(move || body(i));
                }
            });
        }
    }
    #[test]
    fn damper_exact_replay_across_lane_widths_and_worker_counts() {
        crate::measure();
        let mut reference = None;
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            for workers in 1..=16 {
                let (mut w, _, _, _) = coupled(mode, None);
                for i in 0..160 {
                    w.create_body(BodyDesc3d::dynamic_at(Vec3::Y * i as f32))
                        .unwrap();
                }
                let mut snap = World3dSnapshot::default();
                w.capture_snapshot(&mut snap);
                w.step_with_scheduler(DT, &Workers(workers)).unwrap();
                let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
                assert_eq!(
                    *reference.get_or_insert(digest),
                    digest,
                    "{mode:?} {workers}"
                );
                w.restore_snapshot(&snap).unwrap();
                w.step(DT).unwrap();
                assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
            }
        }
    }
    #[test]
    fn mixed_impulses_queries_and_constraint_replay_reuse_all_buffers() {
        crate::measure();
        let (mut w, body, link, _) = coupled(SimdMode::Auto, None);
        let ground = w.create_body(BodyDesc3d::static_at(Vec3::Y * 10.)).unwrap();
        let shape = w.attach_shape(ground, sphere()).unwrap();
        w.reserve_rollback_capacity(16, 16, 64, 16).unwrap();
        let mut snap = World3dSnapshot::default();
        let mut scratch = ArticulationResponseScratch::default();
        let z = Vec3::ZERO;
        for i in 0..32 {
            let before = crate::ALLOC.counts();
            assert!(w.resolve_query_target(shape).is_some());
            assert_eq!(w.shape_sub_material_id(shape, 0), Some(9));
            assert_eq!(
                w.point_impulse_response_target(Link(link), z, Vec3::X),
                Ok(1.)
            );
            assert_eq!(
                w.point_impulse_response_target_with_scratch(Link(link), z, Vec3::X, &mut scratch),
                Ok(1.)
            );
            w.apply_paired_impulse((Rigid(body), z, Vec3::X, z), (Link(link), z, -Vec3::X, z))
                .unwrap();
            w.step(DT).unwrap();
            w.capture_snapshot(&mut snap);
            w.restore_snapshot(&snap).unwrap();
            if i >= 16 {
                assert_eq!(crate::ALLOC.counts(), before);
            }
        }
    }
}
