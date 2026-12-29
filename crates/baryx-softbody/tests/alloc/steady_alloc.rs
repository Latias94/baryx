//! Count allocations with a warmed host and snapshot ring.
use crate::COUNTER;
use baryx_3d::*;
use baryx_core::RollbackParticipant;
use baryx_softbody::*;

mod v05;

#[test]
fn sliding_link_prediction_reuses_tree_storage() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut world = World3d::new();
    world.set_gravity(-Vec3::Y * 10.).unwrap();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE),
        ArticulationJoint::Prismatic {
            axis: Vec3::Y,
            limits: None,
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    let id = world.create_articulation(tree).unwrap();
    let link = world.articulation_link(id, 1).unwrap();
    world
        .attach_articulation_shape(
            link,
            ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap())),
        )
        .unwrap();
    let mut soft = SoftBodyController3d::new(
        SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO],
            vec![1.],
            vec![0.1],
            vec![],
            vec![],
            vec![],
        )
        .unwrap(),
        BodyPose3d::new(Vec3::Y * 0.19999, Quat::IDENTITY),
        SoftBodyConfig3d {
            damping: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let mut snapshot = World3dSnapshot::default();
    world.capture_snapshot(&mut snapshot);
    let mut payload = Vec::new();
    soft.capture_state(&mut payload);
    let mut tick = || {
        soft.step(&mut world, 0.01).unwrap();
        assert!(!soft.manifold().is_empty());
        world.restore_snapshot(&snapshot).unwrap();
        soft.restore_state(&payload).unwrap();
    };
    for _ in 0..4 {
        tick();
    }
    let before = COUNTER.counts();
    for _ in 0..16 {
        tick();
    }
    assert_eq!(before, COUNTER.counts());
}

#[test]
fn step_capture_restore_reuse_storage() {
    let _guard = crate::MEASURE.lock().unwrap();
    distant_static_shapes_are_not_candidates();
    v05::large_faces();
    v05::palette_sweep_and_readback();
    let mut w = World3d::new();
    w.reserve_rollback_capacity(8, 8, 16, 12).unwrap();
    let floor = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(5., 0.5, 5.)).unwrap(),
        )),
    )
    .unwrap();
    let mut desc = BodyDesc3d::dynamic_at(Vec3::new(0.8, 0.1, 0.));
    desc.enable_sleep = false;
    let id = w.create_body(desc).unwrap();
    w.attach_shape(
        id,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.04).unwrap())),
    )
    .unwrap();
    let add = |asset, p| {
        SoftBodyController3d::new(
            asset,
            BodyPose3d::new(p, Quat::IDENTITY),
            Default::default(),
        )
        .unwrap()
    };
    let mut sheet = add(
        SoftBodyAsset3d::cloth_grid(9, 9, 0.1, 0.02, 1e-5, 0.001).unwrap(),
        Vec3::Y * 0.9,
    );
    sheet.attach_particle_to_body(80, id, Vec3::ZERO).unwrap();
    let mut cube = add(
        SoftBodyAsset3d::tetrahedral_box(2, 2, 2, 0.1, 0.1, 1e-5, 1e-10).unwrap(),
        Vec3::new(2., 0.041, 0.),
    );
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(4).unwrap();
    let pool = ResidentThreadPool::new(4);
    let mut cube_pos = vec![Vec3::ZERO; cube.particle_count()];
    let mut sheet_vel = vec![Vec3::ZERO; sheet.particle_count()];
    let mut sheet_rel = vec![Vec3::ZERO; sheet.particle_count()];
    let mut sheet_payload = Vec::new();
    let mut tick = |parallel: bool| {
        let dt = 1. / 60.;
        cube.prepare_step(&mut w, dt, &InlineScheduler).unwrap();
        if parallel {
            sheet.step_with_scheduler(&mut w, dt, &pool).unwrap();
        } else {
            sheet.step(&mut w, dt).unwrap();
        }
        let index = w.step_index();
        sheet_payload.clear();
        sheet.capture_state(&mut sheet_payload);
        sheet.validate_state(&sheet_payload).unwrap();
        sheet.restore_state(&sheet_payload).unwrap();
        w.capture_snapshot(ring.capture_slot_for_step(index));
        w.restore_snapshot(ring.find_step(index).unwrap()).unwrap();
        assert_eq!(cube.read_positions(&mut cube_pos).unwrap(), cube_pos.len());
        assert!(cube_pos[0].y >= 0.04);
        let bounds = cube.world_aabb();
        assert!(bounds.min.is_finite() && bounds.max.y > bounds.min.y);
        assert_eq!(
            sheet.read_velocities(&mut sheet_vel).unwrap(),
            sheet_vel.len()
        );
        assert!(sheet_vel[80].is_finite());
        assert_eq!(
            sheet
                .read_positions_relative_to(Vec3::Y * 0.9, &mut sheet_rel)
                .unwrap(),
            sheet_rel.len()
        );
        assert!(cube.particle_positions()[0].y >= 0.04);
        assert!(sheet.particle_velocities()[80].is_finite());
    };
    for parallel in [false, true] {
        for _ in 0..32 {
            tick(parallel);
        }
        let before = COUNTER.counts();
        for _ in 0..100 {
            tick(parallel);
        }
        let after = COUNTER.counts();
        assert_eq!(before, after, "parallel={parallel}");
    }

    // Verify zero-allocation debug_draw_relative_to across cloth, tetrahedral cube, and skinned backstop.
    let mut w_skin = World3d::new();
    let skinned_asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.15, 0.02, 1e-5, 0.001)
        .unwrap()
        .with_skinned_constraints(vec![
            SkinnedConstraint3d::new(0, 0.0, 0.0, 0.0),
            SkinnedConstraint3d::new(4, 0.25, 0.05, 0.2),
        ])
        .unwrap();
    let rest_skin = skinned_asset.rest_positions().to_vec();
    let mut skinned = SoftBodyController3d::new(
        skinned_asset,
        BodyPose3d::new(Vec3::new(-2.0, 1.0, 0.0), Quat::IDENTITY),
        Default::default(),
    )
    .unwrap();
    skinned
        .update_skinned_targets(
            &[
                Vec3::new(-2.0, 1.0, 0.0) + rest_skin[0],
                Vec3::new(-2.0, 1.0, 0.0) + rest_skin[4],
            ],
            &[Vec3::Z, Vec3::Z],
        )
        .unwrap();
    skinned.step(&mut w_skin, 1.0 / 60.0).unwrap();

    #[derive(Default)]
    struct SbSink {
        lines: usize,
        points: usize,
    }
    impl DebugDraw3d for SbSink {
        fn line(&mut self, a: Vec3, b: Vec3, _: u32) {
            assert!(a.is_finite() && b.is_finite());
            self.lines += 1;
        }
        fn point(&mut self, p: Vec3, size: f32, _: u32) {
            assert!(p.is_finite() && size.is_finite());
            self.points += 1;
        }
    }
    let mut sink = SbSink::default();
    let before_draw = COUNTER.counts();
    for _ in 0..16 {
        sheet.debug_draw_relative_to(Vec3::Y * 0.9, &mut sink);
        cube.debug_draw_relative_to(Vec3::ZERO, &mut sink);
        skinned.debug_draw_relative_to(Vec3::ZERO, &mut sink);
    }
    assert_eq!(COUNTER.counts(), before_draw);
    assert!(sink.lines > 0 && sink.points > 0);

    // Verify zero steady-state heap allocations across ALL v0.4 anime hair/cloth/FEM/tearing paths.
    let mut w4 = World3d::new();
    w4.reserve_rollback_capacity(4, 4, 8, 8).unwrap();

    // 1. Anisotropic cloth with VertexSplit + Plasticity + LocalSpace + LocalColliders + WindZones + ProxySkinning + RigidCoupling.
    let floor4 = w4.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w4.attach_shape(
        floor4,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, -0.6).unwrap(),
        )),
    )
    .unwrap();
    let cloth4_asset = SoftBodyAsset3d::cloth_anisotropic(
        4, 4, 0.1, 0.1, 0.02, 1e-5, 2e-4, 1e-4, 1e-3, 5e-3, None,
    )
    .unwrap()
    .with_max_split_vertices(8)
    .unwrap();
    let cloth_skin = ClothProxySkinning3d::bind(
        &cloth4_asset,
        &[
            Vec3::new(0.05, -0.05, 0.01),
            Vec3::new(0.15, -0.15, 0.01),
            Vec3::new(0.25, -0.25, 0.01),
        ],
    )
    .unwrap();
    let mut cloth4 = SoftBodyController3d::new(
        cloth4_asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 2,
            iterations: 2,
            enable_rigid_coupling: true,
            enable_self_collision: true,
            enable_surface_self_collision: true,
            tear_mode: TearMode::VertexSplit,
            max_edge_strain: 0.4,
            max_split_vertices: 8,
            plasticity: PlasticityConfig3d {
                yield_strain: 0.05,
                yield_angle: 0.1,
                creep_rate: 4.0,
                ..Default::default()
            },
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 0.3,
                angular_inertia_scale: 0.3,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    cloth4
        .set_local_colliders(&[LocalCollider3d::tapered_capsule(
            Vec3::new(0.15, -0.05, 0.1),
            Vec3::new(0.15, -0.30, 0.1),
            0.08,
            0.05,
        )])
        .unwrap();
    cloth4
        .set_wind_zones(&[WindZone3d::Vortex {
            center: Vec3::ZERO,
            axis: Vec3::Y,
            tangential_speed: 5.0,
            inward_pull: 1.0,
            radius: 2.0,
        }])
        .unwrap();

    // 2. Cosserat hair with 3D clumping grid + RenderStrandBinding3d.
    let hair_desc = HairStrandDesc3d::new(
        (0..6)
            .map(|k| Vec3::new(0.0, -(k as f32) * 0.08, 0.0))
            .collect(),
        0.01,
    );
    let hair_asset = SoftBodyAsset3d::hair_strands(&[hair_desc]).unwrap();
    let hair_bind = RenderStrandBinding3d::bind(
        &hair_asset,
        &[Vec3::new(0.01, -0.1, 0.0), Vec3::new(-0.01, -0.3, 0.0)],
        2,
    )
    .unwrap();
    let mut hair4 = SoftBodyController3d::new(
        hair_asset,
        BodyPose3d::new(Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 2,
            iterations: 2,
            enable_rigid_coupling: false,
            hair_grid: HairGridConfig3d {
                enabled: true,
                grid_dims: [4, 4, 4],
                padding: 0.1,
                velocity_blend: StrandGradient3d::constant(0.15),
                density_force_factor: 0.0,
            },
            ..Default::default()
        },
    )
    .unwrap();

    // 3. Stable Neo-Hookean FEM cube.
    let fem_asset = SoftBodyAsset3d::neo_hookean_box(1, 1, 1, 0.2, 0.05, 25_000.0, 0.35).unwrap();
    let mut fem4 = SoftBodyController3d::new(
        fem_asset,
        BodyPose3d::new(Vec3::new(-2.0, 0.0, 0.0), Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 2,
            iterations: 2,
            enable_rigid_coupling: false,
            ..Default::default()
        },
    )
    .unwrap();

    let mut ring4 = RollbackRing::<World3dSnapshot>::try_with_capacity(4).unwrap();
    let mut render_cloth = vec![Vec3::ZERO; cloth_skin.render_vertex_count()];
    let mut render_hair = vec![Vec3::ZERO; hair_bind.render_vertex_count()];

    let mut cloth4_payload = Vec::new();
    let mut tick_v04 = |step_i: u32, do_tear: bool| {
        if do_tear {
            let _ = cloth4.tear_edge(5).unwrap();
        }
        let dt = 1.0 / 60.0;
        let t = step_i as f32 * dt;
        cloth4
            .set_reference_frame(
                BodyPose3d::new(
                    Vec3::new(2.0 * t, 0.0, 0.0),
                    Quat::from_axis_angle(Vec3::Y, 0.5 * t),
                ),
                dt,
            )
            .unwrap();
        cloth4
            .update_local_collider_pose(
                0,
                LocalColliderShape3d::TaperedCapsule {
                    a: Vec3::new(0.15, -0.05, 0.1),
                    b: Vec3::new(0.15, -0.30, 0.1 + 0.02 * (step_i % 5) as f32),
                    radius_a: 0.08,
                    radius_b: 0.05,
                },
            )
            .unwrap();
        hair4.prepare_step(&mut w4, dt, &InlineScheduler).unwrap();
        fem4.prepare_step(&mut w4, dt, &InlineScheduler).unwrap();
        cloth4.step(&mut w4, dt).unwrap();
        let idx = w4.step_index();
        cloth4_payload.clear();
        cloth4.capture_state(&mut cloth4_payload);
        cloth4.validate_state(&cloth4_payload).unwrap();
        cloth4.restore_state(&cloth4_payload).unwrap();
        w4.capture_snapshot(ring4.capture_slot_for_step(idx));
        w4.restore_snapshot(ring4.find_step(idx).unwrap()).unwrap();
        cloth_skin
            .evaluate_render_positions(&cloth4, &mut render_cloth)
            .unwrap();
        hair4
            .interpolate_render_strands(&hair_bind, &mut render_hair)
            .unwrap();
        cloth4.debug_draw_relative_to(Vec3::ZERO, &mut sink);
    };

    // Warm up snapshot ring and trigger a vertex-split tear during steady loop too!
    for i in 1..=8 {
        tick_v04(i, false);
    }
    let before_v04 = COUNTER.counts();
    for i in 9..=40 {
        // Trigger vertex-split tearing in steady state with ZERO heap allocations!
        tick_v04(i, i == 15);
    }
    assert_eq!(
        COUNTER.counts(),
        before_v04,
        "v0.4 step/capture/restore/skinning/vertex-split must perform 0 steady-state allocations"
    );
}

fn distant_static_shapes_are_not_candidates() {
    struct Count(usize);
    impl SoftBodyContactListener for Count {
        fn on_validate(&mut self, _: BodyId, _: ShapeId, _: &mut SoftBodyContactSettings) -> bool {
            self.0 += 1;
            false
        }
    }
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.1).unwrap()));
    for i in 0..=2000 {
        let id = world
            .create_body(BodyDesc3d::static_at(Vec3::X * (i as f32 * 200.)))
            .unwrap();
        world.attach_shape(id, sphere.clone()).unwrap();
    }
    let mut cloth = SoftBodyController3d::new(
        SoftBodyAsset3d::cloth_grid(2, 2, 0.2, 0.01, 0., 0.).unwrap(),
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        Default::default(),
    )
    .unwrap();
    for i in 0..12 {
        let mut count = Count(0);
        let before = COUNTER.counts();
        cloth
            .prepare_step_with_listener(&mut world, 1. / 60., &InlineScheduler, &mut count)
            .unwrap();
        assert_eq!(count.0, 1);
        if i >= 4 {
            assert_eq!(before, COUNTER.counts());
        }
        world.step(1. / 60.).unwrap();
    }
}

#[test]
fn interleaved_sleeping_tree_contacts_reuse_sequential_impulse_queues() {
    let _guard = crate::MEASURE.lock().unwrap();
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let trees = [-1., 1.].map(|x| {
        let tree = ArticulationTree::new(
            Base::Floating(LinkBody::from_diagonal(10., Vec3::ZERO, Vec3::ONE)),
            Transform3 {
                p: Vec3::X * x,
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let id = world.create_articulation(tree.clone()).unwrap();
        let link = world.articulation_link(id, 0).unwrap();
        world
            .attach_articulation_shape(
                link,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
            )
            .unwrap();
        world
            .restore_articulation_state(id, &tree, true, 1.)
            .unwrap();
        id
    });
    let points: Vec<_> = [-0.3, -0.1, 0.1, 0.3]
        .into_iter()
        .flat_map(|z| [-1., 1.].map(|x| Vec3::new(x, 0., z)))
        .collect();
    let asset =
        SoftBodyAsset3d::try_new(points, vec![1.; 8], vec![0.05; 8], vec![], vec![], vec![])
            .unwrap();
    let mut soft = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::Y * 0.55, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            friction: 0.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    for i in 0..8 {
        soft.apply_particle_impulse(i, -Vec3::Y * 0.01).unwrap();
    }
    let mut payload = Vec::new();
    soft.capture_state(&mut payload);
    let mut tick = || {
        soft.restore_state(&payload).unwrap();
        soft.prepare_step(&mut world, 0.01, &InlineScheduler)
            .unwrap();
        assert_eq!(soft.manifold().len(), 8);
        assert!(
            soft.manifold()
                .particle_contacts()
                .iter()
                .all(|c| c.impulse.y > 0.)
        );
        assert!(
            trees
                .iter()
                .all(|&id| world.is_articulation_sleeping(id) == Some(true))
        );
    };
    tick();
    let before = COUNTER.counts();
    for _ in 0..16 {
        tick();
    }
    assert_eq!(before, COUNTER.counts());
}
