use super::*;
use std::sync::Arc;
const ALL: QueryFilter3d = QueryFilter3d::ALL;
fn grid() -> HeightField3d {
    HeightField3d::try_new(3, 3, Vec3::splat(1.), vec![0.; 9], None, Some(vec![7; 4])).unwrap()
}
fn at(y: f32) -> Transform3 {
    Transform3 {
        p: Vec3::new(0.75, y, 0.5),
        q: Quat::IDENTITY,
    }
}
fn tile(right: bool) -> TriMesh3d {
    let x = Vec3::X * 2.;
    let z = Vec3::Z * 2.;
    let o = Vec3::ZERO;
    let halo = if right {
        [o - x, z, o]
    } else {
        [x, x + z, x * 2. + z]
    };
    TriMesh3d::try_new_with_ghost_halo(vec![o, z, x + z, x], vec![[0, 1, 2], [0, 2, 3]], vec![halo])
        .unwrap()
}
#[test]
fn scaled_shapes_and_surface_rejection() {
    let mut w = world(Vec3::ZERO);
    let b = w.create_body(BodyDesc3d::default()).unwrap();
    let mesh = Shape3d::TriMesh(Arc::new(tile(false)));
    let mirrored = Shape3d::Scaled(
        ScaledShape3d::try_new(mesh, Vec3::new(-1., 1., 1.))
            .unwrap()
            .into(),
    );
    for surface in [mirrored.clone(), Shape3d::HeightField(grid().into())] {
        assert_eq!(
            w.attach_shape(b, ShapeDesc3d::new(surface)),
            Err(PhysicsError::ConcaveDynamicBody)
        );
    }
    let scaled = Shape3d::Scaled(
        ScaledShape3d::try_new(unit().shape, Vec3::new(1., 2., 3.))
            .unwrap()
            .into(),
    );
    assert!(ScaledShape3d::try_new(scaled.clone(), Vec3::splat(1.)).is_err());
    let id = w.attach_shape(b, ShapeDesc3d::new(scaled)).unwrap();
    assert!((w.inverse_mass_at_point(b, Vec3::ZERO, Vec3::X).unwrap() - 1. / 6.).abs() < 1e-6);
    assert_eq!(
        w.replace_shape(id, mirrored.clone()),
        Err(PhysicsError::ConcaveDynamicBody)
    );
    let (_, surface) = add(
        &mut w,
        BodyDesc3d::static_at(-Vec3::X * 3.),
        ShapeDesc3d::new(mirrored),
    );
    let hit = w
        .cast_ray(
            Ray3d {
                origin: Vec3::new(-4., 1., 1.),
                dir: -Vec3::Y,
                max_t: 2.,
            },
            ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.shape_id, surface);
    assert_eq!(hit.normal, Vec3::Y);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let original = digest(&w);
    w.detach_shape(id).unwrap();
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), original);
}
#[test]
fn unified_sweep_filter_witnesses_and_contacts() {
    let mut w = world(Vec3::ZERO);
    let (_, ground) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::HeightField(grid().into())),
    );
    let (platform, top) = add(&mut w, BodyDesc3d::kinematic_at(at(2.).p), unit());
    w.set_body_angular_velocity(platform, Vec3::Z).unwrap();
    let a = ball().shape;
    let v = w.sync_queries().unwrap();
    let d = -Vec3::Y * 5.;
    let t = at(4.);
    assert_eq!(v.cast_shape(&a, t, d, ALL).unwrap().unwrap().shape, top);
    let h = v
        .cast_shape_with_collector(&a, t, d, ALL, |h| h.shape != top)
        .unwrap()
        .unwrap();
    assert_eq!((h.shape, h.material), (ground, 7));
    assert!((h.fraction - 0.7).abs() < 1e-5);
    assert!(h.witness_target.y.abs() < 1e-5);
    assert_eq!(h.surface_normal, Vec3::Y);
    let mut f = ALL;
    f.exclude_body = Some(platform);
    assert_eq!(
        v.cast_shape_nonlinear(&a, t, d, Vec3::X * 0.1, f)
            .unwrap()
            .unwrap()
            .shape,
        ground
    );
    let mut hits = vec![];
    let mut scratch = ContactCollector3d::default();
    for y in [0.51, 0.49] {
        v.collide_shape_with_collector(&a, at(y), 0.02, ALL, &mut scratch, &mut hits)
            .unwrap();
        assert_eq!(hits[0].shape, ground);
        assert!((hits[0].separation - (y - 0.5)).abs() < 1e-5);
    }
    let mut ids = vec![];
    v.overlap_shape(&a, at(0.49), ALL, &mut ids).unwrap();
    assert_eq!(ids, [ground]);
    assert_eq!(
        v.project_point(at(0.3).p, 1., ALL)
            .unwrap()
            .unwrap()
            .point
            .y,
        0.
    );
    assert_eq!(
        v.velocity_at_point(platform, at(2.).p + Vec3::X),
        Some(Vec3::Y)
    );
    assert_eq!(
        v.inverse_mass_at_point(platform, at(2.).p, Vec3::X),
        Some(0.)
    );
}
#[test]
fn streaming_order_old_assets_and_cross_chunk_slide() {
    let handles = [false, true].map(|right| {
        std::thread::spawn(move || {
            let blob = CookedMeshBlob::cook(&tile(right));
            prepare_static_chunk_mesh(&blob, DVec3::new(if right { 2. } else { 0. }, 0., 0.))
                .unwrap()
        })
    });
    let tiles = handles.map(|h| h.join().unwrap());
    let build = |order: [usize; 2]| {
        let mut w = world(-Vec3::Y * 9.81);
        for i in order {
            w.queue_static_chunk_mount(0, i as u64, 1, tiles[i].clone())
                .unwrap();
        }
        w
    };
    let mut a = build([0, 1]);
    let mut b = build([1, 0]);
    assert_eq!(digest(&a), digest(&b));
    tick(&mut a, 1);
    tick(&mut b, 1);
    assert_eq!(digest(&a), digest(&b));
    let mut snap = World3dSnapshot::default();
    a.capture_snapshot(&mut snap);
    let old = digest(&a);
    a.queue_static_chunk_unmount(1, 0, 2).unwrap();
    a.queue_static_chunk_mount(
        1,
        1,
        2,
        prepare_static_chunk_heightfield(grid(), DVec3::ZERO).unwrap(),
    )
    .unwrap();
    tick(&mut a, 1);
    assert!(a.static_chunk(0).is_none());
    assert_eq!(a.static_chunk(1).unwrap().1, 2);
    a.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&a), old);
    let mut sh = ball();
    sh.friction = 0.;
    let mut body = BodyDesc3d::dynamic_at(Vec3::new(1., 0.5, 1.));
    body.linear_velocity = Vec3::X * 2.;
    let (id, _) = add(&mut a, body, sh);
    for _ in 0..60 {
        tick(&mut a, 1);
        assert!((pos(&a, id).y - 0.5).abs() < 0.01);
    }
    assert!((pos(&a, id).x - 3.).abs() < 0.001);
}
#[cfg(feature = "f64-world")]
#[test]
fn distant_grid_rebases_rays_sweeps_and_contacts() {
    let mut w = World3dF64::new();
    let o = DVec3::new(50000.0001, 50000.0002, 0.);
    w.queue_static_chunk_mount(
        0,
        5,
        1,
        prepare_static_chunk_heightfield(grid(), o).unwrap(),
    )
    .unwrap();
    w.commit_static_chunks().unwrap();
    let ray = w
        .cast_ray_f64(DVec3::new(o.x + 0.75, 0., 0.5), Vec3::Y, 60000., ALL)
        .unwrap()
        .unwrap();
    assert!((ray.t - o.y).abs() < 1e-7);
    let p = o.offset(at(2.).p);
    let h = w
        .cast_shape(
            &ball().shape,
            BodyPose3d::new(p, Quat::IDENTITY),
            -Vec3::Y * 3.,
            ALL,
        )
        .unwrap()
        .unwrap();
    assert!((h.witness_target.y - o.y).abs() < 1e-6);
    let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
    w.attach_shape(id, ball()).unwrap();
    for _ in 0..80 {
        w.step(DT).unwrap();
    }
    assert!((w.body_transform(id).unwrap().p.y - o.y - 0.5).abs() < 0.01);
}
fn platform(w: &mut World3d) -> ShapeId {
    let (_, id) = add(
        w,
        BodyDesc3d::static_at(Vec3::ZERO),
        cube(Vec3::new(3., 0.1, 3.)),
    );
    w.set_one_way_surface(id, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    id
}
#[test]
fn passage_survives_disabled_manifolds_ccd_and_rollback() {
    let mut w = world(Vec3::ZERO);
    let ground = platform(&mut w);
    let mut body = BodyDesc3d::dynamic_at(-Vec3::Y);
    body.linear_velocity = Vec3::Y * 3.;
    body.is_bullet = true;
    let (id, _) = add(&mut w, body, ball());
    tick(&mut w, 40);
    assert!(pos(&w, id).y > 0.95);
    w.set_body_linear_velocity(id, -Vec3::Y * 120.).unwrap();
    tick(&mut w, 1);
    assert!(pos(&w, id).y > 0.59);
    w.request_drop_through(id, ground).unwrap();
    w.set_body_linear_velocity(id, -Vec3::Y * 2.).unwrap();
    tick(&mut w, 5);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    tick(&mut w, 40);
    assert!(pos(&w, id).y < -0.8);
    let h = digest(&w);
    w.restore_snapshot(&snap).unwrap();
    tick(&mut w, 40);
    assert_eq!(h, digest(&w));
    w.detach_shape(ground).unwrap();
    assert!(w.request_drop_through(id, ground).is_err());
}
#[test]
fn tier_two_controls_discrete_and_bullet_hits() {
    struct Disable;
    impl PhysicsHooks3d for Disable {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.friction = 0.;
            c.restitution = 0.;
            c.tangent_velocity = 2.;
            c.enabled = false;
        }
    }
    for (height, speed) in [(0.49, 1.), (2., 240.)] {
        let mut w = world(Vec3::ZERO);
        floor(&mut w);
        let mut b = BodyDesc3d::dynamic_at(Vec3::Y * height);
        b.is_bullet = true;
        b.linear_velocity = -Vec3::Y * speed;
        let (id, _) = add(&mut w, b, ball());
        w.step_with_hooks(DT, &Disable).unwrap();
        assert!((pos(&w, id).y - height + speed * DT).abs() < 1e-5);
    }
}
#[test]
fn anti_roll_three_body_rows_and_rewind() {
    #[derive(Clone)]
    struct Bar {
        ids: [BodyId; 3],
        v: f32,
        stored: u32,
        stages: Arc<std::sync::atomic::AtomicU32>,
    }
    impl Bar {
        fn record(&self, bit: u32) {
            self.stages
                .fetch_or(1 << bit, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl UserConstraint for Bar {
        fn bodies(&self) -> &[BodyId] {
            &self.ids
        }
        fn collect_dependencies(&self, owners: &mut Vec<SolverOwner>) {
            self.record(0);
            owners.push(SolverOwner::Rigid(self.ids[1].index));
        }
        fn prepare_step(&mut self, _: &mut ConstraintStageContext<'_>) {
            self.record(1);
        }
        fn warm_start(&mut self, _: &mut ConstraintStageContext<'_>) {
            self.record(3);
        }
        fn on_removed(&mut self) {
            self.record(7);
        }
        fn prepare_substep(&mut self, c: &mut ConstraintStageContext<'_>) {
            self.record(2);
            c.rows[0].effective_mass = 1. / 6.;
        }
        fn solve_rows(&mut self, c: &mut ConstraintStageContext<'_>) {
            self.record(if c.use_bias { 4 } else { 5 });
            c.rows[0].impulse -= self.v * c.rows[0].effective_mass;
        }
        fn store_impulses(&mut self, _: &ConstraintStageContext<'_>) {
            self.record(6);
            self.stored += 1;
        }
    }
    impl UserConstraint3d for Bar {
        fn jacobian(&self, _: usize, id: BodyId) -> (Vec3, Vec3) {
            (
                Vec3::Y * if id == self.ids[1] { -2. } else { 1. },
                Vec3::ZERO,
            )
        }
        fn row_velocity(&mut self, _: usize, v: f32) {
            self.v = v;
        }
        fn encode_deterministic(
            &self,
            h: &mut foundation::hash::CanonicalHasher,
        ) -> Result<(), PhysicsError> {
            h.push_u32(self.stored);
            h.push_f32(self.v)
        }
    }
    let mut w = world(Vec3::ZERO);
    let ids = [-2., 0., 2.].map(|x| add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * x), unit()).0);
    w.set_body_linear_velocity(ids[1], Vec3::Y * 3.).unwrap();
    let stages = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let k = w
        .register_user_constraint(Bar {
            stages: stages.clone(),
            ids,
            v: 0.,
            stored: 0,
        })
        .unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    tick(&mut w, 2);
    for id in ids {
        assert!((w.body_velocity(id).unwrap().0.y - 1.).abs() < 1e-5);
    }
    let h = digest(&w);
    assert_eq!(stages.load(std::sync::atomic::Ordering::SeqCst), 127);
    w.remove_user_constraint(k).unwrap();
    assert_eq!(stages.load(std::sync::atomic::Ordering::SeqCst), 255);
    w.restore_snapshot(&snap).unwrap();
    tick(&mut w, 2);
    assert_eq!(digest(&w), h);
    w.destroy_body(ids[0]).unwrap();
    assert!(w.remove_user_constraint(k).is_err());
}

#[test]
fn swept_passage_ending_above_plane_keeps_latch() {
    let mut w = world(Vec3::ZERO);
    platform(&mut w);
    let mut b = BodyDesc3d::dynamic_at(-Vec3::Y);
    b.is_bullet = true;
    b.linear_velocity = Vec3::Y * 72.;
    let (id, _) = add(&mut w, b, ball());
    tick(&mut w, 1);
    assert!((pos(&w, id).y - 0.2).abs() < 1e-5);
    w.set_body_linear_velocity(id, -Vec3::Y * 2.).unwrap();
    tick(&mut w, 35);
    assert!(pos(&w, id).y < -0.9);
}
#[test]
fn translated_instances_use_one_world_offset() {
    let t = at(20.);
    let scaled = Shape3d::Scaled(
        ScaledShape3d::try_new(unit().shape, Vec3::new(2., 3., 4.))
            .unwrap()
            .into(),
    );
    assert_eq!(scaled.world_aabb(t).center(), t.p);
    let grid = Shape3d::HeightField(grid().into());
    assert_eq!(grid.world_aabb(t).min, t.p);
    let scaled = Shape3d::Scaled(
        ScaledShape3d::try_new(grid, Vec3::new(-1., 2., 1.))
            .unwrap()
            .into(),
    );
    let bounds = scaled.compute_aabb(t);
    assert_eq!(bounds.max.x, t.p.x);
    assert_eq!(bounds.min.y, t.p.y);
    let mut w = world(Vec3::ZERO);
    let (_, id) = add(&mut w, BodyDesc3d::static_at(t.p), ShapeDesc3d::new(scaled));
    let p = t.p + Vec3::new(-0.5, 0.5, 0.5);
    assert_eq!(w.project_point(p, 1., ALL).unwrap().unwrap().shape, id);
}
#[test]
fn reject_near_triangle_inside_one_blas() {
    let mut w = world(Vec3::ZERO);
    let mesh = TriMesh3d::try_new(
        vec![
            Vec3::Y,
            Vec3::Y + Vec3::Z * 3.,
            Vec3::Y + Vec3::X * 3.,
            Vec3::ZERO,
            Vec3::Z * 3.,
            Vec3::X * 3.,
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap();
    let blob = prepare_static_chunk_mesh(mesh, DVec3::ZERO).unwrap();
    w.queue_static_chunk_mount(0, 1, 1, blob.clone()).unwrap();
    assert_eq!(
        w.queue_static_chunk_mount(0, 1, 1, blob),
        Err(PhysicsError::DuplicateOrderKey)
    );
    w.commit_static_chunks().unwrap();
    let view = w.sync_queries().unwrap();
    let mut seen = 0;
    let h = view
        .cast_shape_with_collector(&ball().shape, at(3.), -Vec3::Y * 4., ALL, |h| {
            seen |= 1 << h.subshape;
            h.subshape == 1
        })
        .unwrap()
        .unwrap();
    assert_eq!(seen, 3);
    assert_eq!(h.subshape, 1);
    assert_eq!(h.witness_target.y, 0.);
}
#[test]
fn box_tile_seams_flush_across_children_and_bodies() {
    for compound in [true, false] {
        let mut w = world(Vec3::ZERO);
        let base = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        for x in [-0.5, 0.5] {
            let b = if compound || x < 0. {
                base
            } else {
                w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap()
            };
            let mut sh = unit();
            sh.local_transform.p = Vec3::new(x, -0.5, 0.);
            w.attach_shape(b, sh).unwrap();
        }
        let mut out = vec![];
        w.collide_shape(
            &ball().shape,
            BodyPose3d::new(Vec3::new(0.05, 0.49, 0.), Quat::IDENTITY),
            0.02,
            ALL,
            &mut out,
        )
        .unwrap();
        assert!(!out.is_empty());
        assert!(
            out.iter().all(|h| h.contact_normal.dot(Vec3::Y) > 0.99999),
            "{out:?}"
        );
    }
}
#[test]
fn stream_unload_wakes_supported_island_and_replacement_is_atomic() {
    let mut w = World3d::new();
    let terrain = prepare_static_chunk_heightfield(grid(), DVec3::ZERO).unwrap();
    w.queue_static_chunk_mount(0, 3, 1, terrain.clone())
        .unwrap();
    w.commit_static_chunks().unwrap();
    let (base, _) = add(&mut w, BodyDesc3d::dynamic_at(at(0.5).p), unit());
    let (top, _) = add(&mut w, BodyDesc3d::dynamic_at(at(1.5).p), unit());
    tick(&mut w, 90);
    assert_eq!(w.is_body_awake(top), Some(false));
    w.queue_static_chunk_unmount(w.step_index(), 3, 2).unwrap();
    w.commit_static_chunks().unwrap();
    for b in [base, top] {
        assert_eq!(w.is_body_awake(b), Some(true));
    }
    let mut limited = World3d::new();
    limited.reserve_rollback_capacity(1, 1, 4, 4).unwrap();
    limited
        .queue_static_chunk_mount(0, 1, 1, terrain.clone())
        .unwrap();
    limited.queue_static_chunk_mount(0, 2, 1, terrain).unwrap();
    let before = digest(&limited);
    assert_eq!(
        limited.commit_static_chunks(),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(digest(&limited), before);
    assert_eq!(limited.body_count(), 0);
}

#[test]
fn rotating_bullet_catches_thin_wall_without_com_translation() {
    let mut w = world(Vec3::ZERO);
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(0.95, 0.95, 0.)),
        cube(Vec3::splat(0.1)),
    );
    let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
    d.is_bullet = true;
    d.angular_velocity = Vec3::Z * (std::f32::consts::FRAC_PI_2 / DT);
    let (b, _) = add(&mut w, d, cube(Vec3::new(2., 0.05, 0.05)));
    tick(&mut w, 1);
    let axis = w.body_transform(b).unwrap().q.rotate(Vec3::X);
    assert!(axis.x > 0.7 && axis.y > 0.3, "{axis:?}");
    assert!(w.body_velocity(b).unwrap().1.z < 90.);
}

#[test]
fn scaled_terrain_retains_two_patches_after_restore() {
    let hf = HeightField3d::try_new(
        2,
        3,
        Vec3::splat(1.),
        vec![1., 0., 1., 1., 0., 1.],
        None,
        None,
    )
    .unwrap();
    let scaled = Shape3d::Scaled(
        ScaledShape3d::try_new(Shape3d::HeightField(hf.into()), Vec3::new(-1., 1., 1.))
            .unwrap()
            .into(),
    );
    let mut w = world(Vec3::ZERO);
    let (_, ground) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::X * 2.),
        ShapeDesc3d::new(scaled),
    );
    let (_, mover) = add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(1., 0.69, 0.5)),
        ball(),
    );
    tick(&mut w, 1);
    assert_eq!(w.manifold_count(ground, mover), 2);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    tick(&mut w, 1);
    let expected = digest(&w);
    w.restore_snapshot(&snap).unwrap();
    tick(&mut w, 1);
    assert_eq!(digest(&w), expected);
}
#[test]
fn one_way_kinematic_bullets_obey_local_normal() {
    let mut w = world(Vec3::ZERO);
    let mut d = BodyDesc3d::kinematic_at(Vec3::ZERO);
    d.rotation = Quat::from_axis_angle(Vec3::Z, -std::f32::consts::FRAC_PI_2);
    let (_, wall) = add(&mut w, d, cube(Vec3::new(2., 0.1, 2.)));
    w.set_one_way_surface(wall, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    let mut bullet = BodyDesc3d::dynamic_at(-Vec3::X * 2.);
    bullet.is_bullet = true;
    bullet.linear_velocity = Vec3::X * 240.;
    let (id, _) = add(&mut w, bullet, ball());
    tick(&mut w, 1);
    assert!(pos(&w, id).x > 1.9);
    w.set_body_linear_velocity(id, -Vec3::X * 240.).unwrap();
    tick(&mut w, 1);
    assert!((pos(&w, id).x - 0.6).abs() < 1e-4);
}
#[test]
fn enabled_hook_overrides_bounce_and_rejects_nan() {
    struct Bounce(f32);
    impl PhysicsHooks3d for Bounce {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            c.restitution = self.0;
            c.friction = 0.;
        }
    }
    let mut w = world(Vec3::ZERO);
    floor(&mut w);
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 0.5);
    d.linear_velocity = -Vec3::Y * 5.;
    let (id, _) = add(&mut w, d, ball());
    let before = digest(&w);
    assert_eq!(
        w.step_with_hooks(DT, &Bounce(f32::NAN)),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(digest(&w), before);
    w.step_with_hooks(DT, &Bounce(1.)).unwrap();
    assert!(w.body_velocity(id).unwrap().0.y > 4.9);
}
