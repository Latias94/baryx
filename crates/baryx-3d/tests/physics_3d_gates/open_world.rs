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
    let nested = ScaledShape3d::try_new(scaled.clone(), Vec3::splat(2.)).unwrap();
    assert_eq!(nested.scale(), Vec3::new(2., 4., 6.));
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
            c.rows_mut()[0].effective_mass = 1. / 6.;
        }
        fn solve_rows(&mut self, c: &mut ConstraintStageContext<'_>) {
            self.record(if c.use_bias { 4 } else { 5 });
            c.rows_mut()[0].impulse -= self.v * c.rows()[0].effective_mass;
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

#[test]
fn one_page_chunk_pool_survives_hundred_cycles() {
    let mut w = World3d::new();
    w.reserve_rollback_capacity(1, 1, 4, 1).unwrap();
    let blob = prepare_static_chunk_heightfield(grid(), DVec3::ZERO).unwrap();
    for i in 0..100 {
        w.queue_static_chunk_mount(0, 7, 2 * i, blob.clone())
            .unwrap();
        w.commit_static_chunks().unwrap();
        assert_eq!(w.body_count(), 1);
        w.queue_static_chunk_unmount(0, 7, 2 * i + 1).unwrap();
        w.commit_static_chunks().unwrap();
        assert_eq!(w.body_count(), 0);
    }
}
struct RejectRestore;
impl WorldExtension for RejectRestore {
    fn extension_id(&self) -> u32 {
        49
    }
    fn capture_tier1(&self, _: &mut Vec<u8>) {}
    fn restore_tier1(&mut self, _: &[u8]) -> Result<(), PhysicsError> {
        Err(PhysicsError::InvalidParameter)
    }
    fn encode_deterministic(&self, _: &mut foundation::hash::CanonicalHasher) {}
}
#[test]
fn chunk_failure_bypasses_extension_and_preserves_publication() {
    let mut w = world(Vec3::ZERO);
    let mut cfg = *w.config();
    cfg.enable_determinism_log = true;
    w.set_config(cfg).unwrap();
    w.register_extension(Box::new(RejectRestore)).unwrap();
    w.reserve_rollback_capacity(3, 3, 8, 2).unwrap();
    floor(&mut w);
    add(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.49), ball());
    tick(&mut w, 1);
    let epoch = w.query_view().unwrap().epoch;
    let events = w.events().contacts.clone();
    assert!(!events.is_empty());
    let log = w.last_determinism_log().entries().to_vec();
    assert!(!log.is_empty());
    for k in 0..2 {
        w.queue_static_chunk_mount(
            1,
            k,
            1,
            prepare_static_chunk_heightfield(grid(), DVec3::ZERO).unwrap(),
        )
        .unwrap();
    }
    let h = digest(&w);
    assert_eq!(
        w.commit_static_chunks(),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(h, digest(&w));
    assert_eq!(w.body_count(), 2);
    assert_eq!(epoch, w.query_view().unwrap().epoch);
    assert_eq!(events, w.events().contacts);
    assert_eq!(log, w.last_determinism_log().entries());
}
#[test]
fn streaming_watermark_rejects_retrograde_and_duplicate_after_restore() {
    let mut w = World3d::new();
    let before = digest(&w);
    w.queue_static_chunk_unmount(0, 7, 2).unwrap();
    w.commit_static_chunks().unwrap();
    assert_ne!(before, digest(&w));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    tick(&mut w, 1);
    w.restore_snapshot(&snap).unwrap();
    for (key, rev) in [(7, 1), (7, 2), (6, 99)] {
        assert_eq!(
            w.queue_static_chunk_unmount(0, key, rev),
            Err(PhysicsError::InvalidParameter)
        );
    }
}
#[test]
fn unloading_neighbor_reactivates_streamed_boundary() {
    let mut w = world(Vec3::ZERO);
    for k in 0..2 {
        w.queue_static_chunk_mount(
            0,
            k,
            1,
            prepare_static_chunk_mesh(tile(k == 1), DVec3::new(2. * k as f64, 0., 0.)).unwrap(),
        )
        .unwrap();
    }
    w.commit_static_chunks().unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let h = digest(&w);
    w.queue_static_chunk_unmount(0, 1, 2).unwrap();
    w.commit_static_chunks().unwrap();
    let (b, _) = add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(2.05, 0.49, 1.)),
        ball(),
    );
    tick(&mut w, 1);
    assert!(!w.events().contacts.is_empty());
    assert!(pos(&w, b).y > 0.49);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(h, digest(&w));
}
#[cfg(feature = "f64-world")]
#[test]
fn precise_grid_ray_endpoint_and_far_distance() {
    for (height, t) in [(32., 1.), (32768., 50000.)] {
        let mut w = World3dF64::new();
        let grid =
            HeightField3d::try_new(2, 2, Vec3::splat(1.), vec![height; 4], None, None).unwrap();
        let o = DVec3::new(0., 0.001953125, 0.);
        w.queue_static_chunk_mount(0, 2, 1, prepare_static_chunk_heightfield(grid, o).unwrap())
            .unwrap();
        w.commit_static_chunks().unwrap();
        let ray = DVec3::new(0.25, height as f64 + o.y + t, 0.5);
        let hit = w.cast_ray_f64(ray, -Vec3::Y, t, ALL).unwrap().unwrap();
        assert_eq!(hit.t, t);
        assert!(
            w.cast_ray_f64(ray, -Vec3::Y, t.next_down(), ALL)
                .unwrap()
                .is_none()
        );
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn sixty_km_sweep_orders_millimeter_targets() {
    let mut w = World3dF64::new();
    let mut ids = vec![];
    for x in [50000.001, 50000.0] {
        let b = w
            .create_body(BodyDesc3d::static_at(DVec3::new(x, 0., 0.)))
            .unwrap();
        ids.push(w.attach_shape(b, unit()).unwrap());
    }
    let hit = w
        .cast_shape(
            &ball().shape,
            BodyPose3d::new(DVec3::ZERO, Quat::IDENTITY),
            Vec3::X * 60000.,
            ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.shape, ids[1]);
    assert!((hit.witness_target.x - 49999.5).abs() < 1e-6);
}
#[test]
fn flat_grid_outer_edge_uses_lateral_sat() {
    struct Check(std::cell::Cell<bool>);
    impl PhysicsHooks3d for Check {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            assert!(c.normal.x.abs() > 0.9999, "{c:?}");
            assert!((c.separation + 0.01).abs() < 1e-4);
            self.0.set(true);
        }
    }
    let mut w = world(Vec3::ZERO);
    let hf = HeightField3d::try_new(3, 3, Vec3::splat(2.), vec![0.; 9], None, None).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::HeightField(hf.into())),
    );
    add(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(-0.49, 0.1, 2.)),
        unit(),
    );
    let h = Check(false.into());
    w.step_with_hooks(DT, &h).unwrap();
    assert!(h.0.get());
}
#[test]
fn dynamic_grid_and_compound_seams_remove_buried_rims() {
    for terrain in [true, false] {
        let mut w = world(Vec3::ZERO);
        let base = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut ids = vec![];
        for x in [0., 2.] {
            let mut d = if terrain {
                ShapeDesc3d::new(Shape3d::HeightField(grid().into()))
            } else {
                cube(Vec3::new(1., 0.5, 1.))
            };
            d.local_transform.p = if terrain {
                Vec3::X * x
            } else {
                Vec3::new(x + 1., -0.5, 1.)
            };
            ids.push(w.attach_shape(base, d).unwrap());
        }
        let (_, sphere) = add(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::new(2.05, 0.49, 1.)),
            ball(),
        );
        tick(&mut w, 1);
        assert_eq!(w.manifold_count(ids[0], sphere), 0);
        assert_eq!(w.manifold_count(ids[1], sphere), 1);
    }
}
#[test]
fn cast_welds_only_accepted_heightfield_hits() {
    let mut w = world(Vec3::ZERO);
    for x in [0., 2.] {
        add(
            &mut w,
            BodyDesc3d::static_at(Vec3::X * x),
            ShapeDesc3d::new(Shape3d::HeightField(grid().into())),
        );
    }
    let query = ball().shape;
    let start = BodyPose3d::new(Vec3::new(2.05, 0.49, 1.), Quat::IDENTITY);
    let face = w.cast_shape(&query, start, -Vec3::Y, ALL).unwrap().unwrap();
    assert!(face.contact_normal.y > 0.99999, "{face:?}");

    let mut saw_rim = false;
    let hit = w
        .cast_shape_with_collector(&query, start, -Vec3::Y, ALL, |hit| {
            saw_rim |= hit.contact_normal.y < 0.99999;
            false
        })
        .unwrap();
    assert!(hit.is_none() && saw_rim);
}
#[test]
fn reverse_grid_contact_reports_initial_overlap() {
    let mut w = world(Vec3::ZERO);
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::HeightField(grid().into())),
    );
    let mut out = Vec::new();
    // Default HeightField3d uses IgnoreBackFaces: straddling bodies recover upward, fully-behind cull.
    w.collide_shape(&ball().shape, at(-0.49), 0., ALL, &mut out)
        .unwrap();
    assert!(!out.is_empty());
    assert!(
        out.iter()
            .all(|h| !h.back_face && h.contact_normal.y > 0.99)
    );
    w.collide_shape(&ball().shape, at(-0.6), 0., ALL, &mut out)
        .unwrap();
    assert!(out.is_empty());
    // Explicit two-sided mode still reports reverse-side initial overlap.
    let mut scratch = ContactCollector3d::default();
    w.collide_shape_with_options(
        &ball().shape,
        at(-0.49),
        0.,
        ALL,
        ShapeQueryOptions3d {
            back_face_mode: Some(BackFaceMode::CollideWithBackFaces),
            ..Default::default()
        },
        &mut scratch,
        &mut out,
    )
    .unwrap();
    assert!(!out.is_empty());
    assert!(
        out.iter()
            .all(|h| h.back_face && h.status == ShapeCastStatus::InitialOverlap)
    );
}
#[test]
fn collectors_reject_first_triangle_for_ray_and_spin() {
    let mut w = world(Vec3::ZERO);
    let mut v = vec![];
    for y in [1., 0.] {
        v.extend([
            Vec3::Y * y,
            Vec3::Y * y + Vec3::Z * 3.,
            Vec3::Y * y + Vec3::X * 3.,
        ]);
    }
    let mesh = TriMesh3d::try_new(v, vec![[0, 1, 2], [3, 4, 5]]).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())),
    );
    let view = w.sync_queries().unwrap();
    let ray = Ray3d {
        origin: at(3.).p,
        dir: -Vec3::Y,
        max_t: 4.,
    };
    let h = view
        .cast_ray_with_collector(ray, ALL, |x| x.subshape_id == 1)
        .unwrap()
        .unwrap();
    assert_eq!(h.t, 3.);
    let h = view
        .cast_shape_nonlinear_with_collector(
            &ball().shape,
            at(3.),
            -Vec3::Y * 4.,
            Vec3::Y * 0.01,
            ALL,
            |h| h.subshape == 1,
        )
        .unwrap()
        .unwrap();
    assert_eq!(h.subshape, 1);
}
#[cfg(feature = "f64-world")]
#[test]
fn scaled_box_exact_slab_excludes_rounding_shell() {
    let mut w = World3dF64::new();
    let id = w
        .create_body(BodyDesc3d::static_at(DVec3::new(50000., 0., 0.)))
        .unwrap();
    let mut d = ShapeDesc3d::new(Shape3d::Scaled(
        ScaledShape3d::try_new(unit().shape, Vec3::splat(2.))
            .unwrap()
            .into(),
    ));
    d.local_transform.p = Vec3::X * 32768.;
    w.attach_shape(id, d).unwrap();
    let o = DVec3::new(82769.0001, 3., 0.);
    assert!(w.cast_ray_f64(o, -Vec3::Y, 5., ALL).unwrap().is_none());
}

#[test]
fn ray_collector_rejects_nearest_mounted_slab() {
    let mut w = World3d::new();
    let leaves = [1, 2].map(|id| {
        let p = Vec3::X * id as f32 * 2.;
        let half = Vec3::splat(0.5);
        Bvh4Leaf3d {
            leaf_id: id,
            bounds: Aabb3::new(p - half, p + half),
            tie_key: id as u64,
            filter: CollisionFilter::ALL,
        }
    });
    w.mount_static_chunk(StaticChunkBvh4_3d::prepare(DVec3::ZERO, leaves.to_vec()))
        .unwrap();
    let hit = w
        .cast_ray_with_collector(
            Ray3d {
                origin: Vec3::ZERO,
                dir: Vec3::X,
                max_t: 6.,
            },
            ALL,
            |x| x.subshape_id == 2,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.t, 3.5);
}

fn voxel_floor() -> Shape3d {
    Shape3d::Voxels(
        VoxelGrid3d::try_new([16, 1, 16], Vec3::splat(1.), vec![255; 32], None)
            .unwrap()
            .into(),
    )
}

#[test]
fn voxel_floor_supports_sleep_and_reflected_instances() {
    for mirrored in [false, true] {
        let mut w = World3d::new();
        let (floor, origin) = if mirrored {
            (
                Shape3d::Scaled(
                    ScaledShape3d::try_new(voxel_floor(), Vec3::new(1., -2., 1.))
                        .unwrap()
                        .into(),
                ),
                Vec3::ZERO,
            )
        } else {
            (voxel_floor(), -Vec3::Y)
        };
        let mut bodies = vec![];
        for (i, shape) in [
            unit(),
            ball(),
            ShapeDesc3d::new(Shape3d::Capsule(
                Capsule3d::try_vertical(0.25, 0.25).unwrap(),
            )),
            ShapeDesc3d::new(Shape3d::Cylinder(Cylinder3d::try_new(0.5, 0.4).unwrap())),
        ]
        .into_iter()
        .enumerate()
        {
            let at = Vec3::new(2. + i as f32 * 3., 1., 8.);
            bodies.push(add(&mut w, BodyDesc3d::dynamic_at(at), shape).0);
        }
        assert_eq!(
            w.attach_shape(bodies[0], ShapeDesc3d::new(floor.clone())),
            Err(PhysicsError::ConcaveDynamicBody)
        );
        add(
            &mut w,
            BodyDesc3d::static_at(origin),
            ShapeDesc3d::new(floor),
        );
        tick(&mut w, 180);
        for (i, b) in bodies.into_iter().enumerate() {
            let p = pos(&w, b);
            assert!(
                (p.y - 0.5).abs() < 0.01,
                "body {i} at {p:?}, mirrored {mirrored}"
            );
            assert_eq!(
                w.is_body_awake(b),
                Some(false),
                "body {i} at {p:?}, mirrored {mirrored}"
            );
        }
    }
}

#[test]
fn voxel_slide_across_twelve_seams_is_flat_and_bit_exact() {
    let run = |simd_mode| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode,
                ..Default::default()
            },
        )
        .unwrap();
        add(
            &mut w,
            BodyDesc3d::static_at(-Vec3::Y),
            ShapeDesc3d::new(voxel_floor()),
        );
        let sliders = [(unit(), 4.), (ball(), 8.)].map(|(mut shape, z)| {
            shape.friction = 0.;
            let mut d = BodyDesc3d::dynamic_at(Vec3::new(1.25, 0.5, z));
            d.linear_velocity = Vec3::X * 12.;
            add(&mut w, d, shape).0
        });
        let mut trace = Vec::new();
        for i in 1..=60 {
            tick(&mut w, 1);
            for b in sliders {
                let p = pos(&w, b);
                // Allow the normal solver settling distance, but no upward velocity or hop.
                assert_eq!(w.body_velocity(b).unwrap().0.y, 0.);
                assert!((0.4999..=0.5).contains(&p.y));
                assert!(
                    (p.x - (1.25 + 0.2 * i as f32)).abs() < 1e-4,
                    "{simd_mode:?} {i} {b:?} {p:?}"
                );
            }
            trace.push(digest(&w));
        }
        trace
    };
    let reference = run(SimdMode::Scalar4);
    assert_eq!(reference, run(SimdMode::Wide4));
    assert_eq!(reference, run(SimdMode::Auto));
}

#[test]
fn voxel_wall_ray_and_cast_material_and_bullet_ccd() {
    let mut w = world(Vec3::ZERO);
    let wall = Arc::new(
        VoxelGrid3d::try_new(
            [1, 4, 4],
            Vec3::splat(1.),
            vec![255; 2],
            Some((10..26).collect()),
        )
        .unwrap(),
    );
    let (_, id) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(Shape3d::Voxels(wall.clone())),
    );
    let p = Vec3::new(-2., 1.25, 2.75);
    let ray = Ray3d {
        origin: p,
        dir: Vec3::X,
        max_t: 2.,
    };
    let h = w.cast_ray(ray, ALL).unwrap().unwrap();
    assert_eq!(
        (h.shape_id, h.normal, h.t, h.point),
        (id, -Vec3::X, 2., Vec3::new(0., 1.25, 2.75))
    );
    assert_eq!(
        wall.decode_subshape_id(h.subshape_id),
        Some((0, 1, 2, 0, 0))
    );
    assert_eq!(h.material(&w), Some(19));
    for x in [0., 0.5] {
        let hit = w
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(x, 1.25, 2.75),
                    ..ray
                },
                ALL,
            )
            .unwrap()
            .unwrap();
        assert!(!hit.started_inside);
        assert_eq!(hit.t, if x == 0. { 0. } else { 0.5 });
    }
    let cast = w
        .cast_shape(
            &ball().shape,
            Transform3 {
                p,
                q: Quat::IDENTITY,
            },
            Vec3::X * 4.,
            ALL,
        )
        .unwrap()
        .unwrap();
    assert_eq!((cast.shape, cast.material), (id, 19));
    let mut d = BodyDesc3d::dynamic_at(p);
    d.is_bullet = true;
    d.linear_velocity = Vec3::X * 300.;
    let b = add(&mut w, d, ball()).0;
    tick(&mut w, 3);
    let end = pos(&w, b);
    assert!((end.x + 0.5).abs() < 0.01, "{end:?}");
    assert!(w.body_velocity(b).unwrap().0.x.abs() < 0.01);
}

#[test]
fn voxel_chunk_canonical_digest_and_stream_rewind() {
    let build = |bits, mat| {
        let grid = VoxelGrid3d::try_new([2, 1, 1], Vec3::splat(1.), vec![bits], Some(vec![mat, 5]))
            .unwrap();
        let mut w = World3d::new();
        w.queue_static_chunk_mount(
            0,
            7,
            1,
            prepare_static_chunk_voxels(grid, DVec3::new(20., 0., 0.)).unwrap(),
        )
        .unwrap();
        w
    };
    let mut w = build(3, 9);
    assert_eq!(digest(&w), digest(&build(255, 9)));
    assert_ne!(digest(&w), digest(&build(3, 8)));
    assert_ne!(digest(&w), digest(&build(1, 9)));
    w.commit_static_chunks().unwrap();
    let ray = Ray3d {
        origin: Vec3::new(20.5, 2., 0.5),
        dir: -Vec3::Y,
        max_t: 2.,
    };
    let hit = w.cast_ray(ray, ALL).unwrap().unwrap();
    assert_eq!(hit.material(&w), Some(9));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mounted = digest(&w);
    let remove = |w: &mut World3d| {
        w.queue_static_chunk_unmount(w.step_index(), 7, 2).unwrap();
        w.commit_static_chunks().unwrap();
        assert!(w.static_chunk(7).is_none());
        assert!(w.cast_ray(ray, ALL).unwrap().is_none());
        assert_eq!(hit.material(w), None);
        digest(w)
    };
    let removed = remove(&mut w);
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(digest(&w), mounted);
    assert_eq!(w.cast_ray(ray, ALL).unwrap().unwrap().material(&w), Some(9));
    assert_eq!(remove(&mut w), removed);
}

#[test]
fn voxel_chunk_weld_respects_cell_material() {
    for material in [7, 8] {
        let mut w = world(Vec3::ZERO);
        let [left, right] = [(0., 7), (2., material)].map(|(x, m)| {
            let grid = VoxelGrid3d::try_new([2, 1, 2], Vec3::splat(1.), vec![15], Some(vec![m; 4]))
                .unwrap();
            add(
                &mut w,
                BodyDesc3d::static_at(Vec3::new(x, -1., 0.)),
                ShapeDesc3d::new(Shape3d::Voxels(grid.into())),
            )
            .1
        });
        let (_, sphere) = add(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::new(2.05, 0.49, 1.)),
            ball(),
        );
        tick(&mut w, 1);
        assert_eq!(w.manifold_count(left, sphere) > 0, material != 7);
        assert_eq!(w.manifold_count(right, sphere), 1);
    }
}

#[cfg(feature = "std")]
#[test]
fn mesh_candidate_cache_preserves_exact_replay_across_worker_counts() {
    let run = |workers, simd_mode, clear| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode,
                enable_sleeping: false,
                min_parallel_color_constraints: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let pool = ResidentThreadPool::new(workers);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for z in 0..=12 {
            for x in 0..=12 {
                let i = vertices.len() as u32;
                vertices.push(Vec3::new(x as f32, 0., z as f32));
                if x < 12 && z < 12 {
                    indices.extend([[i, i + 13, i + 1], [i + 1, i + 13, i + 14]]);
                }
            }
        }
        let mesh = TriMesh3d::try_new(vertices, indices).unwrap();
        add(
            &mut w,
            BodyDesc3d::static_at(Vec3::ZERO),
            ShapeDesc3d::new(Shape3d::TriMesh(mesh.into())),
        );
        // Span more than one canonical narrow block and leave a partial tail.
        for i in 0..133 {
            let mut d = BodyDesc3d::dynamic_at(Vec3::new(
                (i % 12) as f32 + 0.42,
                0.25,
                (i / 12) as f32 + 0.42,
            ));
            d.linear_velocity = Vec3::X * 0.7;
            add(&mut w, d, cube(Vec3::splat(0.25)));
        }
        let mut trace = Vec::new();
        for _ in 0..4 {
            if clear {
                w.clear_triangle_cache();
            }
            w.step_with_scheduler(DT, &pool).unwrap();
            assert!(w.events().quarantined.is_empty());
            trace.push(digest(&w));
        }
        trace
    };
    let expected = run(1, SimdMode::Scalar4, true);
    for workers in 1..=16 {
        let mode = if workers % 2 == 0 {
            SimdMode::Wide4
        } else {
            SimdMode::Auto
        };
        assert_eq!(run(workers, mode, false), expected, "workers={workers}");
    }
}

#[test]
fn closest_mesh_ray_breaks_world_and_compacted_face_ties() {
    let mut w = world(Vec3::ZERO);
    let mesh = TriMesh3d::try_new(
        vec![Vec3::ZERO, Vec3::Z, Vec3::X],
        vec![
            [1, 1, 1],
            [0, 1, 2],
            [2, 1, 0],
            [0, 1, 2],
            [2, 1, 0],
            [0, 1, 2],
        ],
    )
    .unwrap();
    let shape = Shape3d::TriMesh(mesh.into());
    let ray = Ray3d {
        origin: Vec3::new(0.25, 2., 0.25),
        dir: -Vec3::Y * 2.,
        max_t: 1.,
    };
    let (_, a) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(shape.clone()),
    );
    let (_, b) = add(
        &mut w,
        BodyDesc3d::static_at(Vec3::ZERO),
        ShapeDesc3d::new(shape),
    );
    for synced in [false, true] {
        if synced {
            w.sync_queries().unwrap();
        }
        let fast = w.cast_ray(ray, ALL).unwrap().unwrap();
        let reference = w
            .cast_ray_with_collector(ray, ALL, |_| true)
            .unwrap()
            .unwrap();
        assert_eq!((fast.t, fast.shape_id, fast.subshape_id), (1., a, 1));
        assert_eq!(
            (
                fast.t.to_bits(),
                fast.shape_id,
                fast.subshape_id,
                fast.normal
            ),
            (
                reference.t.to_bits(),
                reference.shape_id,
                reference.subshape_id,
                reference.normal
            )
        );
        let filter = QueryFilter3d {
            exclude_shape: Some(a),
            ..ALL
        };
        assert_eq!(w.cast_ray(ray, filter).unwrap().unwrap().shape_id, b);
        assert!(
            w.cast_ray_f64(ray.origin.to_dvec3(), ray.dir, 1_f64.next_down(), ALL)
                .unwrap()
                .is_none()
        );
    }
    add(&mut w, BodyDesc3d::static_at(Vec3::Y), unit());
    assert!(w.cast_ray(ray, ALL).unwrap().unwrap().t < 1.);
}
