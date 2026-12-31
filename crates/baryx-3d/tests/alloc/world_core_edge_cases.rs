#![allow(missing_docs)]

use std::sync::Arc;

use baryx_3d::foundation::hash::CanonicalHasher;
use baryx_3d::*;
const DT: f32 = 1. / 60.;
fn add(w: &mut World3d, b: BodyDesc3d, d: ShapeDesc3d) -> (BodyId, ShapeId) {
    let id = w.create_body(b).unwrap();
    (id, w.attach_shape(id, d).unwrap())
}
fn sphere(r: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r).unwrap()))
}
fn slab() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.01, 2., 2.)).unwrap(),
    ))
}
fn zero() -> World3d {
    World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap()
}
fn shot(x: f32, v: f32) -> BodyDesc3d {
    let mut d = BodyDesc3d::dynamic_at(Vec3::X * x);
    d.linear_velocity = Vec3::X * v;
    d.is_bullet = true;
    d
}
fn mesh() -> Shape3d {
    Shape3d::TriMesh(Arc::new(
        TriMesh3d::try_new(
            vec![
                Vec3::new(0., -3., -3.),
                Vec3::new(0., 3., -3.),
                Vec3::new(0., 0., 3.),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    ))
}
fn encode(w: &World3d) -> Vec<u8> {
    let mut v = Vec::new();
    w.encode_binary_state(&mut v).unwrap();
    v
}
fn roundtrip(w: &World3d) -> World3d {
    let bytes = encode(w);
    let mut dst = World3d::new();
    dst.decode_binary_state(&bytes).unwrap();
    assert_eq!(encode(&dst), bytes);
    dst
}

fn cube() -> Shape3d {
    Shape3d::Box(baryx_3d::Box3d::try_new(Vec3::splat(0.5)).unwrap())
}

#[test]
fn start_asleep_remains_parked_when_shape_is_attached() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    let mut desc = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0));
    desc.start_asleep = true;
    let body = world.create_body(desc).unwrap();
    let mut shape = ShapeDesc3d::new(cube());
    shape.density = 1.0;
    world.attach_shape(body, shape).unwrap();
    assert_eq!(world.is_body_awake(body), Some(false));
}

#[test]
fn zero_density_dynamic_sensor_is_valid() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    let mut sensor = ShapeDesc3d::new(cube());
    sensor.is_sensor = true;
    sensor.density = 0.0;
    world.attach_shape(body, sensor).unwrap();
    world.step(DT).unwrap();
    assert_eq!(world.body_velocity(body).unwrap().0, Vec3::ZERO);
    assert_eq!(world.is_body_awake(body), Some(true));
}

#[test]
fn mirrored_convex_hull_binary_state_is_exact() {
    #[cfg(feature = "std")]
    crate::measure();
    for bits in 0..8 {
        let sign = |i| if bits & (1 << i) == 0 { 1. } else { -1. };
        let hull = ConvexHull3d::from_box(Vec3::ONE).unwrap();
        let shape = ScaledShape3d::try_new(
            Shape3d::ConvexHull(Arc::new(hull)),
            Vec3::new(sign(0), sign(1), sign(2)),
        )
        .unwrap();
        let mut world = World3d::new();
        let body = world
            .create_body(BodyDesc3d::static_at(Vec3::new(2.0, 0.0, 0.0)))
            .unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(Shape3d::Scaled(Arc::new(shape))))
            .unwrap();
        let before = world.state_digest(DigestMode::ExactInternal).unwrap();
        let mut bytes = Vec::new();
        world.encode_binary_state(&mut bytes).unwrap();
        let mut restored = World3d::new();
        restored.decode_binary_state(&bytes).unwrap();
        assert_eq!(
            before,
            restored.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[test]
fn buoyancy_keeps_relative_moment_arm_at_far_origin() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(1_048_576.0, -0.25, 0.0)))
        .unwrap();
    let mut shape = ShapeDesc3d::new(cube());
    shape.local_transform.p = Vec3::new(1.0 / 32.0, 0.0, 0.0);
    shape.density = 1.0;
    world.attach_shape(body, shape).unwrap();
    let fluid =
        BuoyancySurface3d::try_new(Vec3::new(1_048_576.0, 0.0, 0.0), Vec3::Y, 1000.0).unwrap();
    let result = world.query_buoyancy(body, &fluid).unwrap();
    assert!(result.submerged_volume > 0.0);
    assert_eq!(result.relative_center_of_buoyancy.x, 1. / 32.);
    world
        .set_body_mass_properties(
            body,
            1000.,
            Vec3::ZERO,
            SymMat3::from_diagonal(Vec3::splat(1000.)),
        )
        .unwrap();
    world
        .apply_buoyancy_impulse_from_volume(body, result, &fluid, DT)
        .unwrap();
    world.step(DT).unwrap();
    // The unit waterplane contributes k dt² at the offset point. Here
    // m = Izz = 1000, so the inverse point mass is (1 + arm²) / 1000.
    let arm = 1. / 32.;
    let free_point_speed = 9.81 * DT * (0.75 * (1. + arm * arm) - 1.);
    let k = 9.81 * DT * DT;
    let correction = -k * free_point_speed / (1. + k * (1. + arm * arm));
    let expected = (9.81 * 0.75 * DT + correction) * arm;
    assert!((world.body_velocity(body).unwrap().1.z - expected).abs() < 1e-6);
}

#[test]
fn public_velocity_setters_flush_subnormal_components() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut world = World3d::new();
    let body = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    world.attach_shape(body, ShapeDesc3d::new(cube())).unwrap();
    world
        .set_body_velocity(body, Vec3::new(1.0e-21, -0.0, 0.0), Vec3::ZERO)
        .unwrap();
    let (linear, angular) = world.body_velocity(body).unwrap();
    assert_eq!(linear, Vec3::ZERO);
    assert_eq!(angular, Vec3::ZERO);
}

#[test]
fn four_substep_neutral_buoyancy_and_lakebed_sleep() {
    #[cfg(feature = "std")]
    crate::measure();
    for scale in [0., 0.5, 1., 2.] {
        let mut w = World3d::new();
        assert_eq!(w.config().substeps, 4);
        let mut b = BodyDesc3d::dynamic_at(-Vec3::Y);
        b.gravity_scale = scale;
        let mut d = ShapeDesc3d::new(cube());
        d.density = 1000.;
        let (id, _) = add(&mut w, b, d);
        let f = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.).unwrap();
        for _ in 0..120 {
            w.apply_buoyancy_impulse(id, &f, DT).unwrap();
            w.step(DT).unwrap();
            assert_eq!(w.body_transform(id).unwrap().p, -Vec3::Y);
        }
        assert_eq!(w.is_body_awake(id), Some(false));
    }
    let mut w = World3d::new();
    add(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y * 2.),
        ShapeDesc3d::new(cube()),
    );
    let mut d = ShapeDesc3d::new(cube());
    d.density = 1500.;
    let (id, _) = add(&mut w, BodyDesc3d::dynamic_at(-Vec3::Y), d);
    let f = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1000.).unwrap();
    for _ in 0..240 {
        w.apply_buoyancy_impulse(id, &f, DT).unwrap();
        w.step(DT).unwrap();
    }
    assert_eq!(w.is_body_awake(id), Some(false));
}
#[test]
fn moored_current_still_tilts_a_free_rotation() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let mut b = BodyDesc3d::default();
    b.locked_axes = LockedAxes3d(5);
    let (id, _) = add(&mut w, b, ShapeDesc3d::new(cube()));
    let mut f = BuoyancySurface3d::try_new(Vec3::ZERO, Vec3::Y, 1.).unwrap();
    f.linear_drag = 2.;
    f.fluid_velocity = Vec3::X;
    let sample = w.query_buoyancy(id, &f).unwrap();
    w.apply_buoyancy_with_options(id, sample, &f, DT, BuoyancyWakePolicy::PreserveSleep, 1.)
        .unwrap();
    let (v, spin) = w.body_velocity(id).unwrap();
    assert_eq!(v.x, 0.);
    assert!(spin.z > 0.);
}
#[test]
fn cross_slab_sensor_generation_and_output_frame() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let mut d = ShapeDesc3d::new(cube());
    d.is_sensor = true;
    let (a, s) = add(&mut w, BodyDesc3d::default(), d.clone());
    let (b, v) = add(&mut w, BodyDesc3d::default(), sphere(0.2));
    w.step(DT).unwrap();
    assert!(w.events().sensors[0].entered);
    w.set_body_sleeping(a, true).unwrap();
    w.set_body_sleeping(b, true).unwrap();
    w.step(DT).unwrap();
    assert!(w.events().sensors.is_empty());
    let mut w = roundtrip(&w);
    w.detach_shape(s).unwrap();
    let next = w.attach_shape(a, d).unwrap();
    assert_eq!(next.index, s.index);
    assert_ne!(next, s);
    w.step(DT).unwrap();
    let e = &w.events().sensors;
    assert_eq!(e.len(), 2);
    assert!(
        e.iter()
            .any(|x| !x.entered && x.sensor_shape == s && x.visitor_shape == v)
    );
    assert!(e.iter().any(|x| x.entered && x.sensor_shape == next));
    let dst = roundtrip(&w);
    assert_eq!(dst.events().sensors.len(), 2);
    assert_eq!(dst.moved_bodies().len(), w.moved_bodies().len());
}
#[test]
fn sleeping_visitor_enters_plane_sensor() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let mut s = ShapeDesc3d::new(Shape3d::HalfSpace(HalfSpace3d {
        normal: Vec3::Y,
        offset: 0.,
    }));
    s.is_sensor = true;
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), s);
    let mut b = BodyDesc3d::default();
    b.start_asleep = true;
    let (id, _) = add(&mut w, b, sphere(0.5));
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(id), Some(false));
    assert_eq!(w.events().sensors.len(), 1);
    assert!(w.events().sensors[0].entered);
}
#[test]
fn transient_sensor_is_cut_off_by_the_solid() {
    #[cfg(feature = "std")]
    crate::measure();
    for bullet in [false, true] {
        let mut w = zero();
        let mut d = slab();
        d.is_sensor = true;
        let (_, near) = add(&mut w, BodyDesc3d::static_at(-Vec3::X), d.clone());
        add(&mut w, BodyDesc3d::static_at(Vec3::X), d);
        add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), slab());
        let mut b = shot(-2., 240.);
        b.is_bullet = bullet;
        let (id, _) = add(&mut w, b, sphere(0.1));
        w.step(DT).unwrap();
        assert!(w.body_transform(id).unwrap().p.x < 0.);
        let e = &w.events().sensors;
        assert_eq!(e.len(), 2);
        assert!(e[0].entered && !e[1].entered);
        assert!(e.iter().all(|x| x.sensor_shape == near));
    }
}
#[test]
fn moving_concave_target_sweeps_stationary_sphere() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let (id, _) = add(&mut w, BodyDesc3d::default(), sphere(0.2));
    let (wall, _) = add(
        &mut w,
        BodyDesc3d::kinematic_at(-Vec3::X * 2.),
        ShapeDesc3d::new(mesh()),
    );
    w.set_kinematic_target(wall, Vec3::X * 2., Quat::IDENTITY)
        .unwrap();
    w.step(DT).unwrap();
    assert!(w.body_transform(id).unwrap().p.x > 2.);
}
#[test]
fn shared_target_recasts_in_both_insertion_orders() {
    #[cfg(feature = "std")]
    crate::measure();
    for rev in [false, true] {
        let mut w = zero();
        let mut b = BodyDesc3d::default();
        b.linear_velocity = Vec3::X * 60.;
        let (t, _) = add(&mut w, b, sphere(0.5));
        let mut shots = [shot(-2., 240.), shot(4., -240.)];
        if rev {
            shots.reverse();
        }
        for b in shots {
            add(&mut w, b, sphere(0.5));
        }
        w.step(DT).unwrap();
        assert!((w.body_transform(t).unwrap().p.x - 1. / 3.).abs() < 1e-4);
    }
}
#[cfg(feature = "articulation")]
#[test]
fn fixed_base_stops_bullet_and_roundtrips() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let tree = w
        .create_articulation(ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap())
        .unwrap();
    let link = w.articulation_link(tree, 0).unwrap();
    w.attach_articulation_shape(link, slab()).unwrap();
    let (b, _) = add(&mut w, shot(-2., 240.), sphere(0.1));
    w.step(DT).unwrap();
    assert!(w.body_transform(b).unwrap().p.x < 0.);
    roundtrip(&w);
}
#[test]
fn speculative_momentum_cannot_cross_glass() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), slab());
    let mut a = shot(-0.23, 2.);
    a.is_bullet = false;
    add(&mut w, a, sphere(0.2));
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 0.21), sphere(0.2));
    for _ in 0..20 {
        w.step(DT).unwrap();
        assert_eq!(w.body_velocity(b).unwrap().0, Vec3::ZERO);
    }
}
#[test]
fn mass_override_survives_type_and_enable_migration() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let (id, _) = add(&mut w, BodyDesc3d::default(), sphere(0.5));
    w.set_body_mass_properties(id, 8., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    w.set_body_enabled(id, false).unwrap();
    w.set_body_enabled(id, true).unwrap();
    w.set_body_type(id, BodyType::Kinematic).unwrap();
    let mut w = roundtrip(&w);
    w.set_body_type(id, BodyType::Dynamic).unwrap();
    assert_eq!(
        w.inverse_mass_at_point(id, Vec3::ZERO, Vec3::X),
        Some(0.125)
    );
}
#[test]
fn shared_mesh_and_large_page_budget() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let asset = mesh();
    let mut ids = vec![];
    for i in 0..50 {
        ids.push(
            add(
                &mut w,
                BodyDesc3d::static_at(Vec3::X * i as f32),
                ShapeDesc3d::new(asset.clone()),
            )
            .1,
        );
    }
    w.reserve_rollback_capacity(50, 50, 1, 1025).unwrap();
    let w = roundtrip(&w);
    let get = |id| match &w.shape(id).unwrap().shape {
        Shape3d::TriMesh(m) => m,
        _ => unreachable!(),
    };
    for &id in &ids {
        assert!(Arc::ptr_eq(get(id), get(ids[0])));
    }
}
#[test]
fn host_state_is_separate_from_canonical_frames() {
    #[cfg(feature = "std")]
    crate::measure();
    let a = zero();
    let mut b = zero();
    let mut host = [1, 2];
    let first = encode(&a);
    host.reverse();
    assert_eq!(host, [2, 1]);
    assert_eq!(first, encode(&a));
    let bytes = encode(&a);
    assert_eq!(bytes, encode(&b));
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(encode(&b), bytes);
}

#[test]
fn shared_platform_uses_max_grid_but_sleeps_stacks_independently() {
    #[cfg(feature = "std")]
    crate::measure();
    fn run(extra: u32) -> (Vec3, Vec3) {
        let mut w = World3d::new();
        let (platform, _) = add(
            &mut w,
            BodyDesc3d::kinematic_at(-Vec3::Y * 0.5),
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(5., 0.5, 2.)).unwrap(),
            )),
        );
        let mut ids = vec![];
        for (x, more) in [(-2., extra), (2., 4)] {
            let mut b = BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.));
            b.extra_substeps = more;
            ids.push(add(&mut w, b, ShapeDesc3d::new(cube())).0);
        }
        w.set_kinematic_target(platform, Vec3::new(0.01, -0.48, 0.), Quat::IDENTITY)
            .unwrap();
        w.step(DT).unwrap();
        let sample = (
            w.body_transform(ids[0]).unwrap().p,
            w.body_velocity(ids[0]).unwrap().0,
        );
        for _ in 0..240 {
            w.step(DT).unwrap();
        }
        for &id in &ids {
            assert_eq!(w.is_body_awake(id), Some(false));
        }
        w.set_body_linear_velocity(ids[0], Vec3::Y).unwrap();
        assert_eq!(w.is_body_awake(ids[1]), Some(false));
        sample
    }
    assert_eq!(run(0), run(4));
}
#[test]
fn soft_sleep_edit_enters_new_static_geometry() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::X * 1.001),
        ShapeDesc3d::new(cube()),
    );
    let (id, _) = add(&mut w, BodyDesc3d::default(), ShapeDesc3d::new(cube()));
    w.set_body_sleeping(id, true).unwrap();
    let mut p = w.body_transform(id).unwrap();
    p.p.x += 0.002;
    w.reconcile_body_state(id, p, Vec3::ZERO, Vec3::ZERO, ReconcilePolicy::default())
        .unwrap();
    assert_eq!(w.is_body_awake(id), Some(true));
}
#[test]
fn material_edit_retains_touching_identity() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::new();
    add(
        &mut w,
        BodyDesc3d::static_at(-Vec3::Y),
        ShapeDesc3d::new(cube()),
    );
    let (_, s) = add(&mut w, BodyDesc3d::default(), ShapeDesc3d::new(cube()));
    w.step(DT).unwrap();
    w.set_shape_material(s, 0.2, 0., 0.).unwrap();
    w.step(DT).unwrap();
    assert!(w.events().contacts.is_empty());
}
#[test]
fn contained_proxy_edit_preserves_pinned_view_and_topology() {
    #[cfg(feature = "std")]
    crate::measure();
    use baryx_3d::foundation::bvh::DynamicBvh4_3d;
    let mut tree = DynamicBvh4_3d::new(0.1);
    let id = tree
        .insert_proxy(
            Aabb3::new(-Vec3::ONE, Vec3::ONE),
            Vec3::ZERO,
            CollisionFilter::ALL,
            0,
            0,
        )
        .unwrap();
    tree.commit_sparse_updates();
    let view = tree.snapshot();
    let n = tree.rebuild_count();
    tree.mark_proxy_moved(id).unwrap();
    tree.commit_sparse_updates();
    assert_eq!(tree.rebuild_count(), n);
    assert_eq!(tree.moved_proxies(), &[id]);
    assert_eq!(view.root_bounds(), tree.snapshot().root_bounds());
}
#[cfg(feature = "std")]
#[test]
fn simd_and_workers_preserve_sweeps_and_sensor_order() {
    crate::measure();
    fn run(mode: SimdMode, scheduler: &dyn TaskScheduler) -> [u8; 32] {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: mode,
                min_parallel_color_constraints: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut d = slab();
        d.is_sensor = true;
        add(&mut w, BodyDesc3d::static_at(-Vec3::X), d);
        add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), slab());
        for i in 0..70 {
            let mut b = shot(-2., 240.);
            b.position.y = i as f32 * 0.05 - 1.75;
            add(&mut w, b, sphere(0.02));
        }
        w.step_with_scheduler(DT, scheduler).unwrap();
        assert_eq!(w.events().sensors.len(), 140);
        w.state_digest(DigestMode::ExactInternal).unwrap()
    }
    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        for n in 1..=16 {
            assert_eq!(reference, run(mode, &ResidentThreadPool::new(n)));
        }
    }
}
#[cfg(feature = "std")]
#[test]
fn steady_state_sensor_step_capture_restore_and_query_are_allocation_free() {
    crate::measure();
    let mut w = zero();
    let mut sensor = ShapeDesc3d::new(cube());
    sensor.is_sensor = true;
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), sensor);
    let mut b = BodyDesc3d::default();
    b.enable_sleep = false;
    add(&mut w, b, sphere(0.25));
    w.reserve_rollback_capacity(8, 8, 32, 8).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut tick = || {
        w.step(DT).unwrap();
        w.capture_snapshot(&mut snap);
        w.restore_snapshot(&snap).unwrap();
        let _ = w
            .sync_queries()
            .unwrap()
            .cast_ray(
                Ray3d {
                    origin: -Vec3::X,
                    dir: Vec3::X,
                    max_t: 2.,
                },
                CollisionFilter::ALL,
            )
            .unwrap();
    };
    for _ in 0..8 {
        tick();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..16 {
        tick();
    }
    let after = crate::ALLOC.counts();
    assert_eq!(before, after);
}

#[derive(Clone)]
struct Awake([BodyId; 1]);
impl UserConstraint for Awake {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }
}
impl UserConstraint3d for Awake {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::X, Vec3::ZERO)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.0[0].raw());
        Ok(())
    }
}
#[test]
fn user_constraint_vetoes_manual_sleep() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let (a, _) = add(&mut w, BodyDesc3d::default(), sphere(0.2));
    let c = w.register_user_constraint(Awake([a])).unwrap();
    assert!(w.set_body_sleeping(a, true).is_err());
    assert_eq!(w.is_body_awake(a), Some(true));
    w.remove_user_constraint(c).unwrap();
    w.set_body_sleeping(a, true).unwrap();
}
#[test]
fn host_checks_staged_owners_before_publication() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let empty = encode(&w);
    let mut dest = zero();
    w.create_body(BodyDesc3d::default()).unwrap();
    let bytes = encode(&w);
    dest.decode_binary_state(&bytes).unwrap();
    let install = |dest: &mut World3d, frame: &[u8]| {
        let mut staged = zero();
        staged.decode_binary_state(frame)?;
        staged
            .body_transform(BodyId::from_raw(0, 1))
            .ok_or(PhysicsError::InvalidHandle)?;
        *dest = staged;
        Ok(())
    };
    assert_eq!(install(&mut dest, &empty), Err(PhysicsError::InvalidHandle));
    assert_eq!(encode(&dest), bytes);
}
#[test]
fn outputs_preserve_contacts_and_moves_but_exclude_diagnostics() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_determinism_log: true,
            ..Default::default()
        },
    )
    .unwrap();
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), slab());
    let mut d = sphere(0.2);
    d.enable_hit_events = true;
    add(&mut w, shot(-2., 240.), d);
    w.step(DT).unwrap();
    assert!(!w.events().contacts.is_empty());
    assert!(!w.moved_bodies().is_empty());
    assert!(!w.last_determinism_log().entries().is_empty());
    let dst = roundtrip(&w);
    assert_eq!(w.events().contacts, dst.events().contacts);
    assert_eq!(w.moved_bodies(), dst.moved_bodies());
    assert!(dst.last_determinism_log().entries().is_empty());
}
#[test]
fn collector_visits_far_mounted_mesh_after_near_rigid_acceptance() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    add(&mut w, BodyDesc3d::static_at(Vec3::X), slab());
    let Shape3d::TriMesh(m) = mesh() else {
        unreachable!()
    };
    w.queue_static_chunk_mount(
        0,
        3,
        1,
        prepare_static_chunk_mesh(m, DVec3::new(3., 0., 0.)).unwrap(),
    )
    .unwrap();
    w.commit_static_chunks().unwrap();
    let mut far = false;
    let nearest = w
        .sync_queries()
        .unwrap()
        .cast_ray_with_collector(
            Ray3d {
                origin: Vec3::ZERO,
                dir: Vec3::X,
                max_t: 5.,
            },
            CollisionFilter::ALL,
            |h| {
                far |= h.t > 2.;
                true
            },
        )
        .unwrap()
        .unwrap();
    assert!(nearest.t < 1. && far);
}
#[test]
fn halos_match_only_cyclic_neighbor_winding() {
    #[cfg(feature = "std")]
    crate::measure();
    for (indices, expected) in [([1, 2, 0], 1), ([2, 1, 0], 0)] {
        let a = Vec3::ZERO;
        let b = Vec3::X;
        let c = Vec3::Z;
        let d = b + c;
        let left =
            TriMesh3d::try_new_with_ghost_halo(vec![a, c, b], vec![[0, 1, 2]], vec![[b, c, d]])
                .unwrap();
        let right = TriMesh3d::try_new(vec![b, c, d], vec![indices]).unwrap();
        let mut w = zero();
        for (i, m) in [left, right].into_iter().enumerate() {
            w.queue_static_chunk_mount(
                0,
                i as u64,
                1,
                prepare_static_chunk_mesh(Arc::new(m), DVec3::ZERO).unwrap(),
            )
            .unwrap();
        }
        w.commit_static_chunks().unwrap();
        let hit = w
            .sync_queries()
            .unwrap()
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(0.1, 1., 0.1),
                    dir: -Vec3::Y,
                    max_t: 2.,
                },
                CollisionFilter::ALL,
            )
            .unwrap()
            .unwrap();
        let Shape3d::TriMesh(m) = &w.shape(hit.shape_id).unwrap().shape else {
            unreachable!()
        };
        assert_eq!(m.ghost_halo().len(), expected);
    }
}
#[cfg(feature = "std")]
#[test]
fn alternating_snapshot_budgets_reuse_storage() {
    crate::measure();
    let mut a = World3dSnapshot::default();
    let mut b = World3dSnapshot::default();
    let mut w = zero();
    w.reserve_rollback_capacity(4, 4, 4, 1).unwrap();
    w.capture_snapshot(&mut a);
    w.reserve_rollback_capacity(4, 4, 4, 4).unwrap();
    w.capture_snapshot(&mut b);
    let mut cycle = || {
        w.restore_snapshot(&a).unwrap();
        w.restore_snapshot(&b).unwrap();
    };
    for _ in 0..5 {
        cycle();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..16 {
        cycle();
    }
    let after = crate::ALLOC.counts();
    assert_eq!(before, after);
}
#[test]
fn rotating_non_bullet_cannot_sweep_a_tip_through_a_pillar() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(1.7, 0.45, 0.)),
        sphere(0.1),
    );
    let mut d = BodyDesc3d::default();
    d.angular_velocity = Vec3::Z * 40.;
    let (bar, _) = add(
        &mut w,
        d,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(2., 0.025, 0.025)).unwrap(),
        )),
    );
    w.step(DT).unwrap();
    assert!(w.body_transform(bar).unwrap().q.twist_angle(Vec3::Z).abs() < 0.3);
}
#[test]
fn tangent_friction_reduces_slip_at_a_wall() {
    #[cfg(feature = "std")]
    crate::measure();
    fn run(mu: f32) -> f32 {
        let mut w = zero();
        let mut wall = slab();
        wall.friction = mu;
        add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), wall);
        let mut d = shot(-2., 240.);
        d.linear_velocity.y = 15.;
        let mut ball = sphere(0.2);
        ball.friction = mu;
        let (b, _) = add(&mut w, d, ball);
        w.step(DT).unwrap();
        let (v, spin) = w.body_velocity(b).unwrap();
        (v.y + spin.z * 0.2).abs()
    }
    assert!(run(1.) < run(0.));
}

#[test]
fn joint_filter_relinks_a_sleeping_pair_and_skips_prescribed_rows() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let (a, x) = add(&mut w, BodyDesc3d::default(), sphere(0.5));
    let (b, y) = add(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 0.99), sphere(0.5));
    let mut joint = JointDesc3d::fixed(
        a,
        b,
        JointFrame3d {
            local_anchor_a: Vec3::X * 0.99,
            ..Default::default()
        },
    );
    joint.collide_connected = false;
    let j = w.create_joint(joint).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.manifold_count(x, y), 0);
    w.set_body_sleeping(a, true).unwrap();
    w.set_joint_collide_connected(j, true).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    w.step(DT).unwrap();
    assert!(w.manifold_count(x, y) > 0);
    let fixed = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for body in [
        BodyDesc3d::static_at(Vec3::X),
        BodyDesc3d::kinematic_at(Vec3::Y),
    ] {
        let id = w.create_body(body).unwrap();
        w.create_joint(JointDesc3d::fixed(fixed, id, Default::default()))
            .unwrap();
    }
    w.step(DT).unwrap();
    assert!(w.events().quarantined.is_empty());
}
#[test]
fn speculative_bounce_has_a_complete_lifecycle() {
    #[cfg(feature = "std")]
    crate::measure();
    let mut w = zero();
    let mut d = sphere(0.5);
    d.enable_hit_events = true;
    d.restitution = 1.;
    add(&mut w, BodyDesc3d::static_at(Vec3::ZERO), d.clone());
    let mut b = shot(-1.01, 2.);
    b.is_bullet = false;
    add(&mut w, b, d);
    let mut active = false;
    let mut hit = false;
    for _ in 0..8 {
        w.step(DT).unwrap();
        for e in &w.events().contacts {
            match e.kind {
                ContactEventKind::Begin => {
                    assert!(!active);
                    active = true;
                }
                ContactEventKind::Hit { .. } => {
                    assert!(active);
                    hit = true;
                }
                ContactEventKind::End => {
                    assert!(active);
                    active = false;
                }
            }
        }
    }
    assert!(hit && !active);
}
#[test]
fn kinematic_crusher_cannot_push_a_non_bullet_through_a_wall() {
    #[cfg(feature = "std")]
    crate::measure();
    for wall in [
        BodyDesc3d::static_at(Vec3::X * 1.5),
        BodyDesc3d::kinematic_at(Vec3::X * 1.5),
    ] {
        let mut w = zero();
        let (p, _) = add(&mut w, BodyDesc3d::kinematic_at(-Vec3::X * 2.), slab());
        add(&mut w, wall, slab());
        let (id, _) = add(&mut w, BodyDesc3d::default(), sphere(0.5));
        w.set_kinematic_target(p, Vec3::X * 1.3, Quat::IDENTITY)
            .unwrap();
        w.step(DT).unwrap();
        let x = w.body_transform(id).unwrap().p.x;
        assert!(x > 0. && x < 1., "{x}");
    }
}

#[test]
fn welded_chunk_gap_matches_batch_and_offline_float_origin() {
    crate::measure();
    let run = |sequential: bool, offline: bool| {
        let margin = 1. / 1_048_576.;
        let b = Vec3::X * margin;
        let c = b + Vec3::Z;
        let ghost = [b, c, Vec3::X];
        let left = TriMesh3d::try_new_with_ghost_halo(
            vec![-Vec3::X, Vec3::Z, Vec3::ZERO],
            vec![[0, 1, 2]],
            vec![ghost],
        )
        .unwrap();
        let right = TriMesh3d::try_new(ghost.to_vec(), vec![[0, 1, 2]]).unwrap();
        let origin = DVec3::new(0.1, 0., 0.);
        let left = prepare_static_chunk_mesh(Arc::new(left), origin).unwrap();
        let right = prepare_static_chunk_mesh(Arc::new(right), origin).unwrap();
        let patch = prepare_static_chunk_halo(&left, &[&right]).unwrap();
        let mut w = zero();
        w.queue_static_chunk_mount(0, 1, 1, left).unwrap();
        if sequential {
            w.commit_static_chunks().unwrap();
        }
        w.queue_static_chunk_mount(0, 2, 1, right).unwrap();
        if offline {
            w.commit_static_chunks_with_halos(&[patch]).unwrap();
        } else {
            w.commit_static_chunks().unwrap();
        }
        let hit = w
            .sync_queries()
            .unwrap()
            .cast_ray(
                Ray3d {
                    origin: Vec3::new(-0.1, 1., 0.1),
                    dir: -Vec3::Y,
                    max_t: 2.,
                },
                CollisionFilter::ALL,
            )
            .unwrap()
            .unwrap();
        let Shape3d::TriMesh(m) = &w.shape(hit.shape_id).unwrap().shape else {
            unreachable!()
        };
        m.ghost_halo().to_vec()
    };
    let expected = run(false, false);
    assert_eq!(expected.len(), 1);
    assert_eq!(run(true, false), expected);
    assert_eq!(run(true, true), expected);
}

#[test]
fn endpoint_projection_respects_hook_separation_and_normal() {
    crate::measure();
    struct Edit(bool);
    impl PhysicsHooks3d for Edit {
        fn hook_scope(&self) -> ContactHookScope {
            ContactHookScope::All
        }
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            if self.0 {
                c.separation = 0.01;
            } else {
                c.normal = Vec3::Y;
            }
        }
    }
    for separated in [true, false] {
        let mut w = zero();
        let (wall, _) = add(&mut w, BodyDesc3d::kinematic_at(-Vec3::X * 0.41), slab());
        let (body, _) = add(&mut w, BodyDesc3d::default(), sphere(0.5));
        if !separated {
            // The original X normal has zero effective mass. The edited Y axis is mobile.
            w.set_body_locked_axes(body, LockedAxes3d::LOCK_LIN_X)
                .unwrap();
        }
        w.set_kinematic_target(wall, Vec3::new(-0.41, 0.01, 0.), Quat::IDENTITY)
            .unwrap();
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Edit(separated))
            .unwrap();
        let p = w.body_transform(body).unwrap().p;
        assert!(p.x.abs() < 1e-5, "{p:?}");
        if separated {
            assert_eq!(p, Vec3::ZERO);
        } else {
            assert!(p.y > 0.09, "{p:?}");
        }
    }
}
