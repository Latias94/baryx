//! Contact modification, mesh materials, rollback and solver dispatch regressions.

use baryx_3d::*;
use std::cell::Cell;

const DT: f32 = 1. / 60.;

struct Edit<F>(F);
impl<F: Fn(&mut SolverContact3d)> PhysicsHooks3d for Edit<F> {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        (self.0)(c);
    }
}
fn hook(f: impl Fn(&mut SolverContact3d)) -> impl PhysicsHooks3d {
    Edit(f)
}
fn cube(h: Vec3) -> ShapeDesc3d {
    let mut d = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(h).unwrap()));
    d.friction = 1.;
    d
}
fn mesh() -> TriMesh3d {
    TriMesh3d::try_new(
        vec![
            Vec3::new(-20., 0., -20.),
            Vec3::new(-20., 0., 20.),
            Vec3::new(20., 0., 20.),
            Vec3::new(20., 0., -20.),
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .unwrap()
}
fn surface(w: &mut World3d) -> ShapeId {
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    for (id, friction) in [(7, 0.), (11, 1.)] {
        w.register_material(
            MaterialId(id),
            PhysicsMaterial3d {
                friction,
                ..Default::default()
            },
        )
        .unwrap();
    }
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::TriMesh(
            mesh().with_triangle_materials(vec![7, 11]).unwrap().into(),
        )),
    )
    .unwrap()
}
fn box_body(w: &mut World3d, p: Vec3) -> (BodyId, ShapeId) {
    let mut body = BodyDesc3d::dynamic_at(p);
    body.enable_sleep = false;
    let id = w.create_body(body).unwrap();
    let sh = w.attach_shape(id, cube(Vec3::splat(0.5))).unwrap();
    (id, sh)
}
#[test]
fn cooked_mesh_preserves_original_indices_and_rejects_bad_mati() {
    crate::measure();
    let v1 = CookedMeshBlob::cook(&mesh());
    assert_eq!(v1.to_bytes()[8], 1);
    assert_eq!(v1.to_bytes()[14], 1);
    let mut bad_schema = v1.to_bytes().to_vec();
    bad_schema[8] = 2;
    assert_eq!(
        CookedMeshBlob::load_bytes(&bad_schema).unwrap_err(),
        PhysicsError::BinarySchema
    );
    let plain = v1.verify_and_load().unwrap();
    assert_eq!(plain.triangle_material(1), 0);
    assert!(plain.with_triangle_materials(vec![1]).is_err());
    let m = TriMesh3d::try_new(
        mesh().vertices().to_vec(),
        vec![[0, 0, 0], [0, 1, 2], [0, 2, 3]],
    )
    .unwrap()
    .with_triangle_materials(vec![1, 7, 65535])
    .unwrap();
    let blob = CookedMeshBlob::cook(&m);
    let bytes = blob.to_bytes();
    assert_eq!(bytes[8], 1);
    assert_eq!(bytes[14], 1);
    let halo = m
        .with_active_halo(vec![[Vec3::ZERO, Vec3::X, Vec3::Z]])
        .unwrap();
    let with_halo = CookedMeshBlob::cook(&halo).verify_and_load().unwrap();
    assert_eq!(with_halo.ghost_halo(), halo.ghost_halo());
    assert_eq!(with_halo.triangle_materials(), m.triangle_materials());
    let restored = blob.verify_and_load().unwrap();
    assert_eq!(restored.triangle_materials(), &[1, 7, 65535]);
    assert_eq!(restored.original_subshape_id(0), Some(1));
    assert_eq!(restored.triangle_material(1), 7);
    assert_eq!(restored.triangle_material(999), 0);
    let tag = bytes.windows(4).position(|t| t == b"MATI").unwrap();
    for (offset, value) in [
        (0, 0),
        (4, 0),
        (8, 0),
        (8, 3),
        (8, 4),
        (8, u32::MAX),
        (12, 2),
    ] {
        let mut bad = bytes.to_vec();
        bad[tag + offset..tag + offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(CookedMeshBlob::load_bytes(&bad).is_err());
    }
    for n in 1..=8 {
        assert!(CookedMeshBlob::load_bytes(&bytes[..bytes.len() - n]).is_err());
    }
}
#[test]
fn ice_and_rubber_slide_differently_on_one_mesh() {
    crate::measure();
    let mut w = World3d::new();
    surface(&mut w);
    let bodies = [-5., 5.].map(|x| box_body(&mut w, Vec3::new(x, 0.5, 0.)).0);
    for id in bodies {
        w.set_body_linear_velocity(id, Vec3::Z * 2.).unwrap();
    }
    let seen = Cell::new(0);
    let inspect = hook(|c| {
        let i = usize::from(c.bodies[1] == bodies[1]);
        assert_eq!(c.subshape_materials, [[7, 0], [11, 0]][i]);
        assert_eq!(c.subshapes[0][0], i as u32);
        assert_eq!(c.friction, i as f32);
        seen.set(seen.get() | (1 << i));
    });
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &inspect)
        .unwrap();
    assert_eq!(seen.get(), 3);
    for _ in 0..32 {
        w.step(DT).unwrap();
    }
    let [ice, rubber] = bodies.map(|id| w.body_velocity(id).unwrap().0.z);
    assert!(ice > 1.9 && rubber.abs() < 0.12, "{ice} {rubber}");
}
fn platform(dynamic: bool) -> (World3d, BodyId, BodyId, ShapeId, ShapeId) {
    let mut w = World3d::new();
    let center = Vec3::new(0., -0.5, 0.);
    let mut d = if dynamic {
        BodyDesc3d::dynamic_at(center)
    } else {
        BodyDesc3d::static_at(center)
    };
    d.gravity_scale = 0.;
    d.fixed_rotation = true;
    d.enable_sleep = false;
    let a = w.create_body(d).unwrap();
    let sa = w.attach_shape(a, cube(Vec3::new(10., 0.5, 10.))).unwrap();
    let (b, sb) = box_body(&mut w, Vec3::Y * 0.5);
    (w, a, b, sa, sb)
}
#[test]
fn conveyor_tracks_both_tangents_and_rejects_normal_motion() {
    crate::measure();
    for dynamic in [false, true] {
        for target in [Vec3::X, Vec3::Z, Vec3::new(-0.65, 3., 0.45)] {
            let (mut w, a, b, _, _) = platform(dynamic);
            let belt = hook(|c| c.surface_motion.linear = target);
            for _ in 0..26 {
                w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &belt)
                    .unwrap();
            }
            let v = w.body_velocity(b).unwrap().0 - w.body_velocity(a).unwrap().0;
            assert!(
                (v - Vec3::new(target.x, 0., target.z)).length() < 0.04,
                "{dynamic} {target:?} {v:?}"
            );
        }
    }
}
#[test]
fn asymmetric_mass_is_local_to_one_pair() {
    crate::measure();
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let (a, sa) = box_body(&mut w, Vec3::ZERO);
    let (b, sb) = box_body(&mut w, Vec3::X);
    let original = w.inverse_mass_at_point(a, Vec3::ZERO, Vec3::X).unwrap();
    w.set_body_linear_velocity(b, -Vec3::X * 3.).unwrap();
    let freeze = hook(|c| {
        c.mass_scale.inv_mass[0] = 0.;
        c.mass_scale.inv_inertia[0] = 0.;
        c.restitution = 1.;
    });
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &freeze)
        .unwrap();
    assert_eq!(w.body_velocity(a).unwrap(), (Vec3::ZERO, Vec3::ZERO));
    assert!(w.body_velocity(b).unwrap().0.x > 2.8);
    assert!(w.contact_impulse(sa, sb, 0).unwrap().load.is_finite());
    assert_eq!(
        original,
        w.inverse_mass_at_point(a, Vec3::ZERO, Vec3::X).unwrap()
    );
    let (other, _) = box_body(&mut w, -Vec3::X);
    w.set_body_linear_velocity(other, Vec3::X * 3.).unwrap();
    w.step_with_hooks(
        DT,
        &baryx_3d::InlineScheduler,
        &hook(|c| {
            if c.shapes == [sa, sb] {
                c.mass_scale.inv_mass[0] = 0.;
            }
        }),
    )
    .unwrap();
    assert!(w.body_velocity(a).unwrap().0.x > 0.5);
}
#[test]
fn masked_points_keep_original_warm_slots() {
    crate::measure();
    let (mut w, _, b, sa, sb) = platform(false);
    w.step(DT).unwrap();
    for mask in [0b0101, 0b1010, 0b0010, 0] {
        w.step_with_hooks(
            DT,
            &baryx_3d::InlineScheduler,
            &hook(|c| {
                assert_eq!(c.point_count, 4);
                c.disabled_points = mask;
            }),
        )
        .unwrap();
        let impulse = w.contact_impulse(sa, sb, 0).unwrap();
        assert!(impulse.load > 0. && impulse.load.is_finite());
        for (k, load) in impulse.point_loads.iter().enumerate() {
            if mask & (1 << k) != 0 {
                assert_eq!(*load, 0.);
            }
        }
        assert!(w.body_velocity(b).unwrap().1.is_finite());
    }
    w.step_with_hooks(
        DT,
        &baryx_3d::InlineScheduler,
        &hook(|c| c.disabled_points = 15),
    )
    .unwrap();
    assert!(w.contact_impulse(sa, sb, 0).is_none());
}
#[test]
fn sensor_and_ignore_pass_through_in_discrete_and_ccd_steps() {
    crate::measure();
    for fast in [false, true] {
        for mode in [ContactResponseMode::Sensor, ContactResponseMode::Ignore] {
            let mut w = World3d::new();
            w.set_gravity(Vec3::ZERO).unwrap();
            let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
            let sa = w.attach_shape(a, cube(Vec3::new(0.1, 1., 1.))).unwrap();
            let mut d = BodyDesc3d::dynamic_at(-Vec3::X);
            d.is_bullet = fast;
            d.linear_velocity = Vec3::X * if fast { 120. } else { 3. };
            let b = w.create_body(d).unwrap();
            let sb = w
                .attach_shape(
                    b,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.15).unwrap())),
                )
                .unwrap();
            let mut transitions = Vec::new();
            for _ in 0..if fast { 1 } else { 40 } {
                w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &hook(|c| c.mode = mode))
                    .unwrap();
                for e in &w.events().sensors {
                    assert_eq!(
                        (
                            e.sensor_shape,
                            e.visitor_shape,
                            e.sensor_body,
                            e.visitor_body
                        ),
                        (sa, sb, a, b)
                    );
                    transitions.push(e.entered);
                }
                assert!(w.events().contacts.is_empty());
            }
            assert!(w.body_transform(b).unwrap().p.x > 0.95);
            assert_eq!(w.body_velocity(b).unwrap().0, d.linear_velocity);
            if mode == ContactResponseMode::Sensor {
                assert_eq!(transitions, [true, false], "fast={fast}");
            } else {
                assert!(transitions.is_empty());
            }
        }
    }
}

fn mixed(mode: SimdMode, count: usize) -> World3d {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            simd_mode: mode,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    surface(&mut w);
    for i in 0..count {
        let p = Vec3::new(
            (i % 16) as f32 * 1.4 - 10.5,
            0.5,
            (i / 16) as f32 * 1.4 - 5.,
        );
        box_body(&mut w, p);
        if i % 5 == 0 {
            box_body(&mut w, p + Vec3::Y);
        }
    }
    w
}
fn modify(c: &mut SolverContact3d) {
    if c.shapes[1].index % 7 == 1 {
        c.mode = ContactResponseMode::Sensor;
        return;
    }
    c.surface_motion = SurfaceMotion3d {
        linear: Vec3::new(0.8, 0.3, -0.6),
        angular: Vec3::Y * 0.05,
        reference_offset: Vec3::new(1., 0., 2.),
    };
    if c.shapes[1].index.is_multiple_of(2) {
        c.mass_scale = ContactMassScale3d {
            inv_mass: [0.4, 0.8],
            inv_inertia: [0.6, 1.2],
        };
    }
    if c.shapes[1].index.is_multiple_of(3) {
        c.disabled_points = 2;
    }
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
#[test]
fn rollback_and_binary_restore_materials_and_hook_overlaps() {
    crate::measure();
    let mut w = mixed(SimdMode::Scalar4, 12);
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Edit(modify))
        .unwrap();
    assert!(!w.events().sensors.is_empty());
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut peer = World3d::new();
    peer.decode_binary_state(&bytes).unwrap();
    assert_eq!(digest(&peer), digest(&w));
    let before = digest(&w);
    let mut twin = World3dSnapshot::default();
    w.capture_snapshot(&mut twin);
    assert!(snapshot.shares_cold_roots(&twin));
    let rubber = w.remove_material(11).unwrap();
    w.capture_snapshot(&mut twin);
    assert!(!snapshot.shares_cold_roots(&twin));
    w.register_material(7, rubber).unwrap();
    assert_ne!(digest(&w), before);
    w.restore_snapshot(&snapshot).unwrap();
    assert_eq!(w.material(11), Some(rubber));
    assert_eq!(w.material(7).unwrap().friction, 0.);
    assert_eq!(digest(&w), before);
    for _ in 0..5 {
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Edit(modify))
            .unwrap();
        peer.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Edit(modify))
            .unwrap();
        assert_eq!(digest(&w), digest(&peer));
        assert_eq!(w.events().sensors, peer.events().sensors);
    }
    let after = digest(&w);
    w.restore_snapshot(&snapshot).unwrap();
    for _ in 0..5 {
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Edit(modify))
            .unwrap();
    }
    assert_eq!(after, digest(&w));
}
#[test]
fn modified_contacts_are_bit_exact_across_workers_and_widths() {
    crate::measure();
    let run = |mode, scheduler: &dyn TaskScheduler| {
        let mut w = mixed(mode, 144);
        let mut results = Vec::new();
        for _ in 0..4 {
            w.step_with_options(DT, scheduler, &AllowAllContactFilter, Some(&Edit(modify)))
                .unwrap();
            results.push((digest(&w), w.events().sensors.clone()));
        }
        results
    };
    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(run(mode, &pool), reference, "{mode:?}, {workers}");
        }
    }
}
#[test]
fn warm_hook_step_and_snapshot_replay_allocate_nothing() {
    crate::measure();
    let mut w = mixed(SimdMode::Auto, 16);
    w.reserve_rollback_capacity(32, 32, 128, 4).unwrap();
    let mut snap = World3dSnapshot::default();
    let mut replay = || {
        w.capture_snapshot(&mut snap);
        for _ in 0..3 {
            w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &Edit(modify))
                .unwrap();
        }
        w.restore_snapshot(&snap).unwrap();
    };
    for _ in 0..8 {
        replay();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..8 {
        replay();
    }
    let after = crate::ALLOC.counts();
    assert_eq!(before, after);
}
#[test]
fn unit_scales_match_unmodified_contacts_bit_for_bit() {
    crate::measure();
    for dynamic in [false, true] {
        let (mut normal, _, _, _, _) = platform(dynamic);
        let (mut hooked, _, _, _, _) = platform(dynamic);
        for _ in 0..12 {
            normal.step(DT).unwrap();
            hooked
                .step_with_hooks(
                    DT,
                    &baryx_3d::InlineScheduler,
                    &hook(|c| c.mass_scale = ContactMassScale3d::default()),
                )
                .unwrap();
            assert_eq!(digest(&normal), digest(&hooked));
        }
    }
}

#[test]
fn cell_materials_and_compound_child_coefficients_reach_the_hook() {
    crate::measure();
    for (surface, height) in [
        (
            Shape3d::HeightField(
                HeightField3d::try_new(2, 3, Vec3::splat(4.), vec![0.; 6], None, Some(vec![7, 11]))
                    .unwrap()
                    .into(),
            ),
            0.,
        ),
        (
            Shape3d::Voxels(
                VoxelGrid3d::try_new([2, 1, 1], Vec3::splat(4.), vec![3], Some(vec![7, 11]))
                    .unwrap()
                    .into(),
            ),
            4.,
        ),
    ] {
        let mut w = World3d::new();
        let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(ground, ShapeDesc3d::new(surface)).unwrap();
        w.register_material(
            11,
            PhysicsMaterial3d {
                friction: 0.25,
                restitution: 0.8,
                friction_rule: MaterialCombineMode::Min,
                ..Default::default()
            },
        )
        .unwrap();
        box_body(&mut w, Vec3::new(6., height + 0.5, 2.));
        let seen = Cell::new(false);
        w.step_with_hooks(
            DT,
            &baryx_3d::InlineScheduler,
            &hook(|c| {
                assert_eq!(c.subshape_materials, [11, 0]);
                assert_eq!(c.subshapes[..4], [[1, 0]; 4]);
                assert_eq!((c.friction, c.restitution), (0.25, 0.8));
                seen.set(true);
            }),
        )
        .unwrap();
        assert!(seen.get());
    }
    let mut w = World3d::new();
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut compound = MutableCompoundShape3d::new();
    for x in [-4., 4.] {
        let mut child = CompoundChild3d::new(
            Shape3d::Box(Box3d::try_new(Vec3::ONE).unwrap()),
            Transform3 {
                p: Vec3::X * x,
                ..Transform3::IDENTITY
            },
            1.,
        );
        child.friction = 0.25;
        child.restitution = 0.5;
        compound.add_child_desc(child).unwrap();
    }
    w.attach_mutable_compound(ground, &compound).unwrap();
    box_body(&mut w, Vec3::new(4., 1.5, 0.));
    let seen = Cell::new(false);
    w.step_with_hooks(
        DT,
        &baryx_3d::InlineScheduler,
        &hook(|c| {
            assert_eq!(c.subshapes, [[1, 0]; 4]);
            assert_eq!((c.friction, c.restitution), (0.5, 0.5));
            seen.set(true);
        }),
    )
    .unwrap();
    assert!(seen.get());
}
#[test]
fn mirrored_mesh_keeps_face_ownership_and_witness_order() {
    crate::measure();
    let source = mesh().with_triangle_materials(vec![7, 11]).unwrap();
    let scaled =
        ScaledShape3d::try_new(Shape3d::TriMesh(source.into()), Vec3::new(-1., 1., 1.)).unwrap();
    let Shape3d::TriMesh(m) = scaled.shape() else {
        panic!()
    };
    let mut patches = Vec::new();
    baryx_geom3d::manifold::collide_shape_trimesh_3d(
        &Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()),
        Transform3 {
            p: Vec3::new(-5., 0.5, 0.),
            ..Transform3::IDENTITY
        },
        m,
        Transform3::IDENTITY,
        0.01,
        SimdMode::Scalar4,
        &mut patches,
    );
    assert_eq!(patches.len(), 1);
    let patch = patches[0];
    assert_eq!(patch.subshape_materials, [0, 11]);
    assert_eq!(patch.point_count, 4);
    for p in patch.points() {
        assert_eq!((p.subshape_a, p.subshape_b), (0, 1));
    }
    let flipped = patch.flip();
    assert_eq!(flipped.subshape_materials, [11, 0]);
    for p in flipped.points() {
        assert_eq!((p.subshape_a, p.subshape_b), (1, 0));
    }
}
#[test]
fn invalid_edits_are_atomic_and_zero_response_is_finite() {
    crate::measure();
    let (mut w, _, b, sa, sb) = platform(false);
    let before = digest(&w);
    assert!(
        w.register_material(0, PhysicsMaterial3d::default())
            .is_err()
    );
    assert!(
        w.register_material(
            4,
            PhysicsMaterial3d {
                restitution: 1.1,
                ..Default::default()
            }
        )
        .is_err()
    );
    for n in [-1., f32::NAN, f32::INFINITY] {
        assert!(
            w.step_with_hooks(
                DT,
                &baryx_3d::InlineScheduler,
                &hook(|c| c.mass_scale.inv_inertia[1] = n)
            )
            .is_err()
        );
        assert_eq!(digest(&w), before);
    }
    w.step(DT).unwrap();
    w.step_with_hooks(
        DT,
        &baryx_3d::InlineScheduler,
        &hook(|c| {
            c.mass_scale.inv_mass = [0.; 2];
            c.mass_scale.inv_inertia = [0.; 2];
        }),
    )
    .unwrap();
    let impulse = w.contact_impulse(sa, sb, 0).unwrap();
    assert_eq!(impulse.load, 0.);
    assert!(w.body_velocity(b).unwrap().0.y < 0.);
}
#[test]
fn sensor_toggle_has_one_transition_per_pair() {
    crate::measure();
    let (mut w, _, _, sa, sb) = platform(false);
    let sensor = hook(|c| c.mode = ContactResponseMode::Sensor);
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &sensor)
        .unwrap();
    assert!(w.events().sensors[0].entered);
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &sensor)
        .unwrap();
    assert!(w.events().sensors.is_empty());
    w.step(DT).unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(!w.events().sensors[0].entered);
    assert!(w.contact_impulse(sa, sb, 0).is_some());
}

#[test]
fn legacy_conveyor_and_surface_field_add_in_generic_prepare() {
    crate::measure();
    let run = |speed: f32, linear: Vec3, angular: Vec3| {
        let (mut w, _, b, _, _) = platform(false);
        w.set_body_transform(b, Vec3::new(2., 0.5, 1.), Quat::IDENTITY)
            .unwrap();
        let belt = hook(|c| {
            c.tangent_velocity = speed;
            c.surface_motion = SurfaceMotion3d {
                linear,
                angular,
                reference_offset: Vec3::new(1., 0., 1.),
            };
            c.restitution = 0.05;
        });
        for _ in 0..22 {
            w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &belt)
                .unwrap();
        }
        w.body_velocity(b).unwrap().0
    };
    let legacy = run(0.5, Vec3::ZERO, Vec3::ZERO);
    assert!((legacy.length() - 0.5).abs() < 0.04);
    let additive = run(0.5, Vec3::Z * 0.6, Vec3::ZERO);
    assert!((additive - legacy - Vec3::Z * 0.6).length() < 0.04);
    let turning = run(0., Vec3::ZERO, Vec3::Y * 0.4);
    assert!(turning.z < -0.35 && turning.x.abs() < 0.1, "{turning:?}");
}

#[test]
fn scaled_off_center_load_controls_spin_and_warm_start() {
    crate::measure();
    let run = |scale: f32, inertia: f32| {
        let (mut w, _, b, sa, sb) = platform(false);
        let single = hook(|c| {
            c.disabled_points = 0b1110;
            c.mass_scale = ContactMassScale3d::new(1., scale, 1., inertia);
        });
        for _ in 0..3 {
            w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &single)
                .unwrap();
        }
        let load = w.contact_impulse(sa, sb, 0).unwrap().load;
        (load, w.body_velocity(b).unwrap().1)
    };
    let (base, locked) = run(1., 0.);
    let (heavy, still) = run(0.5, 0.);
    assert_eq!((locked, still), (Vec3::ZERO, Vec3::ZERO));
    assert!(
        base > 0. && (heavy / base - 2.).abs() < 0.01,
        "{base} {heavy}"
    );
    assert!(run(1., 1.).1.length() > 0.01);
}

#[test]
fn adjacent_materials_keep_independent_patch_edits() {
    crate::measure();
    let mut w = World3d::new();
    let floor = surface(&mut w);
    let (id, body) = box_body(&mut w, Vec3::Y * 0.5);
    let seen = Cell::new(0u8);
    let edit = hook(|c| {
        let index = usize::from(c.subshape_materials[0] == 11);
        for pair in &c.subshapes[..c.point_count as usize] {
            assert_eq!(pair[0], index as u32);
        }
        if index == 0 {
            c.mass_scale.inv_mass[1] = 0.;
            c.mass_scale.inv_inertia[1] = 0.;
        }
        seen.set(seen.get() | (1 << index));
    });
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &edit)
        .unwrap();
    assert_eq!(seen.get(), 3);
    assert_eq!(w.manifold_count(floor, body), 2);
    let loads = [0, 1].map(|i| w.contact_impulse(floor, body, i).unwrap().load);
    assert!(
        loads.contains(&0.) && loads.iter().any(|&v| v > 0.),
        "{loads:?}"
    );
    assert!(w.body_velocity(id).unwrap().0.is_finite());
}

#[cfg(feature = "articulation")]
#[test]
fn link_contact_downgrade_uses_the_same_sensor_table() {
    crate::measure();
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(ground, cube(Vec3::ONE)).unwrap();
    let base = Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::splat(0.2)));
    let tree = ArticulationTree::new(
        base,
        Transform3 {
            p: Vec3::Y * 1.4,
            ..Transform3::IDENTITY
        },
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(link, cube(Vec3::splat(0.5)))
        .unwrap();
    let sensor = hook(|c| c.mode = ContactResponseMode::Sensor);
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &sensor)
        .unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(w.events().sensors[0].entered);
    assert_eq!(
        w.articulation_link_velocity(link).unwrap().linear,
        Vec3::ZERO
    );
    w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &sensor)
        .unwrap();
    assert!(w.events().sensors.is_empty());
    w.step_with_hooks(
        DT,
        &baryx_3d::InlineScheduler,
        &hook(|c| c.mode = ContactResponseMode::Ignore),
    )
    .unwrap();
    assert_eq!(w.events().sensors.len(), 1);
    assert!(!w.events().sensors[0].entered);
}

#[test]
fn parallel_mesh_materials_match_ordered_edits_bit_for_bit() {
    crate::measure();
    let run = |ordered| {
        let mut w = World3d::new();
        surface(&mut w);
        // Exceed the 128-pair parallel merge grain with independent mesh contacts.
        let pool = ResidentThreadPool::new(4);
        for i in 0..256 {
            let x = (i % 16) as f32 * 2. - 15.;
            let z = (i / 16) as f32 * 2. - 15.;
            let (id, _) = box_body(&mut w, Vec3::new(x, 0.5, z));
            w.set_body_linear_velocity(id, Vec3::Z * 2.).unwrap();
        }
        let mut result = Vec::new();
        for _ in 0..8 {
            if ordered {
                w.step_with_hooks(DT, &InlineScheduler, &hook(|_| {}))
                    .unwrap();
            } else {
                w.step_with_scheduler(DT, &pool).unwrap();
            }
            result.push(digest(&w));
        }
        result
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn requested_mesh_patch_tracks_its_ordinal_after_veto() {
    crate::measure();
    struct Select {
        veto: bool,
        edits: Cell<usize>,
        report: Cell<Option<(usize, u32)>>,
    }
    impl PhysicsHooks3d for Select {
        fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
            let i = self.edits.get();
            self.edits.set(i + 1);
            c.report_solved = i == 1;
            if self.veto && i == 0 {
                c.mode = ContactResponseMode::Ignore;
            }
        }
        fn on_contact_solved(&self, p: ContactContext3d, j: ContactImpulse3d) {
            assert!(
                self.report
                    .replace(Some((p.patch, j.load.to_bits())))
                    .is_none()
            );
        }
    }
    for veto in [false, true] {
        let mut w = World3d::new();
        let floor = surface(&mut w);
        w.set_shape_contact_hooks(floor, true).unwrap();
        let (_, body) = box_body(&mut w, Vec3::Y * 0.5);
        let select = Select {
            veto,
            edits: Cell::new(0),
            report: Cell::new(None),
        };
        w.step_with_hooks(DT, &InlineScheduler, &select).unwrap();
        assert_eq!(select.edits.get(), 2);
        let i = usize::from(!veto);
        let j = w.contact_impulse(floor, body, i).unwrap();
        assert_eq!(select.report.get(), Some((i, j.load.to_bits())));
    }
}

#[test]
fn reserved_cross_generation_contact_churn_does_not_grow_either_event_buffer() {
    crate::measure();
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut fixtures = Vec::new();
    for i in 0..16 {
        let p = Vec3::X * (i as f32 * 3.);
        let floor = w.create_body(BodyDesc3d::static_at(p)).unwrap();
        let sh = w.attach_shape(floor, cube(Vec3::splat(0.5))).unwrap();
        box_body(&mut w, p + Vec3::Y);
        fixtures.push((floor, sh));
    }
    w.reserve_rollback_capacity(32, 32, 16, 2).unwrap();
    for _ in 0..6 {
        w.step(DT).unwrap();
    }
    // Warm the topology changes before measuring the first cross-generation peak.
    for (floor, sh) in &mut fixtures {
        w.detach_shape(*sh).unwrap();
        *sh = w.attach_shape(*floor, cube(Vec3::splat(0.5))).unwrap();
    }
    w.sync_queries().unwrap();
    for _ in 0..2 {
        let before = crate::ALLOC.counts();
        w.step(DT).unwrap();
        let after = crate::ALLOC.counts();
        assert_eq!(w.events().contacts.len(), 32);
        assert_eq!(before, after);
        for (floor, sh) in &mut fixtures {
            w.detach_shape(*sh).unwrap();
            *sh = w.attach_shape(*floor, cube(Vec3::splat(0.5))).unwrap();
        }
        w.sync_queries().unwrap();
    }
}
