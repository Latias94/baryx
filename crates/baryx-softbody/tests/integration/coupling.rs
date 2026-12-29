//! Dynamic, kinematic and pinned coupling checks.
use baryx_3d::*;
use baryx_foundation::math::{max_f32, min_f32};
use baryx_softbody::*;

const DT: f32 = 1. / 120.;

fn body(w: &mut World3d, desc: BodyDesc3d, half: f32, density: f32) -> BodyId {
    let id = w.create_body(desc).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(half)).unwrap()));
    shape.density = density;
    w.attach_shape(id, shape).unwrap();
    id
}

fn point(p: Vec3) -> SoftBodyController3d {
    let a = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO],
        vec![1.],
        vec![0.1],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    SoftBodyController3d::new(
        a,
        BodyPose3d::new(p, Quat::IDENTITY),
        SoftBodyConfig3d {
            damping: 0.,
            friction: 0.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap()
}

fn sweeping_face(height: f32, speeds: [f32; 3]) -> SoftBodyController3d {
    let asset = SoftBodyAsset3d::try_new(
        vec![-Vec3::X - Vec3::Z, Vec3::X - Vec3::Z, Vec3::Z],
        vec![1.; 3],
        vec![0.005; 3],
        vec![],
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 1, 2]])
    .unwrap();
    let mut soft = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::Y * height, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            aerodynamic_drag: 0.,
            aerodynamic_lift: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    for (vertex, speed) in speeds.into_iter().enumerate() {
        soft.apply_particle_impulse(vertex, Vec3::Y * speed)
            .unwrap();
    }
    soft
}

#[test]
fn folding_face_hits_thin_static_box_with_zero_centroid_velocity() {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let id = world
        .create_body(BodyDesc3d::static_at(Vec3::Z * 0.45))
        .unwrap();
    world
        .attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.09, 0.01, 0.08)).unwrap(),
            )),
        )
        .unwrap();
    let mut cloth = sweeping_face(0.12, [20., 20., -40.]);
    cloth.step(&mut world, DT).unwrap();
    let [contact] = cloth.manifold().particle_contacts() else {
        panic!(
            "Expected a face hit between vertices, got {:?}",
            cloth.manifold()
        );
    };
    assert_eq!(contact.body, id);
    assert!(contact.impulse.y > 0. && contact.penetration > 0.);
    let vertices = cloth.particle_positions();
    let at_box = (vertices[0].y + vertices[1].y) * 0.1375 + vertices[2].y * 0.725;
    assert!(at_box >= 0., "face crossed the box: {at_box}");
}

#[test]
fn fast_face_wakes_sleeping_rigid_and_transfers_momentum() {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let id = body(
        &mut world,
        BodyDesc3d::dynamic_at(Vec3::ZERO),
        0.04,
        1. / 0.08f32.powi(3),
    );
    world.set_body_sleeping(id, true).unwrap();
    assert_eq!(world.is_body_awake(id), Some(false));
    let mut mesh = sweeping_face(0.15, [-42.; 3]);
    mesh.step(&mut world, DT).unwrap();
    assert_eq!(world.is_body_awake(id), Some(true));
    let reaction = world.body_velocity(id).unwrap().0.y;
    assert!(reaction < -1., "{reaction}");
    let momentum = mesh.particle_velocities().iter().map(|v| v.y).sum::<f32>();
    assert!(
        (momentum + reaction + 126.).abs() < 0.01,
        "{momentum} {reaction}"
    );
    assert_eq!(mesh.manifold().particle_contacts()[0].body, id);
}

#[derive(Default)]
struct ContactObserver {
    validated: usize,
    added: usize,
}

impl SoftBodyContactListener for ContactObserver {
    fn on_validate(&mut self, _: BodyId, _: ShapeId, _: &mut SoftBodyContactSettings) -> bool {
        self.validated += 1;
        true
    }

    fn on_contact_added(&mut self, manifold: &SoftBodyManifold3d) {
        assert!(!manifold.is_empty());
        self.added += 1;
    }
}

#[test]
fn restoring_particle_state_clears_transient_contacts() {
    let mut world = World3d::new();
    body(&mut world, BodyDesc3d::static_at(Vec3::ZERO), 0.5, 1.);
    let mut soft = point(Vec3::Y * 0.55);
    let mut payload = Vec::new();
    soft.capture_state(&mut payload);
    let mut observer = ContactObserver::default();
    soft.step_with_listener(&mut world, DT, &InlineScheduler, &mut observer)
        .unwrap();
    assert_eq!(observer.added, 1);
    assert!(!soft.manifold().is_empty());
    soft.restore_state(&payload).unwrap();
    assert!(soft.manifold().is_empty());
}

#[derive(Clone)]
struct RejectHostStep([BodyId; 1]);

impl UserConstraint for RejectHostStep {
    fn bodies(&self) -> &[BodyId] {
        &self.0
    }

    fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
        ctx.rows_mut()[0].impulse = f32::NAN;
    }
}

impl UserConstraint3d for RejectHostStep {
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::X, Vec3::ZERO)
    }

    fn encode_deterministic(
        &self,
        _: &mut baryx_foundation::hash::CanonicalHasher,
    ) -> Result<(), PhysicsError> {
        Ok(())
    }
}

#[test]
fn host_step_failure_discards_manifold_and_suppresses_added_callback() {
    let mut world = World3d::new();
    body(&mut world, BodyDesc3d::static_at(Vec3::ZERO), 0.5, 1.);
    let mut soft = point(Vec3::Y * 0.55);
    let mut observer = ContactObserver::default();
    soft.step_with_listener(&mut world, DT, &InlineScheduler, &mut observer)
        .unwrap();
    assert_eq!(observer.added, 1);
    assert!(!soft.manifold().is_empty());
    soft.apply_particle_impulse(0, -Vec3::Y * 10.).unwrap();
    let failing_body = body(&mut world, BodyDesc3d::dynamic_at(Vec3::X * 10.), 0.5, 1.);
    let failure = world
        .register_user_constraint(RejectHostStep([failing_body]))
        .unwrap();
    let before = world.step_index();
    let validated = observer.validated;
    assert!(
        soft.step_with_listener(&mut world, DT, &InlineScheduler, &mut observer)
            .is_err()
    );
    assert!(observer.validated > validated);
    assert_eq!(world.step_index(), before);
    assert_eq!(observer.added, 1);
    assert!(soft.manifold().is_empty());
    world.remove_user_constraint(failure).unwrap();
    soft.step_with_listener(&mut world, DT, &InlineScheduler, &mut observer)
        .unwrap();
    assert_eq!(observer.added, 2);
}

#[test]
fn off_center_contact_conserves_linear_and_angular_momentum() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut b = BodyDesc3d::dynamic_at(Vec3::ZERO);
    b.linear_velocity = Vec3::X;
    let id = body(&mut w, b, 0.5, 1.);
    let mut s = point(Vec3::new(0.6, 0.25, 0.));
    s.step(&mut w, DT).unwrap();
    let (v, omega) = w.body_velocity(id).unwrap();
    let u = s.particle_velocities()[0];
    let linear = (v + u - Vec3::X).length();
    let angular = (omega.z / 6. - 0.25 * u.x).abs();
    println!("linear error={linear}, angular error={angular}, particle={u:?}");
    assert!(u.x > 0.1 && v.x < 0.9 && omega.z > 0.1);
    assert!(linear < 2e-5 && angular < 2e-5);
}

#[test]
fn pending_kinematic_target_pushes_particle() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let id = body(&mut w, BodyDesc3d::kinematic_at(Vec3::ZERO), 0.5, 1.);
    let mut s = point(Vec3::X * 0.62);
    w.set_kinematic_target(id, Vec3::X * 0.05, Quat::IDENTITY)
        .unwrap();
    s.step(&mut w, DT).unwrap();
    assert!((s.particle_positions()[0].x - 0.65).abs() < 1e-4);
}

#[test]
fn pinned_trampoline_catches_and_returns_load() {
    for sphere in [false, true] {
        let mut w = World3d::new();
        let desc = BodyDesc3d::dynamic_at(Vec3::Y * 0.75);
        let id = if sphere {
            let id = w.create_body(desc).unwrap();
            let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.21).unwrap()));
            shape.density = 5.;
            w.attach_shape(id, shape).unwrap();
            id
        } else {
            body(&mut w, desc, 0.16, 6.)
        };
        // Signed dihedral bend compliance has SI units rad^2/(N*m) ~= isometric_m_per_N / spacing^2.
        let a = SoftBodyAsset3d::cloth_grid(11, 11, 0.14, 0.012, 0.00001, 0.05).unwrap();
        let pose = BodyPose3d::new(
            Vec3::new(-0.7, 0., 0.7),
            Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
        );
        let mut s = SoftBodyController3d::new(
            a,
            pose,
            SoftBodyConfig3d {
                gravity_scale: 0.,
                iterations: 4,
                restitution: 0.15,
                ..Default::default()
            },
        )
        .unwrap();
        let start = s.particle_positions().to_vec();
        for (i, &p) in start.iter().enumerate() {
            if i % 11 == 0 || i % 11 == 10 || i >= 110 {
                s.set_particle_pin(i, p).unwrap();
            }
        }
        let (mut low, mut down, mut up, mut deflect, mut rebound) = (1f32, 0f32, 0f32, 0f32, 0f32);
        for _ in 0..100 {
            s.step(&mut w, DT).unwrap();
            low = min_f32(low, w.body_transform(id).unwrap().p.y);
            let v = w.body_velocity(id).unwrap().0.y;
            down = min_f32(down, v);
            up = max_f32(up, v);
            deflect = min_f32(deflect, s.particle_positions()[60].y);
            rebound = max_f32(rebound, s.particle_velocities()[60].y);
        }
        println!(
            "sphere={sphere}, min y={low}, vy={down}..{up}, deflection={deflect}, cloth rebound={rebound}"
        );
        assert!(down < -2. && up > 0.1 && low > -0.2 && deflect < -0.02 && rebound > 0.1);
    }
}

#[test]
fn cloth_corner_supports_a_swinging_box() {
    let mut w = World3d::new();
    let p = Vec3::new(0.1, -0.6, 0.);
    let mut desc = BodyDesc3d::dynamic_at(p);
    desc.linear_velocity = Vec3::Z * 1.5;
    let id = body(&mut w, desc, 0.035, 300.);
    let a = SoftBodyAsset3d::cloth_grid(2, 7, 0.1, 0.01, 0., 0.005).unwrap();
    let mut s = SoftBodyController3d::new(
        a,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            iterations: 5,
            ..Default::default()
        },
    )
    .unwrap();
    s.attach_particle_to_body(13, id, Vec3::ZERO).unwrap();
    let (mut forward, mut back, mut gap) = (0f32, 0f32, 0f32);
    for _ in 0..140 {
        s.step(&mut w, DT).unwrap();
        let pos = w.body_transform(id).unwrap().p;
        let x = s.particle_positions()[13];
        forward = max_f32(forward, x.z);
        back = min_f32(back, x.z);
        gap = max_f32(gap, (x - pos).length());
        assert!(pos.y > -0.8);
    }
    println!("swing={back}..{forward}, gap={gap}");
    assert!(forward > 0.05 && back < -0.01 && gap < 0.01);
}

#[test]
fn rotating_kinematic_pin_reaches_the_prescribed_anchor() {
    let mut w = World3d::new();
    let id = body(&mut w, BodyDesc3d::kinematic_at(Vec3::ZERO), 0.1, 1.);
    let mut s = point(Vec3::X);
    s.attach_particle_to_body(0, id, Vec3::X).unwrap();
    let q = Quat::from_axis_angle(Vec3::Z, 1.3);
    w.set_kinematic_target(id, Vec3::Y, q).unwrap();
    s.step(&mut w, DT).unwrap();
    assert!((s.particle_positions()[0] - Vec3::Y - q.rotate(Vec3::X)).length() < 1e-5);
}

#[test]
fn moving_box_pushes_a_hanging_sheet() {
    for dynamic in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let start = Vec3::new(0.3, -0.35, -0.25);
        let mut desc = if dynamic {
            BodyDesc3d::dynamic_at(start)
        } else {
            BodyDesc3d::kinematic_at(start)
        };
        if dynamic {
            desc.linear_velocity = Vec3::Z * 1.2;
        }
        let id = body(&mut w, desc, 0.1, 500.);
        let asset = SoftBodyAsset3d::cloth_grid(7, 8, 0.1, 0.015, 1e-5, 0.004).unwrap();
        let mut s = SoftBodyController3d::new(
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            Default::default(),
        )
        .unwrap();
        for tick in 1..=22 {
            if !dynamic {
                w.set_kinematic_target(id, start + Vec3::Z * (0.01 * tick as f32), Quat::IDENTITY)
                    .unwrap();
            }
            s.step(&mut w, DT).unwrap();
            let front = w.body_transform(id).unwrap().p.z + 0.1;
            let center = s.particle_positions()[31];
            assert!(
                center.z >= front + 0.035,
                "{dynamic}, {tick}, {center:?}, {front}"
            );
        }
        assert!(s.particle_positions()[31].z > 0.07);
        if dynamic {
            assert!(w.body_velocity(id).unwrap().0.z < 1.19);
        }
    }
}

#[test]
fn shared_free_fall_has_no_lateral_spurious_impulse() {
    let mut w = World3d::new();
    w.set_gravity(-Vec3::Y * 10.).unwrap();
    let body_id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
    shape.density = 1.;
    w.attach_shape(body_id, shape).unwrap();
    let mut s = point(Vec3::Y * 0.6);
    s.step_with_scheduler(&mut w, DT, &InlineScheduler).unwrap();
    let body_velocity = w.body_velocity(body_id).unwrap().0;
    assert!(body_velocity.x.abs() < 1e-4);
    assert!(s.particle_positions()[0].x.abs() < 1e-6);
}

#[test]
fn rotating_kinematic_bar_is_included_in_coupling_reach() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let body_id = w.create_body(BodyDesc3d::kinematic_at(Vec3::ZERO)).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(2., 0.1, 0.5)).unwrap(),
    ));
    shape.density = 1.;
    w.attach_shape(body_id, shape).unwrap();
    let mut s = point(Vec3::new(1., 0.2, 0.));
    w.set_kinematic_target(body_id, Vec3::ZERO, Quat::from_axis_angle(Vec3::Z, 0.1))
        .unwrap();
    s.step(&mut w, DT).unwrap();
    assert!(s.particle_positions()[0].y > 0.2);
}

#[test]
fn quarter_gravity_hair_floats_in_zero_g_area() {
    let mut w = World3d::new();
    w.set_gravity(-Vec3::Y * 9.81).unwrap();
    let mut strand = HairStrandDesc3d::new(vec![Vec3::ZERO, Vec3::X * 0.1, Vec3::X * 0.2], 1.);
    strand.pin_root = false;
    strand.material.gravity_factor = StrandGradient3d::constant(0.25);
    strand.material.gravity_preload_factor = 0.;
    let asset = SoftBodyAsset3d::hair_strands(&[strand]).unwrap();
    let mut c = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            damping: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    let mut areas = PhysicsAreaSystem3d::new();
    areas
        .add_area(PhysicsAreaDesc3d {
            gravity: AreaGravityMode3d::Override(Vec3::ZERO),
            ..Default::default()
        })
        .unwrap();
    c.apply_area_fields(&w.sync_queries().unwrap(), &areas, DT)
        .unwrap();
    c.step(&mut w, DT).unwrap();
    assert!(
        c.particle_velocity(1).unwrap().y.abs() < 0.001,
        "{:?}",
        c.particle_velocity(1)
    );
}

#[test]
fn area_force_is_shared_by_a_hundred_cloth_particles() {
    let mut w = World3d::new();
    let mut areas = PhysicsAreaSystem3d::new();
    areas
        .add_area(PhysicsAreaDesc3d {
            linear_force: Vec3::X * 10.,
            ..Default::default()
        })
        .unwrap();
    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(10, 10, 0.05, 2., 0., 0., 0., Some(&[])).unwrap();
    let mut c = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        Default::default(),
    )
    .unwrap();
    assert_eq!(
        c.apply_area_fields(&w.sync_queries().unwrap(), &areas, DT)
            .unwrap(),
        100
    );
    for i in 0..100 {
        assert!((c.particle_velocity(i).unwrap().x / DT - 10. / 200.).abs() < 1e-6);
    }
}

#[test]
fn tick_zero_buoyancy_uses_host_gravity() {
    for g in [-2., 0., 2.] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::Y * g).unwrap();
        let mut c = point(Vec3::ZERO);
        let surface = BuoyancySurface3d::try_new(Vec3::Y, Vec3::Y, 1000.).unwrap();
        c.apply_buoyancy(&w.sync_queries().unwrap(), &surface, DT)
            .unwrap();
        let expected = -g * DT * 4. * std::f32::consts::PI / 3.;
        assert!((c.particle_velocity(0).unwrap().y - expected).abs() < 1e-5);
    }
}

fn face_impact(blade: bool) -> (f32, f32) {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(3, 3, 1., 10., 0., 0., 0., Some(&[])).unwrap();
    let mut c = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(-Vec3::X + Vec3::Y, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            collision_margin: 0.,
            rigid_sweep_speed: 200.,
            ..Default::default()
        },
    )
    .unwrap();
    let (p, v, shape) = if blade {
        (
            Vec3::new(0.25, 0.5, 0.3),
            3.,
            Shape3d::Box(Box3d::try_new(Vec3::new(0.15, 0.15, 0.04)).unwrap()),
        )
    } else {
        (
            Vec3::new(0.006, 0.004, -0.12),
            120.,
            Shape3d::Sphere(Sphere3d::try_new(0.08).unwrap()),
        )
    };
    let mut b = BodyDesc3d::dynamic_at(p);
    b.linear_velocity = Vec3::Z * v;
    let id = w.create_body(b).unwrap();
    let mut desc = ShapeDesc3d::new(shape);
    desc.density = 10.;
    if blade {
        desc.local_transform.p = -Vec3::Z * 0.32;
    }
    w.attach_shape(id, desc).unwrap();
    c.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
    assert_eq!(w.body_transform(id).unwrap().p, p);
    w.step(DT).unwrap();
    let z = w.body_transform(id).unwrap().p.z - if blade { 0.32 } else { 0. };
    (z, w.body_velocity(id).unwrap().0.z)
}

#[test]
fn valence_six_vertex_stops_sphere_without_repeated_pullback() {
    let (z, v) = face_impact(false);
    assert!(
        v.abs() < 2. && (-0.16..=-0.07).contains(&z),
        "z={z}, speed={v}"
    );
}

#[test]
fn initially_overlapping_offset_blade_separates_on_shape_side() {
    let (z, v) = face_impact(true);
    assert!((-0.021..0.).contains(&z) && v < 2., "z={z}, speed={v}");
}

#[test]
fn falling_cloth_exchanges_link_impulse_and_replays_exactly() {
    use baryx_core::RollbackParticipant;
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(20., Vec3::ZERO, Vec3::splat(10.))),
        Transform3::IDENTITY,
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(
        link,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(2., 0.1, 2.)).unwrap(),
        )),
    )
    .unwrap();
    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(3, 3, 0.1, 1., 0., 0., 0., Some(&[])).unwrap();
    let mut c = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(
            Vec3::new(-0.1, 0.145, 0.1),
            Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
        ),
        Default::default(),
    )
    .unwrap();
    for i in 0..9 {
        c.apply_particle_impulse(i, -Vec3::Y * 4.).unwrap();
    }
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut bytes = Vec::new();
    c.capture_state(&mut bytes);
    let run = |w: &mut World3d, c: &mut SoftBodyController3d| {
        let mut contacts = 0;
        for _ in 0..5 {
            c.step(w, DT).unwrap();
            contacts += c.manifold().len();
            let top = w.articulation_link_pose(link).unwrap().p.y + 0.1;
            assert!(c.particle_positions().iter().all(|p| p.y >= top - 0.005));
        }
        assert!(contacts > 0);
        assert!(w.articulation_link_velocity(link).unwrap().linear.y < -0.1);
        (
            c.state_digest(),
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };
    let expected = run(&mut w, &mut c);
    w.restore_snapshot(&snapshot).unwrap();
    c.restore_state(&bytes).unwrap();
    assert_eq!(expected, run(&mut w, &mut c));
}

#[cfg(feature = "f64-world")]
#[test]
fn moving_face_hits_stationary_link_between_vertices_at_large_origin() {
    let origin = DVec3::new(50_000.111, -50_000.225, 50_000.321);
    let mut w = World3dF64::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(2., Vec3::ZERO, Vec3::ONE)),
        Transform3::IDENTITY,
    )
    .unwrap();
    let id = w.create_articulation_at(tree.clone(), origin).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(
        link,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.05).unwrap())),
    )
    .unwrap();
    let mut saved = tree;
    w.save_articulation_state(id, &mut saved).unwrap();
    w.restore_articulation_state(id, &saved, true, 1.).unwrap();
    assert_eq!(w.is_articulation_sleeping(id), Some(true));
    let a = SoftBodyAsset3d::try_new(
        vec![-Vec3::X - Vec3::Y, Vec3::X - Vec3::Y, Vec3::Y],
        vec![1.; 3],
        vec![0.01; 3],
        vec![],
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 1, 2]])
    .unwrap();
    let mut c = SoftBodyController3d::new(
        a,
        BodyPose3d::new(origin.offset(-Vec3::Z * 0.1), Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            aerodynamic_drag: 0.,
            aerodynamic_lift: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    for i in 0..3 {
        c.apply_particle_impulse(i, Vec3::Z * 30.).unwrap();
    }
    c.step(&mut w, DT).unwrap();
    assert!(!c.manifold().is_empty());
    assert_eq!(w.is_articulation_sleeping(id), Some(false));
    let v = w.articulation_link_velocity(link).unwrap().linear.z;
    assert!(v > 0.);
    let momentum: f32 = c.particle_velocities().iter().map(|v| v.z).sum();
    assert!(
        (momentum + 2. * v - 90.).abs() < 1e-3,
        "momentum={momentum} v={v} hits={:?}",
        c.manifold().particle_contacts()
    );
}

fn sliding_platform(w: &mut World3d) -> ArticulationId {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    for index in 0..3 {
        let joint = if index == 0 {
            ArticulationJoint::Prismatic {
                axis: Vec3::Y,
                limits: None,
                drive: None,
            }
        } else {
            ArticulationJoint::Fixed
        };
        tree.add_link(
            index,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(if index == 0 { 0.5 } else { 0.25 }, Vec3::ZERO, Vec3::ONE),
            joint,
            JointState::default(),
        )
        .unwrap();
    }
    let tree = w.create_articulation(tree).unwrap();
    for (i, x) in [-1., 0., 1.].into_iter().enumerate() {
        let link = w.articulation_link(tree, i + 1).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.4, 0.1, 0.4)).unwrap(),
        ));
        shape.local_transform.p = Vec3::new(x, -0.1, 0.);
        w.attach_articulation_shape(link, shape).unwrap();
    }
    tree
}

#[test]
fn inelastic_contacts_on_welded_links_cannot_create_kinetic_energy() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let tree = sliding_platform(&mut w);
    let asset = SoftBodyAsset3d::try_new(
        vec![-Vec3::X, Vec3::ZERO, Vec3::X],
        vec![0.1; 3],
        vec![0.1; 3],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut soft = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::Y * 0.1, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            friction: 0.,
            restitution: 0.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    for i in 0..3 {
        soft.apply_particle_impulse(i, -Vec3::Y * 10.).unwrap();
    }
    let particle_energy = |soft: &mut SoftBodyController3d| {
        soft.particle_velocities()
            .iter()
            .map(|v| 5. * v.length_squared())
            .sum::<f32>()
    };
    assert_eq!(particle_energy(&mut soft), 15.);
    soft.step(&mut w, DT).unwrap();
    assert_eq!(soft.manifold().len(), 3);
    for contact in soft.manifold().particle_contacts() {
        let link = w.articulation_shape(contact.shape).unwrap().0;
        assert_eq!(
            link,
            w.articulation_link(tree, contact.particle + 1).unwrap()
        );
    }
    let link = w.articulation_link(tree, 1).unwrap();
    let speed = w.articulation_link_velocity(link).unwrap().linear.y;
    let energy = 0.5 * speed * speed + particle_energy(&mut soft);
    assert!(speed < -0.9 && energy <= 15., "{speed}, {energy} J");
}

fn floating_contact(w: &mut World3d, sleep: bool) -> (ArticulationLinkId, SoftBodyController3d) {
    let mut tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE)),
        Transform3::IDENTITY,
    )
    .unwrap();
    let id = w.create_articulation(tree.clone()).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(
        link,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap())),
    )
    .unwrap();
    if sleep {
        w.save_articulation_state(id, &mut tree).unwrap();
        w.restore_articulation_state(id, &tree, true, 1.).unwrap();
    }
    (link, point(Vec3::Y * 0.19999))
}

#[test]
fn floating_root_and_particle_share_free_fall() {
    let mut w = World3d::new();
    w.set_gravity(-Vec3::Y * 9.81).unwrap();
    let (link, mut soft) = floating_contact(&mut w, false);
    soft.step(&mut w, DT).unwrap();
    assert!(!soft.manifold().is_empty());
    assert_eq!(soft.manifold().particle_contacts()[0].impulse, Vec3::ZERO);
    for v in [
        soft.particle_velocity(0).unwrap(),
        w.articulation_link_velocity(link).unwrap().linear,
    ] {
        assert!((v.y + 9.81 * DT).abs() < 1e-6, "{v:?}");
    }
}

#[test]
fn light_particle_load_preserves_articulation_sleep() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let (link, mut soft) = floating_contact(&mut w, true);
    soft.apply_particle_impulse(0, -Vec3::Y * 0.01).unwrap();
    soft.step(&mut w, DT).unwrap();
    assert!(soft.manifold().particle_contacts()[0].impulse.y > 0.);
    assert_eq!(w.is_articulation_sleeping(link.articulation()), Some(true));
    assert_eq!(
        w.articulation_link_velocity(link).unwrap().linear,
        Vec3::ZERO
    );
}

#[test]
fn rotating_offset_sphere_sweeps_the_mass_center_arc() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::X)).unwrap();
    w.attach_shape(
        id,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.025).unwrap())),
    )
    .unwrap();
    w.set_body_mass_properties(id, 1., -Vec3::X, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    w.set_body_angular_velocity(id, Vec3::Z * (std::f32::consts::FRAC_PI_3 / DT))
        .unwrap();
    let mut soft = arc_triangle();
    soft.step(&mut w, DT).unwrap();
    assert!(
        soft.manifold()
            .particle_contacts()
            .iter()
            .any(|hit| hit.body == id && hit.impulse.length() > 0.)
    );
}

fn arc_triangle() -> SoftBodyController3d {
    let radial = Vec3::new(0.8660254, 0.5, 0.);
    let asset = SoftBodyAsset3d::try_new(
        vec![
            -radial * 0.06 - Vec3::Z * 0.05,
            radial * 0.06 - Vec3::Z * 0.05,
            Vec3::Z * 0.06,
        ],
        vec![1.; 3],
        vec![0.001; 3],
        vec![],
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 1, 2]])
    .unwrap();
    SoftBodyController3d::new(
        asset,
        BodyPose3d::new(radial, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn eccentric_floating_link_sweeps_the_cloth_at_thirty_degrees() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let pose = Transform3 {
        p: Vec3::X,
        q: Quat::IDENTITY,
    };
    let mut tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(1., -Vec3::X, Vec3::ONE)),
        pose,
    )
    .unwrap();
    let omega = std::f32::consts::FRAC_PI_3 / DT;
    tree.set_base_state(
        pose,
        SpatialVec6 {
            linear: Vec3::Y * omega,
            angular: Vec3::Z * omega,
        },
    )
    .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let link = w.articulation_link(id, 0).unwrap();
    w.attach_articulation_shape(
        link,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.025).unwrap())),
    )
    .unwrap();
    let mut soft = arc_triangle();
    soft.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
    assert!(soft.manifold().particle_contacts().iter().any(|hit| {
        w.articulation_shape(hit.shape).unwrap().0 == link && hit.impulse.length() > 0.
    }));
    assert!(w.articulation_link_velocity(link).unwrap().angular.z < omega);
}

#[test]
fn free_slider_and_particle_share_gravity_until_compensated() {
    for compensation in [0., 0.5, 1.] {
        let mut w = World3d::new();
        w.set_gravity(-Vec3::Y * 10.).unwrap();
        let tree = sliding_platform(&mut w);
        w.set_articulation_gravity_compensation(tree, compensation)
            .unwrap();
        // Only the middle link is cached. All three masses ride the same free axis.
        let mut soft = point(Vec3::Y * 0.09999);
        soft.prepare_step(&mut w, 0.01, &InlineScheduler).unwrap();
        assert!(!soft.manifold().is_empty());
        let v = w
            .articulation_link_velocity(w.articulation_link(tree, 1).unwrap())
            .unwrap();
        assert!((v.linear.y + 0.05 * compensation).abs() < 1e-5, "{v:?}");
        if compensation == 0. {
            assert!(
                soft.manifold()
                    .particle_contacts()
                    .iter()
                    .all(|hit| hit.impulse.length() < 1e-6)
            );
        }
    }
}

#[test]
fn gravity_prediction_leaves_numerical_quarantine_to_the_host() {
    let mut w = World3d::new();
    w.set_gravity(-Vec3::Y * 10.).unwrap();
    let tree = sliding_platform(&mut w);
    let link = w.articulation_link(tree, 1).unwrap();
    w.set_articulation_link_external_wrench(
        link,
        SpatialVec6 {
            linear: -Vec3::Y * 1e24,
            angular: Vec3::ZERO,
        },
    )
    .unwrap();
    let mut soft = point(Vec3::Y * 0.09999);
    soft.step(&mut w, DT).unwrap();
    assert_eq!(w.events().quarantined.len(), 1);
    soft.step(&mut w, DT).unwrap();
    assert!(soft.manifold().is_empty());
}

#[test]
fn falling_cloth_skips_a_quarantined_link_across_ticks() {
    let mut w = World3d::new();
    let (link, _) = floating_contact(&mut w, false);
    w.set_articulation_link_external_wrench(
        link,
        SpatialVec6 {
            linear: Vec3::Y * 1e24,
            angular: Vec3::ZERO,
        },
    )
    .unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.events().quarantined.len(), 1);
    let asset =
        SoftBodyAsset3d::cloth_grid_with_options(3, 3, 0.05, 1., 0., 0., 0., Some(&[])).unwrap();
    let mut cloth = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(
            Vec3::new(-0.05, 0.105, 0.05),
            Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
        ),
        Default::default(),
    )
    .unwrap();
    for _ in 0..8 {
        cloth.step(&mut w, DT).unwrap();
        assert!(cloth.manifold().is_empty());
    }
    assert!(cloth.particle_positions().iter().all(|p| p.y < 0.1));
}

#[test]
fn off_pivot_tip_speed_wakes_a_slow_hinge() {
    check_hinge_wake(4., false);
}

#[test]
fn slow_hinge_wakes_when_an_uncached_child_moves_fast() {
    check_hinge_wake(0.25, true);
}

fn check_hinge_wake(arm: f32, child: bool) {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE),
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: None,
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    if child {
        tree.add_link(
            1,
            Transform3 {
                p: Vec3::X * 4.,
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(0.01, Vec3::ZERO, Vec3::splat(0.01)),
            ArticulationJoint::Fixed,
            JointState::default(),
        )
        .unwrap();
    }
    let id = w.create_articulation(tree.clone()).unwrap();
    let link = w.articulation_link(id, 1).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.1)).unwrap()));
    shape.local_transform.p = Vec3::X * arm;
    w.attach_articulation_shape(link, shape).unwrap();
    w.restore_articulation_state(id, &tree, true, 1.).unwrap();
    let mut soft = point(Vec3::new(arm, 0.19999, 0.));
    soft.apply_particle_impulse(0, -Vec3::Y * 0.1).unwrap();
    soft.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
    assert_eq!(w.is_articulation_sleeping(id), Some(false));
    let twist = w.articulation_link_velocity(link).unwrap();
    assert!(twist.angular.length() < w.config().sleep_angular_threshold);
    assert!(twist.angular.length() * 4. > w.config().sleep_linear_threshold);
    if child {
        assert!(twist.angular.length() * arm < w.config().sleep_linear_threshold);
    }
}

#[test]
fn eccentric_hinge_preserves_passivity_at_opposite_contact_arms() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    // Izz = 2 * 0.25 + 0.125 * 2^2 = 1 about the hinge.
    let body = LinkBody::from_diagonal(0.125, Vec3::ZERO, Vec3::splat(0.25));
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: None,
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    tree.add_link(
        1,
        Transform3 {
            p: Vec3::X * 2.,
            q: Quat::IDENTITY,
        },
        body,
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    let tree = w.create_articulation(tree).unwrap();
    let points = [-0.5, 0.5].map(|z| Vec3::new(1., 0., z));
    for (i, p) in points.into_iter().enumerate() {
        let link = w.articulation_link(tree, i + 1).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.4, 0.1, 0.4)).unwrap(),
        ));
        shape.local_transform.p = p - w.articulation_link_pose(link).unwrap().p - Vec3::Y * 0.1;
        shape.friction = 0.;
        shape.restitution = 0.;
        w.attach_articulation_shape(link, shape).unwrap();
    }
    let asset = SoftBodyAsset3d::try_new(
        points.into(),
        vec![0.1; 2],
        vec![0.1; 2],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut soft = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::Y * 0.1, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            friction: 0.,
            restitution: 0.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    for i in 0..2 {
        soft.apply_particle_impulse(i, -Vec3::Y * 10.).unwrap();
    }
    let particle_energy = |soft: &mut SoftBodyController3d| {
        soft.particle_velocities()
            .iter()
            .map(|v| 5. * v.length_squared())
            .sum::<f32>()
    };
    assert_eq!(particle_energy(&mut soft), 10.);
    soft.step(&mut w, DT).unwrap();
    assert_eq!(soft.manifold().len(), 2);
    let omega = w
        .articulation_link_velocity(w.articulation_link(tree, 1).unwrap())
        .unwrap()
        .angular
        .z;
    let energy = particle_energy(&mut soft) + 0.5 * omega * omega;
    assert!(omega < -0.9 && energy <= 10. + 1e-5, "{omega}, {energy} J");
}

#[test]
fn spinning_sphere_transfers_a_shallow_face_impact_between_vertices() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let id = w
        .create_body(BodyDesc3d::kinematic_at(Vec3::Y * 1.001))
        .unwrap();
    w.attach_shape(
        id,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(1.).unwrap())),
    )
    .unwrap();
    w.set_kinematic_target(
        id,
        Vec3::Y * 0.999,
        Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2),
    )
    .unwrap();
    let asset = SoftBodyAsset3d::try_new(
        vec![
            Vec3::new(-5., 0., -5.),
            Vec3::new(5., 0., -5.),
            Vec3::Z * 5.,
        ],
        vec![1.; 3],
        vec![0.005; 3],
        vec![],
        vec![],
        vec![],
    )
    .unwrap()
    .with_faces(vec![[0, 1, 2]])
    .unwrap();
    let mut cloth = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    cloth.step(&mut w, DT).unwrap();
    let [hit] = cloth.manifold().particle_contacts() else {
        panic!("{:?}", cloth.manifold())
    };
    assert_eq!(hit.body, id);
    assert!(hit.impulse.y < 0. && hit.penetration > 0., "{hit:?}");
    assert!(cloth.particle_velocities().iter().all(|v| v.y < 0.));
}

#[test]
fn rotating_hinge_sweeps_offset_sphere_center_through_face() {
    for com in [Vec3::ZERO, Vec3::X * 0.75] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        let omega = std::f32::consts::FRAC_PI_3 / DT;
        tree.add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1., com, Vec3::ONE),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState {
                velocity: Vec3::X * omega,
                ..Default::default()
            },
        )
        .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(id, 1).unwrap();
        w.attach_articulation_shape(
            link,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d {
                center: Vec3::X,
                radius: 0.025,
            })),
        )
        .unwrap();
        let mut cloth = arc_triangle();
        cloth.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
        assert!(
            cloth
                .manifold()
                .particle_contacts()
                .iter()
                .any(|c| c.impulse.length() > 0.)
        );
        assert!(w.articulation_link_velocity(link).unwrap().angular.z < omega);
    }
}

#[test]
fn hinge_stop_and_post_impact_friction_cannot_add_energy() {
    for limits in [Some((0., 1.)), None] {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
        tree.add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
        let id = w.create_articulation(tree).unwrap();
        let link = w.articulation_link(id, 1).unwrap();
        let mut deck = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.5, 0.1, 0.5)).unwrap(),
        ));
        deck.local_transform.p = Vec3::new(1., 0.9, 0.);
        deck.restitution = 1.;
        deck.friction = 1.;
        w.attach_articulation_shape(link, deck).unwrap();
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO],
            vec![1.],
            vec![0.1],
            vec![],
            vec![],
            vec![],
        )
        .unwrap();
        let mut soft = SoftBodyController3d::new(
            asset,
            BodyPose3d::new(Vec3::new(1., 1.1, 0.), Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 1,
                damping: 0.,
                friction: 1.,
                restitution: 1.,
                collision_margin: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        soft.apply_particle_impulse(0, Vec3::new(0.2, -1., 0.))
            .unwrap();
        soft.prepare_step(&mut w, DT, &InlineScheduler).unwrap();
        let v = soft.particle_velocity(0).unwrap();
        let omega = w.articulation_link_velocity(link).unwrap().angular.z;
        assert!(
            v.length_squared() + omega * omega <= 1.04001,
            "{v:?} {omega}"
        );
        if limits.is_some() {
            assert_eq!(omega, 0.);
            assert!(v.y > 0.99);
        } else {
            assert!(v.x > 0.2);
        }
    }
}

#[test]
fn sleeping_hinge_release_then_opposite_stop_preserves_energy() {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    tree.add_link(
        0,
        Transform3::IDENTITY,
        LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE),
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: Some((0., 1.)),
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    let id = world.create_articulation(tree.clone()).unwrap();
    let link = world.articulation_link(id, 1).unwrap();
    let mut deck = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(1.2, 0.1, 0.2)).unwrap(),
    ));
    deck.restitution = 1.;
    world.attach_articulation_shape(link, deck).unwrap();
    world
        .restore_articulation_state(id, &tree, true, 1.)
        .unwrap();
    let asset = SoftBodyAsset3d::try_new(
        vec![-Vec3::X, Vec3::X],
        vec![1.; 2],
        vec![0.1; 2],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut soft = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::Y * 0.2, Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            friction: 0.,
            restitution: 1.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    soft.apply_particle_impulse(0, -Vec3::Y * 0.01).unwrap();
    soft.apply_particle_impulse(1, -Vec3::Y).unwrap();
    let energy = |soft: &SoftBodyController3d, omega: f32| {
        0.5 * (soft.particle_velocity(0).unwrap().length_squared()
            + soft.particle_velocity(1).unwrap().length_squared()
            + omega * omega)
    };
    let before = energy(&soft, 0.);
    soft.prepare_step(&mut world, DT, &InlineScheduler).unwrap();
    assert_eq!(soft.manifold().len(), 2);
    assert!((soft.manifold().particle_contacts()[0].impulse.y - 0.01).abs() < 1e-6);
    let omega = world.articulation_link_velocity(link).unwrap().angular.z;
    let after = energy(&soft, omega);
    assert!(after <= before + 1e-6, "{before} -> {after}, omega={omega}");
}

#[test]
fn rotating_eccentric_hinge_decelerates_at_predicted_contact_pose() {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let omega = std::f32::consts::FRAC_PI_2 / DT;
    tree.add_link(
        0,
        Transform3::IDENTITY,
        LinkBody::from_diagonal(1., Vec3::X, Vec3::ONE),
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: None,
            drive: None,
        },
        JointState {
            velocity: Vec3::X * omega,
            ..Default::default()
        },
    )
    .unwrap();
    let id = world.create_articulation(tree).unwrap();
    let link = world.articulation_link(id, 1).unwrap();
    world
        .attach_articulation_shape(
            link,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d {
                center: Vec3::X,
                radius: 0.1,
            })),
        )
        .unwrap();
    let asset = SoftBodyAsset3d::try_new(
        vec![Vec3::ZERO],
        vec![1.],
        vec![0.1],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let mut soft = SoftBodyController3d::new(
        asset,
        BodyPose3d::new(Vec3::new(-0.19, 1., 0.), Quat::IDENTITY),
        SoftBodyConfig3d {
            substeps: 1,
            damping: 0.,
            friction: 0.,
            restitution: 0.,
            collision_margin: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    soft.prepare_step(&mut world, DT, &InlineScheduler).unwrap();
    let spin = world.articulation_link_velocity(link).unwrap().angular.z;
    let v = soft.particle_velocity(0).unwrap();
    // Unit mass at radius one plus unit central inertia gives Izz = 2.
    assert!(v.x < -0.5 * omega && spin < 0.9 * omega, "{v:?}, {spin}");
    assert!(spin * spin + 0.5 * v.length_squared() <= omega * omega);
}

#[test]
fn body_anchor_flush_boundary_replays_from_the_first_solve() {
    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    // Rotating two tiny components together would lift one above the flush boundary.
    let mut desc = BodyDesc3d::kinematic_at(Vec3::ZERO);
    desc.rotation = Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_4);
    let id = body(&mut world, desc, 0.1, 1.);
    let mut soft = point(Vec3::ZERO);
    soft.attach_particle_to_body(0, id, Vec3::X).unwrap();
    let seam = 1e-20_f32;
    soft.attach_particle_to_body(
        0,
        id,
        Vec3::new(seam.next_down(), -seam.next_down(), seam.next_up()),
    )
    .unwrap();
    let mut bytes = Vec::new();
    soft.capture_state(&mut bytes);
    let mut peer = point(Vec3::ZERO);
    peer.restore_state(&bytes).unwrap();
    for branch in [&mut soft, &mut peer] {
        branch
            .prepare_step(&mut world, DT, &InlineScheduler)
            .unwrap();
    }
    let mut replay = Vec::new();
    soft.capture_state(&mut bytes);
    peer.capture_state(&mut replay);
    assert_eq!(soft.particle_positions()[0], Vec3::Z * seam.next_up());
    assert_eq!(
        soft.particle_velocity(0).unwrap(),
        peer.particle_velocity(0).unwrap()
    );
    assert_eq!(bytes, replay);
}
