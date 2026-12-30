//! Counterexamples for solver, CCD, rollback and geometry persistence.
use baryx_3d::*;
use foundation::{bvh::Bvh4Leaf3d, hash::CanonicalHasher};
use std::{f32::consts::PI, sync::Arc};
const DT: f32 = 1. / 60.;
const O: Vec3 = Vec3::ZERO;
const X: Vec3 = Vec3::X;
const Y: Vec3 = Vec3::Y;
const Z: Vec3 = Vec3::Z;
fn config() -> SolverConfig {
    SolverConfig {
        substeps: 1,
        ..Default::default()
    }
}
fn world() -> World3d {
    World3d::try_with_config(O, config()).unwrap()
}
fn ccd() -> World3d {
    World3d::try_with_config(
        O,
        SolverConfig {
            speculative_distance: 0.,
            ..config()
        },
    )
    .unwrap()
}
fn sphere(radius: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(radius).unwrap()))
}
fn cuboid(h: Vec3) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(h).unwrap()))
}
fn add(w: &mut World3d, b: BodyDesc3d, d: ShapeDesc3d) -> (BodyId, ShapeId) {
    let i = w.create_body(b).unwrap();
    (i, w.attach_shape(i, d).unwrap())
}
fn fixed(w: &mut World3d) -> BodyId {
    w.create_body(BodyDesc3d::static_at(O)).unwrap()
}
fn mass(w: &mut World3d, p: Vec3, m: f32) -> BodyId {
    let i = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
    w.set_body_mass_properties(i, m, O, SymMat3::from_diagonal(Vec3::splat(2.)))
        .unwrap();
    i
}
fn plane() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::HalfSpace(HalfSpace3d {
        normal: Y,
        offset: 0.,
    }))
}
fn pos(w: &World3d, i: BodyId) -> Vec3 {
    w.body_transform(i).unwrap().p
}
fn vel(w: &World3d, i: BodyId) -> Vec3 {
    w.body_velocity(i).unwrap().0
}
fn spin(w: &World3d, i: BodyId) -> Vec3 {
    w.body_velocity(i).unwrap().1
}
fn near(a: f32, b: f32, t: f32) {
    assert!((a - b).abs() < t, "{a} != {b}");
}
fn digest(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
fn restore(w: &World3d) -> World3d {
    let mut bytes = vec![];
    w.encode_binary_state(&mut bytes).unwrap();
    let mut d = World3d::new();
    d.decode_binary_state(&bytes).unwrap();
    assert_eq!(digest(w), digest(&d));
    let mut after = vec![];
    d.encode_binary_state(&mut after).unwrap();
    assert_eq!(bytes, after);
    d
}
fn corner() -> TriMesh3d {
    TriMesh3d::try_new(
        vec![
            Vec3::new(0., -3., -5.),
            Vec3::new(0., 4., 0.),
            Vec3::new(0., -3., 5.),
            Vec3::new(-4., 0., -3.),
            Vec3::new(0., 0., 3.),
            Vec3::new(4., 0., -3.),
        ],
        vec![[0, 1, 2], [3, 4, 5]],
    )
    .unwrap()
}
#[cfg(feature = "std")]
#[test]
fn c1_p0_1_mixed_mesh_lanes_replay() {
    fn run(mode: SimdMode, pool: &dyn TaskScheduler) -> [u8; 32] {
        let mut w = World3d::try_with_config(
            O,
            SolverConfig {
                simd_mode: mode,
                min_parallel_color_constraints: 1,
                ..config()
            },
        )
        .unwrap();
        let mut pairs = vec![];
        let mesh = Arc::new(corner());
        for i in 0..8 {
            let p = Z * (i as f32 * 16.);
            let (_, a) = add(
                &mut w,
                BodyDesc3d::static_at(p),
                ShapeDesc3d::new(Shape3d::TriMesh(mesh.clone())),
            );
            let mut d = sphere(0.25);
            d.friction = 0.;
            let (id, b) = add(&mut w, BodyDesc3d::dynamic_at(p + (X + Y) * 0.25), d);
            w.set_body_mass_properties(id, 0.2, O, SymMat3::from_diagonal(Vec3::splat(0.02)))
                .unwrap();
            pairs.push((id, a, b));
        }
        w.step_with_scheduler(DT, pool).unwrap();
        for (i, &(id, a, b)) in pairs.iter().enumerate() {
            assert_eq!(w.manifold_count(a, b), 2);
            assert!(w.contact_impulse(a, b, 1).unwrap().normal.y > 0.999);
            if i < 4 {
                let p = pos(&w, id);
                w.set_body_transform(id, p + Y * 0.5, Quat::IDENTITY)
                    .unwrap();
            }
            w.set_body_linear_velocity(id, -Y * 2.).unwrap();
        }
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        w.step_with_scheduler(DT, pool).unwrap();
        for (i, &(id, a, b)) in pairs.iter().enumerate() {
            assert_eq!(w.manifold_count(a, b), if i < 4 { 1 } else { 2 });
            if i < 4 {
                assert_eq!(vel(&w, id).y, -2.);
            }
        }
        let expected = digest(&w);
        w.restore_snapshot(&snap).unwrap();
        w.step_with_scheduler(DT, pool).unwrap();
        assert_eq!(digest(&w), expected);
        expected
    }
    let reference = run(SimdMode::Scalar4, &InlineScheduler);
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(run(mode, &pool), reference);
        }
    }
}
#[test]
fn c1_p1_1_no_airborne_hit() {
    let mut w = world();
    add(&mut w, BodyDesc3d::static_at(O), plane());
    let mut d = sphere(0.5);
    d.enable_hit_events = true;
    d.restitution = 1.;
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Y * 0.5125), d);
    w.set_body_linear_velocity(b, -Y * 2.4).unwrap();
    w.step(DT / 4.).unwrap();
    assert_eq!(vel(&w, b).y, -2.4);
    assert!(w.events().contacts.is_empty());
}
#[test]
fn c1_p1_2_gravity_is_not_impact() {
    let mut w = World3d::try_with_config(
        -Y * 12.,
        SolverConfig {
            restitution_threshold: 0.1,
            enable_restitution_propagation: true,
            ..config()
        },
    )
    .unwrap();
    add(&mut w, BodyDesc3d::static_at(O), plane());
    let mut d = sphere(0.375);
    d.restitution = 1.;
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Y * 0.375), d);
    w.step(DT).unwrap();
    near(vel(&w, b).y, 0., 1e-5);
    // Only the compliant share of gravity travels before the relaxation pass.
    let cfg = w.config();
    let soft = core::solver_sets::Softness::from_hertz_zeta_with_cap(
        cfg.contact_hertz * cfg.static_hertz_multiplier,
        cfg.contact_damping_ratio,
        DT,
        0.25,
    );
    near(
        pos(&w, b).y,
        0.375 - 12. * DT * DT * soft.impulse_scale,
        1e-5,
    );
}
#[test]
fn c1_p1_3_pulley_pivot() {
    for speed in [0., 1.7] {
        let mut w = world();
        let a = mass(&mut w, O, 0.2);
        let b = mass(&mut w, X * 1.25, 500.);
        w.set_body_linear_velocity(a, Z * speed).unwrap();
        w.set_body_linear_velocity(b, X * 2.).unwrap();
        w.create_joint(JointDesc3d::pulley(a, b, O, O, O, O, 1., 1.25, true))
            .unwrap();
        w.step(DT).unwrap();
        assert!(vel(&w, a).length() < 1e-4);
        assert!(vel(&w, b).length() < 1e-4);
        near(pos(&w, a).length() + pos(&w, b).length(), 1.25, 1e-5);
    }
}
#[test]
fn c1_p1_4_twist_gradient() {
    for axis in [JointAxis3d::Locked, JointAxis3d::Limited(-0.3, 0.)] {
        let mut w = world();
        let a = fixed(&mut w);
        let b = mass(&mut w, O, 0.7);
        w.set_body_transform(b, O, Quat::from_axis_angle(Y, PI / 2.))
            .unwrap();
        w.set_body_angular_velocity(b, X * 6.).unwrap();
        let mut axes = [JointAxis3d::Free; 6];
        axes[3] = axis;
        w.create_joint(JointDesc3d::generic_6dof(a, b, Default::default(), axes))
            .unwrap();
        w.step(DT).unwrap();
        near(spin(&w, b).x, 3., 0.01);
        near(spin(&w, b).z, 3., 0.01);
    }
}
#[test]
fn c1_p1_5_driven_phase() {
    for rack in [false, true] {
        let mut w = world();
        let mut d = BodyDesc3d::kinematic_at(O);
        d.angular_velocity = Z * (90. * PI);
        let a = w.create_body(d).unwrap();
        let b = mass(&mut w, O, 1.3);
        let joint = if rack {
            w.set_body_linear_velocity(b, X * (9. * PI)).unwrap();
            JointDesc3d::rack_and_pinion(b, a, X, Z, 0.1)
        } else {
            w.set_body_angular_velocity(b, -Z * (22.5 * PI)).unwrap();
            JointDesc3d::gear(a, b, Z, Z, 4.)
        };
        w.create_joint(joint.with_break_torque(10.).with_break_force(10.))
            .unwrap();
        for _ in 0..3 {
            w.step(DT).unwrap();
            assert!(w.broken_joints().is_empty());
            if rack {
                near(pos(&w, b).x, 9. * PI * DT * w.step_index() as f32, 1e-4);
            } else {
                near(spin(&w, b).z, -22.5 * PI, 1e-3);
            }
        }
    }
}
#[test]
fn c1_p1_6_oblique_anchor() {
    for r in [X + Y, X * std::f32::consts::SQRT_2] {
        let mut w = world();
        let a = fixed(&mut w);
        let b = mass(&mut w, O, 1.);
        w.set_body_mass_properties(b, 1., O, SymMat3::from_diagonal(Vec3::splat(1. / 1048576.)))
            .unwrap();
        w.set_body_linear_velocity(b, r).unwrap();
        w.create_joint(JointDesc3d::spherical(
            a,
            b,
            JointFrame3d {
                local_anchor_a: r,
                local_anchor_b: r,
                ..Default::default()
            },
        ))
        .unwrap();
        w.step(DT).unwrap();
        assert!(vel(&w, b).length() < 1e-4);
    }
}
#[derive(Clone)]
struct Support([BodyId; 3]);
impl UserConstraint for Support {
    fn bodies(&self) -> &[BodyId] {
        &self.0[..1]
    }
    fn solve_rows(&mut self, c: &mut ConstraintStageContext<'_>) {
        if c.use_bias {
            c.rows_mut()[0].impulse = 1.4;
        }
    }
}
impl UserConstraint3d for Support {
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        out.extend_from_slice(&self.0[1..]);
    }
    fn jacobian(&self, _: usize, id: BodyId) -> (Vec3, Vec3) {
        (
            if id == self.0[0] {
                X
            } else if id == self.0[2] {
                -X
            } else {
                O
            },
            O,
        )
    }
    fn encode_deterministic(&self, _: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        Ok(())
    }
}
#[test]
fn c1_p1_7_mixed_support_wake() {
    let mut w = world();
    let ids = [O, X * 2., X * 4.].map(|p| mass(&mut w, p, 0.7));
    w.set_body_sleeping(ids[2], true).unwrap();
    w.register_user_constraint(Support(ids)).unwrap();
    w.step(DT).unwrap();
    near(vel(&w, ids[0]).x, 2., 1e-5);
    near(vel(&w, ids[2]).x, -2., 1e-5);
}
#[test]
fn passive_supports_join_in_solver_order_only_while_awake() {
    #[derive(Clone)]
    struct Decks {
        chassis: BodyId,
        passive: BodyId,
        active: BodyId,
        live: Vec<BodyId>,
    }
    impl UserConstraint for Decks {
        fn bodies(&self) -> &[BodyId] {
            std::slice::from_ref(&self.chassis)
        }
        fn prepare_step(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            self.live.clear();
            self.live.extend_from_slice(ctx.live_supports());
        }
        fn solve_rows(&mut self, _: &mut ConstraintStageContext<'_>) {}
    }
    impl UserConstraint3d for Decks {
        fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
            out.push(self.active);
        }
        fn passive_dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
            out.extend([self.active, self.passive, self.chassis, self.passive]);
        }
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
            (O, O)
        }
        fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
            h.push_u64(self.passive.raw());
            h.push_u64(self.active.raw());
            Ok(())
        }
    }
    let mut w = world();
    let [chassis, passive, active] = [O, X, X * 2.].map(|p| mass(&mut w, p, 1.));
    w.set_body_sleeping(passive, true).unwrap();
    w.set_body_sleeping(active, true).unwrap();
    let id = w
        .register_user_constraint(Decks {
            chassis,
            passive,
            active,
            live: Vec::new(),
        })
        .unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(passive), Some(false));
    assert_eq!(w.user_constraint::<Decks>(id).unwrap().live, [active]);
    w.wake_body(passive).unwrap();
    w.step(DT).unwrap();
    assert_eq!(
        w.user_constraint::<Decks>(id).unwrap().live,
        [passive, active]
    );
    w.destroy_body(passive).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.user_constraint::<Decks>(id).unwrap().live, [active]);
}

fn line() -> Arc<PathConstraintPathHermite3d> {
    Arc::new(
        PathConstraintPathHermite3d::try_new(
            vec![
                PathHermitePoint3d::new(O, X, Y),
                PathHermitePoint3d::new(X * 2., X, Y),
            ],
            false,
        )
        .unwrap(),
    )
}
#[test]
fn c1_p1_8_path_reaction() {
    for mode in [PathRotationMode3d::Tangent, PathRotationMode3d::Normal] {
        let mut w = world();
        let a = fixed(&mut w);
        let b = mass(&mut w, O, 1.7);
        w.set_body_transform(b, O, Quat::from_axis_angle(Z, PI / 3.))
            .unwrap();
        let path = w.register_path(line()).unwrap();
        w.create_joint(
            JointDesc3d::path(
                a,
                b,
                Default::default(),
                PathConstraint3d::new(path).with_rotation_mode(mode),
            )
            .with_break_torque(4500.),
        )
        .unwrap();
        w.step(DT).unwrap();
        assert!(w.broken_joints().is_empty());
        assert!(w.body_transform(b).unwrap().q.z.abs() < 0.49);
    }
}
#[test]
fn c1_p1_9_far_com() {
    for offset in [0., 50000.] {
        let mut w = world();
        let p = X * offset;
        let a = w.create_body(BodyDesc3d::static_at(p)).unwrap();
        let b = mass(&mut w, p, 0.2);
        w.set_body_mass_properties(b, 0.2, X * 0.001, SymMat3::from_diagonal(Vec3::splat(0.02)))
            .unwrap();
        w.create_joint(JointDesc3d::spherical(a, b, Default::default()))
            .unwrap();
        w.step(DT).unwrap();
        assert_eq!(vel(&w, b), O);
        let mut w = world();
        let mut d = sphere(0.5);
        d.local_transform.p = X * 0.001;
        let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(p + Y * 2.), d);
        w.set_body_mass_properties(b, 0.2, X * 0.001, SymMat3::from_diagonal(Vec3::splat(0.02)))
            .unwrap();
        w.sync_queries().unwrap();
        w.explode(ExplosionDesc3d::new(p, 4., 4., 4. / PI)).unwrap();
        assert!(vel(&w, b).y > 0.);
        assert!(spin(&w, b).length() < 1e-5);
    }
}
#[test]
fn c1_p2_1_restricted_gyro() {
    for dt in [DT, DT / 2., DT / 4.] {
        let mut w = world();
        let b = mass(&mut w, O, 1.3);
        w.set_body_mass_properties(
            b,
            1.3,
            O,
            SymMat3 {
                xz: 0.5,
                ..SymMat3::from_diagonal(Vec3::splat(2.))
            },
        )
        .unwrap();
        w.set_body_locked_axes(b, LockedAxes3d::LOCK_ANG_Z).unwrap();
        w.set_body_angular_velocity(b, X * 10.).unwrap();
        w.step(dt).unwrap();
        let w1 = spin(&w, b);
        let mid = (w1 + X * 10.) * 0.5;
        near(w1.y, 0.25 * mid.x * mid.x * dt, 1e-5);
        near(w1.x - 10., -0.25 * mid.x * mid.y * dt, 1e-5);
        assert_eq!(w1.z, 0.);
    }
}
#[test]
fn c1_p2_2_remote_island() {
    let run = |remote| {
        let mut w = world();
        add(&mut w, BodyDesc3d::static_at(O), plane());
        let ids = [0.5, 1.5].map(|h| add(&mut w, BodyDesc3d::dynamic_at(Y * h), sphere(0.5)).0);
        w.set_body_linear_velocity(ids[1], -Y * 4.).unwrap();
        if remote {
            let mut d = sphere(0.25);
            d.restitution = 1.;
            add(&mut w, BodyDesc3d::dynamic_at(X * 20. + Y * 0.25), d);
        }
        w.step(DT / 4.).unwrap();
        ids.map(|b| vel(&w, b))
    };
    assert_eq!(run(false), run(true));
}
#[test]
fn c1_p2_3_conveyor_order() {
    for reverse in [false, true] {
        let mut w = world();
        let mut belt = cuboid(Vec3::splat(0.5));
        belt.tangent_speed = 2.;
        belt.friction = 2.;
        let mut ball = sphere(0.5);
        ball.friction = 2.;
        let mut d = BodyDesc3d::dynamic_at(X);
        d.fixed_rotation = true;
        d.linear_velocity = -X * 4.;
        let floor = BodyDesc3d::static_at(O);
        let id = if reverse {
            let id = add(&mut w, d, ball).0;
            add(&mut w, floor, belt);
            id
        } else {
            add(&mut w, floor, belt);
            add(&mut w, d, ball).0
        };
        w.step(DT).unwrap();
        near(vel(&w, id).z, -2., 1e-4);
    }
}
#[test]
fn c1_p2_4_distance_launch() {
    let mut w = world();
    let a = fixed(&mut w);
    let b = mass(&mut w, O, 1.4);
    w.set_body_linear_velocity(b, Y * 24.).unwrap();
    w.create_joint(JointDesc3d::distance(a, b, Default::default(), 0.1, 0.2))
        .unwrap();
    w.step(DT).unwrap();
    near(pos(&w, b).y, 0.2, 1e-5);
    assert_eq!(pos(&w, b).x, 0.);
}
#[test]
fn c1_p2_5_singular_frames() {
    for (u, v, n, m) in [
        (X, X, Y, -Y),
        (X * 3. + Y, X * 3. - Y, Z, Z),
        (X, X, Y, -Y * 2.),
    ] {
        assert!(matches!(
            PathConstraintPathHermite3d::try_new(
                vec![
                    PathHermitePoint3d::new(O, u, n),
                    PathHermitePoint3d::new(X, v, m)
                ],
                false
            ),
            Err(PhysicsError::DegenerateShape)
        ));
    }
}
#[test]
fn c1_p2_6_stiffness_sleep() {
    let mut w = world();
    let a = fixed(&mut w);
    let b = mass(&mut w, O, 0.8);
    let drive = AngularMotor3d {
        target_orientation: Quat::from_axis_angle(X, 1.1),
        twist: AngularMotorSpring3d::stiffness_damping(0.01, 0., 1.2),
        ..Default::default()
    };
    w.create_joint(JointDesc3d::swing_twist(
        a,
        b,
        Default::default(),
        SwingTwistJoint3d::new(PI, PI, -PI, PI).with_motor(drive),
    ))
    .unwrap();
    for _ in 0..65 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.is_body_awake(b), Some(true));
    assert!(spin(&w, b).x > 0.003);
}
fn shot(p: Vec3, delta: Vec3) -> BodyDesc3d {
    let mut b = BodyDesc3d::dynamic_at(p);
    b.is_bullet = true;
    b.linear_velocity = delta * (1. / DT);
    b
}
#[test]
fn c3_p1_1_none_recast() {
    for base in [O, X * 50000.] {
        let mut w = ccd();
        let (a, _) = add(&mut w, shot(base - X, X * 2.), sphere(0.125));
        let (b, _) = add(
            &mut w,
            shot(base - X * 0.0625 - Y * 1.625, Y * 2.),
            sphere(0.125),
        );
        add(
            &mut w,
            BodyDesc3d::static_at(base + X * 0.1875),
            cuboid(Vec3::new(0.0625, 0.5, 0.5)),
        );
        w.step(DT).unwrap();
        near(pos(&w, a).x, base.x, 0.005);
        near(pos(&w, b).y, -0.24206, 0.005);
    }
}
#[test]
fn c3_p1_2_same_mesh_second_face() {
    for bullet in [false, true] {
        let mut w = ccd();
        let mesh = TriMesh3d::try_new(
            vec![
                Vec3::new(-5., 0., -5.),
                Z * 5.,
                Vec3::new(5., 0., -5.),
                Vec3::new(1.5, 0.01, -2.),
                Vec3::new(1.5, 0.01, 2.),
                Vec3::new(1.5, 2., 0.),
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap();
        add(
            &mut w,
            BodyDesc3d::static_at(O),
            ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh))),
        );
        let mut d = sphere(0.125);
        d.friction = 0.;
        let mut body = shot(Y * 0.625, (X - Y) * 2.);
        body.is_bullet = bullet;
        let (b, _) = add(&mut w, body, d);
        w.step(DT).unwrap();
        near(pos(&w, b).x, 1.375, 0.005);
        near(pos(&w, b).y, 0.125, 0.005);
    }
}
#[test]
fn c3_p1_3_rotating_compound() {
    let mut w = World3d::try_with_config(O, SolverConfig::default()).unwrap();
    let b = w.create_body(BodyDesc3d::dynamic_at(O)).unwrap();
    for p in [X, -X] {
        let mut d = sphere(0.1);
        d.local_transform.p = p;
        w.attach_shape(b, d).unwrap();
    }
    w.set_body_angular_velocity(b, Z * (90. * PI)).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at((X + Y) * std::f32::consts::FRAC_1_SQRT_2),
        sphere(0.1),
    );
    w.step(DT).unwrap();
    let tip = w.body_transform(b).unwrap().q.rotate(X);
    assert!(tip.x > 0.8 && tip.y > 0.5, "{tip:?}");
}
#[test]
fn c3_p1_4_thin_rotated() {
    for degrees in [0., 137.] {
        let mut w = World3d::try_with_config(
            O,
            SolverConfig {
                speculative_distance: 0.,
                linear_slop: 0.02,
                ..config()
            },
        )
        .unwrap();
        let rotation = Quat::from_axis_angle(Z, degrees * PI / 180.);
        let n = rotation.rotate(X);
        let d = cuboid(Vec3::new(0.003, 0.5, 0.5));
        add(
            &mut w,
            {
                let mut b = BodyDesc3d::static_at(O);
                b.rotation = rotation;
                b
            },
            d.clone(),
        );
        let (b, _) = add(
            &mut w,
            {
                let mut b = BodyDesc3d::dynamic_at(n * 0.008);
                b.rotation = rotation;
                b.linear_velocity = n * (-0.016 / DT);
                b
            },
            d,
        );
        w.step(DT).unwrap();
        assert!(pos(&w, b).dot(n) > 0.004);
    }
}
fn grid() -> HeightField3d {
    HeightField3d::try_new(2, 2, Vec3::new(4., 1., 4.), vec![0.; 4], None, None).unwrap()
}
#[test]
fn c3_p1_9_grid_front() {
    for sign in [1., -1.] {
        let mut w = world();
        let hf = grid().scaled(Vec3::new(1., sign, 1.)).unwrap();
        let (_, a) = add(
            &mut w,
            BodyDesc3d::static_at(O),
            ShapeDesc3d::new(Shape3d::HeightField(Arc::new(hf))),
        );
        let (_, b) = add(
            &mut w,
            BodyDesc3d::dynamic_at(Vec3::new(1., -0.1 * sign, 2.)),
            cuboid(Vec3::splat(0.25)),
        );
        w.step(DT).unwrap();
        assert_eq!(w.contact_impulse(a, b, 0).unwrap().normal.y, sign);
    }
}
#[test]
fn c3_p2_6_moving_sensor() {
    let mut w = world();
    add(&mut w, BodyDesc3d::dynamic_at(O), sphere(0.125));
    let mut d = sphere(0.125);
    d.is_sensor = true;
    let (s, _) = add(&mut w, BodyDesc3d::kinematic_at(-X), d);
    w.set_kinematic_target(s, X, Quat::IDENTITY).unwrap();
    w.step(DT).unwrap();
    assert_eq!(
        w.events()
            .sensors
            .iter()
            .map(|e| e.entered)
            .collect::<Vec<_>>(),
        [true, false]
    );
}
#[test]
fn c3_p2_1_cap_witnesses() {
    let cylinder = Shape3d::Cylinder(Cylinder3d::try_new(1., 1.).unwrap());
    let [a, b] = [4.99, 5.01].map(|angle| {
        geom::collide_shapes_3d(
            &cylinder,
            Transform3 {
                p: Y * 1.055,
                q: Quat::from_axis_angle(X, angle * PI / 180.),
            },
            &plane().shape,
            Transform3::IDENTITY,
            0.,
            SimdMode::Scalar4,
        )
    });
    assert_eq!((a.point_count, b.point_count), (3, 3));
    for x in a.points() {
        for y in b.points() {
            if x.feature_id == y.feature_id {
                assert!((x.local_anchor_a - y.local_anchor_a).length() < 0.005);
            }
        }
    }
}
#[test]
fn c5_p1_2_failed_rebase() {
    let mut w = world();
    let (_, id) = add(
        &mut w,
        BodyDesc3d::static_at(X * 3.),
        cuboid(Vec3::splat(0.4)),
    );
    w.sync_queries().unwrap();
    w.reserve_rollback_capacity(4, 4, 4, 0).unwrap();
    let before = digest(&w);
    assert_eq!(w.shift_origin(X * 10.), Err(PhysicsError::CapacityExceeded));
    assert_eq!(before, digest(&w));
    assert_eq!(
        w.cast_ray_f64(DVec3::ZERO, X, 6., QueryFilter3d::ALL)
            .unwrap()
            .unwrap()
            .shape_id,
        id
    );
}
#[test]
fn c5_p1_3_failed_step_retry() {
    fn run(pull: bool, speed: f32) -> [u8; 32] {
        let mut w = world();
        let mut s = sphere(0.3);
        s.is_sensor = true;
        add(&mut w, BodyDesc3d::static_at(O), s);
        add(&mut w, BodyDesc3d::dynamic_at(X * 0.25), sphere(0.25));
        let k = w.create_body(BodyDesc3d::kinematic_at(X * 5.)).unwrap();
        if speed == 0. {
            w.step(DT).unwrap();
            return digest(&w);
        }
        w.set_body_angular_velocity(k, Z * speed).unwrap();
        let before = digest(&w);
        let result = if pull {
            w.begin_step(DT).and_then(|step| step.finish_step())
        } else {
            w.step(DT)
        };
        assert_eq!(result, Err(PhysicsError::CapacityExceeded));
        assert_eq!(before, digest(&w));
        w.set_body_angular_velocity(k, O).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.events().sensors.len(), 1);
        assert!(w.events().sensors[0].entered);
        digest(&w)
    }
    let direct = run(false, 0.);
    for pull in [false, true] {
        // The first rate exceeds even the preflight budget. The second fails
        // only after detection resolves this island to a single substep.
        for speed in [1e9, 1e6] {
            assert_eq!(run(pull, speed), direct);
        }
    }
}
#[test]
fn c5_p1_4_sleeping_chunk() {
    let mut w = world();
    w.mount_static_chunk(StaticChunkBvh4_3d::prepare(
        DVec3::ZERO,
        vec![Bvh4Leaf3d {
            bounds: Aabb3::new(-Vec3::splat(0.6), Vec3::splat(0.6)),
            leaf_id: 7,
            tie_key: 0,
            filter: CollisionFilter::ALL,
        }],
    ))
    .unwrap();
    let mut d = sphere(0.25);
    d.is_sensor = true;
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(X * 0.4), d);
    w.step(DT).unwrap();
    assert!(w.events().sensors[0].entered);
    for sleep in [true, false] {
        w.set_body_sleeping(b, sleep).unwrap();
        w.step(DT).unwrap();
        assert!(w.events().sensors.is_empty());
    }
}
#[cfg(feature = "f64-world")]
#[test]
fn c5_p1_5_offset_cancellation() {
    let mut w = World3dF64::new();
    let b = w
        .create_body(BodyDesc3d::static_at(DVec3::new(16777216.5, 0., 0.)))
        .unwrap();
    let mut d = cuboid(Vec3::splat(0.25));
    d.local_transform.p = -X * 16777216.;
    let id = w.attach_shape(b, d).unwrap();
    w.sync_queries().unwrap();
    let mut out = vec![];
    let f = QueryFilter3d::ALL;
    w.overlap_point(DVec3::ZERO, f, &mut out).unwrap();
    assert!(out.is_empty());
    w.overlap_shape(
        &sphere(0.125).shape,
        BodyPose3d::new(DVec3::ZERO, Quat::IDENTITY),
        f,
        &mut out,
    )
    .unwrap();
    assert!(out.is_empty());
    w.overlap_point(DVec3::new(0.5, 0., 0.), f, &mut out)
        .unwrap();
    assert_eq!(out, [id]);
    near(
        w.project_point(DVec3::ZERO, 2., f)
            .unwrap()
            .unwrap()
            .distance,
        0.25,
        1e-6,
    );
}
#[test]
fn c5_p2_2_combiner_capacity() {
    let mut w = world();
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(O), sphere(0.3));
    w.set_body_sleeping(b, true).unwrap();
    w.reserve_rollback_capacity(8, 8, 8, 0).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let f: MaterialCombiner3d = |_, _, _, _| 0.3;
    assert_eq!(
        w.set_friction_combiner(Some(f)),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(
        w.set_restitution_combiner(Some(f)),
        Err(PhysicsError::CapacityExceeded)
    );
    assert!(w.friction_combiner().is_none() && w.restitution_combiner().is_none());
    assert_eq!(w.is_body_awake(b), Some(false));
}
#[test]
fn c5_p2_3_release_path() {
    let mut w = world();
    let path = line();
    let weak = Arc::downgrade(&path);
    let id = w.register_path(path).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.unregister_path(id).unwrap();
    assert!(weak.upgrade().is_some());
    w.recycle_snapshot(&mut snap);
    assert!(weak.upgrade().is_none());
}
#[test]
fn c5_p2_4_filtered_planes() {
    let mut w = world();
    for h in [0., 0.1] {
        let mut d = plane();
        d.filter.filters = 0;
        add(&mut w, BodyDesc3d::static_at(Y * h), d);
    }
    let mut d = sphere(0.375);
    d.is_sensor = true;
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(O), d);
    w.set_body_sleeping(b, true).unwrap();
    w.reserve_rollback_capacity(8, 8, 1, 4).unwrap();
    w.step(DT).unwrap();
    assert!(w.events().sensors.is_empty());
}
#[cfg(feature = "f64-world")]
#[test]
fn c5_p2_5_outside_round_ray() {
    for shape in [
        sphere(1.).shape,
        Shape3d::Capsule(Capsule3d {
            a: -Y,
            b: Y,
            radius: 1.,
        }),
    ] {
        let mut w = World3dF64::new();
        let b = w.create_body(BodyDesc3d::static_at(DVec3::ZERO)).unwrap();
        w.attach_shape(b, ShapeDesc3d::new(shape)).unwrap();
        w.sync_queries().unwrap();
        let hit = w
            .cast_ray_f64(DVec3::new(1.00000001, 0., 0.), -X, 2., QueryFilter3d::ALL)
            .unwrap()
            .unwrap();
        assert!(!hit.started_inside);
        assert!((hit.t - 1e-8).abs() < 1e-14);
        assert_eq!(hit.normal, X);
    }
}
#[test]
fn c6_p1_5_large_inertia() {
    let mut w = world();
    let b = mass(&mut w, O, 1.7);
    for i in [
        SymMat3::from_diagonal(Vec3::new(2e20, 2e20, 5e19)),
        SymMat3 {
            xy: 5e19,
            ..SymMat3::from_diagonal(Vec3::splat(1e20))
        },
    ] {
        w.set_body_mass_properties(b, 1.7, O, i).unwrap();
        for axis in [X, Y, Z] {
            assert!((i.mul_vec3(i.inverse_or_zero().mul_vec3(axis)) - axis).length() < 1e-5);
        }
        restore(&w);
    }
}
#[test]
fn c6_p1_1_and_6_signed_surfaces() {
    let mirror = Vec3::new(-1., 1., 1.);
    for kind in 0..3 {
        for signed in [false, true] {
            for wrapped in [false, true] {
                let mut previous = None;
                for mode in [
                    BackFaceMode::IgnoreBackFaces,
                    BackFaceMode::CollideWithBackFaces,
                ] {
                    let scale = if signed { mirror } else { Vec3::splat(1.) };
                    let shape = match kind {
                        0 => Shape3d::TriMesh(Arc::new(corner().with_back_face_mode(mode))),
                        1 => Shape3d::HeightField(Arc::new(
                            grid().scaled(scale).unwrap().with_back_face_mode(mode),
                        )),
                        _ => Shape3d::Voxels(Arc::new(
                            VoxelGrid3d::try_new([1, 1, 1], Vec3::splat(0.75), vec![1], None)
                                .unwrap()
                                .scaled(scale)
                                .unwrap()
                                .with_back_face_mode(mode),
                        )),
                    };
                    let shape = if wrapped {
                        Shape3d::Scaled(Arc::new(ScaledShape3d::try_new(shape, mirror).unwrap()))
                    } else {
                        shape
                    };
                    let mut w = world();
                    let (_, s) = add(&mut w, BodyDesc3d::static_at(O), ShapeDesc3d::new(shape));
                    let d = restore(&w);
                    let saved = match d.shape(s).unwrap().shape.baked() {
                        Shape3d::TriMesh(x) => x.back_face_mode(),
                        Shape3d::HeightField(x) => x.back_face_mode(),
                        Shape3d::Voxels(x) => x.back_face_mode(),
                        _ => unreachable!(),
                    };
                    assert_eq!(mode, saved);
                    // Cast toward each side of an isolated face. The voxel back
                    // probe starts inside the cell, away from every other face.
                    let side = if wrapped { -1. } else { 1. };
                    let center = match kind {
                        0 => X * (0.75 * side) - Z,
                        1 => X * (scale.x * side) + Z,
                        _ => Vec3::new(0.375 * scale.x * side, 0.75, 0.375),
                    };
                    for direction in [1., -1.] {
                        let probe = Transform3 {
                            p: center + Y * (direction * 0.23),
                            q: Quat::IDENTITY,
                        };
                        let cast = |world: &World3d| {
                            geom::cast_shape_3d(
                                &sphere(0.0625).shape,
                                probe,
                                Y * (-direction * 0.4),
                                &world.shape(s).unwrap().shape,
                                Transform3::IDENTITY,
                                1.,
                                SimdMode::Scalar4,
                            )
                            .map(|h| h.fraction)
                        };
                        let hit = cast(&d);
                        assert_eq!(hit, cast(&w));
                        assert_eq!(
                            hit.is_some(),
                            direction > 0. || mode == BackFaceMode::CollideWithBackFaces,
                            "{kind} {signed} {wrapped} {mode:?} {direction}"
                        );
                    }
                    assert_ne!(previous, Some(digest(&w)));
                    previous = Some(digest(&w));
                }
            }
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn solid_and_sensor_sweeps_preserve_shared_sub_ulp_fixture_translation() {
    let run = |x, sensor| {
        let mut w = World3dF64::try_with_config(O, config()).unwrap();
        let target = w
            .create_body(BodyDesc3d::static_at(DVec3::new(x, 0., 0.)))
            .unwrap();
        let mut d = sphere(0.2);
        d.local_transform.p = X;
        d.is_sensor = sensor;
        w.attach_shape(target, d.clone()).unwrap();
        let mut desc = BodyDesc3d::dynamic_at(DVec3::new(x, -2., 0.));
        desc.is_bullet = true;
        desc.linear_velocity = Y * 64.;
        let bullet = w.create_body(desc).unwrap();
        d.is_sensor = false;
        w.attach_shape(bullet, d).unwrap();
        w.step(1. / 16.).unwrap();
        let y = w.body_transform(bullet).unwrap().p.y;
        let v = w.body_velocity(bullet).unwrap();
        let events = w
            .events()
            .sensors
            .iter()
            .map(|e| e.entered)
            .collect::<Vec<_>>();
        if sensor {
            assert_eq!(events, [true, false]);
            assert_eq!(y, 2.);
        } else {
            assert!(y < 0. && v.0.y < 64.);
        }
        (y.to_bits(), v, events)
    };
    for sensor in [false, true] {
        assert_eq!(run(0., sensor), run((1_u64 << 54) as f64, sensor));
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn cancelling_fixture_contact_preserves_gap_and_translation_in_both_orders() {
    for kind in [BodyType::Static, BodyType::Kinematic, BodyType::Dynamic] {
        for reverse in [false, true] {
            let run = |offset: f32| {
                let mut w = World3dF64::try_with_config(O, SolverConfig::default()).unwrap();
                let mut add = |support| {
                    let x = if support {
                        3. - f64::from(offset)
                    } else {
                        3.75
                    };
                    let p = DVec3::new(x, 0., 0.);
                    let b = match if support { kind } else { BodyType::Dynamic } {
                        BodyType::Dynamic => BodyDesc3d::dynamic_at(p),
                        BodyType::Kinematic => BodyDesc3d::kinematic_at(p),
                        BodyType::Static => BodyDesc3d::static_at(p),
                    };
                    let id = w.create_body(b).unwrap();
                    let mut shape = cuboid(Vec3::splat(0.5));
                    if support {
                        shape.local_transform.p = X * offset;
                    }
                    w.attach_shape(id, shape).unwrap();
                    id
                };
                let (first, second) = (add(!reverse), add(reverse));
                let (support, probe) = if reverse {
                    (second, first)
                } else {
                    (first, second)
                };
                w.step(DT).unwrap();
                let probe_pose = w.body_transform(probe).unwrap();
                let support_x = w.body_transform(support).unwrap().p.x + f64::from(offset);
                assert!(probe_pose.p.x > 3.75);
                if kind == BodyType::Dynamic {
                    assert!(support_x < 3.);
                }
                (
                    probe_pose,
                    w.body_velocity(probe).unwrap(),
                    w.body_velocity(support).unwrap(),
                    support_x,
                )
            };
            let a = run(0.);
            let b = run(100_000_000.);
            assert_eq!(
                (a.0, a.1, a.2),
                (b.0, b.1, b.2),
                "{kind:?} reverse={reverse}"
            );
            assert!((a.3 - b.3).abs() <= 1.5e-8);
        }
    }
}

#[cfg(all(feature = "articulation", feature = "f64-world"))]
#[test]
fn head_on_link_sweeps_preserve_sub_ulp_pivots() {
    let run = |x, child| {
        let mut w = World3dF64::try_with_config(O, config()).unwrap();
        let offset = Transform3 {
            p: X,
            q: Quat::IDENTITY,
        };
        let mut tree = ArticulationTree::new(
            Base::Fixed,
            if child { Transform3::IDENTITY } else { offset },
        )
        .unwrap();
        if child {
            tree.add_link(
                0,
                offset,
                LinkBody::from_diagonal(1., O, Vec3::ONE),
                ArticulationJoint::Fixed,
                JointState::default(),
            )
            .unwrap();
        }
        let tree = w
            .create_articulation_at(tree, DVec3::new(x, 0., 0.))
            .unwrap();
        let link = w.articulation_link(tree, usize::from(child)).unwrap();
        let mut shape = sphere(0.25);
        shape.enable_hit_events = true;
        w.attach_articulation_shape(link, shape.clone()).unwrap();
        let mut desc = BodyDesc3d::dynamic_at(DVec3::new(x, -2., 0.));
        desc.is_bullet = true;
        desc.linear_velocity = Y * 64.;
        let bullet = w.create_body(desc).unwrap();
        shape.local_transform.p = X;
        let source = w.attach_shape(bullet, shape).unwrap();
        w.step(1. / 16.).unwrap();
        let y = w.body_transform(bullet).unwrap().p.y;
        let velocity = w.body_velocity(bullet).unwrap();
        let hits = w
            .events()
            .contacts
            .iter()
            .filter_map(|event| match event.kind {
                ContactEventKind::Hit { normal_impulse, .. } => {
                    assert!([event.shape_a, event.shape_b].contains(&source));
                    Some(normal_impulse)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(matches!(hits.as_slice(), [j] if *j > 0.), "{hits:?}");
        assert!(y <= -0.5 && velocity.0.y <= 0., "{y} {velocity:?}");
        (y.to_bits(), velocity, hits[0].to_bits())
    };
    for child in [false, true] {
        assert_eq!(run(0., child), run((1_u64 << 54) as f64, child));
    }
}

#[cfg(all(feature = "articulation", feature = "f64-world"))]
#[test]
fn head_on_link_sweeps_preserve_cancelling_tree_origin_and_pivot() {
    let run = |large: f64| {
        let mut w = World3dF64::try_with_config(O, config()).unwrap();
        let tree = ArticulationTree::new(
            Base::Fixed,
            Transform3 {
                p: Vec3::new(-(large as f32), 0., 0.),
                q: Quat::IDENTITY,
            },
        )
        .unwrap();
        let tree = w
            .create_articulation_at(tree, DVec3::new(large, 0., 0.))
            .unwrap();
        let link = w.articulation_link(tree, 0).unwrap();
        let mut target_shape = sphere(0.25);
        target_shape.local_transform.p = X;
        target_shape.enable_hit_events = true;
        w.attach_articulation_shape(link, target_shape).unwrap();

        let mut desc = BodyDesc3d::dynamic_at(DVec3::new(1., -2., 0.));
        desc.is_bullet = true;
        desc.linear_velocity = Y * 64.;
        let bullet = w.create_body(desc).unwrap();
        let mut bullet_shape = sphere(0.25);
        bullet_shape.enable_hit_events = true;
        let source = w.attach_shape(bullet, bullet_shape).unwrap();
        w.step(1. / 16.).unwrap();

        let y = w.body_transform(bullet).unwrap().p.y;
        let velocity = w.body_velocity(bullet).unwrap();
        let hits = w
            .events()
            .contacts
            .iter()
            .filter_map(|event| match event.kind {
                ContactEventKind::Hit { normal_impulse, .. } => {
                    assert!([event.shape_a, event.shape_b].contains(&source));
                    Some(normal_impulse)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(matches!(hits.as_slice(), [j] if *j > 0.), "{hits:?}");
        assert!(y <= -0.5 && velocity.0.y <= 0., "{y} {velocity:?}");
        (y.to_bits(), velocity, hits[0].to_bits())
    };
    assert_eq!(run(0.), run((1_u64 << 54) as f64));
}

#[test]
fn passive_dynamic_support_does_not_propagate_wakes_across_sleep_cycle() {
    #[derive(Clone)]
    struct PassivePair {
        owner: BodyId,
        passive: BodyId,
        coupled_ticks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }
    impl baryx_3d::UserConstraint for PassivePair {
        fn bodies(&self) -> &[BodyId] {
            std::slice::from_ref(&self.owner)
        }
        fn prepare_step(&mut self, ctx: &mut baryx_3d::ConstraintStageContext<'_>) {
            if ctx.live_supports().contains(&self.passive) {
                self.coupled_ticks
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    impl baryx_3d::UserConstraint3d for PassivePair {
        fn prevents_sleep(&self) -> bool {
            false
        }
        fn passive_dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
            out.push(self.passive);
        }
        fn row_count(&self) -> usize {
            1
        }
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
            (Vec3::ZERO, Vec3::ZERO)
        }
        fn encode_deterministic(
            &self,
            h: &mut baryx_foundation::hash::CanonicalHasher,
        ) -> Result<(), PhysicsError> {
            h.push_u64(self.owner.raw());
            h.push_u64(self.passive.raw());
            Ok(())
        }
    }

    let mut w = World3d::try_with_config(O, SolverConfig::default()).unwrap();
    let (a, _) = add(&mut w, BodyDesc3d::dynamic_at(X * -5.), sphere(0.3));
    let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(X * 5.), sphere(0.3));
    let coupled_ticks = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    w.register_user_constraint(PassivePair {
        owner: a,
        passive: b,
        coupled_ticks: coupled_ticks.clone(),
    })
    .unwrap();

    // Both bodies start awake, solve together, then settle into sleep.
    for _ in 0..120 {
        w.step(DT).unwrap();
    }
    assert!(
        coupled_ticks.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "awake passive pair should have solved together before sleeping"
    );
    assert_eq!(w.is_body_awake(a), Some(false));
    assert_eq!(w.is_body_awake(b), Some(false));

    // Waking owner `a` must NOT wake passive support `b` via a shared sleeping slab.
    w.wake_body(a).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(a), Some(true));
    assert_eq!(w.is_body_awake(b), Some(false));

    // Let `a` sleep again, then verify waking `b` does NOT wake `a`.
    for _ in 0..120 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.is_body_awake(a), Some(false));
    assert_eq!(w.is_body_awake(b), Some(false));
    w.wake_body(b).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    assert_eq!(w.is_body_awake(a), Some(false));
}

#[test]
fn shared_fixture_translation_preserves_box_penetration_in_either_order() {
    let run = |reverse: bool| {
        let mut w = world();
        let mut spawn = |right| {
            let mut shape = cuboid(Vec3::splat(0.5));
            shape.local_transform.p = X * 1_048_576.;
            add(
                &mut w,
                BodyDesc3d::dynamic_at(if right { X * 0.9375 } else { O }),
                shape,
            )
            .0
        };
        let mut bodies = [spawn(reverse), spawn(!reverse)];
        if reverse {
            bodies.reverse();
        }
        // Inspect the initial manifold before integration moves the boxes apart.
        struct Gaps(std::cell::Cell<[f32; 4]>);
        impl PhysicsHooks3d for Gaps {
            fn modify_solver_contacts(&self, contact: &mut SolverContact3d) {
                self.0.set(contact.separations);
            }
        }
        let gaps = Gaps(Default::default());
        w.step_with_hooks(DT, &baryx_3d::InlineScheduler, &gaps)
            .unwrap();
        assert_eq!(gaps.0.get(), [-0.0625; 4]);
        let result = bodies.map(|id| (w.body_transform(id).unwrap(), w.body_velocity(id).unwrap()));
        assert!(
            result[0].0.p.x < 0. && result[1].0.p.x > 0.9375,
            "{result:?}"
        );
        result
    };
    assert_eq!(run(false), run(true));
}

#[derive(Clone)]
struct DeckBlock {
    members: Vec<BodyId>,
    active: Option<BodyId>,
    passive: Vec<BodyId>,
    prevent: bool,
    budget: u32,
    callbacks: u32,
}
impl DeckBlock {
    fn new(body: BodyId) -> Self {
        Self {
            members: vec![body],
            active: None,
            passive: Vec::new(),
            prevent: false,
            budget: 0,
            callbacks: 0,
        }
    }
}
impl UserConstraint for DeckBlock {
    fn bodies(&self) -> &[BodyId] {
        &self.members
    }
    fn prepare_step(&mut self, c: &mut ConstraintStageContext<'_>) {
        self.budget = c.substeps;
        self.callbacks = 0;
    }
    fn prepare_substep(&mut self, c: &mut ConstraintStageContext<'_>) {
        assert_eq!(self.budget, c.substeps);
        assert_eq!(c.substep, self.callbacks);
        self.callbacks += 1;
    }
    fn store_impulses(&mut self, c: &ConstraintStageContext<'_>) {
        assert_eq!(self.budget, c.substeps);
    }
}
impl UserConstraint3d for DeckBlock {
    fn prevents_sleep(&self) -> bool {
        self.prevent
    }
    fn dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        out.extend(self.active);
    }
    fn passive_dynamic_support_bodies(&self, out: &mut Vec<BodyId>) {
        out.extend_from_slice(&self.passive);
    }
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (O, O)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(self.budget);
        h.push_u32(self.callbacks);
        Ok(())
    }
}
#[test]
fn manual_sleep_after_restore_follows_only_wake_edges() {
    let mut w = world();
    let [owner, active, passive] = [O, X, Y].map(|p| mass(&mut w, p, 1.));
    let mut block = DeckBlock::new(owner);
    block.active = Some(active);
    block.passive.push(passive);
    w.register_user_constraint(block).unwrap();
    w.step(DT).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    for restore in [false, true] {
        if restore {
            w.restore_snapshot(&snap).unwrap();
        }
        assert_eq!(w.stats().awake_island_count, 2);
        w.set_body_sleeping(owner, true).unwrap();
        assert_eq!(
            [owner, active, passive].map(|id| w.is_body_awake(id)),
            [Some(false), Some(false), Some(true)]
        );
    }
}
#[test]
fn moving_passive_support_does_not_delay_quiet_chassis_sleep() {
    let mut w = world();
    let [owner, deck] = [O, Y].map(|p| mass(&mut w, p, 1.));
    let mut block = DeckBlock::new(owner);
    block.passive.push(deck);
    w.register_user_constraint(block).unwrap();
    w.set_body_linear_velocity(deck, X).unwrap();
    for _ in 0..120 {
        w.step(DT).unwrap();
    }
    assert_eq!(w.is_body_awake(owner), Some(false));
    assert_eq!(w.is_body_awake(deck), Some(true));
}
#[test]
fn disabled_permanent_member_suppresses_wakes_and_sleep_veto() {
    let mut w = world();
    let [a, b, c] = [O, Y, X].map(|p| mass(&mut w, p, 1.));
    let mut block = DeckBlock::new(a);
    block.members.push(b);
    block.active = Some(c);
    block.prevent = true;
    let id = w.register_user_constraint(block).unwrap();
    w.set_body_enabled(b, false).unwrap();
    w.set_body_sleeping(c, true).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.user_constraint::<DeckBlock>(id).unwrap().callbacks, 0);
    assert_eq!(w.is_body_awake(c), Some(false));
    w.set_body_sleeping(a, true).unwrap();
}
#[cfg(feature = "std")]
#[test]
fn sleeping_chassis_cannot_synchronize_independent_deck_budgets() {
    let run = |mode, pool: &dyn TaskScheduler| {
        let mut w = World3d::try_with_config(
            O,
            SolverConfig {
                simd_mode: mode,
                ..config()
            },
        )
        .unwrap();
        let owner = mass(&mut w, O, 1.);
        let slow = mass(&mut w, X, 1.);
        let mut body = BodyDesc3d::dynamic_at(Y);
        body.extra_substeps = 3;
        let fast = w.create_body(body).unwrap();
        let mut bridge = DeckBlock::new(owner);
        bridge.passive.extend([fast, slow]);
        w.register_user_constraint(bridge).unwrap();
        let probe = w.register_user_constraint(DeckBlock::new(slow)).unwrap();
        w.step_with_scheduler(DT, pool).unwrap();
        assert_eq!(w.user_constraint::<DeckBlock>(probe).unwrap().callbacks, 4);
        w.set_body_sleeping(owner, true).unwrap();
        w.step_with_scheduler(DT, pool).unwrap();
        assert_eq!(w.user_constraint::<DeckBlock>(probe).unwrap().callbacks, 1);
        assert_eq!(w.is_body_awake(fast), Some(true));
        digest(&w)
    };
    let expected = run(SimdMode::Scalar4, &InlineScheduler);
    for n in 1..=16 {
        let pool = ResidentThreadPool::new(n);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(run(mode, &pool), expected);
        }
    }
}
#[test]
fn cancelled_distant_plane_offset_matches_local_bullet_stop() {
    let run = |height: f32| {
        let mut w = ccd();
        let mut ground = plane();
        ground.shape = Shape3d::HalfSpace(HalfSpace3d {
            normal: Y,
            offset: -height,
        });
        add(&mut w, BodyDesc3d::static_at(Y * height), ground);
        let (b, _) = add(&mut w, BodyDesc3d::dynamic_at(Y * 1.25), sphere(0.25));
        w.set_body_bullet(b, true).unwrap();
        w.set_body_linear_velocity(b, -Y * 150.).unwrap();
        w.step(DT).unwrap();
        pos(&w, b)
    };
    let local = run(0.);
    assert!(local.y > 0.2);
    assert_eq!(run(16_777_216.), local);
}

#[test]
fn visitor_crosses_sensor_after_its_carrier_hits_a_wall() {
    let mut w = ccd();
    let mut b = BodyDesc3d::dynamic_at(-X);
    b.linear_velocity = X * (4. / DT);
    b.is_bullet = true;
    let (carrier, _) = add(&mut w, b, sphere(0.1));
    let mut sensor = sphere(0.05);
    sensor.is_sensor = true;
    sensor.local_transform.p = Y * 2.;
    let sid = w.attach_shape(carrier, sensor).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(X * 0.2),
        cuboid(Vec3::splat(0.1)),
    );
    let (visitor, vid) = add(&mut w, BodyDesc3d::kinematic_at(Y), sphere(0.05));
    w.set_kinematic_target(visitor, Y * 2.5, Quat::IDENTITY)
        .unwrap();
    w.step(DT).unwrap();
    assert!(pos(&w, carrier).x.abs() < 0.01);
    assert_eq!(
        w.events()
            .sensors
            .iter()
            .filter(|e| e.sensor_shape == sid && e.visitor_shape == vid)
            .map(|e| e.entered)
            .collect::<Vec<_>>(),
        [true, false]
    );
}

#[test]
fn kinematic_carry_sweeps_non_bullet_dynamic_target() {
    let mut w = ccd();
    let (plate, _) = add(
        &mut w,
        BodyDesc3d::kinematic_at(-X * 2.),
        cuboid(Vec3::new(0.1, 1., 1.)),
    );
    let (carried, _) = add(&mut w, BodyDesc3d::dynamic_at(O), sphere(0.25));
    let (target, _) = add(&mut w, BodyDesc3d::dynamic_at(X * 1.5), sphere(0.25));
    w.set_kinematic_target(plate, X * 3., Quat::IDENTITY)
        .unwrap();
    w.step(DT).unwrap();
    let gap = pos(&w, target).x - pos(&w, carried).x;
    assert!(gap >= 0.49, "{gap}");
    assert!(vel(&w, target).x > 0.);
}

#[test]
fn serial_non_bullet_impact_precedes_resting_pair_in_binary_state() {
    let mut w = world();
    // A stationary kinematic keeps the serial finalizer active without a moving track.
    let (fast, fast_shape) = add(&mut w, BodyDesc3d::dynamic_at(-X * 2.), sphere(0.25));
    let (_, wall) = add(&mut w, BodyDesc3d::static_at(O), sphere(0.25));
    let (_, floor) = add(&mut w, BodyDesc3d::kinematic_at(Y * 5.), sphere(0.5));
    let (_, resting) = add(&mut w, BodyDesc3d::dynamic_at(Y * 6.), sphere(0.5));
    w.step(DT).unwrap();
    assert!(w.manifold_count(floor, resting) > 0);
    w.set_body_linear_velocity(fast, X * (4. / DT)).unwrap();
    w.step(DT).unwrap();
    assert!(
        w.events()
            .contacts
            .iter()
            .any(|e| e.shape_a == fast_shape && e.shape_b == wall)
    );
    assert!(w.manifold_count(floor, resting) > 0);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut copy = world();
    copy.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        copy.state_digest(DigestMode::ExactInternal).unwrap(),
        w.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[test]
fn crossing_kinematic_blocks_carry_with_linear_and_reused_awake_tree() {
    let run = |padding| {
        let mut w = ccd();
        let (plate, _) = add(
            &mut w,
            BodyDesc3d::kinematic_at(-X * 2.),
            cuboid(Vec3::new(0.1, 1., 1.)),
        );
        let (carried, _) = add(&mut w, BodyDesc3d::dynamic_at(O), sphere(0.25));
        let (blocker, obstacle) = add(
            &mut w,
            BodyDesc3d::kinematic_at(X * 1.5 - Y * 3.15),
            sphere(0.25),
        );
        for i in 0..padding {
            add(
                &mut w,
                BodyDesc3d::dynamic_at(Y * (10. + i as f32)),
                sphere(0.1),
            );
        }
        w.set_kinematic_target(plate, X * 3., Quat::IDENTITY)
            .unwrap();
        w.set_kinematic_target(blocker, X * 1.5 + Y * 1.85, Quat::IDENTITY)
            .unwrap();
        w.step(DT).unwrap();
        assert!(
            w.events()
                .contacts
                .iter()
                .any(|e| [e.shape_a, e.shape_b].contains(&obstacle)),
            "{:?}",
            pos(&w, carried)
        );
        (pos(&w, carried), vel(&w, carried))
    };
    assert_eq!(run(0), run(20));
}

#[test]
fn offset_sensor_follows_wall_slide_and_rejects_endpoint_chord() {
    for awake in [false, true] {
        let mut w = ccd();
        let mut body = BodyDesc3d::dynamic_at(-X);
        body.linear_velocity = (X + Y) * (4. / DT);
        body.is_bullet = true;
        let (carrier, _) = add(&mut w, body, sphere(0.1));
        let mut sensor = sphere(0.05);
        sensor.is_sensor = true;
        sensor.local_transform.p = Z * 2.;
        let sid = w.attach_shape(carrier, sensor).unwrap();
        add(
            &mut w,
            BodyDesc3d::static_at(X * 0.2),
            cuboid(Vec3::new(0.1, 5., 0.5)),
        );
        let visitors = [(-0.5, 0.5), (0., 2.), (-0.5, 2.)].map(|(x, y)| {
            let p = Vec3::new(x, y, 2.);
            add(
                &mut w,
                if awake {
                    BodyDesc3d::dynamic_at(p)
                } else {
                    BodyDesc3d::static_at(p)
                },
                sphere(0.05),
            )
            .1
        });
        w.step(DT).unwrap();
        assert!(
            (pos(&w, carrier) - Y * 4.).length() < 0.01,
            "{:?}",
            pos(&w, carrier)
        );
        let passes = visitors.map(|v| {
            w.events()
                .sensors
                .iter()
                .filter(|e| e.sensor_shape == sid && e.visitor_shape == v)
                .map(|e| e.entered)
                .collect::<Vec<_>>()
        });
        assert_eq!(
            passes,
            [vec![true, false], vec![true, false], vec![]],
            "awake={awake}"
        );
    }
}
