use super::*;
#[test]
fn local_islands_match_global_stages_after_plan_reuse() {
    let mut world = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            enable_sleeping: false,
            enable_determinism_log: true,
            simd_mode: SimdMode::Scalar4,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    for i in 0..512 {
        let p = Vec3::X * (i as f32 * 2.);
        let mut d = BodyDesc3d::dynamic_at(p);
        d.extra_substeps = i % 2;
        d.angular_velocity = Vec3::Z;
        let id = world.create_body(d).unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap())),
            )
            .unwrap();
        world
            .create_joint(JointDesc3d::spherical(
                ground,
                id,
                JointFrame3d {
                    local_anchor_a: p + Vec3::Y * 0.2,
                    local_anchor_b: Vec3::Y * 0.2,
                    ..Default::default()
                },
            ))
            .unwrap();
    }
    let dt = 1. / 60.;
    world.step(dt).unwrap();
    assert_eq!(world.solver.w4.islands.count, 4);
    let mut snap = World3dSnapshot::default();
    world.capture_snapshot(&mut snap);
    world.step(dt).unwrap();
    let expected = world.state_digest(DigestMode::ExactInternal).unwrap();
    let stages = world.last_determinism_log().entries().to_vec();
    world.restore_snapshot(&snap).unwrap();
    // Re-establish the same topology, then bypass the cached group plan
    // for a full color-by-color reference step at the same tick.
    world.step(dt).unwrap();
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        expected
    );
    assert_eq!(world.last_determinism_log().entries(), stages);
    world.solver.w4.islands.count = 0;
    world.step(dt).unwrap();
    assert!(world.solver.w4.planned);
    let reference = world.state_digest(DigestMode::ExactInternal).unwrap();
    let log = world.last_determinism_log().entries().to_vec();
    world.restore_snapshot(&snap).unwrap();
    world.step(dt).unwrap();
    world.step(dt).unwrap();
    assert_eq!(world.solver.w4.islands.count, 4);
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        reference
    );
    assert_eq!(world.last_determinism_log().entries(), log);
}

#[test]
fn spherical_preset_keeps_positive_frequencies_soft() {
    let mut j = Joint::default();
    let a = Rigid::default();
    let b = Rigid {
        inv_mass: Vec3::splat(1.),
        ..Default::default()
    };
    for h in [1. / 120., 1. / 240., 1. / 480.] {
        for hz in [0., 12., 60., 200.] {
            j.hertz = hz;
            j.zeta = 0.65;
            j.prepare(Vec3::ZERO, &a, &b, h);
            let expected = if hz == 0. {
                Softness::from_hertz_zeta_with_cap(60., 2., h, 0.25)
            } else {
                Softness::from_hertz_zeta(hz, 0.65, h)
            };
            assert_eq!(j.soft, expected);
        }
    }
}
#[test]
fn static_and_dynamic_nyquist_caps() {
    let cfg = SolverConfig::default();
    let h = 1. / 240.;
    let [dynamic, ground] = contact_softness(cfg, h);
    assert_eq!(
        dynamic,
        Softness::from_hertz_zeta_with_cap(cfg.contact_hertz, cfg.contact_damping_ratio, h, 0.125)
    );
    assert_eq!(
        ground,
        Softness::from_hertz_zeta_with_cap(
            cfg.contact_hertz * 2.,
            cfg.contact_damping_ratio,
            h,
            0.25
        )
    );
    assert_ne!(dynamic, ground);
}
#[test]
fn locked_cube_opposite_levers_have_inclusive_boundary() {
    // Unit inverse inertia about X, translation locked, opposing Z levers.
    let s = Scalar4Token;
    let one = X::splat(s, 1.);
    let [x, y] = normal_block(s, one, -one, one, one, -one);
    for (a, b) in x.lanes::<4>().into_iter().zip(y.lanes::<4>()) {
        assert_eq!((a, b), (1., 0.));
        assert_eq!((a - b - 1., b - a + 1.), (0., 0.));
    }
}
#[test]
fn complementary_sets_are_lane_local() {
    let s = Scalar4Token;
    let cols = |v: [f32; 4]| X::load::<4>(s, |i| v[i]);
    let [x, y] = normal_block(
        s,
        cols([2.; 4]),
        cols([1.; 4]),
        cols([2.; 4]),
        cols([-1., 2., 0., 3.]),
        cols([0., 0., 2., 3.]),
    );
    assert_eq!(x.lanes::<4>(), [0., 1., 0., 1.]);
    assert_eq!(y.lanes::<4>(), [0., 0., 1., 1.]);
    let one = X::splat(s, 1.);
    let [x, y] = normal_block(s, one, one, one, one, one);
    assert_eq!(x.lanes::<4>(), [0.5; 4]);
    assert_eq!(y.lanes::<4>(), [0.5; 4]);
}
#[test]
fn m2_02_block_lcp_f32_rounding_counterexample_never_drops_support() {
    // Exact f32 counterexample from M2-02 where interior and single-row rounding
    // previously caused both normal impulses to drop to (0, 0).
    fn run_with<S: Simd>(s: S) -> (f32, f32) {
        let [p, q] = normal_block(
            s,
            X::splat(s, 73.67348),
            X::splat(s, 54.841255),
            X::splat(s, 67.70228),
            X::splat(s, 8.78519),
            X::splat(s, 6.539543),
        );
        (p.lanes::<4>()[0], q.lanes::<4>()[0])
    }
    let scalar = run_with(Scalar4Token);
    assert!(
        scalar.0 > 0.1 && scalar.0 < 0.13 && scalar.1 >= 0.0,
        "unexpected LCP solution: {scalar:?}"
    );
    let res0 = 73.67348 * scalar.0 + 54.841255 * scalar.1 - 8.78519;
    let res1 = 54.841255 * scalar.0 + 67.70228 * scalar.1 - 6.539543;
    assert!(
        abs_f32(res0) < 1e-4 && res1 >= -1e-4,
        "res=({res0}, {res1})"
    );
    struct Parity;
    impl SimdDispatch for Parity {
        type Output = (f32, f32);
        fn call<S: Simd>(self, s: S) -> (f32, f32) {
            let [p, q] = normal_block(
                s,
                X::splat(s, 73.67348),
                X::splat(s, 54.841255),
                X::splat(s, 67.70228),
                X::splat(s, 8.78519),
                X::splat(s, 6.539543),
            );
            let mut pb = [0.; 8];
            let mut qb = [0.; 8];
            s.store_f32s(p.1, &mut pb[..S::LANES]);
            s.store_f32s(q.1, &mut qb[..S::LANES]);
            (pb[0], qb[0])
        }
    }
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let out = dispatch_simd(SimdLevel::resolve(mode), Parity);
        assert_eq!(out, scalar, "SIMD parity mismatch for {mode:?}");
    }
}
#[test]
fn prepare_counts_logical_rows_including_overflow() {
    fn counts<const W: usize>() -> (usize, usize) {
        let mut storage = Storage::<W, Anchors<W>>::default();
        for i in 0..9 {
            storage.push(i, i % W == 0 || i >= 7);
        }
        (storage.active, storage.len)
    }
    assert_eq!(counts::<4>(), (9, 4));
    assert_eq!(counts::<8>(), (9, 3));
}

#[cfg(test)]
mod refresh_tests {
    use super::*;
    #[test]
    fn anisotropic_refresh_dispatch_counts_constraints_even_in_sparse_batches() {
        fn parallel<const W: usize>(active: usize, minimum: usize) -> bool {
            let mut storage = Storage::<W, Anchors<W>>::default();
            for i in 0..active {
                storage.push(i, i % 3 == 0);
            }
            storage.len > storage.mass_chunk(minimum)
        }
        for (count, minimum, expected) in [
            (90, 1, false),
            (128, 1, false),
            (129, 1, true),
            (160, 161, false),
            (161, 161, true),
        ] {
            assert_eq!(parallel::<4>(count, minimum), expected);
            assert_eq!(parallel::<8>(count, minimum), expected);
        }
    }
}

#[test]
fn body_mobility_world_matches_try_inverse_mass_at_point() {
    let mut world = World3d::new();
    let static_id = world
        .create_body(BodyDesc3d::static_at(Vec3::new(1.0, 2.0, 3.0)))
        .unwrap();
    let (s_com, s_im, s_ii) = world.body_mobility_world(static_id).unwrap();
    assert_eq!(s_com, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(s_im, Vec3::ZERO);
    assert_eq!(s_ii, SymMat3::ZERO);

    let mut desc = BodyDesc3d::dynamic_at(Vec3::new(2.0, 3.0, -1.0));
    desc.rotation = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize_or_zero(), 0.7);
    let dyn_id = world.create_body(desc).unwrap();
    let mut shape = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(0.5, 1.0, 2.0)).unwrap(),
    ));
    shape.local_transform.p = Vec3::new(0.25, -0.5, 0.75);
    world.attach_shape(dyn_id, shape).unwrap();

    let (com, inv_mass, inv_i) = world.body_mobility_world(dyn_id).unwrap();
    assert!(inv_mass.x > 0.0 && inv_mass.y == inv_mass.x && inv_mass.z == inv_mass.x);
    for (p, n) in [
        (com + Vec3::new(0.3, -0.4, 0.8), Vec3::X),
        (com + Vec3::new(-1.1, 0.2, 0.5), Vec3::new(1.0, 1.0, -1.0)),
    ] {
        let dir = n.normalize_or_zero();
        let t = (p - com).cross(dir);
        let from_mobility = dir.dot(Vec3::new(
            dir.x * inv_mass.x,
            dir.y * inv_mass.y,
            dir.z * inv_mass.z,
        )) + t.dot(inv_i.mul_vec3(t));
        let from_query = world.try_inverse_mass_at_point(dyn_id, p, dir).unwrap();
        assert!(abs_f32(from_mobility - from_query) < 1e-6);
    }

    // Partial translation lock zeroes only the locked axis.
    world
        .set_body_locked_axes(dyn_id, LockedAxes3d::LOCK_LIN_Y)
        .unwrap();
    let (_, partial_im, _) = world.body_mobility_world(dyn_id).unwrap();
    assert!(partial_im.x > 0.0 && partial_im.y == 0.0 && partial_im.z > 0.0);

    // Fully locked translation reports inv_mass == Vec3::ZERO.
    world
        .set_body_locked_axes(dyn_id, LockedAxes3d::TRANSLATION_LOCKED)
        .unwrap();
    let (_, locked_im, _) = world.body_mobility_world(dyn_id).unwrap();
    assert_eq!(locked_im, Vec3::ZERO);

    // Invalid handle returns None.
    world.destroy_body(dyn_id).unwrap();
    assert!(world.body_mobility_world(dyn_id).is_none());
}

#[cfg(feature = "articulation")]
#[test]
fn set_articulation_link_external_wrench_is_o1_wakes_and_preserves_query_epoch() {
    use crate::articulation::{
        ArticulationJoint, ArticulationTree, Base, JointState, LinkBody, SpatialVec6,
    };

    let mut world = World3d::new();
    world.set_gravity(Vec3::ZERO).unwrap();
    let mut tree = ArticulationTree::new(
        Base::Floating(LinkBody::from_diagonal(2.0, Vec3::ZERO, Vec3::splat(0.5))),
        Transform3::IDENTITY,
    )
    .unwrap();
    let child_idx = tree
        .add_link(
            0,
            Transform3 {
                p: Vec3::X,
                q: Quat::IDENTITY,
            },
            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.25)),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let art_id = world.create_articulation(tree).unwrap();
    let root = world.articulation_link(art_id, 0).unwrap();
    let child = world.articulation_link(art_id, child_idx).unwrap();
    world
        .attach_articulation_shape(
            root,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();

    // Let the zero-gravity tree fall asleep.
    for _ in 0..120 {
        world.step(1.0 / 60.0).unwrap();
    }
    assert_eq!(world.is_articulation_sleeping(art_id), Some(true));

    // Reject non-finite wrench without waking or dirtying queries.
    let epoch_before = world.epoch;
    let dirty_before = world.dirty;
    assert_eq!(
        world.set_articulation_link_external_wrench(
            child,
            SpatialVec6 {
                linear: Vec3::new(f32::NAN, 0.0, 0.0),
                angular: Vec3::ZERO,
            },
        ),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(world.is_articulation_sleeping(art_id), Some(true));
    assert_eq!(world.epoch, epoch_before);
    assert_eq!(world.dirty, dirty_before);

    // Valid wrench wakes tree without bumping query epoch or marking dirty.
    world
        .set_articulation_link_external_wrench(
            child,
            SpatialVec6 {
                linear: Vec3::new(0.0, 12.0, 0.0),
                angular: Vec3::new(0.0, 0.0, 3.0),
            },
        )
        .unwrap();
    assert_eq!(world.is_articulation_sleeping(art_id), Some(false));
    assert_eq!(world.epoch, epoch_before);
    assert_eq!(world.dirty, dirty_before);

    world.step(1.0 / 60.0).unwrap();
    let vel = world.articulation_link_velocity(child).unwrap();
    assert!(vel.linear.y > 0.01 && vel.angular.z > 0.01);
}

#[test]
fn spherical_kernel_and_parallel_store_preserve_cross_isa_and_thread_parity() {
    let build = |mode: SimdMode| {
        let mut world = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                enable_sleeping: false,
                simd_mode: mode,
                min_parallel_color_constraints: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let anchor = world
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, 10.0, 0.0)))
            .unwrap();
        let mut prev_row = Vec::new();
        for x in 0..10 {
            let mut row = Vec::new();
            for z in 0..10 {
                let p = Vec3::new(x as f32 * 0.5, 10.0 - z as f32 * 0.5, 0.0);
                let mut d = BodyDesc3d::dynamic_at(p);
                d.linear_velocity = Vec3::new(0.1 * x as f32, 0.0, 0.2 * z as f32);
                let id = world.create_body(d).unwrap();
                world
                    .attach_shape(
                        id,
                        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.15).unwrap())),
                    )
                    .unwrap();
                if z == 0 {
                    world
                        .create_joint(JointDesc3d::spherical(
                            anchor,
                            id,
                            JointFrame3d {
                                local_anchor_a: Vec3::new(x as f32 * 0.5, 0.0, 0.0),
                                local_anchor_b: Vec3::ZERO,
                                ..Default::default()
                            },
                        ))
                        .unwrap();
                } else {
                    let up = row[z - 1];
                    world
                        .create_joint(JointDesc3d::spherical(
                            up,
                            id,
                            JointFrame3d {
                                local_anchor_a: Vec3::new(0.0, -0.25, 0.0),
                                local_anchor_b: Vec3::new(0.0, 0.25, 0.0),
                                ..Default::default()
                            },
                        ))
                        .unwrap();
                }
                if x > 0 {
                    let left = prev_row[z];
                    let mut j = JointDesc3d::spherical(
                        left,
                        id,
                        JointFrame3d {
                            local_anchor_a: Vec3::new(0.25, 0.0, 0.0),
                            local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
                            ..Default::default()
                        },
                    );
                    if (x + z) % 7 == 0 {
                        j.hertz = 12.0;
                        j.zeta = 0.7;
                    }
                    world.create_joint(j).unwrap();
                }
                row.push(id);
            }
            prev_row = row;
        }
        world
    };
    let mut scalar = build(SimdMode::Scalar4);
    for _ in 0..8 {
        scalar.step(1.0 / 60.0).unwrap();
    }
    let expected = scalar.state_digest(DigestMode::ExactInternal).unwrap();
    for mode in [SimdMode::Wide4, SimdMode::Auto] {
        let mut w = build(mode);
        for _ in 0..8 {
            w.step(1.0 / 60.0).unwrap();
        }
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            expected,
            "SIMD mode {mode:?} diverged from Scalar4"
        );
    }
    #[cfg(feature = "std")]
    {
        let pool = baryx_core::scheduler::ResidentThreadPool::new(4);
        let mut w = build(SimdMode::Auto);
        for _ in 0..8 {
            w.step_with_scheduler(1.0 / 60.0, &pool).unwrap();
        }
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            expected,
            "4-worker parallel spherical solve/store diverged from 1-worker Scalar4"
        );
    }
}
