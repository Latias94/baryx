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
