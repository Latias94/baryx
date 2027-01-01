use super::*;

#[test]
fn paired_rows_accept_both_corner_domains_in_order() {
    for from_a in [false, true] {
        let mut m = Manifold3d::default();
        for (i, p) in m.points.iter_mut().enumerate() {
            p.feature_id = FeatureId3d::box_corner(26, from_a, i as u8);
        }
        assert!(batch::paired_corners(&m));
        m.points.swap(1, 2);
        assert!(!batch::paired_corners(&m));
    }
}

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
    world.solver.w4.islands.global_count = 512;
    world.solver.w4.planned = false;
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
                Softness::rigid_joint(h)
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
            storage.push(i, i % W == 0 || i >= 7).unwrap();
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
                storage.push(i, i % 3 == 0).unwrap();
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

#[test]
fn direct_columns_match_general_prepare_bit_for_bit() {
    fn bits(p: &Patch<4>, cold: &PatchCold<4>) -> Vec<u32> {
        let mut result = Vec::new();
        let mut col = |c: Column<4>| result.extend(c.0.map(f32::to_bits));
        for t in [p.normal, p.center_ra, p.center_rb, p.u] {
            for c in t.0 {
                col(c);
            }
        }
        for c in [
            p.tangent_u,
            p.tangent_v,
            p.spin,
            p.friction,
            p.coupling[0],
            p.coupling[1],
            p.peak,
            p.count,
            p.paired,
            p.tangent_mass_xx,
            p.tangent_mass_xy,
            p.tangent_mass_yy,
            p.spin_mass,
        ] {
            col(c);
        }
        for pt in p.points {
            for c in pt.ra.0.into_iter().chain(pt.rb.0).chain([
                pt.separation,
                pt.arm,
                pt.mass,
                pt.lambda,
            ]) {
                col(c);
            }
        }
        {
            for c in [
                cold.balanced,
                cold.soft_bias_rate,
                cold.soft_mass_scale,
                cold.soft_impulse_scale,
            ] {
                col(c);
            }
        }
        result.extend(p.soft_scalar.map(f32::to_bits));
        result.push(p.max_points as u32);
        result.extend(
            [
                p.has_soft,
                p.uniform_soft,
                p.has_paired,
                p.has_balanced,
                p.resistance,
                p.any_measure,
                p.has_restitution,
                p.has_skin_radius,
                p.has_rolling,
                p.has_twist,
                p.has_speed,
            ]
            .map(u32::from),
        );
        result
    }
    let mut seed = 37u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    let mut vector = || Vec3::new(random(), random(), random());
    let mut direct = Patch::<4>::default();
    let mut direct_cold = PatchCold::default();
    let mut reference_cold = PatchCold::default();
    let mut reference = Patch::<4>::default();
    for round in 0..128 {
        direct.reset(&mut direct_cold, 4).unwrap();
        reference.reset(&mut reference_cold, 4).unwrap();
        for i in 0..4 {
            let count = 1 + (i + round) % 4;
            let static_a = round % 2 == 0;
            let balanced = round % 8 == 0;
            let a = Rigid {
                rotation: Quat::IDENTITY,
                inv_mass: if static_a {
                    Vec3::ZERO
                } else {
                    Vec3::splat(0.3)
                },
                inv_i: SymMat3::from_diagonal(Vec3::splat(if static_a { 0. } else { 1.7 })),
                ..Default::default()
            };
            let full_b = static_a && round % 4 == 0;
            let b = Rigid {
                rotation: if balanced {
                    Quat::IDENTITY
                } else {
                    Quat::from_axis_angle(Vec3::X, vector().y)
                },
                inv_mass: Vec3::splat(0.75),
                inv_i: if full_b {
                    SymMat3 {
                        xx: 1.,
                        xy: 0.2,
                        xz: 0.3,
                        yy: 2.,
                        yz: 0.1,
                        zz: 3.,
                    }
                } else {
                    SymMat3::from_diagonal(Vec3::splat(2.4))
                },
                ..Default::default()
            };
            let mut m = Manifold3d {
                point_count: count as u8,
                normal: if balanced {
                    Vec3::Y
                } else {
                    vector().normalize_or_zero()
                },
                ..Default::default()
            };
            let base = vector();
            let normal = m.normal;
            let h_lane = 1. / (60. + i as f32);
            let base_soft =
                contact_softness(SolverConfig::default(), h_lane)[usize::from(static_a)];
            let scale = if round % 3 == 0 { 0.6 } else { 1. };
            let paired = count == 4 && round % 3 != 1;
            let soft = policy::patch_softness(base_soft, paired, h_lane);
            let lambda = [0.1, 0.2, 0.03, 0.5];
            let mut c = Contact {
                count,
                normal: m.normal,
                paired,
                tangent: vector(),
                spin: vector().x,
                friction: 0.7,
                ..Default::default()
            };
            for (k, p) in m.points_mut().iter_mut().enumerate() {
                p.local_anchor_a = if balanced { Vec3::Y } else { vector() };
                p.local_anchor_b = if balanced { -Vec3::Y } else { vector() };
                p.separation = normal.dot(base + (p.local_anchor_b - p.local_anchor_a));
                c.points[k].separation = p.separation;
                c.points[k].local = [p.local_anchor_a, p.local_anchor_b];
                c.points[k].lambda = flush_subnormal_f32(lambda[k] * scale);
            }
            let mode = [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto][round % 3];
            direct
                .prepare_direct(
                    &mut direct_cold,
                    i,
                    &m,
                    &a,
                    &b,
                    static_a,
                    full_b,
                    soft,
                    c.friction,
                    paired,
                    &lambda,
                    scale,
                    c.tangent,
                    c.spin,
                    mode,
                )
                .unwrap();
            c.prepare(
                &a,
                &b,
                soft,
                static_a,
                a.inv_i.xx,
                if full_b { -1. } else { b.inv_i.xx },
                mode,
            );
            reference.pack(&mut reference_cold, i, &c).unwrap();
        }
        assert_eq!(
            bits(&direct, &direct_cold),
            bits(&reference, &reference_cold),
            "round {round}"
        );
    }
}

#[test]
fn static_and_dynamic_pairs_share_a_partition() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            simd_mode: SimdMode::Scalar4,
            enable_determinism_log: false,
            ..Default::default()
        },
    )
    .unwrap();
    let ground = world.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
    world
        .attach_shape(
            ground,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(256., 1., 1.)).unwrap(),
            )),
        )
        .unwrap();
    for i in 0..65 {
        let id = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 2., 0.4, 0.)))
            .unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap())),
            )
            .unwrap();
    }
    world.step(1. / 60.).unwrap();
    assert_eq!(world.solver.w4.islands.count, 1);
    assert_eq!(world.solver.w4.islands.groups[0].contacts.active, 65);
    let id = world
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0., 1., 0.)))
        .unwrap();
    world
        .attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap())),
        )
        .unwrap();
    world.step(1. / 60.).unwrap();
    assert_eq!(world.solver.w4.islands.count, 1);
    assert_eq!(world.solver.w4.islands.groups[0].contacts.active, 66);
    assert_eq!(world.solver.w4.contacts.active, 0);
    assert!(world.solver.w4.planned);
}

#[test]
fn link_order_and_suppression_survive_equal_length_replacement_and_restore() {
    let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
    let fixed = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut ids = Vec::new();
    let mut joints = Vec::new();
    for i in 0..4 {
        let p = Vec3::X * (i as f32 * 3.);
        let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap())),
        )
        .unwrap();
        ids.push(id);
        if i < 3 {
            let frame = JointFrame3d {
                local_anchor_a: p,
                ..Default::default()
            };
            joints.push(
                w.create_joint(JointDesc3d::spherical(fixed, id, frame))
                    .unwrap(),
            );
        }
    }
    let check = |w: &mut World3d, expected: &[BodyId]| {
        w.step(1. / 60.).unwrap();
        assert!(w.broad.candidates.is_empty());
        assert!(w.s.links.is_sorted_by_key(|j| j.id));
        assert!(!w.broad.link_order.suppressed_dirty && !w.broad.link_order.links_order_dirty);
        let mut pairs: Vec<_> = expected.iter().map(|&id| sorted(fixed, id)).collect();
        pairs.sort_unstable();
        assert_eq!(w.broad.suppressed, pairs);
    };
    check(&mut w, &ids[..3]);
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    w.set_joint_collide_connected(joints[1], true).unwrap();
    check(&mut w, &[ids[0], ids[2]]);
    w.destroy_joint(joints[0]).unwrap();
    w.create_joint(JointDesc3d::spherical(
        fixed,
        ids[3],
        JointFrame3d {
            local_anchor_a: Vec3::X * 9.,
            ..Default::default()
        },
    ))
    .unwrap();
    check(&mut w, &ids[2..]);
    w.restore_snapshot(&snap).unwrap();
    check(&mut w, &ids[..3]);
    w.set_body_sleeping(ids[1], true).unwrap();
    check(&mut w, &[ids[0], ids[2]]);
    w.wake_body(ids[1]).unwrap();
    check(&mut w, &ids[..3]);
    w.destroy_body(ids[0]).unwrap();
    check(&mut w, &ids[1..3]);
}

#[test]
fn canonical_prefix_replay_matches_every_bucket_and_mask() {
    let mut world = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let fixed = world.create_body(BodyDesc3d::static_at(-Vec3::Y)).unwrap();
    world
        .attach_shape(
            fixed,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(100., 1., 2.)).unwrap(),
            )),
        )
        .unwrap();
    let mut ids = Vec::new();
    for i in 0..40 {
        let id = world
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(i as f32, 0.5, 0.)))
            .unwrap();
        world
            .attach_shape(
                id,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
        ids.push(id);
    }
    for &id in &ids[1..] {
        let mut d = JointDesc3d::spherical(
            ids[0],
            id,
            JointFrame3d {
                local_anchor_a: world.body_transform(id).unwrap().p
                    - world.body_transform(ids[0]).unwrap().p,
                ..Default::default()
            },
        );
        d.collide_connected = true;
        world.create_joint(d).unwrap();
    }
    let mut partial = false;
    for i in 0..12 {
        // Keep every ground pair in the prefix. Only the last dynamic
        // pair toggles, before the joint suffix and its serial spill.
        let pos = Vec3::new(if i % 2 == 0 { 39. } else { 39.1 }, 0.5, 0.);
        world
            .sync_body_transform(ids[39], pos, Quat::IDENTITY, false)
            .unwrap();
        world.step(1. / 60.).unwrap();
        let t = &world.solver.prepared.topology;
        let mut full = ConstraintGraph::new();
        for (k, p) in t.groups.edges.iter().enumerate() {
            let (ids, n) = owners(p.slots[0], p.slots[1]);
            full.try_add_contact(k as u32, &ids[..n]).unwrap();
        }
        for (k, p) in t.joints.iter().enumerate() {
            let (ids, n) = owners(p.slots[0], p.slots[1]);
            full.try_add_joint(k as u32, &ids[..n]).unwrap();
        }
        let actual = &world.solver.graph;
        assert_eq!(actual.body_color_masks(), full.body_color_masks());
        assert_eq!(actual.colors(), full.colors());
        assert_eq!(actual.dynamic_overflow(), full.dynamic_overflow());
        assert_eq!(actual.static_overflow(), full.static_overflow());
        partial |= !world.profile.reused_solver_plan && world.profile.reused_color_rows > 0;
    }
    assert!(partial);
}

#[test]
fn shrinking_local_lanes_are_inert_beside_global_bodies() {
    fn check<const W: usize>(plan: &PartitionedIslandPlan<W>) {
        assert_eq!(plan.global_count, 1);
        let b = &plan.groups[0].spherical.items[0];
        assert_eq!(b.len, 1);
        for i in b.len..W {
            assert_eq!(b.b.linear_x.0[i], 0.);
            assert_eq!(b.b.angular_xx.0[i], 0.);
        }
    }
    let run = |mode, scheduler: &dyn TaskScheduler, mixed: bool| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let a = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        if mixed {
            w.create_body(BodyDesc3d::kinematic_at(Vec3::Y)).unwrap();
        }
        let mut ids = Vec::new();
        for i in 0..if mixed { 8 } else { 1 } {
            let p = Vec3::X * (i as f32 * 2.);
            let b = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            ids.push(b);
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
            )
            .unwrap();
            w.create_joint(JointDesc3d::spherical(
                a,
                b,
                JointFrame3d {
                    local_anchor_a: p + Vec3::Y * 0.1,
                    ..Default::default()
                },
            ))
            .unwrap();
        }
        w.step_with_scheduler(1. / 60., scheduler).unwrap();
        for &id in &ids[1..] {
            w.destroy_body(id).unwrap();
        }
        w.step_with_scheduler(1. / 60., scheduler).unwrap();
        if mixed {
            if w.solver.w4.islands.count > 0 {
                check(&w.solver.w4.islands)
            } else {
                check(&w.solver.w8.islands)
            }
        }
        (
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            (w.body_transform(ids[0]), w.body_velocity(ids[0])),
        )
    };
    let expected = run(SimdMode::Scalar4, &InlineScheduler, true);
    assert_eq!(
        expected.1,
        run(SimdMode::Scalar4, &InlineScheduler, false).1
    );
    for mode in [
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(expected, run(mode, &InlineScheduler, true));
        #[cfg(feature = "std")]
        assert_eq!(expected, run(mode, &ResidentThreadPool::new(8), true));
    }
}

#[test]
fn mesh_drop_steady_contacts_use_independent_static_batches() {
    // One period of the benchmark terrain in debug, the full 4k drop in release.
    let (nx, nz) = if cfg!(debug_assertions) {
        (16, 4)
    } else {
        (128, 128)
    };
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for z in 0..=nz {
        for x in 0..=nx {
            let height = ((x % 16) as i32 - 8).unsigned_abs().max(2) as f32 / 16.;
            vertices.push(Vec3::new(x as f32, height, z as f32));
            if x < nx && z < nz {
                let a = z * (nx + 1) + x;
                let b = a + nx + 1;
                faces.extend(if (x + z) % 2 == 0 {
                    [[a, b, a + 1], [a + 1, b, b + 1]]
                } else {
                    [[a, b, b + 1], [a, b + 1, a + 1]]
                });
            }
        }
    }
    let mut w = World3d::try_with_config(
        -Vec3::Y * 9.81,
        SolverConfig {
            enable_sleeping: false,
            simd_mode: SimdMode::Wide4,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mesh = TriMesh3d::try_new(vertices, faces).unwrap();
    let mut ground = ShapeDesc3d::new(Shape3d::TriMesh(Arc::new(mesh)));
    ground.friction = 0.6;
    w.attach_shape(floor, ground).unwrap();
    for z in (1..nz).step_by(2) {
        for x in (1..nx).step_by(2) {
            let p = Vec3::new(x as f32, 3., z as f32);
            let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            let mut shape = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.18, 0.65, 0.18)).unwrap(),
            ));
            shape.friction = 0.6;
            shape.filter = CollisionFilter::new(2, 1);
            w.attach_shape(id, shape).unwrap();
        }
    }
    for tick in 0..180 {
        w.step(1. / 60.).unwrap();
        if tick >= 168 {
            let plan = &w.solver.w4.islands;
            assert_eq!(plan.count, (nx as usize * nz as usize / 4).div_ceil(128));
            assert!(w.solver.tracks.samples.is_empty());
            assert!(
                plan.groups[..plan.count].iter().all(|g| {
                    g.fused
                        && g.contacts.items[..g.contacts.len]
                            .iter()
                            .all(|b| independent_static::selected(b, g.fused_states))
                }),
                "tick {tick}"
            );
        }
    }
}

#[test]
fn independent_static_fuses_multi_manifold_ridge_contacts_with_bit_exact_parity() {
    // Mixed terrain with a flat shelf + steep V-valley so a 10-body batch mixes
    // single-manifold and multi-manifold (`extra_len > 0`) dynamic lanes across
    // both W4 and W8 SIMD groups, varied friction, and rollback replay.
    let mesh = Arc::new(
        TriMesh3d::try_new(
            alloc::vec![
                Vec3::new(-4., 0.5, -25.),
                Vec3::new(-4., 0.5, 25.),
                Vec3::new(0., 0., -25.),
                Vec3::new(0., 0., 25.),
                Vec3::new(4., 0.5, -25.),
                Vec3::new(4., 0.5, 25.),
                Vec3::new(4., 0.5, -25.),
                Vec3::new(4., 0.5, 25.),
                Vec3::new(12., 0.5, -25.),
                Vec3::new(12., 0.5, 25.),
            ],
            alloc::vec![
                [0, 1, 2],
                [2, 1, 3],
                [2, 3, 4],
                [4, 3, 5],
                [6, 7, 8],
                [8, 7, 9],
            ],
        )
        .unwrap(),
    );
    let run = |mode: SimdMode, sched: &dyn baryx_core::scheduler::TaskScheduler, det_log: bool| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                enable_sleeping: false,
                enable_determinism_log: det_log,
                simd_mode: mode,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        w.attach_shape(floor, ShapeDesc3d::new(Shape3d::TriMesh(mesh.clone())))
            .unwrap();
        let box_shape = Shape3d::Box(Box3d::try_new(Vec3::new(0.4, 0.2, 0.3)).unwrap());
        // 12 independent non-overlapping boxes: k=0,2,4,6 straddle the V-valley (extra_len > 0)
        // while k=1,3,5,7 and k=8..12 sit on the flat shelf (extra_len == 0), so both W4 and W8
        // exercise mixed single+multi lanes inside one batch AND a pure single-manifold batch.
        for k in 0..12 {
            let z = (k as f32 - 5.5) * 3.5;
            let (x, y) = if k < 8 && k % 2 == 0 {
                (0.0, 0.22)
            } else {
                (8.0, 0.72)
            };
            let id = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, y, z)))
                .unwrap();
            let mut desc = ShapeDesc3d::new(box_shape.clone());
            desc.friction = 0.35 + 0.04 * k as f32;
            w.attach_shape(id, desc).unwrap();
            w.set_body_velocity(
                id,
                Vec3::new(0.05 * (k as f32 - 5.5), 0.0, 0.0),
                Vec3::new(0.2, 0.3, -0.15),
            )
            .unwrap();
        }
        let use_w8 = baryx_foundation::simd::SimdLevel::resolve(crate::world::solver_mode(mode))
            .lanes()
            == 8;
        let mut saw_multi_fused = false;
        let mut saw_single_and_multi = false;
        let mut snap = Snapshot::default();
        for tick in 0..30 {
            if tick == 15 {
                w.capture_snapshot(&mut snap);
            }
            w.step_with_scheduler(1. / 60., sched).unwrap();
            if !det_log {
                let (has_multi, has_single) = if use_w8 {
                    let plan = &w.solver.w8.islands;
                    let mut m = false;
                    let mut s = false;
                    for g in &plan.groups[..plan.count] {
                        if g.fused {
                            for b in &g.contacts.items[..g.contacts.len] {
                                if independent_static::selected(b, g.fused_states) {
                                    m |= b.data.extra_len > 0;
                                    s |= b.data.extra_len == 0;
                                }
                            }
                        }
                    }
                    (m, s)
                } else {
                    let plan = &w.solver.w4.islands;
                    let mut m = false;
                    let mut s = false;
                    for g in &plan.groups[..plan.count] {
                        if g.fused {
                            for b in &g.contacts.items[..g.contacts.len] {
                                if independent_static::selected(b, g.fused_states) {
                                    m |= b.data.extra_len > 0;
                                    s |= b.data.extra_len == 0;
                                }
                            }
                        }
                    }
                    (m, s)
                };
                saw_multi_fused |= has_multi;
                saw_single_and_multi |= has_multi && has_single;
            }
        }
        if !det_log {
            assert!(
                saw_multi_fused && saw_single_and_multi,
                "expected fused IndependentStaticBatch mixing extra_len == 0 and > 0 (mode={mode:?})"
            );
        }
        let end_digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        // Verify exact rollback replay from tick 15 matches tick 30 bit-for-bit.
        w.restore_snapshot(&snap).unwrap();
        for _ in 15..30 {
            w.step_with_scheduler(1. / 60., sched).unwrap();
        }
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            end_digest,
            "rollback replay diverged (mode={mode:?})"
        );
        end_digest
    };
    let inline = baryx_core::scheduler::InlineScheduler;
    let oracle_unfused = run(SimdMode::Scalar4, &inline, true);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(
            run(mode, &inline, false),
            oracle_unfused,
            "mode={mode:?} inline"
        );
        #[cfg(feature = "std")]
        {
            let pool = ResidentThreadPool::new(4);
            assert_eq!(run(mode, &pool, false), oracle_unfused, "mode={mode:?} w=4");
        }
    }
}

#[test]
fn mixed_patch_softness_locked_hinges_and_parallel_clusters_match_across_simd_and_workers() {
    // 48 independent clusters exceeding `min_parallel_color_constraints = 32` mixing:
    // 1-pt spheres, 2-pt capsules, 4-pt paired boxes (balanced + offset + high mass ratio),
    // 4-pt unpaired ConvexHulls (including LOCK_ROT), and LOCK_LIN_Y hinges.
    let cube_pts = [
        Vec3::new(-0.5, -0.5, -0.5),
        Vec3::new(0.5, -0.5, -0.5),
        Vec3::new(0.5, 0.5, -0.5),
        Vec3::new(-0.5, 0.5, -0.5),
        Vec3::new(-0.5, -0.5, 0.5),
        Vec3::new(0.5, -0.5, 0.5),
        Vec3::new(0.5, 0.5, 0.5),
        Vec3::new(-0.5, 0.5, 0.5),
    ];
    let hull = Arc::new(ConvexHull3d::try_from_points(&cube_pts, 0.0).unwrap());
    let run = |mode: SimdMode, sched: &dyn TaskScheduler| {
        let mut w = World3d::try_with_config(
            -Vec3::Y * 9.81,
            SolverConfig {
                simd_mode: mode,
                enable_sleeping: false,
                min_parallel_color_constraints: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let floor = w
            .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))
            .unwrap();
        w.attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(400.0, 0.5, 400.0)).unwrap(),
            )),
        )
        .unwrap();
        for cluster in 0..48usize {
            let x = (cluster as f32) * 5.0;
            match cluster % 4 {
                0 => {
                    // Paired 4-pt high-mass-ratio box stack (balanced + offset).
                    let lo = w
                        .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.0)))
                        .unwrap();
                    w.attach_shape(
                        lo,
                        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
                    )
                    .unwrap();
                    let offset = if cluster % 8 == 0 { 0.0 } else { 0.04 };
                    let hi = w
                        .create_body(BodyDesc3d::dynamic_at(Vec3::new(x + offset, 1.5, 0.0)))
                        .unwrap();
                    let mut sd =
                        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
                    sd.density = if cluster % 8 == 0 { 200.0 } else { 50.0 };
                    w.attach_shape(hi, sd).unwrap();
                }
                1 => {
                    // Unpaired 4-pt ConvexHull stack with LOCK_ROT.
                    for (y, density) in [(0.5, 1.0), (1.5, 100.0)] {
                        let mut d = BodyDesc3d::dynamic_at(Vec3::new(x, y, 0.0));
                        d.locked_axes = LockedAxes3d::ROTATION_LOCKED;
                        let id = w.create_body(d).unwrap();
                        let mut sd = ShapeDesc3d::new(Shape3d::ConvexHull(hull.clone()));
                        sd.density = density;
                        w.attach_shape(id, sd).unwrap();
                    }
                }
                2 => {
                    // LOCK_LIN_Y cantilever hinge touching a raised static block.
                    let sup = w
                        .create_body(BodyDesc3d::static_at(Vec3::new(x + 1.0, 0.25, 0.0)))
                        .unwrap();
                    w.attach_shape(
                        sup,
                        ShapeDesc3d::new(Shape3d::Box(
                            Box3d::try_new(Vec3::new(0.25, 0.25, 0.8)).unwrap(),
                        )),
                    )
                    .unwrap();
                    let mut d = BodyDesc3d::dynamic_at(Vec3::new(x, 0.75, 0.0));
                    d.locked_axes = LockedAxes3d::TRANSLATION_LOCKED
                        | LockedAxes3d::LOCK_ANG_X
                        | LockedAxes3d::LOCK_ANG_Y;
                    d.angular_velocity = Vec3::new(0.0, 0.0, -1.5);
                    let id = w.create_body(d).unwrap();
                    w.attach_shape(
                        id,
                        ShapeDesc3d::new(Shape3d::Box(
                            Box3d::try_new(Vec3::new(1.25, 0.25, 0.6)).unwrap(),
                        )),
                    )
                    .unwrap();
                }
                _ => {
                    // 1-pt sphere + 2-pt capsule mix.
                    let b1 = w
                        .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 0.5, 0.0)))
                        .unwrap();
                    w.attach_shape(
                        b1,
                        ShapeDesc3d::new(Shape3d::Capsule(
                            Capsule3d::try_vertical(0.2, 0.3).unwrap(),
                        )),
                    )
                    .unwrap();
                    let b2 = w
                        .create_body(BodyDesc3d::dynamic_at(Vec3::new(x, 1.4, 0.0)))
                        .unwrap();
                    let mut sd = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap()));
                    sd.density = 120.0;
                    w.attach_shape(b2, sd).unwrap();
                }
            }
        }
        let mut digests = Vec::with_capacity(8);
        for _ in 0..8 {
            w.step_with_scheduler(1. / 60., sched).unwrap();
            assert!(w.events().quarantined.is_empty());
            digests.push(w.state_digest(DigestMode::ExactInternal).unwrap());
        }
        digests
    };
    let inline = baryx_core::scheduler::InlineScheduler;
    let reference = run(SimdMode::Scalar4, &inline);
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        assert_eq!(run(mode, &inline), reference, "mode={mode:?} inline");
        #[cfg(feature = "std")]
        for workers in [1usize, 2, 4, 8, 16] {
            let pool = ResidentThreadPool::new(workers);
            assert_eq!(
                run(mode, &pool),
                reference,
                "mode={mode:?} workers={workers}"
            );
        }
    }
}

#[test]
fn locked_normal_hinge_push_is_continuous_as_inv_mass_approaches_zero() {
    let h = 1.0_f32 / 240.0;
    let run = |inv_mass_y: f32| {
        let mut w = World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                enable_sleeping: false,
                ..Default::default()
            },
        )
        .unwrap();
        let sup = w
            .create_body(BodyDesc3d::static_at(Vec3::new(1.0, -0.25, 0.0)))
            .unwrap();
        let mut s = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.25, 0.25, 0.8)).unwrap(),
        ));
        s.friction = 0.0;
        s.restitution = 0.0;
        w.attach_shape(sup, s).unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.25, 0.0));
        d.locked_axes = if inv_mass_y == 0.0 {
            LockedAxes3d::TRANSLATION_LOCKED | LockedAxes3d::LOCK_ANG_X | LockedAxes3d::LOCK_ANG_Y
        } else {
            LockedAxes3d::LOCK_LIN_X
                | LockedAxes3d::LOCK_LIN_Z
                | LockedAxes3d::LOCK_ANG_X
                | LockedAxes3d::LOCK_ANG_Y
        };
        d.angular_velocity = Vec3::new(0.0, 0.0, -2.0);
        let id = w.create_body(d).unwrap();
        let mut arm = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(1.25, 0.25, 0.6)).unwrap(),
        ));
        arm.friction = 0.0;
        arm.restitution = 0.0;
        w.attach_shape(id, arm).unwrap();
        if inv_mass_y > 0.0 {
            w.set_body_mass_properties(
                id,
                1.0 / inv_mass_y,
                Vec3::ZERO,
                SymMat3::from_diagonal(Vec3::splat(1.0)),
            )
            .unwrap();
        } else {
            w.set_body_mass_properties(
                id,
                1.0,
                Vec3::ZERO,
                SymMat3::from_diagonal(Vec3::splat(1.0)),
            )
            .unwrap();
        }
        w.step(h * 4.0).unwrap();
        w.body_velocity(id).unwrap().1.z
    };
    let locked = run(0.0);
    let near_zero = run(1.0e-6);
    assert!(
        (locked - near_zero).abs() < 1.0e-3,
        "discontinuity as inv_mass -> 0+: locked={locked} near_zero={near_zero}"
    );
}

#[cfg(feature = "articulation")]
#[path = "tree_scope_tests.rs"]
mod tree_scope;
