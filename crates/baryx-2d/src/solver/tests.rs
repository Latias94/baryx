use super::contact::{solve_block_lcp_2x2_scalar, solve_block_lcp_2x2_simd};
use super::restitution::{Restitution2dKernel, RestitutionPass};
use super::*;
use baryx_core::disjoint::run_verified_color_stage;
use baryx_foundation::simd::SimdMode;

#[test]
fn restitution_preserves_negative_zero_in_inactive_half_batch() {
    use baryx_core::disjoint::encode_dynamic_state;
    let pairs = [(
        [STATIC_DUMMY_ENCODED; WIDE],
        core::array::from_fn::<_, WIDE, _>(|i| encode_dynamic_state(i as u32)),
    )];
    let proof = DisjointVerifier::default()
        .verify_into_batch_view(WIDE, 1, &pairs)
        .unwrap();
    for propagate in [false, true] {
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let mut states = [BodyState2d {
                lin_vel: Vec2::splat(-0.),
                ang_vel: -0.,
                ..Default::default()
            }; WIDE];
            let mut batch = SimdContactBatch2d {
                lane_count: WIDE as u8,
                normal_x: [1.; WIDE],
                inv_mass_bx: [1.; WIDE],
                inv_mass_by: [1.; WIDE],
                inv_i_b: [1.; WIDE],
                ..Default::default()
            };
            let mut impact = ImpactBatch::default();
            impact.restitution[0] = 0.75;
            impact.points[0].rel_vel[0] = -2.;
            impact.points[0].total_normal_impulse[0] = 2.;
            impact.points[0].compression[0] = 2.;
            batch.points[0].normal_mass = [1.; WIDE];
            run_verified_color_stage(
                &mut states,
                &[BodyState2d::default()],
                &proof,
                &mut [impact],
                WIDE,
                &crate::InlineScheduler,
                32,
                |slice| {
                    dispatch_simd(
                        SimdLevel::resolve(mode),
                        Restitution2dKernel {
                            batches: &[batch],
                            slice,
                            pass: RestitutionPass {
                                threshold: 0.5,
                                propagate,
                                unwind: false,
                                inv_h: 240.,
                            },
                        },
                    )
                },
            )
            .unwrap();
            assert_eq!(states[0].lin_vel.x, 1.5);
            for st in &states[1..] {
                for v in [st.lin_vel.x, st.lin_vel.y, st.ang_vel] {
                    assert_eq!(v.to_bits(), (-0.0f32).to_bits());
                }
            }
        }
    }
}

struct BlockLcpSimdHarness {
    k00: f32,
    k11: f32,
    k01: f32,
    b0: f32,
    b1: f32,
}

impl SimdDispatch for BlockLcpSimdHarness {
    type Output = (f32, f32);
    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> (f32, f32) {
        let det = self.k00 * self.k11 - self.k01 * self.k01;
        let inv_det = 1.0 / det;
        let (x0, x1) = solve_block_lcp_2x2_simd(
            s,
            s.splat_f32(self.k00),
            s.splat_f32(self.k01),
            s.splat_f32(self.k11),
            s.splat_f32(1.0 / self.k00),
            s.splat_f32(1.0 / self.k11),
            s.splat_f32(inv_det),
            s.splat_f32(self.b0),
            s.splat_f32(self.b1),
        );
        let mut o0 = [0.0f32; WIDE];
        let mut o1 = [0.0f32; WIDE];
        s.store_f32s(x0, &mut o0[..S::LANES]);
        s.store_f32s(x1, &mut o1[..S::LANES]);
        (o0[0], o1[0])
    }
}

/// M2-02 exact counterexample where unconstrained + single-point branches all fail `>= 0`
/// under f32 rounding and the old solver silently dropped both impulses to `(0, 0)`.
#[test]
fn m2_02_block_lcp_2x2_never_drops_nonzero_impulse_on_scalar_and_simd() {
    let k00 = 47.135_723_f32;
    let k11 = 53.798_016_f32;
    let k01 = 16.361_28_f32;
    let b0 = 21.919_321_f32;
    let b1 = 7.608_415_f32;
    let det = k00 * k11 - k01 * k01;
    let inv_det = 1.0 / det;
    let (sx0, sx1) =
        solve_block_lcp_2x2_scalar(k00, k01, k11, 1.0 / k00, 1.0 / k11, inv_det, b0, b1);
    assert!(
        sx0 > 0.4 && sx1 >= 0.0,
        "scalar LCP dropped impulse: ({sx0}, {sx1})"
    );
    let r0 = k00 * sx0 + k01 * sx1 - b0;
    let r1 = k01 * sx0 + k11 * sx1 - b1;
    assert!(
        r0.abs() < 1.0e-4 && r1 >= -1.0e-4,
        "invalid LCP residual: ({r0}, {r1})"
    );

    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let (vx0, vx1) = dispatch_simd(
            SimdLevel::resolve(mode),
            BlockLcpSimdHarness {
                k00,
                k11,
                k01,
                b0,
                b1,
            },
        );
        assert_eq!(vx0.to_bits(), sx0.to_bits(), "mode={mode:?}");
        assert_eq!(vx1.to_bits(), sx1.to_bits(), "mode={mode:?}");
    }
}

#[test]
fn position_and_sweep_match_scalar_bits() {
    let h = 0.004;
    let fast = [false; 35];
    let bits = |v: BodyState2d| {
        [
            v.lin_vel.x,
            v.lin_vel.y,
            v.ang_vel,
            v.delta_pos.x,
            v.delta_pos.y,
            v.delta_rot.cos,
            v.delta_rot.sin,
            v.signed_angle,
        ]
        .map(f32::to_bits)
    };
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let mut states = core::array::from_fn::<_, 35, _>(|i| BodyState2d {
            lin_vel: Vec2::new(i as f32, -0.25),
            ang_vel: match i {
                0 => -0.,
                1 => 1e-22,
                24 => f32::MAX,
                25 => f32::INFINITY,
                _ => (i as f32 - 12.) * 36.,
            },
            signed_angle: -0.,
            ..Default::default()
        });
        let mut reference = states;
        let mut path = [0.; 35];
        let mut expected = path;
        for _ in 0..4 {
            dispatch_simd(
                SimdLevel::resolve(mode),
                integrate::PositionKernel {
                    states: &mut states,
                    travel: &mut path,
                    fast: &fast,
                    sweep: None,
                    h,
                    normal: 500.,
                    bullet: 1000.,
                },
            );
            for (st, t) in reference.iter_mut().zip(&mut expected) {
                integrate::integrate_dynamic_position_2d(st, t, h, 500.);
            }
            assert_eq!(states.map(bits), reference.map(bits));
            assert_eq!(path.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

#[test]
fn mass_kernel_matches_normal_block_prepare_bit_for_bit() {
    let h = 1.0_f32 / 240.0;
    let dyn_soft = Softness::from_hertz_zeta(30.0, 10.0, h);
    let stat_soft = Softness::from_hertz_zeta_with_cap(60.0, 10.0, h, 0.25);
    let low_soft = Softness::from_hertz_zeta(5.0, 1.0, h);
    let near_flush_soft = Softness::from_hertz_zeta(24.0, 4.0e19, h);
    assert!(near_flush_soft.impulse_scale > 0.0);
    let cases = [
        (0.0_f32, 1.0_f32, stat_soft, 0.5_f32),
        (1.0, 1.0, dyn_soft, 0.5),
        (1.0, 0.001, dyn_soft, 0.5),
        (0.1, 1.0, dyn_soft, 0.5),
        (1.0, 0.001, low_soft, 0.5),
        (1.0, 1.0, Softness::RIGID, 0.5),
        (1.0, 0.001, near_flush_soft, 0.5),
        (1.0, 1.0, dyn_soft, 0.0),
    ];
    let mut base = SimdContactBatch2d {
        lane_count: WIDE as u8,
        ..Default::default()
    };
    let mut base_cold = ColdContactBatch2d::default();
    let mut expected_ms = [0.0_f32; WIDE];
    let mut expected_is = [0.0_f32; WIDE];
    let mut expected_inv_det = [0.0_f32; WIDE];
    for (lane, &(ma, mb, mut soft, arm)) in cases.iter().enumerate() {
        let n = Vec2::Y;
        base.normal_x[lane] = n.x;
        base.normal_y[lane] = n.y;
        base.inv_mass_ax[lane] = ma;
        base.inv_mass_ay[lane] = ma;
        base.inv_mass_bx[lane] = mb;
        base.inv_mass_by[lane] = mb;
        base.inv_i_a[lane] = ma * 6.0;
        base.inv_i_b[lane] = mb * 6.0;
        base_cold.bias_rate[lane] = soft.bias_rate;
        base_cold.mass_scale[lane] = soft.mass_scale;
        base_cold.impulse_scale[lane] = soft.impulse_scale;
        base.points[0].r_ax[lane] = -arm;
        base.points[0].r_bx[lane] = -arm;
        base.points[1].r_ax[lane] = arm;
        base.points[1].r_bx[lane] = arm;
        let an = [(-arm) * n.y, arm * n.y];
        let bn = [(-arm) * n.y, arm * n.y];
        let blk = NormalBlock::prepare([ma, mb], ma * 6.0, mb * 6.0, an, bn, h, &mut soft);
        expected_ms[lane] = soft.mass_scale;
        expected_is[lane] = soft.impulse_scale;
        expected_inv_det[lane] = blk.inv_det;
    }
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        let mut batch = base;
        let mut cold = base_cold;
        dispatch_simd(
            SimdLevel::resolve(mode),
            prepare::MassKernel(&mut batch, &mut cold, h),
        );
        for lane in 0..WIDE {
            assert_eq!(
                cold.mass_scale[lane].to_bits(),
                expected_ms[lane].to_bits(),
                "mode {mode:?} lane {lane} mass_scale mismatch"
            );
            assert_eq!(
                cold.impulse_scale[lane].to_bits(),
                expected_is[lane].to_bits(),
                "mode {mode:?} lane {lane} impulse_scale mismatch"
            );
            assert_eq!(
                batch.inv_det[lane].to_bits(),
                expected_inv_det[lane].to_bits(),
                "mode {mode:?} lane {lane} inv_det mismatch"
            );
        }
    }
}

#[test]
fn contact_sweeps_keep_impact_and_rolling_storage_out_of_hot_rows() {
    assert!(core::mem::size_of::<SimdContactBatch2d>() <= 21 * 64);
    assert_eq!(core::mem::align_of::<SimdContactBatch2d>(), 32);
}
