//! Shared contact tuning. Solver width and worker count never select a policy.
use super::*;

/// Exclude approach accumulated from external acceleration in this substep.
/// Momentum propagated through earlier rows remains eligible for restitution.
#[inline(always)]
pub(super) fn impact_speed<S: Simd>(approach: X<S>, force_delta: X<S>) -> X<S> {
    approach + force_delta.min(X::splat(approach.0, 0.))
}
#[cfg(feature = "articulation")]
pub(in crate::world) fn link_impact_speed(vn: f32, force_delta: f32) -> f32 {
    impact_speed(
        X::splat(Scalar4Token, -vn),
        X::splat(Scalar4Token, force_delta),
    )
    .lanes::<4>()[0]
}

/// Cancel the full closing velocity but rebound only the pre-force part.
#[inline(always)]
pub(super) fn bounce_delta<S: Simd>(vn: X<S>, e: X<S>, impact: X<S>) -> X<S> {
    -vn + e * impact
}
#[cfg(feature = "articulation")]
pub(in crate::world) fn link_bounce_delta(vn: f32, e: f32, impact: f32) -> f32 {
    let x = |v| X::splat(Scalar4Token, v);
    bounce_delta(x(vn), x(e), x(impact)).lanes::<4>()[0]
}

/// Bound cached loads when the solver clock changes between ticks.
pub(in crate::world) fn warm_scale(h: f32, last_h: f32) -> f32 {
    if last_h > 0. && last_h != h {
        min_f32(h / last_h, 4.)
    } else {
        1.
    }
}

/// Restitution uses strict approach speed, independent of hit reporting.
#[inline(always)]
pub(super) fn restitution_mask<S: Simd>(speed: X<S>, cfg: SolverConfig) -> S::Mask {
    speed.gt(X::splat(speed.0, cfg.restitution_threshold))
}
#[inline]
pub(in crate::world) fn can_bounce(speed: f32, cfg: SolverConfig) -> bool {
    Scalar4Token.any_true(restitution_mask(X::splat(Scalar4Token, speed), cfg))
}

pub(super) const ENGAGED_GAP: f32 = 1e-4;
// Multi-point rolling drag competes with the tangent impulse for angular DOFs.
// Three additional local sweeps converge the coupled lanes before scatter.
pub(super) const ROLLING_REFINEMENTS: u8 = 3;
pub(super) fn rolling_lanes<const W: usize>(
    active: &[bool; W],
    rolling: &[f32; W],
    points: &[f32; W],
) -> [bool; W] {
    from_fn(|i| active[i] && rolling[i] > 0. && points[i] > 1.)
}

pub(in crate::world) fn contact_softness(config: SolverConfig, h: f32) -> [Softness; 2] {
    let hz = config.contact_hertz;
    let zeta = config.contact_damping_ratio;
    [
        Softness::from_hertz_zeta(hz, zeta, h),
        Softness::from_hertz_zeta_with_cap(hz * config.static_hertz_multiplier, zeta, h, 0.25),
    ]
}

pub(in crate::world) fn pair_softness(
    softness: [Softness; 2],
    ground: bool,
    a: f32,
    b: f32,
    hz: f32,
) -> Softness {
    let light = max_f32(a, b);
    let heavy = min_f32(a, b);
    // Approach the ground-contact compliance when the heavy endpoint
    // barely responds. Both endpoints still receive the same impulse.
    if !ground && heavy > 0. && heavy < light * 0.01 && hz < 60. {
        let k = (1. - heavy / (light * 0.01)) * (1. - hz / 60.);
        let [d, g] = softness;
        Softness {
            bias_rate: d.bias_rate + k * max_f32(0., g.bias_rate - d.bias_rate),
            mass_scale: d.mass_scale + k * max_f32(0., g.mass_scale - d.mass_scale),
            impulse_scale: d.impulse_scale + k * min_f32(0., g.impulse_scale - d.impulse_scale),
        }
    } else {
        softness[ground as usize]
    }
}

/// Scales paired 4-point patch compliance (`0.25`) while enforcing the quarter-Nyquist
/// passivity cap (`f_eff <= 0.25 / h`). Sequential unpaired patches retain base `pair_softness`
/// so finite-iteration Gauss-Seidel passes stay passive across locked-rotation and slender bodies.
#[inline]
pub(in crate::world) fn patch_softness(soft: Softness, paired: bool, h: f32) -> Softness {
    if !paired {
        soft
    } else {
        soft.scale_compliance_capped(0.25, h, Softness::PASSIVE_MAX_HERTZ_RATIO)
    }
}

/// The same unilateral TGS sweep handles speculative gaps and penetration in
/// both solvers. ABA supplies the full directional inverse mass, including stops.
#[cfg(feature = "articulation")]
#[allow(clippy::too_many_arguments)]
pub(in crate::world) fn link_load(
    soft: Softness,
    cfg: SolverConfig,
    h: f32,
    gap: f32,
    speed: f32,
    inverse: f32,
    old: f32,
    push: bool,
) -> f32 {
    let x = |v| X::splat(Scalar4Token, v);
    let sweep = Sweep {
        h: x(h),
        // Bound correction to one fifth of the penetration per articulated substep.
        rate: x(min_f32(soft.bias_rate, 0.2 / h)),
        sm: x(soft.mass_scale),
        si: x(soft.impulse_scale),
        limit: x(-cfg.max_contact_push_speed),
    };
    let m = x(1. / inverse);
    let next = if push {
        let gap = if gap > 0. {
            gap
        } else {
            min_f32(0., gap + cfg.linear_slop)
        };
        sweep.update_push(x(speed), x(gap), m, x(inverse), x(old), x(1.))
    } else {
        sweep.update_relax(x(speed), x(gap), m, x(old))
    };
    next.lanes::<4>()[0]
}

#[test]
fn mass_ratio_blend_and_rolling_refinements_are_lane_local() {
    let cfg = SolverConfig::default();
    let soft = contact_softness(cfg, 1. / 240.);
    assert_eq!(pair_softness(soft, true, 0., 1., 30.), soft[1]);
    for (ratio, hz) in [(0., 30.), (0.01, 30.), (0.005, 60.)] {
        assert_eq!(pair_softness(soft, false, ratio, 1., hz), soft[0]);
    }
    let blended = pair_softness(soft, false, 0.005, 1., 30.);
    assert_eq!(blended, pair_softness(soft, false, 1., 0.005, 30.));
    assert_eq!(
        blended.mass_scale,
        soft[0].mass_scale + 0.25 * (soft[1].mass_scale - soft[0].mass_scale)
    );
    assert_eq!(
        rolling_lanes(
            &[true, false, true, true],
            &[1., 1., 0., 1.],
            &[2., 4., 4., 1.]
        ),
        [true, false, false, false]
    );
    assert_eq!(ROLLING_REFINEMENTS, 3);
}

#[cfg(feature = "articulation")]
#[test]
fn link_stabilization_bounds_and_impact_gate() {
    let cfg = SolverConfig {
        restitution_threshold: 1.,
        max_contact_push_speed: 2.,
        ..Default::default()
    };
    let h = 0.125;
    let soft = Softness {
        bias_rate: 8.,
        mass_scale: 1.,
        impulse_scale: 0.,
    };
    let push = |gap, speed| link_load(soft, cfg, h, gap, speed, 1., 0., true);
    assert_eq!(push(0.25, -2.), 0.);
    assert_eq!(push(0.25, -3.), 1.);
    assert_eq!(push(-10., 0.), 2.);
    assert_eq!(push(-cfg.linear_slop, 0.), 0.);
    assert_eq!(push(-0.5 - cfg.linear_slop, 0.), 0.8);
    assert!(!can_bounce(link_impact_speed(-2., -1.), cfg));
    assert!(can_bounce(link_impact_speed(-2., -0.5), cfg));
    assert_eq!(link_bounce_delta(-2., 0.5, 1.), 2.5);
    assert_eq!(warm_scale(0.5, 0.01), 4.);
}
