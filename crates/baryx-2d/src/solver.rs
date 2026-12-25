//! Wide-SIMD (`Avx2 W8 == Sse2 W4 == Neon W4 == Wasm128 W4 == Scalar4`) 2D TGS Soft solver
//! running over Miri-clean `DisjointBodyStates` with zero `unsafe` code in `baryx-2d` (ADR-0007).

use alloc::vec::Vec;

use baryx_core::disjoint::{
    DYNAMIC_COLOR_COUNT, DisjointColorSlice, DisjointVerifier, GRAPH_COLOR_COUNT,
    OVERFLOW_COLOR_INDEX, STATIC_DUMMY_ENCODED, decode_state_index, is_dynamic_state,
    run_verified_color_stage,
};
use baryx_core::graph::ConstraintGraph;
use baryx_core::scheduler::TaskScheduler;
use baryx_core::solver_sets::{Softness, SolverConfig};
use baryx_foundation::error::PhysicsError;
use baryx_foundation::hash::CanonicalHasher;
use baryx_foundation::math::{
    Rot2, Vec2, abs_f32, clamp_f32, flush_subnormal_f32, max_f32, min_f32, sqrt_f32,
};
use baryx_foundation::simd::{Simd, SimdDispatch, SimdLevel, dispatch_simd};

use baryx_geom2d::Shape2d;

use crate::body::{BodyData2d, BodyState2d, ShapeRecord2d};
use crate::contact::ContactRecord2d;
use crate::joint::{JointRecord2d, PreparedJoint2d};

#[inline(always)]
fn shape_skin_radius(shape: &Shape2d) -> f32 {
    match *shape.primitive() {
        Shape2d::Circle(c) => c.radius,
        Shape2d::Capsule(c) => c.radius,
        Shape2d::Polygon(p) => p.radius,
        Shape2d::Box(_) | Shape2d::Segment(_) | Shape2d::ChainSegment(_) | Shape2d::Scaled(_) => {
            0.0
        }
    }
}

mod joints;
use joints::{JointColor, JointPairs, JointStage, Pass};
const WIDE: usize = 8;

// The configured cutoff decides whether to dispatch a color. Above it,
// avoid waking a full gang for a handful of 32-constraint claims. Keep
// at least two participants and scale the budget in logical constraints.
struct ColorScheduler<'a>(&'a dyn TaskScheduler, usize);
impl TaskScheduler for ColorScheduler<'_> {
    fn worker_count(&self) -> usize {
        self.0.worker_count().min(self.1.div_ceil(128).max(2))
    }
    fn scope_workers(
        &self,
        kind: baryx_core::scheduler::TaskKind,
        count: usize,
        f: &(dyn Fn(usize) + Send + Sync),
    ) {
        self.0.scope_workers(kind, count, f);
    }
}

/// 8-wide SoA contact point arrays inside [`SimdContactBatch2d`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct SimdContactPoint2d {
    pub r_ax: [f32; WIDE],
    pub r_ay: [f32; WIDE],
    pub r_bx: [f32; WIDE],
    pub r_by: [f32; WIDE],
    // Minkowski-core separation lever arms (`r_a - rad_a * n`, `r_b + rad_b * n`):
    // rounded skins roll without lifting the body-fixed chord by `+R(1 - cos theta)` (`SL-01`).
    pub sep_r_ax: [f32; WIDE],
    pub sep_r_ay: [f32; WIDE],
    pub sep_r_bx: [f32; WIDE],
    pub sep_r_by: [f32; WIDE],
    pub base_sep: [f32; WIDE],
    pub normal_mass: [f32; WIDE],
    pub tangent_mass: [f32; WIDE],
    pub normal_impulse: [f32; WIDE],
    pub tangent_impulse: [f32; WIDE],
    pub total_normal_impulse: [f32; WIDE],
    // Instantaneous per-substep normal impulse applied by elastic restitution propagation.
    // Seeds Coulomb friction and rolling resistance in Relax without polluting warm-start cache.
    pub propagate_normal_impulse: [f32; WIDE],
    // Relax and the next push see identical poses, including kinematic targets.
    separation: [f32; WIDE],
    pub rel_vel: [f32; WIDE],
}

impl Default for SimdContactPoint2d {
    fn default() -> Self {
        Self {
            r_ax: [0.0; WIDE],
            r_ay: [0.0; WIDE],
            r_bx: [0.0; WIDE],
            r_by: [0.0; WIDE],
            sep_r_ax: [0.0; WIDE],
            sep_r_ay: [0.0; WIDE],
            sep_r_bx: [0.0; WIDE],
            sep_r_by: [0.0; WIDE],
            base_sep: [0.0; WIDE],
            normal_mass: [0.0; WIDE],
            tangent_mass: [0.0; WIDE],
            normal_impulse: [0.0; WIDE],
            tangent_impulse: [0.0; WIDE],
            total_normal_impulse: [0.0; WIDE],
            propagate_normal_impulse: [0.0; WIDE],
            separation: [0.0; WIDE],
            rel_vel: [0.0; WIDE],
        }
    }
}

/// 8-wide SoA contact constraint batch processed lane-by-lane identically across `W8` and `W4`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SimdContactBatch2d {
    pub contact_indices: [u32; WIDE],
    pub lane_count: u8,
    needs_rolling: bool,
    pub normal_x: [f32; WIDE],
    pub normal_y: [f32; WIDE],
    pub inv_mass_a: [f32; WIDE],
    pub inv_i_a: [f32; WIDE],
    pub inv_mass_b: [f32; WIDE],
    pub inv_i_b: [f32; WIDE],
    pub friction: [f32; WIDE],
    pub restitution: [f32; WIDE],
    pub rolling_resistance: [f32; WIDE],
    pub rolling_mass: [f32; WIDE],
    pub rolling_impulse: [f32; WIDE],
    pub tangent_speed: [f32; WIDE],
    pub bias_rate: [f32; WIDE],
    pub mass_scale: [f32; WIDE],
    pub impulse_scale: [f32; WIDE],
    k00: [f32; WIDE],
    k01: [f32; WIDE],
    k11: [f32; WIDE],
    inv_det: [f32; WIDE],
    pub points: [SimdContactPoint2d; 2],
}

impl Default for SimdContactBatch2d {
    fn default() -> Self {
        Self {
            contact_indices: [u32::MAX; WIDE],
            lane_count: 0,
            needs_rolling: false,
            normal_x: [0.0; WIDE],
            normal_y: [0.0; WIDE],
            inv_mass_a: [0.0; WIDE],
            inv_i_a: [0.0; WIDE],
            inv_mass_b: [0.0; WIDE],
            inv_i_b: [0.0; WIDE],
            friction: [0.0; WIDE],
            restitution: [0.0; WIDE],
            rolling_resistance: [0.0; WIDE],
            rolling_mass: [0.0; WIDE],
            rolling_impulse: [0.0; WIDE],
            tangent_speed: [0.0; WIDE],
            bias_rate: [0.0; WIDE],
            mass_scale: [1.0; WIDE],
            impulse_scale: [0.0; WIDE],
            k00: [0.; WIDE],
            k01: [0.; WIDE],
            k11: [0.; WIDE],
            inv_det: [0.; WIDE],
            points: [SimdContactPoint2d::default(); 2],
        }
    }
}

// Zero inverse determinant encodes the sequential fallback. Both solver passes
// use the same frozen anchor arms for the entire step.
#[derive(Clone, Copy, Debug, Default)]
struct NormalBlock {
    k00: f32,
    k01: f32,
    k11: f32,
    inv_det: f32,
}
impl NormalBlock {
    fn prepare(
        masses: [f32; 2],
        ia: f32,
        ib: f32,
        a: [f32; 2],
        b: [f32; 2],
        soft: &mut Softness,
    ) -> Self {
        let m = masses[0] + masses[1];
        let k = |i: usize, j: usize| m + ia * (a[i] * a[j]) + ib * (b[i] * b[j]);
        let (k00, k01, k11) = (k(0, 0), k(0, 1), k(1, 1));
        let det = k00 * k11 - k01 * k01;
        let inv_det = if det > 1.0e-3 * (k00 * k11) && k00 > 0. && k11 > 0. {
            // Parallel support points share the normal load. Each contributes
            // its own spring, halving compliance in the common translation mode.
            // A light support otherwise sets the spring stiffness even under
            // a heavy load. For two moving bodies scale compliance by the
            // harmonic/arithmetic mean mass ratio. Bound the gain to 4x
            // (doubling frequency and damping together preserves bias rate).
            // Ground already has its own spring.
            let [a, b] = masses;
            let compliance = if a != b && a > 0. && b > 0. {
                clamp_f32((2. * (a / m)) * (b / m), 0.125, 0.5)
            } else {
                0.5
            };
            let scale = 1. / (soft.mass_scale + compliance * soft.impulse_scale);
            soft.mass_scale *= scale;
            soft.impulse_scale *= compliance * scale;
            1. / det
        } else {
            0.
        };
        Self {
            k00,
            k01,
            k11,
            inv_det,
        }
    }
}

/// Scalar overflow contact constraint (color `31`, exact same non-FMA equations).
#[derive(Copy, Clone, Debug)]
pub(crate) struct OverflowContact2d {
    block: NormalBlock,
    pub contact_index: u32,
    pub encoded_a: u32,
    pub encoded_b: u32,
    pub normal: Vec2,
    pub inv_mass_a: f32,
    pub inv_i_a: f32,
    pub inv_mass_b: f32,
    pub inv_i_b: f32,
    pub friction: f32,
    pub restitution: f32,
    pub rolling_resistance: f32,
    pub rolling_mass: f32,
    pub rolling_impulse: f32,
    pub tangent_speed: f32,
    pub softness: Softness,
    pub point_count: u8,
    pub r_a: [Vec2; 2],
    pub r_b: [Vec2; 2],
    pub sep_r_a: [Vec2; 2],
    pub sep_r_b: [Vec2; 2],
    pub base_sep: [f32; 2],
    pub normal_mass: [f32; 2],
    pub tangent_mass: [f32; 2],
    pub normal_impulse: [f32; 2],
    pub tangent_impulse: [f32; 2],
    pub total_normal_impulse: [f32; 2],
    pub propagate_normal_impulse: [f32; 2],
    pub rel_vel: [f32; 2],
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ColorPairs {
    contacts: [Vec<([u32; WIDE], [u32; WIDE])>; OVERFLOW_COLOR_INDEX],
    pin_pairs: Vec<([u32; WIDE], [u32; WIDE])>,
    joints: [JointPairs; OVERFLOW_COLOR_INDEX],
}

/// Maximum deterministic linear speed for dynamic 2D bodies (Box2D v3 `B2_MAX_LINEAR_SPEED`).
pub(crate) const MAX_LINEAR_SPEED_2D: f32 = 400.0;
/// Maximum per-step angular rotation for ordinary non-bullet dynamic 2D bodies (Box2D v3 `B2_MAX_ROTATION`).
pub(crate) const MAX_ANGULAR_ROTATION_PER_STEP_2D: f32 = core::f32::consts::FRAC_PI_4;
/// Maximum per-step angular rotation for fast-rotating bullet 2D bodies (`IS_BULLET`).
pub(crate) const MAX_BULLET_ROTATION_PER_STEP_2D: f32 = core::f32::consts::TAU;

/// Pre-allocated solver scratch workspace reused across steps (zero steady-state heap allocations).
#[derive(Clone, Debug)]
pub(crate) struct ScratchSolver2d {
    pub dynamic_awake_bodies: Vec<u32>,
    pub awake_states: Vec<BodyState2d>,
    pub readonly_states: Vec<BodyState2d>,
    // Only CCD needs absolute angular travel. Keeping it out of the solver
    // state makes each gather/scatter operand exactly 32 bytes.
    pub awake_travel: Vec<f32>,
    pub readonly_travel: Vec<f32>,
    pub awake_allow_fast_rot: Vec<bool>,
    pub target_angles: Vec<(usize, f32)>,
    pub body_to_encoded: Vec<u32>,
    pub need_sweep: bool,
    pub reuse_joint_graph: bool,
    pub batches_by_color: [Vec<SimdContactBatch2d>; GRAPH_COLOR_COUNT - 1],
    pub overflow_contacts: Vec<OverflowContact2d>,
    pins: joints::PinStorage,
    joint_colors: [JointColor; OVERFLOW_COLOR_INDEX],
    overflow_joints: Vec<PreparedJoint2d>,
    pub verifier: DisjointVerifier,
}

impl Default for ScratchSolver2d {
    fn default() -> Self {
        Self {
            dynamic_awake_bodies: Vec::new(),
            awake_states: Vec::new(),
            readonly_states: Vec::new(),
            awake_travel: Vec::new(),
            readonly_travel: Vec::new(),
            awake_allow_fast_rot: Vec::new(),
            target_angles: Vec::new(),
            body_to_encoded: Vec::new(),
            need_sweep: false,
            reuse_joint_graph: false,
            batches_by_color: core::array::from_fn(|_| Vec::new()),
            overflow_contacts: Vec::new(),
            pins: Default::default(),
            joint_colors: Default::default(),
            overflow_joints: Vec::new(),
            verifier: DisjointVerifier::default(),
        }
    }
}

/// Deterministic trig-free 2D rotation integration (Box2D v3 `b2IntegrateRotation`),
/// normalized scale-invariantly so extreme finite `delta_angle` never overflows `c*c + s*s` to `NaN`.
#[inline(always)]
pub(crate) fn integrate_rotation_2d(q: Rot2, delta_angle: f32) -> Rot2 {
    if !delta_angle.is_finite() {
        return Rot2 {
            cos: f32::NAN,
            sin: f32::NAN,
        };
    }
    let c = q.cos - (delta_angle * q.sin);
    let s = q.sin + (delta_angle * q.cos);
    let m = max_f32(abs_f32(c), abs_f32(s));
    if !m.is_finite() {
        // Re-evaluate scaled by `1 / |delta_angle|` when `delta_angle` itself overflowed `q`.
        let inv = 1.0 / abs_f32(delta_angle);
        let cs = q.cos * inv - (delta_angle * inv) * q.sin;
        let ss = q.sin * inv + (delta_angle * inv) * q.cos;
        let len = sqrt_f32((cs * cs) + (ss * ss));
        return if len > 1.0e-20 {
            let k = 1.0 / len;
            Rot2 {
                cos: cs * k,
                sin: ss * k,
            }
        } else {
            Rot2::IDENTITY
        };
    }
    if m > 1.0e15 {
        let inv_m = 1.0 / m;
        let cs = c * inv_m;
        let ss = s * inv_m;
        let inv = 1.0 / sqrt_f32((cs * cs) + (ss * ss));
        return Rot2 {
            cos: cs * inv,
            sin: ss * inv,
        };
    }
    let len = sqrt_f32((c * c) + (s * s));
    if len > 1.0e-20 {
        let inv = 1.0 / len;
        Rot2 {
            cos: c * inv,
            sin: s * inv,
        }
    } else {
        Rot2::IDENTITY
    }
}

#[inline(always)]
fn clamp_linear_speed_2d(v: Vec2, max_speed: f32) -> Vec2 {
    if !v.is_finite() {
        return v;
    }
    let m = max_f32(abs_f32(v.x), abs_f32(v.y));
    // Leave near-FLT_MAX numeric-overflow bombs untouched so the quarantine firewall catches them,
    // while clamping all physical and extreme-squeeze velocities smoothly to `max_speed`.
    if m <= max_speed * 0.707_106_77 || m > 1.0e35 {
        return v;
    }
    let inv_m = 1.0 / m;
    let sx = v.x * inv_m;
    let sy = v.y * inv_m;
    let norm = sqrt_f32((sx * sx) + (sy * sy));
    if m * norm > max_speed {
        let scale = max_speed / norm;
        Vec2::new(sx * scale, sy * scale)
    } else {
        v
    }
}

#[inline(always)]
fn clamp_angular_speed_2d(w: f32, max_ang_speed: f32) -> f32 {
    if !w.is_finite() {
        return w;
    }
    clamp_f32(w, -max_ang_speed, max_ang_speed)
}

#[inline(always)]
pub(crate) fn integrate_velocity_2d(st: &mut BodyState2d, b: &BodyData2d, gravity: Vec2, h: f32) {
    let lin_damp = if b.linear_damping > 0.0 {
        1.0 / (1.0 + (h * b.linear_damping))
    } else {
        1.0
    };
    let ang_damp = if b.angular_damping > 0.0 {
        1.0 / (1.0 + (h * b.angular_damping))
    } else {
        1.0
    };
    let dv = if b.inv_mass > 0.0 {
        (b.force * (h * b.inv_mass)) + (gravity * (h * b.gravity_scale))
    } else {
        Vec2::ZERO
    };
    let dw = (h * b.inv_inertia) * b.torque;
    st.lin_vel = ((st.lin_vel * lin_damp) + dv).flush_subnormal();
    st.ang_vel = flush_subnormal_f32((st.ang_vel * ang_damp) + dw);
}

#[inline(always)]
pub(crate) fn integrate_position_2d(st: &mut BodyState2d, h: f32) -> f32 {
    st.delta_pos += st.lin_vel * h;
    let dw = h * st.ang_vel;
    st.delta_rot = integrate_rotation_2d(st.delta_rot, dw);
    dw
}

#[inline(always)]
fn integrate_dynamic_position_2d(
    st: &mut BodyState2d,
    travel: &mut f32,
    h: f32,
    max_ang_speed: f32,
) {
    st.lin_vel = clamp_linear_speed_2d(st.lin_vel, MAX_LINEAR_SPEED_2D);
    st.ang_vel = clamp_angular_speed_2d(st.ang_vel, max_ang_speed);
    integrate_sweep_2d(st, travel, h);
}

#[inline(always)]
fn integrate_sweep_2d(st: &mut BodyState2d, travel: &mut f32, h: f32) {
    let dw = integrate_position_2d(st, h);
    if dw != 0. {
        let arc = baryx_foundation::math::atan2(dw, 1.);
        *travel += abs_f32(arc);
        st.signed_angle += arc;
    }
}

struct UnpackedStates8 {
    vx: [f32; WIDE],
    vy: [f32; WIDE],
    w: [f32; WIDE],
    dpx: [f32; WIDE],
    dpy: [f32; WIDE],
    drc: [f32; WIDE],
    drs: [f32; WIDE],
}

#[inline(always)]
fn unpack_states_8(states: &[BodyState2d; WIDE]) -> UnpackedStates8 {
    let mut vx = [0.0; WIDE];
    let mut vy = [0.0; WIDE];
    let mut w = [0.0; WIDE];
    let mut dpx = [0.0; WIDE];
    let mut dpy = [0.0; WIDE];
    let mut drc = [1.0; WIDE];
    let mut drs = [0.0; WIDE];
    for i in 0..WIDE {
        vx[i] = states[i].lin_vel.x;
        vy[i] = states[i].lin_vel.y;
        w[i] = states[i].ang_vel;
        dpx[i] = states[i].delta_pos.x;
        dpy[i] = states[i].delta_pos.y;
        drc[i] = states[i].delta_rot.cos;
        drs[i] = states[i].delta_rot.sin;
    }
    UnpackedStates8 {
        vx,
        vy,
        w,
        dpx,
        dpy,
        drc,
        drs,
    }
}

#[inline(always)]
fn pack_velocities_8(
    states: &mut [BodyState2d; WIDE],
    vx: &[f32; WIDE],
    vy: &[f32; WIDE],
    w: &[f32; WIDE],
) {
    for i in 0..WIDE {
        states[i].lin_vel.x = vx[i];
        states[i].lin_vel.y = vy[i];
        states[i].ang_vel = w[i];
    }
}

/// Apply the previous substep's normal, tangent and rolling impulses together.
struct WarmStart2dKernel<'a> {
    slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
}

impl SimdDispatch for WarmStart2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        self.slice.for_each_batch(
            #[inline(always)]
            |batch, sa, sb| {
                let UnpackedStates8 {
                    vx: mut vax,
                    vy: mut vay,
                    w: mut wa,
                    ..
                } = unpack_states_8(sa);
                let UnpackedStates8 {
                    vx: mut vbx,
                    vy: mut vby,
                    w: mut wb,
                    ..
                } = unpack_states_8(sb);

                let mut off = 0usize;
                while off < WIDE {
                    let mut v_ax = s.load_f32s(&vax[off..]);
                    let mut v_ay = s.load_f32s(&vay[off..]);
                    let mut w_a = s.load_f32s(&wa[off..]);
                    let mut v_bx = s.load_f32s(&vbx[off..]);
                    let mut v_by = s.load_f32s(&vby[off..]);
                    let mut w_b = s.load_f32s(&wb[off..]);

                    let nx = s.load_f32s(&batch.normal_x[off..]);
                    let ny = s.load_f32s(&batch.normal_y[off..]);

                    let m_a = s.load_f32s(&batch.inv_mass_a[off..]);
                    let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                    let m_b = s.load_f32s(&batch.inv_mass_b[off..]);
                    let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                    for pt in &mut batch.points {
                        let pn = s.load_f32s(&pt.normal_impulse[off..]);
                        let prev_tot = s.load_f32s(&pt.total_normal_impulse[off..]);
                        s.store_f32s(s.add(prev_tot, pn), &mut pt.total_normal_impulse[off..]);

                        let tangent = s.load_f32s(&pt.tangent_impulse[off..]);
                        let px = s.add(s.mul(pn, nx), s.mul(tangent, ny));
                        let py = s.sub(s.mul(pn, ny), s.mul(tangent, nx));

                        let rax = s.load_f32s(&pt.r_ax[off..]);
                        let ray = s.load_f32s(&pt.r_ay[off..]);
                        let rbx = s.load_f32s(&pt.r_bx[off..]);
                        let rby = s.load_f32s(&pt.r_by[off..]);

                        let cross_a = s.sub(s.mul(rax, py), s.mul(ray, px));
                        let cross_b = s.sub(s.mul(rbx, py), s.mul(rby, px));

                        v_ax = s.sub(v_ax, s.mul(m_a, px));
                        v_ay = s.sub(v_ay, s.mul(m_a, py));
                        w_a = s.sub(w_a, s.mul(i_a, cross_a));

                        v_bx = s.add(v_bx, s.mul(m_b, px));
                        v_by = s.add(v_by, s.mul(m_b, py));
                        w_b = s.add(w_b, s.mul(i_b, cross_b));
                    }

                    if batch.needs_rolling {
                        let roll = s.load_f32s(&batch.rolling_impulse[off..]);
                        w_a = s.sub(w_a, s.mul(i_a, roll));
                        w_b = s.add(w_b, s.mul(i_b, roll));
                    }
                    s.store_f32s(v_ax, &mut vax[off..]);
                    s.store_f32s(v_ay, &mut vay[off..]);
                    s.store_f32s(w_a, &mut wa[off..]);
                    s.store_f32s(v_bx, &mut vbx[off..]);
                    s.store_f32s(v_by, &mut vby[off..]);
                    s.store_f32s(w_b, &mut wb[off..]);
                    off += S::LANES;
                }
                pack_velocities_8(sa, &vax, &vay, &wa);
                pack_velocities_8(sb, &vbx, &vby, &wb);
            },
        );
    }
}

/// Branchless exact 2×2 SPD LCP solver for `K * x - b >= 0, x >= 0, x^T (K*x - b) = 0`,
/// matching Box2D's 4-case active-set block solver with explicit `empty` detection and sequential
/// Gauss-Seidel fallback so `f32` boundary rounding never silently zeroes both normal impulses.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn solve_block_lcp_2x2_simd<S: Simd>(
    s: S,
    k00: S::F32s,
    k01: S::F32s,
    k11: S::F32s,
    inv_k00: S::F32s,
    inv_k11: S::F32s,
    inv_det: S::F32s,
    b0: S::F32s,
    b1: S::F32s,
) -> (S::F32s, S::F32s) {
    let zero = s.splat_f32(0.0);

    // Case 1: both contact points active (`x0 >= 0 && x1 >= 0`).
    let c1_x0 = s.mul(s.sub(s.mul(k11, b0), s.mul(k01, b1)), inv_det);
    let c1_x1 = s.mul(s.sub(s.mul(k00, b1), s.mul(k01, b0)), inv_det);
    let ok1 = s.mask_and(s.cmp_ge(c1_x0, zero), s.cmp_ge(c1_x1, zero));

    if !s.any_true(s.mask_not(ok1)) {
        return (c1_x0, c1_x1);
    }

    // Case 2: only point 0 active (`x1 = 0`, `x0 >= 0`, `k01 * x0 - b1 >= 0`).
    let c2_x0 = s.mul(b0, inv_k00);
    let ok2 = s.mask_and(
        s.cmp_ge(c2_x0, zero),
        s.cmp_ge(s.sub(s.mul(k01, c2_x0), b1), zero),
    );

    // Case 3: only point 1 active (`x0 = 0`, `x1 >= 0`, `k01 * x1 - b0 >= 0`).
    let c3_x1 = s.mul(b1, inv_k11);
    let ok3 = s.mask_and(
        s.cmp_ge(c3_x1, zero),
        s.cmp_ge(s.sub(s.mul(k01, c3_x1), b0), zero),
    );

    // Case 4: both inactive (`b0 <= 0 && b1 <= 0`).
    let empty = s.mask_and(s.cmp_le(b0, zero), s.cmp_le(b1, zero));
    let solved = s.mask_or(empty, s.mask_or(ok1, s.mask_or(ok2, ok3)));

    // Priority select: Case 1 -> Case 2 -> Case 3 -> Case 4 (0, 0).
    let x1_34 = s.select(ok3, c3_x1, zero);
    let x0_234 = s.select(ok2, c2_x0, zero);
    let x1_234 = s.select(ok2, zero, x1_34);
    let mut x0 = s.select(ok1, c1_x0, x0_234);
    let mut x1 = s.select(ok1, c1_x1, x1_234);

    // Rounding hole fallback: sequential projected Gauss-Seidel never drops support to (0, 0).
    if s.any_true(s.mask_not(solved)) {
        let fb_x0 = s.max_zero(c2_x0);
        let fb_x1 = s.max_zero(s.mul(s.sub(b1, s.mul(k01, fb_x0)), inv_k11));
        x0 = s.select(solved, x0, fb_x0);
        x1 = s.select(solved, x1, fb_x1);
    }
    (x0, x1)
}

/// Scalar 2×2 SPD LCP matching [`solve_block_lcp_2x2_simd`] bit-for-bit (overflow color 31).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn solve_block_lcp_2x2_scalar(
    k00: f32,
    k01: f32,
    k11: f32,
    inv_k00: f32,
    inv_k11: f32,
    inv_det: f32,
    b0: f32,
    b1: f32,
) -> (f32, f32) {
    let c1_x0 = ((k11 * b0) - (k01 * b1)) * inv_det;
    let c1_x1 = ((k00 * b1) - (k01 * b0)) * inv_det;
    if c1_x0 >= 0.0 && c1_x1 >= 0.0 {
        return (c1_x0, c1_x1);
    }
    let c2_x0 = b0 * inv_k00;
    if c2_x0 >= 0.0 && ((k01 * c2_x0) - b1) >= 0.0 {
        return (c2_x0, 0.0);
    }
    let c3_x1 = b1 * inv_k11;
    if c3_x1 >= 0.0 && ((k01 * c3_x1) - b0) >= 0.0 {
        return (0.0, c3_x1);
    }
    if b0 <= 0.0 && b1 <= 0.0 {
        return (0.0, 0.0);
    }
    let fb_x0 = max_f32(c2_x0, 0.0);
    let fb_x1 = max_f32((b1 - (k01 * fb_x0)) * inv_k11, 0.0);
    (fb_x0, fb_x1)
}

struct PushContacts2dKernel<'a> {
    slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
    inv_h: f32,
    max_push_speed: f32,
}

impl SimdDispatch for PushContacts2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let inv_h_v = s.splat_f32(self.inv_h);
        let neg_max_push = s.splat_f32(-self.max_push_speed);
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);

        self.slice.for_each_batch(
            #[inline(always)]
            |batch, sa, sb| {
                let UnpackedStates8 {
                    vx: mut vax,
                    vy: mut vay,
                    w: mut wa,
                    ..
                } = unpack_states_8(sa);
                let UnpackedStates8 {
                    vx: mut vbx,
                    vy: mut vby,
                    w: mut wb,
                    ..
                } = unpack_states_8(sb);

                let mut off = 0usize;
                while off < WIDE {
                    let mut v_ax = s.load_f32s(&vax[off..]);
                    let mut v_ay = s.load_f32s(&vay[off..]);
                    let mut w_a = s.load_f32s(&wa[off..]);
                    let mut v_bx = s.load_f32s(&vbx[off..]);
                    let mut v_by = s.load_f32s(&vby[off..]);
                    let mut w_b = s.load_f32s(&wb[off..]);

                    let nx = s.load_f32s(&batch.normal_x[off..]);
                    let ny = s.load_f32s(&batch.normal_y[off..]);
                    let m_a = s.load_f32s(&batch.inv_mass_a[off..]);
                    let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                    let m_b = s.load_f32s(&batch.inv_mass_b[off..]);
                    let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                    let bias_rate = s.load_f32s(&batch.bias_rate[off..]);
                    let soft_ms = s.load_f32s(&batch.mass_scale[off..]);
                    let soft_is = s.load_f32s(&batch.impulse_scale[off..]);

                    let rax0 = s.load_f32s(&batch.points[0].r_ax[off..]);
                    let ray0 = s.load_f32s(&batch.points[0].r_ay[off..]);
                    let rbx0 = s.load_f32s(&batch.points[0].r_bx[off..]);
                    let rby0 = s.load_f32s(&batch.points[0].r_by[off..]);
                    let rax1 = s.load_f32s(&batch.points[1].r_ax[off..]);
                    let ray1 = s.load_f32s(&batch.points[1].r_ay[off..]);
                    let rbx1 = s.load_f32s(&batch.points[1].r_bx[off..]);
                    let rby1 = s.load_f32s(&batch.points[1].r_by[off..]);

                    let rn_a0 = s.sub(s.mul(rax0, ny), s.mul(ray0, nx));
                    let rn_b0 = s.sub(s.mul(rbx0, ny), s.mul(rby0, nx));
                    let rn_a1 = s.sub(s.mul(rax1, ny), s.mul(ray1, nx));
                    let rn_b1 = s.sub(s.mul(rbx1, ny), s.mul(rby1, nx));

                    let sep0 = s.load_f32s(&batch.points[0].separation[off..]);
                    let spec0 = s.cmp_gt(sep0, zero);
                    let vb0 = s.select(
                        spec0,
                        s.mul(sep0, inv_h_v),
                        s.max(
                            s.mul(s.mul(soft_ms, bias_rate), s.min(sep0, zero)),
                            neg_max_push,
                        ),
                    );
                    let ms0 = s.select(spec0, one, soft_ms);
                    let is0 = s.select(spec0, zero, soft_is);

                    let sep1 = s.load_f32s(&batch.points[1].separation[off..]);
                    let spec1 = s.cmp_gt(sep1, zero);
                    let vb1 = s.select(
                        spec1,
                        s.mul(sep1, inv_h_v),
                        s.max(
                            s.mul(s.mul(soft_ms, bias_rate), s.min(sep1, zero)),
                            neg_max_push,
                        ),
                    );
                    let ms1 = s.select(spec1, one, soft_ms);
                    let is1 = s.select(spec1, zero, soft_is);

                    let n_mass0 = s.load_f32s(&batch.points[0].normal_mass[off..]);
                    let n_mass1 = s.load_f32s(&batch.points[1].normal_mass[off..]);
                    let old0 = s.load_f32s(&batch.points[0].normal_impulse[off..]);
                    let old1 = s.load_f32s(&batch.points[1].normal_impulse[off..]);

                    let dvx = s.sub(v_bx, v_ax);
                    let dvy = s.sub(v_by, v_ay);
                    let vnc = s.add(s.mul(dvx, nx), s.mul(dvy, ny));
                    let vn0 = s.sub(s.add(vnc, s.mul(w_b, rn_b0)), s.mul(w_a, rn_a0));
                    let vn1 = s.sub(s.add(vnc, s.mul(w_b, rn_b1)), s.mul(w_a, rn_a1));

                    let k00 = s.load_f32s(&batch.k00[off..]);
                    let k01 = s.load_f32s(&batch.k01[off..]);
                    let k11 = s.load_f32s(&batch.k11[off..]);
                    let inv_det = s.load_f32s(&batch.inv_det[off..]);
                    let use_block = s.cmp_gt(inv_det, zero);
                    let ka0 = s.add(s.mul(k00, old0), s.mul(k01, old1));
                    let ka1 = s.add(s.mul(k01, old0), s.mul(k11, old1));
                    let b0 = s.sub(s.mul(ms0, s.sub(ka0, vn0)), vb0);
                    let b1 = s.sub(s.mul(ms1, s.sub(ka1, vn1)), vb1);
                    let (blk_x0, blk_x1) = solve_block_lcp_2x2_simd(
                        s, k00, k01, k11, n_mass0, n_mass1, inv_det, b0, b1,
                    );
                    let blk_d0 = s.sub(blk_x0, old0);
                    let blk_d1 = s.sub(blk_x1, old1);

                    // Sequential 1-point fallback for 1-point or ill-conditioned lanes.
                    let (imp0, imp1) = if s.any_true(s.mask_not(use_block)) {
                        let seq_d0 = s.max(
                            s.sub(
                                s.mul(s.neg(n_mass0), s.add(s.mul(ms0, vn0), vb0)),
                                s.mul(is0, old0),
                            ),
                            s.neg(old0),
                        );
                        let vn1_after = s.add(vn1, s.mul(k01, seq_d0));
                        let seq_d1 = s.max(
                            s.sub(
                                s.mul(s.neg(n_mass1), s.add(s.mul(ms1, vn1_after), vb1)),
                                s.mul(is1, old1),
                            ),
                            s.neg(old1),
                        );

                        (
                            s.select(use_block, blk_d0, seq_d0),
                            s.select(use_block, blk_d1, seq_d1),
                        )
                    } else {
                        (blk_d0, blk_d1)
                    };

                    s.store_f32s(
                        s.add(old0, imp0),
                        &mut batch.points[0].normal_impulse[off..],
                    );
                    s.store_f32s(
                        s.add(
                            s.load_f32s(&batch.points[0].total_normal_impulse[off..]),
                            imp0,
                        ),
                        &mut batch.points[0].total_normal_impulse[off..],
                    );
                    s.store_f32s(
                        s.add(old1, imp1),
                        &mut batch.points[1].normal_impulse[off..],
                    );
                    s.store_f32s(
                        s.add(
                            s.load_f32s(&batch.points[1].total_normal_impulse[off..]),
                            imp1,
                        ),
                        &mut batch.points[1].total_normal_impulse[off..],
                    );

                    let imp_sum = s.add(imp0, imp1);
                    let px = s.mul(imp_sum, nx);
                    let py = s.mul(imp_sum, ny);
                    let ang_a = s.add(s.mul(imp0, rn_a0), s.mul(imp1, rn_a1));
                    let ang_b = s.add(s.mul(imp0, rn_b0), s.mul(imp1, rn_b1));
                    v_ax = s.sub(v_ax, s.mul(m_a, px));
                    v_ay = s.sub(v_ay, s.mul(m_a, py));
                    w_a = s.sub(w_a, s.mul(i_a, ang_a));
                    v_bx = s.add(v_bx, s.mul(m_b, px));
                    v_by = s.add(v_by, s.mul(m_b, py));
                    w_b = s.add(w_b, s.mul(i_b, ang_b));

                    s.store_f32s(v_ax, &mut vax[off..]);
                    s.store_f32s(v_ay, &mut vay[off..]);
                    s.store_f32s(w_a, &mut wa[off..]);
                    s.store_f32s(v_bx, &mut vbx[off..]);
                    s.store_f32s(v_by, &mut vby[off..]);
                    s.store_f32s(w_b, &mut wb[off..]);
                    off += S::LANES;
                }
                pack_velocities_8(sa, &vax, &vay, &wa);
                pack_velocities_8(sb, &vbx, &vby, &wb);
            },
        );
    }
}

struct SolveContacts2dKernel<'a> {
    slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
    inv_h: f32,
}

impl SimdDispatch for SolveContacts2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let inv_h_v = s.splat_f32(self.inv_h);
        let zero = s.splat_f32(0.0);

        self.slice.for_each_batch(
            #[inline(always)]
            |batch, sa, sb| {
                let UnpackedStates8 {
                    vx: mut vax,
                    vy: mut vay,
                    w: mut wa,
                    dpx: dpax,
                    dpy: dpay,
                    drc: dqac,
                    drs: dqas,
                } = unpack_states_8(sa);
                let UnpackedStates8 {
                    vx: mut vbx,
                    vy: mut vby,
                    w: mut wb,
                    dpx: dpbx,
                    dpy: dpby,
                    drc: dqbc,
                    drs: dqbs,
                } = unpack_states_8(sb);

                let mut off = 0usize;
                while off < WIDE {
                    let mut v_ax = s.load_f32s(&vax[off..]);
                    let mut v_ay = s.load_f32s(&vay[off..]);
                    let mut w_a = s.load_f32s(&wa[off..]);
                    let mut v_bx = s.load_f32s(&vbx[off..]);
                    let mut v_by = s.load_f32s(&vby[off..]);
                    let mut w_b = s.load_f32s(&wb[off..]);

                    let dpx = s.sub(s.load_f32s(&dpbx[off..]), s.load_f32s(&dpax[off..]));
                    let dpy = s.sub(s.load_f32s(&dpby[off..]), s.load_f32s(&dpay[off..]));
                    let qac = s.load_f32s(&dqac[off..]);
                    let qas = s.load_f32s(&dqas[off..]);
                    let qbc = s.load_f32s(&dqbc[off..]);
                    let qbs = s.load_f32s(&dqbs[off..]);

                    let nx = s.load_f32s(&batch.normal_x[off..]);
                    let ny = s.load_f32s(&batch.normal_y[off..]);
                    let tx = ny;
                    let ty = s.neg(nx);

                    let m_a = s.load_f32s(&batch.inv_mass_a[off..]);
                    let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                    let m_b = s.load_f32s(&batch.inv_mass_b[off..]);
                    let i_b = s.load_f32s(&batch.inv_i_b[off..]);
                    let friction = s.load_f32s(&batch.friction[off..]);
                    let tangent_speed = s.load_f32s(&batch.tangent_speed[off..]);

                    // Unbiased 2×2 Block LCP normal relaxation pass (speculative bias only if `sep > 0`).
                    let rax0 = s.load_f32s(&batch.points[0].r_ax[off..]);
                    let ray0 = s.load_f32s(&batch.points[0].r_ay[off..]);
                    let rbx0 = s.load_f32s(&batch.points[0].r_bx[off..]);
                    let rby0 = s.load_f32s(&batch.points[0].r_by[off..]);
                    let rax1 = s.load_f32s(&batch.points[1].r_ax[off..]);
                    let ray1 = s.load_f32s(&batch.points[1].r_ay[off..]);
                    let rbx1 = s.load_f32s(&batch.points[1].r_bx[off..]);
                    let rby1 = s.load_f32s(&batch.points[1].r_by[off..]);

                    let rn_a0 = s.sub(s.mul(rax0, ny), s.mul(ray0, nx));
                    let rn_b0 = s.sub(s.mul(rbx0, ny), s.mul(rby0, nx));
                    let rn_a1 = s.sub(s.mul(rax1, ny), s.mul(ray1, nx));
                    let rn_b1 = s.sub(s.mul(rbx1, ny), s.mul(rby1, nx));

                    let srax0 = s.load_f32s(&batch.points[0].sep_r_ax[off..]);
                    let sray0 = s.load_f32s(&batch.points[0].sep_r_ay[off..]);
                    let srbx0 = s.load_f32s(&batch.points[0].sep_r_bx[off..]);
                    let srby0 = s.load_f32s(&batch.points[0].sep_r_by[off..]);
                    let rot_ax0 = s.sub(s.mul(qac, srax0), s.mul(qas, sray0));
                    let rot_ay0 = s.add(s.mul(qas, srax0), s.mul(qac, sray0));
                    let rot_bx0 = s.sub(s.mul(qbc, srbx0), s.mul(qbs, srby0));
                    let rot_by0 = s.add(s.mul(qbs, srbx0), s.mul(qbc, srby0));
                    let dsx0 = s.add(dpx, s.sub(rot_bx0, rot_ax0));
                    let dsy0 = s.add(dpy, s.sub(rot_by0, rot_ay0));
                    let sep0 = s.add(
                        s.load_f32s(&batch.points[0].base_sep[off..]),
                        s.add(s.mul(dsx0, nx), s.mul(dsy0, ny)),
                    );
                    s.store_f32s(sep0, &mut batch.points[0].separation[off..]);
                    let sb0 = s.select(s.cmp_gt(sep0, zero), s.mul(sep0, inv_h_v), zero);

                    let srax1 = s.load_f32s(&batch.points[1].sep_r_ax[off..]);
                    let sray1 = s.load_f32s(&batch.points[1].sep_r_ay[off..]);
                    let srbx1 = s.load_f32s(&batch.points[1].sep_r_bx[off..]);
                    let srby1 = s.load_f32s(&batch.points[1].sep_r_by[off..]);
                    let rot_ax1 = s.sub(s.mul(qac, srax1), s.mul(qas, sray1));
                    let rot_ay1 = s.add(s.mul(qas, srax1), s.mul(qac, sray1));
                    let rot_bx1 = s.sub(s.mul(qbc, srbx1), s.mul(qbs, srby1));
                    let rot_by1 = s.add(s.mul(qbs, srbx1), s.mul(qbc, srby1));
                    let dsx1 = s.add(dpx, s.sub(rot_bx1, rot_ax1));
                    let dsy1 = s.add(dpy, s.sub(rot_by1, rot_ay1));
                    let sep1 = s.add(
                        s.load_f32s(&batch.points[1].base_sep[off..]),
                        s.add(s.mul(dsx1, nx), s.mul(dsy1, ny)),
                    );
                    s.store_f32s(sep1, &mut batch.points[1].separation[off..]);
                    let sb1 = s.select(s.cmp_gt(sep1, zero), s.mul(sep1, inv_h_v), zero);

                    let n_mass0 = s.load_f32s(&batch.points[0].normal_mass[off..]);
                    let n_mass1 = s.load_f32s(&batch.points[1].normal_mass[off..]);
                    let old0 = s.load_f32s(&batch.points[0].normal_impulse[off..]);
                    let old1 = s.load_f32s(&batch.points[1].normal_impulse[off..]);

                    let dvx = s.sub(v_bx, v_ax);
                    let dvy = s.sub(v_by, v_ay);
                    let vnc = s.add(s.mul(dvx, nx), s.mul(dvy, ny));
                    let vn0 = s.sub(s.add(vnc, s.mul(w_b, rn_b0)), s.mul(w_a, rn_a0));
                    let vn1 = s.sub(s.add(vnc, s.mul(w_b, rn_b1)), s.mul(w_a, rn_a1));

                    let k00 = s.load_f32s(&batch.k00[off..]);
                    let k01 = s.load_f32s(&batch.k01[off..]);
                    let k11 = s.load_f32s(&batch.k11[off..]);
                    let inv_det = s.load_f32s(&batch.inv_det[off..]);
                    let use_block = s.cmp_gt(inv_det, zero);
                    let ka0 = s.add(s.mul(k00, old0), s.mul(k01, old1));
                    let ka1 = s.add(s.mul(k01, old0), s.mul(k11, old1));
                    let b0 = s.sub(s.sub(ka0, vn0), sb0);
                    let b1 = s.sub(s.sub(ka1, vn1), sb1);
                    let (blk_x0, blk_x1) = solve_block_lcp_2x2_simd(
                        s, k00, k01, k11, n_mass0, n_mass1, inv_det, b0, b1,
                    );
                    let blk_d0 = s.sub(blk_x0, old0);
                    let blk_d1 = s.sub(blk_x1, old1);

                    let (imp0, imp1) = if s.any_true(s.mask_not(use_block)) {
                        let seq_d0 = s.max(s.mul(s.neg(n_mass0), s.add(vn0, sb0)), s.neg(old0));
                        let vn1_after = s.add(vn1, s.mul(k01, seq_d0));
                        let seq_d1 =
                            s.max(s.mul(s.neg(n_mass1), s.add(vn1_after, sb1)), s.neg(old1));

                        (
                            s.select(use_block, blk_d0, seq_d0),
                            s.select(use_block, blk_d1, seq_d1),
                        )
                    } else {
                        (blk_d0, blk_d1)
                    };
                    let next0 = s.add(old0, imp0);
                    let next1 = s.add(old1, imp1);

                    s.store_f32s(next0, &mut batch.points[0].normal_impulse[off..]);
                    s.store_f32s(
                        s.add(
                            s.load_f32s(&batch.points[0].total_normal_impulse[off..]),
                            imp0,
                        ),
                        &mut batch.points[0].total_normal_impulse[off..],
                    );
                    s.store_f32s(next1, &mut batch.points[1].normal_impulse[off..]);
                    s.store_f32s(
                        s.add(
                            s.load_f32s(&batch.points[1].total_normal_impulse[off..]),
                            imp1,
                        ),
                        &mut batch.points[1].total_normal_impulse[off..],
                    );

                    let imp_sum = s.add(imp0, imp1);
                    let px = s.mul(imp_sum, nx);
                    let py = s.mul(imp_sum, ny);
                    let ang_a = s.add(s.mul(imp0, rn_a0), s.mul(imp1, rn_a1));
                    let ang_b = s.add(s.mul(imp0, rn_b0), s.mul(imp1, rn_b1));
                    v_ax = s.sub(v_ax, s.mul(m_a, px));
                    v_ay = s.sub(v_ay, s.mul(m_a, py));
                    w_a = s.sub(w_a, s.mul(i_a, ang_a));
                    v_bx = s.add(v_bx, s.mul(m_b, px));
                    v_by = s.add(v_by, s.mul(m_b, py));
                    w_b = s.add(w_b, s.mul(i_b, ang_b));

                    if batch.needs_rolling {
                        let prop0 = s.load_f32s(&batch.points[0].propagate_normal_impulse[off..]);
                        let prop1 = s.load_f32s(&batch.points[1].propagate_normal_impulse[off..]);
                        let total_n_imp = s.add(s.max(next0, prop0), s.max(next1, prop1));
                        let roll_res = s.load_f32s(&batch.rolling_resistance[off..]);
                        let roll_mass = s.load_f32s(&batch.rolling_mass[off..]);
                        let old_roll = s.load_f32s(&batch.rolling_impulse[off..]);
                        let max_roll = s.mul(roll_res, total_n_imp);
                        let cand_roll = s.sub(old_roll, s.mul(roll_mass, s.sub(w_b, w_a)));
                        let next_roll = s.min(s.max(cand_roll, s.neg(max_roll)), max_roll);
                        let d_roll = s.sub(next_roll, old_roll);
                        s.store_f32s(next_roll, &mut batch.rolling_impulse[off..]);
                        w_a = s.sub(w_a, s.mul(i_a, d_roll));
                        w_b = s.add(w_b, s.mul(i_b, d_roll));
                    }
                    // Coulomb tangent friction per contact point.
                    for pt in &mut batch.points {
                        let rax = s.load_f32s(&pt.r_ax[off..]);
                        let ray = s.load_f32s(&pt.r_ay[off..]);
                        let rbx = s.load_f32s(&pt.r_bx[off..]);
                        let rby = s.load_f32s(&pt.r_by[off..]);

                        let rt_a = s.sub(s.mul(rax, ty), s.mul(ray, tx));
                        let rt_b = s.sub(s.mul(rbx, ty), s.mul(rby, tx));

                        let dvx = s.sub(v_bx, v_ax);
                        let dvy = s.sub(v_by, v_ay);
                        let vtc = s.sub(s.add(s.mul(dvx, tx), s.mul(dvy, ty)), tangent_speed);
                        let vt = s.sub(s.add(vtc, s.mul(w_b, rt_b)), s.mul(w_a, rt_a));

                        let t_mass = s.load_f32s(&pt.tangent_mass[off..]);
                        let n_imp = s.load_f32s(&pt.normal_impulse[off..]);
                        let prop_n = s.load_f32s(&pt.propagate_normal_impulse[off..]);
                        let eff_n = s.max(n_imp, prop_n);
                        let old_t = s.load_f32s(&pt.tangent_impulse[off..]);
                        let max_f = s.mul(friction, eff_n);
                        let cand_t = s.sub(old_t, s.mul(t_mass, vt));
                        let next_t = s.min(s.max(cand_t, s.neg(max_f)), max_f);
                        let d_t = s.sub(next_t, old_t);
                        s.store_f32s(next_t, &mut pt.tangent_impulse[off..]);

                        let px = s.mul(d_t, tx);
                        let py = s.mul(d_t, ty);
                        v_ax = s.sub(v_ax, s.mul(m_a, px));
                        v_ay = s.sub(v_ay, s.mul(m_a, py));
                        w_a = s.sub(w_a, s.mul(i_a, s.mul(d_t, rt_a)));

                        v_bx = s.add(v_bx, s.mul(m_b, px));
                        v_by = s.add(v_by, s.mul(m_b, py));
                        w_b = s.add(w_b, s.mul(i_b, s.mul(d_t, rt_b)));
                    }

                    s.store_f32s(v_ax, &mut vax[off..]);
                    s.store_f32s(v_ay, &mut vay[off..]);
                    s.store_f32s(w_a, &mut wa[off..]);
                    s.store_f32s(v_bx, &mut vbx[off..]);
                    s.store_f32s(v_by, &mut vby[off..]);
                    s.store_f32s(w_b, &mut wb[off..]);
                    off += S::LANES;
                }
                pack_velocities_8(sa, &vax, &vay, &wa);
                pack_velocities_8(sb, &vbx, &vby, &wb);
            },
        );
    }
}

impl NormalBlock {
    // Solve both targets before changing either velocity. Bound each rebound
    // by its compression, including the impulse needed to arrest residual approach.
    fn bounce(self, vn: [f32; 2], initial: [f32; 2], compression: [f32; 2], e: f32) -> [f32; 2] {
        let solve = |scale: f32| {
            let (x, y) = solve_block_lcp_2x2_scalar(
                self.k00,
                self.k01,
                self.k11,
                1. / self.k00,
                1. / self.k11,
                self.inv_det,
                -(vn[0] + scale * initial[0]),
                -(vn[1] + scale * initial[1]),
            );
            [x, y]
        };
        let approach = solve(0.);
        let target = solve(e);
        core::array::from_fn(|i| {
            min_f32(target[i], approach[i] + e * (compression[i] + approach[i]))
        })
    }
}

struct Restitution2dKernel<'a> {
    slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
    threshold: f32,
}

impl SimdDispatch for Restitution2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let neg_thresh = s.splat_f32(-self.threshold);
        let zero = s.splat_f32(0.0);

        self.slice.for_each_batch(
            #[inline(always)]
            |batch, sa, sb| {
                let mut single = batch.restitution;
                for (i, e) in single
                    .iter_mut()
                    .enumerate()
                    .take(batch.lane_count as usize)
                {
                    if *e <= 0.
                        || batch.inv_det[i] == 0.
                        || !batch.points.iter().all(|p| {
                            p.rel_vel[i] < -self.threshold && p.total_normal_impulse[i] > 0.
                        })
                    {
                        continue;
                    }
                    let n = Vec2::new(batch.normal_x[i], batch.normal_y[i]);
                    let ra = batch
                        .points
                        .each_ref()
                        .map(|p| Vec2::new(p.r_ax[i], p.r_ay[i]).perp_dot(n));
                    let rb = batch
                        .points
                        .each_ref()
                        .map(|p| Vec2::new(p.r_bx[i], p.r_by[i]).perp_dot(n));
                    let (a, b) = (&mut sa[i], &mut sb[i]);
                    let speed = (b.lin_vel - a.lin_vel).dot(n);
                    let vn: [f32; 2] =
                        core::array::from_fn(|j| speed + b.ang_vel * rb[j] - a.ang_vel * ra[j]);
                    let block = NormalBlock {
                        k00: batch.k00[i],
                        k01: batch.k01[i],
                        k11: batch.k11[i],
                        inv_det: batch.inv_det[i],
                    };
                    let [x, y] = block.bounce(
                        vn,
                        batch.points.each_ref().map(|p| p.rel_vel[i]),
                        batch.points.each_ref().map(|p| p.total_normal_impulse[i]),
                        *e,
                    );
                    batch.points[0].total_normal_impulse[i] += x;
                    batch.points[1].total_normal_impulse[i] += y;
                    let p = n * (x + y);
                    a.lin_vel -= p * batch.inv_mass_a[i];
                    b.lin_vel += p * batch.inv_mass_b[i];
                    a.ang_vel -= batch.inv_i_a[i] * (x * ra[0] + y * ra[1]);
                    b.ang_vel += batch.inv_i_b[i] * (x * rb[0] + y * rb[1]);
                    *e = 0.;
                }
                let UnpackedStates8 {
                    vx: mut vax,
                    vy: mut vay,
                    w: mut wa,
                    ..
                } = unpack_states_8(sa);
                let UnpackedStates8 {
                    vx: mut vbx,
                    vy: mut vby,
                    w: mut wb,
                    ..
                } = unpack_states_8(sb);

                let mut off = 0usize;
                while off < WIDE {
                    let restitution = s.load_f32s(&single[off..]);
                    let has_e = s.cmp_gt(restitution, zero);
                    if s.any_true(has_e) {
                        let mut v_ax = s.load_f32s(&vax[off..]);
                        let mut v_ay = s.load_f32s(&vay[off..]);
                        let mut w_a = s.load_f32s(&wa[off..]);
                        let mut v_bx = s.load_f32s(&vbx[off..]);
                        let mut v_by = s.load_f32s(&vby[off..]);
                        let mut w_b = s.load_f32s(&wb[off..]);

                        let nx = s.load_f32s(&batch.normal_x[off..]);
                        let ny = s.load_f32s(&batch.normal_y[off..]);
                        let m_a = s.load_f32s(&batch.inv_mass_a[off..]);
                        let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                        let m_b = s.load_f32s(&batch.inv_mass_b[off..]);
                        let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                        for pt in &mut batch.points {
                            let rel_v = s.load_f32s(&pt.rel_vel[off..]);
                            let tot_n = s.load_f32s(&pt.total_normal_impulse[off..]);
                            let active = s.mask_and(
                                s.mask_and(has_e, s.cmp_lt(rel_v, neg_thresh)),
                                s.cmp_gt(tot_n, zero),
                            );
                            if !s.any_true(active) {
                                continue;
                            }
                            let rax = s.load_f32s(&pt.r_ax[off..]);
                            let ray = s.load_f32s(&pt.r_ay[off..]);
                            let rbx = s.load_f32s(&pt.r_bx[off..]);
                            let rby = s.load_f32s(&pt.r_by[off..]);
                            let rn_a = s.sub(s.mul(rax, ny), s.mul(ray, nx));
                            let rn_b = s.sub(s.mul(rbx, ny), s.mul(rby, nx));

                            let dvx = s.sub(v_bx, v_ax);
                            let dvy = s.sub(v_by, v_ay);
                            let vnc = s.add(s.mul(dvx, nx), s.mul(dvy, ny));
                            let vn = s.sub(s.add(vnc, s.mul(w_b, rn_b)), s.mul(w_a, rn_a));

                            let n_mass = s.load_f32s(&pt.normal_mass[off..]);
                            // Each point is visited once in this post-step pass,
                            // so the entire accumulated impulse is compression.
                            // Keep the Poisson bounce out of the next warm start.
                            let compression = s.max_zero(tot_n);
                            let raw = s.mul(s.neg(n_mass), s.add(vn, s.mul(restitution, rel_v)));
                            let clamped = s.max_zero(raw);
                            let approach = s.min(s.max_zero(s.mul(s.neg(n_mass), vn)), clamped);
                            let allowance = s.mul(restitution, s.add(compression, approach));
                            let bounded = s.min(clamped, s.add(approach, s.max_zero(allowance)));
                            let imp = s.select(active, bounded, zero);
                            s.store_f32s(s.add(tot_n, imp), &mut pt.total_normal_impulse[off..]);

                            let px = s.mul(imp, nx);
                            let py = s.mul(imp, ny);
                            v_ax = s.sub(v_ax, s.mul(m_a, px));
                            v_ay = s.sub(v_ay, s.mul(m_a, py));
                            w_a = s.sub(w_a, s.mul(i_a, s.mul(imp, rn_a)));

                            v_bx = s.add(v_bx, s.mul(m_b, px));
                            v_by = s.add(v_by, s.mul(m_b, py));
                            w_b = s.add(w_b, s.mul(i_b, s.mul(imp, rn_b)));
                        }

                        s.store_f32s(v_ax, &mut vax[off..]);
                        s.store_f32s(v_ay, &mut vay[off..]);
                        s.store_f32s(w_a, &mut wa[off..]);
                        s.store_f32s(v_bx, &mut vbx[off..]);
                        s.store_f32s(v_by, &mut vby[off..]);
                        s.store_f32s(w_b, &mut wb[off..]);
                    }
                    off += S::LANES;
                }
                pack_velocities_8(sa, &vax, &vay, &wa);
                pack_velocities_8(sb, &vbx, &vby, &wb);
            },
        );
    }
}

struct RestitutionPropagate2dKernel<'a> {
    slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
    threshold: f32,
    h: f32,
    slop: f32,
}

impl SimdDispatch for RestitutionPropagate2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let neg_thresh = s.splat_f32(-self.threshold);
        let h_v = s.splat_f32(self.h);
        let slop_v = s.splat_f32(self.slop);
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);

        self.slice.for_each_batch(
            #[inline(always)]
            |batch, sa, sb| {
                let mut single = batch.restitution;
                for (i, e) in single
                    .iter_mut()
                    .enumerate()
                    .take(batch.lane_count as usize)
                {
                    if *e <= 0.0 || batch.inv_det[i] == 0.0 {
                        continue;
                    }
                    let n = Vec2::new(batch.normal_x[i], batch.normal_y[i]);
                    let ra = batch
                        .points
                        .each_ref()
                        .map(|p| Vec2::new(p.r_ax[i], p.r_ay[i]).perp_dot(n));
                    let rb = batch
                        .points
                        .each_ref()
                        .map(|p| Vec2::new(p.r_bx[i], p.r_by[i]).perp_dot(n));
                    let (a, b) = (&mut sa[i], &mut sb[i]);
                    let speed = (b.lin_vel - a.lin_vel).dot(n);
                    let vn: [f32; 2] =
                        core::array::from_fn(|j| speed + b.ang_vel * rb[j] - a.ang_vel * ra[j]);
                    let active_both = (0..2).all(|j| {
                        let sep = batch.points[j].separation[i];
                        vn[j] < -self.threshold && (sep <= self.slop || sep + vn[j] * self.h <= 0.0)
                    });
                    if !active_both {
                        continue;
                    }
                    let (x, y) = solve_block_lcp_2x2_scalar(
                        batch.k00[i],
                        batch.k01[i],
                        batch.k11[i],
                        batch.points[0].normal_mass[i],
                        batch.points[1].normal_mass[i],
                        batch.inv_det[i],
                        -(1.0 + *e) * vn[0],
                        -(1.0 + *e) * vn[1],
                    );
                    batch.points[0].total_normal_impulse[i] += x;
                    batch.points[1].total_normal_impulse[i] += y;
                    batch.points[0].propagate_normal_impulse[i] += x;
                    batch.points[1].propagate_normal_impulse[i] += y;
                    if x > 0.0 {
                        batch.points[0].normal_impulse[i] = 0.0;
                        batch.points[0].tangent_impulse[i] = 0.0;
                    }
                    if y > 0.0 {
                        batch.points[1].normal_impulse[i] = 0.0;
                        batch.points[1].tangent_impulse[i] = 0.0;
                    }
                    if x > 0.0 || y > 0.0 {
                        batch.rolling_impulse[i] = 0.0;
                    }
                    batch.points[0].rel_vel[i] = min_f32(batch.points[0].rel_vel[i], vn[0]);
                    batch.points[1].rel_vel[i] = min_f32(batch.points[1].rel_vel[i], vn[1]);
                    let p = n * (x + y);
                    a.lin_vel -= p * batch.inv_mass_a[i];
                    b.lin_vel += p * batch.inv_mass_b[i];
                    a.ang_vel -= batch.inv_i_a[i] * (x * ra[0] + y * ra[1]);
                    b.ang_vel += batch.inv_i_b[i] * (x * rb[0] + y * rb[1]);
                    *e = 0.0;
                }
                let UnpackedStates8 {
                    vx: mut vax,
                    vy: mut vay,
                    w: mut wa,
                    ..
                } = unpack_states_8(sa);
                let UnpackedStates8 {
                    vx: mut vbx,
                    vy: mut vby,
                    w: mut wb,
                    ..
                } = unpack_states_8(sb);

                let mut off = 0usize;
                while off < WIDE {
                    let restitution = s.load_f32s(&single[off..]);
                    let has_e = s.cmp_gt(restitution, zero);
                    if s.any_true(has_e) {
                        let mut v_ax = s.load_f32s(&vax[off..]);
                        let mut v_ay = s.load_f32s(&vay[off..]);
                        let mut w_a = s.load_f32s(&wa[off..]);
                        let mut v_bx = s.load_f32s(&vbx[off..]);
                        let mut v_by = s.load_f32s(&vby[off..]);
                        let mut w_b = s.load_f32s(&wb[off..]);

                        let nx = s.load_f32s(&batch.normal_x[off..]);
                        let ny = s.load_f32s(&batch.normal_y[off..]);
                        let m_a = s.load_f32s(&batch.inv_mass_a[off..]);
                        let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                        let m_b = s.load_f32s(&batch.inv_mass_b[off..]);
                        let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                        for pt in &mut batch.points {
                            let n_mass = s.load_f32s(&pt.normal_mass[off..]);
                            let rax = s.load_f32s(&pt.r_ax[off..]);
                            let ray = s.load_f32s(&pt.r_ay[off..]);
                            let rbx = s.load_f32s(&pt.r_bx[off..]);
                            let rby = s.load_f32s(&pt.r_by[off..]);
                            let rn_a = s.sub(s.mul(rax, ny), s.mul(ray, nx));
                            let rn_b = s.sub(s.mul(rbx, ny), s.mul(rby, nx));

                            let dvx = s.sub(v_bx, v_ax);
                            let dvy = s.sub(v_by, v_ay);
                            let vnc = s.add(s.mul(dvx, nx), s.mul(dvy, ny));
                            let vn = s.sub(s.add(vnc, s.mul(w_b, rn_b)), s.mul(w_a, rn_a));
                            let sep = s.load_f32s(&pt.separation[off..]);
                            let closing = s.mask_or(
                                s.cmp_le(sep, slop_v),
                                s.cmp_le(s.add(sep, s.mul(vn, h_v)), zero),
                            );
                            let active = s.mask_and(
                                s.mask_and(has_e, s.cmp_lt(vn, neg_thresh)),
                                s.mask_and(closing, s.cmp_gt(n_mass, zero)),
                            );
                            if !s.any_true(active) {
                                continue;
                            }
                            let raw = s.mul(s.neg(n_mass), s.mul(s.add(one, restitution), vn));
                            let imp = s.select(active, s.max_zero(raw), zero);
                            let fired = s.mask_and(active, s.cmp_gt(imp, zero));
                            let prev_tot = s.load_f32s(&pt.total_normal_impulse[off..]);
                            s.store_f32s(s.add(prev_tot, imp), &mut pt.total_normal_impulse[off..]);
                            let prev_prop = s.load_f32s(&pt.propagate_normal_impulse[off..]);
                            s.store_f32s(
                                s.add(prev_prop, imp),
                                &mut pt.propagate_normal_impulse[off..],
                            );
                            let old_n = s.load_f32s(&pt.normal_impulse[off..]);
                            s.store_f32s(
                                s.select(fired, zero, old_n),
                                &mut pt.normal_impulse[off..],
                            );
                            let old_t = s.load_f32s(&pt.tangent_impulse[off..]);
                            s.store_f32s(
                                s.select(fired, zero, old_t),
                                &mut pt.tangent_impulse[off..],
                            );
                            if batch.needs_rolling {
                                let old_roll = s.load_f32s(&batch.rolling_impulse[off..]);
                                s.store_f32s(
                                    s.select(fired, zero, old_roll),
                                    &mut batch.rolling_impulse[off..],
                                );
                            }
                            let prev_rv = s.load_f32s(&pt.rel_vel[off..]);
                            s.store_f32s(
                                s.select(active, s.min(prev_rv, vn), prev_rv),
                                &mut pt.rel_vel[off..],
                            );

                            let px = s.mul(imp, nx);
                            let py = s.mul(imp, ny);
                            v_ax = s.sub(v_ax, s.mul(m_a, px));
                            v_ay = s.sub(v_ay, s.mul(m_a, py));
                            w_a = s.sub(w_a, s.mul(i_a, s.mul(imp, rn_a)));

                            v_bx = s.add(v_bx, s.mul(m_b, px));
                            v_by = s.add(v_by, s.mul(m_b, py));
                            w_b = s.add(w_b, s.mul(i_b, s.mul(imp, rn_b)));
                        }

                        s.store_f32s(v_ax, &mut vax[off..]);
                        s.store_f32s(v_ay, &mut vay[off..]);
                        s.store_f32s(w_a, &mut wa[off..]);
                        s.store_f32s(v_bx, &mut vbx[off..]);
                        s.store_f32s(v_by, &mut vby[off..]);
                        s.store_f32s(w_b, &mut wb[off..]);
                    }
                    off += S::LANES;
                }
                pack_velocities_8(sa, &vax, &vay, &wa);
                pack_velocities_8(sb, &vbx, &vby, &wb);
            },
        );
    }
}

#[inline(always)]
fn read_scalar_state(encoded: u32, awake: &[BodyState2d], readonly: &[BodyState2d]) -> BodyState2d {
    let idx = decode_state_index(encoded);
    if is_dynamic_state(encoded) {
        awake[idx]
    } else {
        readonly[idx]
    }
}

#[inline(always)]
fn write_scalar_state(encoded: u32, val: BodyState2d, awake: &mut [BodyState2d]) {
    if is_dynamic_state(encoded) {
        awake[decode_state_index(encoded)] = val;
    }
}

/// Prepared scalar state shared across substeps of one 2D solver tick (used by both
/// `solve_2d_step` and pull-model `begin_step`/`continue_step` for 0-bit parity).
#[derive(Copy, Clone, Debug)]
pub(crate) struct PreparedStep2d {
    pub step_index: u64,
    pub h: f32,
    pub inv_h: f32,
    pub gravity: Vec2,
    pub max_ang_speed_normal: f32,
    pub max_ang_speed_bullet: f32,
    pub simd_level: SimdLevel,
    pub substeps: u32,
    pub warm_scale: f32,
    pub bounce: [bool; GRAPH_COLOR_COUNT - 1],
    pub post_warm_digest: [u8; 32],
}

impl Default for PreparedStep2d {
    fn default() -> Self {
        Self {
            step_index: 0,
            h: 0.0,
            inv_h: 0.0,
            gravity: Vec2::ZERO,
            max_ang_speed_normal: 0.0,
            max_ang_speed_bullet: 0.0,
            simd_level: SimdLevel::Scalar4,
            substeps: 0,
            warm_scale: 1.0,
            bounce: [false; GRAPH_COLOR_COUNT - 1],
            post_warm_digest: [0u8; 32],
        }
    }
}

/// Prepares SIMD contact batches, overflow contacts, joints, extensions, and custom constraints
/// once at the start of a tick.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_2d_step(
    step_index: u64,
    dt: f32,
    prev_substep_h: f32,
    gravity: Vec2,
    config: &SolverConfig,
    bodies: &mut [BodyData2d],
    shapes: &[ShapeRecord2d],
    contacts: &[ContactRecord2d],
    joints: &[JointRecord2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &mut ColorPairs,
    extensions: &mut crate::world::extension::Extensions,
    scheduler: &dyn TaskScheduler,
) -> Result<PreparedStep2d, PhysicsError> {
    let substeps = config.substeps + config.extra_substeps;
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
    let inv_dt = 1.0 / dt;
    let max_ang_speed_normal = MAX_ANGULAR_ROTATION_PER_STEP_2D * inv_dt;
    let max_ang_speed_bullet = MAX_BULLET_ROTATION_PER_STEP_2D * inv_dt;
    let simd_level = SimdLevel::resolve(config.simd_mode);

    let dyn_softness = Softness::from_hertz_zeta_with_cap(
        config.contact_hertz,
        config.contact_damping_ratio,
        h,
        0.125,
    );
    let static_softness = Softness::from_hertz_zeta_with_cap(
        config.contact_hertz * config.static_hertz_multiplier,
        config.contact_damping_ratio,
        h,
        0.25,
    );
    let warm_scale = if !config.enable_warm_starting {
        0.0
    } else if prev_substep_h > 0.0 {
        min_f32(h / prev_substep_h, 4.0)
    } else {
        1.0
    };

    let mut bounce = [false; GRAPH_COLOR_COUNT - 1];
    // 1. Prepare SIMD contact batches for colors `0..31` and scalar overflow color `31`.
    for c in 0..(GRAPH_COLOR_COUNT - 1) {
        pairs_by_color.contacts[c].clear();
        let c_indices = &graph.color(c).contacts;
        let batches = &mut scratch.batches_by_color[c];
        batches.resize_with(c_indices.len().div_ceil(WIDE), SimdContactBatch2d::default);
        for (b, batch) in batches.iter_mut().enumerate() {
            let mut pair = ([STATIC_DUMMY_ENCODED; WIDE], [STATIC_DUMMY_ENCODED; WIDE]);
            let start = b * WIDE;
            let count = (c_indices.len() - start).min(WIDE);
            // Only shrinking tails expose previously live lanes as padding.
            if count < batch.lane_count as usize {
                *batch = SimdContactBatch2d::default();
            }
            batch.needs_rolling = false;
            batch.lane_count = count as u8;
            for lane in 0..count {
                let ci = c_indices[start + lane];
                let contact = &contacts[ci as usize];
                let ba_idx = contact.body_a.index as usize;
                let bb_idx = contact.body_b.index as usize;
                let enc_a = scratch.body_to_encoded[ba_idx];
                let enc_b = scratch.body_to_encoded[bb_idx];
                pair.0[lane] = enc_a;
                pair.1[lane] = enc_b;
                batch.contact_indices[lane] = ci;

                let ba = &bodies[ba_idx];
                let bb = &bodies[bb_idx];
                let mut soft = if !is_dynamic_state(enc_a) || !is_dynamic_state(enc_b) {
                    static_softness
                } else {
                    dyn_softness
                };

                let n = contact.manifold.normal;
                let t = Vec2::new(n.y, -n.x);
                batch.normal_x[lane] = n.x;
                batch.normal_y[lane] = n.y;
                batch.inv_mass_a[lane] = ba.inv_mass;
                batch.inv_i_a[lane] = ba.inv_inertia;
                batch.inv_mass_b[lane] = bb.inv_mass;
                batch.inv_i_b[lane] = bb.inv_inertia;
                batch.friction[lane] = contact.friction;
                batch.restitution[lane] = contact.restitution;
                bounce[c] |= contact.restitution > 0.;
                batch.rolling_resistance[lane] = contact.rolling_resistance;
                let old_roll = warm_scale * contact.manifold.rolling_impulse;
                batch.rolling_impulse[lane] = old_roll;
                let rolling = contact.rolling_resistance != 0.0 || old_roll != 0.0;
                batch.needs_rolling |= rolling;
                let k_roll = ba.inv_inertia + bb.inv_inertia;
                batch.rolling_mass[lane] = if rolling && k_roll > 0.0 {
                    1.0 / k_roll
                } else {
                    0.0
                };
                batch.tangent_speed[lane] = contact.tangent_speed;
                batch.bias_rate[lane] = soft.bias_rate;
                let mut an = [0.; 2];
                let mut bn = [0.; 2];

                let sa = read_scalar_state(enc_a, &scratch.awake_states, &scratch.readonly_states);
                let sb = read_scalar_state(enc_b, &scratch.awake_states, &scratch.readonly_states);

                let mass_sum = ba.inv_mass + bb.inv_mass;
                let rad_a = shape_skin_radius(&shapes[contact.shape_a.index as usize].shape);
                let rad_b = shape_skin_radius(&shapes[contact.shape_b.index as usize].shape);
                for p_idx in 0..(contact.manifold.point_count as usize).min(2) {
                    let mp = &contact.manifold.points[p_idx];
                    let r_a = ba.transform.q.rotate(mp.local_anchor_a - ba.local_center);
                    let r_b = bb.transform.q.rotate(mp.local_anchor_b - bb.local_center);
                    let sep_r_a = r_a - n * rad_a;
                    let sep_r_b = r_b + n * rad_b;
                    let pt = &mut batch.points[p_idx];
                    pt.r_ax[lane] = r_a.x;
                    pt.r_ay[lane] = r_a.y;
                    pt.r_bx[lane] = r_b.x;
                    pt.r_by[lane] = r_b.y;
                    pt.sep_r_ax[lane] = sep_r_a.x;
                    pt.sep_r_ay[lane] = sep_r_a.y;
                    pt.sep_r_bx[lane] = sep_r_b.x;
                    pt.sep_r_by[lane] = sep_r_b.y;
                    pt.base_sep[lane] = mp.separation - (sep_r_b - sep_r_a).dot(n);
                    pt.separation[lane] =
                        pt.base_sep[lane] + (Vec2::ZERO + (sep_r_b - sep_r_a)).dot(n);
                    let rn_a = r_a.perp_dot(n);
                    let rn_b = r_b.perp_dot(n);
                    an[p_idx] = rn_a;
                    bn[p_idx] = rn_b;
                    let kn =
                        mass_sum + (ba.inv_inertia * rn_a * rn_a) + (bb.inv_inertia * rn_b * rn_b);
                    pt.normal_mass[lane] = if kn > 0.0 { 1.0 / kn } else { 0.0 };

                    let rt_a = r_a.perp_dot(t);
                    let rt_b = r_b.perp_dot(t);
                    let kt =
                        mass_sum + (ba.inv_inertia * rt_a * rt_a) + (bb.inv_inertia * rt_b * rt_b);
                    pt.tangent_mass[lane] = if kt > 0.0 { 1.0 / kt } else { 0.0 };
                    pt.normal_impulse[lane] = warm_scale * mp.normal_impulse;
                    pt.tangent_impulse[lane] = warm_scale * mp.tangent_impulse;
                    pt.total_normal_impulse[lane] = 0.0;
                    pt.propagate_normal_impulse[lane] = 0.0;

                    let vra = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                    let vrb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                    pt.rel_vel[lane] = n.dot(vrb - vra);
                }
                if contact.manifold.point_count == 2 {
                    let block = NormalBlock::prepare(
                        [ba.inv_mass, bb.inv_mass],
                        ba.inv_inertia,
                        bb.inv_inertia,
                        an,
                        bn,
                        &mut soft,
                    );
                    batch.k00[lane] = block.k00;
                    batch.k01[lane] = block.k01;
                    batch.k11[lane] = block.k11;
                    batch.inv_det[lane] = block.inv_det;
                } else {
                    batch.k00[lane] = 0.;
                    batch.k01[lane] = 0.;
                    batch.k11[lane] = 0.;
                    batch.inv_det[lane] = 0.;
                    let pt = &mut batch.points[1];
                    pt.r_ax[lane] = 0.;
                    pt.r_ay[lane] = 0.;
                    pt.r_bx[lane] = 0.;
                    pt.r_by[lane] = 0.;
                    pt.sep_r_ax[lane] = 0.;
                    pt.sep_r_ay[lane] = 0.;
                    pt.sep_r_bx[lane] = 0.;
                    pt.sep_r_by[lane] = 0.;
                    pt.base_sep[lane] = 0.;
                    pt.normal_mass[lane] = 0.;
                    pt.tangent_mass[lane] = 0.;
                    pt.normal_impulse[lane] = 0.;
                    pt.tangent_impulse[lane] = 0.;
                    pt.total_normal_impulse[lane] = 0.;
                    pt.propagate_normal_impulse[lane] = 0.;
                    pt.separation[lane] = 0.;
                    pt.rel_vel[lane] = 0.;
                }
                batch.mass_scale[lane] = soft.mass_scale;
                batch.impulse_scale[lane] = soft.impulse_scale;
            }
            pairs_by_color.contacts[c].push(pair);
        }
    }

    // Overflow color 31 contacts.
    scratch.overflow_contacts.clear();
    for &ci in &graph.color(OVERFLOW_COLOR_INDEX).contacts {
        let contact = &contacts[ci as usize];
        let ba_idx = contact.body_a.index as usize;
        let bb_idx = contact.body_b.index as usize;
        let enc_a = scratch.body_to_encoded[ba_idx];
        let enc_b = scratch.body_to_encoded[bb_idx];
        let ba = &bodies[ba_idx];
        let bb = &bodies[bb_idx];
        let soft = if !is_dynamic_state(enc_a) || !is_dynamic_state(enc_b) {
            static_softness
        } else {
            dyn_softness
        };
        let n = contact.manifold.normal;
        let t = Vec2::new(n.y, -n.x);
        let k_roll = ba.inv_inertia + bb.inv_inertia;
        let sa = read_scalar_state(enc_a, &scratch.awake_states, &scratch.readonly_states);
        let sb = read_scalar_state(enc_b, &scratch.awake_states, &scratch.readonly_states);

        let mut oc = OverflowContact2d {
            block: NormalBlock::default(),
            contact_index: ci,
            encoded_a: enc_a,
            encoded_b: enc_b,
            normal: n,
            inv_mass_a: ba.inv_mass,
            inv_i_a: ba.inv_inertia,
            inv_mass_b: bb.inv_mass,
            inv_i_b: bb.inv_inertia,
            friction: contact.friction,
            restitution: contact.restitution,
            rolling_resistance: contact.rolling_resistance,
            rolling_mass: if k_roll > 0.0 { 1.0 / k_roll } else { 0.0 },
            rolling_impulse: warm_scale * contact.manifold.rolling_impulse,
            tangent_speed: contact.tangent_speed,
            softness: soft,
            point_count: contact.manifold.point_count.min(2),
            r_a: [Vec2::ZERO; 2],
            r_b: [Vec2::ZERO; 2],
            sep_r_a: [Vec2::ZERO; 2],
            sep_r_b: [Vec2::ZERO; 2],
            base_sep: [0.0; 2],
            normal_mass: [0.0; 2],
            tangent_mass: [0.0; 2],
            normal_impulse: [0.0; 2],
            tangent_impulse: [0.0; 2],
            total_normal_impulse: [0.0; 2],
            propagate_normal_impulse: [0.0; 2],
            rel_vel: [0.0; 2],
        };
        let rad_a = shape_skin_radius(&shapes[contact.shape_a.index as usize].shape);
        let rad_b = shape_skin_radius(&shapes[contact.shape_b.index as usize].shape);
        for p_idx in 0..(oc.point_count as usize) {
            let mp = &contact.manifold.points[p_idx];
            let r_a = ba.transform.q.rotate(mp.local_anchor_a - ba.local_center);
            let r_b = bb.transform.q.rotate(mp.local_anchor_b - bb.local_center);
            let sep_r_a = r_a - n * rad_a;
            let sep_r_b = r_b + n * rad_b;
            oc.r_a[p_idx] = r_a;
            oc.r_b[p_idx] = r_b;
            oc.sep_r_a[p_idx] = sep_r_a;
            oc.sep_r_b[p_idx] = sep_r_b;
            oc.base_sep[p_idx] = mp.separation - (sep_r_b - sep_r_a).dot(n);
            let rn_a = r_a.perp_dot(n);
            let rn_b = r_b.perp_dot(n);
            let kn = (ba.inv_mass + bb.inv_mass)
                + (ba.inv_inertia * rn_a * rn_a)
                + (bb.inv_inertia * rn_b * rn_b);
            oc.normal_mass[p_idx] = if kn > 0.0 { 1.0 / kn } else { 0.0 };
            let rt_a = r_a.perp_dot(t);
            let rt_b = r_b.perp_dot(t);
            let kt = (ba.inv_mass + bb.inv_mass)
                + (ba.inv_inertia * rt_a * rt_a)
                + (bb.inv_inertia * rt_b * rt_b);
            oc.tangent_mass[p_idx] = if kt > 0.0 { 1.0 / kt } else { 0.0 };
            oc.normal_impulse[p_idx] = warm_scale * mp.normal_impulse;
            oc.tangent_impulse[p_idx] = warm_scale * mp.tangent_impulse;
            let vra = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
            let vrb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
            oc.rel_vel[p_idx] = n.dot(vrb - vra);
        }
        if oc.point_count == 2 {
            oc.block = NormalBlock::prepare(
                [oc.inv_mass_a, oc.inv_mass_b],
                oc.inv_i_a,
                oc.inv_i_b,
                oc.r_a.map(|r| r.perp_dot(n)),
                oc.r_b.map(|r| r.perp_dot(n)),
                &mut oc.softness,
            );
        }
        scratch.overflow_contacts.push(oc);
    }

    let stage = JointStage {
        scheduler,
        cutoff: config.min_parallel_color_constraints,
        simd: simd_level,
        h,
        warm_scale,
    };
    stage.prepare_data(
        graph,
        &mut pairs_by_color.pin_pairs,
        &mut pairs_by_color.joints,
        scratch,
        bodies,
        joints,
    )?;

    use crate::world::extension::Stage;
    if !config.enable_warm_starting {
        extensions.clear_impulses()
    }
    extensions.run(Stage::Step, step_index, 0, h, scratch, bodies)?;
    scratch.awake_travel.clear();
    scratch.awake_travel.resize(scratch.awake_states.len(), 0.);
    scratch.readonly_travel.clear();
    scratch
        .readonly_travel
        .resize(scratch.readonly_states.len(), 0.);

    Ok(PreparedStep2d {
        step_index,
        h,
        inv_h,
        gravity,
        max_ang_speed_normal,
        max_ang_speed_bullet,
        simd_level,
        substeps,
        warm_scale,
        bounce,
        post_warm_digest: [0u8; 32],
    })
}

/// Executes a contiguous substep range `range` (e.g. `0..substeps` or pull-step chunks) with
/// bit-identical results regardless of how the range is partitioned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_2d_substep_range(
    prep: &mut PreparedStep2d,
    range: core::ops::Range<u32>,
    config: &SolverConfig,
    bodies: &mut [BodyData2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    extensions: &mut crate::world::extension::Extensions,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
) -> Result<(), PhysicsError> {
    if range.is_empty() {
        return Ok(());
    }
    let stage = JointStage {
        scheduler,
        cutoff: config.min_parallel_color_constraints,
        simd: prep.simd_level,
        h: prep.h,
        warm_scale: prep.warm_scale,
    };
    let joint_proofs = JointStage::verify_proofs(
        graph,
        &pairs_by_color.pin_pairs,
        &pairs_by_color.joints,
        scratch,
    )?;
    let mut proofs: [Option<baryx_core::disjoint::VerifiedColorPairs<'_, WIDE>>;
        GRAPH_COLOR_COUNT - 1] = core::array::from_fn(|_| None);
    for (proof, pairs) in proofs.iter_mut().zip(pairs_by_color.contacts.iter()) {
        if !pairs.is_empty() {
            *proof = Some(scratch.verifier.verify_into_batch_view(
                scratch.awake_states.len(),
                scratch.readonly_states.len(),
                pairs,
            )?);
        }
    }
    let min_par_constraints = config.min_parallel_color_constraints;
    let h = prep.h;
    let inv_h = prep.inv_h;
    let gravity = prep.gravity;
    let simd_level = prep.simd_level;
    let step_index = prep.step_index;
    let substeps = prep.substeps;

    use crate::world::custom::CustomStage;
    use crate::world::extension::Stage;
    use baryx_core::{
        disjoint::{for_each_dense_chunk, for_each_dense_pair},
        scheduler::TaskKind,
    };

    for substep in range {
        if !config.enable_warm_starting {
            for color_batches in &mut scratch.batches_by_color {
                for batch in color_batches {
                    batch.rolling_impulse = [0.0; WIDE];
                    for pt in &mut batch.points {
                        pt.normal_impulse = [0.0; WIDE];
                        pt.tangent_impulse = [0.0; WIDE];
                    }
                }
            }
            for oc in &mut scratch.overflow_contacts {
                oc.rolling_impulse = 0.0;
                oc.normal_impulse = [0.0; 2];
                oc.tangent_impulse = [0.0; 2];
            }
            scratch.pins.clear_impulses();
            for color in &mut scratch.joint_colors {
                color.clear_impulses();
            }
            for pj in &mut scratch.overflow_joints {
                pj.clear_substep_impulses();
            }
        }

        if config.enable_restitution_propagation {
            for color_batches in &mut scratch.batches_by_color {
                for batch in color_batches {
                    for pt in &mut batch.points {
                        pt.propagate_normal_impulse = [0.0; WIDE];
                    }
                }
            }
            for oc in &mut scratch.overflow_contacts {
                oc.propagate_normal_impulse = [0.0; 2];
            }
        }

        // 2a. Integrate velocities (gravity + forces + Padé damping + 1e-20 subnormal flush).
        let count = scratch.awake_states.len();
        let grain = if count < 2048 { count.max(1) } else { 256 };
        for_each_dense_chunk(
            &mut scratch.awake_states,
            grain,
            TaskKind::SolverGang,
            scheduler,
            |base, states| {
                for (st, &id) in states.iter_mut().zip(&scratch.dynamic_awake_bodies[base..]) {
                    integrate_velocity_2d(st, &bodies[id as usize], gravity, h);
                }
            },
        )?;

        // 2a-bis. Optional multi-pass elastic restitution wave propagation (Newton's cradle).
        // Executed BEFORE warm-start on true integrated incoming velocity so cached support loads
        // can never manufacture kinetic energy from rest.
        if config.enable_restitution_propagation {
            let passes = config.restitution_iterations.max(1);
            for _ in 0..passes {
                for c in 0..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 && prep.bounce[c] {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(
                                    simd_level,
                                    RestitutionPropagate2dKernel {
                                        slice,
                                        threshold: config.restitution_threshold,
                                        h,
                                        slop: config.linear_slop,
                                    },
                                );
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    restitution_propagate_overflow_2d(
                        oc,
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        config.restitution_threshold,
                        h,
                        config.linear_slop,
                    );
                }
            }
        }

        if !config.enable_warm_starting {
            extensions.clear_impulses();
        }
        extensions.run(Stage::Substep, step_index, substep, h, scratch, bodies)?;

        let has_custom = !custom.is_empty();

        // 2b. Warm start all contact components, joints, extensions, and custom constraints.
        if !has_custom {
            if config.enable_warm_starting {
                for c in 0..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, WarmStart2dKernel { slice });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    warm_start_overflow_2d(oc, &mut scratch.awake_states, &scratch.readonly_states);
                }
                for (c, proof) in joint_proofs.iter().enumerate() {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Warm)?;
                    }
                }
                stage.overflow(scratch, Pass::Warm);
                extensions.run(Stage::Warm, step_index, substep, h, scratch, bodies)?;
            }
        } else {
            if config.enable_warm_starting {
                for c in 0..DYNAMIC_COLOR_COUNT {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, WarmStart2dKernel { slice });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if is_dynamic_state(oc.encoded_a) && is_dynamic_state(oc.encoded_b) {
                        warm_start_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                        );
                    }
                }
                for (c, proof) in joint_proofs.iter().enumerate().take(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Warm)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Warm, false);
            }
            custom.run(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                step_index,
                substep,
                CustomStage::Warm,
                config.enable_warm_starting,
                false,
            )?;
            if config.enable_warm_starting {
                for c in DYNAMIC_COLOR_COUNT..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, WarmStart2dKernel { slice });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if !is_dynamic_state(oc.encoded_a) || !is_dynamic_state(oc.encoded_b) {
                        warm_start_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                        );
                    }
                }
                for (c, proof) in joint_proofs.iter().enumerate().skip(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Warm)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Warm, true);
                extensions.run(Stage::Warm, step_index, substep, h, scratch, bodies)?;
            }
            custom.run(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                step_index,
                substep,
                CustomStage::Warm,
                config.enable_warm_starting,
                true,
            )?;
        }
        if config.enable_determinism_log && substep == 0 {
            let mut h_warm = CanonicalHasher::new("baryx.stage2d.v1");
            h_warm.push_u64(step_index);
            for st in &scratch.awake_states {
                let _ = h_warm.push_vec2(st.lin_vel);
                let _ = h_warm.push_f32(st.ang_vel);
            }
            prep.post_warm_digest = h_warm.finalize();
        }

        // 2c. SolveJoints(use_bias = true) BEFORE PushContacts (bias pass, no friction).
        // When custom constraints are active, enforce strict ground-last order:
        // dynamic built-in -> dynamic custom -> ground built-in -> extensions -> ground custom.
        for _ in 0..=config.extra_solver_iterations {
            if !has_custom {
                for (c, proof) in joint_proofs.iter().enumerate() {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Push)?;
                    }
                }
                stage.overflow(scratch, Pass::Push);
                for c in 0..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(
                                    simd_level,
                                    PushContacts2dKernel {
                                        slice,
                                        inv_h,
                                        max_push_speed: config.max_contact_push_speed,
                                    },
                                );
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    push_overflow_2d(
                        oc,
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        inv_h,
                        config.max_contact_push_speed,
                    );
                }
                extensions.run(Stage::Push, step_index, substep, h, scratch, bodies)?;
            } else {
                for (c, proof) in joint_proofs.iter().enumerate().take(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Push)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Push, false);
                for c in 0..DYNAMIC_COLOR_COUNT {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(
                                    simd_level,
                                    PushContacts2dKernel {
                                        slice,
                                        inv_h,
                                        max_push_speed: config.max_contact_push_speed,
                                    },
                                );
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if is_dynamic_state(oc.encoded_a) && is_dynamic_state(oc.encoded_b) {
                        push_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            inv_h,
                            config.max_contact_push_speed,
                        );
                    }
                }
                custom.run(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    step_index,
                    substep,
                    CustomStage::Push,
                    config.enable_warm_starting,
                    false,
                )?;
                for (c, proof) in joint_proofs.iter().enumerate().skip(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Push)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Push, true);
                for c in DYNAMIC_COLOR_COUNT..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(
                                    simd_level,
                                    PushContacts2dKernel {
                                        slice,
                                        inv_h,
                                        max_push_speed: config.max_contact_push_speed,
                                    },
                                );
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if !is_dynamic_state(oc.encoded_a) || !is_dynamic_state(oc.encoded_b) {
                        push_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            inv_h,
                            config.max_contact_push_speed,
                        );
                    }
                }
                extensions.run(Stage::Push, step_index, substep, h, scratch, bodies)?;
                custom.run(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    step_index,
                    substep,
                    CustomStage::Push,
                    config.enable_warm_starting,
                    true,
                )?;
            }
        }

        // 2d. Integrate positions.
        let fast_rot = &scratch.awake_allow_fast_rot;
        let max_ang_bullet = prep.max_ang_speed_bullet;
        let max_ang_normal = prep.max_ang_speed_normal;
        for_each_dense_pair(
            &mut scratch.awake_states,
            &mut scratch.awake_travel,
            grain,
            TaskKind::SolverGang,
            scheduler,
            |base, states, travel| {
                for ((st, path), &allow_fast) in
                    states.iter_mut().zip(travel).zip(&fast_rot[base..])
                {
                    let max_ang = if allow_fast {
                        max_ang_bullet
                    } else {
                        max_ang_normal
                    };
                    integrate_dynamic_position_2d(st, path, h, max_ang);
                }
            },
        )?;
        let mut start = 1;
        for &(index, angle) in &scratch.target_angles {
            for i in start..index {
                integrate_sweep_2d(
                    &mut scratch.readonly_states[i],
                    &mut scratch.readonly_travel[i],
                    h,
                );
            }
            let st = &mut scratch.readonly_states[index];
            st.delta_pos += st.lin_vel * h;
            st.signed_angle = angle * ((substep + 1) as f32 / substeps as f32);
            scratch.readonly_travel[index] = abs_f32(st.signed_angle);
            st.delta_rot = Rot2::from_radians(st.signed_angle);
            start = index + 1;
        }
        for i in start..scratch.readonly_states.len() {
            integrate_sweep_2d(
                &mut scratch.readonly_states[i],
                &mut scratch.readonly_travel[i],
                h,
            );
        }

        // 2e. SolveJoints(use_bias = false) BEFORE SolveContacts (unbiased relax + friction).
        for _ in 0..=config.extra_solver_iterations {
            if !has_custom {
                for (c, proof) in joint_proofs.iter().enumerate() {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Relax)?;
                    }
                }
                stage.overflow(scratch, Pass::Relax);
                for c in 0..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, SolveContacts2dKernel { slice, inv_h });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    solve_overflow_2d(
                        oc,
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        inv_h,
                    );
                }
                extensions.run(Stage::Relax, step_index, substep, h, scratch, bodies)?;
            } else {
                for (c, proof) in joint_proofs.iter().enumerate().take(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Relax)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Relax, false);
                for c in 0..DYNAMIC_COLOR_COUNT {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, SolveContacts2dKernel { slice, inv_h });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if is_dynamic_state(oc.encoded_a) && is_dynamic_state(oc.encoded_b) {
                        solve_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            inv_h,
                        );
                    }
                }
                custom.run(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    step_index,
                    substep,
                    CustomStage::Relax,
                    config.enable_warm_starting,
                    false,
                )?;
                for (c, proof) in joint_proofs.iter().enumerate().skip(DYNAMIC_COLOR_COUNT) {
                    if let Some(proof) = proof {
                        stage.run(scratch, c, proof, Pass::Relax)?;
                    }
                }
                stage.overflow_filtered(scratch, Pass::Relax, true);
                for c in DYNAMIC_COLOR_COUNT..(GRAPH_COLOR_COUNT - 1) {
                    let total_c = graph.color(c).contacts.len();
                    if total_c > 0 {
                        run_verified_color_stage(
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                            &mut scratch.batches_by_color[c],
                            total_c,
                            &ColorScheduler(scheduler, total_c),
                            min_par_constraints,
                            |slice| {
                                dispatch_simd(simd_level, SolveContacts2dKernel { slice, inv_h });
                            },
                        )?;
                    }
                }
                for oc in &mut scratch.overflow_contacts {
                    if !is_dynamic_state(oc.encoded_a) || !is_dynamic_state(oc.encoded_b) {
                        solve_overflow_2d(
                            oc,
                            &mut scratch.awake_states,
                            &scratch.readonly_states,
                            inv_h,
                        );
                    }
                }
                extensions.run(Stage::Relax, step_index, substep, h, scratch, bodies)?;
                custom.run(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    step_index,
                    substep,
                    CustomStage::Relax,
                    config.enable_warm_starting,
                    true,
                )?;
            }
        }

        // Re-project cached tangent/rolling warm-start impulses back into the persistent normal
        // cone when elastic propagation supplied instantaneous impact friction this substep so
        // rebounding bodies never carry phantom friction into the next substep's warm-start.
        if config.enable_restitution_propagation {
            for color_batches in &mut scratch.batches_by_color {
                for batch in color_batches {
                    for lane in 0..(batch.lane_count as usize) {
                        let p0 = batch.points[0].propagate_normal_impulse[lane];
                        let p1 = batch.points[1].propagate_normal_impulse[lane];
                        if p0 > 0.0 || p1 > 0.0 {
                            let mu = batch.friction[lane];
                            if p0 > 0.0 {
                                let cap0 = mu * batch.points[0].normal_impulse[lane];
                                batch.points[0].tangent_impulse[lane] =
                                    clamp_f32(batch.points[0].tangent_impulse[lane], -cap0, cap0);
                            }
                            if p1 > 0.0 {
                                let cap1 = mu * batch.points[1].normal_impulse[lane];
                                batch.points[1].tangent_impulse[lane] =
                                    clamp_f32(batch.points[1].tangent_impulse[lane], -cap1, cap1);
                            }
                            if batch.needs_rolling {
                                let n_sum = batch.points[0].normal_impulse[lane]
                                    + batch.points[1].normal_impulse[lane];
                                let r_cap = batch.rolling_resistance[lane] * n_sum;
                                batch.rolling_impulse[lane] =
                                    clamp_f32(batch.rolling_impulse[lane], -r_cap, r_cap);
                            }
                        }
                    }
                }
            }
            for oc in &mut scratch.overflow_contacts {
                if oc.propagate_normal_impulse[0] > 0.0 || oc.propagate_normal_impulse[1] > 0.0 {
                    for j in 0..(oc.point_count as usize) {
                        if oc.propagate_normal_impulse[j] > 0.0 {
                            let cap = oc.friction * oc.normal_impulse[j];
                            oc.tangent_impulse[j] = clamp_f32(oc.tangent_impulse[j], -cap, cap);
                        }
                    }
                    let n_sum = oc.normal_impulse[0] + oc.normal_impulse[1];
                    let r_cap = oc.rolling_resistance * n_sum;
                    oc.rolling_impulse = clamp_f32(oc.rolling_impulse, -r_cap, r_cap);
                }
            }
        }
    }
    Ok(())
}

/// Finalizes post-substep restitution (when propagation is off), extension/custom impulse storage,
/// and warm-start writeback to contacts and joints.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_2d_step(
    prep: &PreparedStep2d,
    config: &SolverConfig,
    bodies: &mut [BodyData2d],
    contacts: &mut [ContactRecord2d],
    joints: &mut [JointRecord2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &ColorPairs,
    extensions: &mut crate::world::extension::Extensions,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
) -> Result<[u8; 32], PhysicsError> {
    use crate::world::custom::CustomStage;
    use crate::world::extension::Stage;

    extensions.run(
        Stage::Store,
        prep.step_index,
        prep.substeps - 1,
        prep.h,
        scratch,
        bodies,
    )?;
    custom.run(
        &mut scratch.awake_states,
        &scratch.readonly_states,
        prep.step_index,
        prep.substeps - 1,
        CustomStage::Store,
        config.enable_warm_starting,
        false,
    )?;
    custom.run(
        &mut scratch.awake_states,
        &scratch.readonly_states,
        prep.step_index,
        prep.substeps - 1,
        CustomStage::Store,
        config.enable_warm_starting,
        true,
    )?;
    if !config.enable_warm_starting {
        extensions.clear_impulses();
        custom.clear_impulses();
    }

    // 2f. Post-substep Poisson energy-bounded restitution (v0.3 exact path when propagation is off).
    if !config.enable_restitution_propagation {
        let mut proofs: [Option<baryx_core::disjoint::VerifiedColorPairs<'_, WIDE>>;
            GRAPH_COLOR_COUNT - 1] = core::array::from_fn(|_| None);
        for (proof, pairs) in proofs.iter_mut().zip(pairs_by_color.contacts.iter()) {
            if !pairs.is_empty() {
                *proof = Some(scratch.verifier.verify_into_batch_view(
                    scratch.awake_states.len(),
                    scratch.readonly_states.len(),
                    pairs,
                )?);
            }
        }
        let min_par_constraints = config.min_parallel_color_constraints;
        for c in 0..(GRAPH_COLOR_COUNT - 1) {
            let total_c = graph.color(c).contacts.len();
            if total_c > 0 && prep.bounce[c] {
                run_verified_color_stage(
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    proofs[c].as_ref().ok_or(PhysicsError::InvalidHandle)?,
                    &mut scratch.batches_by_color[c],
                    total_c,
                    &ColorScheduler(scheduler, total_c),
                    min_par_constraints,
                    |slice| {
                        dispatch_simd(
                            prep.simd_level,
                            Restitution2dKernel {
                                slice,
                                threshold: config.restitution_threshold,
                            },
                        );
                    },
                )?;
            }
        }
        for oc in &mut scratch.overflow_contacts {
            restitution_overflow_2d(
                oc,
                &mut scratch.awake_states,
                &scratch.readonly_states,
                config.restitution_threshold,
            );
        }
    }

    // 3. Store converged warm-start impulses back with software subnormal flush & `+0.0` canon.
    for color_batches in &scratch.batches_by_color {
        for batch in color_batches {
            for lane in 0..(batch.lane_count as usize) {
                let ci = batch.contact_indices[lane] as usize;
                let contact = &mut contacts[ci];
                contact.manifold.rolling_impulse = flush_subnormal_f32(batch.rolling_impulse[lane]);
                let mut total_n = 0.0f32;
                let mut max_app = 0.0f32;
                for p_idx in 0..(contact.manifold.point_count as usize).min(2) {
                    let pt = &batch.points[p_idx];
                    let mp = &mut contact.manifold.points[p_idx];
                    mp.normal_impulse = flush_subnormal_f32(pt.normal_impulse[lane]);
                    mp.tangent_impulse = flush_subnormal_f32(pt.tangent_impulse[lane]);
                    total_n += pt.total_normal_impulse[lane];
                    max_app = max_f32(max_app, -pt.rel_vel[lane]);
                }
                contact.total_normal_impulse = flush_subnormal_f32(total_n);
                contact.max_approach_speed = flush_subnormal_f32(max_app);
            }
        }
    }
    for oc in &scratch.overflow_contacts {
        let contact = &mut contacts[oc.contact_index as usize];
        contact.manifold.rolling_impulse = flush_subnormal_f32(oc.rolling_impulse);
        let mut total_n = 0.0f32;
        let mut max_app = 0.0f32;
        for p_idx in 0..(oc.point_count as usize) {
            let mp = &mut contact.manifold.points[p_idx];
            mp.normal_impulse = flush_subnormal_f32(oc.normal_impulse[p_idx]);
            mp.tangent_impulse = flush_subnormal_f32(oc.tangent_impulse[p_idx]);
            total_n += oc.total_normal_impulse[p_idx];
            max_app = max_f32(max_app, -oc.rel_vel[p_idx]);
        }
        contact.total_normal_impulse = flush_subnormal_f32(total_n);
        contact.max_approach_speed = flush_subnormal_f32(max_app);
    }
    scratch.pins.store(joints, scheduler)?;
    for color in &scratch.joint_colors {
        color.store(joints);
    }
    for pj in &scratch.overflow_joints {
        pj.store_into(&mut joints[pj.joint_index as usize]);
    }
    Ok(prep.post_warm_digest)
}

/// Runs the complete 2D TGS Soft substep solver over awake bodies, contacts, and joints.
///
/// Returns the BLAKE3 digest captured immediately after substep 0's warm-start stage for
/// `DeterminismStage::PostWarmStart`.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn solve_2d_step(
    step_index: u64,
    dt: f32,
    prev_substep_h: f32,
    gravity: Vec2,
    config: &SolverConfig,
    bodies: &mut [BodyData2d],
    shapes: &[ShapeRecord2d],
    contacts: &mut [ContactRecord2d],
    joints: &mut [JointRecord2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    pairs_by_color: &mut ColorPairs,
    extensions: &mut crate::world::extension::Extensions,
    custom: &mut crate::world::custom::Custom2d,
    scheduler: &dyn TaskScheduler,
) -> Result<[u8; 32], PhysicsError> {
    let mut prep = prepare_2d_step(
        step_index,
        dt,
        prev_substep_h,
        gravity,
        config,
        bodies,
        shapes,
        contacts,
        joints,
        graph,
        scratch,
        pairs_by_color,
        extensions,
        scheduler,
    )?;
    let substeps = prep.substeps;
    solve_2d_substep_range(
        &mut prep,
        0..substeps,
        config,
        bodies,
        graph,
        scratch,
        pairs_by_color,
        extensions,
        custom,
        scheduler,
    )?;
    finish_2d_step(
        &prep,
        config,
        bodies,
        contacts,
        joints,
        graph,
        scratch,
        pairs_by_color,
        extensions,
        custom,
        scheduler,
    )
}

fn warm_start_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
) {
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let n = oc.normal;
    for j in 0..(oc.point_count as usize) {
        let p = n * oc.normal_impulse[j] + Vec2::new(n.y, -n.x) * oc.tangent_impulse[j];
        oc.total_normal_impulse[j] += oc.normal_impulse[j];
        sa.lin_vel -= p * oc.inv_mass_a;
        sa.ang_vel -= oc.inv_i_a * oc.r_a[j].perp_dot(p);
        sb.lin_vel += p * oc.inv_mass_b;
        sb.ang_vel += oc.inv_i_b * oc.r_b[j].perp_dot(p);
    }
    sa.ang_vel -= oc.inv_i_a * oc.rolling_impulse;
    sb.ang_vel += oc.inv_i_b * oc.rolling_impulse;
    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

fn push_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
    inv_h: f32,
    max_push_speed: f32,
) {
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let dp = sb.delta_pos - sa.delta_pos;
    let n = oc.normal;
    if oc.point_count == 2 && oc.normal_mass[0] > 0.0 && oc.normal_mass[1] > 0.0 {
        let r_a0 = oc.r_a[0];
        let r_b0 = oc.r_b[0];
        let r_a1 = oc.r_a[1];
        let r_b1 = oc.r_b[1];
        let rn_a0 = r_a0.perp_dot(n);
        let rn_b0 = r_b0.perp_dot(n);
        let rn_a1 = r_a1.perp_dot(n);
        let rn_b1 = r_b1.perp_dot(n);
        let NormalBlock {
            k00,
            k01,
            k11,
            inv_det,
        } = oc.block;
        if inv_det > 0. {
            let sep0 = oc.base_sep[0]
                + (dp + (sb.delta_rot.rotate(oc.sep_r_b[0]) - sa.delta_rot.rotate(oc.sep_r_a[0])))
                    .dot(n);
            let sep1 = oc.base_sep[1]
                + (dp + (sb.delta_rot.rotate(oc.sep_r_b[1]) - sa.delta_rot.rotate(oc.sep_r_a[1])))
                    .dot(n);
            let (vb0, ms0) = if sep0 > 0.0 {
                (sep0 * inv_h, 1.0)
            } else {
                (
                    max_f32(
                        oc.softness.mass_scale * oc.softness.bias_rate * min_f32(sep0, 0.0),
                        -max_push_speed,
                    ),
                    oc.softness.mass_scale,
                )
            };
            let (vb1, ms1) = if sep1 > 0.0 {
                (sep1 * inv_h, 1.0)
            } else {
                (
                    max_f32(
                        oc.softness.mass_scale * oc.softness.bias_rate * min_f32(sep1, 0.0),
                        -max_push_speed,
                    ),
                    oc.softness.mass_scale,
                )
            };
            let vnc = (sb.lin_vel - sa.lin_vel).dot(n);
            let vn0 = vnc + (sb.ang_vel * rn_b0) - (sa.ang_vel * rn_a0);
            let vn1 = vnc + (sb.ang_vel * rn_b1) - (sa.ang_vel * rn_a1);
            let old0 = oc.normal_impulse[0];
            let old1 = oc.normal_impulse[1];
            let ka0 = (k00 * old0) + (k01 * old1);
            let ka1 = (k01 * old0) + (k11 * old1);
            let b0 = (ms0 * (ka0 - vn0)) - vb0;
            let b1 = (ms1 * (ka1 - vn1)) - vb1;
            let (x0, x1) = solve_block_lcp_2x2_scalar(
                k00,
                k01,
                k11,
                oc.normal_mass[0],
                oc.normal_mass[1],
                inv_det,
                b0,
                b1,
            );
            let imp0 = x0 - old0;
            let imp1 = x1 - old1;
            oc.normal_impulse[0] = x0;
            oc.normal_impulse[1] = x1;
            oc.total_normal_impulse[0] += imp0;
            oc.total_normal_impulse[1] += imp1;
            let p = n * (imp0 + imp1);
            sa.lin_vel -= p * oc.inv_mass_a;
            sa.ang_vel -= oc.inv_i_a * ((imp0 * rn_a0) + (imp1 * rn_a1));
            sb.lin_vel += p * oc.inv_mass_b;
            sb.ang_vel += oc.inv_i_b * ((imp0 * rn_b0) + (imp1 * rn_b1));
            write_scalar_state(oc.encoded_a, sa, awake);
            write_scalar_state(oc.encoded_b, sb, awake);
            return;
        }
    }
    for j in 0..(oc.point_count as usize) {
        let r_a = oc.r_a[j];
        let r_b = oc.r_b[j];
        let ds = dp + (sb.delta_rot.rotate(oc.sep_r_b[j]) - sa.delta_rot.rotate(oc.sep_r_a[j]));
        let sep = oc.base_sep[j] + ds.dot(n);
        let (bias, ms, is) = if sep > 0.0 {
            (sep * inv_h, 1.0, 0.0)
        } else {
            (
                max_f32(
                    oc.softness.mass_scale * oc.softness.bias_rate * min_f32(sep, 0.0),
                    -max_push_speed,
                ),
                oc.softness.mass_scale,
                oc.softness.impulse_scale,
            )
        };
        let rn_a = r_a.perp_dot(n);
        let rn_b = r_b.perp_dot(n);
        let vn = (sb.lin_vel - sa.lin_vel).dot(n) + (sb.ang_vel * rn_b) - (sa.ang_vel * rn_a);
        let imp = max_f32(
            (-oc.normal_mass[j] * ((ms * vn) + bias)) - (is * oc.normal_impulse[j]),
            -oc.normal_impulse[j],
        );
        oc.normal_impulse[j] += imp;
        oc.total_normal_impulse[j] += imp;
        let p = n * imp;
        sa.lin_vel -= p * oc.inv_mass_a;
        sa.ang_vel -= oc.inv_i_a * (imp * rn_a);
        sb.lin_vel += p * oc.inv_mass_b;
        sb.ang_vel += oc.inv_i_b * (imp * rn_b);
    }
    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

fn solve_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
    inv_h: f32,
) {
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let dp = sb.delta_pos - sa.delta_pos;
    let n = oc.normal;
    let t = Vec2::new(n.y, -n.x);
    let mut total_n_imp = 0.0f32;
    let mut used_block = false;

    if oc.point_count == 2 && oc.normal_mass[0] > 0.0 && oc.normal_mass[1] > 0.0 {
        let r_a0 = oc.r_a[0];
        let r_b0 = oc.r_b[0];
        let r_a1 = oc.r_a[1];
        let r_b1 = oc.r_b[1];
        let rn_a0 = r_a0.perp_dot(n);
        let rn_b0 = r_b0.perp_dot(n);
        let rn_a1 = r_a1.perp_dot(n);
        let rn_b1 = r_b1.perp_dot(n);
        let NormalBlock {
            k00,
            k01,
            k11,
            inv_det,
        } = oc.block;
        if inv_det > 0. {
            let sep0 = oc.base_sep[0]
                + (dp + (sb.delta_rot.rotate(oc.sep_r_b[0]) - sa.delta_rot.rotate(oc.sep_r_a[0])))
                    .dot(n);
            let sep1 = oc.base_sep[1]
                + (dp + (sb.delta_rot.rotate(oc.sep_r_b[1]) - sa.delta_rot.rotate(oc.sep_r_a[1])))
                    .dot(n);
            let sb0 = if sep0 > 0.0 { sep0 * inv_h } else { 0.0 };
            let sb1 = if sep1 > 0.0 { sep1 * inv_h } else { 0.0 };
            let vnc = (sb.lin_vel - sa.lin_vel).dot(n);
            let vn0 = vnc + (sb.ang_vel * rn_b0) - (sa.ang_vel * rn_a0);
            let vn1 = vnc + (sb.ang_vel * rn_b1) - (sa.ang_vel * rn_a1);
            let old0 = oc.normal_impulse[0];
            let old1 = oc.normal_impulse[1];
            let b0 = ((k00 * old0) + (k01 * old1)) - vn0 - sb0;
            let b1 = ((k01 * old0) + (k11 * old1)) - vn1 - sb1;
            let (x0, x1) = solve_block_lcp_2x2_scalar(
                k00,
                k01,
                k11,
                oc.normal_mass[0],
                oc.normal_mass[1],
                inv_det,
                b0,
                b1,
            );
            let imp0 = x0 - old0;
            let imp1 = x1 - old1;
            oc.normal_impulse[0] = x0;
            oc.normal_impulse[1] = x1;
            oc.total_normal_impulse[0] += imp0;
            oc.total_normal_impulse[1] += imp1;
            total_n_imp = x0 + x1;
            let p = n * (imp0 + imp1);
            sa.lin_vel -= p * oc.inv_mass_a;
            sa.ang_vel -= oc.inv_i_a * ((imp0 * rn_a0) + (imp1 * rn_a1));
            sb.lin_vel += p * oc.inv_mass_b;
            sb.ang_vel += oc.inv_i_b * ((imp0 * rn_b0) + (imp1 * rn_b1));
            used_block = true;
        }
    }

    if !used_block {
        for j in 0..(oc.point_count as usize) {
            let r_a = oc.r_a[j];
            let r_b = oc.r_b[j];
            let ds = dp + (sb.delta_rot.rotate(oc.sep_r_b[j]) - sa.delta_rot.rotate(oc.sep_r_a[j]));
            let sep = oc.base_sep[j] + ds.dot(n);
            let bias = if sep > 0.0 { sep * inv_h } else { 0.0 };
            let rn_a = r_a.perp_dot(n);
            let rn_b = r_b.perp_dot(n);
            let vn = (sb.lin_vel - sa.lin_vel).dot(n) + (sb.ang_vel * rn_b) - (sa.ang_vel * rn_a);
            let imp = max_f32(-oc.normal_mass[j] * (vn + bias), -oc.normal_impulse[j]);
            oc.normal_impulse[j] += imp;
            oc.total_normal_impulse[j] += imp;
            total_n_imp += oc.normal_impulse[j];
            let p = n * imp;
            sa.lin_vel -= p * oc.inv_mass_a;
            sa.ang_vel -= oc.inv_i_a * (imp * rn_a);
            sb.lin_vel += p * oc.inv_mass_b;
            sb.ang_vel += oc.inv_i_b * (imp * rn_b);
        }
    }

    let eff_roll_n = max_f32(oc.normal_impulse[0], oc.propagate_normal_impulse[0])
        + if oc.point_count == 2 {
            max_f32(oc.normal_impulse[1], oc.propagate_normal_impulse[1])
        } else {
            0.0
        };
    let _ = total_n_imp;
    let max_roll = oc.rolling_resistance * eff_roll_n;
    let next_roll = clamp_f32(
        oc.rolling_impulse - (oc.rolling_mass * (sb.ang_vel - sa.ang_vel)),
        -max_roll,
        max_roll,
    );
    let d_roll = next_roll - oc.rolling_impulse;
    oc.rolling_impulse = next_roll;
    sa.ang_vel -= oc.inv_i_a * d_roll;
    sb.ang_vel += oc.inv_i_b * d_roll;

    for j in 0..(oc.point_count as usize) {
        let rt_a = oc.r_a[j].perp_dot(t);
        let rt_b = oc.r_b[j].perp_dot(t);
        let vt = ((sb.lin_vel - sa.lin_vel).dot(t) - oc.tangent_speed) + (sb.ang_vel * rt_b)
            - (sa.ang_vel * rt_a);
        let max_f = oc.friction * max_f32(oc.normal_impulse[j], oc.propagate_normal_impulse[j]);
        let next_t = clamp_f32(
            oc.tangent_impulse[j] - (oc.tangent_mass[j] * vt),
            -max_f,
            max_f,
        );
        let d_t = next_t - oc.tangent_impulse[j];
        oc.tangent_impulse[j] = next_t;
        let p = t * d_t;
        sa.lin_vel -= p * oc.inv_mass_a;
        sa.ang_vel -= oc.inv_i_a * (d_t * rt_a);
        sb.lin_vel += p * oc.inv_mass_b;
        sb.ang_vel += oc.inv_i_b * (d_t * rt_b);
    }

    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

fn restitution_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
    threshold: f32,
) {
    if oc.restitution <= 0.0 {
        return;
    }
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let n = oc.normal;
    if oc.block.inv_det > 0.
        && (0..2).all(|j| oc.rel_vel[j] < -threshold && oc.total_normal_impulse[j] > 0.)
    {
        let ra = oc.r_a.map(|r| r.perp_dot(n));
        let rb = oc.r_b.map(|r| r.perp_dot(n));
        let speed = (sb.lin_vel - sa.lin_vel).dot(n);
        let vn: [f32; 2] =
            core::array::from_fn(|j| speed + sb.ang_vel * rb[j] - sa.ang_vel * ra[j]);
        let [x, y] = oc
            .block
            .bounce(vn, oc.rel_vel, oc.total_normal_impulse, oc.restitution);
        oc.total_normal_impulse[0] += x;
        oc.total_normal_impulse[1] += y;
        let p = n * (x + y);
        sa.lin_vel -= p * oc.inv_mass_a;
        sb.lin_vel += p * oc.inv_mass_b;
        sa.ang_vel -= oc.inv_i_a * (x * ra[0] + y * ra[1]);
        sb.ang_vel += oc.inv_i_b * (x * rb[0] + y * rb[1]);
    } else {
        for j in 0..(oc.point_count as usize) {
            if oc.rel_vel[j] < -threshold && oc.total_normal_impulse[j] > 0.0 {
                let rn_a = oc.r_a[j].perp_dot(n);
                let rn_b = oc.r_b[j].perp_dot(n);
                let vn =
                    (sb.lin_vel - sa.lin_vel).dot(n) + (sb.ang_vel * rn_b) - (sa.ang_vel * rn_a);
                let compression = oc.total_normal_impulse[j];
                let raw = -oc.normal_mass[j] * (vn + (oc.restitution * oc.rel_vel[j]));
                let clamped = max_f32(raw, 0.0);
                let approach = min_f32(max_f32(-oc.normal_mass[j] * vn, 0.0), clamped);
                let allowance = oc.restitution * (compression + approach);
                let imp = min_f32(clamped, approach + max_f32(allowance, 0.0));
                if abs_f32(imp) > 0.0 {
                    oc.total_normal_impulse[j] += imp;
                    let p = n * imp;
                    sa.lin_vel -= p * oc.inv_mass_a;
                    sa.ang_vel -= oc.inv_i_a * (imp * rn_a);
                    sb.lin_vel += p * oc.inv_mass_b;
                    sb.ang_vel += oc.inv_i_b * (imp * rn_b);
                }
            }
        }
    }
    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

fn restitution_propagate_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
    threshold: f32,
    h: f32,
    slop: f32,
) {
    if oc.restitution <= 0.0 {
        return;
    }
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let dp = sb.delta_pos - sa.delta_pos;
    let n = oc.normal;
    let sep = |j: usize| {
        let ds = dp + (sb.delta_rot.rotate(oc.sep_r_b[j]) - sa.delta_rot.rotate(oc.sep_r_a[j]));
        oc.base_sep[j] + ds.dot(n)
    };
    if oc.block.inv_det > 0.0 && oc.point_count == 2 {
        let ra = oc.r_a.map(|r| r.perp_dot(n));
        let rb = oc.r_b.map(|r| r.perp_dot(n));
        let speed = (sb.lin_vel - sa.lin_vel).dot(n);
        let vn: [f32; 2] =
            core::array::from_fn(|j| speed + sb.ang_vel * rb[j] - sa.ang_vel * ra[j]);
        if (0..2).all(|j| {
            let s = sep(j);
            vn[j] < -threshold && (s <= slop || s + vn[j] * h <= 0.0)
        }) {
            let (x, y) = solve_block_lcp_2x2_scalar(
                oc.block.k00,
                oc.block.k01,
                oc.block.k11,
                oc.normal_mass[0],
                oc.normal_mass[1],
                oc.block.inv_det,
                -(1.0 + oc.restitution) * vn[0],
                -(1.0 + oc.restitution) * vn[1],
            );
            oc.total_normal_impulse[0] += x;
            oc.total_normal_impulse[1] += y;
            oc.propagate_normal_impulse[0] += x;
            oc.propagate_normal_impulse[1] += y;
            if x > 0.0 {
                oc.normal_impulse[0] = 0.0;
                oc.tangent_impulse[0] = 0.0;
            }
            if y > 0.0 {
                oc.normal_impulse[1] = 0.0;
                oc.tangent_impulse[1] = 0.0;
            }
            if x > 0.0 || y > 0.0 {
                oc.rolling_impulse = 0.0;
            }
            oc.rel_vel[0] = min_f32(oc.rel_vel[0], vn[0]);
            oc.rel_vel[1] = min_f32(oc.rel_vel[1], vn[1]);
            let p = n * (x + y);
            sa.lin_vel -= p * oc.inv_mass_a;
            sb.lin_vel += p * oc.inv_mass_b;
            sa.ang_vel -= oc.inv_i_a * (x * ra[0] + y * ra[1]);
            sb.ang_vel += oc.inv_i_b * (x * rb[0] + y * rb[1]);
            write_scalar_state(oc.encoded_a, sa, awake);
            write_scalar_state(oc.encoded_b, sb, awake);
            return;
        }
    }
    for j in 0..(oc.point_count as usize) {
        if oc.normal_mass[j] <= 0.0 {
            continue;
        }
        let rn_a = oc.r_a[j].perp_dot(n);
        let rn_b = oc.r_b[j].perp_dot(n);
        let vn = (sb.lin_vel - sa.lin_vel).dot(n) + (sb.ang_vel * rn_b) - (sa.ang_vel * rn_a);
        let s = sep(j);
        if vn < -threshold && (s <= slop || s + vn * h <= 0.0) {
            let imp = max_f32(-oc.normal_mass[j] * ((1.0 + oc.restitution) * vn), 0.0);
            if imp > 0.0 {
                oc.total_normal_impulse[j] += imp;
                oc.propagate_normal_impulse[j] += imp;
                oc.normal_impulse[j] = 0.0;
                oc.tangent_impulse[j] = 0.0;
                oc.rolling_impulse = 0.0;
                oc.rel_vel[j] = min_f32(oc.rel_vel[j], vn);
                let p = n * imp;
                sa.lin_vel -= p * oc.inv_mass_a;
                sa.ang_vel -= oc.inv_i_a * (imp * rn_a);
                sb.lin_vel += p * oc.inv_mass_b;
                sb.ang_vel += oc.inv_i_b * (imp * rn_b);
            }
        }
    }
    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

#[cfg(test)]
mod block_lcp_tests {
    use super::*;
    use baryx_foundation::simd::SimdMode;

    struct BlockLcpSimdHarness {
        k00: f32,
        k11: f32,
        k01: f32,
        b0: f32,
        b1: f32,
    }

    impl SimdDispatch for BlockLcpSimdHarness {
        type Output = (f32, f32);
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
}
