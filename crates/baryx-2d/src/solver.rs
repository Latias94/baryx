//! Wide-SIMD (`Avx2 W8 == Sse2 W4 == Neon W4 == Wasm128 W4 == Scalar4`) 2D TGS Soft solver
//! running over Miri-clean `DisjointBodyStates` with zero `unsafe` code in `baryx-2d` (ADR-0007).

use alloc::vec::Vec;

use baryx_core::disjoint::{
    DisjointColorSlice, DisjointVerifier, GRAPH_COLOR_COUNT, OVERFLOW_COLOR_INDEX,
    STATIC_DUMMY_ENCODED, decode_state_index, is_dynamic_state, run_disjoint_color_stage,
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

use crate::body::{BodyData2d, BodyState2d};
use crate::contact::ContactRecord2d;
use crate::joint::{JointRecord2d, PreparedJoint2d};

const WIDE: usize = 8;

/// 8-wide SoA contact point arrays inside [`SimdContactBatch2d`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct SimdContactPoint2d {
    pub r_ax: [f32; WIDE],
    pub r_ay: [f32; WIDE],
    pub r_bx: [f32; WIDE],
    pub r_by: [f32; WIDE],
    pub base_sep: [f32; WIDE],
    pub normal_mass: [f32; WIDE],
    pub tangent_mass: [f32; WIDE],
    pub normal_impulse: [f32; WIDE],
    pub tangent_impulse: [f32; WIDE],
    pub total_normal_impulse: [f32; WIDE],
    pub restitution_impulse: [f32; WIDE],
    pub rel_vel: [f32; WIDE],
}

impl Default for SimdContactPoint2d {
    fn default() -> Self {
        Self {
            r_ax: [0.0; WIDE],
            r_ay: [0.0; WIDE],
            r_bx: [0.0; WIDE],
            r_by: [0.0; WIDE],
            base_sep: [0.0; WIDE],
            normal_mass: [0.0; WIDE],
            tangent_mass: [0.0; WIDE],
            normal_impulse: [0.0; WIDE],
            tangent_impulse: [0.0; WIDE],
            total_normal_impulse: [0.0; WIDE],
            restitution_impulse: [0.0; WIDE],
            rel_vel: [0.0; WIDE],
        }
    }
}

/// 8-wide SoA contact constraint batch processed lane-by-lane identically across `W8` and `W4`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SimdContactBatch2d {
    pub contact_indices: [u32; WIDE],
    pub lane_count: u8,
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
    pub points: [SimdContactPoint2d; 2],
}

impl Default for SimdContactBatch2d {
    fn default() -> Self {
        Self {
            contact_indices: [u32::MAX; WIDE],
            lane_count: 0,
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
            points: [SimdContactPoint2d::default(); 2],
        }
    }
}

/// Scalar overflow contact constraint (color `31`, exact same non-FMA equations).
#[derive(Copy, Clone, Debug)]
pub(crate) struct OverflowContact2d {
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
    pub base_sep: [f32; 2],
    pub normal_mass: [f32; 2],
    pub tangent_mass: [f32; 2],
    pub normal_impulse: [f32; 2],
    pub tangent_impulse: [f32; 2],
    pub total_normal_impulse: [f32; 2],
    pub restitution_impulse: [f32; 2],
    pub rel_vel: [f32; 2],
}

/// Pre-allocated solver scratch workspace reused across steps (zero steady-state heap allocations).
#[derive(Clone, Debug)]
pub(crate) struct ScratchSolver2d {
    pub dynamic_awake_bodies: Vec<u32>,
    pub awake_states: Vec<BodyState2d>,
    pub readonly_states: Vec<BodyState2d>,
    pub target_angles: Vec<(usize, f32)>,
    pub body_to_encoded: Vec<u32>,
    pub pairs_by_color: [Vec<([u32; WIDE], [u32; WIDE])>; GRAPH_COLOR_COUNT - 1],
    pub batches_by_color: [Vec<SimdContactBatch2d>; GRAPH_COLOR_COUNT - 1],
    pub overflow_contacts: Vec<OverflowContact2d>,
    pub prepared_joints: Vec<PreparedJoint2d>,
    pub joint_index_to_prepared: Vec<u32>,
    pub verifier: DisjointVerifier,
}

impl Default for ScratchSolver2d {
    fn default() -> Self {
        Self {
            dynamic_awake_bodies: Vec::new(),
            awake_states: Vec::new(),
            readonly_states: Vec::new(),
            target_angles: Vec::new(),
            body_to_encoded: Vec::new(),
            pairs_by_color: core::array::from_fn(|_| Vec::new()),
            batches_by_color: core::array::from_fn(|_| Vec::new()),
            overflow_contacts: Vec::new(),
            prepared_joints: Vec::new(),
            joint_index_to_prepared: Vec::new(),
            verifier: DisjointVerifier::default(),
        }
    }
}

/// Deterministic trig-free 2D rotation integration (Box2D v3 `b2IntegrateRotation`).
#[inline(always)]
pub(crate) fn integrate_rotation_2d(q: Rot2, delta_angle: f32) -> Rot2 {
    let c = q.cos - (delta_angle * q.sin);
    let s = q.sin + (delta_angle * q.cos);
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
    let dv = (b.force * (h * b.inv_mass)) + (gravity * (h * b.gravity_scale));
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
fn integrate_sweep_2d(st: &mut BodyState2d, h: f32) {
    let dw = integrate_position_2d(st, h);
    if dw != 0. {
        let arc = baryx_foundation::math::atan2(dw, 1.);
        st.angular_travel += abs_f32(arc);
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

/// Warm-starts normal impulses before `PushContacts` (keeps `IntegratePositions` free of stale
/// tangential friction impulses).
struct WarmStartNormal2dKernel<'a> {
    slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
}

impl SimdDispatch for WarmStartNormal2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        self.slice.for_each_batch(|batch, sa, sb| {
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

                    let px = s.mul(pn, nx);
                    let py = s.mul(pn, ny);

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
        });
    }
}

/// Warm-starts tangent and rolling friction impulses immediately before `SolveContacts` (after
/// `IntegratePositions`, eliminating oblique-impact backward drift).
struct WarmStartFriction2dKernel<'a> {
    slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
}

impl SimdDispatch for WarmStartFriction2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        self.slice.for_each_batch(|batch, sa, sb| {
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
                let tx = ny;
                let ty = s.neg(nx);

                let m_a = s.load_f32s(&batch.inv_mass_a[off..]);
                let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                let m_b = s.load_f32s(&batch.inv_mass_b[off..]);
                let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                for pt in &batch.points {
                    let pt_imp = s.load_f32s(&pt.tangent_impulse[off..]);
                    let px = s.mul(pt_imp, tx);
                    let py = s.mul(pt_imp, ty);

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

                let roll = s.load_f32s(&batch.rolling_impulse[off..]);
                w_a = s.sub(w_a, s.mul(i_a, roll));
                w_b = s.add(w_b, s.mul(i_b, roll));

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
        });
    }
}

/// Branchless exact 2×2 SPD LCP solver for `K * x - b >= 0, x >= 0, x^T (K*x - b) = 0`,
/// matching Box2D's 4-case active-set block solver with bit-exact SIMD parity across W8/W4/Scalar.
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

    // Priority select: Case 1 -> Case 2 -> Case 3 -> Case 4 (0, 0).
    let x1_34 = s.select(ok3, c3_x1, zero);
    let x0_234 = s.select(ok2, c2_x0, zero);
    let x1_234 = s.select(ok2, zero, x1_34);
    let x0 = s.select(ok1, c1_x0, x0_234);
    let x1 = s.select(ok1, c1_x1, x1_234);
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
    (0.0, 0.0)
}

struct PushContacts2dKernel<'a> {
    slice: DisjointColorSlice<'a, BodyState2d, SimdContactBatch2d, WIDE>,
    inv_h: f32,
    max_push_speed: f32,
    linear_slop: f32,
}

impl SimdDispatch for PushContacts2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let inv_h_v = s.splat_f32(self.inv_h);
        let neg_max_push = s.splat_f32(-self.max_push_speed);
        let slop = s.splat_f32(self.linear_slop);
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);
        let cond_tol = s.splat_f32(1.0e-3);

        self.slice.for_each_batch(|batch, sa, sb| {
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
                let m_a = s.load_f32s(&batch.inv_mass_a[off..]);
                let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                let m_b = s.load_f32s(&batch.inv_mass_b[off..]);
                let i_b = s.load_f32s(&batch.inv_i_b[off..]);
                let m_sum = s.add(m_a, m_b);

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

                let rot_ax0 = s.sub(s.mul(qac, rax0), s.mul(qas, ray0));
                let rot_ay0 = s.add(s.mul(qas, rax0), s.mul(qac, ray0));
                let rot_bx0 = s.sub(s.mul(qbc, rbx0), s.mul(qbs, rby0));
                let rot_by0 = s.add(s.mul(qbs, rbx0), s.mul(qbc, rby0));
                let dsx0 = s.add(dpx, s.sub(rot_bx0, rot_ax0));
                let dsy0 = s.add(dpy, s.sub(rot_by0, rot_ay0));
                let sep0 = s.add(
                    s.load_f32s(&batch.points[0].base_sep[off..]),
                    s.add(s.mul(dsx0, nx), s.mul(dsy0, ny)),
                );
                let spec0 = s.cmp_gt(sep0, zero);
                let vb0 = s.select(
                    spec0,
                    s.mul(sep0, inv_h_v),
                    s.max(
                        s.mul(s.mul(soft_ms, bias_rate), s.min(s.add(sep0, slop), zero)),
                        neg_max_push,
                    ),
                );
                let ms0 = s.select(spec0, one, soft_ms);
                let is0 = s.select(spec0, zero, soft_is);

                let rot_ax1 = s.sub(s.mul(qac, rax1), s.mul(qas, ray1));
                let rot_ay1 = s.add(s.mul(qas, rax1), s.mul(qac, ray1));
                let rot_bx1 = s.sub(s.mul(qbc, rbx1), s.mul(qbs, rby1));
                let rot_by1 = s.add(s.mul(qbs, rbx1), s.mul(qbc, rby1));
                let dsx1 = s.add(dpx, s.sub(rot_bx1, rot_ax1));
                let dsy1 = s.add(dpy, s.sub(rot_by1, rot_ay1));
                let sep1 = s.add(
                    s.load_f32s(&batch.points[1].base_sep[off..]),
                    s.add(s.mul(dsx1, nx), s.mul(dsy1, ny)),
                );
                let spec1 = s.cmp_gt(sep1, zero);
                let vb1 = s.select(
                    spec1,
                    s.mul(sep1, inv_h_v),
                    s.max(
                        s.mul(s.mul(soft_ms, bias_rate), s.min(s.add(sep1, slop), zero)),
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

                let k00 = s.add(
                    s.add(m_sum, s.mul(i_a, s.mul(rn_a0, rn_a0))),
                    s.mul(i_b, s.mul(rn_b0, rn_b0)),
                );
                let k11 = s.add(
                    s.add(m_sum, s.mul(i_a, s.mul(rn_a1, rn_a1))),
                    s.mul(i_b, s.mul(rn_b1, rn_b1)),
                );
                let k01 = s.add(
                    s.add(m_sum, s.mul(i_a, s.mul(rn_a0, rn_a1))),
                    s.mul(i_b, s.mul(rn_b0, rn_b1)),
                );
                let det = s.sub(s.mul(k00, k11), s.mul(k01, k01));
                let use_block = s.mask_and(
                    s.mask_and(s.cmp_gt(n_mass0, zero), s.cmp_gt(n_mass1, zero)),
                    s.cmp_gt(det, s.mul(cond_tol, s.mul(k00, k11))),
                );

                // Simultaneous 2×2 Block LCP for well-conditioned 2-point contacts.
                let safe_det = s.select(use_block, det, one);
                let inv_det = s.div(one, safe_det);
                let ka0 = s.add(s.mul(k00, old0), s.mul(k01, old1));
                let ka1 = s.add(s.mul(k01, old0), s.mul(k11, old1));
                let b0 = s.sub(s.mul(ms0, s.sub(ka0, vn0)), vb0);
                let b1 = s.sub(s.mul(ms1, s.sub(ka1, vn1)), vb1);
                let (blk_x0, blk_x1) =
                    solve_block_lcp_2x2_simd(s, k00, k01, k11, n_mass0, n_mass1, inv_det, b0, b1);
                let blk_d0 = s.sub(blk_x0, old0);
                let blk_d1 = s.sub(blk_x1, old1);

                // Sequential 1-point fallback for 1-point or ill-conditioned lanes.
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

                let imp0 = s.select(use_block, blk_d0, seq_d0);
                let imp1 = s.select(use_block, blk_d1, seq_d1);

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
        });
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
        let one = s.splat_f32(1.0);
        let cond_tol = s.splat_f32(1.0e-3);

        self.slice.for_each_batch(|batch, sa, sb| {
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
                let m_sum = s.add(m_a, m_b);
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

                let rot_ax0 = s.sub(s.mul(qac, rax0), s.mul(qas, ray0));
                let rot_ay0 = s.add(s.mul(qas, rax0), s.mul(qac, ray0));
                let rot_bx0 = s.sub(s.mul(qbc, rbx0), s.mul(qbs, rby0));
                let rot_by0 = s.add(s.mul(qbs, rbx0), s.mul(qbc, rby0));
                let dsx0 = s.add(dpx, s.sub(rot_bx0, rot_ax0));
                let dsy0 = s.add(dpy, s.sub(rot_by0, rot_ay0));
                let sep0 = s.add(
                    s.load_f32s(&batch.points[0].base_sep[off..]),
                    s.add(s.mul(dsx0, nx), s.mul(dsy0, ny)),
                );
                let sb0 = s.select(s.cmp_gt(sep0, zero), s.mul(sep0, inv_h_v), zero);

                let rot_ax1 = s.sub(s.mul(qac, rax1), s.mul(qas, ray1));
                let rot_ay1 = s.add(s.mul(qas, rax1), s.mul(qac, ray1));
                let rot_bx1 = s.sub(s.mul(qbc, rbx1), s.mul(qbs, rby1));
                let rot_by1 = s.add(s.mul(qbs, rbx1), s.mul(qbc, rby1));
                let dsx1 = s.add(dpx, s.sub(rot_bx1, rot_ax1));
                let dsy1 = s.add(dpy, s.sub(rot_by1, rot_ay1));
                let sep1 = s.add(
                    s.load_f32s(&batch.points[1].base_sep[off..]),
                    s.add(s.mul(dsx1, nx), s.mul(dsy1, ny)),
                );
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

                let k00 = s.add(
                    s.add(m_sum, s.mul(i_a, s.mul(rn_a0, rn_a0))),
                    s.mul(i_b, s.mul(rn_b0, rn_b0)),
                );
                let k11 = s.add(
                    s.add(m_sum, s.mul(i_a, s.mul(rn_a1, rn_a1))),
                    s.mul(i_b, s.mul(rn_b1, rn_b1)),
                );
                let k01 = s.add(
                    s.add(m_sum, s.mul(i_a, s.mul(rn_a0, rn_a1))),
                    s.mul(i_b, s.mul(rn_b0, rn_b1)),
                );
                let det = s.sub(s.mul(k00, k11), s.mul(k01, k01));
                let use_block = s.mask_and(
                    s.mask_and(s.cmp_gt(n_mass0, zero), s.cmp_gt(n_mass1, zero)),
                    s.cmp_gt(det, s.mul(cond_tol, s.mul(k00, k11))),
                );

                let safe_det = s.select(use_block, det, one);
                let inv_det = s.div(one, safe_det);
                let ka0 = s.add(s.mul(k00, old0), s.mul(k01, old1));
                let ka1 = s.add(s.mul(k01, old0), s.mul(k11, old1));
                let b0 = s.sub(s.sub(ka0, vn0), sb0);
                let b1 = s.sub(s.sub(ka1, vn1), sb1);
                let (blk_x0, blk_x1) =
                    solve_block_lcp_2x2_simd(s, k00, k01, k11, n_mass0, n_mass1, inv_det, b0, b1);
                let blk_d0 = s.sub(blk_x0, old0);
                let blk_d1 = s.sub(blk_x1, old1);

                let seq_d0 = s.max(s.mul(s.neg(n_mass0), s.add(vn0, sb0)), s.neg(old0));
                let vn1_after = s.add(vn1, s.mul(k01, seq_d0));
                let seq_d1 = s.max(s.mul(s.neg(n_mass1), s.add(vn1_after, sb1)), s.neg(old1));

                let imp0 = s.select(use_block, blk_d0, seq_d0);
                let imp1 = s.select(use_block, blk_d1, seq_d1);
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
                let total_n_imp = s.add(next0, next1);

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

                // Rolling resistance.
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
                    let old_t = s.load_f32s(&pt.tangent_impulse[off..]);
                    let max_f = s.mul(friction, n_imp);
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
        });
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

        self.slice.for_each_batch(|batch, sa, sb| {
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
                let restitution = s.load_f32s(&batch.restitution[off..]);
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
                        let rest_imp = s.load_f32s(&pt.restitution_impulse[off..]);
                        // Box2D v3 Poisson kinetic restitution allowance: prevents multi-contact
                        // kinetic energy gain and keeps bounce impulse out of next-frame warm-start.
                        let compression = s.max_zero(s.sub(tot_n, rest_imp));
                        let raw = s.mul(s.neg(n_mass), s.add(vn, s.mul(restitution, rel_v)));
                        let clamped = s.max_zero(raw);
                        let approach = s.min(s.max_zero(s.mul(s.neg(n_mass), vn)), clamped);
                        let allowance =
                            s.sub(s.mul(restitution, s.add(compression, approach)), rest_imp);
                        let bounded = s.min(clamped, s.add(approach, s.max_zero(allowance)));
                        let imp = s.select(active, bounded, zero);
                        s.store_f32s(s.add(rest_imp, imp), &mut pt.restitution_impulse[off..]);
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
        });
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

/// Runs the complete 2D TGS Soft substep solver over awake bodies, contacts, and joints.
///
/// Returns the BLAKE3 digest captured immediately after substep 0's warm-start stage for
/// `DeterminismStage::PostWarmStart`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_2d_step(
    step_index: u64,
    dt: f32,
    gravity: Vec2,
    config: &SolverConfig,
    bodies: &mut [BodyData2d],
    contacts: &mut [ContactRecord2d],
    joints: &mut [JointRecord2d],
    graph: &ConstraintGraph,
    scratch: &mut ScratchSolver2d,
    extensions: &mut crate::world::extension::Extensions,
    scheduler: &dyn TaskScheduler,
) -> Result<[u8; 32], PhysicsError> {
    let substeps = config.substeps + config.extra_substeps;
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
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
    let warm_scale = if config.enable_warm_starting {
        1.0
    } else {
        0.0
    };

    // 1. Prepare SIMD contact batches for colors `0..31` and scalar overflow color `31`.
    for c in 0..(GRAPH_COLOR_COUNT - 1) {
        scratch.pairs_by_color[c].clear();
        scratch.batches_by_color[c].clear();
        let c_indices = &graph.color(c).contacts;
        if c_indices.is_empty() {
            continue;
        }
        let batch_count = c_indices.len().div_ceil(WIDE);
        for b in 0..batch_count {
            let mut pair = ([STATIC_DUMMY_ENCODED; WIDE], [STATIC_DUMMY_ENCODED; WIDE]);
            let mut batch = SimdContactBatch2d::default();
            let start = b * WIDE;
            let count = (c_indices.len() - start).min(WIDE);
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
                let soft = if !is_dynamic_state(enc_a) || !is_dynamic_state(enc_b) {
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
                batch.rolling_resistance[lane] = contact.rolling_resistance;
                let k_roll = ba.inv_inertia + bb.inv_inertia;
                batch.rolling_mass[lane] = if k_roll > 0.0 { 1.0 / k_roll } else { 0.0 };
                batch.rolling_impulse[lane] = warm_scale * contact.manifold.rolling_impulse;
                batch.tangent_speed[lane] = contact.tangent_speed;
                batch.bias_rate[lane] = soft.bias_rate;
                batch.mass_scale[lane] = soft.mass_scale;
                batch.impulse_scale[lane] = soft.impulse_scale;

                let sa = read_scalar_state(enc_a, &scratch.awake_states, &scratch.readonly_states);
                let sb = read_scalar_state(enc_b, &scratch.awake_states, &scratch.readonly_states);

                for p_idx in 0..(contact.manifold.point_count as usize).min(2) {
                    let mp = &contact.manifold.points[p_idx];
                    let r_a = ba.transform.q.rotate(mp.local_anchor_a - ba.local_center);
                    let r_b = bb.transform.q.rotate(mp.local_anchor_b - bb.local_center);
                    let pt = &mut batch.points[p_idx];
                    pt.r_ax[lane] = r_a.x;
                    pt.r_ay[lane] = r_a.y;
                    pt.r_bx[lane] = r_b.x;
                    pt.r_by[lane] = r_b.y;
                    pt.base_sep[lane] = mp.separation - (r_b - r_a).dot(n);
                    let rn_a = r_a.perp_dot(n);
                    let rn_b = r_b.perp_dot(n);
                    let kn = (ba.inv_mass + bb.inv_mass)
                        + (ba.inv_inertia * rn_a * rn_a)
                        + (bb.inv_inertia * rn_b * rn_b);
                    pt.normal_mass[lane] = if kn > 0.0 { 1.0 / kn } else { 0.0 };

                    let rt_a = r_a.perp_dot(t);
                    let rt_b = r_b.perp_dot(t);
                    let kt = (ba.inv_mass + bb.inv_mass)
                        + (ba.inv_inertia * rt_a * rt_a)
                        + (bb.inv_inertia * rt_b * rt_b);
                    pt.tangent_mass[lane] = if kt > 0.0 { 1.0 / kt } else { 0.0 };
                    pt.normal_impulse[lane] = warm_scale * mp.normal_impulse;
                    pt.tangent_impulse[lane] = warm_scale * mp.tangent_impulse;
                    pt.total_normal_impulse[lane] = 0.0;
                    pt.restitution_impulse[lane] = 0.0;

                    let vra = sa.lin_vel + Vec2::new(-sa.ang_vel * r_a.y, sa.ang_vel * r_a.x);
                    let vrb = sb.lin_vel + Vec2::new(-sb.ang_vel * r_b.y, sb.ang_vel * r_b.x);
                    pt.rel_vel[lane] = n.dot(vrb - vra);
                }
            }
            scratch.pairs_by_color[c].push(pair);
            scratch.batches_by_color[c].push(batch);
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
            base_sep: [0.0; 2],
            normal_mass: [0.0; 2],
            tangent_mass: [0.0; 2],
            normal_impulse: [0.0; 2],
            tangent_impulse: [0.0; 2],
            total_normal_impulse: [0.0; 2],
            restitution_impulse: [0.0; 2],
            rel_vel: [0.0; 2],
        };
        for p_idx in 0..(oc.point_count as usize) {
            let mp = &contact.manifold.points[p_idx];
            let r_a = ba.transform.q.rotate(mp.local_anchor_a - ba.local_center);
            let r_b = bb.transform.q.rotate(mp.local_anchor_b - bb.local_center);
            oc.r_a[p_idx] = r_a;
            oc.r_b[p_idx] = r_b;
            oc.base_sep[p_idx] = mp.separation - (r_b - r_a).dot(n);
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
        scratch.overflow_contacts.push(oc);
    }

    // Prepare joints across all colors.
    scratch.prepared_joints.clear();
    scratch.joint_index_to_prepared.clear();
    scratch
        .joint_index_to_prepared
        .resize(joints.len(), u32::MAX);
    for c in 0..GRAPH_COLOR_COUNT {
        for &ji in &graph.color(c).joints {
            let jrec = &joints[ji as usize];
            let ba_idx = jrec.desc.body_a.index as usize;
            let bb_idx = jrec.desc.body_b.index as usize;
            let prep_idx = scratch.prepared_joints.len() as u32;
            scratch.joint_index_to_prepared[ji as usize] = prep_idx;
            scratch.prepared_joints.push(PreparedJoint2d::prepare(
                ji,
                jrec,
                &bodies[ba_idx],
                &bodies[bb_idx],
                scratch.body_to_encoded[ba_idx],
                scratch.body_to_encoded[bb_idx],
                h,
                warm_scale,
            ));
        }
    }

    let min_par_constraints = config.min_parallel_color_constraints;
    let mut post_warm_digest = [0u8; 32];

    use crate::world::extension::Stage;
    if !config.enable_warm_starting {
        extensions.clear_impulses()
    }
    extensions.run(Stage::Step, step_index, 0, h, scratch, bodies)?;
    // 2. Substep loop (TGS Soft: IntVel -> WarmStartNormal -> Push -> IntPos -> WarmStartFriction -> Solve).
    for substep in 0..substeps {
        // When warm-starting is disabled, reset per-substep impulses at the start of each substep
        // (preserving `total_normal_impulse` for post-substep restitution and hit events).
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
            for pj in &mut scratch.prepared_joints {
                pj.clear_substep_impulses();
            }
        }

        // 2a. Integrate velocities (gravity + forces + Padé damping + 1e-20 subnormal flush).
        for (slot_i, &body_idx) in scratch.dynamic_awake_bodies.iter().enumerate() {
            integrate_velocity_2d(
                &mut scratch.awake_states[slot_i],
                &bodies[body_idx as usize],
                gravity,
                h,
            );
        }

        if !config.enable_warm_starting {
            extensions.clear_impulses()
        }
        extensions.run(Stage::Substep, step_index, substep, h, scratch, bodies)?;
        // 2b. Normal WarmStart on every substep (cancels per-substep gravity so `normal_impulse`
        // stays 1h; tangential/rolling warm-start is deferred until after `IntegratePositions`).
        if config.enable_warm_starting {
            for c in 0..(GRAPH_COLOR_COUNT - 1) {
                let total_c = graph.color(c).contacts.len();
                if total_c > 0 {
                    run_disjoint_color_stage(
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        &scratch.pairs_by_color[c],
                        &mut scratch.batches_by_color[c],
                        total_c,
                        &mut scratch.verifier,
                        scheduler,
                        min_par_constraints,
                        |slice| {
                            dispatch_simd(simd_level, WarmStartNormal2dKernel { slice });
                        },
                    )?;
                }
            }
            for oc in &mut scratch.overflow_contacts {
                warm_start_normal_overflow_2d(
                    oc,
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                );
            }
            for pj in &mut scratch.prepared_joints {
                let mut sa = read_scalar_state(
                    pj.encoded_a,
                    &scratch.awake_states,
                    &scratch.readonly_states,
                );
                let mut sb = read_scalar_state(
                    pj.encoded_b,
                    &scratch.awake_states,
                    &scratch.readonly_states,
                );
                pj.warm_start(&mut sa, &mut sb);
                write_scalar_state(pj.encoded_a, sa, &mut scratch.awake_states);
                write_scalar_state(pj.encoded_b, sb, &mut scratch.awake_states);
            }
            extensions.run(Stage::Warm, step_index, substep, h, scratch, bodies)?;
        }
        if config.enable_determinism_log && substep == 0 {
            let mut h_warm = CanonicalHasher::new("baryx.stage2d.v1");
            h_warm.push_u64(step_index);
            for st in &scratch.awake_states {
                let _ = h_warm.push_vec2(st.lin_vel);
                let _ = h_warm.push_f32(st.ang_vel);
            }
            post_warm_digest = h_warm.finalize();
        }

        // 2c. PushContacts (bias pass, no friction) + SolveJoints(use_bias = true).
        for _ in 0..=config.extra_solver_iterations {
            for c in 0..(GRAPH_COLOR_COUNT - 1) {
                let total_c = graph.color(c).contacts.len();
                if total_c > 0 {
                    run_disjoint_color_stage(
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        &scratch.pairs_by_color[c],
                        &mut scratch.batches_by_color[c],
                        total_c,
                        &mut scratch.verifier,
                        scheduler,
                        min_par_constraints,
                        |slice| {
                            dispatch_simd(
                                simd_level,
                                PushContacts2dKernel {
                                    slice,
                                    inv_h,
                                    max_push_speed: config.max_contact_push_speed,
                                    linear_slop: config.linear_slop,
                                },
                            );
                        },
                    )?;
                }
                for &ji in &graph.color(c).joints {
                    let pj = &mut scratch.prepared_joints
                        [scratch.joint_index_to_prepared[ji as usize] as usize];
                    let mut sa = read_scalar_state(
                        pj.encoded_a,
                        &scratch.awake_states,
                        &scratch.readonly_states,
                    );
                    let mut sb = read_scalar_state(
                        pj.encoded_b,
                        &scratch.awake_states,
                        &scratch.readonly_states,
                    );
                    pj.solve(&mut sa, &mut sb, h, true);
                    write_scalar_state(pj.encoded_a, sa, &mut scratch.awake_states);
                    write_scalar_state(pj.encoded_b, sb, &mut scratch.awake_states);
                }
            }
            for oc in &mut scratch.overflow_contacts {
                push_overflow_2d(
                    oc,
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                    inv_h,
                    config.max_contact_push_speed,
                    config.linear_slop,
                );
            }
            for &ji in &graph.color(OVERFLOW_COLOR_INDEX).joints {
                let pj = &mut scratch.prepared_joints
                    [scratch.joint_index_to_prepared[ji as usize] as usize];
                let mut sa = read_scalar_state(
                    pj.encoded_a,
                    &scratch.awake_states,
                    &scratch.readonly_states,
                );
                let mut sb = read_scalar_state(
                    pj.encoded_b,
                    &scratch.awake_states,
                    &scratch.readonly_states,
                );
                pj.solve(&mut sa, &mut sb, h, true);
                write_scalar_state(pj.encoded_a, sa, &mut scratch.awake_states);
                write_scalar_state(pj.encoded_b, sb, &mut scratch.awake_states);
            }
            extensions.run(Stage::Push, step_index, substep, h, scratch, bodies)?;
        }
        // The normalized increment (1, h*w) rotates by atan2(h*w, 1).
        for st in &mut scratch.awake_states {
            integrate_sweep_2d(st, h);
        }
        let mut start = 1;
        for &(index, angle) in &scratch.target_angles {
            for st in &mut scratch.readonly_states[start..index] {
                integrate_sweep_2d(st, h);
            }
            let st = &mut scratch.readonly_states[index];
            st.delta_pos += st.lin_vel * h;
            st.signed_angle = angle * ((substep + 1) as f32 / substeps as f32);
            st.angular_travel = abs_f32(st.signed_angle);
            st.delta_rot = Rot2::from_radians(st.signed_angle);
            start = index + 1;
        }
        for st in &mut scratch.readonly_states[start..] {
            integrate_sweep_2d(st, h);
        }

        // 2d.5. Tangent & rolling WarmStart immediately before `SolveContacts`.
        if config.enable_warm_starting {
            for c in 0..(GRAPH_COLOR_COUNT - 1) {
                let total_c = graph.color(c).contacts.len();
                if total_c > 0 {
                    run_disjoint_color_stage(
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        &scratch.pairs_by_color[c],
                        &mut scratch.batches_by_color[c],
                        total_c,
                        &mut scratch.verifier,
                        scheduler,
                        min_par_constraints,
                        |slice| {
                            dispatch_simd(simd_level, WarmStartFriction2dKernel { slice });
                        },
                    )?;
                }
            }
            for oc in &mut scratch.overflow_contacts {
                warm_start_friction_overflow_2d(
                    oc,
                    &mut scratch.awake_states,
                    &scratch.readonly_states,
                );
            }
        }

        // 2e. SolveContacts (unbiased relax + rolling + Coulomb friction) + SolveJoints(use_bias = false).
        for _ in 0..=config.extra_solver_iterations {
            for c in 0..(GRAPH_COLOR_COUNT - 1) {
                let total_c = graph.color(c).contacts.len();
                if total_c > 0 {
                    run_disjoint_color_stage(
                        &mut scratch.awake_states,
                        &scratch.readonly_states,
                        &scratch.pairs_by_color[c],
                        &mut scratch.batches_by_color[c],
                        total_c,
                        &mut scratch.verifier,
                        scheduler,
                        min_par_constraints,
                        |slice| {
                            dispatch_simd(simd_level, SolveContacts2dKernel { slice, inv_h });
                        },
                    )?;
                }
                for &ji in &graph.color(c).joints {
                    let pj = &mut scratch.prepared_joints
                        [scratch.joint_index_to_prepared[ji as usize] as usize];
                    let mut sa = read_scalar_state(
                        pj.encoded_a,
                        &scratch.awake_states,
                        &scratch.readonly_states,
                    );
                    let mut sb = read_scalar_state(
                        pj.encoded_b,
                        &scratch.awake_states,
                        &scratch.readonly_states,
                    );
                    pj.solve(&mut sa, &mut sb, h, false);
                    write_scalar_state(pj.encoded_a, sa, &mut scratch.awake_states);
                    write_scalar_state(pj.encoded_b, sb, &mut scratch.awake_states);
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
            for &ji in &graph.color(OVERFLOW_COLOR_INDEX).joints {
                let pj = &mut scratch.prepared_joints
                    [scratch.joint_index_to_prepared[ji as usize] as usize];
                let mut sa = read_scalar_state(
                    pj.encoded_a,
                    &scratch.awake_states,
                    &scratch.readonly_states,
                );
                let mut sb = read_scalar_state(
                    pj.encoded_b,
                    &scratch.awake_states,
                    &scratch.readonly_states,
                );
                pj.solve(&mut sa, &mut sb, h, false);
                write_scalar_state(pj.encoded_a, sa, &mut scratch.awake_states);
                write_scalar_state(pj.encoded_b, sb, &mut scratch.awake_states);
            }
            extensions.run(Stage::Relax, step_index, substep, h, scratch, bodies)?;
        }
    }
    extensions.run(Stage::Store, step_index, substeps - 1, h, scratch, bodies)?;
    if !config.enable_warm_starting {
        extensions.clear_impulses()
    }

    // 2f. Post-substep Poisson energy-bounded restitution (runs once after substeps complete).
    for c in 0..(GRAPH_COLOR_COUNT - 1) {
        let total_c = graph.color(c).contacts.len();
        if total_c > 0 {
            run_disjoint_color_stage(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                &scratch.pairs_by_color[c],
                &mut scratch.batches_by_color[c],
                total_c,
                &mut scratch.verifier,
                scheduler,
                min_par_constraints,
                |slice| {
                    dispatch_simd(
                        simd_level,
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
    for pj in &scratch.prepared_joints {
        pj.store_into(&mut joints[pj.joint_index as usize]);
    }
    Ok(post_warm_digest)
}

fn warm_start_normal_overflow_2d(
    oc: &mut OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
) {
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let n = oc.normal;
    for j in 0..(oc.point_count as usize) {
        let p = n * oc.normal_impulse[j];
        oc.total_normal_impulse[j] += oc.normal_impulse[j];
        sa.lin_vel -= p * oc.inv_mass_a;
        sa.ang_vel -= oc.inv_i_a * oc.r_a[j].perp_dot(p);
        sb.lin_vel += p * oc.inv_mass_b;
        sb.ang_vel += oc.inv_i_b * oc.r_b[j].perp_dot(p);
    }
    write_scalar_state(oc.encoded_a, sa, awake);
    write_scalar_state(oc.encoded_b, sb, awake);
}

fn warm_start_friction_overflow_2d(
    oc: &OverflowContact2d,
    awake: &mut [BodyState2d],
    readonly: &[BodyState2d],
) {
    let mut sa = read_scalar_state(oc.encoded_a, awake, readonly);
    let mut sb = read_scalar_state(oc.encoded_b, awake, readonly);
    let n = oc.normal;
    let t = Vec2::new(n.y, -n.x);
    for j in 0..(oc.point_count as usize) {
        let p = t * oc.tangent_impulse[j];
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
    linear_slop: f32,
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
        let m_sum = oc.inv_mass_a + oc.inv_mass_b;
        let k00 = m_sum + (oc.inv_i_a * rn_a0 * rn_a0) + (oc.inv_i_b * rn_b0 * rn_b0);
        let k11 = m_sum + (oc.inv_i_a * rn_a1 * rn_a1) + (oc.inv_i_b * rn_b1 * rn_b1);
        let k01 = m_sum + (oc.inv_i_a * rn_a0 * rn_a1) + (oc.inv_i_b * rn_b0 * rn_b1);
        let det = (k00 * k11) - (k01 * k01);
        if det > 1.0e-3 * (k00 * k11) {
            let sep0 = oc.base_sep[0]
                + (dp + (sb.delta_rot.rotate(r_b0) - sa.delta_rot.rotate(r_a0))).dot(n);
            let sep1 = oc.base_sep[1]
                + (dp + (sb.delta_rot.rotate(r_b1) - sa.delta_rot.rotate(r_a1))).dot(n);
            let (vb0, ms0) = if sep0 > 0.0 {
                (sep0 * inv_h, 1.0)
            } else {
                (
                    max_f32(
                        oc.softness.mass_scale
                            * oc.softness.bias_rate
                            * min_f32(sep0 + linear_slop, 0.0),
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
                        oc.softness.mass_scale
                            * oc.softness.bias_rate
                            * min_f32(sep1 + linear_slop, 0.0),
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
                1.0 / det,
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
        let ds = dp + (sb.delta_rot.rotate(r_b) - sa.delta_rot.rotate(r_a));
        let sep = oc.base_sep[j] + ds.dot(n);
        let (bias, ms, is) = if sep > 0.0 {
            (sep * inv_h, 1.0, 0.0)
        } else {
            (
                max_f32(
                    oc.softness.mass_scale
                        * oc.softness.bias_rate
                        * min_f32(sep + linear_slop, 0.0),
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
        let m_sum = oc.inv_mass_a + oc.inv_mass_b;
        let k00 = m_sum + (oc.inv_i_a * rn_a0 * rn_a0) + (oc.inv_i_b * rn_b0 * rn_b0);
        let k11 = m_sum + (oc.inv_i_a * rn_a1 * rn_a1) + (oc.inv_i_b * rn_b1 * rn_b1);
        let k01 = m_sum + (oc.inv_i_a * rn_a0 * rn_a1) + (oc.inv_i_b * rn_b0 * rn_b1);
        let det = (k00 * k11) - (k01 * k01);
        if det > 1.0e-3 * (k00 * k11) {
            let sep0 = oc.base_sep[0]
                + (dp + (sb.delta_rot.rotate(r_b0) - sa.delta_rot.rotate(r_a0))).dot(n);
            let sep1 = oc.base_sep[1]
                + (dp + (sb.delta_rot.rotate(r_b1) - sa.delta_rot.rotate(r_a1))).dot(n);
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
                1.0 / det,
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
            let ds = dp + (sb.delta_rot.rotate(r_b) - sa.delta_rot.rotate(r_a));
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

    let max_roll = oc.rolling_resistance * total_n_imp;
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
        let max_f = oc.friction * oc.normal_impulse[j];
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
    for j in 0..(oc.point_count as usize) {
        if oc.rel_vel[j] < -threshold && oc.total_normal_impulse[j] > 0.0 {
            let rn_a = oc.r_a[j].perp_dot(n);
            let rn_b = oc.r_b[j].perp_dot(n);
            let vn = (sb.lin_vel - sa.lin_vel).dot(n) + (sb.ang_vel * rn_b) - (sa.ang_vel * rn_a);
            let compression = max_f32(oc.total_normal_impulse[j] - oc.restitution_impulse[j], 0.0);
            let raw = -oc.normal_mass[j] * (vn + (oc.restitution * oc.rel_vel[j]));
            let clamped = max_f32(raw, 0.0);
            let approach = min_f32(max_f32(-oc.normal_mass[j] * vn, 0.0), clamped);
            let allowance = (oc.restitution * (compression + approach)) - oc.restitution_impulse[j];
            let imp = min_f32(clamped, approach + max_f32(allowance, 0.0));
            if abs_f32(imp) > 0.0 {
                oc.restitution_impulse[j] += imp;
                oc.total_normal_impulse[j] += imp;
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
