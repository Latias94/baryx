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

mod contact;
mod integrate;
mod joints;
mod overflow;
mod prepare;
mod restitution;
mod step;
#[cfg(test)]
mod tests;

pub(crate) use integrate::{apply_limits, integrate_position_2d, integrate_velocity_2d};
pub(crate) use prepare::{PreparedStep2d, prepare_2d_step};
pub(crate) use step::{finish_2d_step, solve_2d_substep_range};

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
    // Rebound already spent in the post-step passes, excluded from the warm cache.
    pub restitution_impulse: [f32; WIDE],
    // Relax and the next push see identical poses, including kinematic targets.
    separation: [f32; WIDE],
    compression: [f32; WIDE],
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
            restitution_impulse: [0.0; WIDE],
            separation: [0.0; WIDE],
            compression: [0.0; WIDE],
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
    pub inv_mass_ax: [f32; WIDE],
    pub inv_mass_ay: [f32; WIDE],
    pub inv_i_a: [f32; WIDE],
    pub inv_mass_bx: [f32; WIDE],
    pub inv_mass_by: [f32; WIDE],
    pub inv_i_b: [f32; WIDE],
    pub friction: [f32; WIDE],
    pub restitution: [f32; WIDE],
    replay: [f32; WIDE],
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
            inv_mass_ax: [0.0; WIDE],
            inv_mass_ay: [0.0; WIDE],
            inv_i_a: [0.0; WIDE],
            inv_mass_bx: [0.0; WIDE],
            inv_mass_by: [0.0; WIDE],
            inv_i_b: [0.0; WIDE],
            friction: [0.0; WIDE],
            restitution: [0.0; WIDE],
            replay: [0.; WIDE],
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
    pub inv_mass_a: Vec2,
    pub inv_i_a: f32,
    pub inv_mass_b: Vec2,
    pub inv_i_b: f32,
    pub friction: f32,
    pub restitution: f32,
    replay: bool,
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
    separation: [f32; 2],
    compression: [f32; 2],
    pub normal_mass: [f32; 2],
    pub tangent_mass: [f32; 2],
    pub normal_impulse: [f32; 2],
    pub tangent_impulse: [f32; 2],
    pub total_normal_impulse: [f32; 2],
    pub restitution_impulse: [f32; 2],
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
    impact_roots: Vec<bool>,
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
            impact_roots: Vec::new(),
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
