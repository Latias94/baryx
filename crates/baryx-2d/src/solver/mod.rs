//! Wide-SIMD (`Avx2 W8 == Sse2 W4 == Neon W4 == Wasm128 W4 == Scalar4`) 2D TGS Soft solver
//! running over Miri-clean `DisjointBodyStates` with zero `unsafe` code in `baryx-2d` (ADR-0007).

use alloc::boxed::Box;
use alloc::vec::Vec;

use baryx_core::disjoint::{
    BatchStates, DisjointColorSlice, DisjointVerifier, OVERFLOW_COLOR_INDEX, STATIC_DUMMY_ENCODED,
    SolverGang, VerifiedColorTable, decode_state_index, is_dynamic_state, run_solver_gang,
};
use baryx_core::graph::{ColorStage, ConstraintGraph};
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
mod prepare;
mod restitution;
mod step;
#[cfg(test)]
mod tests;

pub(crate) use integrate::{apply_limits, integrate_position_2d, integrate_velocity_2d};
pub(crate) use prepare::{PreparedStep2d, prepare_2d_step};
pub(crate) use step::{
    finish_2d_step, finish_2d_step_in, solve_2d_substep_range, solve_2d_substep_range_in,
};

use joints::{JointColor, JointPairs, JointStage, Pass};
const WIDE: usize = 8;
// Counts are logical constraints, independent of ISA and pool width.
const COLOR_INLINE: usize = 32;
// Tail colors in large multi-color scenes run inline to avoid thread-pool barrier tax.
const COLOR_TAIL_INLINE: usize = 80;
const CONTACT_GRAIN: usize = 32;

/// 8-wide SoA contact point arrays inside [`SimdContactBatch2d`].
#[derive(Copy, Clone, Debug, Default)]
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
    // Relax and the next push see identical poses, including kinematic targets.
    separation: [f32; WIDE],
}

// Separation uses the Minkowski core for rounded skins. The common sharp
// case aliases the frozen solver arms when the zero signs agree.
#[derive(Clone, Copy, Debug, Default)]
struct SeparationArms {
    r_ax: [f32; WIDE],
    r_ay: [f32; WIDE],
    r_bx: [f32; WIDE],
    r_by: [f32; WIDE],
}
#[derive(Clone, Copy, Debug, Default)]
struct ColdContactBatch2d {
    indices: [u32; WIDE],
    rolling_resistance: [f32; WIDE],
    rolling_mass: [f32; WIDE],
    bias_rate: [f32; WIDE],
    mass_scale: [f32; WIDE],
    impulse_scale: [f32; WIDE],
    arms: [SeparationArms; 2],
}

// The restitution pass owns its mutable rows and reads frozen hot batches.
// The accumulated impulse is handed off only when restitution actually runs.
#[derive(Clone, Copy, Debug, Default)]
struct ImpactPoint {
    rel_vel: [f32; WIDE],
    compression: [f32; WIDE],
    restitution_impulse: [f32; WIDE],
    total_normal_impulse: [f32; WIDE],
}
#[derive(Clone, Copy, Debug, Default)]
struct ImpactBatch {
    index: usize,
    restitution: [f32; WIDE],
    replay: [f32; WIDE],
    points: [ImpactPoint; 2],
}

/// 8-wide SoA contact constraint batch processed lane-by-lane identically across `W8` and `W4`.
#[derive(Copy, Clone, Debug)]
// Place metadata last so every vector begins on a full 32-byte boundary.
#[repr(C, align(32))]
pub(crate) struct SimdContactBatch2d {
    pub normal_x: [f32; WIDE],
    pub normal_y: [f32; WIDE],
    pub inv_mass_ax: [f32; WIDE],
    pub inv_mass_ay: [f32; WIDE],
    pub inv_i_a: [f32; WIDE],
    pub inv_mass_bx: [f32; WIDE],
    pub inv_mass_by: [f32; WIDE],
    pub inv_i_b: [f32; WIDE],
    pub friction: [f32; WIDE],
    pub rolling_impulse: [f32; WIDE],
    pub tangent_speed: [f32; WIDE],
    k00: [f32; WIDE],
    k01: [f32; WIDE],
    k11: [f32; WIDE],
    inv_det: [f32; WIDE],
    pub points: [SimdContactPoint2d; 2],
    index: usize,
    uniform_bias_rate: f32,
    uniform_mass_scale: f32,
    uniform_impulse_scale: f32,
    shared_arms: bool,
    isotropic: bool,
    dynamic: bool,
    pub lane_count: u8,
    needs_rolling: bool,
    simple_block: bool,
    single: bool,
    uniform_softness: bool,
}

impl SimdContactBatch2d {
    #[inline]
    fn point_count(&self) -> usize {
        if self.single { 1 } else { 2 }
    }
}
impl Default for SimdContactBatch2d {
    fn default() -> Self {
        Self {
            index: 0,
            uniform_bias_rate: 0.0,
            uniform_mass_scale: 1.0,
            uniform_impulse_scale: 0.0,
            shared_arms: false,
            isotropic: false,
            dynamic: false,
            lane_count: 0,
            needs_rolling: false,
            simple_block: false,
            single: false,
            uniform_softness: true,
            normal_x: [0.0; WIDE],
            normal_y: [0.0; WIDE],
            inv_mass_ax: [0.0; WIDE],
            inv_mass_ay: [0.0; WIDE],
            inv_i_a: [0.0; WIDE],
            inv_mass_bx: [0.0; WIDE],
            inv_mass_by: [0.0; WIDE],
            inv_i_b: [0.0; WIDE],
            friction: [0.0; WIDE],
            rolling_impulse: [0.0; WIDE],
            tangent_speed: [0.0; WIDE],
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
        h: f32,
        soft: &mut Softness,
    ) -> Self {
        let m = masses[0] + masses[1];
        let k = |i: usize, j: usize| m + ia * (a[i] * a[j]) + ib * (b[i] * b[j]);
        let (k00, k01, k11) = (k(0, 0), k(0, 1), k(1, 1));
        let det = k00 * k11 - k01 * k01;
        let inv_det = if det > 1.0e-3 * (k00 * k11) && k00 > 0. && k11 > 0. {
            // Parallel support points share the normal load. Scale compliance for unequal
            // dynamic masses without ever exceeding the quarter-Nyquist passivity cap
            // (`f_eff <= 0.25 / h`, shared with `MassKernel` and 3D `patch_softness`).
            let [a, b] = masses;
            let compliance = if a != b && a > 0. && b > 0. {
                clamp_f32((2. * (a / m)) * (b / m), 0.125, 0.5)
            } else {
                0.5
            };
            *soft = soft.scale_compliance_capped(compliance, h, Softness::PASSIVE_MAX_HERTZ_RATIO);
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

#[derive(Clone, Debug, Default)]
pub(crate) struct ColorPairs {
    contacts: VerifiedColorTable<WIDE>,
    ranges: Vec<(usize, usize, bool)>,
    joints: JointPairs,
}

impl ColorPairs {
    #[inline(never)]
    pub(crate) fn new_boxed() -> Box<Self> {
        Box::new(Self::default())
    }
}

/// Maximum deterministic linear speed for dynamic 2D bodies (Box2D v3 `B2_MAX_LINEAR_SPEED`).
pub(crate) const MAX_LINEAR_SPEED_2D: f32 = 400.0;
/// Maximum per-step angular rotation for ordinary non-bullet dynamic 2D bodies (Box2D v3 `B2_MAX_ROTATION`).
pub(crate) const MAX_ANGULAR_ROTATION_PER_STEP_2D: f32 = core::f32::consts::FRAC_PI_4;
/// Maximum per-step angular rotation for fast-rotating bullet 2D bodies (`IS_BULLET`).
pub(crate) const MAX_BULLET_ROTATION_PER_STEP_2D: f32 = core::f32::consts::TAU;

#[derive(Clone, Copy, Debug)]
struct ActiveStage {
    color: ColorStage,
    contacts: usize,
    joints: usize,
    start: usize,
    end: usize,
    proof_start: usize,
    static_a: bool,
    static_b: bool,
}
#[derive(Clone, Debug, Default)]
struct ContactPlan {
    stages: Vec<ActiveStage>,
    has_joints: bool,
    // Contact ordinal to packed lane, with holes for sensors and inert pairs.
    reverse: Vec<usize>,
}

/// Single-fixture output of dense motion integration. Compound fixtures and
/// membership changes go through the regular lifecycle publication path.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum MotionBounds {
    #[default]
    Unchanged,
    TightOnly(u32, baryx_foundation::math::Aabb2),
    Restage,
}

/// Pre-allocated solver scratch workspace reused across steps (zero steady-state heap allocations).
#[derive(Clone, Debug)]
pub(crate) struct ScratchSolver2d {
    pub groups: crate::world::SolveGroups2d,
    invariants: Vec<prepare::BodyInfo>,
    pub motion_bounds: Vec<MotionBounds>,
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
    // Set by the final integration pass. None means the group layout changed.
    pub fast_static: Option<bool>,
    pub single_fixture_sources: bool,
    pub plan_ready: bool,
    pub reuse_joint_graph: bool,
    pub batches: Vec<SimdContactBatch2d>,
    plan: ContactPlan,
    cold: Vec<ColdContactBatch2d>,
    impacts: Vec<ImpactBatch>,
    velocity: Vec<integrate::VelocityStep>,
    pins: joints::PinStorage,
    joint_colors: Box<[JointColor]>,
    overflow_joints: Vec<PreparedJoint2d>,
    pub verifier: DisjointVerifier,
}

impl ScratchSolver2d {
    #[inline(never)]
    pub(crate) fn new_boxed() -> Box<Self> {
        Box::new(Self::default())
    }
}

impl Default for ScratchSolver2d {
    fn default() -> Self {
        let mut joint_colors = Vec::with_capacity(OVERFLOW_COLOR_INDEX);
        joint_colors.resize_with(OVERFLOW_COLOR_INDEX, JointColor::default);
        Self {
            groups: Default::default(),
            invariants: Vec::new(),
            motion_bounds: Vec::new(),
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
            fast_static: None,
            single_fixture_sources: false,
            plan_ready: false,
            reuse_joint_graph: false,
            batches: Vec::new(),
            plan: ContactPlan::default(),
            cold: Vec::new(),
            impacts: Vec::new(),
            velocity: Vec::new(),
            pins: Default::default(),
            joint_colors: joint_colors.into_boxed_slice(),
            overflow_joints: Vec::new(),
            verifier: DisjointVerifier::default(),
        }
    }
}

type StateIo<'a> = BatchStates<'a, BodyState2d, WIDE>;

// A static dummy is the identity pose with zero velocity. Kinematic A
// endpoints have distinct read-only indices and must still be gathered.
#[inline(always)]
fn visit_wide<B>(
    slice: &mut DisjointColorSlice<'_, BodyState2d, B, WIDE>,
    static_a: bool,
    mut kernel: impl FnMut(&mut B, Option<StateIo<'_>>, StateIo<'_>),
) {
    if static_a {
        slice.for_each_batch_b_only_io(
            #[inline(always)]
            |batch, b| kernel(batch, None, b),
        );
    } else {
        slice.for_each_batch_io(
            #[inline(always)]
            |batch, a, b| kernel(batch, Some(a), b),
        );
    }
}
// Velocity-only passes never need the four pose columns. Avoid reading dummy
// lanes on short colors and keep the full-width loop statically unrollable.
#[inline(always)]
fn gather_velocity(states: Option<&StateIo<'_>>, count: u8) -> [[f32; WIDE]; 3] {
    let mut columns = [[0.; WIDE]; 3];
    if let Some(states) = states {
        let mut write = |i: usize, st: &BodyState2d| {
            columns[0][i] = st.lin_vel.x;
            columns[1][i] = st.lin_vel.y;
            columns[2][i] = st.ang_vel;
        };
        if count as usize == WIDE {
            states.visit(write);
        } else {
            for i in 0..count as usize {
                write(i, &states.get(i));
            }
        }
    }
    columns
}

#[inline(always)]
fn gather(states: Option<&StateIo<'_>>, position: bool, rotation: bool) -> UnpackedStates8 {
    let mut out = UnpackedStates8 {
        vx: [0.; WIDE],
        vy: [0.; WIDE],
        w: [0.; WIDE],
        dpx: [0.; WIDE],
        dpy: [0.; WIDE],
        drc: [1.; WIDE],
        drs: [0.; WIDE],
    };
    if let Some(states) = states {
        states.visit(
            #[inline(always)]
            |i, st| {
                out.vx[i] = st.lin_vel.x;
                out.vy[i] = st.lin_vel.y;
                out.w[i] = st.ang_vel;
                if position {
                    out.dpx[i] = st.delta_pos.x;
                    out.dpy[i] = st.delta_pos.y;
                }
                if rotation {
                    out.drc[i] = st.delta_rot.cos;
                    out.drs[i] = st.delta_rot.sin;
                }
            },
        );
    }
    out
}
#[inline(always)]
fn scatter(states: Option<StateIo<'_>>, x: &[f32; WIDE], y: &[f32; WIDE], w: &[f32; WIDE]) {
    if let Some(mut states) = states {
        states.scatter_all_with(
            #[inline(always)]
            |i, st| {
                st.lin_vel = Vec2::new(x[i], y[i]);
                st.ang_vel = w[i];
            },
        );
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
