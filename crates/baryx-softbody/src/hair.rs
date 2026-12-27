//! 1D bone-chain / Cosserat elastic rod hair & ribbon solver, SpringBone controls,
//! 3D Eulerian clumping grid, and zero-allocation guide-to-render strand interpolation.

use crate::{Result, SoftBodyAsset3d, finite, require};
use alloc::{vec, vec::Vec};
use baryx_3d::{DVec3, PhysicsError, Quat, Vec3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{
        Mat3, abs_f32, atan2, build_orthonormal_basis, clamp_f32, flush_subnormal_f32, max_f32,
        max_f64, min_f32, powf, sqrt_f32, sqrt_f64,
    },
};
use core::f32::consts::PI;

/// Root-to-tip linear parameter gradient along a hair or ribbon strand.
///
/// Mirrors Jolt's `HairSettings::Gradient`: linearly ramps from `min` at `min_fraction`
/// to `max` at `max_fraction`, clamping outside `[min_fraction, max_fraction]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrandGradient3d {
    /// Value at `min_fraction` (typically strand root).
    pub min: f32,
    /// Value at `max_fraction` (typically strand tip).
    pub max: f32,
    /// Strand fraction (`0.0..=1.0`) corresponding to `min`.
    pub min_fraction: f32,
    /// Strand fraction (`0.0..=1.0`) corresponding to `max`.
    pub max_fraction: f32,
}

impl StrandGradient3d {
    /// Creates a constant gradient returning `value` along the entire strand.
    pub const fn constant(value: f32) -> Self {
        Self {
            min: value,
            max: value,
            min_fraction: 0.0,
            max_fraction: 1.0,
        }
    }

    /// Creates a linear gradient between `(min_fraction, min)` and `(max_fraction, max)`.
    pub const fn new(min: f32, max: f32, min_fraction: f32, max_fraction: f32) -> Self {
        Self {
            min,
            max,
            min_fraction,
            max_fraction,
        }
    }

    /// Validates all parameters for finiteness and valid fraction ordering.
    pub(crate) fn validate(self) -> Result {
        finite(
            self.min.is_finite()
                && self.max.is_finite()
                && self.min_fraction.is_finite()
                && self.max_fraction.is_finite(),
        )?;
        require(
            (0.0..=1.0).contains(&self.min_fraction)
                && (0.0..=1.0).contains(&self.max_fraction)
                && self.min_fraction <= self.max_fraction,
        )
    }

    /// Samples the gradient at strand fraction `fraction` (`0.0 = root`, `1.0 = tip`).
    #[inline]
    pub fn sample(self, fraction: f32) -> f32 {
        let span = self.max_fraction - self.min_fraction;
        if span <= 1e-12 {
            return if fraction < self.min_fraction {
                self.min
            } else {
                self.max
            };
        }
        let t = clamp_f32((fraction - self.min_fraction) / span, 0.0, 1.0);
        flush_subnormal_f32(self.min + (self.max - self.min) * t)
    }

    /// Converts a per-reference-step blend factor `k in [0, 1]` to a timestep-independent
    /// equivalent `k' = 1 - (1 - k)^dt_ratio` using deterministic `verim::math::powf`.
    ///
    /// Exact at `min`, `max`, and constant gradients; for arbitrary interior strand fractions
    /// use [`Self::sample_step_dependent`].
    #[inline]
    pub fn make_step_dependent(self, dt_ratio: f32) -> Self {
        let adapt = |k: f32| -> f32 {
            let clamped = clamp_f32(k, 0.0, 1.0);
            if clamped <= 0.0 {
                0.0
            } else if clamped >= 1.0 {
                1.0
            } else {
                flush_subnormal_f32(1.0 - powf(1.0 - clamped, dt_ratio))
            }
        };
        Self {
            min: adapt(self.min),
            max: adapt(self.max),
            min_fraction: self.min_fraction,
            max_fraction: self.max_fraction,
        }
    }

    /// Samples this gradient at `fraction` and converts the sampled blend factor to an exact
    /// timestep-independent value `1 - (1 - k)^dt_ratio` using `verim::math::powf`.
    ///
    /// Applying `sample_step_dependent(f, 0.5)` twice reproduces `sample_step_dependent(f, 1.0)`
    /// at every strand fraction `f in [0, 1]`.
    #[inline]
    pub fn sample_step_dependent(self, fraction: f32, dt_ratio: f32) -> f32 {
        let clamped = clamp_f32(self.sample(fraction), 0.0, 1.0);
        if clamped <= 0.0 {
            0.0
        } else if clamped >= 1.0 {
            1.0
        } else {
            flush_subnormal_f32(1.0 - powf(1.0 - clamped, dt_ratio))
        }
    }

    pub(crate) fn hash(self, h: &mut CanonicalHasher) -> Result {
        h.push_f32(self.min)?;
        h.push_f32(self.max)?;
        h.push_f32(self.min_fraction)?;
        h.push_f32(self.max_fraction)?;
        Ok(())
    }
}

/// SpringBone and Cosserat rod material parameters for a hair or ribbon strand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HairMaterial3d {
    /// Root-to-tip gravity multiplier (`0.0` = weightless, `1.0` = full gravity).
    pub gravity_factor: StrandGradient3d,
    /// Optional world-space acceleration replacing host gravity for this strand.
    pub gravity_override: Option<Vec3>,
    /// Base bend/twist compliance in physical SI units (`>= 0.0`, inverse torsional stiffness).
    ///
    /// At static equilibrium each joint bends by `dtheta = 4 * bend_compliance * torque`
    /// (`bend_compliance = segment_length / (4 * EI)` for flexural rigidity `EI`).
    /// For typical `0.01 kg/vertex` hair locks, `0.05..=0.30` yields silky, flowing motion;
    /// values near `1e-5` correspond to rigid metal wire (`EI ~ 1000 N*m^2`).
    pub bend_compliance: f32,
    /// 4-stop bend compliance multiplier interpolated at `0%`, `33%`, `66%`, and `100%` length.
    pub bend_compliance_multiplier: [f32; 4],
    /// Stretch/shear compliance (`>= 0.0`, inverse stiffness).
    pub stretch_compliance: f32,
    /// Root-to-tip rest-pose attraction stiffness (`0.0..=1.0`, defined at 60 Hz, auto-scaled by dt).
    pub global_pose_stiffness: StrandGradient3d,
    /// Gravity preload compensation in `0.0..=1.0` (`1.0` shifts unloaded Darboux curvature so
    /// the initial modeled pose has near-zero gravity sag).
    pub gravity_preload_factor: f32,
    /// Root-to-tip collision radius gradient in metres (`>= 0.0`).
    pub radius: StrandGradient3d,
    /// Root-to-tip world-transform inertia influence (`0.0` = moves rigidly with head, `1.0` = full inertia).
    pub world_transform_influence: StrandGradient3d,
    /// Rod angular inertia multiplier (`> 0.0`, default `10.0` matching Jolt Hair).
    pub inertia_multiplier: f32,
    /// Linear damping multiplier for strand vertices (`>= 0.0`, default `1.0`).
    pub linear_damping_scale: f32,
    /// Additional continuous linear drag in inverse seconds, independent of controller damping.
    pub linear_damping_rate: f32,
    /// Rod angular velocity damping in inverse seconds (`>= 0.0`, default `2.0`).
    pub angular_damping: f32,
    /// Maximum rod angular speed in radians per second (`> 0.0`, default `50.0`).
    pub max_angular_velocity: f32,
    /// Optional per-bone angular cone limit in radians (`(0.0, PI]`).
    pub angle_limit: Option<f32>,
    /// When true, generates root-to-vertex long-range attachments along each strand.
    pub enable_lra: bool,
    /// Bitmask filtering which [`crate::LocalCollider3d`] groups collide with this strand.
    pub collider_mask: u32,
}

impl Default for HairMaterial3d {
    fn default() -> Self {
        Self {
            linear_damping_rate: 0.0,
            gravity_override: None,
            gravity_factor: StrandGradient3d::new(0.25, 1.0, 0.0, 1.0),
            bend_compliance: 0.06,
            bend_compliance_multiplier: [0.25, 1.0, 2.5, 4.0],
            stretch_compliance: 1.0e-7,
            global_pose_stiffness: StrandGradient3d::constant(0.0),
            gravity_preload_factor: 0.0,
            radius: StrandGradient3d::constant(0.008),
            world_transform_influence: StrandGradient3d::new(0.15, 0.95, 0.0, 1.0),
            inertia_multiplier: 10.0,
            linear_damping_scale: 1.0,
            angular_damping: 1.5,
            max_angular_velocity: 50.0,
            angle_limit: None,
            enable_lra: true,
            collider_mask: u32::MAX,
        }
    }
}

impl HairMaterial3d {
    /// Preset for long flowing anime / character hair locks (`~0.01 kg/vertex`).
    pub const fn silky_hair() -> Self {
        Self {
            linear_damping_rate: 0.0,
            gravity_override: None,
            gravity_factor: StrandGradient3d::new(0.35, 1.0, 0.0, 1.0),
            bend_compliance: 0.18,
            bend_compliance_multiplier: [0.25, 1.0, 2.5, 4.5],
            stretch_compliance: 1.0e-6,
            global_pose_stiffness: StrandGradient3d::new(0.01, 0.0, 0.0, 0.25),
            gravity_preload_factor: 0.15,
            radius: StrandGradient3d::new(0.012, 0.008, 0.0, 1.0),
            world_transform_influence: StrandGradient3d::new(0.20, 0.95, 0.0, 1.0),
            inertia_multiplier: 10.0,
            linear_damping_scale: 0.65,
            angular_damping: 0.8,
            max_angular_velocity: 50.0,
            angle_limit: Some(1.45),
            enable_lra: true,
            collider_mask: u32::MAX,
        }
    }

    /// Preset for short forehead bangs that bounce lightly while preserving modeled silhouette.
    pub const fn anime_bangs() -> Self {
        Self {
            linear_damping_rate: 0.0,
            gravity_override: None,
            gravity_factor: StrandGradient3d::new(0.20, 0.75, 0.0, 1.0),
            bend_compliance: 0.08,
            bend_compliance_multiplier: [0.25, 0.8, 1.6, 2.5],
            stretch_compliance: 1.0e-6,
            global_pose_stiffness: StrandGradient3d::new(0.045, 0.012, 0.0, 1.0),
            gravity_preload_factor: 0.55,
            radius: StrandGradient3d::new(0.012, 0.008, 0.0, 1.0),
            world_transform_influence: StrandGradient3d::new(0.18, 0.80, 0.0, 1.0),
            inertia_multiplier: 10.0,
            linear_damping_scale: 0.75,
            angular_damping: 1.0,
            max_angular_velocity: 50.0,
            angle_limit: Some(0.95),
            enable_lra: true,
            collider_mask: u32::MAX,
        }
    }

    /// Preset for flowing silk ribbons and twin-tails with continuous twist framing.
    pub const fn ribbon() -> Self {
        Self {
            linear_damping_rate: 0.0,
            gravity_override: None,
            gravity_factor: StrandGradient3d::new(0.30, 1.0, 0.0, 1.0),
            bend_compliance: 0.12,
            bend_compliance_multiplier: [0.3, 1.0, 2.0, 3.0],
            stretch_compliance: 1.0e-7,
            global_pose_stiffness: StrandGradient3d::constant(0.0),
            gravity_preload_factor: 0.0,
            radius: StrandGradient3d::constant(0.008),
            world_transform_influence: StrandGradient3d::new(0.15, 0.90, 0.0, 1.0),
            inertia_multiplier: 10.0,
            linear_damping_scale: 0.8,
            angular_damping: 1.2,
            max_angular_velocity: 50.0,
            angle_limit: Some(1.45),
            enable_lra: true,
            collider_mask: u32::MAX,
        }
    }

    /// Calibrates uniform Cosserat bend compliance `seg_len / (4 * ei)` matching an
    /// Euler-Bernoulli elastic beam of flexural rigidity `ei` (`N * m^2`).
    pub fn cantilever(ei: f32, seg_len: f32) -> Self {
        Self {
            linear_damping_rate: 0.0,
            gravity_override: None,
            gravity_factor: StrandGradient3d::constant(0.0),
            bend_compliance: seg_len / (4.0 * ei),
            bend_compliance_multiplier: [1.0, 1.0, 1.0, 1.0],
            stretch_compliance: 1.0e-8,
            global_pose_stiffness: StrandGradient3d::constant(0.0),
            gravity_preload_factor: 0.0,
            radius: StrandGradient3d::constant(0.005),
            world_transform_influence: StrandGradient3d::constant(1.0),
            inertia_multiplier: 10.0,
            linear_damping_scale: 4.0,
            angular_damping: 6.0,
            max_angular_velocity: 50.0,
            angle_limit: None,
            enable_lra: false,
            collider_mask: u32::MAX,
        }
    }

    /// Evaluates the 4-stop bend compliance at strand fraction `fraction in [0, 1]`.
    #[inline]
    pub fn bend_compliance_at(&self, fraction: f32) -> f32 {
        let scaled = clamp_f32(fraction, 0.0, 1.0) * 3.0;
        let idx = (scaled as usize).min(2);
        let t = scaled - (idx as f32);
        let mult = self.bend_compliance_multiplier[idx] * (1.0 - t)
            + self.bend_compliance_multiplier[idx + 1] * t;
        flush_subnormal_f32(self.bend_compliance * max_f32(0.0, mult))
    }

    pub(crate) fn validate(&self) -> Result {
        if let Some(g) = self.gravity_override {
            finite(g.is_finite())?;
        }
        self.gravity_factor.validate()?;
        self.global_pose_stiffness.validate()?;
        self.radius.validate()?;
        self.world_transform_influence.validate()?;
        finite(
            self.bend_compliance.is_finite()
                && self.stretch_compliance.is_finite()
                && self.gravity_preload_factor.is_finite()
                && self.inertia_multiplier.is_finite()
                && self.linear_damping_rate.is_finite()
                && self.linear_damping_scale.is_finite()
                && self.angular_damping.is_finite()
                && self.max_angular_velocity.is_finite()
                && self
                    .bend_compliance_multiplier
                    .iter()
                    .all(|m| m.is_finite()),
        )?;
        require(
            self.bend_compliance >= 0.0
                && self.stretch_compliance >= 0.0
                && (0.0..=1.0).contains(&self.gravity_preload_factor)
                && self.radius.min >= 0.0
                && self.radius.max >= 0.0
                && (0.0..=1.0).contains(&self.global_pose_stiffness.min)
                && (0.0..=1.0).contains(&self.global_pose_stiffness.max)
                && (0.0..=1.0).contains(&self.world_transform_influence.min)
                && (0.0..=1.0).contains(&self.world_transform_influence.max)
                && self.inertia_multiplier > 0.0
                && self.linear_damping_rate >= 0.0
                && self.linear_damping_scale >= 0.0
                && self.angular_damping >= 0.0
                && self.max_angular_velocity > 0.0
                && self.bend_compliance_multiplier.iter().all(|&m| m >= 0.0),
        )?;
        if let Some(lim) = self.angle_limit {
            finite(lim.is_finite())?;
            require(lim > 0.0 && lim <= PI)?;
        }
        Ok(())
    }
}

/// Descriptor for constructing one 1D bone-chain / Cosserat rod hair or ribbon strand.
#[derive(Clone, Debug, PartialEq)]
pub struct HairStrandDesc3d {
    /// Ordered rest-pose vertex positions from root (`index 0`) to tip (`len - 1`), at least 2 vertices.
    pub positions: Vec<Vec3>,
    /// Mass in kilograms per movable vertex (`> 0.0`).
    pub mass_per_vertex: f32,
    /// Whether the root vertex (`index 0`) starts pinned (default `true`).
    pub pin_root: bool,
    /// When `true` (and `pin_root == true`), rigidly clamps segment 0's Bishop frame to its rest
    /// tangent (`rods[0].inv_mass = 0.0`, matching cantilevered beams and dense scalp grooms).
    /// When `false` (default), segment 0 pivots smoothly as a ball-joint anchored to its rest
    /// orientation via an elastic Cosserat root bend-twist spring (matching rigged VRM / Unity /
    /// Unreal anime hair bone chains without a rigid root kink).
    pub clamp_root_tangent: bool,
    /// Material controls for gravity, bending, global pose, preload, radius, and inertia.
    pub material: HairMaterial3d,
    /// Gravity vector in local strand rest space used when `material.gravity_preload_factor > 0.0`
    /// (default `Vec3::new(0.0, -9.81, 0.0)`).
    pub initial_gravity: Vec3,
}

impl HairStrandDesc3d {
    /// Creates a new strand descriptor with default [`HairMaterial3d`], elastic root pivoting
    /// (`clamp_root_tangent = false`), and `-9.81 Y` initial gravity.
    pub fn new(positions: Vec<Vec3>, mass_per_vertex: f32) -> Self {
        Self {
            positions,
            mass_per_vertex,
            pin_root: true,
            clamp_root_tangent: false,
            material: HairMaterial3d::default(),
            initial_gravity: Vec3::new(0.0, -9.81, 0.0),
        }
    }
}

/// Cosserat elastic rod stretch-shear constraint coupling segment `(x1 - x0)` to its Bishop frame `q * +Z`.
///
/// Implements Equation 37 of Kugelstadt & Schoemer (SIGGRAPH 2016) in XPBD form.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RodStretchShear3d {
    /// Endpoint particle indices `[v0, v1]`.
    pub vertices: [usize; 2],
    /// Unloaded rest length in metres (`> 0.0`).
    pub rest_length: f32,
    /// Rod rotational inverse mass (`>= 0.0`; `0.0` clamps the rod's Bishop frame orientation).
    pub inv_mass: f32,
    /// Stretch/shear compliance (`>= 0.0`).
    pub compliance: f32,
    /// Rest-pose Bishop frame unit quaternion (whose local `+Z` aligns with `v1 - v0`).
    pub bishop: Quat,
}

/// Cosserat elastic rod bend-twist constraint coupling consecutive rod Bishop frames `(q0, q1)`
/// against the rest Darboux twist quaternion `omega0 = q0^{-1} * q1`.
///
/// Implements Equation 40 of Kugelstadt & Schoemer (SIGGRAPH 2016), preventing hair ribbons
/// and braids from ever flipping 180 degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RodBendTwist3d {
    /// Consecutive rod indices `[rod0, rod1]` in [`SoftBodyAsset3d::rod_stretch_shear_constraints`].
    pub rods: [usize; 2],
    /// Rest Darboux quaternion `q0^{-1} * q1` in the unloaded pose.
    pub omega0: Quat,
    /// Bend/twist compliance (`>= 0.0`).
    pub compliance: f32,
}

/// High-level paired Cosserat rod constraint descriptor combining a segment's stretch-shear
/// constraint and optional bend-twist coupling to its predecessor rod.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CosseratRodConstraint3d {
    /// Stretch-shear constraint for this rod segment.
    pub stretch_shear: RodStretchShear3d,
    /// Optional bend-twist coupling to the previous rod segment in the chain.
    pub bend_twist: Option<RodBendTwist3d>,
}

impl CosseratRodConstraint3d {
    /// Builds parallel-transported Bishop frames, rest Darboux quaternions, and Cosserat rod
    /// constraints along an ordered vertex chain `vertices` (`len >= 2`).
    pub fn from_chain(
        vertices: &[usize],
        rest: &[Vec3],
        inv_masses: &[f32],
        stretch_compliance: f32,
        bend_compliance: f32,
        inertia_multiplier: f32,
        base_rod_index: usize,
    ) -> Result<Vec<Self>> {
        require(vertices.len() >= 2)?;
        finite(
            stretch_compliance.is_finite()
                && bend_compliance.is_finite()
                && inertia_multiplier.is_finite(),
        )?;
        require(stretch_compliance >= 0.0 && bend_compliance >= 0.0 && inertia_multiplier > 0.0)?;
        let n = rest.len();
        let m = inv_masses.len();
        for &v in vertices {
            require(v < n && v < m)?;
            finite(rest[v].is_finite() && inv_masses[v].is_finite())?;
            require(inv_masses[v] >= 0.0)?;
        }
        let segs = vertices.len() - 1;
        base_rod_index
            .checked_add(segs)
            .ok_or(PhysicsError::CapacityExceeded)?;
        let mut bishops = Vec::with_capacity(segs);
        let mut lengths = Vec::with_capacity(segs);
        for k in 0..segs {
            let v0 = vertices[k];
            let v1 = vertices[k + 1];
            require(v0 != v1)?;
            let edge = rest[v1] - rest[v0];
            let len = edge.length();
            finite(len.is_finite())?;
            require(len > 1e-6)?;
            lengths.push(len);
            let tangent = edge * (1.0 / len);
            let q = if k == 0 {
                bishop_from_tangent(tangent)
            } else {
                parallel_transport_bishop(bishops[k - 1], tangent)
            };
            bishops.push(q);
        }
        let mut out = Vec::with_capacity(segs);
        for k in 0..segs {
            let v0 = vertices[k];
            let v1 = vertices[k + 1];
            let len = lengths[k];
            let rod_inv_mass =
                min_f32(inv_masses[v0], inv_masses[v1]) / (inertia_multiplier * len * len);
            finite(rod_inv_mass.is_finite())?;
            let ss = RodStretchShear3d {
                vertices: [v0, v1],
                rest_length: len,
                inv_mass: flush_subnormal_f32(rod_inv_mass),
                compliance: stretch_compliance,
                bishop: bishops[k],
            };
            let bt = if k > 0 {
                let omega0 = (bishops[k - 1].conjugate() * bishops[k]).normalize();
                Some(RodBendTwist3d {
                    rods: [base_rod_index + k - 1, base_rod_index + k],
                    omega0,
                    compliance: bend_compliance,
                })
            } else {
                None
            };
            out.push(Self {
                stretch_shear: ss,
                bend_twist: bt,
            });
        }
        Ok(out)
    }
}

/// Per-bone angular limit cone constraining child bone `(x[child] - x[vertex])` within
/// `max_angle` radians of the parent-relative rest direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleLimit3d {
    /// Parent vertex index (set equal to `vertex` for root cones using `rest_axis` directly).
    pub parent: usize,
    /// Joint apex vertex index.
    pub vertex: usize,
    /// Child vertex index constrained inside the cone.
    pub child: usize,
    /// Maximum allowed bend angle from the rest direction in radians (`(0.0, PI]`).
    pub max_angle: f32,
    /// Angular compliance (`>= 0.0`; `0.0` enforces a hard cone limit).
    pub compliance: f32,
    /// Unit rest direction of `(rest[child] - rest[vertex])` (used when `parent == vertex`, or
    /// relative rotation from parent bone in rest pose).
    pub rest_axis: Vec3,
    /// Unit rest direction of `(rest[vertex] - rest[parent])` when `parent != vertex`.
    pub rest_parent_axis: Vec3,
}

impl AngleLimit3d {
    /// Builds an angular cone limit from rest vertex positions.
    pub fn from_rest(
        parent: usize,
        vertex: usize,
        child: usize,
        rest: &[Vec3],
        max_angle: f32,
        compliance: f32,
    ) -> Result<Self> {
        let n = rest.len();
        require(parent < n && vertex < n && child < n && vertex != child)?;
        finite(max_angle.is_finite() && compliance.is_finite())?;
        require(max_angle > 0.0 && max_angle <= PI && compliance >= 0.0)?;
        let rest_axis = (rest[child] - rest[vertex]).normalize_or_zero();
        require(rest_axis != Vec3::ZERO)?;
        let rest_parent_axis = if parent != vertex {
            let p = (rest[vertex] - rest[parent]).normalize_or_zero();
            require(p != Vec3::ZERO)?;
            p
        } else {
            rest_axis
        };
        Ok(Self {
            parent,
            vertex,
            child,
            max_angle,
            compliance,
            rest_axis,
            rest_parent_axis,
        })
    }
}

/// Per-strand metadata stored on [`SoftBodyAsset3d`] for hair/ribbon controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HairStrandMeta {
    pub vertex_start: u32,
    pub vertex_count: u32,
    pub rod_start: u32,
    pub rod_count: u32,
    pub bend_start: u32,
    pub bend_count: u32,
    pub global_pose_stiffness: StrandGradient3d,
    pub linear_damping_rate: f32,
    pub angular_damping: f32,
    pub max_angular_velocity: f32,
    /// Optional Cosserat root bend-twist compliance anchoring `rods[rod_start]` to
    /// `root_target_bishop` when `pin_root && !clamp_root_tangent`.
    pub root_bend_compliance: Option<f32>,
    /// Rest/preloaded target Bishop frame for `rods[rod_start]` in asset local space.
    pub root_target_bishop: Quat,
}

/// Weighted attachment of a high-density render hair vertex to one simulated guide vertex/rod.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderVertexInfluence3d {
    /// Simulated guide vertex index (`u32::MAX` marks an unused influence slot).
    pub guide_vertex: u32,
    /// Simulated guide rod index supplying the local Bishop frame (`u32::MAX` if no rods).
    pub guide_rod: u32,
    /// Rest-pose offset expressed in the guide rod's local Bishop frame.
    pub local_offset: Vec3,
    /// Normalized interpolation weight (`>= 0.0`, summing to `1.0` across active influences).
    pub weight: f32,
}

impl RenderVertexInfluence3d {
    /// Sentinel value marking an unused influence slot.
    pub const NO_INFLUENCE: u32 = u32::MAX;

    /// Empty zero-weight influence slot.
    pub const EMPTY: Self = Self {
        guide_vertex: Self::NO_INFLUENCE,
        guide_rod: Self::NO_INFLUENCE,
        local_offset: Vec3::ZERO,
        weight: 0.0,
    };
}

/// Precomputed binding mapping dense render-hair vertices to up to 4 simulated guide strand
/// vertices with local Bishop-frame offsets for zero-allocation per-frame skinning readback.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderStrandBinding3d {
    /// Four fixed-size weighted influences per render vertex.
    pub influences: Vec<[RenderVertexInfluence3d; 4]>,
}

impl RenderStrandBinding3d {
    /// Binds `render_rest_positions` to the nearest `1..=4` simulated guide vertices in `asset`
    /// using inverse-distance weights and local Bishop-frame relative offsets.
    pub fn bind(
        asset: &SoftBodyAsset3d,
        render_rest_positions: &[Vec3],
        max_influences: usize,
    ) -> Result<Self> {
        let guide_n = asset.particle_count();
        require(guide_n > 0 && (1..=4).contains(&max_influences))?;

        // Map each guide vertex to an incident rod (preferring the rod starting at that vertex,
        // falling back to the rod ending at the tip vertex).
        let mut vertex_to_rod = vec![RenderVertexInfluence3d::NO_INFLUENCE; guide_n];
        for (r_idx, rod) in asset.rods.iter().enumerate() {
            vertex_to_rod[rod.vertices[0]] = r_idx as u32;
            if vertex_to_rod[rod.vertices[1]] == RenderVertexInfluence3d::NO_INFLUENCE {
                vertex_to_rod[rod.vertices[1]] = r_idx as u32;
            }
        }

        let k = max_influences.min(guide_n);
        let mut influences = Vec::with_capacity(render_rest_positions.len());
        let mut best: [(f64, usize); 4] = [(f64::INFINITY, usize::MAX); 4];

        for &rp in render_rest_positions {
            finite(rp.is_finite())?;
            let rp64 = DVec3::from(rp);
            best.fill((f64::INFINITY, usize::MAX));
            for (gv, &gp) in asset.rest.iter().enumerate() {
                let dr = rp64 - DVec3::from(gp);
                let d2 = (dr.x * dr.x + dr.y * dr.y) + dr.z * dr.z;
                if best[k - 1].1 == usize::MAX || d2 < best[k - 1].0 {
                    best[k - 1] = (d2, gv);
                    // Insertion sort keeps ascending (d2, gv) deterministically.
                    let mut j = k - 1;
                    while j > 0
                        && (best[j - 1].1 == usize::MAX
                            || best[j].0 < best[j - 1].0
                            || (best[j].0 == best[j - 1].0 && best[j].1 < best[j - 1].1))
                    {
                        best.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }

            let mut row = [RenderVertexInfluence3d::EMPTY; 4];
            let mut weights64 = [0.0_f64; 4];
            let mut total_w = 0.0_f64;
            for slot in 0..k {
                let (d2, gv) = best[slot];
                require(gv < guide_n)?;
                let rod_idx = vertex_to_rod[gv];
                let bishop = if rod_idx != RenderVertexInfluence3d::NO_INFLUENCE {
                    asset.rods[rod_idx as usize].bishop
                } else {
                    Quat::IDENTITY
                };
                let raw_delta = rp - asset.rest[gv];
                finite(raw_delta.is_finite())?;
                let local_offset = bishop.inv_rotate(raw_delta).flush_subnormal();
                finite(local_offset.is_finite())?;
                let dist = sqrt_f64(max_f64(0.0, d2));
                let w = 1.0 / (dist + 1.0e-5);
                weights64[slot] = w;
                total_w += w;
                row[slot] = RenderVertexInfluence3d {
                    guide_vertex: gv as u32,
                    guide_rod: rod_idx,
                    local_offset,
                    weight: 0.0,
                };
            }
            if total_w > 0.0 && total_w.is_finite() {
                let inv = 1.0 / total_w;
                for slot in 0..k {
                    row[slot].weight = flush_subnormal_f32((weights64[slot] * inv) as f32);
                }
            } else {
                let uniform = 1.0 / (k as f32);
                for inf in row.iter_mut().take(k) {
                    inf.weight = uniform;
                }
            }
            influences.push(row);
        }
        Ok(Self { influences })
    }

    /// Number of bound render vertices.
    pub fn render_vertex_count(&self) -> usize {
        self.influences.len()
    }
}

/// Configuration for the fixed-size deterministic 3D Eulerian hair velocity/density clumping grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HairGridConfig3d {
    /// Enables the 3D hair clumping grid (default `false`).
    pub enabled: bool,
    /// Grid resolution `[nx, ny, nz]` (each in `2..=64`, total cells `<= 65536`).
    pub grid_dims: [u32; 3],
    /// Padding added around rest bounds in metres (`>= 0.0`, default `0.1`).
    pub padding: f32,
    /// Root-to-tip velocity blending fraction toward cell average velocity (`0.0..=1.0`,
    /// defined at 360 Hz and automatically step-adjusted via [`StrandGradient3d::make_step_dependent`]).
    pub velocity_blend: StrandGradient3d,
    /// Density restoration force multiplier pushing local hair density toward rest density (`>= 0.0`).
    pub density_force_factor: f32,
}

impl Default for HairGridConfig3d {
    fn default() -> Self {
        Self {
            enabled: false,
            grid_dims: [8, 8, 8],
            padding: 0.1,
            velocity_blend: StrandGradient3d::new(0.05, 0.01, 0.0, 1.0),
            density_force_factor: 0.0,
        }
    }
}

impl HairGridConfig3d {
    pub(crate) fn validate(self) -> Result {
        self.velocity_blend.validate()?;
        finite(self.padding.is_finite() && self.density_force_factor.is_finite())?;
        require(
            self.padding >= 0.0
                && self.density_force_factor >= 0.0
                && (0.0..=1.0).contains(&self.velocity_blend.min)
                && (0.0..=1.0).contains(&self.velocity_blend.max),
        )?;
        if self.enabled {
            require(self.grid_dims.iter().all(|&d| (2..=64).contains(&d)))?;
            let total = (self.grid_dims[0] as usize)
                * (self.grid_dims[1] as usize)
                * (self.grid_dims[2] as usize);
            require(total <= 65_536)?;
        }
        Ok(())
    }

    pub(crate) fn hash(self, h: &mut CanonicalHasher) -> Result {
        h.push_u32(self.enabled as u32);
        for d in self.grid_dims {
            h.push_u32(d);
        }
        h.push_f32(self.padding)?;
        self.velocity_blend.hash(h)?;
        h.push_f32(self.density_force_factor)?;
        Ok(())
    }
}

/// Preallocated fixed-size 3D Eulerian clumping grid scratch (0 steady-state heap allocations).
pub(crate) struct HairGridScratch {
    dims: [usize; 3],
    bounds_min: Vec3,
    bounds_scale: Vec3,
    rest_anchor: Vec3,
    has_pinned_anchors: bool,
    cells: Vec<[f32; 4]>,
    neutral_density: Vec<f32>,
}

impl HairGridScratch {
    pub fn new(asset: &SoftBodyAsset3d, cfg: HairGridConfig3d) -> Self {
        if !cfg.enabled || asset.rest.is_empty() {
            return Self {
                dims: [0, 0, 0],
                bounds_min: Vec3::ZERO,
                bounds_scale: Vec3::ZERO,
                rest_anchor: Vec3::ZERO,
                has_pinned_anchors: false,
                cells: Vec::new(),
                neutral_density: Vec::new(),
            };
        }
        let dims = [
            cfg.grid_dims[0] as usize,
            cfg.grid_dims[1] as usize,
            cfg.grid_dims[2] as usize,
        ];
        let total = dims[0] * dims[1] * dims[2];
        let mut lo = asset.rest[0];
        let mut hi = lo;
        for &p in &asset.rest[1..] {
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let pad = Vec3::splat(max_f32(cfg.padding, 0.05));
        lo -= pad;
        hi += pad;
        let extent = (hi - lo).max(Vec3::splat(1e-3));
        let bounds_scale = Vec3::new(
            (dims[0] - 1) as f32 / extent.x,
            (dims[1] - 1) as f32 / extent.y,
            (dims[2] - 1) as f32 / extent.z,
        );
        let mut pin_sum = Vec3::ZERO;
        let mut pin_count = 0usize;
        let mut all_sum = Vec3::ZERO;
        for (i, &p) in asset.rest.iter().enumerate() {
            all_sum += p;
            if asset.weights[i] == 0.0 {
                pin_sum += p;
                pin_count += 1;
            }
        }
        let (rest_anchor, has_pinned_anchors) = if pin_count > 0 {
            (pin_sum * (1.0 / pin_count as f32), true)
        } else {
            (all_sum * (1.0 / asset.rest.len() as f32), false)
        };
        let mut grid = Self {
            dims,
            bounds_min: lo,
            bounds_scale,
            rest_anchor,
            has_pinned_anchors,
            cells: vec![[0.0; 4]; total],
            neutral_density: vec![0.0; total],
        };
        // Populate neutral rest density once from rest vertices.
        for (i, &p) in asset.rest.iter().enumerate() {
            if asset.weights[i] > 0.0 {
                let mass = 1.0 / asset.weights[i];
                let (base, f) = grid.pos_to_cell(p);
                let sy = grid.dims[0];
                let sz = grid.dims[0] * grid.dims[1];
                let fx = [1.0 - f.x, f.x];
                let fy = [1.0 - f.y, f.y];
                let fz = [1.0 - f.z, f.z];
                for (dz, &wz) in fz.iter().enumerate() {
                    for (dy, &wy) in fy.iter().enumerate() {
                        for (dx, &wx) in fx.iter().enumerate() {
                            let idx = base + dx + dy * sy + dz * sz;
                            grid.neutral_density[idx] += wx * wy * wz * mass;
                        }
                    }
                }
            }
        }
        grid
    }

    #[inline]
    fn pos_to_cell(&self, p: Vec3) -> (usize, Vec3) {
        let max_c = Vec3::new(
            (self.dims[0] - 1) as f32,
            (self.dims[1] - 1) as f32,
            (self.dims[2] - 1) as f32,
        );
        let rel = Vec3::new(
            clamp_f32(
                (p.x - self.bounds_min.x) * self.bounds_scale.x,
                0.0,
                max_c.x,
            ),
            clamp_f32(
                (p.y - self.bounds_min.y) * self.bounds_scale.y,
                0.0,
                max_c.y,
            ),
            clamp_f32(
                (p.z - self.bounds_min.z) * self.bounds_scale.z,
                0.0,
                max_c.z,
            ),
        );
        let ix = (rel.x as usize).min(self.dims[0] - 2);
        let iy = (rel.y as usize).min(self.dims[1] - 2);
        let iz = (rel.z as usize).min(self.dims[2] - 2);
        let frac = Vec3::new(rel.x - ix as f32, rel.y - iy as f32, rel.z - iz as f32);
        let base = ix + iy * self.dims[0] + iz * self.dims[0] * self.dims[1];
        (base, frac)
    }

    /// Accumulates particle velocities and densities into the 3D grid, normalizes, and blends
    /// each movable particle's velocity toward the local neighborhood average plus optional
    /// neutral-density restoration force (0 heap allocations, deterministic order).
    ///
    /// When `!local_frame_active`, transforms queries into the asset's rest frame accounting for
    /// `initial_rot` and live root/centroid translation so rotated or translating world-space hair
    /// stays aligned with its rest density field.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        cfg: HairGridConfig3d,
        asset: &SoftBodyAsset3d,
        x: &[Vec3],
        vel: &mut [Vec3],
        w: &[f32],
        initial_rot: Quat,
        local_frame_active: bool,
        h: f32,
    ) {
        if !cfg.enabled || self.cells.is_empty() {
            return;
        }
        self.cells.fill([0.0; 4]);
        let sy = self.dims[0];
        let sz = self.dims[0] * self.dims[1];

        let live_anchor = if local_frame_active {
            Vec3::ZERO
        } else {
            let base_n = asset.rest.len().min(x.len());
            let mut sum = Vec3::ZERO;
            let mut cnt = 0usize;
            if self.has_pinned_anchors {
                for i in 0..base_n {
                    if asset.weights[i] == 0.0 {
                        sum += x[i];
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                sum * (1.0 / cnt as f32)
            } else if base_n > 0 {
                for &p in &x[..base_n] {
                    sum += p;
                }
                sum * (1.0 / base_n as f32)
            } else {
                Vec3::ZERO
            }
        };
        let to_grid = |p: Vec3| -> Vec3 {
            if local_frame_active {
                p
            } else {
                (self.rest_anchor + initial_rot.inv_rotate(p - live_anchor)).flush_subnormal()
            }
        };

        // 1. Deterministic trilinear accumulation in canonical particle index order.
        for i in 0..x.len() {
            if w[i] <= 0.0 {
                continue;
            }
            let mass = 1.0 / w[i];
            let (base, f) = self.pos_to_cell(to_grid(x[i]));
            let fx = [1.0 - f.x, f.x];
            let fy = [1.0 - f.y, f.y];
            let fz = [1.0 - f.z, f.z];
            let v = vel[i];
            for (dz, &wz) in fz.iter().enumerate() {
                for (dy, &wy) in fy.iter().enumerate() {
                    for (dx, &wx) in fx.iter().enumerate() {
                        let wt = wx * wy * wz * mass;
                        let cell = &mut self.cells[base + dx + dy * sy + dz * sz];
                        cell[0] += v.x * wt;
                        cell[1] += v.y * wt;
                        cell[2] += v.z * wt;
                        cell[3] += wt;
                    }
                }
            }
        }

        // 2. Normalize cell velocities by accumulated mass density.
        for cell in &mut self.cells {
            if cell[3] > 1e-12 {
                let inv = 1.0 / cell[3];
                cell[0] = flush_subnormal_f32(cell[0] * inv);
                cell[1] = flush_subnormal_f32(cell[1] * inv);
                cell[2] = flush_subnormal_f32(cell[2] * inv);
            }
        }

        // 3. Blend particle velocities and apply density gradient restoration.
        let dt_ratio = max_f32(1e-6, h * 360.0);
        for i in 0..x.len() {
            if w[i] <= 0.0 {
                continue;
            }
            let (base, f) = self.pos_to_cell(to_grid(x[i]));
            let fx = [1.0 - f.x, f.x];
            let fy = [1.0 - f.y, f.y];
            let fz = [1.0 - f.z, f.z];
            let mut v_avg = Vec3::ZERO;
            for (dz, &wz) in fz.iter().enumerate() {
                for (dy, &wy) in fy.iter().enumerate() {
                    for (dx, &wx) in fx.iter().enumerate() {
                        let wt = wx * wy * wz;
                        let c = self.cells[base + dx + dy * sy + dz * sz];
                        v_avg.x += c[0] * wt;
                        v_avg.y += c[1] * wt;
                        v_avg.z += c[2] * wt;
                    }
                }
            }
            let frac = asset.strand_fractions.get(i).copied().unwrap_or(0.5);
            let k = cfg.velocity_blend.sample_step_dependent(frac, dt_ratio);
            if k > 0.0 {
                vel[i] = (vel[i] + (v_avg - vel[i]) * k).flush_subnormal();
            }
            if cfg.density_force_factor > 0.0 {
                let dd = |off: usize| -> f32 {
                    let idx = base + off;
                    self.cells[idx][3] - self.neutral_density[idx]
                };
                let dd000 = dd(0);
                let dd100 = dd(1);
                let dd010 = dd(sy);
                let dd110 = dd(sy + 1);
                let dd001 = dd(sz);
                let dd101 = dd(sz + 1);
                let dd011 = dd(sz + sy);
                let dd111 = dd(sz + sy + 1);
                let force_grid = Vec3::new(
                    fy[0] * fz[0] * (dd000 - dd100)
                        + fy[1] * fz[0] * (dd010 - dd110)
                        + fy[0] * fz[1] * (dd001 - dd101)
                        + fy[1] * fz[1] * (dd011 - dd111),
                    fx[0] * fz[0] * (dd000 - dd010)
                        + fx[1] * fz[0] * (dd100 - dd110)
                        + fx[0] * fz[1] * (dd001 - dd011)
                        + fx[1] * fz[1] * (dd101 - dd111),
                    fx[0] * fy[0] * (dd000 - dd001)
                        + fx[1] * fy[0] * (dd100 - dd101)
                        + fx[0] * fy[1] * (dd010 - dd011)
                        + fx[1] * fy[1] * (dd110 - dd111),
                );
                let force = if local_frame_active {
                    force_grid
                } else {
                    initial_rot.rotate(force_grid)
                };
                vel[i] = (vel[i] + force * (cfg.density_force_factor * h * w[i])).flush_subnormal();
            }
        }
    }
}

/// Builds a right-handed Bishop quaternion whose local `+Z` axis equals unit `tangent`.
pub(crate) fn bishop_from_tangent(tangent: Vec3) -> Quat {
    let (n, b) = build_orthonormal_basis(tangent);
    Quat::from_mat3(Mat3 {
        x_axis: n,
        y_axis: b,
        z_axis: tangent,
    })
    .normalize()
}

/// Parallel-transports `prev_bishop` onto unit `next_tangent` with minimal twist.
pub(crate) fn parallel_transport_bishop(prev_bishop: Quat, next_tangent: Vec3) -> Quat {
    let t1 = prev_bishop.rotate(Vec3::Z);
    let n1 = prev_bishop.rotate(Vec3::X);
    let cross = t1.cross(next_tangent);
    let sin_a = cross.length();
    let cos_a = clamp_f32(t1.dot(next_tangent), -1.0, 1.0);
    let mut n2 = if sin_a > 1e-6 {
        let axis = cross * (1.0 / sin_a);
        let angle = atan2(sin_a, cos_a);
        Quat::from_axis_angle(axis, angle).rotate(n1)
    } else if cos_a < 0.0 {
        -n1
    } else {
        n1
    };
    n2 = (n2 - next_tangent * n2.dot(next_tangent)).normalize_or_zero();
    if n2 == Vec3::ZERO {
        n2 = build_orthonormal_basis(next_tangent).0;
    }
    let b2 = next_tangent.cross(n2);
    Quat::from_mat3(Mat3 {
        x_axis: n2,
        y_axis: b2,
        z_axis: next_tangent,
    })
    .normalize()
}

/// Builds a multi-strand hair/ribbon [`SoftBodyAsset3d`] with Cosserat rods, Bishop frames,
/// exact closed-form gravity preload, 4-stop bend compliance, LRA, optional angle limits,
/// and per-vertex weight map (gravity factor, damping, world transform influence, collider mask).
pub(crate) fn build_hair_strands_asset(strands: &[HairStrandDesc3d]) -> Result<SoftBodyAsset3d> {
    require(!strands.is_empty())?;
    let mut rest = Vec::new();
    let mut weights = Vec::new();
    let mut radii = Vec::new();
    let mut rods = Vec::new();
    let mut rod_bends = Vec::new();
    let mut lra = Vec::new();
    let mut angle_limits = Vec::new();
    let mut strand_metas = Vec::new();
    let mut strand_fractions = Vec::new();
    let mut drag_map = Vec::new();
    let mut lift_map = Vec::new();
    let mut damp_map = Vec::new();
    let mut grav_map = Vec::new();
    let mut wti_map = Vec::new();
    let mut mask_map = Vec::new();

    for desc in strands {
        require(desc.positions.len() >= 2)?;
        finite(desc.mass_per_vertex.is_finite() && desc.initial_gravity.is_finite())?;
        require(desc.mass_per_vertex > 0.0 && (1.0 / desc.mass_per_vertex).is_finite())?;
        desc.material.validate()?;

        let m = desc.positions.len();
        let v_start = rest.len();
        let r_start = rods.len();
        let b_start = rod_bends.len();
        let inv_m = 1.0 / desc.mass_per_vertex;

        // Measure arc-length fractions along the strand.
        let mut seg_lens = Vec::with_capacity(m - 1);
        let mut total_len = 0.0_f32;
        for k in 0..m - 1 {
            finite(desc.positions[k].is_finite() && desc.positions[k + 1].is_finite())?;
            let len = (desc.positions[k + 1] - desc.positions[k]).length();
            require(len > 1e-6)?;
            seg_lens.push(len);
            total_len += len;
        }
        let mut cum_len = 0.0_f32;
        let mut local_fracs = Vec::with_capacity(m);
        for k in 0..m {
            let frac = if k == m - 1 {
                1.0
            } else {
                clamp_f32(cum_len / total_len, 0.0, 1.0)
            };
            local_fracs.push(frac);
            if k < m - 1 {
                cum_len += seg_lens[k];
            }
            rest.push(desc.positions[k]);
            weights.push(if k == 0 && desc.pin_root { 0.0 } else { inv_m });
            radii.push(desc.material.radius.sample(frac));
            strand_fractions.push(frac);
            drag_map.push(1.0);
            lift_map.push(1.0);
            damp_map.push(desc.material.linear_damping_scale);
            grav_map.push(desc.material.gravity_factor.sample(frac));
            wti_map.push(desc.material.world_transform_influence.sample(frac));
            mask_map.push(desc.material.collider_mask);
        }

        // Parallel-transported Bishop frames in modeled pose.
        let segs = m - 1;
        let mut bishops = Vec::with_capacity(segs);
        for k in 0..segs {
            let tangent = (desc.positions[k + 1] - desc.positions[k]) * (1.0 / seg_lens[k]);
            let q = if k == 0 {
                bishop_from_tangent(tangent)
            } else {
                parallel_transport_bishop(bishops[k - 1], tangent)
            };
            bishops.push(q);
        }

        // Exact static-equilibrium gravity preload compensation:
        // Backward induction computes cumulative gravitational moment across each joint k and
        // shifts the unloaded Darboux quaternion omega0_k (and elastic root anchor when
        // `!clamp_root_tangent`) so the modeled pose carries gravity with near-zero sag!
        let mut preload_omega0 = vec![Quat::IDENTITY; segs];
        let mut unloaded_len = seg_lens.clone();
        let elastic_root = desc.pin_root && !desc.clamp_root_tangent;
        let mut root_target_bishop = bishops[0];
        let preload_gravity = desc
            .material
            .gravity_override
            .unwrap_or(desc.initial_gravity);
        if desc.material.gravity_preload_factor > 0.0 && preload_gravity.length_squared() > 0.0 {
            let mut down_force = vec![Vec3::ZERO; segs];
            let mut running_f = Vec3::ZERO;
            for k in (0..segs).rev() {
                let j = k + 1;
                if weights[v_start + j] > 0.0 {
                    let gf = desc.material.gravity_factor.sample(local_fracs[j]);
                    running_f += preload_gravity
                        * (desc.mass_per_vertex * gf * desc.material.gravity_preload_factor);
                }
                down_force[k] = running_f;
                let d3 = bishops[k].rotate(Vec3::Z);
                let axial = running_f.dot(d3);
                unloaded_len[k] = max_f32(
                    seg_lens[k] * 0.5,
                    seg_lens[k] - desc.material.stretch_compliance * axial,
                );
            }

            // Both elastic and clamped root segments need full 3D shear compensation
            // deflection `alpha_s * down_force[0]` directly into `bishops[0]` and `unloaded_len[0]`,
            // ensuring horizontal single-segment strands also achieve near-zero static gravity sag.
            if weights[v_start] == 0.0 && desc.material.stretch_compliance > 0.0 {
                let target_vec = (desc.positions[1] - desc.positions[0])
                    - down_force[0] * desc.material.stretch_compliance;
                let target_len = target_vec.length();
                if target_len > seg_lens[0] * 0.5 && target_len.is_finite() {
                    unloaded_len[0] = target_len;
                    bishops[0] =
                        parallel_transport_bishop(bishops[0], target_vec * (1.0 / target_len));
                    root_target_bishop = bishops[0];
                }
            }

            let mut cum_torque = Vec3::ZERO;
            for k in (1..segs).rev() {
                let edge_vec = desc.positions[k + 1] - desc.positions[k];
                cum_torque += edge_vec.cross(down_force[k]);
                let alpha_b = desc.material.bend_compliance_at(local_fracs[k]);
                let omega_mod = (bishops[k - 1].conjugate() * bishops[k]).normalize();
                // Exact Cosserat XPBD torque equilibrium:
                // StretchShear produces delta_q = q_k * (0, 2 * w_rod * h^2 * q_k^-1 * tau).
                // BendTwist produces delta_q = -w_rod * (h^2 / alpha_b) * q_k * Im(omega0* * omega).
                // Canceling gives Im(omega0* * omega_mod) = 2 * alpha_b * q_k^-1 * tau_cum,
                // so omega0 = omega_mod * (w_fix, -r_clamped).
                let r_local = bishops[k].inv_rotate(cum_torque) * (2.0 * alpha_b);
                let r_len = r_local.length();
                let r_clamped = if r_len > 0.85 {
                    r_local * (0.85 / r_len)
                } else {
                    r_local
                };
                // Unit quaternion shift whose imaginary part matches -r_clamped identically
                // (no normalization shrinkage even at large preloads).
                let w_fix = sqrt_f32(max_f32(0.0, 1.0 - r_clamped.length_squared()));
                let delta_q = Quat::from_xyzw(-r_clamped.x, -r_clamped.y, -r_clamped.z, w_fix);
                preload_omega0[k] = (omega_mod * delta_q).normalize();
            }

            // Elastic root joint (`pin_root && !clamp_root_tangent`): compensate total gravitational
            // torque across segment 0 into `root_target_bishop` using the exact same equilibrium law.
            if elastic_root {
                let edge_vec0 = desc.positions[1] - desc.positions[0];
                cum_torque += edge_vec0.cross(down_force[0]);
                let alpha_b0 = desc.material.bend_compliance_at(local_fracs[0]);
                let r_local = bishops[0].inv_rotate(cum_torque) * (2.0 * alpha_b0);
                let r_len = r_local.length();
                let r_clamped = if r_len > 0.85 {
                    r_local * (0.85 / r_len)
                } else {
                    r_local
                };
                let w_fix = sqrt_f32(max_f32(0.0, 1.0 - r_clamped.length_squared()));
                let delta_q = Quat::from_xyzw(-r_clamped.x, -r_clamped.y, -r_clamped.z, w_fix);
                root_target_bishop = (bishops[0] * delta_q).normalize();
            }
        } else {
            for k in 1..segs {
                preload_omega0[k] = (bishops[k - 1].conjugate() * bishops[k]).normalize();
            }
        }

        // Emit Cosserat rods, bend-twist joints, optional LRA, and optional angle limits.
        let mut lra_dist = 0.0_f32;
        for k in 0..segs {
            let v0 = v_start + k;
            let v1 = v_start + k + 1;
            let len = seg_lens[k];
            lra_dist += len;
            let w_eff = if k == 0 && elastic_root {
                weights[v1]
            } else {
                min_f32(weights[v0], weights[v1])
            };
            let rod_inv_mass = w_eff / (desc.material.inertia_multiplier * len * len);
            rods.push(RodStretchShear3d {
                vertices: [v0, v1],
                rest_length: unloaded_len[k],
                inv_mass: flush_subnormal_f32(rod_inv_mass),
                compliance: desc.material.stretch_compliance,
                bishop: bishops[k],
            });
            if k > 0 {
                let alpha_b = desc.material.bend_compliance_at(local_fracs[k]);
                rod_bends.push(RodBendTwist3d {
                    rods: [r_start + k - 1, r_start + k],
                    omega0: preload_omega0[k],
                    compliance: alpha_b,
                });
            }
            if desc.material.enable_lra && desc.pin_root {
                lra.push(crate::LraConstraint3d::new(v_start, v1, lra_dist * 1.002));
            }
            if let Some(max_ang) = desc.material.angle_limit {
                let parent = if k == 0 { v0 } else { v0 - 1 };
                angle_limits.push(AngleLimit3d::from_rest(
                    parent, v0, v1, &rest, max_ang, 0.0,
                )?);
            }
        }

        strand_metas.push(HairStrandMeta {
            vertex_start: v_start as u32,
            vertex_count: m as u32,
            rod_start: r_start as u32,
            rod_count: segs as u32,
            bend_start: b_start as u32,
            bend_count: segs.saturating_sub(1) as u32,
            global_pose_stiffness: desc.material.global_pose_stiffness,
            linear_damping_rate: desc.material.linear_damping_rate,
            angular_damping: desc.material.angular_damping,
            max_angular_velocity: desc.material.max_angular_velocity,
            root_bend_compliance: elastic_root
                .then(|| desc.material.bend_compliance_at(local_fracs[0])),
            root_target_bishop,
        });
    }

    let n = rest.len();
    let mut asset =
        SoftBodyAsset3d::try_new(rest, weights, radii, Vec::new(), Vec::new(), Vec::new())?;
    let mut wm = crate::VertexWeightMap3d::uniform(n);
    wm.drag = drag_map;
    wm.lift = lift_map;
    wm.damping = damp_map;
    wm.gravity_scale = grav_map;
    wm.world_transform_influence = wti_map;
    wm.collider_mask = mask_map;
    asset = asset.with_vertex_weight_map(wm)?;
    if !lra.is_empty() {
        asset = asset.with_lra_constraints(lra)?;
    }
    asset = asset.with_cosserat_rods(rods, rod_bends)?;
    if !angle_limits.is_empty() {
        asset = asset.with_angle_limits(angle_limits)?;
    }
    let mut rod_to_strand = vec![u32::MAX; asset.rods.len()];
    for (s_idx, meta) in strand_metas.iter().enumerate() {
        let start = meta.rod_start as usize;
        let end = (start + meta.rod_count as usize).min(rod_to_strand.len());
        rod_to_strand[start..end].fill(s_idx as u32);
    }
    if strands
        .iter()
        .any(|s| s.material.gravity_override.is_some())
    {
        asset.hair_gravity = strands
            .iter()
            .flat_map(|s| core::iter::repeat_n(s.material.gravity_override, s.positions.len()))
            .collect();
    }
    asset.hair_strands = strand_metas;
    asset.rod_to_strand = rod_to_strand;
    asset.strand_fractions = strand_fractions;
    Ok(asset)
}

/// Hamilton product of pure imaginary quaternion `(v.x, v.y, v.z, 0)` with `q`.
#[inline]
fn imag_mul_quat(v: Vec3, q: Quat) -> Quat {
    Quat::from_xyzw(
        v.x * q.w + v.y * q.z - v.z * q.y,
        v.y * q.w + v.z * q.x - v.x * q.z,
        v.z * q.w + v.x * q.y - v.y * q.x,
        -(v.x * q.x + v.y * q.y + v.z * q.z),
    )
}

/// Solves a single Cosserat rod stretch-shear constraint (Kugelstadt & Schoemer Eq. 37, XPBD).
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_one_stretch_shear(
    r_idx: usize,
    rod: &RodStretchShear3d,
    x: &mut [Vec3],
    w: &[f32],
    rod_rot: &mut [Quat],
    lambda_ss: &mut [Vec3],
    inv_hh: f32,
) {
    let [v0, v1] = rod.vertices;
    let w0 = w[v0];
    let w1 = w[v1];
    let w_rod = rod.inv_mass;
    let l = rod.rest_length;
    let alpha_tilde = rod.compliance * inv_hh;
    let denom = w0 + w1 + 4.0 * w_rod * l * l + alpha_tilde;
    if denom <= 1e-30 {
        return;
    }
    let q = rod_rot[r_idx];
    let d3 = q.rotate(Vec3::Z);
    let c = (x[v1] - x[v0]) - d3 * l;
    let dl = (-c - lambda_ss[r_idx] * alpha_tilde) * (1.0 / denom);
    lambda_ss[r_idx] += dl;

    if w0 > 0.0 {
        x[v0] = (x[v0] - dl * w0).flush_subnormal();
    }
    if w1 > 0.0 {
        x[v1] = (x[v1] + dl * w1).flush_subnormal();
    }
    if w_rod > 0.0 {
        // q * e3_bar = q * (0, 0, -1, 0) = (-qy, qx, -qw, qz)
        let q_e3_bar = Quat::from_xyzw(-q.y, q.x, -q.w, q.z);
        let dq = imag_mul_quat(dl, q_e3_bar);
        let s = 2.0 * w_rod * l;
        let next_q = Quat::from_xyzw(
            q.x - s * dq.x,
            q.y - s * dq.y,
            q.z - s * dq.z,
            q.w - s * dq.w,
        )
        .normalize();
        // Keep quaternion sign continuous across updates.
        rod_rot[r_idx] = if next_q.dot(q) < 0.0 { -next_q } else { next_q };
    }
}

/// Solves a single Cosserat rod bend-twist constraint (shortest-arc Lie-group XPBD).
#[inline]
fn solve_one_bend_twist(
    b_idx: usize,
    bt: &RodBendTwist3d,
    rods: &[RodStretchShear3d],
    rod_rot: &mut [Quat],
    lambda_bt: &mut [Vec3],
    inv_hh: f32,
) {
    let [r0, r1] = bt.rods;
    let w0 = rods[r0].inv_mass;
    let w1 = rods[r1].inv_mass;
    let alpha_tilde = bt.compliance * inv_hh;
    let denom = w0 + w1 + alpha_tilde;
    if denom <= 1e-30 || (w0 == 0.0 && w1 == 0.0) {
        return;
    }
    let q0 = rod_rot[r0];
    let q1 = rod_rot[r1];
    let omega = q0.conjugate() * q1;
    let mut q_err = bt.omega0.conjugate() * omega;
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    let c = Vec3::new(q_err.x, q_err.y, q_err.z);
    let dl = (-c - lambda_bt[b_idx] * alpha_tilde) * (1.0 / denom);
    lambda_bt[b_idx] += dl;

    if w0 > 0.0 {
        let d0_body = bt.omega0.rotate(dl);
        let dq0 = q0 * Quat::from_xyzw(d0_body.x, d0_body.y, d0_body.z, 0.0);
        let next0 = Quat::from_xyzw(
            q0.x - w0 * dq0.x,
            q0.y - w0 * dq0.y,
            q0.z - w0 * dq0.z,
            q0.w - w0 * dq0.w,
        )
        .normalize();
        rod_rot[r0] = if next0.dot(q0) < 0.0 { -next0 } else { next0 };
    }
    if w1 > 0.0 {
        let dq1 = q1 * Quat::from_xyzw(dl.x, dl.y, dl.z, 0.0);
        let next1 = Quat::from_xyzw(
            q1.x + w1 * dq1.x,
            q1.y + w1 * dq1.y,
            q1.z + w1 * dq1.z,
            q1.w + w1 * dq1.w,
        )
        .normalize();
        rod_rot[r1] = if next1.dot(q1) < 0.0 { -next1 } else { next1 };
    }
}

/// Solves a single elastic root bend-twist anchor tying `rod_rot[r0]` to fixed scalp frame `q_parent`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_root_bend_twist(
    s_idx: usize,
    r0: usize,
    q_parent: Quat,
    compliance: f32,
    rods: &[RodStretchShear3d],
    rod_rot: &mut [Quat],
    lambda_root_bt: &mut [Vec3],
    inv_hh: f32,
) {
    let w1 = rods[r0].inv_mass;
    let alpha_tilde = compliance * inv_hh;
    let denom = w1 + alpha_tilde;
    if denom <= 1e-30 || w1 <= 0.0 {
        return;
    }
    let q1 = rod_rot[r0];
    let mut q_err = q_parent.conjugate() * q1;
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    let c = Vec3::new(q_err.x, q_err.y, q_err.z);
    let dl = (-c - lambda_root_bt[s_idx] * alpha_tilde) * (1.0 / denom);
    lambda_root_bt[s_idx] += dl;

    let dq1 = q1 * Quat::from_xyzw(dl.x, dl.y, dl.z, 0.0);
    let next1 = Quat::from_xyzw(
        q1.x + w1 * dq1.x,
        q1.y + w1 * dq1.y,
        q1.z + w1 * dq1.z,
        q1.w + w1 * dq1.w,
    )
    .normalize();
    rod_rot[r0] = if next1.dot(q1) < 0.0 { -next1 } else { next1 };
}

/// Substep targets already expressed in simulation coordinates.
#[derive(Clone, Copy)]
pub(crate) struct HairPose<'a> {
    pub rotation: Quat,
    pub targets: Option<&'a [Vec3]>,
}

impl HairPose<'_> {
    pub fn point(self, i: usize) -> Option<Vec3> {
        self.targets.map(|targets| targets[i])
    }

    fn axis(self, a: usize, b: usize) -> Option<Vec3> {
        let dir = (self.point(b)? - self.point(a)?).normalize_or_zero();
        (dir != Vec3::ZERO).then_some(dir)
    }

    pub fn bishop(self, rod: &RodStretchShear3d, target: Quat) -> Quat {
        let rest = (self.rotation * target).normalize();
        let [a, b] = rod.vertices;
        let Some(axis) = self.axis(a, b) else {
            return rest;
        };
        // Transport the modeled tangent, preserving any authored preload offset.
        let base = (self.rotation * rod.bishop).normalize();
        (parallel_transport_bishop(base, axis) * base.conjugate() * rest).normalize()
    }
}

/// Solves Cosserat rod stretch-shear and bend-twist XPBD constraints deterministically.
///
/// For structured [`SoftBodyAsset3d::hair_strands`], uses true Pedersen SIGGRAPH 2022 per-strand
/// stitched traversal (`SS(k+1)` -> `SS(k)` -> `BT(k, k+1)`, matching Jolt `HairUpdateStrands.hlsl`)
/// plus optional elastic root bend-twist anchors so tension and curvature propagate cleanly down
/// hair chains with bit-exact scalar-equivalent results across all SIMD backends and worker counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_cosserat_rods(
    asset: &SoftBodyAsset3d,
    x: &mut [Vec3],
    w: &[f32],
    rod_rot: &mut [Quat],
    lambda_ss: &mut [Vec3],
    lambda_bt: &mut [Vec3],
    lambda_root_bt: &mut [Vec3],
    pose: HairPose<'_>,
    hh: f32,
) {
    let rods = &asset.rods;
    let bends = &asset.rod_bends;
    if rods.is_empty() || hh <= 1e-30 {
        return;
    }
    let inv_hh = 1.0 / hh;

    // Fast structured per-strand stitched path (Pedersen SIGGRAPH 2022 / Jolt HairUpdateStrands).
    if !asset.hair_strands.is_empty() {
        for (s_idx, meta) in asset.hair_strands.iter().enumerate() {
            let r_start = meta.rod_start as usize;
            let rod_count = meta.rod_count as usize;
            let b_start = meta.bend_start as usize;
            let bend_count = meta.bend_count as usize;
            if rod_count == 0 || r_start + rod_count > rods.len() {
                continue;
            }
            if pose.targets.is_some() && rods[r_start].inv_mass == 0.0 {
                rod_rot[r_start] = pose.bishop(&rods[r_start], rods[r_start].bishop);
            }
            if let Some(root_comp) = meta.root_bend_compliance
                && w[rods[r_start].vertices[0]] == 0.0
            {
                let q_parent = pose.bishop(&rods[r_start], meta.root_target_bishop);
                solve_root_bend_twist(
                    s_idx,
                    r_start,
                    q_parent,
                    root_comp,
                    rods,
                    rod_rot,
                    lambda_root_bt,
                    inv_hh,
                );
            }
            if rod_count == 1 {
                solve_one_stretch_shear(r_start, &rods[r_start], x, w, rod_rot, lambda_ss, inv_hh);
            } else {
                let pairs = (rod_count - 1).min(bend_count);
                for k in 0..pairs {
                    let r0 = r_start + k;
                    let r1 = r0 + 1;
                    let b_idx = b_start + k;
                    solve_one_stretch_shear(r1, &rods[r1], x, w, rod_rot, lambda_ss, inv_hh);
                    solve_one_stretch_shear(r0, &rods[r0], x, w, rod_rot, lambda_ss, inv_hh);
                    if b_idx < bends.len() {
                        solve_one_bend_twist(
                            b_idx,
                            &bends[b_idx],
                            rods,
                            rod_rot,
                            lambda_bt,
                            inv_hh,
                        );
                    }
                }
                // Trailing stretch-shear projection keeps segment lengths tight after final bend-twist.
                for k in 0..rod_count {
                    let r_idx = r_start + k;
                    solve_one_stretch_shear(r_idx, &rods[r_idx], x, w, rod_rot, lambda_ss, inv_hh);
                }
            }
        }
        return;
    }

    // Generic fallback for manually constructed arbitrary Cosserat rod graphs (`with_cosserat_rods`).
    for (r_idx, rod) in rods.iter().enumerate() {
        solve_one_stretch_shear(r_idx, rod, x, w, rod_rot, lambda_ss, inv_hh);
    }
    for (b_idx, bt) in bends.iter().enumerate() {
        solve_one_bend_twist(b_idx, bt, rods, rod_rot, lambda_bt, inv_hh);
    }
    for (r_idx, rod) in rods.iter().enumerate() {
        solve_one_stretch_shear(r_idx, rod, x, w, rod_rot, lambda_ss, inv_hh);
    }
}

/// Applies per-bone angular cone limits clamping child bone direction within `max_angle`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_angle_limits(
    limits: &[AngleLimit3d],
    mut lambda: Option<&mut [f32]>,
    x: &mut [Vec3],
    w: &[f32],
    pose: HairPose<'_>,
    hh: f32,
    contact: impl Fn(usize, Vec3) -> Option<(Vec3, f32)>,
) {
    if limits.is_empty() {
        return;
    }
    // A root-to-tip chain must carry a pivot correction to its next endpoint.
    // Otherwise each hard cone correction stretches the following segment.
    for _ in 0..2 {
        let mut pivot_moved = false;
        let mut carry: Option<(usize, Vec3)> = None;
        // Omitting multipliers requests a hard-only split position pass.
        for (index, lim) in limits.iter().enumerate() {
            let mut hard = 0.0;
            let l = if let Some(values) = lambda.as_deref_mut() {
                &mut values[index]
            } else {
                if lim.compliance > 0.0 {
                    carry = None;
                    continue;
                }
                &mut hard
            };
            let inherited = carry.take();
            let wc = w[lim.child];
            if wc <= 0.0 {
                continue;
            }
            let old = x[lim.child];
            if let Some((pivot, offset)) = inherited
                && pivot == lim.vertex
            {
                x[lim.child] = (old + offset).flush_subnormal();
                carry = Some((lim.child, offset));
            }
            let rest_axis = pose
                .axis(lim.vertex, lim.child)
                .unwrap_or_else(|| pose.rotation.rotate(lim.rest_axis).normalize_or_zero());
            let rest_parent_axis = pose.axis(lim.parent, lim.vertex).unwrap_or_else(|| {
                pose.rotation
                    .rotate(lim.rest_parent_axis)
                    .normalize_or_zero()
            });
            let ref_axis = if lim.parent == lim.vertex {
                rest_axis
            } else {
                let cur_parent = (x[lim.vertex] - x[lim.parent]).normalize_or_zero();
                if cur_parent == Vec3::ZERO {
                    rest_axis
                } else {
                    // Rotate rest_axis by minimal rotation from rest_parent_axis to cur_parent.
                    let cross = rest_parent_axis.cross(cur_parent);
                    let sin_a = cross.length();
                    let cos_a = clamp_f32(rest_parent_axis.dot(cur_parent), -1.0, 1.0);
                    if sin_a > 1e-6 {
                        let q = Quat::from_axis_angle(cross * (1.0 / sin_a), atan2(sin_a, cos_a));
                        q.rotate(rest_axis).normalize_or_zero()
                    } else if cos_a < 0.0 {
                        let axis = build_orthonormal_basis(rest_parent_axis).0;
                        axis * (2.0 * axis.dot(rest_axis)) - rest_axis
                    } else {
                        rest_axis
                    }
                }
            };
            if ref_axis == Vec3::ZERO {
                continue;
            }
            let edge = x[lim.child] - x[lim.vertex];
            let len = edge.length();
            if len <= 1e-8 {
                continue;
            }
            let dir = edge * (1.0 / len);
            let cross = ref_axis.cross(dir);
            let sin_t = cross.length();
            let cos_t = clamp_f32(ref_axis.dot(dir), -1.0, 1.0);
            let theta = atan2(sin_t, cos_t);
            let excess = theta - lim.max_angle;
            let w_ang = wc / (len * len);
            let alpha = lim.compliance / max_f32(hh, 1e-20);
            let next = max_f32(0.0, *l + (excess - alpha * *l) / (w_ang + alpha));
            let angle = (next - *l) * w_ang;
            *l = next;
            if angle == 0.0 {
                continue;
            }
            let rot_axis = if sin_t > 1e-6 {
                cross * (1.0 / sin_t)
            } else {
                build_orthonormal_basis(ref_axis).0
            };
            let q = Quat::from_axis_angle(rot_axis, -angle);
            let new_dir = q.rotate(dir).normalize_or_zero();
            x[lim.child] = (x[lim.vertex] + new_dir * len).flush_subnormal();
            // Split an incompatible contact correction between the two adjoining
            // segments. Moving the pivot rotates the parent axis towards the
            // cleared child rather than forcing the child back into the proxy.
            if let Some((normal, depth)) = contact(lim.child, x[lim.child])
                && lim.vertex != lim.parent
                && w[lim.vertex] > 0.0
            {
                let parent_dir = (x[lim.vertex] - x[lim.parent]).normalize_or_zero();
                let lateral = normal - parent_dir * parent_dir.dot(normal);
                // For equal adjacent lengths L, a transverse pivot shift s adds
                // s/L upstream and removes 2s/L here. Equating the two residuals
                // gives s = depth/3. Keep that conservative split for uneven rods.
                let lateral = if lateral.length_squared() < 1e-12 {
                    build_orthonormal_basis(parent_dir).0
                } else {
                    lateral
                };
                let arm = x[lim.vertex] - x[lim.parent];
                let pivot = x[lim.parent]
                    + (arm + lateral * (depth / 3.0)).normalize_or_zero() * arm.length();
                if contact(lim.vertex, pivot).is_none() {
                    pivot_moved |= pivot != x[lim.vertex];
                    x[lim.vertex] = pivot.flush_subnormal();
                }
            }
            // Carry only the cone rotation. Final clearance moves this child independently.
            carry = Some((lim.child, x[lim.child] - old));
        }
        if !pivot_moved {
            break;
        }
    }
}

/// Applies root-to-tip rest-pose global stiffness restoration to hair strands.
pub(crate) fn apply_hair_global_pose(
    asset: &SoftBodyAsset3d,
    rotations: &mut [Quat],
    x: &mut [Vec3],
    w: &[f32],
    pose: HairPose<'_>,
    h: f32,
) {
    if asset.hair_strands.is_empty() {
        return;
    }
    let dt_ratio = max_f32(1e-6, h * 60.0);
    for meta in &asset.hair_strands {
        if meta.global_pose_stiffness.min <= 0.0 && meta.global_pose_stiffness.max <= 0.0 {
            continue;
        }
        let start = meta.vertex_start as usize;
        let end = start + meta.vertex_count as usize;
        let goal = |i: usize| {
            pose.point(i)
                .unwrap_or_else(|| pose.rotation.rotate(asset.rest[i]))
        };
        let root_offset = x[start] - goal(start);
        for i in (start + 1)..end {
            if w[i] <= 0.0 {
                continue;
            }
            let frac = asset.strand_fractions.get(i).copied().unwrap_or(0.0);
            let k = meta
                .global_pose_stiffness
                .sample_step_dependent(frac, dt_ratio);
            if k <= 0.0 {
                continue;
            }
            let rest_p = goal(i) + root_offset;
            x[i] = x[i].lerp(rest_p, k).flush_subnormal();
            let r = meta.rod_start as usize + i - start - 1;
            let bishop = asset.rods[r].bishop;
            let target = pose.bishop(&asset.rods[r], bishop);
            rotations[r] = rotations[r].slerp(target, k);
        }
    }
}

/// Integrates Cosserat rod orientations by angular velocity with damping at the start of a substep.
pub(crate) fn integrate_rods(
    asset: &SoftBodyAsset3d,
    rod_rot: &mut [Quat],
    rod_ang_vel: &mut [Vec3],
    h: f32,
) {
    if rod_rot.is_empty() {
        return;
    }
    for r_idx in 0..rod_rot.len() {
        if asset.rods[r_idx].inv_mass <= 0.0 {
            rod_ang_vel[r_idx] = Vec3::ZERO;
            continue;
        }
        let ang_damp = strand_angular_damping(asset, r_idx);
        let damp = baryx_foundation::math::exp(-ang_damp * h);
        rod_ang_vel[r_idx] = (rod_ang_vel[r_idx] * damp).flush_subnormal();
        let q_old = rod_rot[r_idx];
        let q_new = q_old.integrate_angular_velocity(rod_ang_vel[r_idx], h);
        rod_rot[r_idx] = if q_new.dot(q_old) < 0.0 {
            -q_new
        } else {
            q_new
        };
    }
}

/// Derives Cosserat rod angular velocities from `(prev_rot -> curr_rot)` and clamps max speed.
pub(crate) fn derive_rod_angular_velocities(
    asset: &SoftBodyAsset3d,
    prev_rod_rot: &[Quat],
    rod_rot: &mut [Quat],
    rod_ang_vel: &mut [Vec3],
    h: f32,
) {
    if rod_rot.is_empty() || h <= 1e-20 {
        return;
    }
    let two_div_h = 2.0 / h;
    for r_idx in 0..rod_rot.len() {
        if asset.rods[r_idx].inv_mass <= 0.0 {
            rod_ang_vel[r_idx] = Vec3::ZERO;
            continue;
        }
        let mut q = rod_rot[r_idx].normalize();
        let q_prev = prev_rod_rot[r_idx];
        if q.dot(q_prev) < 0.0 {
            q = -q;
        }
        rod_rot[r_idx] = q;
        let dq = q * q_prev.conjugate();
        let mut omega = Vec3::new(dq.x, dq.y, dq.z) * two_div_h;
        let max_w = strand_max_angular_velocity(asset, r_idx);
        let w2 = omega.length_squared();
        if w2 > max_w * max_w && w2 > 1e-24 {
            omega = omega * (max_w / sqrt_f32(w2));
        }
        rod_ang_vel[r_idx] = omega.flush_subnormal();
    }
}

#[inline]
fn strand_angular_damping(asset: &SoftBodyAsset3d, rod_idx: usize) -> f32 {
    asset
        .rod_to_strand
        .get(rod_idx)
        .and_then(|&s| asset.hair_strands.get(s as usize))
        .map_or(2.0, |meta| meta.angular_damping)
}

#[inline]
fn strand_max_angular_velocity(asset: &SoftBodyAsset3d, rod_idx: usize) -> f32 {
    asset
        .rod_to_strand
        .get(rod_idx)
        .and_then(|&s| asset.hair_strands.get(s as usize))
        .map_or(50.0, |meta| meta.max_angular_velocity)
}

/// Checks if a single rod's world-transform influence should use its endpoints' weight map.
#[inline]
pub(crate) fn rod_world_influence(asset: &SoftBodyAsset3d, rod_idx: usize) -> f32 {
    let Some(wm) = &asset.weight_map else {
        return 1.0;
    };
    let [v0, v1] = asset.rods[rod_idx].vertices;
    0.5 * (wm.world_transform_influence[v0] + wm.world_transform_influence[v1])
}

/// Checks whether an angle-limit list matches an asset's particle count.
pub(crate) fn validate_angle_limits(limits: &[AngleLimit3d], n: usize) -> Result {
    for lim in limits {
        require(lim.parent < n && lim.vertex < n && lim.child < n && lim.vertex != lim.child)?;
        finite(
            lim.max_angle.is_finite()
                && lim.compliance.is_finite()
                && lim.rest_axis.is_finite()
                && lim.rest_parent_axis.is_finite(),
        )?;
        require(
            lim.max_angle > 0.0
                && lim.max_angle <= PI
                && lim.compliance >= 0.0
                && lim.rest_axis.length_squared() > 1e-6
                && lim.rest_parent_axis.length_squared() > 1e-6,
        )?;
    }
    Ok(())
}

/// Checks whether a Cosserat rod list is finite and matches `n` particles.
pub(crate) fn validate_rods(
    rods: &[RodStretchShear3d],
    bends: &[RodBendTwist3d],
    n: usize,
) -> Result {
    for r in rods {
        require(r.vertices[0] < n && r.vertices[1] < n && r.vertices[0] != r.vertices[1])?;
        finite(
            r.rest_length.is_finite()
                && r.inv_mass.is_finite()
                && r.compliance.is_finite()
                && r.bishop.is_finite(),
        )?;
        require(
            r.rest_length > 0.0
                && r.inv_mass >= 0.0
                && r.compliance >= 0.0
                && abs_f32(r.bishop.dot(r.bishop) - 1.0) < 1e-3,
        )?;
    }
    let rn = rods.len();
    for b in bends {
        require(b.rods[0] < rn && b.rods[1] < rn && b.rods[0] != b.rods[1])?;
        finite(b.compliance.is_finite() && b.omega0.is_finite())?;
        require(b.compliance >= 0.0 && abs_f32(b.omega0.dot(b.omega0) - 1.0) < 1e-3)?;
    }
    Ok(())
}
