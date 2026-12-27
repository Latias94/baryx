//! Deterministic cubic Hermite spline paths, arc-length parameterization, and path constraints.
use crate::body::{check, finite};
use alloc::{sync::Arc, vec::Vec};
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::IdPool,
    math::{
        DVec3, Quat, Vec3, abs_f32, abs_f64, clamp_f64, flush_subnormal_f32, max_f64, min_f64,
        sqrt_f32, sqrt_f64,
    },
};

const ARC_SUBDIVS: usize = 16;

// 4-point Gauss-Legendre abscissae and weights on [0, 1].
const GL4: [(f64, f64); 4] = [
    (0.06943184420297371, 0.17392742256872692),
    (0.33000947820757187, 0.3260725774312731),
    (0.6699905217924281, 0.3260725774312731),
    (0.9305681557970263, 0.17392742256872692),
];

/// Generational handle to an immutable spline path registered in [`crate::World3dCore`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct PathId {
    /// Dense slot index.
    pub index: u32,
    /// Odd generation for live handles; even for retired/null handles.
    pub generation: u32,
}

impl PathId {
    /// Null sentinel handle.
    pub const NULL: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    /// Constructs a handle from raw `(index, generation)` fields.
    #[inline]
    pub const fn from_raw(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Packs `(index, generation)` into a canonical `u64`.
    #[inline]
    pub const fn raw(self) -> u64 {
        ((self.index as u64) << 32) | (self.generation as u64)
    }

    /// Returns `true` for null/uninitialized handles.
    #[inline]
    pub const fn is_null(self) -> bool {
        self.generation == 0
    }
}

/// Control point of a [`PathConstraintPathHermite3d`] cubic Hermite spline.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PathHermitePoint3d {
    /// Position in path-local coordinates.
    pub position: Vec3,
    /// Derivative tangent vector along increasing path fraction (need not be unit length).
    pub tangent: Vec3,
    /// Reference up/normal vector orthogonalized against the curve tangent.
    pub normal: Vec3,
}

impl PathHermitePoint3d {
    /// Constructs a Hermite spline control point.
    #[inline]
    pub const fn new(position: Vec3, tangent: Vec3, normal: Vec3) -> Self {
        Self {
            position,
            tangent,
            normal,
        }
    }
}

/// Evaluated orthonormal Frenet/rail frame at a fraction along a [`PathConstraintPathHermite3d`].
///
/// The basis `(tangent, normal, binormal)` is right-handed with `tangent × normal = binormal`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PathSample3d {
    /// Point on the spline in path-local space.
    pub position: Vec3,
    /// Unit tangent vector (`+X` of path frame) pointing along increasing fraction.
    pub tangent: Vec3,
    /// Unit normal vector (`+Y` of path frame) orthogonal to `tangent`.
    pub normal: Vec3,
    /// Unit binormal vector (`+Z` of path frame, `tangent × normal`).
    pub binormal: Vec3,
}

impl PathSample3d {
    /// Returns the canonical unit quaternion whose columns are `(tangent, normal, binormal)`.
    pub fn rotation(self) -> Quat {
        orthonormal_basis_to_quat(self.tangent, self.normal, self.binormal)
    }
}

/// How [`PathConstraint3d`] constrains the orientation of body B relative to the path frame.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum PathRotationMode3d {
    /// Leave body B's rotation unconstrained.
    #[default]
    Free = 0,
    /// Align body B's joint-frame X axis with the path tangent (free roll around tangent).
    Tangent = 1,
    /// Align body B's joint-frame Y axis with the path normal (free yaw around normal).
    Normal = 2,
    /// Fully lock body B's joint frame `(X, Y, Z)` to the path `(tangent, normal, binormal)` frame.
    FullyConstrained = 3,
}

impl PathRotationMode3d {
    /// Checked conversion from a wire discriminant byte.
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Free),
            1 => Some(Self::Tangent),
            2 => Some(Self::Normal),
            3 => Some(Self::FullyConstrained),
            _ => None,
        }
    }
}

/// Along-path motor mode for [`PathConstraint3d`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PathMotor3d {
    /// Velocity servo driving body B along the path tangent at `target_speed` (m/s).
    Velocity {
        /// Desired tangential linear speed along increasing path fraction (m/s).
        target_speed: f32,
        /// Maximum motor force magnitude in newtons (`>= 0.0`).
        max_force: f32,
    },
    /// Soft-spring position servo driving body B toward `target_fraction`.
    Position {
        /// Desired path fraction in `[0, max_fraction]`.
        target_fraction: f32,
        /// Natural spring frequency in Hz (`> 0.0`).
        frequency: f32,
        /// Damping ratio (`>= 0.0`).
        damping_ratio: f32,
        /// Maximum motor force magnitude in newtons (`>= 0.0`).
        max_force: f32,
    },
}

/// Copyable descriptor stored in [`crate::JointKind3d::Path`].
///
/// The immutable Hermite spline asset lives in [`crate::World3dCore`]'s CoW path registry under
/// [`Self::path_id`], keeping [`crate::JointKind3d`] `Copy` and snapshot capture O(1) zero-alloc.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PathConstraint3d {
    /// Registered [`PathConstraintPathHermite3d`] handle in the owning world.
    pub path_id: PathId,
    /// Rotational alignment between body B's joint frame and the path frame.
    pub rotation_mode: PathRotationMode3d,
    /// Optional path-fraction limit interval `(min_t, max_t)`.
    /// Open paths also enforce `[0.0, max_fraction]` automatically when `None`.
    pub limits: Option<(f32, f32)>,
    /// Optional along-path velocity or position motor.
    pub motor: Option<PathMotor3d>,
    /// Optional passive tangential Coulomb friction force in newtons (`>= 0.0`).
    pub max_friction_force: f32,
}

impl PathConstraint3d {
    /// Constructs a free-rotating path constraint with no motor or friction.
    #[inline]
    pub const fn new(path_id: PathId) -> Self {
        Self {
            path_id,
            rotation_mode: PathRotationMode3d::Free,
            limits: None,
            motor: None,
            max_friction_force: 0.0,
        }
    }

    /// Sets the rotation alignment mode.
    #[inline]
    pub const fn with_rotation_mode(mut self, mode: PathRotationMode3d) -> Self {
        self.rotation_mode = mode;
        self
    }

    /// Sets optional path-fraction limits `(min_t, max_t)`.
    #[inline]
    pub const fn with_limits(mut self, min_t: f32, max_t: f32) -> Self {
        self.limits = Some((min_t, max_t));
        self
    }

    /// Attaches an along-path velocity or position motor.
    #[inline]
    pub const fn with_motor(mut self, motor: PathMotor3d) -> Self {
        self.motor = Some(motor);
        self
    }

    /// Sets passive along-path friction force in newtons (`>= 0.0`).
    #[inline]
    pub const fn with_friction(mut self, max_friction_force: f32) -> Self {
        self.max_friction_force = max_friction_force;
        self
    }

    pub(crate) fn validate_basic(&mut self) -> Result<(), PhysicsError> {
        check(!self.path_id.is_null())?;
        finite(self.max_friction_force.is_finite())?;
        check(self.max_friction_force >= 0.0)?;
        self.max_friction_force = flush_subnormal_f32(self.max_friction_force);
        if let Some((lo, hi)) = self.limits {
            finite(lo.is_finite() && hi.is_finite())?;
            check(lo >= 0.0 && lo <= hi)?;
            self.limits = Some((flush_subnormal_f32(lo), flush_subnormal_f32(hi)));
        }
        if let Some(m) = &mut self.motor {
            match m {
                PathMotor3d::Velocity {
                    target_speed,
                    max_force,
                } => {
                    finite(target_speed.is_finite() && max_force.is_finite())?;
                    check(*max_force >= 0.0)?;
                    *target_speed = flush_subnormal_f32(*target_speed);
                    *max_force = flush_subnormal_f32(*max_force);
                }
                PathMotor3d::Position {
                    target_fraction,
                    frequency,
                    damping_ratio,
                    max_force,
                } => {
                    finite(
                        target_fraction.is_finite()
                            && frequency.is_finite()
                            && damping_ratio.is_finite()
                            && max_force.is_finite(),
                    )?;
                    check(*frequency > 0.0 && *damping_ratio >= 0.0 && *max_force >= 0.0)?;
                    *target_fraction = flush_subnormal_f32(*target_fraction);
                    *frequency = flush_subnormal_f32(*frequency);
                    *damping_ratio = flush_subnormal_f32(*damping_ratio);
                    *max_force = flush_subnormal_f32(*max_force);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn validate_against_path(
        &mut self,
        path: &PathConstraintPathHermite3d,
    ) -> Result<(), PhysicsError> {
        let max_t = path.max_fraction();
        if path.is_loop() && self.limits == Some((0., max_t)) {
            self.limits = None;
        }
        if let Some((lo, hi)) = self.limits {
            check(lo >= 0.0 && hi <= max_t && lo <= hi)?;
        }
        if let Some(PathMotor3d::Position {
            target_fraction, ..
        }) = self.motor
            && !path.is_loop()
        {
            check(target_fraction >= 0.0 && target_fraction <= max_t)?;
        }
        Ok(())
    }
}

/// Immutable cubic Hermite spline path with deterministic arc-length parameterization and
/// closest-point projection.
#[derive(Clone, Debug, PartialEq)]
pub struct PathConstraintPathHermite3d {
    points: Vec<PathHermitePoint3d>,
    is_loop: bool,
    /// Cumulative arc-length table with `segment_count * ARC_SUBDIVS + 1` entries.
    arc_table: Vec<f64>,
    total_length: f64,
}

impl PathConstraintPathHermite3d {
    /// Builds a validated Hermite spline path and precomputes its arc-length table.
    ///
    /// Requires at least 2 control points with finite positions, non-zero tangents, and
    /// non-collinear normals. For `is_loop == true`, the final segment automatically connects
    /// `points[n - 1]` back to `points[0]`, so the first and last positions must be distinct.
    pub fn try_new(
        mut points: Vec<PathHermitePoint3d>,
        is_loop: bool,
    ) -> Result<Self, PhysicsError> {
        if points.len() < 2 {
            return Err(PhysicsError::InvalidParameter);
        }
        if points.len() > 65_536 {
            return Err(PhysicsError::CapacityExceeded);
        }
        for pt in &mut points {
            finite(pt.position.is_finite() && pt.tangent.is_finite() && pt.normal.is_finite())?;
            let t_sq = pt.tangent.length_squared();
            let n_sq = pt.normal.length_squared();
            check(t_sq > 1.0e-12 && t_sq.is_finite() && n_sq > 1.0e-12 && n_sq.is_finite())?;
            let n_unit = pt.normal.normalize_or_zero();
            let t_unit = pt.tangent.normalize_or_zero();
            let b_sq = t_unit.cross(n_unit).length_squared();
            check(b_sq > 1.0e-12 && b_sq.is_finite())?;
            pt.position = pt.position.flush_subnormal();
            pt.tangent = pt.tangent.flush_subnormal();
            pt.normal = n_unit.flush_subnormal();
        }
        Self::finish_validated(points, is_loop)
    }

    /// Persistence-only constructor used by `BARYXWLD` decode.
    ///
    /// Validates already-canonicalized positions, tangents, and unit normals without re-normalizing
    /// normals so persisted paths round-trip with 0-ULP drift.
    pub(crate) fn from_persisted_points(
        points: Vec<PathHermitePoint3d>,
        is_loop: bool,
    ) -> Result<Self, PhysicsError> {
        if points.len() < 2 {
            return Err(PhysicsError::InvalidParameter);
        }
        if points.len() > 65_536 {
            return Err(PhysicsError::CapacityExceeded);
        }
        for pt in &points {
            finite(pt.position.is_finite() && pt.tangent.is_finite() && pt.normal.is_finite())?;
            check(
                pt.position == pt.position.flush_subnormal()
                    && pt.tangent == pt.tangent.flush_subnormal()
                    && pt.normal == pt.normal.flush_subnormal(),
            )?;
            let t_sq = pt.tangent.length_squared();
            let n_sq = pt.normal.length_squared();
            check(
                t_sq > 1.0e-12
                    && t_sq.is_finite()
                    && n_sq.is_finite()
                    && abs_f32(n_sq - 1.0) <= 1.0e-3,
            )?;
            let t_unit = pt.tangent.normalize_or_zero();
            let b_sq = t_unit.cross(pt.normal).length_squared();
            check(b_sq > 1.0e-12 && b_sq.is_finite())?;
        }
        Self::finish_validated(points, is_loop)
    }

    fn finish_validated(
        points: Vec<PathHermitePoint3d>,
        is_loop: bool,
    ) -> Result<Self, PhysicsError> {
        if is_loop {
            let first = points[0].position;
            let last = points[points.len() - 1].position;
            check((first - last).length_squared() > 1.0e-12)?;
        }

        let seg_count = if is_loop {
            points.len()
        } else {
            points.len() - 1
        };
        let mut arc_table = Vec::new();
        arc_table
            .try_reserve(seg_count * ARC_SUBDIVS + 1)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        arc_table.push(0.0);
        let mut acc = 0.0_f64;
        for seg in 0..seg_count {
            let p0 = points[seg];
            let p1 = points[(seg + 1) % points.len()];
            if !regular_frame(p0, p1) {
                return Err(PhysicsError::DegenerateShape);
            }
            let seg_start = acc;
            for sub in 0..ARC_SUBDIVS {
                let t0 = sub as f64 / ARC_SUBDIVS as f64;
                let t1 = (sub + 1) as f64 / ARC_SUBDIVS as f64;
                let sub_len = integrate_segment_arc_length(p0, p1, t0, t1);
                finite(sub_len.is_finite())?;
                acc += sub_len;
                arc_table.push(acc);
            }
            if acc - seg_start <= 1.0e-9 {
                return Err(PhysicsError::DegenerateShape);
            }
        }
        finite(acc.is_finite() && (acc as f32).is_finite())?;
        Ok(Self {
            points,
            is_loop,
            arc_table,
            total_length: acc,
        })
    }

    /// Control points of this spline.
    #[inline]
    pub fn points(&self) -> &[PathHermitePoint3d] {
        &self.points
    }

    /// Whether the spline closes from the last control point back to the first.
    #[inline]
    pub fn is_loop(&self) -> bool {
        self.is_loop
    }

    /// Number of cubic Hermite segments (`points.len()` if looping, else `points.len() - 1`).
    #[inline]
    pub fn segment_count(&self) -> usize {
        if self.is_loop {
            self.points.len()
        } else {
            self.points.len() - 1
        }
    }

    /// Maximum path fraction (`segment_count() as f32`).
    #[inline]
    pub fn max_fraction(&self) -> f32 {
        self.segment_count() as f32
    }

    /// Total arc length of the spline in metres.
    #[inline]
    pub fn total_length(&self) -> f32 {
        flush_subnormal_f32(self.total_length as f32)
    }

    /// Wraps (if looping) or clamps (if open) an arbitrary fraction into `[0, max_fraction]`.
    pub fn normalize_fraction(&self, fraction: f32) -> f32 {
        let max_t = self.segment_count() as f64;
        let f = f64::from(fraction);
        if !f.is_finite() {
            return 0.0;
        }
        let out = if self.is_loop {
            wrap_f64(f, max_t)
        } else {
            clamp_f64(f, 0.0, max_t)
        };
        flush_subnormal_f32(out as f32)
    }

    fn index_and_t(&self, fraction: f64) -> (usize, f64) {
        let n = self.points.len();
        let segs = self.segment_count();
        if self.is_loop {
            let w = wrap_f64(fraction, segs as f64);
            let idx = (w as usize).min(segs - 1);
            (idx, clamp_f64(w - idx as f64, 0.0, 1.0))
        } else if fraction <= 0.0 {
            (0, 0.0)
        } else if fraction >= segs as f64 {
            (n - 2, 1.0)
        } else {
            let idx = (fraction as usize).min(n - 2);
            (idx, clamp_f64(fraction - idx as f64, 0.0, 1.0))
        }
    }

    fn evaluate_frame_f64(&self, fraction: f64) -> (DVec3, DVec3, DVec3, DVec3) {
        let (idx, t) = self.index_and_t(fraction);
        let p0 = self.points[idx];
        let p1 = self.points[(idx + 1) % self.points.len()];
        let (pos, raw_tan) = hermite_pos_tan(p0, p1, t);
        let tan_len = sqrt_f64(raw_tan.length_squared());
        let t_d = if tan_len > 1.0e-12 {
            raw_tan / tan_len
        } else {
            let p0t = dvec(p0.tangent);
            let l = sqrt_f64(p0t.length_squared());
            if l > 1.0e-12 {
                p0t / l
            } else {
                DVec3::new(1.0, 0.0, 0.0)
            }
        };
        let n0 = dvec(p0.normal);
        let n1 = dvec(p1.normal);
        let n_interp = n0 * (1.0 - t) + n1 * t;
        let raw_bi = t_d.cross(n_interp);
        let bi_len = sqrt_f64(raw_bi.length_squared());
        let binormal_d = if bi_len > 1.0e-12 {
            raw_bi / bi_len
        } else {
            let fallback = if abs_f64(t_d.x) < 0.9 {
                DVec3::new(1.0, 0.0, 0.0)
            } else {
                DVec3::new(0.0, 0.0, 1.0)
            };
            let alt = t_d.cross(fallback);
            alt / sqrt_f64(alt.length_squared())
        };
        let normal_d = binormal_d.cross(t_d);
        let normal_len = sqrt_f64(normal_d.length_squared());
        let normal_d = if normal_len > 1.0e-12 {
            normal_d / normal_len
        } else {
            DVec3::new(0.0, 1.0, 0.0)
        };
        (pos, t_d, normal_d, binormal_d)
    }

    /// Evaluates position, unit tangent, unit normal, and unit binormal at `fraction`.
    pub fn evaluate(&self, fraction: f32) -> PathSample3d {
        let (pos, t_d, normal_d, binormal_d) = self.evaluate_frame_f64(f64::from(fraction));
        PathSample3d {
            position: pos.sub_to_f32(DVec3::ZERO).flush_subnormal(),
            tangent: t_d.sub_to_f32(DVec3::ZERO).flush_subnormal(),
            normal: normal_d.sub_to_f32(DVec3::ZERO).flush_subnormal(),
            binormal: binormal_d.sub_to_f32(DVec3::ZERO).flush_subnormal(),
        }
    }

    /// Evaluates the path frame Darboux angular velocity per unit arc length (rad/m) in
    /// path-local coordinates at `fraction`, such that `q(s + ds) ≈ exp(darboux * ds) * q(s)`.
    pub fn darboux_rate(&self, fraction: f32) -> Vec3 {
        if self.total_length <= 1.0e-9 || !fraction.is_finite() {
            return Vec3::ZERO;
        }
        let s = self.arc_length_at_fraction_f64(f64::from(fraction));
        let ds = clamp_f64(self.total_length * 1.0e-4, 1.0e-5, 1.0e-2);
        let (s0, s1, span) = if self.is_loop {
            (
                wrap_f64(s - ds, self.total_length),
                wrap_f64(s + ds, self.total_length),
                2.0 * ds,
            )
        } else {
            let lo = max_f64(0.0, s - ds);
            let hi = min_f64(self.total_length, s + ds);
            (lo, hi, hi - lo)
        };
        if span <= 1.0e-12 {
            return Vec3::ZERO;
        }
        let (_, t0, n0, b0) = self.evaluate_frame_f64(self.fraction_at_arc_length_f64(s0));
        let (_, t1, n1, b1) = self.evaluate_frame_f64(self.fraction_at_arc_length_f64(s1));
        // Relative left-rotation matrix dR = R1 * R0^T where R = [t, n, b].
        let r00 = t1.x * t0.x + n1.x * n0.x + b1.x * b0.x;
        let r11 = t1.y * t0.y + n1.y * n0.y + b1.y * b0.y;
        let r22 = t1.z * t0.z + n1.z * n0.z + b1.z * b0.z;
        let r21 = t1.z * t0.y + n1.z * n0.y + b1.z * b0.y;
        let r12 = t1.y * t0.z + n1.y * n0.z + b1.y * b0.z;
        let r02 = t1.x * t0.z + n1.x * n0.z + b1.x * b0.z;
        let r20 = t1.z * t0.x + n1.z * n0.x + b1.z * b0.x;
        let r10 = t1.y * t0.x + n1.y * n0.x + b1.y * b0.x;
        let r01 = t1.x * t0.y + n1.x * n0.y + b1.x * b0.y;
        let v = DVec3::new(r21 - r12, r02 - r20, r10 - r01);
        let v_len = sqrt_f64(v.length_squared());
        if v_len < 1.0e-6 && r00 + r11 + r22 < 0. {
            // At pi the skew part vanishes. The largest column of R+I
            // retains the rotation axis and the skew part fixes its sign.
            let mut axis = if r00 >= r11 && r00 >= r22 {
                DVec3::new(1. + r00, r10, r20)
            } else if r11 >= r22 {
                DVec3::new(r01, 1. + r11, r21)
            } else {
                DVec3::new(r02, r12, 1. + r22)
            };
            if axis.dot(v) < 0. {
                axis = -axis;
            }
            return (axis * (core::f64::consts::PI / (axis.length() * span)))
                .sub_to_f32(DVec3::ZERO);
        }
        if v_len <= 1.0e-15 {
            return Vec3::ZERO;
        }
        let sin_t = clamp_f64(0.5 * v_len, 0.0, 1.0);
        let cos_t = clamp_f64(0.5 * (r00 + r11 + r22 - 1.0), -1.0, 1.0);
        let theta = atan2_pos_f64(sin_t, cos_t);
        let omega = v * (theta / (v_len * span));
        omega.sub_to_f32(DVec3::ZERO).flush_subnormal()
    }

    pub(crate) fn arc_length_at_fraction_f64(&self, f: f64) -> f64 {
        let segs = self.segment_count();
        let max_t = segs as f64;
        if !f.is_finite() {
            return 0.0;
        }
        let clamped = if self.is_loop {
            wrap_f64(f, max_t)
        } else {
            if f <= 0.0 {
                return 0.0;
            }
            if f >= max_t {
                return self.total_length;
            }
            f
        };
        let idx = (clamped as usize).min(segs - 1);
        let t = clamp_f64(clamped - idx as f64, 0.0, 1.0);
        let scaled = t * ARC_SUBDIVS as f64;
        let sub = (scaled as usize).min(ARC_SUBDIVS - 1);
        let table_idx = idx * ARC_SUBDIVS + sub;
        let t0 = sub as f64 / ARC_SUBDIVS as f64;
        let p0 = self.points[idx];
        let p1 = self.points[(idx + 1) % self.points.len()];
        self.arc_table[table_idx] + integrate_segment_arc_length(p0, p1, t0, t)
    }

    /// Maps a validated limit bound `f in [0, max_fraction]` to non-wrapping arc length in
    /// `[0, total_length]` so `hi_f == max_fraction` maps to `total_length` (never `0.0`).
    pub(crate) fn limit_arc_length_f64(&self, limit_f: f32) -> f64 {
        let max_t = self.segment_count() as f64;
        let f = f64::from(limit_f);
        if !f.is_finite() || f <= 0.0 {
            0.0
        } else if f >= max_t {
            self.total_length
        } else {
            self.arc_length_at_fraction_f64(f)
        }
    }

    /// Classifies `cur_s` against arc-length limits `[lo_s, hi_s]` (with `0 <= lo_s <= hi_s <= L`).
    ///
    /// On closed loops, outside-arc positions are classified by shortest signed cyclic arc
    /// distance to `lo_s` vs `hi_s`, ensuring solver limits and sleep classification agree.
    pub(crate) fn classify_limit_arc(&self, cur_s_raw: f64, lo_f: f32, hi_f: f32) -> LimitArcClass {
        let lo_s = self.limit_arc_length_f64(lo_f);
        let hi_s = self.limit_arc_length_f64(hi_f);
        if lo_f == hi_f {
            let mut err = cur_s_raw - lo_s;
            if self.is_loop && self.total_length > 0.0 {
                err = wrap_signed_f64(err, self.total_length);
            }
            return LimitArcClass::Locked(err as f32);
        }
        if !self.is_loop || self.total_length <= 0.0 {
            let lower = cur_s_raw - lo_s;
            let upper = cur_s_raw - hi_s;
            if lower < 0.0 {
                LimitArcClass::Below(lower as f32)
            } else if upper > 0.0 {
                LimitArcClass::Above(upper as f32)
            } else {
                LimitArcClass::Inside {
                    dist_lo: lower as f32,
                    dist_hi: (-upper) as f32,
                }
            }
        } else {
            let total = self.total_length;
            let s = wrap_f64(cur_s_raw, total);
            if s >= lo_s && s <= hi_s {
                LimitArcClass::Inside {
                    dist_lo: (s - lo_s) as f32,
                    dist_hi: (hi_s - s) as f32,
                }
            } else {
                // `s` is strictly in the forbidden complement arc of length `total - (hi_s - lo_s)`.
                // Distance moving forward (+t) to `lo_s` vs backward (-t) to `hi_s`:
                let d_lo = wrap_f64(lo_s - s, total);
                let d_hi = wrap_f64(s - hi_s, total);
                if d_lo <= d_hi {
                    LimitArcClass::Below((-d_lo) as f32)
                } else {
                    LimitArcClass::Above(d_hi as f32)
                }
            }
        }
    }

    /// Computes cumulative arc length in metres from fraction `0.0` to `fraction`.
    pub fn arc_length_at_fraction(&self, fraction: f32) -> f32 {
        flush_subnormal_f32(self.arc_length_at_fraction_f64(f64::from(fraction)) as f32)
    }

    fn fraction_at_arc_length_f64(&self, s_raw: f64) -> f64 {
        if !s_raw.is_finite() || self.total_length <= 0.0 {
            return 0.0;
        }
        let s = if self.is_loop {
            wrap_f64(s_raw, self.total_length)
        } else {
            if s_raw <= 0.0 {
                return 0.0;
            }
            if s_raw >= self.total_length {
                return self.segment_count() as f64;
            }
            s_raw
        };
        let hi = self.arc_table.partition_point(|&v| v < s);
        if hi == 0 {
            return 0.0;
        }
        if hi >= self.arc_table.len() {
            return if self.is_loop {
                0.0
            } else {
                self.segment_count() as f64
            };
        }
        let lo = hi - 1;
        let s0 = self.arc_table[lo];
        let s1 = self.arc_table[hi];
        let seg = lo / ARC_SUBDIVS;
        let sub = lo % ARC_SUBDIVS;
        let t0 = sub as f64 / ARC_SUBDIVS as f64;
        let t1 = (sub + 1) as f64 / ARC_SUBDIVS as f64;
        let p0 = self.points[seg];
        let p1 = self.points[(seg + 1) % self.points.len()];
        let mut t = if s1 > s0 {
            t0 + (t1 - t0) * ((s - s0) / (s1 - s0))
        } else {
            t0
        };
        // Refine with 4 safeguarded Newton steps on arc length inside [t0, t1].
        for _ in 0..4 {
            let cur_s = s0 + integrate_segment_arc_length(p0, p1, t0, t);
            let err = cur_s - s;
            if abs_f64(err) <= 1.0e-10 * max_f64(1.0, self.total_length) {
                break;
            }
            let (_, tan) = hermite_pos_tan(p0, p1, t);
            let speed = sqrt_f64(tan.length_squared());
            if speed <= 1.0e-12 {
                break;
            }
            t = clamp_f64(t - err / speed, t0, t1);
        }
        seg as f64 + t
    }

    /// Computes the path fraction corresponding to arc length `arc_length` in metres.
    pub fn fraction_at_arc_length(&self, arc_length: f32) -> f32 {
        flush_subnormal_f32(self.fraction_at_arc_length_f64(f64::from(arc_length)) as f32)
    }

    /// Shortest signed arc-length displacement from `target_fraction` to `current_fraction`
    /// (`current - target`, wrapped to `[-L/2, +L/2]` on loops).
    pub fn signed_arc_delta(&self, current_fraction: f32, target_fraction: f32) -> f32 {
        let s_cur = self.arc_length_at_fraction_f64(f64::from(current_fraction));
        let s_tgt = self.arc_length_at_fraction_f64(f64::from(target_fraction));
        let mut diff = s_cur - s_tgt;
        if self.is_loop && self.total_length > 0.0 {
            diff = wrap_signed_f64(diff, self.total_length);
        }
        flush_subnormal_f32(diff as f32)
    }

    /// Projects `position` (in path-local coordinates) onto the closest point of the spline,
    /// returning its path fraction in `[0, max_fraction]`.
    ///
    /// Uses Bézier convex-hull AABB culling, exact Rolle-theorem degree-5 stationary-point
    /// isolation (guaranteed to find paired extrema within narrow intervals), and safeguarded
    /// Newton-Raphson + golden-section polishing in `f64` with zero heap allocations. Near-exact
    /// distance ties prefer proximity to `fraction_hint`.
    pub fn closest_point(&self, position: Vec3, fraction_hint: f32) -> f32 {
        if !position.is_finite() {
            return self.normalize_fraction(fraction_hint);
        }
        let query = dvec(position);
        let n = self.points.len();
        let segs = self.segment_count();
        let hint = f64::from(self.normalize_fraction(fraction_hint));
        let max_t = segs as f64;
        let hint_dist = |cand: f64| -> f64 {
            let mut d = abs_f64(cand - hint);
            if self.is_loop && d > 0.5 * max_t {
                d = max_t - d;
            }
            d
        };

        let mut best_t = 0.0_f64;
        let mut best_d2 = f64::INFINITY;
        let consider = |best_t: &mut f64, best_d2: &mut f64, cand_t: f64, d2: f64| {
            if !d2.is_finite() {
                return;
            }
            if !best_d2.is_finite() {
                *best_d2 = d2;
                *best_t = cand_t;
                return;
            }
            let tie_tol = 1.0e-10 * max_f64(1.0, *best_d2);
            if d2 + tie_tol < *best_d2
                || (abs_f64(d2 - *best_d2) <= tie_tol && hint_dist(cand_t) < hint_dist(*best_t))
            {
                *best_d2 = d2;
                *best_t = cand_t;
            }
        };

        // Seed tight upper bound at hint and all control points so Bézier AABB culling is sharp.
        {
            let (h_idx, h_t) = self.index_and_t(hint);
            let (hp, _) = hermite_pos_tan(self.points[h_idx], self.points[(h_idx + 1) % n], h_t);
            consider(
                &mut best_t,
                &mut best_d2,
                hint,
                (hp - query).length_squared(),
            );
            for (seg, &p0) in self.points.iter().enumerate().take(segs) {
                consider(
                    &mut best_t,
                    &mut best_d2,
                    seg as f64,
                    (dvec(p0.position) - query).length_squared(),
                );
            }
            if !self.is_loop {
                let last = self.points[n - 1];
                consider(
                    &mut best_t,
                    &mut best_d2,
                    segs as f64,
                    (dvec(last.position) - query).length_squared(),
                );
            }
        }

        for seg in 0..segs {
            let p0 = self.points[seg];
            let p1 = self.points[(seg + 1) % n];

            // Exact cubic Bézier convex-hull AABB lower-bound cull in query-relative f64 coords.
            let a = dvec(p0.position) - query;
            let m0 = dvec(p0.tangent);
            let b = dvec(p1.position) - query;
            let m1 = dvec(p1.tangent);
            let c1 = a + m0 * (1.0 / 3.0);
            let c2 = b - m1 * (1.0 / 3.0);
            let lo_x = min_f64(min_f64(a.x, c1.x), min_f64(c2.x, b.x));
            let hi_x = max_f64(max_f64(a.x, c1.x), max_f64(c2.x, b.x));
            let lo_y = min_f64(min_f64(a.y, c1.y), min_f64(c2.y, b.y));
            let hi_y = max_f64(max_f64(a.y, c1.y), max_f64(c2.y, b.y));
            let lo_z = min_f64(min_f64(a.z, c1.z), min_f64(c2.z, b.z));
            let hi_z = max_f64(max_f64(a.z, c1.z), max_f64(c2.z, b.z));
            let dx = max_f64(0.0, max_f64(lo_x, -hi_x));
            let dy = max_f64(0.0, max_f64(lo_y, -hi_y));
            let dz = max_f64(0.0, max_f64(lo_z, -hi_z));
            let lb_d2 = dx * dx + dy * dy + dz * dz;
            let cull_tol = 1.0e-9 * max_f64(1.0, best_d2);
            if lb_d2 > best_d2 + cull_tol {
                continue;
            }

            // Degree-5 polynomial g(t) = (p(t) - q) · p'(t) = sum_{k=0..=5} c_k t^k.
            // By Rolle's theorem, lifting real roots from quadratic g''' -> g'' -> g' -> g
            // isolates EVERY stationary point of ||p(t) - q||^2 on [0, 1] regardless of how
            // closely paired extrema lie.
            let r0 = a;
            let r1 = m0;
            let r2 = a * -3.0 + m0 * -2.0 + b * 3.0 - m1;
            let r3 = a * 2.0 + m0 + b * -2.0 + m1;
            let coeffs = [
                r0.dot(r1),
                r1.dot(r1) + 2.0 * r0.dot(r2),
                3.0 * (r1.dot(r2) + r0.dot(r3)),
                2.0 * r2.dot(r2) + 4.0 * r1.dot(r3),
                5.0 * r2.dot(r3),
                3.0 * r3.dot(r3),
            ];
            let (crit_pts, crit_len) = isolate_degree5_monotone_intervals(coeffs);
            for w in 0..crit_len.saturating_sub(1) {
                let t_lo = crit_pts[w];
                let t_hi = crit_pts[w + 1];
                let (p_lo, tan_lo) = hermite_pos_tan(p0, p1, t_lo);
                let (p_hi, tan_hi) = hermite_pos_tan(p0, p1, t_hi);
                let rel_lo = p_lo - query;
                let rel_hi = p_hi - query;
                consider(
                    &mut best_t,
                    &mut best_d2,
                    seg as f64 + t_lo,
                    rel_lo.length_squared(),
                );
                consider(
                    &mut best_t,
                    &mut best_d2,
                    seg as f64 + t_hi,
                    rel_hi.length_squared(),
                );
                let ddt_lo = rel_lo.dot(tan_lo);
                let ddt_hi = rel_hi.dot(tan_hi);
                if (ddt_lo <= 0.0 && ddt_hi >= 0.0) || (ddt_lo >= 0.0 && ddt_hi <= 0.0) {
                    let (t_ref, d2_ref) =
                        refine_closest_on_interval(p0, p1, query, t_lo, t_hi, ddt_lo);
                    consider(&mut best_t, &mut best_d2, seg as f64 + t_ref, d2_ref);
                } else {
                    // Also check golden-section minimum in case of near-degenerate ill-conditioned
                    // stationary points inside this monotone bracket.
                    let (t_gs, d2_gs) = golden_section_min(p0, p1, query, t_lo, t_hi);
                    consider(&mut best_t, &mut best_d2, seg as f64 + t_gs, d2_gs);
                }
            }

            // Belt-and-suspenders 32-interval scan + sign-change refinement for extreme numerical
            // cancellation where monomial derivative roots lose precision.
            const DENSE: usize = 32;
            let mut prev_t = 0.0_f64;
            let (p_start, tan_start) = hermite_pos_tan(p0, p1, 0.0);
            let mut prev_ddt = (p_start - query).dot(tan_start);
            for k in 1..=DENSE {
                let cur_t = k as f64 / DENSE as f64;
                let (cur_p, cur_tan) = hermite_pos_tan(p0, p1, cur_t);
                let cur_rel = cur_p - query;
                let cur_ddt = cur_rel.dot(cur_tan);
                consider(
                    &mut best_t,
                    &mut best_d2,
                    seg as f64 + cur_t,
                    cur_rel.length_squared(),
                );
                if (prev_ddt <= 0.0 && cur_ddt >= 0.0) || (prev_ddt >= 0.0 && cur_ddt <= 0.0) {
                    let (t_ref, d2_ref) =
                        refine_closest_on_interval(p0, p1, query, prev_t, cur_t, prev_ddt);
                    consider(&mut best_t, &mut best_d2, seg as f64 + t_ref, d2_ref);
                }
                prev_t = cur_t;
                prev_ddt = cur_ddt;
            }
        }
        self.normalize_fraction(best_t as f32)
    }

    pub(crate) fn hash_canonical(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u32(u32::from(self.is_loop));
        h.push_u64(self.points.len() as u64);
        for pt in &self.points {
            h.push_vec3(pt.position)?;
            h.push_vec3(pt.tangent)?;
            h.push_vec3(pt.normal)?;
        }
        Ok(())
    }
}

/// Classification of a position along a path relative to arc-length limits.
#[derive(Copy, Clone, Debug)]
pub(crate) enum LimitArcClass {
    /// Equal lower and upper bounds (`lo_f == hi_f`); signed error relative to target.
    Locked(f32),
    /// Strictly inside `[lo_s, hi_s]` with nonnegative distances to lower and upper bounds.
    Inside { dist_lo: f32, dist_hi: f32 },
    /// Outside and closer to lower bound (`error < 0.0`).
    Below(f32),
    /// Outside and closer to upper bound (`error > 0.0`).
    Above(f32),
}

#[inline]
fn wrap_f64(val: f64, period: f64) -> f64 {
    let mut w = val % period;
    if w < 0.0 {
        w += period;
    }
    if w >= period {
        w = 0.0;
    }
    w
}

#[inline]
fn wrap_signed_f64(diff: f64, period: f64) -> f64 {
    let w = wrap_f64(diff, period);
    let half = 0.5 * period;
    if w > half { w - period } else { w }
}

/// Deterministic `f64` `atan2(sin_t, cos_t)` for `sin_t >= 0` in `[0, pi]` (no libm).
fn atan2_pos_f64(sin_t: f64, cos_t: f64) -> f64 {
    fn atan_unit(x: f64) -> f64 {
        if x <= core::f64::consts::SQRT_2 - 1.0 {
            let x2 = x * x;
            let mut tail = 0.0_f64;
            for i in (1..=20).rev() {
                tail = 1.0 / (2 * i + 1) as f64 - x2 * tail;
            }
            x - x * x2 * tail
        } else {
            let z = (1.0 - x) / (1.0 + x);
            let z2 = z * z;
            let mut tail = 0.0_f64;
            for i in (1..=20).rev() {
                tail = 1.0 / (2 * i + 1) as f64 - z2 * tail;
            }
            core::f64::consts::FRAC_PI_4 - (z - z * z2 * tail)
        }
    }
    if cos_t > -1.0 + 1.0e-15 {
        let t = sin_t / (1.0 + cos_t);
        if t <= 1.0 {
            2.0 * atan_unit(t)
        } else {
            core::f64::consts::PI - 2.0 * atan_unit(1.0 / t)
        }
    } else {
        core::f64::consts::PI
    }
}

/// Evaluates polynomial `p(t) = sum_k c[k] t^k` via Horner's method.
#[inline]
fn eval_poly(c: &[f64], t: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &coef in c.iter().rev() {
        acc = acc * t + coef;
    }
    acc
}

/// Given a monotone polynomial on `[lo, hi]` with opposite endpoint signs, bisects its unique root.
fn bisect_poly_root(c: &[f64], mut lo: f64, mut hi: f64, f_lo: f64) -> f64 {
    let lo_neg = f_lo < 0.0;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let f = eval_poly(c, mid);
        if f == 0.0 {
            return mid;
        }
        if (f < 0.0) == lo_neg {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Isolates all monotone sub-intervals of a degree-5 polynomial `g(t)` on `[0, 1]` by lifting
/// real roots from `g'''` (quadratic) -> `g''` -> `g'`. Returns sorted endpoints `[0, r1, ..., 1]`.
fn isolate_degree5_monotone_intervals(c: [f64; 6]) -> ([f64; 6], usize) {
    // g'(t) = c1 + 2 c2 t + 3 c3 t^2 + 4 c4 t^3 + 5 c5 t^4
    let d1 = [c[1], 2.0 * c[2], 3.0 * c[3], 4.0 * c[4], 5.0 * c[5]];
    // g''(t) = 2 c2 + 6 c3 t + 12 c4 t^2 + 20 c5 t^3
    let d2 = [2.0 * c[2], 6.0 * c[3], 12.0 * c[4], 20.0 * c[5]];
    // g'''(t) = 6 c3 + 24 c4 t + 60 c5 t^2
    let qa = 60.0 * c[5];
    let qb = 24.0 * c[4];
    let qc = 6.0 * c[3];

    let mut pts = [0.0_f64; 6];
    let mut len = 0usize;
    pts[len] = 0.0;
    len += 1;
    // Closed-form real roots of quadratic g'''(t) inside (0, 1).
    let mut r3 = [0.0_f64; 2];
    let mut n3 = 0usize;
    if abs_f64(qa) > 1.0e-18 {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc >= 0.0 {
            let sd = sqrt_f64(disc);
            let q = -0.5 * (qb + if qb >= 0.0 { sd } else { -sd });
            let cand0 = q / qa;
            if cand0 > 0.0 && cand0 < 1.0 {
                r3[n3] = cand0;
                n3 += 1;
            }
            if abs_f64(q) > 1.0e-18 {
                let cand1 = qc / q;
                if cand1 > 0.0 && cand1 < 1.0 {
                    r3[n3] = cand1;
                    n3 += 1;
                }
            }
        }
    } else if abs_f64(qb) > 1.0e-18 {
        let cand = -qc / qb;
        if cand > 0.0 && cand < 1.0 {
            r3[n3] = cand;
            n3 += 1;
        }
    }
    if n3 == 2 && r3[0] > r3[1] {
        r3.swap(0, 1);
    }
    for &r in &r3[..n3] {
        if r > pts[len - 1] + 1.0e-12 {
            pts[len] = r;
            len += 1;
        }
    }
    pts[len] = 1.0;
    len += 1;

    // Lift roots from monotone brackets of `d2` (g''), then `d1` (g').
    let lift = |poly: &[f64], prev_pts: &[f64; 6], prev_len: usize| -> ([f64; 6], usize) {
        let mut next = [0.0_f64; 6];
        let mut n_next = 0usize;
        next[n_next] = 0.0;
        n_next += 1;
        for w in 0..prev_len - 1 {
            let a = prev_pts[w];
            let b = prev_pts[w + 1];
            let fa = eval_poly(poly, a);
            let fb = eval_poly(poly, b);
            if (fa <= 0.0 && fb >= 0.0) || (fa >= 0.0 && fb <= 0.0) {
                let root = bisect_poly_root(poly, a, b, fa);
                if root > next[n_next - 1] + 1.0e-12 && root < 1.0 - 1.0e-12 && n_next < 5 {
                    next[n_next] = root;
                    n_next += 1;
                }
            }
        }
        next[n_next] = 1.0;
        n_next += 1;
        (next, n_next)
    };

    let (pts2, len2) = lift(&d2, &pts, len);
    lift(&d1, &pts2, len2)
}

/// Deterministic golden-section minimization of `||p(t) - query||^2` on `[lo, hi]`.
fn golden_section_min(
    p0: PathHermitePoint3d,
    p1: PathHermitePoint3d,
    query: DVec3,
    mut a: f64,
    mut b: f64,
) -> (f64, f64) {
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut c = b - (b - a) * INV_PHI;
    let mut d = a + (b - a) * INV_PHI;
    let mut fc = (hermite_pos_tan(p0, p1, c).0 - query).length_squared();
    let mut fd = (hermite_pos_tan(p0, p1, d).0 - query).length_squared();
    for _ in 0..28 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - (b - a) * INV_PHI;
            fc = (hermite_pos_tan(p0, p1, c).0 - query).length_squared();
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + (b - a) * INV_PHI;
            fd = (hermite_pos_tan(p0, p1, d).0 - query).length_squared();
        }
    }
    let mid = 0.5 * (a + b);
    let fm = (hermite_pos_tan(p0, p1, mid).0 - query).length_squared();
    if fc <= fm && fc <= fd {
        (c, fc)
    } else if fd <= fm {
        (d, fd)
    } else {
        (mid, fm)
    }
}

#[inline]
fn dvec(v: Vec3) -> DVec3 {
    DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z))
}

#[inline]
// p'(t) cross n(t) is cubic. Any singular frame must be a root of
// its largest component. Check stationary points too for touching roots.
fn regular_frame(a: PathHermitePoint3d, b: PathHermitePoint3d) -> bool {
    let u = dvec(a.tangent);
    let v = dvec(b.tangent);
    let delta = dvec(b.position) - dvec(a.position);
    let n = dvec(a.normal);
    let dn = dvec(b.normal) - n;
    let l = delta * 6. - u * 4. - v * 2.;
    let q = (u + v) * 3. - delta * 6.;
    let coeff = [
        u.cross(n),
        u.cross(dn) + l.cross(n),
        l.cross(dn) + q.cross(n),
        q.cross(dn),
    ];
    let mut c = [0.; 6];
    let mut peak = 0.;
    for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
        let component = coeff.map(|v| v.dot(axis));
        let scale = component.iter().map(|&x| abs_f64(x)).fold(0., max_f64);
        if scale > peak {
            peak = scale;
            c[..4].copy_from_slice(&component);
        }
    }
    if peak == 0. {
        return false;
    }
    let c = c.map(|x| x / peak);
    let (points, len) = isolate_degree5_monotone_intervals(c);
    let valid = |t: f64| {
        let tangent = u + (l + q * t) * t;
        let length = tangent.length();
        length > 1e-12 && tangent.cross(n + dn * t).length() > max_f64(length * 1e-12, peak * 1e-14)
    };
    for w in points[..len].windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let fl = eval_poly(&c, lo);
        if !valid(lo)
            || !valid(hi)
            || (fl * eval_poly(&c, hi) < 0. && !valid(bisect_poly_root(&c, lo, hi, fl)))
        {
            return false;
        }
    }
    true
}

fn hermite_pos_tan(p0: PathHermitePoint3d, p1: PathHermitePoint3d, t: f64) -> (DVec3, DVec3) {
    let t2 = t * t;
    let t3 = t * t2;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    let dh00 = 6.0 * (t2 - t);
    let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
    let dh01 = -dh00;
    let dh11 = 3.0 * t2 - 2.0 * t;

    let a = dvec(p0.position);
    let m0 = dvec(p0.tangent);
    let b = dvec(p1.position);
    let m1 = dvec(p1.tangent);

    let pos = a * h00 + m0 * h10 + b * h01 + m1 * h11;
    let tan = a * dh00 + m0 * dh10 + b * dh01 + m1 * dh11;
    (pos, tan)
}

#[inline]
fn hermite_second_deriv(p0: PathHermitePoint3d, p1: PathHermitePoint3d, t: f64) -> DVec3 {
    let d2h00 = 12.0 * t - 6.0;
    let d2h10 = 6.0 * t - 4.0;
    let d2h01 = -d2h00;
    let d2h11 = 6.0 * t - 2.0;
    dvec(p0.position) * d2h00
        + dvec(p0.tangent) * d2h10
        + dvec(p1.position) * d2h01
        + dvec(p1.tangent) * d2h11
}

fn integrate_segment_arc_length(
    p0: PathHermitePoint3d,
    p1: PathHermitePoint3d,
    t0: f64,
    t1: f64,
) -> f64 {
    let dt = t1 - t0;
    if dt <= 0.0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for &(u, w) in &GL4 {
        let t = t0 + dt * u;
        let (_, tan) = hermite_pos_tan(p0, p1, t);
        sum += w * sqrt_f64(tan.length_squared());
    }
    sum * dt
}

fn refine_closest_on_interval(
    p0: PathHermitePoint3d,
    p1: PathHermitePoint3d,
    query: DVec3,
    t_lo_in: f64,
    t_hi_in: f64,
    ddt_lo: f64,
) -> (f64, f64) {
    let mut lo = t_lo_in;
    let mut hi = t_hi_in;
    let lo_neg = ddt_lo < 0.0;
    // 4 bisection steps shrink the interval by 16x before Newton-Raphson.
    for _ in 0..4 {
        let mid = 0.5 * (lo + hi);
        let (pos, tan) = hermite_pos_tan(p0, p1, mid);
        let ddt = (pos - query).dot(tan);
        if abs_f64(ddt) < 1.0e-12 {
            return (mid, (pos - query).length_squared());
        }
        if (ddt < 0.0) == lo_neg {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut t = 0.5 * (lo + hi);
    let interval = hi - lo;
    let mut best_t = t;
    let (init_p, _) = hermite_pos_tan(p0, p1, t);
    let mut best_d2 = (init_p - query).length_squared();
    for _ in 0..10 {
        let (pos, tan) = hermite_pos_tan(p0, p1, t);
        let rel = pos - query;
        let d2 = rel.length_squared();
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t;
        }
        let ddt = rel.dot(tan);
        let d2p = hermite_second_deriv(p0, p1, t);
        let d2dt = tan.length_squared() + rel.dot(d2p);
        if abs_f64(d2dt) <= 1.0e-14 {
            break;
        }
        let delta = clamp_f64(-ddt / d2dt, -interval, interval);
        let next_t = clamp_f64(t + delta, t_lo_in, t_hi_in);
        if abs_f64(next_t - t) < 1.0e-9 {
            t = next_t;
            let (fp, _) = hermite_pos_tan(p0, p1, t);
            let fd2 = (fp - query).length_squared();
            if fd2 < best_d2 {
                best_d2 = fd2;
                best_t = t;
            }
            break;
        }
        t = next_t;
    }
    (best_t, best_d2)
}

/// Deterministic Shepperd conversion of a right-handed orthonormal basis `(x, y, z)` to a unit `Quat`.
fn orthonormal_basis_to_quat(x: Vec3, y: Vec3, z: Vec3) -> Quat {
    let (m00, m01, m02) = (x.x, y.x, z.x);
    let (m10, m11, m12) = (x.y, y.y, z.y);
    let (m20, m21, m22) = (x.z, y.z, z.z);
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = sqrt_f32(trace + 1.0) * 2.0;
        let inv = 1.0 / s;
        Quat::from_xyzw(
            (m21 - m12) * inv,
            (m02 - m20) * inv,
            (m10 - m01) * inv,
            0.25 * s,
        )
    } else if m00 > m11 && m00 > m22 {
        let s = sqrt_f32(1.0 + m00 - m11 - m22) * 2.0;
        let inv = 1.0 / s;
        Quat::from_xyzw(
            0.25 * s,
            (m01 + m10) * inv,
            (m02 + m20) * inv,
            (m21 - m12) * inv,
        )
    } else if m11 > m22 {
        let s = sqrt_f32(1.0 + m11 - m00 - m22) * 2.0;
        let inv = 1.0 / s;
        Quat::from_xyzw(
            (m01 + m10) * inv,
            0.25 * s,
            (m12 + m21) * inv,
            (m02 - m20) * inv,
        )
    } else {
        let s = sqrt_f32(1.0 + m22 - m00 - m11) * 2.0;
        let inv = 1.0 / s;
        Quat::from_xyzw(
            (m02 + m20) * inv,
            (m12 + m21) * inv,
            0.25 * s,
            (m10 - m01) * inv,
        )
    };
    let q = q.normalize().canonical_hemisphere();
    if abs_f32(q.dot(q) - 1.0) < 0.01 && q.is_finite() {
        q
    } else {
        Quat::IDENTITY
    }
}

/// CoW-friendly immutable-handle registry of Hermite spline paths inside [`crate::World3dCore`].
#[derive(Clone, Default)]
pub(crate) struct PathRegistry {
    pub(crate) ids: IdPool,
    pub(crate) entries: Vec<Option<Arc<PathConstraintPathHermite3d>>>,
}

impl PathRegistry {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.ids.epoch() == 0 && self.entries.is_empty()
    }

    pub(crate) fn register(
        &mut self,
        path: Arc<PathConstraintPathHermite3d>,
    ) -> Result<PathId, PhysicsError> {
        let (index, generation) = self.ids.try_alloc()?;
        let i = index as usize;
        if i >= self.entries.len() {
            self.entries
                .try_reserve(i + 1 - self.entries.len())
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.entries.resize(i + 1, None);
        }
        self.entries[i] = Some(path);
        Ok(PathId::from_raw(index, generation))
    }

    pub(crate) fn unregister(&mut self, id: PathId) -> Result<(), PhysicsError> {
        if !self.ids.is_valid(id.index, id.generation) {
            return Err(PhysicsError::InvalidHandle);
        }
        self.ids.free(id.index, id.generation);
        if let Some(slot) = self.entries.get_mut(id.index as usize) {
            *slot = None;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn get(&self, id: PathId) -> Option<&Arc<PathConstraintPathHermite3d>> {
        if !self.ids.is_valid(id.index, id.generation) {
            return None;
        }
        self.entries.get(id.index as usize)?.as_ref()
    }

    pub(crate) fn hash_canonical(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        if self.is_empty() {
            return Ok(());
        }
        h.push_u32(u32::from_le_bytes(*b"PATH"));
        h.push_u64(self.ids.epoch());
        h.push_u64(self.ids.high_water_mark() as u64);
        for &g in self.ids.generations() {
            h.push_u32(g);
        }
        h.push_u64(self.entries.len() as u64);
        for slot in &self.entries {
            h.push_u32(u32::from(slot.is_some()));
            if let Some(path) = slot {
                path.hash_canonical(h)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use core::f32::consts::TAU;

    #[test]
    fn circular_hermite_loop_arc_length_and_closest_point() {
        let r = 4.0_f32;
        // Standard 4-point cubic Hermite approximation of a circle of radius r (kappa = 4/3 (sqrt(2)-1) * 3).
        let k = 4.0 * (sqrt_f32(2.0) - 1.0) * r;
        let pts = vec![
            PathHermitePoint3d::new(Vec3::new(r, 0.0, 0.0), Vec3::new(0.0, 0.0, k), Vec3::Y),
            PathHermitePoint3d::new(Vec3::new(0.0, 0.0, r), Vec3::new(-k, 0.0, 0.0), Vec3::Y),
            PathHermitePoint3d::new(Vec3::new(-r, 0.0, 0.0), Vec3::new(0.0, 0.0, -k), Vec3::Y),
            PathHermitePoint3d::new(Vec3::new(0.0, 0.0, -r), Vec3::new(k, 0.0, 0.0), Vec3::Y),
        ];
        let path = PathConstraintPathHermite3d::try_new(pts, true).unwrap();
        assert_eq!(path.max_fraction(), 4.0);
        // Perimeter matches 2*pi*r within 0.05%.
        let expected_len = TAU * r;
        assert!(abs_f32(path.total_length() - expected_len) / expected_len < 5.0e-4);

        // Arc-length roundtrip across all 4 quadrants.
        for i in 0..16 {
            let f = i as f32 * 0.25;
            let s = path.arc_length_at_fraction(f);
            let f_back = path.fraction_at_arc_length(s);
            let diff = abs_f32(f - f_back);
            assert!(
                diff < 1.0e-4 || abs_f32(diff - 4.0) < 1.0e-4,
                "{f} -> {s} -> {f_back}"
            );
        }

        // Closest point on an exterior radial probe recovers exact spline point
        // even when fraction_hint is fixed at 0.0.
        for i in 0..32 {
            let f = i as f32 * (4.0 / 32.0);
            let sample = path.evaluate(f);
            let probe = sample.position + sample.binormal * 0.75 + sample.normal * 0.25;
            for hint in [f, 0.0] {
                let found = path.closest_point(probe, hint);
                let hit = path.evaluate(found);
                assert!((hit.position - sample.position).length() < 1.0e-3);
            }
        }
    }
}
