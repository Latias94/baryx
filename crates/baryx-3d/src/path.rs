//! Deterministic cubic Hermite spline paths, arc-length parameterization, and path constraints.
use crate::body::{check, finite};
use alloc::{sync::Arc, vec::Vec};
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::IdPool,
    math::{
        DVec3, Quat, Vec3, abs_f32, abs_f64, clamp_f64, flush_subnormal_f32, max_f64, sqrt_f32,
        sqrt_f64,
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
        &self,
        path: &PathConstraintPathHermite3d,
    ) -> Result<(), PhysicsError> {
        let max_t = path.max_fraction();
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
            let mut w = f - floor_f64(f / max_t) * max_t;
            if w < 0.0 {
                w += max_t;
            }
            if w >= max_t {
                w = 0.0;
            }
            w
        } else {
            clamp_f64(f, 0.0, max_t)
        };
        flush_subnormal_f32(out as f32)
    }

    fn index_and_t(&self, fraction: f64) -> (usize, f64) {
        let n = self.points.len();
        let segs = self.segment_count();
        if self.is_loop {
            let max_t = segs as f64;
            let mut w = fraction - floor_f64(fraction / max_t) * max_t;
            if w < 0.0 {
                w += max_t;
            }
            if w >= max_t {
                w = 0.0;
            }
            let idx = (floor_f64(w) as usize).min(segs - 1);
            (idx, clamp_f64(w - idx as f64, 0.0, 1.0))
        } else if fraction <= 0.0 {
            (0, 0.0)
        } else if fraction >= segs as f64 {
            (n - 2, 1.0)
        } else {
            let idx = (floor_f64(fraction) as usize).min(n - 2);
            (idx, clamp_f64(fraction - idx as f64, 0.0, 1.0))
        }
    }

    /// Evaluates position, unit tangent, unit normal, and unit binormal at `fraction`.
    pub fn evaluate(&self, fraction: f32) -> PathSample3d {
        let (idx, t) = self.index_and_t(f64::from(fraction));
        let p0 = self.points[idx];
        let p1 = self.points[(idx + 1) % self.points.len()];
        let (pos, raw_tan) = hermite_pos_tan(p0, p1, t);
        let tan_len = sqrt_f64(raw_tan.length_squared());
        let tangent = if tan_len > 1.0e-12 {
            (raw_tan / tan_len)
                .sub_to_f32(DVec3::ZERO)
                .flush_subnormal()
        } else {
            p0.tangent.normalize_or_zero().flush_subnormal()
        };
        let n0 = dvec(p0.normal);
        let n1 = dvec(p1.normal);
        let n_interp = n0 * (1.0 - t) + n1 * t;
        let t_d = dvec(tangent);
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
        let normal = if normal_len > 1.0e-12 {
            (normal_d / normal_len)
                .sub_to_f32(DVec3::ZERO)
                .flush_subnormal()
        } else {
            Vec3::Y
        };
        let binormal = binormal_d.sub_to_f32(DVec3::ZERO).flush_subnormal();
        PathSample3d {
            position: pos.sub_to_f32(DVec3::ZERO).flush_subnormal(),
            tangent,
            normal,
            binormal,
        }
    }

    /// Computes cumulative arc length in metres from fraction `0.0` to `fraction`.
    pub fn arc_length_at_fraction(&self, fraction: f32) -> f32 {
        let segs = self.segment_count();
        let max_t = segs as f64;
        let f = f64::from(fraction);
        if !f.is_finite() {
            return 0.0;
        }
        let clamped = if self.is_loop {
            let mut w = f - floor_f64(f / max_t) * max_t;
            if w < 0.0 {
                w += max_t;
            }
            if w >= max_t {
                w = 0.0;
            }
            w
        } else {
            if f <= 0.0 {
                return 0.0;
            }
            if f >= max_t {
                return self.total_length();
            }
            f
        };
        let idx = (floor_f64(clamped) as usize).min(segs - 1);
        let t = clamp_f64(clamped - idx as f64, 0.0, 1.0);
        let scaled = t * ARC_SUBDIVS as f64;
        let sub = (floor_f64(scaled) as usize).min(ARC_SUBDIVS - 1);
        let table_idx = idx * ARC_SUBDIVS + sub;
        let t0 = sub as f64 / ARC_SUBDIVS as f64;
        let p0 = self.points[idx];
        let p1 = self.points[(idx + 1) % self.points.len()];
        let s = self.arc_table[table_idx] + integrate_segment_arc_length(p0, p1, t0, t);
        flush_subnormal_f32(s as f32)
    }

    /// Computes the path fraction corresponding to arc length `arc_length` in metres.
    pub fn fraction_at_arc_length(&self, arc_length: f32) -> f32 {
        let s_raw = f64::from(arc_length);
        if !s_raw.is_finite() || self.total_length <= 0.0 {
            return 0.0;
        }
        let s = if self.is_loop {
            let mut w = s_raw - floor_f64(s_raw / self.total_length) * self.total_length;
            if w < 0.0 {
                w += self.total_length;
            }
            if w >= self.total_length {
                w = 0.0;
            }
            w
        } else {
            if s_raw <= 0.0 {
                return 0.0;
            }
            if s_raw >= self.total_length {
                return self.max_fraction();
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
                self.max_fraction()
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
        flush_subnormal_f32((seg as f64 + t) as f32)
    }

    /// Shortest signed arc-length displacement from `target_fraction` to `current_fraction`
    /// (`current - target`, wrapped to `[-L/2, +L/2]` on loops).
    pub fn signed_arc_delta(&self, current_fraction: f32, target_fraction: f32) -> f32 {
        let s_cur = f64::from(self.arc_length_at_fraction(current_fraction));
        let s_tgt = f64::from(self.arc_length_at_fraction(target_fraction));
        let mut diff = s_cur - s_tgt;
        if self.is_loop && self.total_length > 0.0 {
            let half = 0.5 * self.total_length;
            if diff > half {
                diff -= self.total_length;
            } else if diff < -half {
                diff += self.total_length;
            }
        }
        flush_subnormal_f32(diff as f32)
    }

    /// Projects `position` (in path-local coordinates) onto the closest point of the spline,
    /// returning its path fraction in `[0, max_fraction]`.
    ///
    /// Uses deterministic multi-sample seeding plus bisection and safeguarded Newton-Raphson in
    /// `f64` with zero heap allocations. Near-exact distance ties prefer proximity to
    /// `fraction_hint`.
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
        let mut consider = |cand_t: f64, d2: f64| {
            if !best_d2.is_finite() {
                best_d2 = d2;
                best_t = cand_t;
                return;
            }
            let tie_tol = 1.0e-10 * max_f64(1.0, best_d2);
            if d2 + tie_tol < best_d2
                || (abs_f64(d2 - best_d2) <= tie_tol && hint_dist(cand_t) < hint_dist(best_t))
            {
                best_d2 = d2;
                best_t = cand_t;
            }
        };

        const COARSE: usize = 8;
        for seg in 0..segs {
            let p0 = self.points[seg];
            let p1 = self.points[(seg + 1) % n];
            let p0_rel = PathHermitePoint3d {
                position: p0.position,
                ..p0
            };
            let eval_rel = |t: f64| -> (DVec3, DVec3) {
                let (pos, tan) = hermite_pos_tan(p0_rel, p1, t);
                (pos - query, tan)
            };
            // Check segment endpoints and 8 uniform intervals for sign changes + local minima.
            let mut prev_t = 0.0_f64;
            let (prev_p, prev_tan) = eval_rel(0.0);
            let mut prev_ddt = prev_p.dot(prev_tan);
            consider(seg as f64, prev_p.length_squared());
            for k in 1..=COARSE {
                let cur_t = k as f64 / COARSE as f64;
                let (cur_p, cur_tan) = eval_rel(cur_t);
                let cur_ddt = cur_p.dot(cur_tan);
                consider(seg as f64 + cur_t, cur_p.length_squared());

                // Refine any bracket containing a derivative sign change (or near-minimum).
                let bracketed =
                    (prev_ddt <= 0.0 && cur_ddt >= 0.0) || (prev_ddt >= 0.0 && cur_ddt <= 0.0);
                if bracketed {
                    let (t_ref, d2_ref) =
                        refine_closest_on_interval(p0, p1, query, prev_t, cur_t, prev_ddt);
                    consider(seg as f64 + t_ref, d2_ref);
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

#[inline]
fn floor_f64(x: f64) -> f64 {
    let i = x as i64 as f64;
    if x < i { i - 1.0 } else { i }
}

#[inline]
fn dvec(v: Vec3) -> DVec3 {
    DVec3::new(f64::from(v.x), f64::from(v.y), f64::from(v.z))
}

#[inline]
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
