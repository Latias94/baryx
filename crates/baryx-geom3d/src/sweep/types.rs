use crate::{FeatureId3d, Manifold3d, precision::wide, valid_tf, world};
use baryx_foundation::math::{DVec3, Transform3, Vec3, flush_subnormal_f32};
use core::cmp::Ordering;

/// Outcome at the returned fraction. Separated misses return None.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShapeCastStatus {
    /// First contact during motion or approaching at time zero.
    Hit,
    /// Already penetrating at the start.
    InitialOverlap,
    /// Starting in contact and moving away.
    Separating,
    /// Stationary touching pair.
    ZeroMotion,
    /// Last conservative sample, not a confirmed impact.
    IterationCap,
}
/// World-space witnesses for a cast. A positive separation indicates a gap.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeCastHit3d {
    /// Fraction of the full motion, rounded down from the sampled time.
    pub fraction: f32,
    /// Advancement time before narrowing the public fraction.
    pub precise_fraction: f64,
    /// Query and target witnesses before narrowing relative to the cast origin.
    pub precise_witnesses: [DVec3; 2],
    /// Moving shape surface point.
    pub witness_query: Vec3,
    /// Target surface point.
    pub witness_target: Vec3,
    /// Unit direction from target toward query.
    pub contact_normal: Vec3,
    /// Oriented geometric normal after seam filtering.
    pub surface_normal: Vec3,
    /// Signed distance along the contact normal.
    pub separation: f32,
    // Only linear casts can extrapolate a supporting witness to a later fraction.
    pub(super) translation: Option<Vec3>,
    /// Caller-assigned stable target identity for cross-body collection. Defaults to zero.
    /// Set this to a unique ID per target before calling the collector's add methods.
    pub target_id: u64,
    /// Stable target primitive ID.
    pub subshape: u32,
    /// Persistent narrowphase feature key.
    pub feature: FeatureId3d,
    /// Impact or termination reason.
    pub status: ShapeCastStatus,
    /// True for a reverse-side surface hit.
    pub back_face: bool,
}
impl ShapeCastHit3d {
    /// Converts a predictive or penetrating manifold point to a stationary sample
    /// for the moving-body seam collector. A is the query and B is the target.
    pub fn from_manifold(
        m: &Manifold3d,
        index: usize,
        query: Transform3,
        target: Transform3,
        subshape: u32,
    ) -> Option<Self> {
        let p = m.points().get(index)?;
        let n = (-m.normal).normalize_or_zero().flush_subnormal();
        let x = world(query, p.local_anchor_a);
        let y = world(target, p.local_anchor_b);
        if !valid_tf(query)
            || !valid_tf(target)
            || !x.is_finite()
            || !y.is_finite()
            || !p.separation.is_finite()
            || n == Vec3::ZERO
            || !n.is_finite()
        {
            return None;
        }
        Some(Self {
            fraction: 0.,
            precise_fraction: 0.,
            precise_witnesses: [wide(x), wide(y)],
            witness_query: x.flush_subnormal(),
            witness_target: y.flush_subnormal(),
            contact_normal: n,
            surface_normal: n,
            separation: flush_subnormal_f32(p.separation),
            translation: None,
            target_id: 0,
            subshape,
            feature: p.feature_id,
            status: if p.separation < 0. {
                ShapeCastStatus::InitialOverlap
            } else {
                ShapeCastStatus::ZeroMotion
            },
            back_face: false,
        })
    }
}
/// Earlier fractions then deeper contacts then stable target, primitive and feature IDs.
pub fn cmp_cast_hit_3d(a: &ShapeCastHit3d, b: &ShapeCastHit3d) -> Ordering {
    (a.fraction + 0.)
        .total_cmp(&(b.fraction + 0.))
        .then((a.separation + 0.).total_cmp(&(b.separation + 0.)))
        .then(a.target_id.cmp(&b.target_id))
        .then(
            (b.surface_normal.dot(b.contact_normal) + 0.)
                .total_cmp(&(a.surface_normal.dot(a.contact_normal) + 0.)),
        )
        .then(a.subshape.cmp(&b.subshape))
        .then(a.feature.cmp(&b.feature))
}
/// Closest boundary point, including when the input lies inside a solid.
/// Invalid inputs yield infinite distance and a zero normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointProjection3d {
    /// World surface point.
    pub point: Vec3,
    /// Unsigned Euclidean distance.
    pub distance: f32,
    /// Solid containment including the boundary.
    pub inside: bool,
    /// World outward normal.
    pub normal: Vec3,
    /// Original primitive ID.
    pub subshape: u32,
    /// Solid containment including occupied voxel cells.
    pub is_inside: bool,
    /// Hull face index, or 0x10000 + half-edge index, or 0x20000 + vertex index.
    /// Triangle surfaces use the original ordinal.
    pub feature_id: FeatureId3d,
    /// Compacted mesh index or packed terrain triangle ordinal.
    pub triangle_index: Option<u32>,
    /// Original triangle ordinal, terrain ID or compound child slot.
    pub subshape_id: u32,
}
impl PointProjection3d {
    /// Signed boundary distance, negative in the solid interior.
    pub fn signed_distance(&self) -> f32 {
        if self.is_inside && self.distance != 0.0 {
            -self.distance
        } else {
            self.distance
        }
    }
    pub(super) fn invalid() -> Self {
        Self {
            point: Vec3::ZERO,
            distance: f32::INFINITY,
            inside: false,
            normal: Vec3::ZERO,
            subshape: 0,
            is_inside: false,
            feature_id: FeatureId3d(0),
            triangle_index: None,
            subshape_id: 0,
        }
    }
}
