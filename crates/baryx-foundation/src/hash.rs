//! Canonical BLAKE3 state digest and 6-stage bit-divergence bisector (`DeterminismLog`, ADR-0002).

use alloc::vec::Vec;

use crate::error::PhysicsError;
use crate::math::{
    DVec2, DVec3, Quat, Rot2, Vec2, Vec3, canonicalize_zero_f32, canonicalize_zero_f64,
};

/// Domain-separated 256-bit BLAKE3 hasher enforcing finite, canonical-zero, fixed-width digests.
#[derive(Clone)]
pub struct CanonicalHasher {
    inner: blake3::Hasher,
}

impl Default for CanonicalHasher {
    fn default() -> Self {
        Self::new("baryx.canonical.v1")
    }
}

impl CanonicalHasher {
    /// Creates a new domain-separated canonical hasher.
    #[inline]
    pub fn new(domain: &str) -> Self {
        let mut inner = blake3::Hasher::new();
        inner.update(domain.as_bytes());
        inner.update(&[0u8]);
        Self { inner }
    }

    /// Feeds a fixed-width little-endian `u32`.
    #[inline]
    pub fn push_u32(&mut self, v: u32) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Feeds a fixed-width little-endian `u64`.
    #[inline]
    pub fn push_u64(&mut self, v: u64) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Feeds a fixed-width little-endian `u128`.
    #[inline]
    pub fn push_u128(&mut self, v: u128) {
        self.inner.update(&v.to_le_bytes());
    }

    /// Atomically validates `v.is_finite()`, canonicalizes `-0.0 -> +0.0`, and hashes LE IEEE bits.
    #[inline]
    pub fn push_f32(&mut self, v: f32) -> Result<(), PhysicsError> {
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let canon = canonicalize_zero_f32(v);
        self.inner.update(&canon.to_bits().to_le_bytes());
        Ok(())
    }

    /// Atomically validates `v.is_finite()`, canonicalizes `-0.0 -> +0.0`, and hashes LE IEEE bits.
    #[inline]
    pub fn push_f64(&mut self, v: f64) -> Result<(), PhysicsError> {
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let canon = canonicalize_zero_f64(v);
        self.inner.update(&canon.to_bits().to_le_bytes());
        Ok(())
    }

    /// Validates both lanes finite before mutating hasher state, then hashes canonical `Vec2`.
    #[inline]
    pub fn push_vec2(&mut self, v: Vec2) -> Result<(), PhysicsError> {
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.push_f32(v.x)?;
        self.push_f32(v.y)
    }

    /// Validates all lanes finite before mutating hasher state, then hashes canonical `Vec3`.
    #[inline]
    pub fn push_vec3(&mut self, v: Vec3) -> Result<(), PhysicsError> {
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.push_f32(v.x)?;
        self.push_f32(v.y)?;
        self.push_f32(v.z)
    }

    /// Validates both lanes finite before mutating hasher state, then hashes canonical `DVec2`.
    #[inline]
    pub fn push_dvec2(&mut self, v: DVec2) -> Result<(), PhysicsError> {
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.push_f64(v.x)?;
        self.push_f64(v.y)
    }

    /// Validates all lanes finite before mutating hasher state, then hashes canonical `DVec3`.
    #[inline]
    pub fn push_dvec3(&mut self, v: DVec3) -> Result<(), PhysicsError> {
        if !v.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.push_f64(v.x)?;
        self.push_f64(v.y)?;
        self.push_f64(v.z)
    }

    /// Validates `Rot2` finite before mutating state, then hashes canonical `(cos, sin)`.
    #[inline]
    pub fn push_rot2(&mut self, r: Rot2) -> Result<(), PhysicsError> {
        if !r.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        self.push_f32(r.cos)?;
        self.push_f32(r.sin)
    }

    /// Validates `Quat` finite, normalizes hemisphere (`w >= 0` tie-break), and hashes canonical bits.
    #[inline]
    pub fn push_quat(&mut self, q: Quat) -> Result<(), PhysicsError> {
        if !q.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        let c = q.canonical_hemisphere();
        self.push_f32(c.x)?;
        self.push_f32(c.y)?;
        self.push_f32(c.z)?;
        self.push_f32(c.w)
    }

    /// Finalizes and returns the 32-byte BLAKE3 canonical digest.
    #[inline]
    pub fn finalize(&self) -> [u8; 32] {
        *self.inner.finalize().as_bytes()
    }
}

/// Six canonical pipeline checkpoints for cross-architecture bit-divergence bisection (ADR-0002).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum DeterminismStage {
    /// 1. Sorted broadphase candidate pair keys.
    BroadPhasePairs = 0,
    /// 2. Narrowphase contact manifolds and feature IDs.
    NarrowPhaseManifolds = 1,
    /// 3. Island topology and 32-color `ConstraintGraph` assignment.
    IslandsAndColoring = 2,
    /// 4. Post-warm-start awake velocities.
    PostWarmStart = 3,
    /// 5. Post-integration `BodyState` transforms and velocities.
    PostIntegration = 4,
    /// 6. Post-sleep transition and canonically sorted event stream.
    PostSleepAndEvents = 5,
}

/// One recorded stage digest emitted by [`DeterminismLog`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct StageDigest {
    /// Post-step simulation tick index (`F + 1` after advancing from tick `F`).
    pub step_index: u64,
    /// Pipeline checkpoint stage.
    pub stage: DeterminismStage,
    /// 32-byte BLAKE3 digest captured at this stage.
    pub digest: [u8; 32],
}

/// First mismatch located between two cross-platform or cross-width determinism logs.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DivergencePoint {
    /// Index into the stage log where divergence first appeared.
    pub entry_index: usize,
    /// Reference stage digest.
    pub expected: StageDigest,
    /// Actual stage digest.
    pub actual: StageDigest,
}

/// Lightweight incremental stage digest recorder for pinpointing cross-ISA regressions.
#[derive(Clone, Debug, Default)]
pub struct DeterminismLog {
    entries: Vec<StageDigest>,
}

impl DeterminismLog {
    /// Creates an empty determinism trace log.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a 32-byte digest for `(step_index, stage)`.
    #[inline]
    pub fn record(&mut self, step_index: u64, stage: DeterminismStage, digest: [u8; 32]) {
        self.entries.push(StageDigest {
            step_index,
            stage,
            digest,
        });
    }

    /// Returns all recorded stage digests.
    #[inline]
    pub fn entries(&self) -> &[StageDigest] {
        &self.entries
    }

    /// Clears all entries while preserving capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Finds the earliest stage where `self` (expected) and `other` (actual) diverge,
    /// including length mismatches when one log is truncated.
    pub fn first_divergence(&self, other: &Self) -> Option<DivergencePoint> {
        let shared = self.entries.len().min(other.entries.len());
        for idx in 0..shared {
            let a = self.entries[idx];
            let b = other.entries[idx];
            if a != b {
                return Some(DivergencePoint {
                    entry_index: idx,
                    expected: a,
                    actual: b,
                });
            }
        }
        if self.entries.len() != other.entries.len() {
            let sentinel = StageDigest {
                step_index: u64::MAX,
                stage: DeterminismStage::PostSleepAndEvents,
                digest: [0u8; 32],
            };
            let expected = self.entries.get(shared).copied().unwrap_or(sentinel);
            let actual = other.entries.get(shared).copied().unwrap_or(sentinel);
            return Some(DivergencePoint {
                entry_index: shared,
                expected,
                actual,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_hasher_normalizes_zero_and_quat_hemisphere_and_rejects_nan() {
        let mut h1 = CanonicalHasher::default();
        h1.push_f32(-0.0).unwrap();
        h1.push_quat(Quat::from_xyzw(0.0, 0.0, 0.0, -1.0)).unwrap();

        let mut h2 = CanonicalHasher::default();
        h2.push_f32(0.0).unwrap();
        h2.push_quat(Quat::IDENTITY).unwrap();

        assert_eq!(h1.finalize(), h2.finalize());

        // Non-finite inputs fail atomically without corrupting prior state.
        let before = h1.finalize();
        assert_eq!(
            h1.push_vec3(Vec3::new(1.0, f32::NAN, 3.0)),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(h1.finalize(), before);
    }

    #[test]
    fn determinism_log_pinpoints_first_diverging_stage() {
        let mut expected = DeterminismLog::new();
        let mut actual = DeterminismLog::new();
        expected.record(1, DeterminismStage::BroadPhasePairs, [1; 32]);
        expected.record(1, DeterminismStage::NarrowPhaseManifolds, [2; 32]);
        actual.record(1, DeterminismStage::BroadPhasePairs, [1; 32]);
        actual.record(1, DeterminismStage::NarrowPhaseManifolds, [9; 32]);

        let diff = expected
            .first_divergence(&actual)
            .expect("expected divergence");
        assert_eq!(diff.entry_index, 1);
        assert_eq!(diff.expected.stage, DeterminismStage::NarrowPhaseManifolds);
    }
}
