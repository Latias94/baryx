use crate::{Result, SoftBodyAsset3d, finite, require};
use alloc::{vec, vec::Vec};
use baryx_3d::{BodyId, BodyPose3d, Vec3, WorldPos3};

#[inline]
pub(crate) fn is_bit_set(words: &[u32], i: usize) -> bool {
    words[i / 32] & (1 << (i % 32)) != 0
}

#[inline]
pub(crate) fn set_bit(words: &mut [u32], i: usize) {
    words[i / 32] |= 1 << (i % 32);
}

pub(crate) fn count_bits(words: impl Iterator<Item = u32>) -> usize {
    words.map(|w| w.count_ones() as usize).sum()
}

/// Readers see all three masks together at the next locked publish.
pub(crate) fn mark_edge_torn<P>(a: &SoftBodyAsset3d, f: &mut Frame<P>, edge: usize) -> bool {
    if is_bit_set(&f.torn_edges, edge) {
        return false;
    }
    set_bit(&mut f.torn_edges, edge);
    for &face in a.edge_faces.row(edge) {
        set_bit(&mut f.torn_faces, face as usize);
    }
    for &bend in a.edge_bends.row(edge) {
        set_bit(&mut f.torn_bends, bend as usize);
    }
    true
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum Pin {
    #[default]
    Free,
    Fixed(Vec3),
    Body(BodyId, Vec3),
}

/// Persistent cross-tick simulation state encoded into Tier-1 rollback snapshots.
///
/// Transient per-substep scratch (`previous`, `lambda`, `contacts`) is deliberately excluded
/// from this frame and lives on [`crate::solver::Solver`], cutting wire size by >2x while
/// keeping rollback and `BARYXWLD` continuation 100% bit-identical.
#[derive(Clone)]
pub(crate) struct Frame<P> {
    pub origin: P,
    pub tick: Option<u64>,
    pub wind: Vec3,
    pub last_gravity: Vec3,
    pub sleep_timer: f32,
    pub skinned_scale: f32,
    pub sleeping: bool,
    pub skinned_initialized: bool,
    pub skinned_has_prev: bool,
    pub x: Vec<Vec3>,
    pub velocity: Vec<Vec3>,
    pub pins: Vec<Pin>,
    pub torn_edges: Vec<u32>,
    pub torn_bends: Vec<u32>,
    pub torn_faces: Vec<u32>,
    // Immutable asset metadata, never decoded from untrusted bytes.
    tear_counts: [usize; 3],
    pub skinned_curr: Vec<Vec3>,
    pub skinned_prev: Vec<Vec3>,
    pub skinned_normals: Vec<Vec3>,
}

impl<P: WorldPos3> Frame<P> {
    pub fn new(a: &SoftBodyAsset3d, pose: BodyPose3d<P>) -> Result<Self> {
        let q = pose.q.normalize();
        let n = a.particle_count();
        let x: Vec<_> = a
            .rest
            .iter()
            .map(|&p| q.rotate(p).flush_subnormal())
            .collect();
        let pins = x
            .iter()
            .zip(&a.weights)
            .map(|(&p, &w)| if w == 0.0 { Pin::Fixed(p) } else { Pin::Free })
            .collect();
        let skin_n = a.skinned.len();
        let skinned_curr: Vec<Vec3> = a.skinned.iter().map(|s| x[s.vertex]).collect();
        let skinned_prev = skinned_curr.clone();
        let skinned_normals = vec![Vec3::ZERO; skin_n];
        let frame = Self {
            origin: pose.p,
            tick: None,
            wind: Vec3::ZERO,
            last_gravity: Vec3::ZERO,
            sleep_timer: 0.0,
            skinned_scale: 1.0,
            sleeping: false,
            skinned_initialized: false,
            skinned_has_prev: false,
            x,
            velocity: vec![Vec3::ZERO; n],
            pins,
            torn_edges: vec![0; a.distances.len().div_ceil(32)],
            torn_bends: vec![0; a.bends.len().div_ceil(32)],
            torn_faces: vec![0; a.faces.len().div_ceil(32)],
            tear_counts: [a.distances.len(), a.bends.len(), a.faces.len()],
            skinned_curr,
            skinned_prev,
            skinned_normals,
        };
        frame.validate()?;
        Ok(frame)
    }

    pub fn wake(&mut self) {
        self.sleeping = false;
        self.sleep_timer = 0.0;
    }

    /// Shifts `origin` by `delta` and rebases ALL local-space positions and histories by `-delta`,
    /// leaving `Pin::Body` body-local anchors untouched.
    pub fn recenter_local(&mut self, delta: Vec3) {
        self.origin = self.origin.add_f32(delta);
        for p in &mut self.x {
            *p = (*p - delta).flush_subnormal();
        }
        for pin in &mut self.pins {
            if let Pin::Fixed(p) = pin {
                *p = (*p - delta).flush_subnormal();
            }
        }
        for p in &mut self.skinned_curr {
            *p = (*p - delta).flush_subnormal();
        }
        for p in &mut self.skinned_prev {
            *p = (*p - delta).flush_subnormal();
        }
    }

    pub fn validate(&self) -> Result {
        for (mask, count) in [&self.torn_edges, &self.torn_bends, &self.torn_faces]
            .into_iter()
            .zip(self.tear_counts)
        {
            if !count.is_multiple_of(32) {
                require(mask[count / 32] >> (count % 32) == 0)?;
            }
        }
        let point = |p: Vec3| p.is_finite() && self.origin.add_f32(p).to_dvec3().is_finite();
        finite(
            self.origin.to_dvec3().is_finite()
                && self.wind.is_finite()
                && self.last_gravity.is_finite()
                && self.sleep_timer.is_finite()
                && self.sleep_timer >= 0.0
                && self.skinned_scale.is_finite()
                && self.skinned_scale >= 0.0
                && self.x.iter().all(|&p| point(p))
                && self.velocity.iter().all(|v| v.is_finite())
                && self.pins.iter().all(|p| match *p {
                    Pin::Free => true,
                    Pin::Fixed(p) => point(p),
                    Pin::Body(_, a) => a.is_finite(),
                })
                && self.skinned_curr.iter().all(|&p| point(p))
                && self.skinned_prev.iter().all(|&p| point(p))
                && self.skinned_normals.iter().all(|n| n.is_finite()),
        )
    }
}
