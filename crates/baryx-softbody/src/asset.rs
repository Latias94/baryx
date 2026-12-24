use crate::{
    Result,
    coloring::batches,
    constraints::{bending, volume},
    finite, require,
};
use alloc::vec::Vec;
use baryx_3d::{PhysicsError, Vec3};
use baryx_foundation::{fp_guard::DeterministicFpGuard, hash::CanonicalHasher};

macro_rules! row {
    ($name:ident,$n:literal,$doc:literal,$rest:ident,$units:literal) => {
        #[doc=$doc]
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name {
            /// Zero-based particle indices in the rest array.
            pub vertices: [usize; $n],
            #[doc=$units]
            pub $rest: f32,
            /// Nonnegative inverse stiffness. Zero enforces a hard constraint.
            pub compliance: f32,
        }
        impl $name {
            /// Creates a row for validation by [SoftBodyAsset3d::try_new].
            pub const fn new(vertices: [usize; $n], $rest: f32, compliance: f32) -> Self {
                Self {
                    vertices,
                    $rest,
                    compliance,
                }
            }
        }
    };
}

row!(
    DistanceConstraint3d,
    2,
    "Stretch or shear edge.",
    rest_length,
    "Rest length in metres."
);
row!(
    BendingConstraint3d,
    4,
    "Isometric hinge [edge start, edge end, opposite A, opposite B].",
    rest_length,
    "Rest magnitude of the weighted height sum in metres. Zero is flat."
);
row!(
    VolumeConstraint3d,
    4,
    "Positively oriented tetrahedron.",
    rest_volume,
    "Positive rest volume in cubic metres."
);
/// Immutable rest geometry, mass data and conflict-free execution order.
#[derive(Clone, Debug)]
pub struct SoftBodyAsset3d {
    pub(crate) rest: Vec<Vec3>,
    pub(crate) weights: Vec<f32>,
    pub(crate) radii: Vec<f32>,
    pub(crate) distances: Vec<DistanceConstraint3d>,
    pub(crate) bends: Vec<BendingConstraint3d>,
    pub(crate) volumes: Vec<VolumeConstraint3d>,
    pub(crate) coefficients: Vec<[f32; 4]>,
    pub(crate) colors: [Vec<Vec<usize>>; 3],
}

pub(crate) fn grid(dims: &[usize], spacing: f32, mass: f32) -> Result<usize> {
    finite(spacing.is_finite() && mass.is_finite())?;
    require(spacing > 0. && mass > 0. && (1. / mass).is_finite())?;
    let n = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or(PhysicsError::CapacityExceeded)?;
    if n > MAX_PARTICLES {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(n)
}

const MAX_PARTICLES: usize = 1 << 20;

fn validate<const N: usize>(v: [usize; N], n: usize, r: f32, c: f32) -> Result {
    finite(r.is_finite() && c.is_finite())?;
    require(
        c >= 0.
            && r >= 0.
            && v.iter()
                .enumerate()
                .all(|(j, &i)| i < n && !v[..j].contains(&i)),
    )
}

impl SoftBodyAsset3d {
    /// Validates parallel particle arrays and indexed constraints in permanent ID order.
    /// Zero inverse mass pins a particle. At least one particle must be movable.
    /// Builder and custom meshes support up to 2^20 particles.
    pub fn try_new(
        rest: Vec<Vec3>,
        weights: Vec<f32>,
        radii: Vec<f32>,
        distances: Vec<DistanceConstraint3d>,
        bends: Vec<BendingConstraint3d>,
        volumes: Vec<VolumeConstraint3d>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let n = rest.len();
        if n > MAX_PARTICLES {
            return Err(PhysicsError::CapacityExceeded);
        }
        require(n == weights.len() && n == radii.len())?;
        for i in 0..n {
            finite(rest[i].is_finite() && weights[i].is_finite() && radii[i].is_finite())?;
            require(weights[i] >= 0. && radii[i] >= 0.)?;
        }
        require(weights.iter().any(|&w| w > 0.))?;
        for e in &distances {
            validate(e.vertices, n, e.rest_length, e.compliance)?;
            require(e.rest_length > 0.)?;
        }
        let mut coefficients = Vec::with_capacity(bends.len());
        for b in &bends {
            validate(b.vertices, n, b.rest_length, b.compliance)?;
            coefficients.push(bending::coefficients(b.vertices.map(|i| rest[i]))?);
        }
        for t in &volumes {
            validate(t.vertices, n, t.rest_volume, t.compliance)?;
            let v = volume::signed(t.vertices.map(|i| rest[i]));
            finite(v.is_finite())?;
            require(t.rest_volume > 0. && v > 0.)?;
        }
        let colors = [
            batches(n, distances.iter().map(|e| e.vertices)),
            batches(n, bends.iter().map(|e| e.vertices)),
            batches(n, volumes.iter().map(|e| e.vertices)),
        ];
        Ok(Self {
            rest,
            weights,
            radii,
            distances,
            bends,
            volumes,
            coefficients,
            colors,
        })
    }

    /// Particle count.
    pub fn particle_count(&self) -> usize {
        self.rest.len()
    }

    /// Local rest vertices.
    pub fn rest_positions(&self) -> &[Vec3] {
        &self.rest
    }

    /// Inverse masses in reciprocal kilograms.
    pub fn inverse_masses(&self) -> &[f32] {
        &self.weights
    }

    /// Collision sphere radii in metres.
    pub fn collision_radii(&self) -> &[f32] {
        &self.radii
    }

    /// Stretch and shear edges in stable ID order, also suitable for wireframe rendering.
    pub fn distance_constraints(&self) -> &[DistanceConstraint3d] {
        &self.distances
    }

    /// Hinge rows in stable ID order.
    pub fn bending_constraints(&self) -> &[BendingConstraint3d] {
        &self.bends
    }

    /// Tetrahedra in stable ID order.
    pub fn volume_constraints(&self) -> &[VolumeConstraint3d] {
        &self.volumes
    }

    /// Conflict-free row IDs grouped by color for distance, bending and volume respectively.
    pub fn constraint_batches(&self) -> &[Vec<Vec<usize>>; 3] {
        &self.colors
    }
    pub(crate) fn hash(&self, h: &mut CanonicalHasher) -> Result {
        h.push_u64(self.rest.len() as u64);
        for i in 0..self.rest.len() {
            h.push_vec3(self.rest[i])?;
            h.push_f32(self.weights[i])?;
            h.push_f32(self.radii[i])?;
        }
        macro_rules! rows {
            ($rows:expr,$r:ident) => {{
                h.push_u64($rows.len() as u64);
                for e in &$rows {
                    for i in e.vertices {
                        h.push_u64(i as u64);
                    }
                    h.push_f32(e.$r)?;
                    h.push_f32(e.compliance)?;
                }
            }};
        }
        rows!(self.distances, rest_length);
        rows!(self.bends, rest_length);
        rows!(self.volumes, rest_volume);
        Ok(())
    }
}
