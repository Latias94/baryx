use crate::Result;
use alloc::vec::Vec;
use baryx_3d::{BodyId, PhysicsError, ShapeId, Vec3};
use baryx_foundation::math::max_f32;

/// Per-shape contact overrides negotiated by [`SoftBodyContactListener::on_validate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyContactSettings {
    /// Multiplier applied to soft-body particle inverse mass (`>= 0.0`, default `1.0`).
    pub inv_mass_scale_soft: f32,
    /// Multiplier applied to rigid-body inverse mass and inverse inertia (`>= 0.0`, default `1.0`).
    pub inv_mass_scale_rigid: f32,
    /// Combined Coulomb friction coefficient (`>= 0.0`).
    pub friction: f32,
    /// Combined restitution coefficient (`0.0..=1.0`).
    pub restitution: f32,
    /// When true, records sensor overlap without applying physical pushout or impulses.
    pub is_sensor: bool,
}

/// Optional per-tick contact validation and manifold observation hook.
pub trait SoftBodyContactListener {
    /// Called once per candidate `(BodyId, ShapeId)` during tick broadphase gathering.
    /// Return `false` to ignore collision with this shape for the current tick.
    fn on_validate(
        &mut self,
        _body: BodyId,
        _shape: ShapeId,
        _settings: &mut SoftBodyContactSettings,
    ) -> bool {
        true
    }

    /// Called once at tick end if any particle contacted a solid or sensor shape.
    fn on_contact_added(&mut self, _manifold: &SoftBodyManifold3d) {}
}

/// Read-only per-particle rigid contact record from the most recent tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyParticleContact3d {
    /// Particle index in the soft-body asset.
    pub particle: usize,
    /// Contacted rigid body handle.
    pub body: BodyId,
    /// Contacted rigid shape handle.
    pub shape: ShapeId,
    /// Stable triangle or subshape ID (`0` for convex solids and half-spaces).
    pub sub_shape_id: u32,
    /// Outward unit contact normal pointing from the obstacle surface toward the particle.
    pub normal: Vec3,
    /// Maximum penetration depth resolved across substeps in the tick (metres).
    pub penetration: f32,
    /// Contact point relative to the soft body's local origin.
    pub local_point: Vec3,
    /// Total impulse applied to the particle over the tick in N*s (`Vec3::ZERO` for sensors).
    pub impulse: Vec3,
    /// True if this contact came from a sensor shape.
    pub is_sensor: bool,
}

/// Read-only contact manifold collected during the most recent soft-body tick.
#[derive(Clone, Debug, Default)]
pub struct SoftBodyManifold3d {
    pub(crate) contacts: Vec<SoftBodyParticleContact3d>,
    pending: Vec<(u64, SoftBodyParticleContact3d)>,
    merged: usize,
    ordinal: u64,
    has_solid: bool,
}

impl SoftBodyManifold3d {
    /// Slice of per-particle rigid and sensor contacts recorded on the latest tick.
    pub fn particle_contacts(&self) -> &[SoftBodyParticleContact3d] {
        &self.contacts
    }

    /// Number of recorded contacts.
    pub fn len(&self) -> usize {
        self.contacts.len()
    }

    /// Returns true if no particle contacted any rigid or sensor shape on the latest tick.
    pub fn is_empty(&self) -> bool {
        self.contacts.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.contacts.clear();
        self.pending.clear();
        self.merged = 0;
        self.ordinal = 0;
        self.has_solid = false;
    }

    pub(crate) fn reserve(&mut self, capacity: usize) -> Result {
        self.contacts
            .try_reserve(capacity)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.pending
            .try_reserve(capacity)
            .map_err(|_| PhysicsError::CapacityExceeded)
    }

    pub(crate) fn has_solid_contact(&self) -> bool {
        self.has_solid
    }

    pub(crate) fn record(&mut self, entry: SoftBodyParticleContact3d) {
        self.has_solid |= !entry.is_sensor;
        self.pending.push((self.ordinal, entry));
        self.ordinal += 1;
    }

    pub(crate) fn merge_substep(&mut self) {
        if self.pending.len() == self.merged {
            return;
        }
        self.pending
            .sort_unstable_by_key(|&(order, hit)| (hit.particle, hit.shape, order));
        let mut unique = 0;
        for index in 0..self.pending.len() {
            let (order, hit) = self.pending[index];
            if unique > 0 {
                let (_, previous) = &mut self.pending[unique - 1];
                if (previous.particle, previous.shape) == (hit.particle, hit.shape) {
                    previous.penetration = max_f32(previous.penetration, hit.penetration);
                    previous.impulse += hit.impulse;
                    previous.normal = hit.normal;
                    previous.local_point = hit.local_point;
                    previous.sub_shape_id = hit.sub_shape_id;
                    previous.is_sensor = hit.is_sensor;
                    continue;
                }
            }
            self.pending[unique] = (order, hit);
            unique += 1;
        }
        self.pending.truncate(unique);
        self.merged = unique;
    }

    pub(crate) fn finish(&mut self) {
        self.pending.sort_unstable_by_key(|&(order, _)| order);
        self.contacts
            .extend(self.pending.drain(..).map(|(_, hit)| hit));
    }
}
