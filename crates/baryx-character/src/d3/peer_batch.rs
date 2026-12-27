use super::CharacterVirtual3d;
use crate::state::{Position, Result, check, finite};
use alloc::vec::Vec;
use baryx_3d::{ShapeCastHit3d, ShapeQueryOptions3d, SimdMode, Transform3, Vec3, WorldPos3};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{flush_subnormal_f32, max_zero_f32},
};

/// One participant. Its controller must have a unique peer ID.
pub struct CharacterPushPeer3d<'a, P: WorldPos3 = Vec3> {
    /// Live controller to receive the solved relative velocity.
    pub controller: &'a mut CharacterVirtual3d<P>,
    /// Positive effective mass multiplier (normally one).
    pub resistance: f32,
    /// Preserve this peer's velocity while allowing it to push others.
    pub locked: bool,
}

/// A push participant with a double-precision world position.
#[cfg(feature = "f64-world")]
pub type CharacterPushPeer3dF64<'a> = CharacterPushPeer3d<'a, baryx_3d::DVec3>;

/// Equal and opposite impulse at the deepest witness of a canonical pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterPairImpulse3d<P = Vec3> {
    /// Smaller peer ID.
    pub a: u64,
    /// Larger peer ID.
    pub b: u64,
    /// Contact midpoint in world coordinates at the controller precision.
    pub point: P,
    /// Unit impulse direction on B.
    pub normal: Vec3,
    /// Accumulated normal impulse in N s.
    pub impulse: f32,
}

struct Body {
    id: u64,
    index: usize,
    inv_mass: f32,
    velocity: Vec3,
    delta: Vec3,
}

/// Reusable contact and velocity storage. Resolve before individual sliding
/// updates, while the incoming velocities still contain the closing speed.
#[derive(Default)]
pub struct CharacterPeerBatch3d<P = Vec3> {
    bodies: Vec<Body>,
    indices: Vec<(usize, usize)>,
    impulses: Vec<CharacterPairImpulse3d<P>>,
}
impl<P: WorldPos3> CharacterPeerBatch3d<P> {
    /// Alternate projected passes over canonical ID order. Input order is preserved.
    pub fn resolve(
        &mut self,
        peers: &mut [CharacterPushPeer3d<'_, P>],
    ) -> Result<&[CharacterPairImpulse3d<P>]> {
        let _fp = DeterministicFpGuard::enter();
        self.bodies.clear();
        self.indices.clear();
        self.impulses.clear();
        for (index, p) in peers.iter().enumerate() {
            let id = p
                .controller
                .peer_id()
                .ok_or(baryx_3d::PhysicsError::InvalidParameter)?;
            let mass = p.controller.mass() * p.resistance;
            finite(mass.is_finite())?;
            check(mass > 0. && (1. / mass).is_finite())?;
            self.bodies.push(Body {
                id,
                index,
                inv_mass: if p.locked { 0. } else { 1. / mass },
                velocity: p.controller.linear_velocity(),
                delta: Vec3::ZERO,
            });
        }
        self.bodies.sort_unstable_by_key(|b| b.id);
        check(self.bodies.windows(2).all(|w| w[0].id != w[1].id))?;
        // Enumerating the sorted upper triangle generates each key exactly once.
        for (i, a) in self.bodies.iter().enumerate() {
            let pa = peers[a.index].controller.as_peer(a.id);
            let ta = Transform3 {
                p: Vec3::ZERO,
                q: pa.rotation,
            };
            for (j, b) in self.bodies.iter().enumerate().skip(i + 1) {
                let pb = peers[b.index].controller.as_peer(b.id);
                let tb = Transform3 {
                    p: pb.position.difference(pa.position),
                    q: pb.rotation,
                };
                if !tb.p.is_finite() {
                    continue;
                }
                let mut best = None;
                let mut depth = f32::INFINITY;
                let margin = pa.padding + pb.padding;
                baryx_geom3d::manifold::visit_oriented_patches_3d_with_options(
                    pa.shape,
                    ta,
                    pb.shape,
                    tb,
                    margin,
                    ShapeQueryOptions3d::default(),
                    SimdMode::Auto,
                    |sub, m, _, _| {
                        for k in 0..m.point_count as usize {
                            if let Some(h) = ShapeCastHit3d::from_manifold(&m, k, ta, tb, sub)
                                && h.separation <= margin
                                && h.separation < depth
                            {
                                depth = h.separation;
                                let point = pa
                                    .position
                                    .shifted((h.witness_query + h.witness_target) * 0.5);
                                best = Some(CharacterPairImpulse3d {
                                    a: a.id,
                                    b: b.id,
                                    point,
                                    normal: -h.contact_normal,
                                    impulse: 0.,
                                });
                            }
                        }
                    },
                );
                if let Some(pair) = best {
                    finite(pair.point.finite() && pair.normal.is_finite())?;
                    self.indices.push((i, j));
                    self.impulses.push(pair);
                }
            }
        }
        let count = self.indices.len();
        for pass in 0..8 {
            for step in 0..count {
                let k = if pass % 2 == 0 {
                    step
                } else {
                    count - 1 - step
                };
                let (i, j) = self.indices[k];
                let pair = &mut self.impulses[k];
                let (left, right) = self.bodies.split_at_mut(j);
                let (a, b) = (&mut left[i], &mut right[0]);
                let inv = flush_subnormal_f32(a.inv_mass + b.inv_mass);
                if inv == 0. {
                    continue;
                }
                let closing = flush_subnormal_f32(
                    ((a.velocity + a.delta) - (b.velocity + b.delta))
                        .flush_subnormal()
                        .dot(pair.normal),
                );
                let next = pair.impulse + closing / inv;
                finite(next.is_finite() && inv.is_finite())?;
                let next = flush_subnormal_f32(max_zero_f32(next));
                let impulse = (pair.normal * (next - pair.impulse)).flush_subnormal();
                a.delta = (a.delta - impulse * a.inv_mass).flush_subnormal();
                b.delta = (b.delta + impulse * b.inv_mass).flush_subnormal();
                pair.impulse = next;
            }
        }
        for b in &self.bodies {
            let p = &peers[b.index].controller;
            let v = p.relative_velocity() + b.delta;
            finite(v.is_finite() && (v + p.live_state().0.carry()).is_finite())?;
        }
        for b in &self.bodies {
            if b.delta != Vec3::ZERO {
                let p = &mut peers[b.index].controller;
                p.set_relative_velocity(p.relative_velocity() + b.delta)?;
            }
        }
        Ok(&self.impulses)
    }
}
