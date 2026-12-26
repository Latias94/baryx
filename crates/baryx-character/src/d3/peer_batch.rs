use super::CharacterVirtual3d;
use crate::state::{Position, Result, check, finite};
use alloc::vec::Vec;
use baryx_3d::{ShapeCastHit3d, ShapeQueryOptions3d, SimdMode, Transform3, Vec3, WorldPos3};
use baryx_foundation::math::max_zero_f32;

/// One participant. Its controller must have a unique peer ID.
pub struct CharacterPushPeer3d<'a, P: WorldPos3 = Vec3> {
    /// Live controller to receive the solved relative velocity.
    pub controller: &'a mut CharacterVirtual3d<P>,
    /// Positive effective mass multiplier (normally one).
    pub resistance: f32,
    /// Preserve this peer's velocity while allowing it to push others.
    pub locked: bool,
}

/// Equal and opposite impulse at the deepest witness of a canonical pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterPairImpulse3d {
    /// Smaller peer ID.
    pub a: u64,
    /// Larger peer ID.
    pub b: u64,
    /// Contact midpoint in world coordinates (narrowed for reporting only).
    pub point: Vec3,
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
pub struct CharacterPeerBatch3d {
    bodies: Vec<Body>,
    indices: Vec<(usize, usize)>,
    impulses: Vec<CharacterPairImpulse3d>,
}
impl CharacterPeerBatch3d {
    /// Solve four projected passes in ascending ID order. Input order is preserved.
    pub fn resolve<P: WorldPos3>(
        &mut self,
        peers: &mut [CharacterPushPeer3d<'_, P>],
    ) -> Result<&[CharacterPairImpulse3d]> {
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
                                    .shifted((h.witness_query + h.witness_target) * 0.5)
                                    .sub_to_f32(P::default());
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
                    finite(pair.point.is_finite() && pair.normal.is_finite())?;
                    self.indices.push((i, j));
                    self.impulses.push(pair);
                }
            }
        }
        for _ in 0..4 {
            for (&(i, j), pair) in self.indices.iter().zip(&mut self.impulses) {
                let (left, right) = self.bodies.split_at_mut(j);
                let (a, b) = (&mut left[i], &mut right[0]);
                let inv = a.inv_mass + b.inv_mass;
                if inv == 0. {
                    continue;
                }
                let closing = ((a.velocity + a.delta) - (b.velocity + b.delta)).dot(pair.normal);
                let next = pair.impulse + closing / inv;
                finite(next.is_finite() && inv.is_finite())?;
                let next = max_zero_f32(next);
                let impulse = pair.normal * (next - pair.impulse);
                a.delta -= impulse * a.inv_mass;
                b.delta += impulse * b.inv_mass;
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
