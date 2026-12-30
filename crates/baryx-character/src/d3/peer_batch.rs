use super::CharacterVirtual3d;
use crate::{
    peer_sweep::{self, Body, PeerSweep},
    state::{Position, Result, check, finite},
};
use alloc::vec::Vec;
use baryx_3d::{ShapeCastHit3d, ShapeQueryOptions3d, SimdMode, Transform3, Vec3, WorldPos3};
use baryx_foundation::fp_guard::DeterministicFpGuard;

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

/// Reusable contact and velocity storage. Resolve before individual sliding
/// updates, while the incoming velocities still contain the closing speed.
#[derive(Default)]
pub struct CharacterPeerBatch3d<P: WorldPos3 = Vec3> {
    #[cfg(test)]
    narrow_pairs: usize,
    sweep: PeerSweep<3>,
    bodies: Vec<Body<Vec3>>,
    indices: Vec<(usize, usize)>,
    impulses: Vec<CharacterPairImpulse3d<P>>,
}
/// Reusable batch for a world with double-precision positions.
#[cfg(feature = "f64-world")]
pub type CharacterPeerBatch3dF64 = CharacterPeerBatch3d<baryx_3d::DVec3>;
/// Pair impulse with a double-precision world point.
#[cfg(feature = "f64-world")]
pub type CharacterPairImpulse3dF64 = CharacterPairImpulse3d<baryx_3d::DVec3>;

impl<P: WorldPos3> CharacterPeerBatch3d<P> {
    /// Alternate projected passes over canonical ID order. Input order is preserved.
    pub fn resolve(
        &mut self,
        peers: &mut [CharacterPushPeer3d<'_, P>],
    ) -> Result<&[CharacterPairImpulse3d<P>]> {
        let _fp = DeterministicFpGuard::enter();
        #[cfg(test)]
        {
            self.narrow_pairs = 0;
        }
        self.bodies.clear();
        self.indices.clear();
        self.impulses.clear();
        for (index, p) in peers.iter().enumerate() {
            let id = p
                .controller
                .peer_id()
                .ok_or(baryx_3d::PhysicsError::InvalidParameter)?;
            let mass = p.controller.mass() * p.resistance;
            self.bodies.push(Body::new(
                id,
                index,
                mass,
                p.locked,
                p.controller.linear_velocity(),
            )?);
        }
        self.bodies.sort_unstable_by_key(|b| b.id);
        check(self.bodies.windows(2).all(|w| w[0].id != w[1].id))?;
        self.sweep.clear();
        for a in &self.bodies {
            let pa = peers[a.index].controller.as_peer(a.id);
            let bounds = pa.shape.compute_aabb(Transform3 {
                p: Vec3::ZERO,
                q: pa.rotation,
            });
            let p = pa.position.to_dvec3();
            self.sweep.add(
                [p.x, p.y, p.z],
                [bounds.min.x, bounds.min.y, bounds.min.z],
                [bounds.max.x, bounds.max.y, bounds.max.z],
                pa.padding,
            );
        }
        for &(i, j) in self.sweep.candidates() {
            let (a, b) = (&self.bodies[i], &self.bodies[j]);
            let pa = peers[a.index].controller.as_peer(a.id);
            let ta = Transform3 {
                p: Vec3::ZERO,
                q: pa.rotation,
            };

            let pb = peers[b.index].controller.as_peer(b.id);
            let tb = Transform3 {
                p: pb.position.difference(pa.position),
                q: pb.rotation,
            };
            if !tb.p.is_finite() {
                continue;
            }
            #[cfg(test)]
            {
                self.narrow_pairs += 1;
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
        peer_sweep::solve(
            &mut self.bodies,
            &self.indices,
            &mut self.impulses,
            |pair| (pair.normal, &mut pair.impulse),
        )?;
        for b in &self.bodies {
            let p = &peers[b.index].controller;
            let v = p.relative_velocity() + b.delta;
            finite(v.is_finite() && (v + p.state.carry()).is_finite())?;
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

#[test]
fn sparse_peer_batch_culls_and_preserves_pair_order_3d() {
    peer_sweep::assert_sparse_pairs(
        |id, x| {
            let mut player = CharacterVirtual3d::new(
                crate::CharacterSettings3d::new(baryx_3d::Shape3d::Sphere(
                    baryx_3d::Sphere3d::try_new(0.24).unwrap(),
                )),
                Vec3::X * x,
            )
            .unwrap()
            .with_peer_id(id);
            player.set_relative_velocity(Vec3::X * (0.5 - x)).unwrap();
            player
        },
        |players| {
            let mut peers: Vec<_> = players
                .iter_mut()
                .map(|controller| CharacterPushPeer3d {
                    controller,
                    resistance: 1.,
                    locked: false,
                })
                .collect();
            let mut batch = CharacterPeerBatch3d::default();
            let hits = batch.resolve(&mut peers).unwrap().to_vec();
            (hits, batch.narrow_pairs)
        },
        |p| (p.a, p.b, p.impulse),
    );
}
