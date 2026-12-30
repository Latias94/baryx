use super::CharacterVirtual2d;
use crate::{
    peer_sweep::{self, Body, PeerSweep},
    state::{Position, Result, check, finite},
};
use alloc::vec::Vec;
use baryx_2d::{SimdMode, Transform2, Vec2, WorldPos2};
use baryx_foundation::fp_guard::DeterministicFpGuard;
use baryx_geom2d::{ShapeCastHit2d, collide_shape_2d};

/// One participant. Its controller must have a unique peer ID.
pub struct CharacterPushPeer2d<'a, P: WorldPos2 = Vec2> {
    /// Live controller to receive the solved relative velocity.
    pub controller: &'a mut CharacterVirtual2d<P>,
    /// Positive effective mass multiplier (normally one).
    pub resistance: f32,
    /// Preserve this peer's velocity while allowing it to push others.
    pub locked: bool,
}

/// A push participant with a double-precision world position.
#[cfg(feature = "f64-world")]
pub type CharacterPushPeer2dF64<'a> = CharacterPushPeer2d<'a, baryx_2d::DVec2>;

/// Equal and opposite impulse at the deepest witness of a canonical pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterPairImpulse2d<P = Vec2> {
    /// Smaller peer ID.
    pub a: u64,
    /// Larger peer ID.
    pub b: u64,
    /// Contact midpoint in world coordinates at the controller precision.
    pub point: P,
    /// Unit impulse direction on B.
    pub normal: Vec2,
    /// Accumulated normal impulse in N s.
    pub impulse: f32,
}

/// Reusable contact and velocity storage. Resolve before individual sliding
/// updates, while the incoming velocities still contain the closing speed.
#[derive(Default)]
pub struct CharacterPeerBatch2d<P: WorldPos2 = Vec2> {
    #[cfg(test)]
    narrow_pairs: usize,
    sweep: PeerSweep<2>,
    bodies: Vec<Body<Vec2>>,
    indices: Vec<(usize, usize)>,
    impulses: Vec<CharacterPairImpulse2d<P>>,
}
/// Reusable batch for a world with double-precision positions.
#[cfg(feature = "f64-world")]
pub type CharacterPeerBatch2dF64 = CharacterPeerBatch2d<baryx_2d::DVec2>;
/// Pair impulse with a double-precision world point.
#[cfg(feature = "f64-world")]
pub type CharacterPairImpulse2dF64 = CharacterPairImpulse2d<baryx_2d::DVec2>;

impl<P: WorldPos2> CharacterPeerBatch2d<P> {
    /// Alternate projected passes over canonical ID order. Input order is preserved.
    pub fn resolve(
        &mut self,
        peers: &mut [CharacterPushPeer2d<'_, P>],
    ) -> Result<&[CharacterPairImpulse2d<P>]> {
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
                .ok_or(baryx_2d::PhysicsError::InvalidParameter)?;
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
            let bounds = pa.shape.compute_aabb(Transform2 {
                p: Vec2::ZERO,
                q: pa.rotation,
            });
            let p = pa.position.to_dvec2();
            self.sweep.add(
                [p.x, p.y],
                [bounds.min.x, bounds.min.y],
                [bounds.max.x, bounds.max.y],
                pa.padding,
            );
        }
        for &(i, j) in self.sweep.candidates() {
            let (a, b) = (&self.bodies[i], &self.bodies[j]);
            let pa = peers[a.index].controller.as_peer(a.id);
            let ta = Transform2 {
                p: Vec2::ZERO,
                q: pa.rotation,
            };

            let pb = peers[b.index].controller.as_peer(b.id);
            let tb = Transform2 {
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
            let m = collide_shape_2d(pa.shape, ta, pb.shape, tb, margin, SimdMode::Auto);
            for k in 0..m.points().len() {
                if let Some(h) = ShapeCastHit2d::from_manifold(&m, k, ta, tb, 0)
                    && h.separation <= margin
                    && h.separation < depth
                {
                    depth = h.separation;
                    let point = pa
                        .position
                        .shifted((h.witness_query + h.witness_target) * 0.5);
                    best = Some(CharacterPairImpulse2d {
                        a: a.id,
                        b: b.id,
                        point,
                        normal: -h.contact_normal,
                        impulse: 0.,
                    });
                }
            }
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
            if b.delta != Vec2::ZERO {
                let p = &mut peers[b.index].controller;
                p.set_relative_velocity(p.relative_velocity() + b.delta)?;
            }
        }
        Ok(&self.impulses)
    }
}

#[test]
fn sparse_peer_batch_culls_and_preserves_pair_order_2d() {
    peer_sweep::assert_sparse_pairs(
        |id, x| {
            let mut player = CharacterVirtual2d::new(
                crate::CharacterSettings2d::new(baryx_geom2d::Shape2d::Circle(
                    baryx_geom2d::Circle2d::try_new(0.24).unwrap(),
                )),
                Vec2::X * x,
            )
            .unwrap()
            .with_peer_id(id);
            player.set_relative_velocity(Vec2::X * (0.5 - x)).unwrap();
            player
        },
        |players| {
            let mut peers: Vec<_> = players
                .iter_mut()
                .map(|controller| CharacterPushPeer2d {
                    controller,
                    resistance: 1.,
                    locked: false,
                })
                .collect();
            let mut batch = CharacterPeerBatch2d::default();
            let hits = batch.resolve(&mut peers).unwrap().to_vec();
            (hits, batch.narrow_pairs)
        },
        |p| (p.a, p.b, p.impulse),
    );
}
