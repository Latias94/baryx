use super::{CharacterPeer2d, CharacterVirtual2d};
use crate::{
    peer_sweep::{self, Body, PeerSweep},
    state::{Result, check, finite},
};
use alloc::vec::Vec;
use baryx_2d::{PhysicsError, SimdMode, Transform2, Vec2};
use baryx_foundation::fp_guard::DeterministicFpGuard;
use baryx_geom2d::{ShapeCastHit2d, collide_shape_2d};

/// One participant. Its controller must have a unique peer ID.
pub struct CharacterPushPeer2d<'a, C = CharacterVirtual2d> {
    /// Live controller to receive the solved relative velocity.
    pub controller: &'a mut C,
    /// Positive effective mass multiplier (normally one).
    pub resistance: f32,
    /// Preserve this peer's velocity while allowing it to push others.
    pub locked: bool,
}

/// A push participant with a double-precision world position.
#[cfg(feature = "f64-world")]
pub type CharacterPushPeer2dF64<'a> = CharacterPushPeer2d<'a, super::CharacterVirtual2dF64>;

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
pub struct CharacterPeerBatch2d<P = Vec2> {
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

// Preserve the public controller parameter and its associated point type.
pub trait PushController {
    type Point: Copy;
    fn coordinates(p: Self::Point) -> [f64; 2];
    fn difference(a: Self::Point, b: Self::Point) -> Vec2;
    fn shifted(point: Self::Point, delta: Vec2) -> Self::Point;
    fn point_finite(point: Self::Point) -> bool;
    fn snapshot(&self) -> Result<CharacterPeer2d<'_, Self::Point>>;
    fn validate_delta(&self, delta: Vec2) -> Result;
    fn apply_delta(&mut self, delta: Vec2) -> Result;
}
impl<P: super::precision::Precision> PushController for CharacterVirtual2d<P> {
    type Point = P;
    fn coordinates(p: P) -> [f64; 2] {
        let p = p.to_dvec2();
        [p.x, p.y]
    }
    fn difference(a: P, b: P) -> Vec2 {
        a.difference(b)
    }
    fn shifted(point: P, delta: Vec2) -> P {
        point.shifted(delta)
    }
    fn point_finite(point: P) -> bool {
        point.finite()
    }
    fn snapshot(&self) -> Result<CharacterPeer2d<'_, P>> {
        Ok(self.as_peer(self.peer_id().ok_or(PhysicsError::InvalidParameter)?))
    }
    fn validate_delta(&self, delta: Vec2) -> Result {
        let v = self.relative_velocity() + delta;
        finite(v.is_finite() && (v + self.state.carry()).is_finite())
    }
    fn apply_delta(&mut self, delta: Vec2) -> Result {
        self.set_relative_velocity(self.relative_velocity() + delta)
    }
}

impl<P> CharacterPeerBatch2d<P> {
    /// Alternate projected passes over canonical ID order. Input order is preserved.
    pub fn resolve<C: PushController<Point = P>>(
        &mut self,
        peers: &mut [CharacterPushPeer2d<'_, C>],
    ) -> Result<&[CharacterPairImpulse2d<P>]>
    where
        P: Copy,
    {
        let _fp = DeterministicFpGuard::enter();
        #[cfg(test)]
        {
            self.narrow_pairs = 0;
        }
        self.bodies.clear();
        self.indices.clear();
        self.impulses.clear();
        for (index, p) in peers.iter().enumerate() {
            let snapshot = p.controller.snapshot()?;
            let id = snapshot.id;
            let mass = snapshot.mass * p.resistance;
            self.bodies.push(Body::new(
                id,
                index,
                mass,
                p.locked,
                snapshot.linear_velocity,
            )?);
        }
        self.bodies.sort_unstable_by_key(|b| b.id);
        check(self.bodies.windows(2).all(|w| w[0].id != w[1].id))?;
        self.sweep.clear();
        for a in &self.bodies {
            let pa = peers[a.index].controller.snapshot()?;
            let bounds = pa.shape.compute_aabb(Transform2 {
                p: Vec2::ZERO,
                q: pa.rotation,
            });

            self.sweep.add(
                C::coordinates(pa.position),
                [bounds.min.x, bounds.min.y],
                [bounds.max.x, bounds.max.y],
                pa.padding,
            );
        }
        for &(i, j) in self.sweep.candidates() {
            let (a, b) = (&self.bodies[i], &self.bodies[j]);
            let pa = peers[a.index].controller.snapshot()?;
            let ta = Transform2 {
                p: Vec2::ZERO,
                q: pa.rotation,
            };

            let pb = peers[b.index].controller.snapshot()?;
            let tb = Transform2 {
                p: C::difference(pb.position, pa.position),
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
                    let point = C::shifted(pa.position, (h.witness_query + h.witness_target) * 0.5);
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
                finite(C::point_finite(pair.point) && pair.normal.is_finite())?;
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
            peers[b.index].controller.validate_delta(b.delta)?;
        }
        for b in &self.bodies {
            if b.delta != Vec2::ZERO {
                peers[b.index].controller.apply_delta(b.delta)?;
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
