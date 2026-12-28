use super::{CharacterPeer2d, CharacterVirtual2d};
use crate::state::{Position, Result, check, finite};
use alloc::vec::Vec;
use baryx_2d::{PhysicsError, SimdMode, Transform2, Vec2};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{flush_subnormal_f32, max_zero_f32},
};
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

struct Body {
    id: u64,
    index: usize,
    inv_mass: f32,
    velocity: Vec2,
    delta: Vec2,
}

/// Reusable contact and velocity storage. Resolve before individual sliding
/// updates, while the incoming velocities still contain the closing speed.
#[derive(Default)]
pub struct CharacterPeerBatch2d<P = Vec2> {
    #[cfg(test)]
    narrow_pairs: usize,
    sweep: crate::peer_sweep::PeerSweep<2>,
    bodies: Vec<Body>,
    indices: Vec<(usize, usize)>,
    impulses: Vec<CharacterPairImpulse2d<P>>,
}

/// Reusable batch for a world with double-precision positions.
#[cfg(feature = "f64-world")]
pub type CharacterPeerBatch2dF64 = CharacterPeerBatch2d<baryx_2d::DVec2>;

// The two 2D controllers are distinct concrete types. Keep the solver generic
// over their common snapshot and velocity operations.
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
macro_rules! push_controller {
    ($controller:ty, $point:ty) => {
        impl PushController for $controller {
            type Point = $point;
            fn coordinates(p: $point) -> [f64; 2] {
                [f64::from(p.x), f64::from(p.y)]
            }
            fn difference(a: $point, b: $point) -> Vec2 {
                Position::difference(a, b)
            }
            fn shifted(point: $point, delta: Vec2) -> $point {
                Position::shifted(point, delta)
            }
            fn point_finite(point: $point) -> bool {
                Position::finite(point)
            }
            fn snapshot(&self) -> Result<CharacterPeer2d<'_, Self::Point>> {
                Ok(self.as_peer(self.peer_id().ok_or(PhysicsError::InvalidParameter)?))
            }
            fn validate_delta(&self, delta: Vec2) -> Result {
                let state = self.state;
                let v = state.velocity + delta;
                finite(v.is_finite() && (v + state.carry()).is_finite())
            }
            fn apply_delta(&mut self, delta: Vec2) -> Result {
                self.set_relative_velocity(self.relative_velocity() + delta)
            }
        }
    };
}
push_controller!(CharacterVirtual2d, Vec2);
#[cfg(feature = "f64-world")]
push_controller!(super::CharacterVirtual2dF64, baryx_2d::DVec2);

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
            finite(mass.is_finite())?;
            check(mass > 0. && (1. / mass).is_finite())?;
            self.bodies.push(Body {
                id,
                index,
                inv_mass: if p.locked { 0. } else { 1. / mass },
                velocity: snapshot.linear_velocity,
                delta: Vec2::ZERO,
            });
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
    let run = |reverse: bool| {
        let mut players: Vec<_> = (0..64)
            .map(|id| {
                let x = match id {
                    0 => 1.,
                    1 => 0.,
                    2 => 0.5,
                    _ => id as f32 * 5.,
                };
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
            })
            .collect();
        let mut peers: Vec<_> = players
            .iter_mut()
            .map(|controller| CharacterPushPeer2d {
                controller,
                resistance: 1.,
                locked: false,
            })
            .collect();
        if reverse {
            peers.reverse();
        }
        let mut batch = CharacterPeerBatch2d::default();
        let hits = batch.resolve(&mut peers).unwrap().to_vec();
        assert_eq!(
            hits.iter().map(|p| (p.a, p.b)).collect::<Vec<_>>(),
            [(0, 2), (1, 2)]
        );
        assert!(hits.iter().all(|p| p.impulse > 0.));
        assert_eq!(batch.narrow_pairs, 2);
        hits
    };
    assert_eq!(run(false), run(true));
}
