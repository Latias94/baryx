//! Near-first traversal for live collector limits and nearest-boundary pruning.
use crate::{
    PointProjection2d, QueryCollector2d, QueryHit2d,
    precision::{outward, wide},
};
use alloc::vec::Vec;
use baryx_foundation::{
    bvh::{
        Bvh4Leaf2d, Bvh4Node2d, Bvh4Tree2d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT,
        IS_LEAF_BIT, Ray2d,
    },
    error::PhysicsError,
    math::{Aabb2, Vec2, max_f64, min_f32, min_f64, narrow_down_f32, narrow_up_f32, sqrt_f64},
    simd::{Simd4, Simd4Dispatch, SimdMode, dispatch_simd4},
};

pub(crate) fn valid_box(a: Aabb2) -> bool {
    a.min.is_finite() && a.max.is_finite() && a.intersects(a)
}
fn bounds(n: &Bvh4Node2d, i: usize) -> Aabb2 {
    Aabb2::new(
        Vec2::new(n.min_x[i], n.min_y[i]),
        Vec2::new(n.max_x[i], n.max_y[i]),
    )
}
#[derive(Clone, Debug, Default)]
pub(crate) struct Index {
    pub tree: Bvh4Tree2d,
    ids: Vec<u32>,
}
impl Index {
    pub fn build(leaves: Vec<Bvh4Leaf2d>) -> Result<Self, PhysicsError> {
        if leaves.iter().any(|l| !valid_box(l.bounds)) {
            return Err(PhysicsError::NonFinite);
        }
        // Foundation exposes packed leaf slots, not the SAH permutation. Match
        // slots by their complete bounds and masks once at build time. Identical
        // slots are interchangeable and receive ascending source ordinals.
        let key = |a: Aabb2, f: CollisionFilter| {
            [
                a.min.x.to_bits(),
                a.min.y.to_bits(),
                a.max.x.to_bits(),
                a.max.y.to_bits(),
                f.memberships,
                f.filters,
            ]
        };
        let mut input: Vec<_> = leaves
            .iter()
            .map(|l| (key(l.bounds, l.filter), l.leaf_id))
            .collect();
        let tree = Bvh4Tree2d::try_build_sah(leaves)?;
        let mut slots = Vec::with_capacity(input.len());
        for n in tree.nodes() {
            for (i, &id) in n.child_id.iter().enumerate() {
                if id != EMPTY_SLOT && id & IS_LEAF_BIT != 0 {
                    slots.push((
                        key(
                            bounds(n, i),
                            CollisionFilter::new(n.memberships[i], n.filters[i]),
                        ),
                        id & CHILD_INDEX_MASK,
                    ));
                }
            }
        }
        slots.sort_unstable();
        input.sort_unstable();
        let mut ids = alloc::vec![0;input.len()];
        for ((_, slot), (_, id)) in slots.into_iter().zip(input) {
            ids[slot as usize] = id
        }
        Ok(Self { tree, ids })
    }
    pub fn ray(
        &self,
        ray: Ray2d,
        filter: CollisionFilter,
        mode: SimdMode,
        c: &mut impl QueryCollector2d,
        mut test: impl FnMut(u32) -> Option<QueryHit2d>,
    ) {
        if ray.origin.is_finite()
            && ray.dir.is_finite()
            && ray.max_t.is_finite()
            && ray.max_t >= 0.
            && !c.finished()
        {
            let limit = min_f32(ray.max_t, c.max_t());
            dispatch_simd4(
                mode,
                Walk {
                    index: self,
                    filter,
                    query: Query::Ray(ray),
                    limit,
                    visit: |id| {
                        if let Some(h) = test(id)
                            && h.t <= c.max_t()
                            && h.t <= ray.max_t
                        {
                            c.add_hit(h)
                        }
                        if c.finished() {
                            -1.
                        } else {
                            min_f32(ray.max_t, c.max_t())
                        }
                    },
                },
            );
        }
        c.finish();
    }
    pub fn nearest(
        &self,
        p: Vec2,
        filter: CollisionFilter,
        mode: SimdMode,
        mut test: impl FnMut(u32) -> Option<PointProjection2d>,
    ) -> Option<(u32, PointProjection2d)> {
        if !p.is_finite() {
            return None;
        }
        let mut best: Option<(u32, PointProjection2d)> = None;
        dispatch_simd4(
            mode,
            Walk {
                index: self,
                filter,
                query: Query::Point(p),
                limit: f32::INFINITY,
                visit: |i| {
                    if let Some(h) = test(i)
                        && best.is_none_or(|(j, b)| (h.distance, i) < (b.distance, j))
                    {
                        best = Some((i, h))
                    }
                    best.map_or(f32::INFINITY, |(_, h)| h.distance)
                },
            },
        );
        best
    }
}
/// Inclusive parameter interval for a ray in a box, using wide displacements.
pub(crate) fn slab(
    a: Aabb2,
    p: Vec2,
    d: baryx_foundation::math::DVec2,
    mut hi: f64,
) -> Option<(f64, f64)> {
    let mut lo = 0.;
    for (min, max, o, v) in [(a.min.x, a.max.x, p.x, d.x), (a.min.y, a.max.y, p.y, d.y)] {
        if v == 0. {
            if o < min || o > max {
                return None;
            }
            continue;
        }
        let x = (min as f64 - o as f64) / v;
        let y = (max as f64 - o as f64) / v;
        lo = max_f64(lo, min_f64(x, y));
        hi = min_f64(hi, max_f64(x, y));
        if lo > hi {
            return None;
        }
    }
    Some((lo, hi))
}
#[derive(Clone, Copy)]
enum Query {
    Ray(Ray2d),
    Point(Vec2),
}
impl Query {
    fn region(self, limit: f32) -> Aabb2 {
        let (lo, hi) = match self {
            Self::Point(p) => {
                return outward(wide(p), wide(p), limit.into(), limit.into());
            }
            Self::Ray(r) => {
                let o = wide(r.origin);
                let e = o + wide(r.dir) * f64::from(limit);
                (
                    Vec2::new(narrow_down_f32(e.x), narrow_down_f32(e.y)).min(r.origin),
                    Vec2::new(narrow_up_f32(e.x), narrow_up_f32(e.y)).max(r.origin),
                )
            }
        };
        Aabb2::new(lo, hi)
    }
    fn lower(self, b: Aabb2) -> f32 {
        match self {
            Self::Ray(r) => slab(b, r.origin, wide(r.dir), f64::INFINITY)
                .map_or(f32::INFINITY, |(lo, _)| lo as f32),
            Self::Point(p) => {
                sqrt_f64((wide(p) - wide(p.max(b.min).min(b.max))).length_squared()) as f32
            }
        }
    }
}
struct Walk<'a, F> {
    index: &'a Index,
    filter: CollisionFilter,
    query: Query,
    limit: f32,
    visit: F,
}
impl<F: FnMut(u32) -> f32> Simd4Dispatch for Walk<'_, F> {
    type Output = ();
    fn call<S: Simd4>(mut self, s: S) {
        if !self.index.tree.nodes().is_empty() {
            self.node(s, 0)
        }
    }
}
impl<F: FnMut(u32) -> f32> Walk<'_, F> {
    fn padded(&self) -> f32 {
        self.limit * (1. + 4. * f32::EPSILON)
    }
    // The foundation SAH builder caps split depth, then quarters remaining ranges.
    fn node<S: Simd4>(&mut self, s: S, index: usize) {
        let n = &self.index.tree.nodes()[index];
        let b = self.query.region(self.padded());
        let axis = |lo: &[f32; 4], hi: &[f32; 4], x, y| {
            s.mask_and(
                s.cmp_le(s.load_f32s(lo), s.splat_f32(y)),
                s.cmp_ge(s.load_f32s(hi), s.splat_f32(x)),
            )
        };
        let accepted = |a: &[u32; 4], m| {
            s.mask_not(s.cmp_eq_u32(
                s.bit_and_u32(s.load_u32s(a), s.splat_u32(m)),
                s.splat_u32(0),
            ))
        };
        let mask = s.mask_and(
            axis(&n.min_x, &n.max_x, b.min.x, b.max.x),
            axis(&n.min_y, &n.max_y, b.min.y, b.max.y),
        );
        let mask = s.mask_and(
            mask,
            s.mask_and(
                accepted(&n.memberships, self.filter.filters),
                accepted(&n.filters, self.filter.memberships),
            ),
        );
        let mut bits = s.bitmask(mask);
        let mut children = [(0., 0); 4];
        let mut len = 0;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let d = self.query.lower(bounds(n, i));
            if d <= self.padded() {
                children[len] = (d, n.child_id[i]);
                len += 1
            }
        }
        children[..len].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(d, id) in &children[..len] {
            if d > self.padded() || self.limit < 0. {
                break;
            }
            let i = (id & CHILD_INDEX_MASK) as usize;
            if id & IS_LEAF_BIT != 0 {
                self.limit = (self.visit)(self.index.ids[i])
            } else {
                self.node(s, i)
            }
        }
    }
}
