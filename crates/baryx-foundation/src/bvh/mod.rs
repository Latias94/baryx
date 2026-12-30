//! 128-byte 4-wide SoA `Bvh4` broadphase, chunk-local BLAS, SIMD queries, and dual-tree BVTT (ADR-0005).

mod dynamic2d;
mod dynamic3d;
mod node;
mod slab;
mod tree2d;
mod tree3d;

pub use dynamic2d::{DynamicBvh4_2d, DynamicProxy2d};
pub use dynamic3d::{DynamicBvh4_3d, DynamicProxy3d};
pub use node::{
    ALL_FILTERS_OPEN_BIT, Bvh4Node2d, Bvh4Node3d, CHILD_INDEX_MASK, CollisionFilter, EMPTY_SLOT,
    IS_LEAF_BIT, MOVED_BIT,
};
pub use tree2d::{
    Bvh4BuildScratch2d, Bvh4Leaf2d, Bvh4Tree2d, Ray2d, RayHit2d, RayHit2dF64, StaticChunkBvh4_2d,
};
pub use tree3d::{
    Bvh4BuildScratch3d, Bvh4Leaf3d, Bvh4Tree3d, Ray3d, RayHit3d, RayHit3dF64, StaticChunkBvh4_3d,
};

/// Manager-local proxy slot. Invalid after removal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DynamicProxyId(pub u32);

/// Controls an ordered BVH traversal. Clips are inclusive so ties remain visible.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VisitControl {
    /// Keep the current search interval.
    Continue,
    /// Tighten the upper bound. Negative, non-finite and larger values are ignored.
    Clip(f32),
    /// End traversal immediately.
    Stop,
}

// A split can leave at most three siblings pending per level. SAH switches to
// quarters after 12 levels and incremental insertion also caps descent.
const MAX_BVH_DEPTH: usize = 32;
// 64 inline slots cover depth <= 21 (> 4^21 leaves) without heap spilling,
// while keeping per-query stack zero-initialization compact (256-512 B).
const TRAVERSAL_STACK_CAP: usize = 64;

// Both builders fit inline. Preserve every pending sibling even for deeper
// topologies, allocating spill storage only after exhausting the inline slots.
struct TraversalStack<T> {
    inline: [T; TRAVERSAL_STACK_CAP],
    len: usize,
    spill: alloc::vec::Vec<T>,
}

impl<T: Copy> TraversalStack<T> {
    #[inline]
    fn new() -> Self
    where
        T: Default,
    {
        Self::filled(T::default())
    }
    fn filled(value: T) -> Self {
        Self {
            inline: [value; TRAVERSAL_STACK_CAP],
            len: 0,
            spill: alloc::vec::Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        if self.len < TRAVERSAL_STACK_CAP {
            self.inline[self.len] = value;
        } else {
            self.spill.push(value);
        }
        self.len += 1;
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        self.len = self.len.checked_sub(1)?;
        if self.len < TRAVERSAL_STACK_CAP {
            Some(self.inline[self.len])
        } else {
            self.spill.pop()
        }
    }

    // Insertion-sort at most four siblings. The group may straddle the spill boundary.
    #[inline]
    fn insert(&mut self, start: usize, mut value: T, before: impl Fn(T, T) -> bool) {
        let mut shifting = false;
        for i in start..self.len {
            let slot = if i < TRAVERSAL_STACK_CAP {
                &mut self.inline[i]
            } else {
                &mut self.spill[i - TRAVERSAL_STACK_CAP]
            };
            if shifting || before(value, *slot) {
                shifting = true;
                core::mem::swap(slot, &mut value);
            }
        }
        self.push(value);
    }
}

fn reserve<T>(v: &mut alloc::vec::Vec<T>, n: usize) -> Result<(), crate::PhysicsError> {
    v.try_reserve(n.saturating_sub(v.len()))
        .map_err(|_| crate::PhysicsError::CapacityExceeded)
}

// Round only after accumulating all axes. A single upward-rounded product
// in f32 can otherwise prune a point just inside the inclusive limit.
fn distance_lower_bound<const N: usize>(axes: [(f32, f32); N]) -> f32 {
    crate::math::narrow_down_f32(axes.into_iter().fold(0., |sum, (a, b)| {
        let d = f64::from(a) - f64::from(b);
        sum + d * d
    }))
}

#[inline(always)]
fn visit_ordered<L>(
    leaves: &[L],
    limit: f32,
    bound: impl Fn(f32) -> f32,
    children: impl FnMut(usize, f32) -> ([u32; 4], [f32; 4], u32),
    mut visit: impl FnMut(&L, f32, f32) -> VisitControl,
) {
    visit_ordered_indexed(leaves, limit, bound, children, |_, leaf, entry, max| {
        visit(leaf, entry, max)
    });
}

#[inline(always)]
fn visit_ordered_indexed<L>(
    leaves: &[L],
    mut limit: f32,
    bound: impl Fn(f32) -> f32,
    mut children: impl FnMut(usize, f32) -> ([u32; 4], [f32; 4], u32),
    mut visit: impl FnMut(u32, &L, f32, f32) -> VisitControl,
) {
    let mut stack = TraversalStack::new();
    let mut cutoff = bound(limit);
    let (mut child, mut entry) = (0u32, 0.0f32);
    loop {
        if entry <= cutoff {
            let index = (child & CHILD_INDEX_MASK) as usize;
            if child & IS_LEAF_BIT != 0 {
                match visit(index as u32, &leaves[index], entry, limit) {
                    VisitControl::Stop => return,
                    VisitControl::Clip(next) if next >= 0.0 && next < limit => {
                        limit = crate::math::canonicalize_zero_f32(next);
                        cutoff = bound(limit);
                    }
                    _ => {}
                }
            } else {
                let (ids, entries, mut mask) = children(index, cutoff);
                if mask != 0 {
                    // Single hitting child descends directly without stack push/pop.
                    if mask & (mask - 1) == 0 {
                        let slot = mask.trailing_zeros() as usize;
                        let cid = ids[slot];
                        let distance = entries[slot];
                        if cid != EMPTY_SLOT && distance <= cutoff {
                            child = cid;
                            entry = distance;
                            continue;
                        }
                    } else {
                        let start = stack.len;
                        while mask != 0 {
                            let slot = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            let cid = ids[slot];
                            let distance = entries[slot];
                            if cid == EMPTY_SLOT || distance > cutoff {
                                continue;
                            }
                            // Insertion-sort just these siblings. Equal entries pop in slot order.
                            stack.insert(start, (cid, distance), |a, b| a.1 >= b.1);
                        }
                    }
                }
            }
        }
        let Some(next) = stack.pop() else {
            return;
        };
        (child, entry) = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        math::{Aabb2, Aabb3, Vec2, Vec3},
        simd::SimdMode,
    };
    use alloc::vec::Vec;

    #[test]
    fn sorted_siblings_cross_the_inline_stack_boundary_without_losing_ties() {
        let mut stack = TraversalStack::new();
        for i in 0..TRAVERSAL_STACK_CAP - 2 {
            stack.push((i, 0));
        }
        let start = stack.len;
        for (i, key) in [2, 1, 2, 3].into_iter().enumerate() {
            stack.insert(start, (i, key), |a, b| a.1 >= b.1);
            if i < 2 {
                assert_eq!(stack.spill.capacity(), 0);
            }
        }
        for pair in [(1, 1), (0, 2), (2, 2), (3, 3)] {
            assert_eq!(stack.pop(), Some(pair));
        }
        for i in (0..start).rev() {
            assert_eq!(stack.pop(), Some((i, 0)));
        }
        assert!(stack.pop().is_none());
    }

    macro_rules! ray_regressions {
        ($module:ident,$tree:ident,$leaf:ident,$area:ident,$v:ident,$dv:ident,$ray:ident,$chunk:ident) => {
            mod $module {
                use super::*;
                use crate::math::{narrow_down_f32, $dv};
                const MODES: &[SimdMode] = &[
                    SimdMode::Scalar4,
                    SimdMode::Wide4,
                    SimdMode::Auto,
                    #[cfg(target_arch = "x86_64")]
                    SimdMode::Avx2,
                ];
                const ALL: CollisionFilter = CollisionFilter::ALL;

                fn point(x: f32, leaf_id: u32, tie_key: u64) -> $leaf {
                    let p = $v::X * x;
                    $leaf {
                        bounds: $area::new(p, p),
                        leaf_id,
                        tie_key,
                        filter: ALL,
                    }
                }

                #[test]
                fn entries_are_directed_and_stable_across_wide_dispatch() {
                    let tree = $tree::build_sah(alloc::vec![point(1.5, 1, 1)]);
                    let zero = $tree::build_sah(alloc::vec![point(0., 1, 1)]);
                    for &mode in MODES {
                        for max_t in [1., 1e20, f32::MAX] {
                            let ray = $ray {
                                origin: $v::ZERO,
                                dir: $v::X * 10.,
                                max_t,
                            };
                            let hit = tree
                                .cast_ray(ray, ALL, mode, |_, entry, _| Some(entry))
                                .unwrap();
                            assert_eq!(hit.t, narrow_down_f32(0.15));
                            let ray = $ray { dir: -$v::X, ..ray };
                            let hit = zero
                                .cast_ray(ray, ALL, mode, |_, entry, _| Some(entry))
                                .unwrap();
                            assert_eq!(hit.t.to_bits(), 0);
                        }
                    }
                }

                #[test]
                fn bounded_cast_compares_rounded_ties_across_trees() {
                    let leaf = point(1., 2, 1);
                    let tree = $tree::build_sah(alloc::vec![leaf]);
                    let both = $tree::build_sah(alloc::vec![point(0.5, 1, 999), leaf]);
                    let ray = $ray {
                        origin: $v::ZERO,
                        dir: $v::X * 25.,
                        max_t: 1.,
                    };
                    let clip = 1.0_f32 / 25.;
                    for &mode in MODES {
                        let hit = tree
                            .cast_ray_bounded(ray, clip, ALL, mode, |_, _, max| {
                                assert_eq!(max, 1.);
                                Some(clip)
                            })
                            .unwrap();
                        assert_eq!(hit.leaf_id, 2);
                        assert_eq!(
                            Some(hit),
                            both.cast_ray(ray, ALL, mode, |_, _, _| Some(clip))
                        );
                        assert!(
                            tree.cast_ray($ray { max_t: clip, ..ray }, ALL, mode, |_, _, _| Some(
                                clip
                            ))
                            .is_none()
                        );
                        assert!(
                            tree.cast_ray_bounded(
                                ray,
                                clip.next_down(),
                                ALL,
                                mode,
                                |_, _, _| Some(clip.next_down())
                            )
                            .is_none()
                        );
                    }
                }

                #[test]
                fn subnormal_reciprocal_keeps_a_grazing_endpoint() {
                    for sign in [1., -1.] {
                        let dir = ($v::X * 3e38 + $v::Y * 2e38) * sign;
                        let p = dir * 0.5;
                        let tree = $tree::build_sah(alloc::vec![$leaf {
                            bounds: $area::new(p, p),
                            ..point(0., 1, 1)
                        }]);
                        for &mode in MODES {
                            let ray = $ray {
                                origin: $v::ZERO,
                                dir,
                                max_t: 0.5,
                            };
                            assert_eq!(
                                tree.cast_ray(ray, ALL, mode, |_, t, _| Some(t)).unwrap().t,
                                0.5
                            );
                        }
                    }
                }

                #[test]
                fn distant_diagonal_grazes_a_zero_width_corner() {
                    let chunk = $chunk::prepare($dv::ZERO, alloc::vec![point(0., 1, 1)]);
                    let origin = $dv::X * (-3e8) + $dv::Y * (-7e8);
                    let dir = $v::X * 3. + $v::Y * 7.;
                    for &mode in MODES {
                        for end in [1e8, 1e8 + 0.123, 2e8] {
                            let hit = chunk
                                .cast_ray_f64_rebased(
                                    origin,
                                    dir,
                                    end,
                                    ALL,
                                    mode,
                                    |_, p, entry, max| {
                                        let t = -p.x / 3.;
                                        assert_eq!(t, -p.y / 7.);
                                        assert!(entry <= t && t <= max);
                                        Some(t)
                                    },
                                )
                                .unwrap();
                            assert_eq!(hit.t, 1e8);
                        }
                        assert!(
                            chunk
                                .cast_ray_f64_rebased(
                                    origin,
                                    dir,
                                    1e8_f64.next_down(),
                                    ALL,
                                    mode,
                                    |_, _, e, _| Some(e)
                                )
                                .is_none()
                        );
                    }
                }

                #[test]
                fn moving_span_beyond_single_precision_orders_global_hits_and_clips() {
                    let mut ignored = point(2., 1, 0);
                    ignored.filter = CollisionFilter::new(2, 2);
                    let chunk = $chunk::prepare(
                        $dv::ZERO,
                        alloc::vec![point(200., 3, 1), ignored, point(100., 2, 999)],
                    );
                    let filter = CollisionFilter::new(1, 1);
                    let origin = $dv::X * 2.;
                    let dir = $v::X * 1e-37;
                    let expected = 98. / f64::from(dir.x);
                    assert!(expected > f64::from(f32::MAX));
                    for &mode in MODES {
                        for exact in [true, false] {
                            let hit = chunk
                                .cast_ray_f64_rebased(
                                    origin,
                                    dir,
                                    1e40,
                                    filter,
                                    mode,
                                    |leaf, p, entry, limit| {
                                        assert!(
                                            entry.is_finite()
                                                && entry < f32::MAX
                                                && limit.is_finite()
                                        );
                                        Some(if exact {
                                            (leaf.bounds.min.x - p.x) / dir.x
                                        } else {
                                            entry
                                        })
                                    },
                                )
                                .unwrap();
                            assert_eq!((hit.leaf_id, hit.t), (2, expected));
                        }
                        let mut times = Vec::new();
                        chunk.visit_ray_f64_rebased_with_base(
                            origin,
                            dir,
                            1e40,
                            filter,
                            mode,
                            |_, _, entry, _, base| {
                                times.push(base + f64::from(entry));
                                VisitControl::Continue
                            },
                        );
                        assert_eq!(times, [expected, 198. / f64::from(dir.x)]);
                        let mut ids = Vec::new();
                        let base = chunk.visit_ray_f64_rebased(
                            origin,
                            dir,
                            1e40,
                            filter,
                            mode,
                            |leaf, p, entry, _| {
                                ids.push(leaf.leaf_id);
                                assert_eq!(p, leaf.bounds.min);
                                assert_eq!(entry.to_bits(), 0);
                                if leaf.leaf_id == 3 {
                                    VisitControl::Stop
                                } else {
                                    VisitControl::Continue
                                }
                            },
                        );
                        assert_eq!(ids, [2, 3]);
                        assert_eq!(base, Some(198. / f64::from(dir.x)));
                        ids.clear();
                        let base = chunk.visit_ray_f64_rebased(
                            origin,
                            dir,
                            1e40,
                            filter,
                            mode,
                            |leaf, _, entry, _| {
                                ids.push(leaf.leaf_id);
                                VisitControl::Clip(entry)
                            },
                        );
                        assert_eq!(ids, [2]);
                        assert_eq!(base, Some(expected));
                    }
                }
            }
        };
    }
    ray_regressions!(
        planar,
        Bvh4Tree2d,
        Bvh4Leaf2d,
        Aabb2,
        Vec2,
        DVec2,
        Ray2d,
        StaticChunkBvh4_2d
    );
    ray_regressions!(
        spatial,
        Bvh4Tree3d,
        Bvh4Leaf3d,
        Aabb3,
        Vec3,
        DVec3,
        Ray3d,
        StaticChunkBvh4_3d
    );

    #[test]
    fn nearest_and_ray_bounds_keep_inclusive_endpoints() {
        macro_rules! check {
            ($tree:ident,$leaf:ident,$area:ident,$v:ident,$dv:ident,$ray:ident,$chunk:ident $(,$extra:expr)?) => {{
                use crate::math::$dv;
                let leaf = |p| $leaf { bounds:$area::new(p,p+$v::X),filter:CollisionFilter::ALL,leaf_id:0,tie_key:0 };
                let p = $v::X * 1.6 + $v::Y * 2.3;
                assert!(p.length_squared() > 7.85);
                let mut seen=false;
                $tree::build_sah(alloc::vec![leaf(p)]).visit_closest_point($v::ZERO,7.85,CollisionFilter::ALL,|_,d,limit| {
                    assert!(d<=limit);
                    seen=true;
                    VisitControl::Stop
                });
                assert!(seen);
                let tree=$tree::build_sah(alloc::vec![leaf($v::X*5.25)]);
                let ray=$ray{origin:$v::ZERO,dir:$v::X*7.,max_t:0.75};
                let chunk=$chunk::prepare($dv::ZERO,alloc::vec![leaf($v::ZERO)]);
                for mode in [SimdMode::Scalar4,SimdMode::Wide4,SimdMode::Auto] {
                    let filter=CollisionFilter::ALL;
                    assert_eq!(tree.cast_ray(ray,filter,mode,|_,t,_|Some(t)).unwrap().t,ray.max_t);
                    assert!(tree.cast_ray(ray,filter,mode,|_,_,t|Some(t.next_up())).is_none());
                    let far=chunk.cast_ray_f64_rebased($dv::new(-50000.,0.$(, $extra)?),$v::X,50000.,filter,mode,|_,_,t,_|Some(t)).unwrap();
                    assert_eq!(far.t,50000.);
                }
            }};
        }
        check!(
            Bvh4Tree2d,
            Bvh4Leaf2d,
            Aabb2,
            Vec2,
            DVec2,
            Ray2d,
            StaticChunkBvh4_2d
        );
        check!(
            Bvh4Tree3d,
            Bvh4Leaf3d,
            Aabb3,
            Vec3,
            DVec3,
            Ray3d,
            StaticChunkBvh4_3d,
            0.
        );
    }
    #[test]
    fn ray_visitor_clip_excludes_the_next_float_in_both_dimensions() {
        macro_rules! check {
            ($tree:ident, $leaf:ident, $area:ident, $v:ident, $ray:ident) => {{
                let leaves = [0.5, 1., 1.0_f32.next_up()].map(|t| {
                    let p = $v::X * t;
                    $leaf {
                        bounds: $area::new(p, p.max($v::X)),
                        filter: CollisionFilter::ALL,
                        leaf_id: t.to_bits(),
                        tie_key: 0,
                    }
                });
                let tree = $tree::build_sah(leaves.to_vec());
                let ray = $ray {
                    origin: $v::ZERO,
                    dir: $v::X,
                    max_t: 2.,
                };
                for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                    let mut seen = Vec::new();
                    tree.visit_ray(ray, CollisionFilter::ALL, mode, |leaf, _, _| {
                        seen.push(f32::from_bits(leaf.leaf_id));
                        VisitControl::Clip(1.)
                    });
                    assert_eq!(seen, [0.5, 1.]);

                    // 1/25 lies just above its rounded f32 value. Only the
                    // closest-hit path may keep this leaf for tie breaking.
                    let ray = $ray {
                        dir: $v::X * 25.,
                        ..ray
                    };
                    seen.clear();
                    tree.visit_ray(ray, CollisionFilter::ALL, mode, |leaf, _, _| {
                        seen.push(f32::from_bits(leaf.leaf_id));
                        VisitControl::Clip(1. / 25.)
                    });
                    assert_eq!(seen, [0.5]);
                    seen.clear();
                    tree.cast_ray(ray, CollisionFilter::ALL, mode, |leaf, _, _| {
                        seen.push(f32::from_bits(leaf.leaf_id));
                        Some(1. / 25.)
                    });
                    assert_eq!(seen, [0.5, 1.]);
                }
            }};
        }
        check!(Bvh4Tree2d, Bvh4Leaf2d, Aabb2, Vec2, Ray2d);
        check!(Bvh4Tree3d, Bvh4Leaf3d, Aabb3, Vec3, Ray3d);
    }

    macro_rules! visitor_test {
        ($name:ident, $tree:ident, $manager:ident, $leaf:ident, $area:ident, $vec:ident, $ray:ident) => {
            #[test]
            fn $name() {
                let mut manager = $manager::new(0.0);
                let mut leaves = Vec::new();
                // Reverse insertion order and reject the two nearest lanes on
                // opposite sides of the bilateral filter.
                for id in (1..=32).rev() {
                    let p = $vec::X * (id as f32);
                    let leaf = $leaf {
                        bounds: $area::new(p, p + $vec::X),
                        filter: match id {
                            1 => CollisionFilter::new(1, 2),
                            2 => CollisionFilter::new(2, 1),
                            _ => CollisionFilter::ALL,
                        },
                        leaf_id: id,
                        tie_key: id as u64,
                    };
                    leaves.push(leaf);
                    manager.insert_leaf(leaf).unwrap();
                }
                manager.commit_updates(0.0);
                let sah = $tree::build_sah(leaves);
                let filter = CollisionFilter::new(1, 1);
                let ray = $ray {
                    origin: $vec::ZERO,
                    dir: $vec::X,
                    max_t: 40.0,
                };
                for tree in [&sah, manager.committed()] {
                    for mode in [
                        SimdMode::Scalar4,
                        SimdMode::Wide4,
                        SimdMode::Auto,
                        #[cfg(target_arch = "x86_64")]
                        SimdMode::Avx2,
                    ] {
                        let mut hits = Vec::new();
                        tree.visit_ray(ray, filter, mode, |leaf, entry, limit| {
                            hits.push((leaf.leaf_id, entry, limit));
                            VisitControl::Clip(4.0)
                        });
                        assert_eq!(hits, [(3, 3.0, 40.0), (4, 4.0, 4.0)]);
                        let mut first = None;
                        tree.visit_ray(ray, filter, mode, |leaf, _, _| {
                            assert_eq!(first.replace(leaf.leaf_id), None);
                            VisitControl::Stop
                        });
                        assert_eq!(first, Some(3));
                    }
                    let mut hits = Vec::new();
                    tree.visit_closest_point($vec::ZERO, 100.0, filter, |leaf, distance, limit| {
                        hits.push((leaf.leaf_id, distance, limit));
                        VisitControl::Clip(16.0)
                    });
                    assert_eq!(hits, [(3, 9.0, 100.0), (4, 16.0, 16.0)]);
                    let mut count = 0;
                    tree.visit_closest_point($vec::ZERO, f32::INFINITY, filter, |_, _, _| {
                        count += 1;
                        VisitControl::Stop
                    });
                    assert_eq!(count, 1);
                }
            }
        };
    }
    visitor_test!(
        ordered_visitors_2d,
        Bvh4Tree2d,
        DynamicBvh4_2d,
        Bvh4Leaf2d,
        Aabb2,
        Vec2,
        Ray2d
    );
    visitor_test!(
        ordered_visitors_3d,
        Bvh4Tree3d,
        DynamicBvh4_3d,
        Bvh4Leaf3d,
        Aabb3,
        Vec3,
        Ray3d
    );
}
