//! Incremental fat bounds with immutable Mode-A publication (ADR-0005).
#![warn(missing_docs)]
use super::{
    ALL_FILTERS_OPEN_BIT, Bvh4BuildScratch3d, Bvh4Leaf3d, Bvh4Node3d, Bvh4Tree3d, CHILD_INDEX_MASK,
    CollisionFilter, DynamicProxyId, EMPTY_SLOT, IS_LEAF_BIT, Ray3d, VisitControl,
};
use crate::{
    PhysicsError,
    math::{Aabb3, Vec3},
    simd::SimdMode,
};
use Aabb3 as Area;
use Bvh4BuildScratch3d as Scratch;
use Bvh4Leaf3d as Leaf;
use Bvh4Node3d as Node;
use Bvh4Tree3d as Tree;
pub use Manager as DynamicBvh4_3d;
pub use Proxy as DynamicProxy3d;
use Vec3 as Vector;
use alloc::{sync::Arc, vec::Vec};

fn bounds(n: &Bvh4Node3d, s: usize) -> Aabb3 {
    Aabb3::new(
        Vec3::new(n.min_x[s], n.min_y[s], n.min_z[s]),
        Vec3::new(n.max_x[s], n.max_y[s], n.max_z[s]),
    )
}
impl Tree {
    // The open tag describes the same union mask as the static SAH builder.
    fn write_child(&mut self, parent: Parent, child: u32, area: Aabb3, filter: CollisionFilter) {
        let (i, k) = (parent.node as usize, parent.slot as usize);
        let n = &mut self.nodes[i];
        n.child_id[k] = if child == EMPTY_SLOT {
            EMPTY_SLOT
        } else if filter.filters == u32::MAX {
            child | ALL_FILTERS_OPEN_BIT
        } else {
            child & !ALL_FILTERS_OPEN_BIT
        };
        n.min_x[k] = area.min.x;
        n.min_y[k] = area.min.y;
        n.min_z[k] = area.min.z;
        n.max_x[k] = area.max.x;
        n.max_y[k] = area.max.y;
        n.max_z[k] = area.max.z;
        n.memberships[k] = filter.memberships;
        self.node_filters[i][k] = filter.filters;
    }

    #[cfg(test)]
    fn refit(&mut self, leaf: usize, updated: Aabb3, links: &Topology) {
        self.leaves[leaf].bounds = updated;
        let mut parent = links.leaf_parent[leaf];
        let mut next = updated;
        loop {
            let i = parent.node as usize;
            let slot = parent.slot as usize;
            let node = &mut self.nodes[i];
            if bounds(node, slot) == next {
                return;
            }
            node.min_x[slot] = next.min.x;
            node.min_y[slot] = next.min.y;
            node.min_z[slot] = next.min.z;
            node.max_x[slot] = next.max.x;
            node.max_y[slot] = next.max.y;
            node.max_z[slot] = next.max.z;
            next = (0..4).fold(Aabb3::EMPTY, |b, j| b.union(bounds(node, j)));
            if i == 0 {
                self.root_bounds = next;
                break;
            }
            parent = links.node_parent[i];
        }
    }
    fn mark_dynamic(&mut self) {
        self.dynamic = true;
    }
    fn set_root(&mut self, area: Area, filter: CollisionFilter) {
        self.root_bounds = area;
        self.root_filter = filter;
    }
    fn mask(&self, i: usize, slot: usize) -> u32 {
        self.node_filters[i][slot]
    }
    fn resize_nodes(&mut self, n: usize) {
        self.nodes.resize(n, Node::EMPTY);
        self.node_filters.resize(n, [0; 4]);
    }
    fn reserve_nodes(&mut self, n: usize) -> Result<(), PhysicsError> {
        reserve(&mut self.nodes, n)?;
        reserve(&mut self.node_filters, n)
    }
    fn swap_remove_node(&mut self, i: usize) {
        self.nodes.swap_remove(i);
        self.node_filters.swap_remove(i);
    }
    fn copy_node(&mut self, src: &Tree, i: usize) {
        self.nodes[i] = src.nodes[i];
        self.node_filters[i] = src.node_filters[i];
    }
}

include!("dynamic.rs");

impl Manager {
    /// Visit candidate IDs nearest first within each node. Return a conservative
    /// upper bound on the closest refined distance to prune later candidates.
    /// The caller retains the exact hit and resolves equal-distance ties.
    pub fn visit_ray_closest(
        &self,
        ray: Ray3d,
        filter: CollisionFilter,
        mode: SimdMode,
        mut refine: impl FnMut(u32) -> Option<f32>,
    ) {
        self.committed().visit_ray(ray, filter, mode, |leaf, _, _| {
            refine(leaf.leaf_id).map_or(VisitControl::Continue, VisitControl::Clip)
        });
    }
    /// Visit candidate IDs nearest first along a Minkowski-inflated linear AABB sweep
    /// `[bounds + t * dir]` for `t` in `[0.0, max_t]`. Return a conservative upper bound on
    /// the closest refined parameter to prune farther subtrees dynamically.
    pub fn visit_aabb_sweep_closest(
        &self,
        bounds: Aabb3,
        dir: Vec3,
        max_t: f32,
        filter: CollisionFilter,
        mode: SimdMode,
        refine: impl FnMut(u32) -> Option<f32>,
    ) {
        self.committed()
            .visit_aabb_sweep_closest(bounds, dir, max_t, filter, mode, refine);
    }
}
#[inline(always)]
fn contains_aabb(outer: Aabb3, inner: Aabb3) -> bool {
    inner.min.x >= outer.min.x
        && inner.min.y >= outer.min.y
        && inner.min.z >= outer.min.z
        && inner.max.x <= outer.max.x
        && inner.max.y <= outer.max.y
        && inner.max.z <= outer.max.z
}

fn surface_cost(b: Aabb3) -> f64 {
    let x = b.max.x as f64 - b.min.x as f64;
    let y = b.max.y as f64 - b.min.y as f64;
    let z = b.max.z as f64 - b.min.z as f64;
    x * y + y * z + z * x
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bvh::StaticChunkBvh4_3d, math::DVec3};
    fn area(x: f32) -> Aabb3 {
        Aabb3::new(Vec3::new(x, 0., 0.), Vec3::new(x + 1., 1., 1.))
    }

    #[test]
    fn dynamic_bvh3d_batched_refit_matches_leaf_refit_bit_exact() {
        let mut tree = DynamicBvh4_3d::default();
        let ids: Vec<_> = (0..1024)
            .map(|i| {
                tree.insert_proxy(
                    area(i as f32),
                    Vec3::ZERO,
                    CollisionFilter::new(1 << (i % 16), !(1 << (i % 12))),
                    i,
                    i as u64,
                )
                .unwrap()
            })
            .collect();
        tree.commit_updates(1.);
        let mut reference = (*tree.front).clone();
        let quality = tree.quality_cost.to_bits();
        for tick in 0..5 {
            let expected = &mut reference;
            for (i, &id) in ids.iter().enumerate() {
                if (i + tick) % 4 == 0 {
                    continue;
                }
                let updated = area(i as f32 + (tick + 1) as f32 * 0.5);
                assert!(tree.try_update_proxy(id, updated, Vec3::ZERO).unwrap());
                let proxy = tree.proxy(id).unwrap();
                expected.refit(proxy.leaf, proxy.fat_aabb, &tree.links);
            }
            tree.commit_updates(1.);
            let actual = &tree.front;
            assert_eq!(tree.quality_cost.to_bits(), quality);
            assert_eq!(actual.nodes, expected.nodes);
            assert_eq!(actual.node_filters, expected.node_filters);
            assert_eq!(actual.root_filter, expected.root_filter);
            assert_eq!(actual.root_bounds, expected.root_bounds);
            assert_eq!(
                tree_cost(&tree.front).to_bits(),
                tree_cost(&reference).to_bits()
            );
            assert!(tree.dirty_nodes.iter().all(|&v| v == 0));
            for x in [1., 300., 715., 1024.] {
                let ray = Ray3d {
                    origin: Vec3::new(x, 2., 0.5),
                    dir: -Vec3::Y,
                    max_t: 4.,
                };
                let query = |tree: &Bvh4Tree3d| {
                    let mut hits = Vec::new();
                    tree.query_aabb(area(x), CollisionFilter::ALL, SimdMode::Auto, &mut hits);
                    (
                        hits,
                        tree.cast_ray(ray, CollisionFilter::ALL, SimdMode::Auto, |_, t, _| Some(t)),
                    )
                };
                assert_eq!(query(&tree.front), query(&reference));
            }
        }
    }

    fn check_filters(tree: &Tree, index: usize) -> CollisionFilter {
        let node = &tree.nodes[index];
        let mut union = CollisionFilter::NONE;
        for (slot, &child) in node.child_id.iter().enumerate() {
            if child == EMPTY_SLOT {
                assert_eq!(tree.node_filters[index][slot], 0);
                assert_eq!(node.memberships[slot], 0);
                continue;
            }
            let i = (child & CHILD_INDEX_MASK) as usize;
            let filter = if child & IS_LEAF_BIT != 0 {
                tree.leaves[i].filter
            } else {
                check_filters(tree, i)
            };
            assert_eq!(
                child & ALL_FILTERS_OPEN_BIT != 0,
                filter.filters == u32::MAX
            );
            assert_eq!(tree.node_filters[index][slot], filter.filters);
            assert_eq!(node.memberships[slot], filter.memberships);
            union.memberships |= filter.memberships;
            union.filters |= filter.filters;
        }
        union
    }

    #[test]
    fn rebuild_then_sparse_edit_clears_unused_filters_and_repairs_tags() {
        let mut tree = DynamicBvh4_3d::default();
        let narrow = CollisionFilter::new(1, 1);
        let insert = |tree: &mut DynamicBvh4_3d, i, filter| {
            tree.insert_proxy(area(0.), Vec3::ZERO, filter, i, i as u64)
                .unwrap()
        };
        for i in 0..12 {
            insert(&mut tree, i, CollisionFilter::ALL);
        }
        tree.commit_updates(1.);
        while let Some(id) = tree.active_proxy(0) {
            assert!(tree.remove_proxy(id));
        }
        for i in 0..8 {
            insert(&mut tree, i, narrow);
        }
        tree.commit_updates(1.);
        assert_eq!(tree.front.root_filter(), narrow);
        let id = tree.proxy_for_leaf(0).unwrap();
        tree.remove_proxy(id);
        tree.commit_sparse_updates();
        assert_eq!(tree.front.root_filter(), narrow);
        for filter in [CollisionFilter::ALL, narrow] {
            let id = insert(&mut tree, 9, filter);
            tree.commit_sparse_updates();
            for buffer in [&tree.front, tree.back.as_ref().unwrap()] {
                let t = buffer;
                assert_eq!(check_filters(t, 0), buffer.root_filter());
                assert_eq!(buffer.root_filter(), filter);
            }
            tree.remove_proxy(id);
            tree.commit_sparse_updates();
            assert_eq!(tree.front.root_filter(), narrow);
        }
        assert_eq!(tree.rebuild_count(), 2);
    }

    #[test]
    fn checked_updates_distinguish_containment_escape_and_failure() {
        let mut tree = DynamicBvh4_3d::new(0.25);
        let id = tree
            .insert_proxy(area(0.), Vec3::ZERO, CollisionFilter::ALL, 1, 1)
            .unwrap();
        tree.commit_updates(1.);
        let fat = tree.proxy(id).unwrap().fat_aabb;
        assert_eq!(tree.try_update_proxy(id, area(0.1), Vec3::ZERO), Ok(false));
        for (tight, d, error) in [
            (area(1.), Vec3::splat(f32::NAN), PhysicsError::NonFinite),
            (
                Aabb3::new(Vec3::X, Vec3::ZERO),
                Vec3::ZERO,
                PhysicsError::DegenerateShape,
            ),
        ] {
            assert_eq!(tree.try_update_proxy(id, tight, d), Err(error));
            assert_eq!(tree.proxy(id).unwrap().tight_aabb, area(0.1));
            assert_eq!(tree.proxy(id).unwrap().fat_aabb, fat);
            assert!(tree.pending.is_empty());
        }
        assert_eq!(tree.try_update_proxy(id, area(2.), Vec3::ZERO), Ok(true));
        assert_eq!(tree.pending, [id]);
        let large = area(f32::MAX);
        assert_eq!(
            tree.try_update_proxy(id, large, Vec3::splat(f32::MAX)),
            Ok(true)
        );
        assert_eq!(tree.proxy(id).unwrap().fat_aabb, large);
        tree.remove_proxy(id);
        assert_eq!(
            tree.try_update_proxy(id, area(3.), Vec3::ZERO),
            Err(PhysicsError::InvalidHandle)
        );
    }

    #[test]
    fn checked_mount_rejects_dynamic_but_legacy_chunk_still_rebases() {
        let mut tree = DynamicBvh4_3d::default();
        tree.insert_proxy(area(2.), Vec3::ZERO, CollisionFilter::ALL, 5, 7)
            .unwrap();
        tree.commit_updates(1.);
        let origin = DVec3::new(1.0e11, 0., 0.);
        let dynamic = StaticChunkBvh4_3d {
            origin,
            tree: tree.snapshot(),
        };
        assert!(!dynamic.is_static_blas());
        assert_eq!(
            StaticChunkBvh4_3d::try_from_tree(origin, tree.snapshot()).unwrap_err(),
            PhysicsError::InvalidHandle
        );
        let sah = Arc::new(Bvh4Tree3d::build_sah(tree.front.leaves().to_vec()));
        let chunk = StaticChunkBvh4_3d::try_from_tree(origin, sah).unwrap();
        assert!(chunk.is_static_blas());
        let cast = |chunk: &StaticChunkBvh4_3d| {
            chunk.cast_ray_f64_rebased(
                DVec3::new(0., 0.5, 0.5),
                Vec3::X,
                2.0e11,
                CollisionFilter::ALL,
                SimdMode::Auto,
                |_, _, t, _| Some(t),
            )
        };
        assert_eq!(cast(&dynamic), cast(&chunk));
        assert_eq!(cast(&dynamic).unwrap().t, 1.0e11 + 2.);
    }

    #[test]
    fn closest_visits_equal_entries_and_prunes_farther_leaves() {
        let mut tree = DynamicBvh4_3d::default();
        for i in (0..64).rev() {
            tree.insert_proxy(
                area((i / 2) as f32 * 2.),
                Vec3::ZERO,
                CollisionFilter::ALL,
                i,
                u64::from(i),
            )
            .unwrap();
        }
        tree.commit_updates(1.);
        let snapshot = tree.snapshot();
        let ray = Ray3d {
            origin: Vec3::new(-21., 0.5, 0.5),
            dir: Vec3::X * 7.,
            max_t: 20.,
        };
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let mut visits = Vec::new();
            tree.visit_ray_closest(ray, CollisionFilter::ALL, mode, |id| {
                assert_eq!(Arc::strong_count(&snapshot), 2);
                visits.push(id);
                Some(3.)
            });
            visits.sort_unstable();
            assert_eq!(visits, [0, 1]);
        }
    }
    #[test]
    fn ray_crossing_opposite_extremes_has_finite_entry() {
        let mut tree = DynamicBvh4_3d::default();
        tree.insert_proxy(area(2.0e38), Vec3::ZERO, CollisionFilter::ALL, 1, 1)
            .unwrap();
        tree.commit_updates(1.);
        let ray = Ray3d {
            origin: Vec3::new(-2.0e38, 0.5, 0.5),
            dir: Vec3::new(2.0e38, 0., 0.),
            max_t: 3.,
        };
        let hit = tree
            .front
            .cast_ray(ray, CollisionFilter::ALL, SimdMode::Auto, |_, t, _| Some(t));
        assert_eq!(hit.map(|h| h.t), Some(2.));
    }
    #[test]
    fn sparse_churn_preserves_leaf_map_filters_and_snapshots() {
        let mut tree = DynamicBvh4_3d::default();
        let mut ids = Vec::new();
        for i in 0..128 {
            ids.push(
                tree.insert_proxy(
                    area(i as f32),
                    Vec3::ZERO,
                    CollisionFilter::ALL,
                    i,
                    i as u64,
                )
                .unwrap(),
            );
        }
        tree.commit_sparse_updates();
        for step in 0..30 {
            for i in 0..8 {
                assert!(tree.remove_proxy(ids[(step * 7 + i) % 128]));
            }
            tree.commit_sparse_updates();
            assert_eq!(tree.snapshot().leaf_count(), 120);
            // The first deletion batch relocates all-open leaves by swap removal.
            let t = &tree.front;
            assert_eq!(check_filters(t, 0), tree.front.root_filter());
            for i in 0..8 {
                let k = (step * 7 + i) % 128;
                ids[k] = tree
                    .insert_proxy(
                        area(-(k as f32)),
                        Vec3::ZERO,
                        CollisionFilter::new(2, 4),
                        k as u32,
                        k as u64,
                    )
                    .unwrap();
            }
            tree.commit_sparse_updates();
            let snap = tree.snapshot();
            for &id in &ids {
                let p = tree.proxy(id).unwrap();
                assert_eq!(snap.leaves()[p.leaf].leaf_id, p.leaf_id);
                assert_eq!(tree.proxy_for_leaf(p.leaf), Some(id));
            }
            let rebuilt = Bvh4Tree3d::build_sah(snap.leaves().to_vec());
            assert_eq!(snap.root_bounds(), rebuilt.root_bounds());
            assert_eq!(snap.root_filter(), rebuilt.root_filter());
            for filter in [
                CollisionFilter::ALL,
                CollisionFilter::new(4, 2),
                CollisionFilter::new(1, 1),
            ] {
                let query = |tree: &Bvh4Tree3d| {
                    let mut out = Vec::new();
                    tree.query_aabb(area(-(step as f32)), filter, SimdMode::Auto, &mut out);
                    out.sort_unstable();
                    out
                };
                assert_eq!(query(&snap), query(&rebuilt));
            }
        }
        assert_eq!(tree.rebuild_count(), 1);
        let pinned = tree.snapshot();
        tree.remove_proxy(ids[0]);
        tree.commit_sparse_updates();
        assert_eq!(pinned.leaf_count(), 128);
        assert_eq!(tree.snapshot().leaf_count(), 127);
    }
    #[test]
    fn sparse_escape_and_rebuild_match_brute_force() {
        let mut tree = DynamicBvh4_3d::new(0.2);
        let mut ids = Vec::new();
        for i in 0..100 {
            let filter = CollisionFilter::new(1 << (i % 3), if i % 5 == 0 { 1 } else { 7 });
            ids.push(
                tree.insert_proxy(area(i as f32 * 0.6), Vec3::ZERO, filter, 100 - i, i as u64)
                    .unwrap(),
            );
        }
        tree.commit_updates(0.35);
        let first = tree.snapshot();
        let old_nodes = first.nodes().to_vec();
        let mut pairs = Vec::new();
        for frame in 0..20 {
            let n = if frame % 5 == 0 { 60 } else { 7 };
            for i in 0..n {
                let id = ids[(frame + 7 * i) % 100];
                let tight = area(((frame * 17 + i * 13) % 100) as f32 * 0.45);
                tree.try_update_proxy(id, tight, Vec3::new(-0.4, 0., 0.))
                    .unwrap();
                assert!(!tree.try_update_proxy(id, tight, Vec3::ZERO).unwrap());
            }
            tree.commit_updates(0.35);
            let snap = tree.snapshot();
            let mut expected = Vec::new();
            for &id in tree.moved_proxies() {
                let a = tree.proxy(id).unwrap();
                assert_eq!(
                    tree.proxy_for_leaf(tree.leaf_for_proxy(id).unwrap()),
                    Some(id)
                );
                for &other in &ids {
                    let b = tree.proxy(other).unwrap();
                    if id != other
                        && a.filter.matches(b.filter)
                        && a.fat_aabb.intersects(b.fat_aabb)
                    {
                        expected.push((a.leaf_id.min(b.leaf_id), a.leaf_id.max(b.leaf_id)));
                    }
                }
            }
            expected.sort_unstable();
            expected.dedup();
            for mode in [SimdMode::Scalar4, SimdMode::Auto] {
                tree.query_moved_self_pairs(mode, &mut pairs);
                assert_eq!(pairs, expected);
            }
            let rebuilt = Bvh4Tree3d::build_sah(snap.leaves().to_vec());
            assert_eq!(snap.root_bounds(), rebuilt.root_bounds());
            let ray = Ray3d {
                origin: Vec3::new(-1., 0.5, 0.5),
                dir: Vec3::X,
                max_t: 100.,
            };
            let cast = |t: &Bvh4Tree3d| {
                t.cast_ray(ray, CollisionFilter::ALL, SimdMode::Auto, |_, t, _| Some(t))
            };
            assert_eq!(cast(&snap), cast(&rebuilt));
        }
        assert_eq!(first.nodes(), old_nodes);
        assert!(tree.remove_proxy(ids[0]));
        assert!(!tree.remove_proxy(ids[0]));
        assert_eq!(tree.active_index(ids[99]), Some(0));
        let mut saved = DynamicBvh4_3d::default();
        tree.copy_into(&mut saved);
        tree.commit_updates(0.35);
        saved.commit_updates(0.35);
        assert_eq!(tree.snapshot().leaf_count(), 99);
        assert_eq!(tree.snapshot().leaves(), saved.snapshot().leaves());
        assert!(tree.moved_proxies().is_empty());
    }
    #[test]
    fn fifty_thousand_sleepers_only_two_hundred_query_seeds() {
        let mut tree = DynamicBvh4_3d::new(0.1);
        for i in 0..50200 {
            tree.insert_proxy(
                area(i as f32 * 4.),
                Vec3::ZERO,
                CollisionFilter::ALL,
                i,
                i as u64,
            )
            .unwrap();
        }
        tree.commit_updates(0.35);
        let spare = Arc::as_ptr(tree.back.as_ref().unwrap());
        let sleeping = tree.snapshot();
        let captured = tree.snapshot();
        assert!(Arc::ptr_eq(&sleeping, &captured));
        assert_eq!(Arc::strong_count(&sleeping), 3);
        for i in 0..200 {
            let id = DynamicProxyId(50000 + i);
            assert!(
                tree.try_update_proxy(id, area(i as f32 * 4.), Vec3::ZERO)
                    .unwrap()
            );
        }
        tree.commit_updates(0.35);
        assert_eq!(Arc::as_ptr(&tree.front), spare);
        assert_eq!(tree.moved_proxies().len(), 200);
        assert_eq!(tree.moved_leaves.len(), 200);
        let mut out = Vec::new();
        tree.query_moved_self_pairs(SimdMode::Auto, &mut out);
        assert_eq!(out, (0..200).map(|i| (i, i + 50000)).collect::<Vec<_>>());
        tree.query_moved_vs_tree(&sleeping, SimdMode::Auto, &mut out);
        assert_eq!(out, (0..200).map(|i| (i + 50000, i)).collect::<Vec<_>>());
        tree.commit_updates(0.35);
        tree.query_moved_self_pairs(SimdMode::Auto, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn static_chunk_remains_a_cross_query_target() {
        let chunk = StaticChunkBvh4_3d::prepare(
            DVec3::new(100_000_000.0, 0.0, 0.0),
            alloc::vec![Bvh4Leaf3d {
                leaf_id: 3,
                tie_key: 1,
                bounds: area(2.),
                filter: CollisionFilter::ALL
            }],
        );
        let hit = chunk
            .cast_ray_f64_rebased(
                DVec3::new(99_950_000.0, 0.0, 0.0),
                Vec3::X,
                60_000.0,
                CollisionFilter::ALL,
                SimdMode::Auto,
                |_, _, t, _| Some(t),
            )
            .unwrap();
        assert!(crate::math::abs_f64(hit.t - 50_002.0) < 1.0e-4);
        let mut tree = DynamicBvh4_3d::new(0.1);
        tree.insert_proxy(area(2.), Vec3::ZERO, CollisionFilter::ALL, 7, 1)
            .unwrap();
        tree.commit_updates(0.35);
        let mut out = Vec::new();
        tree.query_moved_vs_tree(&chunk.tree, SimdMode::Auto, &mut out);
        assert_eq!(out, [(7, 3)]);
    }

    #[test]
    fn containment_and_reused_slots_preserve_published_metadata() {
        let mut tree = DynamicBvh4_3d::new(0.25);
        let id = tree
            .insert_proxy(area(1.), Vec3::X, CollisionFilter::ALL, 5, 5)
            .unwrap();
        tree.commit_updates(0.35);
        let snapshot = tree.snapshot();
        let fat = tree.proxy(id).unwrap().fat_aabb;
        assert!(!tree.try_update_proxy(id, area(2.), Vec3::X).unwrap());
        assert_eq!(tree.proxy(id).unwrap().tight_aabb, area(2.));
        assert_eq!(tree.proxy(id).unwrap().fat_aabb, fat);
        assert_eq!(
            tree.try_update_proxy(id, area(f32::NAN), Vec3::ZERO),
            Err(PhysicsError::NonFinite)
        );
        tree.commit_updates(0.35);
        assert!(Arc::ptr_eq(&snapshot, &tree.snapshot()));
        assert!(tree.moved_proxies().is_empty());
        tree.remove_proxy(id);
        let replacement = tree
            .insert_proxy(area(7.), Vec3::ZERO, CollisionFilter::ALL, 9, 9)
            .unwrap();
        assert_eq!(replacement, id);
        assert_eq!(tree.proxy_for_leaf(0), None);
        tree.commit_updates(0.35);
        assert_eq!(snapshot.leaves()[0].leaf_id, 5);
        assert_eq!(tree.snapshot().leaves()[0].leaf_id, 9);
    }

    #[test]
    fn aabb_sweep_closest_prunes_farther_layers_and_respects_zero_filter_leaves() {
        let mut tree = DynamicBvh4_3d::default();
        // 4 stacked layers along Y at y = 0, -4, -8, -12, plus a zero-mask leaf above at y = 4.
        tree.insert_proxy(
            Aabb3::new(Vec3::new(-0.5, 3.5, -0.5), Vec3::new(0.5, 4.5, 0.5)),
            Vec3::ZERO,
            CollisionFilter::new(1, 0),
            999,
            0,
        )
        .unwrap();
        for layer in 0..4u32 {
            let y = -(layer as f32) * 4.0;
            for x in 0..8u32 {
                let cx = (x as f32) * 2.0;
                let id = layer * 100 + x;
                tree.insert_proxy(
                    Aabb3::new(
                        Vec3::new(cx - 0.5, y - 0.5, -0.5),
                        Vec3::new(cx + 0.5, y + 0.5, 0.5),
                    ),
                    Vec3::ZERO,
                    CollisionFilter::new(1, 3),
                    id,
                    u64::from(id),
                )
                .unwrap();
            }
        }
        tree.commit_updates(1.0);

        let qbox = Aabb3::new(Vec3::new(-0.2, 5.5, -0.2), Vec3::new(0.2, 6.5, 0.2));
        let dir = Vec3::new(0.0, -20.0, 0.0);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let mut visited = Vec::new();
            tree.visit_aabb_sweep_closest(qbox, dir, 1.0, CollisionFilter::ALL, mode, |id| {
                visited.push(id);
                // Top valid layer is id == 0 at y = 0.5 -> entry t = (5.5 - 0.5) / 20.0 = 0.25.
                (id == 0).then_some(0.25)
            });
            assert!(
                visited.contains(&0),
                "must visit top layer box: {visited:?}"
            );
            assert!(
                !visited.contains(&999),
                "zero-filter leaf must be rejected: {visited:?}"
            );
            assert!(
                !visited.contains(&200) && !visited.contains(&300),
                "deep layers must be pruned after top hit: {visited:?}"
            );
        }
    }
    #[test]
    fn tiny_nonzero_direction_crosses_slab() {
        let bounds = Aabb3::new(Vec3::new(0.5, -1.0, -1.0), Vec3::new(1.5, 1.0, 1.0));
        let mut dynamic = DynamicBvh4_3d::default();
        dynamic
            .insert_proxy(bounds, Vec3::ZERO, CollisionFilter::ALL, 17, 0)
            .unwrap();
        dynamic.commit_sparse_updates();
        let tree = &dynamic.front;
        for mode in [SimdMode::Scalar4, SimdMode::Wide4] {
            let ray = Ray3d {
                origin: Vec3::ZERO,
                dir: Vec3::new(1.0e-20, -0.0, 0.0),
                max_t: 1.0e20,
            };
            let hit = tree
                .cast_ray(ray, CollisionFilter::ALL, mode, |_, t, _| Some(t))
                .unwrap();
            assert_eq!(hit.leaf_id, 17);
            assert!(hit.t > 0.0 && hit.t <= ray.max_t);
            let point = Aabb3::new(ray.origin, ray.origin);
            let sweep = tree
                .cast_aabb_sweep(
                    point,
                    ray.dir,
                    ray.max_t,
                    CollisionFilter::ALL,
                    mode,
                    |_, t, _| Some(t),
                )
                .unwrap();
            assert_eq!(hit, sweep);
            let stationary = Ray3d {
                dir: Vec3::ZERO,
                ..ray
            };
            assert!(
                tree.cast_ray(stationary, CollisionFilter::ALL, mode, |_, t, _| Some(t))
                    .is_none()
            );
        }
    }
    #[test]
    fn proxy_contains_and_contained_tight_update() {
        let mut tree = DynamicBvh4_3d::new(0.25);
        let b0 = Aabb3::new(Vec3::ZERO, Vec3::ONE);
        let id = tree
            .insert_proxy(b0, Vec3::ZERO, CollisionFilter::ALL, 3, 3)
            .unwrap();
        tree.commit_updates(1.0);
        let inside = Aabb3::new(Vec3::splat(0.1), Vec3::splat(1.1));
        assert!(tree.proxy_contains(id, inside));
        assert!(tree.try_update_proxy_tight_contained(id, inside));
        assert_eq!(tree.proxy(id).unwrap().tight_aabb, inside);
        let escaped = Aabb3::new(Vec3::splat(0.5), Vec3::splat(1.5));
        assert!(!tree.proxy_contains(id, escaped));
        assert!(!tree.try_update_proxy_tight_contained(id, escaped));
        assert_eq!(tree.try_update_proxy(id, escaped, Vec3::ZERO), Ok(true));
        assert_eq!(tree.proxy(id).unwrap().tight_aabb, escaped);
    }
}
