//! Independent live records, exact axis rays and raw query order for both dimensions.
#![forbid(unsafe_code)]
use baryx_foundation::{
    bvh::*,
    math::{Aabb2, Aabb3, Vec2, Vec3},
    simd::SimdMode,
};

fn point2(x: f32, y: f32, _: f32) -> Vec2 {
    Vec2::new(x, y)
}
fn point3(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

macro_rules! suite {
    ($name:ident, $manager:ident, $leaf:ident, $area:ident, $ray:ident, $point:ident,
        [$($axis:ident),+], [$($field:ident),+]) => {
        mod $name {
            use super::*;

            fn make(id: u32, at: u32) -> $leaf {
                let lo = $point((at % 250) as f32 * 2., (at / 250 % 200) as f32 * 2.,
                    (at % 13) as f32 * 2.);
                $leaf {
                    bounds: $area::new(lo, lo + $point(1., 1., 1.)),
                    leaf_id: id,
                    tie_key: (id % 17) as u64,
                    filter: CollisionFilter::new(1 << (id % 4), if id.is_multiple_of(7) { 3 } else { u32::MAX }),
                }
            }

            // Hash the published layout, including unused lanes, without struct padding.
            fn digest(tree: &$manager) -> blake3::Hash {
                let mut h = blake3::Hasher::new();
                for n in tree.committed().nodes() {
                    $(for v in n.$field { h.update(&v.to_le_bytes()); })+
                }
                for l in tree.committed().leaves() {
                    $(h.update(&l.bounds.min.$axis.to_bits().to_le_bytes());
                      h.update(&l.bounds.max.$axis.to_bits().to_le_bytes());)+
                    h.update(&l.leaf_id.to_le_bytes());
                    h.update(&l.tie_key.to_le_bytes());
                    h.update(&l.filter.filters.to_le_bytes());
                    h.update(&l.filter.memberships.to_le_bytes());
                }
                h.finalize()
            }

            fn storm(mode: SimdMode) -> (blake3::Hash, Vec<Vec<u32>>) {
                let mut tree = $manager::default();
                tree.reserve(51_000).unwrap();
                let mut live: Vec<_> = (0..50_000).map(|i| {
                    let l = make(i, i);
                    (tree.insert_leaf(l).unwrap(), l)
                }).collect();
                tree.commit_sparse_updates();
                let cold = tree.rebuild_count();
                assert_eq!(cold, 1);
                let mut orders = Vec::new();
                for tick in 0..50_u32 {
                    let previous = tree.snapshot();
                    let old_len = live.len();
                    // Start at exactly +1, then grow every frame. Exercise both
                    // relocated tail slots and immediate reuse of removed proxies.
                    for j in 0..if tick == 0 { 9 } else { 2 } {
                        let index = ((tick * 967 + j * 733) as usize) % live.len();
                        let (id, _) = live.swap_remove(index);
                        assert!(tree.remove_leaf(id));
                    }
                    let at = (tick * 997 + 317) % 50_000;
                    for j in 0..10 {
                        let l = make(50_000 + tick * 10 + j, at + j / 2);
                        live.push((tree.insert_leaf(l).unwrap(), l));
                    }
                    for j in 0..4 {
                        let (id, l) = &mut live[(tick * 857 + j * 53) as usize];
                        l.bounds = make(l.leaf_id, at + j + 4).bounds;
                        tree.update_leaf(*id, l.bounds).unwrap();
                    }
                    tree.commit_sparse_updates();
                    assert_eq!(tree.rebuild_count(), cold);
                    assert_eq!(previous.leaf_count(), old_len);
                    let t = tree.committed();
                    assert_eq!(t.leaf_count(), live.len());
                    let center = make(0, at).bounds.min + $point(0.5, 0.5, 0.5);
                    let pad = $point(20., 5., 15.);
                    let area = $area::new(center - pad, center + pad);
                    let filter = if tick % 2 == 0 { CollisionFilter::ALL } else { CollisionFilter::new(4, 5) };
                    let mut hits = Vec::new();
                    t.query_aabb(area, filter, mode, &mut hits);
                    orders.push(hits.clone());
                    hits.sort_unstable();
                    let mut expected = Vec::new();
                    let sign = if tick % 3 == 0 { -1. } else { 1. };
                    let dir = $point(sign, 0., 0.);
                    let ray = $ray { origin: center - dir * 16., dir, max_t: 48. };
                    let mut nearest = None;
                    for (_, l) in &live {
                        if !filter.matches(l.filter) { continue; }
                        if area.intersects(l.bounds) { expected.push(l.leaf_id); }
                        let b = l.bounds;
                        let x = if sign > 0. { b.min.x } else { b.max.x };
                        let entry = baryx_foundation::math::max_f32((x - ray.origin.x) * sign, 0.);
                        let pt = ray.origin + dir * entry;
                        if entry <= ray.max_t && $(pt.$axis >= b.min.$axis && pt.$axis <= b.max.$axis)&&+ {
                            let key = (entry.to_bits(), l.tie_key, l.leaf_id);
                            nearest = Some(nearest.map_or(key, |old| key.min(old)));
                        }
                    }
                    expected.sort_unstable();
                    assert_eq!(hits, expected, "tick {tick}");
                    let mut visits = Vec::new();
                    let hit = t.cast_ray(ray, filter, mode, |l, entry, _| {
                        visits.push(l.leaf_id);
                        Some(entry)
                    });
                    orders.push(visits);
                    assert_eq!(hit.map(|h| (h.t.to_bits(), h.tie_key, h.leaf_id)), nearest, "tick {tick}");
                }
                for (id, leaf) in live {
                    let i = tree.leaf_for_proxy(id).unwrap();
                    assert_eq!(tree.proxy_for_leaf(i), Some(id));
                    assert_eq!(tree.committed().leaves()[i], leaf);
                }
                (digest(&tree), orders)
            }

            #[test]
            fn sleep_wake_50k() {
                let baseline = storm(SimdMode::Scalar4);
                for mode in [SimdMode::Wide4, SimdMode::Auto] {
                    let (layout, order) = storm(mode);
                    assert_eq!(baseline.0, layout);
                    assert_eq!(baseline.1, order);
                }
            }

            #[test]
            fn skewed_growth_collapse_and_snapshot_replay() {
                let mut tree = $manager::default();
                tree.reserve(4096).unwrap();
                let mut ids = vec![];
                for i in 0..4096 {
                    ids.push(tree.insert_leaf(make(i, 0)).unwrap());
                    tree.commit_sparse_updates();
                }
                let pinned = tree.snapshot();
                let all = make(0, 0).bounds;
                let mut hits = Vec::new();
                for i in 0..4096 {
                    let id = ids.swap_remove((i * 37) % ids.len());
                    assert!(tree.remove_leaf(id));
                    tree.commit_sparse_updates();
                    if i % 257 == 0 {
                        hits.clear();
                        tree.committed().query_aabb(all, CollisionFilter::ALL, SimdMode::Auto, &mut hits);
                        hits.sort_unstable();
                        let mut expected: Vec<_> = ids.iter().map(|id| id.0).collect();
                        expected.sort_unstable();
                        assert_eq!(hits, expected);
                    }
                }
                assert_eq!(tree.committed().node_count(), 0);
                assert_eq!(tree.committed().root_filter(), CollisionFilter::NONE);
                assert_eq!(tree.committed().root_bounds(), $area::EMPTY);
                assert_eq!(pinned.leaf_count(), 4096);
                drop(pinned);
                for i in 0..1024 { tree.insert_leaf(make(i, i)).unwrap(); }
                tree.commit_sparse_updates();
                let first = tree.snapshot();
                tree.insert_leaf(make(1024, 0)).unwrap();
                tree.commit_sparse_updates();
                let second = tree.snapshot();
                tree.insert_leaf(make(1025, 0)).unwrap();
                tree.commit_sparse_updates();
                assert_eq!(tree.rebuild_count(), 1);
                for (t, expected) in [(&first, 1), (&second, 2), (&tree.snapshot(), 3)] {
                    hits.clear();
                    t.query_aabb(all, CollisionFilter::ALL, SimdMode::Auto, &mut hits);
                    assert_eq!(hits.len(), expected);
                }
            }
        }
    };
}

suite!(
    two,
    DynamicBvh4_2d,
    Bvh4Leaf2d,
    Aabb2,
    Ray2d,
    point2,
    [x, y],
    [min_x, min_y, max_x, max_y, child_id, memberships, filters]
);
suite!(
    three,
    DynamicBvh4_3d,
    Bvh4Leaf3d,
    Aabb3,
    Ray3d,
    point3,
    [x, y, z],
    [
        min_x,
        min_y,
        min_z,
        max_x,
        max_y,
        max_z,
        child_id,
        memberships
    ]
);

#[path = "support/churn.rs"]
mod churn;

#[test]
fn reserved_churn_reuses_publication_storage() {
    churn::churn(|run| run());
}
