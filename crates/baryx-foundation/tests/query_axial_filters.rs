//! Axial and overlap traversal must reject both kinds of closed leaf masks.
use baryx_foundation::{
    bvh::{Bvh4Leaf2d, Bvh4Tree2d, CollisionFilter},
    math::{Aabb2, Vec2},
    simd::SimdMode,
};
#[test]
fn open_query_respects_closed_masks_and_inclusive_ties() {
    let area = Aabb2::new(-Vec2::X, Vec2::X);
    let leaves = (0..48)
        .map(|leaf_id| Bvh4Leaf2d {
            bounds: area,
            leaf_id,
            tie_key: leaf_id.into(),
            filter: match leaf_id % 4 {
                0 => CollisionFilter::new(1, 0),
                1 => CollisionFilter::new(0, 1),
                2 => CollisionFilter::new(1, 2),
                _ => CollisionFilter::new(2, 1),
            },
        })
        .collect();
    let tree = Bvh4Tree2d::build_sah(leaves);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        for f in [
            CollisionFilter::ALL,
            CollisionFilter::new(2, 1),
            CollisionFilter::NONE,
        ] {
            let mut expected: Vec<_> = tree
                .leaves()
                .iter()
                .filter(|l| l.filter.matches(f))
                .map(|l| l.leaf_id)
                .collect();
            expected.sort_unstable();
            let mut hits = Vec::new();
            tree.query_aabb_with(area, f, mode, |id| hits.push(id));
            hits.sort_unstable();
            assert_eq!(hits, expected);
            for d in [Vec2::Y, -Vec2::Y, Vec2::X, -Vec2::X] {
                hits.clear();
                tree.visit_aabb_sweep_closest(Aabb2::new(-d, -d), d, 2., f, mode, |id| {
                    hits.push(id);
                    Some(1.)
                });
                hits.sort_unstable();
                assert_eq!(hits, expected);
            }
        }
    }
}
