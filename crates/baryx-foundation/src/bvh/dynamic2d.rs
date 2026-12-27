//! Incremental 2D broadphase with inline filter masks.
#![warn(missing_docs)]
use super::{
    ALL_FILTERS_OPEN_BIT, Bvh4BuildScratch2d as Scratch, Bvh4Leaf2d as Leaf, Bvh4Node2d as Node,
    Bvh4Tree2d as Tree, CHILD_INDEX_MASK, CollisionFilter, DynamicProxyId, EMPTY_SLOT, IS_LEAF_BIT,
};
use crate::{
    PhysicsError,
    math::{Aabb2 as Area, Vec2 as Vector},
    simd::SimdMode,
};
use Tree as RefitTree;
use Tree as SahTree;
use alloc::{sync::Arc, vec::Vec};

pub use Manager as DynamicBvh4_2d;
pub use Proxy as DynamicProxy2d;

fn contains_aabb(outer: Area, inner: Area) -> bool {
    inner.min.x >= outer.min.x
        && inner.min.y >= outer.min.y
        && inner.max.x <= outer.max.x
        && inner.max.y <= outer.max.y
}

fn surface_cost(b: Area) -> f64 {
    (b.max.x as f64 - b.min.x as f64) + (b.max.y as f64 - b.min.y as f64)
}

fn bounds(n: &Node, s: usize) -> Area {
    Area::new(
        Vector::new(n.min_x[s], n.min_y[s]),
        Vector::new(n.max_x[s], n.max_y[s]),
    )
}

impl Tree {
    fn writable(&mut self) -> Option<&mut RefitTree> {
        Some(self)
    }
    fn set_root(&mut self, area: Area, filter: CollisionFilter) {
        self.root_bounds = area;
        self.root_filter = filter;
    }
    fn mask(&self, i: usize, slot: usize) -> u32 {
        self.nodes[i].filters[slot]
    }
    fn resize_nodes(&mut self, n: usize) {
        self.nodes.resize(n, Node::EMPTY);
    }
    fn reserve_nodes(&mut self, n: usize) -> Result<(), PhysicsError> {
        reserve(&mut self.nodes, n)
    }
    fn swap_remove_node(&mut self, i: usize) {
        self.nodes.swap_remove(i);
    }
    fn copy_node(&mut self, src: &Tree, i: usize) {
        self.nodes[i] = src.nodes[i];
    }
    // The open tag describes the same union mask as the static SAH builder.
    fn write_child(&mut self, parent: Parent, child: u32, area: Area, filter: CollisionFilter) {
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
        n.max_x[k] = area.max.x;
        n.max_y[k] = area.max.y;
        n.memberships[k] = filter.memberships;
        n.filters[k] = filter.filters;
    }
}

include!("dynamic.rs");
