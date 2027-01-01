use super::*;
/// Stable block slots let edits refit the leaf and its ancestors even when
/// a previously empty or buried block gains a surface.
#[derive(Clone, Debug, Default)]
pub(crate) struct TerrainBvh4 {
    nodes: Vec<Bvh4Node3d>,
    leaves: Vec<Bvh4Leaf3d>,
    pub(crate) root_bounds: Aabb3,
    leaf_parent: Vec<(u32, u8)>,
    node_parent: Vec<(u32, u8)>,
    // Row-major block ordinal to SAH leaf index.
    slots: Vec<usize>,
    #[cfg(test)]
    refits: u64,
}
impl TerrainBvh4 {
    pub(crate) fn try_build_sah(mut leaves: Vec<Bvh4Leaf3d>) -> Result<Self, PhysicsError> {
        for (ordinal, l) in leaves.iter_mut().enumerate() {
            l.tie_key = ordinal as u64;
        }
        let built = Bvh4Tree3d::try_build_sah(leaves)?;
        let mut tree = Self {
            nodes: built.nodes().to_vec(),
            leaves: built.leaves().to_vec(),
            root_bounds: built.root_bounds(),
            leaf_parent: vec![(u32::MAX, 0); built.leaf_count()],
            node_parent: vec![(u32::MAX, 0); built.node_count()],
            slots: vec![0; built.leaf_count()],
            #[cfg(test)]
            refits: 0,
        };
        for (i, l) in tree.leaves.iter().enumerate() {
            tree.slots[l.tie_key as usize] = i;
        }
        for (i, node) in tree.nodes.iter().enumerate() {
            for (lane, id) in node.child_id.into_iter().enumerate() {
                if id == EMPTY_SLOT {
                    continue;
                }
                let table = if id & IS_LEAF_BIT != 0 {
                    &mut tree.leaf_parent
                } else {
                    &mut tree.node_parent
                };
                table[(id & CHILD_INDEX_MASK) as usize] = (i as u32, lane as u8);
            }
        }
        Ok(tree)
    }
    #[inline]
    pub(crate) fn nodes(&self) -> &[Bvh4Node3d] {
        &self.nodes
    }

    #[inline]
    pub(crate) fn leaves(&self) -> &[Bvh4Leaf3d] {
        &self.leaves
    }

    #[cfg(test)]
    pub(crate) fn reset_refits(&mut self) {
        self.refits = 0;
    }
    #[cfg(test)]
    pub(crate) fn refit_count(&self) -> u64 {
        self.refits
    }
    pub(crate) fn refit(&mut self, ordinal: usize, mut b: Aabb3) {
        let idx = self.slots[ordinal];
        if self.leaves[idx].bounds == b {
            return;
        }
        self.leaves[idx].bounds = b;
        #[cfg(test)]
        {
            self.refits += 1;
        }
        let (mut parent, mut lane) = self.leaf_parent[idx];
        while parent != u32::MAX {
            let i = parent as usize;
            let n = &mut self.nodes[i];
            let l = lane as usize;
            if crate::picking::lane(n, l) == b {
                return;
            }
            [n.min_x[l], n.min_y[l], n.min_z[l]] = [b.min.x, b.min.y, b.min.z];
            [n.max_x[l], n.max_y[l], n.max_z[l]] = [b.max.x, b.max.y, b.max.z];
            b = (0..4).fold(Aabb3::EMPTY, |b, l| b.union(crate::picking::lane(n, l)));
            (parent, lane) = self.node_parent[i];
        }
        self.root_bounds = b;
    }
    /// Read-only sparse refit for the voxel preflight API. Overlay only paths
    /// from changed blocks. Each later update sees the earlier sibling edits.
    pub(crate) fn preview(&self, updates: impl Iterator<Item = (usize, Aabb3)>) -> Aabb3 {
        let mut overlay = alloc::collections::BTreeMap::new();
        let mut root = self.root_bounds;
        for (ordinal, mut b) in updates {
            let (mut parent, mut lane) = self.leaf_parent[self.slots[ordinal]];
            while parent != u32::MAX {
                let i = parent as usize;
                overlay.insert((i, lane as usize), b);
                b = (0..4).fold(Aabb3::EMPTY, |b, l| {
                    b.union(
                        overlay
                            .get(&(i, l))
                            .copied()
                            .unwrap_or_else(|| crate::picking::lane(&self.nodes[i], l)),
                    )
                });
                (parent, lane) = self.node_parent[i];
            }
            root = b;
        }
        root
    }
    pub(crate) fn query_aabb_with<F>(&self, aabb: Aabb3, mode: SimdMode, mut visit: F)
    where
        F: FnMut(u32),
    {
        let _ = self.query_aabb_while(aabb, mode, |id| {
            visit(id);
            true
        });
    }
    pub(crate) fn query_aabb_while<F>(&self, aabb: Aabb3, mode: SimdMode, mut visit: F) -> bool
    where
        F: FnMut(u32) -> bool,
    {
        if self.nodes.is_empty()
            || !aabb.min.is_finite()
            || !aabb.max.is_finite()
            || !self.root_bounds.intersects(aabb)
        {
            return true;
        }
        struct TerrainOverlap<'a, F> {
            nodes: &'a [Bvh4Node3d],
            leaves: &'a [Bvh4Leaf3d],
            aabb: Aabb3,
            visit: &'a mut F,
        }
        impl<F: FnMut(u32) -> bool> Simd4Dispatch for TerrainOverlap<'_, F> {
            type Output = bool;
            #[inline(always)]
            fn call<S: Simd4>(self, s: S) -> bool {
                let q_min_x = s.splat_f32(self.aabb.min.x);
                let q_min_y = s.splat_f32(self.aabb.min.y);
                let q_min_z = s.splat_f32(self.aabb.min.z);
                let q_max_x = s.splat_f32(self.aabb.max.x);
                let q_max_y = s.splat_f32(self.aabb.max.y);
                let q_max_z = s.splat_f32(self.aabb.max.z);
                let mut stack = [0u32; 128];
                let mut sp = 1usize;
                while sp != 0 {
                    sp -= 1;
                    let node = &self.nodes[stack[sp] as usize];
                    let ox = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_x), q_max_x),
                        s.cmp_ge(s.load_f32s(&node.max_x), q_min_x),
                    );
                    let oy = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_y), q_max_y),
                        s.cmp_ge(s.load_f32s(&node.max_y), q_min_y),
                    );
                    let oz = s.mask_and(
                        s.cmp_le(s.load_f32s(&node.min_z), q_max_z),
                        s.cmp_ge(s.load_f32s(&node.max_z), q_min_z),
                    );
                    let mut mask = s.bitmask(s.mask_and(s.mask_and(ox, oy), oz));
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let cid = node.child_id[lane];
                        if cid == EMPTY_SLOT {
                            continue;
                        }
                        let idx = (cid & CHILD_INDEX_MASK) as usize;
                        if cid & IS_LEAF_BIT != 0 {
                            if !(self.visit)(self.leaves[idx].leaf_id) {
                                return false;
                            }
                        } else if sp < stack.len() {
                            stack[sp] = idx as u32;
                            sp += 1;
                        }
                    }
                }
                true
            }
        }
        dispatch_simd4(
            mode,
            TerrainOverlap {
                nodes: &self.nodes,
                leaves: &self.leaves,
                aabb,
                visit: &mut visit,
            },
        )
    }
}
