impl Manager {
    /// Verifies proxy directory, pending/free queues, fat-bounds containment, and published BVH4
    /// topology consistency.
    pub fn validate_invariants(&self) -> Result<(), PhysicsError> {
        let t = self.committed();
        t.validate_invariants()?;
        let links = &self.links;
        if links.node_parent.len() != t.node_count()
            || links.room.len() != t.node_count()
            || links.leaf_parent.len() != t.leaf_count()
            || links.leaf_proxy.len() != t.leaf_count()
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut removed_leaves = alloc::vec![false; t.leaf_count()];
        for &slot in &self.removed {
            if slot >= t.leaf_count() || core::mem::replace(&mut removed_leaves[slot], true) {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        // Movers refer to the last publication, even across an uncommitted removal.
        if self.moved.len() != self.moved_leaves.len()
            || self
                .moved
                .iter()
                .zip(&self.moved_leaves)
                .any(|(id, &slot)| links.leaf_proxy.get(slot) != Some(id))
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        let mut leaf_ids = Vec::with_capacity(self.active.len());
        let mut seen_active = alloc::vec![false; self.proxies.len()];
        let mut seen_free = alloc::vec![false; self.proxies.len()];
        let mut seen_pending = alloc::vec![false; self.proxies.len()];
        for (idx, &id) in self.active.iter().enumerate() {
            let slot = id.0 as usize;
            let Some(p) = self.proxies.get(slot).and_then(Option::as_ref) else {
                return Err(PhysicsError::InvalidHandle);
            };
            if core::mem::replace(&mut seen_active[slot], true)
                || p.active != idx
                || !p.tight_aabb.min.is_finite()
                || !p.tight_aabb.max.is_finite()
                || !p.tight_aabb.intersects(p.tight_aabb)
                || !p.fat_aabb.min.is_finite()
                || !p.fat_aabb.max.is_finite()
                || !p.fat_aabb.intersects(p.fat_aabb)
                || !contains_aabb(p.fat_aabb, p.tight_aabb)
            {
                return Err(PhysicsError::BinaryMalformed);
            }
            leaf_ids.push(p.leaf_id);
            if p.leaf != usize::MAX {
                if p.leaf >= t.leaf_count()
                    || removed_leaves[p.leaf]
                    || links.leaf_proxy[p.leaf] != id
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let leaf = t.leaves()[p.leaf];
                if leaf.leaf_id != p.leaf_id
                    || leaf.tie_key != p.tie_key
                    || leaf.filter != p.filter
                    || (!p.moved && leaf.bounds != p.fat_aabb)
                {
                    return Err(PhysicsError::BinaryMalformed);
                }
            } else if !self.topology_dirty || !p.moved {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        leaf_ids.sort_unstable();
        if leaf_ids.windows(2).any(|ids| ids[0] == ids[1]) {
            return Err(PhysicsError::BinaryMalformed);
        }
        for &id in &self.free {
            let slot = id.0 as usize;
            if slot >= self.proxies.len()
                || self.proxies[slot].is_some()
                || core::mem::replace(&mut seen_free[slot], true)
            {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        for (slot, &id) in self.pending.iter().enumerate() {
            let idx = id.0 as usize;
            let Some(p) = self.proxies.get(idx).and_then(Option::as_ref) else {
                return Err(PhysicsError::InvalidHandle);
            };
            if core::mem::replace(&mut seen_pending[idx], true)
                || !p.moved
                || p.pending_slot as usize != slot
            {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        for (i, entry) in self.proxies.iter().enumerate() {
            match entry {
                Some(p) => {
                    if !seen_active[i] || seen_free[i] || p.moved != seen_pending[i] {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                }
                None => {
                    if seen_active[i] || !seen_free[i] || seen_pending[i] {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                }
            }
        }
        if !self.has_pending() && (!self.removed.is_empty() || t.leaf_count() != self.active.len())
        {
            return Err(PhysicsError::BinaryMalformed);
        }
        if t.node_count() > 0 {
            let mut seen_nodes = alloc::vec![false; t.node_count()];
            let mut seen_leaves = alloc::vec![false; t.leaf_count()];
            let mut stack = alloc::vec![0usize];
            while let Some(i) = stack.pop() {
                if i >= t.node_count() || core::mem::replace(&mut seen_nodes[i], true) {
                    return Err(PhysicsError::BinaryMalformed);
                }
                let n = &t.nodes()[i];
                let mut room = u8::MAX;
                for (k, &child) in n.child_id.iter().enumerate() {
                    if child == EMPTY_SLOT {
                        room = 1;
                        continue;
                    }
                    let j = (child & CHILD_INDEX_MASK) as usize;
                    let parent = if child & IS_LEAF_BIT == 0 {
                        if j >= t.node_count() {
                            return Err(PhysicsError::BinaryMalformed);
                        }
                        room = room.min(
                            links.room[j]
                                .checked_add(1)
                                .ok_or(PhysicsError::BinaryMalformed)?,
                        );
                        stack.push(j);
                        links.node_parent[j]
                    } else {
                        if j >= t.leaf_count() || core::mem::replace(&mut seen_leaves[j], true) {
                            return Err(PhysicsError::BinaryMalformed);
                        }
                        room = room.min(2);
                        if removed_leaves[j] {
                            if self.proxy_for_leaf(j).is_some() {
                                return Err(PhysicsError::BinaryMalformed);
                            }
                        } else {
                            let Some(pid) = self.proxy_for_leaf(j) else {
                                return Err(PhysicsError::BinaryMalformed);
                            };
                            let Some(p) = self.proxy(pid) else {
                                return Err(PhysicsError::BinaryMalformed);
                            };
                            if !p.moved && bounds(n, k) != p.fat_aabb {
                                return Err(PhysicsError::BinaryMalformed);
                            }
                        }
                        links.leaf_parent[j]
                    };
                    if parent.node as usize != i || parent.slot as usize != k {
                        return Err(PhysicsError::BinaryMalformed);
                    }
                }
                if room != links.room[i] {
                    return Err(PhysicsError::BinaryMalformed);
                }
            }
            if !seen_nodes.into_iter().all(|v| v) || !seen_leaves.into_iter().all(|v| v) {
                return Err(PhysicsError::BinaryMalformed);
            }
        }
        Ok(())
    }
}
