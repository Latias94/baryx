//! Reverse edges between supports and frozen components. A common floor may
//! support thousands of independent islands. Detaching one must not shift the
//! other dependents. Consumers canonicalize their wake queues after collection.
use super::*;

#[derive(Default)]
pub(in crate::world) struct SupportIndex {
    seen_support: Vec<u32>,
    epoch: u32,
    // Custom constraints arrive in block order, before per-slab contacts and joints.
    custom: Vec<Vec<BodyId>>,
    dependents: Vec<Vec<BodyId>>,
    back: Vec<Vec<usize>>,
    by_root: Vec<Vec<(usize, usize)>>,
}
impl ::core::ops::Deref for SupportIndex {
    type Target = [Vec<BodyId>];
    fn deref(&self) -> &Self::Target {
        &self.dependents
    }
}
impl SupportIndex {
    pub(in crate::world) fn clear(&mut self) {
        for list in &mut self.custom {
            list.clear();
        }
        for list in &mut self.dependents {
            list.clear();
        }
        for list in &mut self.back {
            list.clear();
        }
        for list in &mut self.by_root {
            list.clear();
        }
    }
    pub(in crate::world) fn reserve(&mut self, bodies: usize) -> Res {
        reserve(&mut self.seen_support, bodies)
    }
    pub(super) fn stage_custom(&mut self, root: BodyId, support: BodyId) {
        let r = root.index as usize;
        if r >= self.custom.len() {
            self.custom.resize_with(r + 1, Vec::new);
        }
        self.custom[r].push(support);
    }
    pub(super) fn index_root(&mut self, root: BodyId, supports: impl Iterator<Item = BodyId>) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_support.fill(0);
            self.epoch = 1;
        }
        let r = root.index as usize;
        debug_assert!(self.by_root.get(r).is_none_or(Vec::is_empty));
        if r < self.custom.len() {
            for i in 0..self.custom[r].len() {
                self.add(root, self.custom[r][i]);
            }
            self.custom[r].clear();
        }
        for support in supports {
            self.add(root, support);
        }
    }
    fn add(&mut self, root: BodyId, support: BodyId) {
        let r = root.index as usize;
        let s = support.index as usize;
        if s >= self.seen_support.len() {
            self.seen_support.resize(s + 1, 0);
        }
        if self.seen_support[s] == self.epoch {
            return;
        }
        self.seen_support[s] = self.epoch;
        if r >= self.by_root.len() {
            self.by_root.resize_with(r + 1, Vec::new);
        }
        let edges = &mut self.by_root[r];
        if s >= self.dependents.len() {
            self.dependents.resize_with(s + 1, Vec::new);
            self.back.resize_with(s + 1, Vec::new);
        }
        self.back[s].push(edges.len());
        edges.push((s, self.dependents[s].len()));
        self.dependents[s].push(root);
    }
    pub(super) fn detach(&mut self, root: BodyId) {
        let r = root.index as usize;
        if r >= self.by_root.len() {
            return;
        }
        while let Some((s, i)) = self.by_root[r].pop() {
            let list = &mut self.dependents[s];
            let back = &mut self.back[s];
            list.swap_remove(i);
            back.swap_remove(i);
            if let Some(moved) = list.get(i) {
                self.by_root[moved.index as usize][back[i]].1 = i;
            }
        }
    }
}

#[test]
fn many_anchors_and_shared_floor_keep_inverse_edges_across_epoch_wrap() {
    let mut index = SupportIndex::default();
    let id = |index| BodyId {
        index,
        generation: 1,
    };
    let floor = id(0);
    let root = id(2001);
    index.stage_custom(root, floor);
    index.stage_custom(id(2002), floor);
    index.stage_custom(root, id(2));
    index.index_root(root, (0..=2000).rev().chain(0..=2000).map(id));
    assert_eq!(index.by_root[2001].len(), 2001);
    index.epoch = u32::MAX;
    for i in 2002..4002 {
        index.index_root(id(i), [floor, floor].into_iter());
    }
    assert_eq!(index[0].len(), 2001);
    index.detach(root);
    assert!(index[1..].iter().all(Vec::is_empty));
    for i in 2002..4002 {
        index.detach(id(i));
        assert_eq!(index[0].len(), 4001 - i as usize);
    }
    index.index_root(root, (0..=2000).map(id));
    assert!(index.iter().all(|list| list == &[root]));
}
