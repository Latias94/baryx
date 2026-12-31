//! Reverse edges between supports and frozen components. A common floor may
//! support thousands of independent islands. Detaching one must not shift the
//! other dependents. Consumers canonicalize their wake queues after collection.
use super::*;

#[derive(Default)]
pub(in crate::world) struct SupportIndex {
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
    pub(super) fn add(&mut self, root: BodyId, support: BodyId) {
        let r = root.index as usize;
        let s = support.index as usize;
        if r >= self.by_root.len() {
            self.by_root.resize_with(r + 1, Vec::new);
        }
        let edges = &mut self.by_root[r];
        if edges.iter().any(|&(id, _)| id == s) {
            return;
        }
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
