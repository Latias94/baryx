//! Append ordered patches directly. For arbitrary sweep and link order, index
//! the appended suffix with an AVL tree and merge both streams on iteration.
//! Only indices move on rebalancing. Each suffix insertion and lookup takes
//! O(log n) worst case, including vetoes and repeated sweeps.
use super::*;

type Key = ([ShapeId; 2], usize);
type Entry = (Key, SolverContact3d);
const EMPTY: usize = usize::MAX;

struct Node {
    child: [usize; 2],
    next: usize,
    height: i32,
}

#[derive(Default)]
pub(super) struct Edits {
    entries: Vec<Entry>,
    prefix: usize,
    nodes: Vec<Node>,
    root: Option<usize>,
}

impl Edits {
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.prefix = 0;
        self.nodes.clear();
        self.root = None;
    }
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
    pub(super) fn get(&self, key: Key) -> Option<&SolverContact3d> {
        let prefix = &self.entries[..self.prefix];
        if prefix.last().is_some_and(|e| e.0 >= key)
            && let Ok(i) = prefix.binary_search_by_key(&key, |e| e.0)
        {
            return Some(&prefix[i].1);
        }
        let mut i = self.root?;
        while i != EMPTY {
            let e = &self.entries[self.prefix + i];
            if e.0 == key {
                return Some(&e.1);
            }
            i = self.nodes[i].child[usize::from(e.0 < key)];
        }
        None
    }
    pub(super) fn push(&mut self, key: Key, edit: SolverContact3d) {
        if self.root.is_none() && self.entries.last().is_none_or(|e| e.0 < key) {
            self.prefix += 1;
        } else {
            let new = self.nodes.len();
            self.nodes.push(Node {
                child: [EMPTY; 2],
                next: EMPTY,
                height: 1,
            });
            self.root = Some(self.insert(self.root.unwrap_or(EMPTY), key, new, EMPTY, EMPTY));
        }
        self.entries.push((key, edit));
    }
    // Thread the leaves in key order. Rotations preserve the successor links.
    fn insert(&mut self, i: usize, key: Key, new: usize, prev: usize, next: usize) -> usize {
        if i == EMPTY {
            self.nodes[new].next = next;
            if prev != EMPTY {
                self.nodes[prev].next = new;
            }
            return new;
        }
        let side = usize::from(self.entries[self.prefix + i].0 < key);
        let (prev, next) = if side == 0 { (prev, i) } else { (i, next) };
        let child = self.insert(self.nodes[i].child[side], key, new, prev, next);
        self.nodes[i].child[side] = child;
        self.refresh(i);
        if self.height(child) - self.height(self.nodes[i].child[1 - side]) <= 1 {
            return i;
        }
        let arms = self.nodes[child].child;
        if self.height(arms[side]) < self.height(arms[1 - side]) {
            self.nodes[i].child[side] = self.rotate(child, 1 - side);
        }
        self.rotate(i, side)
    }
    fn height(&self, i: usize) -> i32 {
        self.nodes.get(i).map_or(0, |n| n.height)
    }
    fn refresh(&mut self, i: usize) {
        let [a, b] = self.nodes[i].child;
        self.nodes[i].height = 1 + self.height(a).max(self.height(b));
    }
    fn rotate(&mut self, i: usize, side: usize) -> usize {
        let pivot = self.nodes[i].child[side];
        self.nodes[i].child[side] = self.nodes[pivot].child[1 - side];
        self.nodes[pivot].child[1 - side] = i;
        self.refresh(i);
        self.refresh(pivot);
        pivot
    }
    pub(super) fn from(&self, start: Option<Key>) -> impl Iterator<Item = &Entry> {
        let (prefix, suffix) = self.entries.split_at(self.prefix);
        let mut p = start.map_or(0, |key| prefix.partition_point(|e| e.0 < key));
        let mut i = self.root.unwrap_or(EMPTY);
        let mut s = EMPTY;
        while i != EMPTY {
            if start.is_some_and(|key| suffix[i].0 < key) {
                i = self.nodes[i].child[1];
            } else {
                s = i;
                i = self.nodes[i].child[0];
            }
        }
        ::core::iter::from_fn(move || {
            if p < prefix.len() && (s == EMPTY || prefix[p].0 < suffix[s].0) {
                p += 1;
                return Some(&prefix[p - 1]);
            }
            let e = suffix.get(s)?;
            s = self.nodes[s].next;
            Some(e)
        })
    }
}
