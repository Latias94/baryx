//! Persistent fat-AABB overlaps with intrusive body and shape adjacency.
use crate::solver_sets::NULL_INDEX as NIL;
use crate::{dense_len, reserve_to};
use alloc::vec::Vec;
use baryx_foundation::error::PhysicsError;

/// Canonical shape pair, independent of discovery order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PairKey(u32, u32);
impl PairKey {
    /// Sorts the two shape indices.
    pub fn new(a: u32, b: u32) -> Self {
        Self(a.min(b), a.max(b))
    }
    /// Shape indices in ascending order.
    pub fn shapes(self) -> (u32, u32) {
        (self.0, self.1)
    }
}

// Endpoints are encoded as 2 * slot + side. Every predecessor and successor therefore
// identifies its own side, including when shape and body order disagree.
#[derive(Clone, Copy, Debug)]
struct Links {
    prev: [u32; 2],
    next: [u32; 2],
}
impl Links {
    const EMPTY: Self = Self {
        prev: [NIL; 2],
        next: [NIL; 2],
    };
}
#[derive(Clone, Copy, Debug)]
struct Pair {
    key: PairKey,
    bodies: [u32; 2],
    body: Links,
    shape: Links,
    bucket_next: u32,
    visited: u32,
}
impl Pair {
    fn links(&mut self, body: bool) -> &mut Links {
        if body {
            &mut self.body
        } else {
            &mut self.shape
        }
    }
}

/// Flat reusable pair slots. Canonical lookup uses power-of-two buckets and index chains.
#[derive(Clone, Debug, Default)]
pub struct PersistentPairTable {
    pairs: Vec<Pair>,
    free: Vec<u32>,
    buckets: Vec<u32>,
    body_pair_head: Vec<u32>,
    shape_pair_head: Vec<u32>,
    epoch: u32,
}
impl PersistentPairTable {
    /// Creates an empty table.
    pub fn new() -> Self {
        Self::default()
    }
    /// Number of active pairs.
    pub fn len(&self) -> usize {
        self.pairs.len() - self.free.len()
    }
    /// Whether all pairs have been removed.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn bucket(&self, key: PairKey) -> usize {
        let a = key.0.wrapping_mul(0x9e3779b1).rotate_left(15);
        (a ^ key.1.wrapping_mul(0x85ebca77)) as usize & (self.buckets.len() - 1)
    }
    /// Looks up a live slot.
    pub fn find(&self, key: PairKey) -> Option<u32> {
        if self.buckets.is_empty() {
            return None;
        }
        let mut id = self.buckets[self.bucket(key)];
        while id != NIL {
            let p = &self.pairs[id as usize];
            if p.key == key {
                return Some(id);
            }
            id = p.bucket_next;
        }
        None
    }
    fn index(&mut self, id: u32) {
        let b = self.bucket(self.pairs[id as usize].key);
        self.pairs[id as usize].bucket_next = self.buckets[b];
        self.buckets[b] = id;
    }
    /// Associates bodies with the lower and higher shape respectively. Rediscovery is idempotent.
    pub fn insert_or_touch(
        &mut self,
        key: PairKey,
        body_a: u32,
        body_b: u32,
    ) -> Result<u32, PhysicsError> {
        if key.0 == key.1 || key.1 == NIL || body_a == body_b || body_a.max(body_b) == NIL {
            return Err(PhysicsError::InvalidHandle);
        }
        let body_len = dense_len(body_a.max(body_b))?;
        let shape_len = dense_len(key.1)?;
        let bodies = [body_a, body_b];
        if let Some(id) = self.find(key) {
            if self.pairs[id as usize].bodies != bodies {
                return Err(PhysicsError::InvalidHandle);
            }
            return Ok(id);
        }
        // Complete all fallible growth before consuming a vacancy or relinking buckets.
        reserve_to(&mut self.body_pair_head, body_len)?;
        reserve_to(&mut self.shape_pair_head, shape_len)?;
        let len = self.pairs.len();
        if self.free.is_empty() {
            if len >= (NIL / 2) as usize {
                return Err(PhysicsError::CapacityExceeded);
            }
            reserve_to(&mut self.pairs, len + 1)?;
            if len == self.buckets.len() {
                reserve_to(&mut self.buckets, (len * 2).max(16))?;
            }
        }
        let pair = Pair {
            key,
            bodies,
            body: Links::EMPTY,
            shape: Links::EMPTY,
            bucket_next: NIL,
            visited: 0,
        };
        let id = if let Some(id) = self.free.pop() {
            self.pairs[id as usize] = pair;
            id
        } else {
            if len == self.buckets.len() {
                self.buckets.clear();
                self.buckets.resize((len * 2).max(16), NIL);
                // Growth occurs only with no vacancies.
                for i in 0..len {
                    self.index(i as u32);
                }
            }
            self.pairs.push(pair);
            len as u32
        };
        self.index(id);
        for (body, owners) in [(true, bodies), (false, [key.0, key.1])] {
            let heads = if body {
                &mut self.body_pair_head
            } else {
                &mut self.shape_pair_head
            };
            for (side, owner) in owners.into_iter().enumerate() {
                let i = owner as usize;
                if i >= heads.len() {
                    heads.resize(i + 1, NIL);
                }
                let endpoint = id * 2 + side as u32;
                let old = core::mem::replace(&mut heads[i], endpoint);
                self.pairs[id as usize].links(body).next[side] = old;
                if old != NIL {
                    self.pairs[(old / 2) as usize].links(body).prev[(old & 1) as usize] = endpoint;
                }
            }
        }
        Ok(id)
    }
    /// Unlinks both shape endpoints and both body endpoints, preserving unrelated slots.
    pub fn remove_pair(&mut self, key: PairKey) -> bool {
        let Some(id) = self.find(key) else {
            return false;
        };
        let p = self.pairs[id as usize];
        let bucket = self.bucket(key);
        let mut cursor = self.buckets[bucket];
        if cursor == id {
            self.buckets[bucket] = p.bucket_next;
        } else {
            while self.pairs[cursor as usize].bucket_next != id {
                cursor = self.pairs[cursor as usize].bucket_next;
            }
            self.pairs[cursor as usize].bucket_next = p.bucket_next;
        }
        for (body, owners, links) in [(true, p.bodies, p.body), (false, [key.0, key.1], p.shape)] {
            let heads = if body {
                &mut self.body_pair_head
            } else {
                &mut self.shape_pair_head
            };
            for (side, owner) in owners.into_iter().enumerate() {
                let prev = links.prev[side];
                let next = links.next[side];
                if prev == NIL {
                    heads[owner as usize] = next;
                } else {
                    self.pairs[(prev / 2) as usize].links(body).next[(prev & 1) as usize] = next;
                }
                if next != NIL {
                    self.pairs[(next / 2) as usize].links(body).prev[(next & 1) as usize] = prev;
                }
            }
        }
        self.free.push(id);
        true
    }
    /// Visits incident pairs in reverse insertion order.
    pub fn visit_body_pairs(&self, body_idx: u32, mut visit: impl FnMut(PairKey)) {
        let Some(mut e) = self.body_pair_head.get(body_idx as usize).copied() else {
            return;
        };
        while e != NIL {
            let p = &self.pairs[(e / 2) as usize];
            visit(p.key);
            e = p.body.next[(e & 1) as usize];
        }
    }
    /// Tests only incident fat bounds, once per pair even if both endpoints moved.
    pub fn prune_separated_for_moved(
        &mut self,
        moved_shapes: &[u32],
        mut overlaps: impl FnMut(u32, u32) -> bool,
    ) -> usize {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for p in &mut self.pairs {
                p.visited = 0;
            }
            self.epoch = 1;
        }
        let before = self.len();
        for &shape in moved_shapes {
            let Some(mut e) = self.shape_pair_head.get(shape as usize).copied() else {
                continue;
            };
            while e != NIL {
                let p = &mut self.pairs[(e / 2) as usize];
                e = p.shape.next[(e & 1) as usize];
                if p.visited == self.epoch {
                    continue;
                }
                p.visited = self.epoch;
                let key = p.key;
                if !overlaps(key.0, key.1) {
                    self.remove_pair(key);
                }
            }
        }
        before - self.len()
    }
    /// Copies rollback state into warmed buffers.
    pub fn copy_into(&self, dst: &mut Self) {
        dst.epoch = self.epoch;
        dst.pairs.clone_from(&self.pairs);
        dst.free.clone_from(&self.free);
        dst.buckets.clone_from(&self.buckets);
        dst.body_pair_head.clone_from(&self.body_pair_head);
        dst.shape_pair_head.clone_from(&self.shape_pair_head);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oversized_endpoints_preserve_adjacency_buckets_and_free_slots() {
        let mut table = PersistentPairTable::new();
        let live = PairKey::new(1, 2);
        let old = PairKey::new(1, 3);
        table.insert_or_touch(live, 0, 1).unwrap();
        let slot = table.insert_or_touch(old, 0, 2).unwrap();
        assert!(table.remove_pair(old));
        let before = table.clone();
        for (key, body) in [(PairKey::new(1, 0x2000_0000), 8), (old, u32::MAX - 1)] {
            assert_eq!(
                table.insert_or_touch(key, 0, body),
                Err(PhysicsError::CapacityExceeded)
            );
            assert_eq!(table.find(key), None);
            assert_eq!(table.buckets, before.buckets);
            assert_eq!(table.free, before.free);
            assert_eq!(table.body_pair_head, before.body_pair_head);
            assert_eq!(table.shape_pair_head, before.shape_pair_head);
        }
        assert_eq!(table.insert_or_touch(old, 0, 2), Ok(slot));
        let mut keys = Vec::new();
        table.visit_body_pairs(0, |key| keys.push(key));
        assert_eq!(keys, [old, live]);
    }
    #[test]
    fn only_moved_shape_neighbors_are_pruned() {
        let mut t = PersistentPairTable::new();
        for i in 1..50 {
            let key = PairKey::new(i, 0);
            let id = t.insert_or_touch(key, 9, 10 + i).unwrap();
            assert_eq!(t.insert_or_touch(key, 9, 10 + i), Ok(id));
        }
        let cold = PairKey::new(52, 51);
        t.insert_or_touch(cold, 9, 8).unwrap();
        let mut visits = 0;
        assert_eq!(
            t.prune_separated_for_moved(&[1, 0, 2, 2], |a, b| {
                assert_eq!(a, 0);
                visits += 1;
                b == 3
            }),
            48
        );
        assert_eq!(visits, 49);
        assert!(t.find(cold).is_some());
        let mut snap = PersistentPairTable::new();
        t.copy_into(&mut snap);
        let mut keys = Vec::new();
        snap.visit_body_pairs(9, |k| keys.push(k));
        assert_eq!(keys, [cold, PairKey::new(3, 0)]);
        assert!(t.remove_pair(cold));
        t.insert_or_touch(PairKey::new(1, 2), 3, 9).unwrap();
        t.visit_body_pairs(8, |_| panic!());
        assert_eq!(t.len(), 2);
    }
}
