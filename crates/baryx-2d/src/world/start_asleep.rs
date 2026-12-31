//! Pending initial sleepers retain insertion order even across slot reuse.
use super::*;

// Link the live entries in insertion order. Removing a sleeper never shifts
// its neighbors, and capture/clear never have to visit tombstones.
#[derive(Clone, Copy, Debug)]
struct Entry {
    slot: u32,
    prev: Option<usize>,
    next: Option<usize>,
}
#[derive(Clone, Debug, Default)]
pub(super) struct Pending {
    order: Vec<Entry>,
    positions: Vec<usize>,
    first: Option<usize>,
    last: Option<usize>,
    live: usize,
}
impl Pending {
    pub(super) fn len(&self) -> usize {
        self.live
    }
    pub(super) fn is_empty(&self) -> bool {
        self.live == 0
    }
    pub(super) fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        core::iter::successors(self.first, |&i| self.order[i].next).map(|i| self.order[i].slot)
    }
    pub(super) fn contains(&self, index: u32) -> bool {
        self.positions
            .get(index as usize)
            .is_some_and(|&i| i != usize::MAX)
    }
    pub(super) fn remove(&mut self, index: u32) {
        if let Some(pos) = self.positions.get_mut(index as usize)
            && *pos != usize::MAX
        {
            let entry = self.order[*pos];
            if let Some(i) = entry.prev {
                self.order[i].next = entry.next;
            } else {
                self.first = entry.next;
            }
            if let Some(i) = entry.next {
                self.order[i].prev = entry.prev;
            } else {
                self.last = entry.prev;
            }
            *pos = usize::MAX;
            self.live -= 1;
        }
    }
    pub(super) fn push(&mut self, index: u32) {
        if self.order.len() == self.order.capacity() && self.live < self.order.len() {
            // Source indices increase strictly, so copying forward cannot overwrite a successor.
            let mut cursor = self.first;
            self.first = None;
            self.last = None;

            let mut dst = 0;
            while let Some(src) = cursor {
                let entry = self.order[src];
                cursor = entry.next;
                self.order[dst] = Entry {
                    slot: entry.slot,
                    prev: self.last,
                    next: cursor.map(|_| dst + 1),
                };
                self.first.get_or_insert(dst);
                self.last = Some(dst);
                self.positions[entry.slot as usize] = dst;
                dst += 1;
            }
            self.order.truncate(dst);
        }
        let i = index as usize;
        if i >= self.positions.len() {
            self.positions.resize(i + 1, usize::MAX);
        }
        let pos = self.order.len();
        self.positions[i] = pos;
        if let Some(prev) = self.last {
            self.order[prev].next = Some(pos);
        } else {
            self.first = Some(pos);
        }
        self.order.push(Entry {
            slot: index,
            prev: self.last,
            next: None,
        });
        self.last = Some(pos);
        self.live += 1;
    }
    pub(super) fn clear(&mut self) {
        let mut cursor = self.first.take();
        while let Some(i) = cursor {
            let entry = self.order[i];
            if let Some(pos) = self.positions.get_mut(entry.slot as usize) {
                *pos = usize::MAX;
            }
            cursor = entry.next;
        }
        self.order.clear();
        self.last = None;
        self.live = 0;
    }
    pub(super) fn capture(&self, dst: &mut Vec<u32>) {
        dst.clear();
        dst.extend(self.iter());
    }
    pub(super) fn restore(&mut self, src: &[u32]) {
        self.clear();
        for &index in src {
            self.push(index);
        }
    }
    pub(super) fn reserve(&mut self, slots: usize, count: usize) -> Result<(), PhysicsError> {
        self.positions
            .try_reserve(slots.saturating_sub(self.positions.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.order
            .try_reserve(count.saturating_sub(self.order.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)
    }
    pub(super) fn bytes(&self) -> usize {
        core::mem::size_of_val(self.order.as_slice())
            + core::mem::size_of_val(self.positions.as_slice())
    }
    #[cfg(test)]
    pub(super) fn malformed_order(&mut self, list: Vec<u32>) {
        self.clear();
        self.live = list.len();
        self.last = self.live.checked_sub(1);
        self.first = self.last.map(|_| 0);
        self.order = list
            .into_iter()
            .enumerate()
            .map(|(i, slot)| Entry {
                slot,
                prev: i.checked_sub(1),
                next: (i + 1 < self.live).then_some(i + 1),
            })
            .collect();
    }
}

#[test]
fn mass_wake_preserves_pending_order_and_v1_bytes() {
    let mut w = World2d::new();
    let desc = BodyDesc2d {
        start_asleep: true,
        ..BodyDesc2d::dynamic_at(Vec2::ZERO)
    };
    let mut ids: Vec<_> = (0..2048).map(|_| w.create_body(desc).unwrap()).collect();
    // Reused low slots must appear at the end, not in slot order.
    let removed = ids.remove(1);
    w.destroy_body(removed).unwrap();
    let reused = w.create_body(desc).unwrap();
    assert_eq!(removed.index, reused.index);
    ids.push(reused);
    let slots = w.unstepped_start_asleep.order.len();
    for &id in ids.iter().step_by(2) {
        w.wake_body(id).unwrap();
    }
    assert_eq!(w.unstepped_start_asleep.order.len(), slots);
    assert!(
        w.unstepped_start_asleep
            .iter()
            .eq(ids.iter().skip(1).step_by(2).map(|id| id.index))
    );
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    let mut decoded = World2d::new();
    decoded.decode_binary_state(&bytes).unwrap();
    let mut again = Vec::new();
    decoded.encode_binary_state(&mut again).unwrap();
    assert_eq!(bytes, again);
    let digest = |world: &World2d| world.state_digest(DigestMode::ExactInternal).unwrap();
    assert_eq!(digest(&w), digest(&decoded));
    let finish = |world: &mut World2d| {
        for &id in ids.iter().skip(1).step_by(2).rev() {
            world.wake_body(id).unwrap();
        }
        assert!(world.unstepped_start_asleep.is_empty());
        digest(world)
    };
    let expected = finish(&mut w);
    assert_eq!(w.unstepped_start_asleep.order.len(), slots);
    assert_eq!(expected, finish(&mut decoded));
    w.restore_snapshot(&snapshot).unwrap();
    assert_eq!(expected, finish(&mut w));
}

#[test]
fn sparse_restore_preserves_index_storage_and_only_clears_live_slots() {
    let mut w = World2d::new();
    for _ in 0..100_000 {
        w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    }
    let id = w
        .create_body(BodyDesc2d {
            start_asleep: true,
            ..BodyDesc2d::dynamic_at(Vec2::ZERO)
        })
        .unwrap();
    let mut snapshot = World2dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let pending = &mut w.unstepped_start_asleep;
    assert_eq!(pending.positions.len(), 100_001);
    let storage = pending.positions.as_ptr();
    // A sentinel in an unrelated static slot detects a bulk reset even if
    // the backing allocation happens to be reused.
    pending.positions[12345] = 42;
    w.restore_snapshot(&snapshot).unwrap();
    let p = &mut w.unstepped_start_asleep;
    assert_eq!(p.positions.as_ptr(), storage);
    assert_eq!(p.positions[12345], 42);
    p.positions[12345] = usize::MAX;
    assert!(p.iter().eq([id.index]));
    p.restore(&[0]);
    assert!(!p.contains(id.index));
    assert!(p.contains(0));
    assert_eq!(p.positions.len(), 100_001);
}
