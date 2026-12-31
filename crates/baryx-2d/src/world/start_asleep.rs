//! Pending initial sleepers retain insertion order even across slot reuse.
use super::*;

#[derive(Clone, Debug, Default)]
pub(super) struct Pending {
    order: Vec<Option<u32>>,
    positions: Vec<usize>,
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
        self.order.iter().flatten().copied()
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
            self.order[*pos] = None;
            *pos = usize::MAX;
            self.live -= 1;
        }
    }
    pub(super) fn push(&mut self, index: u32) {
        // Bound create/destroy churn before the first step. Only compact on
        // growth when at least half of the allocation can be reclaimed.
        if self.order.len() == self.order.capacity() && self.live <= self.order.len() / 2 {
            self.order.retain(Option::is_some);
            for (pos, &id) in self.order.iter().flatten().enumerate() {
                self.positions[id as usize] = pos;
            }
        }
        let i = index as usize;
        if i >= self.positions.len() {
            self.positions.resize(i + 1, usize::MAX);
        }
        self.positions[i] = self.order.len();
        self.order.push(Some(index));
        self.live += 1;
    }
    pub(super) fn clear(&mut self) {
        self.order.clear();
        self.positions.clear();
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
        self.live = list.len();
        self.order = list.into_iter().map(Some).collect();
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
