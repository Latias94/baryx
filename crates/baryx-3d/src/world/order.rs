//! Dense physical rows with a read-only canonical view between host edits and detection.
use super::*;
use ::core::ops::{Deref, DerefMut};

#[derive(Default)]
struct Occupied {
    occupied_words: Vec<u64>,
    occupied_summary: Vec<u64>,
}
impl Occupied {
    fn reserve(&mut self, n: usize) -> Res {
        reserve(&mut self.occupied_words, n.div_ceil(64))?;
        reserve(&mut self.occupied_summary, n.div_ceil(4096))
    }
    fn insert(&mut self, slot: usize) -> bool {
        let w = slot / 64;
        if w >= self.occupied_words.len() {
            self.occupied_words.resize(w + 1, 0);
            self.occupied_summary.resize(w / 64 + 1, 0);
        }
        let fresh = self.occupied_summary[w / 64] & (1 << (w % 64)) == 0;
        self.occupied_words[w] |= 1 << (slot % 64);
        self.occupied_summary[w / 64] |= 1 << (w % 64);
        fresh
    }
    fn remove(&mut self, slot: usize) {
        let w = slot / 64;
        self.occupied_words[w] &= !(1 << (slot % 64));
        if self.occupied_words[w] == 0 {
            self.clear_word(w);
        }
    }
    fn clear_word(&mut self, w: usize) {
        self.occupied_words[w] = 0;
        self.occupied_summary[w / 64] &= !(1 << (w % 64));
    }
    fn slots(&self) -> Slots<'_> {
        Slots {
            words: &self.occupied_words,
            summary: self.occupied_summary.iter().enumerate(),
            groups: Bits(0, 0),
            leaves: Bits(0, 0),
            back_groups: Bits(0, 0),
            back_leaves: Bits(0, 0),
        }
    }
    // The inverse map makes each swap final for at least one row. No payload scratch.
    fn materialize<T>(&self, rows: &mut [T], map: &mut [u32], slot: impl Fn(&T) -> usize) {
        for (dst, key) in self.slots().enumerate() {
            let src = map[key] as usize;
            if src != dst {
                rows.swap(src, dst);
                map[slot(&rows[src])] = src as u32;
                map[key] = dst as u32;
            }
        }
    }
}
#[derive(Clone)]
struct Bits(usize, u64);
impl Iterator for Bits {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        if self.1 == 0 {
            return None;
        }
        let bit = self.1.trailing_zeros();
        self.1 &= self.1 - 1;
        Some(self.0 + bit as usize)
    }
}
#[derive(Clone)]
struct Slots<'a> {
    words: &'a [u64],
    summary: ::core::iter::Enumerate<::core::slice::Iter<'a, u64>>,
    groups: Bits,
    leaves: Bits,
    back_groups: Bits,
    back_leaves: Bits,
}
impl Iterator for Slots<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        loop {
            if let Some(k) = self.leaves.next() {
                return Some(k);
            }
            if let Some(w) = self.groups.next() {
                self.leaves = Bits(w * 64, self.words[w]);
            } else if let Some((g, &mask)) = self.summary.next() {
                self.groups = Bits(g * 64, mask);
            } else if let Some(w) = self.back_groups.next() {
                self.leaves = Bits(w * 64, self.words[w]);
            } else {
                return self.back_leaves.next();
            }
        }
    }
}

// At most one generation owns a slot. The bit order is therefore exactly
// JointId order. A slot hit alone never validates a handle.
#[derive(Default)]
struct LinkIndex {
    row_by_slot: Vec<u32>,
    occupied: Occupied,
    sleeping: Vec<(u32, u32)>,
}

pub(super) struct ActiveLinks {
    rows: Vec<Link>,
    index: LinkIndex,
    canonical: bool,
}
impl Default for ActiveLinks {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            index: LinkIndex::default(),
            canonical: true,
        }
    }
}
impl ActiveLinks {
    pub(super) fn reserve_rows(&mut self, n: usize) -> Res {
        reserve(&mut self.rows, n)
    }
    pub(super) fn reserve(&mut self, live: usize, slots: usize) -> Res {
        self.reserve_rows(live)?;
        reserve(&mut self.index.row_by_slot, slots)?;
        reserve(&mut self.index.sleeping, slots)?;
        self.index.occupied.reserve(slots)
    }
    pub(super) fn as_mut_slice(&mut self) -> &mut [Link] {
        &mut self.rows
    }
    pub(super) fn iter(&self) -> LinkIter<'_> {
        self.into_iter()
    }
    pub(super) fn position(&self, id: JointId) -> Option<usize> {
        let i = *self.index.row_by_slot.get(id.index as usize)? as usize;
        (self.rows.get(i)?.id == id).then_some(i)
    }
    pub(super) fn sleeping(&self, id: JointId) -> Option<(usize, usize)> {
        let &(set, row) = self.index.sleeping.get(id.index as usize)?;
        Some((set.checked_sub(FIRST_SLEEPING_SET)? as usize, row as usize))
    }
    pub(super) fn park(&mut self, set: u32, links: &[Link]) {
        for (i, j) in links.iter().enumerate() {
            let k = j.id.index as usize;
            if k >= self.index.sleeping.len() {
                self.index.sleeping.resize(k + 1, (0, 0));
            }
            self.index.sleeping[k] = (set, i as u32);
        }
    }
    fn register(&mut self, i: usize) {
        let k = self.rows[i].id.index as usize;
        if k >= self.index.row_by_slot.len() {
            self.index.row_by_slot.resize(k + 1, NULL_INDEX);
        }
        self.index.row_by_slot[k] = i as u32;
        self.index.occupied.insert(k);
        if let Some(pos) = self.index.sleeping.get_mut(k) {
            *pos = (0, 0);
        }
    }
    pub(super) fn append(&mut self, links: &[Link]) {
        let start = self.rows.len();
        self.canonical &= self
            .rows
            .last()
            .zip(links.first())
            .is_none_or(|(a, b)| a.id < b.id);
        self.rows.extend_from_slice(links);
        for i in start..self.rows.len() {
            self.register(i);
        }
    }
    pub(super) fn remove(&mut self, i: usize) -> Link {
        let j = self.rows.swap_remove(i);
        let k = j.id.index as usize;
        self.index.occupied.remove(k);
        self.index.row_by_slot[k] = NULL_INDEX;
        if i < self.rows.len() {
            self.index.row_by_slot[self.rows[i].id.index as usize] = i as u32;
            self.canonical &= i + 1 == self.rows.len();
        }
        j
    }
    pub(super) fn materialize(&mut self) {
        if !self.canonical {
            self.index
                .occupied
                .materialize(&mut self.rows, &mut self.index.row_by_slot, |j| {
                    j.id.index as usize
                });
            self.canonical = true;
        }
    }
    pub(super) fn retain(&mut self, mut keep: impl FnMut(&Link) -> bool) {
        self.materialize();
        let mut dst = 0;
        self.rows.retain(|j| {
            let k = j.id.index as usize;
            if keep(j) {
                self.index.row_by_slot[k] = dst;
                dst += 1;
                true
            } else {
                self.index.occupied.remove(k);
                self.index.row_by_slot[k] = NULL_INDEX;
                false
            }
        });
    }
    // Snapshots and transaction journals store just the sorted payload.
    pub(super) fn copy_into(&self, d: &mut Self) {
        if self.canonical {
            d.rows.clone_from(&self.rows);
        } else {
            d.rows.clear();
            d.rows.extend(self.iter().copied());
        }
        d.canonical = true;
    }
    pub(super) fn rebuild(&mut self, sleeping_changed: bool) {
        self.index.occupied.occupied_words.fill(0);
        self.index.occupied.occupied_summary.fill(0);
        self.index.row_by_slot.fill(NULL_INDEX);
        if sleeping_changed {
            self.index.sleeping.fill((0, 0));
        }
        for i in 0..self.rows.len() {
            self.register(i);
        }
    }
    pub(super) fn decoded(rows: Vec<Link>, ids: &IdPool) -> Res<Self> {
        check(
            rows.windows(2).all(|j| j[0].id < j[1].id)
                && rows
                    .iter()
                    .all(|j| ids.is_valid(j.id.index, j.id.generation)),
        )?;
        let mut out = Self {
            rows,
            ..Default::default()
        };
        out.rebuild(true);
        Ok(out)
    }
    pub(super) fn valid(&self) -> bool {
        self.index
            .occupied
            .slots()
            .eq(self.iter().map(|j| j.id.index as usize))
            && self
                .rows
                .iter()
                .enumerate()
                .all(|(i, j)| self.position(j.id) == Some(i) && self.sleeping(j.id).is_none())
    }
}
impl Deref for ActiveLinks {
    type Target = [Link];
    fn deref(&self) -> &[Link] {
        &self.rows
    }
}
impl DerefMut for ActiveLinks {
    fn deref_mut(&mut self) -> &mut [Link] {
        &mut self.rows
    }
}
impl<'a> IntoIterator for &'a mut ActiveLinks {
    type Item = &'a mut Link;
    type IntoIter = ::core::slice::IterMut<'a, Link>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows.iter_mut()
    }
}

#[derive(Clone)]
pub(super) struct LinkIter<'a> {
    rows: &'a [Link],
    order: Option<(Slots<'a>, &'a [u32])>,
    range: ::core::ops::Range<usize>,
}
impl<'a> LinkIter<'a> {
    pub(super) fn sorted(rows: &'a [Link]) -> Self {
        Self {
            rows,
            order: None,
            range: 0..rows.len(),
        }
    }
}
impl<'a> IntoIterator for &'a ActiveLinks {
    type Item = &'a Link;
    type IntoIter = LinkIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        let mut iter = LinkIter::sorted(&self.rows);
        if !self.canonical {
            iter.order = Some((self.index.occupied.slots(), &self.index.row_by_slot));
        }
        iter
    }
}
impl<'a> Iterator for LinkIter<'a> {
    type Item = &'a Link;
    fn next(&mut self) -> Option<Self::Item> {
        let i = self.range.next()?;
        let row = match &mut self.order {
            None => i,
            Some((slots, map)) => map[slots.next()?] as usize,
        };
        self.rows.get(row)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.range.size_hint()
    }
}
impl ExactSizeIterator for LinkIter<'_> {}
impl DoubleEndedIterator for LinkIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let i = self.range.next_back()?;
        let row = match &mut self.order {
            None => i,
            Some((slots, map)) => map[slots.next_back()?] as usize,
        };
        self.rows.get(row)
    }
}
impl DoubleEndedIterator for Bits {
    fn next_back(&mut self) -> Option<usize> {
        if self.1 == 0 {
            return None;
        }
        let bit = 63 - self.1.leading_zeros();
        self.1 &= !(1 << bit);
        Some(self.0 + bit as usize)
    }
}
impl DoubleEndedIterator for Slots<'_> {
    fn next_back(&mut self) -> Option<usize> {
        loop {
            if let Some(k) = self.back_leaves.next_back() {
                return Some(k);
            }
            if let Some(w) = self.back_groups.next_back() {
                self.back_leaves = Bits(w * 64, self.words[w]);
            } else if let Some((g, &mask)) = self.summary.next_back() {
                self.back_groups = Bits(g * 64, mask);
            } else if let Some(w) = self.groups.next_back() {
                self.back_leaves = Bits(w * 64, self.words[w]);
            } else {
                return self.leaves.next_back();
            }
        }
    }
}

#[derive(Default)]
pub(super) struct PendingMoveIndex {
    row_by_body: Vec<u32>,
    occupied: Occupied,
    touched: Vec<usize>,
    dirty: bool,
}
impl PendingMoveIndex {
    pub(super) fn reserve(&mut self, n: usize) -> Res {
        reserve(&mut self.row_by_body, n)?;
        reserve(&mut self.touched, n.div_ceil(64))?;
        self.occupied.reserve(n)
    }
    fn clear(&mut self) {
        for w in self.touched.drain(..) {
            self.occupied.clear_word(w);
        }
        self.dirty = false;
    }
    fn insert(&mut self, id: BodyId, row: usize) {
        let k = id.index as usize;
        if k >= self.row_by_body.len() {
            self.row_by_body.resize(k + 1, NULL_INDEX);
        }
        self.row_by_body[k] = row as u32;
        if self.occupied.insert(k) {
            self.touched.push(k / 64);
        }
    }
}
impl<P: WorldPos3> State<P> {
    pub(super) fn pending_row(&self, id: BodyId) -> Option<usize> {
        // Stale rows after clear are harmless, including on generation reuse.
        let i = *self.move_index.row_by_body.get(id.index as usize)? as usize;
        (self.pending_moves.get(i)?.body_id == id).then_some(i)
    }
    pub(super) fn note(&mut self, b: &BodySim3d<P>) -> &mut BodyMoveRecord3d<P> {
        let i = self.pending_row(b.id).unwrap_or_else(|| {
            let i = self.pending_moves.len();
            self.move_index.dirty |= self.pending_moves.last().is_some_and(|m| m.body_id > b.id);
            self.move_index.insert(b.id, i);
            self.pending_moves.push(BodyMoveRecord3d::initial(b));
            i
        });
        &mut self.pending_moves[i]
    }
    pub(super) fn remove_move(&mut self, id: BodyId) {
        if let Some(i) = self.pending_row(id) {
            self.pending_moves.swap_remove(i);
            // Keep the summary bit until clear so repeated slot reuse cannot
            // enqueue the same touched word twice. Empty words yield no rows.
            let k = id.index as usize;
            self.move_index.occupied.occupied_words[k / 64] &= !(1 << (k % 64));
            if let Some(m) = self.pending_moves.get(i) {
                self.move_index.row_by_body[m.body_id.index as usize] = i as u32;
                self.move_index.dirty = true;
            }
        }
    }
    pub(super) fn clear_moves(&mut self) {
        self.move_index.clear();
        self.pending_moves.clear();
    }
    pub(super) fn rebuild_moves(&mut self) {
        self.move_index.clear();
        for (i, m) in self.pending_moves.iter().enumerate() {
            self.move_index.insert(m.body_id, i);
        }
    }
    pub(super) fn materialize_moves(&mut self) {
        let index = &mut self.move_index;
        if index.dirty {
            index
                .occupied
                .materialize(&mut self.pending_moves, &mut index.row_by_body, |m| {
                    m.body_id.index as usize
                });
            index.dirty = false;
        }
    }
    pub(super) fn ordered_moves(&self) -> impl Iterator<Item = &BodyMoveRecord3d<P>> + Clone {
        let index = &self.move_index;
        let prefix = if index.dirty {
            0
        } else {
            self.pending_moves.len()
        };
        self.pending_moves[..prefix].iter().chain(
            index
                .dirty
                .then(|| index.occupied.slots())
                .into_iter()
                .flatten()
                .map(|k| &self.pending_moves[index.row_by_body[k] as usize]),
        )
    }
    // v1 stores both the dense row and its inverse in the body slot. Only
    // permute positions occupied by this tick's wakes, leaving old rows alone.
    fn woke(&self, id: BodyId) -> bool {
        self.pending_row(id)
            .is_some_and(|i| self.pending_moves[i].woke_up)
    }
    pub(super) fn awake_rows(&self) -> impl Iterator<Item = usize> + Clone {
        let mut wakes = self.ordered_moves().filter(|m| m.woke_up).filter_map(|m| {
            let slot = self.slot(m.body_id).ok()?;
            (slot.set_index == SET_AWAKE).then_some(slot.local_index as usize)
        });
        self.sets
            .awake_set
            .sims
            .iter()
            .enumerate()
            .map(move |(i, b)| {
                if self.woke(b.id) {
                    wakes.next().unwrap_or(i)
                } else {
                    i
                }
            })
    }
    pub(super) fn local_indices(&self) -> impl FnMut(BodySlot) -> u32 + '_ {
        let sims = &self.sets.awake_set.sims;
        let mut positions = sims.iter().enumerate().filter(|(_, b)| self.woke(b.id));
        move |slot| {
            if slot.is_alive()
                && slot.set_index == SET_AWAKE
                && sims
                    .get(slot.local_index as usize)
                    .is_some_and(|b| self.woke(b.id))
            {
                positions.next().map_or(slot.local_index, |(i, _)| i as u32)
            } else {
                slot.local_index
            }
        }
    }
}
impl<P: WorldPos3> World3dCore<P> {
    pub(super) fn materialize_wakes(&mut self) -> Res {
        self.s.materialize_moves();
        let mut dst = 0;
        for i in 0..self.s.pending_moves.len() {
            let m = &self.s.pending_moves[i];
            if !m.woke_up {
                continue;
            }
            let id = m.body_id;
            let slot = self.s.slot(id)?;
            if slot.set_index != SET_AWAKE {
                continue;
            }
            let src = slot.local_index as usize;
            while dst < src && !self.s.woke(self.s.sets.awake_set.sims[dst].id) {
                dst += 1;
            }
            if dst != src {
                let other = self.s.sets.awake_set.sims[dst].id;
                // Check both CoW writes before changing either inverse entry.
                if self.limits.is_some() {
                    self.slot_mut(other.index)?;
                }
                self.slot_mut(id.index)?.local_index = dst as u32;
                self.slot_mut(other.index)?.local_index = src as u32;
                let a = &mut self.s.sets.awake_set;
                a.sims.swap(dst, src);
                a.states.swap(dst, src);
                a.body_indices.swap(dst, src);
            }
            dst += 1;
        }
        Ok(())
    }
}
