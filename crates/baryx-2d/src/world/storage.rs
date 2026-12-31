//! Slot handles stay stable when bodies migrate between dense solver sets.
//! The v1 slot fields are reserved, so the runtime directory is separate.
use super::*;
use baryx_core::solver_sets::{
    DenseBodySet, FIRST_SLEEPING_SET, NULL_INDEX, SET_AWAKE, SET_DISABLED, SET_STATIC,
    SleepingDirectory, SolverSets,
};
use baryx_foundation::cow::CowPagePool;
use core::ops::{Index, IndexMut};

// Internal generic spelling for shared impls. The public World2d alias is always f32.
pub(super) use super::World2dCore as World2d;
// The single-precision specialization stores no extra coordinates.
type Row<P> = (BodyData2d, <P as WorldPos2>::History);
type Slab<P> = DenseBodySet<Row<P>>;
#[derive(Debug, Clone, Default)]
struct ColdSets<P: WorldPos2> {
    // Fixed sets need no dense solver iteration. Index by handle to detach only
    // the edited page when e.g. a joint breaks against a static anchor.
    static_set: SharedRoot<PagedCowVec<Row<P>, 32>>,
    disabled_set: PagedCowVec<Row<P>, 32>,
    statics: usize,
}
const LOCATION_PAGE_SIZE: usize = 256;
#[derive(Clone, Copy, Debug)]
struct Location {
    set: u32,
    local: u32,
}
impl Default for Location {
    fn default() -> Self {
        Self {
            set: NULL_INDEX,
            local: NULL_INDEX,
        }
    }
}
// The sleeping directory and the location pages are one generation. Keep
// them on the writer until every snapshot has released that directory.
#[derive(Debug)]
struct SleepingGeneration<P: WorldPos2> {
    root: SleepingDirectory<Slab<P>>,
    locations: PagedCowVec<Location, LOCATION_PAGE_SIZE>,
}
#[derive(Debug, Default)]
struct Pool<P: WorldPos2> {
    retired: Vec<SleepingGeneration<P>>,
    owned: bool,
    fixed_pages: CowPagePool<Row<P>, 32>,
    pages: CowPagePool<Location, LOCATION_PAGE_SIZE>,
    roots: Vec<SleepingDirectory<Slab<P>>>,
    slabs: Vec<Arc<Slab<P>>>,
}
// A root slot can be destroyed or reused before the next solve. Count its
// surviving members without changing the last solve's archived root labels.
#[derive(Debug, Default)]
struct AwakeRoots {
    members: Vec<u32>,
    distinct: usize,
}
impl AwakeRoots {
    fn add(&mut self, root: u32) {
        if root == NULL_INDEX {
            return;
        }
        let i = root as usize;
        if self.members.len() <= i {
            self.members.resize(i + 1, 0);
        }
        self.distinct += usize::from(self.members[i] == 0);
        self.members[i] += 1;
    }
    fn remove(&mut self, root: u32) {
        if root != NULL_INDEX {
            let n = &mut self.members[root as usize];
            *n -= 1;
            self.distinct -= usize::from(*n == 0);
        }
    }
}
#[derive(Debug, Default)]
pub(crate) struct BodyStore<P: WorldPos2 = Vec2> {
    // Each awake row remembers the root it contributed to, even while a manual
    // sleep edit is rewriting the body's circular links for a new component.
    sets: SolverSets<Row<P>, u32, Slab<P>>,
    roots: AwakeRoots,
    cold: ColdSets<P>,
    locations: PagedCowVec<Location, LOCATION_PAGE_SIZE>,
    sleeping: usize,
    islands: usize,
    disabled: usize,
    vacant: Row<P>,
    pool: Pool<P>,
}
impl<P: WorldPos2> Clone for BodyStore<P> {
    fn clone(&self) -> Self {
        let mut dst = Self::default();
        dst.restore_from(self);
        dst
    }
    fn clone_from(&mut self, source: &Self) {
        self.restore_from(source);
    }
}
impl<P: WorldPos2> BodyStore<P> {
    pub(crate) fn len(&self) -> usize {
        self.locations.len()
    }
    pub(crate) fn get_mut(&mut self, i: usize) -> Option<&mut BodyData2d> {
        (self.locations.get(i)?.set != NULL_INDEX).then(|| &mut self[i])
    }
    pub(crate) fn get(&self, i: usize) -> Option<&BodyData2d> {
        self.row(i).map(|r| &r.0)
    }
    pub(super) fn pose_history(&self, i: usize) -> Option<&precision::PoseHistory2d> {
        self.row(i)?.1.as_ref().first()
    }
    pub(super) fn history(&self, i: usize) -> &precision::PoseHistory2d {
        self.pose_history(i).expect("hybrid pose")
    }
    pub(super) fn history_mut(&mut self, i: usize) -> &mut precision::PoseHistory2d {
        self.row_mut(i).1.as_mut().first_mut().expect("hybrid pose")
    }
    pub(super) fn init_position(&mut self, i: usize, p: DVec2) {
        *self.history_mut(i) = precision::PoseHistory2d {
            current: p.into(),
            previous: p.into(),
        };
    }
    pub(super) fn set_position(&mut self, i: usize, p: DVec2) {
        self.history_mut(i).current = p.into();
    }
    pub(super) fn position(&self, i: usize) -> DVec2 {
        self.history(i).current.hi
    }
    pub(super) fn previous(&self, i: usize) -> DVec2 {
        self.history(i).previous.hi
    }
    fn row(&self, i: usize) -> Option<&Row<P>> {
        let l = *self.locations.get(i)?;
        let sims = match l.set {
            SET_AWAKE => &self.sets.awake_set.sims,
            SET_STATIC => return self.cold.static_set.get(i),
            SET_DISABLED => return self.cold.disabled_set.get(i),
            NULL_INDEX => return Some(&self.vacant),
            s => {
                &self
                    .sets
                    .sleeping_directory()
                    .get((s - FIRST_SLEEPING_SET) as usize)?
                    .as_ref()?
                    .sims
            }
        };
        sims.get(l.local as usize)
    }
    pub(crate) fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &BodyData2d> + DoubleEndedIterator + Clone {
        (0..self.len()).map(|i| &self[i])
    }
    pub(super) fn awake_rows_mut(&mut self) -> (&[u32], &mut [Row<P>]) {
        let set = &mut self.sets.awake_set;
        (&set.body_indices, &mut set.sims)
    }
    pub(super) fn awake(&self) -> &[u32] {
        &self.sets.awake_set.body_indices
    }
    pub(super) fn in_awake_set(&self, id: u32) -> bool {
        self.locations
            .get(id as usize)
            .is_some_and(|l| l.set == SET_AWAKE)
    }
    pub(super) fn awake_roots(&self) -> usize {
        self.roots.distinct
    }
    pub(super) fn set_awake_root(&mut self, i: usize, root: u32) {
        let loc = self.locations.get(i).expect("live body");
        debug_assert_eq!(loc.set, SET_AWAKE);
        let old = &mut self.sets.awake_set.states[loc.local as usize];
        if *old != root {
            self.roots.remove(*old);
            self.roots.add(root);
            *old = root;
        }
        self.sets.awake_set.sims[loc.local as usize].0.island_root = root;
    }
    pub(super) fn sleeping_count(&self) -> usize {
        self.sleeping
    }
    pub(super) fn sleeping_islands(&self) -> usize {
        self.islands
    }
    pub(super) fn static_count(&self) -> usize {
        self.cold.statics
    }
    pub(super) fn disabled_count(&self) -> usize {
        self.disabled
    }
    pub(super) fn same_fixed_sets(&self, other: &Self) -> bool {
        self.disabled == other.disabled
            && self.cold.statics == other.cold.statics
            && self
                .cold
                .static_set
                .shares_directory_with(&other.cold.static_set)
            && self
                .cold
                .disabled_set
                .shares_directory_with(&other.cold.disabled_set)
            && self.same_fixed_membership(other)
    }
    // Leaving a fixed set changes only the location, not the old cold row.
    // Forks can perform the same number of edits on different slots. Compare
    // both endpoints on detached pages, ignoring awake/sleep transitions
    // handled separately by the incremental proxy refresh.
    fn same_fixed_membership(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.locations.shares_directory_with(&other.locations) {
            return true;
        }
        let membership = |store: &Self, i| {
            store.locations.get(i).map(|loc| match loc.set {
                SET_STATIC | SET_DISABLED | NULL_INDEX => loc.set,
                _ => SET_AWAKE,
            })
        };
        (0..self.locations.page_count()).all(|page| {
            let start = page * LOCATION_PAGE_SIZE;
            self.locations.shares_page_with(&other.locations, page)
                || (start..self.len().min(start + LOCATION_PAGE_SIZE))
                    .all(|i| membership(self, i) == membership(other, i))
        })
    }
    pub(super) fn same_sleepers(&self, other: &Self) -> bool {
        Arc::ptr_eq(
            self.sets.sleeping_directory(),
            other.sets.sleeping_directory(),
        )
    }
    // A body can wake, move and fall asleep again between two snapshots.
    // Only replaced slabs can have changed poses at both sleeping endpoints.
    pub(super) fn changed_sleeping_poses(&self, old: &Self, out: &mut Vec<usize>) {
        let previous = old.sets.sleeping_directory();
        for (index, entry) in self.sets.sleeping_directory().iter().enumerate() {
            let Some(slab) = entry else { continue };
            if previous
                .get(index)
                .and_then(Option::as_ref)
                .is_some_and(|s| Arc::ptr_eq(s, slab))
            {
                continue;
            }
            for (&id, (body, _)) in slab.body_indices.iter().zip(&slab.sims) {
                let i = id as usize;
                if body.first_shape != u32::MAX
                    && !old[i].awake
                    && (old[i].transform != body.transform
                        || (P::DOUBLE && old.history(i).current != self.history(i).current))
                {
                    out.push(i);
                }
            }
        }
    }
    // The reverse index is runtime scratch. Never copy its slot high-water mark
    // into snapshots. Touch only the old and new active ordinals on restore.
    pub(super) fn restore_from(&mut self, source: &Self) {
        if !self.same_sleepers(source) {
            self.retire_sleepers();
            // Restoring our own generation takes it back out of the pool.
            let prior = self
                .pool
                .retired
                .iter()
                .position(|g| Arc::ptr_eq(&g.root, source.sets.sleeping_directory()));
            if let Some(i) = prior {
                self.pool.retired.swap_remove(i);
            }
            self.pool.owned = prior.is_some();
        }
        source.copy_into(self);
        for &root in &self.sets.awake_set.states {
            self.roots.add(root);
        }
    }
    pub(super) fn copy_into(&self, dst: &mut Self) {
        let src = &self.sets.awake_set;
        let hot = &mut dst.sets.awake_set;
        if dst.roots.distinct != 0 {
            for &root in &hot.states {
                dst.roots.remove(root);
            }
        }
        hot.sims.clone_from(&src.sims);
        hot.states.clone_from(&src.states);
        hot.body_indices.clone_from(&src.body_indices);
        dst.prepare_transition();
        dst.locations
            .restore_from_pooled(&self.locations, &mut dst.pool.pages);
        dst.cold.static_set.clone_from(&self.cold.static_set);
        dst.cold
            .disabled_set
            .restore_from_pooled(&self.cold.disabled_set, &mut dst.pool.fixed_pages);
        dst.cold.statics = self.cold.statics;
        dst.sleeping = self.sleeping;
        dst.islands = self.islands;
        dst.disabled = self.disabled;
        self.sets.copy_sleeping_into_pooled(
            &mut dst.sets,
            &mut dst.pool.roots,
            &mut dst.pool.slabs,
        );
    }
    pub(super) fn try_reserve(&mut self, n: usize) -> Result<(), PhysicsError> {
        let a = &mut self.sets.awake_set;
        let err = |_| PhysicsError::CapacityExceeded;
        a.sims.try_reserve(n).map_err(err)?;
        a.states.try_reserve(n).map_err(err)?;
        a.body_indices.try_reserve(n).map_err(err)?;
        self.roots
            .members
            .try_reserve(
                self.len()
                    .saturating_add(n)
                    .saturating_sub(self.roots.members.len()),
            )
            .map_err(err)?;
        self.sets
            .try_reserve_sleeping_vacancies(self.len().saturating_add(n))
    }
    fn locate(&mut self, i: usize, set: u32, local: u32) {
        while self.len() <= i {
            self.locations.push(Location::default());
        }
        *self
            .locations
            .get_mut_pooled(i, &mut self.pool.pages)
            .expect("allocated body slot") = Location { set, local };
    }
    fn retire_sleepers(&mut self) {
        if self.pool.owned && Arc::strong_count(self.sets.sleeping_directory()) > 1 {
            self.pool.retired.push(SleepingGeneration {
                root: self.sets.sleeping_directory().clone(),
                locations: self.locations.clone(),
            });
        }
    }
    fn prepare_transition(&mut self) {
        let pool = &mut self.pool;
        let mut i = 0;
        while i < pool.retired.len() {
            let Some(entries) = Arc::get_mut(&mut pool.retired[i].root) else {
                i += 1;
                continue;
            };
            for mut slab in entries.drain(..).flatten() {
                if Arc::get_mut(&mut slab).is_some() {
                    pool.slabs.push(slab);
                }
            }
            let generation = pool.retired.swap_remove(i);
            generation.locations.recycle_into(&mut pool.pages);
            pool.roots.push(generation.root);
        }
    }
    fn prepare_sleeping_write(&mut self) {
        if Arc::strong_count(self.sets.sleeping_directory()) > 1 {
            self.prepare_transition();
            self.retire_sleepers();
            self.sets.prepare_sleeping_write(&mut self.pool.roots);
        }
        self.pool.owned = true;
    }
    fn unlink(&mut self, i: usize) {
        let Some(&l) = self.locations.get(i) else {
            return;
        };
        let moved = match l.set {
            SET_AWAKE => {
                self.roots
                    .remove(self.sets.awake_set.states[l.local as usize]);
                self.sets.awake_set.swap_remove(l.local)
            }
            SET_STATIC => {
                self.cold.statics -= 1;
                None
            }
            SET_DISABLED => {
                self.disabled -= usize::from(self[i].disabled);
                None
            }
            NULL_INDEX => return,
            s => {
                self.prepare_sleeping_write();
                let slab = self.sets.sleeping_set_mut(s).expect("live sleeping slab");
                let moved = slab.swap_remove(l.local);
                if slab.sims.is_empty() {
                    self.release(s);
                }
                self.sleeping -= 1;
                moved
            }
        };
        if let Some((j, local)) = moved {
            self.locate(j as usize, l.set, local);
        }
    }
    pub(super) fn remove(&mut self, i: usize) {
        if P::DOUBLE {
            // V1 retains previous poses for retired slots until generation reuse.
            let prev = self.previous(i);
            self.unlink(i);
            let local = self.store_fixed(i, SET_DISABLED, Default::default());
            self.locate(i, SET_DISABLED, local);
            self.history_mut(i).previous = prev.into();
        } else {
            self.unlink(i);
            self.locate(i, NULL_INDEX, NULL_INDEX);
        }
    }
    fn release(&mut self, set: u32) {
        self.islands -= 1;
        if let Some(mut slab) = self.sets.take_sleeping_set(set)
            && Arc::get_mut(&mut slab).is_some()
        {
            self.pool.slabs.push(slab);
        }
    }
    fn store_fixed(&mut self, i: usize, set: u32, row: Row<P>) -> u32 {
        let rows = if set == SET_STATIC {
            self.cold
                .static_set
                .exclusive(|next, old| next.restore_from_pooled(old, &mut self.pool.fixed_pages))
        } else {
            &mut self.cold.disabled_set
        };
        while rows.len() <= i {
            rows.push(Default::default());
        }
        *rows
            .get_mut_pooled(i, &mut self.pool.fixed_pages)
            .expect("allocated slot") = row;
        i as u32
    }
    pub(crate) fn assign(&mut self, i: usize, b: BodyData2d, kind: BodyType) {
        let history = self.row(i).map_or_else(Default::default, |r| r.1);
        self.unlink(i);
        let row = (b, history);
        let id = i as u32;
        let (set, local) = if b.disabled || b.quarantined {
            self.disabled += usize::from(b.disabled);
            (SET_DISABLED, self.store_fixed(i, SET_DISABLED, row))
        } else if kind == BodyType::Static {
            self.cold.statics += 1;
            (SET_STATIC, self.store_fixed(i, SET_STATIC, row))
        } else {
            let root = if kind == BodyType::Dynamic {
                b.island_root
            } else {
                NULL_INDEX
            };
            self.roots.add(root);
            (SET_AWAKE, self.sets.awake_set.push(id, row, root))
        };
        self.locate(i, set, local);
    }
    // A complete circular component is frozen in one slab, in its existing wake order.
    pub(super) fn park(&mut self, root: usize) {
        self.prepare_sleeping_write();
        if self.pool.roots.capacity() == 0 {
            self.pool.roots.reserve(2);
        }
        if self.pool.slabs.capacity() <= self.islands {
            self.pool
                .slabs
                .reserve(self.islands + 1 - self.pool.slabs.len());
        }
        let mut slab = self.pool.slabs.pop().unwrap_or_default();
        let data = Arc::make_mut(&mut slab);
        data.sims.clear();
        data.body_indices.clear();
        let mut i = root;
        loop {
            let row = *self.row(i).expect("live body");
            self.unlink(i);
            data.push(i as u32, row);
            i = row.0.sleep_next as usize;
            if i == root {
                break;
            }
        }
        self.islands += 1;
        self.sleeping += data.sims.len();
        let set = self.sets.alloc_sleeping_set(slab);
        let mut i = root;
        let mut local = 0;
        loop {
            self.locate(i, set, local);
            i = self[i].sleep_next as usize;
            if i == root {
                break;
            }
            local += 1;
        }
    }
    pub(super) fn wake(&mut self, i: usize) {
        let set = self.locations.get(i).expect("live body").set;
        if set < FIRST_SLEEPING_SET {
            return;
        }
        if self.pool.roots.capacity() == 0 {
            self.pool.roots.reserve(2);
        }
        self.prepare_sleeping_write();
        let mut slab = self
            .sets
            .take_sleeping_set(set)
            .expect("live sleeping slab");
        self.islands -= 1;
        self.sleeping -= slab.sims.len();
        for (&id, &b) in slab.body_indices.iter().zip(&slab.sims) {
            self.roots.add(b.0.island_root);
            let local = self.sets.awake_set.push(id, b, b.0.island_root);
            self.locate(id as usize, SET_AWAKE, local);
        }
        if Arc::get_mut(&mut slab).is_some() {
            self.pool.slabs.push(slab);
        }
    }

    pub(super) fn validate_invariants(
        &self,
        slots: &PagedCowVec<BodySlot, 256>,
        active: &[usize],
    ) -> Result<(), PhysicsError> {
        use PhysicsError::InvalidHandle;
        if self.locations.len() != slots.len() {
            return Err(InvalidHandle);
        }
        let awake = &self.sets.awake_set;
        if awake.sims.len() != awake.body_indices.len()
            || awake.sims.len() != awake.states.len()
            || awake.sims.len() != active.len()
        {
            return Err(InvalidHandle);
        }
        let mut statics_seen = 0usize;
        let mut disabled_seen = 0usize;
        for i in 0..self.locations.len() {
            let slot = *slots.get(i).ok_or(InvalidHandle)?;
            let loc = *self.locations.get(i).ok_or(InvalidHandle)?;
            if !slot.is_alive() {
                if P::DOUBLE {
                    if loc.set != SET_DISABLED || loc.local != i as u32 {
                        return Err(InvalidHandle);
                    }
                } else if loc.set != NULL_INDEX || loc.local != NULL_INDEX {
                    return Err(InvalidHandle);
                }
                continue;
            }
            let b = self.get(i).ok_or(InvalidHandle)?;
            if b.disabled || b.quarantined {
                if loc.set != SET_DISABLED || loc.local != i as u32 {
                    return Err(InvalidHandle);
                }
                disabled_seen += usize::from(b.disabled);
            } else if slot.body_type() == BodyType::Static {
                if loc.set != SET_STATIC || loc.local != i as u32 {
                    return Err(InvalidHandle);
                }
                statics_seen += 1;
            } else if b.awake {
                if loc.set != SET_AWAKE
                    || awake.body_indices.get(loc.local as usize) != Some(&(i as u32))
                {
                    return Err(InvalidHandle);
                }
            } else {
                if loc.set < FIRST_SLEEPING_SET {
                    return Err(InvalidHandle);
                }
                let slab = self
                    .sets
                    .sleeping_directory()
                    .get((loc.set - FIRST_SLEEPING_SET) as usize)
                    .and_then(Option::as_ref)
                    .ok_or(InvalidHandle)?;
                if slab.body_indices.get(loc.local as usize) != Some(&(i as u32)) {
                    return Err(InvalidHandle);
                }
            }
        }
        let mut root_counts = alloc::vec![0u32; self.roots.members.len()];
        let mut distinct = 0usize;
        for (local, (&body_idx, &root)) in awake.body_indices.iter().zip(&awake.states).enumerate()
        {
            let loc = *self.locations.get(body_idx as usize).ok_or(InvalidHandle)?;
            if loc.set != SET_AWAKE || loc.local as usize != local {
                return Err(InvalidHandle);
            }
            if root != NULL_INDEX {
                let r = root as usize;
                let count = root_counts.get_mut(r).ok_or(InvalidHandle)?;
                distinct += usize::from(*count == 0);
                *count += 1;
            }
        }
        if distinct != self.roots.distinct || root_counts != self.roots.members {
            return Err(InvalidHandle);
        }
        let mut islands_seen = 0usize;
        let mut sleeping_seen = 0usize;
        for (d, entry) in self.sets.sleeping_directory().iter().enumerate() {
            let Some(slab) = entry else {
                continue;
            };
            if slab.sims.is_empty() || slab.sims.len() != slab.body_indices.len() {
                return Err(InvalidHandle);
            }
            let set = FIRST_SLEEPING_SET + d as u32;
            islands_seen += 1;
            sleeping_seen += slab.sims.len();
            for (local, &body_idx) in slab.body_indices.iter().enumerate() {
                let loc = *self.locations.get(body_idx as usize).ok_or(InvalidHandle)?;
                if loc.set != set || loc.local as usize != local {
                    return Err(InvalidHandle);
                }
            }
        }
        if statics_seen != self.cold.statics
            || disabled_seen != self.disabled
            || islands_seen != self.islands
            || sleeping_seen != self.sleeping
        {
            return Err(InvalidHandle);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn swap_location_for_test(&mut self, i: usize, set: u32, local: u32) -> (u32, u32) {
        let loc = self
            .locations
            .get_mut_pooled(i, &mut self.pool.pages)
            .unwrap();
        let prev = (loc.set, loc.local);
        *loc = Location { set, local };
        prev
    }
}
impl<P: WorldPos2> Index<usize> for BodyStore<P> {
    type Output = BodyData2d;
    fn index(&self, i: usize) -> &Self::Output {
        self.get(i).expect("body index in bounds")
    }
}
impl<P: WorldPos2> IndexMut<usize> for BodyStore<P> {
    fn index_mut(&mut self, i: usize) -> &mut Self::Output {
        &mut self.row_mut(i).0
    }
}
impl<P: WorldPos2> BodyStore<P> {
    pub(super) fn row_mut(&mut self, i: usize) -> &mut Row<P> {
        let l = *self.locations.get(i).expect("body index in bounds");
        let sims = match l.set {
            SET_AWAKE => &mut self.sets.awake_set.sims,
            SET_STATIC => {
                return self
                    .cold
                    .static_set
                    .exclusive(|next, old| {
                        next.restore_from_pooled(old, &mut self.pool.fixed_pages)
                    })
                    .get_mut_pooled(i, &mut self.pool.fixed_pages)
                    .expect("static body");
            }
            SET_DISABLED => {
                return self
                    .cold
                    .disabled_set
                    .get_mut_pooled(i, &mut self.pool.fixed_pages)
                    .expect("disabled body");
            }
            s => {
                &mut self
                    .sets
                    .sleeping_set_mut(s)
                    .expect("live sleeping slab")
                    .sims
            }
        };
        &mut sims[l.local as usize]
    }
}
// Snapshot roots for sorted contact streams and slot-ordered constraint records.
// A displaced allocation can be reused as soon as the last branch releases it.
#[derive(Debug)]
pub(super) struct SharedRoot<R> {
    rows: Arc<R>,
    // Only the writer that created a generation retains it for recycling.
    // Snapshot slots and forks borrow it without pinning it in a second pool.
    owned: bool,
    spares: Vec<Arc<R>>,
}
pub(super) type SharedRows<T> = SharedRoot<Vec<T>>;
impl<R: Default> SharedRoot<R> {
    fn exclusive(&mut self, init: impl FnOnce(&mut R, &R)) -> &mut R {
        if Arc::get_mut(&mut self.rows).is_none() {
            // Each ring slot pins a different generation until its next capture.
            let mut next = self
                .spares
                .iter_mut()
                .position(|r| Arc::get_mut(r).is_some())
                .map(|i| self.spares.swap_remove(i))
                .unwrap_or_default();
            init(
                Arc::get_mut(&mut next).expect("exclusive spare"),
                &self.rows,
            );
            self.replace(next, true);
        } else {
            self.owned = true;
        }
        Arc::get_mut(&mut self.rows).expect("exclusive rows")
    }

    pub(super) fn restore_from(&mut self, src: &Arc<R>) {
        if !Arc::ptr_eq(&self.rows, src) {
            let index = self.spares.iter().position(|r| Arc::ptr_eq(r, src));
            let next = index.map_or_else(|| src.clone(), |i| self.spares.swap_remove(i));
            self.replace(next, index.is_some());
        }
    }
    pub(super) fn reserve_spares(&mut self) -> Result<(), PhysicsError> {
        self.spares
            .try_reserve(8_usize.saturating_sub(self.spares.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)
    }

    fn replace(&mut self, next: Arc<R>, owned: bool) {
        let old = core::mem::replace(&mut self.rows, next);
        if self.owned {
            self.spares.push(old);
        }
        self.owned = owned;
    }
}
impl<R: Default> Default for SharedRoot<R> {
    fn default() -> Self {
        Self {
            rows: Arc::default(),
            owned: false,
            spares: Vec::new(),
        }
    }
}
impl<R: Default> Clone for SharedRoot<R> {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows.clone(),
            owned: false,
            spares: Vec::new(),
        }
    }
    fn clone_from(&mut self, src: &Self) {
        self.restore_from(&src.rows);
    }
}
impl<T> SharedRows<T> {
    // A filtered snapshot replaces every row. Never copy a shared generation
    // just to discard its contents. The slot owns and recycles its filtered roots.
    pub(super) fn overwrite(&mut self) -> &mut Vec<T> {
        self.exclusive(|_, _| {})
    }

    pub(super) fn capture_into(&self, slot: &mut Arc<Vec<T>>) {
        // A writer retains its displaced generation in spares before restoring
        // an anchor or detaching. Releasing this slot unpins it in that pool.
        Arc::clone_from(slot, &self.rows);
    }
}
impl<R> core::ops::Deref for SharedRoot<R> {
    type Target = R;
    fn deref(&self) -> &Self::Target {
        &self.rows
    }
}
impl<T: Clone> core::ops::DerefMut for SharedRows<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.exclusive(Vec::clone_from)
    }
}
impl<'a, T> IntoIterator for &'a SharedRows<T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a, T: Clone> IntoIterator for &'a mut SharedRows<T> {
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        if self.is_empty() {
            [].iter_mut()
        } else {
            self.iter_mut()
        }
    }
}

#[test]
fn pinned_sleepers_wake_before_any_row_write() {
    for op in 0..5 {
        let mut w = super::World2d::new();
        let id = w
            .create_body(BodyDesc2d {
                start_asleep: true,
                ..BodyDesc2d::dynamic_at(Vec2::ZERO)
            })
            .unwrap();
        w.attach_shape(
            id,
            ShapeDesc2d::new(Shape2d::Circle(
                baryx_geom2d::Circle2d::try_new(0.25).unwrap(),
            )),
        )
        .unwrap();
        let mut snap = World2dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let directory = snap.bodies.sets.sleeping_directory();
        let slab = directory[0].as_ref().unwrap();
        assert!(Arc::strong_count(directory) >= 2);
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        for x in [f32::NAN, f32::MAX] {
            assert_eq!(
                w.apply_impulse(id, Vec2::splat(x)),
                Err(PhysicsError::NonFinite)
            );
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
            assert!(Arc::ptr_eq(directory, w.bodies.sets.sleeping_directory()));
        }
        let spare = w.bodies.pool.slabs.len();
        match op {
            0 => w.apply_impulse(id, Vec2::X),
            1 => w.apply_force(id, Vec2::Y),
            2 => w.apply_torque(id, 1.),
            3 => w.apply_angular_impulse(id, 1.),
            _ => w.set_body_velocity(id, Vec2::X, 1.),
        }
        .unwrap();
        assert!(w.bodies[id.index as usize].awake);
        assert!(!slab.sims[0].0.awake);
        assert_eq!(Arc::strong_count(slab), 1);
        // A write before take_sleeping_set would leave an exclusive clone in the pool.
        assert_eq!(w.bodies.pool.slabs.len(), spare);
        w.restore_snapshot(&snap).unwrap();
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
    }
}
