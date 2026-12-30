//! Shared Tier-0 directories and pooled copy-on-write pages.
#![warn(missing_docs)]
use crate::error::PhysicsError;
use crate::error::PhysicsError::CapacityExceeded;
use alloc::sync::Arc;
use alloc::vec::Vec;

type Page<T> = Arc<[T]>;
type Directory<T> = Arc<Vec<Page<T>>>;

#[inline]
fn alloc_default_page<T: Default>(len: usize) -> Page<T> {
    Arc::from_iter((0..len).map(|_| T::default()))
}

#[inline]
fn clone_page_on_heap<T: Clone>(page: &[T]) -> Page<T> {
    Arc::from_iter(page.iter().cloned())
}

#[inline]
fn page_mut<T: Clone>(page: &mut Page<T>) -> &mut [T] {
    if Arc::get_mut(page).is_none() {
        *page = clone_page_on_heap(page);
    }
    Arc::get_mut(page).expect("unique page")
}

const MAX_AUTO_RECYCLE_PAGES: usize = 1024;
const MAX_AUTO_RECYCLE_ROOTS: usize = 64;

/// Bounded cache of unique page and directory allocations for sleeping-set migration.
///
/// In explicit hard-budget mode (`try_reserve_pages` / `try_reserve_pages_only` /
/// `try_reserve_directories`), recycled resources are strictly capped to the reserved limits
/// (`Some(limit)`), including strict zero-page budgets (`Some(0)`). In default unbounded mode
/// (`page_limit == None` / `root_limit == None`), the pool tracks the observed high-water mark of
/// fallback allocations so repeated restore/write cycles reach steady-state zero allocations.
#[derive(Debug, Default)]
pub struct CowPagePool<T: Clone + Default, const N: usize> {
    pages: Vec<Page<T>>,
    roots: Vec<Directory<T>>,
    page_limit: Option<usize>,
    root_limit: Option<usize>,
    root_width: usize,
    auto_page_cap: usize,
    auto_root_cap: usize,
}
impl<T: Clone + Default, const N: usize> CowPagePool<T, N> {
    /// Number of currently cached spare pages ready for zero-allocation CoW detaches.
    #[inline(always)]
    pub fn available_pages(&self) -> usize {
        self.pages.len()
    }

    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensures at least `count` spare pages are pre-allocated in the pool without touching
    /// directory count or width.
    ///
    /// Transitions the page pool into explicit hard-budget mode (`Some(limit)`), including
    /// strict zero-page budgets when `count == 0` (discarding any previously auto-recycled
    /// pages from unbounded mode). Call [`Self::try_reserve_directories`] separately to
    /// configure directory count and width.
    /// Vector capacity and allocation errors return [`PhysicsError::CapacityExceeded`].
    /// Individual `Arc` allocations and `T::default` remain infallible APIs on stable Rust.
    pub fn try_reserve_pages_only(&mut self, count: usize) -> Result<(), PhysicsError> {
        self.reserve_pages(count, false)
    }

    fn reserve_pages(&mut self, count: usize, include_directory: bool) -> Result<(), PhysicsError> {
        core::alloc::Layout::array::<[T; N]>(count).map_err(|_| CapacityExceeded)?;
        self.pages
            .try_reserve(count.saturating_sub(self.pages.len()))
            .map_err(|_| CapacityExceeded)?;
        if include_directory && count > 0 && self.root_limit.is_none() {
            self.try_reserve_directories(1, self.root_width.max(1))?;
        }
        let limit = self.page_limit.map_or(count, |limit| limit.max(count));
        if self.pages.len() > limit {
            self.pages.truncate(limit);
        }
        while self.pages.len() < count {
            self.pages.push(alloc_default_page(N));
        }
        self.page_limit = Some(limit);
        Ok(())
    }

    /// Ensures at least `count` spare pages are pre-allocated in the pool.
    ///
    /// For backward compatibility with single-page callers that do not call
    /// [`Self::try_reserve_directories`], when `count > 0` and no directory budget has been
    /// configured yet (`root_limit` is unset), this also reserves 1 directory of width
    /// `self.root_width.max(1)` without inflating `root_width` to `count`. Callers that
    /// configure directories explicitly should prefer [`Self::try_reserve_pages_only`] followed
    /// by [`Self::try_reserve_directories`].
    /// Vector capacity and allocation errors return [`PhysicsError::CapacityExceeded`].
    /// Individual `Arc` allocations and `T::default` remain infallible APIs on stable Rust.
    pub fn try_reserve_pages(&mut self, count: usize) -> Result<(), PhysicsError> {
        self.reserve_pages(count, true)
    }

    /// Prepares spare directories separately for large worlds with sparse writes.
    /// Returns [PhysicsError::CapacityExceeded] for unrepresentable sizes or failed
    /// vector allocations. As with [Self::try_reserve_pages], Arc creation is infallible.
    pub fn try_reserve_directories(
        &mut self,
        count: usize,
        width: usize,
    ) -> Result<(), PhysicsError> {
        let width = self.root_width.max(width);
        let limit = self.root_limit.map_or(count, |limit| limit.max(count));
        let slots = count
            .max(self.roots.len().min(limit))
            .max(1)
            .checked_mul(width)
            .ok_or(CapacityExceeded)?;
        core::alloc::Layout::array::<Page<T>>(slots).map_err(|_| CapacityExceeded)?;
        self.roots
            .try_reserve(count.saturating_sub(self.roots.len()))
            .map_err(|_| CapacityExceeded)?;
        if self.roots.len() > limit {
            self.roots.truncate(limit);
        }
        for root in &mut self.roots {
            let entries = Arc::get_mut(root).ok_or(CapacityExceeded)?;
            entries.try_reserve(width).map_err(|_| CapacityExceeded)?;
        }
        while self.roots.len() < count {
            let mut entries = Vec::new();
            entries.try_reserve(width).map_err(|_| CapacityExceeded)?;
            self.roots.push(Arc::new(entries));
        }
        self.root_limit = Some(limit);
        self.root_width = width;
        Ok(())
    }

    #[inline]
    fn effective_page_limit(&self) -> usize {
        self.page_limit.unwrap_or(self.auto_page_cap)
    }

    #[inline]
    fn effective_root_limit(&self) -> usize {
        self.root_limit.unwrap_or(self.auto_root_cap)
    }

    fn take_or_alloc_root(&mut self, min_width: usize) -> Directory<T> {
        if let Some(pos) = self.roots.iter().rposition(|r| r.capacity() >= min_width) {
            return self.roots.swap_remove(pos);
        }
        if let Some(root) = self.roots.pop() {
            return root;
        }
        if self.root_limit.is_none() && self.auto_root_cap < MAX_AUTO_RECYCLE_ROOTS {
            self.auto_root_cap += 1;
            let need = self.auto_root_cap.saturating_sub(self.roots.len());
            let _ = self.roots.try_reserve(need);
        }
        Arc::default()
    }

    /// Accepts only uniquely owned pages, up to the reserved limit (or observed high-water mark
    /// in unbounded default mode) without allocating.
    pub fn recycle(&mut self, mut page: Page<T>) {
        if self.pages.len() < self.effective_page_limit()
            && self.pages.len() < self.pages.capacity()
            && page.len() == N
            && Arc::get_mut(&mut page).is_some()
        {
            self.pages.push(page);
        }
    }
    /// Takes unique scratch storage. Recycled contents must be overwritten before use.
    pub fn take_or_alloc(&mut self) -> Page<T> {
        if let Some(page) = self.pages.pop() {
            return page;
        }
        if self.page_limit.is_none() && self.auto_page_cap < MAX_AUTO_RECYCLE_PAGES {
            self.auto_page_cap += 1;
            let need = self.auto_page_cap.saturating_sub(self.pages.len());
            let _ = self.pages.try_reserve(need);
        }
        alloc_default_page(N)
    }
}

/// Copy-on-write vector partitioned into fixed-capacity heap-allocated `Arc<[T]>` pages.
#[derive(Clone, Debug)]
pub struct PagedCowVec<T: Clone + Default, const PAGE_SIZE: usize> {
    pages: Directory<T>,
    len: usize,
    epoch: u64,
}

impl<T: Clone + Default, const PAGE_SIZE: usize> Default for PagedCowVec<T, PAGE_SIZE> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone + Default, const PAGE_SIZE: usize> PagedCowVec<T, PAGE_SIZE> {
    /// Creates an empty paged CoW vector (`PAGE_SIZE` must be non-zero).
    #[inline]
    pub fn new() -> Self {
        const { assert!(PAGE_SIZE > 0, "PAGE_SIZE must be non-zero") };
        Self {
            pages: Arc::default(),
            len: 0,
            epoch: 0,
        }
    }

    /// Number of logical elements stored.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no elements are stored.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` if the directory or any backing page is shared with another clone/snapshot.
    #[inline]
    pub fn has_shared_pages(&self) -> bool {
        Arc::strong_count(&self.pages) > 1
            || self.pages.iter().any(|page| Arc::strong_count(page) > 1)
    }

    /// Number of allocated `Arc` pages.
    #[inline(always)]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Monotonic mutation counter bumped on every write, enabling $O(1)$ snapshot epoch checks.
    #[inline(always)]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Immutable indexed read (zero refcount writes, never copies pages).
    #[inline(always)]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index >= self.len {
            return None;
        }
        let page = index / PAGE_SIZE;
        let slot = index % PAGE_SIZE;
        Some(&self.pages[page][slot])
    }

    /// Copy-on-write mutable access to `index`; clones only the touched page if shared.
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        if index >= self.len {
            return None;
        }
        let page = index / PAGE_SIZE;
        let slot = index % PAGE_SIZE;
        self.epoch = self.epoch.wrapping_add(1);
        Some(&mut page_mut(&mut Arc::make_mut(&mut self.pages)[page])[slot])
    }

    /// Appends `value`, allocating a new page only when crossing a `PAGE_SIZE` boundary.
    pub fn push(&mut self, value: T) -> usize {
        let index = self.len;
        let page = index / PAGE_SIZE;
        let slot = index % PAGE_SIZE;
        if page == self.pages.len() {
            let mut block = alloc_default_page(PAGE_SIZE);
            Arc::get_mut(&mut block).expect("fresh page")[0] = value;
            Arc::make_mut(&mut self.pages).push(block);
        } else {
            page_mut(&mut Arc::make_mut(&mut self.pages)[page])[slot] = value;
        }
        self.len += 1;
        self.epoch = self.epoch.wrapping_add(1);
        index
    }

    /// Ensures `len >= new_len`, filling new slots with `T::default()`.
    pub fn try_resize_default(&mut self, new_len: usize) -> Result<(), PhysicsError> {
        if new_len <= self.len {
            return Ok(());
        }
        let count = new_len.div_ceil(PAGE_SIZE);
        core::alloc::Layout::array::<[T; PAGE_SIZE]>(count).map_err(|_| CapacityExceeded)?;
        if count > self.pages.len() {
            if Arc::get_mut(&mut self.pages).is_none() {
                let mut entries = Vec::new();
                entries.try_reserve(count).map_err(|_| CapacityExceeded)?;
                entries.extend_from_slice(&self.pages);
                self.pages = Arc::new(entries);
            }
            let pages = Arc::make_mut(&mut self.pages);
            pages
                .try_reserve(count - pages.len())
                .map_err(|_| CapacityExceeded)?;
            pages.resize_with(count, || alloc_default_page(PAGE_SIZE));
        }
        self.len = new_len;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    /// Restores directory identity even across branches with equal mutation counters.
    pub fn restore_from(&mut self, snapshot: &Self) {
        if !Arc::ptr_eq(&self.pages, &snapshot.pages) {
            self.pages = snapshot.pages.clone();
        }
        self.len = snapshot.len;
        self.epoch = snapshot.epoch;
    }

    /// Restores the shared snapshot and recycles the displaced branch's unique
    /// directory and pages into the bounded pool without allocating.
    pub fn restore_from_pooled(&mut self, snapshot: &Self, pool: &mut CowPagePool<T, PAGE_SIZE>) {
        if self.shares_directory_with(snapshot) {
            self.restore_from(snapshot);
            return;
        }
        core::mem::replace(self, snapshot.clone()).recycle_into(pool);
    }

    /// Whether both vectors share the directory itself.
    pub fn shares_directory_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.pages, &other.pages)
    }

    /// Writes without allocating page or directory storage. Cloning T must also
    /// be allocation-free for a fully allocation-free write. Out-of-range indices
    /// return Ok(None). Insufficient scratch space leaves the vector and pool unchanged.
    pub fn try_get_mut_pooled(
        &mut self,
        index: usize,
        pool: &mut CowPagePool<T, PAGE_SIZE>,
    ) -> Result<Option<&mut T>, PhysicsError> {
        if index >= self.len {
            return Ok(None);
        }
        // A directory split shares every copied page, including a page that
        // currently has only one strong reference in the shared directory.
        match Arc::get_mut(&mut self.pages) {
            Some(root) => {
                if pool.pages.is_empty() && Arc::get_mut(&mut root[index / PAGE_SIZE]).is_none() {
                    return Err(CapacityExceeded);
                }
            }
            None => {
                if pool.pages.is_empty() {
                    return Err(CapacityExceeded);
                }
                // Recycled directories may be wider than the requested minimum.
                let spare = pool
                    .roots
                    .iter()
                    .rposition(|root| root.capacity() >= self.pages.len())
                    .ok_or(CapacityExceeded)?;
                let last = pool.roots.len() - 1;
                pool.roots.swap(spare, last);
            }
        }
        // Unique allocations cannot become shared through another branch.
        Ok(self.get_mut_pooled(index, pool))
    }

    /// Uses spare storage when available and falls back to allocating on exhaustion.
    /// Reserve one directory per branch and one page per dirty page for allocation-free writes.
    /// Cloning T itself must also be allocation-free (e.g. POD or Arc).
    pub fn get_mut_pooled(
        &mut self,
        index: usize,
        pool: &mut CowPagePool<T, PAGE_SIZE>,
    ) -> Option<&mut T> {
        if index >= self.len {
            return None;
        }
        if Arc::get_mut(&mut self.pages).is_none() {
            let mut root = pool.take_or_alloc_root(self.pages.len());
            let entries = Arc::get_mut(&mut root)?;
            entries.clear();
            entries.extend(self.pages.iter().cloned());
            self.pages = root;
        }
        let page = &mut Arc::get_mut(&mut self.pages)?[index / PAGE_SIZE];
        if Arc::get_mut(page).is_none() {
            let mut spare = pool.take_or_alloc();
            Arc::get_mut(&mut spare)?.clone_from_slice(page);
            *page = spare;
        }
        self.epoch = self.epoch.wrapping_add(1);
        Some(&mut Arc::get_mut(page)?[index % PAGE_SIZE])
    }
    /// Returns uniquely owned storage from an expired branch without allocating.
    pub fn recycle_into(mut self, pool: &mut CowPagePool<T, PAGE_SIZE>) {
        if let Some(root) = Arc::get_mut(&mut self.pages) {
            for page in root.drain(..) {
                pool.recycle(page);
            }
            if pool.roots.len() < pool.effective_root_limit()
                && pool.roots.len() < pool.roots.capacity()
                && root.capacity() >= pool.root_width
            {
                pool.roots.push(self.pages);
            }
        }
    }

    /// Returns `true` if page `page_index` shares the exact same `Arc` allocation with `other`.
    #[inline]
    pub fn shares_page_with(&self, other: &Self, page_index: usize) -> bool {
        match (self.pages.get(page_index), other.pages.get(page_index)) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_restore_reuses_the_same_page_and_directory_across_branches() {
        let mut snapshot = PagedCowVec::<u32, 4>::new();
        snapshot.try_resize_default(10).unwrap();
        let mut live = snapshot.clone();
        let mut pool = CowPagePool::new();
        pool.try_reserve_pages(1).unwrap();
        pool.try_reserve_directories(1, snapshot.page_count())
            .unwrap();
        let root = Arc::as_ptr(&pool.roots[0]);
        let entries = pool.roots[0].as_ptr();
        let page = Arc::as_ptr(&pool.pages[0]);
        for i in 0..64 {
            let index = i % snapshot.len();
            *live.try_get_mut_pooled(index, &mut pool).unwrap().unwrap() = 42;
            assert_eq!(Arc::as_ptr(&live.pages), root);
            assert_eq!(live.pages.as_ptr(), entries);
            assert_eq!(Arc::as_ptr(&live.pages[index / 4]), page);
            assert_eq!(snapshot.get(index), Some(&0));
            assert!(pool.pages.is_empty() && pool.roots.is_empty());
            live.restore_from_pooled(&snapshot, &mut pool);
            assert!(live.shares_directory_with(&snapshot));
            assert_eq!(live.epoch(), snapshot.epoch());
            assert_eq!(live.get(index), Some(&0));
            assert_eq!((pool.pages.len(), pool.roots.len()), (1, 1));
        }
    }

    #[test]
    fn strict_writes_preflight_splits_without_consuming_scratch() {
        let mut live = PagedCowVec::<u32, 4>::new();
        let mut narrow = CowPagePool::new();
        narrow.try_reserve_pages(1).unwrap();
        narrow.try_reserve_directories(1, 1).unwrap();
        let len = (narrow.roots[0].capacity() + 1) * 4;
        live.try_resize_default(len).unwrap();
        let mut pool = CowPagePool::new();
        assert_eq!(live.try_get_mut_pooled(len, &mut pool), Ok(None));
        *live.try_get_mut_pooled(0, &mut pool).unwrap().unwrap() = 1;
        let snapshot = live.clone();
        assert_eq!(live.try_get_mut_pooled(0, &mut pool), Err(CapacityExceeded));
        pool.try_reserve_directories(1, live.page_count()).unwrap();
        assert_eq!(live.try_get_mut_pooled(0, &mut pool), Err(CapacityExceeded));
        assert_eq!(pool.roots.len(), 1);
        assert!(live.shares_directory_with(&snapshot));
        assert_eq!(live.epoch(), snapshot.epoch());

        // A spare page does not compensate for an undersized directory.
        assert_eq!(
            live.try_get_mut_pooled(0, &mut narrow),
            Err(CapacityExceeded)
        );
        assert_eq!((narrow.pages.len(), narrow.roots.len()), (1, 1));
        assert!(live.shares_directory_with(&snapshot));

        pool.try_reserve_pages(1).unwrap();
        *live.try_get_mut_pooled(0, &mut pool).unwrap().unwrap() = 2;
        assert!(live.try_get_mut_pooled(1, &mut pool).unwrap().is_some());
        let epoch = live.epoch();
        assert_eq!(live.try_get_mut_pooled(4, &mut pool), Err(CapacityExceeded));
        assert_eq!(live.epoch(), epoch);
        assert!(live.shares_page_with(&snapshot, 1));
        assert_eq!(snapshot.get(0), Some(&1));
        assert_eq!(live.get(0), Some(&2));
    }

    #[test]
    fn strict_writes_find_a_wider_recycled_directory() {
        let mut pool = CowPagePool::<u32, 4>::new();
        pool.try_reserve_pages(1).unwrap();
        pool.try_reserve_directories(2, 1).unwrap();
        let width = pool.roots[0].capacity() + 1;
        let mut live = PagedCowVec::new();
        live.try_resize_default(width * 4).unwrap();
        let snapshot = live.clone();
        // The flexible path grows one directory. Put it behind a narrow spare.
        *live.get_mut_pooled(0, &mut pool).unwrap() = 42;
        let wide = live.pages.as_ptr();
        live.restore_from_pooled(&snapshot, &mut pool);
        pool.roots.reverse();
        *live.try_get_mut_pooled(0, &mut pool).unwrap().unwrap() = 24;
        assert_eq!(live.pages.as_ptr(), wide);
        assert_eq!(snapshot.get(0), Some(&0));
    }

    #[test]
    fn impossible_reservations_do_not_poison_pool_limits() {
        let mut pool = CowPagePool::<u32, 4>::new();
        assert_eq!(pool.try_reserve_pages(usize::MAX), Err(CapacityExceeded));
        assert_eq!(
            pool.try_reserve_directories(usize::MAX, 1),
            Err(CapacityExceeded)
        );
        assert_eq!(
            pool.try_reserve_directories(1, usize::MAX),
            Err(CapacityExceeded)
        );
        let mut values = PagedCowVec::<u64, 4>::new();
        values.push(7);
        let snapshot = values.clone();
        assert_eq!(values.try_resize_default(usize::MAX), Err(CapacityExceeded));
        assert_eq!(values.len(), 1);
        assert_eq!(values.epoch(), snapshot.epoch());
        assert!(values.shares_page_with(&snapshot, 0));
        assert_eq!(
            (pool.page_limit, pool.root_limit, pool.root_width),
            (None, None, 0)
        );
        pool.try_reserve_pages(2).unwrap();
        assert_eq!(
            (pool.pages.len(), pool.roots.len(), pool.root_width),
            (2, 1, 1)
        );
        pool.try_reserve_directories(1, 2).unwrap();
        assert_eq!(
            (pool.pages.len(), pool.roots.len(), pool.root_width),
            (2, 1, 2)
        );
        assert_eq!(
            pool.try_reserve_directories(1, usize::MAX),
            Err(CapacityExceeded)
        );
        assert_eq!(pool.root_width, 2);
    }

    #[test]
    fn cow_clone_shares_untouched_pages_and_isolates_mutated_page() {
        let mut live = PagedCowVec::<u32, 4>::new();
        for i in 0..10u32 {
            live.push(i * 10);
        }
        let snap = live.clone();
        assert_eq!(live.page_count(), 3);
        assert!(live.shares_page_with(&snap, 0));
        assert!(live.shares_page_with(&snap, 1));
        assert!(live.shares_page_with(&snap, 2));

        // Mutate page 1 only -> pages 0 and 2 remain pointer-shared.
        *live.get_mut(5).expect("valid slot") = 999;
        assert!(live.shares_page_with(&snap, 0));
        assert!(!live.shares_page_with(&snap, 1));
        assert!(live.shares_page_with(&snap, 2));
        assert_eq!(live.get(5), Some(&999));
        assert_eq!(snap.get(5), Some(&50));

        // Restore reverts page 1 back to shared Arc pointer.
        live.restore_from(&snap);
        assert!(live.shares_page_with(&snap, 1));
        assert_eq!(live.get(5), Some(&50));
        assert_eq!(live.epoch(), snap.epoch());

        // Regression guard: diverged rollback branches with equal epoch & len must not collide.
        let mut branch_a = snap.clone();
        let mut branch_b = snap.clone();
        *branch_a.get_mut(0).unwrap() = 111;
        *branch_b.get_mut(0).unwrap() = 222;
        assert_eq!(branch_a.epoch(), branch_b.epoch());
        branch_a.restore_from(&branch_b);
        assert_eq!(branch_a.get(0), Some(&222));
    }

    #[test]
    fn pooled_arc_writes_reuse_both_allocations() {
        let mut base = PagedCowVec::<Arc<alloc::string::String>, 4>::new();
        let value = Arc::new(alloc::string::String::from("asset"));
        base.push(value.clone());
        base.try_resize_default(10).unwrap();
        let mut pool = CowPagePool::new();
        pool.try_reserve_pages(1).unwrap();
        pool.try_reserve_directories(1, base.page_count()).unwrap();
        let root = Arc::as_ptr(&pool.roots[0]);
        let entries = pool.roots[0].as_ptr();
        let spare = Arc::as_ptr(&pool.pages[0]);
        for _ in 0..64 {
            let mut branch = base.clone();
            assert!(branch.shares_directory_with(&base));
            assert_eq!(Arc::strong_count(&base.pages[0]), 1);
            *branch.get_mut_pooled(1, &mut pool).unwrap() = value.clone();
            assert_eq!(Arc::as_ptr(&branch.pages), root);
            assert_eq!(branch.pages.as_ptr(), entries);
            assert_eq!(Arc::as_ptr(&branch.pages[0]), spare);
            assert!(branch.shares_page_with(&base, 1));
            assert!(base.get(1).unwrap().is_empty());
            branch.recycle_into(&mut pool);
        }
    }

    #[test]
    fn default_unbounded_pool_recycles_to_high_water_mark_without_reallocating() {
        let mut snapshot = PagedCowVec::<u32, 4>::new();
        snapshot.try_resize_default(16).unwrap();
        let mut live = snapshot.clone();
        let mut pool = CowPagePool::new();
        assert_eq!((pool.page_limit, pool.root_limit), (None, None));

        // First cycle warms the high-water mark for 1 root + 2 touched pages.
        *live.get_mut_pooled(0, &mut pool).unwrap() = 11;
        *live.get_mut_pooled(8, &mut pool).unwrap() = 22;
        let root_ptr = Arc::as_ptr(&live.pages);
        let entries_ptr = live.pages.as_ptr();
        let p0_ptr = Arc::as_ptr(&live.pages[0]);
        let p2_ptr = Arc::as_ptr(&live.pages[2]);
        assert_eq!((pool.auto_page_cap, pool.auto_root_cap), (2, 1));
        assert!(pool.pages.capacity() >= 2 && pool.roots.capacity() >= 1);

        live.restore_from_pooled(&snapshot, &mut pool);
        assert_eq!((pool.pages.len(), pool.roots.len()), (2, 1));

        // Subsequent cycles must reuse the exact same root, directory buffer, and page allocations.
        for _ in 0..64 {
            *live.get_mut_pooled(0, &mut pool).unwrap() = 33;
            *live.get_mut_pooled(8, &mut pool).unwrap() = 44;
            assert_eq!(Arc::as_ptr(&live.pages), root_ptr);
            assert_eq!(live.pages.as_ptr(), entries_ptr);
            let cur_a = Arc::as_ptr(&live.pages[0]);
            let cur_b = Arc::as_ptr(&live.pages[2]);
            assert!(
                (core::ptr::eq(cur_a, p0_ptr) && core::ptr::eq(cur_b, p2_ptr))
                    || (core::ptr::eq(cur_a, p2_ptr) && core::ptr::eq(cur_b, p0_ptr))
            );
            assert!(pool.pages.is_empty() && pool.roots.is_empty());
            live.restore_from_pooled(&snapshot, &mut pool);
            assert_eq!((pool.pages.len(), pool.roots.len()), (2, 1));
        }
    }

    #[test]
    fn explicit_hard_budget_limits_still_cap_recycled_pages() {
        let mut snapshot = PagedCowVec::<u32, 4>::new();
        snapshot.try_resize_default(12).unwrap();
        let mut live = snapshot.clone();
        let mut pool = CowPagePool::new();
        pool.try_reserve_pages(1).unwrap();
        pool.try_reserve_directories(1, snapshot.page_count())
            .unwrap();

        // Flexible write touches 2 pages, exceeding the hard-reserved cap of 1.
        *live.get_mut_pooled(0, &mut pool).unwrap() = 7;
        *live.get_mut_pooled(4, &mut pool).unwrap() = 8;
        live.restore_from_pooled(&snapshot, &mut pool);
        assert_eq!(pool.pages.len(), 1);
        assert_eq!(pool.roots.len(), 1);
    }

    #[test]
    fn try_reserve_pages_alone_preserves_v03_single_page_compat() {
        let mut live = PagedCowVec::<u32, 4>::new();
        live.try_resize_default(4).unwrap();
        assert_eq!(live.page_count(), 1);
        let snap = live.clone();

        // Calling ONLY `try_reserve_pages(1)` (without `try_reserve_directories`) must keep
        // working identically to v0.3.0 on a 1-page `PagedCowVec`.
        let mut pool = CowPagePool::<u32, 4>::new();
        pool.try_reserve_pages(1).unwrap();
        assert_eq!(
            (
                pool.pages.len(),
                pool.roots.len(),
                pool.page_limit,
                pool.root_limit,
                pool.root_width
            ),
            (1, 1, Some(1), Some(1), 1)
        );
        *live.try_get_mut_pooled(0, &mut pool).unwrap().unwrap() = 77;
        assert_eq!(live.get(0), Some(&77));
        assert_eq!(snap.get(0), Some(&0));
        live.restore_from_pooled(&snap, &mut pool);
        assert_eq!((pool.pages.len(), pool.roots.len()), (1, 1));
    }

    #[test]
    fn try_reserve_pages_does_not_inflate_root_width_or_drop_initial_root() {
        // Reproduce Reelback's exact scenario: small world (`width == 1`), large `pages == 64`
        // budget, and 36+ simultaneous held snapshots recycling directories continuously.
        let mut live = PagedCowVec::<u32, 256>::new();
        live.try_resize_default(10).unwrap();
        assert_eq!(live.page_count(), 1);
        let initial_root_ptr = Arc::as_ptr(&live.pages);

        let mut pool = CowPagePool::<u32, 256>::new();
        pool.try_reserve_pages(64).unwrap();
        assert_eq!(
            (pool.pages.len(), pool.roots.len(), pool.root_width),
            (64, 1, 1)
        );

        pool.try_reserve_directories(64, live.page_count()).unwrap();
        assert_eq!(pool.root_width, 1);
        assert_eq!(pool.roots.len(), 64);

        // Hold 36 distinct snapshots in a rotating ring and recycle the oldest every step.
        let mut ring: Vec<PagedCowVec<u32, 256>> = Vec::new();
        for step in 0u32..160 {
            let snap = live.clone();
            if ring.len() < 36 {
                ring.push(snap);
            } else {
                let evicted = core::mem::replace(&mut ring[(step as usize) % 36], snap);
                evicted.recycle_into(&mut pool);
            }
            *live
                .try_get_mut_pooled((step as usize) % 10, &mut pool)
                .unwrap()
                .unwrap() = step + 1;
        }

        // Recycle all remaining held snapshots; every single directory slot must be recovered,
        // including the initial root created before `try_reserve_pages`.
        for snap in ring.drain(..) {
            snap.recycle_into(&mut pool);
        }
        assert_eq!(pool.roots.len(), 64);
        assert_eq!(pool.pages.len(), 64);
        assert!(
            Arc::as_ptr(&live.pages) == initial_root_ptr
                || pool
                    .roots
                    .iter()
                    .any(|r| Arc::as_ptr(r) == initial_root_ptr),
            "initial root must be retained in steady state, never dropped due to inflated root_width"
        );
    }

    #[test]
    fn try_reserve_pages_only_and_zero_budget_strict_isolation() {
        let mut pool = CowPagePool::<u32, 4>::new();
        pool.try_reserve_pages_only(4).unwrap();
        assert_eq!(
            (
                pool.pages.len(),
                pool.roots.len(),
                pool.page_limit,
                pool.root_limit,
                pool.root_width
            ),
            (4, 0, Some(4), None, 0)
        );

        // Unbounded pool accumulates recycled pages; transitioning to strict 0-page budget
        // must discard auto-recycled pages and refuse further strict writes and recycling.
        let mut live = PagedCowVec::<u32, 4>::new();
        live.try_resize_default(4).unwrap();
        let snap = live.clone();
        let mut zero_pool = CowPagePool::<u32, 4>::new();
        *live.get_mut_pooled(0, &mut zero_pool).unwrap() = 11;
        live.restore_from_pooled(&snap, &mut zero_pool);
        assert_eq!(zero_pool.pages.len(), 1);
        assert_eq!(zero_pool.page_limit, None);

        zero_pool.try_reserve_pages(0).unwrap();
        assert_eq!(
            (
                zero_pool.pages.len(),
                zero_pool.page_limit,
                zero_pool.root_limit,
                zero_pool.root_width
            ),
            (0, Some(0), None, 0)
        );
        zero_pool.try_reserve_directories(2, 1).unwrap();
        assert_eq!(
            live.try_get_mut_pooled(0, &mut zero_pool),
            Err(CapacityExceeded)
        );
        // Flexible write + restore into a Some(0) pool must not re-populate spare pages.
        *live.get_mut_pooled(0, &mut zero_pool).unwrap() = 22;
        live.restore_from_pooled(&snap, &mut zero_pool);
        assert_eq!(zero_pool.pages.len(), 0);
        assert_eq!(
            live.try_get_mut_pooled(0, &mut zero_pool),
            Err(CapacityExceeded)
        );
    }
}
