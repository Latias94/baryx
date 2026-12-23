//! Shared Tier-0 directories and pooled copy-on-write pages.
#![warn(missing_docs)]
use alloc::sync::Arc;
use alloc::vec::Vec;

type Page<T, const N: usize> = Arc<[T; N]>;
type Directory<T, const N: usize> = Arc<Vec<Page<T, N>>>;

/// Bounded cache of unique page and directory allocations for sleeping-set migration.
#[derive(Debug, Default)]
pub struct CowPagePool<T: Clone + Default, const N: usize> {
    pages: Vec<Page<T, N>>,
    roots: Vec<Directory<T, N>>,
    page_limit: usize,
    root_limit: usize,
    root_width: usize,
}
impl<T: Clone + Default, const N: usize> CowPagePool<T, N> {
    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }
    /// Ensures count available pages and a directory of at least that capacity.
    pub fn reserve_pages(&mut self, count: usize) {
        self.page_limit = self.page_limit.max(count);
        while self.pages.len() < count {
            self.pages
                .push(Arc::new(core::array::from_fn(|_| T::default())));
        }
        self.reserve_directories(1, count);
    }
    /// Prepares directories separately for large worlds with sparse writes.
    pub fn reserve_directories(&mut self, count: usize, width: usize) {
        self.root_limit = self.root_limit.max(count);
        self.root_width = self.root_width.max(width);
        while self.roots.len() < count {
            self.roots.push(Arc::new(Vec::with_capacity(width)));
        }
        for root in &mut self.roots {
            if let Some(entries) = Arc::get_mut(root) {
                entries.reserve(self.root_width);
            }
        }
    }
    /// Accepts only uniquely owned pages, up to the reserved limit.
    pub fn recycle(&mut self, mut page: Page<T, N>) {
        if self.pages.len() < self.page_limit && Arc::get_mut(&mut page).is_some() {
            self.pages.push(page);
        }
    }
    /// Takes unique scratch storage. Recycled contents must be overwritten before use.
    pub fn take_or_alloc(&mut self) -> Page<T, N> {
        self.pages
            .pop()
            .unwrap_or_else(|| Arc::new(core::array::from_fn(|_| T::default())))
    }
}

/// Copy-on-write vector partitioned into fixed-capacity `Arc<[T; PAGE_SIZE]>` pages.
#[derive(Clone, Debug)]
pub struct PagedCowVec<T: Clone + Default, const PAGE_SIZE: usize> {
    pages: Directory<T, PAGE_SIZE>,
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
        Some(&mut Arc::make_mut(&mut Arc::make_mut(&mut self.pages)[page])[slot])
    }

    /// Appends `value`, allocating a new page only when crossing a `PAGE_SIZE` boundary.
    pub fn push(&mut self, value: T) -> usize {
        let index = self.len;
        let page = index / PAGE_SIZE;
        let slot = index % PAGE_SIZE;
        if page == self.pages.len() {
            let mut block = core::array::from_fn(|_| T::default());
            block[0] = value;
            Arc::make_mut(&mut self.pages).push(Arc::new(block));
        } else {
            Arc::make_mut(&mut Arc::make_mut(&mut self.pages)[page])[slot] = value;
        }
        self.len += 1;
        self.epoch = self.epoch.wrapping_add(1);
        index
    }

    /// Ensures `len >= new_len`, filling new slots with `T::default()`.
    pub fn resize_default(&mut self, new_len: usize) {
        while self.len < new_len {
            let needed_pages = new_len.div_ceil(PAGE_SIZE);
            while self.pages.len() < needed_pages {
                Arc::make_mut(&mut self.pages)
                    .push(Arc::new(core::array::from_fn(|_| T::default())));
            }
            self.len = new_len;
            self.epoch = self.epoch.wrapping_add(1);
        }
    }

    /// Restores directory identity even across branches with equal mutation counters.
    pub fn restore_from(&mut self, snapshot: &Self) {
        if !Arc::ptr_eq(&self.pages, &snapshot.pages) {
            self.pages = snapshot.pages.clone();
        }
        self.len = snapshot.len;
        self.epoch = snapshot.epoch;
    }
    /// Whether both vectors share the directory itself.
    pub fn shares_directory_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.pages, &other.pages)
    }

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
            let mut root = pool.roots.pop().unwrap_or_default();
            let entries = Arc::get_mut(&mut root)?;
            entries.clear();
            entries.extend(self.pages.iter().cloned());
            self.pages = root;
        }
        let page = &mut Arc::get_mut(&mut self.pages)?[index / PAGE_SIZE];
        if Arc::get_mut(page).is_none() {
            let mut spare = pool.take_or_alloc();
            Arc::get_mut(&mut spare)?.clone_from_slice(page.as_slice());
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
            if pool.roots.len() < pool.root_limit && root.capacity() >= pool.root_width {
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
        base.resize_default(10);
        let mut pool = CowPagePool::new();
        pool.reserve_pages(1);
        pool.reserve_directories(1, base.page_count());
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
}
