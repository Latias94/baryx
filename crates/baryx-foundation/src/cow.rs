//! Copy-on-write fixed-page vector (`PagedCowVec<T, PAGE_SIZE>`) for $O(1)$ Tier-0 snapshots.
//!
//! Designed for static TLAS nodes (`32 × 128 B = 4 KB` pages) and `BodySlot` tables
//! (`256 × 16 B = 4 KB` pages): cloning a snapshot bumps only page `Arc` refcounts, and mutating
//! an element clones strictly the single touched page via `Arc::make_mut` (ADR-0004, ADR-0008).

use alloc::sync::Arc;
use alloc::vec::Vec;

/// Copy-on-write vector partitioned into fixed-capacity `Arc<[T; PAGE_SIZE]>` pages.
#[derive(Clone, Debug)]
pub struct PagedCowVec<T: Copy + Default, const PAGE_SIZE: usize> {
    pages: Vec<Arc<[T; PAGE_SIZE]>>,
    len: usize,
    epoch: u64,
}

impl<T: Copy + Default, const PAGE_SIZE: usize> Default for PagedCowVec<T, PAGE_SIZE> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const PAGE_SIZE: usize> PagedCowVec<T, PAGE_SIZE> {
    /// Creates an empty paged CoW vector (`PAGE_SIZE` must be non-zero).
    #[inline]
    pub fn new() -> Self {
        const { assert!(PAGE_SIZE > 0, "PAGE_SIZE must be non-zero") };
        Self {
            pages: Vec::new(),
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
        Some(&mut Arc::make_mut(&mut self.pages[page])[slot])
    }

    /// Appends `value`, allocating a new page only when crossing a `PAGE_SIZE` boundary.
    pub fn push(&mut self, value: T) -> usize {
        let index = self.len;
        let page = index / PAGE_SIZE;
        let slot = index % PAGE_SIZE;
        if page == self.pages.len() {
            let mut block = [T::default(); PAGE_SIZE];
            block[0] = value;
            self.pages.push(Arc::new(block));
        } else {
            Arc::make_mut(&mut self.pages[page])[slot] = value;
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
                self.pages.push(Arc::new([T::default(); PAGE_SIZE]));
            }
            self.len = new_len;
            self.epoch = self.epoch.wrapping_add(1);
        }
    }

    /// Restores from `snapshot`, skipping page-list copy only when every page `Arc` pointer and
    /// logical length are already identical (immune to same-epoch diverged rollback branches).
    pub fn restore_from(&mut self, snapshot: &Self) {
        if self.len == snapshot.len
            && self.pages.len() == snapshot.pages.len()
            && self
                .pages
                .iter()
                .zip(snapshot.pages.iter())
                .all(|(a, b)| Arc::ptr_eq(a, b))
        {
            self.epoch = snapshot.epoch;
            return;
        }
        self.pages.clear();
        self.pages.extend(snapshot.pages.iter().cloned());
        self.len = snapshot.len;
        self.epoch = snapshot.epoch;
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
}
