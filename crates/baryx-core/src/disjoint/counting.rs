use core::sync::atomic::{AtomicUsize, Ordering};

static NEXT_COUNTING_THREAD_TAG: AtomicUsize = AtomicUsize::new(1);

std::thread_local! {
    static COUNTING_THREAD_TAG: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[inline]
fn counting_thread_tag() -> usize {
    COUNTING_THREAD_TAG
        .try_with(|cell| {
            let tag = cell.get();
            if tag != 0 {
                tag
            } else {
                let next = NEXT_COUNTING_THREAD_TAG.fetch_add(1, Ordering::Relaxed);
                cell.set(next);
                next
            }
        })
        .unwrap_or(0)
}

/// Optional process-wide allocation counter for auditing disjoint worker stages.
/// Only takes effect when explicitly installed as the host global allocator.
#[derive(Default)]
pub struct CountingSystem {
    first_thread: AtomicUsize,
    allocations: AtomicUsize,
    reallocations: AtomicUsize,
    worker_allocations: AtomicUsize,
    worker_reallocations: AtomicUsize,
}
impl CountingSystem {
    /// Create an allocator backed by the native system allocator.
    pub const fn new() -> Self {
        Self {
            first_thread: AtomicUsize::new(0),
            allocations: AtomicUsize::new(0),
            reallocations: AtomicUsize::new(0),
            worker_allocations: AtomicUsize::new(0),
            worker_reallocations: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn first_thread_tag(&self, current: usize) -> usize {
        let first = self.first_thread.load(Ordering::Relaxed);
        if first != 0 || current == 0 {
            return first;
        }
        match self
            .first_thread
            .compare_exchange(0, current, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => current,
            Err(existing) => existing,
        }
    }

    /// Cumulative (alloc, realloc) calls across the calling thread and all worker threads,
    /// excluding concurrent harness bookkeeping on the process main thread when called from
    /// a spawned test thread.
    pub fn counts(&self) -> (usize, usize) {
        let first = self.first_thread.load(Ordering::Acquire);
        let tag = counting_thread_tag();
        if first != 0 && tag != first {
            (
                self.worker_allocations.load(Ordering::SeqCst),
                self.worker_reallocations.load(Ordering::SeqCst),
            )
        } else {
            (
                self.allocations.load(Ordering::SeqCst),
                self.reallocations.load(Ordering::SeqCst),
            )
        }
    }
}
// SAFETY: Every allocation and deallocation uses System, with the original
// pointer, layout and size. Atomic counters and const-initialized Copy TLS
// cannot allocate or unwind.
unsafe impl std::alloc::GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        let tag = counting_thread_tag();
        let first = self.first_thread_tag(tag);
        self.allocations.fetch_add(1, Ordering::Relaxed);
        if first != 0 && tag != first {
            self.worker_allocations.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forward the caller's valid layout unchanged.
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        // SAFETY: All returned pointers originate from System with this layout.
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        let tag = counting_thread_tag();
        let first = self.first_thread_tag(tag);
        self.reallocations.fetch_add(1, Ordering::Relaxed);
        if first != 0 && tag != first {
            self.worker_reallocations.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Preserve the allocation's provenance, layout and requested size.
        unsafe { std::alloc::System.realloc(p, l, n) }
    }
}
