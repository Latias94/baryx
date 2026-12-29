//! The callback borrows solver scratch. Keep lifetime erasure and the entire join protocol
//! private together so safe callers cannot retain a callback or forge a completion.

use crate::scheduler::{MAX_WORKERS, TaskKind, TaskScheduler};
use alloc::{boxed::Box, sync::Arc, vec::Vec};
use baryx_foundation::fp_guard::DeterministicFpGuard;
use core::{
    cell::UnsafeCell,
    hint::spin_loop,
    sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering},
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{Condvar, Mutex, PoisonError, TryLockError},
    thread::{self, JoinHandle},
};
type Callback<'a> = dyn Fn(usize) + Send + Sync + 'a;
type Panic = Box<dyn core::any::Any + Send>;
#[derive(Clone, Copy)]
struct Job {
    callback: *const Callback<'static>,
    count: usize,
    stride: usize,
    solver: bool,
}

// The publisher and waiters use the same lock when parking. Sequentially
// consistent registration and recheck prevent a lost notification even
// when the publisher takes the hot path without acquiring that lock.
#[repr(align(64))]
#[derive(Default)]
struct Signal {
    value: AtomicUsize,
    parked: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
}
impl Signal {
    fn warm(&self) {
        let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.wake.notify_all();
    }
    fn advance(&self) {
        self.value.fetch_add(1, Ordering::SeqCst);
        self.notify();
    }
    fn notify(&self) {
        if self.parked.load(Ordering::SeqCst) != 0 {
            let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            self.wake.notify_all();
        }
    }
    fn wait(&self, spins: usize, pending: impl Fn(usize) -> bool) -> usize {
        for _ in 0..spins {
            let v = self.value.load(Ordering::Acquire);
            if !pending(v) {
                return v;
            }
            spin_loop();
        }
        if spins == SHORT_SPINS {
            thread::yield_now();
        }
        let mut guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.parked.fetch_add(1, Ordering::SeqCst);
        loop {
            let v = self.value.load(Ordering::SeqCst);
            if !pending(v) {
                self.parked.fetch_sub(1, Ordering::SeqCst);
                return v;
            }
            guard = self
                .wake
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}
// A sized stack descriptor. The trait object's vtable supplies the erased
// trampoline. Its closure borrows the single partition and claim cursor.
struct Stage<'a>(&'a Callback<'a>);
pub(super) struct GangShared<'a> {
    workers: usize,
    spins: usize,
    start: &'a [Signal],
    remaining: &'a Signal,
    stage: AtomicPtr<()>,
    aborted: AtomicBool,
    done: AtomicBool,
}
const SHORT_SPINS: usize = 64;
fn spin_budget(count: usize) -> usize {
    if cfg!(miri) {
        0
    } else if count
        > thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(usize::MAX)
    {
        SHORT_SPINS
    } else {
        4096
    }
}

struct Arrival<'a> {
    gang: &'a GangShared<'a>,
    owner: bool,
    completed: bool,
}
impl Drop for Arrival<'_> {
    fn drop(&mut self) {
        let g = self.gang;
        if !self.completed {
            g.aborted.store(true, Ordering::Release);
        }
        // Aborting may stop work, but never shortens the lifetime fence.
        if g.remaining.value.fetch_sub(1, Ordering::SeqCst) == 1 {
            g.remaining.notify();
        }
        if self.owner {
            g.remaining.wait(g.spins, |n| n != 0);
            g.stage.store(core::ptr::null_mut(), Ordering::Release);
        }
    }
}
struct Shutdown<'a>(&'a GangShared<'a>);
impl Drop for Shutdown<'_> {
    fn drop(&mut self) {
        self.0.done.store(true, Ordering::Release);
        self.0.wake(self.0.workers);
    }
}
impl GangShared<'_> {
    // Only the caller owns the publication slot. A helper panic poisons all
    // subsequent publications, even if the caller catches its own unwind.
    pub(super) fn partition(&self, count: usize, f: &Callback<'_>) -> bool {
        self.scope_workers(TaskKind::SolverGang, count, f);
        !self.aborted.load(Ordering::Acquire)
    }

    fn wake(&self, participants: usize) {
        for signal in &self.start[1..participants] {
            signal.advance();
        }
    }
    fn help(&self, worker: usize) {
        let mut seen = 0;
        loop {
            seen = self.start[worker].wait(self.spins, |epoch| epoch == seen);
            if self.done.load(Ordering::Acquire) {
                return;
            }
            let mut arrival = Arrival {
                gang: self,
                owner: false,
                completed: false,
            };
            let ptr = self.stage.load(Ordering::Acquire);
            // SAFETY: Only participants observe an advance of their own signal.
            // It publishes a live Stage, and the owner joins every participant
            // before clearing the pointer, even on unwind. Shutdown wakes all
            // helpers only after publishing done, checked above.
            let stage = unsafe { &*ptr.cast::<Stage<'_>>() };
            (stage.0)(worker);
            arrival.completed = true;
        }
    }
}
// Kept private to StageRunner. Only the caller receives this scheduler.
impl TaskScheduler for GangShared<'_> {
    fn worker_count(&self) -> usize {
        self.workers
    }
    fn scope_workers(&self, _: TaskKind, count: usize, f: &Callback<'_>) {
        if count == 0 {
            return;
        }
        let participants = count.min(self.workers);
        let run = |id| {
            for index in (id..count).step_by(participants) {
                f(index);
            }
        };
        if participants == 1 {
            run(0);
            return;
        }
        if self.aborted.load(Ordering::Acquire) {
            return;
        }
        let stage = Stage(&run);
        let ptr = core::ptr::from_ref(&stage).cast_mut().cast();
        // Reserve the single publication slot before changing the join count.
        // Only the owner has this scheduler, even for recursive dispatches.
        if self
            .stage
            .compare_exchange(
                core::ptr::null_mut(),
                ptr,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }
        self.remaining.value.store(participants, Ordering::Relaxed);
        let mut arrival = Arrival {
            gang: self,
            owner: true,
            completed: false,
        };
        self.wake(participants);
        run(0);
        arrival.completed = true;
        // Arrival joins before the stack descriptor expires, including unwind.
    }
}

#[derive(Default)]
struct Shared {
    // Short dispatches signal and join only participating helpers.
    ready: [Signal; MAX_WORKERS],
    spins: usize,
    gang_start: [Signal; MAX_WORKERS],
    gang_remaining: Signal,
    booted: Signal,
    remaining: Signal,
    shutdown: AtomicBool,
    job: UnsafeCell<Option<Job>>,
    panics: Mutex<[Option<Panic>; MAX_WORKERS]>,
    failed: AtomicBool,
}
// SAFETY: The exclusive dispatch guard serializes writes. Every helper
// acquires the epoch before reading and releases its acknowledgement
// after the last use. Only signalled helpers can read the job. The caller
// joins every signalled helper before reuse, even on panic. The callback is Send + Sync.
unsafe impl Sync for Shared {}
// SAFETY: Only moved behind Arc, with the same publication protocol.
unsafe impl Send for Shared {}
pub(crate) struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    dispatch: Mutex<()>,
}
fn execute(worker: usize, shared: &Shared, job: Job) {
    if worker >= job.stride {
        return;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The dispatcher's stack borrow survives the join, including unwind.
        let callback = unsafe { &*job.callback };
        let _fp = DeterministicFpGuard::enter();
        for i in (worker..job.count).step_by(job.stride) {
            callback(i);
        }
    }));
    if let Err(payload) = result {
        shared.panics.lock().unwrap_or_else(PoisonError::into_inner)[worker] = Some(payload);
        shared.failed.store(true, Ordering::Release);
    }
}
fn run(worker: usize, shared: &Shared) {
    shared.booted.value.fetch_add(1, Ordering::SeqCst);
    shared.booted.notify();
    let mut seen = 0;
    let mut spins = 0;
    loop {
        seen = shared.ready[worker].wait(spins, |v| v == seen);
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: One read per epoch. No subsequent publication is possible
        // until this signalled worker decrements remaining.
        if let Some(job) = unsafe { *shared.job.get() } {
            // Adjacent solver colors arrive in bursts. Bound spinning so an
            // idle pool returns to sleep after the last color.
            spins = if job.solver {
                shared.spins
            } else {
                shared.spins.min(480)
            };
            execute(worker, shared, job);
        }
        if shared.remaining.value.fetch_sub(1, Ordering::SeqCst) == 1 {
            shared.remaining.notify();
        }
    }
}
impl Pool {
    pub(crate) fn new(count: usize) -> Self {
        let count = count.clamp(1, MAX_WORKERS);
        let shared = Arc::new(Shared {
            spins: spin_budget(count),
            ..Default::default()
        });
        // Pre-initialize all resident OS mutex/condvar boxes (e.g., macOS OnceBox)
        // before returning so steady-state solver steps never allocate on contention.
        shared.gang_remaining.warm();
        for park in &shared.gang_start[1..count] {
            park.warm();
        }
        shared.remaining.warm();
        for ready in &shared.ready[1..count] {
            ready.warm();
        }
        let dispatch = Mutex::new(());
        {
            let _g = dispatch.lock().unwrap_or_else(PoisonError::into_inner);
        }
        let mut threads = Vec::with_capacity(count);
        for worker in 1..count {
            let shared = shared.clone();
            let Ok(handle) = thread::Builder::new().spawn(move || run(worker, &shared)) else {
                break;
            };
            threads.push(handle);
        }
        let spawned = threads.len();
        if spawned > 0 {
            shared.booted.wait(0, |v| v < spawned);
        }
        Self {
            threads,
            shared,
            dispatch,
        }
    }
    pub(crate) fn count(&self) -> usize {
        self.threads.len() + 1
    }
    pub(crate) fn dispatch(&self, solver: bool, count: usize, f: &Callback<'_>) {
        if count == 0 {
            return;
        }
        let stride = self.count().min(count);
        let inline = || {
            // Includes recursive calls from resident workers. Never wait on our own gang.
            for i in 0..count {
                let _fp = DeterministicFpGuard::enter();
                f(i);
            }
        };
        if stride == 1 {
            return inline();
        }
        let Some(exclusive) = self.try_acquire() else {
            return inline();
        };
        self.dispatch_locked(exclusive, solver, count, stride, f, || {
            for i in (0..count).step_by(stride) {
                f(i);
            }
        });
    }
    fn try_acquire(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        match self.dispatch.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
    pub(super) fn solve<R>(
        &self,
        body: impl FnOnce(&dyn TaskScheduler, Option<&GangShared<'_>>) -> R,
    ) -> R {
        // The lock and the stack-local gang replace ambient TLS. Neither
        // ordinary jobs nor recursive/contended calls can inherit a gang.
        let workers = self.count();
        let Some(exclusive) = self.try_acquire().filter(|_| workers > 1) else {
            return body(&crate::scheduler::InlineScheduler, None);
        };
        // Exclusive dispatch joins the previous gang before resetting its epochs.
        let start = &self.shared.gang_start[..workers];
        for signal in &start[1..] {
            signal.value.store(0, Ordering::Relaxed);
        }
        let gang = GangShared {
            spins: self.shared.spins,
            workers,
            start,
            remaining: &self.shared.gang_remaining,
            stage: AtomicPtr::default(),
            aborted: AtomicBool::new(false),
            done: AtomicBool::new(false),
        };
        self.dispatch_locked(
            exclusive,
            true,
            workers,
            workers,
            &|id| gang.help(id),
            || {
                let _shutdown = Shutdown(&gang);
                body(&gang, Some(&gang))
            },
        )
    }
    fn dispatch_locked<R>(
        &self,
        exclusive: std::sync::MutexGuard<'_, ()>,
        solver: bool,
        count: usize,
        stride: usize,
        f: &Callback<'_>,
        owner: impl FnOnce() -> R,
    ) -> R {
        let _fp = DeterministicFpGuard::enter();
        let shared = &self.shared;
        // SAFETY: Only erase the lifetime. All callbacks, including worker
        // zero, run under catch_unwind. No payload is dropped before join.
        let callback =
            unsafe { core::mem::transmute::<*const Callback<'_>, *const Callback<'static>>(f) };
        let job = Job {
            callback,
            solver,
            count,
            stride,
        };
        // SAFETY: Exclusive dispatch, previous generation fully joined.
        unsafe {
            *shared.job.get() = Some(job);
        }
        shared.remaining.value.store(stride - 1, Ordering::Relaxed);
        for ready in &shared.ready[1..stride] {
            ready.advance();
        }
        let result = catch_unwind(AssertUnwindSafe(owner));
        let wait_spins = if solver {
            shared.spins
        } else {
            shared.spins.min(480)
        };
        shared.remaining.wait(wait_spins, |v| v != 0);
        // SAFETY: Acquire of zero joins the release sequence of every helper.
        unsafe {
            *shared.job.get() = None;
        }
        let panics = shared.failed.swap(false, Ordering::Acquire).then(|| {
            core::mem::take(&mut *shared.panics.lock().unwrap_or_else(PoisonError::into_inner))
        });
        drop(exclusive);
        match result {
            Err(payload) => resume_unwind(payload),
            Ok(value) => {
                if let Some(payload) = panics.into_iter().flatten().flatten().next() {
                    resume_unwind(payload);
                }
                value
            }
        }
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for ready in &self.shared.ready[1..self.count()] {
            ready.advance();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::ResidentThreadPool;

    #[test]
    fn partial_gang_stages_only_signal_participating_helpers() {
        let pool = Pool::new(4);
        assert_eq!(pool.count(), 4);
        for _ in 0..2 {
            pool.solve(|gang, _| {
                let mut epochs = [0; 4];
                for count in [2, 0, 1, 3, 2, 6, 2] {
                    let calls = [const { AtomicUsize::new(0) }; 6];
                    gang.scope_workers(TaskKind::SolverGang, count, &|i| {
                        if count == 1 {
                            assert_eq!(pool.shared.gang_remaining.value.load(Ordering::Relaxed), 0);
                        }
                        calls[i].fetch_add(1, Ordering::Relaxed);
                    });
                    for (i, n) in calls.iter().enumerate() {
                        assert_eq!(n.load(Ordering::Relaxed), usize::from(i < count));
                    }
                    // Callback counts alone cannot detect waking idle helpers.
                    for (i, epoch) in epochs.iter_mut().enumerate().skip(1) {
                        *epoch += usize::from(i < count);
                        assert_eq!(
                            pool.shared.gang_start[i].value.load(Ordering::Acquire),
                            *epoch
                        );
                    }
                }
            });
        }
    }

    #[test]
    fn shutdown_and_drop_release_all_worker_references_before_returning() {
        for workers in [1, 4] {
            for explicit in [true, false] {
                let pool = ResidentThreadPool::new(workers);
                let shared = Arc::downgrade(&pool.0.shared);
                pool.scope_workers(TaskKind::TreeRebuild, 2, &|_| {});
                if explicit {
                    pool.shutdown();
                } else {
                    drop(pool);
                }
                assert!(shared.upgrade().is_none());
            }
        }
    }
}

#[cfg(test)]
#[test]
fn contiguous_only_trusts_resident_indices() {
    use crate::{disjoint::run_solver_gang, scheduler::ResidentThreadPool};
    struct Duplicate;
    impl TaskScheduler for Duplicate {
        fn worker_count(&self) -> usize {
            4
        }
        fn scope_workers(&self, _: TaskKind, _: usize, f: &Callback<'_>) {
            f(usize::MAX);
            f(usize::MAX);
        }
    }
    for scheduler in [
        &ResidentThreadPool::new(4) as &dyn TaskScheduler,
        &Duplicate,
    ] {
        let mut data = [0; 19];
        run_solver_gang(scheduler, |gang| {
            gang.use_contiguous_ranges();
            for pass in 0..3 {
                gang.for_each_dense(&mut data, 2, |base, slice| {
                    if scheduler.resident_pool().is_some() {
                        assert_eq!(slice.len(), if base == 15 { 4 } else { 5 });
                    }
                    for item in slice {
                        assert_eq!(*item, pass);
                        *item += 1;
                    }
                })?;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(data, [3; 19]);
    }
}
