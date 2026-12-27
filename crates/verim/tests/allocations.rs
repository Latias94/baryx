//! Isolated heap-allocation contract for the full feature set.

#![cfg(any(
    feature = "serde",
    all(feature = "std", feature = "glam", feature = "bytemuck")
))]

#[cfg(feature = "serde")]
#[path = "support/serde.rs"]
mod serde_contract;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use verim::simd::SimdMode;

#[cfg(all(feature = "std", feature = "glam", feature = "bytemuck"))]
use verim::{
    DMat4, DQuat, DVec2, DVec3, Mat4, Quat, Transform3, Vec3, atan2_slice, dot_f32, exp_slice,
    ln_slice, parity_digest, powf_slice, quant, sin_cos_slice, sqrt_slice, sum_f32, sum_sq_f32,
};

static NEXT_THREAD_TAG: AtomicUsize = AtomicUsize::new(1);

std::thread_local! {
    static THREAD_TAG: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn thread_tag() -> usize {
    THREAD_TAG
        .try_with(|cell| {
            let tag = cell.get();
            if tag != 0 {
                tag
            } else {
                let next = NEXT_THREAD_TAG.fetch_add(1, Ordering::Relaxed);
                cell.set(next);
                next
            }
        })
        .unwrap_or(0)
}

struct CountingSystem {
    first_thread: AtomicUsize,
    total_bytes: AtomicUsize,
    worker_bytes: AtomicUsize,
}

impl CountingSystem {
    const fn new() -> Self {
        Self {
            first_thread: AtomicUsize::new(0),
            total_bytes: AtomicUsize::new(0),
            worker_bytes: AtomicUsize::new(0),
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

    fn bytes(&self) -> usize {
        let first = self.first_thread.load(Ordering::Acquire);
        let tag = thread_tag();
        if first != 0 && tag != first {
            self.worker_bytes.load(Ordering::SeqCst)
        } else {
            self.total_bytes.load(Ordering::SeqCst)
        }
    }
}

// SAFETY: All memory operations delegate to System with the original arguments. Updating the
// atomic counters and const-initialized Copy TLS performs no allocations or unwinding.
unsafe impl GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let tag = thread_tag();
        let first = self.first_thread_tag(tag);
        self.total_bytes.fetch_add(layout.size(), Ordering::Relaxed);
        if first != 0 && tag != first {
            self.worker_bytes
                .fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: The caller guarantees a valid allocation layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The pointer and layout refer to a live allocation from System.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let tag = thread_tag();
        let first = self.first_thread_tag(tag);
        self.total_bytes.fetch_add(new_size, Ordering::Relaxed);
        if first != 0 && tag != first {
            self.worker_bytes.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: The caller guarantees the original System allocation and valid new size.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingSystem = CountingSystem::new();

#[test]
fn full_feature_api_allocates_zero_bytes() {
    let before = ALLOCATOR.bytes();
    #[cfg(feature = "serde")]
    serde_contract::check();
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        assert_eq!(
            verim::parity_digest_f64(black_box(mode)),
            0xaa2e_6373_e160_5cbe
        );
        #[cfg(all(feature = "std", feature = "glam", feature = "bytemuck"))]
        black_box(parity_digest(black_box(mode)));
    }
    #[cfg(all(feature = "std", feature = "glam", feature = "bytemuck"))]
    {
        let xs = [0.25_f32, -0.5, 1.0, 1.5, 2.0, -3.0, 0.75, 4.0, 0.125];
        let ys = [1.0_f32, 0.5, -0.25, 2.0, 0.5, 1.25, -0.75, 0.25, 3.0];
        let mut out_a = [0.0_f32; 9];
        let mut out_b = [0.0_f32; 9];
        black_box(sum_f32(SimdMode::Auto, black_box(&xs)));
        black_box(sum_sq_f32(SimdMode::Auto, black_box(&xs)));
        black_box(dot_f32(SimdMode::Auto, black_box(&xs), black_box(&ys)).unwrap());
        sin_cos_slice(SimdMode::Auto, &xs, &mut out_a, &mut out_b).unwrap();
        atan2_slice(SimdMode::Auto, &xs, &ys, &mut out_a).unwrap();
        exp_slice(SimdMode::Auto, &xs, &mut out_a).unwrap();
        ln_slice(SimdMode::Auto, &xs, &mut out_a).unwrap();
        powf_slice(SimdMode::Auto, &xs, &ys, &mut out_a).unwrap();
        sqrt_slice(SimdMode::Auto, &xs, &mut out_a).unwrap();
        black_box((out_a, out_b));
        black_box(Vec3::new(1.0e-15, 0.0, 0.0).normalize_or_zero_eps(1.0e-36));
        black_box(DVec2::new(1.0e-15, 0.0).normalize_or_zero_eps(1.0e-36));

        let transform = Transform3 {
            p: black_box(Vec3::new(1.0, 2.0, 3.0)),
            q: Quat::from_axis_angle(Vec3::Y, black_box(0.625)),
        };
        black_box(glam::Affine3A::from(transform));
        let q = DQuat::from_f32(transform.q).normalize_or_identity();
        let rotation = DQuat::from_rotation_matrix(q.to_mat3().inverse_or_zero());
        let model = DMat4::from_rotation_translation(rotation, DVec3::from(transform.p));
        black_box(glam::DMat4::from(model.inverse_or_zero()));
        black_box(bytemuck::cast::<DMat4, [f64; 16]>(model));
        black_box(bytemuck::cast::<Mat4, [f32; 16]>(Mat4::from_transform3(
            transform,
        )));
        black_box(quant::quantize_u16(black_box(-1.0e-20), -1.0, 1.0));
    }
    let after = ALLOCATOR.bytes();

    assert_eq!(
        after.wrapping_sub(before),
        0,
        "heap bytes requested by verim"
    );
}
