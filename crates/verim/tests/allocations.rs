//! Isolated heap-allocation contract for the full feature set.

#![cfg(all(feature = "std", feature = "glam", feature = "bytemuck"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use verim::{
    DMat4, DQuat, DVec3, Mat4, Quat, Transform3, Vec3, parity_digest, quant, simd::SimdMode,
};

struct CountingSystem(AtomicUsize);

// SAFETY: All memory operations delegate to System with the original arguments. Updating the
// counter performs no allocations or unwinding.
unsafe impl GlobalAlloc for CountingSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.0.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: The caller guarantees a valid allocation layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The pointer and layout refer to a live allocation from System.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        self.0.fetch_add(new_size, Ordering::Relaxed);
        // SAFETY: The caller guarantees the original System allocation and valid new size.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingSystem = CountingSystem(AtomicUsize::new(0));

#[test]
fn full_feature_api_allocates_zero_bytes() {
    let before = ALLOCATOR.0.load(Ordering::Relaxed);
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        black_box(parity_digest(black_box(mode)));
    }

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
    let after = ALLOCATOR.0.load(Ordering::Relaxed);

    assert_eq!(
        after.wrapping_sub(before),
        0,
        "heap bytes requested by verim"
    );
}
