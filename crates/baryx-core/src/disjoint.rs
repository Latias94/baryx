//! Confined Miri-audited parallel disjoint-index state access primitive (ADR-0007).
//!
//! Milestone 1 implements `DisjointBodyStates<'a, T>` over `UnsafeCell::as_slice_of_cells()`
//! using raw-pointer-only gather/scatter, physically separated read-only static/kinematic slices,
//! thread-local 8-slot dummy scatter targets, and debug pairwise-distinct index assertions.

/// Maximum parallel graph colors in the transposed per-body `u32` mask (`0..30`, plus `31` overflow).
pub const GRAPH_COLOR_COUNT: usize = 32;

/// Exclusive upper bound for dynamic–dynamic colors (`0..24`).
pub const DYNAMIC_COLOR_COUNT: usize = 24;

/// Serial scalar overflow color index (`31`).
pub const OVERFLOW_COLOR_INDEX: usize = 31;
