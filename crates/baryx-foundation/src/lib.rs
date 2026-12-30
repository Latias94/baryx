//! Shared storage and query infrastructure for both Baryx dimensions.
//!
//! Depend directly on this crate to build an index or snapshot store without a solver.
//! It layers [binary] (`BARYXWLD`, `BARYXDLT`, `BARYXREC`, `BARYXSTR`, `BXLZ` compression,
//! and cumulative [binary::BinaryBudget] limits), 4-wide SoA & incremental dynamic [bvh] trees
//! (`Bvh4Tree2d`, `Bvh4Tree3d`, `DynamicBvh4_2d`, `DynamicBvh4_3d`), heap-backed [cow] pages,
//! generational [id] handles, and BLAKE3 [hash] utilities over `verim`. The geometry crates and
//! `baryx-core` share this layer.
//!
//! ## Storage, binary framing, and arithmetic
//!
//! Clone a [cow::PagedCowVec] to share its directory and pages. A subsequent write
//! isolates the touched page. Reserve page and directory capacity in a [cow::CowPagePool]
//! for pooled operations on a hot path. A first write can otherwise allocate.
//! Untrusted `BARYXWLD`, `BARYXDLT`, `BARYXREC`, and `BARYXSTR` payloads are validated
//! against explicit limits and a non-`Copy` cumulative [binary::BinaryBudget] before any
//! length-prefixed allocation. Simulation math uses separate multiply and add operations and
//! explicit canonicalization of signed zero and magnitudes below `1e-20` where required.
//!
//! ## First steps
//!
//! ```rust
//! use baryx_foundation::cow::PagedCowVec;
//! let mut live = PagedCowVec::<u32, 64>::new();
//! let index = live.push(7);
//! let checkpoint = live.clone();
//! *live.get_mut(index).unwrap() = 9;
//! assert_eq!(checkpoint.get(index), Some(&7));
//! live.restore_from(&checkpoint);
//! assert_eq!(live.get(index), Some(&7));
//! ```
//!
//! Track cumulative untrusted binary decode limits with [binary::BinaryBudget]:
//!
//! ```rust
//! use baryx_foundation::binary::{BinaryBudget, BinaryLimits};
//! use baryx_foundation::{BinaryLimitKind, PhysicsError};
//! let limits = BinaryLimits {
//!     max_vertices: 16,
//!     ..BinaryLimits::default()
//! };
//! let mut budget = BinaryBudget::new(limits);
//! budget.charge(BinaryLimitKind::Vertices, 10).unwrap();
//! assert_eq!(budget.remaining(BinaryLimitKind::Vertices), 6);
//! assert!(matches!(
//!     budget.charge(BinaryLimitKind::Vertices, 8),
//!     Err(PhysicsError::BinaryLimitExceeded {
//!         kind: BinaryLimitKind::Vertices,
//!         limit: 16,
//!         requested: 18,
//!     })
//! ));
//! assert_eq!(budget.used(BinaryLimitKind::Vertices), 10);
//! ```
//!
//! To record checkpoints, set `SolverConfig::enable_determinism_log`
//! to `true` at runtime. Determinism is always on.
//!
//! ## Cargo features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` (default) | Enable native runtime SIMD detection and standard library support. |
//! | `glam` | Provide component conversions at the math boundary. |
//! | `bytemuck` | Implement `Pod` and `Zeroable` for supported plain data types. |
//! | `serde` | Enable `no_std` zero-allocation `Serialize`/`Deserialize` on `verim` math types. |
//!
//! [Guide](https://frankorz.com/baryx/) | [Workspace architecture](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md)

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod binary;
pub mod bvh;
pub mod cow;
pub mod error;
pub use error::{BinaryLimitKind, PhysicsError};
pub mod hash;
pub mod id;

pub mod math;
pub use verim::{fp_guard, quant, simd};

/// How queries and contacts treat the reverse side of a surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BackFaceMode {
    /// Accept hits on both sides.
    #[default]
    CollideWithBackFaces,
    /// Reject hits on the reverse side.
    IgnoreBackFaces,
}

#[allow(non_upper_case_globals)]
impl BackFaceMode {
    /// Reject reverse faces.
    pub const Cull: Self = Self::IgnoreBackFaces;
    /// Accept both orientations.
    pub const DoubleSided: Self = Self::CollideWithBackFaces;
}
