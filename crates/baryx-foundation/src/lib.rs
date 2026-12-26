//! Shared storage and query infrastructure for both Baryx dimensions.
//!
//! Depend directly on this crate to build an index or snapshot store without a solver.
//! It layers [bvh], [cow], generational [id] handles and BLAKE3 [hash] utilities over
//! `verim`. The geometry crates and `baryx-core` share this layer.
//!
//! ## Storage and arithmetic
//!
//! Clone a [cow::PagedCowVec] to share its directory and pages. A subsequent write
//! isolates the touched page. Reserve page and directory capacity in a [cow::CowPagePool]
//! for pooled operations on a hot path. A first write can otherwise allocate.
//! Simulation math uses separate multiply and add operations and explicit canonicalization
//! of signed zero and magnitudes below `1e-20` where required.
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

pub use verim::{fp_guard, math, quant, simd};
