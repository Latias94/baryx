//! Deterministic pure-Rust XPBD cloth and volumetric soft-body simulation for Baryx.
//!
//! Built on [`baryx_3d`] public seams with cross-ISA bit-exact SIMD solving, two-way rigid-body
//! coupling, and rollback support.

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]

extern crate alloc;
