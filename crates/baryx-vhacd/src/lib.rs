//! Deterministic pure-Rust offline convex decomposition (VHACD) for 3D triangle meshes.
//!
//! Converts closed or open indexed meshes into deterministic sets of [`baryx_geom3d::ConvexHull3d`]
//! assets without native FFI dependencies.

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]
#![forbid(unsafe_code)]

extern crate alloc;
