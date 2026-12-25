#![doc = include_str!("../README.md")]
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(html_logo_url = "https://frankorz.com/baryx/mark.svg")]
#![doc(html_favicon_url = "https://frankorz.com/baryx/mark.svg")]

extern crate alloc;

mod asset;
mod cloth;
mod coloring;
mod constraints {
    pub mod bending;
    pub mod distance;
    pub mod volume;
}
mod controller;
mod coupling;
mod debug;
mod rollback;
mod solver;
mod state;
mod volume;

pub use asset::{
    BendingConstraint3d, DihedralBendConstraint3d, DistanceConstraint3d, LraConstraint3d,
    LraDistanceMode, SkinnedConstraint3d, SoftBodyAsset3d, VolumeConstraint3d,
};
pub use controller::{SoftBodyConfig3d, SoftBodyController3d, SoftBodyRayHit3d, SoftBodyTearEvent};
pub use coupling::{
    SoftBodyContactListener, SoftBodyContactSettings, SoftBodyManifold3d, SoftBodyParticleContact3d,
};
#[cfg(feature = "f64-world")]
/// Controller with double-precision world translations and local f32 constraints.
pub type SoftBodyController3dF64 = SoftBodyController3d<baryx_3d::DVec3>;

use baryx_3d::PhysicsError;

type Result<T = ()> = core::result::Result<T, PhysicsError>;

fn require(ok: bool) -> Result {
    if ok {
        Ok(())
    } else {
        Err(PhysicsError::InvalidParameter)
    }
}

fn finite(ok: bool) -> Result {
    if ok {
        Ok(())
    } else {
        Err(PhysicsError::NonFinite)
    }
}
