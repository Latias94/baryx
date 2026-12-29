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
    pub mod neo_hookean;
    pub mod volume;
}
mod controller;
mod coupling;
mod debug;
mod hair;
mod local_ccd;
mod local_collider;
mod local_space;
mod render_output;
mod rollback;
mod skeleton_binding;
mod skinning;
mod solver;
mod state;
mod tearing;
mod view;
mod volume;
mod wind;

pub use asset::{
    BendingConstraint3d, DihedralBendConstraint3d, DistanceConstraint3d, LraConstraint3d,
    LraDistanceMode, SkinnedConstraint3d, SoftBodyAsset3d, VolumeConstraint3d,
};
pub use constraints::neo_hookean::NeoHookeanTet3d;
pub use controller::{
    SkinTargetLayout3d, SoftBodyConfig3d, SoftBodyController3d, SoftBodyRayHit3d, SoftBodyTearEvent,
};
pub use coupling::{
    SoftBodyContactListener, SoftBodyContactSettings, SoftBodyManifold3d, SoftBodyParticleContact3d,
};
pub use hair::{
    AngleLimit3d, CosseratRodConstraint3d, HairGridConfig3d, HairMaterial3d, HairStrandDesc3d,
    RenderStrandBinding3d, RenderVertexInfluence3d, RodBendTwist3d, RodStretchShear3d,
    StrandGradient3d,
};
pub use local_collider::{DEFAULT_MAX_LOCAL_COLLIDERS, LocalCollider3d, LocalColliderShape3d};
pub use local_space::LocalSpaceConfig3d;
pub use render_output::{
    RenderReadbackScratch3d, RenderVertex3d, RenderWrite3d, SkinMatrix3d, write_bone_skin_matrices,
};
pub use skeleton_binding::{
    BoneProxyBinding3d, SkeletonBinding3d, SkeletonBindingState3d, SkinInfluence3d,
    VrmSpringBoneParams3d,
};
pub use skinning::{ClothProxySkinning3d, ClothRenderBinding3d, VertexWeightMap3d};
pub use tearing::{PlasticityConfig3d, SoftBodyLod3d, TearMode};
pub use wind::{DEFAULT_MAX_WIND_ZONES, WindZone3d};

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
