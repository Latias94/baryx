//! CharacterVirtual parity and regression fixtures shared across scenarios.

mod contact_and_edge_parity;
mod contact_regressions;
mod knockback_and_crowds;
mod stance_and_swimming;

#[cfg(feature = "2d")]
mod d2 {
    pub(super) use baryx_2d::{
        core::{scheduler::InlineScheduler, solver_sets::SolverConfig},
        foundation::{
            hash::CanonicalHasher,
            math::{Rot2, Vec2, abs_f32, atan2, cos, max_f32, min_f32, sin, sqrt_f32},
            simd::SimdMode,
        },
        geom::{Box2d, Capsule2d, Circle2d, Shape2d},
        *,
    };
    pub(super) use baryx_character::{
        CharacterContact2d, CharacterContactListener, CharacterContactSettings,
        CharacterSettings2d, CharacterVirtual2d, DefaultContactListener, GroundState2d,
        KnockbackSettings, LedgeProbeSettings, OneWaySurfaces2d, SwimmingSettings, UpdateSettings,
    };

    pub(super) const DT: f32 = 1.0 / 60.0;
    pub(super) const GRAVITY: Vec2 = Vec2::new(0.0, -9.81);

    pub(super) fn rect(half: Vec2) -> Shape2d {
        Shape2d::Box(Box2d::try_new(half).unwrap())
    }

    pub(super) fn static_box(world: &mut World2d, pos: Vec2, half: Vec2) -> BodyId {
        let b = world.create_body(BodyDesc2d::static_at(pos)).unwrap();
        world.attach_shape(b, ShapeDesc2d::new(rect(half))).unwrap();
        b
    }

    pub(super) fn static_box_rot(world: &mut World2d, pos: Vec2, angle: f32, half: Vec2) -> BodyId {
        let mut desc = BodyDesc2d::static_at(pos);
        desc.rotation = Rot2::from_radians(angle);
        let b = world.create_body(desc).unwrap();
        world.attach_shape(b, ShapeDesc2d::new(rect(half))).unwrap();
        b
    }
}

#[cfg(feature = "3d")]
mod d3 {
    #[cfg(feature = "std")]
    pub(super) use baryx_3d::{
        core::{scheduler::ScopedThreadScheduler, solver_sets::SolverConfig},
        foundation::simd::SimdMode,
    };
    pub(super) use baryx_3d::{
        foundation::{
            hash::CanonicalHasher,
            math::{abs_f32, atan2, clamp_f32, cos, max_f32, min_f32, sin, sqrt_f32},
        },
        *,
    };
    pub(super) use baryx_character::{
        CharacterContact3d, CharacterContactListener, CharacterContactSettings,
        CharacterSettings3d, CharacterVirtual3d, DefaultContactListener, GroundState3d,
        KnockbackSettings, LedgeProbeSettings, SwimmingSettings, UpdateSettings,
    };
    pub(super) use std::f32::consts::{PI, TAU};
    pub(super) use std::slice;

    pub(super) const DT: f32 = 1.0 / 60.0;
    pub(super) const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

    pub(super) fn cuboid(half: Vec3) -> Shape3d {
        Shape3d::Box(Box3d::try_new(half).unwrap())
    }

    pub(super) fn static_box(world: &mut World3d, pos: Vec3, half: Vec3) -> BodyId {
        let body = world.create_body(BodyDesc3d::static_at(pos)).unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(cuboid(half)))
            .unwrap();
        body
    }

    pub(super) fn static_box_rot(world: &mut World3d, pos: Vec3, rot: Quat, half: Vec3) -> BodyId {
        let mut desc = BodyDesc3d::static_at(pos);
        desc.rotation = rot;
        let body = world.create_body(desc).unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(cuboid(half)))
            .unwrap();
        body
    }
}
