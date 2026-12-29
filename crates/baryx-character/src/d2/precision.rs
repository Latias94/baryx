//! The engine exposes these queries only on concrete worlds. Keep that distinction
//! here so every scene and controller operation can use the same position type.
use crate::state::{Position, Result};
use alloc::vec::Vec;
use baryx_2d::{
    BodyId, InternalEdgeRemovingCollector2d, QueryFilter2d, ShapeCastOptions2d, World2dCore,
    WorldPos2, WorldShapeCastHit2d, geom::Shape2d,
};
#[cfg(feature = "f64-world")]
use baryx_foundation::math::WorldTransform2F64;
use baryx_foundation::math::{DVec2, Rot2, Transform2, Vec2};

pub(super) trait Precision:
    WorldPos2 + Position<Vec2> + PartialEq + core::ops::Sub<Output = Self> + Into<DVec2>
{
    fn make_pose(p: Self, q: Rot2) -> Self::Transform;
    fn predict(world: &World2dCore<Self>, body: BodyId, dt: f32) -> Result<Self::Transform>;
    fn velocity(self, world: &World2dCore<Self>, body: BodyId) -> Option<Vec2>;
    fn predicted_velocity(self, world: &World2dCore<Self>, body: BodyId, dt: f32) -> Result<Vec2>;
    fn inverse_mass(self, world: &World2dCore<Self>, body: BodyId, dir: Vec2) -> Option<f32>;
    fn overlap(
        world: &World2dCore<Self>,
        shape: &Shape2d,
        pose: Self::Transform,
        margin: f32,
        filter: QueryFilter2d<'_>,
        edges: Option<(&mut InternalEdgeRemovingCollector2d, f32)>,
        out: &mut Vec<WorldShapeCastHit2d<Self>>,
    ) -> Result;
    fn cast(
        world: &World2dCore<Self>,
        shape: &Shape2d,
        pose: Self::Transform,
        delta: Vec2,
        filter: QueryFilter2d<'_>,
        options: ShapeCastOptions2d,
        accept: impl FnMut(&WorldShapeCastHit2d<Self>) -> bool,
    ) -> Result<Option<WorldShapeCastHit2d<Self>>>;
}

// Only forward to the two concrete sets of inherent engine methods.
macro_rules! world_queries {
    ($point:ty, $pose:ident) => {
        impl Precision for $point {
            fn make_pose(p: Self, q: Rot2) -> Self::Transform {
                $pose { p, q }
            }
            fn predict(
                world: &World2dCore<Self>,
                body: BodyId,
                dt: f32,
            ) -> Result<Self::Transform> {
                world.predicted_step_pose(body, dt)
            }
            fn velocity(self, world: &World2dCore<Self>, body: BodyId) -> Option<Vec2> {
                world.velocity_at_point(body, self)
            }
            fn predicted_velocity(
                self,
                world: &World2dCore<Self>,
                body: BodyId,
                dt: f32,
            ) -> Result<Vec2> {
                world.try_predicted_velocity_at_point(body, self, dt)
            }
            fn inverse_mass(
                self,
                world: &World2dCore<Self>,
                body: BodyId,
                dir: Vec2,
            ) -> Option<f32> {
                world.inverse_mass_at_point(body, self, dir)
            }
            fn overlap(
                world: &World2dCore<Self>,
                shape: &Shape2d,
                pose: Self::Transform,
                margin: f32,
                filter: QueryFilter2d<'_>,
                edges: Option<(&mut InternalEdgeRemovingCollector2d, f32)>,
                out: &mut Vec<WorldShapeCastHit2d<Self>>,
            ) -> Result {
                if let Some((collector, radius)) = edges {
                    world.collide_shape_with_collector(
                        shape, pose, margin, filter, collector, radius, out,
                    )
                } else {
                    world.collide_shape(shape, pose, margin, filter, out)
                }
            }
            fn cast(
                world: &World2dCore<Self>,
                shape: &Shape2d,
                pose: Self::Transform,
                delta: Vec2,
                filter: QueryFilter2d<'_>,
                options: ShapeCastOptions2d,
                accept: impl FnMut(&WorldShapeCastHit2d<Self>) -> bool,
            ) -> Result<Option<WorldShapeCastHit2d<Self>>> {
                world.cast_shape_with_options(shape, pose, delta, filter, options, accept)
            }
        }
    };
}
world_queries!(Vec2, Transform2);
#[cfg(feature = "f64-world")]
world_queries!(DVec2, WorldTransform2F64);
