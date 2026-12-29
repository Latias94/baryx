use super::*;

/// The generational owner and exact collider of a scene query hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedQueryTarget3d {
    /// A rigid collider, including static chunks.
    Rigid {
        /// Owning body.
        body: BodyId,
        /// Hit collider.
        shape: ShapeId,
    },
    /// A collider attached to a reduced-coordinate link.
    #[cfg(feature = "articulation")]
    ArticulationLink {
        /// Owning link.
        link: ArticulationLinkId,
        /// Hit collider.
        shape: ShapeId,
    },
}

impl<P: WorldPos3> QueryContext3d<'_, P> {
    fn collider(&self, shape: ShapeId) -> Option<(ResolvedQueryTarget3d, &ShapeDesc3d)> {
        #[cfg(feature = "articulation")]
        if let Some((link, desc)) = self.articulation_shape(shape) {
            return Some((
                ResolvedQueryTarget3d::ArticulationLink { link, shape },
                desc,
            ));
        }
        let slot = self.s.shape(shape).ok()?;
        Some((
            ResolvedQueryTarget3d::Rigid {
                body: slot.owner,
                shape,
            },
            slot.data(),
        ))
    }
}

macro_rules! target_queries {
    () => {
        /// Resolve a hit in constant time. Stale shape handles return None.
        pub fn resolve_query_target(&self, shape: ShapeId) -> Option<ResolvedQueryTarget3d> {
            Some(self.query_context().collider(shape)?.0)
        }
        /// Resolve a query primitive ID to its material. Missing or zero triangle
        /// and cell overrides inherit the collider material. Stale handles return None.
        pub fn shape_sub_material_id(&self, shape: ShapeId, subshape_id: u32) -> Option<u16> {
            let context = self.query_context();
            let (_, desc) = context.collider(shape)?;
            Some(materials::subshape_material(desc, subshape_id))
        }
    };
}
impl<P: WorldPos3> World3dCore<P> {
    target_queries!();
}
impl<P: WorldPos3> QueryView3d<'_, P> {
    target_queries!();
}
impl<P: WorldPos3> ReadOnlyQuerySnapshot3d<P> {
    target_queries!();
}
