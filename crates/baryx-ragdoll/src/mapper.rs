use crate::{
    RagdollAsset3d,
    math::{Res, check, transform},
};
use alloc::vec::Vec;
use baryx_3d::{PhysicsError, Transform3};

/// Bind-relative mapping between model-space render transforms and a smaller physics skeleton.
/// Unmapped render bones retain their animation. Mapping either way reuses caller storage.
#[derive(Clone, Debug)]
pub struct SkeletonMapper {
    pub(crate) render_count: usize,
    pub(crate) bindings: Vec<(usize, Transform3)>,
}
impl SkeletonMapper {
    /// Supply one distinct render index per physics bone, both bind poses in the same space.
    pub fn new(asset: &RagdollAsset3d, render_bind: &[Transform3], indices: &[usize]) -> Res<Self> {
        check(indices.len() == asset.bones().len())?;
        let mut bindings = Vec::with_capacity(indices.len());
        for (i, &index) in indices.iter().enumerate() {
            check(!indices[..i].contains(&index))?;
            let bind = transform(
                *render_bind
                    .get(index)
                    .ok_or(PhysicsError::InvalidParameter)?,
            )?;
            bindings.push((index, transform(bind.inv_mul(asset.bind_poses()[i]))?));
        }
        Ok(Self {
            render_count: render_bind.len(),
            bindings,
        })
    }
    /// Gather model-space animation into physics bone order, applying bind offsets.
    pub fn render_to_physics(&self, render: &[Transform3], out: &mut [Transform3]) -> Res {
        check(render.len() == self.render_count && out.len() == self.bindings.len())?;
        for (dst, &(index, offset)) in out.iter_mut().zip(&self.bindings) {
            *dst = transform(transform(render[index])? * offset)?;
        }
        Ok(())
    }
    /// Scatter model-space simulation poses back into the animated render skeleton.
    pub fn physics_to_render(&self, physics: &[Transform3], out: &mut [Transform3]) -> Res {
        check(out.len() == self.render_count && physics.len() == self.bindings.len())?;
        for (&src, &(index, offset)) in physics.iter().zip(&self.bindings) {
            out[index] = transform(transform(src)? * offset.inv_mul(Transform3::IDENTITY))?;
        }
        Ok(())
    }
}
