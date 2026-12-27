//! Flat rigid bone palettes. The caller resolves the hierarchy into asset space.
use crate::{
    HairMaterial3d, LocalCollider3d, LocalColliderShape3d, Result, StrandGradient3d, finite,
    require,
};
use alloc::{vec, vec::Vec};
use baryx_3d::{Transform3, Vec3};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    math::{abs_f32, exp, ln, max_f32, sqrt_f32},
};

/// A collider authored in one joint's local coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneProxyBinding3d {
    /// Index in the global joint palette.
    pub bone: u16,
    /// Shape before applying the bone pose.
    pub local_shape: LocalColliderShape3d,
    /// Collision groups visible to vertex masks.
    pub group_mask: u32,
    /// Nonnegative Coulomb friction coefficient.
    pub friction: f32,
}

/// glTF-style JOINTS_0 and WEIGHTS_0 for one base vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinInfluence3d {
    /// All four slots index the palette, including zero-weight slots.
    pub joints: [u16; 4],
    /// Nonnegative weights, normalized once when binding.
    pub weights: [f32; 4],
}

pub(crate) fn validate_pose(mut pose: Transform3) -> Result<Transform3> {
    finite(pose.p.is_finite() && pose.q.is_finite())?;
    require(abs_f32(sqrt_f32(pose.q.dot(pose.q)) - 1.0) <= 1e-3)?;
    pose.q = crate::state::flush_quat(pose.q.normalize());
    Ok(pose)
}

/// Published animation history. Restore alongside the corresponding world snapshot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SkeletonBindingState3d {
    targets: Vec<Vec3>,
    velocities: Vec<Vec3>,
    proxies: Vec<LocalCollider3d>,
    initialized: bool,
}

/// Reusable asset-space skin and proxy outputs with transactional frame updates.
#[derive(Clone)]
pub struct SkeletonBinding3d {
    inv_bind_poses: Vec<Transform3>,
    influences: Vec<SkinInfluence3d>,
    proxy_bindings: Vec<BoneProxyBinding3d>,
    rest: Vec<Vec3>,
    palette: Vec<Transform3>,
    targets: Vec<Vec3>,
    velocities: Vec<Vec3>,
    proxies: Vec<LocalCollider3d>,
    next_targets: Vec<Vec3>,
    next_proxies: Vec<LocalCollider3d>,
    initialized: bool,
}
impl SkeletonBinding3d {
    /// Bakes one influence row per rest position. Bone transforms are rigid (no scale or shear).
    pub fn new(
        rest: &[Vec3],
        mut inv_bind_poses: Vec<Transform3>,
        mut influences: Vec<SkinInfluence3d>,
        mut proxy_bindings: Vec<BoneProxyBinding3d>,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let n = inv_bind_poses.len();
        require(n > 0 && n <= 65536 && rest.len() == influences.len())?;
        finite(rest.iter().all(|p| p.is_finite()))?;
        for p in &mut inv_bind_poses {
            *p = validate_pose(*p)?;
        }
        for inf in &mut influences {
            require(inf.joints.iter().all(|&i| usize::from(i) < n))?;
            let sum = inf.weights.iter().sum::<f32>();
            finite(sum.is_finite())?;
            require(sum > 1e-20 && inf.weights.iter().all(|&v| v >= 0.0))?;
            for w in &mut inf.weights {
                *w /= sum;
            }
        }
        let mut proxies = Vec::with_capacity(proxy_bindings.len());
        for b in &mut proxy_bindings {
            require(usize::from(b.bone) < n)?;
            let c = LocalCollider3d {
                shape: b.local_shape,
                collision_group: b.group_mask,
                friction: b.friction,
            }
            .validated()?;
            b.local_shape = c.shape;
            proxies.push(c);
        }
        Ok(Self {
            inv_bind_poses,
            influences,
            proxy_bindings,
            rest: rest.to_vec(),
            palette: vec![Transform3::IDENTITY; n],
            targets: rest.to_vec(),
            velocities: vec![Vec3::ZERO; rest.len()],
            next_targets: rest.to_vec(),
            next_proxies: proxies.clone(),
            proxies,
            initialized: false,
        })
    }
    /// Skins vertices with pose times inverse bind, and transforms bone-local proxies
    /// directly by pose. Invalid frames leave all published outputs unchanged.
    pub fn update_bone_transforms(&mut self, bone_poses: &[Transform3], dt: f32) -> Result {
        let _fp = DeterministicFpGuard::enter();
        finite(dt.is_finite())?;
        require(dt > 0.0 && bone_poses.len() == self.palette.len())?;
        for (i, &pose) in bone_poses.iter().enumerate() {
            self.palette[i] = validate_pose(validate_pose(pose)? * self.inv_bind_poses[i])?;
        }
        for (i, inf) in self.influences.iter().enumerate() {
            let mut p = Vec3::ZERO;
            for (&j, &w) in inf.joints.iter().zip(&inf.weights) {
                if w > 0.0 {
                    p += self.palette[usize::from(j)].transform_point(self.rest[i]) * w;
                }
            }
            finite(p.is_finite())?;
            self.next_targets[i] = p.flush_subnormal();
            if self.initialized {
                finite(((self.next_targets[i] - self.targets[i]) * (1.0 / dt)).is_finite())?;
            }
        }
        for (c, b) in self.next_proxies.iter_mut().zip(&self.proxy_bindings) {
            c.shape = b
                .local_shape
                .transformed(validate_pose(bone_poses[usize::from(b.bone)])?)
                .validated()?;
        }
        if self.initialized {
            for (i, v) in self.velocities.iter_mut().enumerate() {
                *v = ((self.next_targets[i] - self.targets[i]) * (1.0 / dt)).flush_subnormal();
            }
        }
        core::mem::swap(&mut self.targets, &mut self.next_targets);
        core::mem::swap(&mut self.proxies, &mut self.next_proxies);
        self.initialized = true;
        Ok(())
    }
    /// Copies the published state. Scratch and immutable skin data are excluded.
    pub fn capture_snapshot(&self) -> SkeletonBindingState3d {
        let mut snapshot = SkeletonBindingState3d::default();
        self.capture_snapshot_into(&mut snapshot);
        snapshot
    }

    /// Reuses the buffers of a previous snapshot for allocation-free captures after warmup.
    pub fn capture_snapshot_into(&self, out: &mut SkeletonBindingState3d) {
        out.targets.clone_from(&self.targets);
        out.velocities.clone_from(&self.velocities);
        out.proxies.clone_from(&self.proxies);
        out.initialized = self.initialized;
    }

    /// Restores a snapshot from this binding without allocating.
    pub fn restore_snapshot(&mut self, state: &SkeletonBindingState3d) -> Result {
        require(
            state.targets.len() == self.targets.len()
                && state.proxies.len() == self.proxies.len()
                && state
                    .proxies
                    .iter()
                    .zip(&self.proxy_bindings)
                    .all(|(c, b)| {
                        c.collision_group == b.group_mask
                            && c.friction == b.friction
                            && c.shape.tag() == b.local_shape.tag()
                    }),
        )?;
        self.targets.copy_from_slice(&state.targets);
        self.velocities.copy_from_slice(&state.velocities);
        self.proxies.copy_from_slice(&state.proxies);
        self.initialized = state.initialized;
        Ok(())
    }

    /// Returns to the uninitialized rest pose. The next update publishes zero velocities.
    pub fn reset(&mut self) {
        self.targets.copy_from_slice(&self.rest);
        self.velocities.fill(Vec3::ZERO);
        for (proxy, b) in self.proxies.iter_mut().zip(&self.proxy_bindings) {
            proxy.shape = b.local_shape;
        }
        self.initialized = false;
    }

    /// Current asset-space positions in vertex order.
    pub fn skinned_targets(&self) -> &[Vec3] {
        &self.targets
    }
    /// Asset-space target velocities, zero on the first update.
    pub fn target_velocities(&self) -> &[Vec3] {
        &self.velocities
    }
    /// Current asset-space proxies in binding order.
    pub fn local_colliders(&self) -> &[LocalCollider3d] {
        &self.proxies
    }
    /// Whether a complete pose has been published.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }
}

/// VRM spring-bone controls for one strand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrmSpringBoneParams3d {
    /// Rest-direction attraction per second.
    pub stiffness: f32,
    /// Fraction of velocity lost per reference step, in [0, 1].
    pub drag_force: f32,
    /// Acceleration in metres per second squared.
    pub gravity_power: f32,
    /// World-space direction, normalized during conversion.
    pub gravity_dir: Vec3,
    /// Collision radius in metres.
    pub hit_radius: f32,
    /// Visible proxy groups.
    pub collider_mask: u32,
}
impl VrmSpringBoneParams3d {
    /// Maps spring attraction to a 60 Hz pose blend and continuous damping
    /// retaining 1 - drag across the reference step at any substep count.
    /// Full drag uses a finite residual of one part per million.
    pub fn to_hair_material(&self, ref_dt: f32) -> Result<HairMaterial3d> {
        let _fp = DeterministicFpGuard::enter();
        finite(
            ref_dt.is_finite()
                && self.stiffness.is_finite()
                && self.drag_force.is_finite()
                && self.gravity_power.is_finite()
                && self.gravity_dir.is_finite()
                && self.hit_radius.is_finite(),
        )?;
        require(
            ref_dt > 0.0
                && self.stiffness >= 0.0
                && (0.0..=1.0).contains(&self.drag_force)
                && self.gravity_power >= 0.0
                && self.hit_radius >= 0.0,
        )?;
        let dir = self.gravity_dir.normalize_or_zero();
        require(self.gravity_power == 0.0 || dir != Vec3::ZERO)?;
        let damping = -ln(max_f32(1.0 - self.drag_force, 1e-6)) / ref_dt;
        let material = HairMaterial3d {
            gravity_override: Some(dir * self.gravity_power),
            gravity_factor: StrandGradient3d::constant(1.0),
            global_pose_stiffness: StrandGradient3d::constant(1.0 - exp(-self.stiffness / 60.0)),
            linear_damping_scale: 0.0,
            linear_damping_rate: damping,
            angular_damping: damping,
            radius: StrandGradient3d::constant(self.hit_radius),
            collider_mask: self.collider_mask,
            ..HairMaterial3d::default()
        };
        material.validate()?;
        Ok(material)
    }
}
