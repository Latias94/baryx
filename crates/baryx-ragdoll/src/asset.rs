use alloc::{sync::Arc, vec::Vec};
use baryx_3d::{
    BodyPose3d, JointFrame3d, PhysicsError, Quat, Shape3d, ShapeDesc3d, Transform3, Vec3, WorldPos3,
};
use baryx_foundation::math::{Mat3, SymMat3, flush_subnormal_f32, max_f32, min_f32, sin, sqrt_f32};
use baryx_geom3d::{MassProperties3d, collide_shape_3d, overlap_shape_3d};
use core::f32::consts::PI;

use crate::math::{
    Res, check, clamp_angle, compose, finite, rotation, transform, validate_position,
};

/// Surface properties used by the limb collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RagdollMaterial3d {
    /// Nonnegative Coulomb friction coefficient.
    pub friction: f32,
    /// Coefficient of restitution in `[0, 1`].
    pub restitution: f32,
}

impl Default for RagdollMaterial3d {
    fn default() -> Self {
        Self {
            friction: 0.8,
            restitution: 0.0,
        }
    }
}

/// Angular PD gains and torque budget for each native motor channel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RagdollDrive3d {
    /// Spring stiffness in N·m/rad.
    pub stiffness: f32,
    /// Viscous damping in N·m·s/rad.
    pub damping: f32,
    /// Torque magnitude cap in N·m per swing or twist channel (combined on ABA). Zero disables the drive.
    pub max_torque: f32,
}

impl RagdollDrive3d {
    pub(crate) fn validated(self) -> Res<Self> {
        let values = [self.stiffness, self.damping, self.max_torque];
        finite(values.into_iter().all(f32::is_finite))?;
        check(values.into_iter().all(|value| value >= 0.0))?;
        Ok(Self {
            stiffness: flush_subnormal_f32(self.stiffness),
            damping: flush_subnormal_f32(self.damping),
            max_torque: flush_subnormal_f32(self.max_torque),
        })
    }

    pub(crate) fn limited_by(self, joint: Self) -> Self {
        Self {
            stiffness: min_f32(self.stiffness, joint.stiffness),
            damping: min_f32(self.damping, joint.damping),
            max_torque: min_f32(self.max_torque, joint.max_torque),
        }
    }
}

/// Joint limits in radians. Local X is the hinge or twist axis in both pivot frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RagdollJointLimits3d {
    /// A circular swing cone and a signed twist interval.
    SwingTwist {
        /// Maximum angle between the two frame X axes, from zero to pi.
        swing: f32,
        /// Inclusive, ordered twist bounds in radians.
        twist: (f32, f32),
    },
    /// Ellipse in the joint swing quaternion's Y/Z components.
    EllipticalSwingTwist {
        /// Half angle toward the normal (about Z).
        normal_cone: f32,
        /// Half angle in the plane (about Y).
        plane_cone: f32,
        /// Inclusive, ordered twist bounds in radians.
        twist: (f32, f32),
    },
    /// A single angular degree of freedom about local X.
    Revolute {
        /// Inclusive, ordered hinge bounds in radians.
        angle: (f32, f32),
    },
}

impl RagdollJointLimits3d {
    fn validated(self) -> Res<Self> {
        fn interval((lo, hi): (f32, f32)) -> Res<(f32, f32)> {
            finite(lo.is_finite() && hi.is_finite())?;
            check(-PI <= lo && lo <= hi && hi <= PI)?;
            let bounds = (flush_subnormal_f32(lo), flush_subnormal_f32(hi));
            check(bounds.0 <= bounds.1)?;
            Ok(bounds)
        }
        Ok(match self {
            Self::Revolute { angle } => Self::Revolute {
                angle: interval(angle)?,
            },
            Self::EllipticalSwingTwist {
                normal_cone,
                plane_cone,
                twist,
            } => {
                for cone in [normal_cone, plane_cone] {
                    finite(cone.is_finite())?;
                    check((0.0..=PI).contains(&cone))?;
                }
                Self::EllipticalSwingTwist {
                    normal_cone: flush_subnormal_f32(normal_cone),
                    plane_cone: flush_subnormal_f32(plane_cone),
                    twist: interval(twist)?,
                }
            }
            Self::SwingTwist { swing, twist } => {
                finite(swing.is_finite())?;
                check((0.0..=PI).contains(&swing))?;
                Self::SwingTwist {
                    swing: flush_subnormal_f32(swing),
                    twist: interval(twist)?,
                }
            }
        })
    }

    pub(crate) fn settings(self) -> baryx_3d::SwingTwistJoint3d {
        let (normal, plane, (lo, hi)) = match self {
            Self::Revolute { angle } => (0., 0., angle),
            Self::SwingTwist { swing, twist } => (swing, swing, twist),
            Self::EllipticalSwingTwist {
                normal_cone,
                plane_cone,
                twist,
            } => (normal_cone, plane_cone, twist),
        };
        baryx_3d::SwingTwistJoint3d::new(normal, plane, lo, hi)
    }

    pub(crate) fn project(self, q: Quat) -> Quat {
        let st = self.settings();
        let angle = q.twist_angle(Vec3::X);
        let twist = match baryx_3d::normalize_angular_limits(st.twist_min, st.twist_max) {
            baryx_3d::AngularLimitRange3d::Free => angle,
            baryx_3d::AngularLimitRange3d::Locked(x) => x,
            baryx_3d::AngularLimitRange3d::Limited(lo, hi) => clamp_angle(angle, lo, hi),
        };
        let swing = (q * Quat::from_axis_angle(Vec3::X, -angle)).canonical_hemisphere();
        // Radial projection in the same sin(half-angle) ellipse as the native stop.
        let component = |x: f32, limit: f32| {
            if limit <= 1e-4 {
                (0., 0.)
            } else {
                (x, x / sin(0.5 * limit))
            }
        };
        let (y, ny) = component(swing.y, st.plane_half_cone_angle);
        let (z, nz) = component(swing.z, st.normal_half_cone_angle);
        let norm = ny * ny + nz * nz;
        if norm <= 1. && y == swing.y && z == swing.z && angle == twist {
            return q;
        }
        let scale = 1. / sqrt_f32(max_f32(1., norm));
        let (y, z) = (y * scale, z * scale);
        let limited = Quat::from_xyzw(0., y, z, sqrt_f32(max_f32(0., 1. - y * y - z * z)));
        (limited * Quat::from_axis_angle(Vec3::X, twist))
            .normalize()
            .canonical_hemisphere()
    }
}

/// Inboard joint description shared by the impulse and Featherstone backends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RagdollJointDesc3d {
    /// Pivot frame in the parent bone's local coordinates.
    pub parent_frame: Transform3,
    /// Pivot frame in the child bone's local coordinates.
    pub child_frame: Transform3,
    /// Admissible relative orientations.
    pub limits: RagdollJointLimits3d,
    /// Per-joint ceilings for the requested active-drive gains and torque.
    pub drive: RagdollDrive3d,
}

impl RagdollJointDesc3d {
    pub(crate) fn frame(self) -> JointFrame3d {
        JointFrame3d {
            local_anchor_a: self.parent_frame.p,
            local_anchor_b: self.child_frame.p,
            local_rot_a: self.parent_frame.q,
            local_rot_b: self.child_frame.q,
        }
    }

    pub(crate) fn joint_rotation(self, bone_rotation: Quat) -> Quat {
        self.parent_frame
            .q
            .inv_mul(bone_rotation * self.child_frame.q)
            .normalize()
            .canonical_hemisphere()
    }

    pub(crate) fn target(self, bone_rotation: Quat) -> Quat {
        self.limits.project(self.joint_rotation(bone_rotation))
    }
}

/// One bone, its single solid collider, and its inboard joint.
#[derive(Clone, Debug)]
pub struct RagdollBoneDesc3d {
    /// Parent index, strictly smaller than this bone index. Only the root has no parent.
    pub parent: Option<usize>,
    /// Bone-to-parent bind transform; the root is relative to the spawn frame.
    pub bind_pose: Transform3,
    /// A capsule, box, sphere, or convex hull.
    pub shape: Shape3d,
    /// Collider transform relative to the bone frame.
    pub shape_local_pose: Transform3,
    /// Positive solid density in kg/m³.
    pub density: f32,
    /// Contact material.
    pub material: RagdollMaterial3d,
    /// Inboard joint. Required on each child and forbidden on the root.
    pub joint: Option<RagdollJointDesc3d>,
}

impl RagdollBoneDesc3d {
    pub(crate) fn collider(&self) -> ShapeDesc3d {
        let mut collider = ShapeDesc3d::new(self.shape.clone());
        collider.local_transform = self.shape_local_pose;
        collider.density = self.density;
        collider.friction = self.material.friction;
        collider.restitution = self.material.restitution;
        collider
    }
}

/// Passive closed-loop joint between two bones, in addition to their tree joints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdditionalJointDesc3d {
    /// First bone index.
    pub bone_a: usize,
    /// Second bone index.
    pub bone_b: usize,
    /// Local pivots and orientations on the two bones.
    pub frame: JointFrame3d,
    /// Angular stops. A full sphere with free twist gives a ball joint.
    pub limits: RagdollJointLimits3d,
}

#[derive(Clone, Debug)]
struct Asset {
    bones: Vec<RagdollBoneDesc3d>,
    bind_poses: Vec<Transform3>,
    masses: Vec<MassProperties3d>,
    stabilized: bool,
    additional: Vec<AdditionalJointDesc3d>,
    disabled: Vec<(usize, usize)>,
}

/// Immutable, cheaply clonable skeleton and collider definition.
#[derive(Clone, Debug)]
pub struct RagdollAsset3d(Arc<Asset>);

impl RagdollAsset3d {
    /// Validates one parent-first tree and additional unordered pairs to ignore.
    ///
    /// Pivot origins must coincide within `10⁻⁴ m` at bind, and bind rotations must lie within
    /// the specified joint limits. Parent-child pairs are always suppressed, with no layer bits.
    pub fn new(
        mut bones: Vec<RagdollBoneDesc3d>,
        extra_disabled_pairs: &[(usize, usize)],
    ) -> Res<Self> {
        check(!bones.is_empty())?;
        let mut bind_poses = Vec::with_capacity(bones.len());
        let mut masses = Vec::with_capacity(bones.len());
        let mut disabled = Vec::new();
        for (index, bone) in bones.iter_mut().enumerate() {
            bone.bind_pose = transform(bone.bind_pose)?;
            bone.shape_local_pose = transform(bone.shape_local_pose)?;
            finite(
                bone.density.is_finite()
                    && bone.material.friction.is_finite()
                    && bone.material.restitution.is_finite(),
            )?;
            check(
                bone.density > 0.0
                    && bone.material.friction >= 0.0
                    && (0.0..=1.0).contains(&bone.material.restitution),
            )?;
            match bone.shape {
                Shape3d::Box(_)
                | Shape3d::Capsule(_)
                | Shape3d::Sphere(_)
                | Shape3d::ConvexHull(_) => (),
                _ if bone.shape.is_concave() => return Err(PhysicsError::ConcaveDynamicBody),
                _ => return Err(PhysicsError::InvalidParameter),
            }
            let mass = bone.shape.try_mass_properties(bone.density)?;
            let center = bone.shape_local_pose.transform_point(mass.center);
            let inertia =
                SymMat3::rotate_sym(Mat3::from_quat(bone.shape_local_pose.q), mass.inertia);
            let inverse = inertia.inverse_or_zero();
            let bounds = bone.shape.compute_aabb(bone.shape_local_pose);
            finite(center.is_finite() && bounds.min.is_finite() && bounds.max.is_finite())?;
            for i in [inertia, inverse] {
                finite(
                    [i.xx, i.yy, i.zz, i.xy, i.xz, i.yz]
                        .into_iter()
                        .all(f32::is_finite),
                )?;
                check(i.xx > 0.0 && i.yy > 0.0 && i.zz > 0.0)?;
            }
            masses.push(MassProperties3d {
                center,
                inertia,
                inv_inertia: inverse,
                ..mass
            });

            let bind = match (index, bone.parent, &mut bone.joint) {
                (0, None, None) => bone.bind_pose,
                (_, Some(parent), Some(joint)) if parent < index => {
                    joint.parent_frame = transform(joint.parent_frame)?;
                    joint.child_frame = transform(joint.child_frame)?;
                    joint.limits = joint.limits.validated()?;
                    joint.drive = joint.drive.validated()?;
                    let pivot = bone.bind_pose.transform_point(joint.child_frame.p);
                    let mismatch = pivot - joint.parent_frame.p;
                    finite(pivot.is_finite() && mismatch.is_finite())?;
                    check(mismatch.length() <= 1e-4)?;
                    let bind_q = joint.joint_rotation(bone.bind_pose.q);
                    let tilt_error =
                        crate::math::rotvec(bind_q * joint.limits.project(bind_q).conjugate());
                    check(tilt_error.length() <= 1e-4)?;
                    disabled.push((parent, index));
                    transform(bind_poses[parent] * bone.bind_pose)?
                }
                _ => return Err(PhysicsError::InvalidParameter),
            };
            bind_poses.push(bind);
        }
        for &(first, second) in extra_disabled_pairs {
            check(first < bones.len() && second < bones.len() && first != second)?;
            disabled.push((first.min(second), first.max(second)));
        }
        disabled.sort_unstable();
        disabled.dedup();
        Ok(Self(Arc::new(Asset {
            bones,
            bind_poses,
            masses,
            stabilized: false,
            additional: Vec::new(),
            disabled,
        })))
    }

    /// Bones in root-first topological order.
    pub fn bones(&self) -> &[RagdollBoneDesc3d] {
        &self.0.bones
    }

    /// Cumulative bind transforms in the skeleton's spawn frame.
    pub fn bind_poses(&self) -> &[Transform3] {
        &self.0.bind_poses
    }

    /// Sorted, deduplicated non-colliding pairs of bone indices.
    pub fn disabled_pairs(&self) -> &[(usize, usize)] {
        &self.0.disabled
    }

    /// Writes world-space bind poses, preserving the world's position precision.
    /// The output must have exactly one element per bone.
    pub fn write_bind_poses<P: WorldPos3>(
        &self,
        mut origin: BodyPose3d<P>,
        out: &mut [BodyPose3d<P>],
    ) -> Res {
        check(out.len() == self.bones().len())?;
        validate_position(origin.p)?;
        origin.q = rotation(origin.q)?;
        for (output, &bind) in out.iter_mut().zip(self.bind_poses()) {
            let pose = compose(origin, bind);
            validate_position(pose.p)?;
            *output = pose;
        }
        Ok(())
    }

    /// Central mass properties in bone-local coordinates, including any explicit stabilization.
    pub fn mass_properties(&self) -> &[MassProperties3d] {
        &self.0.masses
    }

    /// Whether to override shape-derived mass whenever a dynamic limb is enabled.
    pub fn is_stabilized(&self) -> bool {
        self.0.stabilized
    }

    /// Compile touching pairs and gaps up to the given distance in metres into the exclusion list.
    pub fn with_auto_disabled_overlaps(&self, min_separation: f32) -> Res<Self> {
        use baryx_3d::SimdMode::Scalar4;
        finite(min_separation.is_finite())?;
        check(min_separation >= 0.)?;
        let mut asset = (*self.0).clone();
        let bones = self.bones();
        let poses: Vec<_> = bones
            .iter()
            .zip(self.bind_poses())
            .map(|(b, &p)| transform(p * b.shape_local_pose))
            .collect::<Res<_>>()?;
        for (i, a) in bones.iter().enumerate() {
            for (j, b) in bones.iter().enumerate().skip(i + 1) {
                if self.disabled_pairs().binary_search(&(i, j)).is_ok() {
                    continue;
                }
                let hit = if min_separation == 0. {
                    overlap_shape_3d(&a.shape, poses[i], &b.shape, poses[j], Scalar4)
                } else {
                    collide_shape_3d(
                        &a.shape,
                        poses[i],
                        &b.shape,
                        poses[j],
                        min_separation,
                        Scalar4,
                    )
                    .point_count
                        != 0
                };
                if hit {
                    asset.disabled.push((i, j));
                }
            }
        }
        asset.disabled.sort_unstable();
        Ok(Self(Arc::new(asset)))
    }

    /// Append passive loop constraints. Pivot origins must agree at bind just like tree joints.
    pub fn with_additional_joints(&self, joints: &[AdditionalJointDesc3d]) -> Res<Self> {
        let mut asset = (*self.0).clone();
        for mut desc in joints.iter().copied() {
            let (i, j) = (desc.bone_a, desc.bone_b);
            check(i != j && i < asset.bones.len() && j < asset.bones.len())?;
            let f = &mut desc.frame;
            f.local_rot_a = rotation(f.local_rot_a)?;
            f.local_rot_b = rotation(f.local_rot_b)?;
            let a = transform(
                asset.bind_poses[i]
                    * Transform3 {
                        p: f.local_anchor_a,
                        q: f.local_rot_a,
                    },
            )?;
            let b = transform(
                asset.bind_poses[j]
                    * Transform3 {
                        p: f.local_anchor_b,
                        q: f.local_rot_b,
                    },
            )?;
            desc.limits = desc.limits.validated()?;
            let q = a.q.inv_mul(b.q);
            check(
                (a.p - b.p).length() <= 1e-4
                    && crate::math::rotvec(q * desc.limits.project(q).conjugate()).length() <= 1e-4,
            )?;
            asset.additional.push(desc);
        }
        Ok(Self(Arc::new(asset)))
    }

    /// Loop constraints in creation order, following the tree joints in each slot.
    pub fn additional_joints(&self) -> &[AdditionalJointDesc3d] {
        &self.0.additional
    }

    /// Compose parent-local samples with a spawn frame, retaining position precision.
    /// Use an identity rotation and the readback origin to invert local pose readback.
    pub fn local_to_world_poses<P: WorldPos3>(
        &self,
        mut root: BodyPose3d<P>,
        local: &[Transform3],
        out: &mut [BodyPose3d<P>],
    ) -> Res {
        check(local.len() == self.bones().len() && out.len() == local.len())?;
        validate_position(root.p)?;
        root.q = rotation(root.q)?;
        for (i, bone) in self.bones().iter().enumerate() {
            let pose = compose(
                bone.parent.map_or(root, |parent| out[parent]),
                transform(local[i])?,
            );
            validate_position(pose.p)?;
            out[i] = pose;
        }
        Ok(())
    }
}

mod stabilize;
pub use stabilize::StabilizeParams;
