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
    /// Passive torque limit per inactive motor channel, in N m. Use zero to disable.
    pub max_friction_torque: f32,
    /// Per-joint ceilings for the requested active-drive gains and torque.
    pub drive: RagdollDrive3d,
}

impl Default for RagdollJointDesc3d {
    /// Free rotation at coincident local origins, without a motor or passive friction.
    fn default() -> Self {
        Self {
            parent_frame: Transform3::IDENTITY,
            child_frame: Transform3::IDENTITY,
            limits: RagdollJointLimits3d::SwingTwist {
                swing: PI,
                twist: (-PI, PI),
            },
            drive: RagdollDrive3d::default(),
            max_friction_torque: 0.,
        }
    }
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
    /// Passive torque limit per inactive motor channel, in N m. Use zero to disable.
    pub max_friction_torque: f32,
}

impl Default for AdditionalJointDesc3d {
    /// Frictionless ball joint between the first two bones at their local origins.
    fn default() -> Self {
        Self {
            bone_a: 0,
            bone_b: 1,
            frame: JointFrame3d::default(),
            limits: RagdollJointDesc3d::default().limits,
            max_friction_torque: 0.,
        }
    }
}

#[derive(Clone, Debug)]
struct Asset {
    bones: Vec<RagdollBoneDesc3d>,
    bind_poses: Vec<Transform3>,
    masses: Vec<MassProperties3d>,
    depths: Vec<u32>,
    priorities: Vec<u32>,
    creation_order: Vec<usize>,
    additional_creation_order: Vec<usize>,
    prioritized: bool,
    stabilized: bool,
    additional: Vec<AdditionalJointDesc3d>,
    disabled: Vec<(usize, usize)>,
    table: baryx_core::GroupFilterTable,
}

/// Immutable, cheaply clonable skeleton and collider definition.
#[derive(Clone, Debug)]
pub struct RagdollAsset3d(Arc<Asset>);

fn validated_torque(value: f32) -> Res<f32> {
    finite(value.is_finite())?;
    check(value >= 0.)?;
    Ok(flush_subnormal_f32(value))
}

impl RagdollAsset3d {
    /// Assign passive torque in proportion to the tree joints' drive ceilings.
    /// The strongest joint receives the full base torque. If all drives are disabled,
    /// all joints receive the base torque. Loop constraints keep their own caps.
    pub fn with_passive_joint_friction(mut self, base_torque: f32) -> Res<Self> {
        let base = validated_torque(base_torque)?;
        let joints = self.0.bones.iter().filter_map(|b| b.joint);
        let peak = joints.map(|j| j.drive.max_torque).fold(0., max_f32);
        for j in Arc::make_mut(&mut self.0)
            .bones
            .iter_mut()
            .filter_map(|b| b.joint.as_mut())
        {
            let scaled = if peak > 0. {
                (f64::from(base) * f64::from(j.drive.max_torque) / f64::from(peak)) as f32
            } else {
                base
            };
            j.max_friction_torque = flush_subnormal_f32(scaled);
        }
        Ok(self)
    }

    /// Validates one parent-first tree and additional unordered pairs to ignore.
    ///
    /// The symmetric collision table supports up to u16::MAX bones.
    /// Pivot origins must coincide within `10⁻⁴ m` at bind, and bind rotations must lie within
    /// the specified joint limits. Parent-child pairs are always suppressed, with no layer bits.
    pub fn new(
        mut bones: Vec<RagdollBoneDesc3d>,
        extra_disabled_pairs: &[(usize, usize)],
    ) -> Res<Self> {
        check(!bones.is_empty())?;
        let count = u16::try_from(bones.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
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
                    joint.max_friction_torque = validated_torque(joint.max_friction_torque)?;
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
        let mut table = baryx_core::GroupFilterTable::try_new(count)?;
        for &(a, b) in &disabled {
            table.disable_collision(a as u32, b as u32);
        }
        let depths = compute_bone_depths(&bones);
        let priorities = compute_constraint_priorities(&bones, 0)?;
        let creation_order = (1..bones.len()).collect();
        Ok(Self(Arc::new(Asset {
            bones,
            bind_poses,
            masses,
            depths,
            priorities,
            creation_order,
            additional_creation_order: Vec::new(),
            prioritized: false,
            stabilized: false,
            additional: Vec::new(),
            table,
            disabled,
        })))
    }

    /// Computes Jolt-style topological constraint priorities starting from `base_priority`
    /// at the leaves and incrementing toward the root, ordering constraint creation and
    /// solver submission root-to-leaf so shoulder, hip, and spine joints get highest stability.
    pub fn calculate_constraint_priorities(&self, base_priority: u32) -> Res<Self> {
        let mut asset = (*self.0).clone();
        asset.priorities = compute_constraint_priorities(&asset.bones, base_priority)?;
        let mut order: Vec<usize> = (1..asset.bones.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            asset.priorities[b]
                .cmp(&asset.priorities[a])
                .then_with(|| asset.depths[a].cmp(&asset.depths[b]))
                .then_with(|| a.cmp(&b))
        });
        asset.creation_order = order;
        asset.prioritized = true;
        asset.additional_creation_order = compute_additional_creation_order(
            &asset.additional,
            &asset.priorities,
            asset.prioritized,
        );
        Ok(Self(Arc::new(asset)))
    }

    /// Whether explicit topological constraint priorities have been enabled via
    /// [`Self::calculate_constraint_priorities`].
    pub fn has_constraint_priorities(&self) -> bool {
        self.0.prioritized
    }

    /// Topological depth from the root bone (`0` for root, `parent_depth + 1` for children).
    pub fn bone_depths(&self) -> &[u32] {
        &self.0.depths
    }

    /// Per-bone constraint priorities (highest at root, lowest at leaves).
    pub fn constraint_priorities(&self) -> &[u32] {
        &self.0.priorities
    }

    /// Child bone indices (`1..bones().len()`) in constraint creation / solver submission order.
    pub fn constraint_creation_order(&self) -> &[usize] {
        &self.0.creation_order
    }

    pub(crate) fn additional_joint_creation_order(&self) -> &[usize] {
        &self.0.additional_creation_order
    }

    /// Returns `true` if `bone` is `ancestor` or lies strictly inside `ancestor`'s subtree.
    pub(crate) fn is_in_subtree(&self, bone: usize, ancestor: usize) -> bool {
        let mut cursor = bone;
        loop {
            if cursor == ancestor {
                return true;
            }
            let Some(parent) = self.0.bones[cursor].parent else {
                return false;
            };
            if parent < ancestor {
                return false;
            }
            cursor = parent;
        }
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

    pub(crate) fn collision_table(&self) -> &baryx_core::GroupFilterTable {
        &self.0.table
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
        self.disable_parent_child_collisions_with_separation(None, min_separation)
    }

    /// Automatically disables collisions between all parent-child pairs and any bone pairs
    /// whose colliders overlap or lie closer than `min_separation` metres in `poses`
    /// (defaulting to the skeleton's bind poses when `poses` is `None`).
    ///
    /// Matches Jolt's `RagdollSettings::DisableParentChildCollisions(inJointMatrices, inMinSeparationDistance)`.
    pub fn disable_parent_child_collisions_with_separation(
        &self,
        poses: Option<&[Transform3]>,
        min_separation: f32,
    ) -> Res<Self> {
        use baryx_3d::SimdMode::Scalar4;
        finite(min_separation.is_finite())?;
        check(min_separation >= 0.)?;
        let bones = self.bones();
        if let Some(custom) = poses {
            check(custom.len() == bones.len())?;
        }
        let mut asset = (*self.0).clone();
        let ref_poses = poses.unwrap_or_else(|| self.bind_poses());
        let collider_poses: Vec<_> = bones
            .iter()
            .zip(ref_poses)
            .map(|(b, &p)| transform(transform(p)? * b.shape_local_pose))
            .collect::<Res<_>>()?;
        for (i, a) in bones.iter().enumerate() {
            for (j, b) in bones.iter().enumerate().skip(i + 1) {
                if !asset.table.can_collide(1, i as u32, 1, j as u32) {
                    continue;
                }
                let hit = overlap_shape_3d(
                    &a.shape,
                    collider_poses[i],
                    &b.shape,
                    collider_poses[j],
                    Scalar4,
                ) || (min_separation > 0.
                    && collide_shape_3d(
                        &a.shape,
                        collider_poses[i],
                        &b.shape,
                        collider_poses[j],
                        min_separation,
                        Scalar4,
                    )
                    .point_count
                        != 0);
                if hit {
                    asset.disabled.push((i, j));
                    asset.table.disable_collision(i as u32, j as u32);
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
            desc.max_friction_torque = validated_torque(desc.max_friction_torque)?;
            let q = a.q.inv_mul(b.q);
            check(
                (a.p - b.p).length() <= 1e-4
                    && crate::math::rotvec(q * desc.limits.project(q).conjugate()).length() <= 1e-4,
            )?;
            asset.additional.push(desc);
        }
        asset.additional_creation_order = compute_additional_creation_order(
            &asset.additional,
            &asset.priorities,
            asset.prioritized,
        );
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

fn compute_additional_creation_order(
    additional: &[AdditionalJointDesc3d],
    priorities: &[u32],
    prioritized: bool,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..additional.len()).collect();
    if prioritized {
        order.sort_unstable_by(|&a, &b| {
            let ja = additional[a];
            let jb = additional[b];
            let pa = priorities[ja.bone_a].min(priorities[ja.bone_b]);
            let pb = priorities[jb.bone_a].min(priorities[jb.bone_b]);
            pb.cmp(&pa).then_with(|| a.cmp(&b))
        });
    }
    order
}

fn compute_bone_depths(bones: &[RagdollBoneDesc3d]) -> Vec<u32> {
    let mut depths = alloc::vec![0u32; bones.len()];
    for (i, bone) in bones.iter().enumerate() {
        if let Some(parent) = bone.parent {
            depths[i] = depths[parent].saturating_add(1);
        }
    }
    depths
}

fn compute_constraint_priorities(bones: &[RagdollBoneDesc3d], base_priority: u32) -> Res<Vec<u32>> {
    check(base_priority.checked_add(bones.len() as u32).is_some())?;
    let mut priorities = alloc::vec![base_priority; bones.len()];
    for i in (0..bones.len()).rev() {
        let mut cur = base_priority;
        let mut j = i;
        loop {
            if cur > priorities[j] {
                priorities[j] = cur;
            }
            cur = cur.checked_add(1).ok_or(PhysicsError::InvalidParameter)?;
            let Some(parent) = bones[j].parent else {
                break;
            };
            j = parent;
        }
    }
    Ok(priorities)
}

mod stabilize;
pub use stabilize::StabilizeParams;

#[cfg(test)]
mod passive_friction_scale_tests {
    use super::*;

    #[test]
    fn passive_friction_f64_scaling_avoids_f32_underflow() {
        let mut bones = RagdollAsset3d::humanoid_preset().unwrap().bones().to_vec();
        let mut seen = 0;
        for b in &mut bones {
            if let Some(j) = b.joint.as_mut() {
                if seen == 0 {
                    j.drive.max_torque = 1.0e30;
                } else {
                    j.drive.max_torque = 1.0e-18;
                }
                seen += 1;
            }
        }
        assert!(seen >= 2);
        let asset = RagdollAsset3d::new(bones, &[])
            .unwrap()
            .with_passive_joint_friction(1.0e30)
            .unwrap();
        let mut weakest = None;
        let mut strongest = None;
        for b in asset.bones() {
            if let Some(j) = b.joint {
                if j.drive.max_torque > 1.0 {
                    strongest = Some(j.max_friction_torque);
                } else {
                    weakest = Some(j.max_friction_torque);
                }
            }
        }
        assert_eq!(strongest, Some(1.0e30));
        assert_eq!(
            weakest,
            Some(1.0e-18),
            "extreme torque ratio must not underflow to zero in f32 intermediate division"
        );
    }
}
