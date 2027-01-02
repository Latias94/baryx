//! Scalar Featherstone ABA and the ADR-0013 contact channel.
//!
//! Link frames sit at the inboard joint, parallel to the principal axes.
//! The recursion uses angular-first local vectors. Contact inputs and outputs
//! are in world space. Each ABA pass takes linear work. Saturated drives and active stops may require additional passes.
//! All links in one tree share a single solver owner.
use alloc::{sync::Arc, vec, vec::Vec};
use baryx_foundation::{error::PhysicsError, math::*};
use core::f32::consts::PI;

mod aba;
mod ik;
mod impulse;
mod response;
pub(crate) use response::{PreparedResponse, ResponseMode};
mod kinematics;
mod limits;
mod spatial;
mod sweep;
pub(crate) use sweep::ArticulationSweep;
mod state;
#[cfg(test)]
mod tests;
mod types;

use ArticulationJoint::*;
pub use impulse::ArticulationResponseScratch;
use kinematics::*;
use kinematics::{exp, log};
pub(crate) use kinematics::{init_soft_twist_branch, verify_soft_twist_branch_matches};
use limits::*;
pub(crate) use spatial::link_min_inertia_at_com;
use spatial::*;
pub use spatial::{LinkBody, SpatialMat6, SpatialVec6};
pub use state::ArticulationPredictScratch;
pub use types::{
    ArticulationJoint, ArticulationJointDynamics, ArticulationSoftLimit, Base, Drive, IkResult3d,
    IkSettings3d, IkTarget3d, JointState,
};
use types::{CachedAbLink, LimitSolverScratch};
pub(crate) use types::{EmptyLinks, Link, State};

/// Dense, parent-before-child tree. State and scratch capacity grow only on insertion.
/// Mutations build a candidate state and commit only after successful validation.
pub struct ArticulationTree {
    // Only populated on reusable single-tree world snapshot buffers.
    pub(crate) saved_world_state: Option<(DVec3, bool)>,
    pub(crate) links: Arc<Vec<Link>>,
    pub(crate) states: Vec<State>,
    pub(crate) drives: Vec<Option<Drive>>,
    pub(crate) wrenches: Vec<SpatialVec6>,
    next: Vec<State>,
    work: Vec<Work>,
    ab_cache: Vec<CachedAbLink>,
    ab_cache_valid: bool,
    has_midpoint: bool,
    limit_rows: Vec<LimitRow>,
    limit_scratch: LimitSolverScratch,
    targets: Vec<Option<Drive>>,
    checkpoint: Vec<State>,
    pub(crate) soft_limits: Vec<ArticulationSoftLimit>,
    pub(crate) gravity_compensation: f32,
    pub(crate) feedforward_tau: Vec<Vec3>,
    pub(crate) soft_twist_branch: Vec<Option<f32>>,
    next_soft_twist_branch: Vec<Option<f32>>,
    checkpoint_soft_twist_branch: Vec<Option<f32>>,
    rnea_a: Vec<Six>,
    pub(crate) rnea_f: Vec<Six>,
    ik_chain: Vec<usize>,
    ik_jac: Vec<Six>,
    ik_delta: Vec<f64>,
    pub(crate) max_mass: f64,
    pub(crate) min_mass_moment: f64,
    pub(crate) self_collision: bool,
    pub(crate) disabled_pairs: Vec<(usize, usize)>,
}
impl ArticulationTree {
    // Reinitialize per-step scratch buffers only after all wire records have been checked.
    // Preserves persistent fields (`soft_limits`, `gravity_compensation`,
    // `feedforward_tau`, `soft_twist_branch`) already populated by `read_tree`.
    pub(crate) fn reset_binary_scratch(&mut self) {
        let n = self.states.len();
        self.next.clone_from(&self.states);
        self.checkpoint.clone_from(&self.states);
        self.work.resize_with(n, Work::default);
        self.ab_cache.resize_with(n, CachedAbLink::default);
        self.ab_cache_valid = false;
        self.has_midpoint = false;
        self.limit_rows.clear();
        self.limit_rows.reserve(n.saturating_sub(1) * 5);
        self.limit_scratch.reserve_for(&self.links);
        self.targets.resize(n.saturating_sub(1), None);
        if self.drives.len() != n {
            self.drives.resize(n, None);
        }
        if self.wrenches.len() != n {
            self.wrenches.resize(n, SpatialVec6::default());
        }
        if self.soft_limits.len() != n {
            self.soft_limits.resize(n, ArticulationSoftLimit::HARD);
        }
        if self.feedforward_tau.len() != n {
            self.feedforward_tau.resize(n, Vec3::ZERO);
        }
        if self.soft_twist_branch.len() != n {
            self.soft_twist_branch.resize(n, None);
        }
        self.next_soft_twist_branch
            .clone_from(&self.soft_twist_branch);
        self.checkpoint_soft_twist_branch
            .clone_from(&self.soft_twist_branch);
        self.rnea_a.resize(n, ZERO);
        self.rnea_f.resize(n, ZERO);
        self.ik_chain.clear();
        self.ik_chain.reserve(n);
        let dofs = self.dof_count();
        self.ik_jac.clear();
        self.ik_jac.reserve(dofs);
        self.ik_delta.clear();
        self.ik_delta.reserve(dofs);
    }
    pub(crate) fn release_checkpoint_links(&mut self, empty: &EmptyLinks) {
        self.links.clone_from(&empty.0);
    }
    /// Creates a tree at rest. The base always has index zero.
    pub fn new(base: Base, world: Transform3) -> Checked<Self> {
        let mut root = Link::default();
        if let Base::Floating(body) = base {
            let (inertia, _) = body.matrix_and_min_inertia()?;
            inertia.inverse(6)?;
            root.inertia = inertia;
            root.com = vector(body.com)?;
            root.n = 6;
            root.min_com_inertia = link_min_inertia_at_com(&root)?;
            for (i, row) in root.st.0.iter_mut().enumerate() {
                row[i] = 1.;
            }
        }
        let state = State {
            world: pose(world)?,
            ..State::default()
        };
        let root_dofs = root.n;
        Ok(Self {
            saved_world_state: None,
            links: Arc::new(vec![root]),
            states: vec![state],
            drives: vec![None],
            wrenches: vec![SpatialVec6::default()],
            next: vec![state],
            work: vec![Work::default()],
            ab_cache: vec![CachedAbLink::default()],
            ab_cache_valid: false,
            has_midpoint: false,
            limit_rows: Vec::new(),
            limit_scratch: LimitSolverScratch::default(),
            targets: Vec::new(),
            checkpoint: vec![state],
            soft_limits: vec![ArticulationSoftLimit::HARD],
            gravity_compensation: 0.,
            feedforward_tau: vec![Vec3::ZERO],
            soft_twist_branch: vec![None],
            next_soft_twist_branch: vec![None],
            checkpoint_soft_twist_branch: vec![None],
            rnea_a: vec![ZERO],
            rnea_f: vec![ZERO],
            ik_chain: Vec::with_capacity(1),
            ik_jac: Vec::with_capacity(root_dofs),
            ik_delta: Vec::with_capacity(root_dofs),
            max_mass: 0.,
            min_mass_moment: f64::MAX,
            self_collision: false,
            disabled_pairs: Vec::new(),
        })
    }
    /// Appends a child with zero armature, passive damping, and joint friction.
    /// Rest maps the joint's zero frame into parent coordinates.
    pub fn add_link(
        &mut self,
        parent: usize,
        rest: Transform3,
        body: LinkBody,
        joint: ArticulationJoint,
        initial: JointState,
    ) -> Checked<usize> {
        self.add_link_with_dynamics(
            parent,
            rest,
            body,
            joint,
            initial,
            ArticulationJointDynamics::default(),
        )
    }
    /// Appends a child with explicit joint armature, passive damping, and Coulomb friction.
    pub fn add_link_with_dynamics(
        &mut self,
        parent: usize,
        rest: Transform3,
        body: LinkBody,
        mut joint: ArticulationJoint,
        mut initial: JointState,
        dynamics: ArticulationJointDynamics,
    ) -> Checked<usize> {
        let parent_state = *self.get(parent)?;
        let dynamics = dynamics.validated()?;
        if matches!(joint, Fixed)
            && (dynamics.armature != 0. || dynamics.damping != 0. || dynamics.friction != 0.)
        {
            return Err(INVALID);
        }
        if let Revolute { axis, .. } | Prismatic { axis, .. } = &mut joint {
            *axis = vector(*axis)?.normalize_or_zero().flush_subnormal();
        }
        joint.validate(&mut initial)?;
        let initial_drive = joint.drive();
        if let Some(slot) = joint.drive_mut() {
            *slot = None;
        }
        let (inertia, min_i) = body.matrix_and_min_inertia()?;
        let mut link = Link {
            parent,
            rest: pose(rest)?,
            joint,
            inertia,
            com: vector(body.com)?,
            armature: dynamics.armature,
            damping: dynamics.damping,
            friction: dynamics.friction,
            ..Link::default()
        };
        link.min_com_inertia = link_min_inertia_at_com(&link)?;
        link.configure_motion();
        let mut state = State {
            joint: initial,
            ..State::default()
        };
        state.refresh(&link, parent_state)?;
        let i = self.links.len();
        let added_dofs = link.n;
        Arc::make_mut(&mut self.links).push(link);
        self.states.push(state);
        self.drives.push(initial_drive);
        self.wrenches.push(SpatialVec6::default());
        self.next.push(state);
        self.work.push(Work::default());
        self.ab_cache.push(CachedAbLink::default());
        self.ab_cache_valid = false;
        self.limit_rows.clear();
        self.limit_rows.reserve(i * 5);
        self.limit_scratch.reserve_for(&self.links);
        self.targets.push(None);
        self.checkpoint.push(state);
        self.soft_limits.push(ArticulationSoftLimit::HARD);
        self.feedforward_tau.push(Vec3::ZERO);
        self.soft_twist_branch.push(None);
        self.next_soft_twist_branch.push(None);
        self.checkpoint_soft_twist_branch.push(None);
        self.rnea_a.push(ZERO);
        self.rnea_f.push(ZERO);
        self.ik_chain.reserve(1);
        self.ik_jac.reserve(added_dofs);
        self.ik_delta.reserve(added_dofs);
        let m = body.mass as f64;
        self.max_mass = max_f64(self.max_mass, m);
        let eff_min_i = if matches!(joint, Revolute { .. } | Spherical { .. }) {
            min_i + dynamics.armature as f64
        } else {
            min_i
        };
        self.min_mass_moment = min_f64(self.min_mass_moment, m * eff_min_i);
        Ok(i)
    }
    /// Returns the passive joint dynamics (armature, damping, friction) of a child link.
    pub fn joint_dynamics(&self, link: usize) -> Checked<ArticulationJointDynamics> {
        if link == 0 {
            return Err(INVALID);
        }
        let l = self.links.get(link).ok_or(PhysicsError::InvalidHandle)?;
        Ok(ArticulationJointDynamics {
            armature: l.armature,
            damping: l.damping,
            friction: l.friction,
        })
    }
    /// Updates passive joint armature, viscous damping, and Coulomb friction on a child link.
    pub fn set_joint_dynamics(
        &mut self,
        link: usize,
        dynamics: ArticulationJointDynamics,
    ) -> Checked<()> {
        if link == 0 {
            return Err(INVALID);
        }
        let dynamics = dynamics.validated()?;
        let cur = self.links.get(link).ok_or(PhysicsError::InvalidHandle)?;
        if matches!(cur.joint, Fixed)
            && (dynamics.armature != 0. || dynamics.damping != 0. || dynamics.friction != 0.)
        {
            return Err(INVALID);
        }
        let l = &mut Arc::make_mut(&mut self.links)[link];
        l.armature = dynamics.armature;
        l.damping = dynamics.damping;
        l.friction = dynamics.friction;
        self.ab_cache_valid = false;
        self.recompute_mass_bounds()
    }
    pub(crate) fn recompute_mass_bounds(&mut self) -> Checked<()> {
        let mut max_mass = 0.0f64;
        let mut min_mass_moment = f64::MAX;
        for l in self.links.iter().skip(1) {
            let m = l.inertia.0[3][3];
            let min_i = l.min_com_inertia;
            let eff_min_i = if matches!(l.joint, Revolute { .. } | Spherical { .. }) {
                min_i + l.armature as f64
            } else {
                min_i
            };
            max_mass = max_f64(max_mass, m);
            min_mass_moment = min_f64(min_mass_moment, m * eff_min_i);
        }
        self.max_mass = max_mass;
        self.min_mass_moment = min_mass_moment;
        Ok(())
    }
    /// Returns whether intra-tree self-collision between non-adjacent links is enabled.
    pub fn self_collision(&self) -> bool {
        self.self_collision
    }
    /// Enables or disables intra-tree self-collision between non-adjacent links.
    pub fn set_self_collision(&mut self, enabled: bool) {
        self.self_collision = enabled;
    }
    /// Suppresses intra-tree self-collision between two link indices.
    pub fn disable_self_collision_pair(&mut self, a: usize, b: usize) -> Checked<()> {
        if a >= self.links.len() || b >= self.links.len() || a == b {
            return Err(INVALID);
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        if let Err(pos) = self.disabled_pairs.binary_search(&pair) {
            self.disabled_pairs.insert(pos, pair);
        }
        Ok(())
    }
    /// Re-enables intra-tree self-collision between two non-adjacent links.
    pub fn enable_self_collision_pair(&mut self, a: usize, b: usize) -> Checked<()> {
        if a >= self.links.len() || b >= self.links.len() || a == b {
            return Err(INVALID);
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        if let Ok(pos) = self.disabled_pairs.binary_search(&pair) {
            self.disabled_pairs.remove(pos);
        }
        Ok(())
    }
    /// Returns whether intra-tree contacts between links `a` and `b` are permitted.
    pub fn is_self_collision_allowed(&self, a: usize, b: usize) -> bool {
        if !self.self_collision || a == b || a >= self.links.len() || b >= self.links.len() {
            return false;
        }
        if (a > 0 && self.links[a].parent == b) || (b > 0 && self.links[b].parent == a) {
            return false;
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        self.disabled_pairs.binary_search(&pair).is_err()
    }
    fn get(&self, i: usize) -> Checked<&State> {
        self.states.get(i).ok_or(PhysicsError::InvalidHandle)
    }
    /// World pose at the inboard joint (or the base frame).
    pub fn link_world_pose(&self, link: usize) -> Checked<Transform3> {
        Ok(self.get(link)?.world)
    }
    /// World angular velocity and world linear velocity at the frame origin.
    pub fn link_velocity(&self, link: usize) -> Checked<SpatialVec6> {
        let s = self.get(link)?;
        s.v.rotate(s.world.q).checked()
    }
    /// World velocity of a material point on a link.
    pub fn link_velocity_at_point(&self, link: usize, world_point: Vec3) -> Checked<Vec3> {
        let s = self.get(link)?;
        s.point_velocity(vector(world_point)?, s.v)
    }
    /// Returns the reduced coordinates of a child joint.
    pub fn joint_state(&self, link: usize) -> Checked<JointState> {
        if link == 0 {
            return Err(INVALID);
        }
        Ok(self.get(link)?.joint)
    }
    /// Sets a persistent world-space force and moment about the moving link origin.
    pub fn set_external_wrench(&mut self, link: usize, wrench: SpatialVec6) -> Checked<()> {
        let cur = self
            .wrenches
            .get_mut(link)
            .ok_or(PhysicsError::InvalidHandle)?;
        *cur = wrench.checked()?;
        Ok(())
    }
}
