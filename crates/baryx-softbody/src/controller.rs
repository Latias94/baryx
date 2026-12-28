use crate::{
    ClothProxySkinning3d, HairGridConfig3d, LocalCollider3d, LocalColliderShape3d,
    LocalSpaceConfig3d, PlasticityConfig3d, RenderStrandBinding3d, Result, SoftBodyAsset3d,
    SoftBodyLod3d, TearMode, WindZone3d,
    coupling::{SoftBodyContactListener, SoftBodyManifold3d},
    finite,
    hair::rod_world_influence,
    local_collider::{DEFAULT_MAX_LOCAL_COLLIDERS, LocalColliderState},
    require,
    rollback::FrameView,
    solver::Solver,
    state::{Frame, Pin, effective_split_capacity, flush_quat, is_bit_set, mark_edge_torn},
    tearing::{base_vertex, is_dyn_edge_torn, split_vertex_at_edge},
    wind::DEFAULT_MAX_WIND_ZONES,
};
use alloc::{vec, vec::Vec};
use baryx_3d::{
    Aabb3, BodyId, BodyPose3d, BuoyancySurface3d, CollisionFilter, CoreCheckpoint3d, DVec3,
    ExplosionDesc3d, InlineScheduler, PhysicsAreaSystem3d, Quat, QueryView3d, SensorMode, Shape3d,
    ShapeDesc3d, Sphere3d, TaskScheduler, Transform3, Vec3, World3dCore, WorldPos3,
    sample_submerged_shapes,
};
use baryx_foundation::{
    fp_guard::DeterministicFpGuard,
    hash::CanonicalHasher,
    math::{clamp_f32, flush_subnormal_f32},
};

use baryx_core::RollbackParticipant;
use core::cell::RefCell;

/// Index convention for skin targets and normals. Legacy methods prefer rows on ties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkinTargetLayout3d {
    /// One entry per base vertex in mesh order.
    VertexOrder,
    /// One entry per skinned constraint in authored row order.
    ConstraintOrder,
}

/// Result of casting a ray against a soft body's surface triangles (`asset.faces()`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyRayHit3d<P = Vec3> {
    /// Ray parameter along the ray direction (`0.0 <= t <= max_t`).
    pub t: f32,
    /// World-space hit position.
    pub point: P,
    /// Unit surface normal opposing the incoming ray direction.
    pub normal: Vec3,
    /// Index into [`SoftBodyAsset3d::faces`].
    pub face_index: usize,
    /// Barycentric weights `[u, v, w]` corresponding to the three face vertices.
    pub barycentric: [f32; 3],
    /// True if the ray struck the reverse side of the triangle.
    pub back_face: bool,
}

/// A distance constraint broken by excess strain during a simulation tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyTearEvent {
    /// Permanent index into the asset's distance constraints (or split edge index).
    pub edge_index: usize,
    /// Endpoints in asset/active order.
    pub vertices: [usize; 2],
    /// Fractional extension (length divided by rest length minus one) at failure.
    pub strain: f32,
}

/// Fixed simulation settings included in the rollback fingerprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyConfig3d {
    /// XPBD substeps per host tick, 1 through 1024.
    pub substeps: u32,
    /// Constraint sweeps per substep, 1 through 1024.
    pub iterations: u32,
    /// Break edges stretched beyond this fractional extension. Zero disables automatic tearing.
    pub max_edge_strain: f32,
    /// Nonnegative velocity damping rate in inverse seconds.
    pub damping: f32,
    /// Coulomb sliding coefficient (combined geometrically with rigid shape friction).
    pub friction: f32,
    /// Fraction of incoming speed returned on impact, in `[0, 1]` (combined via `max` with rigid restitution).
    pub restitution: f32,
    /// Nonnegative normal compliance in metres per newton.
    pub contact_compliance: f32,
    /// Additional skin in metres around every collision sphere.
    pub collision_margin: f32,
    /// Single-sided surface triangle back-face recovery thickness in metres (default `0.1`).
    pub triangle_thickness: f32,
    /// Maximum distinct shape contacts per particle per substep, 1 through 5.
    pub max_rigid_contacts_per_particle: usize,
    /// Bilateral layer/mask filter for rigid-body broadphase and narrowphase collision.
    pub collision_filter: CollisionFilter,
    /// Maximum rigid surface speed (m/s) used to pad moving-body BVH queries.
    /// Defaults to the host bullet limit. Include angular tip speed and scripted
    /// kinematic travel when setting a larger bound for a scene.
    pub rigid_sweep_speed: f32,
    /// Enables particle contacts, face CCD, and rigid attachments.
    pub enable_rigid_coupling: bool,
    /// Enables spatial-hash sphere separation excluding 1-ring topological neighbors.
    pub enable_self_collision: bool,
    /// Multiplier applied to host gravity.
    pub gravity_scale: f32,
    /// Maximum allowed particle speed in metres per second (default `500.0`).
    pub max_linear_velocity: f32,
    /// Dimensionless aerodynamic drag coefficient for surface faces (default `1.0`).
    pub aerodynamic_drag: f32,
    /// Dimensionless aerodynamic lift coefficient for surface faces (default `0.5`).
    pub aerodynamic_lift: f32,
    /// Ambient fluid/air density in kg/m^3 for aerodynamic forces (default `1.225`).
    pub air_density: f32,
    /// Closed-surface ideal-gas internal pressure coefficient `nRT` (default `0.0`, disabled).
    /// Tearing any surface face vents the gas completely.
    pub pressure: f32,
    /// Automatically shifts the soft body's local origin when bounds drift past 8 m to keep f32 precision.
    pub auto_recenter_origin: bool,
    /// Allows the soft body to sleep when all movable vertices remain below `sleep_velocity_threshold`.
    pub allow_sleeping: bool,
    /// Linear speed threshold in m/s below which sleep timer accumulates (default `0.02`).
    pub sleep_velocity_threshold: f32,
    /// Continuous quiet duration in seconds required to enter sleep (default `0.5`).
    pub sleep_time_threshold: f32,
    /// Local-space character reference frame inertia scaling and velocity caps.
    pub local_space: LocalSpaceConfig3d,
    /// Fixed-size deterministic 3D Eulerian hair velocity/density clumping grid settings.
    pub hair_grid: HairGridConfig3d,
    /// Permanent edge/bend plastic flow settings (default disabled).
    pub plasticity: PlasticityConfig3d,
    /// Tearing topology strategy (`Bitset` default or `VertexSplit`).
    pub tear_mode: TearMode,
    /// Preallocated spare vertex slot capacity for `TearMode::VertexSplit` (`0` uses asset setting).
    pub max_split_vertices: usize,
    /// Preallocated capacity for lightweight character local proxy colliders (default `64`).
    pub max_local_colliders: usize,
    /// Preallocated capacity for local wind zones (default `16`).
    pub max_wind_zones: usize,
    /// Enables vertex-vs-triangle surface separation alongside spatial-hash sphere self-collision
    /// (automatically active for multilayer cloth assets even when `false`).
    pub enable_surface_self_collision: bool,
}

impl Default for SoftBodyConfig3d {
    fn default() -> Self {
        Self {
            substeps: 4,
            iterations: 2,
            max_edge_strain: 0.0,
            damping: 0.5,
            friction: 0.4,
            restitution: 0.0,
            contact_compliance: 0.0,
            collision_margin: 0.001,
            triangle_thickness: 0.1,
            max_rigid_contacts_per_particle: 2,
            collision_filter: CollisionFilter::ALL,
            rigid_sweep_speed: 5000.,
            enable_rigid_coupling: true,
            enable_self_collision: false,
            gravity_scale: 1.0,
            max_linear_velocity: 500.0,
            aerodynamic_drag: 1.0,
            aerodynamic_lift: 0.5,
            air_density: 1.225,
            pressure: 0.0,
            auto_recenter_origin: true,
            allow_sleeping: false,
            sleep_velocity_threshold: 0.02,
            sleep_time_threshold: 0.5,
            local_space: LocalSpaceConfig3d::default(),
            hair_grid: HairGridConfig3d::default(),
            plasticity: PlasticityConfig3d::default(),
            tear_mode: TearMode::Bitset,
            max_split_vertices: 0,
            max_local_colliders: DEFAULT_MAX_LOCAL_COLLIDERS,
            max_wind_zones: DEFAULT_MAX_WIND_ZONES,
            enable_surface_self_collision: false,
        }
    }
}

impl SoftBodyConfig3d {
    fn fingerprint<P: WorldPos3>(self, a: &SoftBodyAsset3d) -> Result<[u8; 32]> {
        let mut h = CanonicalHasher::new("baryx.softbody.asset.v1");
        require(
            (1..=1024).contains(&self.substeps)
                && (1..=1024).contains(&self.iterations)
                && (1..=5).contains(&self.max_rigid_contacts_per_particle)
                && self.max_local_colliders <= 4096
                && self.max_wind_zones <= 256,
        )?;
        let _ = effective_split_capacity(a, self)?;
        self.local_space.validate()?;
        self.hair_grid.validate()?;
        self.plasticity.validate()?;
        for v in [
            self.substeps,
            self.iterations,
            self.max_rigid_contacts_per_particle as u32,
            self.collision_filter.memberships,
            self.collision_filter.filters,
            self.enable_rigid_coupling as u32,
            self.enable_self_collision as u32,
            self.auto_recenter_origin as u32,
            self.allow_sleeping as u32,
            core::mem::size_of::<P>() as u32,
        ] {
            h.push_u32(v);
        }
        for v in [
            self.damping,
            self.friction,
            self.restitution,
            self.contact_compliance,
            self.collision_margin,
            self.triangle_thickness,
            self.rigid_sweep_speed,
            self.aerodynamic_drag,
            self.aerodynamic_lift,
            self.air_density,
            self.pressure,
            self.sleep_velocity_threshold,
            self.sleep_time_threshold,
        ] {
            h.push_f32(v)?;
            require(v >= 0.0)?;
        }
        require(self.restitution <= 1.0)?;
        h.push_f32(self.max_linear_velocity)?;
        require(self.max_linear_velocity > 0.0)?;
        h.push_f32(self.gravity_scale)?;
        h.push_f32(self.max_edge_strain)?;
        require(self.max_edge_strain >= 0.0)?;
        self.local_space.hash(&mut h)?;
        self.hair_grid.hash(&mut h)?;
        self.plasticity.hash(&mut h)?;
        h.push_u32(match self.tear_mode {
            TearMode::Bitset => 0,
            TearMode::VertexSplit => 1,
        });
        h.push_u64(self.max_split_vertices as u64);
        h.push_u64(self.max_local_colliders as u64);
        h.push_u64(self.max_wind_zones as u64);
        h.push_u32(self.enable_surface_self_collision as u32);
        a.hash(&mut h)?;
        Ok(h.finalize())
    }
}

impl<P: WorldPos3> RollbackParticipant<P> for SoftBodyController3d<P> {
    fn shift_origin(&mut self, delta: P) -> Result {
        let stage = self.staging.get_mut();
        stage.copy_from(&self.frame);
        stage.rebase(delta.to_dvec3())?;
        core::mem::swap(stage, &mut self.frame);
        Ok(())
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) {
        self.frame.hash(&self.asset, &self.fingerprint, h);
        if self.solver.manual_pins.iter().any(|&w| w != 0) {
            for &word in &self.solver.manual_pins {
                h.push_u32(word);
            }
        }
    }
    fn capture_state(&self, out: &mut Vec<u8>) {
        self.frame.capture(&self.asset, &self.fingerprint, out);
        if self.solver.manual_pins.iter().any(|&w| w != 0) {
            for word in &self.solver.manual_pins {
                out.extend_from_slice(&word.to_le_bytes());
            }
            out.push(1);
        }
    }
    fn validate_state(&self, bytes: &[u8]) -> Result {
        self.stage_snapshot(bytes).map(|_| ())
    }
    fn restore_state(&mut self, bytes: &[u8]) -> Result {
        let mask = self.stage_snapshot(bytes)?;
        for (i, word) in self.solver.manual_pins.iter_mut().enumerate() {
            *word = mask.get(i).copied().map_or(0, u32::from_le_bytes);
        }
        core::mem::swap(&mut self.frame, self.staging.get_mut());
        self.solver.tear_events.clear();
        self.solver.manifold.clear();
        Ok(())
    }
}
impl<P: WorldPos3> SoftBodyController3d<P> {
    /// Replace the buffer with one snapshot. Use [RollbackParticipant::capture_state]
    /// explicitly to append to a shared buffer.
    pub fn capture_state(&self, out: &mut Vec<u8>) {
        out.clear();
        <Self as RollbackParticipant<P>>::capture_state(self, out);
    }

    fn stage_snapshot<'a>(&self, bytes: &'a [u8]) -> Result<&'a [[u8; 4]]> {
        let (base, mask) = if bytes.len() % 4 == 1 {
            let size = self.solver.manual_pins.len() * 4 + 1;
            require(bytes.len() >= size && bytes.last() == Some(&1))?;
            let (base, tail) = bytes.split_at(bytes.len() - size);
            let mask = tail.as_chunks::<4>().0;
            require(mask.iter().any(|w| *w != [0; 4]))?;
            (base, mask)
        } else {
            (bytes, &[][..])
        };
        let mut stage = self
            .staging
            .try_borrow_mut()
            .map_err(|_| baryx_3d::PhysicsError::InvalidParameter)?;
        stage.decode_checked(&self.asset, &self.fingerprint, base)?;
        for (k, word) in mask.iter().enumerate() {
            let mut bits = u32::from_le_bytes(*word);
            while bits != 0 {
                let i = k * 32 + bits.trailing_zeros() as usize;
                require(
                    self.asset.weights.get(i) == Some(&0.)
                        && matches!(stage.pins.get(i), Some(Pin::Fixed(_))),
                )?;
                bits &= bits - 1;
            }
        }
        Ok(mask)
    }
    pub(crate) fn view(&self) -> FrameView<'_, P> {
        FrameView {
            asset: &self.asset,
            frame: &self.frame,
        }
    }
    fn transaction(&mut self, edit: impl FnOnce(&mut Self) -> Result) -> Result {
        self.staging.get_mut().copy_from(&self.frame);
        let result = edit(self);
        if result.is_err() {
            core::mem::swap(self.staging.get_mut(), &mut self.frame);
        }
        result
    }
}
fn fluid_impulse<P: WorldPos3>(
    surface: &BuoyancySurface3d<P>,
    dt: f32,
    gravity: Vec3,
    point: P,
    v: Vec3,
    r: f32,
    w: f32,
) -> Result<Vec3> {
    if r == 0. {
        return Ok(Vec3::ZERO);
    }
    let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r)?));
    let sample =
        sample_submerged_shapes(point, Quat::IDENTITY, Vec3::ZERO, [Ok(&sphere)], surface)?;
    let k = (sample.submerged_volume * f64::from(surface.fluid_density) * f64::from(dt)) as f32;
    let drag = k * surface.linear_drag;
    Ok(((surface.fluid_velocity - v) * (drag / (1. + w * drag))
        - gravity * (k * surface.buoyancy_scale))
        .flush_subnormal())
}

/// Host-owned soft body. Capture and restore it alongside the rigid world.
pub struct SoftBodyController3d<P: WorldPos3 = Vec3> {
    asset: SoftBodyAsset3d,
    config: SoftBodyConfig3d,
    fingerprint: [u8; 32],
    staging: RefCell<Frame<P>>,
    pub(crate) frame: Frame<P>,
    positions: Vec<P>,
    velocities: Vec<Vec3>,
    solver: Solver<P>,
    checkpoint: CoreCheckpoint3d<P>,
}

impl<P: WorldPos3 + 'static> SoftBodyController3d<P> {
    /// Validate settings and allocate simulation and rollback storage.
    pub fn new(
        asset: SoftBodyAsset3d,
        initial_pose: BodyPose3d<P>,
        config: SoftBodyConfig3d,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let q = initial_pose.q;
        finite(q.is_finite() && q.dot(q).is_finite() && initial_pose.p.to_dvec3().is_finite())?;
        require(q.dot(q) > 1e-12)?;
        let split_cap = effective_split_capacity(&asset, config)?;
        let hash = config.fingerprint::<P>(&asset)?;

        let frame = Frame::new(&asset, initial_pose, config)?;
        let solver = Solver::new(&asset, config)?;
        let max_n = asset.particle_count() + split_cap;
        let positions = vec![P::default(); max_n];
        let velocities = vec![Vec3::ZERO; max_n];
        Ok(Self {
            asset,
            config,
            fingerprint: hash,
            staging: RefCell::new(frame.clone()),
            frame,
            positions,
            velocities,
            solver,
            checkpoint: CoreCheckpoint3d::default(),
        })
    }

    /// Immutable rest data, faces, constraints, and render edges.
    pub fn asset(&self) -> &SoftBodyAsset3d {
        &self.asset
    }

    /// Fixed integration settings.
    pub fn config(&self) -> SoftBodyConfig3d {
        self.config
    }

    /// Number of active vertices in the particle slices (grows on [`TearMode::VertexSplit`] splits).
    pub fn particle_count(&self) -> usize {
        self.view().active_particles
    }

    /// Number of spare vertices created by [`TearMode::VertexSplit`] tearing.
    pub fn split_vertex_count(&self) -> usize {
        self.view()
            .active_particles
            .saturating_sub(self.asset.particle_count())
    }

    /// Total mass in kilograms across all active movable particles (conserved across vertex splits).
    pub fn total_mass(&self) -> f32 {
        self.view().total_mass()
    }

    /// Copies the current surface triangle indices (reflecting any vertex splits) into `out`.
    pub fn read_active_faces(&self, out: &mut [[usize; 3]]) -> Result<usize> {
        self.view().read_active_faces(out)
    }

    /// Read-only contact manifold collected on the most recent tick.
    pub fn manifold(&self) -> &SoftBodyManifold3d {
        &self.solver.manifold
    }

    /// Updates local-space inertia scaling and velocity caps at runtime (rollback-tracked).
    pub fn set_local_space_config(&mut self, config: LocalSpaceConfig3d) -> Result {
        let config = config.flushed();
        config.validate()?;
        self.frame.local_space = config;
        self.frame.wake();
        Ok(())
    }

    fn enter_local_frame(&mut self) -> Result {
        // Convert existing world-oriented local offsets into the initial reference orientation.
        let q0_inv = self.frame.initial_rot.conjugate();
        let active_n = self.frame.active_particles;
        for i in 0..active_n {
            self.frame.x[i] = q0_inv
                .rotate(self.frame.x[i] + self.frame.recenter_offset)
                .flush_subnormal();
            self.frame.velocity[i] = q0_inv.rotate(self.frame.velocity[i]).flush_subnormal();
            if let Pin::Fixed(ref mut fp) = self.frame.pins[i] {
                *fp = q0_inv
                    .rotate(*fp + self.frame.recenter_offset)
                    .flush_subnormal();
            }
        }
        for p in &mut self.frame.skinned_curr {
            *p = q0_inv
                .rotate(*p + self.frame.recenter_offset)
                .flush_subnormal();
        }
        for p in &mut self.frame.skinned_prev {
            *p = q0_inv
                .rotate(*p + self.frame.recenter_offset)
                .flush_subnormal();
        }
        for n in &mut self.frame.skinned_normals {
            *n = q0_inv.rotate(*n).flush_subnormal();
        }
        if self.frame.anim_targets_active {
            for p in &mut self.frame.anim_targets_curr {
                *p = q0_inv
                    .rotate(*p + self.frame.recenter_offset)
                    .flush_subnormal();
            }
            for p in &mut self.frame.anim_targets_prev {
                *p = q0_inv
                    .rotate(*p + self.frame.recenter_offset)
                    .flush_subnormal();
            }
        }
        if self.frame.local_collider_count > 0
            && (q0_inv != Quat::IDENTITY || self.frame.recenter_offset != Vec3::ZERO)
        {
            let tf = Transform3 {
                p: q0_inv.rotate(self.frame.recenter_offset),
                q: q0_inv,
            };
            for c in &mut self.frame.local_colliders[..self.frame.local_collider_count] {
                c.curr.shape = c.curr.shape.transformed(tf).validated()?;
                c.prev_shape = c.prev_shape.transformed(tf).validated()?;
            }
        }
        for r in 0..self.frame.rod_rotations.len() {
            self.frame.rod_rotations[r] = (q0_inv * self.frame.rod_rotations[r]).normalize();
            self.frame.rod_ang_vel[r] = q0_inv.rotate(self.frame.rod_ang_vel[r]).flush_subnormal();
        }
        self.frame.recenter_offset = Vec3::ZERO;
        self.frame.local_frame_active = true;
        self.frame.wake();
        Ok(())
    }

    /// Runs the soft body inside a character's moving local reference frame `transform`,
    /// transmitting linear and angular inertia according to [`LocalSpaceConfig3d`] and
    /// per-vertex `world_transform_influence` over timestep `dt`.
    /// The first call establishes the spawn pose without inferring a velocity. Supply the
    /// initial pose before streaming motion samples to include the first moving interval.
    pub fn set_reference_frame(&mut self, transform: BodyPose3d<P>, dt: f32) -> Result {
        self.transaction(|this| {
            let _fp = DeterministicFpGuard::enter();
            let dt = flush_subnormal_f32(dt);
            let transform =
                BodyPose3d::new(transform.p.add_f32(Vec3::ZERO), flush_quat(transform.q));
            finite(
                transform.p.to_dvec3().is_finite()
                    && transform.q.is_finite()
                    && transform.q.dot(transform.q).is_finite()
                    && dt.is_finite(),
            )?;
            require(transform.q.dot(transform.q) > 1e-12 && dt > 0.0)?;
            let q = flush_quat(transform.q.normalize());
            let was_local = this.frame.local_frame_active;

            if !was_local {
                this.enter_local_frame()?;
                this.frame.prev_ref_pos = transform.p;
                this.frame.prev_ref_rot = q;
            }

            let world_dp = transform.p.sub_to_f32(this.frame.prev_ref_pos);
            finite(world_dp.is_finite())?;

            // Do NOT overwrite `ref_lin_vel` / `ref_ang_vel` here: they hold the last-SOLVED carried
            // frame velocities currently inside `f.velocity` / `f.rod_ang_vel` (used by `on_teleport`).
            let moved = world_dp != Vec3::ZERO || this.frame.prev_ref_rot != q;
            this.frame.origin = transform.p;
            this.frame.ref_pos = transform.p;
            this.frame.ref_rot = q;
            this.frame.ref_step_dt = dt;
            this.frame.ref_has_delta = moved;
            if moved {
                this.frame.wake();
            }
            if was_local {
                this.frame.validate_reference_frame_update()?;
            } else {
                this.frame.validate()?;
            }
            Ok(())
        })
    }

    /// Teleports the character's local reference frame to `transform`, resetting frame history
    /// cleanly with zero residual velocity spike or constraint stretch.
    pub fn on_teleport(&mut self, transform: BodyPose3d<P>) -> Result {
        self.transaction(|this| {
            let _fp = DeterministicFpGuard::enter();
            let transform =
                BodyPose3d::new(transform.p.add_f32(Vec3::ZERO), flush_quat(transform.q));
            finite(
                transform.p.to_dvec3().is_finite()
                    && transform.q.is_finite()
                    && transform.q.dot(transform.q).is_finite(),
            )?;
            require(transform.q.dot(transform.q) > 1e-12)?;
            let q = flush_quat(transform.q.normalize());

            let active_n = this.frame.active_particles;
            if !this.frame.local_frame_active {
                this.enter_local_frame()?;
                this.frame.velocity[..active_n].fill(Vec3::ZERO);
                this.frame.rod_ang_vel.fill(Vec3::ZERO);
            } else {
                // Strip last-solved carried linear AND angular inertial velocities from particles and rods
                // so teleporting out of a sprint or spin causes zero fling (and calling on_teleport without
                // an intervening moving step subtracts zero).
                let prev_v = this.frame.ref_lin_vel;
                let prev_w = this.frame.ref_ang_vel;
                if prev_v != Vec3::ZERO || prev_w != Vec3::ZERO {
                    let ls = this.frame.local_space;
                    let base_n = this.frame.base_particles;
                    for i in 0..active_n {
                        if matches!(this.frame.pins[i], Pin::Fixed(_)) {
                            continue;
                        }
                        let w_inf = this.asset.weight_map.as_ref().map_or(1.0, |wm| {
                            wm.world_transform_influence
                                [base_vertex(i, base_n, &this.frame.split_parent)]
                        });
                        let inf = clamp_f32(w_inf, 0.0, 1.0);
                        let k_lin = clamp_f32(ls.linear_inertia_scale * inf, 0.0, 1.0);
                        let k_ang = clamp_f32(ls.angular_inertia_scale * inf, 0.0, 1.0);
                        let carried = prev_v * k_lin + prev_w.cross(this.frame.x[i]) * k_ang;
                        this.frame.velocity[i] =
                            (this.frame.velocity[i] - carried).flush_subnormal();
                    }
                    if prev_w != Vec3::ZERO {
                        for r in 0..this.frame.rod_ang_vel.len() {
                            if this.asset.rods[r].inv_mass <= 0.0 {
                                continue;
                            }
                            let r_inf = clamp_f32(rod_world_influence(&this.asset, r), 0.0, 1.0);
                            let k_ang = clamp_f32(ls.angular_inertia_scale * r_inf, 0.0, 1.0);
                            this.frame.rod_ang_vel[r] =
                                (this.frame.rod_ang_vel[r] - prev_w * k_ang).flush_subnormal();
                        }
                    }
                }
            }

            this.frame.origin = transform.p;
            this.frame.ref_pos = transform.p;
            this.frame.prev_ref_pos = transform.p;
            this.frame.ref_rot = q;
            this.frame.prev_ref_rot = q;
            this.frame.lod_tick_accum = 0;
            this.frame.lod_dt_accum = 0.0;
            crate::solver::commit_local_collider_prevs(&mut this.frame);
            crate::solver::commit_skinned_prevs(&mut this.frame);
            this.frame.ref_step_dt = 0.0;
            this.frame.ref_lin_vel = Vec3::ZERO;
            this.frame.ref_ang_vel = Vec3::ZERO;
            this.frame.ref_has_delta = false;
            this.frame.wake();
            this.frame.validate()?;
            Ok(())
        })
    }

    /// Returns the active character local reference frame, or `None` if running in world space.
    pub fn reference_frame(&self) -> Option<BodyPose3d<P>> {
        self.view().reference_frame()
    }

    /// Copies current local-space particle positions (in character reference frame when active)
    /// into `out[..self.particle_count()]` with zero allocations.
    pub fn read_local_positions(&self, out: &mut [Vec3]) -> Result<usize> {
        self.view().read_local_positions(out)
    }

    // Collider inputs always use asset coordinates. Only world-mode storage is oriented
    // and shifted, just like particle positions. Undo both when entering local mode.
    fn collider_to_sim(&self, shape: LocalColliderShape3d) -> Result<LocalColliderShape3d> {
        if self.frame.local_frame_active {
            return Ok(shape);
        }
        let tf = Transform3 {
            p: -self.frame.recenter_offset,
            q: self.frame.initial_rot,
        };
        if tf.q == Quat::IDENTITY && tf.p == Vec3::ZERO {
            return Ok(shape);
        }
        shape.transformed(tf).validated()
    }

    /// All shapes are supplied in character (asset) coordinates, even before frame activation.
    /// Replaces the controller's lightweight local proxy collider list (zero allocations up to
    /// `config.max_local_colliders`). Preserves previous collider poses for smooth substep sweeping
    /// when length and shape variant tags match the existing list.
    pub fn set_local_colliders(&mut self, colliders: &[LocalCollider3d]) -> Result {
        self.transaction(|this| {
            if colliders.len() > this.frame.max_local_colliders {
                return Err(baryx_3d::PhysicsError::CapacityExceeded);
            }
            // Validate all colliders before mutating live state.
            for &c in colliders {
                let _ = c.validated()?;
            }
            let old_count = this.frame.local_collider_count;
            let preserve_prev = colliders.len() == old_count
                && colliders
                    .iter()
                    .zip(&this.frame.local_colliders[..old_count])
                    .all(|(n, old)| n.shape.tag() == old.curr.shape.tag());
            let lod_pending = this.frame.lod_tick_accum > 0;
            for (i, &c) in colliders.iter().enumerate() {
                let mut validated = c.validated()?;
                validated.shape = this.collider_to_sim(validated.shape)?;
                let prev_shape = if preserve_prev {
                    if lod_pending {
                        this.frame.local_colliders[i].prev_shape
                    } else {
                        this.frame.local_colliders[i].curr.shape
                    }
                } else {
                    validated.shape
                };
                this.frame.local_colliders[i] = LocalColliderState {
                    curr: validated,
                    prev_shape,
                };
            }
            this.frame.local_collider_count = colliders.len();
            this.frame.wake();
            Ok(())
        })
    }

    /// Updates the asset-local shape/pose of proxy collider `index` in-place while retaining its
    /// previous tick pose for smooth substep sweeping (zero allocations).
    pub fn update_local_collider_pose(
        &mut self,
        index: usize,
        shape: LocalColliderShape3d,
    ) -> Result {
        let mut validated = shape.validated()?;
        require(index < self.frame.local_collider_count)?;
        validated = self.collider_to_sim(validated)?;
        let lod_pending = self.frame.lod_tick_accum > 0;
        let entry = &mut self.frame.local_colliders[index];
        if entry.curr.shape.tag() == validated.tag() {
            if !lod_pending {
                entry.prev_shape = entry.curr.shape;
            }
        } else {
            entry.prev_shape = validated;
        }
        entry.curr.shape = validated;
        self.frame.wake();
        Ok(())
    }

    /// Number of active local proxy colliders.
    pub fn local_collider_count(&self) -> usize {
        self.view().local_collider_count
    }

    /// Replaces the controller's local wind zone list (zero allocations up to `config.max_wind_zones`).
    pub fn set_wind_zones(&mut self, zones: &[WindZone3d]) -> Result {
        if zones.len() > self.frame.max_wind_zones {
            return Err(baryx_3d::PhysicsError::CapacityExceeded);
        }
        for &z in zones {
            let _ = z.validated()?;
        }
        for (i, &z) in zones.iter().enumerate() {
            self.frame.wind_zones[i] = z.validated()?;
        }
        self.frame.wind_zone_count = zones.len();
        self.frame.wake();
        Ok(())
    }

    /// Removes all local wind zones.
    pub fn clear_wind_zones(&mut self) {
        if self.frame.wind_zone_count > 0 {
            self.frame.wind_zone_count = 0;
            self.frame.wake();
        }
    }

    /// Sets distance-based LOD blend (`0.0 = animation-only frozen`, `1.0 = full simulation`)
    /// and simulation step cadence (`step_interval >= 1`).
    pub fn set_lod_state(&mut self, blend: f32, step_interval: u32) -> Result {
        self.transaction(|this| {
            let blend = flush_subnormal_f32(blend);
            let lod = SoftBodyLod3d {
                blend,
                step_interval,
            };
            lod.validate()?;
            this.frame.lod_blend = blend;
            this.frame.lod_step_interval = step_interval;
            if blend <= 0.0 || step_interval == 1 {
                this.frame.lod_tick_accum = 0;
                this.frame.lod_dt_accum = 0.0;
            } else if this.frame.lod_tick_accum >= step_interval {
                this.frame.lod_tick_accum = step_interval - 1;
            }
            this.frame.wake();
            this.frame.validate()?;
            Ok(())
        })
    }

    /// Current distance-based LOD state.
    pub fn lod_state(&self) -> SoftBodyLod3d {
        self.view().lod_state()
    }

    /// Interpolates high-density render hair strand vertices from live simulated guide strands
    /// and Cosserat Bishop frames into `out` with zero heap allocations.
    pub fn interpolate_render_strands(
        &self,
        binding: &RenderStrandBinding3d,
        out: &mut [P],
    ) -> Result<usize> {
        self.view().interpolate_render_strands(binding, out)
    }

    /// Evaluates high-resolution cloth render mesh positions from live simulated proxy triangles
    /// via barycentric coordinates + normal offsets into `out` with zero heap allocations.
    pub fn evaluate_render_positions(
        &self,
        skinning: &ClothProxySkinning3d,
        out: &mut [P],
    ) -> Result<usize> {
        self.view().evaluate_render_positions(skinning, out)
    }

    /// Copies live world-space Cosserat rod Bishop frame orientations into `out` with zero allocations.
    pub fn read_rod_rotations(&self, out: &mut [Quat]) -> Result<usize> {
        self.view().read_rod_rotations(out)
    }

    /// Resets any accumulated plastic deformation back to the asset's initial rest lengths and angles.
    pub fn reset_plasticity(&mut self) {
        self.frame.reset_plasticity_to_asset(&self.asset);
        self.frame.wake();
    }

    /// Current rest length of distance constraint `edge_index` (reflecting plastic flow).
    pub fn edge_rest_length(&self, edge_index: usize) -> Result<f32> {
        self.view().edge_rest_length(edge_index)
    }

    /// Current rest angle in radians of dihedral bend constraint `bend_index` (reflecting plastic flow).
    pub fn bend_rest_angle(&self, bend_index: usize) -> Result<f32> {
        self.view().bend_rest_angle(bend_index)
    }

    /// Minimum deformation-gradient determinant `det(F)` across all [`crate::NeoHookeanTet3d`] elements,
    /// or `None` if this asset has no Neo-Hookean tetrahedra.
    pub fn min_neo_hookean_det_f(&self) -> Option<f32> {
        self.view().min_neo_hookean_det_f()
    }

    /// Sever a distance constraint (or split its vertex in [`TearMode::VertexSplit`] mode).
    /// Returns true and wakes the body only on the first cut. Invalid indices return an error.
    pub fn tear_edge(&mut self, edge_index: usize) -> Result<bool> {
        let changed = match self.config.tear_mode {
            TearMode::Bitset => {
                require(edge_index < self.asset.distances.len())?;
                mark_edge_torn(&self.asset, &mut self.frame, edge_index)
            }
            TearMode::VertexSplit => {
                require(edge_index < self.frame.active_edges)?;
                split_vertex_at_edge(
                    &self.asset,
                    &mut self.frame,
                    &mut self.solver.split_scratch,
                    edge_index,
                )
            }
        };
        if changed {
            self.frame.wake();
        }
        Ok(changed)
    }

    /// Cut all current distance segments intersecting a closed world-space sphere.
    /// Returns the number of newly cut edges. The radius must be finite and nonnegative.
    pub fn tear_in_sphere(&mut self, center: P, radius: f32) -> Result<usize> {
        let _fp = DeterministicFpGuard::enter();
        finite(center.to_dvec3().is_finite() && radius.is_finite())?;
        require(radius >= 0.0)?;
        let rel = center.to_dvec3() - self.frame.origin.to_dvec3();
        finite(rel.is_finite())?;
        let center_sim = if self.frame.local_frame_active {
            DVec3::from(self.frame.ref_rot.inv_rotate(rel.sub_to_f32(DVec3::ZERO)))
        } else {
            rel
        };
        let r2 = f64::from(radius) * f64::from(radius);
        let mut count = 0;
        let edge_limit = self.frame.active_edges;
        for i in 0..edge_limit {
            if is_dyn_edge_torn(&self.frame, i) {
                continue;
            }
            let verts = if self.frame.split_dirty || i >= self.frame.base_edges {
                self.frame.dyn_edges[i].map(|v| v as usize)
            } else {
                self.asset.distances[i].vertices
            };
            let [a, b] = verts.map(|v| DVec3::from(self.frame.x[v]));
            let ab = b - a;
            let ac = center_sim - a;
            let projection = ac.dot(ab);
            let len2 = ab.dot(ab);
            let hit = if projection <= 0.0 {
                ac.dot(ac) <= r2
            } else if projection >= len2 {
                let bc = center_sim - b;
                bc.dot(bc) <= r2
            } else {
                let cross = ac.cross(ab);
                cross.dot(cross) <= r2 * len2
            };
            if hit {
                let changed = match self.config.tear_mode {
                    TearMode::Bitset => mark_edge_torn(&self.asset, &mut self.frame, i),
                    TearMode::VertexSplit => split_vertex_at_edge(
                        &self.asset,
                        &mut self.frame,
                        &mut self.solver.split_scratch,
                        i,
                    ),
                };
                if changed {
                    count += 1;
                }
            }
        }
        if count > 0 {
            self.frame.wake();
        }
        Ok(count)
    }

    /// Whether this distance constraint was severed. Rewritten live segments remain cuttable. Out-of-range indices return false.
    pub fn is_edge_torn(&self, edge_index: usize) -> bool {
        self.view().is_edge_torn(edge_index)
    }

    /// Whether this surface triangle has been removed. Out-of-range indices return false.
    pub fn is_face_torn(&self, face_index: usize) -> bool {
        face_index < self.asset.faces.len() && self.view().is_face_torn(face_index)
    }

    /// Number of severed distance constraints in the current world state.
    pub fn torn_edge_count(&self) -> usize {
        self.view().torn_edge_count()
    }

    /// Number of removed surface triangles in the current world state.
    pub fn torn_face_count(&self) -> usize {
        self.view().torn_face_count()
    }

    /// Automatic tears from the last step attempt in ascending edge order.
    /// Events are transient and exclude manual cuts. Snapshots store only the resulting topology.
    pub fn tear_events(&self) -> &[SoftBodyTearEvent] {
        &self.solver.tear_events
    }

    /// Returns true if the soft body is currently asleep.
    pub fn is_sleeping(&self) -> bool {
        self.frame.sleeping
    }

    /// Explicitly wakes the soft body and resets its sleep timer.
    pub fn wake(&mut self) {
        if self.frame.sleeping || self.frame.sleep_timer != 0.0 {
            self.frame.wake();
        }
    }

    /// Current world positions in active particle order.
    pub fn particle_positions(&mut self) -> &[P] {
        let count = FrameView {
            frame: &self.frame,
            asset: &self.asset,
        }
        .read_positions(&mut self.positions)
        .unwrap_or(0);
        &self.positions[..count]
    }

    /// Current velocities in metres per second.
    pub fn particle_velocities(&mut self) -> &[Vec3] {
        let count = FrameView {
            frame: &self.frame,
            asset: &self.asset,
        }
        .read_velocities(&mut self.velocities)
        .unwrap_or(0);
        &self.velocities[..count]
    }

    /// Current world position of a single particle, reflecting participant restores and origin shifts.
    pub fn particle_position(&self, index: usize) -> Result<P> {
        require(index < self.particle_count())?;
        Ok(self.view().particle_position(index))
    }

    /// Current velocity of a single particle in metres per second, reflecting participant restores.
    pub fn particle_velocity(&self, index: usize) -> Result<Vec3> {
        require(index < self.particle_count())?;
        Ok(self.view().particle_velocity(index))
    }

    /// Copies current world positions in active order into `out[..self.particle_count()]`
    /// without mutating controller scratch, reflecting participant restores and origin shifts.
    /// Returns the number of positions written.
    pub fn read_positions(&self, out: &mut [P]) -> Result<usize> {
        self.view().read_positions(out)
    }

    /// Copies current particle velocities in active order into `out[..self.particle_count()]`
    /// without mutating controller scratch, reflecting participant restores.
    /// Returns the number of velocities written.
    pub fn read_velocities(&self, out: &mut [Vec3]) -> Result<usize> {
        self.view().read_velocities(out)
    }

    /// Writes particle positions relative to `origin` into `out[..self.particle_count()]`,
    /// subtracting in world precision before narrowing to `f32` to preserve precision in
    /// large `f64-world` scenes. Returns the number of positions written.
    pub fn read_positions_relative_to(&self, origin: P, out: &mut [Vec3]) -> Result<usize> {
        finite(origin.to_dvec3().is_finite())?;
        self.view().read_positions_relative_to(origin, out)
    }

    /// World bounds including particle radii and collision skin, rounded outwards for f64 worlds.
    pub fn world_aabb(&self) -> Aabb3 {
        self.view()
            .world_aabb(&self.asset.radii, self.config.collision_margin)
    }

    /// Casts a ray against this soft body's surface triangles (`asset.faces()`) with zero allocations.
    pub fn cast_ray(
        &self,
        origin: P,
        dir: Vec3,
        max_t: f32,
    ) -> Result<Option<SoftBodyRayHit3d<P>>> {
        self.view().cast_ray(&self.asset.faces, origin, dir, max_t)
    }

    /// BLAKE3 over the asset fingerprint and canonical Tier-1 wire image.
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = CanonicalHasher::new("baryx.softbody.state.v1");
        self.encode_deterministic(&mut h);
        h.finalize()
    }

    /// Sets a persistent world-space wind velocity in metres per second (used for per-face
    /// aerodynamic drag and lift). Wakes the soft body if the wind vector changes.
    pub fn set_wind(&mut self, wind_velocity: Vec3) -> Result {
        let wind_velocity = wind_velocity.flush_subnormal();
        finite(wind_velocity.is_finite())?;
        if self.frame.wind != wind_velocity {
            self.frame.wind = wind_velocity;
            self.frame.wake();
        }
        Ok(())
    }

    // Stage all particle velocities before publication. Fixed pins, split vertices
    // and local reference frames follow the same conventions as particle impulses.
    fn apply_samples(
        &mut self,
        mut sample: impl FnMut(P, Vec3, f32, f32, f32) -> Result<Vec3>,
    ) -> Result<usize> {
        let _fp = DeterministicFpGuard::enter();
        let n = self.frame.active_particles;
        let mut affected = 0;
        for i in 0..n {
            let w = self.frame.effective_inv_mass(&self.asset, i);
            self.velocities[i] = self.frame.velocity[i];
            if w == 0. {
                continue;
            }
            let radius = self
                .asset
                .radii
                .get(i)
                .copied()
                .unwrap_or_else(|| self.frame.dyn_radii[i]);
            let bi = base_vertex(i, self.frame.base_particles, &self.frame.split_parent);
            let scale = self.config.gravity_scale
                * self
                    .asset
                    .weight_map
                    .as_ref()
                    .map_or(1., |map| map.gravity_scale[bi]);
            let j = sample(
                self.particle_position(i)?,
                self.particle_velocity(i)?,
                radius,
                w,
                scale,
            )?;
            if j == Vec3::ZERO {
                continue;
            }
            let local = if self.frame.local_frame_active {
                self.frame.ref_rot.inv_rotate(j)
            } else {
                j
            };
            let next = (self.frame.velocity[i] + local * w).flush_subnormal();
            finite(next.is_finite())?;
            self.velocities[i] = next;
            affected += 1;
        }
        if affected > 0 {
            self.frame.velocity[..n].copy_from_slice(&self.velocities[..n]);
            self.frame.wake();
        }
        Ok(affected)
    }

    /// Apply a blast to particle collision spheres, including static occlusion.
    pub fn apply_explosion(
        &mut self,
        query: &QueryView3d<'_, P>,
        desc: &ExplosionDesc3d<P>,
    ) -> Result<usize> {
        if !desc.filter.collision.matches(self.config.collision_filter)
            || desc.filter.body_types & 4 == 0
            || desc.filter.sensor_mode == SensorMode::Only
        {
            return Ok(0);
        }
        self.apply_samples(|point, _, radius, _, _| {
            if radius == 0. {
                return Ok(Vec3::ZERO);
            }
            let sphere = Shape3d::Sphere(Sphere3d::try_new(radius)?);
            let tf = Transform3 {
                p: point.sub_to_f32(desc.position),
                q: Quat::IDENTITY,
            };
            Ok(desc
                .evaluate_sample(query, &sphere, tf, None)?
                .map_or(Vec3::ZERO, |x| x.impulse))
        })
    }

    /// Apply lift and implicit current drag using the current host gravity, even before tick one.
    pub fn apply_buoyancy(
        &mut self,
        query: &QueryView3d<'_, P>,
        surface: &BuoyancySurface3d<P>,
        dt: f32,
    ) -> Result<usize> {
        surface.validate()?;
        finite(dt.is_finite())?;
        require(dt > 0.)?;
        let gravity = query.gravity();
        self.apply_samples(|point, v, r, w, _| fluid_impulse(surface, dt, gravity, point, v, r, w))
    }

    /// Sample force volumes once per movable particle. The host step supplies
    /// background gravity, so only the change due to volumes is applied here.
    pub fn apply_area_fields(
        &mut self,
        query: &QueryView3d<'_, P>,
        areas: &PhysicsAreaSystem3d<P>,
        dt: f32,
    ) -> Result<usize> {
        finite(dt.is_finite())?;
        require(dt > 0.)?;
        let filter = self.config.collision_filter;
        let _fp = DeterministicFpGuard::enter();
        // Compute the mass of the movable part once, including live split vertices.
        let mut mass = 0.0;
        for i in 0..self.frame.active_particles {
            let inv = self.frame.effective_inv_mass(&self.asset, i);
            if inv > 0. {
                mass += 1. / f64::from(inv);
            }
        }
        self.apply_samples(|point, v, r, w, scale| {
            let field = areas.sample_field_at(query, point, filter)?;
            let mut j = (field.gravity - query.gravity()) * (scale * dt / w)
                + field.linear_force * (f64::from(dt) / (mass * f64::from(w))) as f32;
            j -= v * ((1. - baryx_foundation::math::exp(-dt * field.linear_damping)) / w);
            if let Some(wind) = field.wind {
                let flow = wind.velocity - v;
                let k = 0.5
                    * wind.air_density
                    * wind.drag_coefficient
                    * core::f32::consts::PI
                    * r
                    * r
                    * flow.length()
                    * dt;
                j += flow * (k / (1. + k * w));
            }
            if let Some(fluid) = field.fluid {
                j += fluid_impulse(&fluid, dt, field.gravity, point, v, r, w)?;
            }
            Ok(j.flush_subnormal())
        })
    }

    /// Applies an instantaneous world-space impulse (`N*s`) to particle `i` and wakes the soft body.
    pub fn apply_particle_impulse(&mut self, i: usize, impulse: Vec3) -> Result {
        self.transaction(|this| {
            finite(impulse.is_finite())?;
            require(i < this.frame.active_particles)?;
            let w = this.frame.effective_inv_mass(&this.asset, i);
            if w > 0.0 && impulse != Vec3::ZERO {
                let imp_local = if this.frame.local_frame_active {
                    this.frame.ref_rot.inv_rotate(impulse)
                } else {
                    impulse
                };
                this.frame.velocity[i] = (this.frame.velocity[i] + imp_local * w).flush_subnormal();
                this.frame.wake();
                this.frame.validate()?;
            }
            Ok(())
        })
    }

    /// Teleports a particle to a fixed world-space pin, clears its velocity, and wakes the soft body.
    pub fn set_particle_pin(&mut self, i: usize, position: P) -> Result {
        self.transaction(|this| {
            require(i < this.frame.active_particles)?;
            let p = this.frame.world_to_local(position);
            finite(p.is_finite())?;
            this.frame.pins[i] = Pin::Fixed(p);
            this.frame.x[i] = p;
            this.frame.velocity[i] = Vec3::ZERO;
            this.frame.wake();
            this.frame.validate()?;
            if this.asset.weights.get(i) == Some(&0.) {
                this.solver.manual_pins[i / 32] |= 1 << (i % 32);
            }
            Ok(())
        })
    }

    /// Releases either pin type and wakes the soft body.
    /// Initially pinned vertices inherit the asset's default particle inverse mass.
    pub fn clear_particle_pin(&mut self, i: usize) -> Result {
        self.pin(i, Pin::Free)
    }

    /// Connects a vertex to a rigid local anchor and wakes the soft body.
    /// Body liveness is checked at the next solve.
    /// Place the vertex near the anchor first to avoid a large initial impulse.
    pub fn attach_particle_to_body(
        &mut self,
        i: usize,
        body: BodyId,
        local_anchor: Vec3,
    ) -> Result {
        finite(local_anchor.is_finite())?;
        require(self.config.enable_rigid_coupling && !body.is_null())?;
        self.pin(i, Pin::Body(body, local_anchor))
    }

    fn pin(&mut self, i: usize, pin: Pin) -> Result {
        require(i < self.frame.active_particles)?;
        if self.asset.weights.get(i) == Some(&0.) {
            self.solver.manual_pins[i / 32] &= !(1 << (i % 32));
        }
        self.frame.pins[i] = pin;
        self.frame.wake();
        Ok(())
    }

    /// Publishes an asset-space bone palette in this controller's current frame.
    /// Authored fixed vertices follow the interpolated skin targets. Released
    /// vertices, body attachments and explicit fixed pins retain their modes.
    /// Collider history is preserved across successive matching bindings.
    pub fn apply_skeleton_binding(&mut self, binding: &crate::SkeletonBinding3d) -> Result {
        require(
            binding.is_initialized()
                && binding.skinned_targets().len() == self.asset.particle_count(),
        )?;
        if binding.local_colliders().len() > self.frame.max_local_colliders {
            return Err(baryx_3d::PhysicsError::CapacityExceeded);
        }
        for c in binding.local_colliders() {
            self.collider_to_sim(c.shape)?;
        }
        let n = self.asset.particle_count();
        let mut points = core::mem::take(&mut self.positions);
        for (dst, &p) in points.iter_mut().zip(binding.skinned_targets()) {
            let offset = if self.frame.local_frame_active {
                self.frame.ref_rot.rotate(p)
            } else {
                self.frame.initial_rot.rotate(p) - self.frame.recenter_offset
            };
            *dst = self.frame.origin.add_f32(offset);
        }
        let result = self.apply_skinned_targets_atomic(
            &points[..n],
            &[],
            true,
            Some(SkinTargetLayout3d::VertexOrder),
            true,
        );
        self.positions = points;
        result?;
        self.set_local_colliders(binding.local_colliders())
    }

    /// Updates animated world-space skinned targets and outward normals for `SkinnedConstraint3d`,
    /// `AnimDrive` ([`crate::VertexWeightMap3d::anim_drive_stiffness`]), and [`SoftBodyLod3d`].
    ///
    /// Constraint order takes precedence when both lengths match.
    /// Atomically validates ALL incoming targets and normals before mutating live state, and keeps
    /// skinned-row and full-mesh animation target buffers synchronized across mixed calls.
    pub fn set_skinned_targets(&mut self, targets: &[P], normals: &[Vec3]) -> Result {
        self.apply_skinned_targets_atomic(targets, normals, true, None, false)
    }

    /// Sets world-space targets and optional normals in the same explicit layout.
    pub fn set_skinned_targets_with_layout(
        &mut self,
        targets: &[P],
        normals: Option<&[Vec3]>,
        layout: SkinTargetLayout3d,
    ) -> Result {
        if let Some(values) = normals {
            require(values.len() == targets.len())?;
        }
        self.apply_skinned_targets_atomic(
            targets,
            normals.unwrap_or_default(),
            true,
            Some(layout),
            false,
        )
    }

    /// Updates animated world-space skinned targets and outward normals for linear `prev -> curr`
    /// substep interpolation across the next tick.
    ///
    /// `targets` may match either `asset.skinned_constraints().len()` (indexed by skinned row) or
    /// `asset.particle_count()` (indexed by vertex ID). `normals` may match the same length, or be
    /// empty to derive averaged normals from `SkinnedConstraint3d::normal_face_indices` when
    /// `targets` supplies all mesh vertices.
    pub fn update_skinned_targets(&mut self, targets: &[P], normals: &[Vec3]) -> Result {
        require(!self.asset.skinned.is_empty())?;
        self.apply_skinned_targets_atomic(targets, normals, false, None, false)
    }

    fn apply_skinned_targets_atomic(
        &mut self,
        targets: &[P],
        normals: &[Vec3],
        populate_full_anim: bool,
        layout: Option<SkinTargetLayout3d>,
        skeleton_bound: bool,
    ) -> Result {
        self.transaction(|this| {
            let skin_n = this.asset.skinned.len();
            let part_n = this.asset.particle_count();
            let by_row = layout != Some(SkinTargetLayout3d::VertexOrder)
                && skin_n > 0
                && targets.len() == skin_n;
            let by_vertex =
                layout != Some(SkinTargetLayout3d::ConstraintOrder) && targets.len() == part_n;
            require(by_row || by_vertex)?;
            let normals_empty = normals.is_empty();
            let normals_by_row = layout != Some(SkinTargetLayout3d::VertexOrder)
                && skin_n > 0
                && normals.len() == skin_n;
            let normals_by_vertex = normals.len() == part_n;
            require(normals_empty || normals_by_row || normals_by_vertex)?;
            if skin_n == 0 {
                require(by_vertex && (normals_empty || normals_by_vertex))?;
            }

            // A complete row set is a permutation of the mesh. Use its inverse for
            // both derived face normals and the LOD/AnimDrive vertex buffer.
            let full = targets.len() == part_n;

            let source = |i: usize| {
                if by_row {
                    this.asset.skinned_row(i).unwrap_or(i)
                } else {
                    i
                }
            };
            // Pre-validate EVERY incoming target and normal before mutating ANY live state.
            for &t in targets {
                let local = this.frame.world_to_local(t);
                finite(
                    t.to_dvec3().is_finite()
                        && local.is_finite()
                        && this.frame.origin.add_f32(local).to_dvec3().is_finite(),
                )?;
            }
            for &n in normals {
                finite(n.is_finite())?;
            }

            let lod_pending = this.frame.lod_tick_accum > 0;
            let mut moved = false;

            if skin_n > 0 {
                let was_init = this.frame.skinned_initialized;
                if !was_init {
                    moved = true;
                }
                for k in 0..skin_n {
                    let src_idx = if by_row {
                        k
                    } else {
                        this.asset.skinned[k].vertex
                    };
                    let local = this.frame.world_to_local(targets[src_idx]);
                    if was_init {
                        if !lod_pending {
                            let prev = this.frame.skinned_curr[k];
                            this.frame.skinned_prev[k] = prev;
                        }
                        if this.frame.skinned_prev[k] != local {
                            moved = true;
                        }
                    } else {
                        this.frame.skinned_prev[k] = local;
                    }
                    this.frame.skinned_curr[k] = local;

                    let n = if !normals_empty {
                        let n_idx = if normals_by_row {
                            k
                        } else {
                            this.asset.skinned[k].vertex
                        };
                        let raw = normals[n_idx].normalize_or_zero();
                        if this.frame.local_frame_active {
                            this.frame.ref_rot.inv_rotate(raw)
                        } else {
                            raw
                        }
                    } else if full && this.asset.skinned[k].normal_face_count > 0 {
                        let row = this.asset.skinned[k];
                        let mut sum = Vec3::ZERO;
                        for &fi in &row.normal_face_indices[..row.normal_face_count as usize] {
                            let face = fi as usize;
                            if is_bit_set(&this.frame.torn_faces, face) {
                                continue;
                            }
                            let [a, b, c] = this.asset.faces[face];
                            let p0 = this.frame.world_to_local(targets[source(a)]);
                            let p1 = this.frame.world_to_local(targets[source(b)]);
                            let p2 = this.frame.world_to_local(targets[source(c)]);
                            sum += (p1 - p0).cross(p2 - p0).normalize_or_zero();
                        }
                        sum.normalize_or_zero()
                    } else {
                        Vec3::ZERO
                    };
                    this.frame.skinned_normals[k] = n.flush_subnormal();
                }
                this.frame.skinned_initialized = true;
                this.frame.skinned_has_prev = was_init;
            }

            // Keep full-mesh animation target buffer synchronized with skinned rows.
            if full && (populate_full_anim || this.frame.anim_targets_active) {
                if populate_full_anim {
                    moved |= this.frame.skeleton_bound != skeleton_bound;
                    this.frame.skeleton_bound = skeleton_bound;
                }
                let was_init = this.frame.anim_targets_active;
                if !was_init {
                    moved = true;
                }
                for i in 0..part_n {
                    let local = this.frame.world_to_local(targets[source(i)]);
                    if was_init {
                        if !lod_pending {
                            let prev = this.frame.anim_targets_curr[i];
                            this.frame.anim_targets_prev[i] = prev;
                        }
                        if this.frame.anim_targets_prev[i] != local {
                            moved = true;
                        }
                    } else {
                        this.frame.anim_targets_prev[i] = local;
                    }
                    this.frame.anim_targets_curr[i] = local;
                }
                this.frame.anim_targets_active = true;
                this.frame.anim_targets_has_prev = was_init;
            } else if by_row && this.frame.anim_targets_active {
                // Sync updated skinned rows into the active full-mesh animation buffer so
                // AnimDrive never reads stale targets when callers switch from full to row updates.
                if !lod_pending {
                    this.frame
                        .anim_targets_prev
                        .copy_from_slice(&this.frame.anim_targets_curr);
                }
                for k in 0..skin_n {
                    let vi = this.asset.skinned[k].vertex;
                    let local = this.frame.skinned_curr[k];
                    if this.frame.anim_targets_prev[vi] != local {
                        moved = true;
                    }
                    this.frame.anim_targets_curr[vi] = local;
                }
                this.frame.anim_targets_has_prev = true;
            }

            if moved {
                this.frame.wake();
            }
            this.frame.validate()?;
            Ok(())
        })
    }

    /// Sets a global multiplier (`>= 0.0`, default `1.0`) applied to every
    /// [`crate::SkinnedConstraint3d::max_distance`]. Setting `0.0` hard-skins all constrained vertices.
    pub fn set_skinned_max_distance_multiplier(&mut self, scale: f32) -> Result {
        let scale = flush_subnormal_f32(scale);
        finite(scale.is_finite())?;
        require(scale >= 0.0)?;
        if self.frame.skinned_scale != scale {
            self.frame.skinned_scale = scale;
            self.frame.wake();
        }
        Ok(())
    }

    /// Advances XPBD and submits reactions once for the current tick. Call the host's
    /// step separately with the same `dt` after preparing all extensions.
    pub fn prepare_step(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result {
        self.advance(world, dt, scheduler, false, None)
    }

    /// Like [`Self::prepare_step`], supplying a [`SoftBodyContactListener`] for per-shape
    /// filtering, sensor detection, inverse-mass scaling, and manifold callbacks.
    pub fn prepare_step_with_listener(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        listener: &mut dyn SoftBodyContactListener,
    ) -> Result {
        self.advance(world, dt, scheduler, false, Some(listener))
    }

    /// Atomically advances this soft body and the host on the calling thread.
    pub fn step(&mut self, world: &mut World3dCore<P>, dt: f32) -> Result {
        self.step_with_scheduler(world, dt, &InlineScheduler)
    }

    /// Atomically advances both simulations using the supplied fork-join scheduler.
    pub fn step_with_scheduler(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result {
        self.advance(world, dt, scheduler, true, None)
    }

    /// Atomically advances both simulations with a [`SoftBodyContactListener`] hook.
    pub fn step_with_listener(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        listener: &mut dyn SoftBodyContactListener,
    ) -> Result {
        self.advance(world, dt, scheduler, true, Some(listener))
    }

    fn advance(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        step: bool,
        mut listener: Option<&mut (dyn SoftBodyContactListener + '_)>,
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        self.solver.tear_events.clear();
        self.solver.manifold.clear();
        finite(dt.is_finite())?;
        require((1e-8..=1e3).contains(&dt))?;
        let tick = world.step_index();
        require(self.frame.tick != Some(tick))?;

        self.staging.get_mut().copy_from(&self.frame);
        let mut solve = |world: &mut World3dCore<P>| {
            if self.config.enable_rigid_coupling && self.frame.lod_blend > 0.0 {
                world.commit_static_chunks()?;
                world.sync_queries()?;
            }
            self.solver.solve(
                world,
                &self.asset,
                self.config,
                &mut self.frame,
                dt,
                scheduler,
                listener.as_deref_mut(),
            )?;
            if step {
                world.step_with_scheduler(dt, scheduler)?;
            }
            Ok(())
        };
        let result = if self.config.enable_rigid_coupling || step {
            world.try_core_transaction(&mut self.checkpoint, solve)
        } else {
            solve(world)
        };
        if result.is_err() {
            core::mem::swap(&mut self.frame, self.staging.get_mut());
            self.solver.tear_events.clear();
            self.solver.manifold.clear();
        } else {
            self.frame.tick = Some(tick);
            if !self.solver.manifold.is_empty()
                && let Some(listener) = listener
            {
                listener.on_contact_added(&self.solver.manifold);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DistanceConstraint3d;
    use baryx_3d::{Quat, World3d};

    #[test]
    fn strict_threshold_and_wake_only_on_new_cuts() {
        let a = SoftBodyAsset3d::cloth_grid(2, 2, 1., 1., 0., 0.).unwrap();
        let mut w = World3d::new();
        let mut s = SoftBodyController3d::new(
            a,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                gravity_scale: 0.,
                allow_sleeping: true,
                sleep_time_threshold: 0.,
                max_edge_strain: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        // Pin all vertices and stretch to exactly the configured limit along X.
        for i in 0..4 {
            let mut p = s.asset.rest[i];
            p.x *= 1.5;
            s.set_particle_pin(i, p).unwrap();
        }
        s.step(&mut w, 0.01).unwrap();
        assert!(s.is_sleeping() && s.tear_events().is_empty());
        assert!(s.tear_edge(0).unwrap());
        assert!(!s.is_sleeping());
        s.step(&mut w, 0.01).unwrap();
        assert!(!s.tear_edge(0).unwrap());
        assert!(s.is_sleeping());
        assert_eq!(
            s.tear_in_sphere(Vec3::new(0., -0.5, 0.25), 0.25).unwrap(),
            1
        );
        assert!(!s.is_sleeping());
        s.set_particle_pin(3, Vec3::new(1.75, -1., 0.)).unwrap();
        s.step(&mut w, 0.01).unwrap();
        assert_eq!(
            s.tear_events(),
            &[SoftBodyTearEvent {
                edge_index: 3,
                vertices: [2, 3],
                strain: 0.75
            }]
        );
        s.step(&mut w, 0.01).unwrap();
        assert!(s.tear_events().is_empty());
    }

    #[test]
    fn later_substep_breaks_lower_id_and_events_are_sorted() {
        let asset = SoftBodyAsset3d::try_new(
            vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y],
            vec![0., 1., 0., 1.],
            vec![0.; 4],
            vec![
                DistanceConstraint3d::new([0, 1], 1., 1e6),
                DistanceConstraint3d::new([2, 3], 1., 1e6),
            ],
            vec![],
            vec![],
        )
        .unwrap();
        let mut w = World3d::new();
        let mut s = SoftBodyController3d::new(
            asset,
            BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
            SoftBodyConfig3d {
                substeps: 2,
                gravity_scale: 0.,
                damping: 0.,
                max_edge_strain: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        s.apply_particle_impulse(1, Vec3::X * 3.).unwrap();
        s.apply_particle_impulse(3, Vec3::X * 8.).unwrap();
        s.step(&mut w, 0.25).unwrap();
        assert_eq!(
            s.tear_events(),
            &[
                SoftBodyTearEvent {
                    edge_index: 0,
                    vertices: [0, 1],
                    strain: 0.75
                },
                SoftBodyTearEvent {
                    edge_index: 1,
                    vertices: [2, 3],
                    strain: 1.0
                },
            ]
        );
    }

    #[test]
    fn direct_reads_follow_restore_and_origin_shift() {
        use baryx_3d::{DigestMode, World3d, World3dSnapshot};

        let asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.2, 0.02, 1e-4, 1e-3).unwrap();
        let cfg = SoftBodyConfig3d {
            enable_rigid_coupling: false,
            allow_sleeping: true,
            sleep_time_threshold: 0.0,
            ..Default::default()
        };
        let pose0 = BodyPose3d::new(Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY);
        let mut w = World3d::new();
        let mut sb = SoftBodyController3d::new(asset.clone(), pose0, cfg).unwrap();

        let assert_canonical = |sb: &SoftBodyController3d<Vec3>| {
            let patched = sb.state_digest();
            let mut snapshot = Vec::new();
            sb.capture_state(&mut snapshot);
            sb.validate_state(&snapshot).unwrap();
            assert_eq!(patched, sb.state_digest());
        };

        // 1. Enter local frame (full store) then patch reference frame repeatedly.
        sb.set_reference_frame(pose0, 1.0 / 60.0).unwrap();
        assert_canonical(&sb);
        let pose1 = BodyPose3d::new(
            Vec3::new(0.25, 1.0, -0.1),
            Quat::from_axis_angle(Vec3::Y, 0.35).normalize(),
        );
        sb.set_reference_frame(pose1, 1.0 / 60.0).unwrap();
        assert_canonical(&sb);
        assert_eq!(sb.reference_frame(), Some(pose1));

        // 2. Set local colliders, then patch individual and full lists.
        let cols = [
            LocalCollider3d::sphere(Vec3::new(0.0, 0.2, 0.0), 0.1),
            LocalCollider3d::capsule(Vec3::ZERO, Vec3::Y * 0.3, 0.08),
        ];
        sb.set_local_colliders(&cols).unwrap();
        assert_canonical(&sb);
        sb.update_local_collider_pose(
            1,
            LocalColliderShape3d::Capsule {
                a: Vec3::new(0.05, 0.0, 0.0),
                b: Vec3::new(0.05, 0.35, 0.0),
                radius: 0.09,
            },
        )
        .unwrap();
        assert_canonical(&sb);
        sb.set_local_colliders(&cols).unwrap();
        assert_canonical(&sb);

        // 3. Patch wind, wind zones, pins, impulses, and skinned scale.
        sb.set_wind(Vec3::new(1.5, 0.0, -0.5)).unwrap();
        assert_canonical(&sb);
        let wz = [WindZone3d::Directional {
            velocity: Vec3::new(2.0, 0.0, 0.0),
        }];
        sb.set_wind_zones(&wz).unwrap();
        assert_canonical(&sb);
        sb.set_wind_zones(&[WindZone3d::Directional {
            velocity: Vec3::new(3.0, 0.5, 0.0),
        }])
        .unwrap();
        assert_canonical(&sb);
        sb.set_particle_pin(4, Vec3::new(0.2, 0.9, 0.0)).unwrap();
        assert_canonical(&sb);
        sb.clear_particle_pin(4).unwrap();
        assert_canonical(&sb);
        sb.apply_particle_impulse(4, Vec3::new(0.0, 0.02, 0.0))
            .unwrap();
        assert_canonical(&sb);
        sb.set_skinned_max_distance_multiplier(0.5).unwrap();
        assert_canonical(&sb);

        let mut payload = Vec::new();
        sb.capture_state(&mut payload);
        let mut snap = World3dSnapshot::default();
        w.capture_snapshot(&mut snap);
        let snap_digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        sb.prepare_step(&mut w, 1.0 / 60.0, &InlineScheduler)
            .unwrap();
        w.step(1.0 / 60.0).unwrap();
        let after_step_digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_ne!(after_step_digest, snap_digest);

        w.restore_snapshot(&snap).unwrap();
        sb.restore_state(&payload).unwrap();
        sb.prepare_step(&mut w, 1.0 / 60.0, &InlineScheduler)
            .unwrap();
        w.step(1.0 / 60.0).unwrap();
        assert_eq!(
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            after_step_digest
        );

        sb.shift_origin(Vec3::new(10.0, 0., 0.)).unwrap();
        w.shift_origin(Vec3::new(10.0, 0.0, 0.0)).unwrap();
        let shifted_ref = sb.reference_frame().unwrap();
        assert!((shifted_ref.p.x - (pose1.p.x - 10.0)).abs() < 1e-4);
        sb.update_local_collider_pose(
            0,
            LocalColliderShape3d::Sphere {
                center: Vec3::new(0.0, 0.25, 0.0),
                radius: 0.11,
            },
        )
        .unwrap();
        assert_canonical(&sb);
        assert!((sb.reference_frame().unwrap().p.x - (pose1.p.x - 10.0)).abs() < 1e-4);

        sb.set_particle_pin(4, Vec3::new(1.0e38, 0.0, 0.0)).unwrap();
        let before_err = sb.state_digest();
        let bad_pose = BodyPose3d::new(Vec3::new(f32::MAX, 0.0, 0.0), Quat::IDENTITY);
        assert!(sb.set_reference_frame(bad_pose, 1.0 / 60.0).is_err());
        assert_eq!(sb.state_digest(), before_err);
        sb.set_reference_frame(shifted_ref, 1.0 / 60.0).unwrap();
        assert_canonical(&sb);
    }
}
