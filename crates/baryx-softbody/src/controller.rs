use crate::{
    Result, SoftBodyAsset3d,
    coupling::{SoftBodyContactListener, SoftBodyManifold3d},
    finite, require,
    rollback::{Extension, Shared},
    solver::Solver,
    state::{Frame, Pin},
};
use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use baryx_3d::{
    Aabb3, BodyId, BodyPose3d, CollisionFilter, CoreCheckpoint3d, InlineScheduler, TaskScheduler,
    Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::{fp_guard::DeterministicFpGuard, hash::CanonicalHasher};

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

/// Fixed simulation settings included in the rollback fingerprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyConfig3d {
    /// XPBD substeps per host tick, 1 through 1024.
    pub substeps: u32,
    /// Constraint sweeps per substep, 1 through 1024.
    pub iterations: u32,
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
    pub pressure: f32,
    /// Automatically shifts the soft body's local origin when bounds drift past 8 m to keep f32 precision.
    pub auto_recenter_origin: bool,
    /// Allows the soft body to sleep when all movable vertices remain below `sleep_velocity_threshold`.
    pub allow_sleeping: bool,
    /// Linear speed threshold in m/s below which sleep timer accumulates (default `0.02`).
    pub sleep_velocity_threshold: f32,
    /// Continuous quiet duration in seconds required to enter sleep (default `0.5`).
    pub sleep_time_threshold: f32,
}

impl Default for SoftBodyConfig3d {
    fn default() -> Self {
        Self {
            substeps: 4,
            iterations: 2,
            damping: 0.5,
            friction: 0.4,
            restitution: 0.0,
            contact_compliance: 0.0,
            collision_margin: 0.001,
            triangle_thickness: 0.1,
            max_rigid_contacts_per_particle: 2,
            collision_filter: CollisionFilter::ALL,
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
        }
    }
}

impl SoftBodyConfig3d {
    fn fingerprint<P: WorldPos3>(self, a: &SoftBodyAsset3d) -> Result<[u8; 32]> {
        let mut h = CanonicalHasher::new("baryx.softbody.asset.v2");
        require(
            (1..=1024).contains(&self.substeps)
                && (1..=1024).contains(&self.iterations)
                && (1..=5).contains(&self.max_rigid_contacts_per_particle),
        )?;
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
        a.hash(&mut h)?;
        Ok(h.finalize())
    }
}

/// One soft body registered as a rollback extension. Keep it paired with the
/// registering world. Slice access refreshes preallocated storage after host restores.
pub struct SoftBodyController3d<P: WorldPos3 = Vec3> {
    asset: SoftBodyAsset3d,
    config: SoftBodyConfig3d,
    pub(crate) shared: Arc<Shared>,
    frame: Frame<P>,
    backup: Frame<P>,
    positions: Vec<P>,
    solver: Solver<P>,
    checkpoint: CoreCheckpoint3d<P>,
}

impl<P: WorldPos3 + 'static> SoftBodyController3d<P> {
    /// Validates the pose and settings, allocates scratch and registers a unique stable ID.
    pub fn register(
        world: &mut World3dCore<P>,
        extension_id: u32,
        asset: SoftBodyAsset3d,
        initial_pose: BodyPose3d<P>,
        config: SoftBodyConfig3d,
    ) -> Result<Self> {
        let _fp = DeterministicFpGuard::enter();
        let q = initial_pose.q;
        finite(q.is_finite() && q.dot(q).is_finite() && initial_pose.p.to_dvec3().is_finite())?;
        require(q.dot(q) > 1e-12)?;
        let hash = config.fingerprint::<P>(&asset)?;
        let frame = Frame::new(&asset, initial_pose)?;
        let shared = Arc::new(Shared::new(extension_id, hash, &frame));
        let solver = Solver::new(extension_id, &asset, config)?;
        let positions = vec![P::default(); asset.particle_count()];
        world.register_extension(Box::new(Extension {
            shared: shared.clone(),
            scratch: frame.clone(),
        }))?;
        Ok(Self {
            asset,
            config,
            shared,
            backup: frame.clone(),
            frame,
            positions,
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

    /// Number of vertices in the particle slices.
    pub fn particle_count(&self) -> usize {
        self.asset.particle_count()
    }

    /// Read-only contact manifold collected on the most recent tick.
    pub fn manifold(&self) -> &SoftBodyManifold3d {
        &self.solver.manifold
    }

    /// Returns true if the soft body is currently asleep.
    pub fn is_sleeping(&self) -> bool {
        self.shared.is_sleeping()
    }

    /// Explicitly wakes the soft body and resets its sleep timer.
    pub fn wake(&mut self) {
        self.shared.load(&mut self.frame);
        self.frame.wake();
        self.shared.store(&self.frame);
    }

    /// Current world positions in asset order.
    pub fn particle_positions(&mut self) -> &[P] {
        self.shared.load(&mut self.frame);
        for (p, &x) in self.positions.iter_mut().zip(&self.frame.x) {
            *p = self.frame.origin.add_f32(x);
        }
        &self.positions
    }

    /// Current velocities in metres per second.
    pub fn particle_velocities(&mut self) -> &[Vec3] {
        self.shared.load(&mut self.frame);
        &self.frame.velocity
    }

    /// Current world position of a single particle, reflecting host restores and origin shifts.
    pub fn particle_position(&self, index: usize) -> Result<P> {
        require(index < self.particle_count())?;
        Ok(self.shared.particle_position(index))
    }

    /// Current velocity of a single particle in metres per second, reflecting host restores.
    pub fn particle_velocity(&self, index: usize) -> Result<Vec3> {
        require(index < self.particle_count())?;
        Ok(self.shared.particle_velocity(index))
    }

    /// Copies current world positions in asset order into `out[..self.particle_count()]`
    /// without mutating controller scratch, reflecting host restores and origin shifts.
    /// Returns the number of positions written.
    pub fn read_positions(&self, out: &mut [P]) -> Result<usize> {
        let count = self.particle_count();
        require(out.len() >= count)?;
        self.shared.read_positions(count, out);
        Ok(count)
    }

    /// Copies current particle velocities in asset order into `out[..self.particle_count()]`
    /// without mutating controller scratch, reflecting host restores.
    /// Returns the number of velocities written.
    pub fn read_velocities(&self, out: &mut [Vec3]) -> Result<usize> {
        let count = self.particle_count();
        require(out.len() >= count)?;
        self.shared.read_velocities(count, out);
        Ok(count)
    }

    /// Writes particle positions relative to `origin` into `out[..self.particle_count()]`,
    /// subtracting in world precision before narrowing to `f32` to preserve precision in
    /// large `f64-world` scenes. Returns the number of positions written.
    pub fn read_positions_relative_to(&self, origin: P, out: &mut [Vec3]) -> Result<usize> {
        let count = self.particle_count();
        require(out.len() >= count)?;
        finite(origin.to_dvec3().is_finite())?;
        self.shared.read_positions_relative_to(count, origin, out)
    }

    /// World bounds including particle radii and collision skin, rounded outwards for f64 worlds.
    pub fn world_aabb(&self) -> Aabb3 {
        self.shared
            .world_aabb::<P>(&self.asset.radii, self.config.collision_margin)
    }

    /// Casts a ray against this soft body's surface triangles (`asset.faces()`) with zero allocations.
    pub fn cast_ray(
        &self,
        origin: P,
        dir: Vec3,
        max_t: f32,
    ) -> Result<Option<SoftBodyRayHit3d<P>>> {
        self.shared
            .cast_ray(self.particle_count(), &self.asset.faces, origin, dir, max_t)
    }

    /// BLAKE3 over the asset fingerprint and canonical Tier-1 wire image.
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = CanonicalHasher::new("baryx.softbody.state.v1");
        self.shared.hash(&mut h);
        h.finalize()
    }

    /// Sets a persistent world-space wind velocity in metres per second (used for per-face
    /// aerodynamic drag and lift). Wakes the soft body if the wind vector changes.
    pub fn set_wind(&mut self, wind_velocity: Vec3) -> Result {
        finite(wind_velocity.is_finite())?;
        self.shared.load(&mut self.frame);
        if self.frame.wind != wind_velocity {
            self.frame.wind = wind_velocity;
            self.frame.wake();
            self.shared.store(&self.frame);
        }
        Ok(())
    }

    /// Applies an instantaneous world-space impulse (`N*s`) to particle `i` and wakes the soft body.
    pub fn apply_particle_impulse(&mut self, i: usize, impulse: Vec3) -> Result {
        require(i < self.particle_count())?;
        finite(impulse.is_finite())?;
        self.shared.load(&mut self.frame);
        let w = match self.frame.pins[i] {
            Pin::Fixed(_) => 0.0,
            _ if self.asset.weights[i] == 0.0 => self.asset.default_inv_mass,
            _ => self.asset.weights[i],
        };
        if w > 0.0 && impulse != Vec3::ZERO {
            self.frame.velocity[i] = (self.frame.velocity[i] + impulse * w).flush_subnormal();
            self.frame.wake();
            self.frame.validate()?;
            self.shared.store(&self.frame);
        }
        Ok(())
    }

    /// Teleports a particle to a fixed world-space pin, clears its velocity, and wakes the soft body.
    pub fn set_particle_pin(&mut self, i: usize, position: P) -> Result {
        require(i < self.particle_count())?;
        self.shared.load(&mut self.frame);
        let p = position.sub_to_f32(self.frame.origin);
        finite(p.is_finite())?;
        self.frame.pins[i] = Pin::Fixed(p);
        self.frame.x[i] = p;
        self.frame.velocity[i] = Vec3::ZERO;
        self.frame.wake();
        self.frame.validate()?;
        self.shared.store(&self.frame);
        Ok(())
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
        require(i < self.particle_count())?;
        self.shared.load(&mut self.frame);
        self.frame.pins[i] = pin;
        self.frame.wake();
        self.shared.store(&self.frame);
        Ok(())
    }

    /// Updates animated world-space skinned targets and outward normals for linear `prev -> curr`
    /// substep interpolation across the next tick.
    ///
    /// `targets` may match either `asset.skinned_constraints().len()` (indexed by skinned row) or
    /// `particle_count()` (indexed by vertex ID). `normals` may match the same length, or be empty
    /// to derive averaged normals from `SkinnedConstraint3d::normal_face_indices` when `targets`
    /// supplies all mesh vertices.
    pub fn update_skinned_targets(&mut self, targets: &[P], normals: &[Vec3]) -> Result {
        let skin_n = self.asset.skinned.len();
        let part_n = self.particle_count();
        require(skin_n > 0)?;
        let by_row = targets.len() == skin_n;
        let by_vertex = targets.len() == part_n;
        require(by_row || by_vertex)?;
        let normals_empty = normals.is_empty();
        let normals_by_row = normals.len() == skin_n;
        let normals_by_vertex = normals.len() == part_n;
        require(normals_empty || normals_by_row || normals_by_vertex)?;

        self.shared.load(&mut self.frame);
        let origin = self.frame.origin;

        // Validate all incoming targets before mutating frame state.
        for (k, row) in self.asset.skinned.iter().enumerate() {
            let src_idx = if by_row { k } else { row.vertex };
            let local = targets[src_idx].sub_to_f32(origin);
            finite(local.is_finite())?;
            if !normals_empty {
                let n_idx = if normals_by_row { k } else { row.vertex };
                finite(normals[n_idx].is_finite())?;
            }
        }

        let was_init = self.frame.skinned_initialized;
        let mut moved = !was_init;
        for k in 0..skin_n {
            let src_idx = if by_row {
                k
            } else {
                self.asset.skinned[k].vertex
            };
            let local = targets[src_idx].sub_to_f32(origin).flush_subnormal();
            if was_init {
                let prev = self.frame.skinned_curr[k];
                self.frame.skinned_prev[k] = prev;
                if prev != local {
                    moved = true;
                }
            } else {
                self.frame.skinned_prev[k] = local;
            }
            self.frame.skinned_curr[k] = local;

            let n = if !normals_empty {
                let n_idx = if normals_by_row {
                    k
                } else {
                    self.asset.skinned[k].vertex
                };
                normals[n_idx].normalize_or_zero()
            } else if by_vertex && self.asset.skinned[k].normal_face_count > 0 {
                let row = self.asset.skinned[k];
                let mut sum = Vec3::ZERO;
                for fi in 0..row.normal_face_count as usize {
                    let [a, b, c] = self.asset.faces[row.normal_face_indices[fi] as usize];
                    let p0 = targets[a].sub_to_f32(origin);
                    let p1 = targets[b].sub_to_f32(origin);
                    let p2 = targets[c].sub_to_f32(origin);
                    sum += (p1 - p0).cross(p2 - p0).normalize_or_zero();
                }
                sum.normalize_or_zero()
            } else {
                Vec3::ZERO
            };
            self.frame.skinned_normals[k] = n.flush_subnormal();
        }
        self.frame.skinned_initialized = true;
        self.frame.skinned_has_prev = was_init;
        if moved {
            self.frame.wake();
        }
        self.frame.validate()?;
        self.shared.store(&self.frame);
        Ok(())
    }

    /// Sets a global multiplier (`>= 0.0`, default `1.0`) applied to every
    /// [`crate::SkinnedConstraint3d::max_distance`]. Setting `0.0` hard-skins all constrained vertices.
    pub fn set_skinned_max_distance_multiplier(&mut self, scale: f32) -> Result {
        finite(scale.is_finite())?;
        require(scale >= 0.0)?;
        self.shared.load(&mut self.frame);
        if self.frame.skinned_scale != scale {
            self.frame.skinned_scale = scale;
            self.frame.wake();
            self.shared.store(&self.frame);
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
        listener: Option<&mut (dyn SoftBodyContactListener + '_)>,
    ) -> Result {
        let _fp = DeterministicFpGuard::enter();
        finite(dt.is_finite())?;
        require((1e-8..=1e3).contains(&dt))?;
        self.shared.load(&mut self.frame);
        let tick = world.step_index();
        require(self.frame.tick != Some(tick))?;
        let mut published = false;
        let result = world.try_core_transaction(&mut self.checkpoint, |world| {
            if self.config.enable_rigid_coupling {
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
                listener,
            )?;
            self.frame.tick = Some(tick);
            // Host step digests include the just-prepared frame. Core checkpoints omit extensions.
            self.shared.publish(&self.frame, &mut self.backup);
            published = true;
            if step {
                world.step_with_scheduler(dt, scheduler)?;
            }
            Ok(())
        });
        if result.is_err() && published {
            self.shared.store(&self.backup);
        }
        result
    }
}
