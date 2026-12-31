use crate::{
    ClothProxySkinning3d, HairGridConfig3d, LocalCollider3d, LocalColliderShape3d,
    LocalSpaceConfig3d, PlasticityConfig3d, RenderStrandBinding3d, Result, SoftBodyAsset3d,
    SoftBodyLod3d, TearMode, WindZone3d,
    coupling::{SoftBodyContactListener, SoftBodyManifold3d},
    finite,
    hair::rod_world_influence,
    local_collider::{DEFAULT_MAX_LOCAL_COLLIDERS, LocalColliderState},
    require,
    solver::Solver,
    state::{Frame, Pin, effective_split_capacity, flush_quat, is_bit_set, mark_edge_torn},
    tearing::{base_vertex, is_dyn_edge_torn, split_vertex_at_edge},
    view::FrameView,
    wind::DEFAULT_MAX_WIND_ZONES,
};
use alloc::{boxed::Box, vec, vec::Vec};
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
    }
    fn capture_state(&self, out: &mut Vec<u8>) {
        self.frame.capture(&self.asset, &self.fingerprint, out);
    }
    fn validate_state(&self, bytes: &[u8]) -> Result {
        self.stage_snapshot(bytes)
    }
    fn restore_state(&mut self, bytes: &[u8]) -> Result {
        self.stage_snapshot(bytes)?;
        core::mem::swap(&mut self.frame, self.staging.get_mut());
        self.solver.topology_dirty = true;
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

    fn stage_snapshot(&self, bytes: &[u8]) -> Result {
        let mut stage = self
            .staging
            .try_borrow_mut()
            .map_err(|_| baryx_3d::PhysicsError::InvalidParameter)?;
        stage.decode_checked(&self.asset, &self.fingerprint, bytes)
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
mod drivers;
mod forces;
mod targets;

/// Host-owned soft body. Capture and restore it alongside the rigid world.
pub struct SoftBodyController3d<P: WorldPos3 = Vec3> {
    asset: SoftBodyAsset3d,
    config: SoftBodyConfig3d,
    fingerprint: [u8; 32],
    staging: RefCell<Frame<P>>,
    pub(crate) frame: Frame<P>,
    positions: Vec<P>,
    velocities: Vec<Vec3>,
    solver: Box<Solver<P>>,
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
        let solver = Box::new(Solver::new(&asset, config)?);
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
            self.solver.topology_dirty = true;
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
            self.solver.topology_dirty = true;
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
            self.solver.topology_dirty = true;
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
