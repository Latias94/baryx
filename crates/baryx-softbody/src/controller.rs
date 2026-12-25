use crate::{
    Result, SoftBodyAsset3d, finite, require,
    rollback::{Extension, Shared},
    solver::Solver,
    state::{Frame, Pin},
};
use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use baryx_3d::{
    Aabb3, BodyId, BodyPose3d, CoreCheckpoint3d, InlineScheduler, TaskScheduler, Vec3, World3dCore,
    WorldPos3,
};
use baryx_foundation::{fp_guard::DeterministicFpGuard, hash::CanonicalHasher};

/// Fixed simulation settings included in the rollback fingerprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyConfig3d {
    /// XPBD substeps per host tick, 1 through 1024.
    pub substeps: u32,
    /// Constraint sweeps per substep, 1 through 1024.
    pub iterations: u32,
    /// Nonnegative velocity damping rate in inverse seconds.
    pub damping: f32,
    /// Coulomb sliding coefficient.
    pub friction: f32,
    /// Fraction of incoming speed returned on impact, in [0, 1].
    pub restitution: f32,
    /// Nonnegative normal compliance in metres per newton.
    pub contact_compliance: f32,
    /// Additional skin in metres around every collision sphere.
    pub collision_margin: f32,
    /// Maximum distinct body projections per particle, 1 through 5.
    pub max_rigid_contacts_per_particle: usize,
    /// Enables particle contacts and rigid attachments.
    pub enable_rigid_coupling: bool,
    /// Enables quadratic all-pairs sphere separation, including adjacent particles.
    pub enable_self_collision: bool,
    /// Multiplier applied to host gravity before adding wind.
    pub gravity_scale: f32,
}

impl Default for SoftBodyConfig3d {
    fn default() -> Self {
        Self {
            substeps: 4,
            iterations: 2,
            damping: 0.5,
            friction: 0.4,
            restitution: 0.,
            contact_compliance: 0.,
            collision_margin: 0.001,
            max_rigid_contacts_per_particle: 2,
            enable_rigid_coupling: true,
            enable_self_collision: false,
            gravity_scale: 1.,
        }
    }
}

impl SoftBodyConfig3d {
    fn fingerprint<P: WorldPos3>(self, a: &SoftBodyAsset3d) -> Result<[u8; 32]> {
        let mut h = CanonicalHasher::new("baryx.softbody.asset.v1");
        require(
            (1..=1024).contains(&self.substeps)
                && (1..=1024).contains(&self.iterations)
                && (1..=5).contains(&self.max_rigid_contacts_per_particle),
        )?;
        for v in [
            self.substeps,
            self.iterations,
            self.max_rigid_contacts_per_particle as u32,
            self.enable_rigid_coupling as u32,
            self.enable_self_collision as u32,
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
        ] {
            h.push_f32(v)?;
            require(v >= 0.)?;
        }
        require(self.restitution <= 1.)?;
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
    shared: Arc<Shared>,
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
        let solver = Solver::new(&asset, config)?;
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

    /// Immutable rest data and render edges.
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

    /// BLAKE3 over the asset fingerprint and canonical Tier-1 wire image.
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = CanonicalHasher::new("baryx.softbody.state.v1");
        self.shared.hash(&mut h);
        h.finalize()
    }

    /// Sets a persistent world-space acceleration in metres per second squared.
    pub fn set_wind(&mut self, acceleration: Vec3) -> Result {
        finite(acceleration.is_finite())?;
        self.shared.load(&mut self.frame);
        self.frame.wind = acceleration;
        self.shared.store(&self.frame);
        Ok(())
    }

    /// Teleports a particle to a fixed world-space pin and clears its velocity.
    pub fn set_particle_pin(&mut self, i: usize, position: P) -> Result {
        require(i < self.particle_count())?;
        self.shared.load(&mut self.frame);
        let p = position.sub_to_f32(self.frame.origin);
        finite(p.is_finite())?;
        self.frame.pins[i] = Pin::Fixed(p);
        self.frame.x[i] = p;
        self.frame.previous[i] = p;
        self.frame.velocity[i] = Vec3::ZERO;
        self.frame.validate()?;
        self.shared.store(&self.frame);
        Ok(())
    }

    /// Releases either pin type. Initially fixed anchors inherit the first mobile particle's mass.
    pub fn clear_particle_pin(&mut self, i: usize) -> Result {
        self.pin(i, Pin::Free)
    }

    /// Connects a vertex to a rigid local anchor. Body liveness is checked at the next solve.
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
        self.shared.store(&self.frame);
        Ok(())
    }

    /// Advances XPBD and submits reactions once for the current tick. Call the host's
    /// step separately with the same dt after preparing all extensions.
    pub fn prepare_step(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
    ) -> Result {
        self.advance(world, dt, scheduler, false)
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
        self.advance(world, dt, scheduler, true)
    }

    fn advance(
        &mut self,
        world: &mut World3dCore<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        step: bool,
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
