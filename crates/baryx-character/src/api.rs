macro_rules! character_settings {
    ($name:ident, $shape:ty, $vec:ty, $filter:ident, $default_shape:expr, $zero_up:expr) => {
        /// Immutable controller configuration. Distances are in meters and angles in radians.
        #[derive(Clone, Debug)]
        pub struct $name {
            /// Initial solid convex shape in character-local coordinates.
            pub shape: $shape,
            /// Unit up direction (default +Y). In 2D only, zero selects top-down mode.
            pub up: $vec,
            /// Maximum walkable slope in radians, in [0, π/2). Defaults to 50 degrees.
            pub max_slope_angle: f32,
            /// Virtual mass in kilograms, used when sharing an impact with a dynamic target.
            pub mass: f32,
            /// Total push force budget in newtons. Zero disables pushing.
            pub max_strength: f32,
            /// Extra contact search distance beyond the resting band (default 0.1 m).
            pub predictive_contact_distance: f32,
            /// Fraction of penetration recovered per iteration, in [0, 1].
            pub penetration_recovery_speed: f32,
            /// Maximum motion sweeps and recovery passes, in [1, 64].
            pub max_collision_iterations: u32,
            /// Maximum active half-spaces and slide refinements, in [1, 16].
            pub max_constraint_iterations: u32,
            /// Discard residual motion after less than this many seconds remain.
            pub min_time_remaining: f32,
            /// Allowed overlap and support distance slop. Must be positive.
            pub collision_tolerance: f32,
            /// Skin gap left along the blocking normal, or along up for landing sweeps.
            pub character_padding: f32,
            /// Maximum predictive samples used to seed a solve, in [1, 256].
            pub max_num_hits: usize,
            /// Cosine threshold for merging adjacent, same-body predictive samples.
            pub hit_reduction_cos_max_angle: f32,
            /// Maximum stair lift along up.
            pub step_up: $vec,
            /// Minimum forward distance to test for walkable stair support.
            pub step_forward_test: f32,
            /// Extra landing sweep opposite up after the stair trial.
            pub step_down_extra: $vec,
            /// Maximum floor snap vector opposite up, default -0.5 m along Y.
            pub stick_to_floor_step_down: $vec,
            /// Query filter, excluding sensors by default.
            pub filter: $filter,
            /// Optional host-owned proxy omitted from all character queries.
            pub enable_inner_body: Option<BodyId>,
        }

        impl $name {
            /// Builds settings with the supplied shape and default locomotion parameters.
            pub fn new(shape: $shape) -> Self {
                Self {
                    shape,
                    up: <$vec>::Y,
                    max_slope_angle: 50. * core::f32::consts::PI / 180.,
                    mass: 70.,
                    max_strength: 100.,
                    predictive_contact_distance: 0.1,
                    penetration_recovery_speed: 1.,
                    max_collision_iterations: 8,
                    max_constraint_iterations: 8,
                    min_time_remaining: 1e-5,
                    collision_tolerance: 0.001,
                    character_padding: 0.02,
                    max_num_hits: 32,
                    hit_reduction_cos_max_angle: 0.999,
                    step_up: <$vec>::Y * 0.4,
                    step_forward_test: 0.15,
                    step_down_extra: <$vec>::Y * -0.05,
                    stick_to_floor_step_down: <$vec>::Y * -0.5,
                    filter: $filter {
                        sensor_mode: baryx_core::SensorMode::Exclude,
                        ..<$filter>::ALL
                    },
                    enable_inner_body: None,
                }
            }

            /// Changes up and redirects the configured stair and snap distances.
            pub fn with_up(mut self, up: $vec) -> Result<Self> {
                finite(up.is_finite())?;
                check(
                    ($zero_up && up == <$vec>::ZERO) || (up.length_squared() - 1.).abs() <= 1e-4,
                )?;
                self.up = up;
                self.step_up = up * self.step_up.length();
                self.step_down_extra = -up * self.step_down_extra.length();
                self.stick_to_floor_step_down = -up * self.stick_to_floor_step_down.length();
                Ok(self)
            }

            fn write_filter(&self, digest: &mut CanonicalHasher) {
                let filter = self.filter;
                digest.word(filter.collision.memberships);
                digest.word(filter.collision.filters);
                digest.word(filter.sensor_mode as u32);
                digest.word(u32::from(filter.body_types));
                digest.wide(filter.exclude_body.unwrap_or(BodyId::NULL).raw());
                for body in filter.excluded_bodies {
                    digest.wide(body.unwrap_or(BodyId::NULL).raw());
                }
                digest.wide(filter.exclude_shape.unwrap_or(ShapeId::NULL).raw());
            }

            fn tuning(&self) -> Result<Tuning<$vec>> {
                finite(self.mass.is_finite())?;
                check(self.mass > 0. && self.filter.body_types & !7 == 0)?;
                if self.enable_inner_body.is_some_and(|body| !live_body(body))
                    || self
                        .filter
                        .exclude_body
                        .is_some_and(|body| !live_body(body))
                    || self
                        .filter
                        .excluded_bodies
                        .iter()
                        .flatten()
                        .any(|&body| !live_body(body))
                    || self
                        .filter
                        .exclude_shape
                        .is_some_and(|shape| !live_shape(shape))
                {
                    return Err(PhysicsError::InvalidHandle);
                }
                Tuning {
                    up: self.up,
                    slope_cos: Tuning::<$vec>::new_slope(self.max_slope_angle)?,
                    inverse_mass: 1. / self.mass,
                    max_strength: self.max_strength,
                    predictive: self.predictive_contact_distance,
                    recovery: self.penetration_recovery_speed,
                    sweeps: self.max_collision_iterations,
                    constraints: self.max_constraint_iterations as usize,
                    min_time: self.min_time_remaining,
                    tolerance: self.collision_tolerance,
                    padding: self.character_padding,
                    max_hits: self.max_num_hits,
                    reduction_cos: self.hit_reduction_cos_max_angle,
                    step_up: self.step_up,
                    step_test: self.step_forward_test,
                    step_extra: self.step_down_extra,
                    snap: self.stick_to_floor_step_down,
                }
                .validate($zero_up)
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new($default_shape)
            }
        }
    };
}

macro_rules! controller_accessors {
    ($point:ty, $vec:ty, $shape:ty, $rotation:ty, $contact:ty) => {
        /// Overrides the stable extension ID before registration. Use distinct IDs for each controller.
        pub fn with_extension_id(mut self, id: u32) -> Self {
            self.extension_id = id;
            self
        }

        /// The origin of the active shape in world position precision.
        pub fn position(&self) -> $point {
            self.live_state().0.position
        }

        /// Teleports without clearance testing and invalidates cached support.
        pub fn set_position(&mut self, position: $point) -> Result {
            finite(Position::finite(position))?;
            self.sync_from_shared();
            self.state.position = position;
            self.reset_support();
            self.publish_shared();
            Ok(())
        }

        /// Apply authoritative position and world-space velocity. Within the
        /// distance tolerance, retain the supporting platform, contact and carry.
        /// Larger corrections detach just like [Self::set_position].
        pub fn reconcile_state(
            &mut self,
            position: $point,
            velocity: $vec,
            policy: baryx_core::ReconcilePolicy,
        ) -> Result<baryx_core::ReconcileOutcome> {
            use baryx_core::ReconcileOutcome;
            policy.validate()?;
            finite(Position::finite(position) && velocity.is_finite())?;
            self.sync_from_shared();
            let current_position = self.state.position;
            let current_velocity = (self.state.velocity + self.state.carry()).flush_subnormal();
            if !policy.allows_soft(Position::distance_squared(position, current_position), 0.) {
                self.state.position = position;
                self.reset_support();
                self.state.velocity = velocity.flush_subnormal();
                self.publish_shared();
                return Ok(ReconcileOutcome::Teleported);
            }
            if current_position == position && current_velocity == velocity {
                return Ok(ReconcileOutcome::Skipped);
            }
            let relative = velocity - self.state.carry();
            finite(relative.is_finite() && (relative + self.state.carry()).is_finite())?;
            self.state.velocity = relative.flush_subnormal();
            self.state.position = position;
            self.publish_shared();
            Ok(ReconcileOutcome::SoftReconciled)
        }

        /// Current normalized collision-shape orientation.
        pub fn rotation(&self) -> $rotation {
            self.live_state().1
        }

        /// Locomotion velocity in world axes, including any inherited support velocity.
        pub fn linear_velocity(&self) -> $vec {
            let state = self.live_state().0;
            (state.velocity + state.carry()).flush_subnormal()
        }

        /// Assigns a world-space velocity. On walkable ground, subtracts the cached carry velocity.
        pub fn set_linear_velocity(&mut self, velocity: $vec) -> Result {
            self.sync_from_shared();
            let relative = velocity - self.state.carry();
            finite(relative.is_finite() && (relative + self.state.carry()).is_finite())?;
            self.state.velocity = relative.flush_subnormal();
            self.publish_shared();
            Ok(())
        }

        /// Locomotion velocity relative to walkable ground, otherwise world velocity.
        pub fn relative_velocity(&self) -> $vec {
            self.live_state().0.velocity
        }

        /// Assigns locomotion velocity relative to walkable ground. A positive up component jumps.
        pub fn set_relative_velocity(&mut self, velocity: $vec) -> Result {
            self.sync_from_shared();
            finite(velocity.is_finite() && (velocity + self.state.carry()).is_finite())?;
            self.state.velocity = velocity.flush_subnormal();
            self.publish_shared();
            Ok(())
        }

        /// ID of the active shape in this character's palette.
        pub fn shape_id(&self) -> CharacterShapeId {
            self.live_state().0.profile
        }

        /// Active solid geometry.
        pub fn shape(&self) -> &$shape {
            &self.profiles[self.shape_id().0 as usize].shape
        }

        /// Adds a validated immutable shape for future clearance-tested swaps.
        /// Register profiles in the same order on all rollback peers.
        pub fn register_shape(&mut self, shape: $shape) -> Result<CharacterShapeId> {
            let new = profile(shape)?;
            if let Some(index) = self
                .profiles
                .iter()
                .position(|old| old.digest == new.digest)
            {
                return Ok(CharacterShapeId(index as u32));
            }
            let index =
                u32::try_from(self.profiles.len()).map_err(|_| PhysicsError::CapacityExceeded)?;
            self.ensure_shared_profile_capacity(self.profiles.len())?;
            self.profiles
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.push_shared_profile(new.digest)?;
            self.profiles.push(new);
            Ok(CharacterShapeId(index))
        }

        /// Latest support classification, refreshed by a successful update.
        pub fn ground_state(&self) -> GroundState {
            self.live_state().0.ground
        }

        /// Cached upward support contact, including steep ground if present.
        pub fn ground_contact(&self) -> Option<$contact> {
            self.live_state().0.support
        }

        /// Supporting surface normal, or zero without upward support.
        pub fn ground_normal(&self) -> $vec {
            self.live_state()
                .0
                .support
                .map_or(<$vec>::ZERO, |hit| hit.surface_normal)
        }

        /// Supporting target witness, or the character origin without support.
        pub fn ground_position(&self) -> $point {
            let state = self.live_state().0;
            state.support.map_or(state.position, |hit| hit.position)
        }

        /// Cached support velocity at the ground witness.
        pub fn ground_velocity(&self) -> $vec {
            self.live_state()
                .0
                .support
                .map_or(<$vec>::ZERO, |hit| hit.velocity)
        }

        /// Body under the latest support contact.
        pub fn ground_body(&self) -> Option<BodyId> {
            self.live_state().0.support.map(|hit| hit.body)
        }

        /// Fixture or instance under the latest support contact.
        pub fn ground_shape(&self) -> Option<ShapeId> {
            self.live_state().0.support.map(|hit| hit.shape)
        }

        /// Ground material, zero if there is no support.
        pub fn ground_material(&self) -> u32 {
            self.live_state().0.support.map_or(0, |hit| hit.material)
        }

        /// Tests an outward unit surface normal against the configured slope limit.
        pub fn is_slope_too_steep(&self, normal: $vec) -> bool {
            self.cfg.steep(normal)
        }

        /// Tests whether the cached ground and a requested displacement permit a stair trial.
        pub fn can_walk_stairs(&self, displacement: $vec) -> bool {
            motion::can_step(self.cfg, self.live_state().0, displacement)
        }

        /// Writes a standalone rollback payload, reusing the caller's buffer.
        pub fn capture_state(&self, out: &mut Vec<u8>) {
            out.clear();
            self.write_state(out);
        }

        /// Restores a payload atomically. The settings and the referenced palette entry must match.
        pub fn restore_state(&mut self, bytes: &[u8]) -> Result {
            self.read_state(bytes)
        }

        /// Appends the controller state to a canonical deterministic digest.
        pub fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
            self.write_state(hasher);
        }
    };
}

macro_rules! extension_payload {
    () => {
        fn extension_id(&self) -> u32 {
            self.extension_id
        }
        fn capture_tier1(&self, out: &mut Vec<u8>) {
            self.write_state(out);
        }
        fn restore_tier1(&mut self, bytes: &[u8]) -> Result {
            self.read_state(bytes)
        }
        fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
            self.write_state(hasher);
        }
    };
}
