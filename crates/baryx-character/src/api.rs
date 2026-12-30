macro_rules! character_settings {
    (
        $name:ident,
        $shape:ty,
        $vec:ty,
        $filter:ident,
        $back_face:ty,
        $default_shape:expr,
        $zero_up:expr
        $(, $(#[$extra_meta:meta])* $extra_field:ident : $extra_ty:ty = $extra_default:expr )*
    ) => {
        /// Controller configuration. Distances are in meters and angles in radians.
        ///
        /// Structural query/solver parameters (`predictive_contact_distance`, `character_padding`,
        /// `collision_tolerance`, `filter`, `back_face_mode`, `enable_inner_body`, etc.) are fixed
        /// at creation time and hashed into rollback headers. Locomotion parameters (`up`,
        /// `max_slope_angle`, `mass`, `max_strength`, `shape_offset`, `supporting_volume`) are
        /// snapshotted in runtime state and may be changed via setters after construction.
        #[derive(Clone, Debug)]
        pub struct $name {
            /// Initial solid convex shape in character-local coordinates.
            pub shape: $shape,
            /// Unit up direction (default +Y). In 2D only, zero selects top-down mode.
            pub up: $vec,
            /// Maximum walkable slope in radians, in `[0, π/2)`. Defaults to 50 degrees.
            pub max_slope_angle: f32,
            /// Virtual mass in kilograms, used for dynamic pushes and gravitational support weight.
            pub mass: f32,
            /// Total lateral push force budget in newtons. Zero leaves support weight intact.
            pub max_strength: f32,
            /// Local-space offset applied to the collision shape relative to `position()`.
            pub shape_offset: $vec,
            /// Optional local-space plane bounding the foot region eligible for ground support.
            /// When `None`, contacts strictly in the active shape's upper half are rejected.
            pub supporting_volume: Option<SupportingPlane<$vec>>,
            /// Extra contact search distance beyond the resting band (default 0.1 m).
            pub predictive_contact_distance: f32,
            /// Fraction of penetration recovered per 1/60 s, in `[0, 1]`.
            pub penetration_recovery_speed: f32,
            /// Maximum motion sweeps and recovery passes, in `[1, 64]`.
            pub max_collision_iterations: u32,
            /// Maximum active half-spaces and slide refinements, in `[1, 16]`.
            pub max_constraint_iterations: u32,
            /// Discard residual motion after less than this many seconds remain.
            pub min_time_remaining: f32,
            /// Allowed overlap and support distance slop. Must be positive.
            pub collision_tolerance: f32,
            /// Skin gap left along the blocking normal, or along up for landing sweeps.
            pub character_padding: f32,
            /// Maximum reduced predictive samples used to seed a solve, in `[1, 256]`.
            pub max_num_hits: usize,
            /// Cosine threshold for merging same-body near-parallel predictive samples.
            pub hit_reduction_cos_max_angle: f32,
            /// Maximum stair lift along up.
            pub step_up: $vec,
            /// Forward distance to probe past a rounded stair lip when the initial landing is steep.
            pub step_forward_test: f32,
            /// Minimum forward probe for automatic stair climbing (default 0.02 m).
            pub walk_stairs_min_step_forward: f32,
            /// Minimum cosine between desired direction and opposing steep contact normal for stair steering (default cos 75°).
            pub walk_stairs_cos_angle_forward_contact: f32,
            /// Extra landing sweep opposite up after the stair trial.
            pub step_down_extra: $vec,
            /// Maximum floor snap vector opposite up, default -0.5 m along Y.
            pub stick_to_floor_step_down: $vec,
            /// Back-face culling policy for single-sided surfaces.
            pub back_face_mode: $back_face,
            /// Query filter, excluding sensors by default.
            pub filter: $filter<'static>,
            /// Runtime body handles excluded in addition to the static filter and proxy.
            pub excluded_bodies: alloc::vec::Vec<BodyId>,
            /// Optional host-owned kinematic proxy omitted from all character queries.
            pub enable_inner_body: Option<BodyId>,
            /// Optional primary fixture handle on `enable_inner_body` updated when `set_shape` succeeds.
            pub enable_inner_body_shape: Option<ShapeId>,
            /// Enable Jolt-style enhanced internal edge removal across multi-triangle mesh and slab seams.
            /// Defaults to `false` for backward-compatible deterministic behavior.
            pub enhanced_internal_edge_removal: bool,
            /// Bidirectional knockback settings against fast or heavy dynamic bodies.
            /// Disabled by default (`enable_dynamic_knockback: false`).
            pub knockback: KnockbackSettings,
            $(
                $(#[$extra_meta])*
                pub $extra_field: $extra_ty,
            )*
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
                    shape_offset: <$vec>::ZERO,
                    supporting_volume: None,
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
                    walk_stairs_min_step_forward: 0.02,
                    walk_stairs_cos_angle_forward_contact: 0.258_819_04,
                    step_down_extra: <$vec>::Y * -0.05,
                    stick_to_floor_step_down: <$vec>::Y * -0.5,
                    back_face_mode: <$back_face>::CollideWithBackFaces,
                    filter: $filter {
                        sensor_mode: baryx_core::SensorMode::Exclude,
                        ..<$filter>::ALL
                    },
                    excluded_bodies: alloc::vec::Vec::new(),
                    enable_inner_body: None,
                    enable_inner_body_shape: None,
                    enhanced_internal_edge_removal: false,
                    knockback: KnockbackSettings::default(),
                    $(
                        $extra_field: $extra_default,
                    )*
                }
            }

            /// Changes up and redirects the configured stair and snap distances.
            pub fn with_up(mut self, up: $vec) -> Result<Self> {
                finite(up.is_finite())?;
                check(
                    ($zero_up && up == <$vec>::ZERO) || (up.length_squared() - 1.).abs() <= 1e-4,
                )?;
                self.up = up;
                // Zero up suspends the assists without discarding their configured lengths.
                if up != <$vec>::ZERO {
                    self.step_up = up * self.step_up.length();
                    self.step_down_extra = -up * self.step_down_extra.length();
                    self.stick_to_floor_step_down = -up * self.stick_to_floor_step_down.length();
                }
                Ok(self)
            }

            fn exclusions(&self) -> impl Iterator<Item = BodyId> + '_ {
                self.filter.excluded_bodies.iter().chain(&self.excluded_bodies).copied()
            }

            fn write_filter(&self, digest: &mut CanonicalHasher) {
                let filter = self.filter;
                digest.word(filter.collision.memberships);
                digest.word(filter.collision.filters);
                digest.word(filter.sensor_mode as u32);
                digest.word(u32::from(filter.body_types));
                digest.wide(filter.exclude_body.unwrap_or(BodyId::NULL).raw());
                digest.wide((filter.excluded_bodies.len() + self.excluded_bodies.len()) as u64);
                for body in self.exclusions() {
                    digest.wide(body.raw());
                }
                digest.wide(filter.exclude_shape.unwrap_or(ShapeId::NULL).raw());
            }

            pub(crate) fn split_tuning(&self) -> Result<(StaticConfig, DynamicTuning<$vec>)> {
                finite(self.mass.is_finite())?;
                check(self.mass > 0. && self.filter.body_types & !7 == 0)?;
                if self.enable_inner_body.is_some_and(|body| !live_body(body))
                    || self
                        .enable_inner_body_shape
                        .is_some_and(|shape| !live_shape(shape))
                    || self
                        .filter
                        .exclude_body
                        .is_some_and(|body| !live_body(body))
                    || self.exclusions().any(|body| !live_body(body))
                    || self
                        .filter
                        .exclude_shape
                        .is_some_and(|shape| !live_shape(shape))
                {
                    return Err(PhysicsError::InvalidHandle);
                }
                if self.enable_inner_body_shape.is_some() && self.enable_inner_body.is_none() {
                    return Err(PhysicsError::InvalidParameter);
                }
                let static_cfg = StaticConfig {
                    predictive: self.predictive_contact_distance,
                    recovery: self.penetration_recovery_speed,
                    sweeps: self.max_collision_iterations,
                    constraints: self.max_constraint_iterations as usize,
                    min_time: self.min_time_remaining,
                    tolerance: self.collision_tolerance,
                    padding: self.character_padding,
                    max_hits: self.max_num_hits,
                    reduction_cos: self.hit_reduction_cos_max_angle,
                    step_test: self.step_forward_test,
                    min_step_forward: self.walk_stairs_min_step_forward,
                    cos_angle_forward_contact: self.walk_stairs_cos_angle_forward_contact,
                }
                .validate()?;
                let dynamic_cfg = DynamicTuning {
                    up: self.up,
                    slope_cos: Tuning::<$vec>::new_slope(self.max_slope_angle)?,
                    mass: self.mass,
                    max_strength: self.max_strength,
                    shape_offset: self.shape_offset,
                    supporting_volume: self.supporting_volume,
                    step_up: self.step_up,
                    step_extra: self.step_down_extra,
                    snap: self.stick_to_floor_step_down,
                    enhanced_internal_edge_removal: self.enhanced_internal_edge_removal,
                    knockback: self.knockback,
                }
                .validate($zero_up)?;
                Ok((static_cfg, dynamic_cfg))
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
    ($point:ty, $vec:ty, $shape:ty, $rotation:ty, $contact:ty, $zero_up:expr,
        $(#[$as_peer:meta])* $peer:ident) => {
        $(#[$as_peer])*
        pub fn as_peer(&self, id: u64) -> $peer<'_, P> {
            let offset = self.rotation.rotate(self.state.params.shape_offset);
            $peer {
                id,
                shape: self.shape(),
                position: self.state.position.shifted(offset),
                rotation: self.rotation,
                linear_velocity: self.linear_velocity(),
                padding: self.static_cfg.padding,
                mass: self.mass(),
            }
        }

        /// Assigns a stable peer identifier for character-vs-character self-exclusion.
        pub fn with_peer_id(mut self, id: u64) -> Self {
            if self.state.peer_id != Some(id) {
                self.state.peer_id = Some(id);
                if self.state.support_contact().is_some_and(|c| c.peer == Some(id)) {
                    self.state.detach();
                }
                self.active_contacts.entries.retain(|c| c.peer != Some(id));
            }
            self
        }

        /// Returns the configured peer identifier, if any.
        pub fn peer_id(&self) -> Option<u64> {
            self.state.peer_id
        }

        /// The origin of the character in world position precision.
        pub fn position(&self) -> $point {
            self.state.position
        }

        /// Teleports without clearance testing and invalidates cached support and active contacts.
        pub fn set_position(&mut self, position: $point) -> Result {
            finite(Position::finite(position))?;
            self.state.position = position;
            self.reset_support();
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
            let rotation = self.rotation();
            self.reconcile_state_with_rotation(position, rotation, velocity, policy)
        }

        /// Apply authoritative position, orientation, and world-space velocity.
        /// Within position and angular tolerances, retains cached support, carry, and active contacts.
        /// Larger corrections follow [`baryx_core::ReconcilePolicy::on_exceed_threshold`]:
        /// [`baryx_core::OverThresholdAction::Teleport`] teleports and detaches support (call
        /// `refresh_contacts` to re-ground immediately), while
        /// [`baryx_core::OverThresholdAction::RejectWithoutMutation`] returns
        /// [`baryx_core::ReconcileOutcome::ExceededThreshold`] without mutating the character.
        pub fn reconcile_state_with_rotation(
            &mut self,
            position: $point,
            rotation: $rotation,
            velocity: $vec,
            policy: baryx_core::ReconcilePolicy,
        ) -> Result<baryx_core::ReconcileOutcome> {
            use baryx_core::{OverThresholdAction, ReconcileOutcome};
            policy.validate()?;
            let rotation = validate_rotation(rotation)?;
            finite(Position::finite(position) && velocity.is_finite())?;
            let current_position = self.state.position;
            let current_rotation = self.rotation;
            let current_velocity = (self.state.velocity + self.state.carry()).flush_subnormal();
            let angular_error = rotation_distance(rotation, current_rotation);
            if !policy.allows_soft(
                Position::distance_squared(position, current_position),
                angular_error,
            ) {
                if policy.on_exceed_threshold == OverThresholdAction::RejectWithoutMutation {
                    return Ok(ReconcileOutcome::ExceededThreshold);
                }
                self.state.position = position;
                self.rotation = rotation;
                self.reset_support();
                self.state.velocity = velocity.flush_subnormal();
                return Ok(ReconcileOutcome::Teleported);
            }
            if current_position == position
                && current_rotation == rotation
                && current_velocity == velocity
            {
                return Ok(ReconcileOutcome::Skipped);
            }
            let relative = velocity - self.state.carry();
            finite(relative.is_finite() && (relative + self.state.carry()).is_finite())?;
            self.state.velocity = relative.flush_subnormal();
            self.state.position = position;
            self.rotation = rotation;
            Ok(ReconcileOutcome::SoftReconciled)
        }

        /// Current normalized collision-shape orientation.
        pub fn rotation(&self) -> $rotation {
            self.rotation
        }

        /// Sets the collision-shape orientation directly without clearance testing.
        pub fn set_rotation(&mut self, rotation: $rotation) -> Result {
            let rotation = validate_rotation(rotation)?;
            self.rotation = rotation;
            Ok(())
        }

        /// Active up vector (or zero in 2D top-down mode).
        pub fn up(&self) -> $vec {
            self.state.params.up
        }

        /// Updates the character's up axis and realigns stair/snap directions atomically.
        pub fn set_up(&mut self, up: $vec) -> Result {
            finite(up.is_finite())?;
            check(($zero_up && up == <$vec>::ZERO) || (up.length_squared() - 1.).abs() <= 1e-4)?;
            let unit_up = up.normalize_or_zero();
            let mut next = self.state.params;
            next.up = unit_up;
            if unit_up != <$vec>::ZERO {
                next.step_up = unit_up * next.step_up.length();
                next.step_extra = -unit_up * next.step_extra.length();
                next.snap = -unit_up * next.snap.length();
            }
            let validated = next.validate($zero_up)?;
            self.state.params = validated;
            self.reset_support();
            Ok(())
        }

        /// Active maximum walkable slope angle in radians.
        pub fn max_slope_angle(&self) -> f32 {
            baryx_foundation::math::acos(self.state.params.slope_cos)
        }

        /// Updates the maximum walkable slope angle in radians, in `[0, π/2)`.
        pub fn set_max_slope_angle(&mut self, angle: f32) -> Result {
            let slope_cos = Tuning::<$vec>::new_slope(angle)?;
            self.state.params.slope_cos = slope_cos;
            if let Some(contact) = self.state.support_contact()
                && matches!(
                    self.state.ground,
                    GroundState::OnGround | GroundState::OnSteepGround
                )
            {
                let cfg = self.state.tuning(self.static_cfg);
                if cfg.steep(contact.surface_normal) {
                    self.state.ground = GroundState::OnSteepGround;
                } else {
                    self.state.ground = GroundState::OnGround;
                }
            }
            Ok(())
        }

        /// Active virtual mass in kilograms.
        pub fn mass(&self) -> f32 {
            self.state.params.mass
        }

        /// Updates the virtual mass in kilograms (must be finite and strictly positive).
        pub fn set_mass(&mut self, mass: f32) -> Result {
            finite(mass.is_finite())?;
            check(mass > 0. && (1. / mass).is_finite())?;
            self.state.params.mass = mass;
            Ok(())
        }

        /// Active lateral push strength budget in newtons.
        pub fn max_strength(&self) -> f32 {
            self.state.params.max_strength
        }

        /// Updates the lateral push strength budget in newtons (`>= 0`, zero disables pushing).
        pub fn set_max_strength(&mut self, max_strength: f32) -> Result {
            finite(max_strength.is_finite())?;
            check(max_strength >= 0.)?;
            self.state.params.max_strength = max_strength;
            Ok(())
        }

        /// Active local-space shape offset relative to `position()`.
        pub fn shape_offset(&self) -> $vec {
            self.state.params.shape_offset
        }

        /// Updates the local-space collision shape offset relative to `position()`.
        pub fn set_shape_offset(&mut self, offset: $vec) -> Result {
            finite(offset.is_finite() && offset.length_squared().is_finite())?;
            self.state.params.shape_offset = offset.flush_subnormal();
            Ok(())
        }

        /// Active optional local-space ground-support bounding plane.
        pub fn supporting_volume(&self) -> Option<SupportingPlane<$vec>> {
            self.state.params.supporting_volume
        }

        /// Updates the optional local-space ground-support bounding plane.
        pub fn set_supporting_volume(&mut self, plane: Option<SupportingPlane<$vec>>) -> Result {
            let validated = plane.map(SupportingPlane::validate).transpose()?;
            self.state.params.supporting_volume = validated;
            Ok(())
        }

        /// Returns whether enhanced internal edge removal is active on mesh and slab seams.
        pub fn enhanced_internal_edge_removal(&self) -> bool {
            self.state.params.enhanced_internal_edge_removal
        }

        /// Enables or disables Jolt-style enhanced internal edge removal across multi-triangle and slab seams.
        pub fn set_enhanced_internal_edge_removal(&mut self, enabled: bool) {
            self.state.params.enhanced_internal_edge_removal = enabled;
        }

        /// Active dynamic-body knockback policy.
        pub fn knockback_settings(&self) -> KnockbackSettings {
            self.state.params.knockback
        }

        /// Updates the dynamic-body knockback policy after validating all parameters.
        pub fn set_knockback_settings(&mut self, settings: KnockbackSettings) -> Result {
            let validated = settings.validate()?;
            self.state.params.knockback = validated;
            Ok(())
        }

        /// Locomotion velocity in world axes, including any inherited support velocity.
        pub fn linear_velocity(&self) -> $vec {
            let state = self.state;
            (state.velocity + state.carry()).flush_subnormal()
        }

        /// Assigns a world-space velocity. On walkable ground, subtracts the cached carry velocity.
        pub fn set_linear_velocity(&mut self, velocity: $vec) -> Result {
            let relative = velocity - self.state.carry();
            finite(relative.is_finite() && (relative + self.state.carry()).is_finite())?;
            self.state.velocity = relative.flush_subnormal();
            Ok(())
        }

        /// Locomotion velocity relative to walkable ground, otherwise world velocity.
        pub fn relative_velocity(&self) -> $vec {
            self.state.velocity
        }

        /// Assigns locomotion velocity relative to walkable ground. A positive up component jumps.
        pub fn set_relative_velocity(&mut self, velocity: $vec) -> Result {
            finite(velocity.is_finite() && (velocity + self.state.carry()).is_finite())?;
            self.state.velocity = velocity.flush_subnormal();
            Ok(())
        }

        /// ID of the active shape in this character's palette.
        pub fn shape_id(&self) -> CharacterShapeId {
            self.state.profile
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
            self.profiles
                .try_reserve(1)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            self.profiles.push(new);
            Ok(CharacterShapeId(index))
        }

        /// Latest support classification, refreshed by a successful update or `refresh_contacts`.
        pub fn ground_state(&self) -> GroundState {
            self.state.ground
        }

        /// Cached upward support contact, including steep ground if present.
        pub fn ground_contact(&self) -> Option<$contact> {
            self.state.support_contact()
        }

        /// Supporting surface normal, or zero without upward support.
        pub fn ground_normal(&self) -> $vec {
            self.state
                .support_contact()
                .map_or(<$vec>::ZERO, |hit| hit.surface_normal)
        }

        /// Supporting target witness, or the character origin without support.
        pub fn ground_position(&self) -> $point {
            let state = self.state;
            state
                .support_contact()
                .map_or(state.position, |hit| hit.position)
        }

        /// Cached support velocity at the ground witness.
        pub fn ground_velocity(&self) -> $vec {
            self.state
                .support_contact()
                .map_or(<$vec>::ZERO, |hit| hit.velocity)
        }

        /// Body under the latest support contact.
        pub fn ground_body(&self) -> Option<BodyId> {
            self.state
                .support_contact()
                .filter(|hit| hit.peer.is_none())
                .map(|hit| hit.body)
        }

        /// Fixture or instance under the latest support contact.
        pub fn ground_shape(&self) -> Option<ShapeId> {
            self.state
                .support_contact()
                .filter(|hit| hit.peer.is_none())
                .map(|hit| hit.shape)
        }

        /// Ground material, zero if there is no support.
        pub fn ground_material(&self) -> u32 {
            self.state.support_contact().map_or(0, |hit| hit.material)
        }

        /// Contacts recorded by the latest update, refresh, or restore.
        pub fn active_contacts(&self) -> &[$contact] {
            self.active_contacts.as_slice()
        }

        /// Number of active contacts in live synchronized state.
        pub fn active_contact_count(&self) -> usize {
            self.active_contacts().len()
        }

        /// Reads the `index`-th active contact from live synchronized state.
        pub fn active_contact(&self, index: usize) -> Option<$contact> {
            self.active_contacts().get(index).copied()
        }

        /// Copies all live synchronized active contacts into `out`, reusing its capacity.
        pub fn copy_active_contacts(&self, out: &mut Vec<$contact>) {
            out.clear();
            out.extend_from_slice(self.active_contacts());
        }

        /// Returns whether the character collided with `body` during the latest update.
        pub fn has_collided_with(&self, body: BodyId) -> bool {
            self.active_contacts()
                .iter()
                .any(|c| c.peer.is_none() && c.body == body)
        }

        /// Returns whether the character collided with peer character `peer_id` during the latest update.
        pub fn has_collided_with_peer(&self, peer_id: u64) -> bool {
            self.active_contacts()
                .iter()
                .any(|c| c.peer == Some(peer_id))
        }

        /// Returns whether the latest contact gather exceeded `max_num_hits` after hit reduction.
        pub fn max_hits_exceeded(&self) -> bool {
            self.state.max_hits_exceeded
        }

        /// Tests an outward unit surface normal against the active slope limit.
        pub fn is_slope_too_steep(&self, normal: $vec) -> bool {
            let state = self.state;
            state.tuning(self.static_cfg).steep(normal)
        }

        /// Tests whether the cached ground, active steep/riser contacts, and desired
        /// horizontal displacement permit a stair trial.
        pub fn can_walk_stairs(&self, displacement: $vec) -> bool {
            motion::can_step(
                self.state.tuning(self.static_cfg),
                self.state,
                self.active_contacts(),
                displacement,
            )
        }

        /// Writes a standalone portable binary rollback payload, reusing the caller's buffer.
        ///
        /// For local ring-buffer rollback without serialization overhead, prefer
        /// `capture_snapshot` / `restore_snapshot`.
        pub fn capture_state(&self, out: &mut Vec<u8>) {
            out.clear();
            self.write_state(out);
        }

        /// Encodes the controller's portable binary checkpoint into `out`, reusing its capacity.
        ///
        /// Equivalent to [`Self::capture_state`], matching the binary wire naming on `World`.
        pub fn encode_binary_state(&self, out: &mut Vec<u8>) {
            self.capture_state(out);
        }

        /// Restores a portable binary payload atomically. The structural settings and referenced
        /// shape profile must match.
        ///
        /// For local ring-buffer rollback without deserialization overhead, prefer
        /// `capture_snapshot` / `restore_snapshot`.
        pub fn restore_state(&mut self, bytes: &[u8]) -> Result {
            self.read_state(bytes)
        }

        /// Decodes and atomically restores a portable binary checkpoint from `bytes`.
        ///
        /// Equivalent to [`Self::restore_state`], matching the binary wire naming on `World`.
        pub fn decode_binary_state(&mut self, bytes: &[u8]) -> Result {
            self.restore_state(bytes)
        }

        /// Appends the controller state to a canonical deterministic digest.
        pub fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
            self.write_state(hasher);
        }

        /// Checks a detached checkpoint without touching the controller or scratch buffers.
        pub fn validate_state(&self, bytes: &[u8]) -> Result {
            self.decode(bytes).map(|_| ())
        }
        /// Hashes the complete controller checkpoint on the stack.
        pub fn state_digest(&self) -> [u8; 32] {
            let mut hash = CanonicalHasher::new("baryx.character.state.v1");
            self.encode_deterministic(&mut hash);
            hash.finalize()
        }
        /// Whether the last committed motion tick encountered an unresolved pinch.
        pub fn is_crushed(&self) -> bool {
            self.state.crushed
        }
    };
    // The forwarding arms retain each dimension's documentation. Neither depends on precision.
    (@update $vector:ty, $view:ty, $peer:ident, $commands:ident, $validate:ident,
        $settings:ident, $velocity:ident, $input:ty, $output:ty;
        $(#[$instant:meta])* update_ground_velocity;
        $(#[$predicted:meta])* update_ground_velocity_for_step;
        $(#[$animation:meta])* update_with_root_motion;
        $(#[$sync_inner_body:meta])* sync_inner_body;
        $(#[$refresh_contacts:meta])* refresh_contacts;
        $(#[$refresh_contacts_with:meta])* refresh_contacts_with;
        $(#[$update:meta])* update;
        $(#[$extended_update:meta])* extended_update;
        $(#[$walk_stairs:meta])* walk_stairs;
        $(#[$stick_to_floor:meta])* stick_to_floor;
    ) => {
        $(#[$instant])*
        pub fn update_ground_velocity(&mut self, query: &$view) -> Result {
            $velocity { query, peers: &[] }.refresh(&mut self.state, &mut self.active_contacts, None)
        }

        $(#[$predicted])*
        pub fn update_ground_velocity_for_step(&mut self, query: &$view, dt: f32) -> Result {
            finite(dt.is_finite())?;
            check((1e-8..=1e3).contains(&dt))?;
            $velocity { query, peers: &[] }.refresh(&mut self.state, &mut self.active_contacts, Some(dt))
        }

        $(#[$animation])*
        pub fn update_with_root_motion(
            &mut self,
            dt: f32,
            gravity: $vector,
            input: $input,
            query: &$view,
            commands: &mut $commands<P>,
        ) -> Result<$output> {
            self.update_with_root_motion_with(
                dt, gravity, input, query, &[], &mut DefaultContactListener, commands,
            )
        }

        $(#[$sync_inner_body])*
        pub fn sync_inner_body(
            &mut self,
            query: &$view,
            commands: &mut $commands<P>,
        ) -> Result {
            self.validate_proxy(query)?;
            let proxy = self.prepare_proxy_sync(query, self.state.profile)?;
            self.emit_proxy_sync(proxy, commands, false);
            Ok(())
        }

        $(#[$refresh_contacts])*
        pub fn refresh_contacts(&mut self, query: &$view) -> Result {
            self.refresh_contacts_with(query, &[], &mut DefaultContactListener)
        }

        $(#[$refresh_contacts_with])*
        pub fn refresh_contacts_with(
            &mut self,
            query: &$view,
            peers: &[$peer<'_, P>],
            listener: &mut impl CharacterContactListener<$vector, P>,
        ) -> Result {
            self.validate_proxy(query)?;
            $validate(peers)?;
            self.current_motion(query, peers)?.refresh(listener)
        }

        $(#[$update])*
        pub fn update(
            &mut self,
            dt: f32,
            gravity: $vector,
            query: &$view,
            commands: &mut $commands<P>,
        ) -> Result {
            self.extended_update(dt, gravity, UpdateSettings::UNASSISTED, query, commands)
        }

        /// Runs recovery, sliding and pushing with optional peer characters and a contact listener.
        #[allow(clippy::too_many_arguments)]
        pub fn update_with(
            &mut self,
            dt: f32,
            gravity: $vector,
            query: &$view,
            peers: &[$peer<'_, P>],
            listener: &mut impl CharacterContactListener<$vector, P>,
            commands: &mut $commands<P>,
        ) -> Result {
            self.extended_update_with(
                dt,
                gravity,
                UpdateSettings::UNASSISTED,
                query,
                peers,
                listener,
                commands,
            )
        }

        $(#[$extended_update])*
        pub fn extended_update(
            &mut self,
            dt: f32,
            gravity: $vector,
            settings: $settings,
            query: &$view,
            commands: &mut $commands<P>,
        ) -> Result {
            self.extended_update_with(
                dt,
                gravity,
                settings,
                query,
                &[],
                &mut DefaultContactListener,
                commands,
            )
        }

        $(#[$walk_stairs])*
        pub fn walk_stairs(&mut self, displacement: $vector, query: &$view) -> Result<bool> {
            self.walk_stairs_with(displacement, query, &[], &mut DefaultContactListener)
        }

        /// Applies the same peer filtering and contact listener as an extended update.
        pub fn walk_stairs_with(
            &mut self,
            displacement: $vector,
            query: &$view,
            peers: &[$peer<'_, P>],
            listener: &mut impl CharacterContactListener<$vector, P>,
        ) -> Result<bool> {
            self.validate_proxy(query)?;
            $validate(peers)?;
            self.current_motion(query, peers)?
                .stairs(displacement, listener)
        }

        $(#[$stick_to_floor])*
        pub fn stick_to_floor(&mut self, query: &$view) -> Result<bool> {
            self.stick_to_floor_with(query, &[], &mut DefaultContactListener)
        }

        /// Applies the same peer filtering and contact listener as an extended update.
        pub fn stick_to_floor_with(
            &mut self,
            query: &$view,
            peers: &[$peer<'_, P>],
            listener: &mut impl CharacterContactListener<$vector, P>,
        ) -> Result<bool> {
            self.validate_proxy(query)?;
            $validate(peers)?;
            self.current_motion(query, peers)?.snap(listener)
        }
    };

    (@actions $vector:ty, $view:ty, $peer:ident, $commands:ident, $validate:ident,
        $ledge:ident, $surface:ident, $swimming:ty;
        $(#[$sample:meta])* sample_swimming_state;
        $(#[$buoyancy:meta])* apply_buoyancy;
        $(#[$set_shape:meta])* set_shape;
        $(#[$set_shape_with_tolerance:meta])* set_shape_with_tolerance;
        $(#[$try_switch_shape_with_offset:meta])* try_switch_shape_with_offset;
        $(#[$probe_ledge:meta])* probe_ledge;
    ) => {
        $(#[$sample])*
        pub fn sample_swimming_state(
            &self, surface: &$surface<P>, settings: SwimmingSettings,
        ) -> Result<$swimming> {
            Ok(self.immersion(surface, settings)?.swimming)
        }

        $(#[$buoyancy])*
        pub fn apply_buoyancy(
            &mut self, dt: f32, gravity: $vector, surface: &$surface<P>, settings: SwimmingSettings,
        ) -> Result<$swimming> {
            finite(dt.is_finite() && gravity.is_finite())?;
            check((1e-8..=1e3).contains(&dt))?;
            self.immersion(surface, settings)?.apply(&mut self.state, dt, gravity)
        }

        $(#[$set_shape])*
        pub fn set_shape(&mut self, id: CharacterShapeId, query: &$view) -> Result<bool> {
            self.set_shape_with_tolerance(id, self.static_cfg.tolerance, None, query)
        }

        $(#[$set_shape_with_tolerance])*
        pub fn set_shape_with_tolerance(
            &mut self,
            id: CharacterShapeId,
            max_penetration_depth: f32,
            dt: Option<f32>,
            query: &$view,
        ) -> Result<bool> {
            self.set_shape_with_listener(
                id,
                max_penetration_depth,
                dt,
                query,
                &[],
                &mut DefaultContactListener,
            )
        }

        /// Applies the same peer filtering and contact listener as an extended update.
        pub fn set_shape_with_listener(
            &mut self,
            id: CharacterShapeId,
            max_penetration_depth: f32,
            dt: Option<f32>,
            query: &$view,
            peers: &[$peer<'_, P>],
            listener: &mut impl CharacterContactListener<$vector, P>,
        ) -> Result<bool> {
            self.validate_proxy(query)?;
            $validate(peers)?;
            if let Some(dt) = dt {
                finite(dt.is_finite())?;
                check((1e-8..=1e3).contains(&dt))?;
            }
            let Some(state) = self.current_motion(query, peers)?.stage_shape(
                id,
                max_penetration_depth,
                dt,
                listener,
            )?
            else {
                return Ok(false);
            };
            self.scratch.commit_contacts(&mut self.active_contacts);
            self.state = state;
            Ok(true)
        }

        /// Queues the new proxy shape on success. With a time step, any change in
        /// foot height uses a kinematic target. Otherwise it uses an immediate pose.
        pub fn set_shape_with_commands(
            &mut self,
            id: CharacterShapeId,
            max_penetration_depth: f32,
            dt: Option<f32>,
            query: &$view,
            commands: &mut $commands<P>,
        ) -> Result<bool> {
            self.validate_proxy(query)?;
            let proxy = self.prepare_proxy_sync(query, id)?;
            let swapped = self.set_shape_with_tolerance(id, max_penetration_depth, dt, query)?;
            if swapped {
                self.emit_proxy_sync(proxy, commands, dt.is_some());
            }
            Ok(swapped)
        }

        $(#[$try_switch_shape_with_offset])*
        pub fn try_switch_shape_with_offset(
            &mut self,
            id: CharacterShapeId,
            max_offset: f32,
            max_penetration_depth: f32,
            query: &$view,
        ) -> Result<Option<$vector>> {
            finite(max_offset.is_finite() && max_penetration_depth.is_finite())?;
            check(max_offset >= 0.0 && max_penetration_depth >= 0.0)?;
            self.validate_proxy(query)?;
            self.current_motion(query, &[])?
                .switch(id, max_offset, max_penetration_depth)
        }

        $(#[$probe_ledge])*
        pub fn probe_ledge(
            &mut self,
            forward: $vector,
            settings: LedgeProbeSettings,
            query: &$view,
        ) -> Result<Option<$ledge<P>>> {
            self.validate_proxy(query)?;
            self.current_motion(query, &[])?.ledge(forward, settings)
        }
    };
}
macro_rules! rollback_payload {
    ($point:ty) => {
        fn capture_state(&self, out: &mut Vec<u8>) {
            self.write_state(out);
        }
        fn validate_state(&self, bytes: &[u8]) -> Result {
            Self::validate_state(self, bytes)
        }
        fn restore_state(&mut self, bytes: &[u8]) -> Result {
            self.read_state(bytes)
        }
        fn shift_origin(&mut self, delta: $point) -> Result {
            Self::shift_origin(self, delta)
        }
        fn encode_deterministic(&self, hasher: &mut CanonicalHasher) {
            self.write_state(hasher);
        }
    };
}
