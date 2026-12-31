//! Three-tier `SolverSets`, `BodySlot` metadata, `Softness`, and `SolverConfig` (ADR-0004, ADR-0007).

use alloc::{collections::BinaryHeap, sync::Arc, vec::Vec};
use baryx_foundation::error::PhysicsError;
use baryx_foundation::math::{flush_subnormal_f32, max_zero_f32};
use baryx_foundation::simd::SimdMode;
use core::cmp::Reverse;

/// Sentinel index indicating an absent intrusive link or unassigned solver slot.
pub const NULL_INDEX: u32 = u32::MAX;

/// Static solver set index (always `0`).
pub const SET_STATIC: u32 = 0;

/// Awake solver set index containing all active dynamic and kinematic bodies (always `1`).
pub const SET_AWAKE: u32 = 1;

/// Disabled body set index (always `2`, used by rollback-safe ragdolls and pooled entities).
pub const SET_DISABLED: u32 = 2;

/// First solver set index available for per-island sleeping body sets (`>= 3`).
pub const FIRST_SLEEPING_SET: u32 = 3;

/// Angular slop tolerance (2 degrees, matching Box2D's `angularSlop`) used for unilateral
/// passive angular joint-limit sleep checks instead of comparing radians directly against
/// meter-scale `linear_slop`.
pub const ANGULAR_SLEEP_TOLERANCE: f32 = core::f32::consts::PI / 90.0;

/// Rigid-body mobility classification.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum BodyType {
    /// Infinite-mass immovable body (zero velocity, never sleeps/wakes).
    #[default]
    Static = 0,
    /// Infinite-mass user-driven body with velocity (colored like static, read-only in solver).
    Kinematic = 1,
    /// Finite-mass simulated body integrated and solved by TGS Soft.
    Dynamic = 2,
}

/// Compact `u32` body flag bitmask.
pub mod body_flags {
    /// Body is allowed to enter a sleeping island when velocity stays below threshold.
    pub const ENABLE_SLEEP: u32 = 1 << 0;
    /// Body uses continuous swept CCD (`LinearCast`) in addition to speculative contacts.
    pub const IS_BULLET: u32 = 1 << 1;
    /// Body rotation is locked (`inv_inertia == 0.0`).
    pub const FIXED_ROTATION: u32 = 1 << 2;
    /// Body was quarantined by the NaN/Inf firewall.
    pub const QUARANTINED: u32 = 1 << 3;
    /// Body transform was teleported directly by the user since the previous step.
    pub const TELEPORTED: u32 = 1 << 4;
    /// Body is currently disabled (resides in `SET_DISABLED`).
    pub const DISABLED: u32 = 1 << 5;
    /// Explicitly supplied 2D mass and inertia survive fixture replacement.
    pub const MASS_OVERRIDE: u32 = 1 << 6;
}

/// Six lock bits, translation in the low three bits and angular locks in the high three.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LockedAxes3d(pub u8);
impl LockedAxes3d {
    /// Free motion.
    pub const NONE: Self = Self(0);
    /// Disable all translation.
    pub const TRANSLATION_LOCKED: Self = Self(7);
    /// Disable all rotation.
    pub const ROTATION_LOCKED: Self = Self(56);
    /// Prevent translation and rotation.
    pub const ALL_LOCKED: Self = Self(63);
    /// Whether all requested axes are locked.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    /// Ignore unknown bits.
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL_LOCKED.0)
    }
    /// Lock translation along the X axis.
    pub const LOCK_LIN_X: Self = Self(1);
    /// Lock translation along the Y axis.
    pub const LOCK_LIN_Y: Self = Self(2);
    /// Lock translation along the Z axis.
    pub const LOCK_LIN_Z: Self = Self(4);
    /// Lock rotation along the X axis.
    pub const LOCK_ANG_X: Self = Self(8);
    /// Lock rotation along the Y axis.
    pub const LOCK_ANG_Y: Self = Self(16);
    /// Lock rotation along the Z axis.
    pub const LOCK_ANG_Z: Self = Self(32);
}
impl core::ops::BitOr for LockedAxes3d {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}
impl core::ops::BitAnd for LockedAxes3d {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}
impl core::ops::BitOrAssign for LockedAxes3d {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}
impl core::ops::BitAndAssign for LockedAxes3d {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Tier-0 body directory entry. One 4 KiB page holds 256 slots.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BodySlot {
    /// Owning solver set.
    pub set_index: u32,
    /// Position in the dense set.
    pub local_index: u32,
    /// Mobility (2), live (1), locks (6), behavior (23), from least significant bit.
    pub type_and_flags: u32,
    /// Attached shapes.
    pub shape_count: u32,
}
const _: () = assert!(core::mem::size_of::<BodySlot>() == 16);
impl Default for BodySlot {
    fn default() -> Self {
        Self {
            set_index: SET_STATIC,
            local_index: NULL_INDEX,
            type_and_flags: body_flags::ENABLE_SLEEP << 9,
            shape_count: 0,
        }
    }
}
impl BodySlot {
    /// Decoded mobility class.
    pub fn body_type(self) -> BodyType {
        match self.type_and_flags & 3 {
            1 => BodyType::Kinematic,
            2 => BodyType::Dynamic,
            _ => BodyType::Static,
        }
    }
    /// Changes only mobility.
    pub fn set_body_type(&mut self, value: BodyType) {
        self.type_and_flags = (self.type_and_flags & !3) | value as u32;
    }
    /// Whether the slot is live.
    pub fn is_alive(self) -> bool {
        self.type_and_flags & 4 != 0
    }
    /// Marks the slot live or vacant.
    pub fn set_alive(&mut self, value: bool) {
        self.type_and_flags = (self.type_and_flags & !4) | ((value as u32) << 2);
    }
    /// Locked degrees of freedom.
    pub fn locked_axes(self) -> LockedAxes3d {
        LockedAxes3d::from_bits_truncate((self.type_and_flags >> 3) as u8)
    }
    /// Replaces the six motion locks.
    pub fn set_locked_axes(&mut self, value: LockedAxes3d) {
        self.type_and_flags = (self.type_and_flags & !(63 << 3)) | (((value.0 & 63) as u32) << 3);
    }
    /// Behavior bits in body_flags coordinates.
    pub fn flags(self) -> u32 {
        self.type_and_flags >> 9
    }
    /// Replaces the low 23 behavior bits.
    pub fn set_flags(&mut self, value: u32) {
        self.type_and_flags = (self.type_and_flags & 511) | (value << 9);
    }
}

/// Dense awake bodies and their hot states.
#[derive(Clone, Debug)]
pub struct AwakeBodySet<Sim, State> {
    /// Global body indices for local-to-global repair.
    pub body_indices: Vec<u32>,
    /// Dense simulation data.
    pub sims: Vec<Sim>,
    /// Hot solver states.
    pub states: Vec<State>,
}
impl<Sim, State> Default for AwakeBodySet<Sim, State> {
    fn default() -> Self {
        Self {
            body_indices: Vec::new(),
            sims: Vec::new(),
            states: Vec::new(),
        }
    }
}
impl<Sim, State> AwakeBodySet<Sim, State> {
    /// Appends a body and returns its local index.
    pub fn push(&mut self, body: u32, sim: Sim, state: State) -> u32 {
        let local = self.body_indices.len() as u32;
        self.body_indices.push(body);
        self.sims.push(sim);
        self.states.push(state);
        local
    }
    /// Removes a local entry. Returns the relocated body and its new index, if any.
    pub fn swap_remove(&mut self, local: u32) -> Option<(u32, u32)> {
        let i = local as usize;
        if i >= self.body_indices.len() || i >= self.sims.len() || i >= self.states.len() {
            return None;
        }
        self.body_indices.swap_remove(i);
        self.sims.swap_remove(i);
        self.states.swap_remove(i);
        self.body_indices.get(i).map(|&body| (body, local))
    }
}
/// Dense bodies without any solver states.
#[derive(Clone, Debug)]
pub struct DenseBodySet<Sim> {
    /// Global body indices for local-to-global repair.
    pub body_indices: Vec<u32>,
    /// Dense simulation data.
    pub sims: Vec<Sim>,
}
impl<Sim> Default for DenseBodySet<Sim> {
    fn default() -> Self {
        Self {
            body_indices: Vec::new(),
            sims: Vec::new(),
        }
    }
}
impl<Sim> DenseBodySet<Sim> {
    /// Appends a body and returns its local index.
    pub fn push(&mut self, body: u32, sim: Sim) -> u32 {
        let local = self.body_indices.len() as u32;
        self.body_indices.push(body);
        self.sims.push(sim);
        local
    }
    /// Removes a local entry. Returns the relocated body and its new index, if any.
    pub fn swap_remove(&mut self, local: u32) -> Option<(u32, u32)> {
        let i = local as usize;
        if i >= self.body_indices.len() || i >= self.sims.len() {
            return None;
        }
        self.body_indices.swap_remove(i);
        self.sims.swap_remove(i);
        self.body_indices.get(i).map(|&body| (body, local))
    }
}
/// Shared directory of immutable sleeping slabs, indexed relative to FIRST_SLEEPING_SET.
pub type SleepingDirectory<L> = Arc<Vec<Option<Arc<L>>>>;

/// Fixed dense sets and an independently shareable Tier-0 directory of frozen islands.
#[derive(Clone, Debug)]
pub struct SolverSets<Sim, State, SleepSlab> {
    /// Immovable bodies.
    pub static_set: DenseBodySet<Sim>,
    /// Parked bodies.
    pub disabled_set: DenseBodySet<Sim>,
    /// Active dynamic and kinematic bodies.
    pub awake_set: AwakeBodySet<Sim, State>,
    sleeping_sets: SleepingDirectory<SleepSlab>,
    vacant: BinaryHeap<Reverse<u32>>,
    vacancies_valid: bool,
}

impl<S, T, L> Default for SolverSets<S, T, L> {
    fn default() -> Self {
        Self {
            static_set: Default::default(),
            disabled_set: Default::default(),
            awake_set: Default::default(),
            sleeping_sets: Arc::default(),
            vacant: BinaryHeap::new(),
            vacancies_valid: true,
        }
    }
}
impl<S, T, L> SolverSets<S, T, L> {
    /// Borrow the shared sleeping slab directory.
    pub fn sleeping_directory(&self) -> &SleepingDirectory<L> {
        &self.sleeping_sets
    }
    /// Mutating directory slots invalidates the cached list of vacant indices.
    pub fn sleeping_directory_mut(&mut self) -> &mut SleepingDirectory<L> {
        self.vacancies_valid = false;
        &mut self.sleeping_sets
    }
    /// Shares the directory in O(1). The destination keeps its own reusable vacancy buffer.
    pub fn copy_sleeping_into(&self, dst: &mut Self) {
        if !Arc::ptr_eq(&self.sleeping_sets, &dst.sleeping_sets) {
            dst.replace_sleeping_directory(self.sleeping_sets.clone());
        }
    }

    /// Installs a captured directory, returning the old root for possible reuse.
    pub fn replace_sleeping_directory(
        &mut self,
        root: SleepingDirectory<L>,
    ) -> SleepingDirectory<L> {
        self.vacancies_valid = false;
        core::mem::replace(&mut self.sleeping_sets, root)
    }

    /// Copies a snapshot and recycles uniquely owned storage from the displaced directory
    /// without growing `roots` or `slabs` beyond their pre-reserved capacities.
    pub fn copy_sleeping_into_pooled(
        &self,
        dst: &mut Self,
        roots: &mut Vec<SleepingDirectory<L>>,
        slabs: &mut Vec<Arc<L>>,
    ) {
        if Arc::ptr_eq(&self.sleeping_sets, &dst.sleeping_sets) {
            return;
        }
        let mut old = dst.replace_sleeping_directory(self.sleeping_sets.clone());
        if let Some(slots) = Arc::get_mut(&mut old) {
            for mut slab in slots.drain(..).flatten() {
                if slabs.len() < slabs.capacity() && Arc::get_mut(&mut slab).is_some() {
                    slabs.push(slab);
                }
            }
            if roots.len() < roots.capacity() && slots.capacity() > 0 {
                roots.push(old);
            }
        }
    }

    /// Detaches a shared directory into a pooled root before a batch of takes or allocations.
    ///
    /// Prefers a pooled root whose backing capacity already fits `self.sleeping_sets.len()`
    /// so steady-state writes avoid heap reallocations.
    pub fn prepare_sleeping_write(&mut self, roots: &mut Vec<SleepingDirectory<L>>) {
        let root = &mut self.sleeping_sets;
        if Arc::get_mut(root).is_none() {
            let min_cap = root.len().max(1);
            let mut spare = if let Some(pos) = roots.iter().rposition(|r| r.capacity() >= min_cap) {
                roots.swap_remove(pos)
            } else {
                roots.pop().unwrap_or_default()
            };
            Arc::make_mut(&mut spare).clone_from(root.as_ref());
            *root = spare;
        }
    }

    /// Prewarms the derived vacancy heap for a directory of up to `slots` entries.
    pub fn try_reserve_sleeping_vacancies(&mut self, slots: usize) -> Result<(), PhysicsError> {
        crate::check_dense_len(slots)?;
        self.vacant
            .try_reserve(slots.saturating_sub(self.vacant.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)
    }

    fn refresh_vacancies(&mut self) {
        if self.vacancies_valid {
            return;
        }
        self.vacant.clear();
        self.vacant.extend(
            self.sleeping_sets
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| slot.is_none().then_some(Reverse(i as u32))),
        );
        self.vacancies_valid = true;
    }
    /// Freezes an island into the lowest vacant slot. Only external edits require a rescan.
    pub fn alloc_sleeping_set(&mut self, slab: impl Into<Arc<L>>) -> u32 {
        self.refresh_vacancies();
        let slots = Arc::make_mut(&mut self.sleeping_sets);
        if let Some(Reverse(index)) = self.vacant.pop() {
            slots[index as usize] = Some(slab.into());
            return FIRST_SLEEPING_SET + index;
        }
        if slots.len() >= (NULL_INDEX - FIRST_SLEEPING_SET) as usize {
            return NULL_INDEX;
        }
        let set = FIRST_SLEEPING_SET + slots.len() as u32;
        slots.push(Some(slab.into()));
        set
    }
    /// Edit an occupied slab through copy-on-write without invalidating the vacancy heap.
    pub fn sleeping_set_mut(&mut self, set: u32) -> Option<&mut L>
    where
        L: Clone,
    {
        let i = set.checked_sub(FIRST_SLEEPING_SET)? as usize;
        self.sleeping_sets.get(i)?.as_ref()?;
        let slots = Arc::make_mut(&mut self.sleeping_sets);
        Some(Arc::make_mut(slots[i].as_mut()?))
    }
    /// Detaches one frozen island, leaving existing snapshots intact.
    pub fn take_sleeping_set(&mut self, set: u32) -> Option<Arc<L>> {
        let i = set.checked_sub(FIRST_SLEEPING_SET)? as usize;
        self.sleeping_sets.get(i)?.as_ref()?;
        self.refresh_vacancies();
        self.vacant.push(Reverse(i as u32));
        Arc::make_mut(&mut self.sleeping_sets)[i].take()
    }
}

/// Box2D v3 / Box3D Soft Step constraint compliance coefficients for substep duration `h` (ADR-0007).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Softness {
    /// Velocity bias rate (`omega / a1`).
    pub bias_rate: f32,
    /// Compliant effective mass scale (`a2 / (1 + a2)`).
    pub mass_scale: f32,
    /// Impulse decay scale (`1 / (1 + a2)`).
    pub impulse_scale: f32,
}

impl Softness {
    /// Rigid (zero-compliance) softness used when `hertz == 0.0`.
    pub const RIGID: Self = Self {
        bias_rate: 0.0,
        mass_scale: 1.0,
        impulse_scale: 0.0,
    };

    /// Structural joint preset for Push, followed by rigid velocity projection
    /// in Relax. At 240 Hz this preserves the bias fraction of a critically
    /// damped 60 Hz row while reducing static compliance by a factor of 1.44.
    /// The higher cap is specific to bilateral joints, never contacts.
    #[inline]
    pub fn rigid_joint(h: f32) -> Self {
        Self::from_hertz_zeta_with_cap(72.0, 1.2, h, 0.30)
    }

    /// Derives Soft Step parameters from frequency `hertz` (capped at `1 / (8 * h)`),
    /// damping ratio `zeta >= 0`, and substep duration `h > 0`.
    #[inline]
    pub fn from_hertz_zeta(hertz: f32, zeta: f32, h: f32) -> Self {
        Self::from_hertz_zeta_with_cap(hertz, zeta, h, 0.125)
    }

    /// Derives Soft Step parameters with an explicit Nyquist cap fraction `max_hertz_ratio / h`
    /// (e.g. `0.125` for dynamic–dynamic contacts and `0.25` for 2× stiffer static contacts).
    #[inline]
    pub fn from_hertz_zeta_with_cap(hertz: f32, zeta: f32, h: f32, max_hertz_ratio: f32) -> Self {
        if !hertz.is_finite()
            || !zeta.is_finite()
            || !h.is_finite()
            || !max_hertz_ratio.is_finite()
            || hertz <= 0.0
            || h <= 0.0
            || max_hertz_ratio <= 0.0
        {
            return Self::RIGID;
        }
        let zeta = max_zero_f32(zeta);
        let max_hertz = max_hertz_ratio / h;
        let clamped_hertz = if hertz < max_hertz { hertz } else { max_hertz };
        let omega = core::f32::consts::TAU * clamped_hertz;
        let a1 = (2.0 * zeta) + (h * omega);
        if a1 <= 1.0e-20 || !a1.is_finite() {
            return Self::RIGID;
        }
        let a2 = (h * omega) * a1;
        let bias_rate = flush_subnormal_f32(omega / a1);
        if !bias_rate.is_finite() {
            return Self::RIGID;
        }
        if !a2.is_finite() {
            // Positive overflow: take the limit without evaluating infinity times zero.
            return Self {
                bias_rate,
                ..Self::RIGID
            };
        }
        let a3 = 1.0 / (1.0 + a2);
        Self {
            bias_rate,
            mass_scale: flush_subnormal_f32(a2 * a3),
            impulse_scale: flush_subnormal_f32(a3),
        }
    }

    /// Maximum effective contact frequency fraction (`f_eff * h <= 0.25`) that preserves
    /// unconditional discrete TGS Soft passivity across arbitrary mass ratios and series stacks.
    pub const PASSIVE_MAX_HERTZ_RATIO: f32 = 0.25;

    /// Dimensionless compliance-to-bias floor `1 / (2 * pi * 0.25)^2 = 4 / pi^2` corresponding
    /// to [`Self::PASSIVE_MAX_HERTZ_RATIO`].
    pub const PASSIVE_MIN_INV_HW2: f32 = 1.0
        / ((core::f32::consts::TAU * Self::PASSIVE_MAX_HERTZ_RATIO)
            * (core::f32::consts::TAU * Self::PASSIVE_MAX_HERTZ_RATIO));

    /// Scales compliance (`impulse_scale / mass_scale`) toward `target_compliance` while
    /// enforcing the discrete TGS Soft passivity floor `f_eff <= max_hertz_ratio / h`.
    ///
    /// Only restricts further stiffening (`target_compliance < 1.0`); an input whose effective
    /// frequency already exceeds `max_hertz_ratio / h` is returned unchanged. Preserves
    /// `bias_rate`, keeps `mass_scale + impulse_scale ≈ 1` (within f32 rounding), and never
    /// flushes a positive `impulse_scale` down to `0.0`.
    #[inline]
    pub fn scale_compliance_capped(
        self,
        target_compliance: f32,
        h: f32,
        max_hertz_ratio: f32,
    ) -> Self {
        if !target_compliance.is_finite()
            || !h.is_finite()
            || !max_hertz_ratio.is_finite()
            || target_compliance <= 0.0
            || target_compliance >= 1.0
            || h <= 0.0
            || max_hertz_ratio <= 0.0
            || self.mass_scale <= 0.0
            || self.impulse_scale <= 0.0
            || self.bias_rate <= 0.0
        {
            return self;
        }
        let c_h = if max_hertz_ratio == Self::PASSIVE_MAX_HERTZ_RATIO {
            Self::PASSIVE_MIN_INV_HW2 * h
        } else {
            let max_hw = core::f32::consts::TAU * max_hertz_ratio;
            (1.0 / (max_hw * max_hw)) * h
        };
        let floor = (c_h * (self.bias_rate * self.mass_scale)) / self.impulse_scale;
        if !floor.is_finite() {
            return self;
        }
        let eff = if target_compliance > floor {
            target_compliance
        } else {
            floor
        };
        if eff >= 1.0 {
            return self;
        }
        let denom = self.mass_scale + eff * self.impulse_scale;
        if denom <= 1.0e-20 || !denom.is_finite() {
            return self;
        }
        let scale = 1.0 / denom;
        let mass_scale = flush_subnormal_f32(self.mass_scale * scale);
        let impulse_scale = flush_subnormal_f32(self.impulse_scale * (eff * scale));
        if impulse_scale <= 0.0 {
            return self;
        }
        Self {
            bias_rate: self.bias_rate,
            mass_scale,
            impulse_scale,
        }
    }
}

/// Unified TGS Soft solver & sleeping tuning parameters shared across 2D and 3D worlds.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SolverConfig {
    /// Number of TGS Soft substeps per fixed `step(dt)` call (default: `4`).
    pub substeps: u32,
    /// Collect the six diagnostic stage digests.
    pub enable_determinism_log: bool,
    /// Additional substeps requested for a connected component.
    pub extra_substeps: u32,
    /// Extra solver iterations requested for a connected component.
    pub extra_solver_iterations: u32,
    /// Dynamic–dynamic contact stiffness frequency in Hz (default: `30.0`).
    pub contact_hertz: f32,
    /// Contact damping ratio `zeta` (default: `10.0`, overdamped for rock-solid stacks).
    pub contact_damping_ratio: f32,
    /// Multiplier applied to `contact_hertz` for dynamic–static contacts (default: `2.0`).
    pub static_hertz_multiplier: f32,
    /// Maximum position-correction push speed in m/s (default: `3.0`).
    pub max_contact_push_speed: f32,
    /// Minimum normal approach speed (m/s) before restitution activates (default: `1.0`).
    pub restitution_threshold: f32,
    /// Minimum normal approach speed (m/s) required to emit a `ContactEventKind::Hit`
    /// event when `enable_hit_events` is set (default: `0.0`, matching v0.3 behavior).
    pub hit_event_speed_threshold: f32,
    /// Enables multi-pass restitution impulse propagation through touching chains (e.g.
    /// Newton's cradle) when set to `true` (default: `false`, preserving v0.3 bit-parity).
    pub enable_restitution_propagation: bool,
    /// Number of restitution propagation passes when [`Self::enable_restitution_propagation`]
    /// is enabled (default: `1`, valid `1..=64`).
    pub restitution_iterations: u32,
    /// Enables dynamic continuous collision detection sweeps (default: `true`, matching v0.3).
    pub enable_dynamic_ccd: bool,
    /// Enables post-CCD wall-first dirty-frontier position projection for moving kinematic
    /// boundaries (default: `true`).
    ///
    /// **Principle:** After discrete TGS Soft substeps and chronological CCD, runs up to 16
    /// iterations of active-set non-linear Gauss-Seidel (NGS) position projection starting from
    /// moving kinematic walls outward, followed by a wall recast on projected bodies. When no
    /// dynamic body penetrates a moving kinematic wall beyond `linear_slop`, iteration 0 exits
    /// immediately with zero dynamic propagation.
    ///
    /// **When to keep `true` (default):** Moving kinematic crushers, compactors, tight elevators,
    /// or dense rotating tumblers where strict wall containment (`<= linear_slop` excess, zero
    /// escapes) is required even under heavy multi-layer dynamic piles.
    ///
    /// **When to set `false`:** Scenes with many moving kinematic bodies where Box2D v3 / Box3D /
    /// Jolt-style pure TGS Soft + speculative contacts + bullet CCD is preferred (relying on thick
    /// walls, higher `substeps`, or motorized dynamic bodies) for peak throughput and zero
    /// position-only post-CCD overrides.
    pub enable_kinematic_containment: bool,
    /// Speculative contact margin in meters (default: `0.02`).
    pub speculative_distance: f32,
    /// Linear slop tolerance in meters (default: `0.005`).
    pub linear_slop: f32,
    /// Maximum linear speed (m/s) for a body to qualify as resting (default: `0.05`).
    pub sleep_linear_threshold: f32,
    /// Maximum angular speed (rad/s) for a body to qualify as resting (default: `0.05`).
    pub sleep_angular_threshold: f32,
    /// Continuous rest duration (seconds) required to put an island to sleep (default: `0.5`).
    pub sleep_time_threshold: f32,
    /// Width- and worker-count-invariant inline serial cutoff for sparse graph colors (ADR-0007).
    pub min_parallel_color_constraints: usize,
    /// Runtime SIMD backend selection mode.
    pub simd_mode: SimdMode,
    /// Enables persistent FeatureId warm starting (default: `true`).
    pub enable_warm_starting: bool,
    /// Enables island sleeping (default: `true`).
    pub enable_sleeping: bool,
}

impl SolverConfig {
    /// Fat-AABB hysteresis margin for the awake dynamic broadphase tree, shared
    /// across 2D and 3D worlds. Always covers at least `2x` [`Self::speculative_distance`]
    /// (floored at `0.04 m`) so raising `speculative_distance` never starves tree hysteresis.
    #[inline]
    pub fn awake_bvh_margin(&self) -> f32 {
        let scaled = self.speculative_distance * 2.0;
        if scaled > 0.04 { scaled } else { 0.04 }
    }

    /// Squared local-anchor proximity threshold for warm-start fallback matching
    /// when topological feature IDs change under an unchanged contact normal.
    #[inline]
    pub fn warm_start_anchor_tol_sq(&self) -> f32 {
        self.linear_slop * self.linear_slop
    }

    /// Check the shared solver parameter ranges before changing a world.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        let a = [
            self.contact_hertz,
            self.contact_damping_ratio,
            self.static_hertz_multiplier,
            self.max_contact_push_speed,
            self.restitution_threshold,
            self.hit_event_speed_threshold,
            self.speculative_distance,
            self.linear_slop,
            self.sleep_linear_threshold,
            self.sleep_angular_threshold,
            self.sleep_time_threshold,
        ];
        if !a.iter().all(|v| v.is_finite()) {
            return Err(PhysicsError::NonFinite);
        }
        if !(a.iter().all(|&v| (0.0..=1e8).contains(&v))
            && self.contact_hertz > 0.
            && self.static_hertz_multiplier > 0.
            && (1..=64).contains(&self.substeps)
            && self.extra_substeps <= 64
            && self.extra_solver_iterations <= 64
            && (1..=64).contains(&self.restitution_iterations))
        {
            return Err(PhysicsError::InvalidParameter);
        }
        Ok(())
    }
}
impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            substeps: 4,
            enable_determinism_log: false,
            extra_substeps: 0,
            extra_solver_iterations: 0,
            contact_hertz: 30.0,
            contact_damping_ratio: 10.0,
            static_hertz_multiplier: 2.0,
            max_contact_push_speed: 3.0,
            restitution_threshold: 1.0,
            hit_event_speed_threshold: 0.0,
            enable_restitution_propagation: false,
            restitution_iterations: 1,
            enable_dynamic_ccd: true,
            enable_kinematic_containment: true,
            speculative_distance: 0.02,
            linear_slop: 0.005,
            sleep_linear_threshold: 0.05,
            sleep_angular_threshold: 0.05,
            sleep_time_threshold: 0.5,
            min_parallel_color_constraints: 32,
            simd_mode: SimdMode::Auto,
            enable_warm_starting: true,
            enable_sleeping: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_axis_masks_ignore_reserved_bits_and_compose() {
        use LockedAxes3d as A;
        fn hashable<T: core::hash::Hash>() {}
        hashable::<A>();
        const ALL: A = A::from_bits_truncate(u8::MAX);
        assert_eq!(ALL, A::ALL_LOCKED);
        let mut locks = A::LOCK_LIN_X | A::LOCK_LIN_Y | A::LOCK_LIN_Z;
        assert_eq!(locks, A::TRANSLATION_LOCKED);
        assert!(!locks.contains(A::LOCK_LIN_X | A::LOCK_ANG_X));
        locks |= A::LOCK_ANG_X | A::LOCK_ANG_Y | A::LOCK_ANG_Z;
        assert_eq!(locks, ALL);
        assert!(locks.contains(A::ROTATION_LOCKED));
        locks &= A::ROTATION_LOCKED;
        assert_eq!(locks, A::ROTATION_LOCKED);
        assert_eq!(locks & A::TRANSLATION_LOCKED, A::NONE);
        assert_eq!(A::from_bits_truncate(0xc1), A::LOCK_LIN_X);
    }

    #[test]
    fn sleeping_directory_replacement_recycles_only_exclusive_storage() {
        let mut sets = SolverSets::<(), (), u32>::default();
        sets.try_reserve_sleeping_vacancies(4).unwrap();
        let first = FIRST_SLEEPING_SET;
        for i in 0..4 {
            assert_eq!(sets.alloc_sleeping_set(i), first + i);
        }
        sets.take_sleeping_set(first + 3);
        Arc::get_mut(sets.sleeping_directory_mut()).unwrap()[1] = None;
        assert_eq!(sets.alloc_sleeping_set(9), first + 1);
        let mut snap = SolverSets::default();
        snap.replace_sleeping_directory(Arc::new(Vec::with_capacity(4)));
        let (mut roots, mut slabs) = (Vec::with_capacity(4), Vec::with_capacity(4));
        let spare = Arc::as_ptr(&snap.sleeping_sets);
        sets.copy_sleeping_into_pooled(&mut snap, &mut roots, &mut slabs);
        sets.prepare_sleeping_write(&mut roots);
        assert_eq!(Arc::as_ptr(&sets.sleeping_sets), spare);
        assert_eq!(sets.alloc_sleeping_set(10), first + 3);
        assert!(snap.sleeping_sets[3].is_none());
        snap.copy_sleeping_into_pooled(&mut sets, &mut roots, &mut slabs);
        assert_eq!(slabs, [Arc::new(10)]);
        assert!(roots[0].is_empty());
        assert_eq!(sets.alloc_sleeping_set(11), first + 3);
        sets.replace_sleeping_directory(Arc::new(alloc::vec![None, Some(Arc::new(2)), None]));
        assert_eq!(sets.alloc_sleeping_set(12), first);
        assert_eq!(sets.alloc_sleeping_set(13), first + 2);
        assert_eq!(sets.sleeping_sets[1].as_deref(), Some(&2));
    }

    #[test]
    fn copy_sleeping_into_pooled_skips_zero_cap_roots_and_respects_pool_capacity() {
        let mut sets = SolverSets::<(), (), u32>::default();
        for i in 0..4 {
            sets.alloc_sleeping_set(i);
        }
        let mut roots: Vec<SleepingDirectory<u32>> = Vec::with_capacity(2);
        let wide = Arc::new(Vec::with_capacity(8));
        let wide_ptr = Arc::as_ptr(&wide);
        roots.push(wide);
        let mut slabs: Vec<Arc<u32>> = Vec::with_capacity(1);

        // Fresh default snapshots have 0-capacity roots; capturing into many of them must
        // neither push 0-capacity roots nor reallocate `roots`.
        let roots_cap = roots.capacity();
        for _ in 0..8 {
            let mut fresh = SolverSets::default();
            sets.copy_sleeping_into_pooled(&mut fresh, &mut roots, &mut slabs);
        }
        assert_eq!(roots.len(), 1);
        assert_eq!(roots.capacity(), roots_cap);
        assert_eq!(Arc::as_ptr(&roots[0]), wide_ptr);

        // Even if a narrower root sits at the tail of `roots`, `prepare_sleeping_write` picks
        // the wide root (`capacity >= root.len()`) via `rposition` + `swap_remove`.
        let narrow = Arc::new(Vec::with_capacity(1));
        roots.push(narrow);
        let snap = sets.clone();
        sets.prepare_sleeping_write(&mut roots);
        assert_eq!(Arc::as_ptr(&sets.sleeping_sets), wide_ptr);
        assert_eq!(roots.len(), 1);

        // Recycling more exclusive slabs than `slabs.capacity()` must never reallocate `slabs`.
        sets.alloc_sleeping_set(99);
        sets.alloc_sleeping_set(100);
        let slabs_cap = slabs.capacity();
        snap.copy_sleeping_into_pooled(&mut sets, &mut roots, &mut slabs);
        assert_eq!(slabs.len(), 1);
        assert_eq!(slabs.capacity(), slabs_cap);
        assert_eq!(roots.len(), 2);
        assert_eq!(roots.capacity(), roots_cap);
    }

    #[test]
    fn softness_overflow_uses_finite_limit() {
        let s = Softness::from_hertz_zeta_with_cap(60.0, 1.2e38, 1.0 / 240.0, 0.25);
        assert!(s.bias_rate.is_finite());
        assert_eq!(s.mass_scale, 1.0);
        assert_eq!(s.impulse_scale, 0.0);
        // A large cap can overflow a2 while the bias remains nonzero.
        let s = Softness::from_hertz_zeta_with_cap(1.0e19, 0., 1., 1.0e19);
        assert_eq!(
            s,
            Softness {
                bias_rate: 1.,
                ..Softness::RIGID
            }
        );
    }

    #[test]
    fn softness_preserves_partition_of_unity_and_caps_frequency() {
        let s = Softness::from_hertz_zeta(30.0, 10.0, 1.0 / 240.0);
        let h = 1.0_f32 / 240.0;
        let omega = core::f32::consts::TAU * (0.125 / h);
        let a1 = 20.0 + h * omega;
        let a2 = (h * omega) * a1;
        let a3 = 1.0 / (1.0 + a2);
        assert_eq!(s.bias_rate.to_bits(), (omega / a1).to_bits());
        assert_eq!(s.mass_scale.to_bits(), (a2 * a3).to_bits());
        assert_eq!(s.impulse_scale.to_bits(), a3.to_bits());
        assert!(((s.mass_scale + s.impulse_scale) - 1.0).abs() < 1.0e-6);
        assert!(s.bias_rate > 0.0);

        // Excessive frequency is capped at `1 / (8 * h)` (`30 Hz` when `h = 1/240`).
        let capped = Softness::from_hertz_zeta(10_000.0, 10.0, 1.0 / 240.0);
        assert_eq!(s, capped);
    }

    #[test]
    fn softness_scale_compliance_capped_enforces_quarter_nyquist_passivity_floor() {
        let h = 1.0_f32 / 240.0;
        let dyn_soft = Softness::from_hertz_zeta(30.0, 10.0, h);
        let stat_soft = Softness::from_hertz_zeta_with_cap(60.0, 10.0, h, 0.25);

        // Dynamic 30 Hz at h=1/240 can tighten to 0.25 compliance (60 Hz = 0.25/h)
        // but never further (e.g. 0.125 must clamp to the 0.25 floor).
        let dyn_q = dyn_soft.scale_compliance_capped(0.25, h, Softness::PASSIVE_MAX_HERTZ_RATIO);
        let dyn_e = dyn_soft.scale_compliance_capped(0.125, h, Softness::PASSIVE_MAX_HERTZ_RATIO);
        assert_eq!(dyn_q.bias_rate, dyn_soft.bias_rate);
        assert!(((dyn_q.mass_scale + dyn_q.impulse_scale) - 1.0).abs() < 1.0e-6);
        assert!((dyn_q.impulse_scale - dyn_e.impulse_scale).abs() < 1.0e-6);
        let eff_inv_hw2 = (dyn_e.impulse_scale / dyn_e.mass_scale) / (h * dyn_e.bias_rate);
        assert!(eff_inv_hw2 >= Softness::PASSIVE_MIN_INV_HW2 - 1.0e-5);

        // Static 60 Hz is already at 0.25/h, so 0.5 / 0.25 compliance targets stay at 1.0x.
        let stat_half =
            stat_soft.scale_compliance_capped(0.5, h, Softness::PASSIVE_MAX_HERTZ_RATIO);
        let stat_q = stat_soft.scale_compliance_capped(0.25, h, Softness::PASSIVE_MAX_HERTZ_RATIO);
        assert!((stat_half.impulse_scale - stat_soft.impulse_scale).abs() < 1.0e-6);
        assert!((stat_q.impulse_scale - stat_soft.impulse_scale).abs() < 1.0e-6);

        // Soft user tuning (5 Hz) still honors 0.25 compliance (10 Hz <= 60 Hz).
        let low = Softness::from_hertz_zeta(5.0, 1.0, h);
        let low_q = low.scale_compliance_capped(0.25, h, Softness::PASSIVE_MAX_HERTZ_RATIO);
        let ratio_before = low.impulse_scale / low.mass_scale;
        let ratio_after = low_q.impulse_scale / low_q.mass_scale;
        assert!((ratio_after / ratio_before - 0.25).abs() < 1.0e-5);

        // Already-over-cap input is returned unchanged (never loosens caller softness).
        assert_eq!(stat_soft.scale_compliance_capped(0.5, h, 0.125), stat_soft);

        // Scaling must never flush a tiny positive `impulse_scale` down to 0.0.
        let near_flush = Softness::from_hertz_zeta(24.0, 4.0e19, h);
        assert!(near_flush.impulse_scale > 0.0);
        let kept = near_flush.scale_compliance_capped(0.25, h, Softness::PASSIVE_MAX_HERTZ_RATIO);
        assert_eq!(kept, near_flush);

        // Rigid and degenerate inputs stay finite and untouched.
        assert_eq!(
            Softness::RIGID.scale_compliance_capped(0.25, h, Softness::PASSIVE_MAX_HERTZ_RATIO),
            Softness::RIGID
        );
        assert_eq!(
            dyn_soft.scale_compliance_capped(f32::NAN, h, Softness::PASSIVE_MAX_HERTZ_RATIO),
            dyn_soft
        );
        assert_eq!(
            dyn_soft.scale_compliance_capped(1.0, h, Softness::PASSIVE_MAX_HERTZ_RATIO),
            dyn_soft
        );
    }

    #[test]
    fn packed_slot_and_sleep_roundtrip() {
        assert_eq!(size_of::<BodySlot>(), 16);
        let mut slot = BodySlot::default();
        slot.set_body_type(BodyType::Dynamic);
        slot.set_alive(true);
        slot.set_locked_axes(LockedAxes3d::LOCK_LIN_Y | LockedAxes3d::ROTATION_LOCKED);
        slot.set_flags(0x54321);
        assert_eq!(
            (
                slot.body_type(),
                slot.is_alive(),
                slot.locked_axes().0,
                slot.flags()
            ),
            (BodyType::Dynamic, true, 58, 0x54321)
        );
        let mut sets = SolverSets::<u32, u32, DenseBodySet<u32>>::default();
        for i in 1..=3 {
            sets.awake_set.push(i, i * 2, i * 3);
        }
        assert_eq!(sets.awake_set.swap_remove(0), Some((3, 0)));
        assert_eq!(sets.awake_set.states, [9, 6]);
        let awake = core::mem::take(&mut sets.awake_set);
        let slab = DenseBodySet {
            sims: awake.sims,
            body_indices: awake.body_indices,
        };
        let id = sets.alloc_sleeping_set(slab);
        let mut snap = SolverSets::default();
        sets.copy_sleeping_into(&mut snap);
        assert!(Arc::ptr_eq(&sets.sleeping_sets, &snap.sleeping_sets));
        let slab = sets.take_sleeping_set(id).unwrap();
        for (&body, &sim) in slab.body_indices.iter().zip(&slab.sims) {
            sets.awake_set.push(body, sim, 0);
        }
        assert_eq!(sets.awake_set.sims, [6, 4]);
        assert_eq!(sets.awake_set.states, [0, 0]);
        assert!(snap.sleeping_sets[0].is_some());
        assert_eq!(sets.alloc_sleeping_set(slab), id);
        assert_eq!(snap.alloc_sleeping_set(DenseBodySet::default()), id + 1);
    }

    #[test]
    fn derived_broadphase_margin_and_warm_anchor_tolerance_scale_with_config() {
        let def = SolverConfig::default();
        assert_eq!(def.awake_bvh_margin(), 0.04);
        assert_eq!(def.warm_start_anchor_tol_sq(), 0.005 * 0.005);

        let zero = SolverConfig {
            speculative_distance: 0.0,
            linear_slop: 0.02,
            ..def
        };
        assert_eq!(zero.awake_bvh_margin(), 0.04);
        assert_eq!(zero.warm_start_anchor_tol_sq(), 0.02 * 0.02);

        let large = SolverConfig {
            speculative_distance: 0.12,
            ..def
        };
        assert_eq!(large.awake_bvh_margin(), 0.24);
    }
}
