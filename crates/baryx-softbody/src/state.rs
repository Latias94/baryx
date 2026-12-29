use crate::{
    LocalColliderShape3d, LocalSpaceConfig3d, Result, SoftBodyAsset3d, SoftBodyConfig3d, TearMode,
    WindZone3d, asset::MAX_PARTICLES, finite, local_collider::LocalColliderState, require,
};
use alloc::{vec, vec::Vec};
use baryx_3d::{BodyId, BodyPose3d, PhysicsError, Quat, Vec3, WorldPos3};
use baryx_foundation::math::{abs_f32, flush_subnormal_f32};

#[inline]
pub(crate) fn is_bit_set(words: &[u32], i: usize) -> bool {
    words[i / 32] & (1 << (i % 32)) != 0
}

#[inline]
pub(crate) fn set_bit(words: &mut [u32], i: usize) {
    words[i / 32] |= 1 << (i % 32);
}

pub(crate) fn count_bits(words: impl Iterator<Item = u32>) -> usize {
    words.map(|w| w.count_ones() as usize).sum()
}

/// Update all three masks together.
pub(crate) fn mark_edge_torn<P>(a: &SoftBodyAsset3d, f: &mut Frame<P>, edge: usize) -> bool {
    if is_bit_set(&f.torn_edges, edge) {
        return false;
    }
    set_bit(&mut f.torn_edges, edge);
    a.tears
        .mark_dependents(edge, &mut f.torn_faces, &mut f.torn_bends);
    true
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum Pin {
    #[default]
    Free,
    Fixed(Vec3),
    Body(BodyId, Vec3),
}

pub(crate) fn valid_pin_body(id: BodyId) -> bool {
    id.index != u32::MAX && id.generation & 1 != 0
}

/// Flushes subnormals on all four quaternion components for canonical bit storage.
#[inline]
pub(crate) fn flush_quat(q: Quat) -> Quat {
    Quat::from_xyzw(
        flush_subnormal_f32(q.x),
        flush_subnormal_f32(q.y),
        flush_subnormal_f32(q.z),
        flush_subnormal_f32(q.w),
    )
}

/// Computes and bounds the effective preallocated spare vertex capacity for an asset + config pair.
pub(crate) fn effective_split_capacity(a: &SoftBodyAsset3d, c: SoftBodyConfig3d) -> Result<usize> {
    let cap = a.max_split_vertices.max(c.max_split_vertices);
    let cap = if c.tear_mode == TearMode::VertexSplit && cap == 0 {
        a.particle_count()
    } else {
        cap
    };
    let total_particles = a
        .particle_count()
        .checked_add(cap)
        .ok_or(PhysicsError::CapacityExceeded)?;
    if total_particles > MAX_PARTICLES {
        return Err(PhysicsError::CapacityExceeded);
    }
    let _ = extra_edge_capacity_for(a.distances.len(), cap)?;
    Ok(cap)
}

/// Computes and bounds the preallocated spare seam edge capacity for `split_capacity`.
pub(crate) fn extra_edge_capacity_for(base_edges: usize, split_capacity: usize) -> Result<usize> {
    if split_capacity == 0 {
        return Ok(0);
    }
    let extra = split_capacity
        .checked_mul(6)
        .ok_or(PhysicsError::CapacityExceeded)?
        .max(16);
    let total = base_edges
        .checked_add(extra)
        .ok_or(PhysicsError::CapacityExceeded)?;
    if total > (u32::MAX as usize) / 4 {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok(extra)
}

/// Persistent cross-tick simulation state encoded into Tier-1 rollback snapshots.
///
/// Transient per-substep scratch (`previous`, `lambda`, `contacts`) is deliberately excluded
/// from this frame and lives on [`crate::solver::Solver`], cutting wire size by >2x while
/// keeping rollback and `BARYXWLD` continuation 100% bit-identical.
#[derive(Clone)]
pub(crate) struct Frame<P> {
    pub origin: P,
    pub tick: Option<u64>,
    pub wind: Vec3,
    pub last_gravity: Vec3,
    pub sleep_timer: f32,
    pub skinned_scale: f32,
    pub sleeping: bool,
    pub skinned_initialized: bool,
    pub skinned_has_prev: bool,
    pub x: Vec<Vec3>,
    pub velocity: Vec<Vec3>,
    pub pins: Vec<Pin>,
    pub manual_pins: Vec<u32>,
    pub torn_edges: Vec<u32>,
    pub torn_bends: Vec<u32>,
    pub torn_faces: Vec<u32>,
    // Immutable asset/config metadata, never decoded from untrusted bytes.
    tear_counts: [usize; 3],
    pub base_particles: usize,
    pub base_edges: usize,
    pub initial_rot: Quat,
    pub recenter_offset: Vec3,
    pub default_local_space: LocalSpaceConfig3d,
    pub max_local_colliders: usize,
    pub max_wind_zones: usize,
    pub split_capacity: usize,
    pub extra_edge_capacity: usize,
    pub skinned_curr: Vec<Vec3>,
    pub skinned_prev: Vec<Vec3>,
    pub skinned_normals: Vec<Vec3>,

    // --- Optional sparse runtime state (encoded via section_mask when active/non-default) ---
    // 1. Local reference frame
    pub local_frame_active: bool,
    pub local_space: LocalSpaceConfig3d,
    pub ref_pos: P,
    pub ref_rot: Quat,
    pub prev_ref_pos: P,
    pub prev_ref_rot: Quat,
    pub ref_step_dt: f32,
    pub ref_lin_vel: Vec3,
    pub ref_ang_vel: Vec3,
    pub ref_has_delta: bool,

    // 2. Cosserat rods
    pub rod_rotations: Vec<Quat>,
    pub rod_ang_vel: Vec<Vec3>,

    // 3. Lightweight local proxy colliders (preallocated capacity)
    pub local_colliders: Vec<LocalColliderState>,
    pub local_collider_count: usize,

    // 4. Local wind zones (preallocated capacity)
    pub wind_zones: Vec<WindZone3d>,
    pub wind_zone_count: usize,
    pub wind_time: f32,

    // 5. Distance LOD & freeze-blend
    pub lod_blend: f32,
    pub lod_step_interval: u32,
    pub lod_tick_accum: u32,
    pub lod_dt_accum: f32,

    // 6. Plasticity rest lengths/angles
    pub plastic_edge_rest: Vec<f32>,
    pub plastic_bend_rest: Vec<f32>,

    // 7. True preallocated VertexSplit dynamic topology
    pub active_particles: usize,
    pub active_edges: usize,
    pub split_dirty: bool,
    pub dyn_inv_mass: Vec<f32>,
    pub dyn_radii: Vec<f32>,
    pub split_parent: Vec<u32>,
    pub dyn_faces: Vec<[u32; 3]>,
    pub dyn_edges: Vec<[u32; 2]>,
    pub dyn_edge_rest: Vec<f32>,
    pub dyn_edge_comp: Vec<f32>,
    pub dyn_extra_torn_edges: Vec<u32>,
    pub dyn_bends: Vec<[u32; 4]>,
    pub split_edge_marks: Vec<u32>,

    // 8. Full-mesh animation targets (for AnimDrive & LOD blend without explicit skinned rows)
    pub skeleton_bound: bool,
    pub anim_targets_active: bool,
    pub anim_targets_has_prev: bool,
    pub anim_targets_curr: Vec<Vec3>,
    pub anim_targets_prev: Vec<Vec3>,
}

impl<P> Frame<P> {
    /// Asset pins have zero baked weight. Once released, they inherit the
    /// default inverse mass until fan surgery assigns an explicit share.
    pub fn effective_inv_mass(&self, asset: &SoftBodyAsset3d, i: usize) -> f32 {
        if matches!(self.pins[i], Pin::Fixed(_)) {
            return 0.0;
        }
        let raw = if self.split_dirty {
            self.dyn_inv_mass[i]
        } else {
            asset.weights[i]
        };
        if raw == 0.0 {
            asset.default_inv_mass
        } else {
            raw
        }
    }
}

impl<P: WorldPos3> Frame<P> {
    // Reuse every vector allocation. Derived Clone::clone_from would replace the frame.
    pub(crate) fn copy_from(&mut self, source: &Self) {
        // Exhaustive destructuring makes new persistent fields a compile error
        // until they are also included in rollback staging.
        macro_rules! copy_fields {
            ($($field:ident),+ $(,)?) => {
                let Self { $($field),+ } = self;
                $($field.clone_from(&source.$field);)+
            };
        }
        copy_fields!(
            origin,
            tick,
            wind,
            last_gravity,
            sleep_timer,
            skinned_scale,
            sleeping,
            skinned_initialized,
            skinned_has_prev,
            x,
            velocity,
            pins,
            manual_pins,
            torn_edges,
            torn_bends,
            torn_faces,
            tear_counts,
            base_particles,
            base_edges,
            initial_rot,
            recenter_offset,
            default_local_space,
            max_local_colliders,
            max_wind_zones,
            split_capacity,
            extra_edge_capacity,
            skinned_curr,
            skinned_prev,
            skinned_normals,
            local_frame_active,
            local_space,
            ref_pos,
            ref_rot,
            prev_ref_pos,
            prev_ref_rot,
            ref_step_dt,
            ref_lin_vel,
            ref_ang_vel,
            ref_has_delta,
            rod_rotations,
            rod_ang_vel,
            local_colliders,
            local_collider_count,
            wind_zones,
            wind_zone_count,
            wind_time,
            lod_blend,
            lod_step_interval,
            lod_tick_accum,
            lod_dt_accum,
            plastic_edge_rest,
            plastic_bend_rest,
            active_particles,
            active_edges,
            split_dirty,
            dyn_inv_mass,
            dyn_radii,
            split_parent,
            dyn_faces,
            dyn_edges,
            dyn_edge_rest,
            dyn_edge_comp,
            dyn_extra_torn_edges,
            dyn_bends,
            split_edge_marks,
            skeleton_bound,
            anim_targets_active,
            anim_targets_has_prev,
            anim_targets_curr,
            anim_targets_prev,
        );
    }
    pub fn new(a: &SoftBodyAsset3d, pose: BodyPose3d<P>, c: SoftBodyConfig3d) -> Result<Self> {
        let q = flush_quat(pose.q.normalize());
        let base_n = a.particle_count();
        let split_capacity = effective_split_capacity(a, c)?;
        let max_n = base_n + split_capacity;
        let base_edges = a.distances.len();
        let extra_edge_capacity = extra_edge_capacity_for(base_edges, split_capacity)?;

        let mut x = Vec::with_capacity(max_n);
        for &p in &a.rest {
            x.push(q.rotate(p).flush_subnormal());
        }
        x.resize(max_n, Vec3::ZERO);

        let mut pins = Vec::with_capacity(max_n);
        for i in 0..base_n {
            pins.push(if a.weights[i] == 0.0 {
                Pin::Fixed(x[i])
            } else {
                Pin::Free
            });
        }
        pins.resize(max_n, Pin::Free);

        let skin_n = a.skinned.len();
        let skinned_curr: Vec<Vec3> = a.skinned.iter().map(|s| x[s.vertex]).collect();
        let skinned_prev = skinned_curr.clone();
        let skinned_normals = vec![Vec3::ZERO; skin_n];

        let rod_rotations: Vec<Quat> = a.rods.iter().map(|r| (q * r.bishop).normalize()).collect();
        let rod_ang_vel = vec![Vec3::ZERO; a.rods.len()];

        let plastic_edge_rest = if c.plasticity.edge_active() {
            a.distances.iter().map(|e| e.rest_length).collect()
        } else {
            Vec::new()
        };
        let plastic_bend_rest = if c.plasticity.bend_active() {
            a.bends.iter().map(|b| b.rest_angle).collect()
        } else {
            Vec::new()
        };

        let (
            dyn_inv_mass,
            dyn_radii,
            split_parent,
            dyn_faces,
            dyn_edges,
            dyn_edge_rest,
            dyn_edge_comp,
            dyn_extra_torn_edges,
            dyn_bends,
            split_edge_marks,
        ) = if split_capacity > 0 {
            let mut inv_m = Vec::with_capacity(max_n);
            inv_m.extend_from_slice(&a.weights);
            inv_m.resize(max_n, 0.0);

            let mut rad = Vec::with_capacity(max_n);
            rad.extend_from_slice(&a.radii);
            rad.resize(max_n, 0.0);

            let mut df = Vec::with_capacity(a.faces.len());
            for &[f0, f1, f2] in &a.faces {
                df.push([f0 as u32, f1 as u32, f2 as u32]);
            }

            let total_edges = base_edges + extra_edge_capacity;
            let mut de = Vec::with_capacity(total_edges);
            let mut dr = Vec::with_capacity(total_edges);
            let mut dc = Vec::with_capacity(total_edges);
            for e in &a.distances {
                de.push([e.vertices[0] as u32, e.vertices[1] as u32]);
                dr.push(e.rest_length);
                dc.push(e.compliance);
            }
            de.resize(total_edges, [0, 0]);
            dr.resize(total_edges, 0.0);
            dc.resize(total_edges, 0.0);

            let mut db = Vec::with_capacity(a.bends.len());
            for b in &a.bends {
                db.push(b.vertices.map(|v| v as u32));
            }
            (
                inv_m,
                rad,
                vec![0u32; split_capacity],
                df,
                de,
                dr,
                dc,
                vec![0u32; extra_edge_capacity.div_ceil(32)],
                db,
                vec![0u32; total_edges.div_ceil(32)],
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        let mut anim_targets_curr = Vec::with_capacity(base_n);
        anim_targets_curr.extend_from_slice(&x[..base_n]);
        let anim_targets_prev = anim_targets_curr.clone();

        let frame = Self {
            origin: pose.p,
            tick: None,
            wind: Vec3::ZERO,
            last_gravity: Vec3::ZERO,
            sleep_timer: 0.0,
            skinned_scale: 1.0,
            sleeping: false,
            skinned_initialized: false,
            skinned_has_prev: false,
            x,
            velocity: vec![Vec3::ZERO; max_n],
            pins,
            manual_pins: vec![0; base_n.div_ceil(32)],
            torn_edges: vec![0; base_edges.div_ceil(32)],
            torn_bends: vec![0; a.bends.len().div_ceil(32)],
            torn_faces: vec![0; a.faces.len().div_ceil(32)],
            tear_counts: [base_edges, a.bends.len(), a.faces.len()],
            base_particles: base_n,
            base_edges,
            initial_rot: q,
            recenter_offset: Vec3::ZERO,
            default_local_space: c.local_space.flushed(),
            max_local_colliders: c.max_local_colliders,
            max_wind_zones: c.max_wind_zones,
            split_capacity,
            extra_edge_capacity,
            skinned_curr,
            skinned_prev,
            skinned_normals,
            local_frame_active: false,
            local_space: c.local_space.flushed(),
            ref_pos: pose.p,
            ref_rot: q,
            prev_ref_pos: pose.p,
            prev_ref_rot: q,
            ref_step_dt: 0.0,
            ref_lin_vel: Vec3::ZERO,
            ref_ang_vel: Vec3::ZERO,
            ref_has_delta: false,
            rod_rotations,
            rod_ang_vel,
            local_colliders: vec![LocalColliderState::ZERO; c.max_local_colliders],
            local_collider_count: 0,
            wind_zones: vec![
                WindZone3d::Directional {
                    velocity: Vec3::ZERO
                };
                c.max_wind_zones
            ],
            wind_zone_count: 0,
            wind_time: 0.0,
            lod_blend: 1.0,
            lod_step_interval: 1,
            lod_tick_accum: 0,
            lod_dt_accum: 0.0,
            plastic_edge_rest,
            plastic_bend_rest,
            active_particles: base_n,
            active_edges: base_edges,
            split_dirty: false,
            dyn_inv_mass,
            dyn_radii,
            split_parent,
            dyn_faces,
            dyn_edges,
            dyn_edge_rest,
            dyn_edge_comp,
            dyn_extra_torn_edges,
            dyn_bends,
            split_edge_marks,
            skeleton_bound: false,
            anim_targets_active: false,
            anim_targets_has_prev: false,
            anim_targets_curr,
            anim_targets_prev,
        };
        frame.validate()?;
        Ok(frame)
    }

    pub fn wake(&mut self) {
        self.sleeping = false;
        self.sleep_timer = 0.0;
    }

    /// Resets dynamic topology, tears, plasticity, and optional sparse sections to defaults
    /// before decoding active sections from a Tier-1 snapshot.
    pub fn reset_optional_sections(&mut self, a: &SoftBodyAsset3d) {
        self.manual_pins.fill(0);
        self.torn_edges.fill(0);
        self.torn_bends.fill(0);
        self.torn_faces.fill(0);
        self.initial_rot = Quat::IDENTITY;
        self.recenter_offset = Vec3::ZERO;
        self.local_frame_active = false;
        self.local_space = self.default_local_space;
        self.ref_pos = self.origin;
        self.ref_rot = self.initial_rot;
        self.prev_ref_pos = self.origin;
        self.prev_ref_rot = self.initial_rot;
        self.ref_step_dt = 0.0;
        self.ref_lin_vel = Vec3::ZERO;
        self.ref_ang_vel = Vec3::ZERO;
        self.ref_has_delta = false;

        self.local_collider_count = 0;
        self.wind_zone_count = 0;
        self.wind_time = 0.0;
        self.lod_blend = 1.0;
        self.lod_step_interval = 1;
        self.lod_tick_accum = 0;
        self.lod_dt_accum = 0.0;

        self.reset_plasticity_to_asset(a);
        self.reset_vertex_split_to_asset(a);

        self.skeleton_bound = false;
        self.anim_targets_active = false;
        self.anim_targets_has_prev = false;
        for i in 0..self.base_particles {
            self.anim_targets_curr[i] = self.x[i];
            self.anim_targets_prev[i] = self.x[i];
        }
    }

    pub fn initial_edge_rest(&self, a: &SoftBodyAsset3d, i: usize) -> f32 {
        if i < self.base_edges {
            return a.distances[i].rest_length;
        }
        let [u, v] = self.dyn_edges[i].map(|k| {
            crate::tearing::base_vertex(k as usize, self.base_particles, &self.split_parent)
        });
        a.distances
            .iter()
            .find(|e| e.vertices == [u, v] || e.vertices == [v, u])
            .map_or_else(|| (a.rest[u] - a.rest[v]).length(), |e| e.rest_length)
    }

    pub fn reset_plasticity_to_asset(&mut self, a: &SoftBodyAsset3d) {
        for (dst, e) in self.plastic_edge_rest.iter_mut().zip(&a.distances) {
            *dst = e.rest_length;
        }
        for (dst, b) in self.plastic_bend_rest.iter_mut().zip(&a.bends) {
            *dst = b.rest_angle;
        }
        if !self.dyn_edge_rest.is_empty() {
            for i in self.base_edges..self.active_edges {
                self.dyn_edge_rest[i] = self.initial_edge_rest(a, i);
            }
            for (dst, e) in self.dyn_edge_rest[..self.base_edges]
                .iter_mut()
                .zip(&a.distances)
            {
                *dst = e.rest_length;
            }
        }
    }

    pub fn reset_vertex_split_to_asset(&mut self, a: &SoftBodyAsset3d) {
        self.active_particles = self.base_particles;
        self.active_edges = self.base_edges;
        self.split_dirty = false;
        if self.split_capacity == 0 {
            return;
        }
        let max_n = self.x.len();
        self.x[self.base_particles..max_n].fill(Vec3::ZERO);
        self.velocity[self.base_particles..max_n].fill(Vec3::ZERO);
        self.pins[self.base_particles..max_n].fill(Pin::Free);
        self.dyn_inv_mass[..self.base_particles].copy_from_slice(&a.weights);
        self.dyn_inv_mass[self.base_particles..max_n].fill(0.0);
        self.dyn_radii[..self.base_particles].copy_from_slice(&a.radii);
        self.dyn_radii[self.base_particles..max_n].fill(0.0);
        self.split_parent.fill(0);
        for (dst, &[f0, f1, f2]) in self.dyn_faces.iter_mut().zip(&a.faces) {
            *dst = [f0 as u32, f1 as u32, f2 as u32];
        }
        for (i, e) in a.distances.iter().enumerate() {
            self.dyn_edges[i] = [e.vertices[0] as u32, e.vertices[1] as u32];
            self.dyn_edge_rest[i] = e.rest_length;
            self.dyn_edge_comp[i] = e.compliance;
        }
        self.dyn_edges[self.base_edges..].fill([0, 0]);
        self.dyn_edge_rest[self.base_edges..].fill(0.0);
        self.dyn_edge_comp[self.base_edges..].fill(0.0);
        self.dyn_extra_torn_edges.fill(0);
        self.split_edge_marks.fill(0);
        for (dst, b) in self.dyn_bends.iter_mut().zip(&a.bends) {
            *dst = b.vertices.map(|v| v as u32);
        }
    }

    /// Returns whether any plastic rest length or rest angle differs from asset initial values.
    pub fn has_plasticity_delta(&self, a: &SoftBodyAsset3d) -> bool {
        self.plastic_edge_rest
            .iter()
            .zip(&a.distances)
            .any(|(&r, e)| r.to_bits() != e.rest_length.to_bits())
            || self
                .plastic_bend_rest
                .iter()
                .zip(&a.bends)
                .any(|(&r, b)| r.to_bits() != b.rest_angle.to_bits())
    }

    /// Shifts `origin` by `delta` and rebases ALL local-space positions, local colliders,
    /// and histories by `-delta`, tracking cumulative `recenter_offset` while leaving `Pin::Body`
    /// body-local anchors untouched.
    pub fn recenter_local(&mut self, delta: Vec3) {
        self.origin = self.origin.add_f32(delta);
        self.recenter_offset = (self.recenter_offset + delta).flush_subnormal();
        for p in &mut self.x[..self.active_particles] {
            *p = (*p - delta).flush_subnormal();
        }
        for pin in &mut self.pins[..self.active_particles] {
            if let Pin::Fixed(p) = pin {
                *p = (*p - delta).flush_subnormal();
            }
        }
        for p in &mut self.skinned_curr {
            *p = (*p - delta).flush_subnormal();
        }
        for p in &mut self.skinned_prev {
            *p = (*p - delta).flush_subnormal();
        }
        if self.anim_targets_active {
            for p in &mut self.anim_targets_curr {
                *p = (*p - delta).flush_subnormal();
            }
            for p in &mut self.anim_targets_prev {
                *p = (*p - delta).flush_subnormal();
            }
        }
        for c in &mut self.local_colliders[..self.local_collider_count] {
            c.curr.shape = LocalColliderShape3d::translated(c.curr.shape, -delta);
            c.prev_shape = LocalColliderShape3d::translated(c.prev_shape, -delta);
        }
    }

    /// Converts a world-space point into the current frame's simulation coordinate space.
    #[inline]
    pub fn world_to_local(&self, world_p: P) -> Vec3 {
        let rel = world_p.sub_to_f32(self.origin);
        if self.local_frame_active {
            self.ref_rot.inv_rotate(rel).flush_subnormal()
        } else {
            rel.flush_subnormal()
        }
    }

    /// Computes animation/rest target position of particle `i` in current simulation space
    /// (used for smooth LOD freeze-blend).
    #[inline]
    pub fn anim_target_local(&self, a: &SoftBodyAsset3d, i: usize) -> Vec3 {
        let base_i = if i < self.base_particles {
            i
        } else {
            self.split_parent[i - self.base_particles] as usize
        };

        if self.anim_targets_active {
            return self.anim_targets_curr[base_i];
        }
        if self.skinned_initialized
            && let Some(k) = a.skinned_row(base_i)
        {
            return self.skinned_curr[k];
        }
        if self.local_frame_active {
            a.rest[base_i]
        } else {
            (self.initial_rot.rotate(a.rest[base_i]) - self.recenter_offset).flush_subnormal()
        }
    }

    /// Fast validation restricted to `origin` + `ref_rot` after an in-place `set_reference_frame`
    /// update on an already-validated local-frame state.
    pub fn validate_reference_frame_update(&self) -> Result {
        require(abs_f32(self.ref_rot.dot(self.ref_rot) - 1.0) < 1e-2)?;
        let point = |p: Vec3| p.is_finite() && self.origin.add_f32(p).to_dvec3().is_finite();
        finite(
            self.origin.to_dvec3().is_finite()
                && self.ref_pos.to_dvec3().is_finite()
                && self.ref_rot.is_finite()
                && self.ref_step_dt.is_finite()
                && self.ref_step_dt >= 0.0
                && self.x[..self.active_particles].iter().all(|&p| point(p))
                && self.pins[..self.active_particles].iter().all(|p| match *p {
                    Pin::Free | Pin::Body(_, _) => true,
                    Pin::Fixed(p) => point(p),
                })
                && self.skinned_curr.iter().all(|&p| point(p))
                && self.skinned_prev.iter().all(|&p| point(p)),
        )?;
        if self.anim_targets_active {
            finite(
                self.anim_targets_curr.iter().all(|&p| point(p))
                    && self.anim_targets_prev.iter().all(|&p| point(p)),
            )?;
        }
        Ok(())
    }

    pub fn validate(&self) -> Result {
        for (mask, count) in [&self.torn_edges, &self.torn_bends, &self.torn_faces]
            .into_iter()
            .zip(self.tear_counts)
        {
            if !count.is_multiple_of(32) {
                require(mask[count / 32] >> (count % 32) == 0)?;
            }
        }
        require(
            self.active_particles >= self.base_particles
                && self.active_particles <= self.x.len()
                && self.active_edges >= self.base_edges
                && (self.dyn_edges.is_empty() || self.active_edges <= self.dyn_edges.len())
                && self.local_collider_count <= self.max_local_colliders
                && self.wind_zone_count <= self.max_wind_zones
                && (0.0..=1.0).contains(&self.lod_blend)
                && self.lod_step_interval >= 1
                && self.lod_tick_accum < self.lod_step_interval
                && ((self.lod_step_interval > 1 && self.lod_blend > 0.0)
                    || (self.lod_tick_accum == 0 && self.lod_dt_accum == 0.0))
                && (self.lod_tick_accum > 0 || self.lod_dt_accum == 0.0),
        )?;
        if !self.local_frame_active {
            require(
                !self.ref_has_delta
                    && self.ref_step_dt == 0.0
                    && self.ref_lin_vel == Vec3::ZERO
                    && self.ref_ang_vel == Vec3::ZERO,
            )?;
        }
        self.local_space.validate()?;

        let point = |p: Vec3| p.is_finite() && self.origin.add_f32(p).to_dvec3().is_finite();
        finite(
            self.origin.to_dvec3().is_finite()
                && self.wind.is_finite()
                && self.last_gravity.is_finite()
                && self.sleep_timer.is_finite()
                && self.sleep_timer >= 0.0
                && self.skinned_scale.is_finite()
                && self.skinned_scale >= 0.0
                && self.lod_blend.is_finite()
                && self.lod_dt_accum.is_finite()
                && self.lod_dt_accum >= 0.0
                && (self.lod_tick_accum == 0 || self.lod_dt_accum > 0.0)
                && self.wind_time.is_finite()
                && self.wind_time >= 0.
                && self.wind_time.to_bits() == flush_subnormal_f32(self.wind_time).to_bits()
                && self.recenter_offset.is_finite()
                && self.ref_pos.to_dvec3().is_finite()
                && self.prev_ref_pos.to_dvec3().is_finite()
                && self.initial_rot.is_finite()
                && self.ref_rot.is_finite()
                && self.prev_ref_rot.is_finite()
                && self.ref_step_dt.is_finite()
                && self.ref_step_dt >= 0.0
                && self.ref_lin_vel.is_finite()
                && self.ref_ang_vel.is_finite()
                && self.x[..self.active_particles].iter().all(|&p| point(p))
                && self.velocity[..self.active_particles]
                    .iter()
                    .all(|v| v.is_finite())
                && self.pins[..self.active_particles].iter().all(|p| match *p {
                    Pin::Free => true,
                    Pin::Fixed(p) => point(p),
                    Pin::Body(_, a) => a.is_finite(),
                })
                && self.skinned_curr.iter().all(|&p| point(p))
                && self.skinned_prev.iter().all(|&p| point(p))
                && self.skinned_normals.iter().all(|n| n.is_finite())
                && self.rod_rotations.iter().all(|q| q.is_finite())
                && self.rod_ang_vel.iter().all(|v| v.is_finite())
                && self.plastic_edge_rest.iter().all(|&r| r.is_finite())
                && self.plastic_bend_rest.iter().all(|r| r.is_finite()),
        )?;
        require(
            abs_f32(self.initial_rot.dot(self.initial_rot) - 1.0) < 1e-2
                && abs_f32(self.ref_rot.dot(self.ref_rot) - 1.0) < 1e-2
                && abs_f32(self.prev_ref_rot.dot(self.prev_ref_rot) - 1.0) < 1e-2
                && self
                    .rod_rotations
                    .iter()
                    .all(|q| abs_f32(q.dot(*q) - 1.0) < 1e-2)
                && self.plastic_edge_rest.iter().all(|&r| r > 0.0),
        )?;
        if self.anim_targets_active {
            finite(
                self.anim_targets_curr.iter().all(|&p| point(p))
                    && self.anim_targets_prev.iter().all(|&p| point(p)),
            )?;
        }
        if self.split_dirty {
            let n = self.active_particles;
            require(
                self.dyn_inv_mass[..n]
                    .iter()
                    .all(|&w| w.is_finite() && w >= 0.0)
                    && self.dyn_radii[..n]
                        .iter()
                        .all(|&r| r.is_finite() && r >= 0.0)
                    && self.split_parent[..(n - self.base_particles)]
                        .iter()
                        .all(|&p| (p as usize) < self.base_particles)
                    && self.dyn_faces.iter().all(|&[a, b, c]| {
                        (a as usize) < n
                            && (b as usize) < n
                            && (c as usize) < n
                            && a != b
                            && b != c
                            && c != a
                    })
                    && self.dyn_edges[..self.active_edges]
                        .iter()
                        .all(|&[u, v]| (u as usize) < n && (v as usize) < n && u != v)
                    && self.dyn_edge_rest[..self.active_edges]
                        .iter()
                        .all(|&r| r.is_finite() && r > 0.0)
                    && self.dyn_edge_comp[..self.active_edges]
                        .iter()
                        .all(|&c| c.is_finite() && c >= 0.0)
                    && self.dyn_bends.iter().all(|&[a, b, c, d]| {
                        (a as usize) < n
                            && (b as usize) < n
                            && (c as usize) < n
                            && (d as usize) < n
                            && a != b
                            && a != c
                            && a != d
                            && b != c
                            && b != d
                            && c != d
                    }),
            )?;
            let total_cap_edges = self.base_edges + self.extra_edge_capacity;
            if !self.split_edge_marks.is_empty() {
                if !total_cap_edges.is_multiple_of(32) {
                    let last = total_cap_edges / 32;
                    require(self.split_edge_marks[last] >> (total_cap_edges % 32) == 0)?;
                }
                for idx in self.active_edges..total_cap_edges {
                    require(!is_bit_set(&self.split_edge_marks, idx))?;
                }
            }
        }
        Ok(())
    }
}
