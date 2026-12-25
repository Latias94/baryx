use crate::{
    Result, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyTearEvent,
    constraints::{bending, distance, volume},
    coupling::{CollidingShapeCache, SoftBodyContactListener, SoftBodyManifold3d},
    state::{Frame, Pin, is_bit_set, mark_edge_torn},
};
use alloc::{vec, vec::Vec};
use baryx_3d::{DVec3, TaskScheduler, Vec3, World3dCore, WorldPos3};
use baryx_foundation::{
    math::{abs_f32, max_f32, min_f32, sqrt_f32, sqrt_f64},
    simd::{SimdLevel, dispatch_simd},
};

const AUTO_RECENTER_THRESHOLD_SQ: f32 = 64.0; // 8.0 metres

pub(crate) struct Solver<P: WorldPos3> {
    pub(crate) tear_events: Vec<SoftBodyTearEvent>,
    lra_queue: Vec<usize>,
    lra_component: Vec<u32>,
    weights: Vec<f32>,
    previous: Vec<Vec3>,
    lambda: [Vec<f32>; 3],
    dist_out: Vec<distance::Output>,
    bend_out: Vec<bending::Output>,
    vol_out: Vec<volume::Output>,
    self_cells: Vec<(u64, u32)>,
    pub(crate) manifold: SoftBodyManifold3d,
    coupling: CollidingShapeCache<P>,
}

impl<P: WorldPos3> Solver<P> {
    pub fn new(extension_id: u32, a: &SoftBodyAsset3d, c: SoftBodyConfig3d) -> Result<Self> {
        let n = a.particle_count();
        let mut self_cells = Vec::new();
        if c.enable_self_collision {
            self_cells
                .try_reserve_exact(n)
                .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        }
        let mut manifold = SoftBodyManifold3d::default();
        manifold
            .contacts
            .try_reserve(n.min(256) * c.max_rigid_contacts_per_particle)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        let lra_n = if a.lra.is_empty() { 0 } else { n };
        Ok(Self {
            tear_events: Vec::with_capacity(a.distances.len()),
            lra_queue: Vec::with_capacity(lra_n),
            lra_component: vec![0; lra_n],
            weights: vec![0.0; n],
            previous: vec![Vec3::ZERO; n],
            lambda: [
                vec![0.0; a.distances.len()],
                vec![0.0; a.bends.len()],
                vec![0.0; a.volumes.len()],
            ],
            dist_out: distance::scratch(a),
            bend_out: bending::scratch(a),
            vol_out: volume::scratch(a),
            self_cells,
            manifold,
            coupling: CollidingShapeCache::new(extension_id, a, c)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        world: &mut World3dCore<P>,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        f: &mut Frame<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        mut listener: Option<&mut (dyn SoftBodyContactListener + '_)>,
    ) -> Result {
        let level = SimdLevel::resolve(world.config().simd_mode);
        let gravity = world.gravity();
        let h = dt / c.substeps as f32;
        let hh = h * h;

        // Wake automatically if host gravity changed or pressure/wind/skinned-motion is active.
        if f.sleeping
            && (f.tick.is_none()
                || gravity != f.last_gravity
                || c.pressure > 0.0
                || f.skinned_has_prev
                || !c.allow_sleeping)
        {
            f.wake();
        }
        f.last_gravity = gravity;

        // Clear manifold and gather colliding shapes ONCE per tick.
        self.manifold.clear();
        self.coupling
            .determine_colliding_shapes(world, a, c, f, dt, listener.as_deref_mut())?;

        // While sleeping, wake on any awake moving candidate or pinned body motion; otherwise skip solve.
        if f.sleeping {
            if self.coupling.has_any_moving_candidate() || self.coupling.has_pinned_body_motion() {
                f.wake();
            } else {
                return Ok(());
            }
        }

        for (i, w) in self.weights.iter_mut().enumerate() {
            *w = match f.pins[i] {
                Pin::Fixed(_) => 0.0,
                _ if a.weights[i] == 0.0 => a.default_inv_mass,
                _ => a.weights[i],
            };
        }
        let g_accel = gravity * c.gravity_scale;
        let max_v_sq = c.max_linear_velocity * c.max_linear_velocity;

        // Rebuild from the loaded frame so manual cuts, pin changes and restores need no dirty flag.
        if !a.lra.is_empty() {
            self.refresh_components(a, f);
        }
        for step in 1..=c.substeps {
            self.previous.copy_from_slice(&f.x);
            self.coupling.advance_substep(step, c.substeps, h);

            // 1. Apply gravity, aerodynamic drag/lift (per-face when faces exist), and ideal-gas pressure.
            for i in 0..f.x.len() {
                if let Pin::Fixed(p) = f.pins[i] {
                    f.x[i] = p;
                    f.velocity[i] = Vec3::ZERO;
                } else {
                    f.velocity[i] += g_accel * h;
                }
            }
            if !a.faces.is_empty() {
                if c.aerodynamic_drag > 0.0 || c.aerodynamic_lift > 0.0 {
                    apply_face_aerodynamics(a, c, f, &self.weights, h);
                }
                if c.pressure > 0.0 {
                    apply_pressure(a, c, f, &self.weights, h);
                }
            } else if f.wind != Vec3::ZERO {
                apply_particle_wind(f, &self.weights, c, h);
            }

            // Implicit unconditional velocity damping + position prediction.
            let damp = 1.0 / (1.0 + c.damping * h);
            for i in 0..f.x.len() {
                if !matches!(f.pins[i], Pin::Fixed(_)) {
                    f.velocity[i] = (f.velocity[i] * damp).flush_subnormal();
                    f.x[i] += f.velocity[i] * h;
                }
            }

            for l in &mut self.lambda {
                l.fill(0.0);
            }

            // 2. XPBD internal constraint iterations + LRA + Skinned + Spatial-Hash Self-Collision.
            let skin_alpha = if f.skinned_has_prev {
                step as f32 / c.substeps as f32
            } else {
                1.0
            };
            for _ in 0..c.iterations {
                dispatch_simd(
                    level,
                    distance::Pass {
                        torn_edges: &f.torn_edges,
                        asset: a,
                        x: &mut f.x,
                        weights: &self.weights,
                        lambda: &mut self.lambda[0],
                        hh,
                        out: &self.dist_out,
                        scheduler,
                    },
                );
                if !a.bends.is_empty() {
                    dispatch_simd(
                        level,
                        bending::Pass {
                            torn_bends: &f.torn_bends,
                            asset: a,
                            x: &mut f.x,
                            weights: &self.weights,
                            lambda: &mut self.lambda[1],
                            hh,
                            out: &self.bend_out,
                            scheduler,
                        },
                    );
                }
                if !a.volumes.is_empty() {
                    volume::Pass {
                        asset: a,
                        x: &mut f.x,
                        weights: &self.weights,
                        lambda: &mut self.lambda[2],
                        hh,
                        out: &self.vol_out,
                        scheduler,
                    }
                    .run();
                }
                if !a.lra.is_empty() {
                    apply_lra(a, f, &self.weights, &self.lra_component);
                }
                if !a.skinned.is_empty() && f.skinned_initialized {
                    apply_skinned(a, f, skin_alpha);
                }
                if c.enable_self_collision {
                    self_contacts_spatial_hash(a, f, &self.weights, &mut self.self_cells);
                }
            }

            // 3. Bilateral Pin::Body attachments before velocity derivation.
            self.coupling.solve_pins(f, &self.weights, step, h)?;

            // Final LRA & Skinned enforcement before velocity derivation so constraints stay tight.
            if !a.lra.is_empty() {
                apply_lra(a, f, &self.weights, &self.lra_component);
            }
            if !a.skinned.is_empty() && f.skinned_initialized {
                apply_skinned(a, f, skin_alpha);
            }

            // 4. Derive XPBD velocities BEFORE rigid contact position pushout (Split-Impulse P0-SB1!).
            let inv_h = 1.0 / h;
            for i in 0..f.x.len() {
                f.x[i] = f.x[i].flush_subnormal();
                if matches!(f.pins[i], Pin::Fixed(_)) {
                    f.velocity[i] = Vec3::ZERO;
                } else {
                    f.velocity[i] = ((f.x[i] - self.previous[i]) * inv_h).flush_subnormal();
                }
            }

            // 5. Split-Impulse rigid contact pushout + independent velocity/restitution/friction.
            self.coupling
                .solve_contacts(world, a, c, f, &self.weights, h, &mut self.manifold)?;

            // 6. Clamp maximum linear particle velocity to prevent transient energy cascades.
            for i in 0..f.x.len() {
                if !matches!(f.pins[i], Pin::Fixed(_)) {
                    let v_sq = f.velocity[i].length_squared();
                    if v_sq > max_v_sq {
                        f.velocity[i] = (f.velocity[i] * (c.max_linear_velocity / sqrt_f32(v_sq)))
                            .flush_subnormal();
                    }
                }
            }
            f.validate()?;
            // Sample final positions including contact pushout. New holes affect the next substep.
            if c.max_edge_strain > 0.0 {
                let before = self.tear_events.len();
                for (i, e) in a.distances.iter().enumerate() {
                    if is_bit_set(&f.torn_edges, i) {
                        continue;
                    }
                    let [u, v] = e.vertices;
                    let d = DVec3::from(f.x[v]) - DVec3::from(f.x[u]);
                    let strain = sqrt_f64(d.dot(d)) / f64::from(e.rest_length) - 1.0;
                    // The public event must still exceed the threshold after rounding.
                    let strain_f32 = min_f32(strain as f32, f32::MAX);
                    if strain > f64::from(c.max_edge_strain) && strain_f32 > c.max_edge_strain {
                        mark_edge_torn(a, f, i);
                        self.tear_events.push(SoftBodyTearEvent {
                            edge_index: i,
                            vertices: e.vertices,
                            strain: strain_f32,
                        });
                    }
                }
                if self.tear_events.len() != before && step < c.substeps && !a.lra.is_empty() {
                    self.refresh_components(a, f);
                }
            }
        }
        // A later substep can break a lower ID. Each edge appears at most once per tick.
        self.tear_events
            .sort_unstable_by_key(|event| event.edge_index);

        // Tick-end: flush accumulated rigid-body impulses ONCE via CommandBuffer3d.
        self.coupling.flush_impulses(world)?;

        // Skinning: commit current target as previous so static skin holds cleanly next tick.
        if f.skinned_initialized {
            f.skinned_prev.copy_from_slice(&f.skinned_curr);
            f.skinned_has_prev = false;
        }

        // Notify listener once at tick end if any contact occurred.
        if !self.manifold.is_empty()
            && let Some(l) = listener
        {
            l.on_contact_added(&self.manifold);
        }

        // Auto-recenter local origin when local bounds center drifts beyond threshold (P1-SB8, CPR-P2-5).
        if c.auto_recenter_origin && !f.x.is_empty() {
            let mut lo = f.x[0];
            let mut hi = lo;
            for &p in &f.x[1..] {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let center = (lo + hi) * 0.5;
            if center.length_squared() > AUTO_RECENTER_THRESHOLD_SQ {
                f.recenter_local(center);
                for p in &mut self.previous {
                    *p = (*p - center).flush_subnormal();
                }
                for contact in &mut self.manifold.contacts {
                    contact.local_point = (contact.local_point - center).flush_subnormal();
                }
                f.validate()?;
            }
        }

        // SoftBody sleep accumulation (P1-SB8).
        if c.allow_sleeping && self.tear_events.is_empty() {
            let thresh_sq = c.sleep_velocity_threshold * c.sleep_velocity_threshold;
            let mut max_v2 = 0.0_f32;
            for (i, &v) in f.velocity.iter().enumerate() {
                if self.weights[i] > 0.0 {
                    max_v2 = max_f32(max_v2, v.length_squared());
                }
            }
            if max_v2 <= thresh_sq && c.pressure == 0.0 {
                f.sleep_timer += dt;
                if f.sleep_timer >= c.sleep_time_threshold {
                    f.sleeping = true;
                    for (i, v) in f.velocity.iter_mut().enumerate() {
                        if self.weights[i] > 0.0 {
                            *v = Vec3::ZERO;
                        }
                    }
                }
            } else {
                f.sleep_timer = 0.0;
                f.sleeping = false;
            }
        } else {
            f.sleep_timer = 0.0;
            f.sleeping = false;
        }

        Ok(())
    }

    fn refresh_components(&mut self, a: &SoftBodyAsset3d, f: &Frame<P>) {
        if f.torn_edges.iter().all(|&w| w == 0) {
            // All graph-dependent tethers are intact, regardless of runtime pin changes.
            self.lra_component.fill(1);
            return;
        }
        a.distance_components(&mut self.lra_component, &mut self.lra_queue, |edge| {
            is_bit_set(&f.torn_edges, edge)
        });
    }
}

/// Applies unilateral LRA clamps ONLY when `anchor` is currently pinned and `vertex` is movable
/// (CPR-P2-5 mutable-pin safety).
fn apply_lra<P>(a: &SoftBodyAsset3d, f: &mut Frame<P>, w: &[f32], component: &[u32]) {
    for (i, row) in a.lra.iter().enumerate() {
        if matches!(f.pins[row.anchor], Pin::Free)
            || !matches!(f.pins[row.vertex], Pin::Free)
            || (is_bit_set(&a.lra_graph_connected, i)
                && (component[row.anchor] == 0 || component[row.vertex] != component[row.anchor]))
            || w[row.vertex] <= 0.0
        {
            continue;
        }
        let anchor_pos = f.x[row.anchor];
        let delta = f.x[row.vertex] - anchor_pos;
        let d2 = delta.length_squared();
        let max_d = row.max_distance;
        if d2 > max_d * max_d {
            let d = sqrt_f32(d2);
            if d > 1e-20 {
                f.x[row.vertex] = anchor_pos + delta * (max_d / d);
            }
        }
    }
}

/// Applies soft-skinning outer radius clamp and spherical backstop exclusion with linear
/// substep interpolation `prev -> curr`.
fn apply_skinned<P>(a: &SoftBodyAsset3d, f: &mut Frame<P>, alpha: f32) {
    let scale = f.skinned_scale;
    for (k, row) in a.skinned.iter().enumerate() {
        let vi = row.vertex;
        if !matches!(f.pins[vi], Pin::Free) {
            continue;
        }
        let skin_pos = f.skinned_prev[k].lerp(f.skinned_curr[k], alpha);
        let max_dist = if row.max_distance >= f32::MAX * 0.5 || scale == 0.0 {
            if scale == 0.0 { 0.0 } else { f32::MAX }
        } else {
            min_f32(row.max_distance * scale, f32::MAX)
        };

        if max_dist <= 0.0 {
            f.x[vi] = skin_pos;
            continue;
        }

        // Backstop exclusion sphere centered at `skin_pos - normal * (backstop_dist + backstop_radius)`.
        if row.backstop_radius > 0.0 && row.backstop_distance < max_dist {
            let normal = f.skinned_normals[k];
            if normal.length_squared() > 1e-12 {
                let r = row.backstop_radius;
                let center = skin_pos - normal * (row.backstop_distance + r);
                let delta = f.x[vi] - center;
                let d2 = delta.length_squared();
                if d2 < r * r {
                    let d = sqrt_f32(d2);
                    f.x[vi] = if d > 1e-20 {
                        center + delta * (r / d)
                    } else {
                        center + normal * r
                    };
                }
            }
        }

        // Outer max-distance sphere clamp around `skin_pos`.
        if max_dist < f32::MAX {
            let delta = f.x[vi] - skin_pos;
            let d2 = delta.length_squared();
            if d2 > max_dist * max_dist {
                let d = sqrt_f32(d2);
                if d > 1e-20 {
                    f.x[vi] = skin_pos + delta * (max_dist / d);
                }
            }
        }
    }
}

/// Per-face aerodynamic drag + lift in the wind reference frame (`v_rel = v_tri - v_wind`).
/// Passive in the wind frame so free leaves reach terminal velocity and flags flutter naturally.
fn apply_face_aerodynamics<P>(
    a: &SoftBodyAsset3d,
    c: SoftBodyConfig3d,
    f: &mut Frame<P>,
    w: &[f32],
    h: f32,
) {
    let half_rho = 0.5 * c.air_density;
    if half_rho <= 0.0 {
        return;
    }
    for (face, &[i0, i1, i2]) in a.faces.iter().enumerate() {
        if is_bit_set(&f.torn_faces, face) {
            continue;
        }
        if w[i0] == 0.0 && w[i1] == 0.0 && w[i2] == 0.0 {
            continue;
        }
        let e1 = f.x[i1] - f.x[i0];
        let e2 = f.x[i2] - f.x[i0];
        let cross = e1.cross(e2);
        let area2 = cross.length();
        if area2 < 1e-12 {
            continue;
        }
        let area = 0.5 * area2;
        let n = cross * (1.0 / area2);
        let v_tri = (f.velocity[i0] + f.velocity[i1] + f.velocity[i2]) * (1.0 / 3.0);
        let v_rel = v_tri - f.wind;
        let speed = v_rel.length();
        if speed < 1e-10 {
            continue;
        }
        let inv_speed = 1.0 / speed;
        let v_hat = v_rel * inv_speed;
        let cos_theta = v_hat.dot(n);

        // Quadratic pressure drag + small tangential skin drag.
        let drag_factor =
            half_rho * c.aerodynamic_drag * area * (abs_f32(cos_theta) + 0.05) * speed;
        let f_drag = -v_rel * drag_factor;

        // Thin-airfoil lift perpendicular to `v_rel`, invariant to face winding sign.
        let n_perp = n - v_hat * cos_theta;
        let f_lift = n_perp * (half_rho * c.aerodynamic_lift * area * speed * speed * cos_theta);

        let impulse_drag = f_drag * (h / 3.0);
        let impulse_lift = f_lift * (h / 3.0);

        for i in [i0, i1, i2] {
            let wi = w[i];
            if wi <= 0.0 {
                continue;
            }
            // Clamp drag velocity step to stay strictly passive in the wind reference frame.
            let mut dv_drag = impulse_drag * wi;
            let dv_drag_len = dv_drag.length();
            let v_rel_i = f.velocity[i] - f.wind;
            let max_dv = v_rel_i.length();
            if dv_drag_len > max_dv && dv_drag_len > 1e-20 {
                dv_drag = dv_drag * (max_dv / dv_drag_len);
            }
            let mut dv_lift = impulse_lift * wi;
            let lift_len = dv_lift.length();
            if lift_len > max_dv && lift_len > 1e-20 {
                dv_lift = dv_lift * (max_dv / lift_len);
            }
            f.velocity[i] += dv_drag + dv_lift;
        }
    }
}

/// Passive particle wind drag fallback for faceless 1D chains / point clouds.
fn apply_particle_wind<P>(f: &mut Frame<P>, w: &[f32], c: SoftBodyConfig3d, h: f32) {
    let k = max_f32(0.0, c.aerodynamic_drag * c.air_density * 0.1);
    if k <= 0.0 {
        return;
    }
    for i in 0..f.x.len() {
        if w[i] <= 0.0 {
            continue;
        }
        let v_rel = f.velocity[i] - f.wind;
        let speed = v_rel.length();
        if speed > 1e-10 {
            let factor = min_f32(1.0, k * speed * h * w[i]);
            f.velocity[i] -= v_rel * factor;
        }
    }
}

/// Closed-surface ideal-gas internal pressure (`P = nRT / V`, Jolt `ApplyPressure`).
fn apply_pressure<P>(
    a: &SoftBodyAsset3d,
    c: SoftBodyConfig3d,
    f: &mut Frame<P>,
    w: &[f32],
    h: f32,
) {
    // A puncture vents the gas. Open-surface signed volume depends on the reference point.
    if f.x.is_empty() || f.torn_faces.iter().any(|&word| word != 0) {
        return;
    }
    // Subtract local bounds center for accurate signed volume far from local origin.
    let mut lo = f.x[0];
    let mut hi = lo;
    for &p in &f.x[1..] {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let ref_p = (lo + hi) * 0.5;
    let mut six_volume = 0.0_f32;
    for &[i0, i1, i2] in &a.faces {
        let a0 = f.x[i0] - ref_p;
        let a1 = f.x[i1] - ref_p;
        let a2 = f.x[i2] - ref_p;
        six_volume += a0.cross(a1).dot(a2);
    }
    if six_volume <= 1e-12 || !six_volume.is_finite() {
        return;
    }
    // 6 (from 6V) * 0.5 (triangle area = 0.5 * |cross|) / 3 (spread over 3 vertices) == 1.0
    let coeff = c.pressure * h / six_volume;
    for &[i0, i1, i2] in &a.faces {
        let impulse = (f.x[i1] - f.x[i0]).cross(f.x[i2] - f.x[i0]) * coeff;
        for i in [i0, i1, i2] {
            if w[i] > 0.0 {
                f.velocity[i] += impulse * w[i];
            }
        }
    }
}

#[inline]
fn floor_cell(v: f32) -> i32 {
    let i = v as i32;
    if v < i as f32 { i - 1 } else { i }
}

#[inline]
fn cell_key(cx: i32, cy: i32, cz: i32) -> u64 {
    const BIAS: i32 = 1 << 20;
    const LO: i32 = -BIAS;
    const HI: i32 = BIAS - 1;
    let ux = ((cx.clamp(LO, HI) + BIAS) as u64) & 0x1F_FFFF;
    let uy = ((cy.clamp(LO, HI) + BIAS) as u64) & 0x1F_FFFF;
    let uz = ((cz.clamp(LO, HI) + BIAS) as u64) & 0x1F_FFFF;
    (ux << 42) | (uy << 21) | uz
}

/// Deterministic sorted spatial-hash self-collision with 1-ring topological neighbor exclusion
/// and zero steady-state allocations (P1-SB10).
fn self_contacts_spatial_hash<P>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    cells: &mut Vec<(u64, u32)>,
) {
    let x = &mut f.x;
    let n = x.len();
    if n < 2 || a.max_radius <= 0.0 {
        return;
    }
    let torn = f
        .torn_edges
        .iter()
        .chain(&f.torn_faces)
        .any(|&word| word != 0);
    let cell_size = max_f32(2.0 * a.max_radius, 1e-4);
    let inv_cell = 1.0 / cell_size;

    cells.clear();
    for (i, &p) in x.iter().enumerate() {
        let cx = floor_cell(p.x * inv_cell);
        let cy = floor_cell(p.y * inv_cell);
        let cz = floor_cell(p.z * inv_cell);
        cells.push((cell_key(cx, cy, cz), i as u32));
    }
    cells.sort_unstable();

    for i in 0..n {
        let pi = x[i];
        let cx = floor_cell(pi.x * inv_cell);
        let cy = floor_cell(pi.y * inv_cell);
        let cz = floor_cell(pi.z * inv_cell);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let key = cell_key(cx + dx, cy + dy, cz + dz);
                    let mut idx = cells.partition_point(|&(k, _)| k < key);
                    while idx < cells.len() && cells[idx].0 == key {
                        let j = cells[idx].1 as usize;
                        idx += 1;
                        if j <= i
                            || (a.are_adjacent(i, j)
                                && (!torn || a.still_adjacent(i, j, &f.torn_edges, &f.torn_faces)))
                        {
                            continue;
                        }
                        let sum = w[i] + w[j];
                        if sum <= 0.0 {
                            continue;
                        }
                        let r = x[j] - x[i];
                        let d = a.radii[i] + a.radii[j];
                        if r.length_squared() < d * d {
                            let len = r.length();
                            let n_dir = if len > 1e-20 {
                                r * (1.0 / len)
                            } else {
                                Vec3::X
                            };
                            let corr = n_dir * ((d - len) / sum);
                            x[i] -= corr * w[i];
                            x[j] += corr * w[j];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baryx_3d::{BodyPose3d, Quat};

    #[test]
    fn torn_tet_faces_match_explicit_surface_removal_for_wind() {
        let a = SoftBodyAsset3d::tetrahedral_box(1, 1, 1, 1., 1., 0., 0.).unwrap();
        let [u, v] = a.distances[0].vertices;
        let remaining: Vec<_> = a
            .faces
            .iter()
            .copied()
            .filter(|face| !(face.contains(&u) && face.contains(&v)))
            .collect();
        assert_eq!(remaining.len(), a.faces.len() - 2);
        let reference = a.clone().with_faces(remaining).unwrap();
        let pose = BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY);
        let mut torn = Frame::new(&a, pose).unwrap();
        let mut expected = Frame::new(&reference, pose).unwrap();
        assert!(mark_edge_torn(&a, &mut torn, 0));
        let c = SoftBodyConfig3d::default();
        for (asset, f) in [(&a, &mut torn), (&reference, &mut expected)] {
            f.wind = Vec3::ONE;
            apply_face_aerodynamics(asset, c, f, &asset.weights, 0.01);
        }
        assert_eq!(torn.velocity, expected.velocity);
        assert!(torn.velocity.iter().any(|&v| v != Vec3::ZERO));
    }

    #[test]
    fn punctured_tet_vents_pressure_at_any_local_origin() {
        let a = SoftBodyAsset3d::tetrahedral_box(1, 1, 1, 1., 1., 0., 0.).unwrap();
        let c = SoftBodyConfig3d {
            pressure: 2.,
            ..Default::default()
        };
        for shift in [Vec3::ZERO, Vec3::new(27., -31., 13.)] {
            let mut f = Frame::new(&a, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY)).unwrap();
            f.recenter_local(shift);
            apply_pressure(&a, c, &mut f, &a.weights, 0.01);
            assert!(f.velocity.iter().any(|&v| v != Vec3::ZERO));
            f.velocity.fill(Vec3::ZERO);
            assert!(mark_edge_torn(&a, &mut f, 0));
            apply_pressure(&a, c, &mut f, &a.weights, 0.01);
            assert!(f.velocity.iter().all(|&v| v == Vec3::ZERO));
        }
    }
}
