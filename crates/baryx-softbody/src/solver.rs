mod aerodynamics;
mod animation;
use crate::{
    Result, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyTearEvent, TearMode,
    constraints::{bending, distance, neo_hookean, volume},
    coupling::{CollidingShapeCache, SoftBodyContactListener, SoftBodyManifold3d},
    hair::{
        HairGridScratch, HairPose, apply_hair_global_pose, derive_rod_angular_velocities,
        integrate_rods, rod_world_influence, solve_angle_limits, solve_cosserat_rods,
    },
    local_collider::{
        PreparedLocalCollider, prepare_local_colliders, project_local_colliders_clearance,
        resolve_local_colliders_velocity,
    },
    local_space::{FrameMotionPlan, SubstepFrameDelta},
    skinning::{SpatialHashGrid, are_self_collision_excluded, multilayer_self_collision},
    state::{
        Frame, Pin, effective_split_capacity, extra_edge_capacity_for, is_bit_set, mark_edge_torn,
        set_bit,
    },
    tearing::{
        VertexSplitScratch, apply_plasticity, base_vertex, is_dyn_edge_torn, split_vertex_at_edge,
    },
    wind::sample_wind_zones,
};
use aerodynamics::*;
use alloc::{vec, vec::Vec};
use animation::*;
use baryx_3d::{DVec3, Quat, TaskScheduler, Vec3, World3dCore, WorldPos3};
use baryx_foundation::{
    math::{abs_f32, ceil_f32, flush_subnormal_f32, max_f32, min_f32, powf, sqrt_f32, sqrt_f64},
    simd::SimdLevel,
};

const AUTO_RECENTER_THRESHOLD_SQ: f32 = 64.0; // 8.0 metres

pub(crate) struct Solver<P: WorldPos3> {
    pub(crate) tear_events: Vec<SoftBodyTearEvent>,
    emitted_edges: Vec<u32>,
    lra_queue: Vec<usize>,
    lra_component: Vec<u32>,
    weights: Vec<f32>,
    rod_scratch: Vec<Vec3>,
    nh_recovery: Vec<Vec3>,
    previous: Vec<Vec3>,
    prev_rod_rot: Vec<Quat>,
    lambda: [Vec<f32>; 3],
    lambda_nh: Vec<[f64; 2]>,
    lambda_angle: Vec<f32>,
    lambda_rod_ss: Vec<Vec3>,
    lambda_rod_bt: Vec<Vec3>,
    lambda_rod_root_bt: Vec<Vec3>,
    dist_out: Vec<distance::Output>,
    bend_out: Vec<bending::Output>,
    vol_out: Vec<volume::Output>,
    nh_out: Vec<neo_hookean::Output>,
    pub(crate) topology_dirty: bool,
    seams: crate::asset::Csr,
    contacts: ContactScratch,
    self_grid: SpatialHashGrid,
    surface_tree: crate::skinning::SurfaceTree,
    vertex_normals: Vec<Vec3>,
    face_cache: Vec<[u32; 3]>,
    prepared_local_colliders: Vec<PreparedLocalCollider>,
    hair_grid: HairGridScratch,
    pub(crate) split_scratch: VertexSplitScratch,
    pub(crate) manifold: SoftBodyManifold3d,
    coupling: CollidingShapeCache<P>,
}

impl<P: WorldPos3> Solver<P> {
    fn follows_skeleton(f: &Frame<P>, a: &SoftBodyAsset3d, i: usize) -> bool {
        a.weights.get(i) == Some(&0.) && f.manual_pins[i / 32] & (1 << (i % 32)) == 0
    }

    pub fn new(a: &SoftBodyAsset3d, c: SoftBodyConfig3d) -> Result<Self> {
        let base_n = a.particle_count();
        let split_cap = effective_split_capacity(a, c)?;
        let max_n = base_n + split_cap;
        let extra_edges = extra_edge_capacity_for(a.distances.len(), split_cap)?;
        let mut self_grid = SpatialHashGrid::empty();
        let collision = c.enable_self_collision || c.enable_surface_self_collision;
        let mut contacts = ContactScratch::default();
        let mut vertex_normals = Vec::new();
        let mut face_cache = Vec::new();
        if collision {
            self_grid = SpatialHashGrid::try_new(max_n)?;
            let needs_surface = c.enable_surface_self_collision
                || a.weight_map.as_ref().is_some_and(|wm| wm.has_multilayer());
            if !needs_surface {
                if a.max_radius > 0.0 {
                    contacts = ContactScratch::try_new(max_n)?;
                }
            } else {
                vertex_normals = vec![Vec3::ZERO; max_n];
                face_cache = a
                    .faces
                    .iter()
                    .map(|&[f0, f1, f2]| [f0 as u32, f1 as u32, f2 as u32])
                    .collect();
            }
        }
        let mut prepared_local_colliders = Vec::new();
        if c.max_local_colliders > 0 {
            prepared_local_colliders
                .try_reserve_exact(c.max_local_colliders)
                .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        }
        let mut manifold = SoftBodyManifold3d::default();
        if c.enable_rigid_coupling {
            let cap = max_n
                .checked_mul(c.max_rigid_contacts_per_particle)
                .ok_or(baryx_3d::PhysicsError::CapacityExceeded)?;
            manifold.reserve(cap)?;
        }
        let lra_n = if a.lra.is_empty() { 0 } else { max_n };
        let hair_grid = HairGridScratch::new(a, c.hair_grid);
        let split_scratch = if split_cap > 0 {
            VertexSplitScratch::new(max_n, a.faces.len())
        } else {
            VertexSplitScratch::new(0, 0)
        };
        Ok(Self {
            tear_events: Vec::with_capacity(a.distances.len() + extra_edges),
            emitted_edges: vec![
                0;
                if split_cap > 0 {
                    (a.distances.len() + extra_edges).div_ceil(32)
                } else {
                    0
                }
            ],
            lra_queue: Vec::with_capacity(lra_n),
            lra_component: vec![0; lra_n],
            weights: vec![0.0; max_n],
            nh_recovery: vec![
                Vec3::ZERO;
                if a.neo_hookean_tets.is_empty() {
                    0
                } else {
                    max_n
                }
            ],
            rod_scratch: vec![
                Vec3::ZERO;
                if a.rods.is_empty() && a.angle_limits.is_empty() {
                    0
                } else {
                    max_n
                }
            ],
            previous: vec![Vec3::ZERO; max_n],
            prev_rod_rot: vec![Quat::IDENTITY; a.rods.len()],
            lambda: [
                vec![0.0; a.distances.len() + extra_edges],
                vec![0.0; a.bends.len()],
                vec![0.0; a.volumes.len()],
            ],
            lambda_nh: vec![[0.0; 2]; a.neo_hookean_tets.len()],
            lambda_angle: vec![0.0; a.angle_limits.len()],
            lambda_rod_ss: vec![Vec3::ZERO; a.rods.len()],
            lambda_rod_bt: vec![Vec3::ZERO; a.rod_bends.len()],
            lambda_rod_root_bt: vec![Vec3::ZERO; a.hair_strands.len()],
            dist_out: distance::scratch(a),
            bend_out: bending::scratch(a),
            vol_out: volume::scratch(a),
            nh_out: neo_hookean::scratch(a),
            topology_dirty: true,
            seams: crate::asset::Csr::for_seams(max_n, if collision { extra_edges } else { 0 })?,
            contacts,
            self_grid,
            surface_tree: crate::skinning::SurfaceTree::new(vertex_normals.len()),
            vertex_normals,
            face_cache,
            prepared_local_colliders,
            hair_grid,
            split_scratch,
            manifold,
            coupling: CollidingShapeCache::new(a, c)?,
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
        listener: Option<&mut (dyn SoftBodyContactListener + '_)>,
    ) -> Result {
        let res = self.solve_inner(world, a, c, f, dt, scheduler, listener);
        self.coupling.release_shape_refs();
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_inner(
        &mut self,
        world: &mut World3dCore<P>,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        f: &mut Frame<P>,
        dt: f32,
        scheduler: &dyn TaskScheduler,
        listener: Option<&mut (dyn SoftBodyContactListener + '_)>,
    ) -> Result {
        let rest_rotation = if f.local_frame_active {
            Quat::IDENTITY
        } else {
            f.initial_rot
        };
        // --- Distance LOD: frozen (`blend == 0.0`) or skipped step cadence ---
        if f.lod_blend <= 0.0 {
            self.manifold.clear();
            let active_n = f.active_particles;
            for i in 0..active_n {
                let target = f.anim_target_local(a, i);
                f.x[i] = match f.pins[i] {
                    Pin::Fixed(p) if !f.skeleton_bound || !Self::follows_skeleton(f, a, i) => p,
                    Pin::Fixed(_) => {
                        f.pins[i] = Pin::Fixed(target);
                        target
                    }
                    _ => target,
                };
                f.velocity[i] = Vec3::ZERO;
            }
            let pose = HairPose {
                rotation: rest_rotation,
                targets: f.anim_targets_active.then_some(&f.anim_targets_curr),
            };
            for r in 0..f.rod_rotations.len() {
                f.rod_rotations[r] = pose.bishop(&a.rods[r], a.rods[r].bishop);
                f.rod_ang_vel[r] = Vec3::ZERO;
            }
            f.lod_tick_accum = 0;
            f.lod_dt_accum = 0.0;
            f.prev_ref_pos = f.ref_pos;
            f.prev_ref_rot = f.ref_rot;
            f.ref_lin_vel = Vec3::ZERO;
            f.ref_ang_vel = Vec3::ZERO;
            f.ref_has_delta = false;
            commit_local_collider_prevs(f);
            commit_skinned_prevs(f);
            return Ok(());
        }

        let (eff_dt, eff_substeps) = if f.lod_step_interval > 1 {
            let next_ticks = f.lod_tick_accum.saturating_add(1);
            let accum_dt = flush_subnormal_f32(f.lod_dt_accum + dt);
            // Bound skipped rotation to a quarter turn so the shortest arc retains its sign.
            let turning = f.local_frame_active
                && abs_f32(f.prev_ref_rot.dot(f.ref_rot)) <= core::f32::consts::FRAC_1_SQRT_2;
            if next_ticks < f.lod_step_interval && !turning {
                // Preserve last-solved reference frame, collider, and animation histories across
                // skipped ticks so full motion and real elapsed time are integrated cleanly on solve.
                f.lod_tick_accum = next_ticks;
                f.lod_dt_accum = accum_dt;
                self.manifold.clear();
                return Ok(());
            }
            f.lod_tick_accum = 0;
            f.lod_dt_accum = 0.0;
            let min_for_stability = ceil_f32(accum_dt / 0.025) as u32;
            let substeps = c.substeps.max(min_for_stability).min(4096);
            (accum_dt, substeps)
        } else {
            (dt, c.substeps)
        };

        let level = SimdLevel::resolve(world.config().simd_mode);
        let gravity = world.gravity();
        let h = eff_dt / eff_substeps as f32;
        let hh = h * h;

        // Wake automatically if host gravity changed or active external/v0.4 drivers exist.
        if f.sleeping
            && (f.tick.is_none()
                || gravity != f.last_gravity
                || c.pressure > 0.0
                || f.skinned_has_prev
                || f.anim_targets_has_prev
                || f.ref_has_delta
                || f.wind_zone_count > 0
                || f.local_collider_count > 0
                || !c.allow_sleeping)
        {
            f.wake();
        }
        f.last_gravity = gravity;

        // Clear manifold and gather colliding shapes ONCE per tick.
        self.manifold.clear();
        self.coupling
            .determine_colliding_shapes(world, a, c, f, eff_dt, listener)?;

        // While sleeping, wake on any awake moving candidate or pinned body motion; otherwise skip solve.
        if f.sleeping {
            if self.coupling.has_any_moving_candidate() || self.coupling.has_pinned_body_motion() {
                f.wake();
            } else {
                return Ok(());
            }
        }

        let base_n = f.base_particles;
        let has_weight_map = a.weight_map.is_some();
        let multilayer = (c.enable_self_collision || c.enable_surface_self_collision)
            && a.weight_map.as_ref().is_some_and(|wm| wm.has_multilayer());
        let has_multilayer_or_surface_self = c.enable_surface_self_collision || multilayer;
        let has_wind_zones = f.wind_zone_count > 0;
        let has_local_colliders = f.local_collider_count > 0;

        // Precompute clamped SE(3) local-space motion plan (ZERO when local_frame_active == false).
        let motion_plan = if f.local_frame_active && f.ref_has_delta {
            let world_dp = f.ref_pos.sub_to_f32(f.prev_ref_pos);
            let ref_dt = if f.lod_step_interval == 1 && f.ref_step_dt > 1e-12 {
                f.ref_step_dt
            } else {
                eff_dt
            };
            FrameMotionPlan::compute(
                world_dp,
                f.prev_ref_rot,
                f.ref_rot,
                ref_dt,
                eff_substeps,
                f.local_space,
            )
        } else {
            FrameMotionPlan::ZERO
        };

        let g_accel_world = gravity * c.gravity_scale;
        let max_v_sq = c.max_linear_velocity * c.max_linear_velocity;

        self.emitted_edges.fill(0);
        let mut last_frame_delta = SubstepFrameDelta::ZERO;
        for step in 1..=eff_substeps {
            let active_n = f.active_particles;
            if self.topology_dirty {
                if !a.lra.is_empty() {
                    self.refresh_components(a, f);
                }
                if f.split_dirty && (c.enable_self_collision || c.enable_surface_self_collision) {
                    self.seams.rebuild_seams(
                        active_n,
                        &f.dyn_edges[f.base_edges..f.active_edges],
                        &f.dyn_extra_torn_edges,
                    );
                }
                self.topology_dirty = false;
            }
            self.sync_weights(a, f);

            // 0. Exact SE(3) consecutive substep relative frame delta T_s^{-1} * T_{s-1}.
            let frame_delta = motion_plan.substep(step);
            last_frame_delta = frame_delta;
            if frame_delta.has_motion {
                let ls_cfg = f.local_space;
                for i in 0..active_n {
                    if matches!(f.pins[i], Pin::Fixed(_)) {
                        continue;
                    }
                    let w_inf = vertex_world_influence(a, f, i);
                    frame_delta.apply_particle(&mut f.x[i], &mut f.velocity[i], ls_cfg, w_inf);
                }
                for r in 0..f.rod_rotations.len() {
                    if a.rods[r].inv_mass <= 0.0 {
                        continue;
                    }
                    let r_inf = rod_world_influence(a, r);
                    frame_delta.apply_rod(
                        &mut f.rod_rotations[r],
                        &mut f.rod_ang_vel[r],
                        ls_cfg,
                        r_inf,
                    );
                }
            }

            self.previous[..active_n].copy_from_slice(&f.x[..active_n]);
            if !f.rod_rotations.is_empty() {
                self.prev_rod_rot.copy_from_slice(&f.rod_rotations);
            }
            self.coupling
                .advance_substep(world, step, eff_substeps, h)?;

            let sub_alpha = step as f32 / eff_substeps as f32;
            let anim_alpha = if f.anim_targets_has_prev {
                sub_alpha
            } else {
                1.0
            };
            let q_sub = if f.local_frame_active {
                if step == eff_substeps || !f.ref_has_delta {
                    f.ref_rot
                } else {
                    f.prev_ref_rot.slerp(f.ref_rot, sub_alpha)
                }
            } else {
                Quat::IDENTITY
            };
            let g_accel_sub = if f.local_frame_active {
                q_sub.inv_rotate(g_accel_world).flush_subnormal()
            } else {
                g_accel_world
            };
            // 1. Apply gravity, aerodynamic drag/lift (per-face or per-particle, with wind zones & weight map),
            //    ideal-gas pressure, and 3D hair clumping grid.
            for i in 0..active_n {
                if let Pin::Fixed(p) = f.pins[i] {
                    let anchor = if f.skeleton_bound && Self::follows_skeleton(f, a, i) {
                        f.anim_targets_prev[i]
                            .lerp(f.anim_targets_curr[i], anim_alpha)
                            .flush_subnormal()
                    } else {
                        p
                    };
                    f.pins[i] = Pin::Fixed(anchor);
                    f.x[i] = anchor;
                    f.velocity[i] = Vec3::ZERO;
                } else if let Some(wm) = a.weight_map.as_ref() {
                    let bi = base_vertex(i, base_n, &f.split_parent);
                    let gs = wm.gravity_scale[bi];
                    let accel = match a.hair_gravity.get(bi) {
                        Some(Some(g)) => q_sub.inv_rotate(*g * c.gravity_scale).flush_subnormal(),
                        _ => g_accel_sub,
                    };
                    f.velocity[i] += accel * (gs * h);
                } else {
                    f.velocity[i] += g_accel_sub * h;
                }
            }

            if has_wind_zones {
                f.wind_time = flush_subnormal_f32(f.wind_time + h);
            }
            let offset = if f.local_frame_active && f.ref_has_delta {
                f.prev_ref_pos.sub_to_f32(f.ref_pos) * (1.0 - sub_alpha)
            } else {
                Vec3::ZERO
            };
            let air = AirFrame {
                q: q_sub,
                origin: f.origin.to_dvec3().offset(offset),
                delta: frame_delta,
            };

            if !a.faces.is_empty() {
                if c.aerodynamic_drag > 0.0 || c.aerodynamic_lift > 0.0 {
                    if !f.local_frame_active && !has_weight_map && !has_wind_zones && !f.split_dirty
                    {
                        // Unweighted world-space face path.
                        apply_face_aerodynamics_world_fast(a, c, f, &self.weights, h);
                    } else {
                        apply_face_aerodynamics_general(a, c, f, &self.weights, &air, h);
                    }
                }
                if c.pressure > 0.0 {
                    apply_pressure(a, c, f, &self.weights, h);
                }
            }
            if !a.rods.is_empty() {
                apply_rod_drag(a, c, f, &self.weights, &air, &mut self.rod_scratch, h);
            } else if a.faces.is_empty()
                && (f.wind != Vec3::ZERO || has_wind_zones || f.local_frame_active)
            {
                if !f.local_frame_active && !has_weight_map && !has_wind_zones {
                    apply_particle_wind_world_fast(f, &self.weights, c, h);
                } else {
                    apply_particle_wind_general(a, f, &self.weights, c, &air, h);
                }
            }

            // 3D Hair Eulerian velocity/density clumping grid (preallocated -> 0 allocs).
            if c.hair_grid.enabled {
                self.hair_grid.apply(
                    c.hair_grid,
                    a,
                    &f.x[..active_n],
                    &mut f.velocity[..active_n],
                    &self.weights[..active_n],
                    f.initial_rot,
                    f.local_frame_active,
                    h,
                );
            }

            for strand in &a.hair_strands {
                if strand.linear_damping_rate > 0.0 {
                    let factor = baryx_foundation::math::exp(-strand.linear_damping_rate * h);
                    let start = strand.vertex_start as usize;
                    for v in &mut f.velocity[start..start + strand.vertex_count as usize] {
                        *v = *v * factor;
                    }
                }
            }
            // Implicit unconditional velocity damping + position prediction + rod orientation integration.
            if let Some(wm) = a.weight_map.as_ref() {
                for i in 0..active_n {
                    if !matches!(f.pins[i], Pin::Fixed(_)) {
                        let bi = base_vertex(i, base_n, &f.split_parent);
                        let damp = 1.0 / (1.0 + c.damping * wm.damping[bi] * h);
                        f.velocity[i] = (f.velocity[i] * damp).flush_subnormal();
                        f.x[i] += f.velocity[i] * h;
                    }
                }
            } else {
                let damp = 1.0 / (1.0 + c.damping * h);
                for i in 0..active_n {
                    if !matches!(f.pins[i], Pin::Fixed(_)) {
                        f.velocity[i] = (f.velocity[i] * damp).flush_subnormal();
                        f.x[i] += f.velocity[i] * h;
                    }
                }
            }

            if !f.rod_rotations.is_empty() {
                integrate_rods(a, &mut f.rod_rotations, &mut f.rod_ang_vel, h);
            }

            // Zero per-substep XPBD Lagrange multipliers.
            for l in &mut self.lambda {
                l.fill(0.0);
            }
            self.nh_recovery.fill(Vec3::ZERO);
            self.lambda_nh.fill([0.0; 2]);
            self.lambda_angle.fill(0.0);
            self.lambda_rod_ss.fill(Vec3::ZERO);
            self.lambda_rod_bt.fill(Vec3::ZERO);
            self.lambda_rod_root_bt.fill(Vec3::ZERO);
            // 2. XPBD internal constraint iterations.
            let skin_alpha = if f.skinned_has_prev { sub_alpha } else { 1.0 };

            // Apply AnimDrive attraction ONCE per substep (independent of constraint iteration count)
            // before constraint iterations so distance, volume, LRA, backstop, and collider limits
            // are strictly preserved.
            if has_weight_map {
                apply_anim_drive_positions(a, f, &self.weights, anim_alpha, skin_alpha, h);
            }

            // Rod drag is complete. Reuse its scratch for one interpolated
            // palette shared by every root, global pose and cone iteration.
            let targets = if f.anim_targets_active && !self.rod_scratch.is_empty() {
                for (i, p) in self.rod_scratch[..base_n].iter_mut().enumerate() {
                    *p = f.anim_targets_prev[i]
                        .lerp(f.anim_targets_curr[i], anim_alpha)
                        .flush_subnormal();
                }
                Some(&self.rod_scratch[..base_n])
            } else {
                None
            };
            let pose = HairPose {
                rotation: rest_rotation,
                targets,
            };
            for iter in 0..c.iterations {
                if !a.distances.is_empty() {
                    distance::Pass {
                        level,
                        torn_edges: &f.torn_edges,
                        dyn_edges: f.split_dirty.then_some(f.dyn_edges.as_slice()),
                        plastic_rest: (!f.plastic_edge_rest.is_empty())
                            .then_some(f.plastic_edge_rest.as_slice()),
                        split_parent: &f.split_parent,
                        rest_rot: if f.local_frame_active {
                            Quat::IDENTITY
                        } else {
                            f.initial_rot
                        },
                        asset: a,
                        x: &mut f.x[..active_n],
                        weights: &self.weights[..active_n],
                        lambda: &mut self.lambda[0],
                        hh,
                        out: &self.dist_out,
                        scheduler,
                    }
                    .run();
                    if f.active_edges > f.base_edges {
                        distance::solve_extra_edges(
                            &a.rest,
                            if f.local_frame_active {
                                Quat::IDENTITY
                            } else {
                                f.initial_rot
                            },
                            &f.split_parent,
                            f.base_edges,
                            f.active_edges,
                            &f.dyn_edges,
                            &f.dyn_edge_rest,
                            &f.dyn_edge_comp,
                            &f.dyn_extra_torn_edges,
                            &mut f.x[..active_n],
                            &self.weights[..active_n],
                            &mut self.lambda[0],
                            hh,
                        );
                    }
                }
                if !a.bends.is_empty() {
                    bending::Pass {
                        level,
                        torn_bends: &f.torn_bends,
                        dyn_bends: f.split_dirty.then_some(f.dyn_bends.as_slice()),
                        plastic_rest: (!f.plastic_bend_rest.is_empty())
                            .then_some(f.plastic_bend_rest.as_slice()),
                        asset: a,
                        x: &mut f.x[..active_n],
                        weights: &self.weights[..active_n],
                        lambda: &mut self.lambda[1],
                        hh,
                        out: &self.bend_out,
                        scheduler,
                    }
                    .run();
                }
                if !a.volumes.is_empty() {
                    volume::Pass {
                        asset: a,
                        x: &mut f.x[..active_n],
                        weights: &self.weights[..active_n],
                        lambda: &mut self.lambda[2],
                        hh,
                        out: &self.vol_out,
                        scheduler,
                    }
                    .run();
                }
                if !a.neo_hookean_tets.is_empty() {
                    neo_hookean::Pass {
                        recovery: &mut self.nh_recovery,
                        level,
                        asset: a,
                        x: &mut f.x[..active_n],
                        weights: &self.weights[..active_n],
                        hh,
                        lambda: &mut self.lambda_nh,
                        out: &self.nh_out,
                        scheduler,
                    }
                    .run();
                }
                if !a.hair_strands.is_empty() && iter == 0 {
                    apply_hair_global_pose(
                        a,
                        &mut f.rod_rotations,
                        &mut f.x[..active_n],
                        &self.weights[..active_n],
                        pose,
                        h,
                    );
                }
                if !a.rods.is_empty() {
                    solve_cosserat_rods(
                        a,
                        &mut f.x[..active_n],
                        &self.weights[..active_n],
                        &mut f.rod_rotations,
                        &mut self.lambda_rod_ss,
                        &mut self.lambda_rod_bt,
                        &mut self.lambda_rod_root_bt,
                        pose,
                        hh,
                    );
                }
                if !a.lra.is_empty() {
                    apply_lra(a, f, &self.weights, &self.lra_component);
                }
                if !a.skinned.is_empty() && f.skinned_initialized {
                    apply_skinned(a, f, skin_alpha);
                }
                if c.enable_self_collision && !has_multilayer_or_surface_self {
                    self_contacts_spatial_hash(
                        a,
                        f,
                        &self.weights,
                        &mut self.self_grid,
                        &self.seams,
                        &mut self.contacts,
                        scheduler,
                    );
                }
                if !a.angle_limits.is_empty() {
                    solve_angle_limits(
                        &a.angle_limits,
                        Some(&mut self.lambda_angle),
                        &mut f.x[..active_n],
                        &self.weights[..active_n],
                        pose,
                        hh,
                        |_, _| None,
                    );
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

            // 4. Derive XPBD velocities BEFORE rigid/local contact position pushout (Split-Impulse!).
            let inv_h = 1.0 / h;
            for i in 0..active_n {
                f.x[i] = f.x[i].flush_subnormal();
                if matches!(f.pins[i], Pin::Fixed(_)) {
                    f.velocity[i] = Vec3::ZERO;
                } else {
                    let mut raw_dx = f.x[i] - self.previous[i];
                    if !self.nh_recovery.is_empty() {
                        raw_dx -= self.nh_recovery[i];
                    }
                    f.velocity[i] = (raw_dx * inv_h).flush_subnormal();
                }
            }
            if has_weight_map {
                apply_anim_drive_damping(a, f, &self.weights, frame_delta, eff_dt, h);
            }
            if !f.rod_rotations.is_empty() {
                derive_rod_angular_velocities(
                    a,
                    &self.prev_rod_rot,
                    &mut f.rod_rotations,
                    &mut f.rod_ang_vel,
                    h,
                );
            }

            // 5. Split-Impulse rigid & local collider contact pushout + independent velocity/friction.
            self.coupling.solve_contacts(
                world,
                a,
                c,
                f,
                &self.weights,
                &self.previous[..active_n],
                h,
                frame_delta,
                &mut self.manifold,
            )?;

            if has_local_colliders {
                prepare_local_colliders(
                    &f.local_colliders[..f.local_collider_count],
                    (step - 1) as f32 / eff_substeps as f32,
                    sub_alpha,
                    &mut self.prepared_local_colliders,
                );
                let radii = if f.split_dirty {
                    f.dyn_radii.as_slice()
                } else {
                    a.radii.as_slice()
                };
                let ls_cfg = f.local_space;
                let local_active = f.local_frame_active;
                let split_parent = &f.split_parent;
                resolve_local_colliders_velocity(
                    &self.prepared_local_colliders,
                    eff_dt,
                    &self.previous[..active_n],
                    &mut f.x[..active_n],
                    &mut f.velocity[..active_n],
                    &self.weights[..active_n],
                    radii,
                    c.collision_margin,
                    |i| vertex_collider_mask(a, base_n, split_parent, i),
                    |i, pos| {
                        if local_active && frame_delta.has_motion {
                            let w_inf = a.weight_map.as_ref().map_or(1.0, |wm| {
                                wm.world_transform_influence[base_vertex(i, base_n, split_parent)]
                            });
                            frame_delta.carried_velocity(pos, ls_cfg, w_inf)
                        } else {
                            Vec3::ZERO
                        }
                    },
                );
            }
            // Surface recovery must not contribute to the next substep's velocity.
            if has_multilayer_or_surface_self {
                let radii = if f.split_dirty {
                    &f.dyn_radii
                } else {
                    &a.radii
                };
                let faces_slice = if f.split_dirty {
                    f.dyn_faces.as_slice()
                } else {
                    self.face_cache.as_slice()
                };
                // A correction of the middle layer can invalidate a previously visited pair.
                let passes = if multilayer { 2 } else { 1 };
                for _ in 0..passes {
                    multilayer_self_collision(
                        a,
                        &mut f.x,
                        &self.weights,
                        radii,
                        active_n,
                        f.split_dirty,
                        &f.dyn_edges,
                        &self.seams,
                        faces_slice,
                        &f.torn_edges,
                        &f.torn_faces,
                        &f.split_parent,
                        &mut self.self_grid,
                        &mut self.vertex_normals,
                        &mut self.surface_tree,
                    );
                }
            }
            // Reconcile hard cones after split position corrections. Conflicting
            // limits yield to final body clearance without another friction impulse.
            let repair_cones = !a.angle_limits.is_empty()
                && (has_local_colliders || has_multilayer_or_surface_self)
                && !self.manifold.has_solid_contact();
            if repair_cones {
                let radii = if f.split_dirty {
                    &f.dyn_radii
                } else {
                    &a.radii
                };
                solve_angle_limits(
                    &a.angle_limits,
                    None,
                    &mut f.x[..active_n],
                    &self.weights[..active_n],
                    pose,
                    hh,
                    |i, p| {
                        if !has_local_colliders {
                            return None;
                        }
                        let mask = vertex_collider_mask(a, base_n, &f.split_parent, i);
                        self.prepared_local_colliders
                            .iter()
                            .filter(|col| col.collision_group & mask != 0)
                            .filter_map(|col| {
                                col.evaluate_contact(p, radii[i] + c.collision_margin)
                                    .map(|(n, d, _)| (n, d))
                            })
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                    },
                );
            }
            if has_local_colliders && (repair_cones || has_multilayer_or_surface_self) {
                let radii = if f.split_dirty {
                    &f.dyn_radii
                } else {
                    &a.radii
                };
                project_local_colliders_clearance(
                    &self.prepared_local_colliders,
                    &mut f.x[..active_n],
                    &self.weights[..active_n],
                    radii,
                    c.collision_margin,
                    |i| vertex_collider_mask(a, base_n, &f.split_parent, i),
                );
            }

            // 6. Clamp maximum linear particle velocity to prevent transient energy cascades.
            for i in 0..active_n {
                if !matches!(f.pins[i], Pin::Fixed(_)) {
                    let v_sq = f.velocity[i].length_squared();
                    if v_sq > max_v_sq {
                        f.velocity[i] = (f.velocity[i] * (c.max_linear_velocity / sqrt_f32(v_sq)))
                            .flush_subnormal();
                    }
                }
            }

            // 7. Plasticity flow (permanent rest length & rest dihedral angle updates).
            if c.plasticity.any_active() {
                apply_plasticity(a, c.plasticity, f, h);
            }

            f.validate()?;

            // 8. Sample final positions for strain-based tearing (Bitset or VertexSplit).
            //    Measure elastic strain from current plastic rest length when plasticity is active.
            if c.max_edge_strain > 0.0 {
                let before = self.tear_events.len();
                let has_plastic = !f.plastic_edge_rest.is_empty();
                match c.tear_mode {
                    TearMode::Bitset => {
                        for (i, e) in a.distances.iter().enumerate() {
                            if is_bit_set(&f.torn_edges, i) {
                                continue;
                            }
                            let [u, v] = e.vertices;
                            let rest_len = if has_plastic {
                                f.plastic_edge_rest[i]
                            } else {
                                e.rest_length
                            };
                            if rest_len <= 0.0 {
                                continue;
                            }
                            let d = DVec3::from(f.x[v]) - DVec3::from(f.x[u]);
                            let strain = sqrt_f64(d.dot(d)) / f64::from(rest_len) - 1.0;
                            let strain_f32 = min_f32(strain as f32, f32::MAX);
                            if strain > f64::from(c.max_edge_strain)
                                && strain_f32 > c.max_edge_strain
                            {
                                mark_edge_torn(a, f, i);
                                self.tear_events.push(SoftBodyTearEvent {
                                    edge_index: i,
                                    vertices: e.vertices,
                                    strain: strain_f32,
                                });
                            }
                        }
                    }
                    TearMode::VertexSplit => {
                        let edge_limit = f.active_edges;
                        for i in 0..edge_limit {
                            if is_dyn_edge_torn(f, i) || is_bit_set(&self.emitted_edges, i) {
                                continue;
                            }
                            let [u, v] = f.dyn_edges[i].map(|k| k as usize);
                            let rest_len = if i < f.base_edges {
                                if has_plastic {
                                    f.plastic_edge_rest[i]
                                } else {
                                    a.distances[i].rest_length
                                }
                            } else {
                                f.dyn_edge_rest[i]
                            };
                            if rest_len <= 0.0 {
                                continue;
                            }
                            let d = DVec3::from(f.x[v]) - DVec3::from(f.x[u]);
                            let strain = sqrt_f64(d.dot(d)) / f64::from(rest_len) - 1.0;
                            let strain_f32 = min_f32(strain as f32, f32::MAX);
                            if strain > f64::from(c.max_edge_strain)
                                && strain_f32 > c.max_edge_strain
                                && split_vertex_at_edge(a, f, &mut self.split_scratch, i)
                            {
                                set_bit(&mut self.emitted_edges, i);
                                self.tear_events.push(SoftBodyTearEvent {
                                    edge_index: i,
                                    vertices: [u, v],
                                    strain: strain_f32,
                                });
                            }
                        }
                    }
                }
                self.topology_dirty = self.tear_events.len() != before;
            }
        }
        // A later substep can break a lower ID. Each edge appears at most once per tick.
        self.tear_events
            .sort_unstable_by_key(|event| event.edge_index);

        // Release cloned shape refs before flushing deferred rigid and sleeping tree loads.
        self.coupling.release_shape_refs();
        self.coupling.flush_impulses(world)?;

        // Commit moving reference frame, last-solved carried velocities, local colliders, and skinning histories.
        if f.local_frame_active {
            f.prev_ref_pos = f.ref_pos;
            f.prev_ref_rot = f.ref_rot;
            f.ref_has_delta = false;
            if motion_plan.has_motion {
                f.ref_lin_vel = last_frame_delta.frame_lin_vel_local;
                f.ref_ang_vel = last_frame_delta.frame_ang_vel_local;
            } else {
                f.ref_lin_vel = Vec3::ZERO;
                f.ref_ang_vel = Vec3::ZERO;
            }
        }
        commit_local_collider_prevs(f);
        commit_skinned_prevs(f);

        self.manifold.finish();

        // Auto-recenter local origin when local bounds center drifts beyond threshold (disabled in
        // local reference-frame mode where `origin` tracks `ref_pos` directly).
        if c.auto_recenter_origin && !f.local_frame_active && !f.x.is_empty() {
            let active_n = f.active_particles;
            let mut lo = f.x[0];
            let mut hi = lo;
            for &p in &f.x[1..active_n] {
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let center = (lo + hi) * 0.5;
            if center.length_squared() > AUTO_RECENTER_THRESHOLD_SQ {
                f.recenter_local(center);
                for p in &mut self.previous[..active_n] {
                    *p = (*p - center).flush_subnormal();
                }
                for contact in &mut self.manifold.contacts {
                    contact.local_point = (contact.local_point - center).flush_subnormal();
                }
                f.validate()?;
            }
        }

        // SoftBody sleep accumulation.
        if c.allow_sleeping && self.tear_events.is_empty() {
            let active_n = f.active_particles;
            let thresh_sq = c.sleep_velocity_threshold * c.sleep_velocity_threshold;
            let mut max_v2 = 0.0_f32;
            for i in 0..active_n {
                if self.weights[i] > 0.0 {
                    max_v2 = max_f32(max_v2, f.velocity[i].length_squared());
                }
            }
            if max_v2 <= thresh_sq && c.pressure == 0.0 {
                f.sleep_timer += eff_dt;
                if f.sleep_timer >= c.sleep_time_threshold {
                    f.sleeping = true;
                    for i in 0..active_n {
                        if self.weights[i] > 0.0 {
                            f.velocity[i] = Vec3::ZERO;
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

    fn sync_weights(&mut self, a: &SoftBodyAsset3d, f: &Frame<P>) {
        let active_n = f.active_particles;
        self.weights[active_n..].fill(0.0);
        for (i, weight) in self.weights[..active_n].iter_mut().enumerate() {
            *weight = f.effective_inv_mass(a, i);
        }
    }

    fn refresh_components(&mut self, a: &SoftBodyAsset3d, f: &Frame<P>) {
        if f.split_dirty {
            // Deterministic zero-allocation Union-Find over live dynamic edges `dyn_edges[..active_edges]`.
            let n = f.active_particles;
            let parent = &mut self.lra_component[..n];
            for (v, slot) in parent.iter_mut().enumerate() {
                *slot = v as u32;
            }
            let find = |p: &mut [u32], mut x: usize| -> usize {
                while p[x] as usize != x {
                    let gp = p[p[x] as usize];
                    p[x] = gp;
                    x = gp as usize;
                }
                x
            };
            for ei in 0..f.active_edges {
                if is_dyn_edge_torn(f, ei) {
                    continue;
                }
                let [u, v] = f.dyn_edges[ei].map(|k| k as usize);
                let ru = find(parent, u);
                let rv = find(parent, v);
                if ru != rv {
                    if ru < rv {
                        parent[rv] = ru as u32;
                    } else {
                        parent[ru] = rv as u32;
                    }
                }
            }
            for v in 0..n {
                // Complete path compression before converting to one-based IDs.
                parent[v] = find(parent, v) as u32;
            }
            for id in parent {
                *id += 1;
            }
            return;
        }
        let base_n = f.base_particles;
        if f.torn_edges.iter().all(|&w| w == 0) {
            self.lra_component[..base_n].fill(1);
            return;
        }
        a.distance_components(
            &mut self.lra_component[..base_n],
            &mut self.lra_queue,
            |edge| is_bit_set(&f.torn_edges, edge),
        );
    }
}

pub(crate) fn commit_local_collider_prevs<P>(f: &mut Frame<P>) {
    for c in &mut f.local_colliders[..f.local_collider_count] {
        c.prev_shape = c.curr.shape;
    }
}

pub(crate) fn commit_skinned_prevs<P>(f: &mut Frame<P>) {
    if f.skinned_initialized {
        f.skinned_prev.copy_from_slice(&f.skinned_curr);
        f.skinned_has_prev = false;
    }
    if f.anim_targets_active {
        f.anim_targets_prev.copy_from_slice(&f.anim_targets_curr);
        f.anim_targets_has_prev = false;
    }
}

#[inline]
fn vertex_world_influence<P>(a: &SoftBodyAsset3d, f: &Frame<P>, i: usize) -> f32 {
    a.weight_map.as_ref().map_or(1.0, |wm| {
        wm.world_transform_influence[base_vertex(i, f.base_particles, &f.split_parent)]
    })
}

#[inline]
fn vertex_collider_mask(a: &SoftBodyAsset3d, base_n: usize, split_parent: &[u32], i: usize) -> u32 {
    a.weight_map.as_ref().map_or(u32::MAX, |wm| {
        wm.collider_mask[base_vertex(i, base_n, split_parent)]
    })
}

/// Visit an authored vertex and its active split descendants in stable index order.
fn descendants(
    vertex: usize,
    base: usize,
    active: usize,
    parents: &[u32],
) -> impl Iterator<Item = usize> + '_ {
    core::iter::once(vertex)
        .chain((base..active).filter(move |&i| parents[i - base] as usize == vertex))
}

mod self_collision;
use self_collision::*;

#[cfg(test)]
mod scratch_allocation_tests {
    use super::*;
    use crate::asset::SoftBodyAsset3d;

    #[test]
    fn zero_radius_self_collision_skips_coloring_scratch_allocation() {
        let mut asset = SoftBodyAsset3d::cloth_grid(34, 34, 0.1, 0.1, 0.0, 0.01).unwrap();
        assert!(asset.particle_count() >= 1024);
        let cfg = SoftBodyConfig3d {
            enable_self_collision: true,
            enable_surface_self_collision: false,
            ..SoftBodyConfig3d::default()
        };
        let nonzero = Solver::<Vec3>::new(&asset, cfg).unwrap();
        assert!(nonzero.contacts.capacity_pairs() > 0);
        asset.radii.fill(0.0);
        asset.max_radius = 0.0;
        let zero = Solver::<Vec3>::new(&asset, cfg).unwrap();
        assert_eq!(zero.contacts.capacity_pairs(), 0);
    }
}
