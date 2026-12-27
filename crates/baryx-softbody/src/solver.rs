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
    skinning::{
        SpatialHashGrid, are_self_collision_excluded, floor_cell_clamped, multilayer_self_collision,
    },
    state::{
        Frame, Pin, effective_split_capacity, extra_edge_capacity_for, is_bit_set, mark_edge_torn,
        set_bit,
    },
    tearing::{
        VertexSplitScratch, apply_plasticity, base_vertex, is_dyn_edge_torn, split_vertex_at_edge,
    },
    wind::sample_wind_zones,
};
use alloc::{sync::Arc, vec, vec::Vec};
use baryx_3d::{DVec3, Quat, TaskScheduler, Vec3, World3dCore, WorldPos3};
use baryx_foundation::{
    math::{abs_f32, ceil_f32, flush_subnormal_f32, max_f32, min_f32, powf, sqrt_f32, sqrt_f64},
    simd::SimdLevel,
};
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

const AUTO_RECENTER_THRESHOLD_SQ: f32 = 64.0; // 8.0 metres

pub(crate) struct Solver<P: WorldPos3> {
    pub(crate) manual_pins: Arc<[AtomicU32]>,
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
    fn follows_skeleton(&self, a: &SoftBodyAsset3d, i: usize) -> bool {
        a.weights.get(i) == Some(&0.)
            && self.manual_pins[i / 32].load(Relaxed) & (1 << (i % 32)) == 0
    }

    pub fn new(extension_id: u32, a: &SoftBodyAsset3d, c: SoftBodyConfig3d) -> Result<Self> {
        let base_n = a.particle_count();
        let split_cap = effective_split_capacity(a, c)?;
        let max_n = base_n + split_cap;
        let extra_edges = extra_edge_capacity_for(a.distances.len(), split_cap)?;
        let mut self_grid = SpatialHashGrid::empty();
        let mut vertex_normals = Vec::new();
        let mut face_cache = Vec::new();
        if c.enable_self_collision || c.enable_surface_self_collision {
            self_grid = SpatialHashGrid::try_new(max_n)?;
            let needs_surface = c.enable_surface_self_collision
                || a.weight_map.as_ref().is_some_and(|wm| wm.has_multilayer());
            if needs_surface {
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
            manifold
                .contacts
                .try_reserve(cap)
                .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        }
        let lra_n = if a.lra.is_empty() { 0 } else { max_n };
        let hair_grid = HairGridScratch::new(a, c.hair_grid);
        let split_scratch = if split_cap > 0 {
            VertexSplitScratch::new(max_n, a.faces.len())
        } else {
            VertexSplitScratch::new(0, 0)
        };
        Ok(Self {
            manual_pins: (0..base_n.div_ceil(32))
                .map(|_| AtomicU32::new(0))
                .collect(),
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
            self_grid,
            surface_tree: crate::skinning::SurfaceTree::new(vertex_normals.len()),
            vertex_normals,
            face_cache,
            prepared_local_colliders,
            hair_grid,
            split_scratch,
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
        mut listener: Option<&mut (dyn SoftBodyContactListener + '_)>,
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
                    Pin::Fixed(p) if !f.skeleton_bound || !self.follows_skeleton(a, i) => p,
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
        self.coupling.determine_colliding_shapes(
            world,
            a,
            c,
            f,
            eff_dt,
            listener.as_deref_mut(),
        )?;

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

        // Rebuild LRA components from the loaded frame so manual cuts, pin changes and restores need no dirty flag.
        if !a.lra.is_empty() {
            self.refresh_components(a, f);
        }

        self.emitted_edges.fill(0);
        let mut last_frame_delta = SubstepFrameDelta::ZERO;
        for step in 1..=eff_substeps {
            let active_n = f.active_particles;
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
            self.coupling.advance_substep(step, eff_substeps, h);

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
                    let anchor = if f.skeleton_bound && self.follows_skeleton(a, i) {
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
                f.wind_time += h;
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
                    self_contacts_spatial_hash(a, f, &self.weights, &mut self.self_grid);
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
                        f.active_edges,
                        f.base_edges,
                        faces_slice,
                        &f.torn_edges,
                        &f.dyn_extra_torn_edges,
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
                && self.manifold.contacts.iter().all(|hit| hit.is_sensor);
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
                if self.tear_events.len() != before && step < eff_substeps && !a.lra.is_empty() {
                    self.refresh_components(a, f);
                }
            }
        }
        // A later substep can break a lower ID. Each edge appears at most once per tick.
        self.tear_events
            .sort_unstable_by_key(|event| event.edge_index);

        // Tick-end: release cloned shape refs before world writes, then flush impulses.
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

        // Notify listener once at tick end if any contact occurred.
        if !self.manifold.is_empty()
            && let Some(l) = listener
        {
            l.on_contact_added(&self.manifold);
        }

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

/// Applies unilateral LRA clamps ONLY when `anchor` is currently pinned and `vertex` is movable.
fn apply_lra<P>(a: &SoftBodyAsset3d, f: &mut Frame<P>, w: &[f32], component: &[u32]) {
    for (i, row) in a.lra.iter().enumerate() {
        for vi in descendants(
            row.vertex,
            f.base_particles,
            f.active_particles,
            &f.split_parent,
        ) {
            if matches!(f.pins[row.anchor], Pin::Free)
                || !matches!(f.pins[vi], Pin::Free)
                || ((vi >= f.base_particles || is_bit_set(&a.lra_graph_connected, i))
                    && (component[row.anchor] == 0 || component[vi] != component[row.anchor]))
                || w[vi] <= 0.0
            {
                continue;
            }
            let anchor_pos = f.x[row.anchor];
            let delta = f.x[vi] - anchor_pos;
            let d2 = delta.length_squared();
            let max_d = row.max_distance;
            if d2 > max_d * max_d {
                let d = sqrt_f32(d2);
                if d > 1e-20 {
                    f.x[vi] = anchor_pos + delta * (max_d / d);
                }
            }
        }
    }
}

/// Applies soft-skinning outer radius clamp and spherical/planar backstop exclusion with linear
/// substep interpolation `prev -> curr`.
fn apply_skinned<P>(a: &SoftBodyAsset3d, f: &mut Frame<P>, alpha: f32) {
    let scale = f.skinned_scale;
    for (k, row) in a.skinned.iter().enumerate() {
        for vi in descendants(
            row.vertex,
            f.base_particles,
            f.active_particles,
            &f.split_parent,
        ) {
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

            // Backstop exclusion sphere (or exact plane when `backstop_radius >= 1e5`).
            if row.backstop_radius > 0.0 && row.backstop_distance < max_dist {
                let normal = f.skinned_normals[k];
                if normal.length_squared() > 1e-12 {
                    let r = row.backstop_radius;
                    if r >= 1.0e5 {
                        let plane_pt = skin_pos - normal * row.backstop_distance;
                        let sd = (f.x[vi] - plane_pt).dot(normal);
                        if sd < 0.0 {
                            f.x[vi] = (f.x[vi] - normal * sd).flush_subnormal();
                        }
                    } else {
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
}

/// Applies per-vertex `AnimDrive` soft attraction toward live skinned targets.
fn apply_anim_drive_positions<P>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    anim_alpha: f32,
    skin_alpha: f32,
    h: f32,
) {
    let Some(wm) = &a.weight_map else {
        return;
    };
    let dt_ratio = max_f32(1e-6, h * 60.0);
    if f.anim_targets_active {
        for i in 0..f.active_particles {
            let bi = base_vertex(i, f.base_particles, &f.split_parent);
            let k = wm.anim_drive_stiffness[bi];
            if k <= 0.0 || w[i] <= 0.0 || !matches!(f.pins[i], Pin::Free) {
                continue;
            }
            let target = f.anim_targets_prev[bi].lerp(f.anim_targets_curr[bi], anim_alpha);
            let k_sub = if k >= 1.0 {
                1.0
            } else {
                1.0 - powf(1.0 - k, dt_ratio)
            };
            f.x[i] = f.x[i].lerp(target, k_sub).flush_subnormal();
        }
    } else if f.skinned_initialized {
        for (idx, row) in a.skinned.iter().enumerate() {
            let bi = row.vertex;
            for i in descendants(bi, f.base_particles, f.active_particles, &f.split_parent) {
                let k = wm.anim_drive_stiffness[bi];
                if k <= 0.0 || w[i] <= 0.0 || !matches!(f.pins[i], Pin::Free) {
                    continue;
                }
                let target = f.skinned_prev[idx].lerp(f.skinned_curr[idx], skin_alpha);
                let k_sub = if k >= 1.0 {
                    1.0
                } else {
                    1.0 - powf(1.0 - k, dt_ratio)
                };
                f.x[i] = f.x[i].lerp(target, k_sub).flush_subnormal();
            }
        }
    }
}

/// Applies per-vertex `AnimDrive` velocity damping toward live skinned target velocity,
/// incorporating carried frame velocity in local-space mode so damping matches `v_stored`.
fn apply_anim_drive_damping<P>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    frame_delta: SubstepFrameDelta,
    tick_dt: f32,
    h: f32,
) {
    let Some(wm) = &a.weight_map else {
        return;
    };
    let inv_dt = if tick_dt > 1e-12 { 1.0 / tick_dt } else { 0.0 };
    let dt_ratio = max_f32(1e-6, h * 60.0);
    let carried_for = |i: usize, pos: Vec3| -> Vec3 {
        if f.local_frame_active && frame_delta.has_motion {
            frame_delta.carried_velocity(pos, f.local_space, wm.world_transform_influence[i])
        } else {
            Vec3::ZERO
        }
    };
    if f.anim_targets_active {
        for i in 0..f.active_particles {
            let bi = base_vertex(i, f.base_particles, &f.split_parent);
            let kd = wm.anim_drive_damping[bi];
            if kd <= 0.0 || w[i] <= 0.0 || !matches!(f.pins[i], Pin::Free) {
                continue;
            }
            let v_local = if f.anim_targets_has_prev {
                (f.anim_targets_curr[bi] - f.anim_targets_prev[bi]) * inv_dt
            } else {
                Vec3::ZERO
            };
            let v_target = (v_local + carried_for(bi, f.x[i])).flush_subnormal();
            let k_sub = if kd >= 1.0 {
                1.0
            } else {
                1.0 - powf(1.0 - kd, dt_ratio)
            };
            f.velocity[i] = f.velocity[i].lerp(v_target, k_sub).flush_subnormal();
        }
    } else if f.skinned_initialized {
        for (idx, row) in a.skinned.iter().enumerate() {
            let bi = row.vertex;
            for i in descendants(bi, f.base_particles, f.active_particles, &f.split_parent) {
                let kd = wm.anim_drive_damping[bi];
                if kd <= 0.0 || w[i] <= 0.0 || !matches!(f.pins[i], Pin::Free) {
                    continue;
                }
                let v_local = if f.skinned_has_prev {
                    (f.skinned_curr[idx] - f.skinned_prev[idx]) * inv_dt
                } else {
                    Vec3::ZERO
                };
                let v_target = (v_local + carried_for(bi, f.x[i])).flush_subnormal();
                let k_sub = if kd >= 1.0 {
                    1.0
                } else {
                    1.0 - powf(1.0 - kd, dt_ratio)
                };
                f.velocity[i] = f.velocity[i].lerp(v_target, k_sub).flush_subnormal();
            }
        }
    }
}

/// World-space face aerodynamics fast path without local drivers or weight maps.
fn apply_face_aerodynamics_world_fast<P>(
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

        let drag_factor =
            half_rho * c.aerodynamic_drag * area * (abs_f32(cos_theta) + 0.05) * speed;
        let f_drag = -v_rel * drag_factor;

        let n_perp = n - v_hat * cos_theta;
        let f_lift = -n_perp * (half_rho * c.aerodynamic_lift * area * speed * speed * cos_theta);

        let impulse_drag = f_drag * (h / 3.0);
        let impulse_lift = f_lift * (h / 3.0);

        for i in [i0, i1, i2] {
            let wi = w[i];
            if wi <= 0.0 {
                continue;
            }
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

struct AirFrame {
    origin: DVec3,
    q: Quat,
    delta: SubstepFrameDelta,
}

impl AirFrame {
    fn wind<P>(&self, f: &Frame<P>, point: Vec3) -> Vec3 {
        let mut wind = f.wind;
        if f.wind_zone_count > 0 {
            let p = self.origin.offset(self.q.rotate(point));
            wind += sample_wind_zones(&f.wind_zones[..f.wind_zone_count], p, f.wind_time);
        }
        self.q.inv_rotate(wind)
    }

    fn velocity<P>(&self, a: &SoftBodyAsset3d, f: &Frame<P>, i: usize) -> Vec3 {
        // Fixed pins store zero local velocity. Free particles include the inertial carry.
        let local = if matches!(f.pins[i], Pin::Fixed(_)) {
            Vec3::ZERO
        } else {
            f.velocity[i]
                - self.delta.carried_velocity(
                    f.x[i],
                    f.local_space,
                    vertex_world_influence(a, f, i),
                )
        };
        local - self.delta.induced_wind(f.local_space)
    }
}

/// Integrate the normal pressure on a cylinder. Sample every segment before applying
/// impulses so neighboring segments see the same incoming endpoint velocities.
fn apply_rod_drag<P>(
    a: &SoftBodyAsset3d,
    c: SoftBodyConfig3d,
    f: &mut Frame<P>,
    w: &[f32],
    air: &AirFrame,
    vel: &mut [Vec3],
    h: f32,
) {
    let k = 0.5 * c.air_density * c.aerodynamic_drag;
    if k <= 0.0 {
        return;
    }
    for (i, v) in vel[..f.active_particles].iter_mut().enumerate() {
        *v = air.velocity(a, f, i);
    }
    for rod in &a.rods {
        let [i, j] = rod.vertices;
        let edge = f.x[j] - f.x[i];
        let len = edge.length();
        if len <= 1e-10 {
            continue;
        }
        let tangent = edge * (1.0 / len);
        let rel = (vel[i] + vel[j]) * 0.5 - air.wind(f, (f.x[i] + f.x[j]) * 0.5);
        let perp = rel - tangent * rel.dot(tangent);
        let area = (a.radii[i] + a.radii[j]) * len;
        let drag = a
            .weight_map
            .as_ref()
            .map_or(1.0, |m| (m.drag[i] + m.drag[j]) * 0.5);
        let impulse = 0.5 * h * k * drag * area * perp.length();
        // Cap the shared impulse, retaining the 50/50 split even for unequal masses.
        let max_w = max_f32(w[i], w[j]);
        if max_w > 0.0 {
            let half = perp * min_f32(0.5 / max_w, impulse);
            f.velocity[i] -= half * w[i];
            f.velocity[j] -= half * w[j];
        }
    }
}

/// General per-face aerodynamics supporting local reference frames, wind zones, induced wind,
/// per-vertex drag/lift weight maps, and split-vertex faces.
fn apply_face_aerodynamics_general<P: WorldPos3>(
    a: &SoftBodyAsset3d,
    c: SoftBodyConfig3d,
    f: &mut Frame<P>,
    w: &[f32],
    air: &AirFrame,
    h: f32,
) {
    let half_rho = 0.5 * c.air_density;
    if half_rho <= 0.0 {
        return;
    }

    let wm = a.weight_map.as_ref();
    let base_n = f.base_particles;
    let face_count = a.faces.len();
    for face in 0..face_count {
        if is_bit_set(&f.torn_faces, face) {
            continue;
        }
        let [i0, i1, i2] = if f.split_dirty {
            f.dyn_faces[face].map(|v| v as usize)
        } else {
            a.faces[face]
        };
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

        let centroid = (f.x[i0] + f.x[i1] + f.x[i2]) * (1.0 / 3.0);
        let wind_local = air.wind(f, centroid);
        let (drag_mult, lift_mult) = if let Some(wm) = wm {
            let b0 = base_vertex(i0, base_n, &f.split_parent);
            let b1 = base_vertex(i1, base_n, &f.split_parent);
            let b2 = base_vertex(i2, base_n, &f.split_parent);
            (
                (wm.drag[b0] + wm.drag[b1] + wm.drag[b2]) * (1.0 / 3.0),
                (wm.lift[b0] + wm.lift[b1] + wm.lift[b2]) * (1.0 / 3.0),
            )
        } else {
            (1.0, 1.0)
        };

        let rel = [i0, i1, i2].map(|i| air.velocity(a, f, i) - wind_local);
        let v_rel = (rel[0] + rel[1] + rel[2]) * (1.0 / 3.0);
        let speed = v_rel.length();
        if speed < 1e-10 {
            continue;
        }
        let inv_speed = 1.0 / speed;
        let v_hat = v_rel * inv_speed;
        let cos_theta = v_hat.dot(n);

        let drag_factor = half_rho
            * (c.aerodynamic_drag * drag_mult)
            * area
            * (abs_f32(cos_theta) + 0.05)
            * speed;
        let f_drag = -v_rel * drag_factor;

        let n_perp = n - v_hat * cos_theta;
        let f_lift = -n_perp
            * (half_rho * (c.aerodynamic_lift * lift_mult) * area * speed * speed * cos_theta);

        let impulse_drag = f_drag * (h / 3.0);
        let impulse_lift = f_lift * (h / 3.0);

        for (i, v_rel_i) in [i0, i1, i2].into_iter().zip(rel) {
            let wi = w[i];
            if wi <= 0.0 {
                continue;
            }
            let mut dv_drag = impulse_drag * wi;
            let dv_drag_len = dv_drag.length();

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

/// World-space particle wind drag fast path for faceless 1D chains and point clouds.
fn apply_particle_wind_world_fast<P>(f: &mut Frame<P>, w: &[f32], c: SoftBodyConfig3d, h: f32) {
    let k = max_f32(0.0, c.aerodynamic_drag * c.air_density * 0.1);
    if k <= 0.0 {
        return;
    }
    for i in 0..f.active_particles {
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

/// General particle wind drag for unstructured point clouds with local frames, wind zones,
/// and per-vertex weight maps.
fn apply_particle_wind_general<P: WorldPos3>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    c: SoftBodyConfig3d,
    air: &AirFrame,
    h: f32,
) {
    let base_k = max_f32(0.0, c.aerodynamic_drag * c.air_density * 0.1);
    if base_k <= 0.0 {
        return;
    }

    let wm = a.weight_map.as_ref();
    let base_n = f.base_particles;
    for i in 0..f.active_particles {
        if w[i] <= 0.0 {
            continue;
        }
        let wind_local = air.wind(f, f.x[i]);
        let drag_m = wm.map_or(1.0, |m| m.drag[base_vertex(i, base_n, &f.split_parent)]);
        let k = base_k * drag_m;
        let v_rel = air.velocity(a, f, i) - wind_local;
        let speed = v_rel.length();
        if speed > 1e-10 && k > 0.0 {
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
    if f.x.is_empty() || f.split_dirty || f.torn_faces.iter().any(|&word| word != 0) {
        return;
    }
    let mut lo = f.x[0];
    let mut hi = lo;
    for &p in &f.x[1..f.active_particles] {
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

/// Deterministic spatial-hash self-collision with O(1) cell span lookup, 1-ring topological
/// neighbor exclusion (including dynamic split neighbors and fresh split siblings), and zero
/// steady-state allocations.
fn self_contacts_spatial_hash<P>(
    a: &SoftBodyAsset3d,
    f: &mut Frame<P>,
    w: &[f32],
    grid: &mut SpatialHashGrid,
) {
    let n = f.active_particles;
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
    grid.build(&f.x[..n], inv_cell);

    let split_dirty = f.split_dirty;
    let base_n = f.base_particles;
    let active_edges = f.active_edges;
    let base_edges = f.base_edges;
    let radii = if split_dirty {
        f.dyn_radii.as_slice()
    } else {
        a.radii.as_slice()
    };

    for i in 0..n {
        let pi = f.x[i];
        let cx = floor_cell_clamped(pi.x * inv_cell);
        let cy = floor_cell_clamped(pi.y * inv_cell);
        let cz = floor_cell_clamped(pi.z * inv_cell);
        let x_lo = (cx - 1).max(grid.min_cx);
        let x_hi = (cx + 1).min(grid.max_cx);
        let y_lo = (cy - 1).max(grid.min_cy);
        let y_hi = (cy + 1).min(grid.max_cy);
        let z_lo = (cz - 1).max(grid.min_cz);
        let z_hi = (cz + 1).min(grid.max_cz);
        if x_lo > x_hi || y_lo > y_hi || z_lo > z_hi {
            continue;
        }
        grid.visit_box([x_lo, y_lo, z_lo], [x_hi, y_hi, z_hi], |j| {
            if j <= i {
                return;
            }
            let sum = w[i] + w[j];
            if sum <= 0.0 {
                return;
            }
            let r = f.x[j] - f.x[i];
            let d = radii[i] + radii[j];
            if r.length_squared() >= d * d {
                return;
            }
            if are_self_collision_excluded(
                a,
                i,
                j,
                base_n,
                split_dirty,
                &f.split_parent,
                &f.dyn_edges,
                active_edges,
                base_edges,
                &f.torn_edges,
                &f.dyn_extra_torn_edges,
                &f.dyn_faces,
                &f.torn_faces,
                torn,
            ) {
                return;
            }
            let len = r.length();
            let n_dir = if len > 1e-20 {
                r * (1.0 / len)
            } else {
                Vec3::X
            };
            let corr = n_dir * ((d - len) / sum);
            f.x[i] -= corr * w[i];
            f.x[j] += corr * w[j];
        });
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
        let c = SoftBodyConfig3d::default();
        let mut torn = Frame::new(&a, pose, c).unwrap();
        let mut expected = Frame::new(&reference, pose, c).unwrap();
        assert!(mark_edge_torn(&a, &mut torn, 0));
        for (asset, f) in [(&a, &mut torn), (&reference, &mut expected)] {
            f.wind = Vec3::ONE;
            apply_face_aerodynamics_world_fast(asset, c, f, &asset.weights, 0.01);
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
            let mut f = Frame::new(&a, BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY), c).unwrap();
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
