use crate::{
    Result, SoftBodyAsset3d, SoftBodyConfig3d, finite,
    local_space::SubstepFrameDelta,
    require,
    state::{Frame, Pin, effective_split_capacity, is_bit_set},
    tearing::base_vertex,
};
use alloc::vec::Vec;
use baryx_3d::{
    Aabb3, ArticulationLinkId, ArticulationPredictScratch, ArticulationTree, Base, BodyId,
    BodyType, ImpulseTarget3d, LockedAxes3d, PhysicsError, PointImpulse3d, Quat, QueryFilter3d,
    SensorMode, Shape3d, ShapeId, SymMat3, Transform3, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::math::{
    Mat3, abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_f32, min_f32, sqrt_f32,
};
use baryx_geom3d::SoftBodyVertexHit3d;

mod face_sweep;
mod manifold;

use face_sweep::{FaceHit, FaceSweep, convex_support, convex_sweep_geometry};
pub use manifold::{
    SoftBodyContactListener, SoftBodyContactSettings, SoftBodyManifold3d, SoftBodyParticleContact3d,
};

#[derive(Clone, Copy)]
struct CachedBody<P> {
    id: BodyId,
    link: Option<ArticulationLinkId>,
    tree_pose: Transform3,
    tree_count: usize,
    fixed_base: bool,
    link_dv: Vec3,
    link_dw: Vec3,
    tree_start: usize,
    tree_end: usize,

    body_type: BodyType,
    was_awake: bool,
    start_pos_world: P,
    // World-oriented kinematics relative to `f.origin` (exact World3d integration frame).
    start_pos: Vec3,
    start_com: Vec3,
    start_rot: Quat,
    start_lin_vel: Vec3,
    start_ang_vel: Vec3,
    cur_pos_w: Vec3,
    cur_com_w: Vec3,
    cur_rot_w: Quat,
    lin_vel_w: Vec3,
    ang_vel_w: Vec3,
    local_com: Vec3,
    gravity_accel: Vec3,

    link_radius: f32,
    kin_target: Option<(Vec3, Quat)>,
    inv_mass: Vec3,
    start_inv_i: SymMat3,
    cur_inv_i_w: SymMat3,
    face_pullback_w: Vec3,

    accum_lin_impulse: Vec3,
    accum_ang_impulse: Vec3,
    has_impulse: bool,
    // Current substep simulation-space view (identical to `*_w` when `!local_frame_active`,
    // transformed into interpolated `(ref_p_u, ref_q_u)` when `local_frame_active`).
    prev_pos: Vec3,
    prev_rot: Quat,
    cur_pos: Vec3,
    cur_com: Vec3,
    cur_rot: Quat,
    lin_vel: Vec3,
    ang_vel: Vec3,
    cur_inv_mass: SymMat3,
    cur_inv_i: SymMat3,
}

#[derive(Default)]
struct LinkScratch {
    predict: ArticulationPredictScratch,
    poses: Vec<Transform3>,
    loads: Vec<(usize, Vec3, Vec3)>,
    velocities: Vec<(Vec3, Vec3)>,
}

impl LinkScratch {
    // Awake trees publish every accepted wrench in solve order. Only sleeping
    // trees need accumulated loads while the wake decision is pending.
    fn trial<P: WorldPos3>(
        &mut self,
        world: &World3dCore<P>,
        bodies: &[CachedBody<P>],
        source: usize,
        j: Vec3,
        l: Vec3,
    ) -> Result<(Vec3, Vec3, bool)> {
        let rb = &bodies[source];
        let link = rb.link.ok_or(PhysicsError::InvalidHandle)?;
        self.velocities
            .resize(rb.tree_count, (Vec3::ZERO, Vec3::ZERO));
        if rb.was_awake {
            let changed = world.trial_articulation_impulses(
                link.articulation(),
                &[(link.link_index(), j.flush_subnormal(), l.flush_subnormal())],
                &mut self.predict,
                &mut self.velocities,
            )?;
            let (dv, dw) = self.velocities[link.link_index()];
            return Ok((dv, dw, changed));
        }
        self.loads.clear();
        for (i, b) in bodies[rb.tree_start..rb.tree_end].iter().enumerate() {
            let (mut linear, mut angular) = (b.accum_lin_impulse, b.accum_ang_impulse);
            if i + rb.tree_start == source {
                linear += j;
                angular += l;
            }
            if linear != Vec3::ZERO || angular != Vec3::ZERO {
                self.loads.push((
                    b.link.ok_or(PhysicsError::InvalidHandle)?.link_index(),
                    linear.flush_subnormal(),
                    angular.flush_subnormal(),
                ));
            }
        }
        let changed = world.trial_articulation_impulses(
            link.articulation(),
            &self.loads,
            &mut self.predict,
            &mut self.velocities,
        )?;
        let (dv, dw) = self.velocities[link.link_index()];
        Ok((dv - rb.link_dv, dw - rb.link_dw, changed))
    }

    #[allow(clippy::too_many_arguments)]
    fn contact_impulse<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        bodies: &mut [CachedBody<P>],
        source: usize,
        q: Quat,
        arm: Vec3,
        axis: Vec3,
        speed: f32,
        soft: f32,
        scale: f32,
        cap: f32,
    ) -> Result<f32> {
        let rb = &bodies[source];
        let dynamic = rb.body_type == BodyType::Dynamic && scale > 0.;
        let angular = arm.cross(axis);
        let magnitude = if dynamic && rb.link.is_some() {
            // Solve the monotone, piecewise-linear velocity response. A unit
            // trial alone cannot distinguish an open stop from one about to close.
            let mut response = |amount: f32| -> Result<f32> {
                let j = q.rotate(axis * (-amount * scale));
                let l = q.rotate(arm.cross(axis * (-amount * scale)));
                let (v, w, _) = self.trial(world, bodies, source, j, l)?;
                Ok(amount * soft - q.rotate(axis).dot(v) - q.rotate(angular).dot(w))
            };
            let mut lo = 0.;
            let mut hi = if soft > 0. {
                min_f32(cap, speed / soft)
            } else {
                min_f32(cap, 1.)
            };
            let mut value = response(hi)?;
            if soft == 0. {
                for _ in 0..24 {
                    if value >= speed || hi == cap {
                        break;
                    }
                    hi = min_f32(hi * 2., cap);
                    value = response(hi)?;
                }
            }
            if value <= 0. {
                return Ok(0.);
            }
            if value > speed {
                let mut mid = hi * (speed / value);
                for _ in 0..24 {
                    let v = response(mid)?;
                    if (v - speed).abs() <= speed * 2e-7 {
                        lo = mid;
                        break;
                    }
                    if v > speed {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                    mid = (lo + hi) * 0.5;
                }
                lo
            } else if value < speed && soft == 0. && hi < cap {
                0.
            } else {
                hi
            }
        } else {
            let weight = soft
                + if dynamic {
                    scale
                        * (axis.dot(rb.cur_inv_mass.mul_vec3(axis))
                            + angular.dot(rb.cur_inv_i.mul_vec3(angular)))
                } else {
                    0.
                };
            if weight <= 1e-30 {
                return Ok(0.);
            }
            min_f32(cap, speed / weight)
        };
        finite(magnitude.is_finite())?;
        if dynamic && magnitude > 0. {
            let j = axis * (-magnitude * scale);
            self.apply(world, bodies, source, q, j, arm.cross(j))?;
        }
        Ok(magnitude)
    }

    fn apply<P: WorldPos3>(
        &mut self,
        world: &mut World3dCore<P>,
        bodies: &mut [CachedBody<P>],
        source: usize,
        q: Quat,
        j: Vec3,
        l: Vec3,
    ) -> Result {
        let (j, l) = (q.rotate(j), q.rotate(l));
        if let Some(link) = bodies[source].link {
            let (_, _, changed) = self.trial(world, bodies, source, j, l)?;
            let src = &bodies[source];
            // Combining wrenches before clamping can let an earlier blocked
            // impulse cancel a later impulse that should release the stop.
            let range = src.tree_start..src.tree_end;
            let publish = changed
                && (src.was_awake
                    || (self.loads.len() == 1
                        && self.loads[0].0 == link.link_index()
                        && tree_load_wakes(world, self, &bodies[range.clone()])));
            // A fully blocked load produces no pending motion. Keeping its
            // wrench would bias the next trial in the opposite direction.
            let pending = changed && !publish;
            if publish {
                world.apply_articulation_link_impulse_at_com_offset(
                    link,
                    Vec3::ZERO,
                    (src.accum_lin_impulse + j).flush_subnormal(),
                    (src.accum_ang_impulse + l).flush_subnormal(),
                )?;
            }
            for b in &mut bodies[range] {
                let (dv, dw) =
                    self.velocities[b.link.ok_or(PhysicsError::InvalidHandle)?.link_index()];
                b.lin_vel_w += dv - b.link_dv;
                b.ang_vel_w += dw - b.link_dw;
                if !pending {
                    b.was_awake |= publish;
                    b.link_dv = Vec3::ZERO;
                    b.link_dw = Vec3::ZERO;
                    b.accum_lin_impulse = Vec3::ZERO;
                    b.accum_ang_impulse = Vec3::ZERO;
                } else {
                    b.link_dv = dv;
                    b.link_dw = dw;
                }
                b.lin_vel = q.inv_rotate(b.lin_vel_w);
                b.ang_vel = q.inv_rotate(b.ang_vel_w);
                b.has_impulse = pending;
            }
            if !pending {
                return Ok(());
            }
        } else {
            let b = &mut bodies[source];
            b.lin_vel_w += Vec3::new(j.x * b.inv_mass.x, j.y * b.inv_mass.y, j.z * b.inv_mass.z);
            b.ang_vel_w += b.cur_inv_i_w.mul_vec3(l);
            b.lin_vel = q.inv_rotate(b.lin_vel_w);
            b.ang_vel = q.inv_rotate(b.ang_vel_w);
            b.has_impulse = true;
        }
        bodies[source].accum_lin_impulse += j;
        bodies[source].accum_ang_impulse += l;
        Ok(())
    }
}

impl<P: WorldPos3> CachedBody<P> {
    fn sync_dynamic_pose(&mut self, t: f32, h: f32) {
        let dv_acc = Vec3::new(
            self.accum_lin_impulse.x * self.inv_mass.x,
            self.accum_lin_impulse.y * self.inv_mass.y,
            self.accum_lin_impulse.z * self.inv_mass.z,
        );
        let dw_acc = self.start_inv_i.mul_vec3(self.accum_ang_impulse);
        let v_init = self.start_lin_vel + dv_acc;
        let w_init = self.start_ang_vel + dw_acc;
        self.lin_vel_w = v_init + self.gravity_accel * t;
        self.ang_vel_w = w_init;
        // Matches World3d's symplectic Euler integration over substeps of size h.
        self.cur_com_w = self.start_com - self.face_pullback_w
            + v_init * t
            + self.gravity_accel * (0.5 * t * (t + h));
        self.cur_rot_w = self.start_rot.integrate_angular_velocity(w_init, t);
        self.cur_pos_w = self.cur_com_w - self.cur_rot_w.rotate(self.local_com);
        let dq = self.cur_rot_w * self.start_rot.conjugate();
        self.cur_inv_i_w = SymMat3::rotate_sym(Mat3::from_quat(dq), self.start_inv_i);
    }

    #[inline]
    fn sync_sim_view(&mut self, local_frame_active: bool, ref_p_u: Vec3, ref_q_u: Quat) {
        if !local_frame_active {
            self.cur_pos = self.cur_pos_w;
            self.cur_com = self.cur_com_w;
            self.cur_rot = self.cur_rot_w;
            self.lin_vel = self.lin_vel_w;
            self.ang_vel = self.ang_vel_w;
            self.cur_inv_i = self.cur_inv_i_w;
            self.cur_inv_mass = SymMat3 {
                xx: self.inv_mass.x,
                yy: self.inv_mass.y,
                zz: self.inv_mass.z,
                xy: 0.0,
                xz: 0.0,
                yz: 0.0,
            };
        } else {
            let q_inv = ref_q_u.conjugate();
            let rot_inv = Mat3::from_quat(q_inv);
            self.cur_pos = q_inv.rotate(self.cur_pos_w - ref_p_u);
            self.cur_com = q_inv.rotate(self.cur_com_w - ref_p_u);
            self.cur_rot = (q_inv * self.cur_rot_w).normalize();
            self.lin_vel = q_inv.rotate(self.lin_vel_w);
            self.ang_vel = q_inv.rotate(self.ang_vel_w);
            self.cur_inv_i = SymMat3::rotate_sym(rot_inv, self.cur_inv_i_w);
            // Rotate world diagonal axis-locked inverse mass into substep local frame: R^T M^{-1} R.
            self.cur_inv_mass = SymMat3::rotate_sym(
                rot_inv,
                SymMat3 {
                    xx: self.inv_mass.x,
                    yy: self.inv_mass.y,
                    zz: self.inv_mass.z,
                    xy: 0.0,
                    xz: 0.0,
                    yz: 0.0,
                },
            );
        }
    }
}

#[derive(Clone)]
struct CachedShape {
    link: Option<ArticulationLinkId>,
    body_id: BodyId,
    shape_id: ShapeId,
    body_idx: usize,
    shape: Shape3d,
    local_tf: Transform3,
    local_aabb: Aabb3,
    sweep_geometry: Option<(Vec3, f32)>,
    is_half_space: bool,
    extra_pad: f32,
    sim_tf: Transform3,
    sim_aabb_min: Vec3,
    sim_aabb_max: Vec3,
    friction: f32,
    restitution: f32,
    inv_mass_scale_soft: f32,
    inv_mass_scale_rigid: f32,
    is_sensor: bool,
}

#[inline]
fn transform_aabb(local: Aabb3, pos: Vec3, rot: Quat) -> (Vec3, Vec3) {
    let center = (local.min + local.max) * 0.5;
    let half = (local.max - local.min) * 0.5;
    let m = Mat3::from_quat(rot);
    let wc = pos + m.mul_vec3(center);
    let wh = Vec3::new(
        abs_f32(m.x_axis.x) * half.x + abs_f32(m.y_axis.x) * half.y + abs_f32(m.z_axis.x) * half.z,
        abs_f32(m.x_axis.y) * half.x + abs_f32(m.y_axis.y) * half.y + abs_f32(m.z_axis.y) * half.z,
        abs_f32(m.x_axis.z) * half.x + abs_f32(m.y_axis.z) * half.y + abs_f32(m.z_axis.z) * half.z,
    );
    (wc - wh, wc + wh)
}

#[derive(Clone, Copy)]
struct PinRow {
    body_id: BodyId,
    body_idx: usize,
    particle: usize,
    local_anchor: Vec3,
}

/// Once-per-tick colliding leaf-shape cache and local rigid-body velocity accumulator.
pub(crate) struct CollidingShapeCache<P: WorldPos3> {
    bvh_shapes: Vec<ShapeId>,
    moving_shapes: Vec<ShapeId>,
    bodies: Vec<CachedBody<P>>,
    links: LinkScratch,
    tree_scratch: Option<ArticulationTree>,
    body_keys: Vec<(BodyId, Option<ArticulationLinkId>)>,
    shapes: Vec<CachedShape>,
    pin_rows: Vec<PinRow>,
    local_frame_active: bool,
    ref_prev_offset: Vec3,
    ref_prev_rot: Quat,
    ref_curr_rot: Quat,
    ref_p_u: Vec3,
    ref_q_u: Quat,
}

impl<P: WorldPos3> CollidingShapeCache<P> {
    pub fn new(a: &SoftBodyAsset3d, c: SoftBodyConfig3d) -> Result<Self> {
        let max_n = a.particle_count() + effective_split_capacity(a, c)?;
        let mut bvh_shapes = Vec::new();
        bvh_shapes
            .try_reserve(64)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let mut bodies = Vec::new();
        bodies
            .try_reserve(64)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let mut shapes = Vec::new();
        shapes
            .try_reserve(64)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        let mut pin_rows = Vec::new();
        let mut body_keys = Vec::new();
        if c.enable_rigid_coupling {
            pin_rows
                .try_reserve(max_n)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
            body_keys
                .try_reserve(max_n.saturating_add(64))
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        Ok(Self {
            bvh_shapes,
            moving_shapes: Vec::with_capacity(64),
            bodies,
            links: LinkScratch::default(),
            tree_scratch: None,
            body_keys,
            shapes,
            pin_rows,
            local_frame_active: false,
            ref_prev_offset: Vec3::ZERO,
            ref_prev_rot: Quat::IDENTITY,
            ref_curr_rot: Quat::IDENTITY,
            ref_p_u: Vec3::ZERO,
            ref_q_u: Quat::IDENTITY,
        })
    }

    /// Drops cloned `Shape3d` handles while the host world still owns them so steady-state
    /// ticks never trigger last-ref `Arc` deallocations after a shape is removed between ticks.
    #[inline]
    pub fn release_shape_refs(&mut self) {
        self.shapes.clear();
    }

    pub fn has_any_moving_candidate(&self) -> bool {
        self.bodies.iter().any(|rb| {
            rb.body_type != BodyType::Static
                && rb.was_awake
                && (rb.kin_target.is_some()
                    || rb.lin_vel != Vec3::ZERO
                    || rb.ang_vel != Vec3::ZERO
                    || rb.gravity_accel != Vec3::ZERO
                    || rb.link.is_some())
        })
    }

    pub fn has_pinned_body_motion(&self) -> bool {
        self.pin_rows.iter().any(|pr| {
            let rb = &self.bodies[pr.body_idx];
            rb.body_type != BodyType::Static
                && rb.was_awake
                && (rb.kin_target.is_some()
                    || rb.lin_vel != Vec3::ZERO
                    || rb.ang_vel != Vec3::ZERO
                    || rb.gravity_accel != Vec3::ZERO)
        })
    }

    /// Runs ONCE per tick: computes predicted soft-body AABB, queries `World3d` BVH4 using
    /// `config.collision_filter`, checks awake moving bodies via per-body `|dp| + R * |dtheta|`
    /// conservative motion bounds, validates via optional listener, and snapshots rigid mass/state.
    #[allow(clippy::too_many_arguments)]
    pub fn determine_colliding_shapes(
        &mut self,
        world: &mut World3dCore<P>,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        f: &Frame<P>,
        dt: f32,
        mut listener: Option<&mut (dyn SoftBodyContactListener + '_)>,
    ) -> Result {
        self.bvh_shapes.clear();
        self.bodies.clear();

        self.body_keys.clear();
        self.shapes.clear();
        self.pin_rows.clear();
        self.local_frame_active = f.local_frame_active;
        if f.local_frame_active {
            self.ref_prev_offset = if f.ref_has_delta {
                f.prev_ref_pos.sub_to_f32(f.origin)
            } else {
                Vec3::ZERO
            };
            self.ref_prev_rot = if f.ref_has_delta {
                f.prev_ref_rot
            } else {
                f.ref_rot
            };
            self.ref_curr_rot = f.ref_rot;
            self.ref_p_u = self.ref_prev_offset;
            self.ref_q_u = self.ref_prev_rot;
        } else {
            self.ref_prev_offset = Vec3::ZERO;
            self.ref_prev_rot = Quat::IDENTITY;
            self.ref_curr_rot = Quat::IDENTITY;
            self.ref_p_u = Vec3::ZERO;
            self.ref_q_u = Quat::IDENTITY;
        }

        if !c.enable_rigid_coupling {
            return Ok(());
        }
        let view = world.query_view()?;

        // 1. Validate and register all Pin::Body anchors first.
        let active_n = f.active_particles;
        for (i, &pin) in f.pins[..active_n].iter().enumerate() {
            if let Pin::Body(body, local_anchor) = pin {
                view.body_transform(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                require(view.is_body_enabled(body) == Some(true))?;
                self.body_keys.push((body, None));
                self.pin_rows.push(PinRow {
                    body_id: body,
                    body_idx: 0,
                    particle: i,
                    local_anchor,
                });
            }
        }

        // 2. Compute predicted world AABB of the soft body for the full tick.
        //    When local_frame_active, cover BOTH start-of-tick world positions, rotated/mid-step
        //    positions, and inertia/gravity-shifted end-of-tick positions.
        let gravity = world.gravity();
        let displacement = |i| {
            let bi = crate::tearing::base_vertex(i, f.base_particles, &f.split_parent);
            let g = a.hair_gravity.get(bi).copied().flatten().unwrap_or(gravity);
            let scale = a.weight_map.as_ref().map_or(1.0, |wm| wm.gravity_scale[bi]);
            // Symplectic Euler can advance by the full g * dt^2 in a single substep.
            g * (c.gravity_scale * scale * dt * dt)
        };
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let radii = if f.split_dirty {
            f.dyn_radii.as_slice()
        } else {
            a.radii.as_slice()
        };
        if !f.local_frame_active {
            for i in 0..active_n {
                let pad = Vec3::splat(radii[i] + c.collision_margin + c.triangle_thickness);
                let p0 = f.x[i];
                let p1 = if matches!(f.pins[i], Pin::Fixed(_)) {
                    p0
                } else {
                    p0 + f.velocity[i] * dt + displacement(i)
                };
                lo = lo.min(p0 - pad).min(p1 - pad);
                hi = hi.max(p0 + pad).max(p1 + pad);
            }
            if f.skinned_initialized || f.anim_targets_active {
                let pad = Vec3::splat(a.max_radius + c.collision_margin + c.triangle_thickness);
                let targets = if f.anim_targets_active {
                    &f.anim_targets_curr
                } else {
                    &f.skinned_curr
                };
                for &sp in targets {
                    lo = lo.min(sp - pad);
                    hi = hi.max(sp + pad);
                }
            }
        } else {
            let prev_off = self.ref_prev_offset;
            let q0 = self.ref_prev_rot;
            let q1 = self.ref_curr_rot;
            let q_mid = q0.slerp(q1, 0.5);
            let dq = q0.inv_mul(q1);
            let half_sin = Vec3::new(dq.x, dq.y, dq.z).length();
            let arc_factor = min_f32(1.0, half_sin * half_sin);
            for i in 0..active_n {
                let r_arc = f.x[i].length() * arc_factor;
                let pad = Vec3::splat(radii[i] + c.collision_margin + c.triangle_thickness + r_arc);
                let p_prev = prev_off + q0.rotate(f.x[i]);
                let p_mid = prev_off * 0.5 + q_mid.rotate(f.x[i]);
                let p_curr = q1.rotate(f.x[i]);
                lo = lo.min(p_prev - pad).min(p_mid - pad).min(p_curr - pad);
                hi = hi.max(p_prev + pad).max(p_mid + pad).max(p_curr + pad);
                if !matches!(f.pins[i], Pin::Fixed(_)) {
                    let v_prev = q0.rotate(f.velocity[i]);
                    let v_curr = q1.rotate(f.velocity[i]);
                    let p_prev_pred = p_prev + v_prev * dt + displacement(i);
                    let p_curr_pred = p_curr + v_curr * dt + displacement(i);
                    lo = lo.min(p_prev_pred - pad).min(p_curr_pred - pad);
                    hi = hi.max(p_prev_pred + pad).max(p_curr_pred + pad);
                }
            }
            if f.skinned_initialized || f.anim_targets_active {
                let (prev, curr) = if f.anim_targets_active {
                    (&f.anim_targets_prev, &f.anim_targets_curr)
                } else {
                    (&f.skinned_prev, &f.skinned_curr)
                };
                for (&sp_prev, &sp_curr) in prev.iter().zip(curr) {
                    let pad = Vec3::splat(
                        a.max_radius
                            + c.collision_margin
                            + c.triangle_thickness
                            + max_f32(sp_prev.length(), sp_curr.length()) * arc_factor,
                    );
                    let w0 = prev_off + q0.rotate(sp_prev);
                    let w1 = q1.rotate(sp_curr);
                    lo = lo.min(w0 - pad).min(w1 - pad);
                    hi = hi.max(w0 + pad).max(w1 + pad);
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            return Ok(());
        }
        let sb_world_aabb = f.origin.conservative_world_aabb(Aabb3::new(lo, hi));

        // 3. BVH4 broadphase query ONCE for static/sleeping/overlapping t=0 shapes (incl. planes & chunks).
        let qf = QueryFilter3d {
            collision: c.collision_filter,
            sensor_mode: if listener.is_some() {
                SensorMode::Include
            } else {
                SensorMode::Exclude
            },
            ..QueryFilter3d::ALL
        };
        view.query_aabb(sb_world_aabb, qf, &mut self.bvh_shapes)?;

        // The BVH stores current bounds. Extend only the moving-body query,
        // then refine each prospective entrant before calling the listener.
        let pad = Vec3::splat(c.rigid_sweep_speed * dt + world.gravity().length() * dt * dt);
        let moving = QueryFilter3d {
            body_types: (1 << BodyType::Dynamic as u8) | (1 << BodyType::Kinematic as u8),
            ..qf
        };
        view.query_aabb(
            Aabb3::new(sb_world_aabb.min - pad, sb_world_aabb.max + pad),
            moving,
            &mut self.moving_shapes,
        )?;
        let world_g = world.gravity();
        let initial = self.bvh_shapes.len();
        for &sid in &self.moving_shapes {
            if self.bvh_shapes[..initial].binary_search(&sid).is_ok() {
                continue;
            }
            let Some(owner) = view.shape_owner(sid) else {
                continue;
            };
            if view.is_body_awake(owner) != Some(true) {
                continue;
            }
            let Some(desc) = view.shape(sid) else {
                continue;
            };
            let Some(start) = view.body_transform(owner) else {
                continue;
            };
            let bounds = desc.shape.compute_aabb(desc.local_transform);
            // Dynamic bodies rotate around their center of mass. Include the
            // offset even when the shape is only one part of a compound body.
            let pivot = world
                .body_mobility_world(owner)
                .map_or(Vec3::ZERO, |(com, _, _)| {
                    start.q.inv_rotate(com.sub_to_f32(start.p))
                });
            let radius = (bounds.min - pivot)
                .abs()
                .max((bounds.max - pivot).abs())
                .length();
            let (travel, turn) = if let Some(end) = view.pending_kinematic_target(owner) {
                (
                    end.p.sub_to_f32(start.p).length(),
                    rotation_angle(start.q, end.q),
                )
            } else {
                let (v, w) = view.body_velocity(owner).unwrap_or_default();
                let (vp, wp) = view
                    .try_predicted_step_velocity(owner, dt)
                    .unwrap_or((v, w));
                let gravity = world_g * view.body_gravity_scale(owner).unwrap_or(0.);
                (
                    max_f32(v.length(), vp.length()) * dt + gravity.length() * dt * dt,
                    max_f32(w.length(), wp.length()) * dt,
                )
            };
            let reach = Vec3::splat(travel + turn * radius + 1e-4);
            let tf = Transform3 {
                p: start.q.rotate(desc.local_transform.p),
                q: start.q * desc.local_transform.q,
            };
            let at_start = start.p.conservative_world_aabb(desc.shape.compute_aabb(tf));
            if Aabb3::new(at_start.min - reach, at_start.max + reach).intersects(sb_world_aabb) {
                self.bvh_shapes.push(sid);
            }
        }
        // The query area is global, while the visitor's transforms are relative to f.origin.
        view.visit_articulation_shapes_in_aabb(
            f.origin,
            Aabb3::new(sb_world_aabb.min - pad, sb_world_aabb.max + pad),
            qf,
            |_, sid, _, _| self.bvh_shapes.push(sid),
        )?;
        self.bvh_shapes.sort_unstable();
        self.bvh_shapes.dedup();
        for shape_index in 0..self.bvh_shapes.len() {
            let sid = self.bvh_shapes[shape_index];
            let (link, desc) = if let Some((link, desc)) = view.articulation_shape(sid) {
                // Reject distant leaves from the speed-padded query before callbacks and ABA.
                let pose = view.articulation_link_pose(link)?;
                // Published shapes can outlive solver participation. Use the same
                // live-link gate as impulse submission, before invoking listeners.
                match world.point_velocity_target(ImpulseTarget3d::Link(link), pose.p) {
                    Ok(_) => {}
                    Err(PhysicsError::InvalidHandle) => continue,
                    Err(error) => return Err(error),
                }
                let velocity = view.articulation_link_velocity(link)?;
                let bounds = desc.shape.compute_aabb(desc.local_transform);
                let radius = bounds.min.abs().max(bounds.max.abs()).length();
                let reach = Vec3::splat(
                    (velocity.linear.length()
                        + velocity.angular.length() * radius
                        + world_g.length() * dt)
                        * dt
                        + 1e-4,
                );
                let start = desc.shape.compute_aabb(Transform3 {
                    p: pose.p.sub_to_f32(f.origin) + pose.q.rotate(desc.local_transform.p),
                    q: pose.q * desc.local_transform.q,
                });
                if !Aabb3::new(start.min - reach, start.max + reach).intersects(Aabb3::new(lo, hi))
                {
                    continue;
                }
                (Some(link), desc)
            } else if let Some(desc) = view.shape(sid) {
                (None, desc)
            } else {
                continue;
            };
            let Some(owner) = view.shape_owner(sid) else {
                continue;
            };
            let mut settings = SoftBodyContactSettings {
                inv_mass_scale_soft: 1.0,
                inv_mass_scale_rigid: 1.0,
                friction: sqrt_f32(c.friction) * sqrt_f32(max_f32(0.0, desc.friction)),
                restitution: max_f32(c.restitution, clamp_f32(desc.restitution, 0.0, 1.0)),
                is_sensor: desc.is_sensor,
            };
            if let Some(l) = listener.as_deref_mut() {
                if !l.on_validate(owner, sid, &mut settings) {
                    continue;
                }
                settings.inv_mass_scale_soft = if settings.inv_mass_scale_soft.is_finite() {
                    max_f32(0.0, settings.inv_mass_scale_soft)
                } else {
                    0.0
                };
                settings.inv_mass_scale_rigid = if settings.inv_mass_scale_rigid.is_finite() {
                    max_f32(0.0, settings.inv_mass_scale_rigid)
                } else {
                    0.0
                };
                settings.friction = if settings.friction.is_finite() {
                    max_f32(0.0, settings.friction)
                } else {
                    0.0
                };
                settings.restitution = if settings.restitution.is_finite() {
                    clamp_f32(settings.restitution, 0.0, 1.0)
                } else {
                    0.0
                };
                let btype = if link.is_some() {
                    BodyType::Dynamic
                } else {
                    view.body_type(owner).unwrap_or(BodyType::Static)
                };
                if !settings.is_sensor
                    && settings.inv_mass_scale_soft == 0.0
                    && (btype != BodyType::Dynamic || settings.inv_mass_scale_rigid == 0.0)
                {
                    continue;
                }
            }

            self.body_keys.push((owner, link));
            let is_half_space = matches!(desc.shape.baked(), Shape3d::HalfSpace(_));
            let local_aabb = if is_half_space {
                Aabb3::new(Vec3::ZERO, Vec3::ZERO)
            } else {
                desc.shape.compute_aabb(desc.local_transform)
            };
            let extra_pad = if matches!(
                desc.shape.baked(),
                Shape3d::TriMesh(_) | Shape3d::HeightField(_) | Shape3d::Voxels(_)
            ) {
                c.triangle_thickness + 1e-4
            } else {
                1e-4
            };
            let sweep_geometry = convex_sweep_geometry(&desc.shape);
            self.shapes.push(CachedShape {
                link,
                body_id: owner,
                shape_id: sid,
                body_idx: 0,
                shape: desc.shape.clone(),
                local_tf: desc.local_transform,
                local_aabb,
                sweep_geometry,
                is_half_space,
                extra_pad,
                sim_tf: Transform3::IDENTITY,
                sim_aabb_min: Vec3::ZERO,
                sim_aabb_max: Vec3::ZERO,
                friction: settings.friction,
                restitution: settings.restitution,
                inv_mass_scale_soft: settings.inv_mass_scale_soft,
                inv_mass_scale_rigid: settings.inv_mass_scale_rigid,
                is_sensor: settings.is_sensor,
            });
        }

        // A tree shares a callback body handle. Include link identity in cache keys.
        self.body_keys.sort_unstable();
        self.body_keys.dedup();
        self.bodies.extend(
            self.body_keys
                .iter()
                .map(|&(id, link)| CachedBody::new(id, link)),
        );
        for sh in &mut self.shapes {
            sh.body_idx = self
                .bodies
                .binary_search_by_key(&(sh.body_id, sh.link), |b| (b.id, b.link))
                .map_err(|_| PhysicsError::InvalidHandle)?;
        }
        for pr in &mut self.pin_rows {
            pr.body_idx = self
                .bodies
                .binary_search_by_key(&(pr.body_id, None), |b| (b.id, b.link))
                .map_err(|_| PhysicsError::InvalidHandle)?;
        }
        self.shapes
            .sort_unstable_by_key(|s| (s.body_id, s.link, s.shape_id));
        self.pin_rows
            .sort_unstable_by_key(|p| (p.body_id, p.particle));

        // 6. Populate rigid body kinematic/dynamic state and exact mass/COM/inertia properties
        //    in world-oriented coordinates relative to `f.origin`, then initialize substep u=0 view.
        for rb in &mut self.bodies {
            if rb.link.is_some() {
                continue;
            }
            let pose0 = view
                .body_transform(rb.id)
                .ok_or(PhysicsError::InvalidHandle)?;
            let btype = view.body_type(rb.id).ok_or(PhysicsError::InvalidHandle)?;
            let was_awake = view.is_body_awake(rb.id) == Some(true);
            let start_pos = pose0.p.sub_to_f32(f.origin);
            let start_rot = pose0.q;
            finite(start_pos.is_finite())?;

            rb.body_type = btype;
            rb.was_awake = was_awake;
            rb.start_pos_world = pose0.p;
            rb.start_pos = start_pos;
            rb.start_com = start_pos;
            rb.start_rot = start_rot;
            rb.start_lin_vel = Vec3::ZERO;
            rb.start_ang_vel = Vec3::ZERO;
            rb.cur_pos_w = start_pos;
            rb.cur_com_w = start_pos;
            rb.cur_rot_w = start_rot;
            rb.lin_vel_w = Vec3::ZERO;
            rb.ang_vel_w = Vec3::ZERO;
            rb.local_com = Vec3::ZERO;
            rb.gravity_accel = Vec3::ZERO;
            rb.kin_target = None;
            rb.inv_mass = Vec3::ZERO;
            rb.start_inv_i = SymMat3::ZERO;
            rb.cur_inv_i_w = SymMat3::ZERO;
            rb.accum_lin_impulse = Vec3::ZERO;
            rb.accum_ang_impulse = Vec3::ZERO;
            rb.has_impulse = false;

            match btype {
                BodyType::Static => {}
                BodyType::Kinematic => {
                    if let Some(target) = view.pending_kinematic_target(rb.id) {
                        let end_pos = target.p.sub_to_f32(f.origin);
                        let end_rot = target.q;
                        finite(end_pos.is_finite())?;
                        rb.kin_target = Some((end_pos, end_rot));
                        let (lv, av) = view.try_predicted_step_velocity(rb.id, dt)?;
                        rb.start_lin_vel = lv;
                        rb.start_ang_vel = av;
                        rb.lin_vel_w = lv;
                        rb.ang_vel_w = av;
                    } else if was_awake {
                        let (lv, av) = view.body_velocity(rb.id).unwrap_or_default();
                        rb.start_lin_vel = lv;
                        rb.start_ang_vel = av;
                        rb.lin_vel_w = lv;
                        rb.ang_vel_w = av;
                    }
                }
                BodyType::Dynamic => {
                    let (com_offset, inv_mass, inv_i) =
                        probe_dynamic_mass_properties(world, rb.id, pose0.p)?;
                    rb.local_com = pose0.q.inv_rotate(com_offset);
                    rb.start_com = start_pos + com_offset;
                    rb.cur_com_w = rb.start_com;
                    rb.inv_mass = inv_mass;
                    rb.start_inv_i = inv_i;
                    rb.cur_inv_i_w = inv_i;
                    if was_awake {
                        let (lv, av) = view.body_velocity(rb.id).unwrap_or_default();
                        rb.start_lin_vel = lv;
                        rb.start_ang_vel = av;
                        rb.lin_vel_w = lv;
                        rb.ang_vel_w = av;
                        let g_scale = view.body_gravity_scale(rb.id).unwrap_or(0.0);
                        let locks = view.body_locked_axes(rb.id).unwrap_or(LockedAxes3d::NONE);
                        rb.gravity_accel = mask_translation(world_g * g_scale, locks);
                    }
                }
            }
            rb.sync_sim_view(self.local_frame_active, self.ref_p_u, self.ref_q_u);
            rb.prev_pos = rb.cur_pos;
            rb.prev_rot = rb.cur_rot;
        }
        // Sorted cache keys put all links of a tree in one contiguous run.
        let mut start = 0;
        while start < self.bodies.len() {
            let Some(first) = self.bodies[start].link else {
                start += 1;
                continue;
            };
            let tree = first.articulation();
            let mut end = start + 1;
            while end < self.bodies.len()
                && self.bodies[end]
                    .link
                    .is_some_and(|id| id.articulation() == tree)
            {
                end += 1;
            }

            let scratch = match &mut self.tree_scratch {
                Some(tree) => tree,
                slot => slot.insert(ArticulationTree::new(Base::Fixed, Transform3::IDENTITY)?),
            };
            let (sleeping, _) = world.save_articulation_state(tree, scratch)?;
            let floating = scratch.link_dof_range(0)?.1 == 6;
            self.links.loads.reserve(end - start);
            self.links
                .poses
                .resize(scratch.link_count(), Transform3::IDENTITY);
            self.links
                .velocities
                .resize(scratch.link_count(), (Vec3::ZERO, Vec3::ZERO));
            for rb in &mut self.bodies[start..end] {
                let link = rb.link.ok_or(PhysicsError::InvalidHandle)?;
                let pose = world.articulation_link_pose(link)?;
                let velocity = world.articulation_link_velocity(link)?;
                // Keep the COM in the simulation frame. Reconstructing a world-space
                // point would lose small offsets at large tree origins.
                let offset = world.articulation_link_com_offset(link)?;
                rb.tree_pose = scratch.link_world_pose(link.link_index())?;
                rb.tree_count = scratch.link_count();
                rb.fixed_base = !floating;
                rb.tree_start = start;
                rb.tree_end = end;
                if floating || link.link_index() != 0 {
                    rb.body_type = BodyType::Dynamic;
                }
                rb.start_pos_world = pose.p;
                rb.start_pos = pose.p.sub_to_f32(f.origin);
                rb.local_com = pose.q.inv_rotate(offset);
                rb.start_com = rb.start_pos + offset;
                rb.start_rot = pose.q;
                rb.start_lin_vel = velocity.linear + velocity.angular.cross(offset);
                rb.start_ang_vel = velocity.angular;
                finite(rb.start_com.is_finite() && rb.start_lin_vel.is_finite())?;
                rb.was_awake = !sleeping;
                rb.cur_pos_w = rb.start_pos;
                rb.cur_com_w = rb.start_com;
                rb.cur_rot_w = pose.q;
                rb.lin_vel_w = rb.start_lin_vel;
                rb.ang_vel_w = velocity.angular;
                rb.sync_sim_view(self.local_frame_active, self.ref_p_u, self.ref_q_u);
                rb.prev_pos = rb.cur_pos;
                rb.prev_rot = rb.cur_rot;
            }

            start = end;
        }
        for sh in &self.shapes {
            let rb = &mut self.bodies[sh.body_idx];
            if rb.link.is_some() && !rb.was_awake {
                let bounds = sh.local_aabb;
                let radius = (bounds.min - rb.local_com)
                    .abs()
                    .max((bounds.max - rb.local_com).abs())
                    .length();
                rb.link_radius = max_f32(rb.link_radius, radius);
            }
        }
        Ok(())
    }
}

// The contact cache may cover only part of a sleeping tree. Bound the tip
// speed of each cached collider, then test the remaining links on scratch.
fn tree_load_wakes<P: WorldPos3>(
    world: &World3dCore<P>,
    scratch: &LinkScratch,
    bodies: &[CachedBody<P>],
) -> bool {
    let cfg = world.config();
    if bodies.iter().any(|rb| {
        let Some(link) = rb.link else {
            return false;
        };
        let (dv, dw) = scratch.velocities[link.link_index()];
        let spin = dw.length();
        spin >= cfg.sleep_angular_threshold
            || dv.length() + spin * rb.link_radius >= cfg.sleep_linear_threshold
    }) {
        return true;
    }

    let mut cached = bodies.iter().filter_map(|rb| rb.link).peekable();
    for (i, &(v, w)) in scratch.velocities.iter().enumerate() {
        if cached.next_if(|id| id.link_index() == i).is_some() {
            continue;
        }
        if w != Vec3::ZERO || v.length() >= cfg.sleep_linear_threshold {
            return true;
        }
    }
    false
}

impl<P: WorldPos3> CachedBody<P> {
    fn new(id: BodyId, link: Option<ArticulationLinkId>) -> Self {
        Self {
            id,
            link,
            tree_pose: Transform3::IDENTITY,
            tree_count: 0,
            fixed_base: false,
            link_dv: Vec3::ZERO,
            link_dw: Vec3::ZERO,
            tree_start: 0,
            tree_end: 0,

            body_type: BodyType::Static,
            was_awake: false,
            start_pos_world: P::default(),
            start_pos: Vec3::ZERO,
            start_com: Vec3::ZERO,
            start_rot: Quat::IDENTITY,
            start_lin_vel: Vec3::ZERO,
            start_ang_vel: Vec3::ZERO,
            cur_pos_w: Vec3::ZERO,
            cur_com_w: Vec3::ZERO,
            cur_rot_w: Quat::IDENTITY,
            lin_vel_w: Vec3::ZERO,
            ang_vel_w: Vec3::ZERO,
            local_com: Vec3::ZERO,
            gravity_accel: Vec3::ZERO,

            link_radius: 0.,
            kin_target: None,
            inv_mass: Vec3::ZERO,
            start_inv_i: SymMat3::ZERO,
            cur_inv_i_w: SymMat3::ZERO,
            face_pullback_w: Vec3::ZERO,

            accum_lin_impulse: Vec3::ZERO,
            accum_ang_impulse: Vec3::ZERO,
            has_impulse: false,
            prev_pos: Vec3::ZERO,
            prev_rot: Quat::IDENTITY,
            cur_pos: Vec3::ZERO,
            cur_com: Vec3::ZERO,
            cur_rot: Quat::IDENTITY,
            lin_vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            cur_inv_mass: SymMat3::ZERO,
            cur_inv_i: SymMat3::ZERO,
        }
    }
}

impl<P: WorldPos3> CollidingShapeCache<P> {
    /// Advances cached rigid body predicted poses to substep time `t = step * h`,
    /// projecting into the substep-interpolated reference frame `(ref_p(u), ref_q(u))` when active.
    pub fn advance_substep(
        &mut self,
        world: &World3dCore<P>,
        step: u32,
        substeps: u32,
        h: f32,
    ) -> Result {
        let u = step as f32 / substeps as f32;
        let t = step as f32 * h;
        if self.local_frame_active {
            self.ref_p_u = if step == substeps {
                Vec3::ZERO
            } else {
                self.ref_prev_offset * (1.0 - u)
            };
            self.ref_q_u = if step == substeps {
                self.ref_curr_rot
            } else {
                self.ref_prev_rot.slerp(self.ref_curr_rot, u)
            };
        }
        let local_active = self.local_frame_active;
        let ref_p = self.ref_p_u;
        let ref_q = self.ref_q_u;
        let mut predicted = false;
        for (i, rb) in self.bodies.iter_mut().enumerate() {
            // Express both sweep endpoints in the same substep axes.
            rb.prev_pos = if local_active {
                ref_q.inv_rotate(rb.cur_pos_w - ref_p)
            } else {
                rb.cur_pos
            };
            rb.prev_rot = if local_active {
                ref_q.inv_mul(rb.cur_rot_w)
            } else {
                rb.cur_rot
            };
            if let Some(link) = rb.link {
                if i == rb.tree_start {
                    self.links.poses.resize(rb.tree_count, Transform3::IDENTITY);
                    predicted = rb.was_awake
                        && match world.predict_articulation_substep_poses(
                            link.articulation(),
                            t,
                            world.gravity(),
                            &mut self.links.predict,
                            &mut self.links.poses,
                        ) {
                            Ok(()) => true,
                            // Leave numerical quarantine to the host world.
                            Err(PhysicsError::NonFinite | PhysicsError::InvalidParameter) => false,
                            Err(e) => return Err(e),
                        };
                }
                if predicted {
                    let pose = self.links.poses[link.link_index()];
                    let delta = pose.p - rb.tree_pose.p;
                    let dq = (pose.q * rb.start_rot.conjugate()).canonical_hemisphere();
                    let spin = Vec3::new(dq.x, dq.y, dq.z);
                    let w = spin.normalize_or_zero() * (rotation_angle(rb.start_rot, pose.q) / t);
                    // Prediction already includes all previously accepted impulses.
                    let v = delta * (1. / t);
                    rb.cur_rot_w = pose.q;
                    let offset = pose.q.rotate(rb.local_com);
                    if w == Vec3::ZERO && rb.start_ang_vel == Vec3::ZERO {
                        // Advance a translator from the preceding substep. A new
                        // contact impulse cannot move it retroactively over t.
                        rb.cur_pos_w += v * h;
                    } else {
                        rb.cur_pos_w = rb.start_pos + delta;
                    }
                    rb.cur_com_w = rb.cur_pos_w + offset;
                    rb.ang_vel_w = w;
                    rb.lin_vel_w = if rb.fixed_base {
                        v + w.cross(offset)
                    } else {
                        (delta + (offset - rb.start_rot.rotate(rb.local_com))) * (1. / t)
                    };
                }
                rb.sync_sim_view(local_active, ref_p, ref_q);
                continue;
            }
            match rb.body_type {
                BodyType::Static => {}
                BodyType::Kinematic => {
                    if let Some((end_p, end_q)) = rb.kin_target {
                        rb.cur_pos_w = rb.start_pos + (end_p - rb.start_pos) * u;
                        rb.cur_rot_w = if step == substeps {
                            end_q
                        } else {
                            rb.start_rot.slerp(end_q, u)
                        };
                        rb.cur_com_w = rb.cur_pos_w;
                    } else if rb.was_awake {
                        rb.cur_pos_w = rb.start_pos + rb.start_lin_vel * t;
                        rb.cur_rot_w = rb.start_rot.integrate_angular_velocity(rb.start_ang_vel, t);
                        rb.cur_com_w = rb.cur_pos_w;
                    }
                }
                BodyType::Dynamic => {
                    if rb.was_awake || rb.has_impulse {
                        rb.sync_dynamic_pose(t, h);
                    }
                }
            }
            rb.sync_sim_view(local_active, ref_p, ref_q);
        }
        Ok(())
    }

    /// Solves bilateral `Pin::Body` attachments with exact rotated anchors and 3x3 effective mass `K`.
    /// Accounts for tick-end impulse flush acting across elapsed time `t = step * h` so the
    /// particle meets the rigid body's exact post-host-step anchor with near-zero gap.
    pub fn solve_pins(&mut self, f: &mut Frame<P>, w: &[f32], step: u32, h: f32) -> Result {
        if self.pin_rows.is_empty() {
            return Ok(());
        }
        let t = step as f32 * h;
        let local_active = self.local_frame_active;
        let ref_p = self.ref_p_u;
        let ref_q = self.ref_q_u;
        for pr in &self.pin_rows {
            let i = pr.particle;
            let w_p = w[i];
            let rb = &mut self.bodies[pr.body_idx];
            let anchor = rb.cur_pos + rb.cur_rot.rotate(pr.local_anchor);

            if rb.body_type != BodyType::Dynamic {
                f.x[i] = anchor;
                continue;
            }
            let r2 = anchor - rb.cur_com;
            let offset = anchor - f.x[i];
            if offset == Vec3::ZERO {
                continue;
            }
            // Position compliance K_pos = (w_p * h) * I + t * (M_inv + [r2]x^T I^-1 [r2]x)
            // because tick-end impulse flush shifts v(0+) and integrates over `t` in World3d::step.
            let col = |e: Vec3| {
                let lin = if local_active {
                    rb.cur_inv_mass.mul_vec3(e)
                } else {
                    Vec3::new(
                        e.x * rb.inv_mass.x,
                        e.y * rb.inv_mass.y,
                        e.z * rb.inv_mass.z,
                    )
                };
                let k_rb = lin + rb.cur_inv_i.mul_vec3(r2.cross(e)).cross(r2);
                e * (w_p * h) + k_rb * t
            };
            let cx = col(Vec3::X);
            let cy = col(Vec3::Y);
            let cz = col(Vec3::Z);
            let k_pos = SymMat3 {
                xx: cx.x,
                xy: cx.y,
                xz: cx.z,
                yy: cy.y,
                yz: cy.z,
                zz: cz.z,
            };
            let j = k_pos.inverse_or_zero().mul_vec3(offset);
            finite(j.is_finite())?;
            if j == Vec3::ZERO {
                continue;
            }
            f.x[i] += j * (w_p * h);

            let j_rb = -j;
            let l_rb = r2.cross(j_rb);
            if local_active {
                rb.accum_lin_impulse += ref_q.rotate(j_rb);
                rb.accum_ang_impulse += ref_q.rotate(l_rb);
            } else {
                rb.accum_lin_impulse += j_rb;
                rb.accum_ang_impulse += l_rb;
            }
            rb.has_impulse = true;
            rb.sync_dynamic_pose(t, h);
            rb.sync_sim_view(local_active, ref_p, ref_q);
        }
        Ok(())
    }

    /// Split-Impulse Contact Resolution (P0-SB1 + P0-SB3 + P1-SB9):
    /// Called AFTER `v = (x - previous) / h` so position projection NEVER pollutes velocities.
    /// Resolves signed deep penetration, QBVH-pruned single-sided triangles, velocity-level
    /// normal impulse, gravity-adaptive restitution, Coulomb friction, and face CCD.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_contacts(
        &mut self,
        world: &mut World3dCore<P>,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        f: &mut Frame<P>,
        w: &[f32],
        previous: &[Vec3],
        h: f32,
        frame_delta: SubstepFrameDelta,
        manifold: &mut SoftBodyManifold3d,
    ) -> Result {
        if !c.enable_rigid_coupling || self.shapes.is_empty() {
            return Ok(());
        }
        let simd_mode = world.config().simd_mode;
        let restitution_threshold = -2.0 * (world.gravity() * c.gravity_scale).length() * h;

        let active_n = f.active_particles;
        let base_n = f.base_particles;
        let radii = if f.split_dirty {
            f.dyn_radii.as_slice()
        } else {
            a.radii.as_slice()
        };
        let local_active = self.local_frame_active;
        let ref_p = self.ref_p_u;
        let ref_q = self.ref_q_u;
        let local_ref_rot = local_active.then_some(ref_q);
        let ls_cfg = f.local_space;

        // Precompute substep simulation-space transform and conservative AABB ONCE per shape.
        for cs in &mut self.shapes {
            let rb = &self.bodies[cs.body_idx];
            cs.sim_tf = Transform3 {
                p: rb.cur_pos + rb.cur_rot.rotate(cs.local_tf.p),
                q: rb.cur_rot * cs.local_tf.q,
            };
            if !cs.is_half_space {
                let (lo, hi) = transform_aabb(cs.local_aabb, rb.cur_pos, rb.cur_rot);
                cs.sim_aabb_min = lo;
                cs.sim_aabb_max = hi;
            }
        }

        for i in 0..active_n {
            if matches!(f.pins[i], Pin::Fixed(_) | Pin::Body(_, _)) || w[i] <= 0.0 {
                continue;
            }
            let r = radii[i] + c.collision_margin;
            let mut solid_hits = 0usize;

            // World velocity of particle i expressed in substep local axes.
            let v_frame_extra = if local_active && frame_delta.has_motion {
                let w_inf = a.weight_map.as_ref().map_or(1.0, |wm| {
                    wm.world_transform_influence[base_vertex(i, base_n, &f.split_parent)]
                });
                let inf = clamp_f32(w_inf, 0.0, 1.0);
                let k_lin = clamp_f32(ls_cfg.linear_inertia_scale * inf, 0.0, 1.0);
                let k_ang = clamp_f32(ls_cfg.angular_inertia_scale * inf, 0.0, 1.0);
                frame_delta.frame_lin_vel_local * (1.0 - k_lin)
                    + frame_delta.frame_ang_vel_local.cross(f.x[i]) * (1.0 - k_ang)
            } else {
                Vec3::ZERO
            };

            for cs_idx in 0..self.shapes.len() {
                let cs = &self.shapes[cs_idx];
                if !cs.is_half_space {
                    let p = f.x[i];
                    let pad = r + cs.extra_pad;
                    if p.x < cs.sim_aabb_min.x - pad
                        || p.x > cs.sim_aabb_max.x + pad
                        || p.y < cs.sim_aabb_min.y - pad
                        || p.y > cs.sim_aabb_max.y + pad
                        || p.z < cs.sim_aabb_min.z - pad
                        || p.z > cs.sim_aabb_max.z + pad
                    {
                        continue;
                    }
                }
                let cs_body_id = cs.body_id;
                let cs_shape_id = cs.shape_id;
                let cs_body_idx = cs.body_idx;
                let cs_friction = cs.friction;
                let cs_restitution = cs.restitution;
                let cs_inv_mass_scale_soft = cs.inv_mass_scale_soft;
                let cs_inv_mass_scale_rigid = cs.inv_mass_scale_rigid;
                let cs_is_sensor = cs.is_sensor;
                let hit = {
                    let rb = &self.bodies[cs_body_idx];
                    collide_vertex_against_cached(
                        &cs.shape,
                        cs.sim_tf,
                        rb,
                        cs.local_tf,
                        f.origin,
                        ref_p,
                        local_ref_rot,
                        f.x[i],
                        r,
                        c.triangle_thickness,
                        simd_mode,
                    )
                };
                let Some(hit) = hit else {
                    continue;
                };

                if cs_is_sensor {
                    manifold.record(SoftBodyParticleContact3d {
                        particle: i,
                        body: cs_body_id,
                        shape: cs_shape_id,
                        sub_shape_id: hit.sub_shape_id,
                        normal: hit.normal,
                        penetration: hit.penetration,
                        local_point: f.x[i],
                        impulse: Vec3::ZERO,
                        is_sensor: true,
                    });
                    continue;
                }
                if solid_hits >= c.max_rigid_contacts_per_particle {
                    continue;
                }
                solid_hits += 1;

                let n = hit.normal;
                let depth = hit.penetration;
                let w_p = w[i] * cs_inv_mass_scale_soft;

                // 1. PURE POSITION PROJECTION (does NOT pollute f.velocity[i]!).
                if w_p > 0.0 {
                    let push = if c.contact_compliance > 0.0 {
                        let alpha = c.contact_compliance / (h * h);
                        depth * (w_p / (w_p + alpha))
                    } else {
                        depth
                    };
                    f.x[i] = (f.x[i] + n * push).flush_subnormal();
                }

                // 2. INDEPENDENT VELOCITY-LEVEL IMPULSE (normal + gravity-adaptive restitution + Coulomb friction).
                let rb = &mut self.bodies[cs_body_idx];
                let contact_point = f.x[i] - n * r;
                let r2 = contact_point - rb.cur_com;
                let v_rb = if rb.body_type == BodyType::Static {
                    Vec3::ZERO
                } else {
                    rb.lin_vel + rb.ang_vel.cross(r2)
                };
                let v_part = if local_active && frame_delta.has_motion {
                    f.velocity[i] + v_frame_extra
                } else {
                    f.velocity[i]
                };
                let v_rel = v_part - v_rb;
                let vn = v_rel.dot(n);
                let mut j_total = Vec3::ZERO;
                if vn < 0. {
                    let e = if vn < restitution_threshold {
                        cs_restitution
                    } else {
                        0.
                    };
                    let jn = self.links.contact_impulse(
                        world,
                        &mut self.bodies,
                        cs_body_idx,
                        ref_q,
                        r2,
                        n,
                        -(1. + e) * vn,
                        w_p,
                        cs_inv_mass_scale_rigid,
                        f32::MAX,
                    )?;
                    j_total = n * jn;
                    if jn > 0. && cs_friction > 0. {
                        let rb = &self.bodies[cs_body_idx];
                        let post = v_part + j_total * w_p - (rb.lin_vel + rb.ang_vel.cross(r2));
                        let tangent = post - n * post.dot(n);
                        let speed = tangent.length();
                        if speed > 1e-10 {
                            let axis = tangent * (-1. / speed);
                            let jt = self.links.contact_impulse(
                                world,
                                &mut self.bodies,
                                cs_body_idx,
                                ref_q,
                                r2,
                                axis,
                                speed,
                                w_p,
                                cs_inv_mass_scale_rigid,
                                cs_friction * jn / (1. + e),
                            )?;
                            j_total += axis * jt;
                        }
                    }
                    finite(j_total.is_finite())?;
                    f.velocity[i] = (f.velocity[i] + j_total * w_p).flush_subnormal();
                }

                manifold.record(SoftBodyParticleContact3d {
                    particle: i,
                    body: cs_body_id,
                    shape: cs_shape_id,
                    sub_shape_id: hit.sub_shape_id,
                    normal: n,
                    penetration: depth,
                    local_point: contact_point,
                    impulse: j_total,
                    is_sensor: false,
                });
            }
        }

        // 3. Moving-rigid vs surface-face CCD so fast bullets cannot slip between mesh vertices.
        if !a.faces.is_empty() {
            self.solve_face_ccd(
                a,
                c,
                world,
                f,
                w,
                previous,
                h,
                frame_delta,
                restitution_threshold,
                manifold,
            )?;
        }
        manifold.merge_substep();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_face_ccd(
        &mut self,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        world: &mut World3dCore<P>,
        f: &mut Frame<P>,
        w: &[f32],
        previous: &[Vec3],
        h: f32,
        frame_delta: SubstepFrameDelta,
        restitution_threshold: f32,
        manifold: &mut SoftBodyManifold3d,
    ) -> Result {
        let use_mesh_cull = !self.local_frame_active || !frame_delta.has_motion;
        let mut mesh_bounds: Option<(Vec3, Vec3)> = None;

        for cs_idx in 0..self.shapes.len() {
            let cs = &self.shapes[cs_idx];
            if cs.is_sensor {
                continue;
            }
            let Some((local_center, shape_radius)) = cs.sweep_geometry else {
                continue;
            };
            let cs_body_id = cs.body_id;
            let cs_shape_id = cs.shape_id;
            let cs_body_idx = cs.body_idx;
            let cs_local_tf = cs.local_tf;
            let cs_restitution = cs.restitution;
            let cs_inv_mass_scale_soft = cs.inv_mass_scale_soft;
            let cs_inv_mass_scale_rigid = cs.inv_mass_scale_rigid;
            let rb = &self.bodies[cs_body_idx];
            let Some(support) = convex_support(&cs.shape) else {
                continue;
            };
            // A fixed hinge sweeps around its pivot. Free bodies sweep around the COM.
            let local_com = if rb.fixed_base {
                Vec3::ZERO
            } else {
                rb.local_com
            };
            let local_pt = cs_local_tf.transform_point(local_center);
            let turn = rotation_angle(rb.prev_rot, rb.cur_rot);
            let orbit = (local_pt - local_com).length();
            // A sphere's self-spin never changes its support plane.
            let angular_radius = if matches!(cs.shape.baked(), Shape3d::Sphere(_)) {
                orbit
            } else {
                orbit + shape_radius
            };
            let mut motion = FaceSweep {
                shape: support,
                local: cs_local_tf,
                start: Transform3 {
                    p: rb.prev_pos,
                    q: rb.prev_rot,
                },
                end: Transform3 {
                    p: rb.cur_pos,
                    q: rb.cur_rot,
                },
                angular_bound: turn * angular_radius,
                margin: c.collision_margin,
            };
            let s0 = rb.prev_pos + rb.prev_rot.rotate(local_pt);
            let s1 = rb.cur_pos + rb.cur_rot.rotate(local_pt);
            let pad = Vec3::splat(shape_radius + c.collision_margin + turn * orbit);
            let sweep_lo = s0.min(s1) - pad;
            let sweep_hi = s0.max(s1) + pad;

            if use_mesh_cull {
                let (mesh_lo, mesh_hi) = *mesh_bounds.get_or_insert_with(|| {
                    let active_n = f.active_particles;
                    let (lo, hi) = f.x[..active_n]
                        .iter()
                        .zip(previous)
                        .fold((f.x[0], f.x[0]), |(lo, hi), (&end, &start)| {
                            (lo.min(end).min(start), hi.max(end).max(start))
                        });
                    let slack = Vec3::splat(1e-4);
                    (lo - slack, hi + slack)
                });
                if mesh_hi.x < sweep_lo.x
                    || mesh_lo.x > sweep_hi.x
                    || mesh_hi.y < sweep_lo.y
                    || mesh_lo.y > sweep_hi.y
                    || mesh_hi.z < sweep_lo.z
                    || mesh_lo.z > sweep_hi.z
                {
                    continue;
                }
            }

            let face_count = a.faces.len();
            let mut mesh_mutated = false;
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
                // Never CCD-collide a rigid body against a surface face pinned to that same body.
                if [i0, i1, i2]
                    .into_iter()
                    .any(|vi| matches!(f.pins[vi], Pin::Body(b, _) if b == cs_body_id))
                {
                    continue;
                }
                let p0 = f.x[i0];
                let p1 = f.x[i1];
                let p2 = f.x[i2];
                let verts = [i0, i1, i2];
                let frame_velocity = verts.map(|i| {
                    if self.local_frame_active && frame_delta.has_motion {
                        let inf = a.weight_map.as_ref().map_or(1.0, |wm| {
                            wm.world_transform_influence
                                [base_vertex(i, f.base_particles, &f.split_parent)]
                        });
                        let carried = if w[i] > 0.0 {
                            frame_delta.carried_velocity(f.x[i], f.local_space, inf)
                        } else {
                            Vec3::ZERO
                        };
                        frame_delta.frame_lin_vel_local
                            + frame_delta.frame_ang_vel_local.cross(f.x[i])
                            - carried
                    } else {
                        Vec3::ZERO
                    }
                });
                let end = [p0, p1, p2];
                let start = core::array::from_fn(|i| previous[verts[i]] - frame_velocity[i] * h);
                let travel = core::array::from_fn(|i| end[i] - start[i]);
                let tri_lo = p0.min(p1).min(p2).min(start[0]).min(start[1]).min(start[2]);
                let tri_hi = p0.max(p1).max(p2).max(start[0]).max(start[1]).max(start[2]);
                if tri_hi.x < sweep_lo.x
                    || tri_lo.x > sweep_hi.x
                    || tri_hi.y < sweep_lo.y
                    || tri_lo.y > sweep_hi.y
                    || tri_hi.z < sweep_lo.z
                    || tri_lo.z > sweep_hi.z
                {
                    continue;
                }
                let Some(FaceHit {
                    normal: n_hit,
                    bary,
                    point: closest,
                    arm,
                    depth: pen,
                    toi,
                }) = motion.cast(start, travel, end, local_com)
                else {
                    continue;
                };
                let rb = &mut self.bodies[cs_body_idx];
                let r2 = arm
                    + rb.prev_rot
                        .slerp(rb.cur_rot, toi)
                        .rotate(local_com - rb.local_com);
                let v_rb = rb.lin_vel + rb.ang_vel.cross(r2);
                let velocity: [Vec3; 3] =
                    core::array::from_fn(|i| f.velocity[verts[i]] + frame_velocity[i]);
                let v_tri = velocity[0] * bary[0] + velocity[1] * bary[1] + velocity[2] * bary[2];
                let vn = (v_tri - v_rb).dot(n_hit);
                if vn >= 0.0 {
                    continue;
                }

                let w_tri = (bary[0] * bary[0] * w[i0]
                    + bary[1] * bary[1] * w[i1]
                    + bary[2] * bary[2] * w[i2])
                    * cs_inv_mass_scale_soft;
                let dyn_active = rb.body_type == BodyType::Dynamic && cs_inv_mass_scale_rigid > 0.0;

                let ref_q = self.ref_q_u;
                // Translation alone is available for position pullback. The
                // impulse also acts through the contact's angular lever arm.
                let mobility = if dyn_active {
                    rb.cur_inv_mass.mul_vec3(n_hit) * cs_inv_mass_scale_rigid
                } else {
                    Vec3::ZERO
                };
                let linear_weight = n_hit.dot(mobility);
                let e = if vn < restitution_threshold {
                    cs_restitution
                } else {
                    0.
                };
                let jn = self.links.contact_impulse(
                    world,
                    &mut self.bodies,
                    cs_body_idx,
                    ref_q,
                    r2,
                    n_hit,
                    -(1. + e) * vn,
                    w_tri,
                    cs_inv_mass_scale_rigid,
                    f32::MAX,
                )?;
                if jn == 0. {
                    continue;
                }
                let j_vec = n_hit * jn;
                finite(j_vec.is_finite())?;

                // Pure position separation along n_hit so the bullet stays behind the cloth face.

                let position_weight = w_tri + linear_weight;
                let push_scale = if position_weight > 1e-30 {
                    pen / position_weight
                } else {
                    0.
                };
                let shift_sim = mobility * push_scale;
                for k in 0..3 {
                    let vi = verts[k];
                    if w[vi] > 0.0 && cs_inv_mass_scale_soft > 0.0 {
                        let wk = bary[k] * w[vi] * cs_inv_mass_scale_soft;
                        f.x[vi] = (f.x[vi] + n_hit * (push_scale * wk)).flush_subnormal();
                        f.velocity[vi] = (f.velocity[vi] + j_vec * wk).flush_subnormal();
                        mesh_mutated = true;
                    }
                }
                let rb = &mut self.bodies[cs_body_idx];
                if dyn_active && rb.link.is_none() {
                    // Separate subsequent cache queries only. The host integrates velocities.
                    rb.face_pullback_w += ref_q.rotate(shift_sim);
                    rb.cur_com_w -= ref_q.rotate(shift_sim);
                    rb.cur_pos_w = rb.cur_com_w - rb.cur_rot_w.rotate(rb.local_com);
                    rb.sync_sim_view(self.local_frame_active, self.ref_p_u, ref_q);
                    motion.end.p = rb.cur_pos;
                }
                manifold.record(SoftBodyParticleContact3d {
                    particle: i0,
                    body: cs_body_id,
                    shape: cs_shape_id,
                    sub_shape_id: 0,
                    normal: n_hit,
                    penetration: pen,
                    local_point: closest,
                    impulse: j_vec,
                    is_sensor: false,
                });
            }
            if mesh_mutated {
                mesh_bounds = None;
            }
        }
        Ok(())
    }

    /// Flushes accumulated world-space rigid-body impulses ONCE at tick end directly inside the
    /// controller's enclosing `try_core_transaction` (avoiding a nested `world.transaction`).
    /// Resting loads on sleeping dynamic bodies below the host sleep threshold do not wake them.
    pub fn flush_impulses(&mut self, world: &mut World3dCore<P>) -> Result {
        let sleep_lin = world.config().sleep_linear_threshold;
        let sleep_ang = world.config().sleep_angular_threshold;

        // `self.bodies` is canonically sorted by `BodyId`, matching `apply_batch_ordered`.
        let mut wake_tree = false;
        for (i, rb) in self.bodies.iter().enumerate() {
            if !rb.has_impulse {
                continue;
            }
            if let Some(link) = rb.link {
                // Scatter marks the whole run, including any immobile base.
                if i == rb.tree_start {
                    wake_tree = {
                        self.links
                            .trial(world, &self.bodies, i, Vec3::ZERO, Vec3::ZERO)?;
                        tree_load_wakes(world, &self.links, &self.bodies[i..rb.tree_end])
                    };
                }
                if !wake_tree || rb.body_type != BodyType::Dynamic {
                    continue;
                }
                let j = rb.accum_lin_impulse.flush_subnormal();
                let l = rb.accum_ang_impulse.flush_subnormal();
                if j != Vec3::ZERO || l != Vec3::ZERO {
                    world.apply_articulation_link_impulse_at_com_offset(link, Vec3::ZERO, j, l)?;
                }
                continue;
            }
            if rb.body_type != BodyType::Dynamic {
                continue;
            }

            if rb.accum_lin_impulse == Vec3::ZERO && rb.accum_ang_impulse == Vec3::ZERO {
                continue;
            }
            if !rb.was_awake && rb.face_pullback_w == Vec3::ZERO {
                let dv = Vec3::new(
                    rb.accum_lin_impulse.x * rb.inv_mass.x,
                    rb.accum_lin_impulse.y * rb.inv_mass.y,
                    rb.accum_lin_impulse.z * rb.inv_mass.z,
                );
                let dw = rb.start_inv_i.mul_vec3(rb.accum_ang_impulse);
                if dv.length() < sleep_lin && dw.length() < sleep_ang {
                    continue;
                }
            }
            let lin_imp = rb.accum_lin_impulse.flush_subnormal();
            let ang_imp = rb.accum_ang_impulse.flush_subnormal();
            if lin_imp != Vec3::ZERO {
                world.apply_impulse(rb.id, lin_imp)?;
            }
            if ang_imp != Vec3::ZERO {
                world.apply_angular_impulse(rb.id, ang_imp)?;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn collide_vertex_against_cached<P: WorldPos3>(
    shape: &Shape3d,
    shape_tf_rel: Transform3,
    rb: &CachedBody<P>,
    local_tf: Transform3,
    soft_origin: P,
    ref_p_u: Vec3,
    local_ref_rot: Option<Quat>,
    vertex_local: Vec3,
    vertex_radius: f32,
    triangle_thickness: f32,
    simd_mode: baryx_3d::SimdMode,
) -> Option<SoftBodyVertexHit3d> {
    if let Shape3d::HalfSpace(hs) = shape.baked() {
        let q_world = rb.cur_rot_w * local_tf.q;
        let n_world = q_world.rotate(hs.normal).normalize_or_zero();
        if n_world == Vec3::ZERO {
            return None;
        }
        // Rebase HalfSpace in f64 relative to substep reference origin so 50 km f64-world planes stay exact.
        let disp = (rb.cur_pos_w - rb.start_pos) + rb.cur_rot_w.rotate(local_tf.p);
        let v_world_rel = if let Some(ref_q) = local_ref_rot {
            ref_q.rotate(vertex_local)
        } else {
            vertex_local
        };
        let plane_origin = rb.start_pos_world.to_dvec3().offset(disp);
        let soft_origin_u = if local_ref_rot.is_some() {
            soft_origin.to_dvec3().offset(ref_p_u)
        } else {
            soft_origin.to_dvec3()
        };
        let delta_origin = soft_origin_u - plane_origin;
        let sd = (delta_origin.x * f64::from(n_world.x)
            + delta_origin.y * f64::from(n_world.y)
            + delta_origin.z * f64::from(n_world.z)
            + f64::from(v_world_rel.dot(n_world))
            - f64::from(hs.offset)) as f32;
        let pen = vertex_radius - sd;
        let n_sim = if let Some(ref_q) = local_ref_rot {
            ref_q.inv_rotate(n_world).normalize_or_zero()
        } else {
            n_world
        };
        return if pen > 0.0 && pen.is_finite() {
            Some(SoftBodyVertexHit3d {
                normal: n_sim.flush_subnormal(),
                penetration: flush_subnormal_f32(pen),
                sub_shape_id: 0,
            })
        } else {
            None
        };
    }

    shape.collide_softbody_vertex_world_with_mode(
        shape_tf_rel,
        vertex_local,
        vertex_radius,
        triangle_thickness,
        simd_mode,
    )
}

fn rotation_angle(a: Quat, b: Quat) -> f32 {
    let q = a.inv_mul(b);
    2. * atan2(Vec3::new(q.x, q.y, q.z).length(), abs_f32(q.w))
}

fn mask_translation(v: Vec3, locks: LockedAxes3d) -> Vec3 {
    let bits = locks.0;
    Vec3::new(
        if bits & 1 == 0 { v.x } else { 0.0 },
        if bits & 2 == 0 { v.y } else { 0.0 },
        if bits & 4 == 0 { v.z } else { 0.0 },
    )
}

/// Queries exact `(com_offset_from_origin, locked_inv_mass, locked_world_inv_i)` of any
/// rigid body in O(1) via `World3dCore::body_mobility_world`.
fn probe_dynamic_mass_properties<P: WorldPos3>(
    world: &World3dCore<P>,
    body: BodyId,
    origin: P,
) -> Result<(Vec3, Vec3, SymMat3)> {
    let (com, inv_mass, inv_i) = world
        .body_mobility_world(body)
        .ok_or(PhysicsError::InvalidHandle)?;
    let com_offset = com.sub_to_f32(origin).flush_subnormal();
    Ok((com_offset, inv_mass, inv_i))
}

#[test]
fn eccentric_link_contact_predicts_and_applies_the_same_impulse_at_large_origins() {
    use baryx_3d::{BodyPose3d, Box3d, LinkBody, ShapeDesc3d, World3d};
    let run = |origin: Vec3| {
        let mut world = World3d::new();
        world.set_gravity(Vec3::ZERO).unwrap();
        let body = LinkBody::from_diagonal(1., Vec3::X * 0.5, Vec3::ONE);
        let tree = ArticulationTree::new(Base::Floating(body), Transform3::IDENTITY).unwrap();
        let tree = world.create_articulation_at(tree, origin).unwrap();
        let link = world.articulation_link(tree, 0).unwrap();
        let mut road = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.25)).unwrap()));
        road.local_transform.p = Vec3::X - Vec3::Y * 0.25;
        world.attach_articulation_shape(link, road).unwrap();
        world.sync_queries().unwrap();
        let asset = SoftBodyAsset3d::try_new(
            alloc::vec![Vec3::ZERO],
            alloc::vec![1.],
            alloc::vec![0.1],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let cfg = SoftBodyConfig3d::default();
        let frame = Frame::new(
            &asset,
            BodyPose3d::new(origin + Vec3::X, Quat::IDENTITY),
            cfg,
        )
        .unwrap();
        let mut cache = CollidingShapeCache::new(&asset, cfg).unwrap();
        cache
            .determine_colliding_shapes(&mut world, &asset, cfg, &frame, 1. / 60., None)
            .unwrap();
        let rb = &cache.bodies[0];
        let arm = frame.x[0] - rb.cur_com;
        assert_eq!(arm, Vec3::X * 0.5);
        let j = cache
            .links
            .contact_impulse(
                &mut world,
                &mut cache.bodies,
                0,
                Quat::IDENTITY,
                arm,
                -Vec3::Y,
                1.25,
                0.,
                1.,
                2.,
            )
            .unwrap();
        assert_eq!(j, 1.);
        let weight = cache.bodies[0].lin_vel.y + cache.bodies[0].ang_vel.cross(arm).y;
        cache.flush_impulses(&mut world).unwrap();
        let v = world.articulation_link_velocity(link).unwrap();
        assert_eq!(v.angular, Vec3::Z * 0.5);
        assert_eq!(v.linear + v.angular.cross(Vec3::X), Vec3::Y * weight);
        (v.linear, v.angular)
    };
    assert_eq!(run(Vec3::ZERO), run(Vec3::X * 8_388_608.));
}

#[test]
fn blocked_load_does_not_cancel_a_later_hinge_release() {
    use baryx_3d::{ArticulationJoint, JointState, LinkBody, World3d};
    let mut world = World3d::new();
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1., Vec3::ZERO, Vec3::ONE);
    tree.add_link(
        0,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Revolute {
            axis: Vec3::Z,
            limits: Some((0., 1.)),
            drive: None,
        },
        JointState::default(),
    )
    .unwrap();
    tree.add_link(
        1,
        Transform3::IDENTITY,
        body,
        ArticulationJoint::Fixed,
        JointState::default(),
    )
    .unwrap();
    for sleeping in [false, true] {
        let id = world.create_articulation(tree.clone()).unwrap();
        if sleeping {
            world
                .restore_articulation_state(id, &tree, true, 1.)
                .unwrap();
        }
        let mut bodies = [1, 2].map(|index| {
            let mut b = CachedBody::new(
                BodyId::NULL,
                Some(world.articulation_link(id, index).unwrap()),
            );
            b.tree_count = 3;
            b.tree_end = 2;
            b.body_type = BodyType::Dynamic;
            b.was_awake = !sleeping;
            b
        });
        let mut scratch = LinkScratch::default();
        for (i, axis) in [(0, Vec3::Y), (1, -Vec3::Y)] {
            scratch
                .contact_impulse(
                    &mut world,
                    &mut bodies,
                    i,
                    Quat::IDENTITY,
                    Vec3::X,
                    axis,
                    1.,
                    1.,
                    1.,
                    2.,
                )
                .unwrap();
            for b in &bodies {
                let actual = world.articulation_link_velocity(b.link.unwrap()).unwrap();
                assert_eq!(b.ang_vel, actual.angular);
                if i == 0 {
                    assert_eq!(actual.angular, Vec3::ZERO);
                } else {
                    assert!((actual.angular.z - 1. / 3.).abs() < 1e-6);
                }
            }
        }
    }
}
