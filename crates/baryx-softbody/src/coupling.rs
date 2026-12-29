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

mod candidates;
mod contacts;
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
