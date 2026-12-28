use crate::{
    Result, SoftBodyAsset3d, SoftBodyConfig3d, finite,
    local_space::SubstepFrameDelta,
    require,
    state::{Frame, Pin, effective_split_capacity, is_bit_set},
    tearing::base_vertex,
};
use alloc::vec::Vec;
use baryx_3d::{
    Aabb3, ArticulationLinkId, BodyId, BodyType, LockedAxes3d, PhysicsError, Quat, QueryFilter3d,
    SensorMode, Shape3d, ShapeId, SymMat3, Transform3, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::math::{
    Mat3, abs_f32, atan2, clamp_f32, flush_subnormal_f32, max_f32, min_f32, sqrt_f32,
};
use baryx_geom3d::{ConvexSupport3d, SoftBodyVertexHit3d, closest_points};

/// Per-shape contact overrides negotiated by [`SoftBodyContactListener::on_validate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyContactSettings {
    /// Multiplier applied to soft-body particle inverse mass (`>= 0.0`, default `1.0`).
    pub inv_mass_scale_soft: f32,
    /// Multiplier applied to rigid-body inverse mass and inverse inertia (`>= 0.0`, default `1.0`).
    pub inv_mass_scale_rigid: f32,
    /// Combined Coulomb friction coefficient (`>= 0.0`).
    pub friction: f32,
    /// Combined restitution coefficient (`0.0..=1.0`).
    pub restitution: f32,
    /// When true, records sensor overlap without applying physical pushout or impulses.
    pub is_sensor: bool,
}

/// Optional per-tick contact validation and manifold observation hook.
pub trait SoftBodyContactListener {
    /// Called once per candidate `(BodyId, ShapeId)` during tick broadphase gathering.
    /// Return `false` to ignore collision with this shape for the current tick.
    fn on_validate(
        &mut self,
        _body: BodyId,
        _shape: ShapeId,
        _settings: &mut SoftBodyContactSettings,
    ) -> bool {
        true
    }

    /// Called once at tick end if any particle contacted a solid or sensor shape.
    fn on_contact_added(&mut self, _manifold: &SoftBodyManifold3d) {}
}

/// Read-only per-particle rigid contact record from the most recent tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftBodyParticleContact3d {
    /// Particle index in the soft-body asset.
    pub particle: usize,
    /// Contacted rigid body handle.
    pub body: BodyId,
    /// Contacted rigid shape handle.
    pub shape: ShapeId,
    /// Stable triangle or subshape ID (`0` for convex solids and half-spaces).
    pub sub_shape_id: u32,
    /// Outward unit contact normal pointing from the obstacle surface toward the particle.
    pub normal: Vec3,
    /// Maximum penetration depth resolved across substeps in the tick (metres).
    pub penetration: f32,
    /// Contact point relative to the soft body's local origin.
    pub local_point: Vec3,
    /// Total impulse applied to the particle over the tick in N*s (`Vec3::ZERO` for sensors).
    pub impulse: Vec3,
    /// True if this contact came from a sensor shape.
    pub is_sensor: bool,
}

/// Read-only contact manifold collected during the most recent soft-body tick.
#[derive(Clone, Debug, Default)]
pub struct SoftBodyManifold3d {
    pub(crate) contacts: Vec<SoftBodyParticleContact3d>,
}

impl SoftBodyManifold3d {
    /// Slice of per-particle rigid and sensor contacts recorded on the latest tick.
    pub fn particle_contacts(&self) -> &[SoftBodyParticleContact3d] {
        &self.contacts
    }

    /// Number of recorded contacts.
    pub fn len(&self) -> usize {
        self.contacts.len()
    }

    /// Returns true if no particle contacted any rigid or sensor shape on the latest tick.
    pub fn is_empty(&self) -> bool {
        self.contacts.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.contacts.clear();
    }

    pub(crate) fn record(&mut self, entry: SoftBodyParticleContact3d) {
        if let Some(existing) = self
            .contacts
            .iter_mut()
            .find(|c| c.particle == entry.particle && c.shape == entry.shape)
        {
            existing.normal = entry.normal;
            existing.penetration = max_f32(existing.penetration, entry.penetration);
            existing.local_point = entry.local_point;
            existing.impulse += entry.impulse;
            existing.sub_shape_id = entry.sub_shape_id;
            existing.is_sensor = entry.is_sensor;
        } else {
            self.contacts.push(entry);
        }
    }
}

#[derive(Clone, Copy)]
struct CachedBody<P> {
    id: BodyId,
    link: Option<ArticulationLinkId>,
    response: [[f64; 6]; 6],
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
    kin_target: Option<(Vec3, Quat)>,
    inv_mass: Vec3,
    start_inv_i: SymMat3,
    cur_inv_i_w: SymMat3,
    face_pullback_w: Vec3,
    host_pullback_w: Vec3,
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

impl<P: WorldPos3> CachedBody<P> {
    // Spatial response at the inboard frame, linear first. Retain the off-diagonal
    // translation/rotation blocks, which are generally nonzero for constrained links.
    fn link_delta(&self, j: Vec3, torque: Vec3) -> (Vec3, Vec3) {
        let wrench = [j.x, j.y, j.z, torque.x, torque.y, torque.z].map(f64::from);
        let [x, y, z, wx, wy, wz] = self
            .response
            .each_ref()
            .map(|row| row.iter().zip(wrench).map(|(m, v)| m * v).sum::<f64>() as f32);
        (Vec3::new(x, y, z), Vec3::new(wx, wy, wz))
    }

    fn link_weight(&self, q: Quat, arm: Vec3, axis: Vec3) -> f32 {
        let j = q.rotate(axis);
        let l = q.rotate(arm.cross(axis));
        let (v, w) = self.link_delta(j, l);
        max_f32(0., j.dot(v) + l.dot(w))
    }

    fn add_link_impulse(&mut self, q: Quat, j: Vec3, l: Vec3) {
        let j = q.rotate(j);
        let l = q.rotate(l);
        self.accum_lin_impulse += j;
        self.accum_ang_impulse += l;
        let (v, w) = self.link_delta(j, l);
        self.lin_vel_w += v;
        self.ang_vel_w += w;
        self.lin_vel = q.inv_rotate(self.lin_vel_w);
        self.ang_vel = q.inv_rotate(self.ang_vel_w);
    }

    fn sync_dynamic_pose(&mut self, t: f32, h: f32) {
        let (dv_acc, dw_acc) = if self.link.is_some() {
            self.link_delta(self.accum_lin_impulse, self.accum_ang_impulse)
        } else {
            let dv_acc = Vec3::new(
                self.accum_lin_impulse.x * self.inv_mass.x,
                self.accum_lin_impulse.y * self.inv_mass.y,
                self.accum_lin_impulse.z * self.inv_mass.z,
            );
            let dw_acc = self.start_inv_i.mul_vec3(self.accum_ang_impulse);
            (dv_acc, dw_acc)
        };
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
        if c.enable_rigid_coupling {
            pin_rows
                .try_reserve(max_n)
                .map_err(|_| PhysicsError::CapacityExceeded)?;
        }
        Ok(Self {
            bvh_shapes,
            moving_shapes: Vec::with_capacity(64),
            bodies,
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
                    || rb.gravity_accel != Vec3::ZERO)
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
                let body_idx = self.register_body_stub(body, None);
                self.pin_rows.push(PinRow {
                    body_id: body,
                    body_idx,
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
        let pad = Vec3::splat(c.rigid_sweep_speed * dt);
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
        for shape_index in 0..self.bvh_shapes.len() {
            let sid = self.bvh_shapes[shape_index];
            let (link, desc) = if let Some((link, desc)) = view.articulation_shape(sid) {
                // Reject distant leaves from the speed-padded query before callbacks and ABA.
                let pose = view.articulation_link_pose(link)?;
                let velocity = view.articulation_link_velocity(link)?;
                let bounds = desc.shape.compute_aabb(desc.local_transform);
                let radius = bounds.min.abs().max(bounds.max.abs()).length();
                let reach = Vec3::splat(
                    (velocity.linear.length() + velocity.angular.length() * radius) * dt + 1e-4,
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

            let body_idx = self.register_body_stub(owner, link);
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
                body_idx,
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
        self.bodies.sort_unstable_by_key(|b| (b.id, b.link));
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
            if let Some(link) = rb.link {
                let pose = world.articulation_link_pose(link)?;
                let velocity = world.articulation_link_velocity(link)?;
                rb.start_pos_world = pose.p;
                rb.start_pos = pose.p.sub_to_f32(f.origin);
                finite(rb.start_pos.is_finite())?;
                rb.start_com = rb.start_pos;
                rb.start_rot = pose.q;
                rb.start_lin_vel = velocity.linear;
                rb.start_ang_vel = velocity.angular;
                rb.was_awake = world.is_articulation_sleeping(link.articulation()) == Some(false);
                rb.cur_pos_w = rb.start_pos;
                rb.cur_com_w = rb.start_pos;
                rb.cur_rot_w = pose.q;
                rb.lin_vel_w = velocity.linear;
                rb.ang_vel_w = velocity.angular;
                rb.sync_sim_view(self.local_frame_active, self.ref_p_u, self.ref_q_u);
                rb.prev_pos = rb.cur_pos;
                rb.prev_rot = rb.cur_rot;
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
        // Response evaluation needs mutable tree scratch after the query view expires.
        for rb in &mut self.bodies {
            if let Some(link) = rb.link {
                rb.response = world.articulation_link_spatial_response(link, rb.start_pos_world)?;
                if rb.response.iter().flatten().any(|&v| v != 0.) {
                    rb.body_type = BodyType::Dynamic;
                }
            }
        }
        Ok(())
    }

    fn register_body_stub(&mut self, id: BodyId, link: Option<ArticulationLinkId>) -> usize {
        if let Some(idx) = self
            .bodies
            .iter()
            .position(|b| b.id == id && b.link == link)
        {
            return idx;
        }
        let idx = self.bodies.len();
        self.bodies.push(CachedBody {
            id,
            link,
            response: [[0.; 6]; 6],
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
            kin_target: None,
            inv_mass: Vec3::ZERO,
            start_inv_i: SymMat3::ZERO,
            cur_inv_i_w: SymMat3::ZERO,
            face_pullback_w: Vec3::ZERO,
            host_pullback_w: Vec3::ZERO,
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
        });
        idx
    }

    /// Advances cached rigid body predicted poses to substep time `t = step * h`,
    /// projecting into the substep-interpolated reference frame `(ref_p(u), ref_q(u))` when active.
    pub fn advance_substep(&mut self, step: u32, substeps: u32, h: f32) {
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
        for rb in &mut self.bodies {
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
        world: &World3dCore<P>,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        f: &mut Frame<P>,
        w: &[f32],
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
                let v_tan = v_rel - n * vn;
                let vt_len = v_tan.length();

                let dyn_active = rb.body_type == BodyType::Dynamic && cs_inv_mass_scale_rigid > 0.0;
                let rigid_inv_mass_along = |dir: Vec3, rb: &CachedBody<P>| -> f32 {
                    if !dyn_active {
                        return 0.0;
                    }
                    if rb.link.is_some() {
                        return rb.link_weight(ref_q, r2, dir) * cs_inv_mass_scale_rigid;
                    }
                    let rxn = r2.cross(dir);
                    let lin = if local_active {
                        dir.dot(rb.cur_inv_mass.mul_vec3(dir))
                    } else {
                        dir.x * dir.x * rb.inv_mass.x
                            + dir.y * dir.y * rb.inv_mass.y
                            + dir.z * dir.z * rb.inv_mass.z
                    };
                    let ang = rxn.dot(rb.cur_inv_i.mul_vec3(rxn));
                    (lin + ang) * cs_inv_mass_scale_rigid
                };

                let w_rb_n = rigid_inv_mass_along(n, rb);
                let w_eff_n = w_p + w_rb_n;
                let mut j_total = Vec3::ZERO;

                if vn < 0.0 && w_eff_n > 1e-30 {
                    let e = if vn < restitution_threshold && cs_restitution > 0.0 {
                        cs_restitution
                    } else {
                        0.0
                    };
                    let jn_base = -vn / w_eff_n;
                    let jn = (1.0 + e) * jn_base;
                    j_total = n * jn;

                    if vt_len > 1e-10 && cs_friction > 0.0 {
                        let t_dir = v_tan * (1.0 / vt_len);
                        let w_eff_t = w_p + rigid_inv_mass_along(t_dir, rb);
                        if w_eff_t > 1e-30 {
                            let jt = min_f32(cs_friction * jn_base, vt_len / w_eff_t);
                            j_total -= t_dir * jt;
                        }
                    }
                }
                finite(j_total.is_finite())?;

                if j_total != Vec3::ZERO {
                    f.velocity[i] = (f.velocity[i] + j_total * w_p).flush_subnormal();
                    if dyn_active {
                        let j_rb = -j_total * cs_inv_mass_scale_rigid;
                        let l_rb = r2.cross(j_rb);
                        if rb.link.is_some() {
                            rb.add_link_impulse(ref_q, j_rb, l_rb);
                        } else if local_active {
                            let j_rb_w = ref_q.rotate(j_rb);
                            let l_rb_w = ref_q.rotate(l_rb);
                            rb.lin_vel_w += Vec3::new(
                                j_rb_w.x * rb.inv_mass.x,
                                j_rb_w.y * rb.inv_mass.y,
                                j_rb_w.z * rb.inv_mass.z,
                            );
                            rb.ang_vel_w += rb.cur_inv_i_w.mul_vec3(l_rb_w);
                            rb.lin_vel = ref_q.inv_rotate(rb.lin_vel_w);
                            rb.ang_vel = ref_q.inv_rotate(rb.ang_vel_w);
                            rb.accum_lin_impulse += j_rb_w;
                            rb.accum_ang_impulse += l_rb_w;
                        } else {
                            let dv = Vec3::new(
                                j_rb.x * rb.inv_mass.x,
                                j_rb.y * rb.inv_mass.y,
                                j_rb.z * rb.inv_mass.z,
                            );
                            let dw = rb.cur_inv_i.mul_vec3(l_rb);
                            rb.lin_vel += dv;
                            rb.ang_vel += dw;
                            rb.lin_vel_w = rb.lin_vel;
                            rb.ang_vel_w = rb.ang_vel;
                            rb.accum_lin_impulse += j_rb;
                            rb.accum_ang_impulse += l_rb;
                        }
                        rb.has_impulse = true;
                    }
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
            self.solve_face_ccd(a, c, f, w, h, frame_delta, restitution_threshold, manifold)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_face_ccd(
        &mut self,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        f: &mut Frame<P>,
        w: &[f32],
        h: f32,
        frame_delta: SubstepFrameDelta,
        restitution_threshold: f32,
        manifold: &mut SoftBodyManifold3d,
    ) -> Result {
        // Compute conservative mesh swept AABB once per substep (world-space fast cull)
        // when at least one non-sensor awake convex shape is moving.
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
            // A moving triangle can strike a stationary or sleeping link between vertices.
            if rb.link.is_none()
                && (rb.body_type == BodyType::Static || !(rb.was_awake || rb.has_impulse))
            {
                continue;
            }
            let Some(support) = convex_support(&cs.shape) else {
                continue;
            };
            let local_com = rb.local_com;
            let local_pt = cs_local_tf.transform_point(local_center);
            let turn = rotation_angle(rb.prev_rot, rb.cur_rot);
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
                angular_bound: turn * (local_pt.length() + shape_radius),
                margin: c.collision_margin,
            };
            if rb.link.is_none()
                && motion.angular_bound == 0.
                && (rb.cur_pos - rb.prev_pos).length_squared() < 1e-12
            {
                continue;
            }
            let s0 = rb.prev_pos + rb.prev_rot.rotate(local_pt);
            let s1 = rb.cur_pos + rb.cur_rot.rotate(local_pt);
            let pad = Vec3::splat(shape_radius + c.collision_margin + turn * local_pt.length());
            let sweep_lo = s0.min(s1) - pad;
            let sweep_hi = s0.max(s1) + pad;

            if use_mesh_cull {
                let (mesh_lo, mesh_hi) = *mesh_bounds.get_or_insert_with(|| {
                    let active_n = f.active_particles;
                    let mut lo = f.x[0];
                    let mut hi = lo;
                    let mut v_min = f.velocity[0];
                    let mut v_max = v_min;
                    for i in 1..active_n {
                        lo = lo.min(f.x[i]);
                        hi = hi.max(f.x[i]);
                        v_min = v_min.min(f.velocity[i]);
                        v_max = v_max.max(f.velocity[i]);
                    }
                    let slack = Vec3::splat(1e-4);
                    (
                        lo - v_max.max(Vec3::ZERO) * h - slack,
                        hi - v_min.min(Vec3::ZERO) * h + slack,
                    )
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
                let [v0, v1, v2] = [i0, i1, i2].map(|i| {
                    let v_frame_extra = if self.local_frame_active && frame_delta.has_motion {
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
                    };
                    f.velocity[i] + v_frame_extra
                });
                let v_avg = (v0 + v1 + v2) * (1.0 / 3.0);
                let p0_start = p0 - v_avg * h;
                let tri_lo = p0
                    .min(p1)
                    .min(p2)
                    .min(p0_start)
                    .min(p1 - v_avg * h)
                    .min(p2 - v_avg * h);
                let tri_hi = p0
                    .max(p1)
                    .max(p2)
                    .max(p0_start)
                    .max(p1 - v_avg * h)
                    .max(p2 - v_avg * h);
                if tri_hi.x < sweep_lo.x
                    || tri_lo.x > sweep_hi.x
                    || tri_hi.y < sweep_lo.y
                    || tri_lo.y > sweep_hi.y
                    || tri_hi.z < sweep_lo.z
                    || tri_lo.z > sweep_hi.z
                {
                    continue;
                }
                let cross = (p1 - p0).cross(p2 - p0);
                let area2 = cross.length();
                if area2 < 1e-12 {
                    continue;
                }
                let n_face = cross * (1.0 / area2);

                let Some((n_hit, witness, arm, pen, toi)) =
                    motion.cast([p0, p1, p2], v_avg * h, n_face, local_com)
                else {
                    continue;
                };
                let (bary, closest) = closest_barycentric_on_triangle(witness, p0, p1, p2);
                let rb = &mut self.bodies[cs_body_idx];
                let r2 = arm;
                let v_rb = rb.lin_vel + rb.ang_vel.cross(r2);
                let v_tri = v0 * bary[0] + v1 * bary[1] + v2 * bary[2];
                let vn = (v_tri - v_rb).dot(n_hit);
                if vn >= 0.0 {
                    continue;
                }

                let w_tri = (bary[0] * bary[0] * w[i0]
                    + bary[1] * bary[1] * w[i1]
                    + bary[2] * bary[2] * w[i2])
                    * cs_inv_mass_scale_soft;
                let dyn_active = rb.body_type == BodyType::Dynamic && cs_inv_mass_scale_rigid > 0.0;
                let local_active = self.local_frame_active;
                let ref_q = self.ref_q_u;
                // Translation alone is available for position pullback. The
                // impulse also acts through the contact's angular lever arm.
                let mobility = if dyn_active {
                    rb.cur_inv_mass.mul_vec3(n_hit) * cs_inv_mass_scale_rigid
                } else {
                    Vec3::ZERO
                };
                let linear_weight = n_hit.dot(mobility);
                let rxn = r2.cross(n_hit);
                let w_rb_n = if dyn_active && rb.link.is_some() {
                    rb.link_weight(ref_q, r2, n_hit) * cs_inv_mass_scale_rigid
                } else if dyn_active {
                    linear_weight + rxn.dot(rb.cur_inv_i.mul_vec3(rxn)) * cs_inv_mass_scale_rigid
                } else {
                    0.
                };
                let w_eff = w_tri + w_rb_n;
                if w_eff <= 1e-30 {
                    continue;
                }
                let e = if vn < restitution_threshold && cs_restitution > 0.0 {
                    cs_restitution
                } else {
                    0.0
                };
                let jn = -(1.0 + e) * vn / w_eff;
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
                let verts = [i0, i1, i2];
                for k in 0..3 {
                    let vi = verts[k];
                    if w[vi] > 0.0 && cs_inv_mass_scale_soft > 0.0 {
                        let wk = bary[k] * w[vi] * cs_inv_mass_scale_soft;
                        f.x[vi] = (f.x[vi] + n_hit * (push_scale * wk)).flush_subnormal();
                        f.velocity[vi] = (f.velocity[vi] + j_vec * wk).flush_subnormal();
                        mesh_mutated = true;
                    }
                }
                if dyn_active {
                    let old_velocity = rb.lin_vel;
                    let j_rb = -j_vec * cs_inv_mass_scale_rigid;
                    let l_rb = r2.cross(j_rb);
                    if rb.link.is_some() {
                        rb.add_link_impulse(ref_q, j_rb, l_rb);
                    } else if local_active {
                        let j_rb_w = ref_q.rotate(j_rb);
                        let l_rb_w = ref_q.rotate(l_rb);
                        rb.lin_vel_w += Vec3::new(
                            j_rb_w.x * rb.inv_mass.x,
                            j_rb_w.y * rb.inv_mass.y,
                            j_rb_w.z * rb.inv_mass.z,
                        );
                        rb.ang_vel_w += rb.cur_inv_i_w.mul_vec3(l_rb_w);
                        rb.lin_vel = ref_q.inv_rotate(rb.lin_vel_w);
                        rb.ang_vel = ref_q.inv_rotate(rb.ang_vel_w);
                        rb.cur_com -= shift_sim;
                        rb.cur_pos = rb.cur_com - rb.cur_rot.rotate(rb.local_com);
                        rb.face_pullback_w += ref_q.rotate(shift_sim);
                        rb.cur_com_w -= ref_q.rotate(shift_sim);
                        rb.cur_pos_w = rb.cur_com_w - rb.cur_rot_w.rotate(rb.local_com);
                        rb.accum_lin_impulse += j_rb_w;
                        rb.accum_ang_impulse += l_rb_w;
                    } else {
                        let dv = Vec3::new(
                            j_rb.x * rb.inv_mass.x,
                            j_rb.y * rb.inv_mass.y,
                            j_rb.z * rb.inv_mass.z,
                        );
                        let dw = rb.cur_inv_i.mul_vec3(l_rb);
                        rb.lin_vel += dv;
                        rb.ang_vel += dw;
                        rb.lin_vel_w = rb.lin_vel;
                        rb.ang_vel_w = rb.ang_vel;
                        // Pull predicted center back to the impact surface for subsequent substeps.
                        rb.face_pullback_w += shift_sim;
                        rb.cur_com -= shift_sim;
                        rb.cur_pos = rb.cur_com - rb.cur_rot.rotate(rb.local_com);
                        rb.cur_com_w = rb.cur_com;
                        rb.cur_pos_w = rb.cur_pos;
                        rb.accum_lin_impulse += j_rb;
                        rb.accum_ang_impulse += l_rb;
                    }
                    // Recast subsequent faces against the already corrected end pose.
                    motion.end.p = rb.cur_pos;
                    // Subtract the separation supplied by the velocity change after impact.
                    let depth = shift_sim.dot(n_hit);
                    if depth > 0. {
                        let remaining = max_f32(
                            0.,
                            depth + (rb.lin_vel - old_velocity).dot(n_hit) * (h * (1. - toi)),
                        );
                        rb.host_pullback_w += ref_q.rotate(shift_sim * (remaining / depth));
                    }
                    rb.has_impulse = true;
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
        for rb in &self.bodies {
            if rb.body_type != BodyType::Dynamic || !rb.has_impulse {
                continue;
            }
            if let Some(link) = rb.link {
                let j = rb.accum_lin_impulse.flush_subnormal();
                let l = rb.accum_ang_impulse.flush_subnormal();
                if j != Vec3::ZERO || l != Vec3::ZERO {
                    world.apply_articulation_link_impulse(link, rb.start_pos_world, j, l)?;
                }
                continue;
            }
            if rb.host_pullback_w != Vec3::ZERO {
                let pose = world
                    .body_transform(rb.id)
                    .ok_or(PhysicsError::InvalidHandle)?;
                world.sync_body_transform(
                    rb.id,
                    pose.p.add_f32(-rb.host_pullback_w),
                    pose.q,
                    false,
                )?;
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

fn convex_support(shape: &Shape3d) -> Option<&dyn ConvexSupport3d> {
    Some(match shape.baked() {
        Shape3d::Sphere(x) => x,
        Shape3d::Capsule(x) => x,
        Shape3d::TaperedCapsule(x) => x,
        Shape3d::Box(x) => x,
        Shape3d::Cylinder(x) => x,
        Shape3d::TaperedCylinder(x) => x,
        Shape3d::ConvexHull(x) => x.as_ref(),
        _ => return None,
    })
}

struct Triangle([Vec3; 3]);
impl ConvexSupport3d for Triangle {
    fn support(&self, d: Vec3) -> Vec3 {
        let [a, b, c] = self.0;
        let ab = if (b - a).dot(d) > 0. { b } else { a };
        if (c - ab).dot(d) > 0. { c } else { ab }
    }
}

struct FaceSweep<'a> {
    shape: &'a dyn ConvexSupport3d,
    local: Transform3,
    start: Transform3,
    end: Transform3,
    angular_bound: f32,
    margin: f32,
}
impl FaceSweep<'_> {
    // Conservative advancement in the translating face frame. GJK witnesses
    // include primitive margins. Only a separating plane bounds the next step.
    fn cast(
        &self,
        vertices: [Vec3; 3],
        travel: Vec3,
        face_normal: Vec3,
        com: Vec3,
    ) -> Option<(Vec3, Vec3, Vec3, f32, f32)> {
        let tri = Triangle(vertices);
        let delta = self.end.p - self.start.p - travel;
        let mut t = 0.;
        let mut normal = if delta.dot(face_normal) >= 0. {
            face_normal
        } else {
            -face_normal
        };
        for _ in 0..64 {
            let q = self.start.q.slerp(self.end.q, t);
            let p = self.start.p + travel + delta * t;
            let tf = Transform3 {
                p: p + q.rotate(self.local.p),
                q: q * self.local.q,
            };
            let (rigid, face) = closest_points(self.shape, tf, &tri, Transform3::IDENTITY)?;
            let diff = face - rigid;
            let distance = diff.length();
            if distance > 1e-6 {
                normal = diff * (1. / distance);
            }
            if distance <= self.margin + 1e-5 {
                if t == 0. && distance <= 1e-6 && (tf.p - vertices[0]).dot(normal) > 0. {
                    normal = -normal;
                }
                let end_q = self.end.q * self.local.q;
                let extreme = self.shape.support(end_q.inv_rotate(normal));
                let end = self.end.p + self.end.q.rotate(self.local.transform_point(extreme));
                let depth = (end - face).dot(normal) + self.shape.radius() + self.margin;
                return Some((
                    normal,
                    face,
                    rigid - p - q.rotate(com),
                    max_f32(0., depth),
                    t,
                ));
            }
            let speed = delta.dot(normal) + self.angular_bound;
            if speed <= 1e-9 {
                return None;
            }
            let support = tf.transform_point(self.shape.support(tf.q.inv_rotate(normal)));
            let gap =
                (tri.support(-normal) - support).dot(normal) - self.shape.radius() - self.margin;
            t += max_f32(gap, 1e-6) / speed;
            if t > 1. {
                return None;
            }
        }
        None
    }
}

fn convex_sweep_geometry(shape: &Shape3d) -> Option<(Vec3, f32)> {
    // Keep the complete convex extent for the face CCD broadphase.  The old
    // implementation used the inscribed radius, which could tunnel a box,
    // cylinder, tapered cylinder, or hull through a cloth face.
    if shape.is_concave() || matches!(shape.baked(), Shape3d::HalfSpace(_) | Shape3d::Empty(_)) {
        return None;
    }
    let aabb = shape.compute_aabb(Transform3::IDENTITY);
    if aabb == Aabb3::EMPTY {
        return None;
    }
    let center = aabb.center();
    Some((center, (aabb.max - center).length()))
}

fn closest_barycentric_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> ([f32; 3], Vec3) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, 0.0, 0.0], a);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ([0.0, 1.0, 0.0], b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ([1.0 - v, v, 0.0], a + ab * v);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ([0.0, 0.0, 1.0], c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ([1.0 - w, 0.0, w], a + ac * w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ([0.0, 1.0 - w, w], b + (c - b) * w);
    }
    let sum = va + vb + vc;
    if sum > 1e-20 {
        let inv = 1.0 / sum;
        let v = vb * inv;
        let w = vc * inv;
        let u = 1.0 - v - w;
        ([u, v, w], a * u + b * v + c * w)
    } else {
        ([1.0 / 3.0; 3], (a + b + c) * (1.0 / 3.0))
    }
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
