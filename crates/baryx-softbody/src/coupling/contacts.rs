use super::*;

impl<P: WorldPos3> CollidingShapeCache<P> {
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
                let rb = &self.bodies[cs_body_idx];
                let scratch = &mut self.links[rb.tree_slot];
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
                    let jn = scratch.contact_impulse(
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
                            let jt = scratch.contact_impulse(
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
            let sphere = match cs.shape.baked() {
                Shape3d::Sphere(sphere) => Some((sphere.center, sphere.radius)),
                _ => None,
            };
            let angular_radius = if sphere.is_some() {
                orbit
            } else {
                orbit + shape_radius
            };
            let mut motion = FaceSweep {
                shape: support,
                sphere,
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
            // Tight conservative swept OBB AABB: exact `prev_aabb U cur_aabb` when
            // non-rotating (zero isotropic-sphere bloat on large flat floors/walls),
            // plus the exact chord-to-arc rotational sagitta bound when rotating.
            let (prev_lo, prev_hi) = if rb.prev_pos == rb.cur_pos && rb.prev_rot == rb.cur_rot {
                (cs.sim_aabb_min, cs.sim_aabb_max)
            } else {
                transform_aabb(cs.local_aabb, rb.prev_pos, rb.prev_rot)
            };
            let rot_slack = if turn > 0.0 {
                min_f32(turn * 0.5, 1.0) * angular_radius
            } else {
                0.0
            };
            let pad = Vec3::splat(c.collision_margin + rot_slack);
            let sweep_lo = prev_lo.min(cs.sim_aabb_min) - pad;
            let sweep_hi = prev_hi.max(cs.sim_aabb_max) + pad;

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
                let rb = &self.bodies[cs_body_idx];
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
                let jn = self.links[rb.tree_slot].contact_impulse(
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
