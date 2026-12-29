use super::*;

impl<P: WorldPos3> CollidingShapeCache<P> {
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
        let mut slot = 0;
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
            if slot == self.links.len() {
                self.links.push(LinkScratch::default());
            }
            let trial = &mut self.links[slot];
            trial.pending.clear();
            trial.pending.reserve(2 * (end - start));
            trial.prepared = None;
            trial.elapsed = 0.;
            trial
                .poses
                .resize(scratch.link_count(), Transform3::IDENTITY);
            trial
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
                rb.tree_slot = slot;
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

            slot += 1;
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
