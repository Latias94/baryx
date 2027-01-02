use super::*;

impl<const W: usize, D: Rows<W>> Work<'_, W, D> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::world::solver) fn prepare<P: WorldPos3, const CUSTOM: bool>(
        &mut self,
        s: &State<P>,
        broad: &Broad,
        budget: &[Budget],
        prep: &Preparation,
        combiners: hooks::MaterialCombiners,
        rebuild: bool,
        endpoint: &mut impl FnMut(BodySlot, &BodySim3d<P>) -> (SlimBody, Rigid),
    ) -> Res<bool> {
        let mut modified = false;
        let batch = &mut *self.batch;
        let kind = D::KIND;
        if rebuild {
            batch.states = ([0; W], [0; W]);
        }
        batch.invalid.fill(false);
        batch.has_invalid = false;
        batch.uniform = true;
        batch.bounce = false;
        batch.static_a = batch.len > 0;
        batch.static_b = batch.len > 0;
        batch.isotropic = batch.len > 0;
        match batch.data.view(&mut self.cols) {
            View::Contact(p, cols) => {
                p.first.reset(cols.first, batch.len)?;
                for (patch, cold) in cols.extra.iter_mut().zip(cols.cold) {
                    patch.reset(cold, 0)?;
                }
            }
            View::Spherical(j, cols) => {
                cols.peaks.any = false;
                j.reset(cols.soft, batch.len);
            }
            View::Joint(j, cols) => {
                cols.peaks.any = false;
                j.anchors.reset(cols.soft, batch.len);
            }
        }
        if batch.len < W {
            for i in batch.len..W {
                batch.a.set(&mut self.masses[0], i, &Rigid::default());
                batch.b.set(&mut self.masses[1], i, &Rigid::default());
                batch.h.0[i] = 1.;
                batch.rate[i] = Rate::default();
            }
        }
        for i in 0..batch.len {
            let k = batch.ids[i];
            // The exact topology comparison validated both generations and
            // dense slots this tick, before any solver workers were launched.
            let [sa, sb] = if kind == Kind::Contact {
                prep.topology.groups.edges[k].slots
            } else {
                prep.topology.joints[k].slots
            };
            let ba = s.sim(sa);
            let bb = s.sim(sb);
            let (pa, a) = endpoint(sa, ba);
            let (pb, b) = endpoint(sb, bb);
            if rebuild {
                batch.states.0[i] = pa.encoded_state;
                batch.states.1[i] = pb.encoded_state;
            }
            batch.static_a &= pa.is_static;
            batch.static_b &= pb.is_static;
            batch.isotropic &= pa.isotropic && pb.isotropic;
            batch.a.set(&mut self.masses[0], i, &a);
            batch.b.set(&mut self.masses[1], i, &b);
            let rate = budget[owners(sa, sb).0[0] as usize];
            batch.h.0[i] = rate.h;
            batch.rate[i] = Rate {
                steps: rate.steps,
                iters: rate.iters,
            };
            batch.uniform &= batch.rate[i] == batch.rate[0];
            if kind != Kind::Contact {
                let base = bb.com_delta(ba);
                let l = &s.links[k];
                let d = &l.desc;
                let mut frame = d.frame;
                frame.local_anchor_a -= ba.center;
                frame.local_anchor_b -= bb.center;
                let warm_scale = policy::warm_scale(rate.h, l.cache.last_h);
                if let View::Spherical(j, cols) = batch.data.view(&mut self.cols) {
                    let linear = if !s.config.enable_warm_starting || l.cache.linear == Vec3::ZERO {
                        Vec3::ZERO
                    } else if warm_scale == 1.0 {
                        l.cache.linear
                    } else {
                        (l.cache.linear * warm_scale).flush_subnormal()
                    };
                    j.isotropic =
                        (i == 0 || j.isotropic) && pa.iso_inv_i >= 0. && pb.iso_inv_i >= 0.;
                    cols.peaks.set(i, breakage::Peak::new(d));
                    if !j.prepare_spherical(cols.soft, i, &a, &b, base, frame, linear, d, rate.h)? {
                        batch.invalid[i] = true;
                        batch.has_invalid = true;
                        j.try_set(cols.soft, i, &Joint::default())?;
                    }
                    continue;
                }
                let mut joint = Joint::new(frame, d.kind);
                joint.hertz = d.hertz;
                joint.zeta = d.zeta;
                joint.limit_spring = d.limit_spring;
                if s.config.enable_warm_starting {
                    if warm_scale == 1.0 {
                        joint.linear = l.cache.linear;
                        joint.angular = l.cache.angular;
                        joint.rows = l.cache.rows;
                    } else {
                        joint.linear = (l.cache.linear * warm_scale).flush_subnormal();
                        joint.angular = (l.cache.angular * warm_scale).flush_subnormal();
                        joint.rows = l.cache.rows;
                        if matches!(d.kind, JointKind3d::Pulley(_)) {
                            joint.rows[0] = flush_subnormal_f32(l.cache.rows[0] * warm_scale);
                        } else {
                            for r in &mut joint.rows {
                                *r = flush_subnormal_f32(*r * warm_scale);
                            }
                        }
                    }
                }
                joint.phase = l.cache.phase;
                if let JointKind3d::Pulley(p) = d.kind {
                    joint.spans = [
                        ba.com_relative_to(p.ground_anchor_a),
                        bb.com_relative_to(p.ground_anchor_b),
                    ];
                }
                joint.prepare(base, &a, &b, rate.h);
                let peak = breakage::Peak::new(d);
                if !joint.spans.iter().all(|v| v.length_squared().is_finite())
                    || !joint.ra.length_squared().is_finite()
                    || !joint.rb.length_squared().is_finite()
                    || !(base + joint.rb - joint.ra).length_squared().is_finite()
                    || !finite_tensor(joint.mass)
                    || !finite_tensor(joint.angular_mass)
                    || ![
                        joint.soft,
                        joint.st_cache.twist_soft,
                        joint.st_cache.swing_soft,
                    ]
                    .iter()
                    .all(|soft| {
                        soft.mass_scale.is_finite()
                            && soft.bias_rate.is_finite()
                            && soft.impulse_scale.is_finite()
                    })
                    || !joint.st_cache.twist_cfm.is_finite()
                    || !joint.st_cache.swing_cfm.is_finite()
                {
                    batch.invalid[i] = true;
                    batch.has_invalid = true;
                    joint = Joint::default();
                }
                match batch.data.view(&mut self.cols) {
                    View::Joint(j, cols) => {
                        j.kind = Kind::joint(*d);
                        cols.peaks.set(i, peak);
                        j.anchors.try_set(cols.soft, i, &joint)?;
                        j.joint[i] = joint;
                        j.a[i] = a.rotation;
                        j.b[i] = b.rotation;
                    }
                    _ => return Err(BAD),
                }
                continue;
            }
            let ground = sa.body_type() != BodyType::Dynamic || sb.body_type() != BodyType::Dynamic;
            let softness = prep.soft[rate.steps as usize].ok_or(BAD)?;
            let soft = policy::pair_softness(
                softness,
                ground,
                ba.inv_mass,
                bb.inv_mass,
                s.config.contact_hertz,
            );
            let groups = &prep.topology.groups;
            let edge = &groups.edges[k];
            for member in groups.members(edge) {
                let p = &s.contacts.pairs[member.pair];
                let flipped = member.flipped;
                let left = s.shape(p.shapes[0])?;
                let right = s.shape(p.shapes[1])?;
                // Hook coordinates follow shape order. Only the index of the
                // chosen anchor changes when the solver exchanges sides.
                let orig_sa = if flipped { sb } else { sa };
                let orig_static_a = P::DOUBLE
                    && orig_sa.body_type() == BodyType::Static
                    && left.data().local_transform.p != Vec3::ZERO;
                let orig_second = CUSTOM
                    && (orig_static_a
                        || matches!(left.data().shape.baked(), Shape3d::HalfSpace(_)));
                let sample_second = orig_second ^ flipped;
                let (da, db) = if flipped {
                    (right.data(), left.data())
                } else {
                    (left.data(), right.data())
                };
                let mut defaults = None;
                let shapes = (da.shape.baked(), db.shape.baked());
                let cap = matches!(
                    shapes,
                    (Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_), _)
                        | (_, Shape3d::Cylinder(_) | Shape3d::TaperedCylinder(_))
                );
                let id_a = da.local_transform.q == Quat::IDENTITY
                    && da.local_transform.p == Vec3::ZERO
                    && ba.center == Vec3::ZERO;
                let id_b = db.local_transform.q == Quat::IDENTITY
                    && db.local_transform.p == Vec3::ZERO
                    && bb.center == Vec3::ZERO;
                let rad_a = rolling_skin_radius(shapes.0);
                let rad_b = rolling_skin_radius(shapes.1);
                // Static fixtures need only the local patch geometry for friction.
                let static_a = P::DOUBLE
                    && sa.body_type() == BodyType::Static
                    && da.local_transform.p != Vec3::ZERO;
                let static_b = P::DOUBLE
                    && sb.body_type() == BodyType::Static
                    && db.local_transform.p != Vec3::ZERO;
                let box_pair = matches!(shapes, (Shape3d::Box(_), Shape3d::Box(_)));
                for (t, w) in s.contacts.warm(p).iter().enumerate() {
                    let column = member.first_patch + t;
                    let raw = broad.manifold(p.start + t);
                    // Keep point order and feature IDs in shape space. Only geometry
                    // used by the solver changes orientation.
                    let mut reversed;
                    let m = if flipped {
                        reversed = *raw;
                        reversed.normal = (-raw.normal).flush_subnormal();
                        for point in reversed.points_mut() {
                            ::core::mem::swap(&mut point.local_anchor_a, &mut point.local_anchor_b);
                        }
                        &reversed
                    } else {
                        raw
                    };
                    let mut oriented;
                    let edit = if CUSTOM && let Some(e) = broad.modified(p.start + t) {
                        if flipped {
                            oriented = *e;
                            oriented.mass_scale.inv_mass.reverse();
                            oriented.mass_scale.inv_inertia.reverse();
                            // conveyor_axis is invariant under n -> -n. The angular
                            // surface field and normal both reverse, preserving spin.
                            oriented.tangent_velocity = -e.tangent_velocity;
                            oriented.normal = -e.normal;
                            oriented.surface_motion.linear = -e.surface_motion.linear;
                            oriented.surface_motion.angular = -e.surface_motion.angular;
                            Some(&oriented)
                        } else {
                            Some(e)
                        }
                    } else {
                        None
                    };
                    let (mut a, mut b) = (a, b);
                    let (mut iso_a, mut iso_b) = (pa.iso_inv_i, pb.iso_inv_i);
                    let hooks::PairMaterialCoeffs {
                        friction,
                        restitution,
                        tangent_velocity: speed,
                        rolling_resistance: rolling,
                        twist_resistance: twist,
                    } = match edit {
                        Some(e) => {
                            modified = true;
                            e.coeffs()
                        }
                        None if !s.materials.is_empty() && m.subshape_materials != [0, 0] => {
                            let [a, b] = m.subshape_materials;
                            hooks::resolve_pair_material_descriptors(
                                [left.data(), right.data()],
                                [left.sqrt_friction, right.sqrt_friction],
                                [
                                    if a == 0 { left.data().material_id } else { a },
                                    if b == 0 { right.data().material_id } else { b },
                                ],
                                &s.materials,
                                combiners,
                            )?
                        }
                        None => match defaults {
                            Some(coeffs) => coeffs,
                            None => {
                                let coeffs = hooks::resolve_pair_material_slots(
                                    left,
                                    right,
                                    &s.materials,
                                    combiners,
                                )?;
                                defaults = Some(coeffs);
                                coeffs
                            }
                        },
                    };
                    // Material combiners always see the original shape order.
                    let speed = if flipped && edit.is_none() {
                        -speed
                    } else {
                        speed
                    };
                    let disabled = edit.map_or(0, |e| e.disabled_points);
                    if let Some(edit) = edit {
                        let scale = edit.mass_scale;
                        if !scale.is_identity() {
                            hooks::apply_mass_scale(scale, &mut a, 0);
                            hooks::apply_mass_scale(scale, &mut b, 1);
                            finite(
                                a.inv_mass.is_finite()
                                    && b.inv_mass.is_finite()
                                    && finite_tensor(a.inv_i)
                                    && finite_tensor(b.inv_i),
                            )?;
                            if iso_a >= 0. {
                                iso_a = a.inv_i.xx;
                            }
                            if iso_b >= 0. {
                                iso_b = b.inv_i.xx;
                            }
                        }
                    }
                    let apply_edit = |patch: &mut Patch<W>, cold: &mut PatchCold<W>| -> Res {
                        if let Some(edit) = edit
                            && (disabled != 0
                                || edit.surface_motion != SurfaceMotion3d::default()
                                || !edit.mass_scale.is_identity())
                        {
                            patch.apply_edit(
                                cold,
                                i,
                                edit,
                                if sample_second { bb } else { ba },
                                sample_second,
                            )?;
                        }
                        Ok(())
                    };
                    let corners = box_pair
                        || m.points[0].feature_id == FeatureId3d::new(1, 0x7f, 0xf0, false);
                    // A scaled response has no compatible cross-tick impulse cache.
                    let warm_scale = if !baryx_core::hooks::permits_cached_contact_impulses(
                        w.last_h,
                        edit.is_some_and(|e| !e.mass_scale.is_identity()),
                    ) {
                        0.
                    } else {
                        policy::warm_scale(rate.h, w.last_h)
                    };
                    let (w_slide, w_roll, w_spin) = if warm_scale == 1.0 {
                        (w.slide, w.roll, w.spin)
                    } else {
                        (
                            (w.slide * warm_scale).flush_subnormal(),
                            (w.roll * warm_scale).flush_subnormal(),
                            flush_subnormal_f32(w.spin * warm_scale),
                        )
                    };
                    // Slide and roll are world vectors on B. Spin multiplies n,
                    // so its signed scalar is unchanged by swapping the endpoints.
                    let (w_slide, w_roll) = if flipped {
                        ((-w_slide).flush_subnormal(), (-w_roll).flush_subnormal())
                    } else {
                        (w_slide, w_roll)
                    };
                    let paired = m.point_count == 4 && (cap || corners && paired_corners(m));
                    if disabled == 0
                        && (1..=4).contains(&m.point_count)
                        && restitution == 0.
                        && !da.enable_hit_events
                        && !db.enable_hit_events
                        && rolling == 0.
                        && w_roll == Vec3::ZERO
                        && twist == 0.
                        && speed == 0.
                        && rad_a == 0.
                        && rad_b == 0.
                        && !matches!(
                            shapes,
                            (Shape3d::HalfSpace(_), _) | (_, Shape3d::HalfSpace(_))
                        )
                        && let View::Contact(data, cols) = batch.data.view(&mut self.cols)
                    {
                        finite(friction.is_finite())?;
                        let frame_a = LocalFrame {
                            identity: id_a && !static_a,
                            static_off: static_a,
                            offset: da.local_transform.p - ba.center,
                            rot: da.local_transform.q,
                        };
                        let frame_b = LocalFrame {
                            identity: id_b && !static_b,
                            static_off: static_b,
                            offset: db.local_transform.p - bb.center,
                            rot: db.local_transform.q,
                        };
                        let (patch, cold) = if column == 0 {
                            (&mut data.first, cols.first)
                        } else {
                            (&mut cols.extra[column - 1], &mut cols.cold[column - 1])
                        };
                        patch.prepare_direct_general(
                            cold,
                            i,
                            m,
                            &a,
                            &b,
                            frame_a,
                            frame_b,
                            pa.is_static,
                            iso_a,
                            iso_b,
                            policy::patch_softness(soft, paired, rate.h),
                            friction,
                            paired,
                            &w.lambda,
                            warm_scale,
                            w_slide,
                            w_spin,
                            s.config.simd_mode,
                        )?;
                        apply_edit(patch, cold)?;
                        continue;
                    }
                    let mut c = Contact {
                        normal: m.normal,
                        measure: da.enable_hit_events || db.enable_hit_events,
                        friction,
                        restitution,
                        rolling,
                        twist,
                        speed,
                        rad_a,
                        rad_b,
                        paired: paired && disabled == 0,
                        tangent: w_slide,
                        roll: w_roll,
                        spin: w_spin,
                        ..Default::default()
                    };
                    finite(c.friction.is_finite() && c.speed.is_finite())?;
                    let local = |d: &ShapeDesc3d, x: Vec3, center: Vec3, identity: bool| {
                        if identity {
                            x
                        } else {
                            (d.local_transform.p - center) + d.local_transform.q.rotate(x)
                        }
                    };
                    for (index, v) in m.points().iter().enumerate() {
                        if disabled & (1 << index) != 0 {
                            continue;
                        }
                        let l = c.count;
                        c.count += 1;
                        c.points[l].separation = v.separation;
                        c.points[l].local = [
                            if static_a {
                                da.local_transform.q.rotate(v.local_anchor_a)
                            } else {
                                local(da, v.local_anchor_a, ba.center, id_a)
                            },
                            if static_b {
                                db.local_transform.q.rotate(v.local_anchor_b)
                            } else {
                                local(db, v.local_anchor_b, bb.center, id_b)
                            },
                        ];
                        c.points[l].lambda = if warm_scale == 1.0 {
                            w.lambda[index]
                        } else {
                            flush_subnormal_f32(w.lambda[index] * warm_scale)
                        };
                    }
                    // The plane anchor has no angular response and can be arbitrarily far away.
                    if let Some(side) = match shapes {
                        (Shape3d::HalfSpace(_), _) => Some(0),
                        (_, Shape3d::HalfSpace(_)) => Some(1),
                        _ => None,
                    } {
                        for point in &mut c.points[..c.count] {
                            point.local[side] = Vec3::ZERO;
                        }
                    }
                    let ps = policy::patch_softness(soft, c.paired, rate.h);
                    c.prepare(&a, &b, ps, pa.is_static, iso_a, iso_b, s.config.simd_mode);
                    if c.measure || c.restitution > 0.0 {
                        // Capture tick-start per-point approach speed BEFORE integrate_velocity
                        // and Warm so resting contacts have incoming == 0 and graph color order
                        // cannot pollute impact speeds.
                        let va = s.state(sa);
                        let vb = s.state(sb);
                        let n = c.normal;
                        for pt in &mut c.points[..c.count] {
                            let v_a = va.lin_vel + va.ang_vel.cross(pt.ra);
                            let v_b = vb.lin_vel + vb.ang_vel.cross(pt.rb);
                            let force_step = |slot: BodySlot, arm: Vec3| {
                                if slot.set_index != SET_AWAKE
                                    || slot.body_type() != BodyType::Dynamic
                                {
                                    return Vec3::ZERO;
                                }
                                let r = budget[slot.local_index as usize];
                                (mask(r.linear, r.bits) + r.angular.cross(arm)) * r.h
                            };
                            pt.force_delta = n.dot(force_step(sb, pt.rb) - force_step(sa, pt.ra));
                            pt.incoming = max_f32(0.0, -n.dot(v_b - v_a));
                        }
                    }
                    batch.bounce |= c.restitution > 0.;
                    if let View::Contact(p, cols) = batch.data.view(&mut self.cols) {
                        let (patch, cold) = if column == 0 {
                            (&mut p.first, cols.first)
                        } else {
                            (&mut cols.extra[column - 1], &mut cols.cold[column - 1])
                        };
                        patch.pack(cold, i, &c)?;
                        apply_edit(patch, cold)?;
                    }
                }
            }
        }
        Ok(modified)
    }
}
