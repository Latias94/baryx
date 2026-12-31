use super::*;

impl SweepHit {
    pub(super) fn tangent(&self, n: Vec3, relative: Vec3) -> Res<(Vec3, f32)> {
        let slip = relative + solver::conveyor_axis(n) * self.tangent_speed + self.surface_velocity;
        let tangent = (slip - n * n.dot(slip)).normalize_or_zero();
        let speed = slip.dot(tangent);
        finite(slip.is_finite() && speed.is_finite())?;
        Ok((tangent, speed))
    }

    pub(super) fn order(
        self,
        source: usize,
        secondary: bool,
        generation: u8,
    ) -> Reverse<SweepOrder> {
        Reverse(SweepOrder {
            time: self.time.to_bits(),
            key: self.key,
            source,
            secondary,
            generation,
        })
    }

    pub(super) fn resolve<P: WorldPos3>(
        mut self,
        s: &State<P>,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        mut other: Option<&mut BodyState3d>,
    ) -> Res<Option<CcdImpact>> {
        let (moving, target, _) = self.key;
        let (a, bsh) = (s.shape(moving)?, s.shape(target)?);
        let slot = s.slot(b.id)?;
        let target_slot = s.slot(bsh.owner)?;
        // The path proves contact even if acceleration has since reversed the speed.
        (v.delta_pos, v.delta_rot) = self.motion;
        if let Some(t) = other.as_deref_mut() {
            (t.delta_pos, t.delta_rot) = self.target_motion;
        }
        // An unresolved cast certifies only the last safe pose. It supplies
        // neither a confirmed impact for events nor a restitution impulse.
        if self.capped {
            return Ok(None);
        }
        let t = other.as_deref().copied().unwrap_or_else(|| {
            if self.target_version != 0 {
                BodyState3d::default()
            } else {
                s.state(target_slot)
            }
        });
        let n = self.normal;
        refine_patch_lever(s, b, a, bsh, target_slot, &mut self);
        let speed = n.dot(
            v.lin_vel + v.ang_vel.cross(self.lever)
                - (t.lin_vel + t.ang_vel.cross(self.target_lever)),
        );
        if speed <= 0. {
            return Ok(None);
        }
        let response = |b: &BodySim3d<P>, slot: BodySlot, rotation: Quat, lever: Vec3, n: Vec3| {
            let mut rigid = BodySim3d {
                rotation: rotation * b.rotation,
                ..*b
            }
            .rigid(slot.locked_axes().0);
            hooks::apply_mass_scale(self.scale, &mut rigid, usize::from(b.id != a.owner));
            let linear = product(rigid.inv_mass, n);
            let torque = lever.cross(n);
            let angular = rigid.inv_i.mul_vec3(torque);
            (linear, angular, n.dot(linear) + torque.dot(angular))
        };
        let (linear, angular, ma) = response(b, slot, self.motion.1, self.lever, n);
        let (target_linear, target_angular, mb) = if other.is_some() {
            response(
                s.sim(target_slot),
                target_slot,
                self.target_motion.1,
                self.target_lever,
                n,
            )
        } else {
            (Vec3::ZERO, Vec3::ZERO, 0.)
        };
        let mass = ma + mb;
        if !speed.is_finite() || !mass.is_finite() {
            v.flags = 1;
            return Ok(None);
        }
        if mass <= 0. {
            return Ok(None);
        }
        let threshold = s.config.restitution_threshold;
        let e = if speed > threshold { self.bounce } else { 0. };
        let impulse = (1.0 + e) * speed / mass;
        let mut velocity = v.lin_vel - linear * impulse;
        let mut spin = v.ang_vel - angular * impulse;
        let mut target_velocity = t.lin_vel + target_linear * impulse;
        let mut target_spin = t.ang_vel + target_angular * impulse;
        let mut friction = Vec3::ZERO;
        if self.friction > 0. {
            let slip = velocity + spin.cross(self.lever)
                - target_velocity
                - target_spin.cross(self.target_lever);
            let (tangent, slip_speed) = self.tangent(n, slip)?;
            let (la, wa, ka) = response(b, slot, self.motion.1, self.lever, tangent);
            let (lb, wb, kb) = if other.is_some() {
                response(
                    s.sim(target_slot),
                    target_slot,
                    self.target_motion.1,
                    self.target_lever,
                    tangent,
                )
            } else {
                (Vec3::ZERO, Vec3::ZERO, 0.)
            };
            if ka + kb > 0. {
                let cap = self.friction * impulse;
                let jt = max_f32(-cap, min_f32(cap, slip_speed / (ka + kb)));
                friction = tangent * jt;
                velocity -= la * jt;
                spin -= wa * jt;
                target_velocity += lb * jt;
                target_spin += wb * jt;
            }
        }
        if !impulse.is_finite()
            || !velocity.is_finite()
            || !spin.is_finite()
            || !target_velocity.is_finite()
            || !target_spin.is_finite()
        {
            v.flags = 1;
            return Ok(None);
        }
        v.ang_vel = spin;
        v.lin_vel = velocity;
        if let Some(t) = other {
            t.lin_vel = target_velocity;
            t.ang_vel = target_spin;
        }
        let hit = (a.data().enable_hit_events || bsh.data().enable_hit_events)
            && solver::meets_hit_event_threshold(s.config, speed);
        let (shapes, bodies) = if moving < target {
            ([moving, target], [b.id, bsh.owner])
        } else {
            ([target, moving], [bsh.owner, b.id])
        };
        Ok(Some(CcdImpact {
            source: b.id,
            shapes,
            bodies,
            hit: hit.then_some((speed, impulse)),
            impulse: ContactImpulse3d {
                normal: if moving < target { n } else { -n },
                point_loads: [impulse, 0., 0., 0.],
                load: impulse,
                friction: if moving < target { friction } else { -friction },
                rolling: Vec3::ZERO,
                twist: 0.,
            },
        }))
    }
}
