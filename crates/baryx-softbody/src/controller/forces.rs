use super::*;

fn fluid_impulse<P: WorldPos3>(
    surface: &BuoyancySurface3d<P>,
    dt: f32,
    gravity: Vec3,
    point: P,
    v: Vec3,
    r: f32,
    w: f32,
) -> Result<Vec3> {
    if r == 0. {
        return Ok(Vec3::ZERO);
    }
    let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(r)?));
    let sample =
        sample_submerged_shapes(point, Quat::IDENTITY, Vec3::ZERO, [Ok(&sphere)], surface)?;
    let k = (sample.submerged_volume * f64::from(surface.fluid_density) * f64::from(dt)) as f32;
    let drag = k * surface.linear_drag;
    Ok(((surface.fluid_velocity - v) * (drag / (1. + w * drag))
        - gravity * (k * surface.buoyancy_scale))
        .flush_subnormal())
}

impl<P: WorldPos3 + 'static> SoftBodyController3d<P> {
    /// Sets a persistent world-space wind velocity in metres per second (used for per-face
    /// aerodynamic drag and lift). Wakes the soft body if the wind vector changes.
    pub fn set_wind(&mut self, wind_velocity: Vec3) -> Result {
        let wind_velocity = wind_velocity.flush_subnormal();
        finite(wind_velocity.is_finite())?;
        if self.frame.wind != wind_velocity {
            self.frame.wind = wind_velocity;
            self.frame.wake();
        }
        Ok(())
    }

    // Stage all particle velocities before publication. Fixed pins, split vertices
    // and local reference frames follow the same conventions as particle impulses.
    fn apply_samples(
        &mut self,
        mut sample: impl FnMut(P, Vec3, f32, f32, f32) -> Result<Vec3>,
    ) -> Result<usize> {
        let _fp = DeterministicFpGuard::enter();
        let n = self.frame.active_particles;
        let mut affected = 0;
        for i in 0..n {
            let w = self.frame.effective_inv_mass(&self.asset, i);
            self.velocities[i] = self.frame.velocity[i];
            if w == 0. {
                continue;
            }
            let radius = self
                .asset
                .radii
                .get(i)
                .copied()
                .unwrap_or_else(|| self.frame.dyn_radii[i]);
            let bi = base_vertex(i, self.frame.base_particles, &self.frame.split_parent);
            let scale = self.config.gravity_scale
                * self
                    .asset
                    .weight_map
                    .as_ref()
                    .map_or(1., |map| map.gravity_scale[bi]);
            let j = sample(
                self.particle_position(i)?,
                self.particle_velocity(i)?,
                radius,
                w,
                scale,
            )?;
            if j == Vec3::ZERO {
                continue;
            }
            let local = if self.frame.local_frame_active {
                self.frame.ref_rot.inv_rotate(j)
            } else {
                j
            };
            let next = (self.frame.velocity[i] + local * w).flush_subnormal();
            finite(next.is_finite())?;
            self.velocities[i] = next;
            affected += 1;
        }
        if affected > 0 {
            self.frame.velocity[..n].copy_from_slice(&self.velocities[..n]);
            self.frame.wake();
        }
        Ok(affected)
    }

    /// Apply a blast to particle collision spheres, including static occlusion.
    pub fn apply_explosion(
        &mut self,
        query: &QueryView3d<'_, P>,
        desc: &ExplosionDesc3d<P>,
    ) -> Result<usize> {
        if !desc.filter.collision.matches(self.config.collision_filter)
            || desc.filter.body_types & 4 == 0
            || desc.filter.sensor_mode == SensorMode::Only
        {
            return Ok(0);
        }
        self.apply_samples(|point, _, radius, _, _| {
            if radius == 0. {
                return Ok(Vec3::ZERO);
            }
            let sphere = Shape3d::Sphere(Sphere3d::try_new(radius)?);
            let tf = Transform3 {
                p: point.sub_to_f32(desc.position),
                q: Quat::IDENTITY,
            };
            Ok(desc
                .evaluate_sample(query, &sphere, tf, None)?
                .map_or(Vec3::ZERO, |x| x.impulse))
        })
    }

    /// Apply lift and implicit current drag using the current host gravity, even before tick one.
    pub fn apply_buoyancy(
        &mut self,
        query: &QueryView3d<'_, P>,
        surface: &BuoyancySurface3d<P>,
        dt: f32,
    ) -> Result<usize> {
        surface.validate()?;
        finite(dt.is_finite())?;
        require(dt > 0.)?;
        let gravity = query.gravity();
        self.apply_samples(|point, v, r, w, _| fluid_impulse(surface, dt, gravity, point, v, r, w))
    }

    /// Sample force volumes once per movable particle. The host step supplies
    /// background gravity, so only the change due to volumes is applied here.
    pub fn apply_area_fields(
        &mut self,
        query: &QueryView3d<'_, P>,
        areas: &PhysicsAreaSystem3d<P>,
        dt: f32,
    ) -> Result<usize> {
        finite(dt.is_finite())?;
        require(dt > 0.)?;
        let filter = self.config.collision_filter;
        let _fp = DeterministicFpGuard::enter();
        // Compute the mass of the movable part once, including live split vertices.
        let mut mass = 0.0;
        for i in 0..self.frame.active_particles {
            let inv = self.frame.effective_inv_mass(&self.asset, i);
            if inv > 0. {
                mass += 1. / f64::from(inv);
            }
        }
        self.apply_samples(|point, v, r, w, scale| {
            let field = areas.sample_field_at(query, point, filter)?;
            let mut j = (field.gravity - query.gravity()) * (scale * dt / w)
                + field.linear_force * (f64::from(dt) / (mass * f64::from(w))) as f32;
            j -= v * ((1. - baryx_foundation::math::exp(-dt * field.linear_damping)) / w);
            if let Some(wind) = field.wind {
                let flow = wind.velocity - v;
                let k = 0.5
                    * wind.air_density
                    * wind.drag_coefficient
                    * core::f32::consts::PI
                    * r
                    * r
                    * flow.length()
                    * dt;
                j += flow * (k / (1. + k * w));
            }
            if let Some(fluid) = field.fluid {
                j += fluid_impulse(&fluid, dt, field.gravity, point, v, r, w)?;
            }
            Ok(j.flush_subnormal())
        })
    }

    /// Applies an instantaneous world-space impulse (`N*s`) to particle `i` and wakes the soft body.
    pub fn apply_particle_impulse(&mut self, i: usize, impulse: Vec3) -> Result {
        self.transaction(|this| {
            finite(impulse.is_finite())?;
            require(i < this.frame.active_particles)?;
            let w = this.frame.effective_inv_mass(&this.asset, i);
            if w > 0.0 && impulse != Vec3::ZERO {
                let imp_local = if this.frame.local_frame_active {
                    this.frame.ref_rot.inv_rotate(impulse)
                } else {
                    impulse
                };
                this.frame.velocity[i] = (this.frame.velocity[i] + imp_local * w).flush_subnormal();
                this.frame.wake();
                this.frame.validate()?;
            }
            Ok(())
        })
    }
}
