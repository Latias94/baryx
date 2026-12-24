use crate::{
    Result, SoftBodyAsset3d, SoftBodyConfig3d, finite, require,
    state::{Contact, Frame, Pin},
};
use alloc::vec::Vec;
use baryx_3d::{
    BodyId, BodyType, PhysicsError, QueryFilter3d, SensorMode, Vec3, World3dCore, WorldPos3,
};
use baryx_foundation::math::{abs_f32, atan2, max_f32, min_f32};

struct Row<P> {
    body: BodyId,
    i: usize,
    point: P,
    normal: Option<Vec3>,
}

pub(crate) struct Coupling<P> {
    rows: Vec<Row<P>>,
}

impl<P: WorldPos3> Coupling<P> {
    pub fn new(a: &SoftBodyAsset3d, c: SoftBodyConfig3d) -> Result<Self> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(a.particle_count() * c.max_rigid_contacts_per_particle)
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        Ok(Self { rows })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &mut self,
        world: &mut World3dCore<P>,
        a: &SoftBodyAsset3d,
        c: SoftBodyConfig3d,
        f: &mut Frame<P>,
        w: &[f32],
        dt: f32,
        step: u32,
    ) -> Result {
        let h = dt / c.substeps as f32;
        let t = h * step as f32;
        self.rows.clear();
        f.contacts.fill(Contact::default());
        if !c.enable_rigid_coupling {
            return Ok(());
        }
        // A previous impulse can wake a sleeping island and move its proxies.
        if world.query_view().is_err() {
            world.sync_queries()?;
        }
        // Query a single published epoch, including enough reach for pending translations.
        let view = world.query_view()?;
        let mut reach = 0.;
        view.visit_bodies(|id, pose| {
            let d = if let Some(target) = view.pending_kinematic_target(id) {
                target.p.sub_to_f32(pose.p)
            } else {
                view.body_velocity(id).unwrap_or_default().0 * dt
            };
            reach = max_f32(reach, d.length());
        });
        view.visit_shapes(|_, owner, desc| {
            let Some(end) = view.pending_kinematic_target(owner) else {
                return;
            };
            let Some(start) = view.body_transform(owner) else {
                return;
            };
            let dq = start.q.inv_mul(end.q);
            let angle = 2. * atan2(Vec3::new(dq.x, dq.y, dq.z).length(), abs_f32(dq.w));
            let aabb = desc.shape.compute_aabb(desc.local_transform);
            let radius = aabb.max.abs().max(aabb.min.abs()).length();
            reach = max_f32(reach, radius * angle);
        });
        reach += world.gravity().length() * dt * dt;
        for (i, &pin) in f.pins.iter().enumerate() {
            match pin {
                Pin::Fixed(_) => continue,
                Pin::Body(body, local) => {
                    let pose = view
                        .body_transform(body)
                        .ok_or(PhysicsError::InvalidHandle)?;
                    require(view.is_body_enabled(body) == Some(true))?;
                    self.rows.push(Row {
                        body,
                        i,
                        point: pose.p.add_f32(pose.q.rotate(local)),
                        normal: None,
                    });
                    continue;
                }
                Pin::Free => {}
            }
            if view.body_count() == 0 {
                continue;
            }
            let p = f.origin.add_f32(f.x[i]);
            let r = a.radii[i] + c.collision_margin;
            let radius = r + reach + (f.x[i] - f.previous[i]).length();
            let mut filter = QueryFilter3d {
                sensor_mode: SensorMode::Exclude,
                ..QueryFilter3d::ALL
            };
            for slot in 0..c.max_rigid_contacts_per_particle {
                let Some(hit) = view.project_point(p, radius, filter)? else {
                    break;
                };
                self.rows.push(Row {
                    body: hit.body,
                    i,
                    point: hit.point,
                    normal: Some(hit.normal),
                });
                if slot < filter.excluded_bodies.len() {
                    filter.excluded_bodies[slot] = Some(hit.body);
                }
            }
        }
        // Sequential impulses in a total order. Each row sees the previously applied
        // angular and linear response, including rows touching the same rigid body.
        self.rows.sort_unstable_by_key(|r| (r.body, r.i));
        for row in &self.rows {
            let Row {
                body,
                i,
                point,
                normal,
            } = *row;
            let dynamic = world.body_type(body) == Some(BodyType::Dynamic);
            let target = world.pending_kinematic_target(body);
            let velocity = if dynamic || target.is_some() {
                world.try_free_velocity_at_point(body, point, dt)?
            } else {
                world.try_velocity_at_point(body, point)?
            };
            let mass = |n| {
                if dynamic {
                    world.try_inverse_mass_at_point(body, point, n)
                } else {
                    Ok(0.)
                }
            };
            // A prescribed rotation can move an anchor through a large arc.
            // Evaluate its pose directly instead of extrapolating the tangent.
            let predicted = if let (Some(end), Pin::Body(_, local)) = (target, f.pins[i]) {
                let start = world
                    .body_transform(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let u = step as f32 / c.substeps as f32;
                let rotation = if step == c.substeps {
                    end.q
                } else {
                    start.q.slerp(end.q, u)
                };
                start.p.sub_to_f32(f.origin)
                    + end.p.sub_to_f32(start.p) * u
                    + rotation.rotate(local)
            } else if dynamic {
                // The host has not integrated this frame yet. Integrate the
                // rigid free-flight trajectory to the same substep time as
                // the particle, instead of using the full-frame end velocity.
                let (v0, _) = world
                    .body_velocity(body)
                    .ok_or(PhysicsError::InvalidHandle)?;
                let acceleration = world.gravity() * world.body_gravity_scale(body).unwrap_or(0.);
                point.sub_to_f32(f.origin) + v0 * t + acceleration * (0.5 * t * t)
            } else {
                point.sub_to_f32(f.origin) + velocity * t
            };
            let offset = predicted - f.x[i];
            // A rigid impulse acts over elapsed host prediction time t, whereas the
            // particle is corrected over h. Dividing position lambda by h gives impulse.
            let impulse = if let Some(n) = normal {
                let depth = a.radii[i] + c.collision_margin + offset.dot(n);
                if depth <= 0. {
                    continue;
                }
                let rel = (f.x[i] - f.previous[i]) * (1. / h) - velocity;
                let vn = rel.dot(n);
                let inv = mass(n)?;
                let push = depth / (w[i] * h + inv * t + c.contact_compliance / h);
                // A late impact only penetrates for a fraction of h. Enforce
                // the separating speed without adding a second depenetration.
                let normal_impulse = if vn < -0.2 && c.restitution > 0. {
                    max_f32(push, (1. + c.restitution) * (-vn) / (w[i] + inv))
                } else {
                    push
                };
                let tangent = rel - n * vn;
                let speed = tangent.length();
                let mut j = n * normal_impulse;
                if speed > 1e-10 && c.friction > 0. {
                    let dir = tangent * (1. / speed);
                    j -= dir * min_f32(c.friction * normal_impulse, speed / (w[i] + mass(dir)?));
                }
                j
            } else {
                let n = offset.normalize_or_zero();
                if n == Vec3::ZERO {
                    continue;
                }
                offset * (1. / (w[i] * h + mass(n)? * t))
            };
            finite(impulse.is_finite())?;
            f.x[i] += impulse * (h * w[i]);
            f.contacts[i] = Contact {
                body,
                witness: point.sub_to_f32(f.origin),
                impulse,
            };
            // The point API includes (point - COM) cross impulse. Adding a separate
            // angular impulse here would apply the same moment twice.
            if dynamic && impulse != Vec3::ZERO {
                world.apply_impulse_at_point(body, -impulse, point)?;
            }
        }
        Ok(())
    }
}
