use crate::{Result, VehicleDesc3d, finite, require, state::Frame};
use alloc::vec::Vec;
use baryx_3d::{BodyId, World3dCore, WorldPos3};
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{Vec3, max_f32, min_f64},
};

/// Tire and feedback response for a terrain cell or a shape's material ID.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleSurface3d {
    /// Lookup key.
    pub material_id: u32,
    /// Multiplier on forward grip.
    pub longitudinal_grip: f32,
    /// Multiplier on side grip.
    pub lateral_grip: f32,
    /// Rolling force divided by normal load.
    pub rolling_resistance: f32,
    /// Per-wheel tangential drag in N s/m.
    pub viscous_drag: f32,
    /// Additional suspension extension in meters.
    pub sinkage: f32,
    /// Application effect selector.
    pub effect_id: u32,
}
impl Default for VehicleSurface3d {
    fn default() -> Self {
        Self {
            material_id: 0,
            longitudinal_grip: 1.,
            lateral_grip: 1.,
            rolling_resistance: 0.,
            viscous_drag: 0.,
            sinkage: 0.,
            effect_id: 0,
        }
    }
}
impl VehicleSurface3d {
    fn coefficients(self) -> [f32; 5] {
        [
            self.longitudinal_grip,
            self.lateral_grip,
            self.rolling_resistance,
            self.viscous_drag,
            self.sinkage,
        ]
    }
}
/// Immutable sorted table. Share via the descriptor's Arc across controllers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VehicleSurfaceTable3d {
    pub(crate) entries: Vec<VehicleSurface3d>,
    pub(crate) fallback: VehicleSurface3d,
}
impl VehicleSurfaceTable3d {
    /// Validate once, rejecting duplicate material IDs and negative coefficients.
    pub fn new(mut entries: Vec<VehicleSurface3d>, fallback: VehicleSurface3d) -> Result<Self> {
        entries.sort_unstable_by_key(|s| s.material_id);
        Self::from_sorted(entries, fallback)
    }

    // Wire order is part of the descriptor's canonical representation.
    pub(crate) fn from_sorted(
        entries: Vec<VehicleSurface3d>,
        fallback: VehicleSurface3d,
    ) -> Result<Self> {
        require(
            entries
                .windows(2)
                .all(|w| w[0].material_id < w[1].material_id),
        )?;
        for s in entries.iter().chain([&fallback]) {
            let c = s.coefficients();
            finite(c.into_iter().all(f32::is_finite))?;
            require(c.into_iter().all(|x| x >= 0.))?;
        }
        Ok(Self { entries, fallback })
    }
    /// Resolve an unknown material to the fallback coefficients and effect.
    pub fn lookup(&self, id: u32) -> VehicleSurface3d {
        self.entries
            .binary_search_by_key(&id, |s| s.material_id)
            .map_or(self.fallback, |i| self.entries[i])
    }
    pub(crate) fn fingerprint(&self, h: &mut CanonicalHasher) -> Result {
        h.push_u64(self.entries.len() as u64);
        for s in self.entries.iter().chain([&self.fallback]) {
            h.push_u32(s.material_id);
            h.push_u32(s.effect_id);
            for c in s.coefficients() {
                h.push_f32(c)?;
            }
        }
        Ok(())
    }
}

/// Combine the tangent drag at each loaded wheel before clamping the chassis
/// impulse. Locked wheels share both resisting torque and inertia.
pub(crate) fn resistance<P: WorldPos3>(
    desc: &VehicleDesc3d,
    frame: &mut Frame<P>,
    world: &World3dCore<P>,
    chassis: BodyId,
    velocity: Vec3,
    aero: Vec3,
) -> Result<Vec3> {
    let Some(table) = &desc.surface_table else {
        return Ok(aero);
    };
    let mass = frame.setup.chassis.linear;
    let inv = f64::from(max_f32(mass.x, max_f32(mass.y, mass.z)));
    let dt = f64::from(frame.setup.dt);
    let mut force = [0.0f64; 3];
    let mut coefficient = 0.;
    let mut resistance = [0.0; crate::desc::MAX_WHEELS];
    for (i, (d, w)) in desc.wheels.iter().zip(&frame.wheels).enumerate() {
        if !w.grounded || w.suspension_force <= 0. {
            continue;
        }
        let s = table.lookup(w.material_id);
        let rolling = f64::from(w.suspension_force) * f64::from(s.rolling_resistance);
        let drag = f64::from(s.viscous_drag);

        let relative = world.try_velocity_at_point(chassis, w.contact_point)?
            - crate::patch::support_velocity(world, w, w.contact_point, frame.setup.dt)?;
        let tangent = relative - w.contact_normal * relative.dot(w.contact_normal);
        let speed = f64::from(tangent.length());
        finite(speed.is_finite())?;
        if speed > 0. {
            let k = rolling / speed + drag;
            coefficient += k;
            for (sum, component) in force.iter_mut().zip([tangent.x, tangent.y, tangent.z]) {
                *sum += k * f64::from(component);
            }
        }
        let omega = f64::from(w.angular_velocity.abs());
        if omega > 0. && (rolling > 0. || drag > 0.) {
            let radius = f64::from(d.radius);
            resistance[i] = (rolling + omega * radius * drag) * radius * dt;
        }
    }
    let mut inertia = [0.; crate::desc::MAX_WHEELS];
    for (slot, wheel) in inertia.iter_mut().zip(&desc.wheels) {
        *slot = f64::from(wheel.inertia);
    }
    for axle in &desc.differentials {
        if axle.kind == crate::DifferentialKind::Locked {
            let (l, r) = (axle.left, axle.right);
            resistance[l] += resistance[r];
            resistance[r] = resistance[l];
            inertia[l] += inertia[r];
            inertia[r] = inertia[l];
        }
    }
    for (i, w) in frame.wheels[..desc.wheels.len()].iter_mut().enumerate() {
        let omega = f64::from(w.angular_velocity.abs());
        if omega > 0. && resistance[i] > 0. {
            w.angular_velocity *= (1. - min_f64(1., resistance[i] / inertia[i] / omega)) as f32;
        }
    }
    if coefficient == 0. || inv == 0. {
        return Ok(aero);
    }
    // Bound the aggregate damping by the remaining stopping impulse, even
    // when individual contacts have different velocities or normals.
    let mut available = 1. / (inv * dt);
    if aero != Vec3::ZERO {
        available -= f64::from(aero.length()) / f64::from(velocity.length());
    }
    if available <= 0. {
        return Ok(aero);
    }
    let scale = min_f64(1., available * 0.999999 / coefficient);
    let [x, y, z] = force.map(|f| (f * scale) as f32);
    let drag = aero - Vec3::new(x, y, z);
    finite(drag.length_squared().is_finite())?;
    Ok(drag)
}
