use crate::{
    Result, VehicleController3d, WheelDesc3d, WheelState3d, desc::MAX_WHEELS, patch::shape_material,
};
use baryx_3d::{World3dCore, WorldPos3};
use baryx_core::events::ContactEventKind;
use baryx_foundation::math::max_f32;

/// Per-step audio, camera and haptic cues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VehicleFeedbackKind3d {
    /// First grounded sample.
    WheelTouchdown,
    /// First airborne sample after contact.
    WheelLiftOff,
    /// First sample at the compression stop.
    SuspensionBottomOut,
    /// Strongest chassis hit from the world's hit event stream.
    ChassisImpact,
    /// Two or more consecutive samples above the slip threshold.
    SustainedSlip,
}
/// Feedback in wheel order followed by the strongest chassis impact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleFeedbackEvent3d {
    /// Event type.
    pub kind: VehicleFeedbackKind3d,
    /// Descriptor index for wheel events.
    pub wheel: Option<u8>,
    /// Suspension force (N), unit lift-off cue, stop or chassis impulse (N s), or slip magnitude.
    pub intensity: f32,
    /// Road or opposing shape material.
    pub material_id: u32,
    /// Application effect selector.
    pub effect_id: u32,
}
/// Fixed storage for all wheel transitions and one impact per tick.
#[derive(Clone, Debug)]
pub struct VehicleFeedback3d {
    events: [VehicleFeedbackEvent3d; MAX_WHEELS * 3 + 1],
    len: usize,
}
impl VehicleFeedback3d {
    /// Read all events from this sample.
    pub fn events(&self) -> &[VehicleFeedbackEvent3d] {
        &self.events[..self.len]
    }
    fn push(&mut self, event: VehicleFeedbackEvent3d) {
        if let Some(dst) = self.events.get_mut(self.len) {
            *dst = event;
            self.len += 1;
        }
    }
}
fn slip<P>(w: &WheelState3d<P>) -> f32 {
    max_f32(w.longitudinal_slip.abs(), w.lateral_slip.abs())
}
pub(crate) fn slipping<P>(w: &WheelState3d<P>) -> bool {
    w.grounded && slip(w) >= 0.2
}
pub(crate) fn bottomed<P>(w: &WheelState3d<P>, d: WheelDesc3d) -> bool {
    w.grounded && (w.bump_impulse > 0. || w.suspension_length <= d.suspension.min_length)
}
impl<P: WorldPos3 + 'static> VehicleController3d<P> {
    /// Sample after stepping the world, including externally scheduled steps.
    /// Repeated reads are idempotent. History lives in the world-owned constraint.
    pub fn feedback_events(&self, world: &World3dCore<P>) -> Result<VehicleFeedback3d> {
        use VehicleFeedbackKind3d::*;
        let mut out = VehicleFeedback3d {
            events: [VehicleFeedbackEvent3d {
                kind: WheelLiftOff,
                wheel: None,
                intensity: 0.,
                material_id: 0,
                effect_id: 0,
            }; MAX_WHEELS * 3 + 1],
            len: 0,
        };
        let frame = self.core.live_frame(world)?;
        if frame.prepared_tick.is_none() {
            return Ok(out);
        }
        for (i, (&d, w)) in self
            .descriptor()
            .wheels
            .iter()
            .zip(&frame.wheels)
            .enumerate()
        {
            let mut emit = |kind, intensity| {
                out.push(VehicleFeedbackEvent3d {
                    kind,
                    wheel: Some(i as u8),
                    intensity,
                    material_id: w.material_id,
                    effect_id: w.effect_id,
                })
            };
            if w.grounded && !w.was_grounded {
                emit(WheelTouchdown, w.suspension_force);
            }
            if !w.grounded && w.was_grounded {
                emit(WheelLiftOff, 1.);
            }
            if bottomed(w, d) && !w.was_bottomed {
                emit(SuspensionBottomOut, w.bump_impulse);
            }
            if slipping(w) && w.was_slipping {
                emit(SustainedSlip, slip(w));
            }
        }
        let mut strongest = 0.;
        let mut other = None;
        for event in &world.events().contacts {
            if let ContactEventKind::Hit { normal_impulse, .. } = event.kind
                && normal_impulse > strongest
            {
                if event.body_a == self.chassis() {
                    other = Some(event.shape_b);
                } else if event.body_b == self.chassis() {
                    other = Some(event.shape_a);
                } else {
                    continue;
                }
                strongest = normal_impulse;
            }
        }
        if let Some(shape) = other {
            let material_id = shape_material(world, shape, 0);
            let effect_id = self
                .descriptor()
                .surface_table
                .as_ref()
                .map_or(0, |s| s.lookup(material_id).effect_id);
            out.push(VehicleFeedbackEvent3d {
                kind: ChassisImpact,
                wheel: None,
                intensity: strongest,
                material_id,
                effect_id,
            });
        }
        Ok(out)
    }
}
