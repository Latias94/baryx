//! Zero-allocation debug draw helpers for wheeled, motorcycle, and tracked vehicles.

use crate::{MotorcycleController3d, TrackedVehicleController3d, VehicleController3d};
use baryx_3d::{DebugDraw3d, Quat, Vec3, World3dCore, WorldPos3};
use baryx_foundation::math::{abs_f32, clamp_f32, min_f32, sin_cos};
use core::f32::consts::TAU;

const AXIS_X: u32 = 0xff5555ff;
const AXIS_Y: u32 = 0x55ee77ff;
const AXIS_Z: u32 = 0x5599ffff;
const SUSPENSION_FREE: u32 = 0x78ee88ff;
const SUSPENSION_LOADED: u32 = 0xffc55cff;
const SUSPENSION_BUMP: u32 = 0xff4660ff;
const WHEEL_RIM: u32 = 0x45efb5ff;
const CONTACT_WITNESS: u32 = 0xff4660ff;
const LOAD_ARROW: u32 = 0xff7b29ff;
const TIRE_FORCE: u32 = 0xffe066ff;
const LEAN_TARGET: u32 = 0x57c4ffff;
const TRACK_BELT: u32 = 0xffb040ff;

fn draw_triad(p: Vec3, q: Quat, len: f32, sink: &mut dyn DebugDraw3d) {
    sink.point(p, 4.0, AXIS_Y);
    sink.line(p, p + q.rotate(Vec3::X * len), AXIS_X);
    sink.line(p, p + q.rotate(Vec3::Y * len), AXIS_Y);
    sink.line(p, p + q.rotate(Vec3::Z * len), AXIS_Z);
}

fn draw_arrow(from: Vec3, to: Vec3, color: u32, sink: &mut dyn DebugDraw3d) {
    sink.line(from, to, color);
    let d = to - from;
    let len = d.length();
    if len > 1e-5 {
        let dir = d * (1.0 / len);
        let side = dir
            .cross(if abs_f32(dir.x) < 0.9 {
                Vec3::X
            } else {
                Vec3::Z
            })
            .normalize_or_zero();
        let head = min_f32(len * 0.25, 0.12);
        let base = to - dir * head;
        sink.line(to, base + side * (head * 0.45), color);
        sink.line(to, base - side * (head * 0.45), color);
    }
}

fn draw_wheel_rim(center: Vec3, q: Quat, radius: f32, width: f32, sink: &mut dyn DebugDraw3d) {
    let hw = width * 0.5;
    let steps = 16usize;
    for side in [-hw, hw] {
        let mut prev = center + q.rotate(Vec3::new(radius, side, 0.0));
        for step in 1..=steps {
            let (s, c) = sin_cos(step as f32 * (TAU / steps as f32));
            let next = center + q.rotate(Vec3::new(c * radius, side, s * radius));
            sink.line(prev, next, WHEEL_RIM);
            prev = next;
        }
    }
    let x_spoke = q.rotate(Vec3::X * radius);
    let z_spoke = q.rotate(Vec3::Z * radius);
    sink.line(center - x_spoke, center + x_spoke, WHEEL_RIM);
    sink.line(center - z_spoke, center + z_spoke, WHEEL_RIM);
}

impl<P: WorldPos3 + 'static> VehicleController3d<P> {
    /// Emit chassis axes, suspension rays, wheel rims, and tire contact witnesses/loads
    /// relative to the world origin without heap allocations.
    pub fn debug_draw(&self, world: &World3dCore<P>, sink: &mut dyn DebugDraw3d) {
        self.debug_draw_relative_to(world, P::default(), sink);
    }

    /// Emit chassis axes, suspension rays, wheel rims, and tire contact witnesses/loads
    /// relative to `origin` without heap allocations.
    pub fn debug_draw_relative_to(
        &self,
        world: &World3dCore<P>,
        origin: P,
        sink: &mut dyn DebugDraw3d,
    ) {
        self.draw_wheels(world, origin, sink);
    }
}
impl<P: WorldPos3 + 'static, D: crate::controller::DriveTrainModel>
    crate::controller::Controller<P, D>
{
    fn draw_wheels(&self, world: &World3dCore<P>, origin: P, sink: &mut dyn DebugDraw3d) {
        let Some(chassis) = world.body_transform(self.chassis()) else {
            return;
        };
        let chassis_p = chassis.p.sub_to_f32(origin);
        draw_triad(chassis_p, chassis.q, 0.5, sink);

        for (i, wheel) in self.core.desc.wheels.iter().enumerate() {
            let Ok(state) = self.wheel_state(world, i) else {
                continue;
            };
            let hub_pose = self
                .wheel_transform(world, i)
                .unwrap_or(state.world_wheel_transform);
            let hub_p = hub_pose.p.sub_to_f32(origin);
            let hardpoint = chassis_p + chassis.q.rotate(wheel.mount);
            let travel = wheel.suspension.max_length - wheel.suspension.min_length;
            let susp_color = if !state.grounded {
                SUSPENSION_FREE
            } else if travel > 1e-5 && state.compression >= travel * 0.85 {
                SUSPENSION_BUMP
            } else {
                SUSPENSION_LOADED
            };
            sink.line(hardpoint, hub_p, susp_color);
            sink.point(hardpoint, 3.0, susp_color);
            draw_wheel_rim(hub_p, hub_pose.q, wheel.radius, wheel.width, sink);

            if state.grounded {
                let cp = state.contact_point.sub_to_f32(origin);
                sink.point(cp, 4.5, CONTACT_WITNESS);
                if state.suspension_force > 0.0 {
                    let len = clamp_f32(state.suspension_force * 1.0e-4, 0.08, 1.5);
                    draw_arrow(cp, cp + state.contact_normal * len, LOAD_ARROW, sink);
                }
                let fwd = chassis.q.rotate(Vec3::Z);
                let right = chassis.q.rotate(Vec3::X);
                let tire_f = fwd * state.longitudinal_force + right * state.lateral_force;
                let mag = tire_f.length();
                if mag > 1.0 {
                    let len = clamp_f32(mag * 1.0e-4, 0.05, 1.2);
                    draw_arrow(cp, cp + tire_f * (len / mag), TIRE_FORCE, sink);
                }
            }
        }
    }
}

impl<P: WorldPos3 + 'static> MotorcycleController3d<P> {
    /// Emit motorcycle chassis, suspension, wheel rims, tire contacts, and lean indicator
    /// relative to the world origin without heap allocations.
    pub fn debug_draw(&self, world: &World3dCore<P>, sink: &mut dyn DebugDraw3d) {
        self.debug_draw_relative_to(world, P::default(), sink);
    }

    /// Emit motorcycle chassis, suspension, wheel rims, tire contacts, and lean indicator
    /// relative to `origin` without heap allocations.
    pub fn debug_draw_relative_to(
        &self,
        world: &World3dCore<P>,
        origin: P,
        sink: &mut dyn DebugDraw3d,
    ) {
        self.draw_wheels(world, origin, sink);
        let Some(chassis) = world.body_transform(self.chassis()) else {
            return;
        };
        let Ok(tel) = self.telemetry(world) else {
            return;
        };
        let p = chassis.p.sub_to_f32(origin);
        let fwd = chassis.q.rotate(Vec3::Z);
        let up = chassis.q.rotate(Vec3::Y);
        let target_dir = Quat::from_axis_angle(fwd, -tel.target_lean_angle).rotate(up);
        draw_arrow(p, p + target_dir * 0.85, LEAN_TARGET, sink);
    }
}

impl<P: WorldPos3 + 'static> TrackedVehicleController3d<P> {
    /// Emit tracked chassis, roadwheel suspensions, rims, contacts, and track belt lines
    /// relative to the world origin without heap allocations.
    pub fn debug_draw(&self, world: &World3dCore<P>, sink: &mut dyn DebugDraw3d) {
        self.debug_draw_relative_to(world, P::default(), sink);
    }

    /// Emit tracked chassis, roadwheel suspensions, rims, contacts, and track belt lines
    /// relative to `origin` without heap allocations.
    pub fn debug_draw_relative_to(
        &self,
        world: &World3dCore<P>,
        origin: P,
        sink: &mut dyn DebugDraw3d,
    ) {
        self.draw_wheels(world, origin, sink);
        let Some(chassis) = world.body_transform(self.chassis()) else {
            return;
        };
        let up = chassis.q.rotate(Vec3::Y);
        let n = self.descriptor().roadwheels_per_side;
        let wheels = &self.core.desc.wheels;
        for bank_start in [0usize, n] {
            let mut prev_top: Option<Vec3> = None;
            let mut prev_bot: Option<Vec3> = None;
            let mut first_top: Option<Vec3> = None;
            let mut first_bot: Option<Vec3> = None;
            for offset in 0..n {
                let idx = bank_start + offset;
                let Some(wdesc) = wheels.get(idx) else {
                    continue;
                };
                let Ok(pose) = self.wheel_transform(world, idx) else {
                    continue;
                };
                let hub = pose.p.sub_to_f32(origin);
                let top = hub + up * wdesc.radius;
                let bot = hub - up * wdesc.radius;
                if let (Some(pt), Some(pb)) = (prev_top, prev_bot) {
                    sink.line(pt, top, TRACK_BELT);
                    sink.line(pb, bot, TRACK_BELT);
                } else {
                    first_top = Some(top);
                    first_bot = Some(bot);
                }
                prev_top = Some(top);
                prev_bot = Some(bot);
            }
            if let (Some(ft), Some(fb), Some(lt), Some(lb)) =
                (first_top, first_bot, prev_top, prev_bot)
            {
                sink.line(ft, fb, TRACK_BELT);
                sink.line(lt, lb, TRACK_BELT);
            }
        }
    }
}
