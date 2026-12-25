//! Feed world-space debug primitives to render.py. One header begins each sampled frame.
#![forbid(unsafe_code)]
use baryx_2d as d2;
use baryx_3d::prelude::*;
use baryx_character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
use baryx_ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use baryx_softbody::{LraDistanceMode, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
use baryx_vehicle::{
    DifferentialDesc, DifferentialKind, Gear, SteeringSettings, VehicleController3d, VehicleDesc3d,
    VehicleInput, WheelDesc3d,
};
use baryx_vhacd::{FillMode, VhacdParams, decompose_mesh};
use std::io::{self, Write};

mod scenes;

const DT: f32 = 1.0 / 60.0;

// Curated showcase palette inks (packed RGBA).
const INK_EDGE: u32 = 0x344c68ff;
const INK_GREY: u32 = 0xa3b9d3ff;
const INK_WHITE: u32 = 0xf1f5f9ff;
const INK_CYAN: u32 = 0x39dbffff;
const INK_MINT: u32 = 0x45efb5ff;
const INK_GOLD: u32 = 0xffc55cff;
const INK_RED: u32 = 0xff796eff;
const INK_CONTACT: u32 = 0xff4660ff;

// Core debug-draw default color constants for semantic remapping.
const CORE_STATIC: u32 = 0x90a4aeff;
const CORE_KINEMATIC: u32 = 0xc792eaff;
const CORE_JOINT: u32 = 0x78ee88ff;
const CORE_CONTACT: u32 = 0xff4660ff;
const CORE_SHAPE_CIRCLE: u32 = 0x4fc3f7ff;
const CORE_SHAPE_BOX: u32 = 0x81c784ff;
const CORE_SHAPE_CAPSULE: u32 = 0xba68c8ff;

type Result<T = ()> = std::result::Result<T, PhysicsError>;

struct Frame<'a>(&'a mut dyn Write);

impl Frame<'_> {
    fn begin(&mut self, tick: usize, count: usize, status: &str) {
        writeln!(self.0, "frame {tick} {count} {status}").unwrap();
    }
    fn tri_ds(&mut self, a: Vec3, b: Vec3, c: Vec3, color: u32) {
        writeln!(
            self.0,
            "tri_ds {color:x} {} {} {} {} {} {} {} {} {}",
            a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z
        )
        .unwrap();
    }
}

fn flags() -> DebugDrawFlags {
    DebugDrawFlags {
        bodies: true,
        contacts: true,
        shape_mode: DebugShapeMode::Solid,
        ..Default::default()
    }
}

impl DebugDraw3d for Frame<'_> {
    fn line(&mut self, a: Vec3, b: Vec3, c: u32) {
        writeln!(
            self.0,
            "line {c:x} {} {} {} {} {} {}",
            a.x, a.y, a.z, b.x, b.y, b.z
        )
        .unwrap();
    }
    fn point(&mut self, p: Vec3, _: f32, c: u32) {
        writeln!(self.0, "point {c:x} {} {} {}", p.x, p.y, p.z).unwrap();
    }
    fn triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, color: u32) {
        writeln!(
            self.0,
            "tri {color:x} {} {} {} {} {} {} {} {} {}",
            a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z
        )
        .unwrap();
    }
}

impl d2::DebugDraw2d for Frame<'_> {
    fn line(&mut self, a: d2::Vec2, b: d2::Vec2, c: u32) {
        DebugDraw3d::line(self, Vec3::new(a.x, a.y, 0.0), Vec3::new(b.x, b.y, 0.0), c);
    }
    fn point(&mut self, p: d2::Vec2, size: f32, c: u32) {
        DebugDraw3d::point(self, Vec3::new(p.x, p.y, 0.0), size, c);
    }
    fn triangle(&mut self, a: d2::Vec2, b: d2::Vec2, c: d2::Vec2, color: u32) {
        DebugDraw3d::triangle(
            self,
            Vec3::new(a.x, a.y, 0.0),
            Vec3::new(b.x, b.y, 0.0),
            Vec3::new(c.x, c.y, 0.0),
            color,
        );
    }
}

fn block(w: &mut World3d, body: BodyDesc3d, half: Vec3) -> Result<BodyId> {
    let id = w.create_body(body)?;
    w.attach_shape(id, ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half)?)))?;
    Ok(id)
}

fn main() -> Result {
    let mut stream = io::BufWriter::new(io::stdout().lock());
    let frame = &mut Frame(&mut stream);
    match std::env::args().nth(1).as_deref() {
        Some("pyramid-3d") => scenes::pyramid(frame),
        Some("tumbler-2d") => scenes::tumbler(frame),
        Some("character-stairs") => scenes::stairs(frame),
        Some("ragdoll-active") => scenes::ragdoll(frame),
        Some("rollback-replay") => scenes::rollback(frame),
        Some("large-world-f64") => scenes::precision(frame),
        Some("vehicle-3d") => scenes::vehicle(frame),
        Some("joints-bridge") => scenes::joints_bridge(frame),
        Some("softbody-cloth") => scenes::softbody_cloth(frame),
        Some("buoyancy-raft") => scenes::buoyancy_raft(frame),
        Some("breakable-bridge") => scenes::breakable_bridge(frame),
        Some("voxel-vhacd") => scenes::voxel_vhacd(frame),
        _ => Err(PhysicsError::InvalidParameter),
    }
}
