#![forbid(unsafe_code)]
use super::*;
use baryx_2d::PhysicsError;
const GRAVITY: V = G;
type V = Vec2;
type Player = CharacterVirtual2d;
type Settings = CharacterSettings2d;
type World = World2d;
type Body = BodyDesc2d;
type Snapshot = World2dSnapshot;
type ShapeDesc = ShapeDesc2d;
type Commands = baryx_2d::CommandBuffer2d;
type Rotation = Rot2;
fn slope() -> Rotation {
    Rot2::from_radians(1.1)
}

fn half(x: f32, y: f32) -> V {
    V::new(x, y)
}

fn bits(v: V) -> [u32; 2] {
    [v.x.to_bits(), v.y.to_bits()]
}

fn sync(w: &mut World) {
    w.sync_queries().unwrap();
}

fn flush(w: &mut World, c: &mut Commands) {
    w.apply_batch_ordered(std::slice::from_mut(c)).unwrap();
}

fn step(w: &mut World) {
    w.step_with_scheduler(DT, &InlineScheduler).unwrap();
}

fn restore(w: &mut World, s: &Snapshot) {
    w.restore_snapshot(s).unwrap();
}

fn digest(w: &World) -> [u8; 32] {
    w.canonical_digest(DigestMode::ExactInternal).unwrap()
}

include!("../sequence.rs");
