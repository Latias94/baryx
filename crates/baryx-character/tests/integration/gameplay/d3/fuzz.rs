#![forbid(unsafe_code)]
use super::*;

type V = Vec3;
type Player = CharacterVirtual3d;
type Settings = CharacterSettings3d;
type World = World3d;
type Body = BodyDesc3d;
type Snapshot = World3dSnapshot;
type ShapeDesc = ShapeDesc3d;
type Commands = CommandBuffer3d;
type Rotation = Quat;
fn slope() -> Rotation {
    Quat::from_axis_angle(V::Z, 1.1)
}

fn half(x: f32, y: f32) -> V {
    V::new(x, y, 1.)
}

fn bits(v: V) -> [u32; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

fn sync(w: &mut World) {
    w.sync_queries().unwrap();
}

fn flush(w: &mut World, c: &mut Commands) {
    w.apply_batch_ordered(std::slice::from_mut(c)).unwrap();
}

fn step(w: &mut World) {
    w.step(DT).unwrap();
}

fn restore(w: &mut World, s: &Snapshot) {
    w.restore_snapshot(s).unwrap();
}

fn digest(w: &World) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

include!("../sequence.rs");
