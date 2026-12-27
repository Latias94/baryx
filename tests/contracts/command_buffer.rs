#![forbid(unsafe_code)]
use crate::DT;
use baryx::d2::{BodyDesc2d, Box2d, JointDesc2d, Shape2d, ShapeDesc2d, World2d, World2dSnapshot};
use baryx::d3::{
    BodyDesc3d, BodyId, BodyWrite3d, Box3d, CommandBuffer3d, DigestMode, JointDesc3d, JointFrame3d,
    JointId, PhysicsError, ResidentThreadPool, Shape3d, ShapeDesc3d, ShapeId, StepEvents,
    TaskScheduler, World3dCore, WorldPos3,
};
use baryx::math::{Quat, Rot2, Transform2, Vec2, Vec3};

const SLOTS: usize = 8;
const COUNTS: [usize; 4] = [1, 2, 4, 8];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
}

// Eight stable logical streams, distributed over different numbers of OS threads.
fn produce<T: Send>(
    threads: usize,
    tick: usize,
    build: impl Fn(usize, SplitMix64) -> T + Sync,
) -> Vec<T> {
    let mut slots = Vec::with_capacity(SLOTS);
    let gate = std::sync::Barrier::new(threads);
    std::thread::scope(|scope| {
        let build = &build;
        let gate = &gate;
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    gate.wait();
                    (t..SLOTS)
                        .step_by(threads)
                        .map(|slot| {
                            let seed = (tick * SLOTS + slot) as u64;
                            (slot, build(slot, SplitMix64(seed)))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            slots.extend(h.join().unwrap());
        }
    });
    slots.sort_unstable_by_key(|&(slot, _)| slot);
    slots.into_iter().map(|(_, buffer)| buffer).collect()
}

#[derive(Clone, Copy)]
struct Live {
    body: BodyId,
    sensor: ShapeId,
    joint: JointId,
}
type Frame = ([u8; 32], StepEvents);
fn same(a: &Frame, b: &Frame, context: (usize, usize, usize)) {
    assert_eq!(a.0, b.0, "(producers, workers, tick) = {context:?}");
    assert_eq!(a.1.contacts, b.1.contacts, "{context:?}");
    assert_eq!(a.1.sensors, b.1.sensors, "{context:?}");
    assert_eq!(a.1.quarantined, b.1.quarantined, "{context:?}");
}

fn matrix(run: impl Fn(usize, &ResidentThreadPool) -> Vec<Frame>) {
    let mut reference = None;
    for workers in COUNTS {
        let pool = ResidentThreadPool::new(workers);
        assert_eq!(pool.worker_count(), workers);
        for producers in COUNTS {
            let trace = run(producers, &pool);
            assert!(trace.iter().any(|(_, e)| !e.contacts.is_empty()));
            assert!(trace.iter().any(|(_, e)| !e.sensors.is_empty()));
            assert!(trace.iter().all(|(_, e)| e.quarantined.is_empty()));
            let expected = reference.get_or_insert_with(|| trace.clone());
            for (tick, frame) in trace.iter().enumerate() {
                same(&expected[tick], frame, (producers, workers, tick));
            }
        }
    }
}

// 2D exposes individual mutations only. The test batch stores operands and
// leaves validation and state changes to the public World2d methods.
struct CommandBuffer2d {
    create: BodyDesc2d,
    pose: Transform2,
    velocity: Vec2,
    force: Vec2,
    impulse: Vec2,
    invalid: bool,
    retire: Option<Live>,
}

fn shape2(half: Vec2) -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(half).unwrap()))
}

#[test]
fn ordered_2d() {
    matrix(|threads, pool| {
        let mut w = World2d::new();
        let ground = w
            .create_body(BodyDesc2d::static_at(-Vec2::Y * 0.5))
            .unwrap();
        w.attach_shape(ground, shape2(Vec2::new(20., 0.5))).unwrap();
        let peers: [BodyId; SLOTS] = std::array::from_fn(|i| {
            let id = w
                .create_body(BodyDesc2d::dynamic_at(Vec2::new(i as f32 * 2., 1.24)))
                .unwrap();
            w.attach_shape(id, shape2(Vec2::splat(0.2))).unwrap();
            id
        });
        let mut snapshot = World2dSnapshot::default();
        let mut live = [None; SLOTS];
        let mut saved = live;
        let mut trace = Vec::new();
        for (index, tick) in [0, 1, 2, 3, 2, 3].into_iter().enumerate() {
            if index == 2 {
                w.capture_snapshot(&mut snapshot);
                saved = live;
            }
            if index == 4 {
                w.restore_snapshot(&snapshot).unwrap();
                live = saved;
            }
            let buffers = produce(threads, tick, |slot, mut rng| {
                let pos = Vec2::new(slot as f32 * 2., 0.24);
                CommandBuffer2d {
                    create: BodyDesc2d::dynamic_at(pos),
                    pose: Transform2 {
                        p: pos,
                        q: Rot2::from_radians(rng.unit() * 0.05),
                    },
                    velocity: -Vec2::Y * rng.unit(),
                    force: Vec2::X * rng.unit(),
                    impulse: Vec2::X * (rng.unit() - 0.5) * 0.1,
                    invalid: rng.next() & 1 == 0,
                    retire: live[slot],
                }
            });
            for (i, b) in buffers.into_iter().enumerate() {
                if let Some(old) = b.retire {
                    w.destroy_joint(old.joint).unwrap();
                    w.detach_shape(old.sensor).unwrap();
                    w.destroy_body(old.body).unwrap();
                }
                let id = w.create_body(b.create).unwrap();
                w.attach_shape(id, shape2(Vec2::splat(0.25))).unwrap();
                let mut sensor = shape2(Vec2::splat(0.35));
                sensor.is_sensor = true;
                let sensor = w.attach_shape(id, sensor).unwrap();
                w.set_body_transform(id, b.pose).unwrap();
                w.set_body_velocity(id, b.velocity, 0.).unwrap();
                w.apply_force(id, b.force).unwrap();
                w.apply_impulse(peers[i], b.impulse).unwrap();
                let joint = w
                    .create_joint(JointDesc2d::distance(
                        id,
                        peers[i],
                        Vec2::ZERO,
                        Vec2::ZERO,
                        1.,
                    ))
                    .unwrap();
                live[i] = Some(Live {
                    body: id,
                    sensor,
                    joint,
                });
                if let Some(old) = b.retire {
                    let before = w.canonical_digest(DigestMode::ExactInternal).unwrap();
                    if b.invalid {
                        assert_eq!(
                            w.apply_impulse(old.body, b.impulse),
                            Err(PhysicsError::InvalidHandle)
                        );
                    } else {
                        assert_eq!(
                            w.apply_force(id, Vec2::splat(f32::NAN)),
                            Err(PhysicsError::NonFinite)
                        );
                    }
                    assert_eq!(
                        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
                        before
                    );
                }
            }
            w.step_with_scheduler(DT, pool).unwrap();
            let frame = (
                w.canonical_digest(DigestMode::ExactInternal).unwrap(),
                w.events().clone(),
            );
            if index >= 4 {
                same(&trace[tick], &frame, (threads, pool.worker_count(), tick));
            } else {
                trace.push(frame);
            }
        }
        trace
    });
}

fn shape3(half: Vec3) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(half).unwrap()))
}

fn run3<P: WorldPos3>(threads: usize, pool: &ResidentThreadPool) -> Vec<Frame> {
    let mut w = World3dCore::<P>::new();
    let origin = P::default();
    let ground = w
        .create_body(BodyDesc3d::static_at(origin.add_f32(-Vec3::Y * 0.5)))
        .unwrap();
    w.attach_shape(ground, shape3(Vec3::new(20., 0.5, 1.)))
        .unwrap();
    let peers: [BodyId; SLOTS] = std::array::from_fn(|i| {
        let id = w
            .create_body(BodyDesc3d::dynamic_at(origin.add_f32(Vec3::new(
                i as f32 * 2.,
                1.24,
                0.,
            ))))
            .unwrap();
        w.attach_shape(id, shape3(Vec3::splat(0.2))).unwrap();
        id
    });
    let mut snapshot = Default::default();
    let mut live: [Option<Live>; SLOTS] = [None; SLOTS];
    let mut saved = live;
    let mut trace = Vec::new();
    for (index, tick) in [0, 1, 2, 3, 2, 3].into_iter().enumerate() {
        if index == 2 {
            w.capture_snapshot(&mut snapshot);
            saved = live;
        }
        if index == 4 {
            w.restore_snapshot(&snapshot).unwrap();
            live = saved;
        }
        let batches = produce(threads, tick, |slot, mut rng| {
            let p = origin.add_f32(Vec3::new(slot as f32 * 2., 0.24, 0.));
            let mut buffer = CommandBuffer3d::new(tick as u64, 0, slot as u64);
            let body = buffer.create_body(BodyDesc3d::dynamic_at(p));
            buffer.push(
                body,
                BodyWrite3d::Pose(p, Quat::from_axis_angle(Vec3::Z, rng.unit() * 0.05)),
            );
            buffer.push(
                body,
                BodyWrite3d::Velocity(-Vec3::Y * rng.unit(), Vec3::ZERO),
            );
            buffer.push(peers[slot], BodyWrite3d::Force(Vec3::X * rng.unit()));
            buffer.push(
                peers[slot],
                BodyWrite3d::Impulse(Vec3::X * (rng.unit() - 0.5) * 0.1),
            );
            let retire = live[slot].map(|old| {
                let mut bad = CommandBuffer3d::<P>::new(tick as u64, 1, slot as u64);
                bad.push(peers[slot], BodyWrite3d::Impulse(Vec3::X));
                let error = if rng.next() & 1 == 0 {
                    bad.push(old.body, BodyWrite3d::Wake);
                    PhysicsError::InvalidHandle
                } else {
                    bad.push(peers[slot], BodyWrite3d::Force(Vec3::splat(f32::NAN)));
                    PhysicsError::NonFinite
                };
                (old, bad, error)
            });
            (buffer, (body, retire))
        });
        // Structural operations are host-side. Native batches cover deferred
        // creation and writes. Submit invalid batches separately to test atomicity.
        let (mut buffers, mut ops): (Vec<_>, Vec<_>) = batches.into_iter().unzip();
        for (_, retire) in &ops {
            if let Some((old, _, _)) = retire {
                w.destroy_joint(old.joint).unwrap();
                w.detach_shape(old.sensor).unwrap();
                w.destroy_body(old.body).unwrap();
            }
        }
        w.apply_batch_ordered(&mut buffers).unwrap();
        for (i, (body, retire)) in ops.iter_mut().enumerate() {
            let id = buffers[i].resolve(*body).unwrap();
            w.attach_shape(id, shape3(Vec3::splat(0.25))).unwrap();
            let mut sensor = shape3(Vec3::splat(0.35));
            sensor.is_sensor = true;
            let sensor = w.attach_shape(id, sensor).unwrap();
            let joint = w
                .create_joint(JointDesc3d::distance(
                    id,
                    peers[i],
                    JointFrame3d::default(),
                    1.,
                    1.,
                ))
                .unwrap();
            live[i] = Some(Live {
                body: id,
                sensor,
                joint,
            });
            if let Some((_, bad, error)) = retire {
                let before = w.state_digest(DigestMode::ExactInternal).unwrap();
                assert_eq!(
                    w.apply_batch_ordered(std::slice::from_mut(bad)),
                    Err(*error)
                );
                assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
            }
        }
        w.step_with_scheduler(DT, pool).unwrap();
        let frame = (
            w.state_digest(DigestMode::ExactInternal).unwrap(),
            w.events().clone(),
        );
        if index >= 4 {
            same(&trace[tick], &frame, (threads, pool.worker_count(), tick));
        } else {
            trace.push(frame);
        }
    }
    trace
}

#[test]
fn ordered_3d() {
    matrix(run3::<Vec3>);
}

#[cfg(feature = "f64-world")]
#[test]
fn ordered_3d_f64() {
    matrix(run3::<baryx::math::DVec3>);
}
