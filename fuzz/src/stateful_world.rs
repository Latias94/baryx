//! Byte-driven stateful API fuzzers for `World2d` and `World3d` asserting `validate_invariants()`
//! and strict Contact/Sensor Begin/End pairing after every single operation.

use std::collections::BTreeSet;
use std::sync::Arc;

use baryx_2d::{
    BodyDesc2d, BodyId, BodyType, BodyWrite2d, BuoyancySurface2d, ChainDesc2d, CommandBuffer2d,
    DigestMode, ExplosionDesc2d, JointDesc2d, JointId, JointKind2d, MutableCompoundShape2d,
    OneWaySurface2d, QueryFilter2d, ReconcilePolicy, ScaledShape2d, ShapeDesc2d, ShapeId,
    SolverConfig, WindDesc2d, World2d, World2dSnapshot,
    geom::{Box2d, Capsule2d, Circle2d, ConvexPolygon2d, Segment2d, Shape2d},
};
use baryx_3d::{
    AreaBuoyancy3d, AreaGravityMode3d, AreaWind3d, ArticulationId, ArticulationJoint,
    ArticulationTree, Base, BodyDesc3d, BodyPose3d, BodyWrite3d, Box3d, Capsule3d, CommandBuffer3d,
    ContactEventKind, ConvexHull3d, Cylinder3d, EmptyShape3d, ExplosionDesc3d, HalfSpace3d,
    HeightField3d, JointAxis3d, JointDesc3d, JointFrame3d, JointState, LinkBody,
    MutableCompoundShape3d, OffsetCenterOfMassShape3d, OneWaySurface3d, PhysicsAreaDesc3d,
    PhysicsAreaId, PhysicsAreaShape3d, PhysicsAreaState3d, PhysicsAreaSystem3d, Quat,
    QueryFilter3d, Ray3d, ScaledShape3d, Shape3d, ShapeDesc3d, Sphere3d, StepEvents,
    SwingTwistJoint3d, SymMat3, TaperedCapsule3d, TaperedCylinder3d, Transform3, TriMesh3d, Vec3,
    VoxelBoundaryHalo3d, VoxelGrid3d, World3d, World3dSnapshot, prepare_static_chunk_voxels,
};
use baryx_foundation::{
    bvh::Ray2d,
    math::{Aabb2, Aabb3, DVec3, Rot2, Transform2, Vec2},
    simd::SimdMode,
};

fn tf2_pos(p: Vec2) -> Transform2 {
    Transform2 {
        p,
        q: Rot2::IDENTITY,
    }
}

fn tf3_pos(p: Vec3) -> Transform3 {
    Transform3 {
        p,
        q: Quat::IDENTITY,
    }
}

use crate::SeedRng;
use {baryx_2d as d2, baryx_3d as d3};
#[path = "stateful_support.rs"]
mod support;

const DT: f32 = 1.0 / 60.0;

struct ByteStream<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteStream<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn signed(&mut self, scale: f32) -> f32 {
        match self.u8() {
            Some(b) => ((b as f32 / 255.0) * 2.0 - 1.0) * scale,
            None => 0.0,
        }
    }

    fn unit(&mut self) -> f32 {
        match self.u8() {
            Some(b) => b as f32 / 255.0,
            None => 0.5,
        }
    }
}

#[derive(Clone, Default)]
struct EventShadow {
    contacts: BTreeSet<(ShapeId, ShapeId)>,
    sensors: BTreeSet<(ShapeId, ShapeId)>,
}

impl EventShadow {
    fn apply(&mut self, events: &StepEvents, label: &str) {
        for e in &events.contacts {
            let key = (e.shape_a, e.shape_b);
            match e.kind {
                ContactEventKind::Begin => {
                    assert!(
                        self.contacts.insert(key),
                        "{label}: duplicate Contact Begin for {key:?}"
                    );
                }
                ContactEventKind::End => {
                    assert!(
                        self.contacts.remove(&key),
                        "{label}: unmatched Contact End for {key:?}"
                    );
                }
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => {
                    assert!(normal_impulse.is_finite() && approach_speed.is_finite());
                }
            }
        }
        for e in &events.sensors {
            let key = (e.sensor_shape, e.visitor_shape);
            if e.entered {
                assert!(
                    self.sensors.insert(key),
                    "{label}: duplicate Sensor Enter for {key:?}"
                );
            } else {
                assert!(
                    self.sensors.remove(&key),
                    "{label}: unmatched Sensor Exit for {key:?}"
                );
            }
        }
    }
}

fn make_shape_2d(tag: u8, body_type: BodyType) -> Shape2d {
    match tag % 7 {
        0 => Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.3)).unwrap()),
        1 => Shape2d::Circle(Circle2d::try_new(0.35).unwrap()),
        2 => Shape2d::Capsule(Capsule2d::try_vertical(0.25, 0.2).unwrap()),
        3 => Shape2d::Polygon(
            ConvexPolygon2d::try_from_points(
                &[
                    Vec2::new(-0.35, -0.25),
                    Vec2::new(0.4, -0.2),
                    Vec2::new(0.25, 0.35),
                    Vec2::new(-0.3, 0.3),
                ],
                0.02,
            )
            .unwrap(),
        ),
        4 => {
            let scale = if (tag & 8) != 0 {
                Vec2::new(-1.1, 0.9)
            } else {
                Vec2::new(1.2, 0.8)
            };
            let sc = ScaledShape2d::try_new(
                Shape2d::Box(Box2d::try_new(Vec2::new(0.3, 0.25)).unwrap()),
                scale,
            )
            .unwrap();
            Shape2d::Scaled(Arc::new(sc))
        }
        5 if body_type != BodyType::Dynamic => {
            Shape2d::Segment(Segment2d::try_new(Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.2)).unwrap())
        }
        _ => Shape2d::Box(Box2d::try_new(Vec2::new(0.35, 0.35)).unwrap()),
    }
}

struct History2d {
    snap: World2dSnapshot,
    bodies: Vec<BodyId>,
    dead_bodies: Vec<BodyId>,
    shapes: Vec<ShapeId>,
    joints: Vec<JointId>,
    shadow: EventShadow,
    digest: [u8; 32],
}

struct History3d {
    snap: World3dSnapshot,
    areas: PhysicsAreaState3d,
    area_ids: Vec<PhysicsAreaId>,
    bodies: Vec<BodyId>,
    dead_bodies: Vec<BodyId>,
    shapes: Vec<ShapeId>,
    voxel_shapes: Vec<ShapeId>,
    joints: Vec<JointId>,
    articulations: Vec<ArticulationId>,
    shadow: EventShadow,
    digest: [u8; 32],
}

/// Fuzz target 11: byte-driven stateful API interpreter for `World2d` asserting
/// `World2d::validate_invariants()` and strict Contact/Sensor pairing after every op.
pub fn fuzz_world2d_api_stateful(data: &[u8]) {
    let mut s = ByteStream::new(data);
    let Some(mode_byte) = s.u8() else { return };
    let mode = match mode_byte % 3 {
        0 => SimdMode::Scalar4,
        1 => SimdMode::Wide4,
        _ => SimdMode::Auto,
    };
    let mut world = World2d::try_with_config(
        Vec2::new(0.0, -9.81),
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    world.validate_invariants().unwrap();

    let mut bodies: Vec<BodyId> = Vec::new();
    let mut shapes: Vec<ShapeId> = Vec::new();
    let mut joints: Vec<JointId> = Vec::new();
    let mut dead_bodies: Vec<BodyId> = Vec::new();
    let mut shadow = EventShadow::default();
    let mut history: Vec<History2d> = Vec::new();
    let mut cmd_buf = CommandBuffer2d::new(0, 0, 1);

    // Seed one static floor so dynamic bodies interact quickly.
    let floor = world
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -1.5)))
        .unwrap();
    let floor_s = world
        .attach_shape(
            floor,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(12.0, 0.5)).unwrap())),
        )
        .unwrap();
    bodies.push(floor);
    shapes.push(floor_s);
    world.validate_invariants().unwrap();

    for step_i in 0..48 {
        let Some(op) = s.u8() else { break };
        let op_kind = if step_i % 16 == 15 { 11 } else { op % 18 };
        match op_kind {
            15 => {
                let flags = s.u8().unwrap_or(0);
                if let Some(&id) = shapes.get(usize::from(flags >> 1) % shapes.len().max(1))
                    && world.shape(id).is_some()
                {
                    world.set_shape_contact_hooks(id, flags & 1 != 0).unwrap();
                    assert_eq!(
                        world.shape(id).unwrap().enable_contact_hooks,
                        flags & 1 != 0
                    );
                }
            }
            16 => {
                let hooks = support::Hooks(s.u8().unwrap_or(0));
                world
                    .step_with_hooks(DT, &d2::InlineScheduler, &hooks)
                    .unwrap();
                shadow.apply(world.events(), "fuzz2d-hook");
            }
            17 => support::reserve!(world, s.u8().unwrap_or(0)),
            // 0..=1: Create body + shape / compound / chain.
            0 | 1 => {
                if bodies.len() < 16 {
                    let kind_b = s.u8().unwrap_or(0);
                    let pos = Vec2::new(s.signed(5.0), s.signed(3.0) + 0.5);
                    let mut desc = match kind_b % 4 {
                        0 => BodyDesc2d::static_at(pos),
                        1 => BodyDesc2d::kinematic_at(pos),
                        _ => BodyDesc2d::dynamic_at(pos),
                    };
                    if kind_b % 4 == 3 {
                        desc.start_asleep = true;
                    }
                    desc.is_bullet = (kind_b & 8) != 0;
                    desc.fixed_rotation = (kind_b & 16) != 0;
                    if let Ok(bid) = world.create_body(desc) {
                        bodies.push(bid);
                        let stag = s.u8().unwrap_or(0);
                        if stag % 9 == 7 {
                            let mut comp = MutableCompoundShape2d::new();
                            let _ = comp.add_child(
                                Shape2d::Circle(Circle2d::try_new(0.25).unwrap()),
                                tf2_pos(Vec2::new(-0.2, 0.0)),
                                1.0,
                            );
                            let _ = comp.add_child(
                                Shape2d::Box(Box2d::try_new(Vec2::new(0.2, 0.2)).unwrap()),
                                tf2_pos(Vec2::new(0.25, 0.0)),
                                1.0,
                            );
                            let _ = world.attach_mutable_compound(bid, &comp);
                        } else if stag % 9 == 8 && desc.body_type == BodyType::Static {
                            let chain = ChainDesc2d::open([
                                Vec2::new(-2.0, 0.0),
                                Vec2::new(0.0, 0.3),
                                Vec2::new(2.0, -0.1),
                            ]);
                            let _ = world.attach_chain(bid, &chain);
                        } else {
                            let mut sd = ShapeDesc2d::new(make_shape_2d(stag, desc.body_type));
                            sd.enable_contact_hooks = stag & 128 != 0;
                            sd.material_id = 1 + u16::from(stag & 1);
                            sd.is_sensor = (stag & 16) != 0;
                            if let Ok(sid) = world.attach_shape(bid, sd) {
                                if desc.body_type != BodyType::Dynamic
                                    && (stag & 16) == 0
                                    && (stag & 32) != 0
                                {
                                    let _ = world.set_one_way_surface(
                                        sid,
                                        Some(OneWaySurface2d {
                                            normal: Vec2::Y,
                                            tolerance: 0.05,
                                        }),
                                    );
                                }
                                shapes.push(sid);
                            }
                        }
                    }
                }
            }
            // 2: Attach / replace / detach shape (plus hostile dynamic segment attempt).
            2 => {
                if !bodies.is_empty() {
                    let sub = s.u8().unwrap_or(0);
                    match sub % 4 {
                        0 => {
                            let bid = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                            let bt = world.body_type(bid).unwrap_or(BodyType::Dynamic);
                            let mut sd = ShapeDesc2d::new(make_shape_2d(s.u8().unwrap_or(0), bt));
                            sd.local_transform.p = Vec2::new(s.signed(0.4), s.signed(0.4));
                            if let Ok(sid) = world.attach_shape(bid, sd) {
                                shapes.push(sid);
                            }
                        }
                        1 if !shapes.is_empty() => {
                            let idx = (s.u8().unwrap_or(0) as usize) % shapes.len();
                            let sid = shapes[idx];
                            let _ = world.replace_shape(
                                sid,
                                Shape2d::Circle(Circle2d::try_new(0.25 + s.unit() * 0.25).unwrap()),
                            );
                        }
                        2 if shapes.len() > 1 => {
                            let idx = 1 + ((s.u8().unwrap_or(0) as usize) % (shapes.len() - 1));
                            let sid = shapes[idx];
                            if world.detach_shape(sid).is_ok() {
                                shapes.swap_remove(idx);
                            }
                        }
                        _ => {
                            // Hostile: attach segment to dynamic body must fail cleanly.
                            let bid = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                            let seg =
                                Shape2d::Segment(Segment2d::try_new(Vec2::ZERO, Vec2::X).unwrap());
                            let _ = world.attach_shape(bid, ShapeDesc2d::new(seg));
                        }
                    }
                }
            }
            // 3: Destroy body (and double-destroy stale handle).
            3 => {
                if bodies.len() > 2 {
                    let idx = 1 + ((s.u8().unwrap_or(0) as usize) % (bodies.len() - 1));
                    let bid = bodies[idx];
                    if world.destroy_body(bid).is_ok() {
                        bodies.swap_remove(idx);
                        shapes.retain(|&sid| world.shape(sid).is_some());
                        dead_bodies.push(bid);
                        assert!(world.destroy_body(bid).is_err());
                    }
                } else if let Some(&stale) = dead_bodies.last() {
                    assert!(world.destroy_body(stale).is_err());
                }
            }
            // 4: Create / destroy diverse 2D joints.
            4 => {
                let sub = s.u8().unwrap_or(0);
                if sub.is_multiple_of(3) && !joints.is_empty() {
                    let idx = (s.u8().unwrap_or(0) as usize) % joints.len();
                    let jid = joints[idx];
                    if world.destroy_joint(jid).is_ok() {
                        joints.swap_remove(idx);
                    }
                } else if bodies.len() >= 2 && joints.len() < 10 {
                    let a = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    let b = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    if a != b {
                        let desc = match sub % 7 {
                            0 => JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO),
                            1 => JointDesc2d::distance(a, b, Vec2::ZERO, Vec2::ZERO, 1.0),
                            2 => JointDesc2d::prismatic(a, b, Vec2::ZERO, Vec2::ZERO, Vec2::X),
                            3 => JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO),
                            4 => JointDesc2d::wheel(a, b, Vec2::ZERO, Vec2::ZERO, Vec2::Y),
                            5 => JointDesc2d {
                                kind: JointKind2d::Motor {
                                    linear_offset: Vec2::new(0.2, 0.0),
                                    angular_offset: 0.1,
                                    max_force: 5.0,
                                    max_torque: 2.0,
                                    correction_factor: 0.3,
                                },
                                ..JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO)
                            },
                            _ => JointDesc2d::filter(a, b),
                        };
                        if let Ok(jid) = world.create_joint(desc) {
                            joints.push(jid);
                        }
                    }
                }
            }
            // 5: Body mutations (transform, velocity, type, enabled, sleep, bullet, impulse, mass override).
            5 => {
                if !bodies.is_empty() {
                    let bid = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    match s.u8().unwrap_or(0) % 9 {
                        0 => {
                            let tf = Transform2 {
                                p: Vec2::new(s.signed(5.0), s.signed(3.0)),
                                q: Rot2::from_radians(s.signed(core::f32::consts::PI)),
                            };
                            let _ = world.set_body_transform(bid, tf);
                        }
                        1 => {
                            let _ = world.set_body_velocity(
                                bid,
                                Vec2::new(s.signed(6.0), s.signed(6.0)),
                                s.signed(4.0),
                            );
                        }
                        2 => {
                            let _ = world.set_body_enabled(bid, (s.u8().unwrap_or(0) & 1) != 0);
                        }
                        3 => {
                            let _ = world.set_body_sleeping(bid, (s.u8().unwrap_or(0) & 1) != 0);
                        }
                        4 => {
                            let _ = world.set_body_bullet(bid, (s.u8().unwrap_or(0) & 1) != 0);
                        }
                        5 => {
                            let ty = match s.u8().unwrap_or(0) % 3 {
                                0 => BodyType::Dynamic,
                                1 => BodyType::Kinematic,
                                _ => BodyType::Static,
                            };
                            let _ = world.set_body_type(bid, ty);
                        }
                        6 => {
                            let _ =
                                world.apply_impulse(bid, Vec2::new(s.signed(2.0), s.signed(2.0)));
                        }
                        7 => {
                            let _ = world.set_body_mass_properties(
                                bid,
                                1.0 + s.unit() * 4.0,
                                Vec2::ZERO,
                                0.5 + s.unit() * 2.0,
                            );
                        }
                        _ => {
                            let _ = world.reconcile_body_state(
                                bid,
                                tf2_pos(Vec2::new(s.signed(4.0), s.signed(2.0))),
                                Vec2::ZERO,
                                0.0,
                                ReconcilePolicy::default(),
                            );
                        }
                    }
                }
            }
            // 6: Ignore body pair toggle.
            6 => {
                if bodies.len() >= 2 {
                    let a = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    let b = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    if a != b {
                        if world.is_body_pair_ignored(a, b) {
                            let _ = world.remove_ignored_body_pair(a, b);
                        } else {
                            let _ = world.ignore_body_pair(a, b);
                        }
                    }
                }
            }
            // 7: Shift origin (plus occasional hostile NaN shift).
            7 => {
                let b = s.u8().unwrap_or(0);
                if b == 0 {
                    assert!(world.shift_origin(Vec2::new(f32::NAN, 0.0)).is_err());
                } else {
                    let _ = world.shift_origin(Vec2::new(s.signed(8.0), s.signed(8.0)));
                }
            }
            // 8: Spatial queries.
            8 => {
                world.sync_queries().unwrap();
                let ray = Ray2d {
                    origin: Vec2::new(s.signed(6.0), s.signed(4.0)),
                    dir: Vec2::new(1.0, -0.5).normalize_or_zero(),
                    max_t: 20.0,
                };
                if let Ok(Some(hit)) = world.cast_ray(ray, QueryFilter2d::ALL) {
                    assert!(hit.t.is_finite() && hit.point.is_finite() && hit.normal.is_finite());
                    assert!(world.body_transform(hit.body_id).is_some());
                }
                let probe = Shape2d::Circle(Circle2d::try_new(0.4).unwrap());
                let mut overlap = Vec::new();
                let _ = world.overlap_shape(
                    &probe,
                    tf2_pos(Vec2::new(s.signed(3.0), s.signed(2.0))),
                    QueryFilter2d::ALL,
                    &mut overlap,
                );
                for sid in overlap {
                    assert!(world.shape(sid).is_some());
                }
                let mut aabb_hits = Vec::new();
                let _ = world.query_aabb(
                    Aabb2::new(Vec2::splat(-5.0), Vec2::splat(5.0)),
                    QueryFilter2d::ALL,
                    &mut aabb_hits,
                );
                let _ = world.cast_shape(
                    &probe,
                    tf2_pos(ray.origin),
                    ray.dir * 15.0,
                    QueryFilter2d::ALL,
                );
                let _ = world.project_point(ray.origin, 10.0, QueryFilter2d::ALL);
            }
            // 9: CommandBuffer2d + explosion / wind / buoyancy.
            9 => {
                let tick = world.step_index();
                cmd_buf.clear(tick);
                if let Some(&bid) = bodies.get((s.u8().unwrap_or(0) as usize) % bodies.len().max(1))
                {
                    cmd_buf.push(
                        bid,
                        BodyWrite2d::Force(Vec2::new(s.signed(5.0), s.signed(5.0))),
                    );
                }
                let _ = world.apply_batch_ordered(core::slice::from_mut(&mut cmd_buf));
                let _ = world.explode(ExplosionDesc2d::new(Vec2::ZERO, 4.0, 1.0, 3.0));
                if let Some(&sid) = shapes.last() {
                    let wind = WindDesc2d::new(Vec2::new(2.0, 0.0), 1.2, 0.5);
                    let _ = world.apply_wind(sid, wind);
                }
                if let Ok(buoy) = BuoyancySurface2d::try_new(Vec2::ZERO, Vec2::Y, 1000.0)
                    && let Some(&bid) = bodies.last()
                {
                    let _ = world.apply_buoyancy_impulse(bid, &buoy, DT);
                }
            }
            // 10: Snapshot capture & rollback restore.
            10 => {
                let sub = s.u8().unwrap_or(0);
                if (sub & 1) == 0 || history.is_empty() {
                    let mut snap = World2dSnapshot::default();
                    world.capture_snapshot(&mut snap);
                    let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
                    if history.len() == 3 {
                        history.remove(0);
                    }
                    history.push(History2d {
                        snap,
                        bodies: bodies.clone(),
                        dead_bodies: dead_bodies.clone(),
                        shapes: shapes.clone(),
                        joints: joints.clone(),
                        shadow: shadow.clone(),
                        digest,
                    });
                } else {
                    let pick = (sub as usize >> 1) % history.len();
                    let h = &history[pick];
                    world.restore_snapshot(&h.snap).unwrap();
                    bodies = h.bodies.clone();
                    dead_bodies = h.dead_bodies.clone();
                    shapes = h.shapes.clone();
                    joints = h.joints.clone();
                    shadow = h.shadow.clone();
                    assert_eq!(
                        world.state_digest(DigestMode::ExactInternal).unwrap(),
                        h.digest,
                        "2D fuzz snapshot restore digest mismatch"
                    );
                }
            }
            // 11: Binary encode/decode roundtrip.
            11 => {
                let expected = world.state_digest(DigestMode::ExactInternal).unwrap();
                let mut wire = Vec::new();
                world.encode_binary_state(&mut wire).unwrap();
                world.decode_binary_state(&wire).unwrap();
                assert_eq!(
                    world.state_digest(DigestMode::ExactInternal).unwrap(),
                    expected,
                    "2D fuzz binary roundtrip digest mismatch"
                );
            }
            // 12: Transactional commit or forced-rollback check.
            12 => {
                let abort = (s.u8().unwrap_or(0) & 1) != 0;
                let before = world.state_digest(DigestMode::ExactInternal).unwrap();
                let res: Result<(), baryx_2d::TransactionError<()>> =
                    world.try_sync_transaction(|w| {
                        let b = w
                            .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 4.0)))
                            .unwrap();
                        w.attach_shape(
                            b,
                            ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
                        )
                        .unwrap();
                        if abort {
                            Err(())
                        } else {
                            bodies.push(b);
                            Ok(())
                        }
                    });
                if abort {
                    assert!(res.is_err());
                    assert_eq!(
                        world.state_digest(DigestMode::ExactInternal).unwrap(),
                        before
                    );
                } else {
                    assert!(res.is_ok());
                }
            }
            // 13..=14: Step (direct, pull-model, or hostile dt).
            _ => {
                let sub = s.u8().unwrap_or(0);
                if sub == 0 {
                    assert!(world.step(f32::NAN).is_err());
                    assert!(world.step(-1.0).is_err());
                } else if (sub & 1) == 0 {
                    world.step(DT).unwrap();
                    shadow.apply(world.events(), "fuzz2d-step");
                } else {
                    let mut st = world.begin_step(DT).unwrap();
                    while st.continue_step_batched(2).unwrap() {}
                    st.finish_step().unwrap();
                    shadow.apply(world.events(), "fuzz2d-pull");
                }
            }
        }
        if let Err(err) = world.validate_invariants() {
            panic!("2D validate_invariants failed at step_i={step_i} op_kind={op_kind}: {err:?}");
        }
    }
    // Final full teardown check: destroy all bodies, step once, assert zero leaked bodies/contacts/sensors.
    for bid in bodies {
        world.destroy_body(bid).unwrap();
    }
    assert_eq!(world.body_count(), 0);
    world.validate_invariants().unwrap();
    world.step(DT).unwrap();
    shadow.apply(world.events(), "fuzz2d-teardown");
    world.validate_invariants().unwrap();
    assert!(
        shadow.contacts.is_empty(),
        "2D fuzz leaked contacts: {:?}",
        shadow.contacts
    );
    assert!(
        shadow.sensors.is_empty(),
        "2D fuzz leaked sensors: {:?}",
        shadow.sensors
    );
}

fn make_shape_3d(tag: u8, body_type: BodyType) -> Shape3d {
    match tag % 15 {
        0 => Shape3d::Sphere(Sphere3d::try_new(0.35).unwrap()),
        1 => Shape3d::Box(Box3d::try_new(Vec3::new(0.4, 0.3, 0.35)).unwrap()),
        2 => Shape3d::Capsule(Capsule3d::try_vertical(0.25, 0.2).unwrap()),
        3 => Shape3d::Cylinder(Cylinder3d::try_new(0.3, 0.25).unwrap()),
        4 => Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.25, 0.25, 0.15).unwrap()),
        5 => Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(0.3, 0.28, 0.14, 0.02).unwrap()),
        6 => {
            let hull = ConvexHull3d::try_from_points(
                &[
                    Vec3::new(-0.3, -0.3, -0.3),
                    Vec3::new(0.3, -0.3, -0.3),
                    Vec3::new(0.0, 0.35, -0.2),
                    Vec3::new(0.0, -0.2, 0.35),
                ],
                0.02,
            )
            .unwrap();
            Shape3d::ConvexHull(Arc::new(hull))
        }
        7 => {
            let scale = if (tag & 16) != 0 {
                Vec3::new(-1.1, 0.9, 1.0)
            } else {
                Vec3::new(1.2, 0.8, 1.0)
            };
            let sc = ScaledShape3d::try_new(
                Shape3d::Box(Box3d::try_new(Vec3::splat(0.3)).unwrap()),
                scale,
            )
            .unwrap();
            Shape3d::Scaled(Arc::new(sc))
        }
        8 => Shape3d::OffsetCenterOfMass(Arc::new(
            OffsetCenterOfMassShape3d::try_new(
                Arc::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap())),
                Vec3::new(0.0, -0.1, 0.0),
            )
            .unwrap(),
        )),
        9 => Shape3d::Empty(EmptyShape3d::try_new(Vec3::ZERO).unwrap()),
        10 if body_type != BodyType::Dynamic => {
            let mesh = TriMesh3d::try_new(
                vec![
                    Vec3::new(-2.0, 0.0, -2.0),
                    Vec3::new(2.0, 0.0, -2.0),
                    Vec3::new(2.0, 0.2, 2.0),
                    Vec3::new(-2.0, 0.0, 2.0),
                ],
                vec![[0, 1, 2], [0, 2, 3]],
            )
            .unwrap();
            Shape3d::TriMesh(Arc::new(mesh.with_triangle_materials(vec![1, 2]).unwrap()))
        }
        11 if body_type != BodyType::Dynamic => {
            let hf = HeightField3d::try_new(
                3,
                3,
                Vec3::new(1.0, 1.0, 1.0),
                vec![0.0, 0.1, 0.0, 0.1, 0.2, 0.1, 0.0, 0.1, 0.0],
                None,
                None,
            )
            .unwrap();
            Shape3d::HeightField(Arc::new(hf))
        }
        12 if body_type != BodyType::Dynamic => {
            let occ = if (tag & 16) != 0 {
                vec![0u8; 1]
            } else {
                vec![0x0Fu8]
            };
            let vg = VoxelGrid3d::try_new([2, 2, 2], Vec3::splat(0.5), occ, None).unwrap();
            Shape3d::Voxels(Arc::new(vg))
        }
        13 if body_type != BodyType::Dynamic => {
            Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, -3.0).unwrap())
        }
        _ => Shape3d::Box(Box3d::try_new(Vec3::new(0.35, 0.35, 0.35)).unwrap()),
    }
}

/// Fuzz target 12: byte-driven stateful API interpreter for `World3d` (including articulations,
/// areas, streaming voxel chunks, all 14 shapes, compounds, joints, transactions, snapshots,
/// binary roundtrips) asserting `World3d::validate_invariants()` after every single op.
pub fn fuzz_world3d_api_stateful(data: &[u8]) {
    let mut s = ByteStream::new(data);
    let Some(mode_byte) = s.u8() else { return };
    let mode = match mode_byte % 3 {
        0 => SimdMode::Scalar4,
        1 => SimdMode::Wide4,
        _ => SimdMode::Auto,
    };
    let mut world = World3d::try_with_config(
        Vec3::new(0.0, -9.81, 0.0),
        SolverConfig {
            simd_mode: mode,
            ..Default::default()
        },
    )
    .unwrap();
    world.validate_invariants().unwrap();

    let mut bodies: Vec<BodyId> = Vec::new();
    let mut shapes: Vec<ShapeId> = Vec::new();
    let mut voxel_shapes: Vec<ShapeId> = Vec::new();
    let mut joints: Vec<JointId> = Vec::new();
    let mut articulations: Vec<ArticulationId> = Vec::new();
    let mut dead_bodies: Vec<BodyId> = Vec::new();
    let mut areas = PhysicsAreaSystem3d::new();
    let mut area_ids = Vec::new();
    let mut chunk_rev = 1u64;
    let mut shadow = EventShadow::default();
    let mut history: Vec<History3d> = Vec::new();
    let mut cmd_buf = CommandBuffer3d::new(0, 0, 1);

    let floor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -1.5, 0.0)))
        .unwrap();
    let floor_s = world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(12.0, 0.5, 12.0)).unwrap(),
            )),
        )
        .unwrap();
    bodies.push(floor);
    shapes.push(floor_s);
    world.validate_invariants().unwrap();

    for step_i in 0..44 {
        let Some(op) = s.u8() else { break };
        let op_kind = if step_i % 16 == 15 { 12 } else { op % 20 };
        match op_kind {
            16 => {
                let flags = s.u8().unwrap_or(0);
                if let Some(&id) = shapes.get(usize::from(flags >> 1) % shapes.len().max(1))
                    && world.shape(id).is_some()
                {
                    world.set_shape_contact_hooks(id, flags & 1 != 0).unwrap();
                    assert_eq!(
                        world.shape(id).unwrap().enable_contact_hooks,
                        flags & 1 != 0
                    );
                }
            }
            17 => {
                let hooks = support::Hooks(s.u8().unwrap_or(0));
                world
                    .step_with_hooks(DT, &d2::InlineScheduler, &hooks)
                    .unwrap();
                shadow.apply(world.events(), "fuzz3d-hook");
            }
            18 => support::reserve!(world, s.u8().unwrap_or(0)),
            19 => support::edit_material(&mut world, s.u8().unwrap_or(0)),
            // 0..=1: Create body + diverse 3D shape or compound.
            0 | 1 => {
                if bodies.len() < 14 {
                    let kind_b = s.u8().unwrap_or(0);
                    let pos = Vec3::new(s.signed(5.0), s.signed(3.0) + 0.5, s.signed(5.0));
                    let mut desc = match kind_b % 4 {
                        0 => BodyDesc3d::static_at(pos),
                        1 => BodyDesc3d::kinematic_at(pos),
                        _ => BodyDesc3d::dynamic_at(pos),
                    };
                    if kind_b % 4 == 3 {
                        desc.start_asleep = true;
                    }
                    desc.is_bullet = (kind_b & 8) != 0;
                    desc.fixed_rotation = (kind_b & 16) != 0;
                    if let Ok(bid) = world.create_body(desc) {
                        bodies.push(bid);
                        let stag = s.u8().unwrap_or(0);
                        if stag % 16 == 15 {
                            let mut comp = MutableCompoundShape3d::new();
                            let _ = comp.add_child(
                                Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()),
                                tf3_pos(Vec3::new(-0.25, 0.0, 0.0)),
                                1.0,
                            );
                            let _ = comp.add_child(
                                Shape3d::Box(Box3d::try_new(Vec3::splat(0.2)).unwrap()),
                                tf3_pos(Vec3::new(0.25, 0.0, 0.0)),
                                1.0,
                            );
                            let _ = world.attach_mutable_compound(bid, &comp);
                        } else {
                            let shape = make_shape_3d(stag, desc.body_type);
                            let is_vox = matches!(shape, Shape3d::Voxels(_));
                            let is_empty_or_plane =
                                matches!(shape.baked(), Shape3d::Empty(_) | Shape3d::HalfSpace(_));
                            let mut sd = ShapeDesc3d::new(shape);
                            sd.enable_contact_hooks = stag & 128 != 0;
                            sd.material_id = 1 + u16::from(stag & 1);
                            sd.is_sensor = (stag & 32) != 0 && !is_vox;
                            if let Ok(sid) = world.attach_shape(bid, sd) {
                                if desc.body_type != BodyType::Dynamic
                                    && (stag & 32) == 0
                                    && (stag & 64) != 0
                                    && !is_empty_or_plane
                                {
                                    let _ = world.set_one_way_surface(
                                        sid,
                                        Some(OneWaySurface3d { normal: Vec3::Y }),
                                    );
                                }
                                shapes.push(sid);
                                if is_vox {
                                    voxel_shapes.push(sid);
                                }
                            }
                        }
                    }
                }
            }
            // 2: Attach / replace / detach shape / live voxel edit / hostile dynamic concave.
            2 => {
                let sub = s.u8().unwrap_or(0);
                match sub % 5 {
                    0 if !bodies.is_empty() => {
                        let bid = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                        let bt = world.body_type(bid).unwrap_or(BodyType::Dynamic);
                        let mut sd = ShapeDesc3d::new(make_shape_3d(s.u8().unwrap_or(0), bt));
                        sd.local_transform.p =
                            Vec3::new(s.signed(0.3), s.signed(0.3), s.signed(0.3));
                        if let Ok(sid) = world.attach_shape(bid, sd) {
                            shapes.push(sid);
                        }
                    }
                    1 if !shapes.is_empty() => {
                        let idx = (s.u8().unwrap_or(0) as usize) % shapes.len();
                        let sid = shapes[idx];
                        let _ = world.replace_shape(
                            sid,
                            Shape3d::Sphere(Sphere3d::try_new(0.25 + s.unit() * 0.25).unwrap()),
                        );
                    }
                    2 if shapes.len() > 1 => {
                        let idx = 1 + ((s.u8().unwrap_or(0) as usize) % (shapes.len() - 1));
                        let sid = shapes[idx];
                        if world.detach_shape(sid).is_ok() {
                            shapes.swap_remove(idx);
                            voxel_shapes.retain(|&v| v != sid);
                        }
                    }
                    3 if !voxel_shapes.is_empty() => {
                        let sid = voxel_shapes[(s.u8().unwrap_or(0) as usize) % voxel_shapes.len()];
                        let flip = (s.u8().unwrap_or(0) & 1) != 0;
                        let halo = VoxelBoundaryHalo3d::try_empty([2, 2, 2]).ok();
                        let _ = world.modify_voxel_cells_with_halo(
                            sid,
                            &[([0, 0, 0], flip), ([1, 1, 1], !flip)],
                            halo,
                        );
                    }
                    _ if !bodies.is_empty() => {
                        // Hostile: attach TriMesh to potentially dynamic body -> must stay valid.
                        let bid = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                        let tri = make_shape_3d(10, BodyType::Static);
                        let _ = world.attach_shape(bid, ShapeDesc3d::new(tri));
                    }
                    _ => {}
                }
            }
            // 3: Destroy body + double-destroy stale handle check.
            3 => {
                if bodies.len() > 2 {
                    let idx = 1 + ((s.u8().unwrap_or(0) as usize) % (bodies.len() - 1));
                    let bid = bodies[idx];
                    if world.destroy_body(bid).is_ok() {
                        bodies.swap_remove(idx);
                        shapes.retain(|&sid| world.shape(sid).is_some());
                        voxel_shapes.retain(|&sid| world.shape(sid).is_some());
                        dead_bodies.push(bid);
                        assert!(world.destroy_body(bid).is_err());
                    }
                } else if let Some(&stale) = dead_bodies.last() {
                    assert!(world.destroy_body(stale).is_err());
                }
            }
            // 4: Create / destroy diverse 3D joints.
            4 => {
                let sub = s.u8().unwrap_or(0);
                if sub.is_multiple_of(3) && !joints.is_empty() {
                    let idx = (s.u8().unwrap_or(0) as usize) % joints.len();
                    let jid = joints[idx];
                    if world.destroy_joint(jid).is_ok() {
                        joints.swap_remove(idx);
                    }
                } else if bodies.len() >= 2 && joints.len() < 10 {
                    let a = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    let b = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    if a != b {
                        let desc = match sub % 11 {
                            0 => JointDesc3d::revolute(a, b, JointFrame3d::default(), None, None),
                            1 => JointDesc3d::spherical(a, b, JointFrame3d::default()),
                            2 => JointDesc3d::prismatic(a, b, JointFrame3d::default(), None, None),
                            3 => JointDesc3d::distance(a, b, JointFrame3d::default(), 0.5, 2.0),
                            4 => JointDesc3d::fixed(a, b, JointFrame3d::default())
                                .with_break_force(1000.0),
                            5 => JointDesc3d::swing_twist(
                                a,
                                b,
                                JointFrame3d::default(),
                                SwingTwistJoint3d::new(0.8, 0.6, -0.5, 0.5),
                            ),
                            6 => JointDesc3d::gear(a, b, Vec3::X, Vec3::X, -0.5),
                            7 => JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 0.5),
                            8 => JointDesc3d::motor(
                                a,
                                b,
                                JointFrame3d::default(),
                                Vec3::new(0.2, 0.0, 0.0),
                                Vec3::ZERO,
                                8.0,
                                4.0,
                            ),
                            9 => JointDesc3d::generic_6dof(
                                a,
                                b,
                                JointFrame3d::default(),
                                [
                                    JointAxis3d::Locked,
                                    JointAxis3d::Locked,
                                    JointAxis3d::Free,
                                    JointAxis3d::Free,
                                    JointAxis3d::Free,
                                    JointAxis3d::Free,
                                ],
                            ),
                            _ => JointDesc3d::pulley(
                                a,
                                b,
                                Vec3::new(-2.0, 5.0, 0.0),
                                Vec3::new(2.0, 5.0, 0.0),
                                Vec3::ZERO,
                                Vec3::ZERO,
                                1.0,
                                8.0,
                                true,
                            ),
                        };
                        if let Ok(jid) = world.create_joint(desc) {
                            joints.push(jid);
                        }
                    }
                }
            }
            // 5: Body mutations (incl. mass override).
            5 => {
                if !bodies.is_empty() {
                    let bid = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    match s.u8().unwrap_or(0) % 9 {
                        0 => {
                            let _ = world.set_body_transform(
                                bid,
                                Vec3::new(s.signed(5.0), s.signed(3.0), s.signed(5.0)),
                                Quat::from_axis_angle(Vec3::Y, s.signed(core::f32::consts::PI)),
                            );
                        }
                        1 => {
                            let _ = world.set_body_velocity(
                                bid,
                                Vec3::new(s.signed(5.0), s.signed(5.0), s.signed(5.0)),
                                Vec3::new(s.signed(3.0), s.signed(3.0), s.signed(3.0)),
                            );
                        }
                        2 => {
                            let _ = world.set_body_enabled(bid, (s.u8().unwrap_or(0) & 1) != 0);
                        }
                        3 => {
                            let _ = world.set_body_sleeping(bid, (s.u8().unwrap_or(0) & 1) != 0);
                        }
                        4 => {
                            let _ = world.set_body_bullet(bid, (s.u8().unwrap_or(0) & 1) != 0);
                        }
                        5 => {
                            let ty = match s.u8().unwrap_or(0) % 3 {
                                0 => BodyType::Dynamic,
                                1 => BodyType::Kinematic,
                                _ => BodyType::Static,
                            };
                            let _ = world.set_body_type(bid, ty);
                        }
                        6 => {
                            let _ = world.set_body_apply_gyroscopic_force(
                                bid,
                                (s.u8().unwrap_or(0) & 1) != 0,
                            );
                        }
                        7 => {
                            let _ = world.set_body_mass_properties(
                                bid,
                                1.0 + s.unit() * 4.0,
                                Vec3::ZERO,
                                SymMat3::from_diagonal(Vec3::splat(0.4 + s.unit())),
                            );
                        }
                        _ => {
                            let _ = world.reconcile_body_state(
                                bid,
                                BodyPose3d::new(
                                    Vec3::new(s.signed(4.0), s.signed(2.0), s.signed(4.0)),
                                    Quat::IDENTITY,
                                ),
                                Vec3::ZERO,
                                Vec3::ZERO,
                                ReconcilePolicy::default(),
                            );
                        }
                    }
                }
            }
            // 6: Ignore pair + shift_origin.
            6 => {
                let sub = s.u8().unwrap_or(0);
                if (sub & 1) == 0 && bodies.len() >= 2 {
                    let a = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    let b = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    if a != b {
                        if world.is_body_pair_ignored(a, b) {
                            let _ = world.remove_ignored_body_pair(a, b);
                        } else {
                            let _ = world.ignore_body_pair(a, b);
                        }
                    }
                } else if sub == 1 {
                    assert!(world.shift_origin(Vec3::new(f32::NAN, 0.0, 0.0)).is_err());
                } else {
                    let d = Vec3::new(s.signed(6.0), 0.0, s.signed(6.0));
                    if world.shift_origin(d).is_ok() {
                        let _ = areas.shift_origin(d);
                    }
                }
            }
            // 7: Spatial queries + detached query snapshot.
            7 => {
                world.sync_queries().unwrap();
                let ray = Ray3d {
                    origin: Vec3::new(s.signed(6.0), 4.0, s.signed(6.0)),
                    dir: Vec3::new(0.2, -1.0, -0.1).normalize_or_zero(),
                    max_t: 25.0,
                };
                if let Ok(Some(hit)) = world.cast_ray(ray, QueryFilter3d::ALL) {
                    assert!(hit.t.is_finite() && hit.point.is_finite() && hit.normal.is_finite());
                }
                let snap = world.capture_query_snapshot();
                let _ = snap.cast_ray(ray, QueryFilter3d::ALL);
                let probe = Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap());
                let mut overlap = Vec::new();
                let _ = world.overlap_shape(
                    &probe,
                    Transform3::IDENTITY,
                    QueryFilter3d::ALL,
                    &mut overlap,
                );
                let mut aabb_hits = Vec::new();
                let _ = world.query_aabb(
                    Aabb3::new(Vec3::splat(-5.0), Vec3::splat(5.0)),
                    QueryFilter3d::ALL,
                    &mut aabb_hits,
                );
                let _ = world.cast_shape(
                    &probe,
                    tf3_pos(ray.origin),
                    ray.dir * 15.0,
                    QueryFilter3d::ALL,
                );
                let _ = world.project_point(ray.origin, 10.0, QueryFilter3d::ALL);
            }
            // 8: ArticulationTree create / attach shape / destroy.
            8 => {
                let sub = s.u8().unwrap_or(0);
                if (sub & 1) == 0 && articulations.len() < 2 {
                    let base = if (sub & 2) != 0 {
                        Base::Fixed
                    } else {
                        Base::Floating(LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.2)))
                    };
                    if let Ok(mut tree) = ArticulationTree::new(
                        base,
                        tf3_pos(Vec3::new(s.signed(3.0), 2.0, s.signed(3.0))),
                    ) {
                        let _ = tree.add_link(
                            0,
                            tf3_pos(Vec3::new(0.7, 0.0, 0.0)),
                            LinkBody::from_diagonal(1.0, Vec3::ZERO, Vec3::splat(0.15)),
                            ArticulationJoint::Revolute {
                                axis: Vec3::Z,
                                limits: Some((-1.2, 1.2)),
                                drive: None,
                            },
                            JointState::default(),
                        );
                        if let Ok(aid) = world.create_articulation(tree) {
                            for link_i in 0..2 {
                                if let Ok(lid) = world.articulation_link(aid, link_i) {
                                    let _ = world.attach_articulation_shape(
                                        lid,
                                        ShapeDesc3d::new(Shape3d::Sphere(
                                            Sphere3d::try_new(0.25).unwrap(),
                                        )),
                                    );
                                }
                            }
                            articulations.push(aid);
                        }
                    }
                } else if let Some(aid) = articulations.pop() {
                    let _ = world.destroy_articulation(aid);
                }
            }
            // 9: PhysicsAreaSystem3d add/remove/apply.
            9 => {
                let sub = s.u8().unwrap_or(0);
                if area_ids.len() < 3 && (sub & 1) == 0 {
                    let desc = PhysicsAreaDesc3d {
                        pose: BodyPose3d::new(
                            Vec3::new(s.signed(3.0), 0.5, s.signed(3.0)),
                            Quat::IDENTITY,
                        ),
                        shape: PhysicsAreaShape3d::Box {
                            half_extents: Vec3::splat(3.0),
                        },
                        gravity: match sub % 3 {
                            0 => AreaGravityMode3d::Additive(Vec3::new(0.0, 3.0, 0.0)),
                            1 => AreaGravityMode3d::Override(Vec3::new(0.0, -2.0, 0.0)),
                            _ => AreaGravityMode3d::PointGravity {
                                center_local: Vec3::ZERO,
                                acceleration: 4.0,
                                falloff_radius: 1.0,
                                max_acceleration: 15.0,
                            },
                        },
                        wind: Some(AreaWind3d {
                            velocity: Vec3::new(2.0, 0.0, 0.0),
                            air_density: 1.2,
                            drag_coefficient: 0.4,
                            gust_amplitude: Vec3::new(0.5, 0.0, 0.0),
                        }),
                        buoyancy: Some(AreaBuoyancy3d::default()),
                        ..Default::default()
                    };
                    if let Ok(id) = areas.add_area(desc) {
                        area_ids.push(id);
                    }
                } else if let Some(id) = area_ids.pop() {
                    let _ = areas.remove_area(id);
                }
                let _ = areas.apply(&mut world, DT);
            }
            // 10: Streaming static voxel chunk queue mount/unmount + commit.
            10 => {
                let key = u64::from(s.u8().unwrap_or(0) % 4) + 1;
                let tick = world.step_index();
                if world.static_chunk(key).is_some() {
                    let _ = world.queue_static_chunk_unmount(tick, key, chunk_rev);
                    chunk_rev += 1;
                } else {
                    let occ = if (s.u8().unwrap_or(0) & 1) != 0 {
                        vec![0xFFu8]
                    } else {
                        vec![0u8]
                    };
                    if let Ok(vg) = VoxelGrid3d::try_new([2, 2, 2], Vec3::splat(0.5), occ, None)
                        && let Ok(blob) = prepare_static_chunk_voxels(
                            vg,
                            DVec3::new((key as f64) * 4.0, -1.0, 0.0),
                        )
                    {
                        let _ = world.queue_static_chunk_mount(tick, key, chunk_rev, blob);
                        chunk_rev += 1;
                    }
                }
                let _ = world.commit_static_chunks();
            }
            // 11: Snapshot capture & rollback restore (world + host PhysicsAreaSystem3d).
            11 => {
                let sub = s.u8().unwrap_or(0);
                if (sub & 1) == 0 || history.is_empty() {
                    let mut snap = World3dSnapshot::default();
                    world.capture_snapshot(&mut snap);
                    let mut area_state = PhysicsAreaState3d::default();
                    areas.capture_state(&mut area_state);
                    let digest = world.state_digest(DigestMode::ExactInternal).unwrap();
                    if history.len() == 3 {
                        history.remove(0);
                    }
                    history.push(History3d {
                        snap,
                        areas: area_state,
                        area_ids: area_ids.clone(),
                        bodies: bodies.clone(),
                        dead_bodies: dead_bodies.clone(),
                        shapes: shapes.clone(),
                        voxel_shapes: voxel_shapes.clone(),
                        joints: joints.clone(),
                        articulations: articulations.clone(),
                        shadow: shadow.clone(),
                        digest,
                    });
                } else {
                    let pick = (sub as usize >> 1) % history.len();
                    let h = &history[pick];
                    world.restore_snapshot(&h.snap).unwrap();
                    areas.restore_state(&h.areas).unwrap();
                    area_ids = h.area_ids.clone();
                    bodies = h.bodies.clone();
                    dead_bodies = h.dead_bodies.clone();
                    shapes = h.shapes.clone();
                    voxel_shapes = h.voxel_shapes.clone();
                    joints = h.joints.clone();
                    articulations = h.articulations.clone();
                    shadow = h.shadow.clone();
                    assert_eq!(
                        world.state_digest(DigestMode::ExactInternal).unwrap(),
                        h.digest,
                        "3D fuzz snapshot restore digest mismatch"
                    );
                }
            }
            // 12: Binary encode/decode roundtrip.
            12 => {
                let expected = world.state_digest(DigestMode::ExactInternal).unwrap();
                let mut wire = Vec::new();
                world.encode_binary_state(&mut wire).unwrap();
                world.decode_binary_state(&wire).unwrap();
                assert_eq!(
                    world.state_digest(DigestMode::ExactInternal).unwrap(),
                    expected,
                    "3D fuzz binary roundtrip digest mismatch"
                );
            }
            // 13: CommandBuffer3d + explode + transactional rollback/commit.
            13 => {
                let tick = world.step_index();
                cmd_buf.clear(tick);
                if !bodies.is_empty() {
                    let bid = bodies[(s.u8().unwrap_or(0) as usize) % bodies.len()];
                    cmd_buf.push(
                        bid,
                        BodyWrite3d::Force(Vec3::new(s.signed(5.0), s.signed(5.0), s.signed(5.0))),
                    );
                }
                let _ = world.apply_batch_ordered(core::slice::from_mut(&mut cmd_buf));
                let _ = world.explode(ExplosionDesc3d::new(Vec3::ZERO, 4.0, 1.0, 3.0));
                let abort = (s.u8().unwrap_or(0) & 1) != 0;
                let before = world.state_digest(DigestMode::ExactInternal).unwrap();
                let res: Result<(), baryx_3d::TransactionError<()>> =
                    world.try_sync_transaction(|w| {
                        let b = w
                            .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 4.0, 0.0)))
                            .unwrap();
                        w.attach_shape(
                            b,
                            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap())),
                        )
                        .unwrap();
                        if abort {
                            Err(())
                        } else {
                            bodies.push(b);
                            Ok(())
                        }
                    });
                if abort {
                    assert!(res.is_err());
                    assert_eq!(
                        world.state_digest(DigestMode::ExactInternal).unwrap(),
                        before
                    );
                } else {
                    assert!(res.is_ok());
                }
            }
            // 14..=15: Step (direct, pull-model, or hostile dt).
            _ => {
                let sub = s.u8().unwrap_or(0);
                if sub == 0 {
                    assert!(world.step(f32::NAN).is_err());
                    assert!(world.step(0.0).is_err());
                } else if (sub & 1) == 0 {
                    world.step(DT).unwrap();
                    shadow.apply(world.events(), "fuzz3d-step");
                } else {
                    let mut st = world.begin_step(DT).unwrap();
                    while st.continue_step().unwrap() {}
                    st.finish_step().unwrap();
                    shadow.apply(world.events(), "fuzz3d-pull");
                }
            }
        }
        if let Err(err) = world.validate_invariants() {
            panic!("3D validate_invariants failed at step_i={step_i} op_kind={op_kind}: {err:?}");
        }
    }

    // Final full teardown check: advance one tick to clear any same-tick streaming watermark,
    // unmount all streaming chunks, destroy all articulations & bodies, step once, and assert
    // zero leaked objects, contacts, or sensors.
    world.step(DT).unwrap();
    shadow.apply(world.events(), "fuzz3d-pre-teardown");
    let tick = world.step_index();
    for key in 1..=4u64 {
        if world.static_chunk(key).is_some() {
            world
                .queue_static_chunk_unmount(tick, key, chunk_rev)
                .unwrap();
            chunk_rev += 1;
        }
    }
    world.commit_static_chunks().unwrap();
    for aid in articulations {
        world.destroy_articulation(aid).unwrap();
    }
    for bid in bodies {
        world.destroy_body(bid).unwrap();
    }
    assert_eq!(world.body_count(), 0);
    world.validate_invariants().unwrap();
    world.step(DT).unwrap();
    shadow.apply(world.events(), "fuzz3d-teardown");
    world.validate_invariants().unwrap();
    assert!(
        shadow.contacts.is_empty(),
        "3D fuzz leaked contacts: {:?}",
        shadow.contacts
    );
    assert!(
        shadow.sensors.is_empty(),
        "3D fuzz leaked sensors: {:?}",
        shadow.sensors
    );
}

/// Deterministic seed harness for `world2d_api_stateful`.
pub fn run_seed_harness_world2d_api_stateful() {
    // Overlap the floor, toggle scope and response, then persist the active pair.
    fuzz_world2d_api_stateful(&[
        0, 0, 2, 128, 78, 1, 15, 1, 16, 0, 16, 5, 16, 6, 16, 7, 17, 32, 16, 12, 11,
    ]);
    let mut rng = SeedRng(0x5EED_000B);
    let mut buf = vec![0u8; 384];
    for _ in 0..crate::fuzz_iters(96) {
        rng.fill_bytes(&mut buf);
        fuzz_world2d_api_stateful(&buf);
    }
}

/// Deterministic seed harness for `world3d_api_stateful`.
pub fn run_seed_harness_world3d_api_stateful() {
    // The sphere uses material 1. Replace and remove it around a binary checkpoint.
    fuzz_world3d_api_stateful(&[
        0, 0, 2, 128, 78, 128, 0, 16, 1, 19, 0, 17, 0, 17, 5, 17, 6, 17, 7, 18, 32, 17, 12, 12, 19,
        2,
    ]);
    let mut rng = SeedRng(0x5EED_000C);
    let mut buf = vec![0u8; 384];
    for _ in 0..crate::fuzz_iters(96) {
        rng.fill_bytes(&mut buf);
        fuzz_world3d_api_stateful(&buf);
    }
}
