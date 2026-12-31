#![allow(missing_docs)]

use baryx_2d::core::scheduler::InlineScheduler;
use baryx_2d::core::solver_sets::SolverConfig;
use baryx_2d::foundation::math::Vec2;
use baryx_2d::geom::{Box2d, Capsule2d, ChainSegment2d, ScaledShape2d, Segment2d};
use baryx_2d::geom::{Circle2d, Shape2d};
use baryx_2d::{BodyDesc2d, DigestMode, ShapeDesc2d, World2d};
use baryx_2d::{
    ContactContext2d, JointDesc2d, JointKind2d, OneWaySurface2d, PhysicsHooks2d, QueryFilter2d,
    SolverContact2d,
};
#[cfg(feature = "f64-world")]
use baryx_2d::{World2dF64, foundation::math::DVec2};
use baryx_foundation::binary::BinaryLimits;
use baryx_foundation::error::PhysicsError;
use baryx_foundation::{
    binary::{WorldKind, decode_frame, encode_frame},
    bvh::Ray2d,
    hash::CanonicalHasher,
    math::Rot2,
    simd::SimdMode,
};

#[test]
fn tight_shape_limit_allows_empty_bindings_and_reused_slots() {
    use baryx_2d::MutableCompoundShape2d;
    let limits = BinaryLimits {
        max_bodies: 1,
        max_shapes: 1,
        ..Default::default()
    };
    let mut w = World2d::new();
    let body = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let empty = MutableCompoundShape2d::new();
    let a = w.attach_mutable_compound(body, &empty).unwrap();
    let b = w.attach_mutable_compound(body, &empty).unwrap();
    let decode = |w: &World2d| {
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        let mut copy = World2d::new();
        copy.decode_binary_state_with_limits(&bytes, limits)
            .unwrap();
        assert_eq!(baryx_2d::diff_world_state_2d(w, &copy), None);
        copy
    };
    let mut w = decode(&w);
    let shape = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(1.).unwrap()));
    let old = w.add_compound_child(a, shape.clone()).unwrap();
    let retired = w.compound_child_shape_id(a, old).unwrap();
    w.remove_compound_child(a, old).unwrap();
    let live = w.add_compound_child(b, shape.clone()).unwrap();
    let id = w.compound_child_shape_id(b, live).unwrap();
    assert_eq!(retired.index, id.index);
    assert_ne!(retired, id);
    let mut copy = decode(&w);
    assert!(copy.compound_child_shape_id(a, old).is_err());
    assert_eq!(copy.compound_child_shape_id(b, live), Ok(id));
    copy.remove_compound_child(b, live).unwrap();
    let fresh = copy.add_compound_child(a, shape).unwrap();
    assert_eq!(fresh.index, old.index);
    assert_ne!(fresh, old);
    decode(&copy);
}

#[test]
fn empty_state_roundtrips_canonically() {
    let a = World2d::new();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World2d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut reencoded = Vec::new();
    b.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
}

#[test]
fn non_empty_state_roundtrips_canonically() {
    let mut a = World2d::new();
    let floor = a
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -1.0)))
        .unwrap();
    a.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    let ball = a
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 2.0)))
        .unwrap();
    a.attach_shape(
        ball,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap())),
    )
    .unwrap();
    for _ in 0..5 {
        a.step(1.0 / 60.0).unwrap();
    }
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World2d::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
    let mut reencoded = Vec::new();
    b.encode_binary_state(&mut reencoded).unwrap();
    assert_eq!(bytes, reencoded);
    let scheduler = InlineScheduler;
    for _ in 0..20 {
        a.step_with_scheduler(1.0 / 60.0, &scheduler).unwrap();
        b.step_with_scheduler(1.0 / 60.0, &scheduler).unwrap();
        assert_eq!(
            a.state_digest(DigestMode::ExactInternal).unwrap(),
            b.state_digest(DigestMode::ExactInternal).unwrap()
        );
    }
}

#[test]
fn malformed_frames_are_rejected_without_mutation() {
    let mut world = World2d::new();
    let before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    world.encode_binary_state(&mut bytes).unwrap();
    bytes[25] ^= 1;
    assert_eq!(
        world.decode_binary_state(&bytes),
        Err(PhysicsError::BinaryChecksum)
    );
    assert_eq!(
        before,
        world.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(
        world.decode_binary_state_with_limits(
            &bytes,
            BinaryLimits {
                max_total_bytes: 56,
                ..BinaryLimits::default()
            }
        ),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: baryx_foundation::BinaryLimitKind::TotalBytes,
            limit: 56,
            requested: bytes.len()
        })
    );

    let mut wrong_kind = Vec::new();
    world.encode_binary_state(&mut wrong_kind).unwrap();
    wrong_kind[12] = 2;
    assert_eq!(
        world.decode_binary_state(&wrong_kind),
        Err(PhysicsError::BinarySchema)
    );
    let mut wrong_magic = wrong_kind.clone();
    wrong_magic[0] = b'X';
    assert_eq!(
        world.decode_binary_state(&wrong_magic),
        Err(PhysicsError::BinaryMalformed)
    );
    assert_eq!(
        world.decode_binary_state(&bytes[..10]),
        Err(PhysicsError::BinaryMalformed)
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_origin_is_part_of_the_authenticated_state() {
    let a = World2dF64::try_with_origin(
        DVec2::new(1.0, -2.0),
        Vec2::new(0.0, -9.81),
        Default::default(),
    )
    .unwrap();
    let mut bytes = Vec::new();
    a.encode_binary_state(&mut bytes).unwrap();
    let mut b = World2dF64::new();
    b.decode_binary_state(&bytes).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
}

#[cfg(feature = "f64-world")]
#[test]
fn f64_restore_clears_branch_previous_positions() {
    let mut world = World2dF64::new();
    world
        .create_body(BodyDesc2d::static_at(Vec2::Y.into()))
        .unwrap();
    world
        .step_with_scheduler(1. / 60., &InlineScheduler)
        .unwrap();
    let mut snapshot = Default::default();
    world.capture_snapshot(&mut snapshot);
    let branch = |world: &mut World2dF64, _steps: usize| {
        world.restore_snapshot(&snapshot).unwrap();
        assert!(world.moved_bodies_f64().is_empty());
        let mut bytes = Vec::new();
        world.encode_binary_state(&mut bytes).unwrap();
        bytes
    };
    let mut left = world.clone();
    let mut right = world;
    let a = branch(&mut left, 2);
    let b = branch(&mut right, 5);
    assert_eq!(a, b);
}

const DT: f32 = 1. / 60.;
struct Hooks;
impl PhysicsHooks2d for Hooks {
    fn hook_scope(&self) -> baryx_2d::ContactHookScope {
        baryx_2d::ContactHookScope::All
    }
    fn ordered_pre_solve(&self, _: ContactContext2d, _: &mut SolverContact2d, latch: &mut u64) {
        *latch += 1;
    }
}
fn rect(x: f32, y: f32) -> Shape2d {
    Shape2d::Box(Box2d::try_new(Vec2::new(x, y)).unwrap())
}
fn ball() -> ShapeDesc2d {
    ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.5).unwrap()))
}
fn config(simd_mode: SimdMode) -> SolverConfig {
    SolverConfig {
        simd_mode,
        enable_determinism_log: true,
        ..Default::default()
    }
}

// Both world types expose the same local creation and mutation API.
macro_rules! populate {
    ($w:ident) => {{
        let w = &mut $w;
        let ground = w
            .create_body(BodyDesc2d::static_at(baryx_2d::WorldPos2::from_dvec2(
                w.local_origin().offset(-Vec2::Y * 0.5),
            )))
            .unwrap();
        let floor = w
            .attach_shape(ground, ShapeDesc2d::new(rect(35., 0.5)))
            .unwrap();
        w.set_one_way_surface(
            floor,
            Some(OneWaySurface2d {
                normal: Vec2::Y,
                tolerance: 0.01,
            }),
        )
        .unwrap();
        let deck = w
            .create_body(BodyDesc2d::kinematic_at(baryx_2d::WorldPos2::from_dvec2(
                w.local_origin().offset(Vec2::new(10., 4.)),
            )))
            .unwrap();
        let mut desc = ShapeDesc2d::new(rect(1., 0.1));
        desc.material_id = 12;
        desc.user_data = 88;
        w.attach_shape(deck, desc).unwrap();
        let sleeper = w
            .create_body(BodyDesc2d::dynamic_at(baryx_2d::WorldPos2::from_dvec2(
                w.local_origin().offset(Vec2::new(-3., 0.5)),
            )))
            .unwrap();
        w.attach_shape(sleeper, ball()).unwrap();
        let active = w
            .create_body(BodyDesc2d {
                enable_sleep: false,
                user_data: 42,
                ..BodyDesc2d::dynamic_at(baryx_2d::WorldPos2::from_dvec2(
                    w.local_origin().offset(Vec2::new(0., 0.5)),
                ))
            })
            .unwrap();
        let mut solid = ShapeDesc2d::new(rect(0.5, 0.5));
        solid.rolling_resistance = 0.05;
        solid.enable_hit_events = true;
        let active_shape = w.attach_shape(active, solid).unwrap();
        let mut sensor = ball();
        sensor.is_sensor = true;
        sensor.local_transform.p = Vec2::Y;
        w.attach_shape(ground, sensor).unwrap();
        let shapes = [
            Shape2d::Capsule(Capsule2d::try_vertical(0.2, 0.3).unwrap()),
            Shape2d::Polygon(Box2d::try_new(Vec2::splat(0.25)).unwrap().to_polygon()),
            Shape2d::Segment(Segment2d::try_new(-Vec2::X, Vec2::X).unwrap()),
            Shape2d::ChainSegment(
                ChainSegment2d::try_new(-Vec2::X * 2., -Vec2::X, Vec2::X, Vec2::X * 2.).unwrap(),
            ),
            Shape2d::Scaled(
                ScaledShape2d::try_new(rect(0.35, 0.25), Vec2::new(-1.7, 2.))
                    .unwrap()
                    .into(),
            ),
        ];
        for (i, s) in shapes.into_iter().enumerate() {
            let mut d = ShapeDesc2d::new(s);
            d.local_transform.p = Vec2::new(-20. + 3. * i as f32, 4.);
            w.attach_shape(ground, d).unwrap();
        }
        for i in 0..5 {
            let p = Vec2::new(4. + 2. * i as f32, 8.);
            let body = w
                .create_body(BodyDesc2d::dynamic_at(baryx_2d::WorldPos2::from_dvec2(
                    w.local_origin().offset(p),
                )))
                .unwrap();
            w.attach_shape(body, ball()).unwrap();
            let a = p + Vec2::Y * 0.5;
            let mut joint = match i {
                0 => JointDesc2d::revolute(ground, body, a, Vec2::ZERO),
                1 => JointDesc2d::distance(ground, body, a + Vec2::Y, Vec2::ZERO, 1.),
                2 => JointDesc2d::weld(ground, body, a, Vec2::ZERO),
                _ => JointDesc2d {
                    kind: if i == 3 {
                        JointKind2d::Prismatic {
                            local_anchor_a: a,
                            local_anchor_b: Vec2::ZERO,
                            local_axis_a: Vec2::X,
                            reference_angle: 0.,
                            enable_limit: true,
                            lower_translation: -0.5,
                            upper_translation: 0.5,
                            enable_motor: true,
                            motor_speed: 0.1,
                            max_motor_force: 5.,
                        }
                    } else {
                        JointKind2d::Motor {
                            linear_offset: a,
                            angular_offset: 0.,
                            max_force: 15.,
                            max_torque: 8.,
                            correction_factor: 0.3,
                        }
                    },
                    ..JointDesc2d::weld(ground, body, a, Vec2::ZERO)
                },
            };
            joint.hertz = 12.;
            joint.user_data = i;
            joint.collide_connected = i == 2;
            w.create_joint(joint).unwrap();
        }
        // Reuse all three pools and leave a nontrivial free list at the fork.
        for _ in 0..2 {
            let mut ids = Vec::new();
            for _ in 0..2 {
                let id = w
                    .create_body(BodyDesc2d::dynamic_at(baryx_2d::WorldPos2::from_dvec2(
                        w.local_origin().offset(Vec2::Y * 20.),
                    )))
                    .unwrap();
                w.attach_shape(id, ball()).unwrap();
                w.create_joint(JointDesc2d::revolute(ground, id, Vec2::ZERO, Vec2::ZERO))
                    .unwrap();
                ids.push(id);
            }
            for id in ids.into_iter().rev() {
                w.destroy_body(id).unwrap();
            }
        }
        for _ in 0..59 {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
        }
        w.step_with_hooks(DT, &InlineScheduler, &Hooks).unwrap();
        assert_eq!(w.is_body_awake(sleeper), Some(false));
        assert_eq!(w.is_body_awake(active), Some(true));
        let mut warm = false;
        w.visit_contact_manifolds(|a, b, m| {
            if a == active_shape || b == active_shape {
                warm |= m.points().iter().any(|p| p.normal_impulse > 0.);
            }
        });
        assert!(warm);
        w.apply_force(active, Vec2::X).unwrap();
        w.request_drop_through(active, floor).unwrap();
        (sleeper, active, deck)
    }};
}
fn scene(mode: SimdMode) -> (World2d, [baryx_foundation::id::BodyId; 2]) {
    let mut w = World2d::try_with_config(-Vec2::Y * 9.81, config(mode)).unwrap();
    let (s, a, k) = populate!(w);
    w.ignore_body_pair(k, a).unwrap();
    w.set_kinematic_target(k, Vec2::new(10.05, 4.), Rot2::IDENTITY)
        .unwrap();
    w.sync_queries().unwrap();
    (w, [s, a])
}
macro_rules! bytes {
    ($w:expr) => {{
        let mut v = Vec::new();
        $w.encode_binary_state(&mut v).unwrap();
        v
    }};
}
macro_rules! compare {
    ($a:ident,$b:ident,$ray:expr,$tick:expr) => {{
        assert_eq!(
            $a.state_digest(DigestMode::ExactInternal).unwrap(),
            $b.state_digest(DigestMode::ExactInternal).unwrap(),
            "tick {}",
            $tick
        );
        assert_eq!($a.events().contacts, $b.events().contacts);
        assert_eq!($a.events().sensors, $b.events().sensors);
        assert_eq!($a.events().quarantined, $b.events().quarantined);
        assert_eq!($a.events().broken_joints, $b.events().broken_joints);
        assert_eq!($a.moved_bodies(), $b.moved_bodies());
        let ray = $ray;
        let hit = ray(&$a).unwrap();
        let restored = ray(&$b).unwrap();
        assert_eq!(hit, restored);
        assert_eq!(hit.t.to_bits(), restored.t.to_bits());
        assert_eq!(hit.point.x.to_bits(), restored.point.x.to_bits());
        assert_eq!(hit.point.y.to_bits(), restored.point.y.to_bits());
        assert_eq!(hit.normal.x.to_bits(), restored.normal.x.to_bits());
        assert_eq!(hit.normal.y.to_bits(), restored.normal.y.to_bits());
        // Includes signed zero in all event and move fields.
        assert_eq!(bytes!($a), bytes!($b), "tick {}", $tick);
    }};
}
macro_rules! replay {
    ($a:ident,$b:ident,$sleep:ident,$active:ident,$delta:expr,$ray:expr) => {{
        let frame = bytes!($a);
        println!("{} bytes at tick {}", frame.len(), $a.step_index());
        $b.decode_binary_state(&frame).unwrap();
        compare!($a, $b, $ray, 0);
        let mut spawned = None;
        for tick in 1..=1000 {
            if tick == 100 || tick == 700 {
                let mut handles = Vec::new();
                for w in [&mut $a, &mut $b] {
                    let id = w
                        .create_body(BodyDesc2d::dynamic_at(baryx_2d::WorldPos2::from_dvec2(
                            w.local_origin().offset(Vec2::new(1., 3.)),
                        )))
                        .unwrap();
                    let shape = w.attach_shape(id, ball()).unwrap();
                    let j = w
                        .create_joint(JointDesc2d::distance(
                            $sleep,
                            id,
                            Vec2::ZERO,
                            Vec2::ZERO,
                            4.,
                        ))
                        .unwrap();
                    assert!(id.generation > 1 && shape.generation > 1 && j.generation > 1);
                    handles.push((id, shape, j));
                    w.apply_impulse($sleep, Vec2::Y * 3.).unwrap();
                    w.apply_impulse($active, Vec2::X).unwrap();
                }
                assert_eq!(handles[0], handles[1]);
                spawned = Some(handles[0]);
            }
            if tick == 150 || tick == 750 {
                let (id, shape, j) = spawned.take().unwrap();
                for w in [&mut $a, &mut $b] {
                    w.destroy_joint(j).unwrap();
                    w.detach_shape(shape).unwrap();
                    w.destroy_body(id).unwrap();
                }
            }
            if tick == 333 {
                $a.shift_origin($delta).unwrap();
                $b.shift_origin($delta).unwrap();
            }
            $a.step_with_scheduler(DT, &InlineScheduler).unwrap();
            $b.step_with_scheduler(DT, &InlineScheduler).unwrap();
            compare!($a, $b, $ray, tick);
        }
        let final_frame = bytes!($a);
        $b.decode_binary_state(&final_frame).unwrap();
        compare!($a, $b, $ray, 1000);
    }};
}
#[test]
fn replay_1000_f32() {
    let (mut a, [s, m]) = scene(SimdMode::Scalar4);
    let mut b = World2d::new();
    replay!(a, b, s, m, Vec2::X, |w: &World2d| w
        .cast_ray(
            Ray2d {
                origin: Vec2::new(-3., 10.),
                dir: -Vec2::Y,
                max_t: 20.
            },
            QueryFilter2d::ALL
        )
        .unwrap());
}
#[cfg(feature = "f64-world")]
fn hybrid_scene(mode: SimdMode, base: DVec2) -> (World2dF64, [baryx_foundation::id::BodyId; 2]) {
    let mut a = World2dF64::try_with_origin(base, -Vec2::Y * 9.81, config(mode)).unwrap();
    let (s, m, k) = populate!(a);
    a.set_kinematic_target(k, base + DVec2::new(10.000_000_1, 4.), Rot2::IDENTITY)
        .unwrap();
    a.rebase_local_origin(DVec2::new(0.125, 0.)).unwrap();
    a.sync_queries().unwrap();
    (a, [s, m])
}
#[test]
#[cfg(feature = "f64-world")]
fn replay_1000_hybrid() {
    let base = DVec2::new(50_000.000_000_03, 0.);
    let (mut a, [s, m]) = hybrid_scene(SimdMode::Wide4, base);
    let mut b = World2dF64::new();
    replay!(a, b, s, m, DVec2::new(2.25, 0.), |w: &World2dF64| w
        .cast_ray_f64(
            base + DVec2::new(-3., 10.),
            -Vec2::Y,
            20.,
            QueryFilter2d::ALL
        )
        .unwrap());
    assert_eq!(a.moved_bodies_f64(), b.moved_bodies_f64());
}
#[test]
fn same_bytes_across_backends() {
    let baseline = bytes!(scene(SimdMode::Scalar4).0);
    for mode in [SimdMode::Auto, SimdMode::Wide4] {
        assert_eq!(baseline, bytes!(scene(mode).0));
    }
    #[cfg(feature = "f64-world")]
    {
        let base = DVec2::new(50_000.000_000_03, 0.);
        let baseline = bytes!(hybrid_scene(SimdMode::Scalar4, base).0);
        for mode in [SimdMode::Auto, SimdMode::Wide4] {
            assert_eq!(baseline, bytes!(hybrid_scene(mode, base).0));
        }
    }
}

// Reframe each mutation so the checksum cannot mask a decoder error.
fn corrupt(bytes: &[u8], kind: WorldKind, tag: &[u8; 4], edit: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let f = decode_frame(bytes, kind, BinaryLimits::default()).unwrap();
    let mut payload = f.payload.to_vec();
    let mut cursor = payload.as_mut_slice();
    loop {
        let n = u64::from_le_bytes(cursor[8..16].try_into().unwrap()) as usize;
        if &cursor[..4] == tag {
            edit(&mut cursor[16..16 + n]);
            break;
        }
        cursor = &mut cursor[16 + n..];
    }
    let mut out = Vec::new();
    encode_frame(&mut out, kind, f.required_capabilities, &payload).unwrap();
    out
}
macro_rules! reject {
    ($w:ident,$result:expr,$err:expr) => {{
        let before = bytes!($w);
        let digest = $w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!($result, Err($err));
        assert_eq!($w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
        assert_eq!(bytes!($w), before);
    }};
}
#[test]
fn nonempty_failures_are_atomic() {
    use PhysicsError::*;
    let bytes = bytes!(scene(SimdMode::Auto).0);
    let mut w = World2d::new();
    w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    for cut in [0, 12, 56, 57, bytes.len() / 2, bytes.len() - 1] {
        reject!(w, w.decode_binary_state(&bytes[..cut]), BinaryMalformed);
    }
    let mut bad = bytes.clone();
    bad[58] ^= 1;
    reject!(w, w.decode_binary_state(&bad), BinaryChecksum);
    use baryx_foundation::BinaryLimitKind;
    for (kind, limit, limits) in [
        (
            BinaryLimitKind::Bodies,
            1,
            BinaryLimits {
                max_bodies: 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Shapes,
            1,
            BinaryLimits {
                max_shapes: 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Joints,
            1,
            BinaryLimits {
                max_joints: 1,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Vertices,
            2,
            BinaryLimits {
                max_vertices: 2,
                ..Default::default()
            },
        ),
        (
            BinaryLimitKind::Sections,
            5,
            BinaryLimits {
                max_sections: 5,
                ..Default::default()
            },
        ),
    ] {
        let before = bytes!(w);
        let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert!(
            matches!(w.decode_binary_state_with_limits(&bytes, limits), Err(PhysicsError::BinaryLimitExceeded { kind: k, limit: l, requested }) if k == kind && l == limit && requested > l),
            "{kind:?}"
        );
        assert_eq!(digest, w.state_digest(DigestMode::ExactInternal).unwrap());
        assert_eq!(bytes!(w), before);
    }
    macro_rules! check {
        ($tag:expr,$edit:expr,$err:expr) => {{
            let bad = corrupt(&bytes, WorldKind::World2d, $tag, $edit);
            reject!(w, w.decode_binary_state(&bad), $err);
        }};
    }
    check!(
        b"META",
        |s| s[40..44].copy_from_slice(&f32::NAN.to_le_bytes()),
        NonFinite
    );
    // Break a generation in each pool, including the joint pool whose live
    // entries are addressed by slot rather than by an embedded JointId.
    for pool in 0..3 {
        check!(
            b"META",
            |s| {
                let mut start =
                    52 + u32::from_le_bytes(s[48..52].try_into().unwrap()) as usize + 24;
                for _ in 0..pool {
                    let n = u64::from_le_bytes(s[start + 8..start + 16].try_into().unwrap());
                    start += 16 + n as usize * 4;
                }
                s[start + 16] ^= 2;
            },
            InvalidHandle
        );
    }
    check!(
        b"BODY",
        |s| s[..8].fill(255),
        BinaryLimitExceeded {
            kind: BinaryLimitKind::Bodies,
            limit: BinaryLimits::default().max_bodies,
            requested: usize::MAX
        }
    );
    check!(b"BODY", |s| s[16] |= 3, InvalidHandle);
    check!(
        b"BODY",
        |s| {
            let n = u64::from_le_bytes(s[..8].try_into().unwrap()) as usize;
            let link = 24 + 24 * n + 116;
            s[link..link + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        },
        InvalidHandle
    );
    check!(b"SHAP", |s| s[9..13].fill(0), InvalidHandle);
    check!(b"SHAP", |s| s[17..21].fill(0), InvalidHandle);
    check!(b"SHAP", |s| s[21] = 255, BinaryMalformed);
    check!(
        b"SHAP",
        |s| {
            s[21] = 6;
            s[30] = 6;
        },
        BinaryMalformed
    );
    check!(b"CNST", |s| s[9..13].fill(0), InvalidHandle);
    check!(b"CNST", |s| s[25] = 255, BinaryMalformed);
    check!(b"ISLS", |s| s[12..16].fill(255), InvalidHandle);
    check!(b"META", |s| s[0] ^= 1, BinaryMalformed);
    #[cfg(feature = "f64-world")]
    {
        let mut h = World2dF64::new();
        h.create_body(BodyDesc2d::dynamic_at(Vec2::Y.into()))
            .unwrap();
        reject!(h, h.decode_binary_state(&bytes), BinarySchema);
        let frame = bytes!(h);
        let bad = corrupt(&frame, WorldKind::World2dF64, b"BODY", |s| {
            let end = s.len();
            s[end - 8..].copy_from_slice(&f64::INFINITY.to_le_bytes());
        });
        reject!(h, h.decode_binary_state(&bad), NonFinite);
        let bad = corrupt(&frame, WorldKind::World2dF64, b"META", |s| s[0] ^= 1);
        reject!(h, h.decode_binary_state(&bad), BinaryMalformed);
    }
}
#[test]
fn sleeping_hook_sensor_in_parked_stream_is_rejected_atomically() {
    struct Sensor;
    impl PhysicsHooks2d for Sensor {
        fn modify_solver_contacts(&self, _: ContactContext2d, out: &mut SolverContact2d) {
            out.mode = baryx_2d::ContactResponseMode::Sensor;
        }
    }
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let base = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let body = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y * 0.9))
        .unwrap();
    let mut shape = ball();
    shape.enable_contact_hooks = true;
    w.attach_shape(base, shape).unwrap();
    w.attach_shape(body, ball()).unwrap();
    w.step_with_hooks(DT, &InlineScheduler, &Sensor).unwrap();
    assert!(w.events().sensors[0].entered);
    w.set_body_sleeping(body, true).unwrap();
    let valid = bytes!(w);
    w.decode_binary_state(&valid).unwrap();
    let bad = corrupt(&valid, WorldKind::World2d, b"CNST", |s| {
        // No joints. Move the empty sleeping count before the active count and record.
        const RECORD_BYTES: usize = 164;
        assert_eq!(s[8..16], 1u64.to_le_bytes());
        assert_eq!(s[16 + RECORD_BYTES..24 + RECORD_BYTES], [0; 8]);
        s[8..24 + RECORD_BYTES].rotate_right(8);
    });
    w.set_body_sleeping(body, false).unwrap();
    reject!(
        w,
        w.decode_binary_state(&bad),
        PhysicsError::BinaryMalformed
    );
}

#[test]
fn pending_exits_keep_the_retired_generation() {
    let mut a = World2d::new();
    let floor = a.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let visitor = a
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y * 0.8))
        .unwrap();
    a.attach_shape(floor, ball()).unwrap();
    let mut sensor = ball();
    sensor.is_sensor = true;
    a.attach_shape(floor, sensor).unwrap();
    let old = a.attach_shape(visitor, ball()).unwrap();
    a.step(DT).unwrap();
    assert_eq!(a.events().contacts.len(), 1);
    assert_eq!(a.events().sensors.len(), 1);
    // No joints. Skip the joint and contact counts, retired bit and pair key.
    let bad = corrupt(&bytes!(a), WorldKind::World2d, b"CNST", |s| {
        s[25..29].fill(0)
    });
    reject!(a, a.decode_binary_state(&bad), PhysicsError::InvalidHandle);
    a.destroy_body(visitor).unwrap();
    let replacement = a.create_body(BodyDesc2d::dynamic_at(Vec2::Y * 5.)).unwrap();
    let new = a.attach_shape(replacement, ball()).unwrap();
    assert_eq!(new.index, old.index);
    assert_ne!(new, old);
    let mut b = World2d::new();
    b.decode_binary_state(&bytes!(a)).unwrap();
    assert_eq!(bytes!(a), bytes!(b));
    for expected in [1, 0] {
        a.step(DT).unwrap();
        b.step(DT).unwrap();
        assert_eq!(bytes!(a), bytes!(b));
        assert_eq!(b.events().contacts.len(), expected);
        assert_eq!(b.events().sensors.len(), expected);
        if expected == 1 {
            assert_eq!(b.events().contacts[0].shape_b, old);
            assert_eq!(b.events().sensors[0].visitor_body, visitor);
            assert!(!b.events().sensors[0].entered);
        }
    }
}

#[test]
fn reflected_scaled_primitives_rebake_exactly() {
    let mut a = World2d::new();
    let ground = a.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let p = Vec2::new(0.15, -0.31);
    for shape in [
        Shape2d::Circle(Circle2d::try_new_at(p, 0.73).unwrap()),
        Shape2d::Capsule(Capsule2d::try_from_segment(p, Vec2::X, 0.13).unwrap()),
        rect(0.25, 0.11),
        Shape2d::Segment(Segment2d::try_new(p, Vec2::X).unwrap()),
        Shape2d::ChainSegment(ChainSegment2d::try_new(-Vec2::X, p, Vec2::X, Vec2::X * 2.).unwrap()),
        Shape2d::Polygon(Box2d::try_new(Vec2::new(1.25, 0.61)).unwrap().to_polygon()),
    ] {
        let scale = if matches!(shape, Shape2d::Circle(_) | Shape2d::Capsule(_)) {
            Vec2::new(-1.3, 1.3)
        } else {
            Vec2::new(1.12, -2.35)
        };
        let scaled = ScaledShape2d::try_new(shape, scale).unwrap();
        a.attach_shape(ground, ShapeDesc2d::new(Shape2d::Scaled(scaled.into())))
            .unwrap();
    }
    let mut b = World2d::new();
    b.decode_binary_state(&bytes!(a)).unwrap();
    assert_eq!(bytes!(a), bytes!(b));
}

#[test]
fn quarantine_disabled_and_unsorted_active_edits_roundtrip() {
    let mut a = World2d::new();
    let ground = a.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let id = a.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
    a.create_joint(JointDesc2d::distance(
        ground,
        id,
        Vec2::ZERO,
        Vec2::ZERO,
        1.,
    ))
    .unwrap();
    a.apply_force(id, Vec2::X * f32::MAX).unwrap();
    a.step(16.).unwrap();
    assert_eq!(a.events().quarantined[0].body_id, id);
    let early = a.create_body(BodyDesc2d::dynamic_at(Vec2::X * 3.)).unwrap();
    a.create_body(BodyDesc2d::dynamic_at(Vec2::X * 4.)).unwrap();
    a.set_body_enabled(early, false).unwrap();
    a.set_body_enabled(early, true).unwrap();
    let disabled = a.create_body(BodyDesc2d::kinematic_at(Vec2::Y)).unwrap();
    a.attach_shape(disabled, ball()).unwrap();
    a.set_body_enabled(disabled, false).unwrap();
    a.attach_shape(ground, ball()).unwrap();
    let mut b = World2d::new();
    b.decode_binary_state(&bytes!(a)).unwrap();
    assert_eq!(bytes!(a), bytes!(b));
    a.step(DT).unwrap();
    b.step(DT).unwrap();
    assert_eq!(bytes!(a), bytes!(b));
}

#[test]
fn registered_constraint_restores_rows_and_inactive_state() {
    use baryx_2d::{
        ConstraintStageContext, CustomConstraintRegistry2d, DecodedConstraint2d, UserConstraint,
        UserConstraint2d, UserConstraintCodec2d, foundation::id::BodyId,
    };
    #[derive(Clone)]
    struct Block([BodyId; 1], u64);
    impl UserConstraint2d for Block {
        fn jacobian(&self, _: usize, _: BodyId) -> (Vec2, f32) {
            (Vec2::X, 0.)
        }
        fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
            h.push_u64(self.1);
            Ok(())
        }
    }
    struct Codec;
    impl UserConstraintCodec2d for Codec {
        fn codec_id(&self) -> u32 {
            71
        }
        fn schema_version(&self) -> u32 {
            1
        }
        fn validate_payload(&self, b: &[u8]) -> Result<(), PhysicsError> {
            if b.len() == 8 {
                Ok(())
            } else {
                Err(PhysicsError::BinaryMalformed)
            }
        }
        fn encode_payload(
            &self,
            o: &dyn std::any::Any,
            out: &mut Vec<u8>,
        ) -> Result<bool, PhysicsError> {
            let Some(b) = o.downcast_ref::<Block>() else {
                return Ok(false);
            };
            out.extend(b.1.to_le_bytes());
            Ok(true)
        }
        fn decode_payload(
            &self,
            ids: &[BodyId],
            b: &[u8],
        ) -> Result<DecodedConstraint2d, PhysicsError> {
            Ok(DecodedConstraint2d::new(Block(
                ids.try_into().map_err(|_| PhysicsError::BinaryMalformed)?,
                u64::from_le_bytes(b.try_into().map_err(|_| PhysicsError::BinaryMalformed)?),
            )))
        }
    }
    let mut reg = CustomConstraintRegistry2d::new();
    reg.register(Codec).unwrap();
    macro_rules! encoded {
        ($w:expr) => {{
            let mut v = Vec::new();
            $w.encode_binary_state_with_registry(&mut v, &reg).unwrap();
            v
        }};
    }
    impl UserConstraint for Block {
        fn bodies(&self) -> &[BodyId] {
            &self.0
        }
        fn solve_rows(&mut self, ctx: &mut ConstraintStageContext<'_>) {
            self.1 += 1;
            ctx.rows_mut()[0].impulse += 0.125;
        }
        fn on_removed(&mut self) {
            self.1 += 10;
        }
    }
    let make = || {
        let mut w = World2d::new();
        let id = w.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
        let key = w.register_user_constraint(Block([id], 0)).unwrap();
        (w, key)
    };
    let (mut a, key) = make();
    let (mut b, foreign) = make();
    assert!(a.user_constraint::<Block>(foreign).is_none());
    for _ in 0..10 {
        a.step(DT).unwrap();
    }
    let live = encoded!(a);
    assert_eq!(
        b.decode_binary_state(&live),
        Err(PhysicsError::BinaryCapabilityMissing)
    );
    b.decode_binary_state_with_registry(&live, &reg).unwrap();
    assert_eq!(live, encoded!(b));
    a.step(DT).unwrap();
    b.step(DT).unwrap();
    assert_eq!(encoded!(a), encoded!(b));
    a.remove_user_constraint(key).unwrap();
    let (mut c, _) = make();
    c.decode_binary_state_with_registry(&encoded!(a), &reg)
        .unwrap();
    assert_eq!(c.user_constraint_count(), 0);
    assert_eq!(encoded!(a), encoded!(c));
    c.decode_binary_state_with_registry(&live, &reg).unwrap();
    assert_eq!(live, encoded!(c));
}

#[cfg(feature = "std")]
#[test]
fn worker_counts_preserve_bytes_after_restore() {
    use baryx_2d::core::scheduler::ResidentThreadPool;
    let (mut a, _) = scene(SimdMode::Scalar4);
    let saved = bytes!(a);
    for _ in 0..4 {
        a.step(DT).unwrap();
    }
    let expected = bytes!(a);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        let mut b = World2d::new();
        b.decode_binary_state(&saved).unwrap();
        for _ in 0..4 {
            b.step_with_scheduler(DT, &pool).unwrap();
        }
        assert_eq!(expected, bytes!(b), "{workers} workers");
    }
}

#[test]
fn reject_obsolete_two_section_frames_transactionally() {
    use baryx_foundation::binary::{BinaryWriter, append_section};
    let plain = World2d::new();
    let mut meta = Vec::new();
    let mut w = BinaryWriter::new(&mut meta);
    w.bytes(&plain.state_digest(DigestMode::ExactInternal).unwrap())
        .unwrap();
    w.u64(0).unwrap();
    w.finite_f32(plain.gravity().x).unwrap();
    w.finite_f32(plain.gravity().y).unwrap();
    let mut cfg = Vec::new();
    baryx_2d::core::binary::encode_solver_config(&mut cfg, SolverConfig::default()).unwrap();
    w.u32(cfg.len() as u32).unwrap();
    w.bytes(&cfg).unwrap();
    for _ in 0..9 {
        w.u64(0).unwrap();
    }
    let legacy = |kind, hybrid: bool| {
        let mut m = meta.clone();
        m.push(hybrid as u8);
        if hybrid {
            m.extend(50_000.0_f64.to_le_bytes());
            m.extend(0.0_f64.to_le_bytes());
        }
        let mut payload = Vec::new();
        append_section(&mut payload, u32::from_le_bytes(*b"META"), 1, &m).unwrap();
        append_section(&mut payload, u32::from_le_bytes(*b"EEXT"), 1, &[0; 4]).unwrap();
        let mut bytes = Vec::new();
        encode_frame(&mut bytes, kind, 0, &payload).unwrap();
        bytes
    };
    let mut w = World2d::new();
    w.create_body(BodyDesc2d::dynamic_at(Vec2::Y)).unwrap();
    let before = bytes!(w);
    assert!(
        w.decode_binary_state(&legacy(WorldKind::World2d, false))
            .is_err()
    );
    assert_eq!(bytes!(w), before);
    #[cfg(feature = "f64-world")]
    {
        let mut h = World2dF64::new();
        assert!(
            h.decode_binary_state(&legacy(WorldKind::World2dF64, true))
                .is_err()
        );
        assert_eq!(h.origin(), DVec2::ZERO);
    }
}

#[test]
fn min_thickness_scaled_shapes_and_negative_zero_round_trip() {
    let mut a = World2d::new();
    a.set_gravity(Vec2::new(-0.0, -9.81)).unwrap();
    let st = a.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let seg = Segment2d::try_new(Vec2::new(0.044_f32, 0.0), Vec2::new(0.0441_f32, 0.0)).unwrap();
    let scaled_seg = ScaledShape2d::try_new(Shape2d::Segment(seg), Vec2::splat(51.0)).unwrap();
    a.attach_shape(
        st,
        ShapeDesc2d::new(Shape2d::Scaled(std::sync::Arc::new(scaled_seg))),
    )
    .unwrap();
    let poly = Box2d::try_new(Vec2::splat(0.0025_f32))
        .unwrap()
        .to_polygon();
    let scaled_poly =
        ScaledShape2d::try_new(Shape2d::Polygon(poly), Vec2::splat(1.5672_f32)).unwrap();
    a.attach_shape(
        st,
        ShapeDesc2d::new(Shape2d::Scaled(std::sync::Arc::new(scaled_poly))),
    )
    .unwrap();

    let saved_neg_zero = bytes!(a);
    let mut b = World2d::new();
    b.decode_binary_state(&saved_neg_zero).unwrap();
    assert_eq!(
        a.state_digest(DigestMode::ExactInternal).unwrap(),
        b.state_digest(DigestMode::ExactInternal).unwrap()
    );
    assert_eq!(saved_neg_zero, bytes!(b));

    a.set_gravity(Vec2::new(0.0, -9.81)).unwrap();
    assert_eq!(saved_neg_zero, bytes!(a));
}

#[test]
fn usize_max_min_parallel_color_constraints_round_trips() {
    let cfg = SolverConfig {
        min_parallel_color_constraints: usize::MAX,
        ..SolverConfig::default()
    };
    let a = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();
    let saved = bytes!(a);
    let mut b = World2d::new();
    b.decode_binary_state(&saved).unwrap();
    assert_eq!(b.config().min_parallel_color_constraints, usize::MAX);
    assert_eq!(saved, bytes!(b));
}

#[test]
fn tiny_meta_cannot_reserve_unbounded_rollback_pools() {
    use baryx_foundation::BinaryLimitKind::{Bodies, Shapes, TotalBytes};
    let mut src = World2d::new();
    src.reserve_rollback_capacity(1, 1, 1, 0).unwrap();
    let frame = bytes!(src);
    let mut dst = World2d::new();
    let before = bytes!(dst);
    for (counts, bytes, expected) in [
        ([10_000_000_u64, 1, 1], 4096, Bodies),
        ([1, 10_000_000, 1], 4096, Shapes),
        ([1, 1, 10_000_000], 4096, TotalBytes),
        ([1, 1, u64::MAX], 4096, TotalBytes),
        ([1, 1, 4097], 16 << 20, TotalBytes),
        ([2, 1, 1], 4096, TotalBytes),
    ] {
        let forged = corrupt(&frame, WorldKind::World2d, b"META", |m| {
            assert_eq!(m[m.len() - 29], 4);
            let offset = m.len() - 24;
            for (chunk, n) in m[offset..].as_chunks_mut::<8>().0.iter_mut().zip(counts) {
                chunk.copy_from_slice(&n.to_le_bytes());
            }
        });
        let payload = decode_frame(&forged, WorldKind::World2d, BinaryLimits::default())
            .unwrap()
            .payload;
        let meta_end = 16 + u64::from_le_bytes(payload[8..16].try_into().unwrap()) as usize;
        let mut tiny = Vec::new();
        encode_frame(&mut tiny, WorldKind::World2d, 0, &payload[..meta_end]).unwrap();
        assert!(tiny.len() < 384);
        assert!(forged.len() < 1024);
        let limits = BinaryLimits {
            max_bodies: 8,
            max_shapes: 8,
            max_total_bytes: bytes,
            ..Default::default()
        };
        // Reject at META even without the topology, and reject the otherwise
        // complete frame before any rollback pool allocation.
        for input in [&tiny, &forged] {
            let result = dst.decode_binary_state_with_limits(input, limits);
            assert!(
                matches!(result, Err(PhysicsError::BinaryLimitExceeded { kind, .. }) if kind == expected),
                "{counts:?}: {result:?}"
            );
            assert_eq!(before, bytes!(dst));
        }
    }
}
