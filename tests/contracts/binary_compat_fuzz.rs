//! Frozen `BARYXWLD` v1 golden compatibility corpus, framing & OOM-bomb boundary matrices,
//! `BARYXMSH` hostile mesh blob corpus, real-extension mismatch atomicity, and deterministic
//! BLAKE3-reframed hostile mutation fuzzer.
//!
//! To intentionally regenerate all 5 frozen fixtures under `tests/fixtures/baryxwld_v1/`:
//! ```powershell
//! $env:BARYX_UPDATE_GOLDEN = '1'
//! cargo nextest run --locked --test contracts --all-features -- --ignored regenerate_golden_baryxwld_v1_fixtures
//! ```

use std::sync::Arc;

use baryx::core::scheduler::InlineScheduler;
use baryx::core::solver_sets::SolverConfig;
#[cfg(feature = "f64-world")]
use baryx::d2::World2dF64;
use baryx::d2::{
    BodyDesc2d, Box2d, Capsule2d, ChainSegment2d, Circle2d, ConvexPolygon2d, DigestMode,
    JointDesc2d, JointKind2d, OneWaySurface2d, ScaledShape2d, Segment2d, Shape2d, ShapeDesc2d,
    World2d,
};
#[cfg(feature = "f64-world")]
use baryx::d3::World3dF64;
use baryx::d3::{
    AngularMotor3d, AngularMotorSpring3d, BodyDesc3d, Box3d, Capsule3d, ConvexHull3d,
    CookedMeshBlob, Cylinder3d, HalfSpace3d, HeightField3d, JointDesc3d, JointDrive3d,
    JointFrame3d, ScaledShape3d, Shape3d, ShapeDesc3d, Sphere3d, SwingTwistJoint3d,
    TaperedCapsule3d, TriMesh3d, VoxelGrid3d, World3d,
};
use baryx::foundation::binary::{
    BinaryLimits, BinaryReader, BinaryWriter, MAGIC, SCHEMA_MAJOR, SCHEMA_MINOR, WorldKind,
    append_section, decode_frame, encode_frame,
};
use baryx::foundation::error::PhysicsError;
use baryx::foundation::hash::CanonicalHasher;
#[cfg(feature = "f64-world")]
use baryx::foundation::math::{DVec2, DVec3};
use baryx::foundation::math::{Quat, Transform2, Vec2, Vec3};
use baryx::foundation::simd::SimdMode;

use crate::DT;

const GOLDEN_2D: &[u8] = include_bytes!("../fixtures/baryxwld_v1/2d.baryxwld");
const LEGACY_V07_2D: &[u8] = include_bytes!("../fixtures/baryxwld_v1/legacy_v07_2d.baryxwld");
#[cfg(feature = "f64-world")]
const GOLDEN_2D_F64: &[u8] = include_bytes!("../fixtures/baryxwld_v1/2d_f64.baryxwld");
#[cfg(feature = "f64-world")]
const LEGACY_V07_2D_F64: &[u8] =
    include_bytes!("../fixtures/baryxwld_v1/legacy_v07_2d_f64.baryxwld");
const GOLDEN_3D: &[u8] = include_bytes!("../fixtures/baryxwld_v1/3d.baryxwld");
const LEGACY_V07_3D: &[u8] = include_bytes!("../fixtures/baryxwld_v1/legacy_v07_3d.baryxwld");
#[cfg(feature = "f64-world")]
const GOLDEN_3D_F64: &[u8] = include_bytes!("../fixtures/baryxwld_v1/3d_f64.baryxwld");
#[cfg(feature = "f64-world")]
const LEGACY_V07_3D_F64: &[u8] =
    include_bytes!("../fixtures/baryxwld_v1/legacy_v07_3d_f64.baryxwld");
#[cfg(all(
    feature = "character",
    feature = "vehicle",
    feature = "ragdoll",
    feature = "softbody",
    feature = "articulation"
))]
const GOLDEN_3D_EXTENSIONS: &[u8] =
    include_bytes!("../fixtures/baryxwld_v1/3d_extensions.baryxwld");

const MAX_GOLDEN_FIXTURE_BYTES: usize = 50_000;
const DEFAULT_FUZZ_ITERS: usize = 1_000;
const GRAVITY_2D: Vec2 = Vec2::new(0.0, -9.81);
const GRAVITY_3D: Vec3 = Vec3::new(0.0, -9.81, 0.0);

fn simd_modes() -> &'static [SimdMode] {
    #[cfg(target_arch = "x86_64")]
    {
        &[SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Avx2]
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        &[SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto]
    }
}

fn fuzz_iters() -> usize {
    std::env::var("BARYX_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_FUZZ_ITERS)
}

#[derive(Copy, Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() as usize) % upper
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
}

fn encode_2d(world: &World2d) -> Vec<u8> {
    let mut out = Vec::new();
    world
        .encode_binary_state(&mut out)
        .expect("2D encode must succeed");
    out
}

fn encode_3d(world: &World3d) -> Vec<u8> {
    let mut out = Vec::new();
    world
        .encode_binary_state(&mut out)
        .expect("3D encode must succeed");
    out
}

#[derive(Clone)]
struct RawSection {
    tag: u32,
    version: u16,
    reserved: u16,
    data: Vec<u8>,
}

fn split_sections(payload: &[u8]) -> Vec<RawSection> {
    let mut out = Vec::new();
    let mut r = BinaryReader::new(payload);
    while r.remaining() != 0 {
        let tag = r.u32().expect("section tag");
        let version = r.u16().expect("section version");
        let reserved = r.u16().expect("section reserved");
        let len = usize::try_from(r.u64().expect("section len")).expect("section len usize");
        let data = r.bytes(len).expect("section bytes").to_vec();
        out.push(RawSection {
            tag,
            version,
            reserved,
            data,
        });
    }
    out
}

fn pack_sections(sections: &[RawSection]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in sections {
        let mut w = BinaryWriter::new(&mut out);
        w.u32(s.tag).unwrap();
        w.u16(s.version).unwrap();
        w.u16(s.reserved).unwrap();
        w.u64(s.data.len() as u64).unwrap();
        w.bytes(&s.data).unwrap();
    }
    out
}

fn reframe_sections(kind: WorldKind, capabilities: u32, sections: &[RawSection]) -> Vec<u8> {
    let payload = pack_sections(sections);
    let mut out = Vec::new();
    encode_frame(&mut out, kind, capabilities, &payload).expect("reframe must succeed");
    out
}

fn assert_2d_all_finite(world: &World2d, ctx: &str) {
    world.visit_bodies(|id, tf: Transform2| {
        assert!(
            tf.p.is_finite() && tf.q.is_finite(),
            "{ctx}: non-finite 2D transform on {id:?}: {tf:?}"
        );
        if let Some((lin, ang)) = world.body_velocity(id) {
            assert!(
                lin.is_finite() && ang.is_finite(),
                "{ctx}: non-finite 2D velocity on {id:?}: lin={lin:?}, ang={ang}"
            );
        }
    });
}

fn assert_3d_all_finite(world: &World3d, ctx: &str) {
    world.visit_bodies(|id, pose| {
        assert!(
            pose.p.is_finite() && pose.q.is_finite(),
            "{ctx}: non-finite 3D pose on {id:?}: {pose:?}"
        );
        if let Some((lin, ang)) = world.body_velocity(id) {
            assert!(
                lin.is_finite() && ang.is_finite(),
                "{ctx}: non-finite 3D velocity on {id:?}: lin={lin:?}, ang={ang:?}"
            );
        }
    });
}

// ============================================================================
// 1. Deterministic Golden World Builders (5 compact BARYXWLD v1 fixtures)
// ============================================================================

fn build_2d_golden_world(simd_mode: SimdMode) -> World2d {
    let cfg = SolverConfig {
        simd_mode,
        ..SolverConfig::default()
    };
    let mut w = World2d::try_with_config(GRAVITY_2D, cfg).unwrap();

    // Exercise generational IdPool reuse so non-trivial generations are frozen.
    let ephemeral = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.0, 25.0)))
        .unwrap();
    w.attach_shape(
        ephemeral,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.25).unwrap())),
    )
    .unwrap();
    w.destroy_body(ephemeral).unwrap();

    // Static ground with Box + Segment + ChainSegment + Scaled reflection + Sensor.
    let ground = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -0.5)))
        .unwrap();
    let floor_shape = w
        .attach_shape(
            ground,
            ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(25.0, 0.5)).unwrap())),
        )
        .unwrap();
    w.set_one_way_surface(
        floor_shape,
        Some(OneWaySurface2d {
            normal: Vec2::Y,
            tolerance: 0.01,
        }),
    )
    .unwrap();

    let mut seg_desc = ShapeDesc2d::new(Shape2d::Segment(
        Segment2d::try_new(Vec2::new(-10.0, 0.5), Vec2::new(-7.0, 1.0)).unwrap(),
    ));
    seg_desc.local_transform.p = Vec2::new(0.0, 2.0);
    w.attach_shape(ground, seg_desc).unwrap();

    let mut chain_desc = ShapeDesc2d::new(Shape2d::ChainSegment(
        ChainSegment2d::try_new(
            Vec2::new(-14.0, 0.5),
            Vec2::new(-12.0, 0.5),
            Vec2::new(-10.0, 0.8),
            Vec2::new(-8.0, 1.2),
        )
        .unwrap(),
    ));
    chain_desc.local_transform.p = Vec2::new(0.0, 2.0);
    w.attach_shape(ground, chain_desc).unwrap();

    // Reflected scaled polygon on static ground.
    let pentagon = ConvexPolygon2d::try_from_points(
        &[
            Vec2::new(-0.4, -0.3),
            Vec2::new(0.4, -0.3),
            Vec2::new(0.5, 0.1),
            Vec2::new(0.0, 0.45),
            Vec2::new(-0.5, 0.1),
        ],
        0.0,
    )
    .unwrap();
    let mut scaled_desc = ShapeDesc2d::new(Shape2d::Scaled(Arc::new(
        ScaledShape2d::try_new(Shape2d::Polygon(pentagon), Vec2::new(-1.3, 1.15)).unwrap(),
    )));
    scaled_desc.local_transform.p = Vec2::new(9.0, 1.2);
    w.attach_shape(ground, scaled_desc).unwrap();

    // Resting/sleeping 2-box stack on the left.
    let box_shape = Shape2d::Box(Box2d::try_new(Vec2::new(0.45, 0.45)).unwrap());
    let stack_a = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-4.0, 0.45)))
        .unwrap();
    w.attach_shape(stack_a, ShapeDesc2d::new(box_shape.clone()))
        .unwrap();
    let stack_b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(-4.0, 1.35)))
        .unwrap();
    w.attach_shape(stack_b, ShapeDesc2d::new(box_shape.clone()))
        .unwrap();

    // Active (non-sleeping) dynamic bodies with Circle, Capsule, and ConvexPolygon shapes
    // ensuring active warm-started contact manifolds AND active sensor overlap.
    let active_box = w
        .create_body(BodyDesc2d {
            enable_sleep: false,
            user_data: 101,
            ..BodyDesc2d::dynamic_at(Vec2::new(0.0, 0.5))
        })
        .unwrap();
    let mut active_desc = ShapeDesc2d::new(Shape2d::Polygon(pentagon));
    active_desc.rolling_resistance = 0.04;
    active_desc.enable_hit_events = true;
    let active_shape = w.attach_shape(active_box, active_desc).unwrap();

    let mut sensor_desc = ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.8).unwrap()));
    sensor_desc.is_sensor = true;
    sensor_desc.local_transform.p = Vec2::new(0.0, 1.0);
    w.attach_shape(ground, sensor_desc).unwrap();

    let capsule_body = w
        .create_body(BodyDesc2d {
            enable_sleep: false,
            ..BodyDesc2d::dynamic_at(Vec2::new(2.0, 0.6))
        })
        .unwrap();
    w.attach_shape(
        capsule_body,
        ShapeDesc2d::new(Shape2d::Capsule(
            Capsule2d::try_vertical(0.25, 0.2).unwrap(),
        )),
    )
    .unwrap();

    // Joints: Revolute (motor + limit), Distance, Prismatic (motor + limit).
    let rev_bob = w
        .create_body(BodyDesc2d {
            enable_sleep: false,
            ..BodyDesc2d::dynamic_at(Vec2::new(4.5, 4.0))
        })
        .unwrap();
    w.attach_shape(
        rev_bob,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.35).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d {
        kind: JointKind2d::Revolute {
            local_anchor_a: Vec2::new(4.0, 4.5),
            local_anchor_b: Vec2::new(-0.5, 0.0),
            reference_angle: 0.0,
            enable_limit: true,
            lower_angle: -1.0,
            upper_angle: 1.0,
            enable_motor: true,
            motor_speed: 0.4,
            max_motor_torque: 12.0,
            max_friction_torque: 0.0,
        },
        ..JointDesc2d::revolute(ground, rev_bob, Vec2::new(4.0, 4.5), Vec2::new(-0.5, 0.0))
    })
    .unwrap();

    let dist_bob = w
        .create_body(BodyDesc2d {
            enable_sleep: false,
            ..BodyDesc2d::dynamic_at(Vec2::new(6.2, 3.6))
        })
        .unwrap();
    w.attach_shape(
        dist_bob,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.3).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d::distance(
        ground,
        dist_bob,
        Vec2::new(6.0, 5.5),
        Vec2::ZERO,
        1.5,
    ))
    .unwrap();

    let pris_bob = w
        .create_body(BodyDesc2d {
            enable_sleep: false,
            ..BodyDesc2d::dynamic_at(Vec2::new(8.0, 4.0))
        })
        .unwrap();
    w.attach_shape(pris_bob, ShapeDesc2d::new(box_shape))
        .unwrap();
    w.create_joint(JointDesc2d {
        kind: JointKind2d::Prismatic {
            local_anchor_a: Vec2::new(8.0, 4.5),
            local_anchor_b: Vec2::ZERO,
            local_axis_a: Vec2::X,
            reference_angle: 0.0,
            enable_limit: true,
            lower_translation: -0.75,
            upper_translation: 0.75,
            enable_motor: true,
            motor_speed: 0.25,
            max_motor_force: 8.0,
        },
        ..JointDesc2d::weld(ground, pris_bob, Vec2::new(8.0, 4.5), Vec2::ZERO)
    })
    .unwrap();

    for _ in 0..75 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    assert_eq!(
        w.is_body_awake(stack_a),
        Some(false),
        "2D resting stack must sleep"
    );
    assert_eq!(
        w.is_body_awake(stack_b),
        Some(false),
        "2D upper stack box must sleep"
    );
    assert_eq!(w.is_body_awake(active_box), Some(true));
    let mut has_warm_contact = false;
    w.visit_contact_manifolds(|a, b, m| {
        if a == active_shape || b == active_shape {
            has_warm_contact |= m.points().iter().any(|p| p.normal_impulse > 0.0);
        }
    });
    assert!(
        has_warm_contact,
        "2D golden scene must have warm-started contact impulse"
    );
    w.sync_queries().unwrap();
    w
}

#[cfg(feature = "f64-world")]
fn build_2d_f64_golden_world(simd_mode: SimdMode) -> World2dF64 {
    let origin = DVec2::new(100_000.0, -50_000.0);
    let cfg = SolverConfig {
        simd_mode,
        ..SolverConfig::default()
    };
    let mut w = World2dF64::try_with_origin(origin, GRAVITY_2D, cfg).unwrap();

    let ground = w
        .create_body(BodyDesc2d::static_at(origin.offset(Vec2::new(0.0, -0.5))))
        .unwrap();
    w.attach_shape(
        ground,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(15.0, 0.5)).unwrap())),
    )
    .unwrap();

    let box_a = w
        .create_body(BodyDesc2d::dynamic_at(origin.offset(Vec2::new(-1.5, 0.55))))
        .unwrap();
    w.attach_shape(
        box_a,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::splat(0.45)).unwrap())),
    )
    .unwrap();

    let ball_b = w
        .create_body(BodyDesc2d::dynamic_at(origin.offset(Vec2::new(1.2, 2.4))))
        .unwrap();
    w.attach_shape(
        ball_b,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
    )
    .unwrap();

    w.create_joint(JointDesc2d::distance(
        ground,
        ball_b,
        Vec2::new(1.0, 4.0),
        Vec2::ZERO,
        1.4,
    ))
    .unwrap();

    for _ in 0..18 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    w.rebase_local_origin(DVec2::new(0.375, -0.125)).unwrap();
    for _ in 0..6 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    w.sync_queries().unwrap();
    w
}

fn build_3d_golden_world(simd_mode: SimdMode) -> World3d {
    let cfg = SolverConfig {
        simd_mode,
        ..SolverConfig::default()
    };
    let mut w = World3d::try_with_config(GRAVITY_3D, cfg).unwrap();

    // Generational slot reuse.
    let gone = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 20.0, 0.0)))
        .unwrap();
    w.attach_shape(
        gone,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.3).unwrap())),
    )
    .unwrap();
    w.destroy_body(gone).unwrap();

    // Static HalfSpace floor + sensor + compact TriMesh + 4x4 HeightField + 2x2x2 VoxelGrid.
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let floor_shape = w
        .attach_shape(
            ground,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();

    let mut sensor_desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.9).unwrap()));
    sensor_desc.is_sensor = true;
    sensor_desc.local_transform.p = Vec3::new(0.0, 0.6, 0.0);
    w.attach_shape(ground, sensor_desc).unwrap();

    // Compact 2-triangle ramp mesh with 1 ghost triangle.
    let mesh = Arc::new(
        TriMesh3d::try_new_with_ghost_halo(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(2.0, 0.6, 2.0),
                Vec3::new(0.0, 0.6, 2.0),
            ],
            vec![[0, 3, 2], [0, 2, 1]],
            vec![[
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(2.0, 0.6, 2.0),
                Vec3::new(3.0, 0.0, 1.0),
            ]],
        )
        .unwrap(),
    );
    let mut mesh_desc = ShapeDesc3d::new(Shape3d::TriMesh(mesh));
    mesh_desc.local_transform.p = Vec3::new(8.0, 0.0, -4.0);
    w.attach_shape(ground, mesh_desc).unwrap();

    // Compact 4x4 HeightField (9 cells, 1 hole, cell materials).
    let hf = Arc::new(
        HeightField3d::try_new(
            4,
            4,
            Vec3::new(1.0, 1.0, 1.0),
            vec![
                0.0, 0.05, 0.08, 0.0, 0.04, 0.15, 0.12, 0.02, 0.02, 0.10, 0.06, 0.0, 0.0, 0.02,
                0.01, 0.0,
            ],
            Some(vec![0b0001_0000, 0]),
            Some(vec![1, 1, 2, 1, 2, 2, 3, 3, 1]),
        )
        .unwrap(),
    );
    let mut hf_desc = ShapeDesc3d::new(Shape3d::HeightField(hf));
    hf_desc.local_transform.p = Vec3::new(12.0, 0.0, -4.0);
    w.attach_shape(ground, hf_desc).unwrap();

    // Compact 2x2x2 VoxelGrid.
    let vox = Arc::new(
        VoxelGrid3d::try_new(
            [2, 2, 2],
            Vec3::splat(0.5),
            vec![0b0011_0111],
            Some(vec![1, 2, 1, 0, 2, 2, 0, 0]),
        )
        .unwrap(),
    );
    let mut vox_desc = ShapeDesc3d::new(Shape3d::Voxels(vox));
    vox_desc.local_transform.p = Vec3::new(17.0, 0.0, -4.0);
    w.attach_shape(ground, vox_desc).unwrap();

    // Active dynamic body resting on HalfSpace inside sensor (warm contacts + sensor overlap).
    let active = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.5, 0.0)))
        .unwrap();
    let active_shape = w
        .attach_shape(
            active,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    w.set_body_can_sleep(active, false).unwrap();

    // Sleeping island (box resting cleanly on HalfSpace).
    let sleeper = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(-3.5, 0.5, 0.0)))
        .unwrap();
    w.attach_shape(
        sleeper,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
    )
    .unwrap();

    // Mixed primitives: Capsule, Cylinder, TaperedCapsule, plus asymmetric ConvexHull3d
    // with BOTH negative-determinant (odd reflections) and positive-determinant (even) scales.
    let asym_hull = Arc::new(
        ConvexHull3d::try_from_points(
            &[
                Vec3::new(-0.35, -0.25, -0.3),
                Vec3::new(0.45, -0.25, -0.25),
                Vec3::new(0.3, -0.25, 0.4),
                Vec3::new(-0.3, -0.25, 0.35),
                Vec3::new(-0.1, 0.4, -0.15),
                Vec3::new(0.25, 0.35, 0.2),
            ],
            0.0,
        )
        .unwrap(),
    );
    let mixed_shapes = [
        Shape3d::Capsule(Capsule3d::try_vertical(0.35, 0.2).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.35, 0.35).unwrap()),
        Shape3d::TaperedCapsule(TaperedCapsule3d::try_vertical(0.3, 0.32, 0.18).unwrap()),
        Shape3d::ConvexHull(Arc::clone(&asym_hull)),
        // Negative-determinant (det < 0): 1-axis reflection and 3-axis inversion.
        Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(
                Shape3d::ConvexHull(Arc::clone(&asym_hull)),
                Vec3::new(-1.15, 1.0, 1.05),
            )
            .unwrap(),
        )),
        Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(
                Shape3d::ConvexHull(Arc::clone(&asym_hull)),
                Vec3::new(-1.05, -1.1, -1.2),
            )
            .unwrap(),
        )),
        // Positive-determinant double reflection (det > 0).
        Shape3d::Scaled(Arc::new(
            ScaledShape3d::try_new(Shape3d::ConvexHull(asym_hull), Vec3::new(-1.1, -1.0, 1.15))
                .unwrap(),
        )),
    ];
    for (i, shape) in mixed_shapes.into_iter().enumerate() {
        let b = w
            .create_body(BodyDesc3d::dynamic_at(Vec3::new(
                -6.0 + (i as f32) * 2.2,
                0.7,
                4.0,
            )))
            .unwrap();
        w.attach_shape(b, ShapeDesc3d::new(shape)).unwrap();
    }

    // Joints: SwingTwist (with motor), Fixed, Revolute (hinge with limits+drive), Breakable Fixed.
    let anchor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(4.0, 3.5, 0.0)))
        .unwrap();
    let cube = Shape3d::Box(Box3d::try_new(Vec3::splat(0.3)).unwrap());

    let st_body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(4.0, 2.5, 0.0)))
        .unwrap();
    w.attach_shape(st_body, ShapeDesc3d::new(cube.clone()))
        .unwrap();
    w.set_body_can_sleep(st_body, false).unwrap();
    let st_motor = AngularMotor3d {
        target_orientation: Quat::from_axis_angle(Vec3::Y, 0.25),
        target_angular_velocity: Vec3::ZERO,
        swing: AngularMotorSpring3d {
            frequency: 4.0,
            damping_ratio: 0.7,
            max_torque: 25.0,
        },
        twist: AngularMotorSpring3d {
            frequency: 4.0,
            damping_ratio: 0.7,
            max_torque: 15.0,
        },
    };
    w.create_joint(JointDesc3d::swing_twist(
        anchor,
        st_body,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.0, -0.5, 0.0),
            local_anchor_b: Vec3::new(0.0, 0.5, 0.0),
            ..Default::default()
        },
        SwingTwistJoint3d::new(0.6, 0.45, -0.5, 0.5).with_motor(st_motor),
    ))
    .unwrap();

    let fixed_body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(5.5, 3.5, 0.0)))
        .unwrap();
    w.attach_shape(fixed_body, ShapeDesc3d::new(cube.clone()))
        .unwrap();
    w.create_joint(JointDesc3d::fixed(
        anchor,
        fixed_body,
        JointFrame3d {
            local_anchor_a: Vec3::new(1.5, 0.0, 0.0),
            local_anchor_b: Vec3::ZERO,
            ..Default::default()
        },
    ))
    .unwrap();

    let hinge_body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(7.0, 2.8, 0.0)))
        .unwrap();
    w.attach_shape(hinge_body, ShapeDesc3d::new(cube.clone()))
        .unwrap();
    w.set_body_can_sleep(hinge_body, false).unwrap();
    w.create_joint(JointDesc3d::revolute(
        anchor,
        hinge_body,
        JointFrame3d {
            local_anchor_a: Vec3::new(3.0, -0.2, 0.0),
            local_anchor_b: Vec3::new(0.0, 0.5, 0.0),
            ..Default::default()
        },
        Some((-0.8, 0.8)),
        Some(JointDrive3d {
            speed: 0.3,
            max_effort: 10.0,
        }),
    ))
    .unwrap();

    let breakable_body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(2.5, 3.5, 0.0)))
        .unwrap();
    w.attach_shape(breakable_body, ShapeDesc3d::new(cube))
        .unwrap();
    w.create_joint(
        JointDesc3d::fixed(
            anchor,
            breakable_body,
            JointFrame3d {
                local_anchor_a: Vec3::new(-1.5, 0.0, 0.0),
                local_anchor_b: Vec3::ZERO,
                ..Default::default()
            },
        )
        .with_break_force(150.0)
        .with_break_torque(120.0),
    )
    .unwrap();

    for _ in 0..60 {
        w.step(DT).unwrap();
    }
    w.set_body_sleeping(sleeper, true).unwrap();
    assert_eq!(w.is_body_awake(sleeper), Some(false));
    assert_eq!(w.is_body_awake(active), Some(true));
    assert!(
        w.manifold_count(floor_shape, active_shape) > 0,
        "3D golden scene must have active contact manifold"
    );
    w.sync_queries().unwrap();
    w
}

#[cfg(feature = "f64-world")]
fn build_3d_f64_golden_world(simd_mode: SimdMode) -> World3dF64 {
    let base = DVec3::new(100_000.0, 250.0, -75_000.0);
    let cfg = SolverConfig {
        simd_mode,
        ..SolverConfig::default()
    };
    let mut w = World3dF64::try_with_config(GRAVITY_3D, cfg).unwrap();

    let ground = w.create_body(BodyDesc3d::static_at(base)).unwrap();
    w.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
        )),
    )
    .unwrap();

    let body_a = w
        .create_body(BodyDesc3d::dynamic_at(base + DVec3::new(0.0, 0.6, 0.0)))
        .unwrap();
    w.attach_shape(
        body_a,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.45)).unwrap())),
    )
    .unwrap();

    let body_b = w
        .create_body(BodyDesc3d::dynamic_at(base + DVec3::new(2.0, 2.2, 0.0)))
        .unwrap();
    w.attach_shape(
        body_b,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap())),
    )
    .unwrap();

    w.create_joint(JointDesc3d::revolute(
        ground,
        body_b,
        JointFrame3d {
            local_anchor_a: Vec3::new(2.0, 3.0, 0.0),
            local_anchor_b: Vec3::new(0.0, 0.8, 0.0),
            ..Default::default()
        },
        Some((-1.0, 1.0)),
        None,
    ))
    .unwrap();

    // Rebase local coordinates near 100 km and step a few frames.
    w.shift_origin(base).unwrap();
    for _ in 0..20 {
        w.step(DT).unwrap();
    }
    w.sync_queries().unwrap();
    w
}

#[cfg(all(
    feature = "character",
    feature = "vehicle",
    feature = "ragdoll",
    feature = "softbody",
    feature = "articulation"
))]
mod ext_scene {
    use super::*;
    use baryx::character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
    use baryx::d3::{
        ArticulationJoint, ArticulationTree, Base, BodyPose3d, CommandBuffer3d,
        CustomConstraintRegistry3d, Drive, JointState, LinkBody, Transform3,
    };
    use baryx::ragdoll::{
        RagdollAsset3d, RagdollBoneDesc3d, RagdollDrive3d, RagdollJointDesc3d,
        RagdollJointLimits3d, RagdollMaterial3d, RagdollMode, RagdollPool3d,
    };
    use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
    use baryx::vehicle::{VehicleController3d, VehicleDesc3d, VehicleInput, WheelDesc3d};

    pub const VEHICLE_ORDER: u32 = 202;

    pub fn compact_ragdoll_asset() -> RagdollAsset3d {
        let mat = RagdollMaterial3d::default();
        let drive = RagdollDrive3d {
            stiffness: 200.0,
            damping: 30.0,
            max_torque: 120.0,
        };
        let pelvis = RagdollBoneDesc3d {
            parent: None,
            bind_pose: Transform3::default(),
            shape: Shape3d::Capsule(Capsule3d::try_vertical(0.18, 0.14).unwrap()),
            shape_local_pose: Transform3::default(),
            density: 1000.0,
            material: mat,
            joint: None,
        };
        let torso = RagdollBoneDesc3d {
            parent: Some(0),
            bind_pose: Transform3 {
                p: Vec3::new(0.0, 0.42, 0.0),
                q: Quat::IDENTITY,
            },
            shape: Shape3d::Capsule(Capsule3d::try_vertical(0.2, 0.14).unwrap()),
            shape_local_pose: Transform3::default(),
            density: 1000.0,
            material: mat,
            joint: Some(RagdollJointDesc3d {
                parent_frame: Transform3 {
                    p: Vec3::new(0.0, 0.21, 0.0),
                    q: Quat::IDENTITY,
                },
                child_frame: Transform3 {
                    p: Vec3::new(0.0, -0.21, 0.0),
                    q: Quat::IDENTITY,
                },
                limits: RagdollJointLimits3d::SwingTwist {
                    swing: 0.45,
                    twist: (-0.35, 0.35),
                },
                drive,
                max_friction_torque: 0.0,
            }),
        };
        let head = RagdollBoneDesc3d {
            parent: Some(1),
            bind_pose: Transform3 {
                p: Vec3::new(0.0, 0.36, 0.0),
                q: Quat::IDENTITY,
            },
            shape: Shape3d::Sphere(Sphere3d::try_new(0.13).unwrap()),
            shape_local_pose: Transform3::default(),
            density: 1000.0,
            material: mat,
            joint: Some(RagdollJointDesc3d {
                parent_frame: Transform3 {
                    p: Vec3::new(0.0, 0.20, 0.0),
                    q: Quat::IDENTITY,
                },
                child_frame: Transform3 {
                    p: Vec3::new(0.0, -0.16, 0.0),
                    q: Quat::IDENTITY,
                },
                limits: RagdollJointLimits3d::EllipticalSwingTwist {
                    normal_cone: 0.5,
                    plane_cone: 0.45,
                    twist: (-0.5, 0.5),
                },
                drive,
                max_friction_torque: 0.0,
            }),
        };
        RagdollAsset3d::new(vec![pelvis, torso, head], &[]).unwrap()
    }

    pub fn compact_vehicle_desc() -> VehicleDesc3d {
        let mut fl = WheelDesc3d::new(Vec3::new(-0.8, 0.0, 1.2));
        fl.steer = true;
        let mut fr = WheelDesc3d::new(Vec3::new(0.8, 0.0, 1.2));
        fr.steer = true;
        let rl = WheelDesc3d::new(Vec3::new(-0.8, 0.0, -1.2));
        let rr = WheelDesc3d::new(Vec3::new(0.8, 0.0, -1.2));
        VehicleDesc3d::new(vec![fl, fr, rl, rr])
    }

    pub struct ExtensionsScene3d {
        pub world: World3d,
        pub character: CharacterVirtual3d<Vec3>,
        pub char_cmds: CommandBuffer3d<Vec3>,
        pub vehicle: VehicleController3d<Vec3>,
        pub softbody: SoftBodyController3d<Vec3>,
        pub ragdoll_pool: RagdollPool3d<Vec3>,
        pub ragdoll_slot: usize,
    }

    impl ExtensionsScene3d {
        pub fn build_base(simd_mode: SimdMode) -> Self {
            let cfg = SolverConfig {
                simd_mode,
                ..SolverConfig::default()
            };
            let mut world = World3d::try_with_config(GRAVITY_3D, cfg).unwrap();

            // Static floor.
            let floor = world
                .create_body(BodyDesc3d::static_at(Vec3::ZERO))
                .unwrap();
            world
                .attach_shape(
                    floor,
                    ShapeDesc3d::new(Shape3d::HalfSpace(
                        HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
                    )),
                )
                .unwrap();

            // Host-owned character with kinematic proxy.
            let char_pos = Vec3::new(-4.0, 0.9, 0.0);
            let char_proxy = world
                .create_body(BodyDesc3d::kinematic_at(char_pos))
                .unwrap();
            world
                .attach_shape(
                    char_proxy,
                    ShapeDesc3d::new(Shape3d::Capsule(
                        Capsule3d::try_vertical(0.45, 0.3).unwrap(),
                    )),
                )
                .unwrap();
            let char_settings = CharacterSettings3d {
                enable_inner_body: Some(char_proxy),
                ..Default::default()
            };
            let character = CharacterVirtual3d::new(char_settings, char_pos).unwrap();

            // World-owned vehicle block.
            let chassis = world
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 0.85, 0.0)))
                .unwrap();
            let mut hull = ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(0.8, 0.25, 1.45)).unwrap(),
            ));
            hull.density = 500.0;
            world.attach_shape(chassis, hull).unwrap();
            let vehicle = VehicleController3d::register(
                &mut world,
                VEHICLE_ORDER,
                chassis,
                compact_vehicle_desc(),
            )
            .unwrap();

            // 3. SoftBodyController3d (compact 3x3 cloth grid).
            let cloth_asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.3, 0.08, 1e-5, 1e-3).unwrap();
            let mut softbody = SoftBodyController3d::new(
                cloth_asset,
                BodyPose3d::new(Vec3::new(4.0, 2.2, 0.0), Quat::IDENTITY),
                SoftBodyConfig3d::default(),
            )
            .unwrap();
            softbody.set_wind(Vec3::new(0.4, 0.0, 0.8)).unwrap();

            // 4. RagdollPool3d (compact 3-bone active-drive ragdoll).
            let asset = compact_ragdoll_asset();
            let park = BodyPose3d::new(Vec3::new(9.0, 2.0, 4.0), Quat::IDENTITY);
            let mut ragdoll_pool = RagdollPool3d::new(&mut world, asset.clone(), 1, park).unwrap();
            let spawn_pose = BodyPose3d::new(Vec3::new(8.0, 1.2, 0.0), Quat::IDENTITY);
            let mut poses = vec![spawn_pose; asset.bones().len()];
            asset.write_bind_poses(spawn_pose, &mut poses).unwrap();
            let ragdoll_slot = ragdoll_pool
                .spawn(
                    &mut world,
                    RagdollMode::ActiveDrive {
                        stiffness: 140.0,
                        damping: 18.0,
                        max_torque: 60.0,
                    },
                    &poses,
                    &poses,
                    DT,
                )
                .unwrap();
            let local_bind: Vec<Transform3> = asset.bones().iter().map(|b| b.bind_pose).collect();
            ragdoll_pool
                .set_active_target(ragdoll_slot, &local_bind)
                .unwrap();

            // 5. ArticulationTree (reduced-coordinate links with attached shapes).
            let mut tree = ArticulationTree::new(Base::Fixed, Transform3::default()).unwrap();
            tree.add_link(
                0,
                Transform3 {
                    p: Vec3::new(0.0, -0.5, 0.0),
                    q: Quat::IDENTITY,
                },
                LinkBody::from_diagonal(2.0, Vec3::ZERO, Vec3::splat(0.3)),
                ArticulationJoint::Revolute {
                    axis: Vec3::Z,
                    limits: Some((-1.2, 1.2)),
                    drive: Some(Drive {
                        stiffness: 25.0,
                        damping: 3.0,
                        max_force: 80.0,
                        ..Default::default()
                    }),
                },
                JointState::default(),
            )
            .unwrap();
            tree.add_link(
                1,
                Transform3 {
                    p: Vec3::new(0.6, 0.0, 0.0),
                    q: Quat::IDENTITY,
                },
                LinkBody::from_diagonal(1.5, Vec3::ZERO, Vec3::splat(0.2)),
                ArticulationJoint::Spherical {
                    swing_limit: Some(0.75),
                    twist_limit: Some((-0.5, 0.5)),
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
            let art_id = world
                .create_articulation_at(tree, Vec3::new(-8.0, 2.5, 0.0))
                .unwrap();
            let link1 = world.articulation_link(art_id, 1).unwrap();
            let link2 = world.articulation_link(art_id, 2).unwrap();
            world
                .attach_articulation_shape(
                    link1,
                    ShapeDesc3d::new(Shape3d::Capsule(
                        Capsule3d::try_vertical(0.25, 0.14).unwrap(),
                    )),
                )
                .unwrap();
            world
                .attach_articulation_shape(
                    link2,
                    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.22).unwrap())),
                )
                .unwrap();

            world.sync_queries().unwrap();

            Self {
                world,
                character,
                char_cmds: CommandBuffer3d::default(),
                vehicle,
                softbody,
                ragdoll_pool,
                ragdoll_slot,
            }
        }

        pub fn step_tick(&mut self, tick: usize, drive_sign: f32) {
            let speed = 1.6 * drive_sign;
            self.character
                .set_relative_velocity(Vec3::new(speed, 0.0, 0.35 * drive_sign))
                .unwrap();
            {
                let view = self.world.query_view().unwrap();
                self.character
                    .extended_update(
                        DT,
                        GRAVITY_3D,
                        UpdateSettings::default(),
                        &view,
                        &mut self.char_cmds,
                    )
                    .unwrap();
            }
            self.world
                .apply_batch_ordered(std::slice::from_mut(&mut self.char_cmds))
                .unwrap();

            let v_input = VehicleInput {
                throttle: if drive_sign > 0.0 { 0.45 } else { 0.15 },
                steer: if tick % 6 < 3 { 0.12 } else { -0.08 },
                ..Default::default()
            };
            self.vehicle
                .prepare_step(&mut self.world, DT, v_input)
                .unwrap();
            self.ragdoll_pool.prepare_step(&mut self.world, DT).unwrap();
            self.softbody.step(&mut self.world, DT).unwrap();
            self.world.step(DT).unwrap();
            self.world.sync_queries().unwrap();
        }

        pub fn registry(&self) -> CustomConstraintRegistry3d {
            let mut reg = CustomConstraintRegistry3d::new();
            self.vehicle.register_codec(&mut reg).unwrap();
            reg
        }

        pub fn encode(&self) -> Vec<u8> {
            let mut out = Vec::new();
            let reg = self.registry();
            self.world
                .encode_binary_state_with_registry(&mut out, &reg)
                .unwrap();
            out
        }

        pub fn decode(&mut self, bytes: &[u8]) -> Result<(), PhysicsError> {
            let reg = self.registry();
            let ordinal = self.vehicle.constraint_id().raw();
            self.world.decode_binary_state_with_registry(bytes, &reg)?;
            let key = self
                .world
                .constraint_handle(ordinal)
                .ok_or(PhysicsError::InvalidHandle)?;
            self.vehicle = VehicleController3d::rebind(&self.world, key, Default::default())?;
            Ok(())
        }

        pub fn build_golden(simd_mode: SimdMode) -> Self {
            let mut scene = Self::build_base(simd_mode);
            for tick in 0..10 {
                scene.step_tick(tick, 1.0);
            }
            scene
        }
    }
}

// ============================================================================
// 2. Deterministic Fixture Regenerator (gated behind #[ignore] + env var)
// ============================================================================

#[cfg(all(
    feature = "f64-world",
    feature = "character",
    feature = "vehicle",
    feature = "ragdoll",
    feature = "softbody",
    feature = "articulation"
))]
#[test]
#[ignore = "Manual golden fixture regenerator; set BARYX_UPDATE_GOLDEN=1 to write fixtures"]
fn regenerate_golden_baryxwld_v1_fixtures() {
    if std::env::var("BARYX_UPDATE_GOLDEN").as_deref() != Ok("1") {
        return;
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("baryxwld_v1");
    std::fs::create_dir_all(&dir).unwrap();

    let mut b2d = Vec::new();
    build_2d_golden_world(SimdMode::Scalar4)
        .encode_binary_state(&mut b2d)
        .unwrap();
    let mut b2d_f64 = Vec::new();
    build_2d_f64_golden_world(SimdMode::Scalar4)
        .encode_binary_state(&mut b2d_f64)
        .unwrap();
    let mut b3d = Vec::new();
    build_3d_golden_world(SimdMode::Scalar4)
        .encode_binary_state(&mut b3d)
        .unwrap();
    let mut b3d_f64 = Vec::new();
    build_3d_f64_golden_world(SimdMode::Scalar4)
        .encode_binary_state(&mut b3d_f64)
        .unwrap();
    let b3d_ext = ext_scene::ExtensionsScene3d::build_golden(SimdMode::Scalar4).encode();

    for (name, bytes) in [
        ("2d.baryxwld", &b2d),
        ("2d_f64.baryxwld", &b2d_f64),
        ("3d.baryxwld", &b3d),
        ("3d_f64.baryxwld", &b3d_f64),
        ("3d_extensions.baryxwld", &b3d_ext),
    ] {
        assert!(
            bytes.len() < MAX_GOLDEN_FIXTURE_BYTES,
            "fixture {name} exceeded {MAX_GOLDEN_FIXTURE_BYTES} bytes: {}",
            bytes.len()
        );
        std::fs::write(dir.join(name), bytes).unwrap();
    }
}

// ============================================================================
// 3. Frozen Golden Decode, Canonical Re-Encode & Cross-SIMD Parity Tests
// ============================================================================

#[test]
fn legacy_v07_baryxwld_v1_fixtures_decode_reencode_validate_and_replay() {
    // Frozen v0.7.0 wire frames must continue to decode cleanly, re-encode byte-for-byte,
    // satisfy live invariants, and replay bit-identically across all SIMD modes.
    let mut worlds2: Vec<(SimdMode, World2d)> = simd_modes()
        .iter()
        .map(|&mode| {
            let mut w = World2d::try_with_config(
                GRAVITY_2D,
                SolverConfig {
                    simd_mode: mode,
                    ..SolverConfig::default()
                },
            )
            .unwrap();
            w.decode_binary_state(LEGACY_V07_2D).unwrap();
            w.validate_invariants().unwrap();
            assert_eq!(encode_2d(&w), LEGACY_V07_2D, "legacy v0.7 2D {mode:?}");
            (mode, w)
        })
        .collect();
    let mut worlds3: Vec<(SimdMode, World3d)> = simd_modes()
        .iter()
        .map(|&mode| {
            let mut w = World3d::try_with_config(
                GRAVITY_3D,
                SolverConfig {
                    simd_mode: mode,
                    ..SolverConfig::default()
                },
            )
            .unwrap();
            w.decode_binary_state(LEGACY_V07_3D).unwrap();
            w.validate_invariants().unwrap();
            assert_eq!(encode_3d(&w), LEGACY_V07_3D, "legacy v0.7 3D {mode:?}");
            (mode, w)
        })
        .collect();
    for tick in 1..=10 {
        for (_, w) in &mut worlds2 {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            w.validate_invariants().unwrap();
        }
        let ref2 = worlds2[0]
            .1
            .state_digest(DigestMode::ExactInternal)
            .unwrap();
        for (mode, w) in &worlds2[1..] {
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                ref2,
                "legacy v0.7 2D replay {mode:?} tick {tick}"
            );
        }
        for (_, w) in &mut worlds3 {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            w.validate_invariants().unwrap();
        }
        let ref3 = worlds3[0]
            .1
            .state_digest(DigestMode::ExactInternal)
            .unwrap();
        for (mode, w) in &worlds3[1..] {
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                ref3,
                "legacy v0.7 3D replay {mode:?} tick {tick}"
            );
        }
    }
    #[cfg(feature = "f64-world")]
    {
        for &mode in simd_modes() {
            let mut w2 = World2dF64::try_with_config(
                GRAVITY_2D,
                SolverConfig {
                    simd_mode: mode,
                    ..SolverConfig::default()
                },
            )
            .unwrap();
            w2.decode_binary_state(LEGACY_V07_2D_F64).unwrap();
            w2.validate_invariants().unwrap();
            let mut out2 = Vec::new();
            w2.encode_binary_state(&mut out2).unwrap();
            assert_eq!(out2, LEGACY_V07_2D_F64, "legacy v0.7 2D f64 {mode:?}");

            let mut w3 = World3dF64::try_with_config(
                GRAVITY_3D,
                SolverConfig {
                    simd_mode: mode,
                    ..SolverConfig::default()
                },
            )
            .unwrap();
            w3.decode_binary_state(LEGACY_V07_3D_F64).unwrap();
            w3.validate_invariants().unwrap();
            let mut out3 = Vec::new();
            w3.encode_binary_state(&mut out3).unwrap();
            assert_eq!(out3, LEGACY_V07_3D_F64, "legacy v0.7 3D f64 {mode:?}");
        }
    }
}

#[test]
fn golden_2d_v1_decode_reencode_and_simd_parity() {
    assert!(GOLDEN_2D.starts_with(MAGIC));
    assert!(
        GOLDEN_2D.len() < MAX_GOLDEN_FIXTURE_BYTES,
        "2d.baryxwld too large: {} bytes",
        GOLDEN_2D.len()
    );

    let mut fresh = build_2d_golden_world(SimdMode::Scalar4);
    assert_eq!(
        encode_2d(&fresh),
        GOLDEN_2D,
        "2d.baryxwld drifted from deterministic generator"
    );

    let mut decoded_worlds: Vec<(SimdMode, World2d)> = simd_modes()
        .iter()
        .map(|&mode| {
            let mut w = World2d::try_with_config(
                GRAVITY_2D,
                SolverConfig {
                    simd_mode: mode,
                    ..SolverConfig::default()
                },
            )
            .unwrap();
            w.decode_binary_state(GOLDEN_2D).unwrap();
            assert_eq!(
                encode_2d(&w),
                GOLDEN_2D,
                "2D canonical re-encode mismatch under {mode:?}"
            );
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                fresh.state_digest(DigestMode::ExactInternal).unwrap(),
                "2D initial digest mismatch under {mode:?}"
            );
            (mode, w)
        })
        .collect();

    for tick in 1..=10 {
        fresh.step_with_scheduler(DT, &InlineScheduler).unwrap();
        let expected = fresh.state_digest(DigestMode::ExactInternal).unwrap();
        for (mode, w) in &mut decoded_worlds {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                expected,
                "2D golden diverged under {mode:?} at tick {tick}"
            );
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn golden_2d_f64_v1_decode_reencode_and_simd_parity() {
    assert!(GOLDEN_2D_F64.starts_with(MAGIC));
    assert!(
        GOLDEN_2D_F64.len() < MAX_GOLDEN_FIXTURE_BYTES,
        "2d_f64.baryxwld too large: {} bytes",
        GOLDEN_2D_F64.len()
    );

    let mut fresh = build_2d_f64_golden_world(SimdMode::Scalar4);
    let mut fresh_bytes = Vec::new();
    fresh.encode_binary_state(&mut fresh_bytes).unwrap();
    assert_eq!(
        fresh_bytes, GOLDEN_2D_F64,
        "2d_f64.baryxwld drifted from deterministic generator"
    );

    let mut decoded_worlds: Vec<(SimdMode, World2dF64)> = simd_modes()
        .iter()
        .map(|&mode| {
            let mut w = World2dF64::try_with_origin(
                DVec2::ZERO,
                GRAVITY_2D,
                SolverConfig {
                    simd_mode: mode,
                    ..SolverConfig::default()
                },
            )
            .unwrap();
            w.decode_binary_state(GOLDEN_2D_F64).unwrap();
            let mut reencoded = Vec::new();
            w.encode_binary_state(&mut reencoded).unwrap();
            assert_eq!(
                reencoded, GOLDEN_2D_F64,
                "2D f64 canonical re-encode mismatch under {mode:?}"
            );
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                fresh.state_digest(DigestMode::ExactInternal).unwrap(),
                "2D f64 initial digest mismatch under {mode:?}"
            );
            (mode, w)
        })
        .collect();

    for tick in 1..=10 {
        fresh.step_with_scheduler(DT, &InlineScheduler).unwrap();
        let expected = fresh.state_digest(DigestMode::ExactInternal).unwrap();
        for (mode, w) in &mut decoded_worlds {
            w.step_with_scheduler(DT, &InlineScheduler).unwrap();
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                expected,
                "2D f64 golden diverged under {mode:?} at tick {tick}"
            );
        }
    }
}

#[test]
fn golden_3d_v1_decode_reencode_and_simd_parity() {
    assert!(GOLDEN_3D.starts_with(MAGIC));
    assert!(
        GOLDEN_3D.len() < MAX_GOLDEN_FIXTURE_BYTES,
        "3d.baryxwld too large: {} bytes",
        GOLDEN_3D.len()
    );

    let mut fresh = build_3d_golden_world(SimdMode::Scalar4);
    assert_eq!(
        encode_3d(&fresh),
        GOLDEN_3D,
        "3d.baryxwld drifted from deterministic generator"
    );

    let mut decoded_worlds: Vec<(SimdMode, World3d)> = simd_modes()
        .iter()
        .map(|&mode| {
            let mut w = World3d::try_with_config(
                GRAVITY_3D,
                SolverConfig {
                    simd_mode: mode,
                    ..SolverConfig::default()
                },
            )
            .unwrap();
            w.decode_binary_state(GOLDEN_3D).unwrap();
            assert_eq!(
                encode_3d(&w),
                GOLDEN_3D,
                "3D canonical re-encode mismatch under {mode:?}"
            );
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                fresh.state_digest(DigestMode::ExactInternal).unwrap(),
                "3D initial digest mismatch under {mode:?}"
            );
            (mode, w)
        })
        .collect();

    for tick in 1..=10 {
        fresh.step(DT).unwrap();
        let expected = fresh.state_digest(DigestMode::ExactInternal).unwrap();
        for (mode, w) in &mut decoded_worlds {
            w.step(DT).unwrap();
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                expected,
                "3D golden diverged under {mode:?} at tick {tick}"
            );
        }
    }
}

#[cfg(feature = "f64-world")]
#[test]
fn golden_3d_f64_v1_decode_reencode_and_simd_parity() {
    assert!(GOLDEN_3D_F64.starts_with(MAGIC));
    assert!(
        GOLDEN_3D_F64.len() < MAX_GOLDEN_FIXTURE_BYTES,
        "3d_f64.baryxwld too large: {} bytes",
        GOLDEN_3D_F64.len()
    );

    let mut fresh = build_3d_f64_golden_world(SimdMode::Scalar4);
    let mut fresh_bytes = Vec::new();
    fresh.encode_binary_state(&mut fresh_bytes).unwrap();
    assert_eq!(
        fresh_bytes, GOLDEN_3D_F64,
        "3d_f64.baryxwld drifted from deterministic generator"
    );

    let mut decoded_worlds: Vec<(SimdMode, World3dF64)> = simd_modes()
        .iter()
        .map(|&mode| {
            let mut w = World3dF64::try_with_config(
                GRAVITY_3D,
                SolverConfig {
                    simd_mode: mode,
                    ..SolverConfig::default()
                },
            )
            .unwrap();
            w.decode_binary_state(GOLDEN_3D_F64).unwrap();
            let mut reencoded = Vec::new();
            w.encode_binary_state(&mut reencoded).unwrap();
            assert_eq!(
                reencoded, GOLDEN_3D_F64,
                "3D f64 canonical re-encode mismatch under {mode:?}"
            );
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                fresh.state_digest(DigestMode::ExactInternal).unwrap(),
                "3D f64 initial digest mismatch under {mode:?}"
            );
            (mode, w)
        })
        .collect();

    for tick in 1..=10 {
        fresh.step(DT).unwrap();
        let expected = fresh.state_digest(DigestMode::ExactInternal).unwrap();
        for (mode, w) in &mut decoded_worlds {
            w.step(DT).unwrap();
            assert_eq!(
                w.state_digest(DigestMode::ExactInternal).unwrap(),
                expected,
                "3D f64 golden diverged under {mode:?} at tick {tick}"
            );
        }
    }
}

#[cfg(all(
    feature = "character",
    feature = "vehicle",
    feature = "ragdoll",
    feature = "softbody",
    feature = "articulation"
))]
#[test]
fn golden_3d_extensions_v1_decode_reencode_and_simd_parity() {
    use ext_scene::ExtensionsScene3d;

    assert!(GOLDEN_3D_EXTENSIONS.starts_with(MAGIC));
    assert!(
        GOLDEN_3D_EXTENSIONS.len() < MAX_GOLDEN_FIXTURE_BYTES,
        "3d_extensions.baryxwld too large: {} bytes",
        GOLDEN_3D_EXTENSIONS.len()
    );

    let mut fresh = ExtensionsScene3d::build_golden(SimdMode::Scalar4);
    assert_eq!(
        fresh.encode(),
        GOLDEN_3D_EXTENSIONS,
        "3d_extensions.baryxwld drifted from deterministic generator"
    );

    let mut decoded_scenes: Vec<(SimdMode, ExtensionsScene3d)> = simd_modes()
        .iter()
        .map(|&mode| {
            let mut scene = ExtensionsScene3d::build_base(mode);
            use baryx::RollbackParticipant;
            scene.decode(GOLDEN_3D_EXTENSIONS).unwrap();
            for (src, dst) in [
                (
                    &fresh.character as &dyn RollbackParticipant<Vec3>,
                    &mut scene.character as &mut dyn RollbackParticipant<Vec3>,
                ),
                (&fresh.ragdoll_pool, &mut scene.ragdoll_pool),
                (&fresh.softbody, &mut scene.softbody),
            ] {
                let mut state = Vec::new();
                src.capture_state(&mut state);
                dst.validate_state(&state).unwrap();
                dst.restore_state(&state).unwrap();
            }
            assert_eq!(
                scene.encode(),
                GOLDEN_3D_EXTENSIONS,
                "3D extensions canonical re-encode mismatch under {mode:?}"
            );
            assert_eq!(
                scene.world.state_digest(DigestMode::ExactInternal).unwrap(),
                fresh.world.state_digest(DigestMode::ExactInternal).unwrap(),
                "3D extensions initial digest mismatch under {mode:?}"
            );
            (mode, scene)
        })
        .collect();

    for tick in 10..20 {
        fresh.step_tick(tick, 1.0);
        let expected = fresh.world.state_digest(DigestMode::ExactInternal).unwrap();
        for (mode, scene) in &mut decoded_scenes {
            scene.step_tick(tick, 1.0);
            assert_eq!(
                scene.world.state_digest(DigestMode::ExactInternal).unwrap(),
                expected,
                "3D extensions golden diverged under {mode:?} at tick {tick}"
            );
        }
    }
}

// ============================================================================
// 4. Header & Section Framing Boundary Matrix
// ============================================================================

fn build_prepopulated_2d() -> World2d {
    let mut w = World2d::new();
    let g = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -1.0)))
        .unwrap();
    w.attach_shape(
        g,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(6.0, 0.5)).unwrap())),
    )
    .unwrap();
    let d = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::new(0.25, 1.25)))
        .unwrap();
    w.attach_shape(
        d,
        ShapeDesc2d::new(Shape2d::Circle(Circle2d::try_new(0.4).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc2d::distance(
        g,
        d,
        Vec2::new(0.0, 2.5),
        Vec2::ZERO,
        1.25,
    ))
    .unwrap();
    for _ in 0..4 {
        w.step_with_scheduler(DT, &InlineScheduler).unwrap();
    }
    w
}

fn build_prepopulated_3d() -> World3d {
    let mut w = World3d::new();
    let g = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -1.0, 0.0)))
        .unwrap();
    w.attach_shape(
        g,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(6.0, 0.5, 6.0)).unwrap(),
        )),
    )
    .unwrap();
    let d = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::new(0.25, 1.25, -0.3)))
        .unwrap();
    w.attach_shape(
        d,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap())),
    )
    .unwrap();
    w.create_joint(JointDesc3d::distance(
        g,
        d,
        JointFrame3d {
            local_anchor_a: Vec3::new(0.0, 2.5, 0.0),
            local_anchor_b: Vec3::ZERO,
            ..Default::default()
        },
        0.5,
        2.0,
    ))
    .unwrap();
    for _ in 0..4 {
        w.step(DT).unwrap();
    }
    w
}

fn assert_2d_rejects_atomically(
    world: &mut World2d,
    bytes: &[u8],
    limits: BinaryLimits,
    expected: Option<PhysicsError>,
    label: &str,
) {
    let digest_before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let bytes_before = encode_2d(world);
    let res = world.decode_binary_state_with_limits(bytes, limits);
    match expected {
        Some(err) => assert_eq!(res, Err(err), "2D framing case `{label}`"),
        None => assert!(
            res.is_err(),
            "2D framing case `{label}` must fail, got {res:?}"
        ),
    }
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        digest_before,
        "2D framing case `{label}` mutated world digest"
    );
    assert_eq!(
        encode_2d(world),
        bytes_before,
        "2D framing case `{label}` mutated world state bytes"
    );
}

fn assert_3d_rejects_atomically(
    world: &mut World3d,
    bytes: &[u8],
    limits: BinaryLimits,
    expected: Option<PhysicsError>,
    label: &str,
) {
    let digest_before = world.state_digest(DigestMode::ExactInternal).unwrap();
    let bytes_before = encode_3d(world);
    let res = world.decode_binary_state_with_limits(bytes, limits);
    match expected {
        Some(err) => assert_eq!(res, Err(err), "3D framing case `{label}`"),
        None => assert!(
            res.is_err(),
            "3D framing case `{label}` must fail, got {res:?}"
        ),
    }
    assert_eq!(
        world.state_digest(DigestMode::ExactInternal).unwrap(),
        digest_before,
        "3D framing case `{label}` mutated world digest"
    );
    assert_eq!(
        encode_3d(world),
        bytes_before,
        "3D framing case `{label}` mutated world state bytes"
    );
}

#[test]
fn header_and_section_framing_boundary_matrix() {
    let limits = BinaryLimits::default();
    let mut w2 = build_prepopulated_2d();
    let mut w3 = build_prepopulated_3d();

    // 1. Truncated header (every length 0..57) + empty payload / mid-payload truncations.
    for cut in 0..57 {
        assert_2d_rejects_atomically(
            &mut w2,
            &GOLDEN_2D[..cut],
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("trunc-header-{cut}"),
        );
        assert_3d_rejects_atomically(
            &mut w3,
            &GOLDEN_3D[..cut],
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("trunc-header-{cut}"),
        );
    }
    for cut in [57, 65, GOLDEN_2D.len() / 2, GOLDEN_2D.len() - 1] {
        assert_2d_rejects_atomically(
            &mut w2,
            &GOLDEN_2D[..cut],
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("trunc-payload-{cut}"),
        );
    }
    for cut in [57, 65, GOLDEN_3D.len() / 2, GOLDEN_3D.len() - 1] {
        assert_3d_rejects_atomically(
            &mut w3,
            &GOLDEN_3D[..cut],
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("trunc-payload-{cut}"),
        );
    }

    // 2. Bad magic.
    for bad_magic in [*b"XARYXWLD", *b"\0\0\0\0\0\0\0\0", *b"BARYXMSH"] {
        let mut f2 = GOLDEN_2D.to_vec();
        f2[..8].copy_from_slice(&bad_magic);
        assert_2d_rejects_atomically(
            &mut w2,
            &f2,
            limits,
            Some(PhysicsError::BinaryMalformed),
            "bad-magic",
        );

        let mut f3 = GOLDEN_3D.to_vec();
        f3[..8].copy_from_slice(&bad_magic);
        assert_3d_rejects_atomically(
            &mut w3,
            &f3,
            limits,
            Some(PhysicsError::BinaryMalformed),
            "bad-magic",
        );
    }

    // 3. Wrong SCHEMA_MAJOR / SCHEMA_MINOR.
    for bad_major in [0u16, SCHEMA_MAJOR + 1, u16::MAX] {
        let mut f2 = GOLDEN_2D.to_vec();
        f2[8..10].copy_from_slice(&bad_major.to_le_bytes());
        assert_2d_rejects_atomically(
            &mut w2,
            &f2,
            limits,
            Some(PhysicsError::BinarySchema),
            "bad-major",
        );

        let mut f3 = GOLDEN_3D.to_vec();
        f3[8..10].copy_from_slice(&bad_major.to_le_bytes());
        assert_3d_rejects_atomically(
            &mut w3,
            &f3,
            limits,
            Some(PhysicsError::BinarySchema),
            "bad-major",
        );
    }
    for bad_minor in [SCHEMA_MINOR + 1, 7, u16::MAX] {
        let mut f2 = GOLDEN_2D.to_vec();
        f2[10..12].copy_from_slice(&bad_minor.to_le_bytes());
        assert_2d_rejects_atomically(
            &mut w2,
            &f2,
            limits,
            Some(PhysicsError::BinarySchema),
            "bad-minor",
        );

        let mut f3 = GOLDEN_3D.to_vec();
        f3[10..12].copy_from_slice(&bad_minor.to_le_bytes());
        assert_3d_rejects_atomically(
            &mut w3,
            &f3,
            limits,
            Some(PhysicsError::BinarySchema),
            "bad-minor",
        );
    }

    // 4. Wrong WorldKind cross-decode & out-of-range WorldKind tags.
    assert_2d_rejects_atomically(
        &mut w2,
        GOLDEN_3D,
        limits,
        Some(PhysicsError::BinarySchema),
        "3d-into-2d",
    );
    assert_3d_rejects_atomically(
        &mut w3,
        GOLDEN_2D,
        limits,
        Some(PhysicsError::BinarySchema),
        "2d-into-3d",
    );
    for invalid_kind in [4u8, 127, 255] {
        let mut f2 = GOLDEN_2D.to_vec();
        f2[12] = invalid_kind;
        assert_2d_rejects_atomically(
            &mut w2,
            &f2,
            limits,
            Some(PhysicsError::BinarySchema),
            "invalid-kind-2d",
        );
        let mut f3 = GOLDEN_3D.to_vec();
        f3[12] = invalid_kind;
        assert_3d_rejects_atomically(
            &mut w3,
            &f3,
            limits,
            Some(PhysicsError::BinarySchema),
            "invalid-kind-3d",
        );
    }
    #[cfg(feature = "f64-world")]
    {
        assert_2d_rejects_atomically(
            &mut w2,
            GOLDEN_2D_F64,
            limits,
            Some(PhysicsError::BinarySchema),
            "2d-f64-into-2d-f32",
        );
        assert_3d_rejects_atomically(
            &mut w3,
            GOLDEN_3D_F64,
            limits,
            Some(PhysicsError::BinarySchema),
            "3d-f64-into-3d-f32",
        );

        let mut w2_64 = build_2d_f64_golden_world(SimdMode::Scalar4);
        let d2_64 = w2_64.state_digest(DigestMode::ExactInternal).unwrap();
        for cross in [GOLDEN_2D, GOLDEN_3D, GOLDEN_3D_F64] {
            assert_eq!(
                w2_64.decode_binary_state(cross),
                Err(PhysicsError::BinarySchema)
            );
            assert_eq!(
                w2_64.state_digest(DigestMode::ExactInternal).unwrap(),
                d2_64
            );
        }

        let mut w3_64 = build_3d_f64_golden_world(SimdMode::Scalar4);
        let d3_64 = w3_64.state_digest(DigestMode::ExactInternal).unwrap();
        for cross in [GOLDEN_3D, GOLDEN_2D, GOLDEN_2D_F64] {
            assert_eq!(
                w3_64.decode_binary_state(cross),
                Err(PhysicsError::BinarySchema)
            );
            assert_eq!(
                w3_64.state_digest(DigestMode::ExactInternal).unwrap(),
                d3_64
            );
        }
    }

    // 5. Flipped BLAKE3 checksum bytes and un-reframed payload flip.
    for offset in [25, 40, 56, 57, GOLDEN_2D.len() - 1] {
        let mut bad = GOLDEN_2D.to_vec();
        bad[offset] ^= 0x01;
        assert_2d_rejects_atomically(
            &mut w2,
            &bad,
            limits,
            Some(PhysicsError::BinaryChecksum),
            &format!("checksum-flip-{offset}"),
        );
    }
    for offset in [25, 40, 56, 57, GOLDEN_3D.len() - 1] {
        let mut bad = GOLDEN_3D.to_vec();
        bad[offset] ^= 0x80;
        assert_3d_rejects_atomically(
            &mut w3,
            &bad,
            limits,
            Some(PhysicsError::BinaryChecksum),
            &format!("checksum-flip-{offset}"),
        );
    }

    // 6. Trailing garbage bytes outside frame (length mismatch) & inside reframed payload.
    for extra in [1usize, 7, 16, 32] {
        let mut g2 = GOLDEN_2D.to_vec();
        g2.resize(g2.len() + extra, 0xA5);
        assert_2d_rejects_atomically(
            &mut w2,
            &g2,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("trailing-outer-{extra}"),
        );

        let mut g3 = GOLDEN_3D.to_vec();
        g3.resize(g3.len() + extra, 0xA5);
        assert_3d_rejects_atomically(
            &mut w3,
            &g3,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("trailing-outer-{extra}"),
        );
    }

    let f2 = decode_frame(GOLDEN_2D, WorldKind::World2d, limits).unwrap();
    let f3 = decode_frame(GOLDEN_3D, WorldKind::World3d, limits).unwrap();
    for extra in [1usize, 15, 16, 24] {
        let mut p2 = f2.payload.to_vec();
        p2.resize(p2.len() + extra, 0x5A);
        let mut bad2 = Vec::new();
        encode_frame(&mut bad2, WorldKind::World2d, f2.required_capabilities, &p2).unwrap();
        assert_2d_rejects_atomically(
            &mut w2,
            &bad2,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("trailing-inner-{extra}"),
        );

        let mut p3 = f3.payload.to_vec();
        p3.resize(p3.len() + extra, 0x5A);
        let mut bad3 = Vec::new();
        encode_frame(&mut bad3, WorldKind::World3d, f3.required_capabilities, &p3).unwrap();
        assert_3d_rejects_atomically(
            &mut w3,
            &bad3,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("trailing-inner-{extra}"),
        );
    }

    // 7. Section-level framing mutations (valid outer BLAKE3):
    //    unknown tag, duplicate section, misordered sections, non-zero reserved u16, wrong version.
    let s2 = split_sections(f2.payload);
    let s3 = split_sections(f3.payload);
    assert_eq!(s2.len(), 6);
    assert_eq!(s3.len(), 4);

    // 7a. Unknown section tag (appended & replaced).
    for (label, mutate, tag) in [
        ("append-unknown", true, b"JUNK"),
        ("replace-unknown", false, b"JUNK"),
        ("reject-retired-section", true, b"EEXT"),
    ] {
        let mut secs2 = s2.clone();
        if mutate {
            secs2.push(RawSection {
                tag: u32::from_le_bytes(*tag),
                version: 1,
                reserved: 0,
                data: vec![1, 2, 3, 4],
            });
        } else {
            secs2[0].tag = u32::from_le_bytes(*tag);
        }
        let bad2 = reframe_sections(WorldKind::World2d, f2.required_capabilities, &secs2);
        assert_2d_rejects_atomically(
            &mut w2,
            &bad2,
            limits,
            Some(PhysicsError::BinaryMalformed),
            label,
        );

        let mut secs3 = s3.clone();
        if mutate {
            secs3.push(RawSection {
                tag: u32::from_le_bytes(*tag),
                version: 1,
                reserved: 0,
                data: vec![1, 2, 3, 4],
            });
        } else {
            secs3[0].tag = u32::from_le_bytes(*tag);
        }
        let bad3 = reframe_sections(WorldKind::World3d, f3.required_capabilities, &secs3);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad3,
            limits,
            Some(PhysicsError::BinaryMalformed),
            label,
        );
    }

    // Duplicate first and last sections.
    for dup_idx in [0usize, s2.len() - 1] {
        let mut secs2 = s2.clone();
        secs2.push(secs2[dup_idx].clone());
        let bad2 = reframe_sections(WorldKind::World2d, f2.required_capabilities, &secs2);
        assert_2d_rejects_atomically(
            &mut w2,
            &bad2,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("dup-section-{dup_idx}"),
        );
    }
    for dup_idx in [0usize, s3.len() - 1] {
        let mut secs3 = s3.clone();
        secs3.push(secs3[dup_idx].clone());
        let bad3 = reframe_sections(WorldKind::World3d, f3.required_capabilities, &secs3);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad3,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("dup-section-{dup_idx}"),
        );
    }

    // 7c. Misordered sections (swap adjacent pairs across both 2D and 3D).
    for swap_pair in [(0usize, 1usize), (s2.len() - 2, s2.len() - 1)] {
        let mut secs2 = s2.clone();
        secs2.swap(swap_pair.0, swap_pair.1);
        let bad2 = reframe_sections(WorldKind::World2d, f2.required_capabilities, &secs2);
        assert_2d_rejects_atomically(
            &mut w2,
            &bad2,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("misorder-{}-{}", swap_pair.0, swap_pair.1),
        );
    }
    for swap_pair in [(0usize, 1usize), (1, 2), (s3.len() - 2, s3.len() - 1)] {
        let mut secs3 = s3.clone();
        secs3.swap(swap_pair.0, swap_pair.1);
        let bad3 = reframe_sections(WorldKind::World3d, f3.required_capabilities, &secs3);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad3,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("misorder-{}-{}", swap_pair.0, swap_pair.1),
        );
    }

    // 7d. Non-zero reserved section header bytes.
    for reserved in [1u16, 0x0080, 0xFFFF] {
        let mut secs2 = s2.clone();
        secs2[1].reserved = reserved;
        let bad2 = reframe_sections(WorldKind::World2d, f2.required_capabilities, &secs2);
        assert_2d_rejects_atomically(
            &mut w2,
            &bad2,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("reserved-{reserved:#x}"),
        );

        let mut secs3 = s3.clone();
        secs3[1].reserved = reserved;
        let bad3 = reframe_sections(WorldKind::World3d, f3.required_capabilities, &secs3);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad3,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("reserved-{reserved:#x}"),
        );
    }

    // 7e. Wrong section version.
    for bad_ver in [0u16, 99] {
        let mut secs2 = s2.clone();
        secs2[0].version = bad_ver;
        let bad2 = reframe_sections(WorldKind::World2d, f2.required_capabilities, &secs2);
        assert_2d_rejects_atomically(
            &mut w2,
            &bad2,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("section-ver-{bad_ver}"),
        );

        let mut secs3 = s3.clone();
        secs3[1].version = bad_ver;
        let bad3 = reframe_sections(WorldKind::World3d, f3.required_capabilities, &secs3);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad3,
            limits,
            Some(PhysicsError::BinaryMalformed),
            &format!("section-ver-{bad_ver}"),
        );
    }
}

// ============================================================================
// 5. BARYXMSH Hostile Mesh Blob Corpus
// ============================================================================

fn recompute_baryxmsh_digest(blob: &mut [u8], section_count: usize) {
    let start = 52 + 16 * section_count;
    let payload_start = start + "BARYXMSH.v1".len() + 1;
    let mut hash = CanonicalHasher::new("BARYXMSH.v1");
    for chunk in blob[payload_start..].as_chunks::<4>().0 {
        hash.push_u32(u32::from_le_bytes(*chunk));
    }
    blob[16..48].copy_from_slice(&hash.finalize());
}

fn baryxmsh_section_offset(blob: &[u8], idx: usize) -> usize {
    let d = 52 + 16 * idx;
    u32::from_le_bytes(blob[d + 4..d + 8].try_into().unwrap()) as usize
}

#[test]
fn cooked_mesh_baryxmsh_hostile_corpus() {
    let mesh = TriMesh3d::try_new_with_ghost_halo(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(1.5, 0.0, 1.5),
            Vec3::new(0.0, 0.4, 1.5),
        ],
        vec![[0, 3, 2], [0, 2, 1]],
        vec![[
            Vec3::new(1.5, 0.0, 0.0),
            Vec3::new(1.5, 0.0, 1.5),
            Vec3::new(2.5, 0.0, 0.75),
        ]],
    )
    .unwrap();
    let valid = CookedMeshBlob::cook(&mesh).to_bytes().to_vec();
    assert!(CookedMeshBlob::load_bytes(&valid).is_ok());

    // 1. Truncated headers, unaligned lengths, corrupt magic, version, section count, checksum.
    for cut in [
        0,
        1,
        7,
        8,
        16,
        48,
        51,
        52,
        100,
        valid.len() - 3,
        valid.len() - 1,
    ] {
        assert!(
            CookedMeshBlob::load_bytes(&valid[..cut]).is_err(),
            "BARYXMSH cut {cut} must fail"
        );
    }
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(CookedMeshBlob::load_bytes(&bad_magic).is_err());

    for ver_idx in 8..16 {
        let mut bad_ver = valid.clone();
        bad_ver[ver_idx] ^= 1;
        assert!(CookedMeshBlob::load_bytes(&bad_ver).is_err());
    }
    for bad_count in [0u32, 6, 9, u32::MAX] {
        let mut bad = valid.clone();
        bad[48..52].copy_from_slice(&bad_count.to_le_bytes());
        assert!(CookedMeshBlob::load_bytes(&bad).is_err());
    }
    for csum_idx in [16, 31, 47] {
        let mut bad = valid.clone();
        bad[csum_idx] ^= 0x40;
        assert!(CookedMeshBlob::load_bytes(&bad).is_err());
    }

    // 2. Valid-checksum reframed geometry & BVH attacks.
    // NaN / +Inf / -Inf in VERT (0), NORM (3), HALO (7).
    for sec in [0usize, 3, 7] {
        for bad_bits in [
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ] {
            let mut bad = valid.clone();
            let off = baryxmsh_section_offset(&bad, sec);
            bad[off..off + 4].copy_from_slice(&bad_bits.to_le_bytes());
            recompute_baryxmsh_digest(&mut bad, 8);
            assert!(
                CookedMeshBlob::load_bytes(&bad).is_err(),
                "non-finite in section {sec} bits={bad_bits:#x} must fail"
            );
        }
    }

    // Out-of-bounds triangle indices in TRIS (1).
    for oob_idx in [4u32, 999, u32::MAX] {
        let mut bad = valid.clone();
        let off = baryxmsh_section_offset(&bad, 1);
        bad[off..off + 4].copy_from_slice(&oob_idx.to_le_bytes());
        recompute_baryxmsh_digest(&mut bad, 8);
        assert!(CookedMeshBlob::load_bytes(&bad).is_err());
    }

    // Degenerate / zero-area triangles (duplicate vertex index & collinear vertices).
    {
        let mut dup = valid.clone();
        let off = baryxmsh_section_offset(&dup, 1);
        // Replace first triangle [0, 3, 2] with [0, 0, 2] (zero area).
        dup[off + 4..off + 8].copy_from_slice(&0u32.to_le_bytes());
        recompute_baryxmsh_digest(&mut dup, 8);
        assert!(CookedMeshBlob::load_bytes(&dup).is_err());

        let mut collinear = valid.clone();
        let v_off = baryxmsh_section_offset(&collinear, 0);
        // Set vertex 3 = vertex 0 -> triangle [0, 3, 2] collapses to zero area.
        let v0 = [
            collinear[v_off],
            collinear[v_off + 1],
            collinear[v_off + 2],
            collinear[v_off + 3],
            collinear[v_off + 4],
            collinear[v_off + 5],
            collinear[v_off + 6],
            collinear[v_off + 7],
            collinear[v_off + 8],
            collinear[v_off + 9],
            collinear[v_off + 10],
            collinear[v_off + 11],
        ];
        collinear[v_off + 36..v_off + 48].copy_from_slice(&v0);
        recompute_baryxmsh_digest(&mut collinear, 8);
        assert!(CookedMeshBlob::load_bytes(&collinear).is_err());
    }

    // Huge claimed vertex / triangle / BVH node counts in directory inside tiny buffer.
    for sec in [0usize, 1, 2, 5, 6] {
        for huge_len in [0xFFFF_FFF0u32, 0x7FFF_FF80u32, u32::MAX] {
            let mut bad = valid.clone();
            let d = 52 + 16 * sec;
            bad[d + 8..d + 12].copy_from_slice(&huge_len.to_le_bytes());
            recompute_baryxmsh_digest(&mut bad, 8);
            assert!(
                CookedMeshBlob::load_bytes(&bad).is_err(),
                "huge claimed len {huge_len:#x} in section {sec} must fail"
            );
        }
    }

    // Truncated / corrupt BVH NODE (5) and LEAF (6) sections, bad alignment, swapped tags.
    {
        let mut trunc_node = valid.clone();
        let d = 52 + 16 * 5;
        trunc_node[d + 8..d + 12].copy_from_slice(&64u32.to_le_bytes());
        recompute_baryxmsh_digest(&mut trunc_node, 8);
        assert!(CookedMeshBlob::load_bytes(&trunc_node).is_err());

        let mut corrupt_node = valid.clone();
        let off = baryxmsh_section_offset(&corrupt_node, 5);
        corrupt_node[off..off + 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        recompute_baryxmsh_digest(&mut corrupt_node, 8);
        assert!(CookedMeshBlob::load_bytes(&corrupt_node).is_err());

        let mut swapped_tags = valid.clone();
        let (a, b) = swapped_tags[52..52 + 32].split_at_mut(16);
        a.swap_with_slice(b);
        recompute_baryxmsh_digest(&mut swapped_tags, 8);
        assert!(CookedMeshBlob::load_bytes(&swapped_tags).is_err());
    }

    // Deterministic 256-iteration reframed mutation sweep over CookedMeshBlob::load_bytes.
    let mut rng = SplitMix64(0x4D53_485F_4655_5A5A);
    let payload_start = 52 + 16 * 8 + "BARYXMSH.v1".len() + 1;
    for iter in 0..256 {
        let mut mutated = valid.clone();
        match iter % 4 {
            0 => {
                let idx = payload_start + rng.range(mutated.len() - payload_start);
                mutated[idx] ^= 1u8 << rng.range(8);
            }
            1 => {
                let idx = payload_start + (rng.range((mutated.len() - payload_start) / 4)) * 4;
                let splice = match rng.range(4) {
                    0 => f32::NAN.to_bits(),
                    1 => f32::INFINITY.to_bits(),
                    2 => u32::MAX,
                    _ => 0x0000_0001,
                };
                mutated[idx..idx + 4].copy_from_slice(&splice.to_le_bytes());
            }
            2 => {
                let d = 52 + 16 * rng.range(8) + 4 * rng.range(4);
                mutated[d..d + 4].copy_from_slice(&(rng.next_u64() as u32).to_le_bytes());
            }
            _ => {
                let new_len = (rng.range(mutated.len()) & !3).max(payload_start);
                mutated.truncate(new_len);
            }
        }
        if mutated.len() >= payload_start && mutated.len().is_multiple_of(4) {
            recompute_baryxmsh_digest(&mut mutated, 8);
        }
        if let Ok(decoded) = CookedMeshBlob::load_bytes(&mutated) {
            assert!(decoded.vertices().iter().all(|v| v.is_finite()));
            assert!(decoded.normals().iter().all(|n| n.is_finite()));
        }
    }
}

// ============================================================================
// 6. OOM-Bomb & Capacity-Exhaustion Matrix (2D & 3D, default + tight limits)
// ============================================================================

#[test]
fn compressed_block_and_authenticated_stream_respect_expansion_budget() {
    use baryx::recording::{
        ChunkedRecordingDecoder, ChunkedRecordingWriter, RecordingFrame, RecordingLimits,
        StreamChunkConfig, compress_block, decompress_block,
    };
    let mut block = Vec::new();
    compress_block(&[7; 128], &mut block).unwrap();
    assert_eq!(&block[..4], b"BXLZ");
    block[4..12].copy_from_slice(&u64::MAX.to_le_bytes());
    let mut out = vec![1, 2, 3];
    let capacity = out.capacity();
    assert_eq!(
        decompress_block(&block, 4096, &mut out),
        Err(PhysicsError::CapacityExceeded)
    );
    assert_eq!(out, [1, 2, 3]);
    assert_eq!(out.capacity(), capacity);

    // Use an authenticated stream so the logical byte limit is reached after
    // checksum verification. The wire itself fits comfortably within the cap.
    let mut writer = ChunkedRecordingWriter::try_new(
        WorldKind::World2d,
        DT,
        "expansion",
        StreamChunkConfig {
            compress: true,
            ..Default::default()
        },
    )
    .unwrap();
    writer
        .push_frame(RecordingFrame {
            tick: 0,
            digest: [0; 32],
            world_state: Some(vec![0; 65536]),
            commands: None,
            profile: None,
            note: None,
        })
        .unwrap();
    let stream = writer.finish().unwrap();
    assert_eq!(&stream[..8], b"BARYXSTR");
    assert!(stream.windows(4).any(|s| s == b"BXLZ"));
    ChunkedRecordingDecoder::decode_all(&stream, RecordingLimits::default()).unwrap();
    let limits = RecordingLimits {
        max_total_bytes: 4096,
        ..Default::default()
    };
    assert!(stream.len() < limits.max_total_bytes);
    assert!(matches!(
        ChunkedRecordingDecoder::decode_all(&stream, limits),
        Err(PhysicsError::BinaryLimitExceeded {
            kind: baryx::foundation::BinaryLimitKind::TotalBytes,
            limit: 4096,
            requested,
        }) if requested >= 65536
    ));
    #[cfg(feature = "std")]
    assert!(
        baryx::recording::StreamingRecordingReader::new(stream.as_slice(), limits)
            .unwrap()
            .next_frame()
            .is_err()
    );
}

#[test]
fn rollback_limits_in_tiny_planar_meta_cannot_reserve_unbounded_pools() {
    use baryx::foundation::BinaryLimitKind;
    let limits = BinaryLimits::default();
    let mut target = build_prepopulated_2d();
    let mut bytes = Vec::new();
    let mut source = World2d::new();
    source.reserve_rollback_capacity(8, 8, 8, 0).unwrap();
    source.encode_binary_state(&mut bytes).unwrap();
    let frame = decode_frame(&bytes, WorldKind::World2d, limits).unwrap();
    let sections = split_sections(frame.payload);
    let meta = &sections[0].data;
    let counts = meta.len() - 24;
    // No origin or previous substep. A single high word follows the flags.
    assert_eq!(meta[counts - 5], 4);
    let encode = |sections: &[RawSection]| {
        reframe_sections(WorldKind::World2d, frame.required_capabilities, sections)
    };
    World2d::new()
        .decode_binary_state(&encode(&sections))
        .unwrap();
    for (index, kind, limit) in [
        (0, BinaryLimitKind::Bodies, limits.max_bodies),
        (1, BinaryLimitKind::Shapes, limits.max_shapes),
        (
            2,
            BinaryLimitKind::TotalBytes,
            (limits.max_total_bytes / 2048).min(limits.max_shapes.max(64) * 64) * 2048,
        ),
    ] {
        let mut bad = sections.clone();
        let offset = counts + index * 8;
        bad[0].data[offset..offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_2d_rejects_atomically(
            &mut target,
            &encode(&bad),
            limits,
            Some(PhysicsError::BinaryLimitExceeded {
                kind,
                limit,
                requested: usize::MAX,
            }),
            "planar rollback META",
        );
    }
}

#[test]
fn oom_bomb_and_capacity_exhaustion_matrix() {
    let default_limits = BinaryLimits::default();
    let mut w2 = build_prepopulated_2d();
    let mut w3 = build_prepopulated_3d();

    let f2 = decode_frame(GOLDEN_2D, WorldKind::World2d, default_limits).unwrap();
    let f3 = decode_frame(GOLDEN_3D, WorldKind::World3d, default_limits).unwrap();
    let s2 = split_sections(f2.payload);
    let s3 = split_sections(f3.payload);

    let huge_u64s = [10_000_000u64, u32::MAX as u64, 1u64 << 40, u64::MAX];

    // --- 2D OOM bombs inside tiny reframed payloads ---
    // a) Huge body/shape/joint/pool counts in META.
    for huge in huge_u64s {
        // Tamper live counts right after solver config in META.
        let mut secs = s2.clone();
        let meta = &mut secs[0].data;
        let cfg_len = u32::from_le_bytes(meta[48..52].try_into().unwrap()) as usize;
        let counts_off = 52 + cfg_len;
        // body_count, shape_count, joint_count, then body_ids (epoch + len).
        for rel in [0usize, 8, 16, 32] {
            let mut m = secs.clone();
            m[0].data[counts_off + rel..counts_off + rel + 8].copy_from_slice(&huge.to_le_bytes());
            let bad = reframe_sections(WorldKind::World2d, f2.required_capabilities, &m);
            assert_2d_rejects_atomically(
                &mut w2,
                &bad,
                default_limits,
                None,
                &format!("2d-meta-bomb-{rel}-{huge:#x}"),
            );
        }
        // Tamper config_len to u32::MAX.
        let mut m = secs.clone();
        m[0].data[48..52].copy_from_slice(&u32::MAX.to_le_bytes());
        let bad = reframe_sections(WorldKind::World2d, f2.required_capabilities, &m);
        assert_2d_rejects_atomically(&mut w2, &bad, default_limits, None, "2d-meta-cfg-len-bomb");
    }

    // Huge leading counts in body, shape, constraint, island and output sections.
    for huge in huge_u64s {
        for sec_idx in [1usize, 2, 3, 4] {
            let mut secs = s2.clone();
            secs[sec_idx].data[0..8].copy_from_slice(&huge.to_le_bytes());
            let bad = reframe_sections(WorldKind::World2d, f2.required_capabilities, &secs);
            assert_2d_rejects_atomically(
                &mut w2,
                &bad,
                default_limits,
                None,
                &format!("2d-sec{sec_idx}-count-bomb-{huge:#x}"),
            );
        }
        // OUTP contacts count starts at byte 9 (after u64 epoch + u8 epoch_kind).
        let mut secs = s2.clone();
        secs[5].data[9..17].copy_from_slice(&huge.to_le_bytes());
        let bad = reframe_sections(WorldKind::World2d, f2.required_capabilities, &secs);
        assert_2d_rejects_atomically(
            &mut w2,
            &bad,
            default_limits,
            None,
            &format!("2d-outp-bomb-{huge:#x}"),
        );
    }

    // c) Section-count bomb (> default max_sections = 64).
    {
        let mut many = Vec::new();
        for _ in 0..300 {
            append_section(&mut many, u32::from_le_bytes(*b"META"), 1, &[]).unwrap();
        }
        let mut bad2 = Vec::new();
        encode_frame(&mut bad2, WorldKind::World2d, 0, &many).unwrap();
        assert_2d_rejects_atomically(
            &mut w2,
            &bad2,
            default_limits,
            Some(PhysicsError::BinaryLimitExceeded {
                kind: baryx::foundation::BinaryLimitKind::Sections,
                limit: 64,
                requested: 65,
            }),
            "2d-section-count-bomb-300",
        );
        let mut bad3 = Vec::new();
        encode_frame(&mut bad3, WorldKind::World3d, 0, &many).unwrap();
        assert_3d_rejects_atomically(
            &mut w3,
            &bad3,
            default_limits,
            Some(PhysicsError::BinaryLimitExceeded {
                kind: baryx::foundation::BinaryLimitKind::Sections,
                limit: 64,
                requested: 65,
            }),
            "3d-section-count-bomb-300",
        );
    }

    // --- 3D OOM bombs inside tiny reframed payloads ---
    // a) Huge rollback budget pages / pairs / bodies / shapes in META.
    for budget in [
        (
            u32::MAX as u64,
            u32::MAX as u64,
            u32::MAX as u64,
            u32::MAX as u64,
        ),
        (0, 0, 10_000_000, 10_000),
        (10_000_000, 10_000_000, 10_000_000, 8192),
    ] {
        let mut secs = s3.clone();
        let mut m = secs[0].data[..32].to_vec();
        let mut mw = BinaryWriter::new(&mut m);
        mw.u8(1).unwrap();
        mw.u64(budget.0).unwrap();
        mw.u64(budget.1).unwrap();
        mw.u64(budget.2).unwrap();
        mw.u64(budget.3).unwrap();
        secs[0].data = m;
        let bad = reframe_sections(WorldKind::World3d, f3.required_capabilities, &secs);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad,
            default_limits,
            None,
            &format!("3d-meta-pages-bomb-{budget:?}"),
        );
    }

    // Huge counts in state, shape and output sections.
    for huge in huge_u64s {
        // STAT: tick(8) + gravity(12) = offset 20 -> config len u64.
        let mut stat_cfg = s3.clone();
        stat_cfg[1].data[20..28].copy_from_slice(&huge.to_le_bytes());
        let bad = reframe_sections(WorldKind::World3d, f3.required_capabilities, &stat_cfg);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad,
            default_limits,
            None,
            &format!("3d-stat-cfg-bomb-{huge:#x}"),
        );

        // STAT: body_ids pool len right after config + high u32 + epoch u64.
        let cfg_len = u64::from_le_bytes(s3[1].data[20..28].try_into().unwrap()) as usize;
        let pool_len_off = 28 + cfg_len + 4 + 8;
        let mut stat_pool = s3.clone();
        stat_pool[1].data[pool_len_off..pool_len_off + 8].copy_from_slice(&huge.to_le_bytes());
        let bad = reframe_sections(WorldKind::World3d, f3.required_capabilities, &stat_pool);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad,
            default_limits,
            None,
            &format!("3d-stat-pool-bomb-{huge:#x}"),
        );

        // SHAP table count at byte 0..8.
        let mut shap = s3.clone();
        shap[2].data[0..8].copy_from_slice(&huge.to_le_bytes());
        let bad = reframe_sections(WorldKind::World3d, f3.required_capabilities, &shap);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad,
            default_limits,
            None,
            &format!("3d-shap-table-bomb-{huge:#x}"),
        );

        // OUTP contacts count at byte 9..17.
        let mut outp = s3.clone();
        outp[3].data[9..17].copy_from_slice(&huge.to_le_bytes());
        let bad = reframe_sections(WorldKind::World3d, f3.required_capabilities, &outp);
        assert_3d_rejects_atomically(
            &mut w3,
            &bad,
            default_limits,
            None,
            &format!("3d-outp-bomb-{huge:#x}"),
        );
    }

    // --- Tight BinaryLimits enforcement on valid golden frames ---
    for tight in [
        BinaryLimits {
            max_total_bytes: GOLDEN_2D.len() - 1,
            ..default_limits
        },
        BinaryLimits {
            max_sections: 5,
            ..default_limits
        },
        BinaryLimits {
            max_bodies: 1,
            ..default_limits
        },
        BinaryLimits {
            max_shapes: 1,
            ..default_limits
        },
        BinaryLimits {
            max_joints: 1,
            ..default_limits
        },
        BinaryLimits {
            max_vertices: 2,
            ..default_limits
        },
    ] {
        assert_2d_rejects_atomically(&mut w2, GOLDEN_2D, tight, None, "2d-tight-limits");
    }
    for tight in [
        BinaryLimits {
            max_total_bytes: GOLDEN_3D.len() - 1,
            ..default_limits
        },
        BinaryLimits {
            max_sections: 3,
            ..default_limits
        },
        BinaryLimits {
            max_bodies: 1,
            ..default_limits
        },
        BinaryLimits {
            max_shapes: 1,
            ..default_limits
        },
        BinaryLimits {
            max_joints: 1,
            ..default_limits
        },
        BinaryLimits {
            max_vertices: 1,
            ..default_limits
        },
        BinaryLimits {
            max_triangles: 1,
            ..default_limits
        },
    ] {
        assert_3d_rejects_atomically(&mut w3, GOLDEN_3D, tight, None, "3d-tight-limits");
    }
}

// ============================================================================
// 7. Real-Extension Mismatch & Corruption Atomicity
// ============================================================================

#[cfg(all(
    feature = "character",
    feature = "vehicle",
    feature = "ragdoll",
    feature = "softbody",
    feature = "articulation"
))]
#[test]
fn real_extension_mismatch_and_corruption_atomicity() {
    use baryx::RollbackParticipant;
    use ext_scene::ExtensionsScene3d;

    // Build a pre-populated destination scene stepped with distinct reverse inputs.
    let mut dst = ExtensionsScene3d::build_base(SimdMode::Scalar4);
    for tick in 0..4 {
        dst.step_tick(tick, -1.0);
    }

    let snapshot_state = |s: &ExtensionsScene3d| {
        (
            s.world.state_digest(DigestMode::ExactInternal).unwrap(),
            s.encode(),
            s.character.position(),
            s.vehicle
                .wheel_state(&s.world, 0)
                .unwrap()
                .world_wheel_transform,
            s.softbody.state_digest(),
            s.ragdoll_pool.instance(s.ragdoll_slot).unwrap().mode(),
        )
    };
    let before = snapshot_state(&dst);

    let empty = baryx::d3::CustomConstraintRegistry3d::new();
    assert_eq!(
        dst.world
            .decode_binary_state_with_registry(GOLDEN_3D_EXTENSIONS, &empty),
        Err(PhysicsError::BinaryCapabilityMissing)
    );
    assert_eq!(snapshot_state(&dst), before);
    let f = decode_frame(
        GOLDEN_3D_EXTENSIONS,
        WorldKind::World3d,
        BinaryLimits::default(),
    )
    .unwrap();
    let mut sections = split_sections(f.payload);
    sections[0].data[0] ^= 1;
    assert_eq!(
        dst.decode(&reframe_sections(
            WorldKind::World3d,
            f.required_capabilities,
            &sections
        )),
        Err(PhysicsError::BinaryMalformed)
    );
    assert_eq!(snapshot_state(&dst), before);
    let source = ExtensionsScene3d::build_golden(SimdMode::Scalar4);
    let participants: [&dyn RollbackParticipant<Vec3>; 3] =
        [&source.character, &source.softbody, &source.ragdoll_pool];
    let saved = participants.map(|p| {
        let mut bytes = Vec::new();
        p.capture_state(&mut bytes);
        bytes
    });
    for i in 0..3 {
        let participant: &mut dyn RollbackParticipant<Vec3> = match i {
            0 => &mut dst.character,
            1 => &mut dst.softbody,
            _ => &mut dst.ragdoll_pool,
        };
        let b = &saved[i];
        participant.validate_state(b).unwrap();
        for bad in [&b[..b.len() - 1], &saved[(i + 1) % 3][..], &[]] {
            assert!(participant.validate_state(bad).is_err());
            assert!(participant.restore_state(bad).is_err());
        }
        assert_eq!(snapshot_state(&dst), before);
    }
}

// ============================================================================
// 8. Deterministic BLAKE3-Reframed Hostile Mutation Fuzzer
// ============================================================================

const HOSTILE_F32_BITS: [u32; 5] = [
    0x7FC0_0000, // quiet NaN
    0x7F80_0000, // +Inf
    0xFF80_0000, // -Inf
    0x0000_0001, // smallest positive subnormal
    0x8000_0000, // -0.0 (non-canonical)
];

const HOSTILE_F64_BITS: [u64; 5] = [
    0x7FF8_0000_0000_0000, // quiet NaN
    0x7FF0_0000_0000_0000, // +Inf
    0xFFF0_0000_0000_0000, // -Inf
    0x0000_0000_0000_0001, // smallest positive subnormal
    0x8000_0000_0000_0000, // -0.0 (non-canonical)
];

const HOSTILE_COUNTS_U32: [u32; 5] = [u32::MAX, 0, 1, 0x1000_0000, 0x7FFF_FFFF];
const HOSTILE_COUNTS_U64: [u64; 5] = [u64::MAX, 0, 1, 0x1000_0000, u32::MAX as u64];

fn mutate_and_reframe(
    kind: WorldKind,
    base_caps: u32,
    base_sections: &[RawSection],
    rng: &mut SplitMix64,
) -> Vec<u8> {
    let mut secs = base_sections.to_vec();
    let mut caps = base_caps;
    let op = rng.range(9);

    match op {
        // 0: Single bit-flip inside a section payload.
        0 => {
            let s_idx = rng.range(secs.len());
            let s = &mut secs[s_idx];
            if !s.data.is_empty() {
                let idx = rng.range(s.data.len());
                s.data[idx] ^= 1u8 << rng.range(8);
            }
        }
        // 1: Multi bit-flips (2..=8 flips) across section payloads.
        1 => {
            let flips = 2 + rng.range(7);
            for _ in 0..flips {
                let s_idx = rng.range(secs.len());
                let s = &mut secs[s_idx];
                if !s.data.is_empty() {
                    let idx = rng.range(s.data.len());
                    s.data[idx] ^= 1u8 << rng.range(8);
                }
            }
        }
        // 2: Random byte range overwrite (1..=16 bytes).
        2 => {
            let s_idx = rng.range(secs.len());
            let s = &mut secs[s_idx];
            if !s.data.is_empty() {
                let start = rng.range(s.data.len());
                let len = (1 + rng.range(16)).min(s.data.len() - start);
                for b in &mut s.data[start..start + len] {
                    *b = rng.next_u8();
                }
            }
        }
        // 3: NaN / Inf / subnormal / -0.0 float splices (f32 & f64).
        3 => {
            let s_idx = rng.range(secs.len());
            let s = &mut secs[s_idx];
            if s.data.len() >= 8 && rng.range(3) == 0 {
                let off = rng.range(s.data.len() - 7);
                let pat = HOSTILE_F64_BITS[rng.range(HOSTILE_F64_BITS.len())];
                s.data[off..off + 8].copy_from_slice(&pat.to_le_bytes());
            } else if s.data.len() >= 4 {
                let off = rng.range(s.data.len() - 3);
                let pat = HOSTILE_F32_BITS[rng.range(HOSTILE_F32_BITS.len())];
                s.data[off..off + 4].copy_from_slice(&pat.to_le_bytes());
            }
        }
        // 4: Count-field tampering (u32 / u64 near section start or random offset).
        4 => {
            let s_idx = rng.range(secs.len());
            let s = &mut secs[s_idx];
            if s.data.len() >= 8 && rng.range(2) == 0 {
                let off = if rng.range(2) == 0 {
                    0
                } else {
                    rng.range(s.data.len() - 7)
                };
                let val = HOSTILE_COUNTS_U64[rng.range(HOSTILE_COUNTS_U64.len())];
                s.data[off..off + 8].copy_from_slice(&val.to_le_bytes());
            } else if s.data.len() >= 4 {
                let off = if rng.range(2) == 0 {
                    0
                } else {
                    rng.range(s.data.len() - 3)
                };
                let val = HOSTILE_COUNTS_U32[rng.range(HOSTILE_COUNTS_U32.len())];
                s.data[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        // 5: Section truncation (shorten one section or truncate whole packed payload).
        5 => {
            if rng.range(2) == 0 {
                let s_idx = rng.range(secs.len());
                let s = &mut secs[s_idx];
                if !s.data.is_empty() {
                    let new_len = rng.range(s.data.len());
                    s.data.truncate(new_len);
                }
            } else {
                let mut payload = pack_sections(&secs);
                if payload.len() > 1 {
                    let cut = 1 + rng.range(payload.len() - 1);
                    payload.truncate(cut);
                }
                let mut out = Vec::new();
                encode_frame(&mut out, kind, caps, &payload).unwrap();
                return out;
            }
        }
        // 6: Section reordering.
        6 => {
            if secs.len() >= 2 {
                let a = rng.range(secs.len());
                let mut b = rng.range(secs.len());
                if a == b {
                    b = (a + 1) % secs.len();
                }
                secs.swap(a, b);
            }
        }
        // 7: Section duplication or omission.
        7 => {
            if rng.range(2) == 0 || secs.len() <= 1 {
                let dup = secs[rng.range(secs.len())].clone();
                let pos = rng.range(secs.len() + 1);
                secs.insert(pos, dup);
            } else {
                let drop_idx = rng.range(secs.len());
                secs.remove(drop_idx);
            }
        }
        // 8: Capability flags or section header field tampering.
        _ => {
            if rng.range(2) == 0 {
                caps ^= 1u32 << rng.range(6);
            } else {
                let s_idx = rng.range(secs.len());
                let s = &mut secs[s_idx];
                match rng.range(3) {
                    0 => s.version = s.version.wrapping_add(1),
                    1 => s.reserved ^= 1u16 << rng.range(16),
                    _ => s.tag ^= 1u32 << rng.range(32),
                }
            }
        }
    }

    reframe_sections(kind, caps, &secs)
}

#[test]
fn hostile_mutation_fuzzer_2d_and_3d() {
    let iters = fuzz_iters();
    let limits = BinaryLimits::default();

    // --- 2D hostile mutation fuzzer ---
    {
        let f2 = decode_frame(GOLDEN_2D, WorldKind::World2d, limits).unwrap();
        let base_secs = split_sections(f2.payload);
        let mut rng = SplitMix64(0x2D2D_B479_574C_4401);
        let mut target = build_prepopulated_2d();
        let mut expected_digest = target.state_digest(DigestMode::ExactInternal).unwrap();

        for iter in 0..iters {
            let mutated = mutate_and_reframe(
                WorldKind::World2d,
                f2.required_capabilities,
                &base_secs,
                &mut rng,
            );
            match target.decode_binary_state_with_limits(&mutated, limits) {
                Err(_) => {
                    assert_eq!(
                        target.state_digest(DigestMode::ExactInternal).unwrap(),
                        expected_digest,
                        "2D fuzz iter {iter}: rejected frame mutated world digest"
                    );
                }
                Ok(()) => {
                    for tick in 0..5 {
                        target
                            .step_with_scheduler(DT, &InlineScheduler)
                            .unwrap_or_else(|e| {
                                panic!("2D fuzz iter {iter} step {tick} failed: {e:?}")
                            });
                        assert_2d_all_finite(&target, &format!("2D fuzz iter {iter} tick {tick}"));
                    }
                    let mut re = Vec::new();
                    target
                        .encode_binary_state(&mut re)
                        .unwrap_or_else(|e| panic!("2D fuzz iter {iter} re-encode failed: {e:?}"));
                    // Reset pre-populated receiver for subsequent atomicity checks.
                    target = build_prepopulated_2d();
                    expected_digest = target.state_digest(DigestMode::ExactInternal).unwrap();
                }
            }
        }
    }

    // --- 3D hostile mutation fuzzer ---
    {
        let f3 = decode_frame(GOLDEN_3D, WorldKind::World3d, limits).unwrap();
        let base_secs = split_sections(f3.payload);
        let mut rng = SplitMix64(0x3D3D_B479_574C_4402);
        let mut target = build_prepopulated_3d();
        let mut expected_digest = target.state_digest(DigestMode::ExactInternal).unwrap();

        for iter in 0..iters {
            let mutated = mutate_and_reframe(
                WorldKind::World3d,
                f3.required_capabilities,
                &base_secs,
                &mut rng,
            );
            match target.decode_binary_state_with_limits(&mutated, limits) {
                Err(_) => {
                    assert_eq!(
                        target.state_digest(DigestMode::ExactInternal).unwrap(),
                        expected_digest,
                        "3D fuzz iter {iter}: rejected frame mutated world digest"
                    );
                }
                Ok(()) => {
                    for tick in 0..5 {
                        target.step(DT).unwrap_or_else(|e| {
                            panic!("3D fuzz iter {iter} step {tick} failed: {e:?}")
                        });
                        assert_3d_all_finite(&target, &format!("3D fuzz iter {iter} tick {tick}"));
                    }
                    let mut re = Vec::new();
                    target
                        .encode_binary_state(&mut re)
                        .unwrap_or_else(|e| panic!("3D fuzz iter {iter} re-encode failed: {e:?}"));
                    target = build_prepopulated_3d();
                    expected_digest = target.state_digest(DigestMode::ExactInternal).unwrap();
                }
            }
        }
    }
}

#[cfg(all(
    feature = "character",
    feature = "vehicle",
    feature = "ragdoll",
    feature = "softbody",
    feature = "articulation"
))]
#[test]
fn hostile_mutation_fuzzer_3d_extensions() {
    use ext_scene::ExtensionsScene3d;

    let iters = fuzz_iters();
    let limits = BinaryLimits::default();
    let f = decode_frame(GOLDEN_3D_EXTENSIONS, WorldKind::World3d, limits).unwrap();
    let base_secs = split_sections(f.payload);
    let mut rng = SplitMix64(0xE3E3_B479_574C_4403);

    let mut target = ExtensionsScene3d::build_base(SimdMode::Scalar4);
    for tick in 0..3 {
        target.step_tick(tick, -1.0);
    }
    let mut expected_digest = target
        .world
        .state_digest(DigestMode::ExactInternal)
        .unwrap();

    for iter in 0..iters {
        let mutated = mutate_and_reframe(
            WorldKind::World3d,
            f.required_capabilities,
            &base_secs,
            &mut rng,
        );
        let reg = target.registry();
        match target
            .world
            .decode_binary_state_with_registry_and_limits(&mutated, &reg, limits)
        {
            Err(_) => {
                assert_eq!(
                    target
                        .world
                        .state_digest(DigestMode::ExactInternal)
                        .unwrap(),
                    expected_digest,
                    "3D-extensions fuzz iter {iter}: rejected frame mutated world/extension digest"
                );
            }
            Ok(()) => {
                for tick in 0..5 {
                    target.world.step(DT).unwrap_or_else(|e| {
                        panic!("3D-ext fuzz iter {iter} step {tick} failed: {e:?}")
                    });
                    assert_3d_all_finite(
                        &target.world,
                        &format!("3D-ext fuzz iter {iter} tick {tick}"),
                    );
                }
                let mut re = Vec::new();
                let reg_after = target.registry();
                target
                    .world
                    .encode_binary_state_with_registry(&mut re, &reg_after)
                    .unwrap_or_else(|e| panic!("3D-ext fuzz iter {iter} re-encode failed: {e:?}"));

                target = ExtensionsScene3d::build_base(SimdMode::Scalar4);
                for tick in 0..3 {
                    target.step_tick(tick, -1.0);
                }
                expected_digest = target
                    .world
                    .state_digest(DigestMode::ExactInternal)
                    .unwrap();
            }
        }
    }
}

#[test]
fn structure_aware_resigned_semantic_corruption_matrix() {
    let limits = BinaryLimits::default();

    // 1. BARYXWLD 3D: tamper IdPool live shape count below encoded non-null shapes & re-sign BLAKE3.
    //    Must fail with BinaryMalformed (zero panic) and preserve target digest atomically.
    {
        let mut src = World3d::new();
        let b = src.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
        let sphere = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()));
        for _ in 0..3 {
            src.attach_shape(b, sphere.clone()).unwrap();
        }
        let encoded = encode_3d(&src);
        let frame = decode_frame(&encoded, WorldKind::World3d, limits).unwrap();
        let mut secs = split_sections(frame.payload);
        // Locate STAT section and flip the 3rd shape's generation from 1 (live) -> 2 (free),
        // creating an IdPool live_count (2) < encoded non-null shapes (3) cross-section mismatch.
        let stat_sec = secs
            .iter_mut()
            .find(|s| s.tag == u32::from_le_bytes(*b"STAT"))
            .expect("STAT section present");
        let mut needle = Vec::new();
        needle.extend_from_slice(&3u64.to_le_bytes()); // shape pool epoch = 3
        needle.extend_from_slice(&3u64.to_le_bytes()); // shape pool len = 3
        needle.extend_from_slice(&1u32.to_le_bytes()); // gen[0] = 1
        needle.extend_from_slice(&1u32.to_le_bytes()); // gen[1] = 1
        needle.extend_from_slice(&1u32.to_le_bytes()); // gen[2] = 1
        let pos = stat_sec
            .data
            .windows(needle.len())
            .position(|w| w == needle.as_slice())
            .expect("shape IdPool pattern present in STAT");
        stat_sec.data[pos + 24..pos + 28].copy_from_slice(&2u32.to_le_bytes());
        let tampered = reframe_sections(WorldKind::World3d, frame.required_capabilities, &secs);
        let mut target = build_prepopulated_3d();
        let before = target.state_digest(DigestMode::ExactInternal).unwrap();
        assert!(
            target
                .decode_binary_state_with_limits(&tampered, limits)
                .is_err(),
            "re-signed IdPool/shape count mismatch must return Err without panicking"
        );
        assert_eq!(
            target.state_digest(DigestMode::ExactInternal).unwrap(),
            before
        );
    }

    // 2. BARYXMSH canonical v1: reject schema-2 fork, -0.0 vertex bits, and spoofed distant canon.
    {
        let mesh = TriMesh3d::try_new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(100.0, 0.0, 0.0),
                Vec3::new(101.0, 0.0, 0.0),
                Vec3::new(100.0, 0.0, 1.0),
            ],
            vec![[0, 1, 2], [3, 4, 5]],
        )
        .unwrap();
        let blob = CookedMeshBlob::cook(&mesh);
        let bytes = blob.to_bytes();
        assert_eq!(bytes[8], 1);
        assert_eq!(bytes[14], 1);

        let mut schema2 = bytes.to_vec();
        schema2[8] = 2;
        assert_eq!(
            CookedMeshBlob::load_bytes(&schema2).unwrap_err(),
            PhysicsError::BinarySchema
        );

        let resign_msh = |buf: &mut [u8]| {
            let dir_count = u32::from_le_bytes(buf[48..52].try_into().unwrap()) as usize;
            let payload_start = 52 + dir_count * 16;
            let mut h = CanonicalHasher::new("BARYXMSH.v1");
            for chunk in buf[payload_start + 12..].as_chunks::<4>().0 {
                h.push_u32(u32::from_le_bytes(*chunk));
            }
            buf[16..48].copy_from_slice(&h.finalize());
        };
        let sec_offset = |buf: &[u8], tag: &[u8; 4]| -> usize {
            let dir_count = u32::from_le_bytes(buf[48..52].try_into().unwrap()) as usize;
            for i in 0..dir_count {
                let off = 52 + i * 16;
                if &buf[off..off + 4] == tag {
                    return u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()) as usize;
                }
            }
            panic!("missing section {:?}", core::str::from_utf8(tag));
        };

        // Inject -0.0 into VERT section and re-sign BARYXMSH BLAKE3 header digest.
        let mut neg_zero = bytes.to_vec();
        let vert_off = sec_offset(&neg_zero, b"VERT");
        neg_zero[vert_off..vert_off + 4].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
        resign_msh(&mut neg_zero);
        assert_eq!(
            CookedMeshBlob::load_bytes(&neg_zero).unwrap_err(),
            PhysicsError::BinaryMalformed
        );

        // Inject -0.0 into NODE root AABB min.x and re-sign.
        let mut neg_node = bytes.to_vec();
        let node_off = sec_offset(&neg_node, b"NODE");
        neg_node[node_off..node_off + 4].copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());
        resign_msh(&mut neg_node);
        assert_eq!(
            CookedMeshBlob::load_bytes(&neg_node).unwrap_err(),
            PhysicsError::BinaryMalformed
        );

        // Spoof distant vertex 3's canon index in LEAF (pointing x=100 vertex to x=0 vertex 0) and re-sign.
        let mut spoof_canon = bytes.to_vec();
        let leaf_off = sec_offset(&spoof_canon, b"LEAF");
        let packets_len =
            u32::from_le_bytes(spoof_canon[leaf_off + 4..leaf_off + 8].try_into().unwrap())
                as usize;
        let canon3_off = leaf_off + 8 + packets_len * 16 + 3 * 4;
        spoof_canon[canon3_off..canon3_off + 4].copy_from_slice(&0u32.to_le_bytes());
        resign_msh(&mut spoof_canon);
        assert_eq!(
            CookedMeshBlob::load_bytes(&spoof_canon).unwrap_err(),
            PhysicsError::BinaryMalformed
        );
    }

    // 3. BARYXLI1 live inspector: reject BARYXLI2 legacy magic & enforce write_binary atomicity.
    {
        use baryx::foundation::id::BodyId;
        use baryx::live_inspector::{
            LIVE_INSPECTOR_BINARY_MAGIC, LiveInspectorCommand, LiveInspectorFrame,
        };
        assert_eq!(LIVE_INSPECTOR_BINARY_MAGIC, b"BARYXLI1");
        let frame = LiveInspectorFrame {
            v: 1,
            dim: 3,
            tick: 5,
            fixed_dt: DT,
            label: "contract".into(),
            ..Default::default()
        };
        let mut bytes = Vec::new();
        frame.write_binary(None, &mut bytes).unwrap();
        let mut legacy = bytes.clone();
        legacy[7] = b'2';
        let mut dst = LiveInspectorFrame::default();
        assert_eq!(
            dst.decode_binary_into(&legacy),
            Err(PhysicsError::BinarySchema)
        );

        let sentinel = vec![0xDE, 0xAD, 0xBE, 0xEF];
        let mut cmd_buf = sentinel.clone();
        assert_eq!(
            LiveInspectorCommand::PickDrag {
                body_id: BodyId::from_raw(1, 1),
                target: [0.0, f64::NAN, 0.0],
                active: true,
            }
            .write_binary(&mut cmd_buf),
            Err(PhysicsError::NonFinite)
        );
        assert_eq!(cmd_buf, sentinel);
    }
}
