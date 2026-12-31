//! Deterministic SplitMix64 stateful sequence fuzzer with Jolt-style Contact/Sensor event
//! pairing, full teardown zero-leak checks, rollback replay, and cross-SIMD parity.

use std::collections::{BTreeMap, BTreeSet};

use baryx::core::events::{ContactEventKind, StepEvents};
use baryx::d2::{
    BodyDesc2d, BodyId, BodyType, Box2d, Capsule2d, Circle2d, DigestMode, JointDesc2d, JointId,
    QueryFilter2d, Shape2d, ShapeDesc2d, ShapeId, SolverConfig, World2d, World2dSnapshot,
};
use baryx::d3::{
    BodyDesc3d, Box3d, Capsule3d, JointDesc3d, JointDrive3d, JointFrame3d, QueryFilter3d, Shape3d,
    ShapeDesc3d, Sphere3d, World3d, World3dSnapshot,
};
use baryx::foundation::{
    bvh::{Ray2d, Ray3d},
    math::{Quat, Rot2, Transform2, Transform3, Vec2, Vec3},
    simd::SimdMode,
};

#[path = "../../fuzz/src/stateful_support.rs"]
mod support;
use crate::DT;
use baryx::d3::{PhysicsAreaState3d, PhysicsAreaSystem3d};
use baryx::{TransactionError, d2, d3};

#[derive(Copy, Clone)]
pub(super) struct SplitMix64(pub(super) u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    pub(super) fn f32_signed(&mut self, scale: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / 16_777_216.0;
        (unit * 2.0 - 1.0) * scale
    }
}

#[derive(Clone)]
struct ShadowBody {
    body_type: BodyType,
    can_sleep: bool,
    fixture: Option<ShapeId>,
}

#[derive(Clone)]
struct Shadow {
    live: BTreeMap<BodyId, ShadowBody>,
    dead: Vec<BodyId>,
    joints: Vec<JointId>,
    active_contacts: BTreeSet<(ShapeId, ShapeId)>,
    active_sensors: BTreeSet<(ShapeId, ShapeId)>,
}

impl Shadow {
    fn new() -> Self {
        Self {
            live: BTreeMap::new(),
            dead: Vec::new(),
            joints: Vec::new(),
            active_contacts: BTreeSet::new(),
            active_sensors: BTreeSet::new(),
        }
    }

    fn apply_events(&mut self, events: &StepEvents, label: &str, seed: u64, step: usize) {
        for e in &events.contacts {
            let key = (e.shape_a, e.shape_b);
            match e.kind {
                ContactEventKind::Begin => {
                    assert!(
                        self.active_contacts.insert(key),
                        "{label} seed={seed} step={step}: duplicate Contact Begin for {key:?}"
                    );
                }
                ContactEventKind::End => {
                    assert!(
                        self.active_contacts.remove(&key),
                        "{label} seed={seed} step={step}: unmatched Contact End for {key:?}"
                    );
                }
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => {
                    assert!(
                        normal_impulse.is_finite() && approach_speed.is_finite(),
                        "{label} seed={seed} step={step}: non-finite Contact Hit payload"
                    );
                }
            }
        }
        for e in &events.sensors {
            let key = (e.sensor_shape, e.visitor_shape);
            if e.entered {
                assert!(
                    self.active_sensors.insert(key),
                    "{label} seed={seed} step={step}: duplicate Sensor Enter for {key:?}"
                );
            } else {
                assert!(
                    self.active_sensors.remove(&key),
                    "{label} seed={seed} step={step}: unmatched Sensor Exit for {key:?}"
                );
            }
        }
    }

    fn pick_live(&self, rng: &mut SplitMix64) -> Option<BodyId> {
        if self.live.is_empty() {
            return None;
        }
        let idx = rng.range(self.live.len());
        self.live.keys().nth(idx).copied()
    }

    fn pick_dynamic(&self, rng: &mut SplitMix64) -> Option<BodyId> {
        let dyn_ids: Vec<BodyId> = self
            .live
            .iter()
            .filter_map(|(&id, b)| (b.body_type == BodyType::Dynamic).then_some(id))
            .collect();
        if dyn_ids.is_empty() {
            return None;
        }
        Some(dyn_ids[rng.range(dyn_ids.len())])
    }
}

fn shape_2d(kind: usize) -> Shape2d {
    match kind {
        0 => Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.3)).unwrap()),
        1 => Shape2d::Circle(Circle2d::try_new(0.35).unwrap()),
        2 => Shape2d::Capsule(Capsule2d::try_vertical(0.3, 0.2).unwrap()),
        3 => Shape2d::Polygon(
            d2::ConvexPolygon2d::try_from_points(
                &[
                    Vec2::new(-0.4, -0.2),
                    Vec2::new(0.3, -0.3),
                    Vec2::new(0.15, 0.4),
                ],
                0.0,
            )
            .unwrap(),
        ),
        _ => Shape2d::Scaled(
            d2::ScaledShape2d::try_new(
                shape_2d(3),
                Vec2::new(if kind == 4 { 1.2 } else { -1.2 }, 0.8),
            )
            .unwrap()
            .into(),
        ),
    }
}

fn shape_3d(kind: usize) -> Shape3d {
    match kind {
        0 => Shape3d::Box(Box3d::try_new(Vec3::new(0.4, 0.3, 0.4)).unwrap()),
        1 => Shape3d::Sphere(Sphere3d::try_new(0.35).unwrap()),
        2 => Shape3d::Capsule(Capsule3d::try_vertical(0.3, 0.2).unwrap()),
        3 => Shape3d::Cylinder(d3::Cylinder3d::try_new(0.3, 0.25).unwrap()),
        4 => Shape3d::TaperedCapsule(d3::TaperedCapsule3d::try_vertical(0.3, 0.25, 0.15).unwrap()),
        5 => {
            Shape3d::TaperedCylinder(d3::TaperedCylinder3d::try_new(0.3, 0.25, 0.15, 0.02).unwrap())
        }
        6 => Shape3d::ConvexHull(
            d3::ConvexHull3d::try_from_points(
                &[
                    Vec3::X * 0.4,
                    Vec3::Y * 0.35,
                    Vec3::Z * 0.3,
                    Vec3::splat(-0.3),
                ],
                0.0,
            )
            .unwrap()
            .into(),
        ),
        7 | 8 => Shape3d::Scaled(
            d3::ScaledShape3d::try_new(
                shape_3d(0),
                Vec3::new(if kind == 7 { 1.2 } else { -1.2 }, 0.9, 1.1),
            )
            .unwrap()
            .into(),
        ),
        9 => Shape3d::OffsetCenterOfMass(
            d3::OffsetCenterOfMassShape3d::try_new(shape_3d(0).into(), Vec3::X * 0.1)
                .unwrap()
                .into(),
        ),
        _ => Shape3d::Empty(d3::EmptyShape3d::try_new(Vec3::ZERO).unwrap()),
    }
}

fn joint_2d(a: BodyId, b: BodyId, kind: usize) -> JointDesc2d {
    let z = Vec2::ZERO;
    match kind {
        0 => JointDesc2d::revolute(a, b, z, z),
        1 => JointDesc2d::distance(a, b, z, z, 1.25),
        2 => JointDesc2d::prismatic(a, b, z, z, Vec2::X),
        3 => JointDesc2d::weld(a, b, z, z),
        4 => JointDesc2d::wheel(a, b, z, z, Vec2::Y),
        5 => JointDesc2d {
            kind: d2::JointKind2d::Motor {
                linear_offset: Vec2::X,
                angular_offset: 0.2,
                max_force: 5.0,
                max_torque: 2.0,
                correction_factor: 0.3,
            },
            ..JointDesc2d::weld(a, b, z, z)
        },
        _ => return JointDesc2d::filter(a, b),
    }
    .with_break_force(200.0)
    .with_break_torque(80.0)
}

fn joint_3d(a: BodyId, b: BodyId, kind: usize) -> JointDesc3d {
    let frame = JointFrame3d::default();
    match kind {
        0 => JointDesc3d::revolute(a, b, frame, Some((-1.0, 1.0)), None),
        1 => JointDesc3d::spherical(a, b, frame),
        2 => JointDesc3d::prismatic(a, b, frame, Some((-1.0, 1.0)), None),
        3 => JointDesc3d::distance(a, b, frame, 1.0, 1.5),
        4 => JointDesc3d::fixed(a, b, frame),
        5 => JointDesc3d::swing_twist(a, b, frame, d3::SwingTwistJoint3d::new(0.7, 0.6, -0.5, 0.5)),
        6 => JointDesc3d::gear(a, b, Vec3::X, Vec3::Z, -0.5),
        7 => JointDesc3d::pulley(
            a,
            b,
            Vec3::new(-2.0, 6.0, 0.0),
            Vec3::new(2.0, 6.0, 0.0),
            Vec3::ZERO,
            Vec3::ZERO,
            1.0,
            9.0,
            true,
        ),
        _ => JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 0.5),
    }
    .with_break_force(200.0)
    .with_break_torque(80.0)
}

fn terrain_3d(w: &mut World3d, floor: BodyId) {
    let dims = [2, 2, 2];
    let mut halo = d3::VoxelBoundaryHalo3d::try_empty(dims).unwrap();
    halo.set_face_solid(1, 0, 0, true).unwrap();
    let shapes = [
        Shape3d::TriMesh(
            d3::TriMesh3d::try_new(
                vec![Vec3::ZERO, Vec3::Z * 2.0, Vec3::new(2.0, 0.5, 0.0)],
                vec![[0, 1, 2]],
            )
            .unwrap()
            .with_triangle_materials(vec![1])
            .unwrap()
            .into(),
        ),
        Shape3d::HeightField(
            d3::HeightField3d::try_new(3, 3, Vec3::ONE, vec![0.0; 9], None, None)
                .unwrap()
                .into(),
        ),
        Shape3d::Voxels(
            d3::VoxelGrid3d::try_new(dims, Vec3::ONE, vec![0], None)
                .unwrap()
                .into(),
        ),
        Shape3d::Voxels(
            d3::VoxelGrid3d::try_new_with_boundary_halo(
                dims,
                Vec3::ONE,
                vec![0xff],
                None,
                Some(halo),
            )
            .unwrap()
            .into(),
        ),
        Shape3d::HalfSpace(d3::HalfSpace3d::try_new(Vec3::Y, -2.0).unwrap()),
    ];
    for (i, shape) in shapes.into_iter().enumerate() {
        let mut desc = ShapeDesc3d::new(shape);
        desc.local_transform.p = Vec3::new(i as f32 * 3.0 - 6.0, 0.5, 3.0);
        w.attach_shape(floor, desc).unwrap();
    }
}

fn force_areas() -> PhysicsAreaSystem3d {
    let mut areas = PhysicsAreaSystem3d::new();
    areas
        .add_area(d3::PhysicsAreaDesc3d {
            shape: d3::PhysicsAreaShape3d::Box {
                half_extents: Vec3::splat(6.0),
            },
            linear_force: Vec3::X * 0.1,
            gravity: d3::AreaGravityMode3d::Additive(Vec3::Y),
            wind: Some(d3::AreaWind3d {
                velocity: Vec3::Z,
                air_density: 1.2,
                drag_coefficient: 0.3,
                gust_amplitude: Vec3::X * 0.2,
            }),
            buoyancy: Some(d3::AreaBuoyancy3d {
                fluid_density: 0.6,
                surface_offset_local: 1.5,
                linear_drag: 0.2,
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
    areas
}

#[cfg(feature = "articulation")]
fn add_tree(w: &mut World3d) -> d3::ArticulationId {
    use d3::{ArticulationJoint, ArticulationTree, Base, JointState, LinkBody};
    let mut tree = ArticulationTree::new(
        Base::Fixed,
        Transform3 {
            p: Vec3::new(2.0, 3.0, 1.0),
            q: Quat::IDENTITY,
        },
    )
    .unwrap();
    let link = tree
        .add_link(
            0,
            Transform3::IDENTITY,
            LinkBody::from_diagonal(1.0, -Vec3::Y * 0.5, Vec3::splat(0.2)),
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let id = w.create_articulation(tree).unwrap();
    let mut desc = ShapeDesc3d::new(shape_3d(1));
    desc.local_transform.p = -Vec3::Y * 0.5;
    w.attach_articulation_shape(w.articulation_link(id, link).unwrap(), desc)
        .unwrap();
    id
}

fn assert_invariants_2d(w: &mut World2d, shadow: &Shadow, seed: u64, step: usize) {
    w.validate_invariants().unwrap();
    assert_eq!(
        w.body_count(),
        shadow.live.len(),
        "2D seed={seed} step={step}: live body count mismatch"
    );
    let mut visited = 0usize;
    w.visit_bodies(|id, tf| {
        assert!(
            shadow.live.contains_key(&id),
            "2D seed={seed} step={step}: visit_bodies exposed unknown handle {id:?}"
        );
        assert!(tf.p.is_finite() && tf.q.is_finite());
        visited += 1;
    });
    assert_eq!(visited, shadow.live.len());

    let mut expected_awake_dyn = 0usize;
    for (&id, meta) in &shadow.live {
        let tf = w
            .body_transform(id)
            .expect("2D live body must have transform");
        let (v, av) = w
            .body_velocity(id)
            .expect("2D live body must have velocity");
        assert!(tf.p.is_finite() && tf.q.is_finite() && v.is_finite() && av.is_finite());
        let awake = w.is_body_awake(id).expect("2D live body must have awake");
        if meta.body_type == BodyType::Dynamic && awake {
            expected_awake_dyn += 1;
        }
    }
    assert_eq!(
        w.awake_dynamic_body_count(),
        expected_awake_dyn,
        "2D seed={seed} step={step}: awake_dynamic_body_count mismatch"
    );

    for &stale in shadow.dead.iter().rev().take(8) {
        assert!(
            w.body_transform(stale).is_none(),
            "2D seed={seed} step={step}: stale handle {stale:?} still visible"
        );
    }

    w.sync_queries().unwrap();
    let ray = Ray2d {
        origin: Vec2::new(-12.0, 0.5),
        dir: Vec2::X,
        max_t: 24.0,
    };
    if let Some(hit) = w.cast_ray(ray, QueryFilter2d::ALL).unwrap() {
        assert!(hit.t.is_finite() && hit.point.is_finite() && hit.normal.is_finite());
        assert!(
            shadow.live.contains_key(&hit.body_id),
            "2D seed={seed} step={step}: ray hit stale body {:?}",
            hit.body_id
        );
    }
    let mut overlap = Vec::new();
    let probe = Shape2d::Box(Box2d::try_new(Vec2::splat(20.0)).unwrap());
    w.overlap_shape(
        &probe,
        Transform2::default(),
        QueryFilter2d::ALL,
        &mut overlap,
    )
    .unwrap();
    for shape_id in overlap {
        assert!(
            w.shape(shape_id).is_some(),
            "2D seed={seed} step={step}: overlap returned stale shape {shape_id:?}"
        );
    }
}

fn assert_invariants_3d(w: &mut World3d, shadow: &Shadow, seed: u64, step: usize) {
    w.validate_invariants().unwrap();
    assert_eq!(
        w.body_count(),
        shadow.live.len(),
        "3D seed={seed} step={step}: live body count mismatch"
    );
    let mut visited = 0usize;
    w.visit_bodies(|id, tf| {
        assert!(
            shadow.live.contains_key(&id),
            "3D seed={seed} step={step}: visit_bodies exposed unknown handle {id:?}"
        );
        assert!(tf.p.is_finite() && tf.q.is_finite());
        visited += 1;
    });
    assert_eq!(visited, shadow.live.len());

    let mut expected_awake_dyn = 0usize;
    for (&id, meta) in &shadow.live {
        let tf = w
            .body_transform(id)
            .expect("3D live body must have transform");
        let (v, av) = w
            .body_velocity(id)
            .expect("3D live body must have velocity");
        assert!(tf.p.is_finite() && tf.q.is_finite() && v.is_finite() && av.is_finite());
        let awake = w.is_body_awake(id).expect("3D live body must have awake");
        if meta.body_type == BodyType::Dynamic && awake {
            expected_awake_dyn += 1;
        }
    }
    assert_eq!(
        w.awake_dynamic_body_count(),
        expected_awake_dyn,
        "3D seed={seed} step={step}: awake_dynamic_body_count mismatch"
    );

    for &stale in shadow.dead.iter().rev().take(8) {
        assert!(
            w.body_transform(stale).is_none(),
            "3D seed={seed} step={step}: stale handle {stale:?} still visible"
        );
    }

    w.sync_queries().unwrap();
    let ray = Ray3d {
        origin: Vec3::new(-12.0, 0.5, 0.0),
        dir: Vec3::X,
        max_t: 24.0,
    };
    if let Some(hit) = w.cast_ray(ray, QueryFilter3d::ALL).unwrap() {
        assert!(hit.t.is_finite() && hit.point.is_finite() && hit.normal.is_finite());
        assert!(
            shadow.live.contains_key(&hit.body_id),
            "3D seed={seed} step={step}: ray hit stale body {:?}",
            hit.body_id
        );
    }
    let mut overlap = Vec::new();
    let probe = Shape3d::Box(Box3d::try_new(Vec3::splat(20.0)).unwrap());
    w.overlap_shape(
        &probe,
        Transform3::IDENTITY,
        QueryFilter3d::ALL,
        &mut overlap,
    )
    .unwrap();
    for shape_id in overlap {
        assert!(
            w.shape(shape_id).is_some(),
            "3D seed={seed} step={step}: overlap returned stale shape {shape_id:?}"
        );
    }
}

// Preserve the failing operation even when an engine call itself panics.
struct FuzzStep {
    dimension: u8,
    seed: u64,
    step: usize,
    op: usize,
    mode: SimdMode,
}

impl Drop for FuzzStep {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!(
                "{}D seed={} step={} op={} mode={:?}",
                self.dimension, self.seed, self.step, self.op, self.mode
            );
        }
    }
}

fn run_fuzz_sequence_2d(seed: u64, ops: usize, mode: SimdMode) -> [u8; 32] {
    let mut rng = SplitMix64(seed);
    let cfg = SolverConfig {
        simd_mode: mode,
        ..Default::default()
    };
    let mut w = World2d::try_with_config(Vec2::new(0.0, -9.81), cfg).unwrap();
    let mut shadow = Shadow::new();
    let mut history: Vec<(World2dSnapshot, Shadow, [u8; 32])> = Vec::new();

    let floor = w
        .create_body(BodyDesc2d::static_at(Vec2::new(0.0, -1.0)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Box(Box2d::try_new(Vec2::new(15.0, 0.5)).unwrap())),
    )
    .unwrap();
    shadow.live.insert(
        floor,
        ShadowBody {
            body_type: BodyType::Static,
            can_sleep: false,
            fixture: None,
        },
    );

    w.attach_shape(
        floor,
        ShapeDesc2d::new(Shape2d::Segment(
            d2::Segment2d::try_new(Vec2::new(-6.0, 0.5), Vec2::new(-3.0, 1.0)).unwrap(),
        )),
    )
    .unwrap();
    w.attach_chain(
        floor,
        &d2::ChainDesc2d::open([
            Vec2::new(2.0, 0.5),
            Vec2::new(3.0, 0.8),
            Vec2::new(4.0, 0.7),
            Vec2::new(5.0, 0.5),
        ]),
    )
    .unwrap();
    let variant = if seed < 0x1021 { seed } else { seed / 0x1021 } as usize;
    // Cycle the initial fixture and constraint across seeds before random edits.
    let a = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y - Vec2::X * 0.75))
        .unwrap();
    let b = w
        .create_body(BodyDesc2d::dynamic_at(Vec2::Y + Vec2::X * 0.75))
        .unwrap();
    let mut compound = d2::MutableCompoundShape2d::new();
    for x in [-0.4, 0.4] {
        compound
            .add_child(
                shape_2d(1),
                Transform2 {
                    p: Vec2::X * x,
                    ..Transform2::IDENTITY
                },
                1.0,
            )
            .unwrap();
    }
    w.attach_mutable_compound(a, &compound).unwrap();
    let mut primary_desc = ShapeDesc2d::new(shape_2d(variant % 6));
    primary_desc.enable_contact_hooks = seed & 1 != 0;
    primary_desc.material_id = 2;
    let primary = w.attach_shape(b, primary_desc).unwrap();
    for (id, fixture) in [(a, None), (b, Some(primary))] {
        shadow.live.insert(
            id,
            ShadowBody {
                body_type: BodyType::Dynamic,
                can_sleep: true,
                fixture,
            },
        );
    }
    shadow
        .joints
        .push(w.create_joint(joint_2d(a, b, variant % 7)).unwrap());
    let mut edits = SplitMix64(!seed);
    for step in 0..ops {
        let op = if step == ops / 2 { 17 } else { rng.range(20) };
        let _context = FuzzStep {
            dimension: 2,
            seed,
            step,
            op,
            mode,
        };

        let flags = edits.next_u64() as u8;
        if step % 9 == 0
            && let Some(id) = shadow.live.values().find_map(|b| b.fixture)
        {
            w.set_shape_contact_hooks(id, flags & 1 != 0).unwrap();
            assert_eq!(w.shape(id).unwrap().enable_contact_hooks, flags & 1 != 0);
            w.validate_invariants().unwrap();
        }
        if step % 23 == 0 {
            support::reserve!(w, flags);
            w.validate_invariants().unwrap();
        }
        match op {
            0..=2 => {
                if shadow.live.len() < 18 {
                    let pos = Vec2::new(rng.f32_signed(5.0), 0.5 + rng.f32_signed(2.5).abs());
                    let kind = rng.range(4);
                    let mut desc = match kind {
                        0 => BodyDesc2d::static_at(pos),
                        1 => BodyDesc2d::kinematic_at(pos),
                        _ => BodyDesc2d::dynamic_at(pos),
                    };
                    if kind == 3 {
                        desc.start_asleep = true;
                    }
                    let id = w.create_body(desc).unwrap();
                    let mut sdesc = ShapeDesc2d::new(shape_2d(rng.range(6)));
                    sdesc.enable_contact_hooks = flags & 1 != 0;
                    sdesc.material_id = 1 + u16::from(flags & 1);
                    sdesc.is_sensor = kind == 0 && rng.range(4) == 0;
                    let fixture = w.attach_shape(id, sdesc).unwrap();
                    shadow.live.insert(
                        id,
                        ShadowBody {
                            body_type: desc.body_type,
                            can_sleep: desc.enable_sleep,
                            fixture: Some(fixture),
                        },
                    );
                }
            }
            3 => {
                if let Some(id) = shadow.pick_live(&mut rng) {
                    let mut sdesc = ShapeDesc2d::new(shape_2d(rng.range(6)));
                    sdesc.enable_contact_hooks = flags & 1 != 0;
                    sdesc.material_id = 1 + u16::from(flags & 1);
                    sdesc.local_transform.p = Vec2::new(rng.f32_signed(0.4), rng.f32_signed(0.4));
                    shadow.live.get_mut(&id).unwrap().fixture =
                        Some(w.attach_shape(id, sdesc).unwrap());
                }
            }
            4 => {
                if shadow.live.len() > 2
                    && let Some(id) = shadow.pick_live(&mut rng)
                    && id != floor
                {
                    w.destroy_body(id).unwrap();
                    shadow.live.remove(&id);
                    shadow.dead.push(id);
                }
            }
            5 => {
                if let (Some(a), Some(b)) = (shadow.pick_live(&mut rng), shadow.pick_live(&mut rng))
                    && a != b
                    && (shadow.live[&a].body_type == BodyType::Dynamic
                        || shadow.live[&b].body_type == BodyType::Dynamic)
                {
                    let kind = rng.range(7);
                    let jid = w.create_joint(joint_2d(a, b, kind)).unwrap();
                    shadow.joints.push(jid);
                }
            }
            6 => {
                if let Some(jid) = shadow.joints.pop() {
                    let _ = w.destroy_joint(jid);
                }
            }
            7 => {
                if let Some(id) = shadow.pick_live(&mut rng) {
                    let tf = Transform2 {
                        p: Vec2::new(rng.f32_signed(5.0), 0.5 + rng.f32_signed(2.0).abs()),
                        q: Rot2::from_radians(rng.f32_signed(1.5)),
                    };
                    w.set_body_transform(id, tf).unwrap();
                }
            }
            8 => {
                if let Some(id) = shadow.pick_dynamic(&mut rng) {
                    match rng.range(5) {
                        0 => w
                            .set_body_velocity(
                                id,
                                Vec2::new(rng.f32_signed(3.0), rng.f32_signed(3.0)),
                                rng.f32_signed(2.0),
                            )
                            .unwrap(),
                        1 => {
                            let sleep = rng.range(2) == 0;
                            if !sleep || shadow.live[&id].can_sleep {
                                w.set_body_sleeping(id, sleep).unwrap();
                            }
                        }
                        2 => {
                            let allow = rng.range(2) == 0;
                            w.set_body_can_sleep(id, allow).unwrap();
                            shadow.live.get_mut(&id).unwrap().can_sleep = allow;
                        }
                        3 => w.set_body_bullet(id, rng.range(2) == 0).unwrap(),
                        _ => {
                            w.set_body_damping(id, 0.1, 0.2).unwrap();
                            w.set_body_gravity_scale(id, 0.5 + rng.f32_signed(0.5))
                                .unwrap();
                        }
                    }
                }
            }
            9 => {
                if let (Some(a), Some(b)) = (shadow.pick_live(&mut rng), shadow.pick_live(&mut rng))
                    && a != b
                {
                    if w.is_body_pair_ignored(a, b) {
                        w.remove_ignored_body_pair(a, b).unwrap();
                    } else {
                        w.ignore_body_pair(a, b).unwrap();
                    }
                }
            }
            10 => {
                w.shift_origin(Vec2::new(rng.f32_signed(4.0), rng.f32_signed(4.0)))
                    .unwrap();
            }
            11 => {
                let mut snap = World2dSnapshot::default();
                w.capture_snapshot(&mut snap);
                let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
                if history.len() == 4 {
                    history.remove(0);
                }
                history.push((snap, shadow.clone(), digest));
            }
            12 => {
                if !history.is_empty() {
                    let pick = rng.range(history.len());
                    let (snap, saved_shadow, expected_digest) = history[pick].clone();
                    w.restore_snapshot(&snap).unwrap();
                    w.validate_invariants().unwrap();
                    shadow = saved_shadow;
                    assert_eq!(
                        w.state_digest(DigestMode::ExactInternal).unwrap(),
                        expected_digest,
                        "2D seed={seed} step={step}: restored digest mismatch"
                    );
                    w.step(DT).unwrap();
                    w.validate_invariants().unwrap();
                    let replay_a = w.state_digest(DigestMode::ExactInternal).unwrap();
                    w.restore_snapshot(&snap).unwrap();
                    w.validate_invariants().unwrap();
                    w.step(DT).unwrap();
                    w.validate_invariants().unwrap();
                    let replay_b = w.state_digest(DigestMode::ExactInternal).unwrap();
                    assert_eq!(
                        replay_a, replay_b,
                        "2D seed={seed} step={step}: post-restore replay diverged"
                    );
                    shadow.apply_events(w.events(), "2D-replay", seed, step);
                }
            }
            13 => {
                let id = shadow.pick_live(&mut rng).unwrap();
                let meta = shadow.live.get_mut(&id).unwrap();
                if let Some(sid) = meta.fixture {
                    if rng.range(2) == 0 {
                        w.detach_shape(sid).unwrap();
                        assert!(w.shape(sid).is_none());
                        meta.fixture = None;
                    } else {
                        w.replace_shape(sid, shape_2d(rng.range(6))).unwrap();
                        assert_eq!(w.shape_owner(sid), Some(id));
                    }
                }
            }
            14 => {
                let id = shadow.pick_live(&mut rng).unwrap();
                w.set_body_enabled(id, false).unwrap();
                assert_eq!(w.is_body_enabled(id), Some(false));
                w.validate_invariants().unwrap();
                w.try_sync_transaction(|tx| tx.set_body_enabled(id, true))
                    .unwrap();
                assert_eq!(w.is_body_enabled(id), Some(true));
            }
            15 => {
                if let Some(id) = shadow.pick_dynamic(&mut rng) {
                    let mut buffers =
                        [1, 0].map(|producer| d2::CommandBuffer2d::new(step as u64, 0, producer));
                    let v = Vec2::X * rng.f32_signed(2.0);
                    buffers[0].push(id, d2::BodyWrite2d::Velocity(v, 0.0));
                    buffers[1].push(id, d2::BodyWrite2d::Velocity(-v, 0.0));
                    w.apply_batch_ordered(&mut buffers).unwrap();
                    let expected = if w.body_mobility_world(id).unwrap().1 == Vec2::ZERO {
                        Vec2::ZERO
                    } else {
                        v.flush_subnormal()
                    };
                    assert_eq!(w.body_velocity(id).unwrap().0, expected);
                }
            }
            16 => {
                let id = shadow.pick_live(&mut rng).unwrap();
                let before = w.state_digest(DigestMode::ExactInternal).unwrap();
                let result = w.try_sync_transaction(|tx| {
                    tx.destroy_body(id).unwrap();
                    Err::<(), _>("abort")
                });
                assert_eq!(result, Err(TransactionError::Operation("abort")));
                w.validate_invariants().unwrap();
                assert_eq!(
                    w.state_digest(DigestMode::ExactInternal).unwrap(),
                    before,
                    "seed={seed} step={step}: transaction rollback"
                );
            }
            17 => {
                let before = w.state_digest(DigestMode::ExactInternal).unwrap();
                let mut bytes = Vec::new();
                w.encode_binary_state(&mut bytes).unwrap();
                w.decode_binary_state(&bytes).unwrap();
                w.validate_invariants().unwrap();
                assert_eq!(
                    w.state_digest(DigestMode::ExactInternal).unwrap(),
                    before,
                    "seed={seed} step={step}: BARYXWLD"
                );
            }
            _ => {
                if op == 18 {
                    w.step_with_hooks(DT, &d2::InlineScheduler, &support::Hooks(flags))
                        .unwrap();
                } else {
                    w.step(DT).unwrap();
                }
                w.validate_invariants().unwrap();
                shadow.apply_events(w.events(), "2D", seed, step);
            }
        }

        assert_invariants_2d(&mut w, &shadow, seed, step);
    }

    w.step(DT).unwrap();
    w.validate_invariants().unwrap();
    shadow.apply_events(w.events(), "2D-final", seed, ops);
    assert_invariants_2d(&mut w, &shadow, seed, ops);
    let final_digest = w.state_digest(DigestMode::ExactInternal).unwrap();

    let to_destroy: Vec<BodyId> = shadow
        .live
        .keys()
        .copied()
        .filter(|&id| id != floor)
        .collect();
    for id in to_destroy {
        w.destroy_body(id).unwrap();
        shadow.live.remove(&id);
    }
    w.step(DT).unwrap();
    w.validate_invariants().unwrap();
    shadow.apply_events(w.events(), "2D-teardown", seed, ops + 1);
    assert!(
        shadow.active_contacts.is_empty(),
        "2D seed={seed}: leaked active contacts after full teardown: {:?}",
        shadow.active_contacts
    );
    assert!(
        shadow.active_sensors.is_empty(),
        "2D seed={seed}: leaked active sensors after full teardown: {:?}",
        shadow.active_sensors
    );
    w.destroy_body(floor).unwrap();
    w.validate_invariants().unwrap();
    assert_eq!(w.body_count(), 0);
    final_digest
}

fn run_fuzz_sequence_3d(seed: u64, ops: usize, mode: SimdMode) -> [u8; 32] {
    let mut rng = SplitMix64(seed);
    let cfg = SolverConfig {
        simd_mode: mode,
        ..Default::default()
    };
    let mut w = World3d::try_with_config(Vec3::new(0.0, -9.81, 0.0), cfg).unwrap();
    let mut shadow = Shadow::new();
    let mut areas = force_areas();
    let mut history: Vec<(World3dSnapshot, PhysicsAreaState3d, Shadow, [u8; 32])> = Vec::new();

    let floor = w
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -1.0, 0.0)))
        .unwrap();
    w.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(15.0, 0.5, 15.0)).unwrap(),
        )),
    )
    .unwrap();
    shadow.live.insert(
        floor,
        ShadowBody {
            body_type: BodyType::Static,
            can_sleep: false,
            fixture: None,
        },
    );

    terrain_3d(&mut w, floor);
    #[cfg(feature = "articulation")]
    let tree = add_tree(&mut w);
    let variant = if seed < 0x2043 { seed } else { seed / 0x2043 } as usize;
    // Cycle the initial fixture and constraint across seeds before random edits.
    let a = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y - Vec3::X * 0.75))
        .unwrap();
    let b = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y + Vec3::X * 0.75))
        .unwrap();
    let mut compound = d3::MutableCompoundShape3d::new();
    for x in [-0.4, 0.4] {
        compound
            .add_child(
                shape_3d(1),
                Transform3 {
                    p: Vec3::X * x,
                    ..Transform3::IDENTITY
                },
                1.0,
            )
            .unwrap();
    }
    w.attach_mutable_compound(a, &compound).unwrap();
    let mut primary_desc = ShapeDesc3d::new(shape_3d(variant % 11));
    primary_desc.enable_contact_hooks = seed & 1 != 0;
    primary_desc.material_id = 2;
    let primary = w.attach_shape(b, primary_desc).unwrap();
    for (id, fixture) in [(a, None), (b, Some(primary))] {
        shadow.live.insert(
            id,
            ShadowBody {
                body_type: BodyType::Dynamic,
                can_sleep: true,
                fixture,
            },
        );
    }
    shadow
        .joints
        .push(w.create_joint(joint_3d(a, b, variant % 9)).unwrap());
    let mut edits = SplitMix64(!seed);
    for step in 0..ops {
        let op = if step == ops / 2 { 17 } else { rng.range(20) };
        let _context = FuzzStep {
            dimension: 3,
            seed,
            step,
            op,
            mode,
        };

        #[cfg(feature = "articulation")]
        if step % 7 == 0 {
            w.set_articulation_joint_drive(
                w.articulation_link(tree, 1).unwrap(),
                Some(d3::Drive {
                    stiffness: 3.0,
                    damping: 0.4,
                    target_pos: Vec3::X * rng.f32_signed(0.5),
                    target_vel: Vec3::ZERO,
                    max_force: 2.0,
                    target_orientation: None,
                }),
            )
            .unwrap();
        }
        let flags = edits.next_u64() as u8;
        if step % 9 == 0
            && let Some(id) = shadow.live.values().find_map(|b| b.fixture)
        {
            w.set_shape_contact_hooks(id, flags & 1 != 0).unwrap();
            assert_eq!(w.shape(id).unwrap().enable_contact_hooks, flags & 1 != 0);
            w.validate_invariants().unwrap();
        }
        if step % 23 == 0 {
            support::reserve!(w, flags);
            w.validate_invariants().unwrap();
        }
        if step % 8 == 0 {
            support::edit_material(&mut w, flags);
            w.validate_invariants().unwrap();
        }
        match op {
            0..=2 => {
                if shadow.live.len() < 18 {
                    let pos = Vec3::new(
                        rng.f32_signed(5.0),
                        0.5 + rng.f32_signed(2.5).abs(),
                        rng.f32_signed(5.0),
                    );
                    let kind = rng.range(4);
                    let mut desc = match kind {
                        0 => BodyDesc3d::static_at(pos),
                        1 => BodyDesc3d::kinematic_at(pos),
                        _ => BodyDesc3d::dynamic_at(pos),
                    };
                    if kind == 3 {
                        desc.start_asleep = true;
                    }
                    let id = w.create_body(desc).unwrap();
                    let mut sdesc = ShapeDesc3d::new(shape_3d(rng.range(11)));
                    sdesc.enable_contact_hooks = flags & 1 != 0;
                    sdesc.material_id = 1 + u16::from(flags & 1);
                    sdesc.is_sensor = kind == 0 && rng.range(4) == 0;
                    let fixture = w.attach_shape(id, sdesc).unwrap();
                    shadow.live.insert(
                        id,
                        ShadowBody {
                            body_type: desc.body_type,
                            can_sleep: desc.enable_sleep,
                            fixture: Some(fixture),
                        },
                    );
                }
            }
            3 => {
                if let Some(id) = shadow.pick_live(&mut rng) {
                    let mut sdesc = ShapeDesc3d::new(shape_3d(rng.range(11)));
                    sdesc.enable_contact_hooks = flags & 1 != 0;
                    sdesc.material_id = 1 + u16::from(flags & 1);
                    sdesc.local_transform.p = Vec3::new(
                        rng.f32_signed(0.4),
                        rng.f32_signed(0.4),
                        rng.f32_signed(0.4),
                    );
                    shadow.live.get_mut(&id).unwrap().fixture =
                        Some(w.attach_shape(id, sdesc).unwrap());
                }
            }
            4 => {
                if shadow.live.len() > 2
                    && let Some(id) = shadow.pick_live(&mut rng)
                    && id != floor
                {
                    w.destroy_body(id).unwrap();
                    shadow.live.remove(&id);
                    shadow.dead.push(id);
                }
            }
            5 => {
                if let (Some(a), Some(b)) = (shadow.pick_live(&mut rng), shadow.pick_live(&mut rng))
                    && a != b
                    && (shadow.live[&a].body_type == BodyType::Dynamic
                        || shadow.live[&b].body_type == BodyType::Dynamic)
                {
                    let kind = rng.range(9);
                    let jid = w.create_joint(joint_3d(a, b, kind)).unwrap();
                    if matches!(kind, 0 | 2) {
                        w.set_joint_drive(
                            jid,
                            Some(JointDrive3d {
                                speed: rng.f32_signed(2.0),
                                max_effort: 5.0,
                            }),
                        )
                        .unwrap();
                    }
                    shadow.joints.push(jid);
                }
            }
            6 => {
                if let Some(jid) = shadow.joints.pop() {
                    let _ = w.destroy_joint(jid);
                }
            }
            7 => {
                if let Some(id) = shadow.pick_live(&mut rng) {
                    let p = Vec3::new(
                        rng.f32_signed(5.0),
                        0.5 + rng.f32_signed(2.0).abs(),
                        rng.f32_signed(5.0),
                    );
                    let q = Quat::from_axis_angle(Vec3::Y, rng.f32_signed(1.5));
                    w.set_body_transform(id, p, q).unwrap();
                }
            }
            8 => {
                if let Some(id) = shadow.pick_dynamic(&mut rng) {
                    match rng.range(5) {
                        0 => w
                            .set_body_velocity(
                                id,
                                Vec3::new(
                                    rng.f32_signed(3.0),
                                    rng.f32_signed(3.0),
                                    rng.f32_signed(3.0),
                                ),
                                Vec3::new(
                                    rng.f32_signed(2.0),
                                    rng.f32_signed(2.0),
                                    rng.f32_signed(2.0),
                                ),
                            )
                            .unwrap(),
                        1 => {
                            let sleep = rng.range(2) == 0;
                            if !sleep || shadow.live[&id].can_sleep {
                                w.set_body_sleeping(id, sleep).unwrap();
                            }
                        }
                        2 => {
                            let allow = rng.range(2) == 0;
                            w.set_body_can_sleep(id, allow).unwrap();
                            shadow.live.get_mut(&id).unwrap().can_sleep = allow;
                        }
                        3 => w.set_body_bullet(id, rng.range(2) == 0).unwrap(),
                        _ => {
                            w.set_body_damping(id, 0.1, 0.2).unwrap();
                            w.set_body_gravity_scale(id, 0.5 + rng.f32_signed(0.5))
                                .unwrap();
                        }
                    }
                }
            }
            9 => {
                if let (Some(a), Some(b)) = (shadow.pick_live(&mut rng), shadow.pick_live(&mut rng))
                    && a != b
                {
                    if w.is_body_pair_ignored(a, b) {
                        w.remove_ignored_body_pair(a, b).unwrap();
                    } else {
                        w.ignore_body_pair(a, b).unwrap();
                    }
                }
            }
            10 => {
                let delta = Vec3::new(
                    rng.f32_signed(4.0),
                    rng.f32_signed(4.0),
                    rng.f32_signed(4.0),
                );
                w.shift_origin(delta).unwrap();
                areas.shift_origin(delta).unwrap();
            }
            11 => {
                let mut snap = World3dSnapshot::default();
                w.capture_snapshot(&mut snap);
                let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
                if history.len() == 4 {
                    history.remove(0);
                }
                let mut state = PhysicsAreaState3d::default();
                areas.capture_state(&mut state);
                history.push((snap, state, shadow.clone(), digest));
            }
            12 => {
                if !history.is_empty() {
                    let pick = rng.range(history.len());
                    let (snap, state, saved_shadow, expected_digest) = &history[pick];
                    w.restore_snapshot(snap).unwrap();
                    w.validate_invariants().unwrap();
                    areas.restore_state(state).unwrap();
                    shadow = saved_shadow.clone();
                    assert_eq!(
                        w.state_digest(DigestMode::ExactInternal).unwrap(),
                        *expected_digest,
                        "3D seed={seed} step={step}: restored digest mismatch"
                    );
                    areas.apply(&mut w, DT).unwrap();
                    w.step(DT).unwrap();
                    w.validate_invariants().unwrap();
                    let replay_a = w.state_digest(DigestMode::ExactInternal).unwrap();
                    w.restore_snapshot(snap).unwrap();
                    w.validate_invariants().unwrap();
                    areas.restore_state(state).unwrap();
                    areas.apply(&mut w, DT).unwrap();
                    w.step(DT).unwrap();
                    w.validate_invariants().unwrap();
                    let replay_b = w.state_digest(DigestMode::ExactInternal).unwrap();
                    assert_eq!(
                        replay_a, replay_b,
                        "3D seed={seed} step={step}: post-restore replay diverged"
                    );
                    shadow.apply_events(w.events(), "3D-replay", seed, step);
                }
            }
            13 => {
                let id = shadow.pick_live(&mut rng).unwrap();
                let meta = shadow.live.get_mut(&id).unwrap();
                if let Some(sid) = meta.fixture {
                    if rng.range(2) == 0 {
                        w.detach_shape(sid).unwrap();
                        assert!(w.shape(sid).is_none());
                        meta.fixture = None;
                    } else {
                        w.replace_shape(sid, shape_3d(rng.range(11))).unwrap();
                        assert_eq!(w.shape_owner(sid), Some(id));
                    }
                }
            }
            14 => {
                let id = shadow.pick_live(&mut rng).unwrap();
                w.set_body_enabled(id, false).unwrap();
                assert_eq!(w.is_body_enabled(id), Some(false));
                w.validate_invariants().unwrap();
                w.try_sync_transaction(|tx| tx.set_body_enabled(id, true))
                    .unwrap();
                assert_eq!(w.is_body_enabled(id), Some(true));
            }
            15 => {
                if let Some(id) = shadow.pick_dynamic(&mut rng) {
                    let mut buffers =
                        [1, 0].map(|producer| d3::CommandBuffer3d::new(step as u64, 0, producer));
                    let v = Vec3::X * rng.f32_signed(2.0);
                    buffers[0].push(id, d3::BodyWrite3d::Velocity(v, Vec3::ZERO));
                    buffers[1].push(id, d3::BodyWrite3d::Velocity(-v, Vec3::ZERO));
                    w.apply_batch_ordered(&mut buffers).unwrap();
                    assert_eq!(w.body_velocity(id).unwrap().0, v);
                }
            }
            16 => {
                let id = shadow.pick_live(&mut rng).unwrap();
                let before = w.state_digest(DigestMode::ExactInternal).unwrap();
                let result = w.try_sync_transaction(|tx| {
                    tx.destroy_body(id).unwrap();
                    Err::<(), _>("abort")
                });
                assert_eq!(result, Err(TransactionError::Operation("abort")));
                w.validate_invariants().unwrap();
                assert_eq!(
                    w.state_digest(DigestMode::ExactInternal).unwrap(),
                    before,
                    "seed={seed} step={step}: transaction rollback"
                );
            }
            17 => {
                let before = w.state_digest(DigestMode::ExactInternal).unwrap();
                let mut bytes = Vec::new();
                w.encode_binary_state(&mut bytes).unwrap();
                w.decode_binary_state(&bytes).unwrap();
                w.validate_invariants().unwrap();
                assert_eq!(
                    w.state_digest(DigestMode::ExactInternal).unwrap(),
                    before,
                    "seed={seed} step={step}: BARYXWLD"
                );
            }
            _ => {
                areas.apply(&mut w, DT).unwrap();
                if op == 18 {
                    w.step_with_hooks(DT, &d2::InlineScheduler, &support::Hooks(flags))
                        .unwrap();
                } else {
                    w.step(DT).unwrap();
                }
                w.validate_invariants().unwrap();
                shadow.apply_events(w.events(), "3D", seed, step);
            }
        }

        assert_invariants_3d(&mut w, &shadow, seed, step);
    }

    areas.apply(&mut w, DT).unwrap();
    w.step(DT).unwrap();
    w.validate_invariants().unwrap();
    shadow.apply_events(w.events(), "3D-final", seed, ops);
    assert_invariants_3d(&mut w, &shadow, seed, ops);
    let final_digest = w.state_digest(DigestMode::ExactInternal).unwrap();

    #[cfg(feature = "articulation")]
    w.destroy_articulation(tree).unwrap();
    areas.clear();
    let to_destroy: Vec<BodyId> = shadow
        .live
        .keys()
        .copied()
        .filter(|&id| id != floor)
        .collect();
    for id in to_destroy {
        w.destroy_body(id).unwrap();
        shadow.live.remove(&id);
    }
    areas.apply(&mut w, DT).unwrap();
    w.step(DT).unwrap();
    w.validate_invariants().unwrap();
    shadow.apply_events(w.events(), "3D-teardown", seed, ops + 1);
    assert!(
        shadow.active_contacts.is_empty(),
        "3D seed={seed}: leaked active contacts after full teardown: {:?}",
        shadow.active_contacts
    );
    assert!(
        shadow.active_sensors.is_empty(),
        "3D seed={seed}: leaked active sensors after full teardown: {:?}",
        shadow.active_sensors
    );
    w.destroy_body(floor).unwrap();
    w.validate_invariants().unwrap();
    assert_eq!(w.body_count(), 0);
    final_digest
}

#[test]
fn stateful_sequence_fuzz_2d_and_3d() {
    for seed in 1_u64..=32 {
        let _ = run_fuzz_sequence_2d(seed * 0x1021, 55, SimdMode::Auto);
        let _ = run_fuzz_sequence_3d(seed * 0x2043, 55, SimdMode::Auto);
    }
}

#[test]
fn stateful_fuzz_cross_simd_parity_2d_and_3d() {
    let modes = [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ];
    for seed in [101_u64, 202, 303, 404] {
        let base_2d = run_fuzz_sequence_2d(seed, 80, SimdMode::Scalar4);
        let base_3d = run_fuzz_sequence_3d(seed, 80, SimdMode::Scalar4);
        for mode in modes {
            assert_eq!(
                run_fuzz_sequence_2d(seed, 80, mode),
                base_2d,
                "2D stateful fuzz diverged on seed={seed} mode={mode:?}"
            );
            assert_eq!(
                run_fuzz_sequence_3d(seed, 80, mode),
                base_3d,
                "3D stateful fuzz diverged on seed={seed} mode={mode:?}"
            );
        }
    }
}
