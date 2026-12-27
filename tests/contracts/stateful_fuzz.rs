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

use crate::DT;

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

fn random_shape_2d(rng: &mut SplitMix64) -> Shape2d {
    match rng.range(3) {
        0 => Shape2d::Box(Box2d::try_new(Vec2::new(0.4, 0.3)).unwrap()),
        1 => Shape2d::Circle(Circle2d::try_new(0.35).unwrap()),
        _ => Shape2d::Capsule(Capsule2d::try_vertical(0.3, 0.2).unwrap()),
    }
}

fn random_shape_3d(rng: &mut SplitMix64) -> Shape3d {
    match rng.range(3) {
        0 => Shape3d::Box(Box3d::try_new(Vec3::new(0.4, 0.3, 0.4)).unwrap()),
        1 => Shape3d::Sphere(Sphere3d::try_new(0.35).unwrap()),
        _ => Shape3d::Capsule(Capsule3d::try_vertical(0.3, 0.2).unwrap()),
    }
}

fn assert_invariants_2d(w: &mut World2d, shadow: &Shadow, seed: u64, step: usize) {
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
    if let Some(hit) = w.cast_ray(ray, QueryFilter2d::ALL) {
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
        },
    );

    for step in 0..ops {
        let op = rng.range(14);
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
                    let mut sdesc = ShapeDesc2d::new(random_shape_2d(&mut rng));
                    sdesc.is_sensor = kind == 0 && rng.range(4) == 0;
                    w.attach_shape(id, sdesc).unwrap();
                    shadow.live.insert(
                        id,
                        ShadowBody {
                            body_type: desc.body_type,
                            can_sleep: desc.enable_sleep,
                        },
                    );
                }
            }
            3 => {
                if let Some(id) = shadow.pick_live(&mut rng) {
                    let mut sdesc = ShapeDesc2d::new(random_shape_2d(&mut rng));
                    sdesc.local_transform.p = Vec2::new(rng.f32_signed(0.4), rng.f32_signed(0.4));
                    let _ = w.attach_shape(id, sdesc);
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
                    let desc = JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO);
                    if let Ok(jid) = w.create_joint(desc) {
                        shadow.joints.push(jid);
                    }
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
                let digest = w.canonical_digest(DigestMode::ExactInternal).unwrap();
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
                    shadow = saved_shadow;
                    assert_eq!(
                        w.canonical_digest(DigestMode::ExactInternal).unwrap(),
                        expected_digest,
                        "2D seed={seed} step={step}: restored digest mismatch"
                    );
                    w.step_default(DT).unwrap();
                    let replay_a = w.canonical_digest(DigestMode::ExactInternal).unwrap();
                    w.restore_snapshot(&snap).unwrap();
                    w.step_default(DT).unwrap();
                    let replay_b = w.canonical_digest(DigestMode::ExactInternal).unwrap();
                    assert_eq!(
                        replay_a, replay_b,
                        "2D seed={seed} step={step}: post-restore replay diverged"
                    );
                    shadow.apply_events(w.events(), "2D-replay", seed, step);
                }
            }
            _ => {
                w.step_default(DT).unwrap();
                shadow.apply_events(w.events(), "2D", seed, step);
            }
        }

        assert_invariants_2d(&mut w, &shadow, seed, step);
    }

    w.step_default(DT).unwrap();
    shadow.apply_events(w.events(), "2D-final", seed, ops);
    assert_invariants_2d(&mut w, &shadow, seed, ops);
    let final_digest = w.canonical_digest(DigestMode::ExactInternal).unwrap();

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
    w.step_default(DT).unwrap();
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
    let mut history: Vec<(World3dSnapshot, Shadow, [u8; 32])> = Vec::new();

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
        },
    );

    for step in 0..ops {
        let op = rng.range(14);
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
                    let mut sdesc = ShapeDesc3d::new(random_shape_3d(&mut rng));
                    sdesc.is_sensor = kind == 0 && rng.range(4) == 0;
                    w.attach_shape(id, sdesc).unwrap();
                    shadow.live.insert(
                        id,
                        ShadowBody {
                            body_type: desc.body_type,
                            can_sleep: desc.enable_sleep,
                        },
                    );
                }
            }
            3 => {
                if let Some(id) = shadow.pick_live(&mut rng) {
                    let mut sdesc = ShapeDesc3d::new(random_shape_3d(&mut rng));
                    sdesc.local_transform.p = Vec3::new(
                        rng.f32_signed(0.4),
                        rng.f32_signed(0.4),
                        rng.f32_signed(0.4),
                    );
                    let _ = w.attach_shape(id, sdesc);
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
                    let desc = JointDesc3d::revolute(a, b, JointFrame3d::default(), None, None);
                    if let Ok(jid) = w.create_joint(desc) {
                        let _ = w.set_joint_drive(
                            jid,
                            Some(JointDrive3d {
                                speed: rng.f32_signed(2.0),
                                max_effort: 5.0,
                            }),
                        );
                        shadow.joints.push(jid);
                    }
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
                w.shift_origin(Vec3::new(
                    rng.f32_signed(4.0),
                    rng.f32_signed(4.0),
                    rng.f32_signed(4.0),
                ))
                .unwrap();
            }
            11 => {
                let mut snap = World3dSnapshot::default();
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
                    let (snap, saved_shadow, expected_digest) = &history[pick];
                    w.restore_snapshot(snap).unwrap();
                    shadow = saved_shadow.clone();
                    assert_eq!(
                        w.state_digest(DigestMode::ExactInternal).unwrap(),
                        *expected_digest,
                        "3D seed={seed} step={step}: restored digest mismatch"
                    );
                    w.step(DT).unwrap();
                    let replay_a = w.state_digest(DigestMode::ExactInternal).unwrap();
                    w.restore_snapshot(snap).unwrap();
                    w.step(DT).unwrap();
                    let replay_b = w.state_digest(DigestMode::ExactInternal).unwrap();
                    assert_eq!(
                        replay_a, replay_b,
                        "3D seed={seed} step={step}: post-restore replay diverged"
                    );
                    shadow.apply_events(w.events(), "3D-replay", seed, step);
                }
            }
            _ => {
                w.step(DT).unwrap();
                shadow.apply_events(w.events(), "3D", seed, step);
            }
        }

        assert_invariants_3d(&mut w, &shadow, seed, step);
    }

    w.step(DT).unwrap();
    shadow.apply_events(w.events(), "3D-final", seed, ops);
    assert_invariants_3d(&mut w, &shadow, seed, ops);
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
