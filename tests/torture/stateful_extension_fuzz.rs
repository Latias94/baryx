//! "SplitMix64 Cross-Extension & SoftBody Fuzzer": deterministic interleaved multi-extension
//! sequence fuzzer with strict Begin/End Contact & Sensor pairing, rollback replay parity,
//! `BARYXWLD` checkpoints, and clean full teardown.

use crate::helpers::{HostState, host_digest};
use baryx::RollbackParticipant;
use baryx::character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
use baryx::core::events::{ContactEventKind, StepEvents};
use baryx::d3::{
    BodyDesc3d, BodyId, BodyPose3d, BodyType, Box3d, BuoyancySurface3d, Capsule3d, CommandBuffer3d,
    CompoundChildId, CompoundHandle3d, DigestMode, HalfSpace3d, InlineScheduler, JointDesc3d,
    JointFrame3d, JointId, PhysicsError, Quat, ReconcilePolicy, RollbackRing, Shape3d, ShapeDesc3d,
    ShapeId, Sphere3d, Transform3, Vec3, World3d, World3dSnapshot,
};
use baryx::ragdoll::{RagdollAsset3d, RagdollMode, RagdollPool3d};
use baryx::softbody::{SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d};
use baryx::vehicle::{
    MotorcycleController3d, MotorcycleDesc3d, MotorcycleInput3d, TrackedVehicleController3d,
    TrackedVehicleDesc3d, TrackedVehicleInput3d, VehicleController3d, VehicleInput,
    WheelCorrection3d,
};
use std::collections::{BTreeMap, BTreeSet};

use crate::helpers::{
    SplitMix64, assert_world_all_finite, boat_compound, four_wheel_car_desc, spawn_vehicle_chassis,
};
use crate::{DT, GRAVITY_3D};

#[derive(Clone)]
struct FuzzShadow {
    /// Non-permanent dynamically spawned rigid bodies (safe to mutate/destroy freely).
    props: BTreeSet<BodyId>,
    /// Live mutable compounds attached to prop bodies (`body -> (handle, live_children)`).
    compounds: BTreeMap<BodyId, (CompoundHandle3d, Vec<CompoundChildId>)>,
    /// Transient sensors dynamically attached to prop bodies (`body -> sensor shapes`).
    prop_sensors: BTreeMap<BodyId, Vec<ShapeId>>,
    /// Live joints created by fuzzer ops.
    joints: Vec<JointId>,
    /// Active softbody particle-to-body anchors (`particle_idx -> body_id`).
    pinned_bodies: BTreeMap<usize, BodyId>,
    /// Host-owned buoyancy plane (shifted whenever `world.shift_origin` runs).
    buoyancy: BuoyancySurface3d<Vec3>,
    /// Current cumulative reference origin for ragdoll animation targets.
    origin: Vec3,
    /// Strict Begin/End contact pairing shadow.
    active_contacts: BTreeSet<(ShapeId, ShapeId)>,
    /// Strict Enter/Exit sensor pairing shadow.
    active_sensors: BTreeSet<(ShapeId, ShapeId)>,
}

impl FuzzShadow {
    fn new(buoyancy: BuoyancySurface3d<Vec3>) -> Self {
        Self {
            props: BTreeSet::new(),
            compounds: BTreeMap::new(),
            prop_sensors: BTreeMap::new(),
            joints: Vec::new(),
            pinned_bodies: BTreeMap::new(),
            buoyancy,
            origin: Vec3::ZERO,
            active_contacts: BTreeSet::new(),
            active_sensors: BTreeSet::new(),
        }
    }

    fn apply_events(&mut self, events: &StepEvents, seed: u64, op: usize, phase: &str) {
        for e in &events.contacts {
            let key = (e.shape_a, e.shape_b);
            match e.kind {
                ContactEventKind::Begin => {
                    assert!(
                        self.active_contacts.insert(key),
                        "seed={seed} op={op} ({phase}): duplicate Contact Begin for {key:?}"
                    );
                }
                ContactEventKind::End => {
                    assert!(
                        self.active_contacts.remove(&key),
                        "seed={seed} op={op} ({phase}): unmatched Contact End for {key:?}"
                    );
                }
                ContactEventKind::Hit {
                    normal_impulse,
                    approach_speed,
                } => {
                    assert!(
                        normal_impulse.is_finite() && approach_speed.is_finite(),
                        "seed={seed} op={op} ({phase}): non-finite Contact Hit payload"
                    );
                }
            }
        }
        for e in &events.sensors {
            let key = (e.sensor_shape, e.visitor_shape);
            if e.entered {
                assert!(
                    self.active_sensors.insert(key),
                    "seed={seed} op={op} ({phase}): duplicate Sensor Enter for {key:?}"
                );
            } else {
                assert!(
                    self.active_sensors.remove(&key),
                    "seed={seed} op={op} ({phase}): unmatched Sensor Exit for {key:?}"
                );
            }
        }
    }

    fn pick_prop(&self, rng: &mut SplitMix64) -> Option<BodyId> {
        if self.props.is_empty() {
            return None;
        }
        let idx = rng.range(self.props.len());
        self.props.iter().nth(idx).copied()
    }
}

fn random_primitive_shape(rng: &mut SplitMix64) -> Shape3d {
    match rng.range(3) {
        0 => Shape3d::Box(Box3d::try_new(Vec3::new(0.45, 0.35, 0.45)).unwrap()),
        1 => Shape3d::Sphere(Sphere3d::try_new(0.4).unwrap()),
        _ => Shape3d::Capsule(Capsule3d::try_vertical(0.3, 0.2).unwrap()),
    }
}

struct SavedStepMeta {
    host: HostState,
    step_index: u64,
    shadow: FuzzShadow,
    world_digest: [u8; 32],
    sb_digest: [u8; 32],
}

fn run_extension_fuzz_seed(seed: u64, ops: usize) {
    let rebind = |world: &World3d,
                  car: &mut VehicleController3d,
                  bike: &mut MotorcycleController3d,
                  tank: &mut TrackedVehicleController3d| {
        *car = VehicleController3d::rebind(
            world,
            world.constraint_handle(car.constraint_id().raw()).unwrap(),
            Default::default(),
        )
        .unwrap();
        *bike = MotorcycleController3d::rebind(
            world,
            world.constraint_handle(bike.constraint_id().raw()).unwrap(),
            Default::default(),
        )
        .unwrap();
        *tank = TrackedVehicleController3d::rebind(
            world,
            world.constraint_handle(tank.constraint_id().raw()).unwrap(),
            Default::default(),
        )
        .unwrap();
    };
    let mut rng = SplitMix64(seed);
    let mut world = World3d::new();

    // Permanent environment: floor + seabed.
    let floor = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.25, 0.0)))
        .unwrap();
    world
        .attach_shape(
            floor,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(28.0, 0.25, 28.0)).unwrap(),
            )),
        )
        .unwrap();
    let seabed = world
        .create_body(BodyDesc3d::static_at(Vec3::new(0.0, -4.0, 0.0)))
        .unwrap();
    world
        .attach_shape(
            seabed,
            ShapeDesc3d::new(Shape3d::HalfSpace(
                HalfSpace3d::try_new(Vec3::Y, 0.0).unwrap(),
            )),
        )
        .unwrap();

    let mut buoy = BuoyancySurface3d::try_new(Vec3::new(0.0, 0.2, 0.0), Vec3::Y, 900.0).unwrap();
    buoy.linear_drag = 0.8;
    buoy.angular_drag = 0.5;

    // Permanent extensions registered once up front.
    let mut character =
        CharacterVirtual3d::new(CharacterSettings3d::default(), Vec3::new(-4.0, 0.85, 0.0))
            .unwrap();
    let stand_shape = character.shape_id();
    let crouch_shape = character
        .register_shape(Shape3d::Box(
            Box3d::try_new(Vec3::new(0.28, 0.35, 0.28)).unwrap(),
        ))
        .unwrap();
    let mut char_cmds = CommandBuffer3d::new(0, 0, 1);

    let car_chassis = spawn_vehicle_chassis(
        &mut world,
        Vec3::new(-10.0, 0.85, 0.0),
        Vec3::new(0.85, 0.25, 1.55),
        500.0,
    );
    let mut car =
        VehicleController3d::register(&mut world, 2, car_chassis, four_wheel_car_desc()).unwrap();

    let bike_chassis = spawn_vehicle_chassis(
        &mut world,
        Vec3::new(-10.0, 0.85, 5.0),
        Vec3::new(0.25, 0.3, 0.95),
        450.0,
    );
    let mut bike =
        MotorcycleController3d::register(&mut world, 3, bike_chassis, MotorcycleDesc3d::default())
            .unwrap();

    let tank_chassis = spawn_vehicle_chassis(
        &mut world,
        Vec3::new(10.0, 0.85, -5.0),
        Vec3::new(1.0, 0.35, 1.6),
        650.0,
    );
    let mut tank = TrackedVehicleController3d::register(
        &mut world,
        4,
        tank_chassis,
        TrackedVehicleDesc3d::default(),
    )
    .unwrap();

    let rag_asset = RagdollAsset3d::humanoid_preset().unwrap();
    let rag_park = BodyPose3d::new(Vec3::new(12.0, 2.0, 8.0), Quat::IDENTITY);
    let mut ragdoll = RagdollPool3d::new(&mut world, rag_asset.clone(), 2, rag_park).unwrap();
    let local_bind: Vec<Transform3> = rag_asset.bones().iter().map(|b| b.bind_pose).collect();

    let sb_asset = SoftBodyAsset3d::cloth_grid(3, 3, 0.3, 0.06, 1e-5, 1e-3).unwrap();
    let mut softbody = SoftBodyController3d::new(
        sb_asset,
        BodyPose3d::new(Vec3::new(2.0, 2.2, 2.0), Quat::IDENTITY),
        SoftBodyConfig3d::default(),
    )
    .unwrap();

    let permanent_body_count = world.body_count();
    let mut shadow = FuzzShadow::new(buoy);
    let mut ring = RollbackRing::<World3dSnapshot>::try_with_capacity(8).unwrap();
    let mut saved_meta: Vec<SavedStepMeta> = Vec::new();

    // Persistent inputs mutated by fuzzer ops and consumed on each step.
    let mut char_vel = Vec3::new(1.0, 0.0, 0.0);
    let mut car_in = VehicleInput::default();
    let mut bike_in = MotorcycleInput3d::default();
    let mut tank_in = TrackedVehicleInput3d::default();

    let do_step = |world: &mut World3d,
                   shadow: &mut FuzzShadow,
                   character: &mut CharacterVirtual3d,
                   char_cmds: &mut CommandBuffer3d,
                   car: &mut VehicleController3d,
                   bike: &mut MotorcycleController3d,
                   tank: &mut TrackedVehicleController3d,
                   ragdoll: &mut RagdollPool3d,
                   softbody: &mut SoftBodyController3d,
                   char_vel: Vec3,
                   car_in: VehicleInput,
                   bike_in: MotorcycleInput3d,
                   tank_in: TrackedVehicleInput3d,
                   op: usize,
                   phase: &str| {
        // Apply buoyancy to up to 3 props.
        for &prop in shadow.props.iter().take(3) {
            let _ = world.apply_buoyancy_impulse(prop, &shadow.buoyancy, DT);
        }
        let tick = world.step_index();
        let q = world.sync_queries().unwrap();
        char_cmds.clear(tick);
        character.update_ground_velocity(&q).unwrap();
        character.set_relative_velocity(char_vel).unwrap();
        character
            .extended_update(DT, GRAVITY_3D, UpdateSettings::default(), &q, char_cmds)
            .unwrap();
        world
            .apply_batch_ordered(core::slice::from_mut(char_cmds))
            .unwrap();

        car.prepare_step(world, DT, car_in).unwrap();
        bike.prepare_step(world, DT, bike_in).unwrap();
        tank.prepare_step(world, DT, tank_in).unwrap();
        ragdoll.prepare_step(world, DT).unwrap();
        softbody.prepare_step(world, DT, &InlineScheduler).unwrap();
        world
            .step_with_options(DT, &InlineScheduler, &ragdoll.collision_filter(), None)
            .unwrap();
        world
            .validate_invariants()
            .inspect_err(|e| eprintln!("seed={seed} op={op}: {e:?}"))
            .unwrap();
        shadow.apply_events(world.events(), seed, op, phase);

        // Verify all outputs are strictly finite every single tick.
        assert_world_all_finite(world, &format!("fuzz-seed-{seed}-op-{op}-{phase}"));
        assert!(
            character.position().is_finite() && character.linear_velocity().is_finite(),
            "seed={seed} op={op}: non-finite character"
        );
        for i in 0..4 {
            assert!(
                car.wheel_state(world, i)
                    .unwrap()
                    .suspension_force
                    .is_finite()
            );
        }
        assert!(bike.telemetry(world).unwrap().lean_angle.is_finite());
        assert!(
            tank.telemetry(world)
                .unwrap()
                .left
                .suspension_force
                .is_finite()
        );
        for p in softbody.particle_positions() {
            assert!(
                p.is_finite(),
                "seed={seed} op={op}: non-finite softbody pos"
            );
        }
        for v in softbody.particle_velocities() {
            assert!(
                v.is_finite(),
                "seed={seed} op={op}: non-finite softbody vel"
            );
        }
    };

    for op in 0..ops {
        let action = rng.range(22);
        match action {
            // 0..=1: Spawn rigid prop (primitive, sensor, or VHACD MutableCompoundShape3d).
            0..=1 => {
                if shadow.props.len() < 12 {
                    let pos = shadow.origin
                        + Vec3::new(
                            rng.f32_signed(6.0),
                            0.6 + rng.f32_unit() * 2.5,
                            rng.f32_signed(6.0),
                        );
                    let id = world.create_body(BodyDesc3d::dynamic_at(pos)).unwrap();
                    match rng.range(4) {
                        0 => {
                            let comp = boat_compound(450.0);
                            let children: Vec<_> = comp.children().map(|(cid, _)| cid).collect();
                            let handle = world.attach_mutable_compound(id, &comp).unwrap();
                            shadow.compounds.insert(id, (handle, children));
                        }
                        1 => {
                            let mut sd = ShapeDesc3d::new(random_primitive_shape(&mut rng));
                            sd.is_sensor = true;
                            world.attach_shape(id, sd).unwrap();
                        }
                        _ => {
                            world
                                .attach_shape(
                                    id,
                                    ShapeDesc3d::new(random_primitive_shape(&mut rng)),
                                )
                                .unwrap();
                        }
                    }
                    shadow.props.insert(id);
                }
            }
            // 2: Destroy random prop body (verify softbody dangling-anchor rejection if attached).
            2 => {
                if let Some(id) = shadow.pick_prop(&mut rng) {
                    world.destroy_body(id).unwrap();
                    shadow.props.remove(&id);
                    shadow.compounds.remove(&id);
                    shadow.prop_sensors.remove(&id);
                    let attached: Vec<usize> = shadow
                        .pinned_bodies
                        .iter()
                        .filter_map(|(&pidx, &bid)| (bid == id).then_some(pidx))
                        .collect();
                    if !attached.is_empty() {
                        let w_before = world.state_digest(DigestMode::ExactInternal).unwrap();
                        let s_before = softbody.state_digest();
                        assert_eq!(
                            softbody.prepare_step(&mut world, DT, &InlineScheduler),
                            Err(PhysicsError::InvalidHandle),
                            "seed={seed} op={op}: destroyed softbody anchor must fail atomically"
                        );
                        assert_eq!(
                            world.state_digest(DigestMode::ExactInternal).unwrap(),
                            w_before
                        );
                        assert_eq!(softbody.state_digest(), s_before);
                        for pidx in attached {
                            softbody.clear_particle_pin(pidx).unwrap();
                            shadow.pinned_bodies.remove(&pidx);
                        }
                    }
                }
            }
            // 3: MutableCompoundShape3d add_compound_child / remove_compound_child.
            3 => {
                if let Some(&body) = shadow.compounds.keys().next() {
                    let (handle, children) = shadow.compounds.get_mut(&body).unwrap();
                    if children.len() > 1 && rng.range(2) == 0 {
                        let cid = children.pop().unwrap();
                        let _ = world.remove_compound_child(*handle, cid);
                    } else if children.len() < 6 {
                        let mut sd =
                            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
                        sd.local_transform = Transform3 {
                            p: Vec3::new(
                                rng.f32_signed(0.5),
                                rng.f32_signed(0.5),
                                rng.f32_signed(0.5),
                            ),
                            q: Quat::IDENTITY,
                        };
                        if let Ok(cid) = world.add_compound_child(*handle, sd) {
                            children.push(cid);
                        }
                    }
                }
            }
            // 4: Create breakable Revolute/Fixed or mechanical Gear/Pulley/RackAndPinion joint.
            4 => {
                if shadow.joints.len() < 8
                    && let (Some(a), Some(b)) =
                        (shadow.pick_prop(&mut rng), shadow.pick_prop(&mut rng))
                    && a != b
                {
                    let desc = match rng.range(5) {
                        0 => JointDesc3d::revolute(a, b, JointFrame3d::default(), None, None)
                            .with_break_force(3000.0),
                        1 => JointDesc3d::fixed(a, b, JointFrame3d::default())
                            .with_break_force(3000.0)
                            .with_break_torque(2000.0),
                        2 => JointDesc3d::gear(a, b, Vec3::X, Vec3::X, -0.5),
                        3 => JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Z, 0.5),
                        _ => {
                            let ga = shadow.origin + Vec3::new(-2.0, 5.0, 0.0);
                            let gb = shadow.origin + Vec3::new(2.0, 5.0, 0.0);
                            JointDesc3d::pulley(
                                a,
                                b,
                                ga,
                                gb,
                                Vec3::ZERO,
                                Vec3::ZERO,
                                1.0,
                                8.0,
                                true,
                            )
                        }
                    };
                    if let Ok(jid) = world.create_joint(desc) {
                        shadow.joints.push(jid);
                    }
                }
            }
            // 5: Destroy a joint.
            5 => {
                if let Some(jid) = shadow.joints.pop() {
                    let _ = world.destroy_joint(jid);
                }
            }
            // 6: SoftBodyController3d pin / unpin / attach / wind.
            6 => {
                let pidx = rng.range(softbody.particle_count());
                match rng.range(4) {
                    0 => {
                        let p = shadow.origin
                            + Vec3::new(
                                2.0 + rng.f32_signed(0.5),
                                2.0 + rng.f32_signed(0.4),
                                2.0 + rng.f32_signed(0.5),
                            );
                        let _ = softbody.set_particle_pin(pidx, p);
                        shadow.pinned_bodies.remove(&pidx);
                    }
                    1 => {
                        let _ = softbody.clear_particle_pin(pidx);
                        shadow.pinned_bodies.remove(&pidx);
                    }
                    2 => {
                        if let Some(target) = shadow.pick_prop(&mut rng) {
                            let _ = softbody.attach_particle_to_body(pidx, target, Vec3::ZERO);
                            shadow.pinned_bodies.insert(pidx, target);
                        }
                    }
                    _ => {
                        let wind = Vec3::new(
                            rng.f32_signed(3.0),
                            rng.f32_signed(1.0),
                            rng.f32_signed(3.0),
                        );
                        softbody.set_wind(wind).unwrap();
                    }
                }
            }
            // 7: Random vehicle / motorcycle / tracked inputs + occasional reconcile_state.
            7 => {
                car_in = VehicleInput {
                    throttle: rng.f32_unit(),
                    brake: if rng.range(4) == 0 {
                        rng.f32_unit() * 0.5
                    } else {
                        0.0
                    },
                    handbrake: 0.0,
                    steer: rng.f32_signed(0.7),
                    gear: None,
                    ..Default::default()
                };
                bike_in = MotorcycleInput3d {
                    throttle: rng.f32_unit(),
                    brake: 0.0,
                    steer: rng.f32_signed(0.5),
                };
                tank_in = TrackedVehicleInput3d::from_throttle_steer(
                    rng.f32_signed(0.8),
                    rng.f32_signed(0.6),
                );
                if rng.range(3) == 0 {
                    let pose = world.body_transform(car_chassis).unwrap();
                    let (v, w) = world.body_velocity(car_chassis).unwrap();
                    let wc: Vec<_> = (0..4)
                        .map(|i| {
                            let st = car.wheel_state(&world, i).unwrap();
                            WheelCorrection3d {
                                spin_angle: st.spin_angle,
                                angular_velocity: st.angular_velocity,
                                compression: st.compression,
                            }
                        })
                        .collect();
                    let delta = if rng.range(2) == 0 { 0.02 } else { 0.3 };
                    let _ = car.reconcile_state(
                        &mut world,
                        BodyPose3d::new(pose.p + Vec3::new(delta, 0.0, 0.0), pose.q),
                        v,
                        w,
                        &wc,
                        ReconcilePolicy::default(),
                    );
                }
            }
            // 8: RagdollPool3d spawn / mode-switch / drive / park.
            8 => {
                let slot = rng.range(ragdoll.capacity());
                let cur_mode = ragdoll.instance(slot).unwrap().mode();
                if cur_mode == RagdollMode::Parked {
                    let mut poses = vec![
                        BodyPose3d::new(shadow.origin, Quat::IDENTITY);
                        rag_asset.bones().len()
                    ];
                    let base = shadow.origin
                        + Vec3::new(6.0 + (slot as f32) * 3.0, 1.5, 4.0 + rng.f32_signed(1.0));
                    rag_asset
                        .write_bind_poses(BodyPose3d::new(base, Quat::IDENTITY), &mut poses)
                        .unwrap();
                    let mode = match rng.range(3) {
                        0 => RagdollMode::Kinematic,
                        1 => RagdollMode::Dynamic,
                        _ => RagdollMode::ActiveDrive {
                            stiffness: 140.0,
                            damping: 18.0,
                            max_torque: 70.0,
                        },
                    };
                    if ragdoll
                        .activate(&mut world, slot, mode, &poses, &poses, DT)
                        .is_ok()
                        && matches!(mode, RagdollMode::ActiveDrive { .. })
                    {
                        ragdoll.set_active_target(slot, &local_bind).unwrap();
                    }
                } else {
                    match rng.range(4) {
                        0 => ragdoll.park(&mut world, slot).unwrap(),
                        1 => {
                            let _ = ragdoll.set_mode(&mut world, slot, RagdollMode::Dynamic);
                        }
                        2 => {
                            let mode = RagdollMode::ActiveDrive {
                                stiffness: 150.0,
                                damping: 20.0,
                                max_torque: 80.0,
                            };
                            if ragdoll.set_mode(&mut world, slot, mode).is_ok() {
                                ragdoll.set_active_target(slot, &local_bind).unwrap();
                            }
                        }
                        _ => {
                            let _ = ragdoll.set_mode(&mut world, slot, RagdollMode::Kinematic);
                        }
                    }
                }
            }
            // 9: CharacterVirtual3d move / crouch / jump / reconcile.
            9 => {
                char_vel = Vec3::new(
                    rng.f32_signed(2.5),
                    if rng.range(4) == 0 { 2.8 } else { 0.0 },
                    rng.f32_signed(2.5),
                );
                let q = world.sync_queries().unwrap();
                let target_shape = if character.shape_id() == stand_shape {
                    crouch_shape
                } else {
                    stand_shape
                };
                let _ = character.set_shape(target_shape, &q);
                if rng.range(3) == 0 {
                    let pos = character.position();
                    let vel = character.linear_velocity();
                    let _ = character.reconcile_state(
                        pos + Vec3::new(0.02, 0.0, 0.0),
                        vel,
                        ReconcilePolicy::default(),
                    );
                }
            }
            // 10: reconcile_body_state on a random dynamic prop.
            10 => {
                if let Some(id) = shadow.pick_prop(&mut rng)
                    && let Some(pose) = world.body_transform(id)
                {
                    let (v, w) = world.body_velocity(id).unwrap();
                    let dx = if rng.range(2) == 0 { 0.02 } else { 0.4 };
                    let _ = world.reconcile_body_state(
                        id,
                        BodyPose3d::new(pose.p + Vec3::new(dx, 0.0, 0.0), pose.q),
                        v,
                        w,
                        ReconcilePolicy::default(),
                    );
                }
            }
            // 11: shift_origin (bounded delta + host buoyancy surface & origin sync).
            11 => {
                let delta = Vec3::new(rng.f32_signed(3.0), 0.0, rng.f32_signed(3.0));
                world.shift_origin(delta).unwrap();
                shadow.buoyancy.shift_origin(delta).unwrap();
                character.shift_origin(delta).unwrap();
                ragdoll.shift_origin(delta).unwrap();
                softbody.shift_origin(delta).unwrap();
                car.shift_origin(&mut world, delta).unwrap();
                bike.shift_origin(&mut world, delta).unwrap();
                tank.shift_origin(&mut world, delta).unwrap();
                shadow.origin -= delta;
            }
            // 12: RollbackRing capture using `capture_slot_for_step_with` recycling.
            12 => {
                let tick = world.step_index();
                let slot = ring.capture_slot_for_step_with(tick, |s| world.recycle_snapshot(s));
                world.capture_snapshot(slot);
                saved_meta.retain(|m| m.step_index < tick);
                saved_meta.push(SavedStepMeta {
                    host: HostState::capture::<Vec3>(&[&character, &ragdoll, &softbody]),
                    step_index: tick,
                    shadow: shadow.clone(),
                    world_digest: world.state_digest(DigestMode::ExactInternal).unwrap(),
                    sb_digest: softbody.state_digest(),
                });
                if saved_meta.len() > 8 {
                    saved_meta.remove(0);
                }
                if rng.range(4) == 0 {
                    let mut tmp = World3dSnapshot::default();
                    world.capture_snapshot(&mut tmp);
                    world.recycle_snapshot(&mut tmp);
                }
            }
            // 13: RollbackRing restore + exact post-restore replay parity + `truncate_after_with`.
            13 => {
                if !saved_meta.is_empty() {
                    let idx = rng.range(saved_meta.len());
                    let target_tick = saved_meta[idx].step_index;
                    if let Some(snap) = ring.find_step(target_tick) {
                        world.restore_snapshot(snap).unwrap();
                        world
                            .validate_invariants()
                            .inspect_err(|e| eprintln!("seed={seed} op={op}: {e:?}"))
                            .unwrap();
                        rebind(&world, &mut car, &mut bike, &mut tank);
                        saved_meta[idx].host.restore::<Vec3>(&mut [
                            &mut character,
                            &mut ragdoll,
                            &mut softbody,
                        ]);
                        shadow = saved_meta[idx].shadow.clone();
                        assert_eq!(
                            world.state_digest(DigestMode::ExactInternal).unwrap(),
                            saved_meta[idx].world_digest,
                            "seed={seed} op={op}: restored world digest mismatch"
                        );
                        assert_eq!(
                            softbody.state_digest(),
                            saved_meta[idx].sb_digest,
                            "seed={seed} op={op}: restored softbody digest mismatch"
                        );
                        // Replay 2 deterministic ticks twice from the restored snapshot and assert 0-bit match.
                        let saved_shadow_before = shadow.clone();
                        for r in 0..2 {
                            do_step(
                                &mut world,
                                &mut shadow,
                                &mut character,
                                &mut char_cmds,
                                &mut car,
                                &mut bike,
                                &mut tank,
                                &mut ragdoll,
                                &mut softbody,
                                char_vel,
                                car_in,
                                bike_in,
                                tank_in,
                                op,
                                if r == 0 { "replay-a0" } else { "replay-a1" },
                            );
                        }
                        let digest_a = (
                            world.state_digest(DigestMode::ExactInternal).unwrap(),
                            softbody.state_digest(),
                            host_digest::<Vec3>(&[&character, &ragdoll, &softbody]),
                        );

                        // Restore again and replay identically.
                        world
                            .restore_snapshot(ring.find_step(target_tick).unwrap())
                            .unwrap();
                        world
                            .validate_invariants()
                            .inspect_err(|e| eprintln!("seed={seed} op={op}: {e:?}"))
                            .unwrap();
                        rebind(&world, &mut car, &mut bike, &mut tank);
                        saved_meta[idx].host.restore::<Vec3>(&mut [
                            &mut character,
                            &mut ragdoll,
                            &mut softbody,
                        ]);
                        shadow = saved_shadow_before;
                        for r in 0..2 {
                            do_step(
                                &mut world,
                                &mut shadow,
                                &mut character,
                                &mut char_cmds,
                                &mut car,
                                &mut bike,
                                &mut tank,
                                &mut ragdoll,
                                &mut softbody,
                                char_vel,
                                car_in,
                                bike_in,
                                tank_in,
                                op,
                                if r == 0 { "replay-b0" } else { "replay-b1" },
                            );
                        }
                        let digest_b = (
                            world.state_digest(DigestMode::ExactInternal).unwrap(),
                            softbody.state_digest(),
                            host_digest::<Vec3>(&[&character, &ragdoll, &softbody]),
                        );
                        assert_eq!(
                            digest_b, digest_a,
                            "seed={seed} op={op}: post-restore 2-tick replay diverged"
                        );
                        ring.truncate_after_with(target_tick, |s| world.recycle_snapshot(s));
                        saved_meta.retain(|m| m.step_index <= target_tick);
                    }
                }
            }
            // 14: BARYXWLD in-place roundtrip checkpoint + byte-identical re-encode.
            14 => {
                let mut bytes = Vec::new();
                let mut registry = baryx::d3::CustomConstraintRegistry3d::new();
                car.register_codec(&mut registry).unwrap();
                world
                    .encode_binary_state_with_registry(&mut bytes, &registry)
                    .unwrap();
                let before = (
                    world.state_digest(DigestMode::ExactInternal).unwrap(),
                    softbody.state_digest(),
                );
                world
                    .decode_binary_state_with_registry(&bytes, &registry)
                    .unwrap();
                world
                    .validate_invariants()
                    .inspect_err(|e| eprintln!("seed={seed} op={op}: {e:?}"))
                    .unwrap();
                let mut reencoded = Vec::new();
                rebind(&world, &mut car, &mut bike, &mut tank);
                world
                    .encode_binary_state_with_registry(&mut reencoded, &registry)
                    .unwrap();
                assert_eq!(
                    reencoded, bytes,
                    "seed={seed} op={op}: BARYXWLD re-encode mismatch"
                );
                assert_eq!(
                    (
                        world.state_digest(DigestMode::ExactInternal).unwrap(),
                        softbody.state_digest()
                    ),
                    before,
                    "seed={seed} op={op}: BARYXWLD roundtrip altered digest"
                );
            }
            // 15: Harvested destructive op (Rapier #448 / Box2D #828):
            // set_body_transform teleport + immediate set_body_sleeping(true).
            15 => {
                if let Some(id) = shadow.pick_prop(&mut rng) {
                    let far = shadow.origin
                        + Vec3::new(
                            rng.f32_signed(8.0),
                            1.0 + rng.f32_unit() * 5.0,
                            rng.f32_signed(8.0),
                        );
                    let _ = world.set_body_transform(id, far, Quat::IDENTITY);
                    let _ = world.set_body_velocity(id, Vec3::ZERO, Vec3::ZERO);
                    let _ = world.set_body_sleeping(id, true);
                }
            }
            // 16: Harvested destructive op (Rapier #813): dynamic sensor attach / detach churn.
            16 => {
                if let Some(id) = shadow.pick_prop(&mut rng) {
                    let entry = shadow.prop_sensors.entry(id).or_default();
                    if !entry.is_empty() && rng.range(2) == 0 {
                        let sid = entry.pop().unwrap();
                        let _ = world.detach_shape(sid);
                    } else if entry.len() < 2 {
                        let mut sd =
                            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.75).unwrap()));
                        sd.is_sensor = true;
                        if let Ok(sid) = world.attach_shape(id, sd) {
                            entry.push(sid);
                        }
                    }
                }
            }
            // 17: Harvested destructive op (Rapier #477 / #692): body type toggle churn.
            17 => {
                if let Some(id) = shadow.pick_prop(&mut rng)
                    && !shadow.compounds.contains_key(&id)
                    && !shadow.pinned_bodies.values().any(|&b| b == id)
                {
                    let next_ty = match rng.range(3) {
                        0 => BodyType::Dynamic,
                        1 => BodyType::Kinematic,
                        _ => BodyType::Static,
                    };
                    let _ = world.set_body_type(id, next_ty);
                }
            }
            // 18..=21: Step full multi-extension pipeline.
            _ => {
                do_step(
                    &mut world,
                    &mut shadow,
                    &mut character,
                    &mut char_cmds,
                    &mut car,
                    &mut bike,
                    &mut tank,
                    &mut ragdoll,
                    &mut softbody,
                    char_vel,
                    car_in,
                    bike_in,
                    tank_in,
                    op,
                    "step",
                );
            }
        }
    }

    // Clean full teardown: release pins, park ragdolls, destroy all spawned joints & props,
    // step twice, and verify strict contact/sensor pairing + exact body count.
    for pidx in 0..softbody.particle_count() {
        softbody.clear_particle_pin(pidx).unwrap();
    }
    shadow.pinned_bodies.clear();
    for slot in 0..ragdoll.capacity() {
        let _ = ragdoll.park(&mut world, slot);
    }
    for jid in shadow.joints.drain(..) {
        let _ = world.destroy_joint(jid);
    }
    let to_destroy: Vec<BodyId> = shadow.props.iter().copied().collect();
    for id in to_destroy {
        world.destroy_body(id).unwrap();
        shadow.props.remove(&id);
    }
    shadow.compounds.clear();
    shadow.prop_sensors.clear();
    assert_eq!(
        world.body_count(),
        permanent_body_count,
        "seed={seed}: body leak after teardown"
    );

    for t in 0..2 {
        do_step(
            &mut world,
            &mut shadow,
            &mut character,
            &mut char_cmds,
            &mut car,
            &mut bike,
            &mut tank,
            &mut ragdoll,
            &mut softbody,
            Vec3::ZERO,
            VehicleInput::default(),
            MotorcycleInput3d::default(),
            TrackedVehicleInput3d::default(),
            ops + t,
            "teardown",
        );
    }
    world.validate_invariants().unwrap();
    assert!(
        shadow.active_sensors.is_empty(),
        "seed={seed}: leaked active sensors after full teardown: {:?}",
        shadow.active_sensors
    );
    for &(sa, sb) in &shadow.active_contacts {
        assert!(
            world.shape(sa).is_some() && world.shape(sb).is_some(),
            "seed={seed}: stale shape handle leaked in active_contacts after teardown: ({sa:?}, {sb:?})"
        );
    }
}

#[test]
fn stateful_extension_fuzz_fast() {
    for seed in 1..=8u64 {
        run_extension_fuzz_seed(0xB4A7_0000 + seed, 60);
    }
}

#[test]
fn fuzz_long_stateful_extensions() {
    for seed in 1..=36u64 {
        run_extension_fuzz_seed(0xF022_0000 + seed, 170);
    }
}
