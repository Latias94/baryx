use super::*;
use baryx::foundation::math::{abs_f32, sqrt_f32};
use baryx_character::CharacterVirtual3d;
use baryx_ragdoll::{
    ArticulatedRagdoll3d, BoneControl3d, ClosedLoopEndpoint3d, ClosedLoopJoint3d,
    PhysicsControlSettings3d, RagdollAsset3d, RagdollDrive3d, RagdollMode, RagdollPool3d,
    WorldSpaceControl3d,
};
use baryx_vehicle::*;
use std::sync::Arc;

pub(super) fn crowd(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let mut scenery = vec![floor(&mut w).0];
    for j in 0..4 {
        let h = 0.125 * (j + 1) as f32;
        scenery.push(
            add(
                &mut w,
                BodyDesc3d::static_at(Vec3::new(j as f32 + 0.5, h, 0.)),
                cube(Vec3::new(0.5, h, 45.)),
            )
            .0,
        );
    }
    let mut ramp = BodyDesc3d::static_at(Vec3::new(10., 0.6, 0.));
    ramp.rotation = Quat::from_axis_angle(Vec3::Z, 0.14);
    scenery.push(add(&mut w, ramp, cube(Vec3::new(4., 0.1, 45.))).0);
    let origin = Vec3::new(20., 0.5, 0.);
    let platform = add(
        &mut w,
        BodyDesc3d::kinematic_at(origin),
        cube(Vec3::new(2., 0.25, 45.)),
    )
    .0;
    scenery.push(platform);
    let stairs = &scenery[1..=4];
    let mut people: Vec<_> = (0..scale.size(16, 256))
        .map(|i| {
            let (x, y) = match i % 3 {
                0 => (-0.75, 0.82),
                1 => (10., 1.53),
                _ => (20., 1.57),
            };
            let start = Vec3::new(x, y, (i / 3) as f32 - 42.);
            (
                CharacterVirtual3d::new(Default::default(), start).unwrap(),
                start,
            )
        })
        .collect();
    let mut commands = CommandBuffer3d::default();
    let mut collector = ContactCollector3d::default();
    let mut hits = Vec::new();
    let mut m = Meter::default();
    let (mut penetration, mut drift, mut climb, mut slope) = (0., 0., 0., 0.);
    // Exercise stair sweeps before sampling so every controller retains its scratch.
    let mut step = |w: &mut World3d, people: &mut [(CharacterVirtual3d, Vec3)], i: usize| {
        if i == WARM {
            w.set_body_linear_velocity(platform, Vec3::X * 0.75)
                .unwrap();
        }
        commands.clear(w.step_index());
        let query = w.sync_queries().unwrap();
        for (j, (c, _)) in people.iter_mut().enumerate() {
            let velocity = if j % 3 == 2 { Vec3::ZERO } else { Vec3::X * 2. };
            c.set_relative_velocity(velocity).unwrap();
            let x = c.position().x;
            c.update(DT, -Vec3::Y * 9.81, &query, &mut commands)
                .unwrap();
            // Complete a blocked stride with the controller's swept stair trial.
            let remaining = velocity.x * DT - (c.position().x - x);
            if j % 3 == 0 && remaining > 0.0001 {
                c.walk_stairs(Vec3::X * remaining, &query).unwrap();
            }
            c.stick_to_floor(&query).unwrap();
        }
        w.apply_batch_ordered(std::slice::from_mut(&mut commands))
            .unwrap();
        w.step(DT).unwrap();
    };
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let initial: Vec<_> = people
        .iter()
        .map(|(c, _)| {
            let mut bytes = Vec::new();
            c.capture_state(&mut bytes);
            bytes
        })
        .collect();
    for i in 0..WARM + scale.frames() {
        step(&mut w, &mut people, i);
        m.check(w.events().quarantined.is_empty());
    }
    w.restore_snapshot(&snap).unwrap();
    drop(snap);
    for ((c, _), bytes) in people.iter_mut().zip(initial) {
        c.restore_state(&bytes).unwrap();
    }
    for i in 0..WARM + scale.frames() {
        m.frame(&mut w, i, |w| step(w, &mut people, i));
        m.check(scenery.iter().all(|&id| finite(&w, id)));
        let travel = pos(&w, platform) - origin;
        let query = w.sync_queries().unwrap();
        let mut rise = f32::INFINITY;
        let mut ramp_rise = f32::INFINITY;
        for (j, (c, start)) in people.iter().enumerate() {
            let p = c.position();
            m.check(p.is_finite() && c.linear_velocity().is_finite() && c.rotation().is_finite());
            query
                .collide_shape_with_collector(
                    c.shape(),
                    BodyPose3d::new(p, c.rotation()),
                    0.,
                    QueryFilter3d::ALL,
                    &mut collector,
                    &mut hits,
                )
                .unwrap();
            for hit in &hits {
                m.check(hit.separation.is_finite());
                penetration = max_f32(penetration, -hit.separation);
            }
            match j % 3 {
                0 => {
                    let height =
                        if c.ground_body().is_some_and(|id| stairs.contains(&id)) && p.x > 1. {
                            p.y - start.y
                        } else {
                            0.
                        };
                    rise = min_f32(rise, height);
                }
                1 => ramp_rise = min_f32(ramp_rise, p.y - start.y),
                _ if i >= WARM => {
                    m.check(c.ground_body() == Some(platform));
                    drift = max_f32(drift, (p - *start - travel).length());
                }
                _ => {}
            }
        }
        climb = max_f32(climb, rise);
        slope = max_f32(slope, ramp_rise);
    }
    let travel = (pos(&w, platform) - origin).length();
    m.finish(
        "E1",
        climb > 0.45 && slope > 0.15 && penetration < 0.01 && travel > 0.5 && drift < 0.025,
        vec![
            ("climb_m", climb.into()),
            ("ramp_m", slope.into()),
            ("penetration_m", penetration.into()),
            ("drift_m", drift.into()),
            ("travel_m", travel.into()),
            ("characters", people.len() as f64),
        ],
    )
}

fn car() -> VehicleDesc3d {
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)].map(|(x, z)| {
        let mut wheel = WheelDesc3d::new(Vec3::new(x, 0., z));
        wheel.steer = z > 0.;
        wheel
    });
    let mut d = VehicleDesc3d::new(wheels.into());
    d.steering = SteeringSettings::Ackermann {
        max_angle: 0.55,
        wheelbase: 2.5,
    };
    d.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::Open,
        torque_share: 1.,
    });
    d
}

pub(super) fn fleet(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let heights = (0..40)
        .flat_map(|z| [[0., 0.03, 0.06, 0.03][z % 4]; 52])
        .collect();
    let road = HeightField3d::try_new(40, 52, Vec3::new(2., 1., 1.), heights, None, None).unwrap();
    add(
        &mut w,
        BodyDesc3d::static_at(Vec3::new(-4., 0., -5.)),
        ShapeDesc3d::new(Shape3d::HeightField(road.into())),
    );
    let mut vehicles = Vec::new();
    let mut chassis = Vec::new();
    for i in 0..scale.size(2, 8) {
        let mut spawn = |lane: usize, h: Vec3, kg: f32| {
            let mut hull = cube(h);
            hull.density = kg / (8. * h.x * h.y * h.z);
            let mass = hull.shape.mass_properties(hull.density);
            let mut desc = BodyDesc3d::dynamic_at(Vec3::new((3 * i + lane) as f32 * 4., 0.85, 0.));
            desc.linear_velocity = Vec3::ZERO;
            let id = add(&mut w, desc, hull).0;
            chassis.push((id, mass));
            id
        };
        let a = spawn(0, Vec3::new(0.8, 0.2, 1.45), 1200.);
        let b = spawn(1, Vec3::new(0.23, 0.31, 0.85), 280.);
        let c = spawn(2, Vec3::new(1., 0.25, 1.5), 2000.);
        let key = 3 * i as u32 + 1;
        vehicles.push((
            VehicleController3d::register(&mut w, key, a, car()).unwrap(),
            MotorcycleController3d::register(&mut w, key + 1, b, Default::default()).unwrap(),
            TrackedVehicleController3d::register(&mut w, key + 2, c, Default::default()).unwrap(),
        ));
    }
    let mut m = Meter::default();
    let (mut upright, mut peak, mut slip, mut ke) = (1., 0., 0., 0.);
    let mut loaded = vec![false; chassis.len()];
    for i in 0..WARM + scale.frames() {
        m.frame(&mut w, i, |w| {
            for (a, b, c) in &mut vehicles {
                a.prepare_step(
                    w,
                    DT,
                    VehicleInput {
                        throttle: 0.45,
                        steer: 0.025,
                        gear: Some(Gear::Forward(1)),
                        ..Default::default()
                    },
                )
                .unwrap();
                b.prepare_step(
                    w,
                    DT,
                    MotorcycleInput3d {
                        throttle: 0.35,
                        ..Default::default()
                    },
                )
                .unwrap();
                c.prepare_step(w, DT, TrackedVehicleInput3d::from_throttle_steer(0.4, 0.))
                    .unwrap();
            }
            w.step(DT).unwrap();
        });
        for &(id, mass) in &chassis {
            m.check(finite(&w, id));
            upright = min_f32(upright, w.body_transform(id).unwrap().q.rotate(Vec3::Y).y);
            let e = energy(&w, id, mass, Vec3::ZERO);
            m.check(e.is_finite());
            ke = max_f32(ke, e);
        }
        for (j, (a, b, c)) in vehicles.iter().enumerate() {
            let mut observe = |lane: usize, s: WheelState3d| {
                m.check(
                    s.suspension_force.is_finite()
                        && s.suspension_force >= 0.
                        && s.longitudinal_slip.is_finite()
                        && s.lateral_slip.is_finite()
                        && s.angular_velocity.is_finite(),
                );
                loaded[j * 3 + lane] |= i >= WARM && s.grounded && s.suspension_force > 0.;
                peak = max_f32(peak, s.suspension_force);
                slip = max_f32(slip, s.longitudinal_slip.abs());
            };
            for k in 0..4 {
                observe(0, a.wheel_state(&w, k).unwrap());
            }
            for k in 0..2 {
                observe(1, b.wheel_state(&w, k).unwrap());
            }
            for k in 0..2 * c.descriptor().roadwheels_per_side {
                observe(2, c.wheel_state(&w, k).unwrap());
            }
        }
    }
    let progress = chassis
        .iter()
        .map(|&(id, _)| pos(&w, id).z)
        .fold(f32::INFINITY, min_f32);
    let speed = chassis
        .iter()
        .map(|&(id, _)| w.body_velocity(id).unwrap().0.z)
        .fold(f32::INFINITY, min_f32);
    m.finish(
        "E2",
        loaded.iter().all(|v| *v)
            && progress > 0.5
            && speed > 0.5
            && upright > 0.8
            && slip < 2.
            && peak < 80000.
            && ke < 250000.,
        vec![
            ("max_load_n", peak.into()),
            ("min_up", upright.into()),
            ("max_slip", slip.into()),
            ("max_j", ke.into()),
            ("min_travel_m", progress.into()),
            ("min_forward_m_s", speed.into()),
            ("vehicles", chassis.len() as f64),
        ],
    )
}

pub(super) fn ragdolls(scale: Scale) -> ExtensionRecord {
    let mut w = scene();
    let mut config = *w.config();
    config.substeps = 8;
    w.set_config(config).unwrap();
    floor(&mut w);
    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let n = scale.size(6, 24);
    let origin = BodyPose3d::new(Vec3::Y * 1.28, Quat::from_axis_angle(Vec3::X, 0.22));
    let mut pool = RagdollPool3d::new(&mut w, asset.clone(), n, origin).unwrap();
    let mut poses = vec![origin; asset.bones().len()];
    // The preset's left elbow hinges about parent-local X.
    const ELBOW: usize = 5;
    const GOAL: f32 = -0.85;
    let upper_arm = asset.bones()[ELBOW].parent.unwrap();
    let mut target: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    target[ELBOW].q = Quat::from_axis_angle(Vec3::X, GOAL);
    for j in 0..n {
        let p = origin.p + Vec3::new((j % 6) as f32 * 3., 0., (j / 6) as f32 * 4.);
        asset
            .write_bind_poses(BodyPose3d::new(p, origin.q), &mut poses)
            .unwrap();
        let mode = if j < n / 2 {
            RagdollMode::Dynamic
        } else {
            RagdollMode::ActiveDrive {
                stiffness: 60.,
                damping: 5.,
                max_torque: 80.,
            }
        };
        let slot = pool.spawn(&mut w, mode, &poses, &poses, DT).unwrap();
        if j >= n / 2 {
            pool.set_active_target(slot, &target).unwrap();
        }
    }
    let mut m = Meter::default();
    // Warm the pool through impact, drive impulses and contact churn, then
    // restore the same airborne poses and targets for the timed fall.
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut host = Vec::new();
    pool.capture_state(&mut host);
    for _ in 0..WARM + scale.frames() {
        pool.step(&mut w, DT).unwrap();
        m.check(w.events().quarantined.is_empty());
    }
    w.restore_snapshot(&snap).unwrap();
    pool.restore_state(&host).unwrap();
    drop(snap);
    let mut error = 0.;
    let mut drops = vec![0.; n];
    let mut active_error = 0.;
    let mut passive_error = f32::INFINITY;
    for i in 0..WARM + scale.frames() {
        m.frame(&mut w, i, |w| pool.step(w, DT).unwrap());
        for (j, drop) in drops.iter_mut().enumerate() {
            let instance = pool.instance(j).unwrap();
            instance.read_precise_world_poses(&w, &mut poses).unwrap();
            *drop = max_f32(*drop, origin.p.y - poses[0].p.y);
            // Compare every elbow at the same airborne tick, before impact can bend it.
            if i + 1 == 15 {
                let local = poses[upper_arm].q.inv_mul(poses[ELBOW].q);
                let delta = (local.twist_angle(Vec3::X) - GOAL).abs();
                m.check(delta.is_finite());
                if j < n / 2 {
                    passive_error = min_f32(passive_error, delta);
                } else {
                    active_error = max_f32(active_error, delta);
                }
            }
            for (k, bone) in asset.bones().iter().enumerate() {
                let child = poses[k];
                m.check(
                    finite(&w, instance.body_ids()[k]) && (child.q.dot(child.q) - 1.).abs() < 0.001,
                );
                if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
                    let a = poses[parent];
                    let pa = a.p + a.q.rotate(joint.parent_frame.p);
                    let pb = child.p + child.q.rotate(joint.child_frame.p);
                    error = max_f32(error, (pa - pb).length());
                }
            }
        }
    }
    let drop = drops.into_iter().fold(f32::INFINITY, min_f32);
    m.finish(
        "E3",
        error < 0.05 && drop > 0.3 && active_error < 0.2 && passive_error > 0.6,
        vec![
            ("anchor_m", error.into()),
            ("drop_m", drop.into()),
            ("max_active_error_rad", active_error.into()),
            ("min_passive_error_rad", passive_error.into()),
            ("ragdolls", n as f64),
        ],
    )
}

fn v04_car_desc(downforce_coefficient: f32) -> VehicleDesc3d {
    const CHASSIS_MASS: f32 = 1200.0;
    let wheels = [(-0.82, 1.25), (0.82, 1.25), (-0.82, -1.25), (0.82, -1.25)]
        .into_iter()
        .enumerate()
        .map(|(i, (x, z))| {
            let mut wheel = WheelDesc3d::new(Vec3::new(x, 0.0, z));
            wheel.probe = WheelProbeMode::SphereCast;
            wheel.steer = i < 2;
            wheel.brake_torque = 3_200.0;
            wheel.tire.load_sensitivity = 0.25;
            wheel.tire.reference_load = CHASSIS_MASS * 9.81 * 0.25;
            wheel.tire.pneumatic_trail = 0.035;
            wheel
        })
        .collect();
    let mut desc = VehicleDesc3d::new(wheels);
    desc.steering = SteeringSettings::Ackermann {
        max_angle: 0.55,
        wheelbase: 2.5,
    };
    desc.differentials.push(DifferentialDesc {
        left: 2,
        right: 3,
        kind: DifferentialKind::Open,
        torque_share: 1.0,
    });
    desc.aero = AeroSettings {
        drag_coefficient: 0.45,
        downforce_coefficient,
        frontal_area: 2.2,
        air_density: 1.225,
        pressure_center_local: Vec3::new(0.0, 0.0, -0.1),
    };
    desc.rubble_mass_ratio_threshold = 10.0;
    desc.min_solver_substeps = 8;
    desc.max_wheel_impulse = Some(180.0);
    desc
}

fn measure_aero_load(downforce_coefficient: f32) -> f32 {
    const MASS: f32 = 1200.0;
    const RIDE: f32 = 0.35 + 0.4 - MASS * 9.81 / (4.0 * 32_000.0);
    let mut w = scene();
    floor(&mut w);
    let mut hull = cube(Vec3::new(0.8, 0.2, 1.45));
    hull.density = MASS / (8.0 * 0.8 * 0.2 * 1.45);
    let mut body = BodyDesc3d::dynamic_at(Vec3::Y * RIDE);
    body.linear_velocity = Vec3::Z * 32.0;
    let chassis = add(&mut w, body, hull).0;
    let mut car =
        VehicleController3d::register(&mut w, 99, chassis, v04_car_desc(downforce_coefficient))
            .unwrap();
    car.set_tire_force_callback(Some(Arc::new(
        PacejkaTireParams::default().with_static_floor(0.15),
    )));
    for _ in 0..24 {
        car.step(&mut w, DT, VehicleInput::default()).unwrap();
    }
    (0..4)
        .map(|k| car.wheel_state(&w, k).unwrap().suspension_force)
        .sum()
}

pub(super) fn vehicle_v04(scale: Scale) -> ExtensionRecord {
    const MASS: f32 = 1200.0;
    const RIDE: f32 = 0.35 + 0.4 - MASS * 9.81 / (4.0 * 32_000.0);

    let aero_base_load = measure_aero_load(0.0);
    let aero_high_load = measure_aero_load(2.2);
    let aero_load_delta = aero_high_load - aero_base_load;

    let mut w = scene();
    let (_, floor_shape) = floor(&mut w);
    let n_cars = scale.size(1, 2);
    let rubble_per_lane = scale.size(12, 16);
    let mut rubble_ids = Vec::with_capacity(n_cars * rubble_per_lane);
    let mut cars = Vec::with_capacity(n_cars);
    let mut chassis_ids = Vec::with_capacity(n_cars);
    let pacejka: Arc<dyn TireForceCallback> =
        Arc::new(PacejkaTireParams::default().with_static_floor(0.15));
    // Mixed-grip road combiner: normal grip on rubble, lower grip on the main tarmac floor so
    // the deterministic hard-braking pulse genuinely drives braking slip into ABS modulation.
    let mixed_grip: Arc<dyn FrictionCombiner> = Arc::new(move |c: &WheelSurfaceContact| {
        if c.ground_shape == floor_shape {
            (0.32, 0.45)
        } else {
            (c.ground_friction, c.ground_friction)
        }
    });

    for lane in 0..n_cars {
        let lane_x = lane as f32 * 8.0;
        let mut rubble_shape = cube(Vec3::new(0.22, 0.06, 0.22));
        rubble_shape.density = 4.0 / (8.0 * 0.22 * 0.06 * 0.22);
        for i in 0..rubble_per_lane {
            let row = (i / 2) as f32;
            let side = if i % 2 == 0 { -0.82 } else { 0.82 };
            let jitter = ((i * 7) % 5) as f32 * 0.04 - 0.08;
            let p = Vec3::new(lane_x + side + jitter, 0.06, 3.0 + row * 1.0);
            rubble_ids.push(add(&mut w, BodyDesc3d::dynamic_at(p), rubble_shape.clone()).0);
        }
        let mut hull = cube(Vec3::new(0.8, 0.2, 1.45));
        hull.density = MASS / (8.0 * 0.8 * 0.2 * 1.45);
        let mut desc = BodyDesc3d::dynamic_at(Vec3::new(lane_x, RIDE, -1.5));
        desc.linear_velocity = Vec3::Z * 11.0;
        let chassis = add(&mut w, desc, hull).0;
        let mut car =
            VehicleController3d::register(&mut w, lane as u32 + 1, chassis, v04_car_desc(2.2))
                .unwrap();
        car.set_tire_force_callback(Some(pacejka.clone()));
        car.set_friction_combiner(Some(mixed_grip.clone()));
        cars.push((car, AbsTcsEscAssist::default()));
        chassis_ids.push(chassis);
    }

    let frames = scale.frames();
    let total = WARM + frames;
    let step_fleet =
        |w: &mut World3d, cars: &mut [(VehicleController3d, AbsTcsEscAssist)], tick: usize| {
            // Deterministic hard-braking slip window at speed after traversing the rubble field.
            let braking = tick + 18 >= total;
            let input = if braking {
                VehicleInput {
                    brake: 1.0,
                    steer: 0.04,
                    ..Default::default()
                }
            } else {
                VehicleInput {
                    throttle: 0.55,
                    steer: 0.03,
                    gear: Some(Gear::Forward(1)),
                    ..Default::default()
                }
            };
            for (car, assist) in cars.iter_mut() {
                car.prepare_step_with_hooks(w, DT, input, assist).unwrap();
            }
            w.step(DT).unwrap();
        };

    let mut m = Meter::default();
    let mut snap = World3dSnapshot::default();
    let mut history = Vec::with_capacity(frames);
    for i in 0..total {
        if i == WARM {
            w.capture_snapshot(&mut snap);
        }
        step_fleet(&mut w, &mut cars, i);
        m.check(w.events().quarantined.is_empty());
        if i >= WARM {
            history.push(digest(&w));
        }
    }
    w.restore_snapshot(&snap).unwrap();
    drop(snap);
    for (_, assist) in &mut cars {
        *assist = AbsTcsEscAssist::default();
    }

    let mut min_y = f32::INFINITY;
    let mut max_y = 0.0f32;
    let mut min_up = 1.0f32;
    let mut rubble_contacts = vec![0usize; n_cars];
    let mut abs_activations = vec![0usize; n_cars];
    let mut peak_aligning = 0.0f32;
    let mut mismatches = 0usize;

    for (i, expected) in history.into_iter().enumerate() {
        let tick = WARM + i;
        m.frame(&mut w, tick, |w| step_fleet(w, &mut cars, tick));
        mismatches += usize::from(digest(&w) != expected);
        for &cid in &chassis_ids {
            m.check(finite(&w, cid));
            let tf = w.body_transform(cid).unwrap();
            min_y = min_f32(min_y, tf.p.y);
            max_y = max_f32(max_y, tf.p.y);
            min_up = min_f32(min_up, tf.q.rotate(Vec3::Y).y);
        }
        for (lane, (car, assist)) in cars.iter().enumerate() {
            abs_activations[lane] += usize::from(assist.abs_active);
            for k in 0..4 {
                let ws = car.wheel_state(&w, k).unwrap();
                m.check(
                    ws.world_wheel_transform.p.is_finite()
                        && ws.world_wheel_transform.q.is_finite()
                        && ws.angular_velocity.is_finite()
                        && ws.suspension_force.is_finite()
                        && ws.suspension_force >= 0.0
                        && ws.aligning_torque.is_finite(),
                );
                peak_aligning = max_f32(peak_aligning, abs_f32(ws.aligning_torque));
                if let Some(cb) = ws.contact_body
                    && rubble_ids.contains(&cb)
                {
                    rubble_contacts[lane] += 1;
                }
            }
        }
        for &rid in &rubble_ids {
            m.check(finite(&w, rid));
        }
    }

    let min_travel = chassis_ids
        .iter()
        .map(|&id| pos(&w, id).z)
        .fold(f32::INFINITY, min_f32);
    let min_rubble_contacts = rubble_contacts.iter().copied().min().unwrap_or(0);
    let min_abs_activations = abs_activations.iter().copied().min().unwrap_or(0);

    let passed = min_rubble_contacts >= 1
        && min_abs_activations >= 1
        && min_y > 0.35
        && max_y < 1.35
        && min_up > 0.85
        && min_travel > 5.0
        && aero_load_delta > 1500.0
        && peak_aligning > 0.0
        && mismatches == 0
        && m.peak == 0;

    m.finish(
        "E12",
        passed,
        vec![
            ("min_chassis_y_m", min_y.into()),
            ("max_chassis_y_m", max_y.into()),
            ("aero_load_delta_n", aero_load_delta.into()),
            ("min_travel_m", min_travel.into()),
            ("peak_aligning_nm", peak_aligning.into()),
            ("min_rubble_contacts", min_rubble_contacts as f64),
            ("min_abs_activations", min_abs_activations as f64),
            ("replay_mismatches", mismatches as f64),
            ("rubble_boxes", rubble_ids.len() as f64),
        ],
    )
}

fn build_fixed_rnea_arm() -> ArticulationTree {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let link_body = LinkBody::from_diagonal(1.5, Vec3::new(0.5, 0.0, 0.0), Vec3::splat(0.15));
    for i in 0..3 {
        tree.add_link(
            i,
            Transform3 {
                p: if i == 0 { Vec3::ZERO } else { Vec3::X },
                q: Quat::IDENTITY,
            },
            link_body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    }
    tree.set_gravity_compensation(1.0).unwrap();
    tree
}

fn build_ik_arm() -> (ArticulationTree, usize) {
    let mut tree = ArticulationTree::new(Base::Fixed, Transform3::IDENTITY).unwrap();
    let body = LinkBody::from_diagonal(1.0, Vec3::new(0.4, 0.0, 0.0), Vec3::splat(0.1));
    let l1 = tree
        .add_link(
            0,
            Transform3::IDENTITY,
            body,
            ArticulationJoint::Spherical {
                swing_limit: Some(1.4),
                twist_limit: Some((-1.1, 1.1)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let l2 = tree
        .add_link(
            l1,
            Transform3 {
                p: Vec3::new(0.8, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Z,
                limits: Some((-0.1, 2.2)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let l3 = tree
        .add_link(
            l2,
            Transform3 {
                p: Vec3::new(0.8, 0.0, 0.0),
                q: Quat::IDENTITY,
            },
            body,
            ArticulationJoint::Revolute {
                axis: Vec3::Y,
                limits: Some((-1.2, 1.2)),
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    (tree, l3)
}

pub(super) fn active_ragdoll_v04(scale: Scale) -> ExtensionRecord {
    const DT_RAG: f32 = 1.0 / 120.0;
    let mut w = scene();
    floor(&mut w);

    // Horizontal 3-link arm with pure RNEA gravity compensation (PD = 0).
    let arm_id = w
        .create_articulation_at(build_fixed_rnea_arm(), Vec3::new(-4.0, 2.0, 0.0))
        .unwrap();
    let arm_tip_link = w.articulation_link(arm_id, 3).unwrap();
    let arm_tip_start = {
        let p = w.articulation_link_pose(arm_tip_link).unwrap();
        p.p + p.q.rotate(Vec3::X)
    };

    let asset = RagdollAsset3d::humanoid_preset().unwrap();
    let bone_count = asset.bones().len();
    let local_bind: Vec<_> = asset.bones().iter().map(|b| b.bind_pose).collect();
    let n = scale.size(1, 2);

    let mut ragdolls = Vec::with_capacity(n);
    for j in 0..n {
        let origin = BodyPose3d::new(Vec3::new(j as f32 * 3.0, 0.92, 0.0), Quat::IDENTITY);
        let mut world_bind = vec![origin; bone_count];
        asset.write_bind_poses(origin, &mut world_bind).unwrap();
        let mut bone_controls = vec![BoneControl3d::default(); bone_count];
        // Exercise both native RNEA gravity_compensation and residual per-link feedforward_tau.
        bone_controls[5].gravity_compensation_scale = 0.85;
        let control = PhysicsControlSettings3d {
            enabled: true,
            gravity_compensation: 1.0,
            world_controls: vec![WorldSpaceControl3d {
                bone_index: 0,
                linear_stiffness: Vec3::new(1600.0, 2600.0, 1600.0),
                linear_damping: Vec3::new(150.0, 220.0, 150.0),
                max_force: 4000.0,
                angular_stiffness: 900.0,
                angular_damping: 70.0,
                max_torque: 1200.0,
                gravity_support: 0.45,
            }],
            bone_controls,
        };
        let mut art = ArticulatedRagdoll3d::spawn_with_control(
            &mut w,
            asset.clone(),
            origin,
            false,
            &[],
            &[],
            control,
        )
        .unwrap();
        art.set_world_control_poses(&world_bind).unwrap();

        let left_hand = 5usize;
        let right_hand = 7usize;
        let lh_pose = w.articulation_link_pose(art.link_ids()[left_hand]).unwrap();
        let rh_pose = w
            .articulation_link_pose(art.link_ids()[right_hand])
            .unwrap();
        let forward = Vec3::new(0.0, 0.0, 0.25);
        let bar_pos = (lh_pose.p + rh_pose.p) * 0.5 + forward;
        let bar = add(
            &mut w,
            BodyDesc3d::dynamic_at(bar_pos),
            cube(Vec3::new(0.32, 0.03, 0.03)),
        )
        .0;
        let loop_left = ClosedLoopJoint3d::spherical(
            ClosedLoopEndpoint3d::ArticulationLink {
                link: art.link_ids()[left_hand],
                local_anchor: forward,
                local_rot: Quat::IDENTITY,
            },
            ClosedLoopEndpoint3d::RigidBody {
                body: bar,
                local_anchor: (lh_pose.p + forward) - bar_pos,
                local_rot: Quat::IDENTITY,
            },
            900.0,
            45.0,
            600.0,
        )
        .unwrap();
        let loop_right = ClosedLoopJoint3d::spherical(
            ClosedLoopEndpoint3d::ArticulationLink {
                link: art.link_ids()[right_hand],
                local_anchor: forward,
                local_rot: Quat::IDENTITY,
            },
            ClosedLoopEndpoint3d::RigidBody {
                body: bar,
                local_anchor: (rh_pose.p + forward) - bar_pos,
                local_rot: Quat::IDENTITY,
            },
            900.0,
            45.0,
            600.0,
        )
        .unwrap();
        ragdolls.push((art, bar, loop_left, loop_right));
    }

    let gains = RagdollDrive3d {
        stiffness: 700.0,
        damping: 50.0,
        max_torque: 200.0,
    };

    // Dedicated 3-link arm for steady-state zero-alloc multibody IK convergence checks.
    let (mut ik_tree, ik_tip) = build_ik_arm();
    let reset_ik_arm = |tree: &mut ArticulationTree| {
        for link in 1..=3 {
            tree.set_joint_state(link, JointState::default()).unwrap();
        }
    };
    let mut ik_deltas = vec![0.0f32; ik_tree.dof_count()];
    let ik_settings = IkSettings3d {
        damping: 0.04,
        max_iterations: 48,
        max_step: 0.4,
        position_tolerance: 1.0e-4,
        orientation_tolerance: 1.0e-3,
        allow_floating_base: false,
        apply_to_tree: true,
    };
    // Four well-separated reachable end-effector targets alternated deterministically on every
    // tick so each measured IK call executes genuine non-zero DLS iterations and joint updates.
    let ik_targets = [
        IkTarget3d::position(
            ik_tip,
            Vec3::new(0.6, 0.0, 0.0),
            Vec3::new(1.15, 0.95, 0.65),
        ),
        IkTarget3d::position(
            ik_tip,
            Vec3::new(0.6, 0.0, 0.0),
            Vec3::new(1.35, -0.55, -0.75),
        ),
        IkTarget3d::position(
            ik_tip,
            Vec3::new(0.6, 0.0, 0.0),
            Vec3::new(0.95, 0.85, -0.80),
        ),
        IkTarget3d::position(
            ik_tip,
            Vec3::new(0.6, 0.0, 0.0),
            Vec3::new(1.45, -0.35, 0.70),
        ),
    ];
    // Warm IK scratch buffers once outside timing across all targets, then reset deterministically.
    for &target in &ik_targets {
        let _ = ik_tree
            .solve_ik_target(target, ik_settings, Some(&mut ik_deltas))
            .unwrap();
    }
    reset_ik_arm(&mut ik_tree);

    let step_all = |w: &mut World3d,
                    ragdolls: &mut [(
        ArticulatedRagdoll3d,
        BodyId,
        ClosedLoopJoint3d,
        ClosedLoopJoint3d,
    )],
                    ik_tree: &mut ArticulationTree,
                    ik_deltas: &mut [f32],
                    tick: usize|
     -> (f32, IkResult3d) {
        let mut loop_sep = 0.0f32;
        for (art, _, loop_l, loop_r) in ragdolls.iter_mut() {
            art.prepare_control(w, &local_bind, gains, DT_RAG).unwrap();
            loop_sep = max_f32(loop_sep, loop_l.solve(w, DT_RAG).unwrap());
            loop_sep = max_f32(loop_sep, loop_r.solve(w, DT_RAG).unwrap());
        }
        w.step(DT_RAG).unwrap();
        let target = ik_targets[tick % ik_targets.len()];
        let ik_res = ik_tree
            .solve_ik_target(target, ik_settings, Some(ik_deltas))
            .unwrap();
        (loop_sep, ik_res)
    };

    let frames = scale.frames();
    let total = WARM + frames;
    let mut m = Meter::default();
    let mut snap = World3dSnapshot::default();
    let mut history = Vec::with_capacity(frames);
    let mut saved = Vec::new();
    let mut ik_ref_iters = Vec::with_capacity(frames);
    let mut ik_ref_deltas = Vec::with_capacity(frames);
    for i in 0..total {
        if i == WARM {
            w.capture_snapshot(&mut snap);
            for (art, ..) in &ragdolls {
                let mut bytes = Vec::new();
                art.capture_state(&mut bytes);
                saved.push(bytes);
            }
            reset_ik_arm(&mut ik_tree);
        }
        let (_, ik_res) = step_all(&mut w, &mut ragdolls, &mut ik_tree, &mut ik_deltas, i);
        m.check(w.events().quarantined.is_empty());
        if i >= WARM {
            history.push(digest(&w));
            ik_ref_iters.push(ik_res.iterations);
            ik_ref_deltas.push(ik_deltas.clone());
        }
    }
    w.restore_snapshot(&snap).unwrap();
    for ((art, ..), bytes) in ragdolls.iter_mut().zip(saved) {
        art.restore_state(&bytes).unwrap();
    }
    drop(snap);
    reset_ik_arm(&mut ik_tree);

    let mut poses = vec![Transform3::IDENTITY; bone_count];
    let mut max_pivot_sep = 0.0f32;
    let mut max_loop_sep = 0.0f32;
    let mut max_arm_sag = 0.0f32;
    let mut min_pelvis_y = f32::INFINITY;
    let mut min_pelvis_up = 1.0f32;
    let mut max_ik_err = 0.0f32;
    let mut min_ik_iters = u32::MAX;
    let mut total_ik_iters = 0u64;
    let mut min_ik_delta_norm = f32::INFINITY;
    let mut ik_all_converged = true;
    let mut mismatches = 0usize;

    for (i, ((expected, exp_iters), exp_deltas)) in history
        .into_iter()
        .zip(ik_ref_iters)
        .zip(ik_ref_deltas)
        .enumerate()
    {
        let tick = WARM + i;
        let mut step_out = (0.0f32, IkResult3d::default());
        m.frame(&mut w, tick, |w| {
            step_out = step_all(w, &mut ragdolls, &mut ik_tree, &mut ik_deltas, tick);
        });
        mismatches += usize::from(digest(&w) != expected);
        mismatches += usize::from(step_out.1.iterations != exp_iters);
        mismatches += usize::from(
            ik_deltas
                .iter()
                .zip(&exp_deltas)
                .any(|(a, b)| a.to_bits() != b.to_bits()),
        );
        max_loop_sep = max_f32(max_loop_sep, step_out.0);
        max_ik_err = max_f32(max_ik_err, step_out.1.position_error);
        min_ik_iters = min_ik_iters.min(step_out.1.iterations);
        total_ik_iters += u64::from(step_out.1.iterations);
        let delta_norm = sqrt_f32(ik_deltas.iter().map(|&d| d * d).sum());
        m.check(delta_norm.is_finite());
        min_ik_delta_norm = min_f32(min_ik_delta_norm, delta_norm);
        ik_all_converged &= step_out.1.converged;

        let arm_tip_now = {
            let p = w.articulation_link_pose(arm_tip_link).unwrap();
            p.p + p.q.rotate(Vec3::X)
        };
        max_arm_sag = max_f32(max_arm_sag, (arm_tip_now - arm_tip_start).length());

        for (art, bar, _, _) in &ragdolls {
            m.check(finite(&w, *bar));
            art.read_world_poses(&w, &mut poses).unwrap();
            min_pelvis_y = min_f32(min_pelvis_y, poses[0].p.y);
            min_pelvis_up = min_f32(min_pelvis_up, poses[0].q.rotate(Vec3::Y).y);
            for (k, bone) in asset.bones().iter().enumerate() {
                let child = poses[k];
                m.check(child.p.is_finite() && child.q.is_finite());
                if let (Some(parent), Some(joint)) = (bone.parent, bone.joint) {
                    let pa = poses[parent].transform_point(joint.parent_frame.p);
                    let pb = child.transform_point(joint.child_frame.p);
                    max_pivot_sep = max_f32(max_pivot_sep, (pa - pb).length());
                }
            }
        }
    }

    let passed = max_pivot_sep < 0.02
        && max_loop_sep < 0.03
        && max_arm_sag < 1.0e-3
        && min_pelvis_y > 0.72
        && min_pelvis_up > 0.88
        && ik_all_converged
        && min_ik_iters > 0
        && min_ik_delta_norm > 0.05
        && max_ik_err < 1.0e-3
        && mismatches == 0
        && m.peak == 0;

    m.finish(
        "E13",
        passed,
        vec![
            ("pivot_sep_m", max_pivot_sep.into()),
            ("loop_sep_m", max_loop_sep.into()),
            ("arm_sag_m", max_arm_sag.into()),
            ("ik_err_m", max_ik_err.into()),
            ("min_ik_iterations", f64::from(min_ik_iters)),
            ("ik_iterations", total_ik_iters as f64),
            ("min_ik_delta_norm", min_ik_delta_norm.into()),
            ("min_pelvis_y_m", min_pelvis_y.into()),
            ("replay_mismatches", mismatches as f64),
            ("ragdolls", n as f64),
        ],
    )
}
