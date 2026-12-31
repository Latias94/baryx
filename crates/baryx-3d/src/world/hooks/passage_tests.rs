use super::*;
use ::core::cell::Cell;

const DT: f32 = 1. / 60.;

struct Reject;
impl PureParallelContactFilter for Reject {
    fn should_collide(&self, _: ShapeId, _: BodyId, _: u64, _: ShapeId, _: BodyId, _: u64) -> bool {
        false
    }
}

#[derive(Default)]
struct Policy {
    reject: bool,
    mode: ContactResponseMode,
    modified: Cell<usize>,
    ordered: Cell<usize>,
}
impl PhysicsHooks3d for Policy {
    fn pair_filter(&self) -> &dyn PureParallelContactFilter {
        if self.reject {
            &Reject
        } else {
            &AllowAllContactFilter
        }
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        self.modified.set(self.modified.get() + 1);
        c.mode = self.mode;
    }
    fn ordered_pre_solve(&self, _: &mut SolverContact3d) {
        self.ordered.set(self.ordered.get() + 1);
    }
}

fn sphere() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap()))
}

fn parked_pair(x: f32, speed: f32) -> (World3d, BodyId, ShapeId, ShapeId) {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let mut mover = BodyDesc3d::kinematic_at(Vec3::ZERO);
    mover.linear_velocity = Vec3::X * speed;
    let k = w.create_body(mover).unwrap();
    let mut shape = sphere();
    shape.enable_contact_hooks = true;
    let a = w.attach_shape(k, shape).unwrap();
    let mut sleeper = BodyDesc3d::dynamic_at(Vec3::X * x);
    sleeper.start_asleep = true;
    let b = w.create_body(sleeper).unwrap();
    let visitor = w.attach_shape(b, sphere()).unwrap();
    assert_eq!(w.is_body_awake(b), Some(false));
    (w, b, a, visitor)
}

#[test]
fn kinematic_crossing_wakes_sleepers_only_for_solid_response() {
    for mode in [
        ContactResponseMode::Ignore,
        ContactResponseMode::Sensor,
        ContactResponseMode::Solve,
    ] {
        let (mut w, body, a, b) = parked_pair(2., 240.);
        let h = Policy {
            mode,
            ..Default::default()
        };
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!((h.modified.get(), h.ordered.get()), (1, 1));
        assert_eq!(
            w.is_body_awake(body),
            Some(mode == ContactResponseMode::Solve)
        );
        if mode == ContactResponseMode::Sensor {
            let enter = SensorEvent {
                sensor_shape: a,
                visitor_shape: b,
                sensor_body: w.shape_owner(a).unwrap(),
                visitor_body: body,
                entered: true,
            };
            assert_eq!(
                w.events().sensors,
                [
                    enter,
                    SensorEvent {
                        entered: false,
                        ..enter
                    }
                ]
            );
            assert!(w.s.sensors.prev.is_empty());
        } else {
            assert!(w.events().sensors.is_empty());
        }
    }
}

#[test]
fn kinematic_hook_endpoint_enters_once_and_sweeps_respect_pair_budget() {
    let h = Policy {
        mode: ContactResponseMode::Sensor,
        ..Default::default()
    };
    for speed in [120., 240.] {
        let (mut w, sleeper, a, b) = parked_pair(2., speed);
        w.reserve_rollback_capacity(2, 2, 0, 2).unwrap();
        let before = w.state_digest(DigestMode::ExactInternal).unwrap();
        assert_eq!(
            w.step_with_hooks(DT, &InlineScheduler, &h),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
        w.reserve_rollback_capacity(2, 2, 1, 2).unwrap();
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(w.is_body_awake(sleeper), Some(false));
        assert_eq!(w.events().sensors.len(), if speed == 120. { 1 } else { 2 });
        let enter = w.events().sensors[0];
        assert!(enter.entered);
        assert_eq!(sensors::key(&enter), (a, b));
        if speed == 120. {
            assert_eq!(w.s.sensors.prev, [enter]);
            w.set_body_linear_velocity(enter.sensor_body, Vec3::ZERO)
                .unwrap();
            w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
            assert!(w.events().sensors.is_empty());
            assert_eq!(w.is_body_awake(sleeper), Some(false));
        }
    }
}

#[test]
fn new_starting_overlaps_require_a_solid_response_to_wake() {
    for (reject, mode) in [
        (true, ContactResponseMode::Solve),
        (false, ContactResponseMode::Ignore),
        (false, ContactResponseMode::Sensor),
        (false, ContactResponseMode::Solve),
    ] {
        let (mut w, body, _, _) = parked_pair(0.9, -1.);
        let h = Policy {
            reject,
            mode,
            ..Default::default()
        };
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert_eq!(h.modified.get(), usize::from(!reject));
        assert_eq!(
            w.is_body_awake(body),
            Some(!reject && mode == ContactResponseMode::Solve)
        );
        assert_eq!(
            w.events().sensors.len(),
            usize::from(mode == ContactResponseMode::Sensor)
        );
    }
    let (mut w, body, a, _) = parked_pair(0.9, -1.);
    // Registering a surface wakes neighbors, so park the visitor again before detection.
    w.set_one_way_surface(a, Some(OneWaySurface3d { normal: -Vec3::X }))
        .unwrap();
    w.set_body_sleeping(body, true).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.is_body_awake(body), Some(false));
}

#[test]
fn departing_historical_support_wakes_even_if_new_pairs_are_rejected() {
    let (mut w, body, a, b) = parked_pair(1., 0.);
    let k = w.shape_owner(a).unwrap();
    w.wake_body(body).unwrap();
    w.step(DT).unwrap();
    assert_eq!(w.manifold_count(a, b), 1);
    w.set_body_sleeping(body, true).unwrap();
    assert!(w.broad.supports[k.index as usize].contains(&body));
    w.set_kinematic_target(k, -Vec3::X, Quat::IDENTITY).unwrap();
    assert_eq!(w.is_body_awake(body), Some(false));
    w.step_with_filter(DT, &InlineScheduler, &Reject).unwrap();
    assert_eq!(w.is_body_awake(body), Some(true));
    assert_eq!(w.manifold_count(a, b), 0);
}

#[test]
fn plain_step_rechecks_parked_hook_sensor_as_solid() {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    let mut shape = sphere();
    shape.enable_contact_hooks = true;
    let a = w.attach_shape(floor, shape).unwrap();
    let body = w
        .create_body(BodyDesc3d::dynamic_at(Vec3::Y * 0.9))
        .unwrap();
    let b = w.attach_shape(body, sphere()).unwrap();
    let h = Policy {
        mode: ContactResponseMode::Sensor,
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
    let enter = w.events().sensors[0];
    assert!(enter.entered);
    w.set_body_sleeping(body, true).unwrap();
    w.step(DT).unwrap();
    assert_eq!(
        w.events().sensors,
        [SensorEvent {
            entered: false,
            ..enter
        }]
    );
    assert_eq!(w.is_body_awake(body), Some(true));
    assert_eq!(w.manifold_count(a, b), 1);
    assert!(w.body_transform(body).unwrap().p.y > 0.9);
}

#[test]
fn hook_filter_and_explicit_override_agree_in_push_and_pull() {
    for pull in [false, true] {
        for explicit in [false, true] {
            let (mut w, body, _, _) = parked_pair(2., 240.);
            let h = Policy {
                reject: true,
                ..Default::default()
            };
            match (pull, explicit) {
                (false, false) => w.step_with_hooks(DT, &InlineScheduler, &h),
                (false, true) => {
                    w.step_with_options(DT, &InlineScheduler, &AllowAllContactFilter, Some(&h))
                }
                (true, false) => w
                    .begin_step_with_hooks(DT, &InlineScheduler, &h)
                    .unwrap()
                    .finish_step(),
                (true, true) => w
                    .begin_step_with_options(DT, &InlineScheduler, &AllowAllContactFilter, Some(&h))
                    .unwrap()
                    .finish_step(),
            }
            .unwrap();
            assert_eq!(h.modified.get(), usize::from(explicit));
            assert_eq!(w.is_body_awake(body), Some(explicit));
        }
    }
}

#[test]
fn rear_child_suppresses_front_before_either_hook_tier_in_both_orders() {
    let run = |front_first, padding| {
        let mut w = World3d::new();
        w.set_gravity(Vec3::ZERO).unwrap();
        let floor = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
        let mut surface = ShapeDesc3d::new(Shape3d::Box(
            Box3d::try_new(Vec3::new(4., 0.25, 2.)).unwrap(),
        ));
        surface.enable_contact_hooks = true;
        let platform = w.attach_shape(floor, surface).unwrap();
        w.set_one_way_surface(platform, Some(OneWaySurface3d { normal: Vec3::Y }))
            .unwrap();
        let mut d = BodyDesc3d::dynamic_at(Vec3::ZERO);
        d.linear_velocity = -Vec3::Y;
        let body = w.create_body(d).unwrap();
        let front = Vec3::new(1., 0.75, 0.);
        let rear = Vec3::new(-1., -0.5, 0.);
        let order = if front_first {
            [front, rear]
        } else {
            [rear, front]
        };
        for (index, p) in order.into_iter().enumerate() {
            // Interleave unrelated sensor pairs to put the two children in separate
            // narrowphase blocks without adding any constraints to their body.
            if index == 1 && padding > 0 {
                let filler = w.create_body(BodyDesc3d::dynamic_at(Vec3::X * 3.)).unwrap();
                for _ in 0..padding {
                    let mut zone = sphere();
                    zone.is_sensor = true;
                    w.attach_shape(filler, zone).unwrap();
                }
            }
            let mut shape = sphere();
            shape.local_transform.p = p;
            w.attach_shape(body, shape).unwrap();
        }
        let h = Policy::default();
        w.step_with_hooks(DT, &InlineScheduler, &h).unwrap();
        assert!(w.s.passage.ignores(platform, body));
        assert_eq!(w.events().sensors.len(), padding);
        assert_eq!((h.modified.get(), h.ordered.get()), (0, 0));
        let pose = w.body_transform(body).unwrap();
        let velocity = w.body_velocity(body).unwrap();
        assert!(pose.p.y < -0.99 * DT);
        assert_eq!(velocity, (-Vec3::Y, Vec3::ZERO));
        (pose, velocity)
    };
    let baseline = run(true, 0);
    assert_eq!(baseline, run(false, 0));
    assert_eq!(baseline, run(true, 32));
    assert_eq!(baseline, run(false, 32));
}

#[test]
fn surface_clear_is_idempotent_and_drop_through_validates_handles() {
    let (mut w, body, platform, child) = parked_pair(2., 0.);
    for id in [platform, child] {
        w.set_one_way_surface(id, None).unwrap();
        w.set_one_way_surface(id, None).unwrap();
    }
    let mut sensor = sphere();
    sensor.is_sensor = true;
    let zone = w
        .attach_shape(w.shape_owner(platform).unwrap(), sensor)
        .unwrap();
    w.set_one_way_surface(zone, None).unwrap();
    assert_eq!(
        w.request_drop_through(body, platform),
        Err(PhysicsError::InvalidParameter)
    );
    w.detach_shape(platform).unwrap();
    assert_eq!(
        w.request_drop_through(body, platform),
        Err(PhysicsError::InvalidHandle)
    );
    assert_eq!(
        w.set_one_way_surface(platform, None),
        Err(PhysicsError::InvalidHandle)
    );
}
