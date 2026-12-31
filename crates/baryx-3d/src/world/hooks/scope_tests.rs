use super::*;
use ::core::cell::RefCell;
const DT: f32 = 1. / 60.;

#[derive(Default)]
struct Probe {
    request: Option<ShapeId>,
    modified: RefCell<Vec<[ShapeId; 2]>>,
    ordered: RefCell<Vec<[ShapeId; 2]>>,
    notified: RefCell<Vec<[ShapeId; 2]>>,
    solved: RefCell<Vec<(ContactContext3d, ContactImpulse3d)>>,
}
impl PhysicsHooks3d for Probe {
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        assert!(!c.report_solved);
        self.modified.borrow_mut().push(c.shapes);
    }
    fn ordered_pre_solve(&self, c: &mut SolverContact3d) {
        self.ordered.borrow_mut().push(c.shapes);
        c.report_solved = self.request.is_some_and(|s| c.shapes.contains(&s));
    }
    fn pre_solve(&self, c: &SolverContact3d) {
        self.notified.borrow_mut().push(c.shapes);
    }
    fn on_contact_solved(&self, pair: ContactContext3d, impulse: ContactImpulse3d) {
        self.solved.borrow_mut().push((pair, impulse));
    }
}
struct All(Probe);
impl PhysicsHooks3d for All {
    fn hook_scope(&self) -> ContactHookScope {
        ContactHookScope::All
    }
    fn modify_solver_contacts(&self, c: &mut SolverContact3d) {
        self.0.modify_solver_contacts(c);
    }
}
fn ball() -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()))
}
fn scene(count: usize, bullet: bool) -> (World3d, ShapeId, Vec<ShapeId>) {
    let mut w = World3d::new();
    w.set_gravity(Vec3::ZERO).unwrap();
    let id = w
        .create_body(BodyDesc3d::static_at(-Vec3::Y * 0.5))
        .unwrap();
    let floor = w
        .attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Box(
                Box3d::try_new(Vec3::new(200., 0.5, 1.)).unwrap(),
            )),
        )
        .unwrap();
    let shapes = (0..count)
        .map(|i| {
            let mut d =
                BodyDesc3d::dynamic_at(Vec3::new(i as f32, if bullet { 2. } else { 0.25 }, 0.));
            d.is_bullet = bullet;
            d.linear_velocity = -Vec3::Y * if bullet { 240. } else { 1. };
            let owner = w.create_body(d).unwrap();
            w.attach_shape(owner, ball()).unwrap()
        })
        .collect();
    (w, floor, shapes)
}
#[test]
fn only_flagged_pairs_edit_and_only_requested_patches_report() {
    for bullet in [false, true] {
        for report in [false, true] {
            let (mut w, floor, shapes) = scene(3, bullet);
            for &shape in &shapes[1..] {
                w.set_shape_contact_hooks(shape, true).unwrap();
            }
            let probe = Probe {
                request: report.then_some(shapes[2]),
                ..Default::default()
            };
            w.step_with_hooks(DT, &InlineScheduler, &probe).unwrap();
            let expected = [[floor, shapes[1]], [floor, shapes[2]]];
            assert_eq!(*probe.modified.borrow(), expected);
            assert_eq!(*probe.ordered.borrow(), expected);
            assert_eq!(*probe.notified.borrow(), expected);
            let results = probe.solved.borrow();
            assert_eq!(results.len(), usize::from(report));
            if report {
                let (pair, impulse) = results[0];
                assert_eq!([pair.a.0, pair.b.0], expected[1]);
                assert_eq!((pair.continuous, pair.patch), (bullet, 0));
                assert_eq!(impulse.normal, Vec3::Y);
                assert_eq!(pair.normal, impulse.normal);
                assert!(impulse.load > 0.);
                assert_eq!(impulse.point_loads, [impulse.load, 0., 0., 0.]);
                if !bullet {
                    let actual = w.contact_impulse(floor, shapes[2], 0).unwrap();
                    assert_eq!(actual.load.to_bits(), impulse.load.to_bits());
                }
            } else {
                assert!(!w.broad.hook_cache.reports_solved());
                assert_eq!(w.broad.hook_cache.solved.capacity(), 0);
            }
        }
    }
}
#[test]
fn sparse_overrides_leave_unmodified_blocks_empty() {
    let (mut w, floor, shapes) = scene(99, false);
    w.set_shape_contact_hooks(shapes[45], true).unwrap();
    let probe = Probe::default();
    w.step_with_hooks(DT, &InlineScheduler, &probe).unwrap();
    assert_eq!(*probe.modified.borrow(), [[floor, shapes[45]]]);
    assert!(w.broad.modified_contacts);
    assert_eq!(w.broad.override_pool.len(), 1);
    assert_eq!(
        w.broad
            .override_indices
            .iter()
            .filter(|v| !v.is_empty())
            .count(),
        1
    );
    for &id in &shapes {
        assert!(w.contact_impulse(floor, id, 0).unwrap().load > 0.);
    }
    let all = All(Probe::default());
    w.step_with_hooks(DT, &InlineScheduler, &all).unwrap();
    assert_eq!(all.0.modified.borrow().len(), 99);
}
#[test]
fn toggle_wakes_and_roundtrips_in_snapshot_and_wire_flags() {
    let (mut w, _, shapes) = scene(1, false);
    let id = shapes[0];
    let owner = w.shape_owner(id).unwrap();
    w.set_body_sleeping(owner, true).unwrap();
    w.set_shape_contact_hooks(id, false).unwrap();
    assert_eq!(w.is_body_awake(owner), Some(false));
    w.set_shape_contact_hooks(id, true).unwrap();
    assert_eq!(w.is_body_awake(owner), Some(true));
    let mut snapshot = World3dSnapshot::default();
    w.capture_snapshot(&mut snapshot);
    let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    w.set_shape_contact_hooks(id, false).unwrap();
    assert_ne!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    w.restore_snapshot(&snapshot).unwrap();
    assert!(w.shape(id).unwrap().enable_contact_hooks);
    assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), digest);
    let mut decoded = World3d::new();
    decoded.decode_binary_state(&bytes).unwrap();
    assert!(decoded.shape(id).unwrap().enable_contact_hooks);
    assert_eq!(
        decoded.state_digest(DigestMode::ExactInternal).unwrap(),
        digest
    );
    let mut again = Vec::new();
    decoded.encode_binary_state(&mut again).unwrap();
    assert_eq!(again, bytes);
    decoded.detach_shape(id).unwrap();
    assert_eq!(
        decoded.set_shape_contact_hooks(id, true),
        Err(PhysicsError::InvalidHandle)
    );
}
#[test]
fn materials_and_dormant_hooks_preserve_persistent_contacts() {
    let (mut w, floor, shapes) = scene(3, false);
    w.register_material(7, PhysicsMaterial3d::default())
        .unwrap();
    let probe = Probe::default();
    for _ in 0..3 {
        w.step(DT).unwrap();
    }
    assert!(!w.broad.modified_contacts);
    assert!(w.broad.persistent_contacts);
    w.set_one_way_surface(floor, Some(OneWaySurface3d { normal: Vec3::Y }))
        .unwrap();
    for _ in 0..3 {
        w.step_with_hooks(DT, &InlineScheduler, &probe).unwrap();
    }
    assert!(probe.modified.borrow().is_empty());
    assert!(!w.broad.modified_contacts);
    assert!(w.broad.persistent_contacts);
    assert_eq!(w.broad.override_pool.capacity(), 0);
    assert_eq!(w.manifold_count(floor, shapes[0]), 1);
}
#[test]
fn ordered_prefix_and_adversarial_suffix_reuse_decisions() {
    let (w, floor, shapes) = scene(1, false);
    let edit = SolverContact3d::from_slots(
        w.s.shape(floor).unwrap(),
        w.s.shape(shapes[0]).unwrap(),
        Vec3::Y,
        0.,
        [0; 2],
        &[],
        w.combiners,
    )
    .unwrap();
    let mut cache = HookCache::default();
    for stride in [1, 317, 1023] {
        let probe = Probe::default();
        cache.clear();
        for i in (0..1024)
            .step_by(2)
            .chain((0..512).map(|i| ((i * stride) % 512) * 2 + 1))
        {
            cache.apply(&probe, edit, i, i as u64).unwrap();
        }
        for i in 0..1024 {
            assert_eq!(
                cache.apply(&probe, edit, i, 0).unwrap().latch_state,
                i as u64
            );
        }
        assert_eq!(probe.modified.borrow().len(), 1024);
        assert!(cache.edits.from(None).map(|e| e.0.1).eq(0..1024));
        assert!(
            cache
                .edits
                .from(Some((edit.shapes, 351)))
                .map(|e| e.0.1)
                .eq(351..1024)
        );
    }
}

#[test]
fn parallel_filter_can_reject_unflagged_pairs() {
    struct Reject(ShapeId);
    impl PureParallelContactFilter for Reject {
        fn should_collide(
            &self,
            a: ShapeId,
            _: BodyId,
            _: u64,
            b: ShapeId,
            _: BodyId,
            _: u64,
        ) -> bool {
            ![a, b].contains(&self.0)
        }
    }
    for bullet in [false, true] {
        let (mut w, floor, shapes) = scene(3, bullet);
        w.set_shape_contact_hooks(shapes[2], true).unwrap();
        let probe = Probe::default();
        w.step_with_options(DT, &InlineScheduler, &Reject(shapes[0]), Some(&probe))
            .unwrap();
        assert_eq!(*probe.modified.borrow(), [[floor, shapes[2]]]);
        let speeds = shapes
            .iter()
            .map(|&id| w.body_velocity(w.shape_owner(id).unwrap()).unwrap().0.y)
            .collect::<Vec<_>>();
        assert!(speeds[0] < -0.9);
        assert_eq!(speeds[1].to_bits(), speeds[2].to_bits());
        assert!(speeds[1] > -0.1);
    }
}

#[test]
fn mass_scale_checks_sign_before_flushing() {
    fn field(scale: &mut ContactMassScale3d, inertia: bool) -> &mut f32 {
        if inertia {
            &mut scale.inv_inertia[1]
        } else {
            &mut scale.inv_mass[0]
        }
    }

    let (w, floor, shapes) = scene(1, false);
    let mut edit = SolverContact3d::from_slots(
        w.s.shape(floor).unwrap(),
        w.s.shape(shapes[0]).unwrap(),
        Vec3::Y,
        0.,
        [0; 2],
        &[],
        w.combiners,
    )
    .unwrap();
    for inertia in [false, true] {
        for value in [-1e-25, -0., 1e-25, 1e-20] {
            edit.mass_scale = ContactMassScale3d::default();
            *field(&mut edit.mass_scale, inertia) = value;
            if value < 0. {
                assert_eq!(edit.validate(), Err(PhysicsError::InvalidParameter));
            } else {
                edit.validate().unwrap();
                let expected: f32 = if value == 1e-20 { value } else { 0. };
                assert_eq!(
                    field(&mut edit.mass_scale, inertia).to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
}

#[test]
fn ordered_sweeps_survive_sleep_wake_permutation() {
    for staged in [false, true] {
        for churn in [false, true] {
            let (mut w, floor, shapes) = scene(3, true);
            for &shape in &shapes {
                w.set_body_bullet(w.shape_owner(shape).unwrap(), staged)
                    .unwrap();
            }
            w.set_shape_contact_hooks(floor, true).unwrap();
            let first = w.shape_owner(shapes[0]).unwrap();
            if churn {
                w.set_body_sleeping(first, true).unwrap();
                w.set_body_sleeping(first, false).unwrap();
                w.set_body_linear_velocity(first, -Vec3::Y * 240.).unwrap();
                assert_ne!(w.s.slot(first).unwrap().local_index, 0);
            }
            let probe = Probe::default();
            w.step_with_hooks(DT, &InlineScheduler, &probe).unwrap();
            let expected: Vec<_> = shapes.iter().map(|&s| [floor, s]).collect();
            assert_eq!(*probe.ordered.borrow(), expected);
            assert_eq!(*probe.notified.borrow(), expected);
            assert_eq!(w.solver.tracks.bullets, staged);
        }
    }
}

#[test]
fn quarantined_contact_is_not_reported_as_solved() {
    let (mut w, floor, shapes) = scene(2, false);
    w.set_shape_contact_hooks(floor, true).unwrap();
    let doomed = w.shape_owner(shapes[0]).unwrap();
    let good = w.shape_owner(shapes[1]).unwrap();
    w.set_gravity(-Vec3::Y * 1e20).unwrap();
    w.set_body_gravity_scale(doomed, 1e20).unwrap();
    w.set_body_gravity_scale(good, 0.).unwrap();
    let probe = Probe {
        request: Some(floor),
        ..Default::default()
    };
    w.step_with_hooks(DT, &InlineScheduler, &probe).unwrap();
    assert_eq!(w.is_body_quarantined(doomed), Some(true));
    assert_eq!(probe.modified.borrow().len(), 2);
    let results = probe.solved.borrow();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0.b.1, good);
}
