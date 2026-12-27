//! Solver, wake, numerical isolation and persistence regressions.

use baryx_3d::{articulation::*, *};
use foundation::hash::CanonicalHasher;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const DT: f32 = 1. / 60.;
const ZERO: Vec3 = Vec3::ZERO;

fn sphere(radius: f32) -> ShapeDesc3d {
    ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(radius).unwrap()))
}

fn shape_body(w: &mut World3d, d: BodyDesc3d, shape: ShapeDesc3d) -> (BodyId, ShapeId) {
    let body = w.create_body(d).unwrap();
    (body, w.attach_shape(body, shape).unwrap())
}

fn inertia() -> SymMat3 {
    SymMat3 {
        xx: 1.,
        yy: 2.,
        zz: 3.,
        ..SymMat3::ZERO
    }
}

fn tree_at(position: Vec3, base: Base) -> ArticulationTree {
    ArticulationTree::new(
        base,
        Transform3 {
            p: position,
            q: Quat::IDENTITY,
        },
    )
    .unwrap()
}

fn link(mass: f32) -> LinkBody {
    LinkBody::from_diagonal(mass, Vec3::Y * 0.2, Vec3::splat(mass * 0.1))
}

#[test]
fn crane_budget_is_bounded_and_tree_fault_does_not_abort_the_tick() {
    crate::measure();
    let mut crane = tree_at(ZERO, Base::Fixed);
    for (parent, mass) in [1., 1000.].into_iter().enumerate() {
        crane
            .add_link(
                parent,
                Transform3 {
                    p: Vec3::Y,
                    q: Quat::IDENTITY,
                },
                link(mass),
                ArticulationJoint::Revolute {
                    axis: Vec3::X,
                    limits: None,
                    drive: None,
                },
                JointState::default(),
            )
            .unwrap();
    }
    let mut w = World3d::new();
    w.set_gravity(Vec3::Z * 10_000.).unwrap();
    let id = w.create_articulation(crane).unwrap();
    for _ in 0..3 {
        w.step(DT).unwrap();
        assert!(w.events().quarantined.is_empty());
    }
    assert_ne!(
        w.articulation_joint_state(w.articulation_link(id, 1).unwrap())
            .unwrap()
            .position,
        0.
    );

    let mut w = World3d::new();
    w.set_gravity(ZERO).unwrap();
    let mut fragile = tree_at(ZERO, Base::Floating(link(0.001)));
    assert_eq!(
        fragile.set_external_wrench(
            0,
            SpatialVec6 {
                linear: Vec3::splat(f32::NAN),
                angular: ZERO
            }
        ),
        Err(PhysicsError::NonFinite)
    );
    fragile
        .set_external_wrench(
            0,
            SpatialVec6 {
                linear: Vec3::X * f32::MAX,
                angular: ZERO,
            },
        )
        .unwrap();
    let bad = w.create_articulation(fragile).unwrap();
    let root = w.articulation_link(bad, 0).unwrap();
    let old = w.articulation_link_pose(root).unwrap();
    let mut moving = BodyDesc3d::dynamic_at(Vec3::Y * 5.);
    moving.linear_velocity = Vec3::X;
    let (healthy, _) = shape_body(&mut w, moving, sphere(0.2));
    w.step(DT).unwrap();
    assert_eq!(w.step_index(), 1);
    assert_eq!(w.articulation_link_pose(root).unwrap(), old);
    assert_eq!(
        w.articulation_link_velocity(root).unwrap(),
        SpatialVec6::default()
    );
    assert_eq!(w.events().quarantined.len(), 1);
    assert_eq!(w.events().quarantined[0].reason, PhysicsError::NonFinite);
    assert!(w.body_transform(healthy).unwrap().p.x > 0.);
    w.step(DT).unwrap();
    assert!(
        w.events().quarantined.is_empty(),
        "quarantine must clear the wrench"
    );
}

fn rest_tree(w: &mut World3d, p: Vec3, filter: CollisionFilter) -> ArticulationId {
    let model = tree_at(p, Base::Fixed);
    let id = w.create_articulation(model.clone()).unwrap();
    let mut shape = sphere(0.3);
    shape.filter = filter;
    w.attach_articulation_shape(w.articulation_link(id, 0).unwrap(), shape)
        .unwrap();
    w.restore_articulation_state(id, &model, true, 1.).unwrap();
    id
}

fn rest_body(w: &mut World3d, p: Vec3) -> BodyId {
    let (body, _) = shape_body(w, BodyDesc3d::dynamic_at(p), sphere(0.25));
    w.set_body_sleeping(body, true).unwrap();
    body
}

#[test]
fn articulation_edits_and_sleep_toggle_wake_both_storage_classes() {
    crate::measure();
    for action in 0..3 {
        let mut w = World3d::new();
        let a = rest_tree(&mut w, ZERO, CollisionFilter::ALL);
        let overlap = rest_tree(&mut w, Vec3::X * 0.4, CollisionFilter::ALL);
        let far = rest_tree(&mut w, Vec3::X * 20., CollisionFilter::ALL);
        let body = rest_body(&mut w, -Vec3::X * 0.4);
        w.sync_queries().unwrap();
        assert_eq!(w.is_articulation_sleeping(overlap), Some(true));
        assert_eq!(w.is_body_awake(body), Some(false));
        match action {
            0 => w.destroy_articulation(a).unwrap(),
            1 => w
                .restore_articulation_state(a, &tree_at(ZERO, Base::Fixed), false, 0.)
                .unwrap(),
            _ => w
                .set_config(SolverConfig {
                    enable_sleeping: false,
                    ..*w.config()
                })
                .unwrap(),
        }
        assert_eq!(w.is_body_awake(body), Some(true));
        assert_eq!(w.is_articulation_sleeping(overlap), Some(false));
        assert_eq!(w.is_articulation_sleeping(far), Some(action != 2));
    }
}

#[test]
fn terrain_regions_wake_only_overlapping_rigid_and_articulated_sleepers() {
    crate::measure();
    for voxel in [false, true] {
        let mut w = World3d::new();
        let terrain = if voxel {
            Shape3d::Voxels(Arc::new(
                VoxelGrid3d::try_from_coords(Vec3::splat(1.), &[[1, 0, 1], [3, 0, 3]]).unwrap(),
            ))
        } else {
            Shape3d::HeightField(Arc::new(
                HeightField3d::try_new(5, 5, Vec3::splat(1.), vec![0.; 25], None, None).unwrap(),
            ))
        };
        let (_, surface) = shape_body(
            &mut w,
            BodyDesc3d::static_at(ZERO),
            ShapeDesc3d::new(terrain),
        );
        let y = if voxel { 1.15 } else { 0.15 };
        let tree = rest_tree(&mut w, Vec3::new(1.5, y, 1.5), CollisionFilter::ALL);
        let far = rest_tree(&mut w, Vec3::new(3.5, y, 3.5), CollisionFilter::ALL);
        let body = rest_body(&mut w, Vec3::new(1.6, y, 1.6));
        w.sync_queries().unwrap();
        assert_eq!(w.is_articulation_sleeping(tree), Some(true));
        assert_eq!(w.is_body_awake(body), Some(false));
        if voxel {
            w.modify_voxel_cells(surface, &[([1, 0, 1], false)])
                .unwrap();
        } else {
            w.modify_heightfield_samples(surface, 1, 1, 1, 1, &[0.1])
                .unwrap();
        }
        assert_eq!(w.is_body_awake(body), Some(true));
        assert_eq!(w.is_articulation_sleeping(tree), Some(false));
        assert_eq!(w.is_articulation_sleeping(far), Some(true));
    }
}

#[test]
fn locked_midpoint_conserves_energy_and_preserves_locked_velocity() {
    crate::measure();
    for locks in [
        LockedAxes3d::LOCK_ANG_Z,
        LockedAxes3d::LOCK_ANG_Y | LockedAxes3d::LOCK_ANG_Z,
    ] {
        let mut w = World3d::new();
        w.set_gravity(ZERO).unwrap();
        let mut desc = BodyDesc3d::dynamic_at(ZERO);
        desc.locked_axes = locks;
        desc.rotation = Quat::from_axis_angle(Vec3::new(1., 2., 3.).normalize_or_zero(), 0.6);
        desc.angular_velocity = Vec3::new(4., 3., 0.);
        let body = w.create_body(desc).unwrap();
        w.set_body_mass_properties(body, 1., ZERO, inertia())
            .unwrap();
        let energy = |w: &World3d| {
            let omega = w
                .body_transform(body)
                .unwrap()
                .q
                .inv_rotate(w.body_velocity(body).unwrap().1);
            omega.dot(inertia().mul_vec3(omega))
        };
        let initial = energy(&w);
        let mut worst = 0.0_f32;
        for _ in 0..600 {
            w.step(DT).unwrap();
            let omega = w.body_velocity(body).unwrap().1;
            assert_eq!(omega.z, 0.);
            if locks.0.count_ones() == 2 {
                assert_eq!(omega, Vec3::X * 4.);
            }
            worst = foundation::math::max_f32(worst, (energy(&w) / initial - 1.).abs());
        }
        assert!(worst < 0.02, "relative kinetic energy drift: {worst}");
    }
}

#[test]
fn elastic_contact_reports_the_complete_impulse_with_or_without_propagation() {
    crate::measure();
    for propagate in [false, true] {
        let cfg = SolverConfig {
            substeps: 1,
            enable_dynamic_ccd: false,
            enable_restitution_propagation: propagate,
            ..Default::default()
        };
        let mut w = World3d::try_with_config(ZERO, cfg).unwrap();
        let mut shape = sphere(0.5);
        shape.restitution = 1.;
        shape.enable_hit_events = true;
        let (_, wall) = shape_body(&mut w, BodyDesc3d::static_at(ZERO), shape.clone());
        let mut d = BodyDesc3d::dynamic_at(Vec3::X);
        d.linear_velocity = -Vec3::X * 4.;
        let (body, ball) = shape_body(&mut w, d, shape);
        w.set_body_mass_properties(body, 2., ZERO, inertia())
            .unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.body_velocity(body).unwrap().0, Vec3::X * 4.);
        let reports: Vec<_> = w
            .events()
            .contacts
            .iter()
            .filter_map(|contact| match contact.kind {
                ContactEventKind::Hit { normal_impulse, .. } => Some(normal_impulse),
                _ => None,
            })
            .collect();
        assert_eq!(reports, [16.], "propagate={propagate}");
        assert_eq!(w.contact_impulse(wall, ball, 0).unwrap().load, 16.);
        let mut bytes = Vec::new();
        w.encode_binary_state(&mut bytes).unwrap();
        w.decode_binary_state(&bytes).unwrap();
        assert_eq!(w.contact_impulse(wall, ball, 0).unwrap().load, 16.);
    }
}

#[test]
fn motion_caps_and_joint_options_survive_snapshot_and_binary() {
    crate::measure();
    let mut w = World3d::try_with_config(
        ZERO,
        SolverConfig {
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let a = w.create_body(BodyDesc3d::static_at(ZERO)).unwrap();
    let mut d = BodyDesc3d::dynamic_at(Vec3::Y * 5.);
    d.apply_gyroscopic_force = false;
    d.max_linear_velocity = 2.;
    d.max_angular_velocity = 1.;
    d.linear_velocity = Vec3::X * 8.;
    d.angular_velocity = Vec3::new(2., 3., 6.);
    let b = w.create_body(d).unwrap();
    w.set_body_mass_properties(b, 1., ZERO, inertia()).unwrap();
    let (slider, _) = shape_body(&mut w, BodyDesc3d::dynamic_at(Vec3::X * 2.), sphere(0.2));
    let stop = JointDesc3d::prismatic(a, slider, JointFrame3d::default(), Some((0., 1.)), None)
        .with_limit_spring(LimitSpring3d::new(4., 1.));
    let joint = w.create_joint(stop).unwrap();
    let snap_body = w.create_body(BodyDesc3d::dynamic_at(Vec3::Z * 2.)).unwrap();
    w.set_body_mass_properties(snap_body, 1., ZERO, inertia())
        .unwrap();
    let broken = w
        .create_joint(
            JointDesc3d::spherical(a, snap_body, JointFrame3d::default()).with_break_impulse(0.1),
        )
        .unwrap();
    let mut saved = World3dSnapshot::default();
    w.capture_snapshot(&mut saved);
    let initial = w.state_digest(DigestMode::ExactInternal).unwrap();
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    for restore in [false, true] {
        if restore {
            w.restore_snapshot(&saved).unwrap();
        } else {
            w.decode_binary_state(&bytes).unwrap();
        }
        assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), initial);
        assert_eq!(w.body_apply_gyroscopic_force(b), Some(false));
        assert_eq!(w.body_velocity_limits(b), Some((2., 1.)));
        w.step(DT).unwrap();
        assert!(w.broken_joints().iter().any(|e| e.joint_id == broken));
        assert!(w.joint_desc(joint).is_some());
        let (v, omega) = w.body_velocity(b).unwrap();
        assert_eq!(v, Vec3::X * 2.);
        assert!((omega - d.angular_velocity.normalize_or_zero()).length() < 1e-6);
        let x = w.body_transform(slider).unwrap().p.x;
        assert!(
            x > 1. && x < 2.,
            "soft limit must apply a finite restoring impulse: {x}"
        );
        w.set_body_transform(slider, Vec3::X * 0.5, Quat::IDENTITY)
            .unwrap();
        w.set_body_velocity(slider, ZERO, ZERO).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.body_transform(slider).unwrap().p.x, 0.5);
    }
}

struct CloneProbe {
    body: [BodyId; 1],
    clones: Arc<AtomicUsize>,
}
impl Clone for CloneProbe {
    fn clone(&self) -> Self {
        self.clones.fetch_add(1, Ordering::Relaxed);
        Self {
            body: self.body,
            clones: self.clones.clone(),
        }
    }
    fn clone_from(&mut self, source: &Self) {
        *self = source.clone();
    }
}
impl UserConstraint for CloneProbe {
    fn bodies(&self) -> &[BodyId] {
        &self.body
    }
}
impl UserConstraint3d for CloneProbe {
    fn quarantine_on_solver_error(&self) -> bool {
        true
    }
    fn jacobian(&self, _: usize, _: BodyId) -> (Vec3, Vec3) {
        (Vec3::X, ZERO)
    }
    fn encode_deterministic(&self, h: &mut CanonicalHasher) -> Result<(), PhysicsError> {
        h.push_u64(self.body[0].raw());
        Ok(())
    }
}

fn mixed(mode: SimdMode, scheduler: &dyn TaskScheduler) -> [u8; 32] {
    let mut w = World3d::try_with_config(
        -Vec3::Y * 10.,
        SolverConfig {
            simd_mode: mode,
            min_parallel_color_constraints: 1,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let floor = ShapeDesc3d::new(Shape3d::Box(
        Box3d::try_new(Vec3::new(40., 0.5, 40.)).unwrap(),
    ));
    shape_body(&mut w, BodyDesc3d::static_at(-Vec3::Y * 0.5), floor);
    let cube = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap()));
    for i in 0..132 {
        let p = Vec3::new((i % 12) as f32 * 2., 0.5, (i / 12) as f32 * 2.);
        shape_body(&mut w, BodyDesc3d::dynamic_at(p), cube.clone());
        shape_body(&mut w, BodyDesc3d::dynamic_at(p + Vec3::Y), cube.clone());
    }
    let tree = w
        .create_articulation(tree_at(Vec3::new(-3., 0.4, 0.), Base::Floating(link(1.))))
        .unwrap();
    w.attach_articulation_shape(w.articulation_link(tree, 0).unwrap(), sphere(0.4))
        .unwrap();
    let (body, _) = shape_body(
        &mut w,
        BodyDesc3d::dynamic_at(Vec3::new(-6., 1., 0.)),
        sphere(0.3),
    );
    w.create_cable(CableDesc3d::new(
        CableEndpoint3d::Body {
            body,
            local_anchor: ZERO,
        },
        CableEndpoint3d::World(Vec3::new(-6., 2., 0.)),
        1.,
    ))
    .unwrap();
    let clones = Arc::new(AtomicUsize::new(0));
    w.register_user_constraint(CloneProbe {
        body: [body],
        clones: clones.clone(),
    })
    .unwrap();
    for _ in 0..24 {
        w.step_with_scheduler(DT, scheduler).unwrap();
    }
    let before = crate::ALLOC.counts();
    for _ in 0..4 {
        w.step_with_scheduler(DT, scheduler).unwrap();
    }
    assert_eq!(crate::ALLOC.counts().0, before.0);
    assert_eq!(crate::ALLOC.counts().1, before.1);
    assert_eq!(clones.load(Ordering::Relaxed), 0);
    assert!(w.events().quarantined.is_empty());
    w.state_digest(DigestMode::ExactInternal).unwrap()
}

#[test]
fn mixed_solver_is_allocation_free_and_bit_exact_across_widths_and_workers() {
    crate::measure();
    let reference = mixed(SimdMode::Scalar4, &InlineScheduler);
    for workers in 1..=16 {
        let pool = ResidentThreadPool::new(workers);
        for mode in [
            SimdMode::Scalar4,
            SimdMode::Wide4,
            SimdMode::Auto,
            #[cfg(target_arch = "x86_64")]
            SimdMode::Avx2,
        ] {
            assert_eq!(mixed(mode, &pool), reference, "{mode:?}, {workers} workers");
        }
    }
}

#[test]
fn joint_limit_edit_wakes_overlapping_sleepers() {
    crate::measure();
    let mut w = World3d::new();
    let mut model = tree_at(ZERO, Base::Fixed);
    model
        .add_link(
            0,
            Transform3::default(),
            link(1.),
            ArticulationJoint::Revolute {
                axis: Vec3::X,
                limits: None,
                drive: None,
            },
            JointState::default(),
        )
        .unwrap();
    let id = w.create_articulation(model).unwrap();
    let child = w.articulation_link(id, 1).unwrap();
    w.attach_articulation_shape(child, sphere(0.3)).unwrap();
    let tree = rest_tree(&mut w, Vec3::X * 0.4, CollisionFilter::ALL);
    let body = rest_body(&mut w, -Vec3::X * 0.4);
    w.sync_queries().unwrap();
    assert_eq!(w.is_articulation_sleeping(tree), Some(true));
    assert_eq!(w.is_body_awake(body), Some(false));
    w.set_articulation_joint_limits(child, Some((-0.5, 0.5)), None)
        .unwrap();
    assert_eq!(w.is_articulation_sleeping(tree), Some(false));
    assert_eq!(w.is_body_awake(body), Some(true));
}

#[test]
fn a_distant_matching_collider_cannot_wake_a_filtered_tree() {
    crate::measure();
    for matching in [false, true] {
        let mut w = World3d::new();
        w.set_gravity(ZERO).unwrap();
        let model = tree_at(ZERO, Base::Fixed);
        let id = w.create_articulation(model.clone()).unwrap();
        let root = w.articulation_link(id, 0).unwrap();
        for (offset, group) in [(ZERO, 1), (Vec3::X * 10., 2)] {
            let mut shape = sphere(0.3);
            shape.local_transform.p = offset;
            shape.filter = CollisionFilter::new(group, group);
            w.attach_articulation_shape(root, shape).unwrap();
        }
        let mut shape = sphere(0.25);
        let group = if matching { 1 } else { 2 };
        shape.filter = CollisionFilter::new(group, group);
        shape_body(&mut w, BodyDesc3d::dynamic_at(Vec3::Y * 0.5), shape);
        w.restore_articulation_state(id, &model, true, 1.).unwrap();
        w.step(DT).unwrap();
        assert_eq!(w.is_articulation_sleeping(id), Some(!matching));
    }
}

#[test]
fn floating_base_momentum_correction_respects_the_motion_caps() {
    crate::measure();
    let body = LinkBody::from_diagonal(1., ZERO, Vec3::splat(1.));
    let mut tree = tree_at(ZERO, Base::Floating(body));
    tree.set_base_state(
        Transform3::default(),
        SpatialVec6 {
            linear: Vec3::X * 1200.,
            angular: ZERO,
        },
    )
    .unwrap();
    tree.substep(DT, ZERO).unwrap();
    assert!((tree.link_velocity(0).unwrap().linear.x - 400.).abs() < 1e-4);
    assert!((tree.link_world_pose(0).unwrap().p.x - 400. * DT).abs() < 1e-5);

    // A torque applied to an initially stationary body leaves the subdivision
    // count at one and drives the angular cap within that one substep.
    tree.set_base_state(Transform3::default(), SpatialVec6::default())
        .unwrap();
    tree.set_external_wrench(
        0,
        SpatialVec6 {
            linear: ZERO,
            angular: Vec3::Y * 100_000.,
        },
    )
    .unwrap();
    tree.substep(DT, ZERO).unwrap();
    let turn = tree.link_velocity(0).unwrap().angular.length() * DT;
    assert!((turn - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
}
