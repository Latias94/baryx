//! Immediate host reads, solver order, and replay across interleaved sleeping islands.
use super::*;
use geom::{Box3d, HalfSpace3d, Sphere3d};
const DT: f32 = 1. / 60.;

fn chains(n: usize, depth: usize, depth_major: bool) -> (World3d, Vec<BodyId>, Vec<JointId>) {
    let mut w = World3d::try_with_config(
        Vec3::ZERO,
        SolverConfig {
            sleep_time_threshold: DT,
            substeps: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut roots = alloc::vec![BodyId::NULL;n];
    let mut last = roots.clone();
    let mut joints = Vec::new();
    for i in 0..n * depth {
        let (chain, d) = if depth_major {
            (i % n, i / n)
        } else {
            (i / depth, i % depth)
        };
        let p = Vec3::new(d as f32 * 0.5, (chain % 40) as f32, (chain / 40) as f32);
        let id = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
        let mut shape = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
        shape.filter = CollisionFilter::new(1, 0);
        w.attach_shape(id, shape).unwrap();
        if d == 0 {
            roots[chain] = id;
        } else {
            let frame = JointFrame3d {
                local_anchor_a: Vec3::X * 0.25,
                local_anchor_b: -Vec3::X * 0.25,
                ..Default::default()
            };
            joints.push(
                w.create_joint(JointDesc3d::spherical(last[chain], id, frame))
                    .unwrap(),
            );
        }
        last[chain] = id;
    }
    for _ in 0..3 {
        w.step(DT).unwrap();
        if w.s.sets.awake_set.sims.is_empty() {
            break;
        }
    }
    assert!(w.s.sets.awake_set.sims.is_empty());
    assert_eq!(w.s.sets.sleeping_directory().iter().flatten().count(), n);
    (w, roots, joints)
}
fn wire(w: &World3d) -> Vec<u8> {
    let mut bytes = Vec::new();
    w.encode_binary_state(&mut bytes).unwrap();
    bytes
}
fn exact(w: &World3d) -> [u8; 32] {
    w.state_digest(DigestMode::ExactInternal).unwrap()
}
fn round_trip(w: &World3d) -> World3d {
    w.validate_invariants().unwrap();
    let bytes = wire(w);
    let mut restored = World3d::new();
    restored.decode_binary_state(&bytes).unwrap();
    restored.validate_invariants().unwrap();
    assert_eq!(exact(w), exact(&restored));
    assert!(bytes == wire(&restored));
    restored
}
#[test]
fn chain_and_depth_major_wakes_are_canonical_across_widths_and_workers() {
    for major in [false, true] {
        let mut reference = None;
        let mut physical = [None, None, None];
        for workers in 1..=8 {
            let pool = ResidentThreadPool::new(workers);
            for mode in [
                SimdMode::Scalar4,
                SimdMode::Wide4,
                SimdMode::Auto,
                #[cfg(target_arch = "x86_64")]
                SimdMode::Avx2,
            ] {
                for (variant, expected) in physical.iter_mut().enumerate() {
                    let (mut w, roots, joints) = chains(31, 6, major);
                    w.set_config(SolverConfig {
                        simd_mode: mode,
                        ..*w.config()
                    })
                    .unwrap();
                    for i in 0..roots.len() {
                        let k = match variant {
                            0 => i,
                            1 => roots.len() - 1 - i,
                            _ => (i * 17 + 4) % roots.len(),
                        };
                        w.apply_impulse(roots[k], Vec3::Y).unwrap();
                        w.validate_invariants().unwrap();
                        if i == 4 {
                            round_trip(&w);
                        }
                    }
                    let mut visited = Vec::new();
                    w.visit_joints(|id, desc| visited.push((id, *desc)));
                    assert!(visited.iter().map(|v| v.0).eq(joints));
                    let mut restored = round_trip(&w);
                    let bytes = wire(&w);
                    let semantic = w.state_digest(DigestMode::Semantic).unwrap();
                    if workers == 1 {
                        w.step(DT).unwrap();
                    } else {
                        w.step_with_scheduler(DT, &pool).unwrap();
                    }
                    restored.step(DT).unwrap();
                    w.validate_invariants().unwrap();
                    assert_eq!(w.layers.awake.committed().leaf_count(), 31 * 6);
                    assert!(w.broad.candidates.is_empty());
                    assert_eq!(exact(&w), exact(&restored));
                    // Publication epochs may differ after rebuilding decoded trees.
                    assert_eq!(
                        binary::host_output_bits(&w),
                        binary::host_output_bits(&restored)
                    );
                    assert!(w.moved_bodies().is_sorted_by_key(|m| m.body_id));
                    let layout = (bytes, exact(&w), wire(&w));
                    assert!(expected.get_or_insert_with(|| layout.clone()) == &layout);
                    let result = (
                        semantic,
                        w.state_digest(DigestMode::Semantic).unwrap(),
                        visited,
                        binary::host_output_bits(&w),
                    );
                    assert!(reference.get_or_insert_with(|| result.clone()) == &result);
                }
            }
        }
    }
}

fn reverse_wakes() -> (World3d, BodyId, BodyId) {
    let mut w = World3d::new();
    let [a, b] = [Vec3::ZERO, Vec3::X].map(|p| w.create_body(BodyDesc3d::dynamic_at(p)).unwrap());
    for id in [a, b] {
        w.set_body_sleeping(id, true).unwrap();
    }
    for id in [b, a] {
        w.wake_body(id).unwrap();
    }
    (w, a, b)
}

#[test]
fn reverse_wakes_preserve_v1_swap_remove_order() {
    let (mut w, a, b) = reverse_wakes();
    let c = w.create_body(BodyDesc3d::dynamic_at(Vec3::Y)).unwrap();
    let mut restored = round_trip(&w);
    for branch in [&mut w, &mut restored] {
        branch.destroy_body(a).unwrap();
        assert!(branch.s.sets.awake_set.sims.iter().map(|s| s.id).eq([b, c]));
        branch.validate_invariants().unwrap();
    }
    assert_eq!(exact(&w), exact(&restored));
    assert!(wire(&w) == wire(&restored));
}

#[test]
fn reverse_wakes_need_no_cow_pages_during_pull_step() {
    let (mut w, _, _) = reverse_wakes();
    w.reserve_rollback_capacity(2, 0, 0, 0).unwrap();
    let mut restored = round_trip(&w);
    for branch in [&mut w, &mut restored] {
        branch.reserve_rollback_capacity(2, 0, 0, 0).unwrap();
        assert_eq!(
            branch.begin_step(DT).and_then(|step| step.finish_step()),
            Ok(())
        );
    }
    assert_eq!(exact(&w), exact(&restored));
    assert!(wire(&w) == wire(&restored));
}

#[test]
fn reverse_wakes_decode_df48c09_frame() {
    // Produced by running reverse_wakes on df48c09 with the default features.
    let frame = include_bytes!("binary/reverse_df48c09.baryxwld");
    let mut decoded = World3d::new();
    decoded.decode_binary_state(frame).unwrap();
    let (w, _, _) = reverse_wakes();
    assert_eq!(exact(&w), exact(&decoded));
    assert_eq!(wire(&decoded), frame);
}

#[test]
fn rejected_and_locked_loads_leave_shared_sleeping_island_untouched() {
    let (mut w, roots, _) = chains(1, 2, false);
    let id = roots[0];
    w.set_body_locked_axes(id, LockedAxes3d::ROTATION_LOCKED)
        .unwrap();
    w.set_body_mass_properties(id, 0.5, Vec3::ZERO, SymMat3::from_diagonal(Vec3::splat(1.)))
        .unwrap();
    w.set_body_sleeping(id, true).unwrap();
    w.reserve_rollback_capacity(2, 2, 2, 4).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = (wire(&w), exact(&w));
    let pages = |w: &World3d| {
        (
            w.pools.cow.body.available_pages(),
            w.pools.cow.shape.available_pages(),
            w.s.slots.epoch(),
            w.s.shapes.epoch(),
        )
    };
    let counts = pages(&w);
    assert_eq!(
        w.apply_impulse(id, Vec3::X * f32::MAX),
        Err(PhysicsError::NonFinite)
    );
    assert_eq!(w.apply_angular_impulse(id, Vec3::Z), Ok(()));
    assert_eq!(w.apply_torque(id, Vec3::Y), Ok(()));
    assert!(w.s.sets.awake_set.sims.is_empty());
    let island = |w: &State<Vec3>| {
        w.sets
            .sleeping_directory()
            .iter()
            .flatten()
            .next()
            .unwrap()
            .clone()
    };
    assert!(Arc::ptr_eq(&island(&w.s), &island(snap.state())));
    assert!(w.s.slots.shares_page_with(&snap.state().slots, 0));
    assert!(w.s.shapes.shares_page_with(&snap.state().shapes, 0));
    assert_eq!(pages(&w), counts);
    assert_eq!((wire(&w), exact(&w)), before);
    w.validate_invariants().unwrap();
}

#[test]
fn compound_self_overlaps_do_not_consume_pair_storage() {
    extern crate std;
    let isolated = std::env::args().any(|a| a == "--exact");
    let mut w = World3d::new();
    let id = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    for _ in 0..128 {
        w.attach_shape(
            id,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
        )
        .unwrap();
    }
    w.reserve_rollback_capacity(2, 129, 0, 4).unwrap();
    let capacity = w.broad.found.capacity();
    w.sync_queries().unwrap();
    assert_eq!(w.layers.awake.active_count(), 1);
    assert_eq!(w.layers.aggregates.children(id.index).count(), 128);
    for count in [128, 64, 128] {
        for _ in 0..count {
            let proxy = w.layers.awake.active_proxy(0).unwrap();
            w.layers.awake.mark_proxy_moved(proxy).unwrap();
        }
        w.dirty = true;
        let before = COUNTER.counts();
        w.publish().unwrap();
        if isolated {
            assert_eq!(before, COUNTER.counts());
        }
        assert_eq!(w.broad.found.capacity(), capacity);
        assert!(w.broad.keys.is_empty());
    }
    let other = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    w.attach_shape(
        other,
        ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.5).unwrap())),
    )
    .unwrap();
    w.sync_queries().unwrap();
    assert_eq!(w.step(DT), Err(PhysicsError::CapacityExceeded));
    assert_eq!(w.broad.found.capacity(), capacity);
}

#[test]
fn dense_disjoint_filters_still_publish_queryable_leaves() {
    let mut reference = None;
    for workers in [1, 8] {
        let mut w = World3d::try_with_config(Vec3::ZERO, SolverConfig::default()).unwrap();
        for i in 0..256 {
            let id = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::X * (1. + i as f32 * 0.05)))
                .unwrap();
            let mut desc = ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.25).unwrap()));
            desc.filter = CollisionFilter::new(1, 2);
            w.attach_shape(id, desc).unwrap();
        }
        w.step_with_scheduler(DT, &ResidentThreadPool::new(workers))
            .unwrap();
        assert_eq!(w.layers.awake.committed().leaf_count(), 256);
        assert!(w.broad.candidates.is_empty());
        let ray = Ray3d {
            origin: Vec3::ZERO,
            dir: Vec3::X,
            max_t: 20.,
        };
        let hit = w
            .cast_ray(ray, QueryFilter3d::from(CollisionFilter::new(2, 1)))
            .unwrap()
            .unwrap();
        assert_eq!(hit.body_id.index, 0);
        w.validate_invariants().unwrap();
        assert_eq!(*reference.get_or_insert_with(|| exact(&w)), exact(&w));
    }
}
#[test]
fn edits_resleep_snapshot_and_aborted_transaction_rebuild_indices() {
    let (mut w, roots, ids) = chains(7, 4, true);
    w.wake_body(roots[6]).unwrap();
    w.wake_body(roots[0]).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = wire(&w);
    let old = ids[0];
    let desc = *w.joint_desc(old).unwrap();
    let mut checkpoint = CoreCheckpoint3d::default();
    let result: Res = w.try_core_transaction(&mut checkpoint, |world| {
        world.destroy_joint(old)?;
        let new = world.create_joint(desc)?;
        assert_eq!(new.index, old.index);
        assert_ne!(new, old);
        assert!(world.joint_desc(old).is_none());
        world.destroy_joint(ids[2])?;
        assert_eq!(world.is_body_awake(roots[2]), Some(true));
        world.set_body_sleeping(roots[0], true)?;
        world.validate_invariants()?;
        Err(PhysicsError::CapacityExceeded)
    });
    assert_eq!(result, Err(PhysicsError::CapacityExceeded));
    assert!(before == wire(&w));
    w.validate_invariants().unwrap();
    w.destroy_joint(ids[3]).unwrap();
    w.restore_snapshot(&snap).unwrap();
    assert_eq!(w.joint_desc(old), Some(&desc));
    assert!(w.joint_desc(ids[3]).is_some());
    w.set_body_sleeping(roots[0], true).unwrap();
    w.wake_body(roots[0]).unwrap();
    round_trip(&w);
    w.step(DT).unwrap();
    w.validate_invariants().unwrap();
}
#[test]
fn failed_wake_with_shared_pages_preserves_sleeping_indices() {
    let (mut w, roots, ids) = chains(3, 3, true);
    w.reserve_rollback_capacity(9, 9, 16, 0).unwrap();
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let before = wire(&w);
    assert_eq!(
        w.apply_impulse(roots[2], Vec3::X),
        Err(PhysicsError::CapacityExceeded)
    );
    assert!(w.joint_desc(ids[2]).is_some());
    w.validate_invariants().unwrap();
    assert!(before == wire(&w));
}
#[test]
fn resting_stacks_merge_interleaved_keys_and_warm_loads() {
    let mut w = World3d::new();
    let ground = w.create_body(BodyDesc3d::static_at(Vec3::ZERO)).unwrap();
    w.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::HalfSpace(
            HalfSpace3d::try_new(Vec3::Y, 0.).unwrap(),
        )),
    )
    .unwrap();
    let mut roots = Vec::new();
    for y in [0.5, 1.5] {
        for i in 0..9 {
            let b = w
                .create_body(BodyDesc3d::dynamic_at(Vec3::new(i as f32 * 3., y, 0.)))
                .unwrap();
            w.attach_shape(
                b,
                ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap())),
            )
            .unwrap();
            if y < 1. {
                roots.push(b);
            }
        }
    }
    for _ in 0..100 {
        w.step(DT).unwrap();
    }
    assert!(roots.iter().all(|&id| w.is_body_awake(id) == Some(false)));
    let mut snap = World3dSnapshot::default();
    w.capture_snapshot(&mut snap);
    let mut reference = None;
    for stride in [1, 8, 5] {
        let mut w = World3d::new();
        w.restore_snapshot(&snap).unwrap();
        for i in 0..9 {
            w.wake_body(roots[(i * stride) % 9]).unwrap();
            w.validate_invariants().unwrap();
        }
        let mut keys = Vec::new();
        w.visit_contact_manifolds(|a, b, m| {
            keys.push((a, b, m.points[0].normal_impulse.to_bits()))
        });
        assert_eq!(keys.len(), 18);
        assert!(keys.is_sorted() && keys.iter().any(|x| x.2 != 0));
        let mut restored = round_trip(&w);
        let bytes = wire(&w);
        // Retire incident pairs in both the pending suffix and its compact
        // snapshot equivalent. The remaining warm loads must replay identically.
        let mut active = World3dSnapshot::default();
        w.capture_snapshot(&mut active);
        let mut edited = World3d::new();
        edited.restore_snapshot(&active).unwrap();
        w.destroy_body(roots[3]).unwrap();
        edited.destroy_body(roots[3]).unwrap();
        round_trip(&w);
        assert_eq!(exact(&w), exact(&edited));
        w.step(DT).unwrap();
        edited.step(DT).unwrap();
        assert_eq!(exact(&w), exact(&edited));
        let mut w = World3d::new();
        w.restore_snapshot(&active).unwrap();
        assert!(bytes == wire(&w));
        w.step(DT).unwrap();
        restored.step(DT).unwrap();
        w.validate_invariants().unwrap();
        assert_eq!(exact(&w), exact(&restored));
        assert!(wire(&w) == wire(&restored));
        let result = (
            keys,
            w.state_digest(DigestMode::Semantic).unwrap(),
            w.moved_bodies().to_vec(),
        );
        if let Some(r) = &reference {
            assert!(r == &result);
        } else {
            reference = Some(result);
        }
    }
}
#[test]
fn thousand_chains_twenty_thousand_bodies_replay_without_allocations() {
    extern crate std;
    let isolated = std::env::args().any(|a| a == "--exact");
    let (mut w, roots, ids) = chains(1000, 20, true);
    w.reserve_rollback_capacity(20000, 20000, 20000, 180)
        .unwrap();
    let mut snap = World3dSnapshot::default();
    for tick in 0..5 {
        let before = COUNTER.counts();
        w.capture_snapshot(&mut snap);
        for &id in roots.iter().rev() {
            w.apply_impulse(id, Vec3::Y).unwrap();
        }
        assert_eq!(w.s.links.len(), 19000);
        assert!(!w.s.links.is_sorted_by_key(|l| l.id));
        assert!(
            w.s.links
                .iter()
                .rev()
                .map(|j| j.id)
                .eq(ids.iter().rev().copied())
        );
        w.step(DT).unwrap();
        assert!(w.s.links.is_sorted_by_key(|l| l.id));
        w.restore_snapshot(&snap).unwrap();
        if isolated && tick >= 3 {
            assert_eq!(before, COUNTER.counts());
        }
    }
    w.validate_invariants().unwrap();
}
#[test]
fn lazy_sleep_checks_match_eager_joint_kinds() {
    let mut w = World3d::new();
    let a = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let b = w.create_body(BodyDesc3d::dynamic_at(Vec3::ZERO)).unwrap();
    let path = PathConstraintPathHermite3d::try_new(
        [Vec3::ZERO, Vec3::X]
            .map(|p| PathHermitePoint3d::new(p, Vec3::X, Vec3::Y))
            .into(),
        false,
    )
    .unwrap();
    let pid = w.register_path(Arc::new(path)).unwrap();
    let f = JointFrame3d::default();
    let kinds = [
        JointDesc3d::spherical(a, b, f),
        JointDesc3d::fixed(a, b, f),
        JointDesc3d::distance(a, b, f, 0., 0.2),
        JointDesc3d::revolute(a, b, f, Some((-0.2, 0.2)), None),
        JointDesc3d::prismatic(a, b, f, Some((-0.2, 0.2)), None),
        JointDesc3d::motor(a, b, f, Vec3::X, Vec3::ZERO, 1., 0.),
        JointDesc3d::generic_6dof(a, b, f, [JointAxis3d::Locked; 6]),
        JointDesc3d::swing_twist(
            a,
            b,
            f,
            SwingTwistJoint3d {
                twist_min: -0.2,
                twist_max: 0.2,
                normal_half_cone_angle: 0.2,
                plane_half_cone_angle: 0.2,
                ..Default::default()
            },
        ),
        JointDesc3d::gear(a, b, Vec3::X, Vec3::Y, 1.),
        JointDesc3d::rack_and_pinion(a, b, Vec3::X, Vec3::Y, 1.),
        JointDesc3d::pulley(
            a,
            b,
            Vec3::Y,
            Vec3::Y,
            Vec3::ZERO,
            Vec3::ZERO,
            1.,
            2.,
            false,
        ),
        JointDesc3d::path(a, b, f, PathConstraint3d::new(pid)),
    ];
    let first = &w.s.sets.awake_set.sims[0];
    let mut second = w.s.sets.awake_set.sims[1];
    let mut masks = [0u64; 12];
    for (r, rotation) in [
        Quat::IDENTITY,
        Quat::from_axis_angle(Vec3::X, 0.5),
        Quat::from_axis_angle(Vec3::Y, 0.5),
        Quat::from_axis_angle(Vec3::Z, -0.5),
    ]
    .into_iter()
    .enumerate()
    {
        for (p, pos) in [
            Vec3::ZERO,
            Vec3::X * 0.005,
            Vec3::X * 0.1,
            Vec3::X * 0.3,
            Vec3::Y * 0.1,
            Vec3::Z * 0.2,
        ]
        .into_iter()
        .enumerate()
        {
            second.rotation = rotation;
            second.position = pos;
            let phase = if p % 2 == 0 { 0. } else { 0.1 };
            for (i, j) in kinds.iter().enumerate() {
                let result = j.prevents_sleep(first, &second, phase, 0.005, &w.s.paths);
                masks[i] |= u64::from(result) << (r * 6 + p);
            }
        }
    }
    // Frozen from the eager implementation. Each group of six bits encodes
    // the translations above for one rotation, least significant bit first.
    assert_eq!(
        masks,
        [
            0xf3cf3c, 0xfffffc, 0x208208, 0xfffffc, 0xfffff8, 0xffffff, 0xfffffc, 0xfffffc,
            0xaaaaaa, 0xaaaaaa, 0xe38e38, 0xc30c30
        ]
    );
}
