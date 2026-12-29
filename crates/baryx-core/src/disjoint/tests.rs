use super::*;
#[cfg(feature = "std")]
use crate::scheduler::{TaskKind, TaskScheduler};
use alloc::vec;
#[cfg(feature = "std")]
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[test]
fn oversized_proofs_leave_scratch_unchanged() {
    let mut verifier = DisjointVerifier::default();
    verifier.verify_pairs::<1>(2, 1, &[]).unwrap();
    let before = verifier.clone();
    for (dynamic, readonly) in [(0x2000_0000, 1), (9, usize::MAX)] {
        assert_eq!(
            verifier.verify_pairs::<1>(dynamic, readonly, &[]),
            Err(PhysicsError::CapacityExceeded)
        );
        assert_eq!(
            verifier
                .verify_into_batch_view::<1>(dynamic, readonly, &[])
                .unwrap_err(),
            PhysicsError::CapacityExceeded
        );
    }
    assert!(verifier.try_ensure_capacity(usize::MAX).is_err());
    assert_eq!(verifier.stamps, before.stamps);
    assert_eq!(verifier.epoch, before.epoch);
}

#[test]
fn disjoint_gather_scatter_isolates_static_and_updates_dynamic() {
    let mut dyn_states = vec![10u32, 20, 30, 40, 50, 60, 70, 80];
    let ro_states = [0u32, 999];
    let view = DisjointBodyStates::try_new(&mut dyn_states, &ro_states).unwrap();

    let indices = [
        encode_dynamic_state(0),
        STATIC_DUMMY_ENCODED,
        encode_dynamic_state(3),
        encode_readonly_state(1),
    ];

    // SAFETY: Indices 0 and 3 are distinct dynamic slots in bounds; single-threaded test.
    unsafe {
        let mut vals = view.gather_batch(&indices);
        assert_eq!(vals, [10, 0, 40, 999]);
        for v in &mut vals {
            *v += 5;
        }
        view.scatter_batch(&indices, &vals);
    }

    assert_eq!(dyn_states[0], 15);
    assert_eq!(dyn_states[3], 45);
    assert_eq!(ro_states, [0, 999]);
}

#[cfg(feature = "std")]
#[test]
fn verified_color_stage_multi_element_chunks_are_miri_clean() {
    use crate::scheduler::ScopedThreadScheduler;

    // 17 batches × 4 lanes = 68 disjoint pairs across 4 workers -> multi-element chunks!
    let mut dyn_states = vec![0u32; 136];
    let ro_states = [0u32, 5];
    let mut pairs = Vec::new();
    let mut batches = Vec::new();
    for b in 0..17u32 {
        let base = b * 8;
        let a = [
            encode_dynamic_state(base),
            encode_dynamic_state(base + 2),
            encode_dynamic_state(base + 4),
            encode_dynamic_state(base + 6),
        ];
        let c = [
            encode_dynamic_state(base + 1),
            encode_dynamic_state(base + 3),
            encode_dynamic_state(base + 5),
            encode_dynamic_state(base + 7),
        ];
        pairs.push((a, c));
        batches.push(b + 1);
    }

    let mut verifier = DisjointVerifier::default();
    let sched = ScopedThreadScheduler::new(4);
    let proof = verifier
        .verify_into_batch_view(dyn_states.len(), ro_states.len(), &pairs)
        .unwrap();
    run_verified_color_stage(
        &mut dyn_states,
        &ro_states,
        &proof,
        &mut batches,
        68,
        &sched,
        1,
        |mut slice| {
            slice.for_each_batch(|batch, sa, sb| {
                for i in 0..4 {
                    sa[i] = *batch;
                    sb[i] = *batch * 10;
                }
                *batch += 100;
            });
        },
    )
    .unwrap();

    for (b, &batch_val) in batches.iter().enumerate() {
        assert_eq!(batch_val, (b as u32) + 101);
        let base = b * 8;
        for i in 0..4 {
            assert_eq!(dyn_states[base + 2 * i], (b as u32) + 1);
            assert_eq!(dyn_states[base + 2 * i + 1], ((b as u32) + 1) * 10);
        }
    }
}

#[cfg(feature = "std")]
#[test]
fn indexed_ranges_cover_partial_tail_once() {
    let pool = crate::scheduler::ResidentThreadPool::new(4);
    let mut a = [0; 263];
    let mut b = [0; 263];
    let mut c = [0; 263];
    for_each_dense_indexed(
        &mut a,
        &mut b,
        &mut c,
        TaskKind::SolverGang,
        &pool,
        |start, a, b, c| {
            for i in 0..a.len() {
                a[i] += start + i + 1;
                b[i] += a[i];
                c[i] += b[i];
            }
        },
    )
    .unwrap();
    assert_eq!(a, core::array::from_fn(|i| i + 1));
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert!(
        for_each_dense_pair(
            &mut a,
            &mut b[..1],
            1,
            TaskKind::SolverGang,
            &pool,
            |_, _, _| unreachable!()
        )
        .is_err()
    );
    assert!(
        for_each_dense_chunk(
            &mut a,
            0,
            TaskKind::SolverGang,
            &pool,
            |_, _| unreachable!()
        )
        .is_err()
    );
}

#[test]
fn duplicate_dynamic_index_returns_typed_error_without_panicking() {
    let pairs = [(
        [encode_dynamic_state(1), encode_dynamic_state(1)],
        [STATIC_DUMMY_ENCODED, STATIC_DUMMY_ENCODED],
    )];
    let mut verifier = DisjointVerifier::default();
    let res = verifier.verify_pairs(4, 1, &pairs);
    assert_eq!(res, Err(PhysicsError::InvalidHandle));
}

#[test]
fn logical_grain_preserves_partial_batches_and_rejects_zero() {
    let mut verifier = DisjointVerifier::default();
    let pairs = [
        ([encode_dynamic_state(0), encode_dynamic_state(1)], [0; 2]),
        ([encode_dynamic_state(2), encode_dynamic_state(3)], [0; 2]),
        ([encode_dynamic_state(4), 0], [0; 2]),
    ];
    let proof = verifier.verify_into_batch_view(5, 1, &pairs).unwrap();
    #[cfg(feature = "std")]
    let scheduler = crate::scheduler::ResidentThreadPool::new(2);
    #[cfg(not(feature = "std"))]
    let scheduler = crate::scheduler::InlineScheduler;
    for grain in [0, 1, 3, 128, usize::MAX] {
        let mut dynamic = [0; 5];
        let mut batches = [0; 3];
        let result = run_verified_color_stage_with_grain(
            &mut dynamic,
            &[1],
            &proof,
            &mut batches,
            5,
            &scheduler,
            1,
            grain,
            |mut slice| {
                slice.for_each_batch(|batch, a, b| {
                    *batch += 1;
                    for i in 0..2 {
                        a[i] += b[i];
                    }
                })
            },
        );
        if grain == 0 {
            assert_eq!(result, Err(PhysicsError::InvalidParameter));
            assert_eq!(dynamic, [0; 5]);
        } else {
            result.unwrap();
            assert_eq!(dynamic, [1; 5]);
            assert_eq!(batches, [1; 3]);
        }
    }
}

#[test]
fn reusable_proof_rejects_changed_lengths() {
    let mut verifier = DisjointVerifier::default();
    let pairs = [
        ([encode_dynamic_state(0)], [0]),
        ([encode_dynamic_state(1)], [0]),
    ];
    let proof = verifier.verify_into_batch_view(2, 1, &pairs).unwrap();
    let mut dynamic = [0, 0];
    let mut batches = [0, 0];
    #[cfg(feature = "std")]
    let sched = crate::scheduler::ResidentThreadPool::new(2);
    #[cfg(not(feature = "std"))]
    let sched = crate::scheduler::InlineScheduler;
    for _ in 0..17 {
        run_verified_color_stage(
            &mut dynamic,
            &[2],
            &proof,
            &mut batches,
            2,
            &sched,
            1,
            |mut slice| {
                slice.for_each_batch(|batch, a, b| {
                    a[0] += b[0];
                    *batch += 1;
                })
            },
        )
        .unwrap();
    }
    assert_eq!(verifier.epoch, 1);
    assert_eq!(dynamic, [34, 34]);
    assert_eq!(batches, [17, 17]);
    assert_eq!(
        run_verified_color_stage(
            &mut dynamic[..1],
            &[2],
            &proof,
            &mut batches,
            2,
            &sched,
            1,
            |_| {}
        ),
        Err(PhysicsError::InvalidHandle)
    );
}

#[test]
fn verified_color_table_caches_and_invalidates_cleanly() {
    let mut verifier = DisjointVerifier::default();
    let mut table = VerifiedColorTable::<2>::default();
    table
        .rebuild(|indices| {
            indices.clear();
            indices.push(([encode_dynamic_state(0), encode_dynamic_state(1)], [0; 2]));
            indices.push(([encode_dynamic_state(2), 0], [0; 2]));
            // Overflow stage with duplicate dynamic index 0 (not verified).
            indices.push(([encode_dynamic_state(0), 0], [0; 2]));
            Ok(())
        })
        .unwrap();
    assert!(!table.is_valid_for(3, 1));
    assert!(table.stage_proof(0).is_none());

    table
        .verify_stages(3, 1, &[(0, 2, true), (2, 3, false)], &mut verifier)
        .unwrap();
    assert!(table.is_valid_for(3, 1));
    assert!(!table.is_valid_for(4, 1));
    assert!(table.stage_proof(1).is_none());

    let proof = table.stage_proof(0).unwrap();
    assert_eq!(proof.pairs().len(), 2);
    let mut dynamic = [0u32; 3];
    let mut batches = [0u32; 2];
    #[cfg(feature = "std")]
    let sched = crate::scheduler::ResidentThreadPool::new(2);
    #[cfg(not(feature = "std"))]
    let sched = crate::scheduler::InlineScheduler;
    run_verified_color_stage(
        &mut dynamic,
        &[7],
        &proof,
        &mut batches,
        3,
        &sched,
        1,
        |mut s| {
            s.for_each_batch(|b, a, r| {
                *b += 1;
                for i in 0..2 {
                    a[i] += r[i];
                }
            });
        },
    )
    .unwrap();
    assert_eq!(dynamic, [7, 7, 7]);
    assert_eq!(batches, [1, 1]);

    // Rebuilding with duplicate index fails verification and clears validity.
    table
        .rebuild(|indices| {
            indices[1] = ([encode_dynamic_state(0), 0], [0; 2]);
            Ok(())
        })
        .unwrap();
    assert!(!table.is_valid_for(3, 1));
    assert_eq!(
        table.verify_stages(3, 1, &[(0, 2, true)], &mut verifier),
        Err(PhysicsError::InvalidHandle)
    );
    assert!(!table.is_valid_for(3, 1));
    assert!(table.stage_proof(0).is_none());
}

#[cfg(feature = "std")]
#[test]
fn persistent_solver_gang_is_miri_clean_and_panic_safe() {
    use crate::scheduler::{InlineScheduler, ResidentThreadPool, ScopedThreadScheduler};
    let mut verifier = DisjointVerifier::default();
    // Eight batches touch 32 dynamic bodies, then two batches touch four of them again.
    let mut pairs0 = Vec::new();
    for b in 0..8u32 {
        let base = b * 4;
        pairs0.push((
            [encode_dynamic_state(base), encode_dynamic_state(base + 2)],
            [
                encode_dynamic_state(base + 1),
                encode_dynamic_state(base + 3),
            ],
        ));
    }
    let pairs1 = [
        ([0; 2], [encode_dynamic_state(0), encode_dynamic_state(4)]),
        ([0; 2], [encode_dynamic_state(8), encode_dynamic_state(12)]),
    ];
    let p0 = verifier.verify_into_batch_view(32, 33, &pairs0).unwrap();
    let p1 = verifier.verify_into_batch_view(32, 33, &pairs1).unwrap();

    let run_with = |sched: &dyn TaskScheduler| {
        let mut states = vec![0u32; 32];
        let mut read = vec![0u32; 33];
        let mut budgets = vec![1u32; 32];
        let mut batches = vec![10u32; 10];
        let mut extra = 0usize;
        run_solver_gang(sched, |gang| {
            for step in 0..3u32 {
                gang.for_each_dense_triple(
                    &mut states,
                    &mut budgets,
                    &mut read[1..],
                    4,
                    |base, st, bg, mirror| {
                        for (i, ((v, b), m)) in st.iter_mut().zip(bg).zip(mirror).enumerate() {
                            *v += *b + step;
                            *m = (base + i) as u32;
                        }
                    },
                )?;
                // Parallel color stage over batches[0..8]
                gang.for_each_color(
                    &mut states,
                    &read,
                    &p0,
                    &mut batches[0..8],
                    16,
                    1,
                    2,
                    |mut slice| {
                        slice.for_each_batch(|batch, a, b| {
                            for i in 0..2 {
                                a[i] += *batch;
                                b[i] += *batch;
                            }
                            *batch += 1;
                        });
                    },
                )?;
                // Serial work can borrow caller-local state directly.
                gang.serial(|| {
                    states[0] += 1;
                    extra += 1;
                    Ok(())
                })?;
                gang.for_each_color(
                    &mut states,
                    &read,
                    &p1,
                    &mut batches[8..10],
                    4,
                    100,
                    2,
                    |mut slice| {
                        slice.for_each_batch_b_only_io(|batch, mut b| {
                            b.scatter_all_with(|_, item| *item += 2);
                            *batch += 1;
                        });
                    },
                )?;
                // Dense refresh stage reading budgets & mutating batches
                gang.for_each_dense(&mut batches, 2, |_, batches| {
                    for b in batches {
                        *b += budgets[0];
                    }
                })?;
            }
            Ok(())
        })
        .unwrap();
        (states, read, batches, extra)
    };

    let expected = run_with(&InlineScheduler);
    assert_eq!(run_with(&ScopedThreadScheduler::new(4)), expected);
    let pool = ResidentThreadPool::new(4);
    assert_eq!(run_with(&pool), expected);

    // Verify worker panic propagates cleanly without hanging peer workers.
    let mut states = [0u32; 32];
    let mut read = [0u32; 33];
    let mut budgets = [1u32; 32];
    let mut batches = [0u32; 8];
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = run_solver_gang(&pool, |gang| {
            gang.for_each_dense_triple(
                &mut states,
                &mut budgets,
                &mut read[1..],
                4,
                |base, _, _, _| {
                    if base == 8 {
                        panic!("synthetic worker panic");
                    }
                },
            )?;
            gang.for_each_dense(&mut batches, 2, |_, _| {})
        });
    }));
    assert!(panic.is_err());
    // Pool remains reusable after a gang panic.
    assert_eq!(run_with(&pool), expected);
}

#[test]
fn mismatched_dense_triples_poison_the_session_before_dispatch() {
    for (b, c) in [(1, 2), (2, 1)] {
        let result = run_solver_gang(&crate::scheduler::InlineScheduler, |gang| {
            let err = gang.for_each_dense_triple(
                &mut [0u32; 2],
                &mut [0u16; 2][..b],
                &mut [false; 2][..c],
                1,
                |_, _, _, _| panic!("unequal slices"),
            );
            assert_eq!(err, Err(PhysicsError::InvalidHandle));
            gang.for_each_dense(&mut [0], 1, |_, _| panic!("after abort"))
        });
        assert_eq!(result, Err(PhysicsError::InvalidHandle));
    }
}

#[test]
fn first_stage_error_survives_an_ignored_result() {
    let result = run_solver_gang(&crate::scheduler::InlineScheduler, |gang| {
        let _ = gang.for_each_dense(&mut [()], 0, |_, _| panic!("invalid chunk"));
        assert_eq!(
            gang.serial(|| panic!("after abort")),
            Err(PhysicsError::InvalidParameter)
        );
        Ok(())
    });
    assert_eq!(result, Err(PhysicsError::InvalidParameter));
}

#[cfg(feature = "std")]
#[test]
fn gang_owner_is_thread_local_and_runs_once() {
    use std::{cell::Cell, rc::Rc};
    type Worker = SolverGang<'static>;
    trait AmbiguousIfSend<A> {
        fn check() {}
    }
    impl<T> AmbiguousIfSend<()> for T {}
    impl<T: Send> AmbiguousIfSend<u8> for T {}
    let _ = <Worker as AmbiguousIfSend<_>>::check;
    trait AmbiguousIfSync<A> {
        fn check() {}
    }
    impl<T> AmbiguousIfSync<()> for T {}
    impl<T: Sync> AmbiguousIfSync<u8> for T {}
    let _ = <Worker as AmbiguousIfSync<_>>::check;

    let pool = crate::scheduler::ResidentThreadPool::new(3);
    let extra = Rc::new(Cell::new(0u32));
    let local = extra.clone();
    let caller = std::thread::current().id();
    run_solver_gang(&pool, move |gang| {
        assert_eq!(caller, std::thread::current().id());
        let mut states = [0u32; 6];
        gang.for_each_dense(&mut states, 1, |_, s| s.fill(1))?;
        gang.serial(|| {
            local.set(local.get() + states.iter().sum::<u32>());
            Ok(())
        })
    })
    .unwrap();
    assert_eq!(extra.get(), 6);
}

#[cfg(feature = "std")]
#[test]
fn gang_panics_join_every_chunk_and_poison_serial() {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::Barrier,
        thread,
    };
    let pool = crate::scheduler::ResidentThreadPool::new(3);
    assert_eq!(pool.worker_count(), 3);
    let caller = thread::current().id();
    let pairs = core::array::from_fn::<_, 3, _>(|i| ([0], [encode_dynamic_state(i as u32)]));
    let proof = DisjointVerifier::default()
        .verify_into_batch_view(3, 4, &pairs)
        .unwrap();
    for contiguous in [false, true] {
        for color in [false, true] {
            for panic_on_owner in [false, true] {
                let entered = Barrier::new(3);
                let failed = AtomicBool::new(false);
                let finished = AtomicUsize::new(0);
                let mut checked = false;
                let work = |slot: &mut u32| {
                    entered.wait();
                    if (caller == thread::current().id()) == panic_on_owner
                        && !failed.swap(true, Ordering::AcqRel)
                    {
                        panic!("stage failure");
                    }
                    thread::yield_now();
                    *slot += 1;
                    finished.fetch_add(1, Ordering::Release);
                };
                let result = catch_unwind(AssertUnwindSafe(|| {
                    run_solver_gang(&pool, |gang| {
                        if contiguous {
                            gang.use_contiguous_ranges();
                        }
                        let stage = catch_unwind(AssertUnwindSafe(|| {
                            if color {
                                gang.for_each_color(
                                    &mut [0u32; 3],
                                    &[0; 4],
                                    &proof,
                                    &mut [0u32; 3],
                                    3,
                                    1,
                                    1,
                                    |mut view| {
                                        view.for_each_batch_b_only_io(|slot, _| work(slot));
                                    },
                                )
                            } else {
                                gang.for_each_dense_triple(
                                    &mut [0u32; 3],
                                    &mut [(); 3],
                                    &mut [(); 3],
                                    1,
                                    |_, s, _, _| work(&mut s[0]),
                                )
                            }
                        }));
                        assert_eq!(stage.is_err(), panic_on_owner);
                        assert!(!matches!(stage, Ok(Ok(()))));
                        assert_eq!(finished.load(Ordering::Acquire), 2);
                        assert!(gang.serial(|| panic!("entered serial")).is_err());
                        assert!(
                            gang.for_each_dense(&mut [0u32; 3], 1, |_, _| panic!("entered dense"))
                                .is_err()
                        );
                        checked = true;
                        Ok(())
                    })
                }));
                assert!(checked);
                assert_eq!(result.is_err(), !panic_on_owner);
                assert!(!matches!(result, Ok(Ok(()))));
                let mut slots = [0; 3];
                run_solver_gang(&pool, |gang| {
                    if contiguous {
                        gang.use_contiguous_ranges();
                    }
                    gang.for_each_dense(&mut slots, 1, |_, chunk| chunk[0] += 1)
                })
                .unwrap();
                assert_eq!(slots, [1; 3]);
            }
        }
    }
}

#[test]
fn batch_io_updates_only_selected_fields_and_preserves_untouched_tail() {
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct SplitState {
        vel: [f32; 2],
        pose_sentinel: u64,
    }
    let mut dynamic: Vec<SplitState> = (0..12)
        .map(|i| SplitState {
            vel: [i as f32, -(i as f32)],
            pose_sentinel: 0xDEAD_BEEF_0000_0000 | (i as u64),
        })
        .collect();
    let readonly = [
        SplitState {
            vel: [0.0, 0.0],
            pose_sentinel: 0xAAAA,
        },
        SplitState {
            vel: [100.0, 200.0],
            pose_sentinel: 0xBBBB,
        },
    ];
    // Mix dynamic-dynamic, kinematic-dynamic, and static-dummy padding lanes.
    let pairs: [([u32; 4], [u32; 4]); 2] = [
        (
            [
                encode_dynamic_state(0),
                encode_dynamic_state(2),
                encode_readonly_state(1),
                STATIC_DUMMY_ENCODED,
            ],
            [
                encode_dynamic_state(1),
                encode_dynamic_state(3),
                encode_dynamic_state(4),
                STATIC_DUMMY_ENCODED,
            ],
        ),
        (
            [
                encode_dynamic_state(5),
                encode_dynamic_state(7),
                encode_dynamic_state(9),
                encode_dynamic_state(11),
            ],
            [
                encode_dynamic_state(6),
                encode_dynamic_state(8),
                encode_dynamic_state(10),
                encode_readonly_state(1),
            ],
        ),
    ];
    let mut verifier = DisjointVerifier::default();
    let proof = verifier
        .verify_into_batch_view(dynamic.len(), readonly.len(), &pairs)
        .unwrap();
    let mut batches = [([true, false, true, false], 10.0f32), ([true; 4], 20.0f32)];
    run_verified_color_stage_with_grain(
        &mut dynamic,
        &readonly,
        &proof,
        &mut batches,
        8,
        &crate::scheduler::InlineScheduler,
        1,
        4,
        |mut slice| {
            slice.for_each_batch_io(|(active, delta), mut a, mut b| {
                let mut va = [[0.0f32; 2]; 4];
                let mut vb = [[0.0f32; 2]; 4];
                a.visit(|i, st| va[i] = st.vel);
                b.visit(|i, st| vb[i] = st.vel);
                let all = active.iter().all(|&x| x);
                if all {
                    a.scatter_all_with(|i, st| st.vel[0] = va[i][0] + *delta);
                    b.scatter_all_with(|i, st| st.vel[1] = vb[i][1] - *delta);
                } else {
                    a.scatter_with(active, |i, st| st.vel[0] = va[i][0] + *delta);
                    b.scatter_with(active, |i, st| st.vel[1] = vb[i][1] - *delta);
                }
            });
        },
    )
    .unwrap();
    // Verify untouched pose_sentinel on every dynamic slot.
    for (i, st) in dynamic.iter().enumerate() {
        assert_eq!(st.pose_sentinel, 0xDEAD_BEEF_0000_0000 | (i as u64));
    }
    // Batch 0: lane 0 active (dyn 0, dyn 1), lane 1 inactive (dyn 2, dyn 3 untouched),
    // lane 2 active (readonly 1, dyn 4), lane 3 inactive dummy.
    assert_eq!(dynamic[0].vel, [10.0, 0.0]);
    assert_eq!(dynamic[1].vel, [1.0, -11.0]);
    assert_eq!(dynamic[2].vel, [2.0, -2.0]);
    assert_eq!(dynamic[3].vel, [3.0, -3.0]);
    assert_eq!(dynamic[4].vel, [4.0, -14.0]);
    // Batch 1: all active, delta = 20.0.
    assert_eq!(dynamic[5].vel, [25.0, -5.0]);
    assert_eq!(dynamic[6].vel, [6.0, -26.0]);
    assert_eq!(dynamic[11].vel, [31.0, -11.0]);

    // Also test B-only path under multi-threaded resident pool when std is enabled.
    let pairs_b: [([u32; 4], [u32; 4]); 2] = [
        (
            [STATIC_DUMMY_ENCODED; 4],
            [
                encode_dynamic_state(0),
                encode_dynamic_state(1),
                encode_dynamic_state(2),
                encode_dynamic_state(3),
            ],
        ),
        (
            [STATIC_DUMMY_ENCODED; 4],
            [
                encode_dynamic_state(4),
                encode_dynamic_state(5),
                STATIC_DUMMY_ENCODED,
                STATIC_DUMMY_ENCODED,
            ],
        ),
    ];
    let readonly = vec![SplitState::default(); dynamic.len() + 1];
    let proof_b = verifier
        .verify_into_batch_view(dynamic.len(), readonly.len(), &pairs_b)
        .unwrap();
    let mut batches = [1.0f32, 2.0f32];
    #[cfg(feature = "std")]
    let sched = crate::scheduler::ResidentThreadPool::new(2);
    #[cfg(not(feature = "std"))]
    let sched = crate::scheduler::InlineScheduler;
    run_solver_gang(&sched, |gang| {
        gang.for_each_color(
            &mut dynamic,
            &readonly,
            &proof_b,
            &mut batches,
            6,
            1,
            4,
            |mut slice| {
                slice.for_each_batch_b_only_io(|delta, mut b| {
                    let mut v0 = [0.0f32; 4];
                    b.visit(|i, st| v0[i] = st.vel[0]);
                    b.scatter_all_with(|i, st| st.vel[0] = v0[i] + *delta);
                });
            },
        )
    })
    .unwrap();
    assert_eq!(dynamic[0].vel[0], 11.0);
    assert_eq!(dynamic[2].vel[0], 3.0);
    assert_eq!(dynamic[4].vel[0], 6.0);
    assert_eq!(dynamic[5].vel[0], 27.0);
    for (i, st) in dynamic.iter().enumerate() {
        assert_eq!(st.pose_sentinel, 0xDEAD_BEEF_0000_0000 | (i as u64));
    }
}

#[cfg(feature = "std")]
#[test]
fn counting_system_isolates_first_thread_from_spawned_workers() {
    use std::alloc::{GlobalAlloc, Layout};

    let counter = CountingSystem::new();
    let layout = Layout::from_size_align(16, 8).unwrap();

    // First allocation claims this thread as the harness/main thread.
    // SAFETY: Valid non-zero layout allocated and immediately freed via `counter`.
    unsafe {
        let ptr = counter.alloc(layout);
        assert!(!ptr.is_null());
        let ptr = counter.realloc(ptr, layout, 32);
        assert!(!ptr.is_null());
        counter.dealloc(ptr, Layout::from_size_align(32, 8).unwrap());
    }
    assert_eq!(counter.counts(), (1, 1));

    std::thread::scope(|scope| {
        let child = scope.spawn(|| {
            // Spawned test thread sees zero prior harness allocations.
            assert_eq!(counter.counts(), (0, 0));

            // Allocations on the test thread itself are counted.
            // SAFETY: Valid non-zero layout allocated and immediately freed via `counter`.
            unsafe {
                let ptr = counter.alloc(layout);
                assert!(!ptr.is_null());
                counter.dealloc(ptr, layout);
            }
            assert_eq!(counter.counts(), (1, 0));

            // Allocations on nested worker threads are also counted.
            std::thread::scope(|inner| {
                inner.spawn(|| {
                    // SAFETY: Valid non-zero layout allocated and freed via `counter`.
                    unsafe {
                        let ptr = counter.alloc(layout);
                        assert!(!ptr.is_null());
                        let ptr = counter.realloc(ptr, layout, 32);
                        assert!(!ptr.is_null());
                        counter.dealloc(ptr, Layout::from_size_align(32, 8).unwrap());
                    }
                });
            });
            assert_eq!(counter.counts(), (2, 1));
        });

        // Concurrent allocations on the first/harness thread must not pollute the child.
        // SAFETY: Valid non-zero layout allocated and immediately freed via `counter`.
        unsafe {
            let ptr = counter.alloc(layout);
            assert!(!ptr.is_null());
            counter.dealloc(ptr, layout);
        }
        child.join().unwrap();
    });

    // Calling counts() from the first thread still reports all process allocations.
    assert_eq!(counter.counts(), (4, 2));
}
