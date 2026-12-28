//! Color-local rigid pin batches and scalar joint stages.
use super::*;
use crate::joint::{JointKind2d, ReactionPeak, rigid_pin, rigid_softness};
use baryx_core::disjoint::{
    VerifiedColorPairs, for_each_dense_chunk, for_each_dense_pair,
    run_verified_color_stage_with_grain,
};
const PIN_GRAIN: usize = 128;

#[derive(Clone, Debug, Default)]
pub(super) struct PinStorage {
    extra_iterations: usize,
    overflow_iterations: [usize; 2],
    batches: Vec<Pins>,
    reverse: Vec<usize>,
}
use baryx_core::scheduler::TaskKind;

#[derive(Clone, Debug, Default)]
pub(super) struct JointColor {
    iteration: usize,
    pins: core::ops::Range<usize>,
    scalar: Vec<PreparedJoint2d>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct JointPairs {
    scalar: Vec<([u32; 1], [u32; 1])>,
}

pub(super) struct JointProof<'a> {
    pins: VerifiedColorPairs<'a, WIDE>,
    scalar: VerifiedColorPairs<'a, 1>,
    count: usize,
}

#[derive(Clone, Copy)]
pub(super) enum Pass {
    Warm,
    Push,
    Relax,
}

#[derive(Clone, Copy)]
pub(super) struct JointStage<'a> {
    pub scheduler: &'a dyn TaskScheduler,
    pub cutoff: usize,
    pub simd: SimdLevel,
    pub h: f32,
    pub warm_scale: f32,
}

impl JointStage<'_> {
    pub(super) fn prepare_data(
        self,
        graph: &ConstraintGraph,
        pin_pairs: &mut Vec<([u32; WIDE], [u32; WIDE])>,
        pairs: &mut [JointPairs; OVERFLOW_COLOR_INDEX],
        scratch: &mut ScratchSolver2d,
        bodies: &[BodyData2d],
        joints: &[JointRecord2d],
    ) -> Result<(), PhysicsError> {
        // The graph guarantees disjoint owners within each color. Run the
        // two partitions in sequence, each with its own checked batch view.
        scratch.overflow_joints.clear();
        let encoded = &scratch.body_to_encoded;
        let prepare_scalar = |ji: u32| {
            let record = &joints[ji as usize];
            let a = record.desc.body_a.index as usize;
            let b = record.desc.body_b.index as usize;
            PreparedJoint2d::prepare(
                ji,
                record,
                &bodies[a],
                &bodies[b],
                encoded[a],
                encoded[b],
                self.h,
                super::prepare::impulse_scale(self.h, record.last_h, self.warm_scale),
            )
        };
        scratch.overflow_joints.extend(
            graph
                .color(OVERFLOW_COLOR_INDEX)
                .joints
                .iter()
                .copied()
                .map(prepare_scalar),
        );
        let pins = &mut scratch.pins;
        if !scratch.reuse_joint_graph {
            pins.reverse.clear();
            pins.reverse.resize(joints.len(), usize::MAX);
        }
        let mut start = 0;
        for (c, (color, pair)) in scratch
            .joint_colors
            .iter_mut()
            .zip(pairs.iter_mut())
            .enumerate()
        {
            let indices = &graph.color(c).joints;
            // Retain the partition only alongside a reused graph. A parameter
            // edit can switch pin and scalar paths even with the same endpoints.
            if !scratch.reuse_joint_graph {
                color.scalar.clear();
                pair.scalar.clear();
                let mut count = 0;
                for &ji in indices {
                    let joint = &joints[ji as usize];
                    // The wide pin kernel assumes isotropic translation. Use the full
                    // diagonal anchor matrix for a locked endpoint on every ISA.
                    if rigid_pin(joint)
                        && [joint.desc.body_a, joint.desc.body_b]
                            .iter()
                            .all(|id| bodies[id.index as usize].linear_locks.0 == 0)
                    {
                        let batch = start + count / WIDE;
                        let lane = count % WIDE;
                        if pins.batches.len() == batch {
                            pins.batches.push(Pins::default());
                        }
                        pins.batches[batch].index[lane] = ji;
                        pins.batches[batch].len = lane + 1;
                        pins.reverse[ji as usize] = batch * WIDE + lane;
                        count += 1;
                    } else {
                        let joint = prepare_scalar(ji);
                        pair.scalar.push(([joint.encoded_a], [joint.encoded_b]));
                        color.scalar.push(joint);
                    }
                }
                color.pins = start..start + count.div_ceil(WIDE);
            } else {
                for joint in &mut color.scalar {
                    *joint = prepare_scalar(joint.joint_index);
                }
            }
            start = color.pins.end;
        }
        // One prepare dispatch across all colors. Each color still gets its own proof.
        pins.batches.truncate(start);
        pin_pairs.resize(
            start,
            ([STATIC_DUMMY_ENCODED; WIDE], [STATIC_DUMMY_ENCODED; WIDE]),
        );
        let chunk = if start * WIDE < self.cutoff {
            start.max(1)
        } else {
            PIN_GRAIN / WIDE
        };
        for_each_dense_pair(
            &mut pins.batches,
            pin_pairs,
            chunk,
            TaskKind::SolverGang,
            self.scheduler,
            |_, pins, pairs| {
                for (pin, pair) in pins.iter_mut().zip(pairs) {
                    if pin.len < WIDE {
                        pair.0[pin.len..].fill(STATIC_DUMMY_ENCODED);
                        pair.1[pin.len..].fill(STATIC_DUMMY_ENCODED);
                    }
                    pin.h = self.h;
                    pin.track = false;
                    for i in 0..pin.len {
                        let record = &joints[pin.index[i] as usize];
                        let a = record.desc.body_a.index as usize;
                        let b = record.desc.body_b.index as usize;
                        pair.0[i] = encoded[a];
                        pair.1[i] = encoded[b];
                        pin.pack(
                            i,
                            record,
                            &bodies[a],
                            &bodies[b],
                            super::prepare::impulse_scale(self.h, record.last_h, self.warm_scale),
                        );
                    }
                }
            },
        )?;
        Ok(())
    }

    pub(super) fn verify_proofs<'a>(
        graph: &ConstraintGraph,
        pin_pairs: &'a [([u32; WIDE], [u32; WIDE])],
        pairs: &'a [JointPairs; OVERFLOW_COLOR_INDEX],
        scratch: &mut ScratchSolver2d,
    ) -> Result<[Option<JointProof<'a>>; OVERFLOW_COLOR_INDEX], PhysicsError> {
        let mut proofs = core::array::from_fn(|_| None);
        let dynamic = scratch.awake_states.len();
        let readonly = scratch.readonly_states.len();
        for (c, pair) in pairs.iter().enumerate() {
            let count = graph.color(c).joints.len();
            if count > 0 {
                proofs[c] = Some(JointProof {
                    pins: scratch.verifier.verify_into_batch_view(
                        dynamic,
                        readonly,
                        &pin_pairs[scratch.joint_colors[c].pins.clone()],
                    )?,
                    scalar: scratch.verifier.verify_into_batch_view(
                        dynamic,
                        readonly,
                        &pair.scalar,
                    )?,
                    count: count - pair.scalar.len(),
                });
            }
        }
        Ok(proofs)
    }

    #[cfg(test)]
    pub(super) fn prepare<'a>(
        self,
        graph: &ConstraintGraph,
        pin_pairs: &'a mut Vec<([u32; WIDE], [u32; WIDE])>,
        pairs: &'a mut [JointPairs; OVERFLOW_COLOR_INDEX],
        scratch: &mut ScratchSolver2d,
        bodies: &[BodyData2d],
        joints: &[JointRecord2d],
    ) -> Result<[Option<JointProof<'a>>; OVERFLOW_COLOR_INDEX], PhysicsError> {
        self.prepare_data(graph, pin_pairs, pairs, scratch, bodies, joints)?;
        Self::verify_proofs(graph, pin_pairs, pairs, scratch)
    }

    pub(super) fn run(
        self,
        scratch: &mut ScratchSolver2d,
        c: usize,
        proof: &JointProof<'_>,
        pass: Pass,
    ) -> Result<(), PhysicsError> {
        let color = &mut scratch.joint_colors[c];
        let record_peak = pass.final_iteration(&mut color.iteration, scratch.pins.extra_iterations);
        if !color.pins.is_empty() {
            let soft = rigid_softness(self.h);
            run_verified_color_stage_with_grain(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                &proof.pins,
                &mut scratch.pins.batches[color.pins.clone()],
                proof.count,
                &ColorScheduler(self.scheduler, proof.count),
                self.cutoff,
                PIN_GRAIN,
                |slice| match pass {
                    Pass::Warm => dispatch_simd(
                        self.simd,
                        PinKernel::<true, false> {
                            slice,
                            soft,
                            record_peak,
                        },
                    ),
                    Pass::Push => dispatch_simd(
                        self.simd,
                        PinKernel::<false, true> {
                            slice,
                            soft,
                            record_peak,
                        },
                    ),
                    Pass::Relax => dispatch_simd(
                        self.simd,
                        PinKernel::<false, false> {
                            slice,
                            soft,
                            record_peak,
                        },
                    ),
                },
            )?;
        }
        let count = color.scalar.len();
        if count != 0 {
            run_verified_color_stage(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                &proof.scalar,
                &mut color.scalar,
                count,
                self.scheduler,
                self.cutoff,
                |mut slice| {
                    slice.for_each_batch(|joint, a, b| {
                        pass.apply(joint, &mut a[0], &mut b[0], self.h, record_peak)
                    });
                },
            )?;
        }
        Ok(())
    }
    pub(super) fn overflow(self, scratch: &mut ScratchSolver2d, pass: Pass) {
        let record_peak = pass.final_iteration(
            &mut scratch.pins.overflow_iterations[0],
            scratch.pins.extra_iterations,
        );
        for joint in &mut scratch.overflow_joints {
            let mut a = read_scalar_state(
                joint.encoded_a,
                &scratch.awake_states,
                &scratch.readonly_states,
            );
            let mut b = read_scalar_state(
                joint.encoded_b,
                &scratch.awake_states,
                &scratch.readonly_states,
            );
            pass.apply(joint, &mut a, &mut b, self.h, record_peak);
            write_scalar_state(joint.encoded_a, a, &mut scratch.awake_states);
            write_scalar_state(joint.encoded_b, b, &mut scratch.awake_states);
        }
    }
    pub(super) fn overflow_filtered(self, scratch: &mut ScratchSolver2d, pass: Pass, ground: bool) {
        let record_peak = pass.final_iteration(
            &mut scratch.pins.overflow_iterations[ground as usize],
            scratch.pins.extra_iterations,
        );
        for joint in &mut scratch.overflow_joints {
            let is_ground =
                !is_dynamic_state(joint.encoded_a) || !is_dynamic_state(joint.encoded_b);
            if is_ground != ground {
                continue;
            }
            let mut a = read_scalar_state(
                joint.encoded_a,
                &scratch.awake_states,
                &scratch.readonly_states,
            );
            let mut b = read_scalar_state(
                joint.encoded_b,
                &scratch.awake_states,
                &scratch.readonly_states,
            );
            pass.apply(joint, &mut a, &mut b, self.h, record_peak);
            write_scalar_state(joint.encoded_a, a, &mut scratch.awake_states);
            write_scalar_state(joint.encoded_b, b, &mut scratch.awake_states);
        }
    }
}

impl Pass {
    // Each color and each overflow partition is visited exactly once per
    // iteration. Push and Relax both run 1 + extra iterations per substep.
    fn final_iteration(self, iteration: &mut usize, extra: usize) -> bool {
        if matches!(self, Self::Warm) {
            return false;
        }
        let last = *iteration == extra;
        *iteration = if last { 0 } else { *iteration + 1 };
        last
    }
    fn apply(
        self,
        joint: &mut PreparedJoint2d,
        a: &mut BodyState2d,
        b: &mut BodyState2d,
        h: f32,
        record_peak: bool,
    ) {
        match self {
            Self::Warm => joint.warm_start(a, b),
            Self::Push => joint.solve(a, b, h, true),
            Self::Relax => joint.solve(a, b, h, false),
        }
        if joint.peak.enabled && record_peak {
            let has_spring = joint.spring.is_some_and(|sp| sp.hertz > 0.0);
            let drive = if has_spring {
                joint.motor_impulse + joint.limit_impulse + joint.spring_impulse
            } else {
                joint.motor_impulse + joint.limit_impulse
            };
            let (p, t) = match joint.kind {
                JointKind2d::Prismatic { .. } => (
                    Vec2::new(joint.linear_impulse.x, drive),
                    joint.angular_impulse,
                ),
                JointKind2d::Revolute { .. } => (joint.linear_impulse, drive),
                JointKind2d::Distance { .. } => (
                    if has_spring {
                        Vec2::new(joint.linear_impulse.x + joint.spring_impulse, 0.0)
                    } else {
                        joint.linear_impulse
                    },
                    joint.angular_impulse,
                ),
                JointKind2d::Wheel { .. } => (
                    Vec2::new(
                        joint.linear_impulse.x,
                        joint.linear_impulse.y + joint.limit_impulse,
                    ),
                    joint.motor_impulse,
                ),
                JointKind2d::Filter => (Vec2::ZERO, 0.0),
                _ => (joint.linear_impulse, joint.angular_impulse),
            };
            joint.peak.record(p, t, h);
        }
    }
}

impl ScratchSolver2d {
    pub(crate) fn reset_reaction_iterations(&mut self, extra: usize) {
        self.pins.extra_iterations = extra;
        self.pins.overflow_iterations = [0; 2];
        for color in &mut self.joint_colors {
            color.iteration = 0;
        }
    }
    pub(crate) fn visit_reactions(&self, mut f: impl FnMut(u32, ReactionPeak)) {
        for pin in &self.pins.batches {
            if pin.track {
                for i in 0..pin.len {
                    if pin.peak[i].enabled {
                        f(pin.index[i], pin.peak[i]);
                    }
                }
            }
        }
        for j in self
            .joint_colors
            .iter()
            .flat_map(|c| &c.scalar)
            .chain(&self.overflow_joints)
        {
            if j.peak.enabled {
                f(j.joint_index, j.peak);
            }
        }
    }
}
impl PinStorage {
    pub(super) fn clear_impulses(&mut self) {
        for pin in &mut self.batches {
            pin.px = [0.; WIDE];
            pin.py = [0.; WIDE];
        }
    }
    pub(super) fn store(
        &self,
        joints: &mut [JointRecord2d],
        scheduler: &dyn TaskScheduler,
    ) -> Result<(), PhysicsError> {
        if self.batches.is_empty() {
            return Ok(());
        }
        if self.batches.len() * WIDE < 1024 || scheduler.worker_count() == 1 {
            for pin in &self.batches {
                for i in 0..pin.len {
                    joints[pin.index[i] as usize].linear_impulse =
                        Vec2::new(pin.px[i], pin.py[i]).flush_subnormal();
                }
            }
            return Ok(());
        }
        for_each_dense_chunk(
            joints,
            256,
            TaskKind::SolverGang,
            scheduler,
            |base, records| {
                for (joint, &index) in records.iter_mut().zip(&self.reverse[base..]) {
                    if index != usize::MAX {
                        let pin = &self.batches[index / WIDE];
                        let i = index % WIDE;
                        joint.linear_impulse = Vec2::new(pin.px[i], pin.py[i]).flush_subnormal();
                    }
                }
            },
        )
    }
}
impl JointColor {
    pub(super) fn clear_impulses(&mut self) {
        for joint in &mut self.scalar {
            joint.clear_substep_impulses();
        }
    }
    pub(super) fn store(&self, joints: &mut [JointRecord2d]) {
        for joint in &self.scalar {
            joint.store_into(&mut joints[joint.joint_index as usize]);
        }
    }
}

type Column = [f32; WIDE];
#[derive(Clone, Debug, Default)]
struct Pins {
    ma: Column,
    mb: Column,
    ia: Column,
    ib: Column,
    ax: Column,
    ay: Column,
    bx: Column,
    by: Column,
    dx: Column,
    dy: Column,
    px: Column,
    py: Column,
    peak: [ReactionPeak; WIDE],
    h: f32,
    track: bool,
    index: [u32; WIDE],
    len: usize,
}
impl Pins {
    #[inline]
    fn pack(
        &mut self,
        i: usize,
        record: &JointRecord2d,
        a: &BodyData2d,
        b: &BodyData2d,
        warm: f32,
    ) {
        let JointKind2d::Revolute {
            local_anchor_a,
            local_anchor_b,
            ..
        } = record.desc.kind
        else {
            return;
        };
        let ra = a.transform.q.rotate(local_anchor_a - a.local_center);
        let rb = b.transform.q.rotate(local_anchor_b - b.local_center);
        let d = b.world_center - a.world_center;
        let p = record.linear_impulse
            * if a.teleported || b.teleported {
                0.
            } else {
                warm
            };
        self.peak[i] = ReactionPeak::new(&record.desc);
        self.track |= self.peak[i].enabled;
        self.ma[i] = a.inv_mass;
        self.mb[i] = b.inv_mass;
        self.ia[i] = a.inv_inertia;
        self.ib[i] = b.inv_inertia;
        self.ax[i] = ra.x;
        self.ay[i] = ra.y;
        self.bx[i] = rb.x;
        self.by[i] = rb.y;
        self.dx[i] = d.x;
        self.dy[i] = d.y;
        self.px[i] = p.x;
        self.py[i] = p.y;
    }
}

struct PinKernel<'a, const WARM: bool, const PUSH: bool> {
    record_peak: bool,
    slice: DisjointColorSlice<'a, BodyState2d, Pins, WIDE>,
    soft: Softness,
}
impl<const WARM: bool, const PUSH: bool> SimdDispatch for PinKernel<'_, WARM, PUSH> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let soft = self.soft;
        let zero = s.splat_f32(0.0);
        let one = s.splat_f32(1.0);
        let det_tol = s.splat_f32(1.0e-5);
        self.slice.for_each_batch(
            #[inline(always)]
            |pin, sa, sb| {
                let mut a = unpack_states_8(sa);
                let mut b = unpack_states_8(sb);
                let mut off = 0;
                while off < WIDE {
                    let load = |v: &Column| s.load_f32s(&v[off..]);
                    let (ax0, ay0, bx0, by0) =
                        (load(&pin.ax), load(&pin.ay), load(&pin.bx), load(&pin.by));
                    let (ca, sa_r, cb, sb_r) =
                        (load(&a.drc), load(&a.drs), load(&b.drc), load(&b.drs));
                    let ax = s.sub(s.mul(ca, ax0), s.mul(sa_r, ay0));
                    let ay = s.add(s.mul(sa_r, ax0), s.mul(ca, ay0));
                    let bx = s.sub(s.mul(cb, bx0), s.mul(sb_r, by0));
                    let by = s.add(s.mul(sb_r, bx0), s.mul(cb, by0));
                    let (vx, vy, w) = (load(&a.vx), load(&a.vy), load(&a.w));
                    let (ux, uy, z) = (load(&b.vx), load(&b.vy), load(&b.w));
                    let (ma, mb) = (load(&pin.ma), load(&pin.mb));
                    let (ia, ib) = (load(&pin.ia), load(&pin.ib));
                    let (old_x, old_y) = (load(&pin.px), load(&pin.py));
                    let (px, py, ta, tb) = if WARM {
                        let ta = s.add(s.sub(s.mul(ax, old_y), s.mul(ay, old_x)), zero);
                        let tb = s.add(s.sub(s.mul(bx, old_y), s.mul(by, old_x)), zero);
                        (old_x, old_y, ta, tb)
                    } else {
                        let mut x = s.sub(
                            s.add(ux, s.mul(s.neg(z), by)),
                            s.add(vx, s.mul(s.neg(w), ay)),
                        );
                        let mut y = s.sub(s.add(uy, s.mul(z, bx)), s.add(vy, s.mul(w, ax)));

                        if PUSH {
                            let dx = s.add(load(&pin.dx), s.sub(load(&b.dpx), load(&a.dpx)));
                            let dy = s.add(load(&pin.dy), s.sub(load(&b.dpy), load(&a.dpy)));
                            let cx = s.sub(s.add(dx, bx), ax);
                            let cy = s.sub(s.add(dy, by), ay);
                            let ms = s.splat_f32(soft.mass_scale);
                            let rate = s.splat_f32(soft.mass_scale * soft.bias_rate);
                            x = s.add(s.mul(x, ms), s.mul(cx, rate));
                            y = s.add(s.mul(y, ms), s.mul(cy, rate));
                        } else {
                            x = s.add(x, zero);
                            y = s.add(y, zero);
                        }
                        let m = s.add(ma, mb);
                        let kxx =
                            s.add(s.add(m, s.mul(s.mul(ay, ay), ia)), s.mul(s.mul(by, by), ib));
                        let kxy = s.sub(s.mul(s.neg(s.mul(ax, ay)), ia), s.mul(s.mul(bx, by), ib));
                        let kyy =
                            s.add(s.add(m, s.mul(s.mul(ax, ax), ia)), s.mul(s.mul(bx, bx), ib));
                        let finite = s.mask_and(
                            s.is_finite(kxy),
                            s.mask_and(s.is_finite(kxx), s.is_finite(kyy)),
                        );
                        let kxx = s.select(finite, kxx, zero);
                        let kxy = s.select(finite, kxy, zero);
                        let kyy = s.select(finite, kyy, zero);
                        let scale = s.max(kxx, kyy);
                        let pos = s.cmp_gt(scale, zero);
                        let inv_s = s.select(pos, s.div(one, s.select(pos, scale, one)), zero);
                        let exx = s.mul(kxx, inv_s);
                        let exy = s.mul(kxy, inv_s);
                        let eyy = s.mul(kyy, inv_s);
                        let det = s.sub(s.mul(exx, eyy), s.mul(exy, exy));
                        let fast =
                            s.mask_and(pos, s.mask_and(s.cmp_gt(det, det_tol), s.is_finite(det)));
                        let inv_det = s.select(fast, s.div(inv_s, s.select(fast, det, one)), zero);
                        let mxx = s.mul(eyy, inv_det);
                        let mxy = s.mul(s.neg(exy), inv_det);
                        let myy = s.mul(exx, inv_det);
                        let decay = if PUSH { soft.impulse_scale } else { 0. };
                        let is = s.splat_f32(decay);
                        let mut px =
                            s.sub(s.neg(s.add(s.mul(mxx, x), s.mul(mxy, y))), s.mul(old_x, is));
                        let mut py =
                            s.sub(s.neg(s.add(s.mul(mxy, x), s.mul(myy, y))), s.mul(old_y, is));
                        let mut ta = s.sub(s.mul(ax, py), s.mul(ay, px));
                        let mut tb = s.sub(s.mul(bx, py), s.mul(by, px));
                        let fallback =
                            s.mask_and(s.mask_not(fast), s.mask_or(pos, s.mask_not(finite)));
                        if s.any_true(fallback) {
                            let lanes = |values| {
                                let mut out = [0.; WIDE];
                                s.store_f32s(values, &mut out[..S::LANES]);
                                out
                            };
                            let [ax, ay, bx, by, x, y, fb] =
                                [ax, ay, bx, by, x, y, s.select(fallback, one, zero)].map(lanes);
                            let [mut xs, mut ys, mut tas, mut tbs] = [px, py, ta, tb].map(lanes);
                            for lane in 0..S::LANES {
                                if fb[lane] > 0. {
                                    let i = off + lane;
                                    let (p, a, b) = crate::joint::anchor_impulse_f64(
                                        Vec2::splat(pin.ma[i] + pin.mb[i]),
                                        pin.ia[i],
                                        pin.ib[i],
                                        Vec2::new(ax[lane], ay[lane]),
                                        Vec2::new(bx[lane], by[lane]),
                                        Vec2::new(x[lane], y[lane]),
                                        Vec2::new(pin.px[i], pin.py[i]) * decay,
                                    );
                                    xs[lane] = p.x;
                                    ys[lane] = p.y;
                                    tas[lane] = a;
                                    tbs[lane] = b;
                                }
                            }
                            [px, py, ta, tb] =
                                [xs, ys, tas, tbs].map(|v| s.load_f32s(&v[..S::LANES]));
                        }
                        s.store_f32s(s.add(old_x, px), &mut pin.px[off..]);
                        s.store_f32s(s.add(old_y, py), &mut pin.py[off..]);
                        (px, py, ta, tb)
                    };
                    s.store_f32s(s.sub(vx, s.mul(px, ma)), &mut a.vx[off..]);
                    s.store_f32s(s.sub(vy, s.mul(py, ma)), &mut a.vy[off..]);
                    s.store_f32s(s.sub(w, s.mul(ia, ta)), &mut a.w[off..]);
                    s.store_f32s(s.add(ux, s.mul(px, mb)), &mut b.vx[off..]);
                    s.store_f32s(s.add(uy, s.mul(py, mb)), &mut b.vy[off..]);
                    s.store_f32s(s.add(z, s.mul(ib, tb)), &mut b.w[off..]);
                    off += S::LANES;
                }
                if self.record_peak && pin.track {
                    for i in 0..pin.len {
                        if pin.peak[i].enabled {
                            pin.peak[i].record(Vec2::new(pin.px[i], pin.py[i]), 0., pin.h);
                        }
                    }
                }
                pack_velocities_8(sa, &a.vx, &a.vy, &a.w);
                pack_velocities_8(sb, &b.vx, &b.vy, &b.w);
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::JointDesc2d;
    use baryx_core::{disjoint::encode_dynamic_state, scheduler::InlineScheduler};
    use baryx_foundation::{id::BodyId, simd::SimdMode};

    #[test]
    fn pin_kernel_matches_serial_overflow_after_every_pass() {
        let mut graph = ConstraintGraph::new();
        graph.clear_for_awake_set(22);
        let mut scratch = ScratchSolver2d::default();
        scratch.readonly_states.push(BodyState2d::default());
        let mut bodies = Vec::new();
        let mut records = Vec::new();
        for i in 0..22 {
            let f = i as f32 + 1.;
            let mut body = BodyData2d {
                inv_mass: 1. / f,
                inv_inertia: 0.15 * f,
                world_center: Vec2::new(f, -f * 0.3),
                local_center: Vec2::new(-0.02 * f, 0.05),
                teleported: i == 3,
                ..Default::default()
            };
            body.transform.q = Rot2::from_radians(f * 0.32);
            bodies.push(body);
            scratch.body_to_encoded.push(encode_dynamic_state(i));
            scratch.awake_states.push(BodyState2d {
                lin_vel: Vec2::new(1.5, -0.03 * f),
                ang_vel: 0.21 * f,
                delta_pos: Vec2::new(0.01 * f, 0.04),
                delta_rot: Rot2::from_radians(-0.03 * f),
                ..Default::default()
            });
            if i % 2 == 1 {
                records.push(JointRecord2d {
                    desc: JointDesc2d::revolute(
                        BodyId::from_raw(i - 1, 1),
                        BodyId::from_raw(i, 1),
                        Vec2::new(0.5, 0.12),
                        Vec2::new(-0.43, 0.21),
                    )
                    .into(),
                    linear_impulse: Vec2::new(f * 0.02, -0.3),
                    alive: true,
                    ..Default::default()
                });
                assert_eq!(graph.try_add_joint(i / 2, &[i - 1, i]).unwrap(), 0);
            }
        }
        // Include one rounded-singular lane and one whose squared arm overflows.
        for (i, arm) in [(0, Vec2::new(12000., 16000.)), (8, Vec2::splat(2e19))] {
            let a = 2 * i;
            bodies[a].transform.q = Rot2::IDENTITY;
            bodies[a].local_center = Vec2::ZERO;
            bodies[a + 1].world_center = bodies[a].world_center + arm;
            scratch.awake_states[a] = BodyState2d::default();
            scratch.awake_states[a + 1] = BodyState2d {
                lin_vel: Vec2::X,
                ..Default::default()
            };
            records[i].linear_impulse = Vec2::ZERO;
            if let JointKind2d::Revolute { local_anchor_a, .. } = &mut records[i].desc.kind {
                *local_anchor_a = arm;
            }
        }
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            let stage = JointStage {
                scheduler: &InlineScheduler,
                simd: SimdLevel::resolve(mode),
                h: 1. / 240.,
                warm_scale: 1.,
                cutoff: 1,
            };
            let mut wide = scratch.clone();
            let mut serial = scratch.clone();
            let mut pin_pairs = Vec::new();
            let mut pairs = Default::default();
            let proofs = stage
                .prepare(
                    &graph,
                    &mut pin_pairs,
                    &mut pairs,
                    &mut wide,
                    &bodies,
                    &records,
                )
                .unwrap();
            for (i, r) in records.iter().enumerate() {
                let a = 2 * i;
                serial.overflow_joints.push(PreparedJoint2d::prepare(
                    i as u32,
                    r,
                    &bodies[a],
                    &bodies[a + 1],
                    serial.body_to_encoded[a],
                    serial.body_to_encoded[a + 1],
                    stage.h,
                    1.,
                ));
            }
            for pass in [Pass::Warm, Pass::Push, Pass::Relax] {
                stage
                    .run(&mut wide, 0, proofs[0].as_ref().unwrap(), pass)
                    .unwrap();
                stage.overflow(&mut serial, pass);
                assert!(
                    wide.awake_states
                        .iter()
                        .all(|st| st.lin_vel.is_finite() && st.ang_vel.is_finite())
                );
                let bits =
                    |s: &BodyState2d| [s.lin_vel.x, s.lin_vel.y, s.ang_vel].map(f32::to_bits);
                assert!(
                    wide.awake_states
                        .iter()
                        .map(bits)
                        .eq(serial.awake_states.iter().map(bits))
                );
                for (i, ref_joint) in serial.overflow_joints.iter().enumerate() {
                    let p = &wide.pins.batches[i / WIDE];
                    let impulse = ref_joint.linear_impulse;
                    assert_eq!(
                        [p.px[i % WIDE], p.py[i % WIDE]].map(f32::to_bits),
                        [impulse.x, impulse.y].map(f32::to_bits)
                    );
                }
            }
        }
    }
}
