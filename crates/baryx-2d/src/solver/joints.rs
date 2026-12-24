//! Color-local rigid pin batches and scalar joint stages.
use super::*;
use crate::joint::{JointKind2d, anchor_mass, rigid_pin, rigid_softness};
use baryx_core::disjoint::{VerifiedColorPairs, for_each_dense_pair};
use baryx_core::scheduler::TaskKind;

#[derive(Clone, Debug, Default)]
pub(super) struct JointColor {
    pins: Vec<Pins>,
    scalar: Vec<PreparedJoint2d>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct JointPairs {
    pins: Vec<([u32; WIDE], [u32; WIDE])>,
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
    pub(super) fn prepare<'a>(
        self,
        graph: &ConstraintGraph,
        pairs: &'a mut [JointPairs; OVERFLOW_COLOR_INDEX],
        scratch: &mut ScratchSolver2d,
        bodies: &[BodyData2d],
        joints: &[JointRecord2d],
    ) -> Result<[Option<JointProof<'a>>; OVERFLOW_COLOR_INDEX], PhysicsError> {
        // The graph guarantees disjoint owners within each color. Run the
        // two partitions in sequence, each with its own checked batch view.
        let mut proofs = core::array::from_fn(|_| None);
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
                self.warm_scale,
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
                    if rigid_pin(&joints[ji as usize].desc) {
                        let batch = count / WIDE;
                        let lane = count % WIDE;
                        if color.pins.len() == batch {
                            color.pins.push(Pins::default());
                        }
                        color.pins[batch].index[lane] = ji;
                        color.pins[batch].len = lane + 1;
                        count += 1;
                    } else {
                        let joint = prepare_scalar(ji);
                        pair.scalar.push(([joint.encoded_a], [joint.encoded_b]));
                        color.scalar.push(joint);
                    }
                }
                color.pins.truncate(count.div_ceil(WIDE));
                pair.pins.resize(
                    color.pins.len(),
                    ([STATIC_DUMMY_ENCODED; WIDE], [STATIC_DUMMY_ENCODED; WIDE]),
                );
            } else {
                for joint in &mut color.scalar {
                    *joint = prepare_scalar(joint.joint_index);
                }
            }
            if color.pins.is_empty() {
                continue;
            }
            let chunk = if indices.len() < self.cutoff {
                color.pins.len()
            } else {
                128 / WIDE
            };
            for_each_dense_pair(
                &mut color.pins,
                &mut pair.pins,
                chunk,
                TaskKind::SolverGang,
                self.scheduler,
                |_, pins, pairs| {
                    for (pin, pair) in pins.iter_mut().zip(pairs) {
                        if pin.len < WIDE {
                            pair.0[pin.len..].fill(STATIC_DUMMY_ENCODED);
                            pair.1[pin.len..].fill(STATIC_DUMMY_ENCODED);
                        }
                        for i in 0..pin.len {
                            let record = &joints[pin.index[i] as usize];
                            let a = record.desc.body_a.index as usize;
                            let b = record.desc.body_b.index as usize;
                            pair.0[i] = encoded[a];
                            pair.1[i] = encoded[b];
                            pin.pack(i, record, &bodies[a], &bodies[b], self.warm_scale);
                        }
                    }
                },
            )?;
        }
        let dynamic = scratch.awake_states.len();
        let readonly = scratch.readonly_states.len();
        for (c, pair) in pairs.iter().enumerate() {
            let count = graph.color(c).joints.len();
            if count > 0 {
                proofs[c] = Some(JointProof {
                    pins: scratch
                        .verifier
                        .verify_into_batch_view(dynamic, readonly, &pair.pins)?,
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

    pub(super) fn run(
        self,
        scratch: &mut ScratchSolver2d,
        c: usize,
        proof: &JointProof<'_>,
        pass: Pass,
    ) -> Result<(), PhysicsError> {
        let color = &mut scratch.joint_colors[c];
        if !color.pins.is_empty() {
            let soft = rigid_softness(self.h);
            run_verified_color_stage(
                &mut scratch.awake_states,
                &scratch.readonly_states,
                &proof.pins,
                &mut color.pins,
                proof.count,
                &ColorScheduler(self.scheduler, proof.count),
                self.cutoff,
                |slice| match pass {
                    Pass::Warm => {
                        dispatch_simd(self.simd, PinKernel::<true, false> { slice, soft })
                    }
                    Pass::Push => {
                        dispatch_simd(self.simd, PinKernel::<false, true> { slice, soft })
                    }
                    Pass::Relax => {
                        dispatch_simd(self.simd, PinKernel::<false, false> { slice, soft })
                    }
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
                        pass.apply(joint, &mut a[0], &mut b[0], self.h)
                    });
                },
            )?;
        }
        Ok(())
    }
    pub(super) fn overflow(self, scratch: &mut ScratchSolver2d, pass: Pass) {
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
            pass.apply(joint, &mut a, &mut b, self.h);
            write_scalar_state(joint.encoded_a, a, &mut scratch.awake_states);
            write_scalar_state(joint.encoded_b, b, &mut scratch.awake_states);
        }
    }
}

impl Pass {
    fn apply(self, joint: &mut PreparedJoint2d, a: &mut BodyState2d, b: &mut BodyState2d, h: f32) {
        match self {
            Self::Warm => joint.warm_start(a, b),
            Self::Push => joint.solve(a, b, h, true),
            Self::Relax => joint.solve(a, b, h, false),
        }
    }
}

impl JointColor {
    pub(super) fn clear_impulses(&mut self) {
        for pin in &mut self.pins {
            pin.px = [0.; WIDE];
            pin.py = [0.; WIDE];
        }
        for joint in &mut self.scalar {
            joint.clear_substep_impulses();
        }
    }
    pub(super) fn store(&self, joints: &mut [JointRecord2d]) {
        for pin in &self.pins {
            for i in 0..pin.len {
                joints[pin.index[i] as usize].linear_impulse =
                    Vec2::new(pin.px[i], pin.py[i]).flush_subnormal();
            }
        }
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
    xx: Column,
    xy: Column,
    yy: Column,
    dx: Column,
    dy: Column,
    px: Column,
    py: Column,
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
        let k = anchor_mass(
            a.inv_mass + b.inv_mass,
            a.inv_inertia,
            b.inv_inertia,
            ra,
            rb,
        );
        let d = b.world_center - a.world_center;
        let p = record.linear_impulse
            * if a.teleported || b.teleported {
                0.
            } else {
                warm
            };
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
        self.xx[i] = k.xx;
        self.xy[i] = k.xy;
        self.yy[i] = k.yy;
        self.px[i] = p.x;
        self.py[i] = p.y;
    }
}

struct PinKernel<'a, const WARM: bool, const PUSH: bool> {
    slice: DisjointColorSlice<'a, BodyState2d, Pins, WIDE>,
    soft: Softness,
}
impl<const WARM: bool, const PUSH: bool> SimdDispatch for PinKernel<'_, WARM, PUSH> {
    type Output = ();
    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let soft = self.soft;
        self.slice.for_each_batch(
            #[inline(always)]
            |pin, sa, sb| {
                let mut a = unpack_states_8(sa);
                let mut b = unpack_states_8(sb);
                let mut off = 0;
                while off < WIDE {
                    let load = |v: &Column| s.load_f32s(&v[off..]);
                    let (ax, ay, bx, by) =
                        (load(&pin.ax), load(&pin.ay), load(&pin.bx), load(&pin.by));
                    let (vx, vy, w) = (load(&a.vx), load(&a.vy), load(&a.w));
                    let (ux, uy, z) = (load(&b.vx), load(&b.vy), load(&b.w));
                    let (old_x, old_y) = (load(&pin.px), load(&pin.py));
                    let (px, py) = if WARM {
                        (old_x, old_y)
                    } else {
                        let mut x = s.sub(
                            s.add(ux, s.mul(s.neg(z), by)),
                            s.add(vx, s.mul(s.neg(w), ay)),
                        );
                        let mut y = s.sub(s.add(uy, s.mul(z, bx)), s.add(vy, s.mul(w, ax)));

                        if PUSH {
                            let (ca, sa, cb, sb) =
                                (load(&a.drc), load(&a.drs), load(&b.drc), load(&b.drs));
                            let dx = s.add(load(&pin.dx), s.sub(load(&b.dpx), load(&a.dpx)));
                            let dy = s.add(load(&pin.dy), s.sub(load(&b.dpy), load(&a.dpy)));
                            let cx = s.sub(
                                s.add(dx, s.sub(s.mul(cb, bx), s.mul(sb, by))),
                                s.sub(s.mul(ca, ax), s.mul(sa, ay)),
                            );
                            let cy = s.sub(
                                s.add(dy, s.add(s.mul(sb, bx), s.mul(cb, by))),
                                s.add(s.mul(sa, ax), s.mul(ca, ay)),
                            );
                            let ms = s.splat_f32(soft.mass_scale);
                            let rate = s.splat_f32(soft.mass_scale * soft.bias_rate);
                            x = s.add(s.mul(x, ms), s.mul(cx, rate));
                            y = s.add(s.mul(y, ms), s.mul(cy, rate));
                        } else {
                            x = s.add(x, s.splat_f32(0.));
                            y = s.add(y, s.splat_f32(0.));
                        }
                        let is = s.splat_f32(if PUSH { soft.impulse_scale } else { 0. });
                        let xy = load(&pin.xy);
                        let px = s.sub(
                            s.neg(s.add(s.mul(load(&pin.xx), x), s.mul(xy, y))),
                            s.mul(old_x, is),
                        );
                        let py = s.sub(
                            s.neg(s.add(s.mul(xy, x), s.mul(load(&pin.yy), y))),
                            s.mul(old_y, is),
                        );
                        s.store_f32s(s.add(old_x, px), &mut pin.px[off..]);
                        s.store_f32s(s.add(old_y, py), &mut pin.py[off..]);
                        (px, py)
                    };
                    let mut ta = s.sub(s.mul(ax, py), s.mul(ay, px));
                    let mut tb = s.sub(s.mul(bx, py), s.mul(by, px));
                    if WARM {
                        ta = s.add(ta, s.splat_f32(0.));
                        tb = s.add(tb, s.splat_f32(0.));
                    }
                    let (ma, mb) = (load(&pin.ma), load(&pin.mb));
                    s.store_f32s(s.sub(vx, s.mul(px, ma)), &mut a.vx[off..]);
                    s.store_f32s(s.sub(vy, s.mul(py, ma)), &mut a.vy[off..]);
                    s.store_f32s(s.sub(w, s.mul(load(&pin.ia), ta)), &mut a.w[off..]);
                    s.store_f32s(s.add(ux, s.mul(px, mb)), &mut b.vx[off..]);
                    s.store_f32s(s.add(uy, s.mul(py, mb)), &mut b.vy[off..]);
                    s.store_f32s(s.add(z, s.mul(load(&pin.ib), tb)), &mut b.w[off..]);
                    off += S::LANES;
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
                    ),
                    linear_impulse: Vec2::new(f * 0.02, -0.3),
                    alive: true,
                    ..Default::default()
                });
                assert_eq!(graph.try_add_joint(i / 2, &[i - 1, i]).unwrap(), 0);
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
            let mut pairs = Default::default();
            let proofs = stage
                .prepare(&graph, &mut pairs, &mut wide, &bodies, &records)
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
                let bits =
                    |s: &BodyState2d| [s.lin_vel.x, s.lin_vel.y, s.ang_vel].map(f32::to_bits);
                assert!(
                    wide.awake_states
                        .iter()
                        .map(bits)
                        .eq(serial.awake_states.iter().map(bits))
                );
                for (i, ref_joint) in serial.overflow_joints.iter().enumerate() {
                    let p = &wide.joint_colors[0].pins[i / WIDE];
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
