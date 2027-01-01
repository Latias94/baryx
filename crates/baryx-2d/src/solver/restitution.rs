//! Post-substep 2D restitution and impact-wave propagation kernels.

use super::contact::solve_block_lcp_2x2_scalar;
use super::*;

impl NormalBlock {
    // Solve both targets before changing either velocity. Bound each rebound
    // by its compression, including the impulse needed to arrest residual approach.
    pub(super) fn bounce(
        self,
        vn: [f32; 2],
        initial: [f32; 2],
        compression: [f32; 2],
        e: f32,
    ) -> [f32; 2] {
        let solve = |scale: f32| {
            let (x, y) = solve_block_lcp_2x2_scalar(
                self.k00,
                self.k01,
                self.k11,
                1. / self.k00,
                1. / self.k11,
                self.inv_det,
                -(vn[0] + scale * initial[0]),
                -(vn[1] + scale * initial[1]),
            );
            [x, y]
        };
        let approach = solve(0.);
        let target = solve(e);
        core::array::from_fn(|i| {
            min_f32(target[i], approach[i] + e * (compression[i] + approach[i]))
        })
    }
}

pub(super) const CONTACT_EPS: f32 = 4e-6;

#[derive(Clone, Copy)]
pub(super) struct RestitutionPass {
    pub(super) threshold: f32,
    pub(super) inv_h: f32,
    pub(super) propagate: bool,
    pub(super) unwind: bool,
}

// A closing point first spends impulse arresting approach. Only compression
// at contact funds rebound. A speculative row can brake to reach the surface
// in h, but cannot reverse velocity while the shapes are still apart.
impl RestitutionPass {
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) fn impulse<S: Simd>(
        self,
        s: S,
        vn: S::F32s,
        initial: S::F32s,
        mass: S::F32s,
        e: S::F32s,
        total: S::F32s,
        spent: S::F32s,
        sep: S::F32s,
        compression: S::F32s,
        replay: S::Mask,
    ) -> (S::F32s, S::F32s, S::F32s) {
        let zero = s.splat_f32(0.);
        let closed = s.cmp_le(sep, s.splat_f32(CONTACT_EPS));
        let compressed = s.cmp_gt(compression, zero);

        if self.unwind {
            return (
                s.select(replay, s.neg(total), zero),
                zero,
                s.select(replay, zero, compression),
            );
        }
        let (initial, compression, eligible) = if self.propagate {
            (
                s.select(replay, vn, initial),
                compression,
                s.mask_or(replay, compressed),
            )
        } else {
            (initial, s.max_zero(total), s.cmp_gt(total, zero))
        };
        let armed = s.mask_and(
            eligible,
            s.mask_and(
                s.cmp_gt(e, zero),
                s.cmp_lt(initial, s.splat_f32(-self.threshold)),
            ),
        );
        let fallback = s.mul(s.max_zero(sep), s.splat_f32(self.inv_h));
        let bias = s.select(armed, s.mul(e, initial), fallback);
        let raw = s.max_zero(s.mul(s.neg(mass), s.add(vn, bias)));
        let approach = s.min(s.max_zero(s.mul(s.neg(mass), vn)), raw);
        let next = s.add(
            compression,
            s.select(s.mask_or(closed, armed), approach, zero),
        );
        let allowance = s.max_zero(s.sub(s.mul(e, next), spent));
        let bounded = s.min(raw, s.add(approach, allowance));
        let imp = if self.propagate {
            bounded
        } else {
            s.select(armed, bounded, zero)
        };
        (imp, s.add(spent, s.max_zero(s.sub(imp, approach))), next)
    }
}

// TGS distributes a point impact throughout the island before restitution.
// Recover the pre-compression normal motion for a travelling impact so that
// successive pairs see the incoming velocity, including initially resting rows.
// Keep displacement, friction, and persistent support impulses intact.
pub(super) fn prepare_impact_wave(
    scratch: &mut ScratchSolver2d,
    bodies: &crate::world::BodyStore<impl crate::WorldPos2>,
    contacts: &[ContactRecord2d],
    joints: &[JointRecord2d],
    threshold: f32,
) -> bool {
    let roots = &mut scratch.impact_roots;
    roots.clear();
    roots.resize(bodies.len(), false);
    let pair = |index: u32| {
        let c = &contacts[index as usize];
        let a = &bodies[c.body_a.index as usize];
        let b = &bodies[c.body_b.index as usize];
        (a.inv_mass * c.mass_scale.inv_mass[0] > 0.
            && b.inv_mass * c.mass_scale.inv_mass[1] > 0.
            && c.manifold.point_count == 1)
            .then_some([a.island_root as usize, b.island_root as usize])
    };
    let mut arm = |index, e: f32, v: f32, compression: f32| {
        if e > 0.
            && v < -threshold
            && compression > 0.
            && let Some(ids) = pair(index)
        {
            for i in ids {
                if let Some(root) = roots.get_mut(i) {
                    *root = true;
                }
            }
        }
    };
    for (batch, impact) in scratch.batches.iter().zip(&scratch.impacts) {
        let p = &impact.points[0];
        for i in 0..batch.lane_count as usize {
            arm(
                scratch.cold[batch.index].indices[i],
                impact.restitution[i],
                p.rel_vel[i],
                p.compression[i],
            );
        }
    }
    // A support, joint or manifold block can already have reacted to the
    // compression. Re-solving only half of that system would double its work.
    // Keep those islands on the accumulated Poisson solve.
    if roots.contains(&true) {
        let mut constrain = |id: baryx_foundation::id::BodyId| {
            if let Some(root) = roots.get_mut(bodies[id.index as usize].island_root as usize) {
                *root = false;
            }
        };
        for c in contacts
            .iter()
            .filter(|c| !c.retired && !c.is_sensor && c.has_manifold)
        {
            if c.manifold.point_count != 1
                || bodies[c.body_a.index as usize].inv_mass * c.mass_scale.inv_mass[0] == 0.
                || bodies[c.body_b.index as usize].inv_mass * c.mass_scale.inv_mass[1] == 0.
            {
                constrain(c.body_a);
                constrain(c.body_b);
            }
        }
        for j in joints.iter().filter(|j| j.alive) {
            constrain(j.desc.body_a);
            constrain(j.desc.body_b);
        }
    }
    let replay =
        |index| pair(index).is_some_and(|ids| ids.iter().all(|&i| roots.get(i) == Some(&true)));
    for (batch, impact) in scratch.batches.iter().zip(&mut scratch.impacts) {
        for i in 0..batch.lane_count as usize {
            let pt = &batch.points[0];
            impact.replay[i] = if replay(scratch.cold[batch.index].indices[i])
                && (impact.points[0].compression[i] > 0. || pt.separation[i] <= CONTACT_EPS)
            {
                1.
            } else {
                0.
            };
        }
    }
    roots.contains(&true)
}

pub(super) struct Restitution2dKernel<'a> {
    pub(super) slice: DisjointColorSlice<'a, BodyState2d, ImpactBatch, WIDE>,
    pub(super) batches: &'a [SimdContactBatch2d],
    pub(super) pass: RestitutionPass,
}

impl SimdDispatch for Restitution2dKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(mut self, s: S) {
        let zero = s.splat_f32(0.0);

        self.slice.for_each_batch(
            #[inline(always)]
            |impact, sa, sb| {
                let batch = &self.batches[impact.index];
                let mut single = impact.restitution;
                for (i, e) in single
                    .iter_mut()
                    .enumerate()
                    .take(batch.lane_count as usize)
                {
                    if batch.single
                        || self.pass.propagate
                        || *e <= 0.
                        || batch.inv_det[i] == 0.
                        || !impact.points.iter().all(|p| {
                            p.rel_vel[i] < -self.pass.threshold && p.total_normal_impulse[i] > 0.
                        })
                    {
                        continue;
                    }
                    let n = Vec2::new(batch.normal_x[i], batch.normal_y[i]);
                    let ra = batch
                        .points
                        .each_ref()
                        .map(|p| Vec2::new(p.r_ax[i], p.r_ay[i]).perp_dot(n));
                    let rb = batch
                        .points
                        .each_ref()
                        .map(|p| Vec2::new(p.r_bx[i], p.r_by[i]).perp_dot(n));
                    let (a, b) = (&mut sa[i], &mut sb[i]);
                    let speed = (b.lin_vel - a.lin_vel).dot(n);
                    let vn: [f32; 2] =
                        core::array::from_fn(|j| speed + b.ang_vel * rb[j] - a.ang_vel * ra[j]);
                    let block = NormalBlock {
                        k00: batch.k00[i],
                        k01: batch.k01[i],
                        k11: batch.k11[i],
                        inv_det: batch.inv_det[i],
                    };
                    let [x, y] = block.bounce(
                        vn,
                        impact.points.each_ref().map(|p| p.rel_vel[i]),
                        impact.points.each_ref().map(|p| p.total_normal_impulse[i]),
                        *e,
                    );
                    impact.points[0].total_normal_impulse[i] += x;
                    impact.points[1].total_normal_impulse[i] += y;
                    let p = n * (x + y);
                    a.lin_vel -= Vec2::new(p.x * batch.inv_mass_ax[i], p.y * batch.inv_mass_ay[i]);
                    b.lin_vel += Vec2::new(p.x * batch.inv_mass_bx[i], p.y * batch.inv_mass_by[i]);
                    a.ang_vel -= batch.inv_i_a[i] * (x * ra[0] + y * ra[1]);
                    b.ang_vel += batch.inv_i_b[i] * (x * rb[0] + y * rb[1]);
                    *e = 0.;
                }
                let UnpackedStates8 {
                    vx: mut vax,
                    vy: mut vay,
                    w: mut wa,
                    ..
                } = unpack_states_8(sa);
                let UnpackedStates8 {
                    vx: mut vbx,
                    vy: mut vby,
                    w: mut wb,
                    ..
                } = unpack_states_8(sb);

                let mut off = 0usize;
                while off < WIDE {
                    let restitution = s.load_f32s(&single[off..]);
                    let has_e = s.cmp_gt(restitution, zero);
                    if self.pass.propagate || s.any_true(has_e) {
                        let mut v_ax = s.load_f32s(&vax[off..]);
                        let mut v_ay = s.load_f32s(&vay[off..]);
                        let mut w_a = s.load_f32s(&wa[off..]);
                        let mut v_bx = s.load_f32s(&vbx[off..]);
                        let mut v_by = s.load_f32s(&vby[off..]);
                        let mut w_b = s.load_f32s(&wb[off..]);

                        let nx = s.load_f32s(&batch.normal_x[off..]);
                        let ny = s.load_f32s(&batch.normal_y[off..]);
                        let m_a = s.load_f32s(&batch.inv_mass_ax[off..]);
                        let m_ay = s.load_f32s(&batch.inv_mass_ay[off..]);
                        let i_a = s.load_f32s(&batch.inv_i_a[off..]);
                        let m_b = s.load_f32s(&batch.inv_mass_bx[off..]);
                        let m_by = s.load_f32s(&batch.inv_mass_by[off..]);
                        let i_b = s.load_f32s(&batch.inv_i_b[off..]);

                        for (pt, hit) in batch.points[..batch.point_count()]
                            .iter()
                            .zip(&mut impact.points)
                        {
                            let rel_v = s.load_f32s(&hit.rel_vel[off..]);
                            let tot_n = s.load_f32s(&hit.total_normal_impulse[off..]);
                            let rax = s.load_f32s(&pt.r_ax[off..]);
                            let ray = s.load_f32s(&pt.r_ay[off..]);
                            let rbx = s.load_f32s(&pt.r_bx[off..]);
                            let rby = s.load_f32s(&pt.r_by[off..]);
                            let rn_a = s.sub(s.mul(rax, ny), s.mul(ray, nx));
                            let rn_b = s.sub(s.mul(rbx, ny), s.mul(rby, nx));

                            let dvx = s.sub(v_bx, v_ax);
                            let dvy = s.sub(v_by, v_ay);
                            let vnc = s.add(s.mul(dvx, nx), s.mul(dvy, ny));
                            let vn = s.sub(s.add(vnc, s.mul(w_b, rn_b)), s.mul(w_a, rn_a));

                            let n_mass = s.load_f32s(&pt.normal_mass[off..]);
                            let spent = s.load_f32s(&hit.restitution_impulse[off..]);
                            let sep = s.load_f32s(&pt.separation[off..]);
                            let compression = s.load_f32s(&hit.compression[off..]);
                            let replay = s.cmp_gt(s.load_f32s(&impact.replay[off..]), zero);
                            let (imp, next, compressed) = self.pass.impulse(
                                s,
                                vn,
                                rel_v,
                                n_mass,
                                restitution,
                                tot_n,
                                spent,
                                sep,
                                compression,
                                replay,
                            );
                            let active = s.mask_not(s.cmp_eq(imp, zero));
                            if !s.any_true(active) {
                                continue;
                            }
                            s.store_f32s(compressed, &mut hit.compression[off..]);
                            s.store_f32s(next, &mut hit.restitution_impulse[off..]);
                            s.store_f32s(s.add(tot_n, imp), &mut hit.total_normal_impulse[off..]);

                            let px = s.mul(imp, nx);
                            let py = s.mul(imp, ny);
                            v_ax = s.select(active, s.sub(v_ax, s.mul(m_a, px)), v_ax);
                            v_ay = s.select(active, s.sub(v_ay, s.mul(m_ay, py)), v_ay);
                            w_a = s.select(active, s.sub(w_a, s.mul(i_a, s.mul(imp, rn_a))), w_a);

                            v_bx = s.select(active, s.add(v_bx, s.mul(m_b, px)), v_bx);
                            v_by = s.select(active, s.add(v_by, s.mul(m_by, py)), v_by);
                            w_b = s.select(active, s.add(w_b, s.mul(i_b, s.mul(imp, rn_b))), w_b);
                        }

                        s.store_f32s(v_ax, &mut vax[off..]);
                        s.store_f32s(v_ay, &mut vay[off..]);
                        s.store_f32s(w_a, &mut wa[off..]);
                        s.store_f32s(v_bx, &mut vbx[off..]);
                        s.store_f32s(v_by, &mut vby[off..]);
                        s.store_f32s(w_b, &mut wb[off..]);
                    }
                    off += S::LANES;
                }
                pack_velocities_8(sa, &vax, &vay, &wa);
                pack_velocities_8(sb, &vbx, &vby, &wb);
            },
        );
    }
}
