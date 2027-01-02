use super::*;

pub(super) struct SerialEffects<'a> {
    pub(super) hooks: Option<(&'a dyn PhysicsHooks3d, &'a mut hooks::HookCache)>,
    pub(super) passed: &'a mut Vec<(ShapeId, ShapeId)>,
}

pub(super) struct SweepScene<'a, P> {
    pub(super) s: &'a State<P>,
    pub(super) solver: &'a Scratch,
    pub(super) sleeping: &'a Bvh4Tree3d,
    pub(super) static_tree: &'a Bvh4Tree3d,
    pub(super) awake: &'a Bvh4Tree3d,
    pub(super) moving: &'a MovingShapes,
    #[cfg(feature = "articulation")]
    pub(super) tree_versions: &'a [u32],
    pub(super) versions: &'a [u32],
    pub(super) cutoffs: &'a [f32],
    pub(super) finals: &'a [BodyState3d],
    pub(super) suppressed: &'a [(BodyId, BodyId)],
    pub(super) filter: &'a dyn PureParallelContactFilter,
    pub(super) combiners: hooks::MaterialCombiners,
}

impl<P: WorldPos3> SweepScene<'_, P> {
    fn static_source(&self, b: &BodySim3d<P>, v: &BodyState3d, dt: f32) -> Res<Option<BodySlot>> {
        let slot = self.s.slot(b.id)?;
        if v.flags != 0
            || slot.body_type() != BodyType::Dynamic
            || !World3dCore::body_needs_sweep(b, v, slot, &self.s.shapes, self.solver, dt)
        {
            return Ok(None);
        }
        Ok(Some(slot))
    }

    pub(super) fn search_static(
        &self,
        b: &BodySim3d<P>,
        v: &BodyState3d,
        dt: f32,
    ) -> Res<Option<SweepHit>> {
        let Some(slot) = self.static_source(b, v, dt)? else {
            return Ok(None);
        };
        self.search(b, v, slot, None, None)
    }

    pub(super) fn resolve_static(
        &self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        hit: SweepHit,
    ) -> Res<[Option<ImpactSeed>; 2]> {
        let mut impacts = [None; 2];
        let slot = self.s.slot(b.id)?;
        impacts[0] = hit.resolve(self.s, b, v, None)?;
        if hit.carry != Vec3::ZERO && hit.time < 1. {
            if let Some(stop) = self.search(b, v, slot, None, Some(&hit))? {
                impacts[1] = stop.resolve(self.s, b, v, None)?;
            } else {
                v.delta_pos += hit.carry;
            }
        }
        Ok(impacts.map(|i| i.map(Into::into)))
    }

    pub(super) fn sweep_static(
        &self,
        b: &BodySim3d<P>,
        v: &mut BodyState3d,
        cutoff: &mut f32,
        dt: f32,
    ) -> Res<[Option<ImpactSeed>; 2]> {
        *cutoff = 1.;
        let Some(slot) = self.static_source(b, v, dt)? else {
            return Ok([None; 2]);
        };
        if let Some(result) = self.direct_face(b, v, cutoff, slot)? {
            return Ok(result);
        }
        let Some(hit) = self.search(b, v, slot, None, None)? else {
            return Ok([None; 2]);
        };
        *cutoff = hit.time;
        self.resolve_static(b, v, hit)
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct SweepOrder {
    // Nonnegative finite fractions have the same order as their bit patterns.
    pub(super) time: u32,
    pub(super) key: (ShapeId, ShapeId, u32),
    pub(super) source: usize,
    pub(super) secondary: bool,
    pub(super) generation: u8,
}

#[derive(Clone, Copy)]
pub(super) struct SweepHit {
    pub(super) report_solved: bool,
    pub(super) time: f32,
    pub(super) capped: bool,
    pub(super) target_motion: (Vec3, Quat),
    pub(super) target_carry: Vec3,
    pub(super) target_lever: Vec3,
    pub(super) carry: Vec3,
    pub(super) key: (ShapeId, ShapeId, u32),
    pub(super) motion: (Vec3, Quat),
    pub(super) lever: Vec3,
    pub(super) normal: Vec3,
    pub(super) bounce: f32,
    pub(super) friction: f32,
    pub(super) tangent_speed: f32,
    pub(super) surface_velocity: Vec3,
    pub(super) scale: ContactMassScale3d,
    pub(super) target_version: u32,
    #[cfg(feature = "articulation")]
    pub(super) link: Option<ArticulationLinkId>,
}

pub(super) fn min_component(v: Vec3) -> f32 {
    min_f32(v.x, min_f32(v.y, v.z))
}

// A diagonal wall has a wide world AABB. For a smooth single constant-twist
// arc (< pi/2), enclose swept_bounds in the wall's start & end local frames
// plus exact local chord sagitta; otherwise fall back to start-frame travel pad.
#[allow(clippy::too_many_arguments)]
pub(super) fn box_wall_disjoint(
    cube: Box3d,
    tb: Transform3,
    swept_bounds: Aabb3,
    travel: f32,
    target_pos: Vec3,
    target_rot: Quat,
    target_arm: Vec3,
    single_arc: bool,
) -> bool {
    let c = swept_bounds.center();
    let he = (swept_bounds.max - swept_bounds.min) * 0.5;
    let target_spin = turn(Quat::IDENTITY, target_rot);
    let dtheta = target_spin.length();
    if single_arc && dtheta < ::core::f32::consts::FRAC_PI_2 {
        let tb_end_p = tb.p + target_pos + (target_rot.rotate(target_arm) - target_arm);
        let tb_end_q = target_rot * tb.q;
        let local_box = |p: Vec3, q: Quat| {
            let iq = q.conjugate();
            let lc = iq.rotate(c - p);
            let m = Mat3::from_quat(iq);
            let ext = m.x_axis.abs() * he.x + m.y_axis.abs() * he.y + m.z_axis.abs() * he.z;
            (lc - ext, lc + ext)
        };
        let (lo0, hi0) = local_box(tb.p, tb.q);
        let (lo1, hi1) = if target_pos == Vec3::ZERO && target_rot == Quat::IDENTITY {
            (lo0, hi0)
        } else {
            local_box(tb_end_p, tb_end_q)
        };
        let sag = if dtheta > 0. {
            let axis = target_spin * (1. / dtheta);
            let rel0 = c - (tb.p - target_arm);
            let perp0 = (rel0 - axis * rel0.dot(axis)).length();
            let dv_perp = (target_pos - axis * target_pos.dot(axis)).length();
            let r_perp = perp0 + dv_perp + he.length();
            0.125 * dtheta * dtheta * r_perp + 0.25 * dtheta * target_pos.length()
        } else {
            0.
        };
        let scale = lo0
            .abs()
            .max(hi0.abs())
            .max(lo1.abs())
            .max(hi1.abs())
            .dot(Vec3::splat(1.))
            + target_pos.length()
            + 1.;
        let pad = Vec3::splat(sag + 16. * f32::EPSILON * scale);
        let lo = lo0.min(lo1) - pad;
        let hi = hi0.max(hi1) + pad;
        let h = cube.half_extents;
        lo.x > h.x || hi.x < -h.x || lo.y > h.y || hi.y < -h.y || lo.z > h.z || hi.z < -h.z
    } else {
        let delta = c - tb.p;
        let e = he.length();
        let pad = e + travel + 8. * f32::EPSILON * (delta.abs().dot(Vec3::splat(1.)) + e);
        let p = tb.q.inv_rotate(delta).abs();
        let limit = cube.half_extents + Vec3::splat(pad);
        p.x > limit.x || p.y > limit.y || p.z > limit.z
    }
}

// Core crossing remains active for thin fixtures even inside the speculative
// shell. Wider fixtures also use the independent static boundary limit.
pub(in crate::world) fn sweep_threshold(shape: &Shape3d) -> f32 {
    width(shape) * 0.25
}

// A flat face or capsule landing squarely on a surface can produce a single-corner
// GJK TOI witness from sub-millimeter floating-point tilt, injecting severe artificial
// roll on a symmetric drop. When multiple coplanar points touch within the contact skin
// at TOI, resolve the impulse through the seam-invariant midpoint of their support footprint.
pub(super) fn refine_patch_lever<P: WorldPos3>(
    s: &State<P>,
    b: &BodySim3d<P>,
    a: &ShapeSlot3d,
    bsh: &ShapeSlot3d,
    target_slot: BodySlot,
    hit: &mut SweepHit,
) {
    let (da, dc) = (a.data(), bsh.data());
    if matches!(da.shape.baked(), Shape3d::Sphere(_))
        || da.shape.is_concave()
        || da.shape.is_empty()
        || dc.shape.is_empty()
    {
        return;
    }
    let patch_limit = min_f32(0.1 * s.config.linear_slop, 0.005 * width(&da.shape));
    if !patch_limit.is_finite() || patch_limit <= 0.0 {
        return;
    }
    let qa = hit.motion.1 * b.rotation;
    let ta = Transform3 {
        p: qa.rotate(da.local_transform.p - b.center),
        q: qa * da.local_transform.q,
    };
    let tb_sim = s.sim(target_slot);
    let com_b_rel = tb_sim.com_delta(b) + (hit.target_motion.0 - hit.motion.0);
    let qb = hit.target_motion.1 * tb_sim.rotation;
    let tb = Transform3 {
        p: com_b_rel + qb.rotate(dc.local_transform.p - tb_sim.center),
        q: qb * dc.local_transform.q,
    };
    let mut min_pt = Vec3::splat(f32::INFINITY);
    let mut max_pt = Vec3::splat(f32::NEG_INFINITY);
    let mut found = false;
    geom::manifold::visit_oriented_patches_3d(
        &da.shape,
        ta,
        &dc.shape,
        tb,
        patch_limit,
        s.config.simd_mode,
        |_, m, _, _| {
            if m.normal.dot(hit.normal) > 0.99 {
                for p in m.points() {
                    if p.separation <= patch_limit && p.point.is_finite() {
                        min_pt = min_pt.min(p.point);
                        max_pt = max_pt.max(p.point);
                        found = true;
                    }
                }
            }
        },
    );
    if found && (max_pt - min_pt).length_squared() > 1e-8 {
        let center = (min_pt + max_pt) * 0.5;
        if center.is_finite() {
            hit.lever = center;
            hit.target_lever = center - com_b_rel;
        }
    }
}

// Keep finer resolution for trajectory sampling and sensor crossings:
// a grazing or reversing path can enter and leave a sensor within one tick.
pub(in crate::world) fn path_threshold(shape: &Shape3d, c: SolverConfig) -> f32 {
    min_f32(
        sweep_threshold(shape),
        max_f32(c.speculative_distance, c.linear_slop),
    )
}

pub(super) fn width(shape: &Shape3d) -> f32 {
    match shape.baked() {
        Shape3d::Box(b) => 2. * min_component(b.half_extents),
        Shape3d::Sphere(s) => 2. * s.radius,
        Shape3d::Capsule(c) => 2. * c.radius,
        Shape3d::HalfSpace(_)
        | Shape3d::TriMesh(_)
        | Shape3d::HeightField(_)
        | Shape3d::Voxels(_) => f32::INFINITY,
        Shape3d::TaperedCapsule(c) => 2. * min_f32(c.radius_a, c.radius_b),
        Shape3d::Cylinder(c) => 2. * min_f32(c.radius, c.half_height),
        Shape3d::TaperedCylinder(c) => {
            2. * min_f32(max_f32(c.top_radius, c.bottom_radius), c.half_height)
        }
        Shape3d::ConvexHull(h) => 2. * (h.inscribed_radius() + h.radius()),
        _ => geom::MIN_SHAPE_THICKNESS_3D,
    }
}

pub(super) fn penetration_budget(a: &Shape3d, b: &Shape3d, slop: f32) -> f32 {
    // For shapes without an analytic width use the minimum validated solid
    // thickness, even when the host raises slop.
    min_f32(slop, 0.25 * min_f32(width(a), width(b)))
}

/// Core penetration allowance for an already-overlapping (`initial_overlap`)
/// non-bullet body against a static or kinematic surface.
///
/// Mirrors Box2D v3's `0.5 * minExtent` (`= 0.25 * min_width`) core-cast
/// invariant: normal settling/rolling compression solved by discrete TGS Soft
/// is never falsely clamped, while thin walls and core-crossing impacts remain
/// bounded against tunneling. Subtracting any existing penetration keeps the
/// total overlap within the core cap (floored at `slop_budget`).
pub(super) fn initial_overlap_budget(
    a: &Shape3d,
    b: &Shape3d,
    slop_budget: f32,
    existing_penetration: f32,
) -> f32 {
    let core_cap = 0.25 * min_f32(width(a), width(b));
    max_f32(slop_budget, core_cap - max_f32(0.0, existing_penetration))
}

pub(in crate::world) fn turn(a: Quat, b: Quat) -> Vec3 {
    if a == b {
        Vec3::ZERO
    } else {
        crate::joint::angular_error(Quat::IDENTITY, b * a.conjugate())
    }
}

pub(super) fn rotate_by(q: Quat, spin: Vec3, t: f32) -> Quat {
    if spin.length_squared() > 1e-16 {
        (Quat::from_axis_angle(spin.normalize_or_zero(), spin.length() * t) * q).normalize()
    } else {
        q
    }
}

pub(super) type Pose = (Vec3, Quat);
pub(super) type Sample = (f32, Pose, Pose);

pub(in crate::world) fn rotation_radius<P: WorldPos3>(
    sim: &BodySim3d<P>,
    d: &ShapeDesc3d,
    axis: Vec3,
) -> f32 {
    let arm = d.local_transform.p - sim.center;
    let radius = Support {
        shape: &d.shape,
        arm,
        base: d.local_transform.q,
    }
    .rotation_radius(sim.rotation.inv_rotate(axis), || extent(sim, d));
    // Subtract the COM before adding any vertex. When an eccentric core
    // cancels a large arm even that subtraction can lose the entire lever.
    // Recover its residual (TwoSum), whose norm bounds any projection.
    let back = arm - d.local_transform.p;
    let residual = (d.local_transform.p - (arm - back)) - (sim.center + back);
    if residual == Vec3::ZERO {
        radius
    } else {
        (radius + residual.length()).next_up()
    }
}

// Support is the maximum over all material points. The same upper chord
// bound applies to that maximum, including at a switch between features.
#[derive(Clone, Copy)]
pub(super) struct Support<'a> {
    pub(super) shape: &'a Shape3d,
    pub(super) arm: Vec3,
    pub(super) base: Quat,
}
impl Support<'_> {
    // Measure only the rotating core. Spherical Minkowski margins are
    // invariant. An unknown axis (e.g. applied torque) uses the full radius.
    pub(super) fn rotation_radius(self, axis: Vec3, fallback: impl FnOnce() -> f32) -> f32 {
        let axis = axis.normalize_or_zero();
        let squared = |v| {
            let r = self.arm + self.base.rotate(v);
            if axis == Vec3::ZERO {
                r.length_squared()
            } else {
                axis.cross(r).length_squared()
            }
        };
        let r2 = match self.shape.baked() {
            Shape3d::Sphere(s) => squared(s.center),
            Shape3d::Capsule(c) => max_f32(squared(c.a), squared(c.b)),
            Shape3d::ConvexHull(h) if h.vertices().len() <= 32 => {
                h.vertices().iter().fold(0., |r, &v| max_f32(r, squared(v)))
            }
            Shape3d::Box(b) if self.arm == Vec3::ZERO => {
                // Opposite corners give the same squared radius. In box
                // coordinates one inverse rotation suffices for all four pairs.
                let h = b.half_extents;
                if axis == Vec3::ZERO {
                    return h.length();
                }
                let local = self.base.inv_rotate(axis);
                let mut r = 0.;
                for y in [-h.y, h.y] {
                    for z in [-h.z, h.z] {
                        r = max_f32(r, local.cross(Vec3::new(h.x, y, z)).length_squared());
                    }
                }
                r
            }
            Shape3d::Box(b) => {
                let h = b.half_extents;
                let mut r = 0.;
                for x in [-h.x, h.x] {
                    for y in [-h.y, h.y] {
                        for z in [-h.z, h.z] {
                            r = max_f32(r, squared(Vec3::new(x, y, z)));
                        }
                    }
                }
                r
            }
            _ => return fallback(),
        };
        sqrt_f32(r2)
    }
    pub(super) fn local_support(&self, q: Quat, n: Vec3) -> Option<Vec3> {
        use geom::ConvexSupport3d;
        let axis = q.inv_rotate(n);
        let d = self.base.inv_rotate(axis);
        let v = match self.shape.baked() {
            Shape3d::Box(x) => x.support(d),
            Shape3d::Sphere(x) => x.center,
            Shape3d::Capsule(x) => x.support(d),
            Shape3d::TaperedCapsule(x) => x.support(d),
            Shape3d::Cylinder(x) => x.support(d),
            Shape3d::TaperedCylinder(x) => x.support(d),
            Shape3d::ConvexHull(x) => x.support(d),
            _ => return None,
        };
        Some(self.arm + self.base.rotate(v))
    }
    pub(super) fn height(&self, q: Quat, n: Vec3) -> f32 {
        use geom::ConvexSupport3d;
        let axis = q.inv_rotate(n);
        let d = self.base.inv_rotate(axis);
        // Spherical margins are invariant and cancel from the difference.
        let v = match self.shape.baked() {
            Shape3d::Box(x) => x.support(d),
            Shape3d::Sphere(x) => x.center,
            Shape3d::Capsule(x) => x.support(d),
            Shape3d::TaperedCapsule(x) => x.support(d),
            Shape3d::Cylinder(x) => x.support(d),
            Shape3d::TaperedCylinder(x) => x.support(d),
            Shape3d::ConvexHull(x) => x.support(d),
            _ => return 0.,
        };
        self.arm.dot(axis) + v.dot(d)
    }
    pub(super) fn radius(&self) -> f32 {
        match self.shape.baked() {
            Shape3d::Sphere(s) => (self.arm + self.base.rotate(s.center)).length(),
            Shape3d::HalfSpace(_) => 0.,
            _ => {
                let b = self.shape.compute_aabb(Transform3 {
                    p: self.arm,
                    q: self.base,
                });
                b.min.abs().max(b.max.abs()).length()
            }
        }
    }
}
pub(super) enum SwitchedEntry {
    KeepWitness,
    Skip,
    Entry(ShapeCastHit3d),
}

// Evaluate the actual target geometry (convex, HalfSpace, TriMesh, HeightField)
// at candidate entry time `u` and select the deepest approaching contact point,
// preserving the true subshape ID with deterministic tie-breaking.
#[allow(clippy::too_many_arguments)]
fn sample_approaching_hit(
    query: Support<'_>,
    start: Transform3,
    relative: Vec3,
    spin: Vec3,
    target: &Shape3d,
    other: Transform3,
    normal: Vec3,
    u: f32,
    margin: f32,
    normal_cos_limit: f32,
    mode: SimdMode,
) -> Option<ShapeCastHit3d> {
    let dq = rotate_by(Quat::IDENTITY, spin, u);
    let pose = Transform3 {
        p: start.p + relative * u + (dq.rotate(query.arm) - query.arm),
        q: dq * start.q,
    };
    let mut best: Option<(f32, u32, ShapeCastHit3d)> = None;
    geom::manifold::visit_oriented_cached(
        query.shape,
        pose,
        target,
        other,
        margin,
        ShapeQueryOptions3d::default(),
        mode,
        None,
        |sub, patch, _, _| {
            if patch.point_count == 0 || patch.normal.dot(normal) > normal_cos_limit {
                return;
            }
            for (i, point) in patch.points().iter().enumerate() {
                let lever = dq.rotate(query.arm) + pose.q.rotate(point.local_anchor_a);
                if normal.dot(relative + spin.cross(lever)) >= 0. {
                    continue;
                }
                let sep = point.separation;
                let better = best.as_ref().is_none_or(|&(best_sep, best_sub, _)| {
                    sep.total_cmp(&best_sep).then(sub.cmp(&best_sub)).is_lt()
                });
                if better
                    && let Some(mut hit) =
                        ShapeCastHit3d::from_manifold(&patch, i, pose, other, sub)
                {
                    hit.fraction = u;
                    hit.precise_fraction = f64::from(u);
                    hit.status = ShapeCastStatus::Hit;
                    best = Some((sep, sub, hit));
                }
            }
        },
    );
    best.map(|(_, _, hit)| hit)
}

// Resolve a switched-corner entry on a flat static target when the initial
// grazing/lifting witness does not explain the later support penetration:
// - Infinite HalfSpace (`fraction == 0`, lifting/grazing start): search the
//   support envelope root over `[0, bound]`.
// - Finite flat target (`Box`, `TriMesh`, `HeightField`, witness `ra` itself
//   stays within `budget` while another corner crosses `budget` at `u_allow`):
//   bisect that penetrating corner back to its exact plane entry `u*` and
//   validate against the real finite target geometry (skipping empty air past
//   a ledge, while preserving true triangle/cell subshape IDs).
#[allow(clippy::too_many_arguments)]
pub(super) fn switched_corner_entry(
    query: Support<'_>,
    start: Transform3,
    relative: Vec3,
    spin: Vec3,
    target: &Shape3d,
    other: Transform3,
    normal: Vec3,
    hit_fraction: f32,
    u_allow: f32,
    separation: f32,
    mode: SimdMode,
) -> SwitchedEntry {
    if matches!(target.baked(), Shape3d::HalfSpace(_)) {
        let initial = query.height(Quat::IDENTITY, -normal);
        let depth = |u| {
            query.height(rotate_by(Quat::IDENTITY, spin, u), -normal)
                - initial
                - relative.dot(normal) * u
                - separation
        };
        let curvature = normal.cross(spin).length() * spin.length() * query.radius();
        // Find a clear sample on the opening branch. The chord bound certifies
        // that no point can have plunged and returned before this sample.
        // Always bracket over the fixed substep `[0, 1]` so incumbent pruning
        // bounds from other targets never alter the bisected root.
        let mut lo = 1.;
        for _ in 0..24 {
            if depth(lo) + 0.5 * curvature * lo * lo < -separation {
                break;
            }
            lo *= 0.5;
        }
        // If the initial overlap never clears, transfer when the new corner
        // takes over the original depth, without spending another skin budget.
        let level = max_f32(0., depth(lo));
        let error = 0.125 * curvature * (1. - lo) * (1. - lo);
        let Some(u) = first_crossing(&depth, level, (lo, depth(lo)), (1., depth(1.)), error, 20)
        else {
            return SwitchedEntry::Skip;
        };
        return match sample_approaching_hit(
            query, start, relative, spin, target, other, normal, u, 1.0e-5, -0.9999, mode,
        ) {
            Some(entry) => SwitchedEntry::Entry(entry),
            None => SwitchedEntry::Skip,
        };
    }
    if !(u_allow > hit_fraction && u_allow.is_finite()) {
        return SwitchedEntry::KeepWitness;
    }
    let q_hit = rotate_by(Quat::IDENTITY, spin, hit_fraction);
    let q_allow = rotate_by(Quat::IDENTITY, spin, u_allow);
    let Some(r_deep) = query.local_support(q_allow, -normal) else {
        return SwitchedEntry::KeepWitness;
    };
    let base_h = query.height(q_hit, -normal);
    let pen = |u: f32| {
        let r_u = rotate_by(Quat::IDENTITY, spin, u).rotate(r_deep);
        (-normal.dot(r_u) - base_h) - normal.dot(relative) * (u - hit_fraction) - separation
    };
    if pen(hit_fraction) >= 0. {
        return SwitchedEntry::KeepWitness;
    }
    if pen(u_allow) <= 0. {
        return SwitchedEntry::Skip;
    }
    let (mut lo, mut hi) = (hit_fraction, u_allow);
    for _ in 0..24 {
        let mid = (lo + hi) * 0.5;
        if pen(mid) >= 0. {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    match sample_approaching_hit(
        query, start, relative, spin, target, other, normal, hi, 1.0e-4, -0.99, mode,
    ) {
        Some(entry) => SwitchedEntry::Entry(entry),
        None => SwitchedEntry::Skip,
    }
}

pub(super) fn fraction_plus_slop(
    mut start: Sample,
    rest: impl Iterator<Item = Sample>,
    normal: Vec3,
    mut r: Vec3,
    mut rt: Vec3,
    plane_query: Option<Support<'_>>,
    budget: f32,
) -> f32 {
    let mut depth = 0.;
    for end in rest {
        let (t, (p, q), (tp, tq)) = start;
        let (next, (ep, eq), (etp, etq)) = end;
        if next <= t {
            continue;
        }
        let linear = normal.dot(ep - p - (etp - tp));
        // No rotation on either side means zero curvature, constant levers
        // and an affine change in depth, including across a target stop.
        if q == Quat::IDENTITY && eq == q && tq == Quat::IDENTITY && etq == tq {
            let last = depth - linear;
            if last > budget && last > depth {
                return t + (next - t) * ((budget - depth) / (last - depth));
            }
            depth = last;
            start = end;
            continue;
        }
        let a = turn(q, eq);
        let b = turn(tq, etq);
        // Against an infinite HalfSpace every corner sees the plane, so track
        // full convex support height. Between finite shapes track the actual
        // contact witness levers so distant corners (e.g. a 10 m tumbler wall)
        // cannot falsely clamp local motion.
        let curvature = |radius: f32, spin: Vec3| {
            let cross = normal.cross(spin).length();
            if cross == 0. {
                0.
            } else {
                cross * spin.length() * radius
            }
        };
        let (last, next_r, next_rt) = if let Some(query) = plane_query {
            let ca = curvature(query.radius(), a);
            let cb = curvature(rt.length(), b);
            let error = (ca + cb) * 0.125;
            let ha = if ca == 0. {
                0.
            } else {
                query.height(q, -normal)
            };
            let intrusion = |u: f32| {
                let da = if ca == 0. {
                    0.
                } else {
                    query.height(if u == 1. { eq } else { rotate_by(q, a, u) }, -normal) - ha
                };
                let dt = if cb == 0. {
                    Vec3::ZERO
                } else {
                    rotate_by(Quat::IDENTITY, b, u).rotate(rt) - rt
                };
                depth - linear * u + da + normal.dot(dt)
            };
            let last = intrusion(1.);
            if let Some(u) = first_crossing(&intrusion, budget, (0., depth), (1., last), error, 16)
            {
                return t + (next - t) * u;
            }
            (last, r, (etq * tq.conjugate()).rotate(rt))
        } else {
            let ca = curvature(r.length(), a);
            let cb = curvature(rt.length(), b);
            let error = (ca + cb) * 0.125;
            let intrusion = |u: f32| {
                let dr = if ca == 0. {
                    Vec3::ZERO
                } else {
                    rotate_by(Quat::IDENTITY, a, u).rotate(r) - r
                };
                let dt = if cb == 0. {
                    Vec3::ZERO
                } else {
                    rotate_by(Quat::IDENTITY, b, u).rotate(rt) - rt
                };
                depth - (linear * u + normal.dot(dr - dt))
            };
            let next_r = (eq * q.conjugate()).rotate(r);
            let next_rt = (etq * tq.conjugate()).rotate(rt);
            let last = depth - (linear + normal.dot((next_r - r) - (next_rt - rt)));
            if let Some(u) = first_crossing(&intrusion, budget, (0., depth), (1., last), error, 16)
            {
                return t + (next - t) * u;
            }
            (last, next_r, next_rt)
        };
        depth = last;
        (r, rt) = (next_r, next_rt);
        start = end;
    }
    1.
}

// First crossing of a normal displacement budget on one constant-twist arc.
// Linear motion gives Jolt's budget / closing_distance exactly. For rotation,
// the chord error is bounded by max |d''| / 8. Split only ambiguous arcs,
// left first, so an excursion that returns before the endpoint still blocks.
pub(super) fn first_crossing(
    at: &impl Fn(f32) -> f32,
    budget: f32,
    lo: (f32, f32),
    hi: (f32, f32),
    error: f32,
    depth: u32,
) -> Option<f32> {
    if max_f32(lo.1, hi.1) + error <= budget {
        return None;
    }
    if error == 0. {
        // Never block separating or purely tangential motion (hi.1 <= lo.1),
        // and clamp cleanly to lo.0 if already at/above budget while deepening.
        if hi.1 <= lo.1 {
            return None;
        }
        if lo.1 >= budget {
            return Some(lo.0);
        }
        return Some(lo.0 + (hi.0 - lo.0) * ((budget - lo.1) / (hi.1 - lo.1)));
    }
    if depth == 0 {
        return (hi.1 > lo.1 || lo.1 + error > budget).then_some(lo.0);
    }
    let t = (lo.0 + hi.0) * 0.5;
    let mid = (t, at(t));
    first_crossing(at, budget, lo, mid, error * 0.25, depth - 1)
        .or_else(|| first_crossing(at, budget, mid, hi, error * 0.25, depth - 1))
}

// Only pay for this test when a face would invalidate the neighborhood.
// Each segment must clear the finite triangle on one fixed axis. Different
// segments may use different axes, but both endpoints must clear the same side.
fn outside_box_path(
    vertices: [Vec3; 3],
    normal: Vec3,
    start: Transform3,
    half: Vec3,
    path: &[Pose],
    pad: f32,
) -> bool {
    let radius = half.length();
    let mut prev = (Vec3::ZERO, Quat::IDENTITY);
    for &(p, q) in path {
        let angle = turn(prev.1, q).length();
        let error = pad
            + angle * angle * radius * 0.125
            + 64. * f32::EPSILON * (1. + radius + prev.0.length() + p.length());
        let clear = |axis: Vec3| {
            let length = axis.length();
            if !(length > 0. && length.is_finite()) {
                return false;
            }
            let n = axis * (1. / length);
            let span = |(pos, rot): Pose| {
                let center = n.dot(pos);
                let r = (rot * start.q).inv_rotate(n).abs().dot(half);
                (center - r, center + r)
            };
            let (a, b) = span(prev);
            let (c, d) = span((p, q));
            let lo = min_f32(a, c) - error;
            let hi = max_f32(b, d) + error;
            // A long triangle can have vertices far beyond the swept box.
            let side = |v: Vec3, sign: f32, limit: f32| {
                sign * n.dot(v) > limit + 16. * f32::EPSILON * n.abs().dot(v.abs())
            };
            vertices.iter().all(|&v| side(v, 1., hi)) || vertices.iter().all(|&v| side(v, -1., -lo))
        };
        if !(clear(normal)
            || [Vec3::X, Vec3::Y, Vec3::Z].into_iter().any(clear)
            || (0..3).any(|i| clear(normal.cross(vertices[(i + 1) % 3] - vertices[i]))))
        {
            return false;
        }
        prev = (p, q);
    }
    !path.is_empty()
}

// A triangle's projection on any axis is enclosed by its three vertex
// projections. Only an interior, consistently oriented planar neighborhood
// may use the face budget. A lip, edge, fold or material seam keeps the cast.
#[allow(clippy::too_many_arguments)]
pub(super) fn smooth_support_within_budget(
    mesh: &geom::TriMesh3d,
    bounds: Aabb3,
    start: Transform3,
    origin: Vec3,
    half: Vec3,
    path: &[(Vec3, Quat)],
    budget: f32,
    mode: SimdMode,
) -> bool {
    let radius = half.length();
    let scale = (bounds.min - origin)
        .abs()
        .max((bounds.max - origin).abs())
        .length();
    let pad = 16. * f32::EPSILON * (1. + scale + radius);
    if !pad.is_finite() || pad >= budget {
        return false;
    }
    let e = Vec3::splat(pad);
    let area = Aabb3::new(bounds.min - origin - e, bounds.max - origin + e);
    let mut plane = None;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let mut smooth = true;
    mesh.query_aabb_triangles(area, mode, |id| {
        if !smooth {
            return;
        }
        let i = id as usize;
        let n = mesh.normals()[i];
        let Some(original) = mesh.original_subshape_id(id) else {
            smooth = false;
            return;
        };
        let local = mesh.indices()[i].map(|k| mesh.vertices()[k as usize]);
        let vertices = local.map(|v| v + (origin - start.p));
        let heights = local.map(|v| DVec3::from(n).dot(DVec3::from(v)));
        let face = (n, mesh.triangle_material(original), heights[0]);
        if mesh.edge_angles()[i] != [-1; 3]
            || heights[0] != heights[1]
            || heights[0] != heights[2]
            || plane.is_some_and(|known| known != face)
        {
            smooth = outside_box_path(vertices, n, start, half, path, pad);
            return;
        }
        plane = Some(face);
        for v in vertices {
            let d = n.dot(v);
            let error = 8. * f32::EPSILON * v.abs().dot(n.abs());
            lo = min_f32(lo, d - error);
            hi = max_f32(hi, d + error);
        }
    });
    let Some((n, material, _)) = plane else {
        return false;
    };
    if !smooth || hi - lo > pad || hi >= 0. || !hi.is_finite() || !lo.is_finite() {
        return false;
    }
    let gap = |p: Vec3, q: Quat| n.dot(p) - hi - (q * start.q).inv_rotate(n).abs().dot(half);
    let mut prev = gap(Vec3::ZERO, Quat::IDENTITY);
    // A non-unit starting pose can renormalize at the first arc sample.
    if (start.q.dot(start.q) - 1.).abs() > 4. * f32::EPSILON {
        return false;
    }
    let mut continuous = prev < -pad;
    let mut needs_core = false;
    let core = max_f32(budget, 0.5 * min_component(half));
    let mut last = Quat::IDENTITY;
    for &(p, q) in path {
        let angle = turn(last, q).length();
        let next = gap(p, q);
        // Every vertex lies above its endpoint chord minus this sagitta,
        // including when the supporting corner changes within the arc.
        let error =
            angle * angle * radius * 0.125 + pad + 64. * f32::EPSILON * (1. + radius + p.length());
        if !(angle < 0.25
            && (q.dot(q) - 1.).abs() <= 4. * f32::EPSILON
            && prev > error - core
            && next > error - core)
        {
            return false;
        }
        needs_core |= min_f32(prev, next) <= error - budget;
        // At any instant, use the supporting corner of the nearer endpoint.
        // Its excess height at the other end is at most twice the arc length,
        // weighted by at most 1/2. Include the chord and plane uncertainties.
        continuous &= max_f32(prev, next) + angle * radius + error + (hi - lo) < 0.;
        if needs_core && !continuous {
            return false;
        }
        last = q;
        prev = next;
    }
    // Only pay for a finite witness when the ordinary budget was exceeded.
    // The neighborhood check above excluded every reachable non-support face.
    !needs_core
        || geom::sweep::cast_shape_trimesh_3d(
            &Shape3d::Box(geom::Box3d { half_extents: half }),
            start,
            Vec3::ZERO,
            mesh,
            Transform3 {
                p: origin,
                q: Quat::IDENTITY,
            },
            0.,
            mode,
        )
        .is_some_and(|hit| {
            hit.status == ShapeCastStatus::InitialOverlap
                && mesh.surface_by_subshape(hit.subshape) == Some((n, material))
        })
}
