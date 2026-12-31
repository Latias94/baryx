use super::*;
#[path = "tessellate.rs"]
mod tessellate;
use tessellate::*;
const BODY_STATIC: u32 = 0x90a4aeff;
const BODY_KINEMATIC: u32 = 0xc792eaff;
const BODY_DYNAMIC: u32 = 0x57c4ffff;
const BODY_AWAKE: u32 = 0x5ee08aff;
const BODY_SLEEPING: u32 = 0x5c7aa8ff;
const BODY_DISABLED: u32 = 0x666e78ff;

const SHAPE_HALFSPACE: u32 = 0x90a4aeff;
const SHAPE_SPHERE: u32 = 0x4fc3f7ff;
const SHAPE_BOX: u32 = 0x81c784ff;
const SHAPE_CAPSULE: u32 = 0xba68c8ff;
const SHAPE_TAPERED: u32 = 0x9575cdff;
const SHAPE_CYLINDER: u32 = 0x4db6acff;
const SHAPE_TAPERED_CYLINDER: u32 = 0x26a69aff;
const SHAPE_EMPTY: u32 = 0xb0bec5ff;
const SHAPE_HULL: u32 = 0xffd54fff;
const SHAPE_TRIMESH: u32 = 0xff8a65ff;
const SHAPE_HEIGHTFIELD: u32 = 0xaed581ff;
const SHAPE_VOXELS: u32 = 0xf06292ff;

const SENSOR: u32 = 0xffb040ff;
const CONTACT: u32 = 0xff4660ff;
const CONTACT_IMPULSE: u32 = 0xff7b29ff;
const JOINT: u32 = 0x78ee88ff;
const JOINT_LIMIT: u32 = 0xffd166ff;
const VELOCITY: u32 = 0xffe066ff;
const AXIS_X: u32 = 0xff5555ff;
const AXIS_Y: u32 = 0x55ee77ff;
const AXIS_Z: u32 = 0x5599ffff;
#[cfg(feature = "articulation")]
const ARTICULATION_BONE: u32 = 0x38dffaff;
#[cfg(feature = "articulation")]
const ARTICULATION_AXIS: u32 = 0xffd166ff;
const BOUNDS: u32 = 0xad94ffff;
const TREE: u32 = 0x8095a580;

const PALETTE: [u32; 16] = [
    0x4fc3f7ff, 0x81c784ff, 0xffd54fff, 0xff8a65ff, 0xba68c8ff, 0x4db6acff, 0xf06292ff, 0xaed581ff,
    0x64b5f6ff, 0xffb74dff, 0x9575cdff, 0x4dd0e1ff, 0xe57373ff, 0xdce775ff, 0x7986cbff, 0xa1887fff,
];

const DYNAMIC_COLOR_MASK: u32 = (1u32 << baryx_core::disjoint::DYNAMIC_COLOR_COUNT) - 1;
const STATIC_COLOR_MASK: u32 =
    ((1u32 << baryx_core::disjoint::OVERFLOW_COLOR_INDEX) - 1) & !DYNAMIC_COLOR_MASK;

/// Zero-allocation stack-backed greedy 32-color assigner mirroring `ConstraintGraph`.
struct LocalGraphColorer {
    masks: [u32; 256],
}

impl LocalGraphColorer {
    fn new() -> Self {
        Self { masks: [0; 256] }
    }

    fn assign(&mut self, dyn_a: Option<u32>, dyn_b: Option<u32>) -> usize {
        match (dyn_a, dyn_b) {
            (Some(a), Some(b)) if a != b => {
                let ia = (a as usize) & 255;
                let ib = (b as usize) & 255;
                let free = !(self.masks[ia] | self.masks[ib]) & DYNAMIC_COLOR_MASK;
                if free == 0 {
                    baryx_core::disjoint::OVERFLOW_COLOR_INDEX
                } else {
                    let bit = free & free.wrapping_neg();
                    self.masks[ia] |= bit;
                    self.masks[ib] |= bit;
                    bit.trailing_zeros() as usize
                }
            }
            (Some(a), None) | (None, Some(a)) => {
                let ia = (a as usize) & 255;
                let free = !self.masks[ia] & STATIC_COLOR_MASK;
                if free == 0 {
                    baryx_core::disjoint::OVERFLOW_COLOR_INDEX
                } else {
                    let color = 31 - free.leading_zeros();
                    self.masks[ia] |= 1u32 << color;
                    color as usize
                }
            }
            _ => baryx_core::disjoint::OVERFLOW_COLOR_INDEX,
        }
    }
}

impl<P: WorldPos3> World3dCore<P> {
    /// Emit selected layers relative to the world origin.
    pub fn debug_draw(&self, flags: DebugDrawFlags, sink: &mut dyn DebugDraw3d) {
        self.debug_draw_relative_to_in_bounds(P::default(), None, flags, sink);
    }
    /// Emit selected layers relative to the world origin, culling geometry outside `bounds`.
    pub fn debug_draw_in_bounds(
        &self,
        bounds: Option<Aabb3>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw3d,
    ) {
        self.debug_draw_relative_to_in_bounds(P::default(), bounds, flags, sink);
    }
    /// Draw in origin-relative bounds using the same frame as debug_draw_relative_to.
    pub fn debug_draw_in_bounds_relative_to(
        &self,
        origin: P,
        bounds: Option<Aabb3>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw3d,
    ) {
        self.debug_draw_relative_to_in_bounds(origin, bounds, flags, sink);
    }
    /// Subtract the camera origin before narrowing poses and contact witnesses to f32.
    /// BVH bounds are conservative f32 world bounds and retain their original rounding.
    pub fn debug_draw_relative_to(
        &self,
        origin: P,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw3d,
    ) {
        self.debug_draw_relative_to_in_bounds(origin, None, flags, sink);
    }
    /// Subtract the camera `origin` before narrowing poses and contact witnesses to `f32`,
    /// optionally culling geometry outside `bounds` (specified in the `origin`-relative `f32` frame).
    pub fn debug_draw_relative_to_in_bounds(
        &self,
        origin: P,
        clip: Option<Aabb3>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw3d,
    ) {
        if flags.bodies || flags.center_of_mass || flags.velocities {
            for i in 0..self.s.ids.body.high_water_mark() {
                let Some(&slot) = self.s.slots.get(i) else {
                    continue;
                };
                if !slot.is_alive() {
                    continue;
                }
                let b = self.s.sim(slot);
                let p = b.position.sub_to_f32(origin);
                if flags.bodies && flags.shape_mode.draws_wireframe() && point_in_bounds_3d(clip, p)
                {
                    sink.point(p, 3.0, self.body_color(slot, b.id, flags.color_mode));
                }
                let com = b.com().sub_to_f32(origin);
                if flags.center_of_mass && point_in_bounds_3d(clip, com) {
                    draw_triad_3d(com, b.rotation, 0.15, sink);
                }
                if flags.velocities {
                    let v = self.s.state(slot).lin_vel;
                    if v.length_squared() > 1e-12 {
                        let tip = com + v * 0.25;
                        if seg_in_bounds_3d(clip, com, tip) {
                            draw_arrow_3d(com, tip, VELOCITY, sink);
                        }
                    }
                }
            }
        }
        if flags.bodies || flags.sensors || flags.aabbs {
            self.visit_shapes(|_, id, d| {
                let Ok(slot) = self.s.slot(id) else { return };
                let tf = pose(self.s.sim(slot), origin.to_dvec3(), d);
                if let Shape3d::HalfSpace(h) = d.shape.baked() {
                    if let Some(box_b) = clip {
                        let n = tf.q.rotate(h.normal);
                        let p0 = tf.transform_point(h.normal * h.offset);
                        let farthest = Vec3::new(
                            if n.x >= 0.0 { box_b.max.x } else { box_b.min.x },
                            if n.y >= 0.0 { box_b.max.y } else { box_b.min.y },
                            if n.z >= 0.0 { box_b.max.z } else { box_b.min.z },
                        );
                        if (farthest - p0).dot(n) < 0.0 {
                            return;
                        }
                    }
                } else if d.shape.is_empty() {
                    if !point_in_bounds_3d(clip, tf.p) {
                        return;
                    }
                } else {
                    let shape_aabb = d.shape.compute_aabb(tf);
                    if !aabb_in_bounds_3d(clip, shape_aabb) {
                        return;
                    }
                    if flags.aabbs {
                        draw_bounds_3d(shape_aabb, BOUNDS, sink);
                    }
                }
                let draw_shape = if d.is_sensor {
                    flags.sensors
                } else {
                    flags.bodies
                };
                if draw_shape {
                    let color = self.shape_color(slot, id, &d.shape, d.is_sensor, flags.color_mode);
                    if flags.shape_mode.draws_solid() {
                        solid_3d(
                            &d.shape,
                            tf,
                            color,
                            !flags.shape_mode.draws_wireframe(),
                            sink,
                        );
                    }
                    if flags.shape_mode.draws_wireframe() {
                        wire(&d.shape, tf, color, sink);
                    }
                }
            });
        }

        if flags.streaming_chunks {
            self.visit_static_chunks(|_, chunk| {
                let bounds = Aabb3::from_f64_offset(
                    chunk.tree.root_bounds(),
                    chunk.origin - origin.to_dvec3(),
                );
                if aabb_in_bounds_3d(clip, bounds) {
                    draw_bounds_3d(bounds, 0x00bcd4ff, sink);
                }
            });
        }
        let mut colorer = LocalGraphColorer::new();
        let dyn_body = |id: BodyId| -> Option<u32> {
            let slot = self.s.slot(id).ok()?;
            (slot.body_type() == BodyType::Dynamic && slot.set_index != SET_DISABLED)
                .then_some(id.index)
        };

        if flags.contacts || flags.contact_impulses || flags.surface_motion {
            let camera = origin.to_dvec3();
            self.visit_relative_contacts_with_bodies(camera, |pair, active_index, m| {
                let [ba, bb] = pair.bodies;
                let color = if flags.graph_colors {
                    let c = colorer.assign(dyn_body(ba), dyn_body(bb));
                    PALETTE[c % PALETTE.len()]
                } else {
                    CONTACT
                };
                for p in m.points() {
                    if !point_in_bounds_3d(clip, p.point) {
                        continue;
                    }
                    if flags.contacts {
                        sink.point(p.point, 4.0, color);
                        sink.line(p.point, p.point + m.normal * 0.25, color);
                    }
                    if flags.contact_impulses && p.normal_impulse > 0.0 {
                        let len = clamp_f32(p.normal_impulse * 0.1, 0.05, 2.0);
                        draw_arrow_3d(p.point, p.point + m.normal * len, CONTACT_IMPULSE, sink);
                    }
                }
                if m.point_count == 0 || !(flags.contact_impulses || flags.surface_motion) {
                    return;
                }
                let center = m
                    .points()
                    .iter()
                    .fold(Vec3::ZERO, |sum, point| sum + point.point)
                    * (1.0 / f32::from(m.point_count));
                let mut arrow = |vector: Vec3, color| {
                    let end = center + vector;
                    if vector.length_squared() > 1.0e-12
                        && end.is_finite()
                        && seg_in_bounds_3d(clip, center, end)
                    {
                        draw_arrow_3d(center, end, color, sink);
                    }
                };
                if flags.contact_impulses {
                    arrow(m.friction_impulse * 0.1, 0xffca28ff);
                }
                if flags.surface_motion
                    && !self.broad.relink
                    && let Some(edit) = active_index.and_then(|i| self.broad.modified(i))
                    && edit.shapes == pair.shapes
                    && let Ok((velocity, _)) = edit.surface_at(camera, center)
                {
                    arrow(velocity * 0.25, 0x26c6daff);
                }
            });
        }

        if flags.joints || flags.joint_limits {
            self.visit_joints(|_, j| {
                let (Some(a), Some(b)) =
                    (self.body_transform(j.body_a), self.body_transform(j.body_b))
                else {
                    return;
                };
                let (x, y) = (a.p.sub_to_f32(origin), b.p.sub_to_f32(origin));
                let (p, q) = (
                    x + a.q.rotate(j.frame.local_anchor_a),
                    y + b.q.rotate(j.frame.local_anchor_b),
                );
                let joint_aabb = Aabb3::new(
                    x.min(y).min(p).min(q) - Vec3::splat(0.5),
                    x.max(y).max(p).max(q) + Vec3::splat(0.5),
                );
                let color = if flags.graph_colors {
                    let c = colorer.assign(dyn_body(j.body_a), dyn_body(j.body_b));
                    PALETTE[c % PALETTE.len()]
                } else {
                    JOINT
                };
                if !aabb_in_bounds_3d(clip, joint_aabb) {
                    return;
                }
                if flags.joints {
                    sink.line(x, p, color);
                    sink.line(p, q, color);
                    sink.line(q, y, color);
                    sink.point(p, 4.0, color);
                    sink.point(q, 4.0, color);
                    if let JointKind3d::Path(pc) = j.kind
                        && let Some(path) = self.s.paths.get(pc.path_id)
                    {
                        let path_tf = Transform3 {
                            p,
                            q: a.q * j.frame.local_rot_a,
                        };
                        let samples = (path.segment_count() * 8).clamp(8, 256);
                        let max_t = path.max_fraction();
                        let mut prev = path_tf.transform_point(path.evaluate(0.0).position);
                        for s_idx in 1..=samples {
                            let f = max_t * (s_idx as f32 / samples as f32);
                            let next = path_tf.transform_point(path.evaluate(f).position);
                            sink.line(prev, next, color);
                            prev = next;
                        }
                    }
                }
                if flags.joint_limits {
                    let qa = a.q * j.frame.local_rot_a;
                    let qb = b.q * j.frame.local_rot_b;
                    draw_joint_limits_3d(p, q, qa, qb, j.kind, sink);
                }
            });
        }

        #[cfg(feature = "articulation")]
        if flags.articulations {
            self.debug_draw_articulations(origin, clip, flags, sink);
        }

        if flags.bvh {
            let offset = origin.sub_to_f32(P::default());
            self.visit_bvh_nodes(|n| {
                for i in 0..4 {
                    if n.child_id[i] != EMPTY_SLOT {
                        let min = Vec3::new(n.min_x[i], n.min_y[i], n.min_z[i]);
                        let max = Vec3::new(n.max_x[i], n.max_y[i], n.max_z[i]);
                        if !min.is_finite()
                            || !max.is_finite()
                            || min.x > max.x
                            || min.y > max.y
                            || min.z > max.z
                        {
                            continue;
                        }
                        let b = Aabb3::new(min - offset, max - offset);
                        if aabb_in_bounds_3d(clip, b) {
                            draw_bounds_3d(b, TREE, sink);
                        }
                    }
                }
            });
        }
    }

    fn body_color(&self, slot: BodySlot, id: BodyId, mode: DebugColorMode) -> u32 {
        match mode {
            DebugColorMode::MotionType => match slot.body_type() {
                BodyType::Static => BODY_STATIC,
                BodyType::Kinematic => BODY_KINEMATIC,
                BodyType::Dynamic => BODY_DYNAMIC,
            },
            DebugColorMode::SleepState => {
                if slot.set_index == SET_DISABLED {
                    BODY_DISABLED
                } else if slot.set_index == SET_STATIC {
                    BODY_STATIC
                } else if slot.set_index == SET_AWAKE {
                    BODY_AWAKE
                } else {
                    BODY_SLEEPING
                }
            }
            DebugColorMode::Island => {
                if slot.set_index == SET_STATIC
                    || slot.set_index == SET_DISABLED
                    || slot.body_type() != BodyType::Dynamic
                {
                    BODY_STATIC
                } else if slot.set_index >= FIRST_SLEEPING_SET {
                    PALETTE[(slot.set_index as usize) % PALETTE.len()]
                } else {
                    let isl = self.islands.island_of(id.index).unwrap_or(id.index);
                    PALETTE[(isl as usize) % PALETTE.len()]
                }
            }
            DebugColorMode::ShapeType => BODY_DYNAMIC,
        }
    }

    fn shape_color(
        &self,
        slot: BodySlot,
        id: BodyId,
        shape: &Shape3d,
        is_sensor: bool,
        mode: DebugColorMode,
    ) -> u32 {
        if is_sensor {
            return SENSOR;
        }
        match mode {
            DebugColorMode::ShapeType => shape_type_color_3d(shape),
            _ => self.body_color(slot, id, mode),
        }
    }

    #[cfg(feature = "articulation")]
    fn debug_draw_articulations(
        &self,
        origin: P,
        clip: Option<Aabb3>,
        flags: DebugDrawFlags,
        sink: &mut dyn DebugDraw3d,
    ) {
        let count = self.s.trees.len();
        for ei in 0..count {
            let (_id, tree_origin, tree, sleeping, _, _cached_aabb, shape_count) =
                self.s.trees.entry_parts(ei);
            let rel_origin = tree_origin.sub_to_f32(origin);
            let bone_color = if sleeping {
                BODY_SLEEPING
            } else {
                ARTICULATION_BONE
            };
            for li in 0..tree.links.len() {
                let link = &tree.links[li];
                let state = &tree.states[li];
                let p = rel_origin + state.world.p;
                let q = state.world.q;
                let in_clip = point_in_bounds_3d(clip, p);
                if in_clip {
                    draw_triad_3d(p, q, 0.15, sink);
                }
                if li > 0 {
                    let parent_p = rel_origin + tree.states[link.parent].world.p;
                    if seg_in_bounds_3d(clip, parent_p, p) {
                        sink.line(parent_p, p, bone_color);
                    }
                    if in_clip {
                        match link.joint {
                            ArticulationJoint::Revolute { axis, .. }
                            | ArticulationJoint::Prismatic { axis, .. } => {
                                let dir = q.rotate(axis).normalize_or_zero();
                                draw_arrow_3d(p, p + dir * 0.28, ARTICULATION_AXIS, sink);
                            }
                            ArticulationJoint::Spherical { swing_limit, .. } => {
                                let dir = q.rotate(Vec3::X);
                                draw_arrow_3d(p, p + dir * 0.25, ARTICULATION_AXIS, sink);
                                if flags.joint_limits
                                    && let Some(cone) = swing_limit
                                {
                                    let parent_q = tree.states[link.parent].world.q * link.rest.q;
                                    draw_swing_cone_3d(p, parent_q, q, cone, cone, 0.3, sink);
                                }
                            }
                            ArticulationJoint::Fixed => {}
                        }
                    }
                }
            }
            if flags.bodies {
                for si in 0..shape_count {
                    let (_, link_idx, desc) = self.s.trees.entry_shape(ei, si);
                    let mut tf = tree.states[link_idx].world * desc.local_transform;
                    tf.p += rel_origin;
                    let aabb = desc.shape.compute_aabb(tf);
                    if aabb_in_bounds_3d(clip, aabb) {
                        if flags.shape_mode.draws_solid() {
                            solid_3d(
                                &desc.shape,
                                tf,
                                bone_color,
                                !flags.shape_mode.draws_wireframe(),
                                sink,
                            );
                        }
                        if flags.shape_mode.draws_wireframe() {
                            wire(&desc.shape, tf, bone_color, sink);
                        }
                    }
                }
            }
        }
    }
}

fn shape_type_color_3d(shape: &Shape3d) -> u32 {
    match shape {
        Shape3d::Scaled(s) => shape_type_color_3d(s.shape()),
        Shape3d::OffsetCenterOfMass(o) => shape_type_color_3d(o.inner()),
        Shape3d::HalfSpace(_) => SHAPE_HALFSPACE,
        Shape3d::Sphere(_) => SHAPE_SPHERE,
        Shape3d::Box(_) => SHAPE_BOX,
        Shape3d::Capsule(_) => SHAPE_CAPSULE,
        Shape3d::TaperedCapsule(_) => SHAPE_TAPERED,
        Shape3d::Cylinder(_) => SHAPE_CYLINDER,
        Shape3d::TaperedCylinder(_) => SHAPE_TAPERED_CYLINDER,
        Shape3d::Empty(_) => SHAPE_EMPTY,
        Shape3d::ConvexHull(_) => SHAPE_HULL,
        Shape3d::TriMesh(_) => SHAPE_TRIMESH,
        Shape3d::HeightField(_) => SHAPE_HEIGHTFIELD,
        Shape3d::Voxels(_) => SHAPE_VOXELS,
    }
}

fn point_in_bounds_3d(clip: Option<Aabb3>, p: Vec3) -> bool {
    clip.is_none_or(|b| {
        p.x >= b.min.x
            && p.x <= b.max.x
            && p.y >= b.min.y
            && p.y <= b.max.y
            && p.z >= b.min.z
            && p.z <= b.max.z
    })
}

fn aabb_in_bounds_3d(clip: Option<Aabb3>, a: Aabb3) -> bool {
    clip.is_none_or(|b| a.intersects(b))
}

fn seg_in_bounds_3d(clip: Option<Aabb3>, a: Vec3, b: Vec3) -> bool {
    clip.is_none_or(|box_b| Aabb3::new(a.min(b), a.max(b)).intersects(box_b))
}
