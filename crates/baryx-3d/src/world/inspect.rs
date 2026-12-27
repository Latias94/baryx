use super::*;
use crate::{DebugColorMode, DebugDrawFlags};
use ::core::f32::consts::{PI, TAU};
use baryx_core::solver_sets::{BodyType, FIRST_SLEEPING_SET, SET_AWAKE, SET_DISABLED, SET_STATIC};

/// Immediate-mode debug geometry sink. Colors are packed RGBA, most significant byte first.
pub trait DebugDraw3d {
    /// Draw a line segment in world units.
    fn line(&mut self, a: Vec3, b: Vec3, color: u32);
    /// Draw a marker with a screen-space diameter.
    fn point(&mut self, p: Vec3, size: f32, color: u32);
    /// Draw a counter-clockwise solid triangle in world units (outward normal = `(b - a).cross(c - a)`).
    ///
    /// Default is a no-op so wireframe-only sinks do not need to implement solid shading.
    fn triangle(&mut self, _a: Vec3, _b: Vec3, _c: Vec3, _color: u32) {}
}

/// Live entity, constraint, island, broadphase, and streaming counters for a 3D world.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct WorldStats3d {
    /// Total live rigid bodies (static + kinematic + dynamic + disabled).
    pub body_count: usize,
    /// Live enabled static bodies.
    pub static_body_count: usize,
    /// Live enabled kinematic bodies.
    pub kinematic_body_count: usize,
    /// Live enabled dynamic bodies (awake + sleeping).
    pub dynamic_body_count: usize,
    /// Live enabled awake dynamic bodies.
    pub awake_dynamic_body_count: usize,
    /// Live enabled sleeping dynamic bodies.
    pub sleeping_dynamic_body_count: usize,
    /// Live disabled bodies.
    pub disabled_body_count: usize,
    /// Total live rigid shapes (solid + sensor).
    pub shape_count: usize,
    /// Live sensor shapes.
    pub sensor_shape_count: usize,
    /// Live rigid joints (awake + sleeping).
    pub joint_count: usize,
    /// Live reduced-coordinate articulation trees (zero when `articulation` feature is disabled).
    pub articulation_count: usize,
    /// Live cached contact pairs (awake + sleeping).
    pub contact_pair_count: usize,
    /// Total manifold contact points across all live contact pairs.
    pub contact_point_count: usize,
    /// Live awake dynamic simulation islands.
    pub awake_island_count: usize,
    /// Live sleeping simulation islands.
    pub sleeping_island_count: usize,
    /// Published 4-wide BVH internal nodes across awake, inactive, and static chunk trees.
    pub broadphase_node_count: usize,
    /// Loaded static streaming chunks.
    pub static_chunk_count: usize,
}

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
    /// Collect live body, shape, joint, articulation, contact, island, broadphase, and chunk
    /// counters without heap allocation.
    pub fn stats(&self) -> WorldStats3d {
        let mut s = WorldStats3d::default();
        for i in 0..self.s.ids.body.high_water_mark() {
            let Some(&slot) = self.s.slots.get(i) else {
                continue;
            };
            if !slot.is_alive() {
                continue;
            }
            s.body_count += 1;
            if slot.set_index == SET_DISABLED {
                s.disabled_body_count += 1;
                continue;
            }
            match slot.body_type() {
                BodyType::Static => s.static_body_count += 1,
                BodyType::Kinematic => s.kinematic_body_count += 1,
                BodyType::Dynamic => {
                    s.dynamic_body_count += 1;
                    if slot.set_index == SET_AWAKE {
                        s.awake_dynamic_body_count += 1;
                    } else {
                        s.sleeping_dynamic_body_count += 1;
                    }
                }
            }
        }
        for i in 0..self.s.ids.shape.high_water_mark() {
            let sh = self.s.by_index(i as u32);
            if !sh.id.is_null() {
                s.shape_count += 1;
                if sh.data().is_sensor {
                    s.sensor_shape_count += 1;
                }
            }
        }
        s.joint_count = self.s.links.len();
        for slab in self.s.sets.sleeping_directory().iter().flatten() {
            s.joint_count += slab.joints.len();
        }
        #[cfg(feature = "articulation")]
        {
            s.articulation_count = self.s.trees.len();
        }
        for c in ::core::iter::once(&self.s.contacts).chain(
            self.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .map(|slab| &slab.contacts),
        ) {
            s.contact_pair_count += c.len();
            for pair in c.live_pairs() {
                for w in c.warm(pair) {
                    s.contact_point_count += w.count;
                }
            }
        }
        s.awake_island_count = self.islands.count_islands_matching(|body_idx| {
            self.s
                .slots
                .get(body_idx as usize)
                .is_some_and(|slot| slot.is_alive() && slot.body_type() == BodyType::Dynamic)
        });
        s.sleeping_island_count = self
            .s
            .sets
            .sleeping_directory()
            .iter()
            .filter(|slab| slab.is_some())
            .count();
        s.broadphase_node_count = self.awake.committed().nodes().len()
            + self.inactive.committed().nodes().len()
            + self.s.chunks.tree.nodes().len();
        s.static_chunk_count = self.s.chunks.entries.len();
        s
    }

    /// Visit every live rigid body, including disabled and frozen bodies.
    pub fn visit_bodies(&self, mut f: impl FnMut(BodyId, BodyPose3d<P>)) {
        for i in 0..self.s.ids.body.high_water_mark() {
            if let Some(&slot) = self.s.slots.get(i)
                && slot.is_alive()
            {
                let b = self.s.sim(slot);
                f(b.id, BodyPose3d::new(b.position, b.rotation));
            }
        }
    }
    /// Visit all rigid shape descriptors and owners, including mounted instances.
    pub fn visit_shapes(&self, mut f: impl FnMut(ShapeId, BodyId, &ShapeDesc3d)) {
        for i in 0..self.s.ids.shape.high_water_mark() {
            let sh = self.s.by_index(i as u32);
            if !sh.id.is_null() {
                f(sh.id, sh.owner, sh.data());
            }
        }
    }
    /// Visit active and parked joints.
    pub fn visit_joints(&self, mut f: impl FnMut(JointId, &JointDesc3d)) {
        for j in self.s.links.iter().chain(
            self.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .flat_map(|s| &s.joints),
        ) {
            f(j.id, &j.desc);
        }
    }
    /// Visit cached patches with local witnesses transformed to current world coordinates.
    pub fn visit_contact_manifolds(&self, f: impl FnMut(ShapeId, ShapeId, &Manifold3d)) {
        self.visit_relative_contacts(DVec3::ZERO, f);
    }
    /// Visit mounted chunks, including their double-precision world origins.
    pub fn visit_static_chunks(&self, mut visit: impl FnMut(StaticChunkId, &StaticChunkBvh4_3d)) {
        for chunk in &self.s.chunks.entries {
            visit(chunk.id, &chunk.blas);
        }
    }
    /// Visit contact witnesses relative to a double-precision camera origin.
    pub fn visit_relative_contacts(
        &self,
        origin: DVec3,
        mut visit: impl FnMut(ShapeId, ShapeId, &Manifold3d),
    ) {
        self.visit_relative_contacts_with_bodies(origin, |pair, _, manifold| {
            visit(pair.shapes[0], pair.shapes[1], manifold)
        });
    }
    fn visit_relative_contacts_with_bodies(
        &self,
        origin: DVec3,
        mut f: impl FnMut(&Pair, usize, &Manifold3d),
    ) {
        for c in ::core::iter::once(&self.s.contacts).chain(
            self.s
                .sets
                .sleeping_directory()
                .iter()
                .flatten()
                .map(|s| &s.contacts),
        ) {
            for pair in c.live_pairs() {
                let frame = |id| {
                    let sh = self.s.shape(id).ok()?;
                    Some(query::relative_instance(
                        self.s.sim(self.s.slot(sh.owner).ok()?),
                        sh.data(),
                        origin,
                    ))
                };
                let [Some(a), Some(b)] = pair.shapes.map(frame) else {
                    continue;
                };
                for (patch, w) in c.warm(pair).iter().enumerate() {
                    let mut m = Manifold3d {
                        normal: w.normal,
                        subshape_materials: [w.material_a, w.material_b],
                        point_count: w.count as u8,
                        friction_impulse: w.slide,
                        rolling_impulse: w.roll,
                        twist_impulse: w.spin,
                        ..Default::default()
                    };
                    for (i, p) in m.points_mut().iter_mut().enumerate() {
                        p.subshape_a = w.subshape_a[i];
                        p.subshape_b = w.subshape_b[i];
                        [p.local_anchor_a, p.local_anchor_b] = w.anchors[i];
                        let x = a.transform_point(p.local_anchor_a);
                        let y = b.transform_point(p.local_anchor_b);
                        p.point = x + (y - x) * 0.5;
                        p.separation = (y - x).dot(w.normal);
                        p.normal_impulse = w.lambda[i];
                        p.feature_id = FeatureId3d(w.ids[i]);
                    }
                    f(pair, patch, &m);
                }
            }
        }
    }
    /// Visit published world-space nodes of both dynamic trees and the static chunk directory.
    pub fn visit_bvh_nodes(&self, mut f: impl FnMut(&Bvh4Node3d)) {
        for tree in [
            self.awake.committed(),
            self.inactive.committed(),
            &self.s.chunks.tree,
        ] {
            for node in tree.nodes() {
                f(node);
            }
        }
    }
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
                let tf = pose(self.s.sim(slot), origin, d);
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
            self.visit_relative_contacts_with_bodies(camera, |pair, patch, m| {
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
                    && let Some(edit) = self.broad.hook_cache.solved_edit(pair.shapes, patch)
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

fn draw_triad_3d(p: Vec3, q: Quat, len: f32, sink: &mut dyn DebugDraw3d) {
    sink.line(p, p + q.rotate(Vec3::X * len), AXIS_X);
    sink.line(p, p + q.rotate(Vec3::Y * len), AXIS_Y);
    sink.line(p, p + q.rotate(Vec3::Z * len), AXIS_Z);
}

fn draw_arrow_3d(from: Vec3, to: Vec3, color: u32, sink: &mut dyn DebugDraw3d) {
    sink.line(from, to, color);
    let d = to - from;
    let len = d.length();
    if len > 1e-5 {
        let dir = d * (1.0 / len);
        let side = dir
            .cross(if abs_f32(dir.x) < 0.9 {
                Vec3::X
            } else {
                Vec3::Z
            })
            .normalize_or_zero();
        let head = min_f32(len * 0.25, 0.12);
        let base = to - dir * head;
        sink.line(to, base + side * (head * 0.45), color);
        sink.line(to, base - side * (head * 0.45), color);
    }
}

fn draw_angle_arc_3d(
    origin: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    lo: f32,
    hi: f32,
    radius: f32,
    sink: &mut dyn DebugDraw3d,
) {
    let lo_q = Quat::from_axis_angle(axis, lo);
    let hi_q = Quat::from_axis_angle(axis, hi);
    let lo_dir = lo_q.rotate(ref_dir);
    let hi_dir = hi_q.rotate(ref_dir);
    sink.line(origin, origin + lo_dir * radius, JOINT_LIMIT);
    sink.line(origin, origin + hi_dir * radius, JOINT_LIMIT);
    let span = if lo > hi { (hi - lo) + TAU } else { hi - lo };
    let steps = 16usize;
    let mut prev = origin + lo_dir * radius;
    for i in 1..=steps {
        let ang = lo + span * (i as f32 / steps as f32);
        let next = origin + Quat::from_axis_angle(axis, ang).rotate(ref_dir) * radius;
        sink.line(prev, next, JOINT_LIMIT);
        prev = next;
    }
}

fn draw_swing_cone_3d(
    apex: Vec3,
    qa: Quat,
    qb: Quat,
    normal_half: f32,
    plane_half: f32,
    length: f32,
    sink: &mut dyn DebugDraw3d,
) {
    let sn = sin(0.5 * clamp_f32(normal_half, 0.0, PI));
    let sp = sin(0.5 * clamp_f32(plane_half, 0.0, PI));
    let rim_point = |phi: f32| -> Vec3 {
        let (s, c) = sin_cos(phi);
        let sy = sp * c;
        let sz = sn * s;
        let sq = sy * sy + sz * sz;
        let sw = sqrt_f32(max_f32(0.0, 1.0 - sq));
        let q_swing = Quat::from_xyzw(0.0, sy, sz, sw).normalize();
        apex + qa.rotate(q_swing.rotate(Vec3::X)) * length
    };
    let steps = 24usize;
    let mut prev = rim_point(0.0);
    for i in 1..=steps {
        let phi = i as f32 * (TAU / steps as f32);
        let next = rim_point(phi);
        sink.line(prev, next, JOINT_LIMIT);
        prev = next;
    }
    for k in 0..4 {
        let phi = k as f32 * (TAU * 0.25);
        sink.line(apex, rim_point(phi), JOINT_LIMIT);
    }
    // Current child twist axis
    sink.line(apex, apex + qb.rotate(Vec3::X) * (length * 0.9), JOINT);
}

fn draw_joint_limits_3d(
    p: Vec3,
    q: Vec3,
    qa: Quat,
    qb: Quat,
    kind: JointKind3d,
    sink: &mut dyn DebugDraw3d,
) {
    match kind {
        JointKind3d::Revolute(Some((lo, hi)), _) => {
            let axis = qa.rotate(Vec3::X);
            let ref_y = qa.rotate(Vec3::Y);
            draw_arrow_3d(p, p + axis * 0.25, AXIS_X, sink);
            draw_angle_arc_3d(p, axis, ref_y, lo, hi, 0.35, sink);
            sink.line(p, p + qb.rotate(Vec3::Y) * 0.3, JOINT);
        }
        JointKind3d::Prismatic(Some((lo, hi)), _) => {
            let axis = qa.rotate(Vec3::X);
            let tick = qa.rotate(Vec3::Y) * 0.08;
            let a_pt = p + axis * lo;
            let b_pt = p + axis * hi;
            sink.line(a_pt, b_pt, JOINT_LIMIT);
            sink.line(a_pt - tick, a_pt + tick, JOINT_LIMIT);
            sink.line(b_pt - tick, b_pt + tick, JOINT_LIMIT);
            sink.point(q, 3.0, JOINT_LIMIT);
        }
        JointKind3d::Distance(min_d, max_d) => {
            let dir = (q - p).normalize_or_zero();
            let dir = if dir == Vec3::ZERO { Vec3::X } else { dir };
            let side = dir
                .cross(if abs_f32(dir.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero()
                * 0.06;
            let lo_pt = p + dir * min_d;
            let hi_pt = p + dir * max_d;
            sink.line(lo_pt, hi_pt, JOINT_LIMIT);
            sink.line(lo_pt - side, lo_pt + side, JOINT_LIMIT);
            sink.line(hi_pt - side, hi_pt + side, JOINT_LIMIT);
        }
        JointKind3d::SwingTwist(st) => {
            draw_swing_cone_3d(
                p,
                qa,
                qb,
                st.normal_half_cone_angle,
                st.plane_half_cone_angle,
                0.35,
                sink,
            );
            if let AngularLimitRange3d::Limited(lo, hi) =
                normalize_angular_limits(st.twist_min, st.twist_max)
            {
                draw_angle_arc_3d(
                    p,
                    qa.rotate(Vec3::X),
                    qa.rotate(Vec3::Y),
                    lo,
                    hi,
                    0.22,
                    sink,
                );
            }
        }
        JointKind3d::Generic6Dof(axes) => {
            let basis = [Vec3::X, Vec3::Y, Vec3::Z];
            for (k, &axis_rule) in axes[..3].iter().enumerate() {
                if let JointAxis3d::Limited(lo, hi) = axis_rule {
                    let dir = qa.rotate(basis[k]);
                    let perp = qa.rotate(basis[(k + 1) % 3]) * 0.06;
                    let a_pt = p + dir * lo;
                    let b_pt = p + dir * hi;
                    sink.line(a_pt, b_pt, JOINT_LIMIT);
                    sink.line(a_pt - perp, a_pt + perp, JOINT_LIMIT);
                    sink.line(b_pt - perp, b_pt + perp, JOINT_LIMIT);
                }
            }
            for (k, &axis_rule) in axes[3..6].iter().enumerate() {
                if let JointAxis3d::Limited(lo, hi) = axis_rule {
                    let axis = qa.rotate(basis[k]);
                    let ref_dir = qa.rotate(basis[(k + 1) % 3]);
                    draw_angle_arc_3d(p, axis, ref_dir, lo, hi, 0.28, sink);
                }
            }
        }
        _ => {}
    }
}

fn draw_bounds_3d(b: Aabb3, color: u32, sink: &mut dyn DebugDraw3d) {
    box_edges(b, |a, b| sink.line(a, b, color));
}
fn box_edges(b: Aabb3, mut line: impl FnMut(Vec3, Vec3)) {
    let p = |i: usize| {
        Vec3::new(
            if i & 1 == 0 { b.min.x } else { b.max.x },
            if i & 2 == 0 { b.min.y } else { b.max.y },
            if i & 4 == 0 { b.min.z } else { b.max.z },
        )
    };
    for i in 0..8 {
        for k in [1, 2, 4] {
            if i & k == 0 {
                line(p(i), p(i | k));
            }
        }
    }
}
fn ring(c: Vec3, x: Vec3, y: Vec3, line: &mut impl FnMut(Vec3, Vec3)) {
    let mut last = c + x;
    for i in 1..=24 {
        let (s, t) = sin_cos(i as f32 * (TAU / 24.0));
        let p = c + x * t + y * s;
        line(last, p);
        last = p;
    }
}
fn solid_3d(
    shape: &Shape3d,
    tf: Transform3,
    color: u32,
    halfspace_normal_line: bool,
    sink: &mut dyn DebugDraw3d,
) {
    let mut tri = |a: Vec3, b: Vec3, c: Vec3| {
        sink.triangle(
            tf.transform_point(a),
            tf.transform_point(b),
            tf.transform_point(c),
            color,
        );
    };
    match shape {
        Shape3d::Scaled(s) => solid_3d(s.shape(), tf, color, halfspace_normal_line, sink),
        Shape3d::OffsetCenterOfMass(o) => {
            solid_3d(o.inner(), tf, color, halfspace_normal_line, sink)
        }
        Shape3d::Empty(_) => {}
        Shape3d::HalfSpace(h) => {
            let p = h.normal * h.offset;
            let x = h
                .normal
                .cross(if abs_f32(h.normal.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            let y = h.normal.cross(x);
            let steps = 16usize;
            let r = 2.0_f32;
            let mut prev = p + x * r;
            for i in 1..=steps {
                let (s, c) = sin_cos(i as f32 * (TAU / steps as f32));
                let next = p + (x * c + y * s) * r;
                tri(p, prev, next);
                prev = next;
            }
            if halfspace_normal_line {
                sink.line(
                    tf.transform_point(p),
                    tf.transform_point(p + h.normal),
                    color,
                );
            }
        }
        Shape3d::Box(b) => {
            let h = b.half_extents;
            let v = [
                Vec3::new(-h.x, -h.y, -h.z),
                Vec3::new(h.x, -h.y, -h.z),
                Vec3::new(h.x, h.y, -h.z),
                Vec3::new(-h.x, h.y, -h.z),
                Vec3::new(-h.x, -h.y, h.z),
                Vec3::new(h.x, -h.y, h.z),
                Vec3::new(h.x, h.y, h.z),
                Vec3::new(-h.x, h.y, h.z),
            ];
            for [i0, i1, i2, i3] in [
                [4, 5, 6, 7], // +Z
                [1, 0, 3, 2], // -Z
                [5, 1, 2, 6], // +X
                [0, 4, 7, 3], // -X
                [7, 6, 2, 3], // +Y
                [0, 1, 5, 4], // -Y
            ] {
                tri(v[i0], v[i1], v[i2]);
                tri(v[i0], v[i2], v[i3]);
            }
        }
        Shape3d::Sphere(s) => {
            let rings = 6usize;
            let sectors = 12usize;
            let top = s.center + Vec3::Y * s.radius;
            let bot = s.center - Vec3::Y * s.radius;
            let pt = |ring: usize, sec: usize| -> Vec3 {
                let lat = -0.5 * PI + PI * (ring as f32 / rings as f32);
                let (sl, cl) = sin_cos(lat);
                let lon = (sec % sectors) as f32 * (TAU / sectors as f32);
                let (so, co) = sin_cos(lon);
                s.center + Vec3::new(cl * co, sl, cl * so) * s.radius
            };
            for r in 0..rings {
                for sec in 0..sectors {
                    let next = (sec + 1) % sectors;
                    if r == 0 {
                        tri(bot, pt(1, sec), pt(1, next));
                    } else if r + 1 == rings {
                        tri(pt(r, sec), top, pt(r, next));
                    } else {
                        let p00 = pt(r, sec);
                        let p01 = pt(r, next);
                        let p10 = pt(r + 1, sec);
                        let p11 = pt(r + 1, next);
                        tri(p00, p10, p11);
                        tri(p00, p11, p01);
                    }
                }
            }
        }
        Shape3d::Cylinder(c) => {
            let sectors = 12usize;
            let top = Vec3::Y * c.half_height;
            let bot = -Vec3::Y * c.half_height;
            let ring_pt = |y: f32, sec: usize| -> Vec3 {
                let (so, co) = sin_cos((sec % sectors) as f32 * (TAU / sectors as f32));
                Vec3::new(co * c.radius, y, so * c.radius)
            };
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let b0 = ring_pt(-c.half_height, sec);
                let b1 = ring_pt(-c.half_height, next);
                let t0 = ring_pt(c.half_height, sec);
                let t1 = ring_pt(c.half_height, next);
                tri(b0, t0, t1);
                tri(b0, t1, b1);
                tri(top, t1, t0);
                tri(bot, b0, b1);
            }
        }
        Shape3d::TaperedCylinder(c) => {
            let sectors = 12usize;
            let top = Vec3::Y * c.half_height;
            let bot = -Vec3::Y * c.half_height;
            let ring_pt = |y: f32, r: f32, sec: usize| -> Vec3 {
                let (so, co) = sin_cos((sec % sectors) as f32 * (TAU / sectors as f32));
                Vec3::new(co * r, y, so * r)
            };
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let b0 = ring_pt(-c.half_height, c.bottom_radius, sec);
                let b1 = ring_pt(-c.half_height, c.bottom_radius, next);
                let t0 = ring_pt(c.half_height, c.top_radius, sec);
                let t1 = ring_pt(c.half_height, c.top_radius, next);
                if c.top_radius > 0.0 && c.bottom_radius > 0.0 {
                    tri(b0, t0, t1);
                    tri(b0, t1, b1);
                    tri(top, t1, t0);
                    tri(bot, b0, b1);
                } else if c.top_radius == 0.0 {
                    tri(b0, top, b1);
                    tri(bot, b0, b1);
                } else {
                    tri(bot, t0, t1);
                    tri(top, t1, t0);
                }
            }
        }
        Shape3d::Capsule(c) => {
            if c.a == c.b {
                return solid_3d(
                    &Shape3d::Sphere(Sphere3d {
                        center: c.a,
                        radius: c.radius,
                    }),
                    tf,
                    color,
                    halfspace_normal_line,
                    sink,
                );
            }
            let axis = (c.b - c.a).normalize_or_zero();
            let x = axis
                .cross(if abs_f32(axis.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            let y = axis.cross(x);
            let sectors = 12usize;
            let cap_bands = 3usize;
            let r = c.radius;
            let dir = |sec: usize| -> Vec3 {
                let (s, co) = sin_cos((sec % sectors) as f32 * (TAU / sectors as f32));
                x * co + y * s
            };
            let cap_pt = |center: Vec3, pole: Vec3, band: usize, sec: usize| -> Vec3 {
                let lat = (band as f32 / cap_bands as f32) * (0.5 * PI);
                let (sl, cl) = sin_cos(lat);
                center + (dir(sec) * cl + pole * sl) * r
            };
            let top_pole = c.b + axis * r;
            let bot_pole = c.a - axis * r;
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let a0 = c.a + dir(sec) * r;
                let a1 = c.a + dir(next) * r;
                let b0 = c.b + dir(sec) * r;
                let b1 = c.b + dir(next) * r;
                tri(a0, a1, b1);
                tri(a0, b1, b0);
                // Top hemisphere (+axis)
                for band in 0..cap_bands {
                    let p00 = cap_pt(c.b, axis, band, sec);
                    let p01 = cap_pt(c.b, axis, band, next);
                    if band + 1 == cap_bands {
                        tri(p00, p01, top_pole);
                    } else {
                        let p10 = cap_pt(c.b, axis, band + 1, sec);
                        let p11 = cap_pt(c.b, axis, band + 1, next);
                        tri(p00, p01, p11);
                        tri(p00, p11, p10);
                    }
                }
                // Bottom hemisphere (-axis)
                for band in 0..cap_bands {
                    let hi0 = cap_pt(c.a, -axis, band, sec);
                    let hi1 = cap_pt(c.a, -axis, band, next);
                    if band + 1 == cap_bands {
                        tri(bot_pole, hi1, hi0);
                    } else {
                        let lo0 = cap_pt(c.a, -axis, band + 1, sec);
                        let lo1 = cap_pt(c.a, -axis, band + 1, next);
                        tri(lo0, lo1, hi1);
                        tri(lo0, hi1, hi0);
                    }
                }
            }
        }
        Shape3d::TaperedCapsule(c) => {
            let v = c.b - c.a;
            let length = v.length();
            let dr = c.radius_b - c.radius_a;
            if length <= abs_f32(dr) {
                let (center, radius) = if dr > 0.0 {
                    (c.b, c.radius_b)
                } else {
                    (c.a, c.radius_a)
                };
                return solid_3d(
                    &Shape3d::Sphere(Sphere3d { center, radius }),
                    tf,
                    color,
                    halfspace_normal_line,
                    sink,
                );
            }
            let axis = v.normalize_or_zero();
            let x = axis
                .cross(if abs_f32(axis.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            let y = axis.cross(x);
            let k = dr / length;
            let s = sqrt_f32(max_f32(0.0, 1.0 - k * k));
            let sectors = 12usize;
            let cap_bands = 3usize;
            let tang_n = |sec: usize| -> Vec3 {
                let (sn, cn) = sin_cos((sec % sectors) as f32 * (TAU / sectors as f32));
                (x * cn + y * sn) * s - axis * k
            };
            let cap_pt = |center: Vec3, r: f32, pole: Vec3, band: usize, sec: usize| -> Vec3 {
                let t = band as f32 / cap_bands as f32;
                let n = tang_n(sec);
                center + (n * (1.0 - t) + pole * t).normalize_or_zero() * r
            };
            let top_pole = c.b + axis * c.radius_b;
            let bot_pole = c.a - axis * c.radius_a;
            for sec in 0..sectors {
                let next = (sec + 1) % sectors;
                let a0 = c.a + tang_n(sec) * c.radius_a;
                let a1 = c.a + tang_n(next) * c.radius_a;
                let b0 = c.b + tang_n(sec) * c.radius_b;
                let b1 = c.b + tang_n(next) * c.radius_b;
                tri(a0, a1, b1);
                tri(a0, b1, b0);
                // Top cap (+axis)
                for band in 0..cap_bands {
                    let p00 = cap_pt(c.b, c.radius_b, axis, band, sec);
                    let p01 = cap_pt(c.b, c.radius_b, axis, band, next);
                    if band + 1 == cap_bands {
                        tri(p00, p01, top_pole);
                    } else {
                        let p10 = cap_pt(c.b, c.radius_b, axis, band + 1, sec);
                        let p11 = cap_pt(c.b, c.radius_b, axis, band + 1, next);
                        tri(p00, p01, p11);
                        tri(p00, p11, p10);
                    }
                }
                // Bottom cap (-axis)
                for band in 0..cap_bands {
                    let hi0 = cap_pt(c.a, c.radius_a, -axis, band, sec);
                    let hi1 = cap_pt(c.a, c.radius_a, -axis, band, next);
                    if band + 1 == cap_bands {
                        tri(bot_pole, hi1, hi0);
                    } else {
                        let lo0 = cap_pt(c.a, c.radius_a, -axis, band + 1, sec);
                        let lo1 = cap_pt(c.a, c.radius_a, -axis, band + 1, next);
                        tri(lo0, lo1, hi1);
                        tri(lo0, hi1, hi0);
                    }
                }
            }
        }
        Shape3d::ConvexHull(h) => {
            let verts = h.vertices();
            for fi in 0..h.faces().len() {
                let mut it = h.face_vertex_indices(fi);
                let Some(i0) = it.next() else { continue };
                let Some(mut prev) = it.next() else { continue };
                let v0 = verts[i0 as usize];
                for cur in it {
                    tri(v0, verts[prev as usize], verts[cur as usize]);
                    prev = cur;
                }
            }
        }
        Shape3d::TriMesh(m) => {
            for face in m.indices() {
                let [a, b, c] = face.map(|i| m.vertices()[i as usize]);
                tri(a, b, c);
            }
        }
        Shape3d::Voxels(v) => v.visit_triangles(|_, [a, b, c]| tri(a, b, c)),
        Shape3d::HeightField(h) => {
            for z in 0..h.rows().saturating_sub(1) {
                for x in 0..h.cols().saturating_sub(1) {
                    for t in 0..2 {
                        if let Some([a, b, c]) = h.triangle(x, z, t) {
                            tri(a, b, c);
                        }
                    }
                }
            }
        }
    }
}

fn wire(shape: &Shape3d, tf: Transform3, color: u32, sink: &mut dyn DebugDraw3d) {
    let mut line = |a, b| sink.line(tf.transform_point(a), tf.transform_point(b), color);
    match shape {
        Shape3d::Scaled(s) => wire(s.shape(), tf, color, sink),
        Shape3d::OffsetCenterOfMass(o) => wire(o.inner(), tf, color, sink),
        Shape3d::Empty(e) => {
            let c = e.center_of_mass;
            let r = 0.08;
            line(c - Vec3::X * r, c + Vec3::X * r);
            line(c - Vec3::Y * r, c + Vec3::Y * r);
            line(c - Vec3::Z * r, c + Vec3::Z * r);
        }
        Shape3d::TaperedCylinder(c) => {
            let bot = -Vec3::Y * c.half_height;
            let top = Vec3::Y * c.half_height;
            if c.bottom_radius > 0.0 {
                ring(
                    bot,
                    Vec3::X * c.bottom_radius,
                    Vec3::Z * c.bottom_radius,
                    &mut line,
                );
            }
            if c.top_radius > 0.0 {
                ring(
                    top,
                    Vec3::X * c.top_radius,
                    Vec3::Z * c.top_radius,
                    &mut line,
                );
            }
            for d in [Vec3::X, Vec3::Z, -Vec3::X, -Vec3::Z] {
                line(bot + d * c.bottom_radius, top + d * c.top_radius);
            }
        }
        Shape3d::HalfSpace(h) => {
            let p = h.normal * h.offset;
            let x = h
                .normal
                .cross(if abs_f32(h.normal.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            ring(p, x, h.normal.cross(x), &mut line);
            line(p, p + h.normal);
        }
        Shape3d::TaperedCapsule(c) => {
            let v = c.b - c.a;
            let length = v.length();
            let dr = c.radius_b - c.radius_a;
            if length <= abs_f32(dr) {
                let (center, radius) = if dr > 0.0 {
                    (c.b, c.radius_b)
                } else {
                    (c.a, c.radius_a)
                };
                return wire(
                    &Shape3d::Sphere(Sphere3d { center, radius }),
                    tf,
                    color,
                    sink,
                );
            }
            let axis = v.normalize_or_zero();
            let x = axis
                .cross(if abs_f32(axis.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero();
            let y = axis.cross(x);
            let k = dr / length;
            let s = sqrt_f32(1.0 - k * k);
            for (p, r, pole) in [(c.a, c.radius_a, -axis), (c.b, c.radius_b, axis)] {
                ring(p - axis * (r * k), x * (s * r), y * (s * r), &mut line);
                for dir in [x, y, -x, -y] {
                    let n = dir * s - axis * k;
                    let mut last = p + n * r;
                    for i in 1..=12 {
                        let t = i as f32 / 12.0;
                        let next = p + (n * (1.0 - t) + pole * t).normalize_or_zero() * r;
                        line(last, next);
                        last = next;
                    }
                }
            }
            for dir in [x, y, -x, -y] {
                let n = dir * s - axis * k;
                line(c.a + n * c.radius_a, c.b + n * c.radius_b)
            }
        }
        Shape3d::Box(b) => box_edges(Aabb3::new(-b.half_extents, b.half_extents), line),
        Shape3d::Sphere(s) => {
            for (x, y) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
                ring(s.center, x * s.radius, y * s.radius, &mut line);
            }
        }
        Shape3d::Capsule(_) | Shape3d::Cylinder(_) => {
            let (a, b, r, round) = match shape {
                Shape3d::Capsule(c) => (c.a, c.b, c.radius, true),
                Shape3d::Cylinder(c) => (
                    -Vec3::Y * c.half_height,
                    Vec3::Y * c.half_height,
                    c.radius,
                    false,
                ),
                _ => return,
            };
            let axis = if a == b {
                Vec3::Y
            } else {
                (b - a).normalize_or_zero()
            };
            let x = axis
                .cross(if abs_f32(axis.x) < 0.9 {
                    Vec3::X
                } else {
                    Vec3::Z
                })
                .normalize_or_zero()
                * r;
            let y = axis.cross(x);
            for (c, n) in [(a, -axis), (b, axis)] {
                ring(c, x, y, &mut line);
                if round {
                    for v in [x, y] {
                        let mut last = c + v;
                        for i in 1..=12 {
                            let (s, t) = sin_cos(i as f32 * (PI / 12.0));
                            let p = c + v * t + n * (s * r);
                            line(last, p);
                            last = p;
                        }
                    }
                }
            }
            for d in [x, y, -x, -y] {
                line(a + d, b + d);
            }
        }
        Shape3d::ConvexHull(h) => {
            for (i, e) in h.half_edges().iter().enumerate() {
                if i < e.twin as usize {
                    let twin = h.half_edges()[e.twin as usize];
                    line(
                        h.vertices()[e.origin as usize],
                        h.vertices()[twin.origin as usize],
                    );
                }
            }
        }
        Shape3d::TriMesh(m) => {
            for face in m.indices() {
                let [a, b, c] = face.map(|i| m.vertices()[i as usize]);
                line(a, b);
                line(b, c);
                line(c, a);
            }
        }
        Shape3d::Voxels(v) => v.visit_triangles(|_, [a, b, c]| {
            line(a, b);
            line(b, c);
            line(c, a);
        }),
        Shape3d::HeightField(h) => {
            for z in 0..h.rows().saturating_sub(1) {
                for x in 0..h.cols().saturating_sub(1) {
                    for t in 0..2 {
                        if let Some([a, b, c]) = h.triangle(x, z, t) {
                            line(a, b);
                            line(b, c);
                            line(c, a);
                        }
                    }
                }
            }
        }
    }
}
