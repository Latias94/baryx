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

mod debug_draw;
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
        s.broadphase_node_count = self.layers.awake.committed().nodes().len()
            + self.layers.sleeping.committed().nodes().len()
            + self.layers.static_tree.committed().nodes().len()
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
    pub(super) fn visit_relative_contacts_with_bodies(
        &self,
        origin: DVec3,
        mut f: impl FnMut(&Pair, Option<usize>, &Manifold3d),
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
                        p.normal_impulse = w.reported[i];
                        p.feature_id = FeatureId3d(w.ids[i]);
                    }
                    let active = ::core::ptr::eq(c, &self.s.contacts) && pair.sensor.is_none();
                    f(pair, active.then_some(pair.start + patch), &m);
                }
            }
        }
    }
    /// Visit published world-space nodes of all three spatial layers and the static chunk directory.
    pub fn visit_bvh_nodes(&self, mut f: impl FnMut(&Bvh4Node3d)) {
        for tree in [
            self.layers.awake.committed(),
            self.layers.sleeping.committed(),
            self.layers.static_tree.committed(),
            &self.s.chunks.tree,
        ] {
            for node in tree.nodes() {
                f(node);
            }
        }
    }
}

#[test]
fn inspect_uses_reported_impulse() {
    let mut w = World3d::new();
    for p in [Vec3::ZERO, Vec3::Y] {
        let b = w.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
        w.attach_shape(
            b,
            ShapeDesc3d::new(Shape3d::Sphere(Sphere3d::try_new(0.6).unwrap())),
        )
        .unwrap();
    }
    w.step(1. / 60.).unwrap();
    w.s.contacts.warm_mut(0)[0].reported[0] = 17.;
    let mut impulse = 0.;
    w.visit_contact_manifolds(|_, _, m| impulse = m.points[0].normal_impulse);
    assert_eq!(impulse, 17.);
}
