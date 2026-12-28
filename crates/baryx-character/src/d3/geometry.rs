use super::CharacterPeer3d;
use super::scene::Scene3d;
use crate::{
    motion::{Hit, Rotation},
    state::*,
};
use alloc::vec::Vec;
use baryx_3d::{
    BackFaceMode, BodyId, BuoyancySurface3d, Capsule3d, ContactCollector3d, DVec3, PhysicsError,
    Quat, QueryFilter3d, QueryView3d, Shape3d, ShapeCastScratch3d, ShapeId, Sphere3d,
    TaperedCapsule3d, Transform3, Vec3, WorldPos3, WorldShapeCastHit3d,
};
use baryx_core::SensorMode;
use baryx_foundation::{
    hash::CanonicalHasher,
    math::{atan2, build_orthonormal_basis, max_f32},
};

pub(super) fn validate_rotation(q: Quat) -> Result<Quat> {
    finite(q.is_finite())?;
    check((q.dot(q) - 1.).abs() <= 1e-4)?;
    Ok(q.normalize().canonical_hemisphere())
}

pub(super) fn rotation_distance(a: Quat, b: Quat) -> f32 {
    let rel = a.inv_mul(b).canonical_hemisphere();
    let sin_half = Vec3::new(rel.x, rel.y, rel.z).length();
    2. * atan2(sin_half, rel.w.abs())
}

pub(super) fn validate_peers_3d<P: WorldPos3>(peers: &[CharacterPeer3d<'_, P>]) -> Result {
    let mut prev_id: Option<u64> = None;
    for peer in peers {
        if let Some(prev) = prev_id {
            if peer.id == prev {
                return Err(PhysicsError::DuplicateOrderKey);
            }
            check(peer.id > prev)?;
        }
        prev_id = Some(peer.id);
        finite(
            Position::finite(peer.position)
                && peer.rotation.is_finite()
                && peer.linear_velocity.is_finite()
                && peer.padding.is_finite()
                && peer.mass.is_finite(),
        )?;
        check(
            (peer.rotation.dot(peer.rotation) - 1.).abs() <= 1e-4
                && peer.padding >= 0.
                && peer.mass > 0.
                && !peer.shape.is_concave(),
        )?;
        peer.shape.validate()?;
    }
    Ok(())
}

pub(super) fn align_up(up: Vec3) -> Quat {
    let axis = Vec3::Y.cross(up);
    let length = axis.length();
    if length > 1e-8 {
        Quat::from_axis_angle(axis * (1. / length), atan2(length, up.y))
            .normalize()
            .canonical_hemisphere()
    } else if up.y < 0. {
        Quat::from_xyzw(1., 0., 0., 0.)
    } else {
        Quat::IDENTITY
    }
}

pub(super) fn bottom(shape: &Shape3d, rotation: Quat, up: Vec3) -> f32 {
    shape
        .compute_aabb(Transform3 {
            p: Vec3::ZERO,
            q: align_up(up).inv_mul(rotation).normalize(),
        })
        .min
        .y
}

pub(super) fn shape_center_local_3d(shape: &Shape3d) -> Vec3 {
    let aabb = shape.compute_aabb(Transform3::default());
    ((aabb.min + aabb.max) * 0.5).flush_subnormal()
}

pub(super) fn head_submerged_3d<P: WorldPos3>(
    shape: &Shape3d,
    position: P,
    rotation: Quat,
    shape_offset: Vec3,
    up: Vec3,
    surface: &BuoyancySurface3d<P>,
    head_height_fraction: f32,
) -> bool {
    let up_frame = align_up(up);
    let local_q = up_frame.inv_mul(rotation).normalize();
    let aabb = shape.compute_aabb(Transform3 {
        p: Vec3::ZERO,
        q: local_q,
    });
    let local_head = Vec3::new(
        (aabb.min.x + aabb.max.x) * 0.5,
        aabb.min.y + (aabb.max.y - aabb.min.y) * head_height_fraction,
        (aabb.min.z + aabb.max.z) * 0.5,
    );
    let head_offset =
        (rotation.rotate(shape_offset) + up_frame.rotate(local_head)).flush_subnormal();
    let head_pos = position.to_dvec3();
    let surf_pt = surface.surface_point.to_dvec3();
    let rel_head = DVec3::new(
        (head_pos.x - surf_pt.x) + f64::from(head_offset.x),
        (head_pos.y - surf_pt.y) + f64::from(head_offset.y),
        (head_pos.z - surf_pt.z) + f64::from(head_offset.z),
    );
    let n = surface.surface_normal;
    rel_head.x * f64::from(n.x) + rel_head.y * f64::from(n.y) + rel_head.z * f64::from(n.z) <= 0.0
}

pub(super) fn horiz_extent_3d(shape: &Shape3d, rotation: Quat, up: Vec3) -> f32 {
    let aabb = shape.compute_aabb(Transform3 {
        p: Vec3::ZERO,
        q: align_up(up).inv_mul(rotation).normalize(),
    });
    max_f32(aabb.max.x - aabb.min.x, aabb.max.z - aabb.min.z) * 0.5
}

pub(super) fn mid_up(shape: &Shape3d, rotation: Quat, up: Vec3) -> f32 {
    let aabb = shape.compute_aabb(Transform3 {
        p: Vec3::ZERO,
        q: align_up(up).inv_mul(rotation).normalize(),
    });
    (aabb.min.y + aabb.max.y) * 0.5
}

pub(super) fn shape_radius_3d(shape: &Shape3d) -> f32 {
    match shape.baked() {
        Shape3d::Sphere(s) => s.radius,
        Shape3d::Capsule(c) => c.radius + (c.b - c.a).length() * 0.5,
        Shape3d::TaperedCapsule(c) => max_f32(c.radius_a, c.radius_b) + (c.b - c.a).length() * 0.5,
        _ => {
            let aabb = shape.compute_aabb(Transform3::default());
            (aabb.max - aabb.min).length() * 0.5
        }
    }
}

pub(super) fn inflate_shape_3d(shape: &Shape3d, extra: f32) -> Option<Shape3d> {
    match shape.baked() {
        Shape3d::Sphere(s) => Some(Shape3d::Sphere(Sphere3d {
            center: s.center,
            radius: s.radius + extra,
        })),
        Shape3d::Capsule(c) => Some(Shape3d::Capsule(Capsule3d {
            a: c.a,
            b: c.b,
            radius: c.radius + extra,
        })),
        Shape3d::TaperedCapsule(t) => Some(Shape3d::TaperedCapsule(TaperedCapsule3d {
            a: t.a,
            b: t.b,
            radius_a: t.radius_a + extra,
            radius_b: t.radius_b + extra,
        })),
        _ => None,
    }
}

// Pivot casts have no extra-radius parameter. Prefer adding the spherical
// margin to either rounded shape before falling back to a padded peer.
pub(super) fn padded_pivot_peer(
    shape: &Shape3d,
    extra: f32,
    cache: &mut Vec<(Shape3d, f32, Shape3d)>,
    used: &mut usize,
) -> Result<Shape3d> {
    use alloc::sync::Arc;
    use baryx_geom3d::{ConvexHull3d, TaperedCylinder3d};
    let padded = match shape.baked() {
        Shape3d::Cylinder(c) => Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(
            c.half_height + extra,
            c.radius + extra,
            c.radius + extra,
            extra,
        )?),
        Shape3d::TaperedCylinder(c) => {
            let slope = (c.top_radius - c.bottom_radius) / (2. * c.half_height);
            let side = extra * Vec3::new(1., slope, 0.).length();
            Shape3d::TaperedCylinder(TaperedCylinder3d::try_new(
                c.half_height + extra,
                c.top_radius + side + extra * slope,
                c.bottom_radius + side - extra * slope,
                c.convex_radius + extra,
            )?)
        }
        source @ (Shape3d::Box(_) | Shape3d::ConvexHull(_)) => {
            // Preserve rounded corners and reuse immutable cores in peer order.
            let index = *used;
            *used += 1;
            if let Some((old, radius, padded)) = cache.get(index)
                && *radius == extra
                && match (old, source) {
                    (Shape3d::Box(a), Shape3d::Box(b)) => a == b,
                    (Shape3d::ConvexHull(a), Shape3d::ConvexHull(b)) => Arc::ptr_eq(a, b),
                    _ => false,
                }
            {
                return Ok(padded.clone());
            }
            let box_hull;
            let h = match source {
                Shape3d::Box(b) => {
                    box_hull = ConvexHull3d::from_box(b.half_extents)?;
                    &box_hull
                }
                Shape3d::ConvexHull(h) => h.as_ref(),
                _ => return Err(PhysicsError::InvalidParameter),
            };
            let (indices, counts) = h.face_loops_flat();
            let padded = Shape3d::ConvexHull(Arc::new(ConvexHull3d::from_verified_topology(
                h.vertices(),
                &indices,
                &counts,
                h.radius() + extra,
            )?));
            let entry = (source.clone(), extra, padded.clone());
            if let Some(slot) = cache.get_mut(index) {
                *slot = entry;
            } else {
                cache.push(entry);
            }
            padded
        }
        _ => return Err(PhysicsError::InvalidParameter),
    };
    Ok(padded)
}

pub(super) fn conveyor_velocity_3d<P: WorldPos3>(
    query: &QueryView3d<'_, P>,
    contact: CharacterContact<Vec3, P>,
) -> Vec3 {
    if contact.peer.is_some() {
        return Vec3::ZERO;
    }
    let Some(desc) = descriptor(query, contact.shape) else {
        return Vec3::ZERO;
    };
    if desc.tangent_speed == 0. || !desc.tangent_speed.is_finite() {
        return Vec3::ZERO;
    }
    let n = contact.surface_normal.normalize_or_zero();
    if n == Vec3::ZERO {
        return Vec3::ZERO;
    }
    (build_orthonormal_basis(n).0 * desc.tangent_speed).flush_subnormal()
}

pub(super) fn merge_proxy_filter_3d(
    mut filter: QueryFilter3d,
    proxy: Option<BodyId>,
    back_face_mode: BackFaceMode,
) -> (QueryFilter3d, Option<BodyId>) {
    if back_face_mode == BackFaceMode::IgnoreBackFaces {
        filter.back_face_mode = BackFaceMode::IgnoreBackFaces;
    }
    let mut overflow_excluded = None;
    if let Some(proxy_id) = proxy {
        // Place BOTH proxy AND user exclude_body into QueryFilter3d BEFORE narrowphase and
        // InternalEdgeRemovingCollector3d so an excluded platform never welds away a neighbor (CPR-P1-11).
        if filter.exclude_body.is_none() || filter.exclude_body == Some(proxy_id) {
            filter.exclude_body = Some(proxy_id);
        } else if filter.excluded_bodies.contains(&Some(proxy_id)) {
            // Already excluded inline.
        } else if let Some(slot) = filter.excluded_bodies.iter_mut().find(|s| s.is_none()) {
            *slot = Some(proxy_id);
        } else {
            overflow_excluded = filter.exclude_body;
            filter.exclude_body = Some(proxy_id);
        }
    }
    (filter, overflow_excluded)
}

pub(super) fn profile(shape: Shape3d) -> Result<Profile<Shape3d>> {
    check(!shape.is_concave())?;
    shape.validate()?;
    let bounds = shape.compute_aabb(Transform3::default());
    finite(
        bounds.min.is_finite()
            && bounds.max.is_finite()
            && (bounds.max - bounds.min).length_squared().is_finite(),
    )?;
    let mut digest = CanonicalHasher::new("baryx.character.shape.3d.v1");
    match shape.baked() {
        Shape3d::Sphere(sphere) => {
            digest.word(0);
            Vector::write(sphere.center, &mut digest);
            digest.float(sphere.radius);
        }
        Shape3d::Box(bbox) => {
            digest.word(1);
            Vector::write(bbox.half_extents, &mut digest);
        }
        Shape3d::Capsule(capsule) => {
            digest.word(2);
            Vector::write(capsule.a, &mut digest);
            Vector::write(capsule.b, &mut digest);
            digest.float(capsule.radius);
        }
        Shape3d::Cylinder(cylinder) => {
            digest.word(3);
            digest.float(cylinder.half_height);
            digest.float(cylinder.radius);
        }
        Shape3d::ConvexHull(hull) => {
            digest.word(4);
            digest.float(hull.radius());
            digest.word(hull.vertices().len() as u32);
            for &vertex in hull.vertices() {
                Vector::write(vertex, &mut digest);
            }
            digest.word(hull.faces().len() as u32);
            for (face, plane) in hull.faces().iter().zip(hull.planes()) {
                digest.word(u32::from(face.first_edge));
                digest.word(u32::from(face.edge_count));
                Vector::write(plane.normal, &mut digest);
                digest.float(plane.offset);
            }
            digest.word(hull.half_edges().len() as u32);
            for edge in hull.half_edges() {
                for value in [edge.next, edge.twin, edge.origin, edge.face] {
                    digest.word(u32::from(value));
                }
            }
        }
        Shape3d::TaperedCapsule(tc) => {
            digest.word(5);
            Vector::write(tc.a, &mut digest);
            Vector::write(tc.b, &mut digest);
            digest.float(tc.radius_a);
            digest.float(tc.radius_b);
        }
        Shape3d::TaperedCylinder(c) => {
            digest.word(6);
            digest.float(c.half_height);
            digest.float(c.top_radius);
            digest.float(c.bottom_radius);
            digest.float(c.convex_radius);
        }
        _ => return Err(PhysicsError::InvalidParameter),
    }
    Ok(Profile {
        shape,
        digest: digest.finalize(),
    })
}

pub(super) struct QueryScratch3d<P> {
    pub(super) collector: ContactCollector3d,
    pub(super) casts: ShapeCastScratch3d,
    pub(super) hits: Vec<WorldShapeCastHit3d<P>>,
    pub(super) excluded: Vec<ShapeId>,
    pub(super) links: Vec<(baryx_3d::ArticulationLinkId, ShapeId, Transform3)>,
    pub(super) articulation_response: baryx_3d::ArticulationResponseScratch,
    pub(super) padded_hulls: Vec<(Shape3d, f32, Shape3d)>,
    pub(super) saved_contacts: ActiveContacts<Vec3, P>,
}

impl<P> Default for QueryScratch3d<P> {
    fn default() -> Self {
        Self {
            collector: ContactCollector3d::default(),
            casts: ShapeCastScratch3d::default(),
            hits: Vec::new(),
            excluded: Vec::new(),
            links: Vec::new(),
            articulation_response: baryx_3d::ArticulationResponseScratch::default(),
            padded_hulls: Vec::new(),
            saved_contacts: ActiveContacts::new(),
        }
    }
}

impl<P: WorldPos3> QueryScratch3d<P> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind<'a>(
        &'a mut self,
        query: &'a QueryView3d<'_, P>,
        shape: &'a Shape3d,
        rotation: Quat,
        shape_offset: Vec3,
        filter: QueryFilter3d,
        back_face_mode: BackFaceMode,
        enhanced_internal_edge_removal: bool,
        proxy: Option<BodyId>,
        peers: &'a [CharacterPeer3d<'a, P>],
        self_peer_id: Option<u64>,
    ) -> Scene3d<'a, P> {
        let (effective_filter, overflow_excluded) =
            merge_proxy_filter_3d(filter, proxy, back_face_mode);
        let solid_filter = QueryFilter3d {
            sensor_mode: SensorMode::Exclude,
            ..effective_filter
        };
        Scene3d {
            query,
            shape,
            rotation,
            shape_offset,
            filter: effective_filter,
            solid_filter,
            back_face_mode,
            enhanced_internal_edge_removal,
            overflow_excluded,
            peers,
            self_peer_id,
            peer_elapsed: 0.,
            peer_duration: 0.,
            scratch: self,
        }
    }
}

impl Rotation<Vec3> for Quat {
    const IDENTITY: Self = Self::IDENTITY;

    fn compose(self, rhs: Self) -> Self {
        (self * rhs).normalize().canonical_hemisphere()
    }

    fn inverse(self) -> Self {
        self.conjugate()
    }

    fn apply(self, vector: Vec3) -> Vec3 {
        self.rotate(vector)
    }

    fn interpolate(self, fraction: f32) -> Self {
        let axis = Vec3::new(self.x, self.y, self.z);
        let sine = axis.length();
        if sine > 0. {
            Self::from_axis_angle(axis * (1. / sine), 2. * atan2(sine, self.w) * fraction)
        } else {
            Self::IDENTITY
        }
    }
}

pub(super) fn lift<P: WorldPos3>(
    query: &QueryView3d<'_, P>,
    hit: WorldShapeCastHit3d<P>,
) -> Hit<Vec3, P> {
    let is_sensor = query.shape(hit.shape).is_some_and(|desc| desc.is_sensor);
    Hit {
        fraction: hit.fraction,
        status: hit.status.into(),
        contact: CharacterContact {
            body: hit.body,
            shape: hit.shape,
            peer: None,
            subshape: hit.subshape,
            material: u32::from(hit.material),
            position: hit.witness_target,
            normal: hit.contact_normal,
            surface_normal: hit.surface_normal,
            velocity: Vec3::ZERO,
            separation: hit.separation,
            is_sensor,
            can_push_character: !is_sensor,
            can_receive_impulses: !is_sensor,
            had_collision: false,
        },
    }
}

// Link colliders occupy a separate even-generation handle space. A tree callback
// body alone cannot distinguish its links. Mirror the collider key in the motion
// solver's body slot so it is reversible and never resolves as a rigid body.
pub(super) fn link_body(shape: ShapeId) -> BodyId {
    BodyId::from_raw(shape.index, shape.generation)
}

pub(super) fn link_id<P: WorldPos3>(
    world: &baryx_3d::World3dCore<P>,
    body: BodyId,
) -> Option<baryx_3d::ArticulationLinkId> {
    if body.generation & 1 != 0 || body.is_null() {
        return None;
    }
    world
        .articulation_shape(ShapeId::from_raw(body.index, body.generation))
        .map(|(id, _)| id)
}

pub(super) fn descriptor<P: WorldPos3>(
    world: &baryx_3d::World3dCore<P>,
    shape: ShapeId,
) -> Option<&baryx_3d::ShapeDesc3d> {
    if shape.generation & 1 == 0 {
        world.articulation_shape(shape).map(|(_, desc)| desc)
    } else {
        world.shape(shape)
    }
}

pub(super) fn material(shape: &Shape3d, sub: u32, fallback: u16) -> u32 {
    let id = match shape.baked() {
        Shape3d::TriMesh(mesh) => mesh.surface_by_subshape(sub).map(|(_, id)| id),
        Shape3d::HeightField(g) => g
            .decode_subshape_id(sub)
            .map(|(x, z, _)| g.cell_material(x, z)),
        Shape3d::Voxels(g) => g
            .decode_subshape_id(sub)
            .map(|(x, y, z, _, _)| g.cell_material(x, y, z)),
        _ => None,
    };
    u32::from(id.filter(|&id| id != 0).unwrap_or(fallback))
}

impl<P: WorldPos3> CharacterContact<Vec3, P> {
    /// Resolve this contact's live owner, including a specific articulated link.
    pub fn target_3d(&self, world: &baryx_3d::World3dCore<P>) -> Option<baryx_3d::QueryTarget3d> {
        use baryx_3d::QueryTarget3d;
        if self.peer.is_some() {
            return None;
        }
        if self.shape.generation & 1 == 0 {
            world
                .articulation_shape(self.shape)
                .map(|(id, _)| QueryTarget3d::ArticulationLink(id))
        } else {
            world.shape_owner(self.shape).map(QueryTarget3d::RigidBody)
        }
    }

    /// Resolve registered surface friction or the fixture's fallback coefficient.
    pub fn friction_3d(&self, world: &baryx_3d::World3dCore<P>) -> Option<f32> {
        let desc = descriptor(world, self.shape)?;
        Some(
            world
                .material(u16::try_from(self.material).ok()?)
                .map_or(desc.friction, |m| m.friction),
        )
    }
}
