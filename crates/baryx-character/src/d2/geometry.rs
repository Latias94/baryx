use super::CharacterPeer2d;
use crate::{
    motion::{Hit, Rotation},
    state::*,
};
use alloc::vec::Vec;
use baryx_2d::{
    BuoyancySurface2d, InternalEdgeRemovingCollector2d, QueryFilter2d, WorldShapeCastHit2d,
    geom::{Capsule2d, Circle2d, Shape2d},
};
use baryx_foundation::{
    error::PhysicsError,
    hash::CanonicalHasher,
    id::BodyId,
    math::{DVec2, Rot2, Transform2, Vec2, atan2},
};

pub(super) fn rotation_valid(rotation: Rot2) -> bool {
    (rotation.cos * rotation.cos + rotation.sin * rotation.sin - 1.).abs() <= 1e-4
}

pub(super) fn validate_rotation(rotation: Rot2) -> Result<Rot2> {
    finite(rotation.is_finite())?;
    check(rotation_valid(rotation))?;
    Ok(rotation.normalize())
}

pub(super) fn rotation_distance(a: Rot2, b: Rot2) -> f32 {
    let rel = Rot2 {
        cos: a.cos * b.cos + a.sin * b.sin,
        sin: a.cos * b.sin - a.sin * b.cos,
    };
    atan2(rel.sin, rel.cos).abs()
}

impl Rotation<Vec2> for Rot2 {
    const IDENTITY: Self = Self::IDENTITY;

    fn compose(self, rhs: Self) -> Self {
        (self * rhs).normalize()
    }

    fn inverse(self) -> Self {
        Self {
            cos: self.cos,
            sin: -self.sin,
        }
    }

    fn apply(self, vector: Vec2) -> Vec2 {
        self.rotate(vector)
    }

    fn interpolate(self, fraction: f32) -> Self {
        Self::from_radians(atan2(self.sin, self.cos) * fraction)
    }
}

pub(super) fn align_up(up: Vec2) -> Rot2 {
    if up == Vec2::ZERO {
        Rot2::IDENTITY
    } else {
        Rot2 {
            cos: up.y,
            sin: -up.x,
        }
        .normalize()
    }
}

pub(super) fn bottom(shape: &Shape2d, rotation: Rot2, up: Vec2) -> f32 {
    let up_frame = align_up(up);
    let local_rotation = (Rot2 {
        cos: up_frame.cos,
        sin: -up_frame.sin,
    } * rotation)
        .normalize();
    shape
        .compute_aabb(Transform2 {
            p: Vec2::ZERO,
            q: local_rotation,
        })
        .min
        .y
}

pub(super) fn shape_center_local_2d(shape: &Shape2d) -> Vec2 {
    let aabb = shape.compute_aabb(Transform2::default());
    ((aabb.min + aabb.max) * 0.5).flush_subnormal()
}

pub(super) fn head_submerged_2d<P: Into<DVec2> + Copy>(
    shape: &Shape2d,
    position: P,
    rotation: Rot2,
    shape_offset: Vec2,
    up: Vec2,
    surface: &BuoyancySurface2d<P>,
    head_height_fraction: f32,
) -> bool {
    let axis = if up != Vec2::ZERO {
        up
    } else {
        surface.surface_normal
    };
    let up_frame = align_up(axis);
    let local_q = (Rot2 {
        cos: up_frame.cos,
        sin: -up_frame.sin,
    } * rotation)
        .normalize();
    let aabb = shape.compute_aabb(Transform2 {
        p: Vec2::ZERO,
        q: local_q,
    });
    let local_head = Vec2::new(
        (aabb.min.x + aabb.max.x) * 0.5,
        aabb.min.y + (aabb.max.y - aabb.min.y) * head_height_fraction,
    );
    let head_offset =
        (rotation.rotate(shape_offset) + up_frame.rotate(local_head)).flush_subnormal();
    let head_pos: DVec2 = position.into();
    let surf_pt: DVec2 = surface.surface_point.into();
    let rel_head = DVec2::new(
        (head_pos.x - surf_pt.x) + f64::from(head_offset.x),
        (head_pos.y - surf_pt.y) + f64::from(head_offset.y),
    );
    let n = surface.surface_normal;
    rel_head.x * f64::from(n.x) + rel_head.y * f64::from(n.y) <= 0.0
}

pub(super) fn horiz_extent_2d(shape: &Shape2d, rotation: Rot2, up: Vec2) -> f32 {
    let up_frame = align_up(up);
    let local_rotation = (Rot2 {
        cos: up_frame.cos,
        sin: -up_frame.sin,
    } * rotation)
        .normalize();
    let aabb = shape.compute_aabb(Transform2 {
        p: Vec2::ZERO,
        q: local_rotation,
    });
    (aabb.max.x - aabb.min.x) * 0.5
}

pub(super) fn mid_up(shape: &Shape2d, rotation: Rot2, up: Vec2) -> f32 {
    let up_frame = align_up(up);
    let local_rotation = (Rot2 {
        cos: up_frame.cos,
        sin: -up_frame.sin,
    } * rotation)
        .normalize();
    let aabb = shape.compute_aabb(Transform2 {
        p: Vec2::ZERO,
        q: local_rotation,
    });
    (aabb.min.y + aabb.max.y) * 0.5
}

pub(super) fn shape_radius_2d(shape: &Shape2d) -> f32 {
    match shape.primitive() {
        Shape2d::Circle(c) => c.radius,
        Shape2d::Capsule(c) => c.radius + (c.b - c.a).length() * 0.5,
        _ => {
            let aabb = shape.compute_aabb(Transform2::default());
            (aabb.max - aabb.min).length() * 0.5
        }
    }
}

pub(super) fn inflate_shape_2d(shape: &Shape2d, extra: f32) -> Shape2d {
    if extra <= 0. {
        return shape.clone();
    }
    match shape.primitive() {
        Shape2d::Circle(c) => Shape2d::Circle(Circle2d {
            center: c.center,
            radius: c.radius + extra,
        }),
        Shape2d::Capsule(c) => Shape2d::Capsule(Capsule2d {
            a: c.a,
            b: c.b,
            radius: c.radius + extra,
        }),
        Shape2d::Box(b) => {
            let mut poly = b.to_polygon();
            poly.radius += extra;
            Shape2d::Polygon(poly)
        }
        Shape2d::Polygon(p) => {
            let mut poly = *p;
            poly.radius += extra;
            Shape2d::Polygon(poly)
        }
        _ => shape.clone(),
    }
}

pub(super) fn merge_proxy_filter_2d(
    mut filter: QueryFilter2d,
    proxy: Option<BodyId>,
) -> (QueryFilter2d, Option<BodyId>) {
    let mut overflow_excluded = None;
    if let Some(proxy_id) = proxy {
        // Exclude BOTH proxy and user exclude_body BEFORE narrowphase and InternalEdgeRemovingCollector2d (CPR-P1-11).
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

pub(super) fn conveyor_velocity_2d(
    world: &baryx_2d::World2dCore<impl baryx_2d::WorldPos2>,
    contact: CharacterContact<Vec2, impl Copy>,
) -> Vec2 {
    if contact.peer.is_some() {
        return Vec2::ZERO;
    }
    let Some(desc) = world.shape(contact.shape) else {
        return Vec2::ZERO;
    };
    if desc.tangent_speed == 0. || !desc.tangent_speed.is_finite() {
        return Vec2::ZERO;
    }
    let n = contact.surface_normal.normalize_or_zero();
    if n == Vec2::ZERO {
        return Vec2::ZERO;
    }
    // Matches crates/baryx-2d/src/solver.rs:930 (`t = (n.y, -n.x)`).
    (Vec2::new(n.y, -n.x) * desc.tangent_speed).flush_subnormal()
}

pub(super) fn validate_peers_2d<P: Position<Vec2>>(peers: &[CharacterPeer2d<'_, P>]) -> Result {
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
            rotation_valid(peer.rotation)
                && peer.padding >= 0.
                && peer.mass > 0.
                && !matches!(
                    peer.shape.primitive(),
                    Shape2d::Segment(_) | Shape2d::ChainSegment(_)
                ),
        )?;
        peer.shape.validate()?;
    }
    Ok(())
}

pub(super) fn profile(shape: Shape2d) -> Result<Profile<Shape2d>> {
    shape.validate()?;
    let bounds = shape.compute_aabb(Transform2::default());
    finite(
        bounds.min.is_finite()
            && bounds.max.is_finite()
            && (bounds.max - bounds.min).length_squared().is_finite(),
    )?;
    let mut digest = CanonicalHasher::new("baryx.character.shape.2d.v1");
    match shape.primitive() {
        Shape2d::Circle(circle) => {
            digest.word(0);
            Vector::write(circle.center, &mut digest);
            digest.float(circle.radius);
        }
        Shape2d::Box(bbox) => {
            digest.word(1);
            Vector::write(bbox.half_extents, &mut digest);
        }
        Shape2d::Capsule(capsule) => {
            digest.word(2);
            Vector::write(capsule.a, &mut digest);
            Vector::write(capsule.b, &mut digest);
            digest.float(capsule.radius);
        }
        Shape2d::Polygon(polygon) => {
            digest.word(3);
            digest.float(polygon.radius);
            digest.word(polygon.vertices().len() as u32);
            for (&vertex, &normal) in polygon.vertices().iter().zip(polygon.normals()) {
                Vector::write(vertex, &mut digest);
                Vector::write(normal, &mut digest);
            }
        }
        _ => return Err(PhysicsError::InvalidParameter),
    }
    Ok(Profile {
        shape,
        digest: digest.finalize(),
    })
}

pub(super) fn lift<P: Copy>(
    world: &baryx_2d::World2dCore<impl baryx_2d::WorldPos2>,
    hit: WorldShapeCastHit2d<P>,
) -> Hit<Vec2, P> {
    let is_sensor = world.shape(hit.shape).is_some_and(|desc| desc.is_sensor);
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
            velocity: Vec2::ZERO,
            separation: hit.separation,
            is_sensor,
            can_push_character: !is_sensor,
            can_receive_impulses: !is_sensor,
            had_collision: false,
        },
    }
}

pub(super) struct QueryScratch2d<P> {
    pub(super) edges: InternalEdgeRemovingCollector2d,
    pub(super) hits: Vec<WorldShapeCastHit2d<P>>,
    pub(super) candidates: Vec<Surface>,
}

impl<P> Default for QueryScratch2d<P> {
    fn default() -> Self {
        Self {
            edges: InternalEdgeRemovingCollector2d::default(),
            hits: Vec::new(),
            candidates: Vec::new(),
        }
    }
}
