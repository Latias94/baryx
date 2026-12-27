//! Surface recovery and internal-edge decisions shared by discrete and swept contacts.
use super::*;

pub(super) const FACE_ALIGN_COS: f32 = 0.99985;
const PLANE_TOLERANCE: f32 = 1.0e-4;
fn oriented(n: Vec3, contact: Vec3, q: Quat) -> Vec3 {
    let n = q.rotate(n);
    if n.dot(contact) < 0. { -n } else { n }
}

pub(super) struct ContactWelder {
    pub radius: f32,
    pub movement: Option<Vec3>,
}
impl ContactWelder {
    #[inline(always)]
    pub(super) fn box_normal(contact_normal: Vec3, q: Quat) -> Vec3 {
        let n = if q == Quat::IDENTITY {
            contact_normal
        } else {
            q.inv_rotate(contact_normal)
        };
        let v = n.abs();
        let s = if v.x >= v.y && v.x >= v.z {
            if n.x < 0.0 { -Vec3::X } else { Vec3::X }
        } else if v.y >= v.z {
            if n.y < 0.0 { -Vec3::Y } else { Vec3::Y }
        } else if n.z < 0.0 {
            -Vec3::Z
        } else {
            Vec3::Z
        };
        if q == Quat::IDENTITY { s } else { q.rotate(s) }
    }

    fn hull_surface_normal(hull: &ConvexHull3d, contact_normal: Vec3, q: Quat) -> Vec3 {
        let n = if q == Quat::IDENTITY {
            contact_normal
        } else {
            q.inv_rotate(contact_normal)
        };
        let planes = hull.planes();
        let mut best = planes[0].normal;
        let mut best_dot = best.dot(n);
        for p in &planes[1..] {
            let d = p.normal.dot(n);
            if d > best_dot {
                best_dot = d;
                best = p.normal;
            }
        }
        if q == Quat::IDENTITY {
            best
        } else {
            q.rotate(best)
        }
    }

    #[inline(always)]
    pub(super) fn normal(
        shape: &Shape3d,
        primitive: u32,
        contact_normal: Vec3,
        q: Quat,
    ) -> Option<Vec3> {
        match shape.baked() {
            Shape3d::Box(_) => Some(Self::box_normal(contact_normal, q)),
            Shape3d::ConvexHull(hull) => Some(Self::hull_surface_normal(hull, contact_normal, q)),
            Shape3d::TriMesh(mesh) => Some(oriented(
                mesh.surface_by_subshape(primitive)?.0,
                contact_normal,
                q,
            )),
            Shape3d::HeightField(grid) => {
                let (x, z, side) = grid.decode_subshape_id(primitive)?;
                let [a, b, c] = grid.triangle(x, z, side)?;
                Some(oriented(
                    (b - a).cross(c - a).normalize_or_zero(),
                    contact_normal,
                    q,
                ))
            }
            _ => None,
        }
    }

    pub(super) fn recover(hit: &mut ShapeCastHit3d, shape: &Shape3d, tf: Transform3) -> bool {
        let n = if let Shape3d::Voxels(grid) = shape.baked() {
            let local = tf.q.inv_rotate(hit.witness_target - tf.p);
            grid.surface_at(local, tf.q.inv_rotate(hit.contact_normal))
                .map(|(n, _)| oriented(n, hit.contact_normal, tf.q))
        } else {
            Self::normal(shape, hit.subshape, hit.contact_normal, tf.q)
        };
        if let Some(n) = n {
            hit.surface_normal = n;
            true
        } else {
            false
        }
    }
    pub(super) fn is_face(hit: &ShapeCastHit3d) -> bool {
        hit.contact_normal.dot(hit.surface_normal) >= FACE_ALIGN_COS
    }
    // Only an actual continuation of the supporting plane can bury an orthogonal
    // side. Testing the entire target's support prevents suppressing raised steps.
    fn covers(shape: &Shape3d, tf: Transform3, p: Vec3) -> bool {
        let local = tf.q.inv_rotate(p - tf.p);
        match shape.baked() {
            Shape3d::Box(b) => {
                let d = local.abs() - b.half_extents;
                d.x <= PLANE_TOLERANCE && d.y <= PLANE_TOLERANCE && d.z <= PLANE_TOLERANCE
            }
            Shape3d::ConvexHull(h) => h
                .planes()
                .iter()
                .all(|plane| plane.separation(local) <= PLANE_TOLERANCE + h.radius()),
            _ => false,
        }
    }
    pub(super) fn hides(
        &self,
        face: ShapeCastHit3d,
        edge: ShapeCastHit3d,
        face_shape: (&Shape3d, Transform3),
        edge_shape: (&Shape3d, Transform3),
    ) -> bool {
        if !Self::is_face(&face)
            || face.target_id == edge.target_id
            || face.fraction > edge.fraction
            || matches!(
                face.status,
                ShapeCastStatus::IterationCap | ShapeCastStatus::Separating
            )
            || edge.status == ShapeCastStatus::IterationCap
        {
            return false;
        }
        let n = face.surface_normal;
        let alignment = n.dot(edge.contact_normal);
        if alignment >= FACE_ALIGN_COS || alignment < -0.0001 {
            return false;
        }
        // Triangle cones, including saddle ridges, have already been classified by geometry.
        if matches!(
            edge_shape.0.baked(),
            Shape3d::TriMesh(_) | Shape3d::HeightField(_)
        ) && edge.surface_normal.dot(n) < FACE_ALIGN_COS
        {
            return false;
        }
        if !Self::is_face(&edge)
            && InternalEdgeRemovingCollector3d::hides(face, edge, self.radius, true)
        {
            return true;
        }
        if !matches!(
            edge_shape.0.baked(),
            Shape3d::Box(_) | Shape3d::ConvexHull(_)
        ) {
            return false;
        }
        let (shape, tf) = edge_shape;
        let support = support_height(shape, tf.q.inv_rotate(n));
        if (n.dot(tf.p - face.witness_target) + support).abs() > PLANE_TOLERANCE {
            return false;
        }
        let delta = edge.witness_target - face.witness_target;
        let depth = delta.dot(n);
        let tangent = delta - n * depth;
        let drift = self.movement.unwrap_or_default() * (edge.fraction - face.fraction);
        depth.abs() <= PLANE_TOLERANCE + max_f32(0., -face.separation)
            && (tangent - drift).length_squared() <= self.radius * self.radius
            && tangent.dot(edge.contact_normal) <= PLANE_TOLERANCE
            && Self::covers(face_shape.0, face_shape.1, edge.witness_target - n * depth)
    }
}
