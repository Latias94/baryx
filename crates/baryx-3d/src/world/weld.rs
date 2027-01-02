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
            Shape3d::HalfSpace(h) => Some(q.rotate(h.normal)),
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
    // Only solid polyhedra have a second support-height test for aligned rims.
    pub(super) fn can_be_hidden(edge: &ShapeCastHit3d, shape: &Shape3d) -> bool {
        !Self::is_face(edge)
            || matches!(
                shape.baked(),
                Shape3d::Box(_) | Shape3d::ConvexHull(_) | Shape3d::Voxels(_)
            )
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
            Shape3d::HalfSpace(h) => (h.normal.dot(local) - h.offset).abs() <= PLANE_TOLERANCE,
            Shape3d::TriMesh(_) | Shape3d::HeightField(_) | Shape3d::Voxels(_) => {
                geom::project_point_bounded_3d(
                    shape,
                    Transform3::IDENTITY,
                    local,
                    PLANE_TOLERANCE,
                    SimdMode::Scalar4,
                )
                .distance
                    <= PLANE_TOLERANCE
            }
            _ => false,
        }
    }
    fn voxel_cell_support(grid: &VoxelGrid3d, subshape: u32, local_dir: Vec3) -> Option<f32> {
        let (x, y, z, _, _) = grid.decode_subshape_id(subshape)?;
        let cell = Vec3::new(x as f32, y as f32, z as f32);
        Some(
            local_dir.dot(product(cell + Vec3::splat(0.5), grid.voxel_size()))
                + local_dir.abs().dot(grid.voxel_size()) * 0.5,
        )
    }

    // A supporting face can only bury an edge whose contact normal leans in
    // tangent direction `lean_dir` if the face itself strictly continues past
    // `point` in `lean_dir`. Neither flank of a convex ridge or cliff edge
    // extends past the ridge into its outward Voronoi cone.
    fn face_extends_toward(
        shape: &Shape3d,
        subshape: u32,
        tf: Transform3,
        point: Vec3,
        lean_dir: Vec3,
    ) -> bool {
        let local_p = tf.q.inv_rotate(point - tf.p);
        let local_t = tf.q.inv_rotate(lean_dir);
        match shape.baked() {
            Shape3d::HalfSpace(_) => true,
            Shape3d::TriMesh(mesh) => mesh.triangle_by_subshape(subshape).is_some_and(|verts| {
                verts
                    .into_iter()
                    .any(|v| (v - local_p).dot(local_t) > PLANE_TOLERANCE)
            }),
            Shape3d::HeightField(grid) => grid
                .decode_subshape_id(subshape)
                .and_then(|(x, z, side)| grid.triangle(x, z, side))
                .is_some_and(|verts| {
                    verts
                        .into_iter()
                        .any(|v| (v - local_p).dot(local_t) > PLANE_TOLERANCE)
                }),
            Shape3d::Box(b) => {
                b.half_extents.dot(local_t.abs()) - local_p.dot(local_t) > PLANE_TOLERANCE
            }
            Shape3d::ConvexHull(_) => {
                support_height(shape, local_t) - local_p.dot(local_t) > PLANE_TOLERANCE
            }
            Shape3d::Voxels(g) => Self::voxel_cell_support(g, subshape, local_t)
                .is_some_and(|support| support - local_p.dot(local_t) > PLANE_TOLERANCE),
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
            || (face.target_id == edge.target_id
                && (face.subshape == edge.subshape
                    || !matches!(edge_shape.0.baked(), Shape3d::TriMesh(_))))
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
        let lean = edge.contact_normal - n * alignment;
        if lean.length_squared() <= 1.0e-12 {
            return false;
        }
        let lean_dir = lean.normalize_or_zero();
        if !Self::face_extends_toward(
            face_shape.0,
            face.subshape,
            face_shape.1,
            edge.witness_target,
            lean_dir,
        ) {
            return false;
        }
        // At a shallow concave transition the new face tilts toward the
        // support. Only discard a rim steeper than that face, never the slope.
        let slope = edge.surface_normal.dot(n);
        if matches!(
            edge_shape.0.baked(),
            Shape3d::TriMesh(_) | Shape3d::HeightField(_)
        ) && slope < FACE_ALIGN_COS
        {
            let delta = edge.witness_target - face.witness_target;
            if slope < 0.965
                || alignment >= slope
                || edge.surface_normal.dot(delta) >= -PLANE_TOLERANCE
                || edge.contact_normal.dot(edge.surface_normal) <= alignment
            {
                return false;
            }
        }
        if !Self::is_face(&edge)
            && InternalEdgeRemovingCollector3d::hides(face, edge, self.radius, true)
        {
            return true;
        }
        if !matches!(
            edge_shape.0.baked(),
            Shape3d::Box(_) | Shape3d::ConvexHull(_) | Shape3d::Voxels(_)
        ) {
            return false;
        }
        let (shape, tf) = edge_shape;
        let local = tf.q.inv_rotate(n);
        let support = if let Shape3d::Voxels(g) = shape.baked() {
            let Some(support) = Self::voxel_cell_support(g, edge.subshape, local) else {
                return false;
            };
            support
        } else {
            support_height(shape, local)
        };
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

#[cfg(test)]
mod tests {
    use super::*;
    fn hit(id: u64, sub: u32, p: Vec3, n: Vec3, surface: Vec3) -> ShapeCastHit3d {
        let mut m = Manifold3d {
            point_count: 1,
            normal: -n,
            ..Default::default()
        };
        m.points[0].local_anchor_b = p;
        let mut h =
            ShapeCastHit3d::from_manifold(&m, 0, Transform3::IDENTITY, Transform3::IDENTITY, sub)
                .unwrap();
        h.target_id = id;
        h.surface_normal = surface;
        h
    }
    fn mesh() -> Shape3d {
        Shape3d::TriMesh(
            TriMesh3d::try_new(
                alloc::vec![Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::X + Vec3::Z],
                alloc::vec![[0, 1, 2], [1, 3, 2]],
            )
            .unwrap()
            .into(),
        )
    }
    fn welded(face: &Shape3d, edge: &Shape3d, same: bool, n: Vec3, surface: Vec3) -> bool {
        let p = Vec3::Z * 0.5 + Vec3::X;
        let h = hit(1, 0, p - Vec3::X * 0.1, Vec3::Y, Vec3::Y);
        let e = hit(
            if same { 1 } else { 2 },
            1,
            p,
            n.normalize_or_zero(),
            surface,
        );
        ContactWelder {
            radius: 0.5,
            movement: Some(Vec3::X),
        }
        .hides(
            h,
            e,
            (face, Transform3::IDENTITY),
            (
                edge,
                Transform3 {
                    p: Vec3::new(1.5, -0.5, 0.5),
                    q: Quat::IDENTITY,
                },
            ),
        )
    }
    #[test]
    fn mesh_face_shortcut_preserves_t_junction_occlusion() {
        let m = mesh();
        for (n, hidden) in [
            (Vec3::Y, false),
            ((Vec3::Y - Vec3::X).normalize_or_zero(), true),
        ] {
            let e = hit(1, 1, Vec3::X, n, Vec3::Y);
            assert_eq!(ContactWelder::can_be_hidden(&e, &m), hidden);
            assert_eq!(welded(&m, &m, true, n, Vec3::Y), hidden);
        }
    }
    #[test]
    fn same_mesh_t_junction() {
        let m = mesh();
        assert!(welded(&m, &m, true, Vec3::Y - Vec3::X, Vec3::Y));
        assert!(!welded(&m, &m, true, -Vec3::X, -Vec3::X));
    }
    #[test]
    fn mixed_flush_faces() {
        let b = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
        for s in [
            mesh(),
            Shape3d::HeightField(
                HeightField3d::try_new(2, 2, Vec3::ONE, alloc::vec![0.;4], None, None)
                    .unwrap()
                    .into(),
            ),
            Shape3d::HalfSpace(HalfSpace3d::try_new(Vec3::Y, 0.).unwrap()),
        ] {
            assert!(welded(&s, &b, false, -Vec3::X, -Vec3::X));
        }
    }
    #[test]
    fn voxel_chunk_side() {
        let grid = VoxelGrid3d::try_new([1; 3], Vec3::ONE, alloc::vec![1], None).unwrap();
        let s = Shape3d::Voxels(grid.into());
        let mut f = hit(1, 0, Vec3::new(0.9, 1., 0.5), Vec3::Y, Vec3::Y);
        f.separation = -0.01;
        let e = hit(2, 0, Vec3::new(1., 1., 0.5), -Vec3::X, -Vec3::X);
        assert!(
            ContactWelder {
                radius: 0.5,
                movement: Some(Vec3::X)
            }
            .hides(
                f,
                e,
                (&s, Transform3::IDENTITY),
                (
                    &s,
                    Transform3 {
                        p: Vec3::X,
                        q: Quat::IDENTITY
                    }
                )
            )
        );
    }
    #[test]
    fn uphill_ramp_rejects_backward_rim() {
        let m = mesh();
        for slope in [
            mesh(),
            Shape3d::HeightField(
                HeightField3d::try_new(
                    2,
                    2,
                    Vec3::ONE,
                    alloc::vec![0., 0.268, 0., 0.268],
                    None,
                    None,
                )
                .unwrap()
                .into(),
            ),
        ] {
            assert!(welded(
                &m,
                &slope,
                false,
                Vec3::Y - Vec3::X,
                Vec3::new(-0.258819, 0.965926, 0.)
            ));
            assert!(!welded(
                &m,
                &slope,
                false,
                Vec3::Y - Vec3::X,
                Vec3::new(0.258819, 0.965926, 0.)
            ));
        }
    }
    #[test]
    fn convex_ridge_and_cliff_wall_survive_along_and_at_edge() {
        // Two slopes forming a sharp convex ridge along x = 1, y = 0.5, z in [0, 2]:
        // left flank x in [0, 1], right flank x in [1, 2].
        let ridge_mesh = Shape3d::TriMesh(
            TriMesh3d::try_new(
                alloc::vec![
                    Vec3::new(0., 0.438, 0.),
                    Vec3::new(0., 0.438, 2.),
                    Vec3::new(1., 0.5, 0.),
                    Vec3::new(1., 0.5, 2.),
                    Vec3::new(2., 0.438, 0.),
                    Vec3::new(2., 0.438, 2.),
                ],
                alloc::vec![[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]],
            )
            .unwrap()
            .into(),
        );
        let right_n = Vec3::new(0.062, 0.998, 0.).normalize_or_zero();
        let left_n = Vec3::new(-0.062, 0.998, 0.).normalize_or_zero();
        let ridge_n = Vec3::new(-0.032, 0.999, 0.).normalize_or_zero();
        let welder = ContactWelder {
            radius: 0.75,
            movement: None,
        };
        // Both coincident (delta = 0) and along-ridge (delta = +0.745 Z) face witnesses
        // on either flank must never hide a genuine convex-ridge contact.
        for dz in [0.0f32, 0.745] {
            let face_r = hit(1, 2, Vec3::new(1., 0.5, 0.5), right_n, right_n);
            let edge_r = hit(1, 3, Vec3::new(1., 0.5, 0.5 + dz), ridge_n, right_n);
            assert!(!welder.hides(
                face_r,
                edge_r,
                (&ridge_mesh, Transform3::IDENTITY),
                (&ridge_mesh, Transform3::IDENTITY),
            ));
            let face_l = hit(1, 0, Vec3::new(1., 0.5, 0.5), left_n, left_n);
            let edge_l = hit(1, 1, Vec3::new(1., 0.5, 0.5 + dz), ridge_n, left_n);
            assert!(!welder.hides(
                face_l,
                edge_l,
                (&ridge_mesh, Transform3::IDENTITY),
                (&ridge_mesh, Transform3::IDENTITY),
            ));
        }
        // Outward cliff side wall of an adjacent box must survive even when face
        // witness lies on the cliff edge displaced along Z.
        let cliff_box = Shape3d::Box(Box3d::try_new(Vec3::splat(0.5)).unwrap());
        let tf_a = Transform3 {
            p: Vec3::new(0.5, -0.5, 0.5),
            q: Quat::IDENTITY,
        };
        let tf_b = Transform3 {
            p: Vec3::new(0.5, -0.5, 1.5),
            q: Quat::IDENTITY,
        };
        let face_top = hit(1, 0, Vec3::new(1.0, 0.0, 0.5), Vec3::Y, Vec3::Y);
        let cliff_wall = hit(2, 0, Vec3::new(1.0, 0.0, 1.0), Vec3::X, Vec3::X);
        assert!(!welder.hides(face_top, cliff_wall, (&cliff_box, tf_a), (&cliff_box, tf_b),));
        // Flush coplanar neighbor box seam with along-seam face witness (delta = +0.25 Z,
        // proj == 0) still welds because the supporting box extends in lean direction -X.
        let tf_next = Transform3 {
            p: Vec3::new(1.5, -0.5, 0.5),
            q: Quat::IDENTITY,
        };
        let seam_face = hit(1, 0, Vec3::new(1.0, 0.0, 0.25), Vec3::Y, Vec3::Y);
        let seam_side = hit(2, 0, Vec3::new(1.0, 0.0, 0.5), -Vec3::X, -Vec3::X);
        assert!(welder.hides(
            seam_face,
            seam_side,
            (&cliff_box, tf_a),
            (&cliff_box, tf_next),
        ));
        // Coplanar T-junction with coincident witness (delta = 0) still welds because
        // the supporting face strictly extends past the seam in lean direction -X.
        let flat = mesh();
        let flat_face = hit(1, 0, Vec3::new(1., 0., 0.5), Vec3::Y, Vec3::Y);
        let flat_edge = hit(
            1,
            1,
            Vec3::new(1., 0., 0.5),
            (Vec3::Y - Vec3::X).normalize_or_zero(),
            Vec3::Y,
        );
        assert!(welder.hides(
            flat_face,
            flat_edge,
            (&flat, Transform3::IDENTITY),
            (&flat, Transform3::IDENTITY),
        ));
    }
}
