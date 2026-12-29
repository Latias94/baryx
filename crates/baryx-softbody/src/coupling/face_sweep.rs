use baryx_3d::{Aabb3, Shape3d, Transform3, Vec3};
use baryx_foundation::math::{clamp_f32, max_f32};
use baryx_geom3d::{ConvexSupport3d, closest_points};

pub(super) fn convex_support(shape: &Shape3d) -> Option<&dyn ConvexSupport3d> {
    Some(match shape.baked() {
        Shape3d::Sphere(x) => x,
        Shape3d::Capsule(x) => x,
        Shape3d::TaperedCapsule(x) => x,
        Shape3d::Box(x) => x,
        Shape3d::Cylinder(x) => x,
        Shape3d::TaperedCylinder(x) => x,
        Shape3d::ConvexHull(x) => x.as_ref(),
        _ => return None,
    })
}

struct Triangle([Vec3; 3]);
impl ConvexSupport3d for Triangle {
    fn support(&self, d: Vec3) -> Vec3 {
        let [a, b, c] = self.0;
        let ab = if (b - a).dot(d) > 0. { b } else { a };
        if (c - ab).dot(d) > 0. { c } else { ab }
    }
}

pub(super) struct FaceSweep<'a> {
    pub(super) shape: &'a dyn ConvexSupport3d,
    pub(super) sphere: Option<(Vec3, f32)>,
    pub(super) local: Transform3,
    pub(super) start: Transform3,
    pub(super) end: Transform3,
    pub(super) angular_bound: f32,
    pub(super) margin: f32,
}
pub(super) struct FaceHit {
    pub(super) normal: Vec3,
    pub(super) bary: [f32; 3],
    pub(super) point: Vec3,
    pub(super) arm: Vec3,
    pub(super) depth: f32,
    pub(super) toi: f32,
}

impl FaceSweep<'_> {
    // Bound the closing speed of the current separating plane by the fastest
    // projected vertex. The witness's barycentric weights are only used at impact.
    pub(super) fn cast(
        &self,
        start: [Vec3; 3],
        travel: [Vec3; 3],
        end: [Vec3; 3],
        com: Vec3,
    ) -> Option<FaceHit> {
        // Interpolate the mass center. The body origin itself follows an arc.
        let center = self.start.transform_point(com);
        let delta = self.end.transform_point(com) - center;
        let relative = travel.map(|v| delta - v);
        if self.angular_bound == 0. && relative == [Vec3::ZERO; 3] {
            return None;
        }
        let mut t = 0.;
        let mut normal = Vec3::ZERO;
        const ADVANCES: usize = 64;
        const SAMPLES: usize = 16;
        for step in 0..=ADVANCES + SAMPLES {
            let vertices = core::array::from_fn(|i| start[i] + travel[i] * t);
            let tri = Triangle(vertices);
            let q = self.start.q.slerp(self.end.q, t);
            let p = center + delta * t;
            let tf = Transform3 {
                p: p + q.rotate(self.local.p - com),
                q: q * self.local.q,
            };
            let (rigid, face) = if let Some((center, radius)) = self.sphere {
                let sc = tf.transform_point(center);
                let bary = closest_triangle_weights(sc, vertices);
                let face = vertices[0] * bary[0] + vertices[1] * bary[1] + vertices[2] * bary[2];
                let d = face - sc;
                let dist = d.length();
                let rigid = if dist > radius && dist > 1e-20 {
                    sc + d * (radius / dist)
                } else {
                    face
                };
                (rigid, face)
            } else {
                closest_points(self.shape, tf, &tri, Transform3::IDENTITY)?
            };
            let diff = face - rigid;
            let distance = diff.length();
            if distance > 1e-6 {
                normal = diff * (1. / distance);
            }
            if distance <= self.margin + 1e-5 {
                let bary = closest_triangle_weights(face, vertices);
                if normal == Vec3::ZERO {
                    normal = (vertices[1] - vertices[0])
                        .cross(vertices[2] - vertices[0])
                        .normalize_or_zero();
                    if normal == Vec3::ZERO {
                        return None;
                    }
                    let origin = self.sphere.map_or(tf.p, |(c, _)| tf.transform_point(c));
                    let side = (origin - vertices[0]).dot(normal);
                    let approach =
                        relative[0] * bary[0] + relative[1] * bary[1] + relative[2] * bary[2];
                    if side > 0. || (side == 0. && approach.dot(normal) < 0.) {
                        normal = -normal;
                    }
                }
                let end_q = self.end.q * self.local.q;
                let extreme = self.shape.support(end_q.inv_rotate(normal));
                let rigid_end = self.end.p + self.end.q.rotate(self.local.transform_point(extreme));
                let point = end[0] * bary[0] + end[1] * bary[1] + end[2] * bary[2];
                let depth = (rigid_end - point).dot(normal) + self.shape.radius() + self.margin;
                return Some(FaceHit {
                    normal,
                    bary,
                    point,
                    arm: rigid - p,
                    depth: max_f32(0., depth),
                    toi: t,
                });
            }
            // A loose angular bound can stall conservative advancement. Sample
            // the remaining interval in order, including its midpoint and end.
            if step >= ADVANCES {
                let remaining = ADVANCES + SAMPLES - step;
                if remaining == 0 {
                    break;
                }
                t += (1. - t) / remaining as f32;
                continue;
            }
            let [a, b, c] = relative.map(|travel| travel.dot(normal));
            let speed = max_f32(max_f32(a, b), c) + self.angular_bound;
            if speed <= 1e-9 {
                return None;
            }
            let support = tf.transform_point(self.shape.support(tf.q.inv_rotate(normal)));
            let gap =
                (tri.support(-normal) - support).dot(normal) - self.shape.radius() - self.margin;
            t += max_f32(gap, 1e-6) / speed;
            if t > 1. {
                return None;
            }
        }
        None
    }
}

pub(super) fn convex_sweep_geometry(shape: &Shape3d) -> Option<(Vec3, f32)> {
    // Keep the complete convex extent for the face CCD broadphase.  The old
    // implementation used the inscribed radius, which could tunnel a box,
    // cylinder, tapered cylinder, or hull through a cloth face.
    if shape.is_concave() || matches!(shape.baked(), Shape3d::HalfSpace(_) | Shape3d::Empty(_)) {
        return None;
    }
    let aabb = shape.compute_aabb(Transform3::IDENTITY);
    if aabb == Aabb3::EMPTY {
        return None;
    }
    let center = aabb.center();
    Some((center, (aabb.max - center).length()))
}

fn closest_triangle_weights(p: Vec3, [a, b, c]: [Vec3; 3]) -> [f32; 3] {
    let ab = b - a;
    let ac = c - a;
    if ab.cross(ac).length_squared() <= 1e-20 {
        let points = [a, b, c];
        let (i, j, length) = [(0, 1), (0, 2), (1, 2)]
            .into_iter()
            .map(|(i, j)| (i, j, (points[j] - points[i]).length_squared()))
            .fold(
                (0, 1, 0.),
                |best, next| if next.2 > best.2 { next } else { best },
            );
        if length <= 1e-20 {
            return [1. / 3.; 3];
        }
        let t = clamp_f32((p - points[i]).dot(points[j] - points[i]) / length, 0., 1.);
        let mut weights = [0.; 3];
        weights[i] = 1. - t;
        weights[j] = t;
        return weights;
    }
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let sum = va + vb + vc;
    if sum > 1e-20 {
        let inv = 1.0 / sum;
        let v = vb * inv;
        let w = vc * inv;
        [1.0 - v - w, v, w]
    } else {
        [1.0 / 3.0; 3]
    }
}

#[test]
fn eccentric_sphere_with_loose_orbital_bound_still_reaches_the_face() {
    use baryx_3d::{Quat, Sphere3d};
    let sphere_shape = Sphere3d::try_new(1.).unwrap();
    let turn = core::f32::consts::FRAC_PI_2;
    // The offset is parallel to the spin axis. The orbital bound vastly
    // exceeds the actual closing speed, exhausting the advancement budget.
    for sphere in [None, Some((Vec3::ZERO, 1.))] {
        let mut sweep = FaceSweep {
            shape: &sphere_shape,
            sphere,
            local: Transform3 {
                p: Vec3::Y,
                q: Quat::IDENTITY,
            },
            start: Transform3 {
                p: Vec3::Y * 0.001,
                q: Quat::IDENTITY,
            },
            end: Transform3 {
                p: -Vec3::Y * 0.001,
                q: Quat::from_axis_angle(Vec3::Y, turn),
            },
            angular_bound: turn,
            margin: 0.,
        };
        let face = [
            Vec3::new(-5., 0., -5.),
            Vec3::new(5., 0., -5.),
            Vec3::Z * 5.,
        ];
        let cast = |s: &FaceSweep<'_>| s.cast(face, [Vec3::ZERO; 3], face, Vec3::ZERO);
        let hit = cast(&sweep).unwrap();
        assert!((0.49..0.57).contains(&hit.toi) && hit.depth > 0.);
        sweep.end.p = Vec3::Y * 0.0001;
        assert!(cast(&sweep).is_none());
    }
}
