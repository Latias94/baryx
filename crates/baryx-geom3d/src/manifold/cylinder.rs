use super::{
    clip::{SupportingFace, clip_supporting_faces, supporting_face_along},
    poly::Poly,
    types::Manifold3d,
};
use crate::{Cylinder3d, Shape3d};
use baryx_foundation::{
    math::{Transform3, Vec3},
    simd::SimdMode,
};

// Disjoint domains for barrel, top/bottom cap and the two sampling frames.
pub(super) fn cap_id(dir: Vec3, aligned: bool, sample: usize) -> usize {
    16 + 32 * usize::from(dir.y >= 0.) + 16 * usize::from(aligned) + sample
}
const SQRT_HALF: f32 = core::f32::consts::FRAC_1_SQRT_2;
pub(super) const OCT: [(f32, f32); 8] = [
    (1.0, 0.0),
    (SQRT_HALF, SQRT_HALF),
    (0.0, 1.0),
    (-SQRT_HALF, SQRT_HALF),
    (-1.0, 0.0),
    (-SQRT_HALF, -SQRT_HALF),
    (0.0, -1.0),
    (SQRT_HALF, -SQRT_HALF),
];
pub(super) fn enrich_poly_cylinder_face(
    a: Poly<'_>,
    ref_idx: usize,
    face_n: Vec3,
    base: Manifold3d,
    cyl: Cylinder3d,
    tb: Transform3,
    limit: f32,
) -> Manifold3d {
    let mut reference = SupportingFace::EMPTY;
    let mut incident = SupportingFace::EMPTY;
    if face_n.dot(base.normal) < 0.5 {
        return base;
    }
    for i in 0..a.sides(ref_idx) {
        reference.push(a.vertex(ref_idx, i) + face_n * a.margin());
    }
    supporting_face_along(
        &Shape3d::Cylinder(cyl),
        tb,
        -base.normal,
        0.,
        SimdMode::Auto,
        &mut incident,
    );
    clip_supporting_faces(a.tf, tb, &reference, &incident, base, limit)
}
