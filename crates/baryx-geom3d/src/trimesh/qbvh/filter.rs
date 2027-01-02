//! Conservative packet rejection. Ambiguous lanes continue to scalar witnesses.
use super::{Packet, PacketMeta, Simd4, Vec3, xyz};

#[derive(Clone, Copy)]
pub(crate) enum PacketFilter<'a> {
    Sphere {
        center: Vec3,
        radius: f32,
        limit: f32,
        one_sided: bool,
    },
    Capsule {
        line: [Vec3; 2],
        max_gap: f32,
        threshold: f32,
        one_sided: bool,
    },
    Hull {
        vertices: &'a [Vec3],
        planes: &'a [(Vec3, Vec3)],
        translation: Vec3,
        threshold: f32,
    },
}
impl PacketFilter<'_> {
    #[inline]
    pub(super) fn survivors<S: Simd4>(self, s: S, p: &Packet, meta: &PacketMeta, mask: u32) -> u32 {
        let n = meta.normal.each_ref().map(|v| s.load_f32s(v));
        let a = p.v[0].each_ref().map(|v| s.load_f32s(v));
        let dot = |x: [S::F32s; 3], y: [S::F32s; 3]| {
            s.add(
                s.add(s.mul(x[0], y[0]), s.mul(x[1], y[1])),
                s.mul(x[2], y[2]),
            )
        };
        let gap = |v: Vec3| {
            dot(
                core::array::from_fn(|k| s.sub(s.splat_f32(xyz(v)[k]), a[k])),
                n,
            )
        };
        // Distance between the triangle AABB and the (possibly degenerate)
        // segment AABB. Keep the same component order as local_poly_sweep.
        let distance_sq = |lo: Vec3, hi: Vec3| {
            let d = core::array::from_fn(|k| {
                let [b, c] = [1, 2].map(|i| s.load_f32s(&p.v[i][k]));
                let min = s.min(a[k], s.min(b, c));
                let max = s.max(a[k], s.max(b, c));
                s.max(
                    s.splat_f32(0.),
                    s.max(
                        s.sub(min, s.splat_f32(xyz(hi)[k])),
                        s.sub(s.splat_f32(xyz(lo)[k]), max),
                    ),
                )
            });
            dot(d, d)
        };
        // Same left-associated dot products and rejection bounds as the first
        // face tests in sphere_triangle_patch, local_poly_sweep and face_axis.
        let reject = match self {
            Self::Sphere {
                center,
                radius,
                limit,
                one_sided,
            } => {
                if !center.is_finite() {
                    return mask;
                }
                let distance = gap(center);
                let max = s.splat_f32(radius + limit);
                let abs_n = n.map(|x| s.abs(x));
                let scale = s.add(
                    s.add(max, dot(xyz(center.abs()).map(|x| s.splat_f32(x)), abs_n)),
                    dot(a.map(|x| s.abs(x)), abs_n),
                );
                let bound = s.add(max, s.mul(s.splat_f32(4. * f32::EPSILON), scale));
                let plane = if one_sided {
                    s.bitmask(s.mask_or(
                        s.cmp_gt(distance, bound),
                        s.cmp_le(s.add(distance, s.splat_f32(radius)), s.splat_f32(0.)),
                    ))
                } else {
                    s.bitmask(s.cmp_gt(s.abs(distance), bound))
                };
                if mask & !plane == 0 {
                    return !plane;
                }
                // Outward allowance for rounding the relative witness and for
                // subtraction at a large mesh offset. Large/skinny triangles
                // get the same scale protection as the plane test.
                let mut extent = s.splat_f32(radius + limit);
                for v in &p.v {
                    for component in v {
                        extent = s.max(extent, s.abs(s.load_f32s(component)));
                    }
                }
                let pad = s.add(
                    s.splat_f32(1e-19),
                    s.mul(extent, s.splat_f32(32. * f32::EPSILON)),
                );
                let r = s.add(max, pad);
                let mut far =
                    mask & !plane & s.bitmask(s.cmp_gt(distance_sq(center, center), s.mul(r, r)));
                // Edge witnesses are clamped affine combinations of endpoints,
                // enclosed by the padded box. On ill-conditioned triangles the
                // open-face predicate may still accept a projection outside
                // that box. Preserve such lanes using the oracle's exact signs.
                let mut reject = plane;
                while far != 0 {
                    let lane = far.trailing_zeros() as usize;
                    far &= far - 1;
                    let [a, b, c] = p.vertices(lane).map(crate::precision::wide);
                    let point = crate::precision::wide(center);
                    let normal = (b - a).cross(c - a);
                    if (b - a).cross(point - a).dot(normal) <= 0.
                        || (c - b).cross(point - b).dot(normal) <= 0.
                        || (a - c).cross(point - c).dot(normal) <= 0.
                    {
                        reject |= 1 << lane;
                    }
                }
                reject
            }
            Self::Capsule {
                line,
                threshold,
                max_gap,
                one_sided,
            } => {
                // A non-finite inverse rotation allowance cannot bound a
                // retry. Leave extreme coordinates to the scalar path.
                if !threshold.is_finite() {
                    return mask;
                }
                let [x, y] = line.map(gap);
                let front = s.min(x, y);
                // The back plane is anchored at C, which may be arbitrarily
                // far from both endpoints, independently of inverse rotation.
                let abs_n = n.map(|x| s.abs(x));
                let extent = xyz(line[0].abs().max(line[1].abs())).map(|x| s.splat_f32(x));
                let bound_at = |origin: [S::F32s; 3]| {
                    let scale = dot(
                        core::array::from_fn(|k| s.add(extent[k], s.abs(origin[k]))),
                        abs_n,
                    );
                    s.add(
                        s.splat_f32(threshold),
                        s.mul(s.splat_f32(8. * f32::EPSILON), scale),
                    )
                };
                let bound = bound_at(a);
                let mut reject = s.bitmask(s.mask_and(s.cmp_gt(x, bound), s.cmp_gt(y, bound)));
                if mask & !reject == 0 {
                    return !reject;
                }
                // Only attempt the secondary clip rejection when both plane
                // distances are outside the scalar refinement bands.
                let mut refine = s.bitmask(s.cmp_le(
                    s.abs(s.sub(front, s.splat_f32(max_gap))),
                    s.sub(bound, s.splat_f32(max_gap)),
                ));
                let mut best = front;
                let mut reverse = 0;
                let max = s.splat_f32(max_gap);
                if !one_sided {
                    let c = p.v[2].each_ref().map(|v| s.load_f32s(v));
                    let [x, y] = line.map(|v| {
                        dot(
                            core::array::from_fn(|k| s.sub(c[k], s.splat_f32(xyz(v)[k]))),
                            n,
                        )
                    });
                    let back = s.min(x, y);
                    let back_bound = bound_at(c);
                    refine |= s.bitmask(s.cmp_le(s.abs(s.sub(back, max)), s.sub(back_bound, max)));
                    reject |= s.bitmask(s.cmp_gt(back, back_bound));
                    reverse = s.bitmask(s.cmp_gt(back, front));
                    best = s.max(front, back);
                }
                let [u, v] = line;
                let r = max_gap + 4. * f32::EPSILON * max_gap;
                let far = s.cmp_gt(distance_sq(u.min(v), u.max(v)), s.splat_f32(r * r));
                let mut check = mask
                    & !refine
                    & s.bitmask(s.cmp_le(front, max))
                    & s.bitmask(s.mask_and(
                        far,
                        s.mask_and(s.cmp_gt(best, s.splat_f32(0.)), s.cmp_le(best, max)),
                    ));
                while check != 0 {
                    let lane = check.trailing_zeros() as usize;
                    check &= check - 1;
                    let mut vertices = p.vertices(lane);
                    let mut normal = meta.normal(lane);
                    if reverse & (1 << lane) != 0 {
                        vertices.reverse();
                        normal = -normal;
                    }
                    if Self::outside_clip(line, vertices, normal) {
                        reject |= 1 << lane;
                    }
                }
                reject
            }
            Self::Hull {
                vertices,
                planes,
                translation,
                threshold,
            } => {
                // In the rebased mesh frame the triangle has identity rotation.
                // Reject only if *every* possible support vertex separates.
                let plane = core::array::from_fn::<_, 3, _>(|k| {
                    s.add(s.splat_f32(xyz(translation)[k]), a[k])
                });
                let outside_plane = |v: [S::F32s; 3], origin: [S::F32s; 3], axis: [S::F32s; 3]| {
                    let delta = core::array::from_fn(|k| s.sub(v[k], origin[k]));
                    let scale = core::array::from_fn(|k| s.add(s.abs(v[k]), s.abs(origin[k])));
                    let threshold = s.splat_f32(threshold);
                    let error = s.mul(
                        s.splat_f32(16. * f32::EPSILON),
                        s.add(threshold, dot(scale, axis.map(|x| s.abs(x)))),
                    );
                    s.bitmask(s.cmp_gt(dot(delta, axis), s.add(threshold, error)))
                };
                let mut separated = mask;
                for &v in vertices {
                    separated &= outside_plane(xyz(v).map(|x| s.splat_f32(x)), plane, n);
                    if separated == 0 {
                        break;
                    }
                }
                if separated == mask {
                    return !separated;
                }
                let tri = p.v.each_ref().map(|v| {
                    core::array::from_fn::<_, 3, _>(|k| {
                        s.add(s.splat_f32(xyz(translation)[k]), s.load_f32s(&v[k]))
                    })
                });
                // A separating face cannot be ball-pruned: vertex zero is
                // also the triangle's zero-radius ball center in face_axis.
                for &(normal, origin) in planes {
                    let axis = xyz(normal).map(|x| s.splat_f32(x));
                    let mut outside = mask & !separated;
                    for v in tri {
                        outside &= outside_plane(v, xyz(origin).map(|x| s.splat_f32(x)), axis);
                    }
                    separated |= outside;
                    if separated == mask {
                        break;
                    }
                }
                separated
            }
        };
        !reject
    }
}
