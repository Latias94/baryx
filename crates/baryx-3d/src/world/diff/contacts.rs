use super::*;

pub(super) fn diff_contact_pair_3d<P: WorldPos3>(
    shapes: [ShapeId; 2],
    store_a: &Contacts,
    pa: &Pair,
    store_b: &Contacts,
    pb: &Pair,
    decoded: [bool; 2],
) -> Option<WorldStateDiff3d<P>> {
    if let Some(d) = check_contact(
        shapes,
        "touching",
        u64::from(pa.touching),
        u64::from(pb.touching),
    )
    .or_else(|| {
        check_contact(
            shapes,
            "manifold_count",
            u64::from(pa.count),
            u64::from(pb.count),
        )
    }) {
        return Some(d);
    }
    for (wa, wb) in store_a.warm(pa).iter().zip(store_b.warm(pb)) {
        for (field, a, b) in [
            ("material_a", wa.material_a.into(), wb.material_a.into()),
            ("material_b", wa.material_b.into(), wb.material_b.into()),
            (
                "bounced",
                wa.has_bounce_report().into(),
                wb.has_bounce_report().into(),
            ),
            ("last_h", f32_bits(wa.last_h), f32_bits(wb.last_h)),
        ] {
            if let Some(d) = check_contact(shapes, field, a, b) {
                return Some(d);
            }
        }
        if let Some(d) = check_contact(shapes, "point_count", wa.count as u64, wb.count as u64)
            .or_else(|| {
                check_contact(
                    shapes,
                    "normal.x",
                    f32_bits(wa.normal.x),
                    f32_bits(wb.normal.x),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "normal.y",
                    f32_bits(wa.normal.y),
                    f32_bits(wb.normal.y),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "normal.z",
                    f32_bits(wa.normal.z),
                    f32_bits(wb.normal.z),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "slide.x",
                    f32_bits(wa.slide.x),
                    f32_bits(wb.slide.x),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "slide.y",
                    f32_bits(wa.slide.y),
                    f32_bits(wb.slide.y),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "slide.z",
                    f32_bits(wa.slide.z),
                    f32_bits(wb.slide.z),
                )
            })
            .or_else(|| check_contact(shapes, "roll.x", f32_bits(wa.roll.x), f32_bits(wb.roll.x)))
            .or_else(|| check_contact(shapes, "roll.y", f32_bits(wa.roll.y), f32_bits(wb.roll.y)))
            .or_else(|| check_contact(shapes, "roll.z", f32_bits(wa.roll.z), f32_bits(wb.roll.z)))
            .or_else(|| check_contact(shapes, "spin", f32_bits(wa.spin), f32_bits(wb.spin)))
        {
            return Some(d);
        }
        for i in 0..wa.count.min(4) {
            for (field, a, b) in [
                (
                    "point.subshape_a",
                    wa.subshape_a[i].into(),
                    wb.subshape_a[i].into(),
                ),
                (
                    "point.subshape_b",
                    wa.subshape_b[i].into(),
                    wb.subshape_b[i].into(),
                ),
            ] {
                if let Some(d) = check_contact(shapes, field, a, b) {
                    return Some(d);
                }
            }
            // A v1 decoder substitutes lambda for missing projection reports.
            // Compare live reports and all independently encoded bounce loads.
            let missing = |w: &Warm, from_v1: bool| from_v1 && !w.bounced && w.reported == w.lambda;
            if !missing(wa, decoded[0])
                && !missing(wb, decoded[1])
                && let Some(d) = check_contact(
                    shapes,
                    "point.reported",
                    f32_bits(wa.reported[i]),
                    f32_bits(wb.reported[i]),
                )
            {
                return Some(d);
            }
            if let Some(d) = check_contact(
                shapes,
                "point.feature_id",
                u64::from(wa.ids[i]),
                u64::from(wb.ids[i]),
            )
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.lambda",
                    f32_bits(wa.lambda[i]),
                    f32_bits(wb.lambda[i]),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_a.x",
                    f32_bits(wa.anchors[i][0].x),
                    f32_bits(wb.anchors[i][0].x),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_a.y",
                    f32_bits(wa.anchors[i][0].y),
                    f32_bits(wb.anchors[i][0].y),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_a.z",
                    f32_bits(wa.anchors[i][0].z),
                    f32_bits(wb.anchors[i][0].z),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_b.x",
                    f32_bits(wa.anchors[i][1].x),
                    f32_bits(wb.anchors[i][1].x),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_b.y",
                    f32_bits(wa.anchors[i][1].y),
                    f32_bits(wb.anchors[i][1].y),
                )
            })
            .or_else(|| {
                check_contact(
                    shapes,
                    "point.anchor_b.z",
                    f32_bits(wa.anchors[i][1].z),
                    f32_bits(wb.anchors[i][1].z),
                )
            }) {
                return Some(d);
            }
        }
    }
    None
}
