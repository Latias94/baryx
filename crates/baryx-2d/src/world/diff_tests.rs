use super::*;

#[test]
fn typed_field_values_preserve_width_and_flags() {
    use baryx_core::DiffValue::*;
    let a = 0x1234_0000_0000_0001;
    let b = u64::MAX;
    assert_eq!(
        check_bits_global::<Vec2>("target.world.x", a, b)
            .unwrap()
            .value(),
        Some(F64 { a, b })
    );
    assert_eq!(
        check_bits_body::<Vec2>(BodyId::NULL, "sleep_drift.com", a, b)
            .unwrap()
            .value(),
        Some(U64 { a, b })
    );
    assert_eq!(
        check_bits_shape::<Vec2>(ShapeId::NULL, "filter.filters", 12, 35)
            .unwrap()
            .value(),
        Some(Int { a: 12, b: 35 })
    );
    assert_eq!(
        check_bits_joint::<Vec2>(JointId::NULL, "enable_motor", 1, 0)
            .unwrap()
            .value(),
        Some(Bool { a: true, b: false })
    );
    assert_eq!(
        check_bits_contact::<Vec2>([ShapeId::NULL; 2], "point.separation", 1, 2)
            .unwrap()
            .value(),
        Some(F32 { a: 1, b: 2 })
    );
    assert_eq!(WorldStateDiff2d::<Vec2>::DigestUnavailable.value(), None);
}

#[test]
fn diff_values_cover_all_scalar_count_and_handle_variants() {
    use WorldStateDiff2d::*;
    use baryx_core::DiffValue as V;
    let (a, b) = (1, 2);
    for d in [
        WorldStateDiff2d::<Vec2>::BodyCount { a, b },
        ShapeCount { a, b },
        JointCount { a, b },
        ContactCount { a, b },
    ] {
        assert_eq!(d.value(), Some(V::Int { a: 1, b: 2 }));
    }
    let body = BodyId::from_raw(3, 4);
    let shape = ShapeId::from_raw(3, 4);
    let joint = JointId::from_raw(3, 4);
    let other = BodyId::from_raw(3, 5);
    let (a, b) = (body.raw(), other.raw());
    for d in [
        WorldStateDiff2d::<Vec2>::StepIndex { a, b },
        BodyHandle {
            slot: 3,
            a: body,
            b: other,
        },
        ShapeHandle {
            slot: 3,
            a: shape,
            b: ShapeId::from_raw(3, 5),
        },
        JointHandle {
            slot: 3,
            a: joint,
            b: JointId::from_raw(3, 5),
        },
    ] {
        assert_eq!(d.value(), Some(V::U64 { a, b }));
    }
    let (a_bits, b_bits) = (1, 2);
    for d in [
        GlobalField {
            field: "gravity.x",
            a_bits,
            b_bits,
        },
        BodyPosition {
            a: Vec2::ZERO,
            b: Vec2::X,
            id: body,
            field: "position.x",
            a_bits,
            b_bits,
        },
        ShapeField {
            id: shape,
            field: "friction",
            a_bits,
            b_bits,
        },
        JointField {
            id: joint,
            field: "hertz",
            a_bits,
            b_bits,
        },
        ContactField {
            shapes: [shape, ShapeId::from_raw(4, 1)],
            field: "normal.x",
            a_bits,
            b_bits,
        },
    ] {
        assert_eq!(d.value(), Some(V::F32 { a: 1, b: 2 }));
    }
}
