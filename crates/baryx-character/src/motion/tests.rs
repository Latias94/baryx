use super::*;
use crate::state::{DefaultContactListener, DynamicTuning, StaticConfig};
use alloc::vec;
use baryx_2d::ShapeCastStatus2d;
use baryx_foundation::{
    id::ShapeId,
    math::{Rot2, Vec2},
};

#[derive(Clone, Copy)]
struct SweepSample(ShapeCastStatus2d);

impl SceneVelocity<Vec2, Vec2> for SweepSample {
    fn predicted_contact_velocity(
        &self,
        _: CharacterContact<Vec2, Vec2>,
        _: f32,
    ) -> Result<Option<Vec2>> {
        Ok(Some(Vec2::ZERO))
    }

    fn contact_velocity(&self, _: CharacterContact<Vec2, Vec2>) -> Option<Vec2> {
        Some(Vec2::ZERO)
    }

    fn conveyor_velocity(&self, _: CharacterContact<Vec2, Vec2>) -> Vec2 {
        Vec2::ZERO
    }
}

impl Scene<Vec2, Vec2> for SweepSample {
    type Rotation = Rot2;

    fn rotation(&self) -> Rot2 {
        Rot2::IDENTITY
    }

    fn foot_offset(&self, _: Vec2) -> f32 {
        0.
    }

    fn shape_mid_up(&self, _: Vec2) -> f32 {
        0.
    }

    fn shape_radius(&self) -> f32 {
        0.3
    }

    fn contacts_at(
        &mut self,
        _: Vec2,
        _: Rot2,
        _: f32,
        _: Option<Vec2>,
        out: &mut Vec<Hit<Vec2, Vec2>>,
    ) -> Result {
        out.clear();
        Ok(())
    }

    fn cast(
        &mut self,
        _: Vec2,
        _: Rot2,
        _: Vec2,
        _: f32,
        _: Option<CharacterContact<Vec2>>,
        dt: Option<f32>,
        listener: &mut impl CharacterContactListener<Vec2, Vec2>,
        mut accept: impl FnMut(Hit<Vec2, Vec2>) -> bool,
    ) -> Result<Option<Hit<Vec2, Vec2>>> {
        let mut hit = Hit {
            fraction: 0.5,
            status: self.0.into(),
            contact: CharacterContact {
                body: BodyId::from_raw(0, 1),
                shape: ShapeId::from_raw(0, 1),
                peer: None,
                subshape: 0,
                material: 0,
                position: Vec2::ZERO,
                normal: Vec2::Y,
                surface_normal: Vec2::Y,
                velocity: Vec2::ZERO,
                separation: if self.0 == ShapeCastStatus2d::Hit {
                    0.
                } else {
                    0.001
                },
                is_sensor: false,
                can_push_character: true,
                can_receive_impulses: true,
                had_collision: false,
            },
        };
        let view = *self;
        Ok((accept(hit) && evaluate_sweep_hit(&view, listener, &mut hit, dt)?).then_some(hit))
    }

    fn step_motion(&self, _: BodyId, _: f32) -> Result<Option<StepMotion<Vec2, Vec2, Rot2>>> {
        Ok(None)
    }

    fn follow_rotation(
        &mut self,
        _: Tuning<Vec2>,
        _: Vec2,
        _: BodyId,
        _: Rot2,
        _: &mut impl CharacterContactListener<Vec2>,
    ) -> Result {
        Ok(())
    }

    fn body_type(&self, _: BodyId) -> Option<BodyType> {
        Some(BodyType::Dynamic)
    }

    fn is_body_awake(&self, _: BodyId) -> Option<bool> {
        Some(true)
    }

    fn inverse_mass(&mut self, _: BodyId, _: Vec2, _: Vec2) -> Option<f32> {
        Some(1.)
    }
}

#[test]
fn iteration_cap_limits_travel_without_support_stairs_or_dynamic_push() {
    let static_cfg = StaticConfig {
        predictive: 0.1,
        recovery: 1.,
        sweeps: 8,
        constraints: 8,
        min_time: 1e-5,
        tolerance: 0.001,
        padding: 0.02,
        max_hits: 32,
        reduction_cos: 0.999,
        step_test: 0.15,
        min_step_forward: 0.02,
        cos_angle_forward_contact: 0.258_819_04,
    };
    let dynamic_cfg = DynamicTuning {
        up: Vec2::Y,
        slope_cos: 0.6,
        mass: 1.,
        max_strength: 100.,
        shape_offset: Vec2::ZERO,
        supporting_volume: None,
        step_up: Vec2::Y * 0.4,
        step_extra: -Vec2::Y * 0.05,
        snap: -Vec2::Y * 0.5,
        enhanced_internal_edge_removal: false,
        knockback: crate::state::KnockbackSettings::default(),
    };
    let cfg = Tuning::from_parts(static_cfg, dynamic_cfg);
    for (status, confirmed) in [
        (ShapeCastStatus2d::Hit, true),
        (ShapeCastStatus2d::IterationCap, false),
    ] {
        let mut scene = SweepSample(status);
        let mut state = Runtime::new(Vec2::Y, dynamic_cfg);
        state.velocity = -Vec2::Y;
        let mut active = ActiveContacts::new();
        let mut scratch = Scratch::default();
        let mut listener = DefaultContactListener;
        let stopped = step(
            cfg,
            state,
            &mut active,
            1.,
            Vec2::ZERO,
            UpdateSettings::default(),
            &mut scene,
            &mut listener,
            &mut scratch,
        )
        .unwrap();
        assert!((stopped.position.y - 0.52).abs() < 1e-6);
        assert!(stopped.support.is_none());
        assert_eq!(!scratch.pushes.is_empty(), confirmed);
        assert_eq!(
            stairs(
                cfg,
                state.position,
                Vec2::X * 0.3,
                &mut scene,
                &mut listener,
                &mut scratch,
            )
            .unwrap()
            .is_some(),
            confirmed
        );
        assert_eq!(
            stick_to_floor(cfg, &mut state, &mut active, &mut scene, &mut listener).unwrap(),
            confirmed
        );
        assert_eq!(state.support.is_some(), confirmed);
    }
}

fn test_tuning_2d() -> Tuning<Vec2> {
    let static_cfg = StaticConfig {
        predictive: 0.1,
        recovery: 1.,
        sweeps: 8,
        constraints: 8,
        min_time: 1e-5,
        tolerance: 0.001,
        padding: 0.02,
        max_hits: 32,
        reduction_cos: 0.999,
        step_test: 0.15,
        min_step_forward: 0.02,
        cos_angle_forward_contact: 0.258_819_04,
    };
    let dynamic_cfg = DynamicTuning {
        up: Vec2::Y,
        slope_cos: 0.642_787_6, // cos(50 deg)
        mass: 70.,
        max_strength: 100.,
        shape_offset: Vec2::ZERO,
        supporting_volume: None,
        step_up: Vec2::Y * 0.4,
        step_extra: -Vec2::Y * 0.05,
        snap: -Vec2::Y * 0.5,
        enhanced_internal_edge_removal: true,
        knockback: crate::state::KnockbackSettings::default(),
    };
    Tuning::from_parts(static_cfg, dynamic_cfg)
}

fn make_hit_2d(
    body_idx: u32,
    subshape: u32,
    pos: Vec2,
    normal: Vec2,
    surface_normal: Vec2,
    separation: f32,
) -> Hit<Vec2, Vec2> {
    Hit {
        fraction: 0.0,
        status: CastStatus::Hit,
        contact: CharacterContact {
            body: BodyId::from_raw(body_idx, 1),
            shape: ShapeId::from_raw(body_idx, 1),
            peer: None,
            subshape,
            material: 0,
            position: pos,
            normal: normal.normalize_or_zero(),
            surface_normal: surface_normal.normalize_or_zero(),
            velocity: Vec2::ZERO,
            separation,
            is_sensor: false,
            can_push_character: true,
            can_receive_impulses: true,
            had_collision: false,
        },
    }
}

#[test]
fn filter_enhanced_internal_edges_preserves_walls_curbs_gaps_and_handles_over_256_order_independently()
 {
    let cfg = test_tuning_2d();

    // 1. Floor face + vertical wall/curb corner + 70-deg steep barrier + separated platform gap
    //    + genuine adjacent coplanar seam + >256 raw hits.
    let floor_face = make_hit_2d(1, 0, Vec2::new(0.0, 0.0), Vec2::Y, Vec2::Y, 0.01);
    let wall_edge = make_hit_2d(
        2,
        0,
        Vec2::new(0.05, 0.0),
        Vec2::new(-0.6, 0.8),
        Vec2::new(-1.0, 0.0),
        0.01,
    );
    let steep_barrier = make_hit_2d(
        3,
        0,
        Vec2::new(0.05, 0.0),
        Vec2::new(-0.5, 0.866),
        Vec2::new(-0.94, 0.342), // ~70 deg steep barrier facing into character
        0.01,
    );
    let separated_gap_edge = make_hit_2d(
        4,
        0,
        Vec2::new(0.30, 0.0), // 30 cm real gap away from floor face
        Vec2::new(-0.6, 0.8),
        Vec2::Y,
        0.01,
    );
    let true_seam_edge = make_hit_2d(
        5,
        0,
        Vec2::new(0.04, 0.0), // 4 cm adjacent coplanar seam
        Vec2::new(-0.3, 0.954),
        Vec2::Y,
        0.01,
    );

    let mut base_hits = Vec::with_capacity(280);
    // Add 270 unrelated non-coplanar background hits so total > 256!
    for k in 0..270u32 {
        base_hits.push(make_hit_2d(
            100 + k,
            k,
            Vec2::new(5.0 + k as f32 * 0.01, 2.0),
            Vec2::new(-1.0, 0.0),
            Vec2::new(-1.0, 0.0),
            0.05,
        ));
    }
    base_hits.push(floor_face);
    base_hits.push(wall_edge);
    base_hits.push(steep_barrier);
    base_hits.push(separated_gap_edge);
    base_hits.push(true_seam_edge);
    assert!(base_hits.len() > 256);

    let run = |mut hits: Vec<Hit<Vec2, Vec2>>| -> Vec<Hit<Vec2, Vec2>> {
        let mut overrides = Vec::new();
        filter_enhanced_internal_edges(
            cfg,
            0.3,
            Some(Vec2::new(5.0, 0.0)),
            &mut hits,
            &mut overrides,
        );
        hits
    };

    let fwd = run(base_hits.clone());
    let mut rev_in = base_hits.clone();
    rev_in.reverse();
    let rev = run(rev_in);

    // Deterministic permutation invariance (bit-exact across all >256 hits).
    assert_eq!(fwd.len(), rev.len());
    for (a, b) in fwd.iter().zip(rev.iter()) {
        assert_eq!(a.contact.identity_key(), b.contact.identity_key());
        assert_eq!(a.contact.normal.x.to_bits(), b.contact.normal.x.to_bits());
        assert_eq!(a.contact.normal.y.to_bits(), b.contact.normal.y.to_bits());
        assert_eq!(
            a.contact.surface_normal.x.to_bits(),
            b.contact.surface_normal.x.to_bits()
        );
        assert_eq!(
            a.contact.surface_normal.y.to_bits(),
            b.contact.surface_normal.y.to_bits()
        );
    }

    let find_body = |id: u32| {
        fwd.iter()
            .find(|h| h.contact.body == BodyId::from_raw(id, 1))
            .unwrap()
    };
    // Vertical wall edge MUST keep its blocking normal & wall surface normal.
    assert!(find_body(2).contact.normal.x < -0.5);
    assert!(find_body(2).contact.surface_normal.x < -0.99);
    // 70-deg steep barrier MUST NOT be flattened into walkable floor.
    assert!(find_body(3).contact.normal.x < -0.4);
    assert!(find_body(3).contact.surface_normal.x < -0.9);
    // Separated platform across 30 cm gap MUST keep its blocking lip normal (neither Pass 1 nor Pass 2 erases it).
    assert!(find_body(4).contact.normal.x < -0.5);
    // Genuine coplanar seam (even past index 256 in original input!) MUST be smoothed to floor normal +Y.
    assert!(find_body(5).contact.normal.y > 0.9999);
    assert!(abs_f32(find_body(5).contact.normal.x) < 1e-4);

    // 2. Best-face deterministic selection: two competing valid faces, pick max `face_sn.dot(edge_n)`.
    // Both faces are coplanar-enough / valid buried-edge candidates with different normals;
    // verify order independence regardless of face insertion order.
    let face_a = make_hit_2d(
        10,
        0,
        Vec2::new(0.0, 0.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(0.0, 1.0),
        0.01,
    );
    let face_b = make_hit_2d(
        11,
        0,
        Vec2::new(0.0, 0.0),
        Vec2::new(0.15, 0.988_686),
        Vec2::new(0.15, 0.988_686),
        0.01,
    );
    let edge_ab = make_hit_2d(
        12,
        0,
        Vec2::new(0.005, -0.0005), // lies within plane_tol of BOTH face_a (y=0) and face_b!
        Vec2::new(0.25, 0.968_246),
        Vec2::new(0.15, 0.988_686),
        0.01,
    );
    let r1 = run(vec![face_a, face_b, edge_ab]);
    let r2 = run(vec![face_b, face_a, edge_ab]);
    let e1 = r1
        .iter()
        .find(|h| h.contact.body == BodyId::from_raw(12, 1))
        .unwrap();
    let e2 = r2
        .iter()
        .find(|h| h.contact.body == BodyId::from_raw(12, 1))
        .unwrap();
    assert_eq!(e1.contact.normal, e2.contact.normal);
    // face_b has higher dot with edge_ab (0.995 vs 0.968) and matches edge_ab's plane.
    assert!((e1.contact.normal.x - face_b.contact.surface_normal.x).abs() < 1e-4);
}

#[test]
fn downhill_tile_welds_backward_edge_but_preserves_outside_corner() {
    // Flat tile A ends at x=0. Tile B descends at 15 degrees to the right.
    let flat = make_hit_2d(1, 0, Vec2::new(-0.04, 0.), Vec2::Y, Vec2::Y, 0.01);
    let downhill = Vec2::new(0.258_819_04, 0.965_925_8);
    // At the far side of an outside drop, the contact normal points away
    // from the supporting patch. Keep that normal, including on a bevel.
    for (x, surface, expected) in [
        (-0.6, downhill, Vec2::Y),
        (0.6, downhill, Vec2::new(0.6, 0.8)),
        (0.6, Vec2::X, Vec2::new(0.6, 0.8)),
    ] {
        let edge = make_hit_2d(2, 0, Vec2::ZERO, Vec2::new(x, 0.8), surface, 0.01);
        let mut hits = [edge, flat];
        filter_enhanced_internal_edges(
            test_tuning_2d(),
            0.3,
            Some(Vec2::X),
            &mut hits,
            &mut Vec::new(),
        );
        let result = hits.iter().find(|h| h.key() == edge.key()).unwrap();
        assert_eq!(result.contact.normal, expected);
        if x > 0. {
            assert_eq!(result.contact.surface_normal, edge.contact.surface_normal);
        }
    }
}

#[test]
fn closing_18_3_degree_wedge_and_third_plane_do_not_eject_or_jitter() {
    let mut constraints = Constraints::default();
    // The unguarded intersection requires >6 times the closing speed.
    for sign in [-1., 1.] {
        let n = Rot2::from_radians(sign * 9.15_f32.to_radians()).rotate(Vec2::Y * sign);
        constraints.add(n, 1., 1, 8, None);
    }
    assert!(!constraints.pinched());
    assert_eq!(constraints.solve(Vec2::ZERO), Vec2::ZERO);
    constraints.add(Vec2::X, 0., 2, 8, None);
    let mut v = Vec2::X;
    for _ in 0..32 {
        v = constraints.solve(v);
        assert!(v.length() < 1e-5, "{v:?}");
    }
}
