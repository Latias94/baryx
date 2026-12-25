use super::*;
use crate::state::{DefaultContactListener, DynamicTuning, StaticConfig};
use baryx_2d::ShapeCastStatus2d;
use baryx_foundation::{
    id::ShapeId,
    math::{Rot2, Vec2},
};

struct SweepSample(ShapeCastStatus2d);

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
        mut accept: impl FnMut(Hit<Vec2, Vec2>) -> bool,
    ) -> Result<Option<Hit<Vec2, Vec2>>> {
        let hit = Hit {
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
        Ok(accept(hit).then_some(hit))
    }

    fn step_motion(&self, _: BodyId, _: f32) -> Result<Option<StepMotion<Vec2, Vec2, Rot2>>> {
        Ok(None)
    }

    fn follow_rotation(&mut self, _: Tuning<Vec2>, _: Vec2, _: BodyId, _: Rot2) -> Result {
        Ok(())
    }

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

    fn body_type(&self, _: BodyId) -> Option<BodyType> {
        Some(BodyType::Dynamic)
    }

    fn is_body_awake(&self, _: BodyId) -> Option<bool> {
        Some(true)
    }

    fn inverse_mass(&self, _: BodyId, _: Vec2, _: Vec2) -> Option<f32> {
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
