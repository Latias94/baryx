use super::*;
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

    fn contacts_at(&mut self, _: Vec2, _: Rot2, _: f32, out: &mut Vec<Hit<Vec2, Vec2>>) -> Result {
        out.clear();
        Ok(())
    }

    fn cast(
        &mut self,
        _: Vec2,
        _: Rot2,
        _: Vec2,
        _: Option<CharacterContact<Vec2>>,
        mut accept: impl FnMut(Hit<Vec2, Vec2>) -> bool,
    ) -> Result<Option<Hit<Vec2, Vec2>>> {
        let hit = Hit {
            fraction: 0.5,
            status: self.0.into(),
            contact: CharacterContact {
                body: BodyId::from_raw(0, 1),
                shape: ShapeId::from_raw(0, 1),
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

    fn predicted_velocity(&self, _: BodyId, _: Vec2, _: f32) -> Result<Option<Vec2>> {
        Ok(Some(Vec2::ZERO))
    }

    fn velocity(&self, _: BodyId, _: Vec2) -> Option<Vec2> {
        Some(Vec2::ZERO)
    }

    fn inverse_mass(&self, _: BodyId, _: Vec2, _: Vec2) -> Option<f32> {
        Some(1.)
    }
}

#[test]
fn iteration_cap_limits_travel_without_support_stairs_or_dynamic_push() {
    let cfg = Tuning {
        up: Vec2::Y,
        slope_cos: 0.6,
        inverse_mass: 1.,
        max_strength: 100.,
        predictive: 0.1,
        recovery: 1.,
        sweeps: 8,
        constraints: 8,
        min_time: 1e-5,
        tolerance: 0.001,
        padding: 0.02,
        max_hits: 32,
        reduction_cos: 0.999,
        step_up: Vec2::Y * 0.4,
        step_test: 0.15,
        step_extra: -Vec2::Y * 0.05,
        snap: -Vec2::Y * 0.5,
    };
    for (status, confirmed) in [
        (ShapeCastStatus2d::Hit, true),
        (ShapeCastStatus2d::IterationCap, false),
    ] {
        let mut scene = SweepSample(status);
        let mut state = Runtime::new(Vec2::Y);
        state.velocity = -Vec2::Y;
        let mut scratch = Scratch::default();
        let stopped = step(
            cfg,
            state,
            1.,
            Vec2::ZERO,
            UpdateSettings::default(),
            &mut scene,
            &mut scratch,
        )
        .unwrap();
        assert!((stopped.position.y - 0.52).abs() < 1e-6);
        assert!(stopped.support.is_none());
        assert_eq!(!scratch.pushes.is_empty(), confirmed);
        assert_eq!(
            stairs(cfg, state.position, Vec2::X * 0.3, &mut scene)
                .unwrap()
                .is_some(),
            confirmed
        );
        assert_eq!(
            stick_to_floor(cfg, &mut state, &mut scene).unwrap(),
            confirmed
        );
        assert_eq!(state.support.is_some(), confirmed);
    }
}
