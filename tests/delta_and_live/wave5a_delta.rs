//! Delta-only peer synchronization regressions.
use super::*;
use alloc::vec::Vec;
use baryx_foundation::error::PhysicsError;

#[cfg(feature = "2d")]
mod two {
    use super::*;
    use baryx_2d::*;

    #[test]
    fn origin_shift_does_not_replay_on_receiver_and_teleports_expire() {
        let make = || {
            let mut w = World2d::try_with_config(Vec2::ZERO, Default::default()).unwrap();
            let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::X)).unwrap();
            w.create_body(BodyDesc2d::static_at(Vec2::Y)).unwrap();
            (w, b)
        };
        let (mut src, b) = make();
        let (mut dst, _) = make();
        let mut enc = DeltaEncoder2d::new();
        enc.sync_baseline(&src);
        let delta = Vec2::new(128., -32.);
        assert_eq!(
            enc.shift_origin(Vec2::splat(f32::NAN)),
            Err(PhysicsError::NonFinite)
        );
        src.shift_origin(delta).unwrap();
        dst.shift_origin(delta).unwrap();
        enc.shift_origin(delta).unwrap();
        let mut packet = Vec::new();
        assert!(
            enc.encode_delta(&src, &mut packet)
                .unwrap()
                .bodies
                .is_empty()
        );
        src.set_body_transform(
            b,
            Transform2 {
                p: Vec2::Y - delta,
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
        src.step_default(1. / 60.).unwrap();
        let frame = enc.encode_delta(&src, &mut packet).unwrap();
        assert!(frame.bodies[0].flags.teleported);
        DeltaDecoder2d::new()
            .apply_delta(&mut dst, &packet)
            .unwrap();
        assert_eq!(dst.body_transform(b).unwrap().p, Vec2::Y - delta);
        enc.encode_delta(&src, &mut packet).unwrap();
        assert_eq!(packet.len(), DELTA_HEADER_LEN);
    }

    // The sender has independent bodies. The receiver has a joint between the first two
    // and has already disabled the third, so applying flags by ID would lose the wake.
    macro_rules! exercise_island {
        ($src:ident,$dst:ident,$ids:expr,$encoder:expr,$decoder:expr) => {{
            let [a, b, c] = $ids;
            $dst.create_joint(JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO))
                .unwrap();
            $dst.set_body_enabled(c, false).unwrap();
            $src.set_body_sleeping(a, true).unwrap();
            let mut enc = $encoder;
            enc.sync_baseline(&$src);
            $src.wake_body(a).unwrap();
            $src.set_body_sleeping(b, true).unwrap();
            $src.set_body_sleeping(c, true).unwrap();
            let mut packet = Vec::new();
            let frame = enc.encode_delta(&$src, &mut packet).unwrap();
            assert!(frame.bodies[0].flags.woke_up);
            assert!(frame.bodies[1].flags.went_to_sleep && frame.bodies[2].flags.went_to_sleep);
            $decoder.apply_delta(&mut $dst, &packet).unwrap();
            assert_eq!($dst.is_body_awake(a), Some(true));
            assert_eq!($dst.is_body_awake(b), Some(true));
            assert_eq!($dst.is_body_enabled(c), Some(false));
        }};
    }
    #[test]
    fn wake_wins_over_island_sleep_and_disabled_receiver_skips_sleep() {
        let mut src = World2d::new();
        let mut dst = World2d::new();
        let ids = [0., 2., 4.].map(|x| {
            let desc = BodyDesc2d::dynamic_at(Vec2::X * x);
            let id = src.create_body(desc).unwrap();
            assert_eq!(dst.create_body(desc).unwrap(), id);
            id
        });
        exercise_island!(src, dst, ids, DeltaEncoder2d::new(), DeltaDecoder2d::new());
    }
    #[cfg(feature = "f64-world")]
    #[test]
    fn hybrid_island_transitions_and_same_tick_teleport() {
        let mut src = World2dF64::new();
        let mut dst = World2dF64::new();
        let ids = [0., 2., 4.].map(|x| {
            let p = DVec2::new(x, 0.);
            let id = src.create_body_f64(p, BodyDesc2d::default()).unwrap();
            assert_eq!(dst.create_body_f64(p, BodyDesc2d::default()).unwrap(), id);
            id
        });
        exercise_island!(
            src,
            dst,
            ids,
            DeltaEncoder2dF64::new(),
            DeltaDecoder2dF64::new()
        );
        let mut enc = DeltaEncoder2dF64::new();
        enc.sync_baseline(&src);
        src.set_body_transform_f64(
            ids[0],
            WorldTransform2F64 {
                p: DVec2::new(12., 0.),
                q: Rot2::IDENTITY,
            },
        )
        .unwrap();
        src.step_default(1. / 60.).unwrap();
        let mut packet = Vec::new();
        let first = enc.encode_delta(&src, &mut packet).unwrap();
        assert!(first.bodies[0].flags.teleported);
        enc.encode_delta(&src, &mut packet).unwrap();
        assert_eq!(packet.len(), DELTA_HEADER_LEN);
    }
}

#[cfg(feature = "3d")]
mod three {
    use super::*;
    use baryx_3d::*;

    fn rebase<P: WorldPos3>(delta: P) {
        let mut src = World3dCore::<P>::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let mut dst = World3dCore::<P>::try_with_config(Vec3::ZERO, Default::default()).unwrap();
        let b = src
            .create_body(BodyDesc3d::dynamic_at(P::default()))
            .unwrap();
        assert_eq!(
            dst.create_body(BodyDesc3d::dynamic_at(P::default()))
                .unwrap(),
            b
        );
        let mut enc = DeltaEncoder3dCore::<P>::new();
        enc.sync_baseline(&src);
        assert_eq!(
            enc.shift_origin(P::from_dvec3(DVec3::new(0., f64::INFINITY, 0.))),
            Err(PhysicsError::NonFinite)
        );
        src.shift_origin(delta).unwrap();
        dst.shift_origin(delta).unwrap();
        enc.shift_origin(delta).unwrap();
        let mut packet = Vec::new();
        assert!(
            enc.encode_delta(&src, &mut packet)
                .unwrap()
                .bodies
                .is_empty()
        );
        let p = src.body_transform(b).unwrap().p.add_f32(Vec3::Y);
        src.set_body_transform(b, p, Quat::IDENTITY).unwrap();
        src.step(1. / 60.).unwrap();
        let first = enc.encode_delta(&src, &mut packet).unwrap();
        assert!(first.bodies[0].flags.teleported);
        DeltaDecoder3dCore::<P>::new()
            .apply_delta(&mut dst, &packet)
            .unwrap();
        assert_eq!(dst.body_transform(b).unwrap().p, p);
        enc.encode_delta(&src, &mut packet).unwrap();
        assert_eq!(packet.len(), DELTA_HEADER_LEN);
    }
    #[test]
    fn origin_shift_and_same_tick_teleport() {
        rebase(Vec3::new(128., -32., 1.));
    }
    #[cfg(feature = "f64-world")]
    #[test]
    fn double_precision_shift_and_same_tick_teleport() {
        rebase(DVec3::new(100_000_000.25, -32., 1.));
    }

    #[test]
    fn island_wakes_last_and_disabled_receiver_skips_velocity_and_sleep() {
        let mut src = World3d::new();
        let mut dst = World3d::new();
        let [a, b, c] = [0., 2., 4.].map(|x| {
            let p = Vec3::X * x;
            let id = src.create_body(BodyDesc3d::dynamic_at(p)).unwrap();
            assert_eq!(dst.create_body(BodyDesc3d::dynamic_at(p)).unwrap(), id);
            id
        });
        dst.create_joint(JointDesc3d::fixed(a, b, Default::default()))
            .unwrap();
        dst.set_body_enabled(c, false).unwrap();
        src.set_body_sleeping(a, true).unwrap();
        src.set_body_velocity(c, Vec3::Y, Vec3::ZERO).unwrap();
        let mut enc = DeltaEncoder3d::new();
        enc.sync_baseline(&src);
        src.wake_body(a).unwrap();
        src.set_body_sleeping(b, true).unwrap();
        src.set_body_sleeping(c, true).unwrap();
        let mut packet = Vec::new();
        let frame = enc.encode_delta(&src, &mut packet).unwrap();
        assert!(frame.bodies[0].flags.woke_up);
        assert!(frame.bodies[1].flags.went_to_sleep && frame.bodies[2].flags.went_to_sleep);
        assert!(frame.bodies[2].linear_velocity.is_some());
        DeltaDecoder3d::new()
            .apply_delta(&mut dst, &packet)
            .unwrap();
        assert_eq!(dst.is_body_awake(a), Some(true));
        assert_eq!(dst.is_body_awake(b), Some(true));
        assert_eq!(dst.is_body_enabled(c), Some(false));
    }
}
