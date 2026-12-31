use super::{shared::*, *};
use baryx_character::{CharacterContactListener, UpdateSettings};

#[derive(Default)]
struct CrushCount(usize);
impl<P> CharacterContactListener<V, P> for CrushCount {
    fn on_crushed(&mut self) {
        self.0 += 1;
    }
}

#[test]
fn triangular_pistons_crush_once_and_release() {
    let angle = core::f32::consts::TAU / 3.;
    check_pistons(&[Q::IDENTITY, tilt(angle), tilt(-angle)]);
}

pub(super) fn check_pistons(rotations: &[Q]) {
    // Identical local planes at both coordinate widths, translated in the wide world.
    macro_rules! run {
        ($world:ty, $origin:expr, $point:expr, $delta:expr) => {{
            let mut w = <$world>::new();
            let origin = $origin;
            let point = $point;
            let mut walls = Vec::new();
            for &q in rotations {
                let n = q.rotate(V::Y);
                let mut desc = Body::kinematic_at(point(-n * 0.42));
                desc.rotation = q;
                let body = w.create_body(desc).unwrap();
                w.attach_shape(body, Fixture::new(cube(v(2., 0.1, 2.))))
                    .unwrap();
                walls.push(body);
            }
            w.sync_queries().unwrap();
            let mut player = Player::new(Settings::new(ball(V::ZERO)), origin).unwrap();
            let mut listener = CrushCount::default();
            let mut commands = Commands::default();
            let mut before = Vec::new();
            player.capture_state(&mut before);
            let mut closed = Vec::new();
            for replay in [false, true] {
                if replay {
                    player.restore_state(&before).unwrap();
                }
                for (&body, &q) in walls.iter().zip(rotations) {
                    w.set_kinematic_target(body, point(q.rotate(-V::Y) * 0.4), q)
                        .unwrap();
                }
                player
                    .extended_update_with(
                        DT,
                        V::ZERO,
                        UpdateSettings::default(),
                        &w.query_view().unwrap(),
                        &[],
                        &mut listener,
                        &mut commands,
                    )
                    .unwrap();
                assert!(player.is_crushed(), "{:?}", player.active_contacts());
                assert_eq!(listener.0, 1 + usize::from(replay));
                let mut now = Vec::new();
                player.capture_state(&mut now);
                if replay {
                    assert_eq!(now, closed);
                } else {
                    closed = now;
                }
            }
            w.destroy_body(walls[0]).unwrap();
            w.sync_queries().unwrap();
            let escape = rotations[0].rotate(-V::Y);
            let start = player.position();
            player.set_relative_velocity(escape * 6.).unwrap();
            player
                .extended_update_with(
                    DT,
                    V::ZERO,
                    UpdateSettings::default(),
                    &w.query_view().unwrap(),
                    &[],
                    &mut listener,
                    &mut commands,
                )
                .unwrap();
            assert!(!player.is_crushed(), "{:?}", player.active_contacts());
            assert_eq!(listener.0, 2);
            let displacement: V = ($delta)(player.position(), start);
            assert!(
                displacement.dot(escape) > 0.02,
                "{displacement:?} {escape:?}"
            );
        }};
    }
    run!(W, V::ZERO, |p: V| p, |p: V, start: V| p - start);
    #[cfg(feature = "f64-world")]
    {
        let base = P64::splat(50_000.);
        run!(W64, base, |p: V| base.offset(p), |p: P64, start: P64| p
            .sub_to_f32(start));
    }
}

#[test]
fn rotating_platform_handoff_is_order_independent_and_replays() {
    let run = |reverse: bool| {
        let mut w = W::new();
        w.set_gravity(V::ZERO).unwrap();
        let mut decks = Vec::new();
        for sign in if reverse { [1., -1.] } else { [-1., 1.] } {
            let body = w
                .create_body(Body::kinematic_at(v(sign, -0.1, 0.)))
                .unwrap();
            w.attach_shape(body, Fixture::new(cube(v(1., 0.1, 2.))))
                .unwrap();
            w.set_body_velocity(body, V::X * (-0.15 * sign), spin(0.05 * sign))
                .unwrap();
            decks.push((body, sign));
        }
        let mut player = Player::new(Settings::new(ball(V::ZERO)), v(-0.6, 0.32, 0.)).unwrap();
        let mut snapshot = Default::default();
        let mut saved = Vec::new();
        let mut trace = Vec::new();
        let mut states = Vec::new();
        for replay in [false, true] {
            if replay {
                w.restore_snapshot(&snapshot).unwrap();
                player.restore_state(&saved).unwrap();
            }
            for frame in (if replay { 8 } else { 0 })..32 {
                if frame == 8 && !replay {
                    w.capture_snapshot(&mut snapshot);
                    player.capture_state(&mut saved);
                }
                tick(&mut w, &mut player, DT, V::X * 2.25, -V::Y * 9.81);
                assert!(!player.is_crushed());
                let carrier = decks
                    .iter()
                    .find(|(id, _)| Some(*id) == player.ground_body())
                    .map_or(0., |d| d.1);
                let mut bytes = Vec::new();
                player.capture_state(&mut bytes);
                if replay {
                    assert_eq!(bytes, states[frame], "rollback frame {frame}");
                } else {
                    states.push(bytes);
                    trace.push((
                        player.position(),
                        player.linear_velocity(),
                        player.ground_velocity(),
                        player.rotation(),
                        carrier,
                    ));
                }
            }
        }
        assert_eq!(trace[0].4, -1.);
        assert_eq!(trace[31].4, 1.);
        trace
    };
    for (frame, (a, b)) in run(false).into_iter().zip(run(true)).enumerate() {
        assert_eq!(a, b, "insertion order changed frame {frame}");
    }
}
