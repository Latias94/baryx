use super::Solved;
use crate::state::*;

type Contribution<T, V> = (T, V, V);

pub(crate) struct RootMotion<V> {
    wish: V,
    delta: V,
    combined: V,
}

impl<V: Vector> RootMotion<V> {
    pub fn new<R>(
        dt: f32,
        gravity: V,
        wish: V,
        delta: V,
        rotation: R,
        validate: impl FnOnce(R) -> Result<R>,
    ) -> Result<(Self, R)> {
        finite(dt.is_finite() && gravity.finite() && wish.finite() && delta.finite())?;
        check((1e-8..=1e3).contains(&dt))?;
        let rotation = validate(rotation)?;
        let combined = (wish + delta * (1. / dt)).clean();
        finite(
            (combined * dt).length_squared().is_finite()
                && (wish * dt).length_squared().is_finite()
                && (gravity * dt).finite(),
        )?;
        Ok((
            Self {
                wish,
                delta,
                combined,
            },
            rotation,
        ))
    }

    // A dry solve isolates the wish contribution. Only the combined solve's
    // staged pushes, contacts and passage history survive to publication.
    pub fn solve<P: Position<V>, R, E>(
        self,
        initial: Runtime<V, P>,
        mut run: impl FnMut(Runtime<V, P>, bool) -> Result<Solved<V, P, R, E>>,
    ) -> Result<Contribution<Solved<V, P, R, E>, V>> {
        let with_velocity = |velocity| Runtime {
            velocity,
            ..initial
        };
        let baseline = if self.delta == V::ZERO {
            None
        } else {
            Some(run(with_velocity(self.wish), false)?.state.position)
        };
        let solved = run(with_velocity(self.combined), true)?;
        let applied = baseline.map_or(V::ZERO, |start| {
            solved.state.position.difference(start).clean()
        });
        Ok((solved, applied, (self.delta - applied).clean()))
    }
}
