//! Deterministic math types, scalar IEEE-754 primitives, and lane-wise transcendentals.

#![cfg_attr(
    feature = "serde",
    doc = r#"
## Serde tuples

Fields retain their declared order and precision. Matrices nest column vectors,
transforms nest translation and rotation, and bounds nest the lower and upper corners.

```
use serde::{Deserialize, Serialize, de::value::{Error, SeqDeserializer}};
use verim::DVec2;

let fields = [10_000_000.25, -0.0_f64];
let input = SeqDeserializer::<_, Error>::new(fields.into_iter());
let point = DVec2::deserialize(input).unwrap();
assert_eq!(point.x, fields[0]);
assert_eq!(point.y.to_bits(), fields[1].to_bits());
fn accepts_serializable(_: &impl Serialize) {}
accepts_serializable(&point);
```
"#
)]

mod dmat;
mod dmat3;
mod dmat4;
mod dquat;
mod dvec;
#[cfg(feature = "glam")]
mod interop;
mod mat4;
mod scalar;
#[cfg(feature = "serde")]
mod serde_impl;
mod transcendental;
mod trig;
mod types;

pub use dmat3::DMat3;
pub use dmat4::DMat4;
pub use dquat::DQuat;
pub use dvec::DVec4;
pub use mat4::Mat4;
pub use scalar::*;
pub use transcendental::*;
pub use trig::*;
pub use types::*;
