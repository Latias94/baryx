use super::*;
use crate::joint::{Joint, Phase, angular_error};
use ::core::array::from_fn;
use ::core::ops::{Add, Div, Mul, Neg, Sub};

mod batch;
mod contact;
#[cfg(test)]
mod contact_group_tests;
mod contact_groups;
use contact_groups::*;
mod contact_kernel;
mod independent_static;
mod integrate;
mod island_groups;
#[cfg(test)]
mod joint_regressions;
mod joints;
mod pack;
mod patch;
pub(super) mod policy;
use policy::contact_softness;
mod simd_ops;
mod stages;
mod step;
mod store;
#[cfg(test)]
mod tests;

pub(super) use contact::{conveyor_axis, meets_hit_event_threshold};
pub(super) use integrate::target_velocity;
#[cfg(feature = "articulation")]
pub(super) use integrate::{Budget, integrate_rotation};
pub(super) use island_groups::SolveBudgets;
pub(super) use simd_ops::Pass;

use batch::Stage;
use batch::*;
use contact::*;
use contact_kernel::*;
use integrate::*;
use island_groups::*;
use joints::*;
use pack::*;
use patch::*;
use simd_ops::*;
use stages::Context;
use step::{log_rigid_state, log_state, quarantine_pair, sanitize};
use store::*;

// Exact, ordered inputs to greedy coloring. Full generational handles and
// slots distinguish even a swap-remove followed by reuse of the same index.
#[derive(PartialEq)]
struct ContactKey {
    key: PairKey,
    shapes: [ShapeId; 2],
    bodies: [BodyId; 2],
    slots: [BodySlot; 2],
    sensor: Option<usize>,
    count: u8,
    concave: [bool; 2],
}
#[derive(PartialEq)]
struct JointKey {
    id: JointId,
    bodies: [BodyId; 2],
    slots: [BodySlot; 2],
    kind: Kind,
    collide_connected: bool,
}
#[derive(Default)]
struct Topology {
    components: SolveComponents,
    valid: bool,
    body_epoch: u64,
    shape_epoch: u64,
    joint_epoch: u64,
    awake_body_count: usize,
    awake: Vec<(BodyId, BodySlot)>,
    contacts: Vec<ContactKey>,
    groups: ContactGroups,
    joints: Vec<JointKey>,
    pub(in crate::world) has_phase_joints: bool,
}
// Update in place, avoiding a second copy of the previous frame. A partial
// update on error is never eligible for reuse.
fn match_entry<T: PartialEq>(cache: &mut Vec<T>, index: usize, entry: T) -> bool {
    if let Some(old) = cache.get_mut(index) {
        if *old == entry {
            return true;
        }
        *old = entry;
    } else {
        cache.push(entry);
    }
    false
}
impl Topology {
    fn refresh<P: WorldPos3>(&mut self, s: &State<P>, persistent_contacts: bool) -> Res<bool> {
        let awake = &s.sets.awake_set.sims;
        let mut same = ::core::mem::take(&mut self.valid)
            && self.awake.len() == awake.len()
            && self.contacts.len() == s.contacts.pairs.len()
            && self.joints.len() == s.links.len();
        self.awake.truncate(awake.len());
        reserve(&mut self.contacts, s.contacts.pairs.len())?;
        self.contacts.truncate(s.contacts.pairs.len());
        self.joints.truncate(s.links.len());
        for (i, b) in awake.iter().enumerate() {
            same &= match_entry(&mut self.awake, i, (b.id, s.slot(b.id)?));
        }
        let prev_body_epoch = self.body_epoch;
        let body_epoch = s.ids.body.epoch();
        let shape_epoch = s.ids.shape.epoch();
        let joint_epoch = s.ids.joint.epoch();
        let mut same_contacts = same;
        let skip_contacts = same
            && persistent_contacts
            && prev_body_epoch == body_epoch
            && self.shape_epoch == shape_epoch;
        if !skip_contacts {
            for (i, p) in s.contacts.pairs.iter().enumerate() {
                let [a, b] = p.bodies;
                let [x, y] = p.shapes;
                same_contacts &= match_entry(
                    &mut self.contacts,
                    i,
                    ContactKey {
                        key: p.key,
                        shapes: p.shapes,
                        bodies: p.bodies,
                        slots: [s.slot(a)?, s.slot(b)?],
                        sensor: p.sensor,
                        count: p.count,
                        concave: [
                            s.shape(x)?.data().shape.is_concave(),
                            s.shape(y)?.data().shape.is_concave(),
                        ],
                    },
                );
            }
            if !same_contacts {
                self.groups.rebuild(&self.contacts)?;
                same = false;
            }
            self.shape_epoch = shape_epoch;
        }
        let skip_joints = same
            && prev_body_epoch == body_epoch
            && self.joint_epoch == joint_epoch
            && self.awake_body_count == awake.len();
        if !skip_joints {
            let mut has_phase = false;
            for (i, l) in s.links.iter().enumerate() {
                let d = l.desc;
                has_phase |= matches!(d.kind, JointKind3d::Gear(_) | JointKind3d::RackAndPinion(_));
                same &= match_entry(
                    &mut self.joints,
                    i,
                    JointKey {
                        id: l.id,
                        bodies: [d.body_a, d.body_b],
                        slots: [s.slot(d.body_a)?, s.slot(d.body_b)?],
                        kind: Kind::joint(d),
                        collide_connected: d.collide_connected,
                    },
                );
            }
            self.has_phase_joints = has_phase;
            self.joint_epoch = joint_epoch;
            self.awake_body_count = awake.len();
        }
        self.body_epoch = body_epoch;
        Ok(same)
    }
}
#[derive(Clone, Copy, Default)]
struct SlimBody {
    inv_mass: Vec3,
    inv_i: SymMat3,
    rotation: Quat,
    encoded_state: u32,
    iso_inv_i: f32,
    isotropic: bool,
    is_static: bool,
}
impl SlimBody {
    #[inline(always)]
    fn rigid(self) -> Rigid {
        Rigid {
            rotation: self.rotation,
            state: BodyState3d::default(),
            inv_mass: self.inv_mass,
            inv_i: self.inv_i,
        }
    }
}
#[derive(Default)]
struct Preparation {
    topology: Topology,
    bodies: Vec<SlimBody>,
    has_rotating: bool,
    // dt and material settings are constant within a tick. Index by substeps.
    soft: Vec<Option<[Softness; 2]>>,
}
impl Preparation {
    fn batch_endpoints<P: WorldPos3>(
        &self,
    ) -> impl FnMut(BodySlot, &BodySim3d<P>) -> (SlimBody, Rigid) {
        // Terrain lanes typically share the same body. Keep its immutable
        // endpoint and rigid together, scoped to this preparation only.
        let mut terrain = None;
        move |slot: BodySlot, body: &BodySim3d<P>| {
            if slot.body_type() == BodyType::Static
                && let Some((id, pair)) = terrain
                && id == body.id
            {
                return pair;
            }
            let p = self.endpoint(slot, body);
            let pair = (p, p.rigid());
            if slot.body_type() == BodyType::Static {
                terrain = Some((body.id, pair));
            }
            pair
        }
    }

    #[inline(always)]
    fn endpoint<P: WorldPos3>(&self, slot: BodySlot, sim: &BodySim3d<P>) -> SlimBody {
        if slot.set_index == SET_AWAKE {
            self.bodies[slot.local_index as usize]
        } else {
            let p = sim.prepared(slot.locked_axes().0, 0);
            let inv_mass = p.rigid.inv_mass;
            let inv_i = p.rigid.inv_i;
            let iso_i = isotropic(inv_i);
            SlimBody {
                inv_mass,
                inv_i,
                rotation: p.rigid.rotation,
                encoded_state: p.encoded_state,
                iso_inv_i: if iso_i { inv_i.xx } else { -1.0 },
                isotropic: iso_i && inv_mass.x == inv_mass.y && inv_mass.y == inv_mass.z,
                is_static: p.encoded_state == STATIC_DUMMY_ENCODED
                    && inv_mass == Vec3::ZERO
                    && inv_i == SymMat3::ZERO,
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Scratch {
    prepared: Preparation,
    pub tracks: Tracks,
    graph: ConstraintGraph,
    colors: CanonicalColors,
    proof: DisjointVerifier,
    budget: Vec<Budget>,
    read: Vec<BodyState3d>,
    w4: Pack<4>,
    w8: Pack<8>,
}
#[derive(Clone, Copy, Default, PartialEq)]
enum Kind {
    #[default]
    Contact,
    Spherical,
    Fixed,
    Hinge,
    Rail,
    Distance,
    Joint,
}
impl Kind {
    fn joint(d: JointDesc3d) -> Self {
        match d.kind {
            JointKind3d::Spherical => Self::Spherical,
            JointKind3d::Fixed => Self::Fixed,
            JointKind3d::Distance(..) if d.limit_spring.is_none() => Self::Distance,
            JointKind3d::Revolute(r) if r.is_plain() => Self::Hinge,
            JointKind3d::Prismatic(None, None) => Self::Rail,
            _ => Self::Joint,
        }
    }
    // Only disjoint colors can be partitioned. Keep the original order
    // within each partition and across the entire overflow stage.
    fn partition<'a>(
        ids: &'a [u32],
        topology: &'a Topology,
        overflow: bool,
    ) -> impl Iterator<Item = (Kind, usize)> + 'a {
        const KINDS: [Kind; 6] = [
            Kind::Spherical,
            Kind::Fixed,
            Kind::Distance,
            Kind::Hinge,
            Kind::Rail,
            Kind::Joint,
        ];
        let kinds = if overflow { &KINDS[..1] } else { &KINDS[..] };
        kinds.iter().flat_map(move |&want| {
            ids.iter().filter_map(move |&id| {
                let kind = topology.joints[id as usize].kind;
                (overflow || kind == want).then_some((kind, id as usize))
            })
        })
    }
    fn storage(self) -> Self {
        match self {
            Self::Spherical | Self::Contact => self,
            _ => Self::Joint,
        }
    }
}

impl Scratch {
    #[inline(never)]
    pub(super) fn new_boxed() -> Box<Self> {
        Box::new(Self::default())
    }
    pub(super) fn reserve(&mut self, bodies: usize, pairs: usize, mode: SimdMode) -> Res {
        self.invalidate_colors();
        self.colors.reserve(pairs)?;
        reserve(&mut self.prepared.topology.awake, bodies)?;
        reserve(&mut self.prepared.topology.components.nodes, bodies)?;
        self.prepared.topology.components.budgets.reserve(bodies)?;
        reserve(&mut self.prepared.topology.contacts, pairs)?;
        self.prepared.topology.groups.reserve(pairs)?;
        reserve(&mut self.prepared.topology.joints, pairs)?;
        reserve(&mut self.prepared.bodies, bodies)?;
        reserve(&mut self.prepared.soft, 128)?;
        reserve(&mut self.tracks.offsets, bodies)?;
        reserve(&mut self.tracks.parts, bodies)?;
        reserve(&mut self.tracks.samples, bodies.saturating_mul(16))?;
        reserve(&mut self.budget, bodies)?;
        reserve(&mut self.read, bodies.saturating_add(1))?;
        if bodies > 0 {
            let last = (bodies - 1) as u32;
            let _ = self.graph.try_add_contact(0, &[last]);
            self.graph.clear_preserving_capacity();
            let pair = if bodies > 1 {
                &[0u32, 1][..]
            } else {
                &[0u32][..]
            };
            for _ in 0..32 {
                let _ = self.graph.try_add_contact(0, pair);
            }
            self.graph.clear_preserving_capacity();
            for _ in 0..32 {
                let _ = self.graph.try_add_contact(0, &[0]);
            }
            self.graph.clear_preserving_capacity();
            for _ in 0..32 {
                let _ = self.graph.try_add_joint(0, pair);
            }
            self.graph.clear_preserving_capacity();
            for _ in 0..32 {
                let _ = self.graph.try_add_joint(0, &[0]);
            }
            self.graph.clear_preserving_capacity();
        }
        #[cfg(target_arch = "x86_64")]
        if SimdLevel::resolve(mode) == SimdLevel::Avx2 {
            return self.w8.reserve(pairs);
        }
        let _ = mode;
        self.w4.reserve(pairs)
    }
}

#[derive(Default)]
pub(super) struct Tracks {
    pub bullets: bool,
    pub(super) passage_limit: Option<f32>,
    // Finalization only. Never enables trajectory sampling or dynamic CCD.
    pub(super) static_limit: Option<f32>,
    offsets: Vec<usize>,
    parts: Vec<usize>,
    samples: Vec<(Vec3, Quat)>,
    pub kinematic: bool,
}
impl Scratch {
    pub(super) fn prevents_sleep(&self, i: usize, velocity: Vec3, angular: Vec3) -> bool {
        // An articulated contact can wake a body after the rigid solve. It
        // has no substep sample yet and must stay awake for its first solve.
        let Some(b) = self.budget.get(i) else {
            return true;
        };
        let free = self.read[i + 1];
        let unopposed = |drive: Vec3, delta: Vec3| {
            drive.length_squared() > 1.0e-12 && delta.length_squared() <= 1.0e-12
        };
        unopposed(mask(b.linear, b.bits), free.lin_vel - velocity)
            || unopposed(b.angular, free.ang_vel - angular)
    }
    #[cfg(all(test, feature = "articulation"))]
    pub(super) fn test_budgets(&self, i: usize) -> (u32, u32) {
        self.prepared.topology.components.budgets.get(i)
    }
    pub(super) fn invalidate_colors(&mut self) {
        self.colors.invalidate();
        self.invalidate_plan();
    }
    pub(super) fn invalidate_plan(&mut self) {
        self.prepared.topology.valid = false;

        self.w4.planned = false;
        self.w8.planned = false;
        self.w4.verified.invalidate();
        self.w8.verified.invalidate();
    }
    #[inline]
    pub(in crate::world) fn has_no_phase_joints<P>(&self, s: &State<P>) -> bool
    where
        P: WorldPos3,
    {
        let t = &self.prepared.topology;
        t.valid
            && !t.has_phase_joints
            && t.joint_epoch == s.ids.joint.epoch()
            && t.joints.len() == s.links.len()
    }
    // A high-speed body already touching a thin wall can lose most of its
    // speed in the discrete solve, yet still advance through the wall's core.
    pub(super) fn fast_translation(&self, i: usize, delta: Vec3, threshold: f32) -> bool {
        let limit = threshold * threshold;
        delta.length_squared() >= limit
            || self
                .budget
                .get(i)
                .is_some_and(|b| b.initial_travel_sq >= limit)
    }
    pub fn path(&self, i: usize) -> &[(Vec3, Quat)] {
        if let Some(&start) = self.tracks.offsets.get(i) {
            &self.tracks.samples
                [start..start + self.budget[i].steps as usize * self.tracks.parts[i]]
        } else {
            &[]
        }
    }
}

#[test]
fn torque_prevents_sleep() {
    let mut s = Scratch::default();
    s.budget.push(Budget {
        angular: Vec3::Y,
        ..Default::default()
    });
    s.read.resize(2, Default::default());
    assert!(s.prevents_sleep(0, Vec3::ZERO, Vec3::ZERO));
}

#[test]
fn torque_sleep_replay_is_independent_of_kinematic_slot_history() {
    let dt = 1. / 64.;
    let build = || {
        World3d::try_with_config(
            Vec3::ZERO,
            SolverConfig {
                substeps: 1,
                sleep_time_threshold: dt,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut source = build();
    let id = source
        .create_body(BodyDesc3d::dynamic_at(Vec3::ZERO))
        .unwrap();
    source
        .set_body_mass_properties(id, 1., Vec3::ZERO, SymMat3::from_diagonal(Vec3::ONE))
        .unwrap();
    source.apply_torque(id, Vec3::Y * dt).unwrap();
    let mut snap = World3dSnapshot::default();
    source.capture_snapshot(&mut snap);
    let replay = |mut w: World3d| {
        w.restore_snapshot(&snap).unwrap();
        w.step(dt).unwrap();
        (
            w.is_body_awake(id),
            w.state_digest(DigestMode::ExactInternal).unwrap(),
        )
    };
    let mut reused = build();
    let mut k = BodyDesc3d::kinematic_at(Vec3::ZERO);
    k.angular_velocity = Vec3::Y * (1. / 4096.);
    reused.create_body(k).unwrap();
    reused.step(dt).unwrap();
    let fresh = replay(build());
    assert_eq!(fresh.0, Some(true));
    assert_eq!(fresh, replay(reused));
}
