//! Derived scheduling only. All persistent data stays in shape-pair order.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct ContactMember {
    pub pair: usize,
    pub flipped: bool,
    pub first_patch: usize,
}

pub(super) struct ContactEdge {
    pub bodies: [BodyId; 2],
    pub slots: [BodySlot; 2],
    // Inline the common singleton so preparation never follows a member pointer.
    first: ContactMember,
    start: usize,
    len: usize,
    pub patches: usize,
    pub capacity: usize,
}

impl ContactEdge {
    pub fn bucket(&self) -> u32 {
        // 1, 2, 3..4, 5..8, ... without an upper limit.
        usize::BITS - (self.patches - 1).leading_zeros()
    }
}

#[derive(Default)]
pub(super) struct ContactGroups {
    pub edges: Vec<ContactEdge>,
    members: Vec<ContactMember>,
}

impl ContactGroups {
    pub fn reserve(&mut self, n: usize) -> Res {
        reserve(&mut self.edges, n)?;
        reserve(&mut self.members, n)
    }

    #[inline]
    pub fn members<'a>(&'a self, edge: &'a ContactEdge) -> &'a [ContactMember] {
        if edge.len == 1 {
            ::core::slice::from_ref(&edge.first)
        } else {
            &self.members[edge.start..edge.start + edge.len]
        }
    }

    pub fn rebuild(&mut self, keys: &[ContactKey]) -> Res {
        self.reserve(keys.len())?;
        self.edges.clear();
        self.members.clear();
        for (pair, key) in keys.iter().enumerate() {
            let [a, b] = key.slots;
            if key.sensor.is_some() || key.count == 0 || owners(a, b).1 == 0 {
                continue;
            }
            // Put an immovable or prescribed endpoint on A for static kernels.
            let rank = |i: usize| {
                let id = key.bodies[i];
                (
                    key.slots[i].body_type() == BodyType::Dynamic,
                    id.index,
                    id.generation,
                )
            };
            self.members.push(ContactMember {
                pair,
                flipped: rank(1) < rank(0),
                first_patch: 0,
            });
        }
        let order = |m: &ContactMember| {
            let key = &keys[m.pair];
            let i = usize::from(m.flipped);
            let (a, b) = (key.bodies[i], key.bodies[1 - i]);
            (
                a.index,
                a.generation,
                b.index,
                b.generation,
                key.key,
                m.pair,
            )
        };
        if !self.members.is_sorted_by_key(order) {
            self.members.sort_unstable_by_key(order);
        }
        for (start, member) in self.members.iter_mut().enumerate() {
            let key = &keys[member.pair];
            let mut bodies = key.bodies;
            let mut slots = key.slots;
            if member.flipped {
                bodies.reverse();
                slots.reverse();
            }
            let count = usize::from(key.count);
            // Allow a concave child to promote without another allocation.
            let capacity = if key.concave.contains(&true) {
                count.max(8)
            } else {
                count
            };
            if let Some(e) = self.edges.last_mut()
                && e.bodies == bodies
            {
                member.first_patch = e.patches;
                e.len += 1;
                e.patches = e
                    .patches
                    .checked_add(count)
                    .ok_or(PhysicsError::CapacityExceeded)?;
                e.capacity = e
                    .capacity
                    .checked_add(capacity)
                    .ok_or(PhysicsError::CapacityExceeded)?;
            } else {
                self.edges.push(ContactEdge {
                    bodies,
                    slots,
                    first: *member,
                    start,
                    len: 1,
                    patches: count,
                    capacity,
                });
            }
        }
        Ok(())
    }
}
