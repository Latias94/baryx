//! Persistent connectivity of the active solve. The v1 archive addresses bodies
//! by sorted solver ordinal, independent of the graph's reusable node IDs.
use super::*;
use baryx_core::island::{IslandRecord, PersistentIslandGraph};

#[derive(Clone, Copy, Default, Debug)]
struct Member {
    dynamic: bool,
    awake: bool,
    eligible: bool,
}
// Keep a full ordered edge description: matching counts alone cannot prove
// that a packed lane still names the same dynamic/readonly endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ContactEdge {
    bodies: [BodyId; 2],
    shapes: [ShapeId; 2],
    touching: bool,
    solid: bool,
}
impl From<&ContactRecord2d> for ContactEdge {
    fn from(c: &ContactRecord2d) -> Self {
        Self {
            bodies: [c.body_a, c.body_b],
            shapes: [c.shape_a, c.shape_b],
            touching: !c.is_sensor && c.touching,
            solid: !c.is_sensor && c.has_manifold && c.manifold.point_count != 0,
        }
    }
}

#[derive(Clone, Default, Debug)]
pub(super) struct ActiveIslands {
    // Transient pair and contact ordinals, deliberately excluded by copy_into.
    pub(super) stream: alloc::boxed::Box<activity::PairStream>,
    pub(super) fixtures: Vec<Option<boxes::Fixture>>,
    pub(super) box_cache: alloc::boxed::Box<boxes::Cache>,
    pub(super) contact_edges: Vec<ContactEdge>,
    pub(super) same_edges: bool,
    pub(super) all_matched: bool,
    pub(super) complete_pairs: bool,
    pub(super) ownership_changed: bool,
    pub(super) sleep_candidates: bool,
    pub(super) active_slots: Vec<usize>,
    graph: PersistentIslandGraph,
    edges: Vec<(u32, u32)>,
    pending: Vec<(u32, u32)>,
    members: Vec<Member>,
    graph_span: usize,
    record_by_member: Vec<u32>,
    by_node: Vec<u32>,
    records: Vec<IslandRecord>,
    rebuilding: bool,
}
impl ActiveIslands {
    pub(super) fn try_begin_frame(&mut self, n: usize) -> Result<(), PhysicsError> {
        self.members
            .try_reserve(n.saturating_sub(self.members.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.members.clear();
        self.members.resize(n, Member::default());
        self.pending.clear();
        self.rebuilding = true;
        Ok(())
    }
    pub(super) fn try_register_dynamic(
        &mut self,
        i: u32,
        awake: bool,
        eligible: bool,
    ) -> Result<(), PhysicsError> {
        let m = self
            .members
            .get_mut(i as usize)
            .ok_or(PhysicsError::InvalidHandle)?;
        if !m.dynamic {
            let id = self.graph.try_add_body(i, awake)?;
            self.graph_span = self.graph_span.max(i as usize + 1);
            if self.by_node.len() <= id as usize {
                self.by_node.resize(id as usize + 1, u32::MAX);
            }
        }
        *m = Member {
            dynamic: true,
            awake,
            eligible,
        };
        Ok(())
    }
    pub(super) fn union_dynamic(&mut self, a: u32, b: u32) {
        if a == b
            || !self.members.get(a as usize).is_some_and(|m| m.dynamic)
            || !self.members.get(b as usize).is_some_and(|m| m.dynamic)
        {
            return;
        }
        let edge = (a.min(b), a.max(b));
        if self.rebuilding {
            self.pending.push(edge);
        } else {
            // Post-solve promotion of a speculative contact.
            self.graph.link_bodies(a, b);
            self.edges.push(edge);
        }
    }
    fn update_edges(&mut self) {
        for i in 0..self.graph_span {
            if !self.members.get(i).is_some_and(|m| m.dynamic) {
                self.graph.remove_body(i as u32);
            }
        }
        self.graph_span = self.members.len();
        if !self.pending.is_sorted() {
            self.pending.sort_unstable();
        }
        // Post-solve promotions can append out of order.
        if !self.edges.is_sorted() {
            self.edges.sort_unstable();
        }
        let changed = self.pending != self.edges;
        if !changed && self.graph.next_split().is_none() {
            self.rebuilding = false;
            return;
        }
        if changed {
            // Split only components that lost an edge. Replaying all current links once
            // avoids an edge scan per split, even if a whole pile separates at once.
            let mut remaining = self.pending.as_slice();
            for &(a, b) in &self.edges {
                while remaining.first().is_some_and(|&edge| edge < (a, b)) {
                    remaining = &remaining[1..];
                }
                if remaining.first() != Some(&(a, b))
                    && let Some(id) = self.graph.island_of(a)
                {
                    self.graph.mark_edge_removed(id);
                }
            }
            core::mem::swap(&mut self.edges, &mut self.pending);
        }
        while self.graph.next_split().is_some() {
            self.graph.split_one_island([]);
        }
        for &(a, b) in &self.edges {
            self.graph.link_bodies(a, b);
        }
        self.rebuilding = false;
    }
    pub(super) fn finalize(&mut self, sleep: bool) {
        if self.rebuilding {
            self.update_edges();
        }
        self.records.clear();
        self.record_by_member.clear();
        for (i, m) in self.members.iter().enumerate() {
            if m.dynamic {
                let id = self.graph.island_of(i as u32).expect("registered body");
                self.by_node[id as usize] = u32::MAX;
            }
        }
        for (i, m) in self.members.iter().enumerate() {
            if !m.dynamic {
                self.record_by_member.push(u32::MAX);
                continue;
            }
            let id = self.graph.island_of(i as u32).expect("registered body");
            let slot = &mut self.by_node[id as usize];
            if *slot == u32::MAX {
                *slot = self.records.len() as u32;
                self.records.push(IslandRecord {
                    root_body: i as u32,
                    body_count: self.graph.body_count(id),
                    ..Default::default()
                });
            }
            let rec = &mut self.records[*slot as usize];
            rec.awake |= m.awake && (!sleep || !m.eligible);
            self.record_by_member.push(*slot);
        }
        for r in &self.records {
            let id = self.graph.island_of(r.root_body).expect("live component");
            self.graph.set_state(id, r.awake, 0., 0, 0);
        }
    }
    fn record(&self, i: u32) -> Option<&IslandRecord> {
        self.records
            .get(*self.record_by_member.get(i as usize)? as usize)
    }
    pub(super) fn island_root(&self, i: u32) -> u32 {
        self.record(i).map_or(u32::MAX, |r| r.root_body)
    }
    pub(super) fn is_island_awake(&self, i: u32) -> bool {
        self.record(i).is_some_and(|r| r.awake)
    }
    pub(super) fn islands(&self) -> &[IslandRecord] {
        &self.records
    }
    pub(super) fn try_reserve_snapshot_fields(
        &mut self,
        bodies: usize,
    ) -> Result<(), PhysicsError> {
        self.record_by_member
            .try_reserve(bodies.saturating_sub(self.record_by_member.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)?;
        self.records
            .try_reserve(bodies.saturating_sub(self.records.len()))
            .map_err(|_| PhysicsError::CapacityExceeded)
    }
    // Only the canonical last solve is observable. Keep each destination's graph
    // and edge cache together. The next solve reconciles them with its own input.
    pub(super) fn copy_into(&self, dst: &mut Self) {
        dst.stream.reset();
        dst.complete_pairs = false;
        dst.fixtures.clear();
        dst.box_cache.reset();
        dst.contact_edges.clear();
        dst.active_slots.clear();
        dst.same_edges = false;
        dst.ownership_changed = true;
        dst.record_by_member.clone_from(&self.record_by_member);
        dst.records.clone_from(&self.records);
        dst.rebuilding = false;
    }
}
