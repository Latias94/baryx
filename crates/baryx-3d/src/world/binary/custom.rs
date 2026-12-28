//! Solver rows and registration order are independent of application state.
use super::*;
use crate::world::binary::{body, count, vec_reserve};
use alloc::vec;
use foundation::binary::{BinaryBudget, BinaryReader, BinaryWriter, check_limit};
impl Custom {
    pub(in crate::world) fn encode(
        &self,
        w: &mut BinaryWriter<'_>,
        reg: &CustomConstraintRegistry3d,
    ) -> Res {
        w.u64(self.next)?;
        w.u64(self.blocks.len() as u64)?;
        for b in &self.blocks {
            let mut payload = Vec::new();
            let mut found = None;
            for codec in reg.codecs() {
                payload.clear();
                if codec.encode_payload(b.object.as_any(), &mut payload)? {
                    found = Some(codec);
                    break;
                }
            }
            let codec = found.ok_or(PhysicsError::BinaryCapabilityMissing)?;
            codec.validate_payload(&payload)?;
            w.u32(codec.codec_id())?;
            w.u32(codec.schema_version())?;
            w.u64(b.id.raw())?;
            w.u32(b.ordinal)?;
            w.u64(b.object.bodies().len() as u64)?;
            for id in b.object.bodies() {
                w.u64(id.raw())?;
            }
            w.u64(b.count as u64)?;
            for row in &b.rows[..b.count] {
                for f in [
                    row.impulse,
                    row.effective_mass,
                    row.bias,
                    row.min_impulse,
                    row.max_impulse,
                    row.softness.mass_scale,
                    row.softness.bias_rate,
                    row.softness.impulse_scale,
                ] {
                    w.finite_f32(f)?;
                }
            }
            w.u64(payload.len() as u64)?;
            w.bytes(&payload)?;
        }
        Ok(())
    }
    pub(in crate::world) fn decode<P: WorldPos3>(
        r: &mut BinaryReader<'_>,
        budget: &mut BinaryBudget,
        reg: &CustomConstraintRegistry3d,
        s: &State<P>,
    ) -> Res<Self> {
        let limits = budget.limits();
        let next = r.u64()?;
        let n = r.budget_records(budget, BinaryLimitKind::Joints, 84)?;
        let mut blocks = vec_reserve(n)?;
        for _ in 0..n {
            let key = (r.u32()?, r.u32()?);
            let codec = reg
                .codecs()
                .find(|x| (x.codec_id(), x.schema_version()) == key)
                .ok_or(PhysicsError::BinaryCapabilityMissing)?;
            let id = UserConstraintId::from_raw(r.u64()?);
            let ordinal = r.u32()?;
            check(id.raw() < next && blocks.last().is_none_or(|b: &Block| b.id.raw() < id.raw()))?;
            let n = r.limited_records(BinaryLimitKind::Bodies, limits.max_bodies, 8)?;
            let mut ids = vec_reserve(n)?;
            let mut dynamic = false;
            let mut seen = alloc::collections::BTreeSet::new();
            for _ in 0..n {
                let id = body(r)?;
                check(seen.insert(id))?;
                dynamic |= s.slot(id)?.body_type() == BodyType::Dynamic;
                ids.push(id);
            }
            check(dynamic)?;
            let nr = count(r, MAX_USER_CONSTRAINT_ROWS_3D)?;
            check(nr > 0)?;
            let mut rows = vec_reserve(nr)?;
            rows.resize(nr, ConstraintRow::default());
            for row in &mut rows[..nr] {
                row.impulse = r.finite_f32()?;
                row.effective_mass = r.finite_f32()?;
                row.bias = r.finite_f32()?;
                row.min_impulse = r.finite_f32()?;
                row.max_impulse = r.finite_f32()?;
                row.softness.mass_scale = r.finite_f32()?;
                row.softness.bias_rate = r.finite_f32()?;
                row.softness.impulse_scale = r.finite_f32()?;
            }
            validate(&rows[..nr])?;
            let len = usize::try_from(r.u64()?).map_err(|_| PhysicsError::CapacityExceeded)?;
            check_limit(BinaryLimitKind::TotalBytes, len, limits.max_total_bytes)?;
            let bytes = r.bytes(len)?;
            let object = codec.decode_world_payload(&ids, bytes, P::IS_F64)?.0;
            check(
                object.bodies() == ids
                    && object.row_count() == nr
                    && object.block_order() == ordinal,
            )?;
            let mut owners = Vec::new();
            dependencies(object.as_ref(), s, &mut owners)?;
            blocks.push(Block {
                id,
                ordinal,
                object,
                rows,
                candidate: vec![ConstraintRow::default(); nr],
                before: vec![0.; nr],
                count: nr,
                live: Vec::new(),
                sleeping_passive: Vec::new(),
                supports: Vec::new(),
                prev_supports: Vec::new(),
                passive_supports: Vec::new(),
                prev_passive_supports: Vec::new(),
                #[cfg(feature = "articulation")]
                links: Default::default(),
                owners,
                ends: Vec::new(),
                steps: 0,
                iters: 0,
                h: 0.,
            });
        }
        Ok(Self {
            owner: Default::default(),
            next,
            blocks,
            spare: Vec::new(),
            order: Vec::new(),
        })
    }
}
