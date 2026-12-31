//! Optional suffix following the v1 shape-order ranks. Old worlds end there.
use super::*;
use crate::world::binary::{flag, tfr, tfw, v3r, v3w};
use foundation::binary::{BinaryBudget, BinaryReader, BinaryWriter};
use foundation::error::BinaryLimitKind;
const TAG: u32 = u32::from_le_bytes(*b"ALP1");
impl Loops {
    pub(in crate::world::trees) fn hash(&self, h: &mut CanonicalHasher, exact: bool) -> Res {
        if self.joints.is_empty() && (!exact || self.last == 0) {
            return Ok(());
        }
        h.push_u32(TAG);
        h.push_u64(self.joints.len() as u64);
        if exact {
            h.push_u64(self.last);
        }
        for j in &self.joints {
            h.push_u64(j.id.0);
            h.push_u32(j.desc.kind as u32);
            for (end, frame) in j.desc.endpoints.into_iter().zip(j.desc.frames) {
                match end {
                    Link(id) => {
                        h.push_u32(0);
                        id.hash(h);
                    }
                    Body(id) => {
                        h.push_u32(1);
                        h.push_u64(id.raw());
                    }
                }
                h.push_vec3(frame.p)?;
                h.push_quat(frame.q)?;
            }
            for x in j.desc.gains() {
                h.push_f32(x)?;
            }
            if exact {
                for v in j.warm.lambda {
                    h.push_vec3(v)?;
                }
                h.push_f32(j.warm.h)?;
            }
        }
        Ok(())
    }
}
impl<P: WorldPos3> Trees<P> {
    pub(in crate::world::trees) fn validate_loops(&self, s: &State<P>) -> Res {
        let mut previous = 0;
        for j in &self.loops.joints {
            check(
                previous < j.id.0
                    && j.id.0 <= self.loops.last
                    && j.desc.endpoints[0] < j.desc.endpoints[1],
            )?;
            previous = j.id.0;
            j.desc.validate(s, false)?;
            let h = j.warm.h;
            check(h.is_finite() && h >= 0.)?;
            for (v, cap) in j.warm.lambda.into_iter().zip(j.desc.limits(h)) {
                let v = DVec3::from(v);
                check(v.dot(v) <= cap * cap * (1. + 1e-6))?;
            }
        }
        Ok(())
    }
    pub(in crate::world) fn encode_loops(&self, w: &mut BinaryWriter<'_>) -> Res {
        if self.loops.joints.is_empty() && self.loops.last == 0 {
            return Ok(());
        }
        w.u32(TAG)?;
        w.u64(self.loops.last)?;
        w.u64(self.loops.joints.len() as u64)?;
        for j in &self.loops.joints {
            w.u64(j.id.0)?;
            w.u8(j.desc.kind as u8)?;
            for (end, frame) in j.desc.endpoints.into_iter().zip(j.desc.frames) {
                match end {
                    Link(id) => {
                        w.u8(0)?;
                        w.u32(id.0.0)?;
                        w.u32(id.0.1)?;
                        w.u64(id.1 as u64)?;
                    }
                    Body(id) => {
                        w.u8(1)?;
                        w.u32(id.index)?;
                        w.u32(id.generation)?;
                    }
                }
                tfw(w, frame)?;
            }
            for x in j.desc.gains() {
                w.finite_f32(x)?;
            }
            for v in j.warm.lambda {
                v3w(w, v)?;
            }
            w.finite_f32(j.warm.h)?;
        }
        Ok(())
    }
    pub(in crate::world) fn decode_loops(
        r: &mut BinaryReader<'_>,
        budget: &mut BinaryBudget,
        s: &mut State<P>,
    ) -> Res {
        if r.u32()? != TAG {
            return Err(PhysicsError::BinaryMalformed);
        }
        s.trees.loops.last = r.u64()?;
        // Every record has at least one 17-byte link and a 9-byte body.
        let n = r.budget_records(budget, BinaryLimitKind::Joints, 143)?;
        // Persist zero live loops only when monotonic handle allocation history (`last > 0`) exists.
        if n == 0 && s.trees.loops.last == 0 {
            return Err(PhysicsError::BinaryMalformed);
        }
        rollback::reserve(&mut s.trees.loops.joints, n)?;
        for _ in 0..n {
            let id = ArticulationLoopId(r.u64()?);
            let kind = if flag(r)? {
                ArticulationLoopKind3d::Weld
            } else {
                ArticulationLoopKind3d::Spherical
            };
            let mut endpoint = || -> Res<_> {
                let e = if flag(r)? {
                    Body(BodyId::from_raw(r.u32()?, r.u32()?))
                } else {
                    Link(ArticulationLinkId(
                        ArticulationId(r.u32()?, r.u32()?),
                        usize::try_from(r.u64()?).map_err(|_| PhysicsError::BinaryMalformed)?,
                    ))
                };
                Ok((e, tfr(r)?))
            };
            let (a, x) = endpoint()?;
            let (b, y) = endpoint()?;
            let desc = ArticulationLoopDesc3d {
                endpoints: [a, b],
                frames: [x, y],
                kind,
                linear_stiffness: r.finite_f32()?,
                linear_damping: r.finite_f32()?,
                max_force: r.finite_f32()?,
                angular_stiffness: r.finite_f32()?,
                angular_damping: r.finite_f32()?,
                max_torque: r.finite_f32()?,
            };
            let warm = Warm {
                lambda: [v3r(r)?, v3r(r)?],
                h: r.finite_f32()?,
            };
            s.trees.loops.joints.push(Joint { id, desc, warm });
        }
        s.trees
            .validate_loops(s)
            .map_err(|_| PhysicsError::BinaryMalformed)
    }
}
