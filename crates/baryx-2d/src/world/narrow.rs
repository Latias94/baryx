//! Chunk-level SIMD-dispatched 2D narrowphase evaluation for serial and parallel workers.

use super::*;
use baryx_foundation::simd::{Simd, SimdDispatch, SimdLevel, dispatch_simd};

const SAT_CHUNK: usize = 64;

#[inline(always)]
pub(super) fn previous_contact(
    old: &mut usize,
    key: ContactKey2d,
    contacts: &[ContactRecord2d],
) -> usize {
    while *old < contacts.len() && contacts[*old].key < key {
        *old += 1;
    }
    if *old < contacts.len() && contacts[*old].key == key {
        *old
    } else {
        usize::MAX
    }
}

#[derive(Clone, Copy)]
struct PolySatJob {
    local: u8,
    rot_a: u32,
    rot_b: u32,
    pa: Vec2,
    pb: Vec2,
}

impl Default for PolySatJob {
    fn default() -> Self {
        Self {
            local: 0,
            rot_a: 0,
            rot_b: 0,
            pa: Vec2::ZERO,
            pb: Vec2::ZERO,
        }
    }
}

struct PolySatBatch<'a> {
    rotations: &'a [Option<baryx_geom2d::PreparedPolygon2d>],
    jobs: &'a [PolySatJob],
    hints: &'a mut [u8],
    margin: f32,
    out: &'a mut [Option<[(usize, f32); 2]>; SAT_CHUNK],
}

impl SimdDispatch for PolySatBatch<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let mut dummy;
        for (k, job) in self.jobs.iter().enumerate() {
            let local = job.local as usize;
            let hint = if local < self.hints.len() {
                &mut self.hints[local]
            } else {
                dummy = 0;
                &mut dummy
            };
            if let (Some(ra), Some(rb)) = (
                self.rotations[job.rot_a as usize].as_ref(),
                self.rotations[job.rot_b as usize].as_ref(),
            ) {
                self.out[k] = baryx_geom2d::sat_prepared_simd_2d(
                    s,
                    ra,
                    job.pa,
                    rb,
                    job.pb,
                    self.margin,
                    hint,
                );
            }
        }
    }
}

impl<Pos: WorldPos2> storage::World2d<Pos> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_serial_narrowphase(
        &self,
        fixtures: &[Option<boxes::Fixture>],
        cache: &mut [boxes::CachedPatch],
        hints: &mut [u8],
        out: &mut Vec<ContactRecord2d>,
        latches: &mut Vec<(BodyId, ShapeId, ShapeId)>,
        limit: f32,
        level: SimdLevel,
        has_boxes: bool,
        use_cache: bool,
        filter: &dyn PureParallelContactFilter,
    ) -> bool {
        let pairs = &self.candidate_pairs;
        let mut all_matched = true;
        let mut old = 0usize;
        if !Pos::DOUBLE && self.islands.box_cache.has_rotations {
            let mut base = 0usize;
            while base < pairs.len() {
                let len = (pairs.len() - base).min(SAT_CHUNK);
                let chunk_cache = if use_cache {
                    &mut cache[base..base + len]
                } else {
                    &mut []
                };
                let chunk_hints = if base < hints.len() {
                    let end = (base + len).min(hints.len());
                    &mut hints[base..end]
                } else {
                    &mut []
                };
                all_matched &= self.eval_poly_chunk_serial(
                    base,
                    len,
                    &mut old,
                    fixtures,
                    chunk_cache,
                    chunk_hints,
                    out,
                    latches,
                    limit,
                    level,
                    has_boxes,
                    use_cache,
                    filter,
                );
                base += len;
            }
            return all_matched;
        }
        let mut patches = [None; 8];
        let mut dummy_hint;
        for i in 0..pairs.len() {
            if has_boxes && i % 8 == 0 && boxes::any_box_pair(fixtures, &pairs[i..]) {
                let entries = if use_cache { &mut cache[i..] } else { &mut [] };
                boxes::batch(
                    &self.shapes,
                    fixtures,
                    &pairs[i..],
                    entries,
                    limit,
                    level,
                    &mut patches,
                );
            }
            let patch = if has_boxes {
                patches[i % 8].take()
            } else {
                None
            };
            let (a, b) = pairs[i];
            let key = ContactKey2d::new(a, b);
            let index = previous_contact(&mut old, key, &self.contacts);
            let hint = if i < hints.len() {
                &mut hints[i]
            } else {
                dummy_hint = 0;
                &mut dummy_hint
            };
            let mut passage = None;
            if let Some(c) = self.contact_for_pair(
                key,
                self.contacts.get(index),
                fixtures,
                patch,
                level,
                hint,
                filter,
                &mut passage,
            ) {
                all_matched &= index != usize::MAX && self.contacts[index].has_manifold;
                out.push(c);
            }
            if let Some(p) = passage {
                latches.push(p);
            }
        }
        all_matched
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_poly_chunk_serial(
        &self,
        base: usize,
        len: usize,
        old: &mut usize,
        fixtures: &[Option<boxes::Fixture>],
        cache: &mut [boxes::CachedPatch],
        hints: &mut [u8],
        out: &mut Vec<ContactRecord2d>,
        latches: &mut Vec<(BodyId, ShapeId, ShapeId)>,
        limit: f32,
        level: SimdLevel,
        has_boxes: bool,
        use_cache: bool,
        filter: &dyn PureParallelContactFilter,
    ) -> bool {
        let pairs = &self.candidate_pairs[base..base + len];
        let rotations = &self.islands.box_cache.rotations;
        let mut jobs = [PolySatJob::default(); SAT_CHUNK];
        let mut job_of = [u8::MAX; SAT_CHUNK];
        let mut rejected = [false; SAT_CHUNK];
        let mut job_count = 0usize;

        for (i, &(a, b)) in pairs.iter().enumerate() {
            if let (Some(fa), Some(fb)) = (&fixtures[a as usize], &fixtures[b as usize])
                && fa.simple_filter
                && fb.simple_filter
                && fa.rotation != usize::MAX
                && fb.rotation != usize::MAX
                && !(fa.box_kernel && fb.box_kernel)
            {
                let sa = &self.shapes[a as usize];
                let sb = &self.shapes[b as usize];
                if fa.owner == fb.owner
                    || !(fa.dynamic || fb.dynamic)
                    || !fa.filter.matches(fb.filter)
                    || self.ignored.contains(fa.owner, fb.owner)
                    || !filter.should_collide(
                        fa.id,
                        fa.owner,
                        sa.user_data,
                        fb.id,
                        fb.owner,
                        sb.user_data,
                    )
                {
                    rejected[i] = true;
                } else {
                    job_of[i] = job_count as u8;
                    jobs[job_count] = PolySatJob {
                        local: i as u8,
                        rot_a: fa.rotation as u32,
                        rot_b: fb.rotation as u32,
                        pa: fa.tf.p,
                        pb: fb.tf.p,
                    };
                    job_count += 1;
                }
            }
        }

        let mut sat_out = [None; SAT_CHUNK];
        if job_count != 0 {
            dispatch_simd(
                level,
                PolySatBatch {
                    rotations,
                    jobs: &jobs[..job_count],
                    hints,
                    margin: limit,
                    out: &mut sat_out,
                },
            );
        }

        let mut all_matched = true;
        if job_count == len && !has_boxes {
            for (k, &(a, b)) in pairs.iter().enumerate() {
                let Some(faces) = sat_out[k] else {
                    continue;
                };
                let job = jobs[k];
                let (Some(ra), Some(rb)) = (
                    rotations[job.rot_a as usize].as_ref(),
                    rotations[job.rot_b as usize].as_ref(),
                ) else {
                    continue;
                };
                let manifold = baryx_geom2d::clip_prepared_2d(ra, job.pa, rb, job.pb, limit, faces);
                if manifold.point_count == 0 {
                    continue;
                }
                let key = ContactKey2d::new(a, b);
                let index = previous_contact(old, key, &self.contacts);
                let fa = fixtures[a as usize].as_ref().unwrap();
                let fb = fixtures[b as usize].as_ref().unwrap();
                if let Some(c) = self.finish_contact_pair(
                    key,
                    &self.shapes[a as usize],
                    &self.shapes[b as usize],
                    fa.id,
                    fb.id,
                    fa.teleported || fb.teleported,
                    false,
                    false,
                    self.contacts.get(index),
                    Some((fa.friction_root, fb.friction_root)),
                    manifold,
                    [DVec2::ZERO; 2],
                ) {
                    all_matched &= index != usize::MAX && self.contacts[index].has_manifold;
                    out.push(c);
                }
            }
            return all_matched;
        }
        let mut patches = [None; 8];
        let mut dummy_hint;
        for (i, &(a, b)) in pairs.iter().enumerate() {
            if has_boxes && i % 8 == 0 && boxes::any_box_pair(fixtures, &pairs[i..]) {
                let entries = if use_cache { &mut cache[i..] } else { &mut [] };
                boxes::batch(
                    &self.shapes,
                    fixtures,
                    &pairs[i..],
                    entries,
                    limit,
                    level,
                    &mut patches,
                );
            }
            let patch = if has_boxes {
                patches[i % 8].take()
            } else {
                None
            };
            if rejected[i] {
                continue;
            }
            let job_idx = job_of[i];
            if job_idx != u8::MAX {
                let Some(faces) = sat_out[job_idx as usize] else {
                    continue;
                };
                let job = jobs[job_idx as usize];
                let (Some(ra), Some(rb)) = (
                    rotations[job.rot_a as usize].as_ref(),
                    rotations[job.rot_b as usize].as_ref(),
                ) else {
                    continue;
                };
                let manifold = baryx_geom2d::clip_prepared_2d(ra, job.pa, rb, job.pb, limit, faces);
                if manifold.point_count == 0 {
                    continue;
                }
                let key = ContactKey2d::new(a, b);
                let index = previous_contact(old, key, &self.contacts);
                let fa = fixtures[a as usize].as_ref().unwrap();
                let fb = fixtures[b as usize].as_ref().unwrap();
                if let Some(c) = self.finish_contact_pair(
                    key,
                    &self.shapes[a as usize],
                    &self.shapes[b as usize],
                    fa.id,
                    fb.id,
                    fa.teleported || fb.teleported,
                    false,
                    false,
                    self.contacts.get(index),
                    Some((fa.friction_root, fb.friction_root)),
                    manifold,
                    [DVec2::ZERO; 2],
                ) {
                    all_matched &= index != usize::MAX && self.contacts[index].has_manifold;
                    out.push(c);
                }
                continue;
            }
            let key = ContactKey2d::new(a, b);
            let index = previous_contact(old, key, &self.contacts);
            let hint = if i < hints.len() {
                &mut hints[i]
            } else {
                dummy_hint = 0;
                &mut dummy_hint
            };
            let mut passage = None;
            if let Some(c) = self.contact_for_pair(
                key,
                self.contacts.get(index),
                fixtures,
                patch,
                level,
                hint,
                filter,
                &mut passage,
            ) {
                all_matched &= index != usize::MAX && self.contacts[index].has_manifold;
                out.push(c);
            }
            if let Some(p) = passage {
                latches.push(p);
            }
        }
        all_matched
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_parallel_chunk_compact(
        &self,
        base: usize,
        fixtures: &[Option<boxes::Fixture>],
        hints: &mut [u8],
        out: &mut [ContactRecord2d],
        limit: f32,
        level: SimdLevel,
        has_boxes: bool,
        filter: &dyn PureParallelContactFilter,
    ) -> (usize, bool) {
        let out_len = out.len();
        if out_len == 0 {
            return (0, false);
        }
        let pairs = &self.candidate_pairs;
        let (a0, b0) = pairs[base];
        let first = ContactKey2d::new(a0, b0);
        let mut old = self.contacts.partition_point(|c| c.key < first);
        let mut written = 0usize;
        let mut new = false;

        if !Pos::DOUBLE && self.islands.box_cache.has_rotations {
            let mut off = 0usize;
            while off < out_len {
                let len = (out_len - off).min(SAT_CHUNK);
                let sub_hints = if off < hints.len() {
                    let end = (off + len).min(hints.len());
                    &mut hints[off..end]
                } else {
                    &mut []
                };
                new |= self.eval_poly_chunk_parallel_compact(
                    base + off,
                    len,
                    &mut old,
                    fixtures,
                    sub_hints,
                    out,
                    &mut written,
                    limit,
                    level,
                    has_boxes,
                    filter,
                );
                off += len;
            }
            return (written, new);
        }

        let mut patches = [None; 8];
        let mut dummy_hint;
        for i in 0..out_len {
            if has_boxes
                && i % 8 == 0
                && boxes::any_box_pair(fixtures, &pairs[base + i..base + out_len])
            {
                boxes::batch(
                    &self.shapes,
                    fixtures,
                    &pairs[base + i..base + out_len],
                    &mut [],
                    limit,
                    level,
                    &mut patches,
                );
            }
            let patch = if has_boxes {
                patches[i % 8].take()
            } else {
                None
            };
            let (a, b) = pairs[base + i];
            let key = ContactKey2d::new(a, b);
            let index = previous_contact(&mut old, key, &self.contacts);
            let hint = if i < hints.len() {
                &mut hints[i]
            } else {
                dummy_hint = 0;
                &mut dummy_hint
            };
            if let Some(c) = self.contact_for_pair(
                key,
                self.contacts.get(index),
                fixtures,
                patch,
                level,
                hint,
                filter,
                &mut None,
            ) {
                new |= index == usize::MAX || !self.contacts[index].has_manifold;
                out[written] = c;
                written += 1;
            }
        }
        (written, new)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_poly_chunk_parallel_compact(
        &self,
        base: usize,
        len: usize,
        old: &mut usize,
        fixtures: &[Option<boxes::Fixture>],
        hints: &mut [u8],
        out: &mut [ContactRecord2d],
        written: &mut usize,
        limit: f32,
        level: SimdLevel,
        has_boxes: bool,
        filter: &dyn PureParallelContactFilter,
    ) -> bool {
        let pairs = &self.candidate_pairs[base..base + len];
        let rotations = &self.islands.box_cache.rotations;
        let mut jobs = [PolySatJob::default(); SAT_CHUNK];
        let mut job_of = [u8::MAX; SAT_CHUNK];
        let mut rejected = [false; SAT_CHUNK];
        let mut job_count = 0usize;

        for (i, &(a, b)) in pairs.iter().enumerate() {
            if let (Some(fa), Some(fb)) = (&fixtures[a as usize], &fixtures[b as usize])
                && fa.simple_filter
                && fb.simple_filter
                && fa.rotation != usize::MAX
                && fb.rotation != usize::MAX
                && !(fa.box_kernel && fb.box_kernel)
            {
                let sa = &self.shapes[a as usize];
                let sb = &self.shapes[b as usize];
                if fa.owner == fb.owner
                    || !(fa.dynamic || fb.dynamic)
                    || !fa.filter.matches(fb.filter)
                    || self.ignored.contains(fa.owner, fb.owner)
                    || !filter.should_collide(
                        fa.id,
                        fa.owner,
                        sa.user_data,
                        fb.id,
                        fb.owner,
                        sb.user_data,
                    )
                {
                    rejected[i] = true;
                } else {
                    job_of[i] = job_count as u8;
                    jobs[job_count] = PolySatJob {
                        local: i as u8,
                        rot_a: fa.rotation as u32,
                        rot_b: fb.rotation as u32,
                        pa: fa.tf.p,
                        pb: fb.tf.p,
                    };
                    job_count += 1;
                }
            }
        }

        let mut sat_out = [None; SAT_CHUNK];
        if job_count != 0 {
            dispatch_simd(
                level,
                PolySatBatch {
                    rotations,
                    jobs: &jobs[..job_count],
                    hints,
                    margin: limit,
                    out: &mut sat_out,
                },
            );
        }

        let mut new = false;
        if job_count == len && !has_boxes {
            for (k, &(a, b)) in pairs.iter().enumerate() {
                let Some(faces) = sat_out[k] else {
                    continue;
                };
                let job = jobs[k];
                let (Some(ra), Some(rb)) = (
                    rotations[job.rot_a as usize].as_ref(),
                    rotations[job.rot_b as usize].as_ref(),
                ) else {
                    continue;
                };
                let manifold = baryx_geom2d::clip_prepared_2d(ra, job.pa, rb, job.pb, limit, faces);
                if manifold.point_count == 0 {
                    continue;
                }
                let key = ContactKey2d::new(a, b);
                let index = previous_contact(old, key, &self.contacts);
                let fa = fixtures[a as usize].as_ref().unwrap();
                let fb = fixtures[b as usize].as_ref().unwrap();
                if let Some(c) = self.finish_contact_pair(
                    key,
                    &self.shapes[a as usize],
                    &self.shapes[b as usize],
                    fa.id,
                    fb.id,
                    fa.teleported || fb.teleported,
                    false,
                    false,
                    self.contacts.get(index),
                    Some((fa.friction_root, fb.friction_root)),
                    manifold,
                    [DVec2::ZERO; 2],
                ) {
                    new |= index == usize::MAX || !self.contacts[index].has_manifold;
                    out[*written] = c;
                    *written += 1;
                }
            }
            return new;
        }

        let mut patches = [None; 8];
        let mut dummy_hint;
        for (i, &(a, b)) in pairs.iter().enumerate() {
            if has_boxes && i % 8 == 0 && boxes::any_box_pair(fixtures, &pairs[i..]) {
                boxes::batch(
                    &self.shapes,
                    fixtures,
                    &pairs[i..],
                    &mut [],
                    limit,
                    level,
                    &mut patches,
                );
            }
            let patch = if has_boxes {
                patches[i % 8].take()
            } else {
                None
            };
            if rejected[i] {
                continue;
            }
            let job_idx = job_of[i];
            if job_idx != u8::MAX {
                let Some(faces) = sat_out[job_idx as usize] else {
                    continue;
                };
                let job = jobs[job_idx as usize];
                let (Some(ra), Some(rb)) = (
                    rotations[job.rot_a as usize].as_ref(),
                    rotations[job.rot_b as usize].as_ref(),
                ) else {
                    continue;
                };
                let manifold = baryx_geom2d::clip_prepared_2d(ra, job.pa, rb, job.pb, limit, faces);
                if manifold.point_count == 0 {
                    continue;
                }
                let key = ContactKey2d::new(a, b);
                let index = previous_contact(old, key, &self.contacts);
                let fa = fixtures[a as usize].as_ref().unwrap();
                let fb = fixtures[b as usize].as_ref().unwrap();
                if let Some(c) = self.finish_contact_pair(
                    key,
                    &self.shapes[a as usize],
                    &self.shapes[b as usize],
                    fa.id,
                    fb.id,
                    fa.teleported || fb.teleported,
                    false,
                    false,
                    self.contacts.get(index),
                    Some((fa.friction_root, fb.friction_root)),
                    manifold,
                    [DVec2::ZERO; 2],
                ) {
                    new |= index == usize::MAX || !self.contacts[index].has_manifold;
                    out[*written] = c;
                    *written += 1;
                }
                continue;
            }
            let key = ContactKey2d::new(a, b);
            let index = previous_contact(old, key, &self.contacts);
            let hint = if i < hints.len() {
                &mut hints[i]
            } else {
                dummy_hint = 0;
                &mut dummy_hint
            };
            if let Some(c) = self.contact_for_pair(
                key,
                self.contacts.get(index),
                fixtures,
                patch,
                level,
                hint,
                filter,
                &mut None,
            ) {
                new |= index == usize::MAX || !self.contacts[index].has_manifold;
                out[*written] = c;
                *written += 1;
            }
        }
        new
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_parallel_chunk(
        &self,
        base: usize,
        fixtures: &[Option<boxes::Fixture>],
        entries: &mut [boxes::CachedPatch],
        hints: &mut [u8],
        out: &mut [ContactRecord2d],
        limit: f32,
        level: SimdLevel,
        has_boxes: bool,
        use_cache: bool,
        filter: &dyn PureParallelContactFilter,
    ) -> (bool, bool) {
        let out_len = out.len();
        if out_len == 0 {
            return (false, false);
        }
        let pairs = &self.candidate_pairs;
        let (a0, b0) = pairs[base];
        let first = ContactKey2d::new(a0, b0);
        let mut old = self.contacts.partition_point(|c| c.key < first);
        let has_one_way = self.one_way_count != 0;

        if !Pos::DOUBLE && self.islands.box_cache.has_rotations {
            let mut missing = false;
            let mut new = false;
            let mut off = 0usize;
            while off < out_len {
                let len = (out_len - off).min(SAT_CHUNK);
                let sub_cache = if use_cache {
                    &mut entries[off..off + len]
                } else {
                    &mut []
                };
                let sub_hints = if off < hints.len() {
                    let end = (off + len).min(hints.len());
                    &mut hints[off..end]
                } else {
                    &mut []
                };
                let (m, n) = self.eval_poly_chunk_parallel(
                    base + off,
                    len,
                    &mut old,
                    has_one_way,
                    fixtures,
                    sub_cache,
                    sub_hints,
                    &mut out[off..off + len],
                    limit,
                    level,
                    has_boxes,
                    use_cache,
                    filter,
                );
                missing |= m;
                new |= n;
                off += len;
            }
            return (missing, new);
        }

        let mut missing = false;
        let mut new = false;
        let mut patches = [None; 8];
        let mut dummy_hint;
        for i in 0..out_len {
            if has_boxes
                && i % 8 == 0
                && boxes::any_box_pair(fixtures, &pairs[base + i..base + out_len])
            {
                let cache_slice = if use_cache {
                    &mut entries[i..]
                } else {
                    &mut []
                };
                boxes::batch(
                    &self.shapes,
                    fixtures,
                    &pairs[base + i..base + out_len],
                    cache_slice,
                    limit,
                    level,
                    &mut patches,
                );
            }
            let patch = if has_boxes {
                patches[i % 8].take()
            } else {
                None
            };
            let (a, b) = pairs[base + i];
            let key = ContactKey2d::new(a, b);
            let index = previous_contact(&mut old, key, &self.contacts);
            if has_one_way
                && (self.shapes[a as usize].one_way.is_some()
                    || self.shapes[b as usize].one_way.is_some())
            {
                continue;
            }
            let hint = if i < hints.len() {
                &mut hints[i]
            } else {
                dummy_hint = 0;
                &mut dummy_hint
            };
            if let Some(c) = self.contact_for_pair(
                key,
                self.contacts.get(index),
                fixtures,
                patch,
                level,
                hint,
                filter,
                &mut None,
            ) {
                new |= index == usize::MAX || !self.contacts[index].has_manifold;
                out[i] = c;
            } else {
                missing = true;
                out[i].has_manifold = false;
            }
        }
        (missing, new)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_poly_chunk_parallel(
        &self,
        base: usize,
        len: usize,
        old: &mut usize,
        has_one_way: bool,
        fixtures: &[Option<boxes::Fixture>],
        entries: &mut [boxes::CachedPatch],
        hints: &mut [u8],
        out: &mut [ContactRecord2d],
        limit: f32,
        level: SimdLevel,
        has_boxes: bool,
        use_cache: bool,
        filter: &dyn PureParallelContactFilter,
    ) -> (bool, bool) {
        let pairs = &self.candidate_pairs[base..base + len];
        let rotations = &self.islands.box_cache.rotations;
        let mut jobs = [PolySatJob::default(); SAT_CHUNK];
        let mut job_of = [u8::MAX; SAT_CHUNK];
        let mut rejected = [false; SAT_CHUNK];
        let mut job_count = 0usize;

        for (i, &(a, b)) in pairs.iter().enumerate() {
            if let (Some(fa), Some(fb)) = (&fixtures[a as usize], &fixtures[b as usize])
                && fa.simple_filter
                && fb.simple_filter
                && fa.rotation != usize::MAX
                && fb.rotation != usize::MAX
                && !(fa.box_kernel && fb.box_kernel)
            {
                let sa = &self.shapes[a as usize];
                let sb = &self.shapes[b as usize];
                if fa.owner == fb.owner
                    || !(fa.dynamic || fb.dynamic)
                    || !fa.filter.matches(fb.filter)
                    || self.ignored.contains(fa.owner, fb.owner)
                    || !filter.should_collide(
                        fa.id,
                        fa.owner,
                        sa.user_data,
                        fb.id,
                        fb.owner,
                        sb.user_data,
                    )
                {
                    rejected[i] = true;
                } else {
                    job_of[i] = job_count as u8;
                    jobs[job_count] = PolySatJob {
                        local: i as u8,
                        rot_a: fa.rotation as u32,
                        rot_b: fb.rotation as u32,
                        pa: fa.tf.p,
                        pb: fb.tf.p,
                    };
                    job_count += 1;
                }
            }
        }

        let mut sat_out = [None; SAT_CHUNK];
        if job_count != 0 {
            dispatch_simd(
                level,
                PolySatBatch {
                    rotations,
                    jobs: &jobs[..job_count],
                    hints,
                    margin: limit,
                    out: &mut sat_out,
                },
            );
        }

        let mut missing = false;
        let mut new = false;
        let mut patches = [None; 8];
        let mut dummy_hint;
        for (i, &(a, b)) in pairs.iter().enumerate() {
            if has_boxes && i % 8 == 0 && boxes::any_box_pair(fixtures, &pairs[i..]) {
                let cache_slice = if use_cache {
                    &mut entries[i..]
                } else {
                    &mut []
                };
                boxes::batch(
                    &self.shapes,
                    fixtures,
                    &pairs[i..],
                    cache_slice,
                    limit,
                    level,
                    &mut patches,
                );
            }
            let patch = if has_boxes {
                patches[i % 8].take()
            } else {
                None
            };
            if rejected[i] {
                missing = true;
                out[i].has_manifold = false;
                continue;
            }
            let job_idx = job_of[i];
            if job_idx != u8::MAX {
                let Some(faces) = sat_out[job_idx as usize] else {
                    missing = true;
                    out[i].has_manifold = false;
                    continue;
                };
                let job = jobs[job_idx as usize];
                let (Some(ra), Some(rb)) = (
                    rotations[job.rot_a as usize].as_ref(),
                    rotations[job.rot_b as usize].as_ref(),
                ) else {
                    missing = true;
                    out[i].has_manifold = false;
                    continue;
                };
                let manifold = baryx_geom2d::clip_prepared_2d(ra, job.pa, rb, job.pb, limit, faces);
                if manifold.point_count == 0 {
                    missing = true;
                    out[i].has_manifold = false;
                    continue;
                }
                let key = ContactKey2d::new(a, b);
                let index = previous_contact(old, key, &self.contacts);
                let fa = fixtures[a as usize].as_ref().unwrap();
                let fb = fixtures[b as usize].as_ref().unwrap();
                if let Some(c) = self.finish_contact_pair(
                    key,
                    &self.shapes[a as usize],
                    &self.shapes[b as usize],
                    fa.id,
                    fb.id,
                    fa.teleported || fb.teleported,
                    false,
                    false,
                    self.contacts.get(index),
                    Some((fa.friction_root, fb.friction_root)),
                    manifold,
                    [DVec2::ZERO; 2],
                ) {
                    new |= index == usize::MAX || !self.contacts[index].has_manifold;
                    out[i] = c;
                } else {
                    missing = true;
                    out[i].has_manifold = false;
                }
                continue;
            }
            let key = ContactKey2d::new(a, b);
            let index = previous_contact(old, key, &self.contacts);
            if has_one_way
                && (self.shapes[a as usize].one_way.is_some()
                    || self.shapes[b as usize].one_way.is_some())
            {
                continue;
            }
            let hint = if i < hints.len() {
                &mut hints[i]
            } else {
                dummy_hint = 0;
                &mut dummy_hint
            };
            if let Some(c) = self.contact_for_pair(
                key,
                self.contacts.get(index),
                fixtures,
                patch,
                level,
                hint,
                filter,
                &mut None,
            ) {
                new |= index == usize::MAX || !self.contacts[index].has_manifold;
                out[i] = c;
            } else {
                missing = true;
                out[i].has_manifold = false;
            }
        }
        (missing, new)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_contact_pair(
        &self,
        key: ContactKey2d,
        sa: &ShapeRecord2d,
        sb: &ShapeRecord2d,
        sid_a: ShapeId,
        sid_b: ShapeId,
        teleported: bool,
        is_sensor: bool,
        sensor_is_b: bool,
        prev_rec: Option<&ContactRecord2d>,
        friction_roots: Option<(f32, f32)>,
        mut manifold: baryx_geom2d::Manifold2d,
        _point_error: [DVec2; 2],
    ) -> Option<ContactRecord2d> {
        let mut min_sep = f32::INFINITY;
        let is_identity = |tf: Transform2| {
            tf.q == Rot2::IDENTITY && tf.p.x.to_bits() == 0 && tf.p.y.to_bits() == 0
        };
        if is_identity(sa.local_transform) && is_identity(sb.local_transform) {
            for pt in manifold.points_mut() {
                min_sep = min_f32(min_sep, pt.separation);
                pt.local_anchor_a = Vec2::ZERO + pt.local_anchor_a;
                pt.local_anchor_b = Vec2::ZERO + pt.local_anchor_b;
            }
        } else {
            for pt in manifold.points_mut() {
                min_sep = min_f32(min_sep, pt.separation);
                pt.local_anchor_a =
                    sa.local_transform.p + sa.local_transform.q.rotate(pt.local_anchor_a);
                pt.local_anchor_b =
                    sb.local_transform.p + sb.local_transform.q.rotate(pt.local_anchor_b);
            }
        }
        if let Some(prev) = prev_rec
            && !prev.is_sensor
            && prev.last_h > 0.
            && !teleported
        {
            manifold
                .match_warm_start_with_anchor_tol(&prev.manifold, 4.0 * self.config.linear_slop);
        }

        let touching = min_sep
            <= if is_sensor {
                0.0
            } else {
                self.config.linear_slop
            };
        let was_touching = prev_rec.is_some_and(|p| p.touching && p.is_sensor == is_sensor);

        if !is_sensor || touching {
            let mixed = self.mix_prepared_material(sa, sb, friction_roots);
            return Some(ContactRecord2d {
                mass_scale: Default::default(),
                last_h: prev_rec.map_or(0.0, |c| c.last_h),
                retired: false,
                key,
                shape_a: sid_a,
                shape_b: sid_b,
                body_a: sa.body_id,
                body_b: sb.body_id,
                manifold,
                #[cfg(feature = "f64-world")]
                point_error: _point_error,
                friction: mixed.friction,
                restitution: mixed.restitution,
                rolling_resistance: ContactRecord2d::mix_rolling(
                    sa.rolling_resistance,
                    sb.rolling_resistance,
                ),
                tangent_speed: mixed.tangent_velocity,
                has_manifold: true,
                touching,
                was_touching,
                is_sensor,
                sensor_is_b,
                enable_hit_events: sa.enable_hit_events || sb.enable_hit_events,
                max_approach_speed: 0.0,
                total_normal_impulse: 0.0,
            });
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn contact_for_pair(
        &self,
        key: ContactKey2d,
        prev_rec: Option<&ContactRecord2d>,
        fixtures: &[Option<boxes::Fixture>],
        patch: Option<baryx_geom2d::Manifold2d>,
        level: SimdLevel,
        hint: &mut u8,
        filter: &dyn PureParallelContactFilter,
        passage: &mut Option<(BodyId, ShapeId, ShapeId)>,
    ) -> Option<ContactRecord2d> {
        let sa = &self.shapes[key.shape_a as usize];
        let sb = &self.shapes[key.shape_b as usize];
        let ba_idx = sa.body_id.index as usize;
        let bb_idx = sb.body_id.index as usize;
        let prepared = fixtures[key.shape_a as usize]
            .as_ref()
            .zip(fixtures[key.shape_b as usize].as_ref());
        let (sid_a, sid_b, tf_a, tf_b, teleported) = if let Some((a, b)) = prepared {
            if !(a.simple_filter && b.simple_filter) {
                self.allowed_pair(key, filter)?;
            } else if a.owner == b.owner
                || !(a.dynamic || b.dynamic)
                || !a.filter.matches(b.filter)
                || self.ignored.contains(a.owner, b.owner)
                || !filter.should_collide(a.id, a.owner, sa.user_data, b.id, b.owner, sb.user_data)
            {
                return None;
            }
            (a.id, b.id, a.tf, b.tf, a.teleported || b.teleported)
        } else {
            let (a, b) = self.allowed_pair(key, filter)?;
            (
                a,
                b,
                self.fixture_transform(sa),
                self.fixture_transform(sb),
                self.bodies[ba_idx].teleported || self.bodies[bb_idx].teleported,
            )
        };
        let is_sensor = sa.is_sensor || sb.is_sensor;
        let sensor_is_b = is_sensor && self.sensor_is_b(key);
        let spec = if is_sensor {
            0.0
        } else {
            max_f32(self.config.speculative_distance, self.config.linear_slop)
        };
        if !is_sensor && (sa.one_way.is_some() || sb.one_way.is_some()) {
            let (surface, id, ts, moving, tm) = if sa.one_way.is_some() {
                (sa, sid_a, tf_a, sb, tf_b)
            } else {
                (sb, sid_b, tf_b, sa, tf_a)
            };
            if hooks::passing(&self.passages, moving.body_id, id) {
                return None;
            }
            let (ts, tm) = if Pos::DOUBLE {
                self.bodies
                    .pair_fixture_transforms(surface, moving, self.local_origin(), false)
            } else {
                (ts, tm)
            };
            if let Some(policy) = surface.one_way
                && hooks::behind(
                    surface,
                    ts,
                    moving,
                    tm,
                    policy,
                    &self.bodies,
                    self.local_origin(),
                )
            {
                let body = moving.body_id;
                if collide_validated_shapes_2d(
                    &moving.shape,
                    tm,
                    &hooks::two_sided(&surface.shape),
                    ts,
                    0.,
                )
                .point_count
                    != 0
                {
                    *passage = Some((body, id, if id == sid_a { sid_b } else { sid_a }));
                }
                return None;
            }
        }
        let rotations = &self.islands.box_cache.rotations;
        let mut collide = |ta: Transform2, tb: Transform2| {
            if let Some((a, b)) = prepared
                && let (Some(ra), Some(rb)) = (
                    rotations.get(a.rotation).and_then(Option::as_ref),
                    rotations.get(b.rotation).and_then(Option::as_ref),
                )
                && !matches!(
                    (sa.shape.shape(), sb.shape.shape()),
                    (Shape2d::Box(_), Shape2d::Box(_))
                )
            {
                return baryx_geom2d::collide_prepared_cached_2d(
                    ra, ta.p, rb, tb.p, spec, level, hint,
                );
            }
            boxes::collide(&sa.shape, ta, &sb.shape, tb, spec)
        };
        let (manifold, point_error) = if Pos::DOUBLE {
            self.bodies
                .wide_contact(sa, sb, self.local_origin(), collide)
        } else if let Some(m) = patch {
            (m, [DVec2::ZERO; 2])
        } else {
            (collide(tf_a, tf_b), [DVec2::ZERO; 2])
        };
        if manifold.point_count == 0 {
            return None;
        }
        self.finish_contact_pair(
            key,
            sa,
            sb,
            sid_a,
            sid_b,
            teleported,
            is_sensor,
            sensor_is_b,
            prev_rec,
            prepared.map(|(a, b)| (a.friction_root, b.friction_root)),
            manifold,
            point_error,
        )
    }
}
