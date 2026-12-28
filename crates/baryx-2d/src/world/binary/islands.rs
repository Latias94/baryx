//! The last solve uses dense ordinals. Sleep and edits may already have changed
//! the active list, so archive membership independently of current body slots.
use super::*;

pub(super) fn encode(
    world: &World2dCore<impl WorldPos2>,
    out: &mut Vec<u8>,
) -> Result<(), PhysicsError> {
    let mut w = BinaryWriter::new(out);
    let tracker = &world.islands;
    let members = (0..world.bodies.len() as u32).filter(|&i| tracker.island_root(i) != u32::MAX);
    write_len(&mut w, members.clone().count())?;
    for i in members {
        w.u32(i)?;
        w.u32(tracker.island_root(i))?;
        w.u8(tracker.is_island_awake(i) as u8)?;
    }
    Ok(())
}

pub(super) fn decode(
    bytes: &[u8],
    world: &mut World2dCore<impl WorldPos2>,
) -> Result<(), PhysicsError> {
    let mut r = BinaryReader::new(bytes);
    let n = count(&mut r, world.bodies.len(), 9)?;
    let tracker = &mut world.islands;
    tracker.try_begin_frame(world.bodies.len())?;
    let mut roots = alloc::vec![None; world.bodies.len()];
    let mut last = None;
    for _ in 0..n {
        let i = r.u32()?;
        let root = r.u32()?;
        let awake = read_bool(&mut r)?;
        if last.is_some_and(|prev| prev >= i) || root > i || i as usize >= roots.len() {
            return Err(PhysicsError::InvalidHandle);
        }
        last = Some(i);
        if root == i {
            roots[i as usize] = Some(awake);
        } else if roots[root as usize] != Some(awake) {
            return Err(PhysicsError::InvalidHandle);
        }
        tracker.try_register_dynamic(i, awake, !awake)?;
        tracker.union_dynamic(root, i);
    }
    // finalize derives member counts and the zero timer bits used by ActiveIslands.
    tracker.finalize(true);
    finish(&r)
}
