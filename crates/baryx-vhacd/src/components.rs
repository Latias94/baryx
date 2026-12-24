use crate::{
    PhysicsError,
    voxelize::{Cell, coords, flood},
};
use alloc::vec::Vec;

pub(crate) fn label(mut grid: Vec<u8>, dims: [u32; 3]) -> Result<Vec<Vec<Cell>>, PhysicsError> {
    let mut islands = Vec::new();
    let mut queue = Vec::with_capacity(grid.len());
    for i in 0..grid.len() {
        if grid[i] != 1 {
            continue;
        }
        // Bound the subsequent pairwise merge table even on noisy triangle soups.
        if islands.len() == 512 {
            return Err(PhysicsError::CapacityExceeded);
        }
        grid[i] = 0;
        queue.clear();
        queue.push(coords(i, dims));
        flood(&mut grid, dims, &mut queue, 1, 0);
        queue.sort_unstable();
        islands.push(queue.clone());
    }
    Ok(islands)
}
