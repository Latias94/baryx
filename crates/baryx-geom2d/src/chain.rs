//! High-level 2D chain segment builder computing ghost vertices automatically for ghost-bump-free
//! continuous terrain and loops.

use alloc::vec::Vec;

use baryx_foundation::error::PhysicsError;
use baryx_foundation::math::Vec2;

use crate::shape::ChainSegment2d;

/// Builds validated [`ChainSegment2d`] primitives from an ordered point strip or closed loop,
/// automatically populating `ghost1` (preceding neighbor) and `ghost2` (succeeding neighbor) so
/// rolling and sliding bodies experience zero internal-vertex ghost bumps.
///
/// - For a closed loop (`is_loop = true`), `points` must contain at least `3` vertices and yields
///   `points.len()` segments wrapping smoothly around index `0`.
/// - For an open chain (`is_loop = false`), `points` must contain at least `2` vertices and yields
///   `points.len() - 1` segments. When `ghost_prev` or `ghost_next` is `None`, the outer endpoint
///   defaults to the adjacent endpoint (`points[0]` / `points[last]`), which
///   [`ChainSegment2d::try_new`] sanitizes into a convex perpendicular end cap.
///
/// The active solid side faces the left-hand normal of each segment `a -> b` (`(-dy, dx)`), so a
/// left-to-right floor `(0, 0) -> (10, 0)` faces upward (`+Y`).
pub fn build_chain_segments_2d(
    points: &[Vec2],
    is_loop: bool,
    ghost_prev: Option<Vec2>,
    ghost_next: Option<Vec2>,
) -> Result<Vec<ChainSegment2d>, PhysicsError> {
    let min_points = if is_loop { 3 } else { 2 };
    if points.len() < min_points {
        return Err(PhysicsError::DegenerateShape);
    }
    for &p in points {
        if !p.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
    }
    if let Some(g) = ghost_prev
        && !g.is_finite()
    {
        return Err(PhysicsError::NonFinite);
    }
    if let Some(g) = ghost_next
        && !g.is_finite()
    {
        return Err(PhysicsError::NonFinite);
    }

    let n = points.len();
    if is_loop {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let g1 = points[(i + n - 1) % n];
            let a = points[i];
            let b = points[(i + 1) % n];
            let g2 = points[(i + 2) % n];
            out.push(ChainSegment2d::try_new(g1, a, b, g2)?);
        }
        Ok(out)
    } else {
        let seg_count = n - 1;
        let mut out = Vec::with_capacity(seg_count);
        for i in 0..seg_count {
            let a = points[i];
            let b = points[i + 1];
            let g1 = if i == 0 {
                ghost_prev.unwrap_or(a)
            } else {
                points[i - 1]
            };
            let g2 = if i + 1 == seg_count {
                ghost_next.unwrap_or(b)
            } else {
                points[i + 2]
            };
            out.push(ChainSegment2d::try_new(g1, a, b, g2)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_open_and_loop_chains_with_consistent_ghosts() {
        let pts = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(2.0, 0.5),
            Vec2::new(3.0, 0.5),
        ];
        let open = build_chain_segments_2d(&pts, false, None, None).unwrap();
        assert_eq!(open.len(), 3);
        assert_eq!(open[0].a, pts[0]);
        assert_eq!(open[0].b, pts[1]);
        assert_eq!(open[0].ghost2, pts[2]);
        assert_eq!(open[1].ghost1, pts[0]);
        assert_eq!(open[1].a, pts[1]);
        assert_eq!(open[1].b, pts[2]);
        assert_eq!(open[1].ghost2, pts[3]);
        assert_eq!(open[2].ghost1, pts[1]);
        assert_eq!(open[2].a, pts[2]);
        assert_eq!(open[2].b, pts[3]);

        // Closed loop wraps ghosts across the seam.
        let loop_pts = [
            Vec2::new(0.0, 0.0),
            Vec2::new(2.0, 0.0),
            Vec2::new(2.0, 2.0),
            Vec2::new(0.0, 2.0),
        ];
        let closed = build_chain_segments_2d(&loop_pts, true, None, None).unwrap();
        assert_eq!(closed.len(), 4);
        assert_eq!(closed[0].ghost1, loop_pts[3]);
        assert_eq!(closed[0].ghost2, loop_pts[2]);
        assert_eq!(closed[3].ghost1, loop_pts[2]);
        assert_eq!(closed[3].a, loop_pts[3]);
        assert_eq!(closed[3].b, loop_pts[0]);
        assert_eq!(closed[3].ghost2, loop_pts[1]);
    }

    #[test]
    fn rejects_invalid_chain_inputs() {
        assert_eq!(
            build_chain_segments_2d(&[Vec2::ZERO], false, None, None),
            Err(PhysicsError::DegenerateShape)
        );
        assert_eq!(
            build_chain_segments_2d(&[Vec2::ZERO, Vec2::X], true, None, None),
            Err(PhysicsError::DegenerateShape)
        );
        assert_eq!(
            build_chain_segments_2d(&[Vec2::ZERO, Vec2::ZERO], false, None, None),
            Err(PhysicsError::DegenerateShape)
        );
        assert_eq!(
            build_chain_segments_2d(&[Vec2::ZERO, Vec2::new(f32::NAN, 0.0)], false, None, None),
            Err(PhysicsError::NonFinite)
        );
    }
}
