//! 128-byte cache-line-aligned 4-wide `Bvh4` node layouts and bilateral 32-bit filter masks.

/// Tag bit in `child_id` indicating a leaf proxy index rather than an internal `Bvh4` node index.
pub const IS_LEAF_BIT: u32 = 1 << 31;
/// Tag bit in `child_id` marking a subtree dirty for incremental dynamic refit/BVTT.
pub const MOVED_BIT: u32 = 1 << 30;
/// Tag bit in `child_id` indicating all descendants have `filters == u32::MAX` (skips cold filter read).
pub const ALL_FILTERS_OPEN_BIT: u32 = 1 << 29;
/// Mask extracting the 29-bit node or leaf index from `child_id`.
pub const CHILD_INDEX_MASK: u32 = 0x1FFF_FFFF;
/// Sentinel value marking an unoccupied child slot (paired with `[+INF, -INF]` inverted bounds).
pub const EMPTY_SLOT: u32 = 0xFFFF_FFFF;

/// Bilateral 32-bit collision/query filter (`a.memberships & b.filters != 0 && b.memberships & a.filters != 0`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CollisionFilter {
    /// 32-bit category membership bits owned by this entity or query.
    pub memberships: u32,
    /// 32-bit category mask this entity or query accepts.
    pub filters: u32,
}

const _: () = {
    use ::core::mem::{align_of, offset_of, size_of};
    assert!(size_of::<CollisionFilter>() == 8);
    assert!(align_of::<CollisionFilter>() == 4);
    assert!(offset_of!(CollisionFilter, memberships) == 0);
    assert!(offset_of!(CollisionFilter, filters) == 4);
};

impl Default for CollisionFilter {
    #[inline(always)]
    fn default() -> Self {
        Self::ALL
    }
}

impl CollisionFilter {
    /// Default all-open filter (`memberships = u32::MAX, filters = u32::MAX`).
    pub const ALL: Self = Self {
        memberships: u32::MAX,
        filters: u32::MAX,
    };

    /// Empty filter matching nothing (`memberships = 0, filters = 0`).
    pub const NONE: Self = Self {
        memberships: 0,
        filters: 0,
    };

    /// Creates a new bilateral 32-bit filter.
    #[inline(always)]
    pub const fn new(memberships: u32, filters: u32) -> Self {
        Self {
            memberships,
            filters,
        }
    }

    /// Evaluates bilateral compatibility between two filters.
    #[inline(always)]
    pub const fn matches(self, other: Self) -> bool {
        (self.memberships & other.filters) != 0 && (other.memberships & self.filters) != 0
    }
}

/// 3D 4-wide SoA `Bvh4` hot node: strictly 128 bytes (2 cache lines, 64B-aligned, ADR-0005).
///
/// Cold per-node `filters: [u32; 4]` live in a parallel array touched only during bilateral tests
/// when [`ALL_FILTERS_OPEN_BIT`] is clear.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Bvh4Node3d {
    /// 4 child AABB minimum X bounds.
    pub min_x: [f32; 4],
    /// 4 child AABB minimum Y bounds.
    pub min_y: [f32; 4],
    /// 4 child AABB minimum Z bounds.
    pub min_z: [f32; 4],
    /// 4 child AABB maximum X bounds (end of cache line 0).
    pub max_x: [f32; 4],
    /// 4 child AABB maximum Y bounds.
    pub max_y: [f32; 4],
    /// 4 child AABB maximum Z bounds.
    pub max_z: [f32; 4],
    /// Tagged child node/leaf indices or [`EMPTY_SLOT`].
    pub child_id: [u32; 4],
    /// Union of descendant 32-bit `memberships` per child slot (end of cache line 1).
    pub memberships: [u32; 4],
}

impl Default for Bvh4Node3d {
    #[inline(always)]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Bvh4Node3d {
    /// Empty node with inverted `[+INF, -INF]` bounds and [`EMPTY_SLOT`] children.
    pub const EMPTY: Self = Self {
        min_x: [f32::INFINITY; 4],
        min_y: [f32::INFINITY; 4],
        min_z: [f32::INFINITY; 4],
        max_x: [f32::NEG_INFINITY; 4],
        max_y: [f32::NEG_INFINITY; 4],
        max_z: [f32::NEG_INFINITY; 4],
        child_id: [EMPTY_SLOT; 4],
        memberships: [0; 4],
    };
}

/// 2D 4-wide SoA `Bvh4` hot node: strictly 128 bytes (2 cache lines, 64B-aligned, ADR-0005).
///
/// Stores both 32-bit `memberships` and 32-bit `filters` inline with zero cold filter lookup.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Bvh4Node2d {
    /// 4 child AABB minimum X bounds.
    pub min_x: [f32; 4],
    /// 4 child AABB minimum Y bounds.
    pub min_y: [f32; 4],
    /// 4 child AABB maximum X bounds.
    pub max_x: [f32; 4],
    /// 4 child AABB maximum Y bounds (end of cache line 0).
    pub max_y: [f32; 4],
    /// Tagged child node/leaf indices or [`EMPTY_SLOT`].
    pub child_id: [u32; 4],
    /// Union of descendant 32-bit `memberships` per child slot.
    pub memberships: [u32; 4],
    /// Union of descendant 32-bit `filters` per child slot.
    pub filters: [u32; 4],
    /// Reserved alignment padding to keep exact 128-byte (2 cache-line) stride.
    pub reserved: [u32; 4],
}

impl Default for Bvh4Node2d {
    #[inline(always)]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Bvh4Node2d {
    /// Empty node with inverted `[+INF, -INF]` bounds and [`EMPTY_SLOT`] children.
    pub const EMPTY: Self = Self {
        min_x: [f32::INFINITY; 4],
        min_y: [f32::INFINITY; 4],
        max_x: [f32::NEG_INFINITY; 4],
        max_y: [f32::NEG_INFINITY; 4],
        child_id: [EMPTY_SLOT; 4],
        memberships: [0; 4],
        filters: [0; 4],
        reserved: [0; 4],
    };
}

const _: () = {
    assert!(core::mem::size_of::<Bvh4Node3d>() == 128);
    assert!(core::mem::align_of::<Bvh4Node3d>() == 64);
    assert!(core::mem::size_of::<Bvh4Node2d>() == 128);
    assert!(core::mem::align_of::<Bvh4Node2d>() == 64);
};
