use super::*;

const CELL_BIAS: i64 = 1 << 20;
const CELL_LO: i64 = -CELL_BIAS;
const CELL_HI: i64 = CELL_BIAS - 1;
const EMPTY_CELL_KEY: u64 = u64::MAX;

#[inline(always)]
fn hash_cell_key(k: u64) -> usize {
    let x = k ^ (k >> 33);
    let x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    (x ^ (x >> 33)) as usize
}

/// Preallocated zero-allocation spatial cell index over sorted vertex IDs.
///
/// Uses a direct-indexed 3D counting-sort grid when the occupied cell bounding box fits inside
/// the preallocated table (O(N + V) build, single-load O(1) lookup, zero hashing), and falls
/// back transparently to an open-addressed hash table on sparse or extreme coordinate ranges.
/// Both paths guarantee bit-identical ascending vertex order per cell.
pub(crate) struct SpatialHashGrid {
    verts: Vec<u32>,
    cells: Vec<(u64, u32)>,
    table_keys: Vec<u64>,
    table_spans: Vec<(u32, u32)>,
    touched: Vec<u32>,
    pub min_cx: i64,
    pub max_cx: i64,
    pub min_cy: i64,
    pub max_cy: i64,
    pub min_cz: i64,
    pub max_cz: i64,
    dense: bool,
    dense_len: usize,
    dense_sy: usize,
    dense_sz: usize,
}

impl SpatialHashGrid {
    pub fn empty() -> Self {
        Self {
            verts: Vec::new(),
            cells: Vec::new(),
            table_keys: Vec::new(),
            table_spans: Vec::new(),
            touched: Vec::new(),
            min_cx: 0,
            max_cx: -1,
            min_cy: 0,
            max_cy: -1,
            min_cz: 0,
            max_cz: -1,
            dense: false,
            dense_len: 0,
            dense_sy: 0,
            dense_sz: 0,
        }
    }

    pub fn try_new(max_n: usize) -> Result<Self> {
        if max_n == 0 {
            return Ok(Self::empty());
        }
        let mut verts = Vec::new();
        verts
            .try_reserve_exact(max_n)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(max_n)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        let mut touched = Vec::new();
        touched
            .try_reserve_exact(max_n)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        let table_len = max_n
            .checked_mul(4)
            .and_then(usize::checked_next_power_of_two)
            .ok_or(baryx_3d::PhysicsError::CapacityExceeded)?
            .max(64);
        let mut table_keys = Vec::new();
        table_keys
            .try_reserve_exact(table_len)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        table_keys.resize(table_len, EMPTY_CELL_KEY);
        let mut table_spans = Vec::new();
        table_spans
            .try_reserve_exact(table_len)
            .map_err(|_| baryx_3d::PhysicsError::CapacityExceeded)?;
        table_spans.resize(table_len, (0, 0));
        Ok(Self {
            verts,
            cells,
            table_keys,
            table_spans,
            touched,
            min_cx: 0,
            max_cx: -1,
            min_cy: 0,
            max_cy: -1,
            min_cz: 0,
            max_cz: -1,
            dense: false,
            dense_len: 0,
            dense_sy: 0,
            dense_sz: 0,
        })
    }

    pub fn build(&mut self, positions: &[Vec3], inv_cell: f32) {
        if !self.dense {
            for &slot in &self.touched {
                self.table_keys[slot as usize] = EMPTY_CELL_KEY;
            }
            self.touched.clear();
        }
        self.cells.clear();
        self.verts.clear();
        if positions.is_empty() || self.table_keys.is_empty() {
            self.dense = false;
            self.dense_len = 0;
            self.min_cx = 0;
            self.max_cx = -1;
            self.min_cy = 0;
            self.max_cy = -1;
            self.min_cz = 0;
            self.max_cz = -1;
            return;
        }
        let mut min_cx = CELL_HI;
        let mut max_cx = CELL_LO;
        let mut min_cy = CELL_HI;
        let mut max_cy = CELL_LO;
        let mut min_cz = CELL_HI;
        let mut max_cz = CELL_LO;
        for (i, &p) in positions.iter().enumerate() {
            let cx = floor_cell_clamped(p.x * inv_cell);
            let cy = floor_cell_clamped(p.y * inv_cell);
            let cz = floor_cell_clamped(p.z * inv_cell);
            if cx < min_cx {
                min_cx = cx;
            }
            if cx > max_cx {
                max_cx = cx;
            }
            if cy < min_cy {
                min_cy = cy;
            }
            if cy > max_cy {
                max_cy = cy;
            }
            if cz < min_cz {
                min_cz = cz;
            }
            if cz > max_cz {
                max_cz = cz;
            }
            self.cells.push((cell_key_clamped(cx, cy, cz), i as u32));
        }
        self.min_cx = min_cx;
        self.max_cx = max_cx;
        self.min_cy = min_cy;
        self.max_cy = max_cy;
        self.min_cz = min_cz;
        self.max_cz = max_cz;

        let dx = (max_cx - min_cx + 1) as u128;
        let dy = (max_cy - min_cy + 1) as u128;
        let dz = (max_cz - min_cz + 1) as u128;
        let vol = dx.saturating_mul(dy).saturating_mul(dz);
        if vol <= self.table_spans.len() as u128 {
            let dense_len = vol as usize;
            let sz = dz as usize;
            let sy = (dy as usize) * sz;
            self.dense = true;
            self.dense_len = dense_len;
            self.dense_sy = sy;
            self.dense_sz = sz;
            self.table_spans[..dense_len].fill((0, 0));

            let min_ux = (min_cx + CELL_BIAS) as u64;
            let min_uy = (min_cy + CELL_BIAS) as u64;
            let min_uz = (min_cz + CELL_BIAS) as u64;
            for entry in &mut self.cells {
                let key = entry.0;
                let ox = ((key >> 42) - min_ux) as usize;
                let oy = (((key >> 21) & 0x1F_FFFF) - min_uy) as usize;
                let oz = ((key & 0x1F_FFFF) - min_uz) as usize;
                let flat = ox * sy + oy * sz + oz;
                entry.0 = flat as u64;
                self.table_spans[flat].1 += 1;
            }
            let mut running = 0u32;
            for span in &mut self.table_spans[..dense_len] {
                let count = span.1;
                span.0 = running;
                span.1 = running;
                running += count;
            }
            self.verts.resize(self.cells.len(), 0);
            for &(flat, v) in &self.cells {
                let span = &mut self.table_spans[flat as usize];
                self.verts[span.1 as usize] = v;
                span.1 += 1;
            }
            return;
        }

        self.dense = false;
        self.dense_len = 0;
        self.cells.sort_unstable();
        self.verts.extend(self.cells.iter().map(|&(_, v)| v));

        debug_assert!(self.cells.len() < self.table_keys.len());
        let mask = self.table_keys.len() - 1;
        let len = self.cells.len();
        let mut start = 0usize;
        while start < len {
            let key = self.cells[start].0;
            let mut end = start + 1;
            while end < len && self.cells[end].0 == key {
                end += 1;
            }
            let mut slot = hash_cell_key(key) & mask;
            while self.table_keys[slot] != EMPTY_CELL_KEY {
                slot = (slot + 1) & mask;
            }
            self.table_keys[slot] = key;
            self.table_spans[slot] = (start as u32, end as u32);
            self.touched.push(slot as u32);
            start = end;
        }
    }

    #[inline(always)]
    pub fn visit_neighbors(&self, pi: Vec3, inv_cell: f32, visit: impl FnMut(usize)) {
        let cx = floor_cell_clamped(pi.x * inv_cell);
        let cy = floor_cell_clamped(pi.y * inv_cell);
        let cz = floor_cell_clamped(pi.z * inv_cell);
        let x_lo = (cx - 1).max(self.min_cx);
        let x_hi = (cx + 1).min(self.max_cx);
        let y_lo = (cy - 1).max(self.min_cy);
        let y_hi = (cy + 1).min(self.max_cy);
        let z_lo = (cz - 1).max(self.min_cz);
        let z_hi = (cz + 1).min(self.max_cz);
        if x_lo > x_hi || y_lo > y_hi || z_lo > z_hi {
            return;
        }
        self.visit_box([x_lo, y_lo, z_lo], [x_hi, y_hi, z_hi], visit);
    }

    #[inline(always)]
    pub fn visit_box(&self, lo: [i64; 3], hi: [i64; 3], mut f: impl FnMut(usize)) {
        if self.dense {
            let x0 = (lo[0] - self.min_cx) as usize;
            let x1 = (hi[0] - self.min_cx) as usize;
            let y0 = (lo[1] - self.min_cy) as usize;
            let y1 = (hi[1] - self.min_cy) as usize;
            let z0 = (lo[2] - self.min_cz) as usize;
            let z1 = (hi[2] - self.min_cz) as usize;
            let sy = self.dense_sy;
            let sz = self.dense_sz;
            for ox in x0..=x1 {
                let bx = ox * sy;
                for oy in y0..=y1 {
                    let row = bx + oy * sz;
                    for &(start, end) in &self.table_spans[row + z0..=row + z1] {
                        if start < end {
                            for &v in &self.verts[start as usize..end as usize] {
                                f(v as usize);
                            }
                        }
                    }
                }
            }
        } else {
            self.visit_box_hashed(lo, hi, f);
        }
    }

    #[cold]
    #[inline(never)]
    fn visit_box_hashed(&self, lo: [i64; 3], hi: [i64; 3], mut f: impl FnMut(usize)) {
        let mask = self.table_keys.len() - 1;
        for cx in lo[0]..=hi[0] {
            for cy in lo[1]..=hi[1] {
                for cz in lo[2]..=hi[2] {
                    let key = cell_key_clamped(cx, cy, cz);
                    let mut slot = hash_cell_key(key) & mask;
                    loop {
                        let k = self.table_keys[slot];
                        if k == key {
                            let (start, end) = self.table_spans[slot];
                            for &v in &self.verts[start as usize..end as usize] {
                                f(v as usize);
                            }
                            break;
                        }
                        if k == EMPTY_CELL_KEY {
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
            }
        }
    }
}

#[inline]
pub(crate) fn floor_cell_clamped(v: f32) -> i64 {
    let x = clamp_f64(f64::from(v), CELL_LO as f64, CELL_HI as f64);
    let i = x as i64;
    if x < i as f64 { i - 1 } else { i }
}

#[inline]
pub(crate) fn cell_key_clamped(cx: i64, cy: i64, cz: i64) -> u64 {
    let ux = ((cx.clamp(CELL_LO, CELL_HI) + CELL_BIAS) as u64) & 0x1F_FFFF;
    let uy = ((cy.clamp(CELL_LO, CELL_HI) + CELL_BIAS) as u64) & 0x1F_FFFF;
    let uz = ((cz.clamp(CELL_LO, CELL_HI) + CELL_BIAS) as u64) & 0x1F_FFFF;
    (ux << 42) | (uy << 21) | uz
}
