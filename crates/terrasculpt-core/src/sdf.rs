//! Continuous 3D Signed Distance Field (SDF) evaluation over 2.5D interval stacks.
//!
//! This module evaluates a smooth, zero-allocation 3D signed distance field directly
//! from [`TerrainWorld`]'s 2.5D [`ColumnStack`]s without storing any persistent 3D
//! voxel grid.
//!
//! # Sign Convention
//! - `d < 0.0`: inside solid terrain
//! - `d == 0.0`: on the exact air-solid surface boundary
//! - `d > 0.0`: in open air or an underground cave void
//!
//! Contiguous touching solid intervals (for example, `Bedrock` directly beneath
//! `Granite`, `Limestone`, `Clay`, and `Topsoil`) are merged into continuous solid
//! spans so internal geological stratum boundaries never produce false hollow
//! surfaces.

use crate::column::{ColumnStack, INTERVAL_EPSILON};
use crate::material::MaterialId;
use crate::math::Vec3;
use crate::mesh::MAX_MESH_LOD;
use crate::world::{CHUNK_SIZE, ChunkCoord, TerrainWorld};

/// Controls how [`sample_sdf`] handles unallocated or empty columns outside the
/// populated world footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SdfBoundaryMode {
    /// Unallocated or empty columns evaluate as open air (`+narrow_band`),
    /// producing closed cutaway walls at the world perimeter.
    #[default]
    OpenAir,
    /// Unallocated columns within a 2×2 sample neighborhood inherit the nearest
    /// populated neighbor in that neighborhood, avoiding artificial drop-offs at
    /// chunk or world edges.
    ClampEdge,
    /// Intersects the smooth clamped terrain surface with sharp vertical planar
    /// cut walls at the boundary between populated and unallocated columns,
    /// eliminating rounded perimeter bevels for clean geological cross-sections.
    CrispCut,
}

/// Configuration parameters for continuous 3D SDF evaluation over a [`TerrainWorld`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfConfig {
    /// Symmetric narrow-band clamp half-width in world units applied to per-column
    /// 1D signed distances before horizontal bilinear interpolation.
    ///
    /// When `<= 0.0` or non-finite, defaults to `2.0 * world.cell_size()`.
    /// Clamping ensures gentle slopes interpolate exact heights while steep cliffs,
    /// cave portals, and circular sinkhole rims exhibit symmetric, bias-free
    /// sub-cell zero-crossings.
    pub narrow_band: f32,
    /// Out-of-bounds / unallocated column handling mode.
    pub boundary_mode: SdfBoundaryMode,
}

impl Default for SdfConfig {
    fn default() -> Self {
        Self {
            narrow_band: 0.0,
            boundary_mode: SdfBoundaryMode::OpenAir,
        }
    }
}

impl SdfConfig {
    /// Sets an explicit narrow-band clamp half-width in world units.
    #[must_use]
    pub const fn with_narrow_band(mut self, narrow_band: f32) -> Self {
        self.narrow_band = narrow_band;
        self
    }

    /// Sets the boundary mode for unallocated columns.
    #[must_use]
    pub const fn with_boundary_mode(mut self, boundary_mode: SdfBoundaryMode) -> Self {
        self.boundary_mode = boundary_mode;
        self
    }

    /// Resolves the effective positive narrow-band clamp half-width for a world
    /// with spacing `cell_size`.
    #[must_use]
    pub fn effective_narrow_band(&self, cell_size: f32) -> f32 {
        if self.narrow_band.is_finite() && self.narrow_band > INTERVAL_EPSILON {
            self.narrow_band
        } else {
            (2.0 * cell_size).max(INTERVAL_EPSILON * 10.0)
        }
    }
}

/// Computes the exact 1D vertical signed distance from `y` to the air-solid
/// surface of a single [`ColumnStack`].
///
/// Adjacent touching intervals (where `next.y_min <= prev.y_max + 2 * INTERVAL_EPSILON`)
/// are coalesced on the fly into continuous solid spans so internal geological
/// stratum boundaries remain solid (`d < 0`).
///
/// Returns `f32::INFINITY` if `stack` is empty or `y` is non-finite.
#[must_use]
pub fn column_signed_distance(stack: &ColumnStack, y: f32) -> f32 {
    if !y.is_finite() {
        return f32::INFINITY;
    }
    let intervals = stack.intervals();
    if intervals.is_empty() {
        return f32::INFINITY;
    }

    let touch_eps = INTERVAL_EPSILON * 2.0;
    let mut best = f32::INFINITY;
    let mut span_min = intervals[0].y_min;
    let mut span_max = intervals[0].y_max;

    for iv in &intervals[1..] {
        if iv.y_min <= span_max + touch_eps {
            span_max = span_max.max(iv.y_max);
        } else {
            let d = (span_min - y).max(y - span_max);
            best = best.min(d);
            span_min = iv.y_min;
            span_max = iv.y_max;
        }
    }
    let d = (span_min - y).max(y - span_max);
    best.min(d)
}

/// Returns the [`MaterialId`] of the interval containing `y`, or the vertically
/// nearest interval in `stack` if `y` lies in air.
///
/// Returns `None` if `stack` is empty or `y` is non-finite.
#[must_use]
pub fn column_nearest_material(stack: &ColumnStack, y: f32) -> Option<MaterialId> {
    if !y.is_finite() {
        return None;
    }
    let intervals = stack.intervals();
    if intervals.is_empty() {
        return None;
    }

    let mut best_mat = intervals[0].material;
    let mut best_dist = f32::INFINITY;

    for iv in intervals {
        if y >= iv.y_min && y <= iv.y_max {
            return Some(iv.material);
        }
        let dist = (iv.y_min - y).max(y - iv.y_max);
        if dist < best_dist {
            best_dist = dist;
            best_mat = iv.material;
        }
    }

    Some(best_mat)
}

/// Evaluates the continuous 3D signed distance field at world position `(x, y, z)`.
///
/// Per-column 1D signed distances at the 4 surrounding cell centers are clamped to
/// `[-band, +band]` and bilinearly interpolated in `(x, z)`.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn sample_sdf(world: &TerrainWorld, x: f32, y: f32, z: f32, config: SdfConfig) -> f32 {
    let cs = world.cell_size();
    let band = config.effective_narrow_band(cs);
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return band;
    }

    let fx = x / cs - 0.5;
    let fz = z / cs - 0.5;
    let x0 = fx.floor() as i32;
    let z0 = fz.floor() as i32;
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let tz = (fz - z0 as f32).clamp(0.0, 1.0);

    let raw = [
        sample_column_clamped(world, x0, z0, y, band),
        sample_column_clamped(world, x0 + 1, z0, y, band),
        sample_column_clamped(world, x0, z0 + 1, y, band),
        sample_column_clamped(world, x0 + 1, z0 + 1, y, band),
    ];

    evaluate_sdf_corners(raw, tx, tz, cs, band, config.boundary_mode)
}

#[inline]
fn evaluate_sdf_corners(
    raw: [Option<f32>; 4],
    tx: f32,
    tz: f32,
    cs: f32,
    band: f32,
    boundary_mode: SdfBoundaryMode,
) -> f32 {
    match boundary_mode {
        SdfBoundaryMode::OpenAir => {
            let vals = [
                raw[0].unwrap_or(band),
                raw[1].unwrap_or(band),
                raw[2].unwrap_or(band),
                raw[3].unwrap_or(band),
            ];
            let dx0 = vals[0] + (vals[1] - vals[0]) * tx;
            let dx1 = vals[2] + (vals[3] - vals[2]) * tx;
            dx0 + (dx1 - dx0) * tz
        }
        SdfBoundaryMode::ClampEdge => {
            let vals = resolve_clamped_corners(raw, band);
            let dx0 = vals[0] + (vals[1] - vals[0]) * tx;
            let dx1 = vals[2] + (vals[3] - vals[2]) * tx;
            dx0 + (dx1 - dx0) * tz
        }
        SdfBoundaryMode::CrispCut => {
            let present = [
                raw[0].is_some(),
                raw[1].is_some(),
                raw[2].is_some(),
                raw[3].is_some(),
            ];
            if !present.iter().any(|&p| p) {
                return band;
            }
            let vals = resolve_clamped_corners(raw, band);
            let dx0 = vals[0] + (vals[1] - vals[0]) * tx;
            let dx1 = vals[2] + (vals[3] - vals[2]) * tx;
            let d_terrain = dx0 + (dx1 - dx0) * tz;
            if present.iter().all(|&p| p) {
                return d_terrain;
            }
            let has_x0 = present[0] || present[2];
            let has_x1 = present[1] || present[3];
            let has_z0 = present[0] || present[1];
            let has_z1 = present[2] || present[3];
            let mut d_cut = -band;
            if has_x0 && !has_x1 {
                d_cut = d_cut.max((tx - 0.5) * cs);
            } else if !has_x0 && has_x1 {
                d_cut = d_cut.max((0.5 - tx) * cs);
            }
            if has_z0 && !has_z1 {
                d_cut = d_cut.max((tz - 0.5) * cs);
            } else if !has_z0 && has_z1 {
                d_cut = d_cut.max((0.5 - tz) * cs);
            }
            d_terrain.max(d_cut).clamp(-band, band)
        }
    }
}

/// Computes the outward-pointing unit surface normal (`∇SDF / |∇SDF|`) at world
/// position `(x, y, z)` using central finite differences.
///
/// Falls back to `+Y` (`Vec3::new(0.0, 1.0, 0.0)`) if the local gradient magnitude
/// is degenerate.
#[must_use]
pub fn sample_sdf_gradient(
    world: &TerrainWorld,
    x: f32,
    y: f32,
    z: f32,
    config: SdfConfig,
) -> Vec3 {
    let eps = (0.25 * world.cell_size()).max(1e-3);
    let gx = sample_sdf(world, x + eps, y, z, config) - sample_sdf(world, x - eps, y, z, config);
    let gy = sample_sdf(world, x, y + eps, z, config) - sample_sdf(world, x, y - eps, z, config);
    let gz = sample_sdf(world, x, y, z + eps, config) - sample_sdf(world, x, y, z - eps, config);

    let len = (gx * gx + gy * gy + gz * gz).sqrt();
    if len > 1e-6 && len.is_finite() {
        Vec3::new(gx / len, gy / len, gz / len)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    }
}

/// Queries the geological [`MaterialId`] associated with world position `(x, y, z)`
/// on or near the SDF isosurface.
///
/// Checks the owning column first; if empty or unallocated (for example, on the
/// air-facing side of a vertical cliff or cave rim), searches the 4 surrounding
/// cell-center columns ordered by horizontal distance to `(x, z)`.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn sample_sdf_material(world: &TerrainWorld, x: f32, y: f32, z: f32) -> Option<MaterialId> {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }

    let (cx, cz) = world.world_to_column(x, z);
    if let Some(stack) = world.column(cx, cz)
        && let Some(mat) = column_nearest_material(stack, y)
    {
        return Some(mat);
    }

    let cs = world.cell_size();
    let fx = x / cs - 0.5;
    let fz = z / cs - 0.5;
    let x0 = fx.floor() as i32;
    let z0 = fz.floor() as i32;

    let candidates = [(x0, z0), (x0 + 1, z0), (x0, z0 + 1), (x0 + 1, z0 + 1)];

    let mut best_mat = None;
    let mut best_score = f32::INFINITY;
    for (gx, gz) in candidates {
        let Some(stack) = world.column(gx, gz) else {
            continue;
        };
        if stack.is_empty() {
            continue;
        }
        let d_vert = column_signed_distance(stack, y).abs();
        let dx = (gx as f32 + 0.5) * cs - x;
        let dz = (gz as f32 + 0.5) * cs - z;
        let score = d_vert + (dx * dx + dz * dz).sqrt();
        if score < best_score
            && let Some(mat) = column_nearest_material(stack, y)
        {
            best_score = score;
            best_mat = Some(mat);
        }
    }

    best_mat
}

#[inline]
fn sample_stack_clamped(stack: Option<&ColumnStack>, y: f32, band: f32) -> Option<f32> {
    let stack = stack?;
    if stack.is_empty() {
        return Some(band);
    }
    Some(column_signed_distance(stack, y).clamp(-band, band))
}

#[inline]
fn sample_column_clamped(world: &TerrainWorld, cx: i32, cz: i32, y: f32, band: f32) -> Option<f32> {
    sample_stack_clamped(world.column(cx, cz), y, band)
}

#[inline]
fn resolve_clamped_corners(raw: [Option<f32>; 4], band: f32) -> [f32; 4] {
    // Corner indices: 0 = (0,0), 1 = (1,0), 2 = (0,1), 3 = (1,1).
    // Adjacent preference order for each corner: horizontal neighbor, vertical
    // neighbor, diagonal neighbor, then fallback `+band`.
    const NEIGHBORS: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [3, 0, 1], [2, 1, 0]];
    let mut out = [band; 4];
    for i in 0..4 {
        if let Some(v) = raw[i] {
            out[i] = v;
        } else {
            for &n in &NEIGHBORS[i] {
                if let Some(v) = raw[n] {
                    out[i] = v;
                    break;
                }
            }
        }
    }
    out
}

/// Default halo padding (in voxel steps) around a chunk's Surface Nets lattice.
pub const DEFAULT_SDF_PAD: usize = 1;

/// Reusable transient 3D SDF scratch grid sampled on-the-fly for a single chunk.
///
/// Allocates no persistent 3D voxel memory inside [`TerrainWorld`]: callers can
/// keep one `ChunkSdfGrid` per worker thread and call [`Self::populate`] for each
/// dirty chunk, reusing the underlying `Vec<f32>` buffer.
///
/// # Memory Layout & Lattice Alignment
/// - Samples are stored in `(sz, sx, sy)` order (`sy` contiguous) so each horizontal
///   `(sx, sz)` sample column performs only four `TerrainWorld::column` lookups and
///   fills all vertical slices sequentially.
/// - `origin.y` is snapped downward to an integer multiple of `voxel_size` so
///   adjacent chunks with different vertical elevation bounds share bit-exact global
///   lattice coordinates along their common border.
#[derive(Debug, Clone, Default)]
pub struct ChunkSdfGrid {
    origin: Vec3,
    voxel_size: f32,
    nx: usize,
    ny: usize,
    nz: usize,
    pad: usize,
    cells_xz: usize,
    values: Vec<f32>,
}

impl ChunkSdfGrid {
    /// Creates a new empty scratch grid ready to be populated via [`Self::populate`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Populates this scratch grid for `coord` at `lod` (`0..=MAX_MESH_LOD`) using
    /// [`DEFAULT_SDF_PAD`] halo padding.
    pub fn populate(
        &mut self,
        world: &TerrainWorld,
        coord: ChunkCoord,
        lod: u8,
        config: SdfConfig,
    ) {
        self.populate_with_pad(world, coord, lod, DEFAULT_SDF_PAD, config);
    }

    /// Populates this scratch grid for `coord` at `lod` (`0..=MAX_MESH_LOD`) with
    /// explicit halo padding `pad` (in voxel steps on every side).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub fn populate_with_pad(
        &mut self,
        world: &TerrainWorld,
        coord: ChunkCoord,
        lod: u8,
        pad: usize,
        config: SdfConfig,
    ) {
        let clamped_lod = lod.min(MAX_MESH_LOD);
        let step = 1usize << clamped_lod;
        let cs = world.cell_size();
        let voxel_size = cs * (step as f32);
        let cells_xz = CHUNK_SIZE / step;

        let base_cx = coord.x * (CHUNK_SIZE as i32);
        let base_cz = coord.z * (CHUNK_SIZE as i32);
        let halo_cols = (pad * step + 1) as i32;

        // Auto-bound vertical elevation across the chunk + halo columns.
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for cz in (base_cz - halo_cols)..(base_cz + CHUNK_SIZE as i32 + halo_cols) {
            for cx in (base_cx - halo_cols)..(base_cx + CHUNK_SIZE as i32 + halo_cols) {
                if let Some(stack) = world.column(cx, cz)
                    && let (Some(first), Some(last)) =
                        (stack.intervals().first(), stack.intervals().last())
                {
                    min_y = min_y.min(first.y_min);
                    max_y = max_y.max(last.y_max);
                }
            }
        }

        if !min_y.is_finite() || !max_y.is_finite() {
            self.origin = Vec3::new(0.0, 0.0, 0.0);
            self.voxel_size = voxel_size;
            self.nx = 0;
            self.ny = 0;
            self.nz = 0;
            self.pad = pad;
            self.cells_xz = 0;
            self.values.clear();
            return;
        }

        let pad_i32 = pad as i32;
        let y_start = (min_y / voxel_size).floor() as i32 - (pad_i32 + 1);
        let y_end = (max_y / voxel_size).ceil() as i32 + (pad_i32 + 1);
        let ny = (y_end - y_start + 1).max(0) as usize;
        let nx = cells_xz + 1 + 2 * pad;
        let nz = cells_xz + 1 + 2 * pad;

        let origin_x = (base_cx as f32) * cs - (pad as f32) * voxel_size;
        let origin_y = (y_start as f32) * voxel_size;
        let origin_z = (base_cz as f32) * cs - (pad as f32) * voxel_size;

        self.origin = Vec3::new(origin_x, origin_y, origin_z);
        self.voxel_size = voxel_size;
        self.nx = nx;
        self.ny = ny;
        self.nz = nz;
        self.pad = pad;
        self.cells_xz = cells_xz;

        let band = config.effective_narrow_band(cs);
        let total = nx * nz * ny;
        self.values.resize(total, band);

        for sz in 0..nz {
            let wz = origin_z + (sz as f32) * voxel_size;
            let fz = wz / cs - 0.5;
            let z0 = fz.floor() as i32;
            let tz = (fz - z0 as f32).clamp(0.0, 1.0);

            for sx in 0..nx {
                let wx = origin_x + (sx as f32) * voxel_size;
                let fx = wx / cs - 0.5;
                let x0 = fx.floor() as i32;
                let tx = (fx - x0 as f32).clamp(0.0, 1.0);

                // Cache the 4 surrounding column references once for the entire vertical slice.
                let cols = [
                    world.column(x0, z0),
                    world.column(x0 + 1, z0),
                    world.column(x0, z0 + 1),
                    world.column(x0 + 1, z0 + 1),
                ];

                let col_base = (sz * nx + sx) * ny;
                for sy in 0..ny {
                    let wy = origin_y + (sy as f32) * voxel_size;
                    let raw = [
                        sample_stack_clamped(cols[0], wy, band),
                        sample_stack_clamped(cols[1], wy, band),
                        sample_stack_clamped(cols[2], wy, band),
                        sample_stack_clamped(cols[3], wy, band),
                    ];
                    self.values[col_base + sy] =
                        evaluate_sdf_corners(raw, tx, tz, cs, band, config.boundary_mode);
                }
            }
        }
    }

    /// Returns `true` if the chunk and its halo contain no solid terrain.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nx == 0 || self.ny == 0 || self.nz == 0
    }

    /// Returns the grid sample dimensions `(nx, ny, nz)`.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Returns the uniform 3D sample spacing (`cell_size * (1 << lod)`).
    #[must_use]
    pub const fn voxel_size(&self) -> f32 {
        self.voxel_size
    }

    /// Returns the world-space position of sample `(0, 0, 0)`.
    #[must_use]
    pub const fn origin(&self) -> Vec3 {
        self.origin
    }

    /// Returns the halo padding (in voxel steps) around the chunk's interior cells.
    #[must_use]
    pub const fn pad(&self) -> usize {
        self.pad
    }

    /// Returns the number of interior Surface Nets cells along each horizontal axis.
    #[must_use]
    pub const fn cells_xz(&self) -> usize {
        self.cells_xz
    }

    /// Returns the world-space position of sample `(sx, sy, sz)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn world_pos(&self, sx: usize, sy: usize, sz: usize) -> Vec3 {
        Vec3::new(
            self.origin.x + (sx as f32) * self.voxel_size,
            self.origin.y + (sy as f32) * self.voxel_size,
            self.origin.z + (sz as f32) * self.voxel_size,
        )
    }

    /// Returns the signed distance value at sample `(sx, sy, sz)`.
    #[must_use]
    #[inline]
    pub fn get(&self, sx: usize, sy: usize, sz: usize) -> f32 {
        self.values[(sz * self.nx + sx) * self.ny + sy]
    }

    /// Computes the outward-pointing unit surface normal at sample `(sx, sy, sz)`
    /// via O(1) central differences on the scratch grid.
    #[must_use]
    pub fn gradient_at(&self, sx: usize, sy: usize, sz: usize) -> Vec3 {
        if self.is_empty() {
            return Vec3::new(0.0, 1.0, 0.0);
        }
        let x0 = sx.saturating_sub(1);
        let x1 = (sx + 1).min(self.nx - 1);
        let y0 = sy.saturating_sub(1);
        let y1 = (sy + 1).min(self.ny - 1);
        let z0 = sz.saturating_sub(1);
        let z1 = (sz + 1).min(self.nz - 1);

        let gx = self.get(x1, sy, sz) - self.get(x0, sy, sz);
        let gy = self.get(sx, y1, sz) - self.get(sx, y0, sz);
        let gz = self.get(sx, sy, z1) - self.get(sx, sy, z0);

        let len = (gx * gx + gy * gy + gz * gz).sqrt();
        if len > 1e-6 && len.is_finite() {
            Vec3::new(gx / len, gy / len, gz / len)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        }
    }

    /// Returns the allocated heap memory of the scratch buffer in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.values.capacity() * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::presets;

    fn flat_world(size: i32, cell_size: f32, height: f32) -> TerrainWorld {
        let mut world = TerrainWorld::new(cell_size, crate::MaterialRegistry::with_earth_presets());
        for z in 0..size {
            for x in 0..size {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, height, presets::TOPSOIL);
            }
        }
        world
    }

    #[test]
    fn column_sdf_empty_is_infinity() {
        let stack = ColumnStack::new();
        assert!(column_signed_distance(&stack, 5.0).is_infinite());
        assert_eq!(column_nearest_material(&stack, 5.0), None);
    }

    #[test]
    fn column_sdf_merges_touching_strata_without_internal_zero() {
        let mut stack = ColumnStack::new();
        stack.insert_material(0.0, 4.0, presets::BEDROCK);
        stack.insert_material(4.0, 8.0, presets::LIMESTONE);
        stack.insert_material(8.0, 12.0, presets::TOPSOIL);

        // Internal stratum seams at y = 4.0 and y = 8.0 must stay strictly solid (< 0).
        assert!((column_signed_distance(&stack, 4.0) - (-4.0)).abs() < 1e-4);
        assert!((column_signed_distance(&stack, 6.0) - (-6.0)).abs() < 1e-4);
        assert!((column_signed_distance(&stack, 8.0) - (-4.0)).abs() < 1e-4);

        // Air-solid boundaries at y = 0.0 and y = 12.0 must be 0.0.
        assert!(column_signed_distance(&stack, 0.0).abs() < 1e-4);
        assert!(column_signed_distance(&stack, 12.0).abs() < 1e-4);

        // Above ground (y = 14.5) must be +2.5.
        assert!((column_signed_distance(&stack, 14.5) - 2.5).abs() < 1e-4);

        // Material lookup still distinguishes each geological stratum.
        assert_eq!(column_nearest_material(&stack, 2.0), Some(presets::BEDROCK));
        assert_eq!(
            column_nearest_material(&stack, 6.0),
            Some(presets::LIMESTONE)
        );
        assert_eq!(
            column_nearest_material(&stack, 10.0),
            Some(presets::TOPSOIL)
        );
        assert_eq!(
            column_nearest_material(&stack, 15.0),
            Some(presets::TOPSOIL)
        );
    }

    #[test]
    fn column_sdf_handles_cave_void_and_overhang_roof() {
        let mut stack = ColumnStack::new();
        stack.insert_material(0.0, 6.0, presets::GRANITE);
        stack.insert_material(10.0, 14.0, presets::TOPSOIL);

        // Cave floor (6.0) and cave ceiling (10.0) are zero-crossings.
        assert!(column_signed_distance(&stack, 6.0).abs() < 1e-4);
        assert!(column_signed_distance(&stack, 10.0).abs() < 1e-4);

        // Mid-cave (8.0) is +2.0 air; near floor (7.0) is +1.0 air.
        assert!((column_signed_distance(&stack, 8.0) - 2.0).abs() < 1e-4);
        assert!((column_signed_distance(&stack, 7.0) - 1.0).abs() < 1e-4);

        // Inside overhang roof (12.0) is -2.0 solid.
        assert!((column_signed_distance(&stack, 12.0) - (-2.0)).abs() < 1e-4);
    }

    #[test]
    fn sample_sdf_exact_height_on_gentle_slope() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        for z in 0..4 {
            for x in 0..4 {
                #[allow(clippy::cast_precision_loss)]
                let h = 10.0 + 0.5 * (x as f32);
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::TOPSOIL);
            }
        }
        let cfg = SdfConfig::default();

        // Midpoint between column x=1 (center 1.5, h=10.5) and x=2 (center 2.5, h=11.0)
        // is x = 2.0, where exact interpolated height is 10.75.
        assert!(sample_sdf(&world, 2.0, 10.75, 2.0, cfg).abs() < 1e-4);
        assert!(sample_sdf(&world, 2.0, 11.25, 2.0, cfg) > 0.0);
        assert!(sample_sdf(&world, 2.0, 10.25, 2.0, cfg) < 0.0);

        // Outward normal on slope dz/dx = 0, dy/dx = +0.5 points (-0.5, 1, 0) normalized.
        let n = sample_sdf_gradient(&world, 2.0, 10.75, 2.0, cfg);
        assert!(n.x < -0.35 && n.x > -0.55, "unexpected nx={}", n.x);
        assert!(n.y > 0.80, "unexpected ny={}", n.y);
        assert!(n.z.abs() < 1e-3, "unexpected nz={}", n.z);
    }

    #[test]
    fn sample_sdf_symmetric_zero_crossing_on_vertical_cliff() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        for z in 0..4 {
            for x in 0..4 {
                let h = if x < 2 { 20.0 } else { 2.0 };
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::GRANITE);
            }
        }
        let cfg = SdfConfig::default();

        // Column x=1 (center 1.5, h=20) vs x=2 (center 2.5, h=2).
        // At y = 10.0, both columns saturate the narrow band (-2 and +2), so
        // the zero-crossing sits symmetrically at x = 2.0 with normal (+1, 0, 0).
        assert!(sample_sdf(&world, 2.0, 10.0, 2.0, cfg).abs() < 1e-4);
        let n = sample_sdf_gradient(&world, 2.0, 10.0, 2.0, cfg);
        assert!(n.x > 0.99, "expected +X cliff normal, got {n:?}");
        assert!(n.y.abs() < 1e-3);
        assert!(n.z.abs() < 1e-3);
    }

    #[test]
    fn sample_sdf_diagonal_rim_produces_smooth_chord() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        // 3 solid columns around a pit at (1, 1) -> diagonal corner normal (+X, 0, +Z).
        for z in 0..2 {
            for x in 0..2 {
                let h = if x == 1 && z == 1 { 0.0 } else { 12.0 };
                if h > 0.0 {
                    world
                        .column_mut(x, z)
                        .insert_material(0.0, h, presets::CLAY);
                } else {
                    let _ = world.column_mut(x, z);
                }
            }
        }
        let cfg = SdfConfig::default();
        // At cell corner (1.0, 6.0, 1.0), 3 corners are -band and 1 is +band, so
        // sdf = -0.5 * band (inside), while moving diagonally toward (1.5, 6.0, 1.5)
        // crosses 0 smoothly with diagonal outward normal (+X, 0, +Z).
        let d_corner = sample_sdf(&world, 1.0, 6.0, 1.0, cfg);
        let d_pit = sample_sdf(&world, 1.5, 6.0, 1.5, cfg);
        assert!(d_corner < 0.0 && d_pit > 0.0);

        let n = sample_sdf_gradient(&world, 1.25, 6.0, 1.25, cfg);
        assert!(
            n.x > 0.5 && n.z > 0.5,
            "expected diagonal normal, got {n:?}"
        );
        assert!((n.x - n.z).abs() < 1e-3);
    }

    #[test]
    fn sample_sdf_boundary_modes_open_air_vs_clamp_edge() {
        let world = flat_world(4, 1.0, 10.0);

        // At x = 0.0 (world outer edge), y = 5.0 (mid-skirt):
        // OpenAir places zero-crossing right on the outer edge (x = 0.0).
        let d_open = sample_sdf(
            &world,
            0.0,
            5.0,
            2.0,
            SdfConfig::default().with_boundary_mode(SdfBoundaryMode::OpenAir),
        );
        assert!(
            d_open.abs() < 1e-4,
            "expected 0 on OpenAir edge, got {d_open}"
        );

        // ClampEdge extends the edge column outward, keeping x = 0.0 strictly solid.
        let d_clamp = sample_sdf(
            &world,
            0.0,
            5.0,
            2.0,
            SdfConfig::default().with_boundary_mode(SdfBoundaryMode::ClampEdge),
        );
        assert!(
            d_clamp < -1.0,
            "expected solid interior under ClampEdge, got {d_clamp}"
        );
    }

    #[test]
    fn sample_sdf_material_falls_back_across_empty_pit_edge() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        world
            .column_mut(0, 0)
            .insert_material(0.0, 10.0, presets::SAND);
        // Column (1, 0) is empty air, but querying just outside x = 1.05 finds SAND.
        assert_eq!(
            sample_sdf_material(&world, 1.05, 5.0, 0.5),
            Some(presets::SAND)
        );
    }

    #[test]
    fn chunk_sdf_grid_empty_chunk_allocates_nothing() {
        let world = TerrainWorld::new(0.5, crate::MaterialRegistry::with_earth_presets());
        let mut grid = ChunkSdfGrid::new();
        grid.populate(&world, ChunkCoord::new(0, 0), 0, SdfConfig::default());
        assert!(grid.is_empty());
        assert_eq!(grid.dims(), (0, 0, 0));
        assert_eq!(grid.memory_bytes(), 0);
    }

    #[test]
    fn chunk_sdf_grid_matches_direct_sample_sdf_exactly() {
        let mut world = flat_world(16, 0.5, 6.25);
        // Carve a small cave inside the chunk to test multi-interval stacks.
        for z in 6..10 {
            for x in 6..10 {
                let _ = world.column_mut(x, z).carve_range(2.0, 4.0);
            }
        }
        let cfg = SdfConfig::default();
        let mut grid = ChunkSdfGrid::new();
        grid.populate(&world, ChunkCoord::new(0, 0), 0, cfg);

        assert!(!grid.is_empty());
        assert_eq!(grid.cells_xz(), CHUNK_SIZE);
        let (nx, ny, nz) = grid.dims();
        assert_eq!(nx, CHUNK_SIZE + 1 + 2 * DEFAULT_SDF_PAD);
        assert_eq!(nz, CHUNK_SIZE + 1 + 2 * DEFAULT_SDF_PAD);
        assert!(ny > 10);

        for sz in 0..nz {
            for sx in 0..nx {
                for sy in 0..ny {
                    let pos = grid.world_pos(sx, sy, sz);
                    let expected = sample_sdf(&world, pos.x, pos.y, pos.z, cfg);
                    let actual = grid.get(sx, sy, sz);
                    assert!(
                        (actual - expected).abs() < 1e-5,
                        "mismatch at ({sx},{sy},{sz}) pos={pos:?}: grid={actual} vs direct={expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn chunk_sdf_grid_shares_bit_exact_lattice_across_adjacent_chunks() {
        let mut world = TerrainWorld::new(0.5, crate::MaterialRegistry::with_earth_presets());
        // Chunk (0, 0) has low terrain (y = 5.0), chunk (1, 0) has tall mountain (y = 18.0).
        for z in 0..16 {
            for x in 0..16 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 5.0, presets::TOPSOIL);
            }
            for x in 16..32 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 18.0, presets::GRANITE);
            }
        }

        let cfg = SdfConfig::default();
        let mut left = ChunkSdfGrid::new();
        let mut right = ChunkSdfGrid::new();
        left.populate(&world, ChunkCoord::new(0, 0), 0, cfg);
        right.populate(&world, ChunkCoord::new(1, 0), 0, cfg);

        // Shared border is at x = 16 * 0.5 = 8.0:
        // left's sx = pad + cells_xz, right's sx = pad.
        let left_sx = left.pad() + left.cells_xz();
        let right_sx = right.pad();
        assert!((left.world_pos(left_sx, 0, 0).x - right.world_pos(right_sx, 0, 0).x).abs() < 1e-6);

        // Every overlapping vertical lattice sample must match bit-for-bit.
        let (_, left_ny, nz) = left.dims();
        let (_, right_ny, _) = right.dims();
        let mut overlap_checked = 0usize;
        for ly in 0..left_ny {
            let wy = left.world_pos(left_sx, ly, 0).y;
            let ry_f = ((wy - right.origin().y) / right.voxel_size()).round();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            if ry_f >= 0.0 && (ry_f as usize) < right_ny {
                let ry = ry_f as usize;
                assert!((right.world_pos(right_sx, ry, 0).y - wy).abs() < 1e-6);
                for sz in 0..nz {
                    let vl = left.get(left_sx, ly, sz);
                    let vr = right.get(right_sx, ry, sz);
                    assert_eq!(
                        vl.to_bits(),
                        vr.to_bits(),
                        "cross-chunk mismatch at wy={wy}, sz={sz}: {vl} vs {vr}"
                    );
                    overlap_checked += 1;
                }
            }
        }
        assert!(overlap_checked > 50);
    }

    #[test]
    fn chunk_sdf_grid_reuses_buffer_and_scales_with_lod() {
        let world = flat_world(16, 1.0, 12.0);
        let cfg = SdfConfig::default();
        let mut grid = ChunkSdfGrid::new();

        grid.populate(&world, ChunkCoord::new(0, 0), 0, cfg);
        let cap_lod0 = grid.memory_bytes();
        assert_eq!(grid.cells_xz(), 16);
        assert!((grid.voxel_size() - 1.0).abs() < 1e-6);

        // Repopulating at LOD 2 must shrink dims without reallocating a larger buffer.
        grid.populate(&world, ChunkCoord::new(0, 0), 2, cfg);
        assert_eq!(grid.cells_xz(), 4);
        assert!((grid.voxel_size() - 4.0).abs() < 1e-6);
        assert_eq!(grid.memory_bytes(), cap_lod0);
    }

    #[test]
    fn chunk_sdf_grid_gradient_points_up_on_flat_surface() {
        let world = flat_world(16, 1.0, 8.0);
        let mut grid = ChunkSdfGrid::new();
        grid.populate(&world, ChunkCoord::new(0, 0), 0, SdfConfig::default());

        let (nx, ny, nz) = grid.dims();
        let mid_x = nx / 2;
        let mid_z = nz / 2;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let surf_y = ((8.0 - grid.origin().y) / grid.voxel_size()).round() as usize;
        assert!(surf_y > 0 && surf_y + 1 < ny);

        let n = grid.gradient_at(mid_x, surf_y, mid_z);
        assert!(n.y > 0.99, "expected +Y normal, got {n:?}");
        assert!(n.x.abs() < 1e-4 && n.z.abs() < 1e-4);
    }
}
