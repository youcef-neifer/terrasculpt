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
use crate::world::TerrainWorld;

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

    let vals = match config.boundary_mode {
        SdfBoundaryMode::OpenAir => [
            raw[0].unwrap_or(band),
            raw[1].unwrap_or(band),
            raw[2].unwrap_or(band),
            raw[3].unwrap_or(band),
        ],
        SdfBoundaryMode::ClampEdge => resolve_clamped_corners(raw, band),
    };

    let dx0 = vals[0] + (vals[1] - vals[0]) * tx;
    let dx1 = vals[2] + (vals[3] - vals[2]) * tx;
    dx0 + (dx1 - dx0) * tz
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
fn sample_column_clamped(world: &TerrainWorld, cx: i32, cz: i32, y: f32, band: f32) -> Option<f32> {
    let stack = world.column(cx, cz)?;
    if stack.is_empty() {
        return Some(band);
    }
    Some(column_signed_distance(stack, y).clamp(-band, band))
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
}
