//! Sculpting brushes and 3D CSG tunnel/cave carving operations.
//!
//! All sculpting operations implement the abstract [`SculptOp`] trait and run
//! directly on [`TerrainWorld`] column stacks, respecting material hardness and
//! reporting excavated volume per [`MaterialId`] for mass conservation.

use crate::column::{ColumnStack, INTERVAL_EPSILON, RemovedSlice};
use crate::material::{MaterialId, MaterialProperties};
use crate::math::Vec3;
use crate::world::TerrainWorld;

/// Radial falloff profile used by surface sculpting brushes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Falloff {
    /// Smooth cubic Hermite (`smoothstep`) falloff from center to edge.
    #[default]
    Smooth,
    /// Linear ramp from `1.0` at center to `0.0` at edge.
    Linear,
    /// Constant `1.0` across the entire brush radius (flat cylinder).
    Sharp,
}

impl Falloff {
    /// Evaluates the falloff weight for normalized distance `t` in `[0.0, 1.0]`.
    #[must_use]
    pub fn evaluate(self, t: f32) -> f32 {
        if t >= 1.0 {
            return 0.0;
        }
        let clamped = t.max(0.0);
        match self {
            Self::Smooth => {
                let u = 1.0 - clamped;
                u * u * (3.0 - 2.0 * u)
            }
            Self::Linear => 1.0 - clamped,
            Self::Sharp => 1.0,
        }
    }
}

/// Summary returned by applying a [`SculptOp`] to a [`TerrainWorld`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SculptResult {
    /// Excavated volume aggregated per [`MaterialId`] (`thickness * cell_area`).
    pub excavated: Vec<RemovedSlice>,
    /// Number of columns touched by the operation.
    pub columns_modified: usize,
}

impl SculptResult {
    /// Returns the total excavated volume across all materials.
    #[must_use]
    pub fn total_excavated_volume(&self) -> f32 {
        self.excavated.iter().map(|s| s.thickness).sum()
    }

    fn record_excavated(&mut self, slices: &[RemovedSlice], cell_area: f32) {
        for slice in slices {
            let vol = slice.thickness * cell_area;
            if vol <= INTERVAL_EPSILON {
                continue;
            }
            if let Some(existing) = self
                .excavated
                .iter_mut()
                .find(|r| r.material == slice.material)
            {
                existing.thickness += vol;
            } else {
                self.excavated.push(RemovedSlice {
                    material: slice.material,
                    thickness: vol,
                });
            }
        }
    }
}

/// Abstract interface for any terrain sculpting or CSG modification operation.
pub trait SculptOp {
    /// Applies this sculpting operation to `world` and returns excavation stats.
    fn apply(&self, world: &mut TerrainWorld) -> SculptResult;
}

/// Computes excavation efficiency in `[0.0, 1.0]` from material hardness.
///
/// Indestructible materials (`hardness = +inf`) return `0.0`.
#[must_use]
pub fn dig_efficiency(hardness: f32) -> f32 {
    if !hardness.is_finite() {
        return 0.0;
    }
    1.0 / (1.0 + hardness.max(0.0) * 3.0)
}

/// Raises the top ground surface within a circular footprint to build hills or
/// mountains.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaiseBrush {
    /// Center X coordinate in world space.
    pub center_x: f32,
    /// Center Z coordinate in world space.
    pub center_z: f32,
    /// Horizontal brush radius in world units.
    pub radius: f32,
    /// Maximum vertical elevation added at the brush center.
    pub strength: f32,
    /// Material added to the top of affected columns.
    pub material: MaterialId,
    /// Radial falloff profile.
    pub falloff: Falloff,
}

impl SculptOp for RaiseBrush {
    fn apply(&self, world: &mut TerrainWorld) -> SculptResult {
        let mut result = SculptResult::default();
        if !self.radius.is_finite()
            || !self.strength.is_finite()
            || self.radius <= 0.0
            || self.strength <= INTERVAL_EPSILON
        {
            return result;
        }

        let cell = world.cell_size();
        let (min_cx, max_cx, min_cz, max_cz) =
            column_bounds(world, self.center_x, self.center_z, self.radius);

        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let (wx, wz) = column_center(cx, cz, cell);
                let dist = ((wx - self.center_x).powi(2) + (wz - self.center_z).powi(2)).sqrt();
                let weight = self.falloff.evaluate(dist / self.radius);
                let delta = self.strength * weight;
                if delta > INTERVAL_EPSILON {
                    world.column_mut(cx, cz).raise_top(delta, self.material);
                    result.columns_modified += 1;
                }
            }
        }
        result
    }
}

/// Excavates downward from the top surface within a circular footprint,
/// optionally scaling depth by each stratum's material hardness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DigBrush {
    /// Center X coordinate in world space.
    pub center_x: f32,
    /// Center Z coordinate in world space.
    pub center_z: f32,
    /// Horizontal brush radius in world units.
    pub radius: f32,
    /// Maximum excavation depth at the brush center (for hardness `0.0`).
    pub depth: f32,
    /// Radial falloff profile.
    pub falloff: Falloff,
    /// When `true`, harder materials dig more slowly and indestructible
    /// materials (such as bedrock) cannot be removed.
    pub respect_hardness: bool,
}

impl SculptOp for DigBrush {
    fn apply(&self, world: &mut TerrainWorld) -> SculptResult {
        let mut result = SculptResult::default();
        if !self.radius.is_finite()
            || !self.depth.is_finite()
            || self.radius <= 0.0
            || self.depth <= INTERVAL_EPSILON
        {
            return result;
        }

        let cell = world.cell_size();
        let cell_area = cell * cell;
        let (min_cx, max_cx, min_cz, max_cz) =
            column_bounds(world, self.center_x, self.center_z, self.radius);

        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let (wx, wz) = column_center(cx, cz, cell);
                let dist = ((wx - self.center_x).powi(2) + (wz - self.center_z).powi(2)).sqrt();
                let weight = self.falloff.evaluate(dist / self.radius);
                let raw_depth = self.depth * weight;
                if raw_depth <= INTERVAL_EPSILON {
                    continue;
                }

                let Some(top) = world.column(cx, cz).and_then(ColumnStack::top_height) else {
                    continue;
                };

                let removed = if self.respect_hardness {
                    dig_column_top_with_hardness(world, cx, cz, raw_depth)
                } else {
                    world.column_mut(cx, cz).carve_range(top - raw_depth, top)
                };

                if !removed.is_empty() {
                    result.record_excavated(&removed, cell_area);
                    result.columns_modified += 1;
                }
            }
        }
        result
    }
}

/// Smoothly levels terrain within a circular footprint toward `target_height`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlattenBrush {
    /// Center X coordinate in world space.
    pub center_x: f32,
    /// Center Z coordinate in world space.
    pub center_z: f32,
    /// Horizontal brush radius in world units.
    pub radius: f32,
    /// Desired surface elevation.
    pub target_height: f32,
    /// Blend strength in `(0.0, 1.0]` applied per stroke.
    pub strength: f32,
    /// Material used when filling areas below `target_height`.
    pub fill_material: MaterialId,
    /// Radial falloff profile.
    pub falloff: Falloff,
}

impl SculptOp for FlattenBrush {
    fn apply(&self, world: &mut TerrainWorld) -> SculptResult {
        let mut result = SculptResult::default();
        if !self.radius.is_finite()
            || !self.target_height.is_finite()
            || !self.strength.is_finite()
            || self.radius <= 0.0
            || self.strength <= 0.0
        {
            return result;
        }

        let cell = world.cell_size();
        let cell_area = cell * cell;
        let strength = self.strength.clamp(0.0, 1.0);
        let (min_cx, max_cx, min_cz, max_cz) =
            column_bounds(world, self.center_x, self.center_z, self.radius);

        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let (wx, wz) = column_center(cx, cz, cell);
                let dist = ((wx - self.center_x).powi(2) + (wz - self.center_z).powi(2)).sqrt();
                let weight = self.falloff.evaluate(dist / self.radius) * strength;
                if weight <= INTERVAL_EPSILON {
                    continue;
                }

                let Some(top) = world.column(cx, cz).and_then(ColumnStack::top_height) else {
                    continue;
                };
                let delta = (self.target_height - top) * weight;
                if delta > INTERVAL_EPSILON {
                    world
                        .column_mut(cx, cz)
                        .raise_top(delta, self.fill_material);
                    result.columns_modified += 1;
                } else if delta < -INTERVAL_EPSILON {
                    let removed = world.column_mut(cx, cz).carve_range(top + delta, top);
                    if !removed.is_empty() {
                        result.record_excavated(&removed, cell_area);
                        result.columns_modified += 1;
                    }
                }
            }
        }
        result
    }
}

/// Smooths top surface elevations within a circular footprint using a
/// 4-neighbor average filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothBrush {
    /// Center X coordinate in world space.
    pub center_x: f32,
    /// Center Z coordinate in world space.
    pub center_z: f32,
    /// Horizontal brush radius in world units.
    pub radius: f32,
    /// Smoothing blend factor in `(0.0, 1.0]`.
    pub strength: f32,
    /// Material used when raising low columns toward the local average.
    pub fill_material: MaterialId,
    /// Radial falloff profile.
    pub falloff: Falloff,
}

impl SculptOp for SmoothBrush {
    fn apply(&self, world: &mut TerrainWorld) -> SculptResult {
        let mut result = SculptResult::default();
        if !self.radius.is_finite()
            || !self.strength.is_finite()
            || self.radius <= 0.0
            || self.strength <= 0.0
        {
            return result;
        }

        let cell = world.cell_size();
        let cell_area = cell * cell;
        let strength = self.strength.clamp(0.0, 1.0);
        let (min_cx, max_cx, min_cz, max_cz) =
            column_bounds(world, self.center_x, self.center_z, self.radius);

        // Two-pass snapshot so neighbor reads are order-independent.
        let mut deltas: Vec<(i32, i32, f32, f32)> = Vec::new();
        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let (wx, wz) = column_center(cx, cz, cell);
                let dist = ((wx - self.center_x).powi(2) + (wz - self.center_z).powi(2)).sqrt();
                let weight = self.falloff.evaluate(dist / self.radius) * strength;
                if weight <= INTERVAL_EPSILON {
                    continue;
                }
                let Some(top) = world.column(cx, cz).and_then(ColumnStack::top_height) else {
                    continue;
                };

                let mut sum = top;
                let mut count = 1.0_f32;
                for (nx, nz) in [(cx - 1, cz), (cx + 1, cz), (cx, cz - 1), (cx, cz + 1)] {
                    if let Some(nh) = world.column(nx, nz).and_then(ColumnStack::top_height) {
                        sum += nh;
                        count += 1.0;
                    }
                }
                let avg = sum / count;
                let delta = (avg - top) * weight;
                if delta.abs() > INTERVAL_EPSILON {
                    deltas.push((cx, cz, top, delta));
                }
            }
        }

        for (cx, cz, top, delta) in deltas {
            if delta > 0.0 {
                world
                    .column_mut(cx, cz)
                    .raise_top(delta, self.fill_material);
                result.columns_modified += 1;
            } else {
                let removed = world.column_mut(cx, cz).carve_range(top + delta, top);
                if !removed.is_empty() {
                    result.record_excavated(&removed, cell_area);
                    result.columns_modified += 1;
                }
            }
        }
        result
    }
}

/// Deposits earth onto the surface or cave floor directly below `center.y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepositBrush {
    /// 3D world-space center of the deposit brush.
    pub center: Vec3,
    /// Horizontal radius of the deposit footprint.
    pub radius: f32,
    /// Maximum vertical thickness deposited at the center.
    pub thickness: f32,
    /// Material being deposited.
    pub material: MaterialId,
    /// Radial falloff profile.
    pub falloff: Falloff,
}

impl SculptOp for DepositBrush {
    fn apply(&self, world: &mut TerrainWorld) -> SculptResult {
        let mut result = SculptResult::default();
        if !self.center.is_finite()
            || !self.radius.is_finite()
            || !self.thickness.is_finite()
            || self.radius <= 0.0
            || self.thickness <= INTERVAL_EPSILON
        {
            return result;
        }

        let cell = world.cell_size();
        let (min_cx, max_cx, min_cz, max_cz) =
            column_bounds(world, self.center.x, self.center.z, self.radius);

        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let (wx, wz) = column_center(cx, cz, cell);
                let dist = ((wx - self.center.x).powi(2) + (wz - self.center.z).powi(2)).sqrt();
                let weight = self.falloff.evaluate(dist / self.radius);
                let add = self.thickness * weight;
                if add <= INTERVAL_EPSILON {
                    continue;
                }

                // Find the highest surface at or below center.y, or fall back to top/0.0.
                let base_y = world.column(cx, cz).map_or(0.0, |col| {
                    col.surface_heights()
                        .into_iter()
                        .rfind(|&h| h <= self.center.y + self.radius)
                        .or_else(|| col.top_height())
                        .unwrap_or(0.0)
                });
                world
                    .column_mut(cx, cz)
                    .insert_material(base_y, base_y + add, self.material);
                result.columns_modified += 1;
            }
        }
        result
    }
}

/// Carves a 3D spherical cavern or crater centered at `center`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarveSphere {
    /// World-space center of the carved sphere.
    pub center: Vec3,
    /// Sphere radius in world units.
    pub radius: f32,
    /// When `true`, skips indestructible materials (such as bedrock).
    pub respect_hardness: bool,
}

impl SculptOp for CarveSphere {
    fn apply(&self, world: &mut TerrainWorld) -> SculptResult {
        let mut result = SculptResult::default();
        if !self.center.is_finite() || !self.radius.is_finite() || self.radius <= INTERVAL_EPSILON {
            return result;
        }

        let cell = world.cell_size();
        let cell_area = cell * cell;
        let r2 = self.radius * self.radius;
        let (min_cx, max_cx, min_cz, max_cz) =
            column_bounds(world, self.center.x, self.center.z, self.radius);

        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let (wx, wz) = column_center(cx, cz, cell);
                let dx = wx - self.center.x;
                let dz = wz - self.center.z;
                let horiz2 = dx * dx + dz * dz;
                if horiz2 >= r2 {
                    continue;
                }
                let half_h = (r2 - horiz2).sqrt();
                let y_min = self.center.y - half_h;
                let y_max = self.center.y + half_h;

                let removed =
                    carve_column_range(world, cx, cz, y_min, y_max, self.respect_hardness);
                if !removed.is_empty() {
                    result.record_excavated(&removed, cell_area);
                    result.columns_modified += 1;
                }
            }
        }
        result
    }
}

/// Carves a 3D capsule (mine shaft or tunnel) along the line segment from
/// `start` to `end` with constant `radius`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarveCapsule {
    /// Start point of the tunnel axis in world space.
    pub start: Vec3,
    /// End point of the tunnel axis in world space.
    pub end: Vec3,
    /// Tunnel cross-sectional radius in world units.
    pub radius: f32,
    /// When `true`, skips indestructible materials (such as bedrock).
    pub respect_hardness: bool,
}

impl SculptOp for CarveCapsule {
    fn apply(&self, world: &mut TerrainWorld) -> SculptResult {
        let mut result = SculptResult::default();
        if !self.start.is_finite()
            || !self.end.is_finite()
            || !self.radius.is_finite()
            || self.radius <= INTERVAL_EPSILON
        {
            return result;
        }

        let cell = world.cell_size();
        let cell_area = cell * cell;
        let min_x = self.start.x.min(self.end.x) - self.radius;
        let max_x = self.start.x.max(self.end.x) + self.radius;
        let min_z = self.start.z.min(self.end.z) - self.radius;
        let max_z = self.start.z.max(self.end.z) + self.radius;

        let (min_cx, min_cz) = world.world_to_column(min_x, min_z);
        let (max_cx, max_cz) = world.world_to_column(max_x, max_z);

        let ab = self.end - self.start;
        let ab_horiz_len2 = ab.x * ab.x + ab.z * ab.z;
        let r2 = self.radius * self.radius;

        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                let (wx, wz) = column_center(cx, cz, cell);

                // Find the closest point along the horizontal projection of segment AB,
                // then compute the vertical span of the capsule at (wx, wz).
                let Some((y_min, y_max)) =
                    capsule_vertical_span(self.start, self.end, ab, ab_horiz_len2, r2, wx, wz)
                else {
                    continue;
                };

                let removed =
                    carve_column_range(world, cx, cz, y_min, y_max, self.respect_hardness);
                if !removed.is_empty() {
                    result.record_excavated(&removed, cell_area);
                    result.columns_modified += 1;
                }
            }
        }
        result
    }
}

/// Computes the vertical `[y_min, y_max]` intersection of a vertical line at
/// `(wx, wz)` with the capsule `(start, end, radius)`.
fn capsule_vertical_span(
    start: Vec3,
    end: Vec3,
    ab: Vec3,
    ab_horiz_len2: f32,
    r2: f32,
    wx: f32,
    wz: f32,
) -> Option<(f32, f32)> {
    // Degenerate or vertical segment: envelope is the union of endpoint spheres
    // and cylinder along the vertical axis.
    if ab_horiz_len2 <= 1e-8 {
        let dx = wx - start.x;
        let dz = wz - start.z;
        let d2 = dx * dx + dz * dz;
        if d2 >= r2 {
            return None;
        }
        let half_h = (r2 - d2).sqrt();
        let low = start.y.min(end.y) - half_h;
        let high = start.y.max(end.y) + half_h;
        return Some((low, high));
    }

    // Solve quadratic for the parameter t in [0, 1] where horizontal distance
    // squared from (wx, wz) to P(t) = start + t * ab is <= r^2.
    let ap_x = wx - start.x;
    let ap_z = wz - start.z;
    let t_closest = ((ap_x * ab.x + ap_z * ab.z) / ab_horiz_len2).clamp(0.0, 1.0);
    let cx = start.x + t_closest * ab.x;
    let cz = start.z + t_closest * ab.z;
    let min_d2 = (wx - cx).powi(2) + (wz - cz).powi(2);
    if min_d2 >= r2 {
        return None;
    }

    // Range of t where horizontal distance <= radius.
    let dt = ((r2 - min_d2) / ab_horiz_len2).sqrt();
    let t0 = (t_closest - dt).max(0.0);
    let t1 = (t_closest + dt).min(1.0);

    // Sample the vertical envelope across [t0, t1] (exact for endpoints and peak).
    let mut y_min = f32::INFINITY;
    let mut y_max = f32::NEG_INFINITY;
    for t in [t0, t_closest.clamp(t0, t1), t1] {
        let px = start.x + t * ab.x;
        let py = start.y + t * ab.y;
        let pz = start.z + t * ab.z;
        let d2 = (wx - px).powi(2) + (wz - pz).powi(2);
        if d2 < r2 {
            let half_h = (r2 - d2).sqrt();
            y_min = y_min.min(py - half_h);
            y_max = y_max.max(py + half_h);
        }
    }

    if y_max - y_min > INTERVAL_EPSILON {
        Some((y_min, y_max))
    } else {
        None
    }
}

/// Digs downward from the top of column `(cx, cz)` using `energy` budget,
/// consuming more energy per unit depth in harder strata and stopping at
/// indestructible materials.
fn dig_column_top_with_hardness(
    world: &mut TerrainWorld,
    cx: i32,
    cz: i32,
    mut energy: f32,
) -> Vec<RemovedSlice> {
    let mut total_removed = Vec::new();

    while energy > INTERVAL_EPSILON {
        let Some(top_iv) = world
            .column(cx, cz)
            .and_then(|c| c.intervals().last().copied())
        else {
            break;
        };

        let hardness = world
            .materials()
            .get(top_iv.material)
            .map_or(0.0, |m| m.hardness);
        let eff = dig_efficiency(hardness);
        if eff <= 0.0 {
            // Indestructible material (e.g., bedrock) stops excavation.
            break;
        }

        let max_removable = energy * eff;
        let cut = max_removable.min(top_iv.thickness());
        if cut <= INTERVAL_EPSILON {
            break;
        }

        let removed = world
            .column_mut(cx, cz)
            .carve_range(top_iv.y_max - cut, top_iv.y_max);
        for slice in removed {
            if let Some(existing) = total_removed
                .iter_mut()
                .find(|r: &&mut RemovedSlice| r.material == slice.material)
            {
                existing.thickness += slice.thickness;
            } else {
                total_removed.push(slice);
            }
        }
        energy -= cut / eff;
    }

    total_removed
}

/// Carves `[y_min, y_max]` from column `(cx, cz)`, preserving any indestructible
/// intervals when `respect_hardness` is `true`.
fn carve_column_range(
    world: &mut TerrainWorld,
    cx: i32,
    cz: i32,
    y_min: f32,
    y_max: f32,
    respect_hardness: bool,
) -> Vec<RemovedSlice> {
    if !respect_hardness {
        return world.column_mut(cx, cz).carve_range(y_min, y_max);
    }

    // Collect only destructible sub-ranges intersecting [y_min, y_max].
    let ranges: Vec<(f32, f32)> = match world.column(cx, cz) {
        None => return Vec::new(),
        Some(col) => col
            .intervals()
            .iter()
            .filter_map(|iv| {
                let lo = iv.y_min.max(y_min);
                let hi = iv.y_max.min(y_max);
                if hi - lo <= INTERVAL_EPSILON {
                    return None;
                }
                let indestructible = world
                    .materials()
                    .get(iv.material)
                    .is_some_and(MaterialProperties::is_indestructible);
                if indestructible { None } else { Some((lo, hi)) }
            })
            .collect(),
    };

    let mut total = Vec::new();
    for (lo, hi) in ranges {
        let removed = world.column_mut(cx, cz).carve_range(lo, hi);
        for slice in removed {
            if let Some(existing) = total
                .iter_mut()
                .find(|r: &&mut RemovedSlice| r.material == slice.material)
            {
                existing.thickness += slice.thickness;
            } else {
                total.push(slice);
            }
        }
    }
    total
}

fn column_bounds(world: &TerrainWorld, cx: f32, cz: f32, radius: f32) -> (i32, i32, i32, i32) {
    let (min_x, min_z) = world.world_to_column(cx - radius, cz - radius);
    let (max_x, max_z) = world.world_to_column(cx + radius, cz + radius);
    (min_x, max_x, min_z, max_z)
}

#[allow(clippy::cast_precision_loss)]
fn column_center(cx: i32, cz: i32, cell_size: f32) -> (f32, f32) {
    ((cx as f32 + 0.5) * cell_size, (cz as f32 + 0.5) * cell_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::presets;

    fn make_layered_world(size: i32) -> TerrainWorld {
        let mut world = TerrainWorld::default();
        for z in 0..size {
            for x in 0..size {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 2.0, presets::BEDROCK);
                col.insert_material(2.0, 12.0, presets::GRANITE);
                col.insert_material(12.0, 15.0, presets::TOPSOIL);
            }
        }
        let _ = world.take_dirty_chunks();
        world
    }

    #[test]
    fn raise_brush_builds_smooth_hill() {
        let mut world = make_layered_world(16);
        let brush = RaiseBrush {
            center_x: 8.5,
            center_z: 8.5,
            radius: 4.0,
            strength: 6.0,
            material: presets::TOPSOIL,
            falloff: Falloff::Smooth,
        };
        let res = world.apply_sculpt(&brush);
        assert!(res.columns_modified > 0);

        let center_h = world.column(8, 8).unwrap().top_height().unwrap();
        let edge_h = world.column(11, 8).unwrap().top_height().unwrap();
        let outside_h = world.column(14, 8).unwrap().top_height().unwrap();

        assert!(center_h > edge_h);
        assert!(edge_h > outside_h);
        assert!((center_h - 21.0).abs() < 1e-3);
        assert!((outside_h - 15.0).abs() < 1e-3);
    }

    #[test]
    fn dig_brush_respects_hardness_and_stops_at_bedrock() {
        let mut soft_world = TerrainWorld::default();
        let mut hard_world = TerrainWorld::default();

        for z in 0..8 {
            for x in 0..8 {
                let sc = soft_world.column_mut(x, z);
                sc.insert_material(0.0, 2.0, presets::BEDROCK);
                sc.insert_material(2.0, 12.0, presets::SAND);

                let hc = hard_world.column_mut(x, z);
                hc.insert_material(0.0, 2.0, presets::BEDROCK);
                hc.insert_material(2.0, 12.0, presets::GRANITE);
            }
        }

        let dig = DigBrush {
            center_x: 4.5,
            center_z: 4.5,
            radius: 2.0,
            depth: 6.0,
            falloff: Falloff::Sharp,
            respect_hardness: true,
        };

        let soft_res = soft_world.apply_sculpt(&dig);
        let hard_res = hard_world.apply_sculpt(&dig);

        // Sand digs significantly deeper than granite for the same brush stroke.
        assert!(soft_res.total_excavated_volume() > hard_res.total_excavated_volume() * 2.0);

        // Deep excavation stops cleanly at bedrock (y = 2.0).
        let deep_dig = DigBrush {
            depth: 100.0,
            ..dig
        };
        let _ = soft_world.apply_sculpt(&deep_dig);
        let top = soft_world.column(4, 4).unwrap().top_height().unwrap();
        assert!((top - 2.0).abs() < 1e-3);
        assert_eq!(
            soft_world.column(4, 4).unwrap().query_at_y(1.0),
            Some(presets::BEDROCK)
        );
    }

    #[test]
    fn carve_sphere_creates_underground_cave_with_ceiling() {
        let mut world = make_layered_world(16);
        let cave = CarveSphere {
            center: Vec3::new(8.5, 7.0, 8.5),
            radius: 2.5,
            respect_hardness: true,
        };
        let res = world.apply_sculpt(&cave);
        assert!(res.total_excavated_volume() > 0.0);

        let col = world.column(8, 8).unwrap();
        assert_eq!(col.query_at_y(7.0), None); // Inside cave
        assert_eq!(col.query_at_y(3.0), Some(presets::GRANITE)); // Cave floor
        assert_eq!(col.query_at_y(11.0), Some(presets::GRANITE)); // Cave ceiling
        assert_eq!(col.query_at_y(14.0), Some(presets::TOPSOIL)); // Intact surface
        assert_eq!(col.air_gaps().len(), 1);
    }

    #[test]
    fn carve_capsule_mines_sloped_tunnel() {
        let mut world = make_layered_world(16);
        let tunnel = CarveCapsule {
            start: Vec3::new(2.5, 14.0, 8.5),
            end: Vec3::new(12.5, 6.0, 8.5),
            radius: 1.5,
            respect_hardness: true,
        };
        let res = world.apply_sculpt(&tunnel);
        assert!(res.columns_modified >= 10);
        assert!(res.total_excavated_volume() > 0.0);

        // Entrance near surface is open; midpoint and deep end are underground air gaps.
        assert!(!world.is_solid_at(2.5, 14.0, 8.5));
        assert!(!world.is_solid_at(7.5, 10.0, 8.5));
        assert!(world.is_solid_at(7.5, 14.0, 8.5)); // Ceiling intact above mid-tunnel
        assert!(!world.is_solid_at(12.5, 6.0, 8.5));
        assert!(world.is_solid_at(12.5, 14.0, 8.5)); // Ceiling intact above deep end
    }

    #[test]
    fn flatten_and_smooth_brushes_level_terrain() {
        let mut world = make_layered_world(12);
        // Create a sharp spike at (6, 6).
        world.column_mut(6, 6).raise_top(8.0, presets::TOPSOIL);
        assert!((world.column(6, 6).unwrap().top_height().unwrap() - 23.0).abs() < 1e-3);

        let smooth = SmoothBrush {
            center_x: 6.5,
            center_z: 6.5,
            radius: 2.0,
            strength: 1.0,
            fill_material: presets::TOPSOIL,
            falloff: Falloff::Sharp,
        };
        let _ = world.apply_sculpt(&smooth);
        let after_smooth = world.column(6, 6).unwrap().top_height().unwrap();
        assert!(after_smooth < 23.0);

        let flatten = FlattenBrush {
            center_x: 6.5,
            center_z: 6.5,
            radius: 2.0,
            target_height: 15.0,
            strength: 1.0,
            fill_material: presets::TOPSOIL,
            falloff: Falloff::Sharp,
        };
        let _ = world.apply_sculpt(&flatten);
        let after_flatten = world.column(6, 6).unwrap().top_height().unwrap();
        assert!((after_flatten - 15.0).abs() < 1e-3);
    }

    #[test]
    fn deposit_brush_adds_earth_inside_cave_floor() {
        let mut world = make_layered_world(12);
        let _ = world.apply_sculpt(&CarveSphere {
            center: Vec3::new(6.5, 7.0, 6.5),
            radius: 2.5,
            respect_hardness: true,
        });
        let floor_before = world.column(6, 6).unwrap().air_gaps()[0].0;

        let deposit = DepositBrush {
            center: Vec3::new(6.5, 6.0, 6.5),
            radius: 1.5,
            thickness: 1.0,
            material: presets::SAND,
            falloff: Falloff::Sharp,
        };
        let res = world.apply_sculpt(&deposit);
        assert!(res.columns_modified > 0);

        let floor_after = world.column(6, 6).unwrap().air_gaps()[0].0;
        assert!((floor_after - (floor_before + 1.0)).abs() < 1e-3);
        assert_eq!(
            world.column(6, 6).unwrap().query_at_y(floor_before + 0.5),
            Some(presets::SAND)
        );
    }
}
