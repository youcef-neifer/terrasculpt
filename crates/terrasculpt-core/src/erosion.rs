//! Flux-driven hydraulic erosion and weathered sediment transport.
//!
//! Couples [`WaterField`]'s shallow-water pipe fluxes and velocities with
//! [`MaterialProperties`]'s per-stratum erodibility, dissolution/deposition
//! rates, and weathered sediment mapping ([`MaterialRegistry::sediment_for`]).
//!
//! Each step:
//! 1. Computes local surface slope and flow speed from `WaterField`.
//! 2. Computes sediment transport capacity `C = K_c * max(sin(alpha), min_slope) * |v| * depth_factor`.
//! 3. Erodes the top terrain stratum when `C > suspended`, respecting
//!    per-material erodibility, moisture weakening, and indestructible bedrock.
//! 4. Deposits excess suspended sediment onto the top surface when `suspended > C`,
//!    using the weathered sediment material (e.g. granite/limestone -> sand).
//! 5. Transports suspended sediment downstream along `WaterField`'s 4-way pipe
//!    fluxes using a strictly mass-conserving upwind scheme.

use crate::column::INTERVAL_EPSILON;
use crate::material::{MaterialId, presets};
use crate::mechanics::MoistureField;
use crate::water::WaterField;
use crate::world::TerrainWorld;

/// Configuration parameters for flux-driven hydraulic erosion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydraulicErosionConfig {
    /// Sediment transport capacity multiplier `K_c` (default `0.45`).
    pub sediment_capacity: f32,
    /// Minimum effective slope `sin(alpha)` so flat fast currents still carry
    /// sediment (default `0.02`).
    pub min_slope: f32,
    /// Water depth (in world units) at which transport capacity reaches full
    /// strength (default `0.25`).
    pub depth_scale: f32,
    /// Maximum vertical terrain thickness eroded from a single column in one
    /// step (default `0.25`).
    pub max_erosion_per_step: f32,
    /// Maximum fraction of a cell's suspended sediment that may advect out in a
    /// single step, clamped to `[0.0, 1.0]` (default `0.95`).
    pub max_transport_fraction: f32,
    /// When `true`, sample live surface wetness from [`WaterField`] via
    /// [`MoistureField`] to scale erodibility (default `true`).
    pub use_moisture: bool,
}

impl Default for HydraulicErosionConfig {
    fn default() -> Self {
        Self {
            sediment_capacity: 0.45,
            min_slope: 0.02,
            depth_scale: 0.25,
            max_erosion_per_step: 0.25,
            max_transport_fraction: 0.95,
            use_moisture: true,
        }
    }
}

/// Summary statistics returned by [`HydraulicErosionField::step`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HydraulicErosionReport {
    /// Total solid terrain volume eroded into suspension during this step.
    pub eroded_volume: f32,
    /// Total sediment volume deposited back onto the terrain during this step.
    pub deposited_volume: f32,
    /// Total suspended sediment volume remaining in the water column after the step.
    pub suspended_volume: f32,
    /// Total suspended sediment volume drained across open grid boundaries.
    pub drained_sediment_volume: f32,
    /// Number of columns whose terrain intervals were modified during this step.
    pub modified_columns: usize,
}

/// Per-column suspended sediment grid aligned with a [`WaterField`].
#[derive(Debug, Clone)]
pub struct HydraulicErosionField {
    origin_x: i32,
    origin_z: i32,
    width: usize,
    length: usize,
    cell_size: f32,
    /// Suspended sediment thickness (in vertical world units) per column.
    suspended: Vec<f32>,
    /// Dominant weathered material of the suspended load in each column.
    sediment_material: Vec<MaterialId>,
    /// Reusable scratch buffer for upwind sediment advection.
    next_suspended: Vec<f32>,
    /// Reusable scratch buffer for advected dominant material tracking.
    next_material: Vec<MaterialId>,
    /// Reusable scratch buffer for largest material inflow weight per cell.
    next_weight: Vec<f32>,
    /// Cached terrain top elevations for slope computation.
    heights: Vec<f32>,
}

impl HydraulicErosionField {
    /// Creates an empty [`HydraulicErosionField`] aligned to `water`'s bounds.
    #[must_use]
    pub fn aligned_to(water: &WaterField) -> Self {
        let (origin_x, origin_z) = water.origin();
        let (width, length) = water.dims();
        let count = width.saturating_mul(length);
        Self {
            origin_x,
            origin_z,
            width,
            length,
            cell_size: water.cell_size(),
            suspended: vec![0.0; count],
            sediment_material: vec![presets::SAND; count],
            next_suspended: vec![0.0; count],
            next_material: vec![presets::SAND; count],
            next_weight: vec![0.0; count],
            heights: vec![f32::NAN; count],
        }
    }

    /// Returns the grid dimensions `(width_x, length_z)`.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        (self.width, self.length)
    }

    /// Returns the suspended sediment thickness at column `(cx, cz)`, or `0.0` if
    /// out of bounds.
    #[must_use]
    pub fn suspended_at(&self, cx: i32, cz: i32) -> f32 {
        self.index_of(cx, cz).map_or(0.0, |idx| self.suspended[idx])
    }

    /// Returns the dominant suspended sediment [`MaterialId`] at `(cx, cz)`.
    #[must_use]
    pub fn sediment_material_at(&self, cx: i32, cz: i32) -> MaterialId {
        self.index_of(cx, cz)
            .map_or(presets::SAND, |idx| self.sediment_material[idx])
    }

    /// Returns the total suspended sediment volume across the grid.
    #[must_use]
    pub fn total_suspended_volume(&self) -> f32 {
        let area = self.cell_size * self.cell_size;
        let sum: f32 = self.suspended.iter().copied().sum();
        sum * area
    }

    /// Clears all suspended sediment back to zero.
    pub fn clear(&mut self) {
        self.suspended.fill(0.0);
        self.sediment_material.fill(presets::SAND);
    }

    /// Advances hydraulic erosion, deposition, and flux-driven sediment
    /// transport by `dt` seconds.
    ///
    /// Typically called immediately after [`WaterField::step`] so fluxes and
    /// velocities reflect the latest surface flow.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn step(
        &mut self,
        world: &mut TerrainWorld,
        water: &WaterField,
        dt: f32,
        config: HydraulicErosionConfig,
    ) -> HydraulicErosionReport {
        let mut report = HydraulicErosionReport::default();
        if self.width == 0 || self.length == 0 || !dt.is_finite() || dt <= 0.0 {
            report.suspended_volume = self.total_suspended_volume();
            return report;
        }

        self.sync_heights(world);
        self.apply_erosion_and_deposition(world, water, dt, config, &mut report);
        self.advect_sediment(water, dt, config, &mut report);
        report.suspended_volume = self.total_suspended_volume();
        report
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn sync_heights(&mut self, world: &TerrainWorld) {
        for lz in 0..self.length {
            let cz = self.origin_z + lz as i32;
            let row = lz * self.width;
            for lx in 0..self.width {
                let cx = self.origin_x + lx as i32;
                let h = world
                    .column(cx, cz)
                    .and_then(|col| col.intervals().last())
                    .map_or(f32::NAN, |iv| iv.y_max);
                self.heights[row + lx] = h;
            }
        }
    }

    fn local_sin_slope(&self, lx: usize, lz: usize, h_center: f32) -> f32 {
        let row = lz * self.width;
        let h_left = if lx > 0 && self.heights[row + lx - 1].is_finite() {
            self.heights[row + lx - 1]
        } else {
            h_center
        };
        let h_right = if lx + 1 < self.width && self.heights[row + lx + 1].is_finite() {
            self.heights[row + lx + 1]
        } else {
            h_center
        };
        let h_back = if lz > 0 && self.heights[(lz - 1) * self.width + lx].is_finite() {
            self.heights[(lz - 1) * self.width + lx]
        } else {
            h_center
        };
        let h_front =
            if lz + 1 < self.length && self.heights[(lz + 1) * self.width + lx].is_finite() {
                self.heights[(lz + 1) * self.width + lx]
            } else {
                h_center
            };

        let dx_span = if lx > 0 && lx + 1 < self.width {
            2.0 * self.cell_size
        } else {
            self.cell_size
        };
        let dz_span = if lz > 0 && lz + 1 < self.length {
            2.0 * self.cell_size
        } else {
            self.cell_size
        };

        let dhdx = (h_right - h_left) / dx_span;
        let dhdz = (h_front - h_back) / dz_span;
        let grad_sq = dhdx * dhdx + dhdz * dhdz;
        (grad_sq / (grad_sq + 1.0)).sqrt()
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss
    )]
    fn apply_erosion_and_deposition(
        &mut self,
        world: &mut TerrainWorld,
        water: &WaterField,
        dt: f32,
        config: HydraulicErosionConfig,
        report: &mut HydraulicErosionReport,
    ) {
        let cap_k = config.sediment_capacity.max(0.0);
        let min_slope = config.min_slope.clamp(0.0, 1.0);
        let depth_scale = config.depth_scale.max(1e-4);
        let max_erode = config.max_erosion_per_step.max(0.0);
        let dt_scale = dt.clamp(0.0, 1.0);
        let cell_area = self.cell_size * self.cell_size;

        for lz in 0..self.length {
            let cz = self.origin_z + lz as i32;
            let row = lz * self.width;
            for lx in 0..self.width {
                let cx = self.origin_x + lx as i32;
                let idx = row + lx;
                let h = self.heights[idx];
                if !h.is_finite() {
                    continue;
                }

                let depth = water.depth_at(cx, cz);
                let vel = water.velocity_at(cx, cz);
                let speed = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
                let sin_alpha = self.local_sin_slope(lx, lz, h).max(min_slope);
                let depth_factor = (depth / depth_scale).clamp(0.0, 1.0);
                let capacity = cap_k * sin_alpha * speed * depth_factor;

                let sed = self.suspended[idx];
                if capacity > sed && depth > 1e-6 && max_erode > INTERVAL_EPSILON {
                    let Some(top_iv) = world
                        .column(cx, cz)
                        .and_then(|col| col.intervals().last().copied())
                    else {
                        continue;
                    };
                    let moisture = if config.use_moisture {
                        let wx = (cx as f32 + 0.5) * self.cell_size;
                        let wz = (cz as f32 + 0.5) * self.cell_size;
                        water.sample(wx, top_iv.y_max, wz)
                    } else {
                        0.0
                    };
                    let Some((eff_erod, dissolution, weathered)) =
                        world.materials().get(top_iv.material).and_then(|props| {
                            if props.is_indestructible() {
                                None
                            } else {
                                Some((
                                    props.effective_erodibility(moisture),
                                    props.dissolution_rate,
                                    world.materials().sediment_for(top_iv.material),
                                ))
                            }
                        })
                    else {
                        continue;
                    };
                    if eff_erod <= 0.0 || dissolution <= 0.0 {
                        continue;
                    }

                    let raw_erode = (capacity - sed) * eff_erod * dissolution * dt_scale;
                    let erode_depth = raw_erode.min(max_erode).min(top_iv.thickness());
                    if erode_depth > INTERVAL_EPSILON {
                        let col = world.column_mut(cx, cz);
                        let _ = col.carve_range(top_iv.y_max - erode_depth, top_iv.y_max);
                        if sed <= INTERVAL_EPSILON || erode_depth >= sed {
                            self.sediment_material[idx] = weathered;
                        }
                        self.suspended[idx] = sed + erode_depth;
                        report.eroded_volume += erode_depth * cell_area;
                        report.modified_columns += 1;
                    }
                } else if sed > capacity && sed > INTERVAL_EPSILON {
                    let sed_mat = self.sediment_material[idx];
                    let dep_rate = world
                        .materials()
                        .get(sed_mat)
                        .map_or(0.5, |p| p.deposition_rate);
                    if dep_rate <= 0.0 {
                        continue;
                    }
                    let deposit_depth = ((sed - capacity) * dep_rate * dt_scale).min(sed);
                    if deposit_depth > INTERVAL_EPSILON {
                        let col = world.column_mut(cx, cz);
                        col.insert_material(h, h + deposit_depth, sed_mat);
                        self.suspended[idx] = (sed - deposit_depth).max(0.0);
                        report.deposited_volume += deposit_depth * cell_area;
                        report.modified_columns += 1;
                    }
                }
            }
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn advect_sediment(
        &mut self,
        water: &WaterField,
        dt: f32,
        config: HydraulicErosionConfig,
        report: &mut HydraulicErosionReport,
    ) {
        let max_frac = config.max_transport_fraction.clamp(0.0, 1.0);
        let cell_area = self.cell_size * self.cell_size;

        self.next_suspended.fill(0.0);
        self.next_weight.fill(0.0);
        self.next_material.copy_from_slice(&self.sediment_material);

        for lz in 0..self.length {
            let cz = self.origin_z + lz as i32;
            let row = lz * self.width;
            for lx in 0..self.width {
                let cx = self.origin_x + lx as i32;
                let idx = row + lx;
                let sed = self.suspended[idx];
                if sed <= 0.0 {
                    continue;
                }
                let mat = self.sediment_material[idx];

                let flux = water.flux_at(cx, cz);
                let total_flux = flux[0] + flux[1] + flux[2] + flux[3];
                let depth = water.depth_at(cx, cz);

                if total_flux <= 1e-8 || depth <= 1e-6 || max_frac <= 0.0 {
                    self.accumulate_sediment(idx, sed, mat);
                    continue;
                }

                let out_vol = total_flux * dt;
                let cell_water_vol = depth * cell_area;
                let out_frac = (out_vol / (cell_water_vol + out_vol)).clamp(0.0, max_frac);
                let moved = sed * out_frac;
                let stay = sed - moved;

                if stay > 0.0 {
                    self.accumulate_sediment(idx, stay, mat);
                }

                let neighbors: [(f32, Option<usize>); 4] = [
                    (flux[0], lx.checked_sub(1).map(|nx| row + nx)),
                    (
                        flux[1],
                        if lx + 1 < self.width {
                            Some(row + lx + 1)
                        } else {
                            None
                        },
                    ),
                    (flux[2], lz.checked_sub(1).map(|nz| nz * self.width + lx)),
                    (
                        flux[3],
                        if lz + 1 < self.length {
                            Some((lz + 1) * self.width + lx)
                        } else {
                            None
                        },
                    ),
                ];

                for (f_dir, target) in neighbors {
                    if f_dir <= 0.0 {
                        continue;
                    }
                    let share = moved * (f_dir / total_flux);
                    if let Some(n_idx) = target {
                        self.accumulate_sediment(n_idx, share, mat);
                    } else {
                        report.drained_sediment_volume += share * cell_area;
                    }
                }
            }
        }

        std::mem::swap(&mut self.suspended, &mut self.next_suspended);
        std::mem::swap(&mut self.sediment_material, &mut self.next_material);
    }

    #[inline]
    fn accumulate_sediment(&mut self, idx: usize, amount: f32, mat: MaterialId) {
        self.next_suspended[idx] += amount;
        if amount > self.next_weight[idx] {
            self.next_weight[idx] = amount;
            self.next_material[idx] = mat;
        }
    }

    #[inline]
    #[allow(clippy::cast_sign_loss)]
    fn index_of(&self, cx: i32, cz: i32) -> Option<usize> {
        let lx = cx.checked_sub(self.origin_x)?;
        let lz = cz.checked_sub(self.origin_z)?;
        if lx < 0 || lz < 0 {
            return None;
        }
        let lx_u = lx as usize;
        let lz_u = lz as usize;
        if lx_u >= self.width || lz_u >= self.length {
            return None;
        }
        Some(lz_u * self.width + lx_u)
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use crate::water::WaterSimConfig;

    fn solid_volume(world: &TerrainWorld, width: i32, length: i32) -> f32 {
        let area = world.cell_size() * world.cell_size();
        let mut total = 0.0_f32;
        for z in 0..length {
            for x in 0..width {
                if let Some(col) = world.column(x, z) {
                    for iv in col.intervals() {
                        total += iv.thickness() * area;
                    }
                }
            }
        }
        total
    }

    #[test]
    fn runoff_carves_sandy_slope_deposits_in_basin_and_conserves_mass() {
        let mut world =
            TerrainWorld::new(1.0, crate::material::MaterialRegistry::with_earth_presets());

        // Build a 16x16 sloped ramp draining into a flat basin at x >= 11.
        for z in 0..16 {
            for x in 0..16 {
                let h = if x < 11 { 12.0 - (x as f32) * 0.7 } else { 4.5 };
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 2.0, presets::BEDROCK);
                col.insert_material(2.0, h, presets::SAND);
            }
        }

        let initial_solid = solid_volume(&world, 16, 16);
        let initial_slope_h = world
            .column(5, 8)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;
        let initial_basin_h = world
            .column(13, 8)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;

        let mut water = WaterField::from_world_chunks(&world);
        let mut erosion = HydraulicErosionField::aligned_to(&water);
        let wcfg = WaterSimConfig {
            open_boundaries: false,
            ..WaterSimConfig::default()
        };
        let ecfg = HydraulicErosionConfig {
            sediment_capacity: 0.8,
            ..HydraulicErosionConfig::default()
        };

        let mut total_eroded = 0.0_f32;
        let mut total_deposited = 0.0_f32;
        for step in 0..45 {
            if step < 20 {
                water.add_spring(&world, 2.5, 8.5, 1.5, 0.45, 0.1);
            }
            let _ = water.step(&world, 0.1, wcfg);
            let rep = erosion.step(&mut world, &water, 0.1, ecfg);
            total_eroded += rep.eroded_volume;
            total_deposited += rep.deposited_volume;
        }

        let final_solid = solid_volume(&world, 16, 16);
        let final_suspended = erosion.total_suspended_volume();
        let final_slope_h = world
            .column(5, 8)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;
        let final_basin_h = world
            .column(13, 8)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;

        assert!(total_eroded > 0.1, "runoff should erode sandy slope");
        assert!(total_deposited > 0.01, "sediment should deposit in basin");
        assert!(
            final_slope_h < initial_slope_h,
            "slope elevation should decrease from channel carving"
        );
        assert!(
            final_basin_h > initial_basin_h,
            "basin elevation should rise from alluvial deposition"
        );
        assert!(
            ((final_solid + final_suspended) - initial_solid).abs() < 1e-2,
            "solid + suspended mass must be conserved (initial={initial_solid}, final={})",
            final_solid + final_suspended
        );
    }

    #[test]
    fn differential_erosion_spares_bedrock_and_weathers_limestone_to_sand() {
        let mut world =
            TerrainWorld::new(1.0, crate::material::MaterialRegistry::with_earth_presets());

        // Two parallel ramps: z in 2..6 is SAND, z in 10..14 is LIMESTONE, plus
        // a BEDROCK barrier at x == 4.
        for z in 0..16 {
            for x in 0..16 {
                let h = if x < 11 { 12.0 - (x as f32) * 0.7 } else { 4.5 };
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 2.0, presets::BEDROCK);
                if x == 4 {
                    col.insert_material(2.0, h, presets::BEDROCK);
                } else if z < 8 {
                    col.insert_material(2.0, h, presets::SAND);
                } else {
                    col.insert_material(2.0, h, presets::LIMESTONE);
                }
            }
        }

        let bedrock_h0 = world
            .column(4, 4)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;
        let sand_h0 = world
            .column(6, 4)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;
        let limestone_h0 = world
            .column(6, 12)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;

        let mut water = WaterField::from_world_chunks(&world);
        let mut erosion = HydraulicErosionField::aligned_to(&water);
        let wcfg = WaterSimConfig::default();
        let ecfg = HydraulicErosionConfig {
            sediment_capacity: 1.0,
            ..HydraulicErosionConfig::default()
        };

        for step in 0..40 {
            if step < 18 {
                water.add_spring(&world, 2.5, 4.5, 1.5, 0.5, 0.1);
                water.add_spring(&world, 2.5, 12.5, 1.5, 0.5, 0.1);
            }
            let _ = water.step(&world, 0.1, wcfg);
            let _ = erosion.step(&mut world, &water, 0.1, ecfg);
        }

        let bedrock_iv1 = world.column(4, 4).unwrap().intervals()[0];
        let sand_h1 = world
            .column(6, 4)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;
        let limestone_h1 = world
            .column(6, 12)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .y_max;

        let sand_loss = sand_h0 - sand_h1;
        let limestone_loss = limestone_h0 - limestone_h1;

        assert_eq!(bedrock_iv1.material, presets::BEDROCK);
        assert!(
            (bedrock_iv1.y_max - bedrock_h0).abs() < f32::EPSILON,
            "bedrock stratum must never be eroded (before={bedrock_h0}, after={})",
            bedrock_iv1.y_max
        );
        assert!(
            sand_loss > limestone_loss * 2.0,
            "sand ({sand_loss}) should erode much faster than limestone ({limestone_loss})"
        );

        // Limestone eroded on z=12 should weather and deposit downstream as SAND.
        let basin_top = world
            .column(12, 12)
            .unwrap()
            .intervals()
            .last()
            .unwrap()
            .material;
        assert_eq!(
            basin_top,
            presets::SAND,
            "weathered limestone should deposit as alluvial SAND"
        );
    }
}
