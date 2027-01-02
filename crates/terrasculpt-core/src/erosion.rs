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
use crate::mechanics::{
    CollapseConfig, MechanicsReport, MoistureField, NoopMechanicsHook, SlumpConfig,
    step_mechanics_with_moisture,
};
use crate::water::WaterField;
use crate::world::{ChunkCoord, TerrainWorld};

/// Context passed to an [`ErosionTransportModel`] when computing local sediment
/// transport capacity for a wet column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErosionTransportContext<'a> {
    /// Local water depth in meters.
    pub depth: f32,
    /// Local horizontal flow speed `|v|` in m/s.
    pub speed: f32,
    /// Effective local surface slope `max(sin(alpha), min_slope)`.
    pub sin_slope: f32,
    /// Physical properties of the exposed top stratum, if present.
    pub material: Option<&'a crate::material::MaterialProperties>,
    /// Active [`HydraulicErosionConfig`].
    pub config: HydraulicErosionConfig,
}

/// Pluggable hydraulic sediment transport capacity formula for [`HydraulicErosionField`].
pub trait ErosionTransportModel {
    /// Returns the local equilibrium sediment transport capacity (vertical world units).
    fn transport_capacity(&self, ctx: ErosionTransportContext<'_>) -> f32;
}

/// Default fast stream-power sediment transport capacity model:
/// `C = K_c * sin_slope * speed * clamp(depth / depth_scale, 0, 1)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamPowerCapacityModel;

impl ErosionTransportModel for StreamPowerCapacityModel {
    #[inline]
    fn transport_capacity(&self, ctx: ErosionTransportContext<'_>) -> f32 {
        let cap_k = ctx.config.sediment_capacity.max(0.0);
        let depth_scale = ctx.config.depth_scale.max(1e-4);
        let depth_factor = (ctx.depth / depth_scale).clamp(0.0, 1.0);
        (cap_k * ctx.sin_slope * ctx.speed * depth_factor).max(0.0)
    }
}

/// Shields critical bed-shear-stress sediment transport model.
///
/// Computes bed shear stress `tau_b = rho_w * g * depth * sin_slope` and compares
/// it against a material-dependent critical shear threshold `tau_c` scaled by
/// material hardness and cohesion. Returns `0.0` when `tau_b <= tau_c`,
/// preventing gentle runoff from unrealistically eroding hard rock strata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShieldsShearTransportModel {
    /// Water density in kg/m³ (default `1000.0`).
    pub water_density: f32,
    /// Gravitational acceleration in m/s² (default `9.81`).
    pub gravity: f32,
    /// Base critical shear stress in Pascals for loose sand (default `2.0` Pa).
    pub base_critical_shear_pa: f32,
    /// Critical shear multiplier per unit of material hardness (default `45.0` Pa).
    pub hardness_shear_pa: f32,
    /// Excess-shear transport coefficient (default `0.0025`).
    pub transport_coeff: f32,
}

impl Default for ShieldsShearTransportModel {
    fn default() -> Self {
        Self {
            water_density: 1000.0,
            gravity: 9.81,
            base_critical_shear_pa: 2.0,
            hardness_shear_pa: 45.0,
            transport_coeff: 0.0025,
        }
    }
}

impl ErosionTransportModel for ShieldsShearTransportModel {
    #[inline]
    fn transport_capacity(&self, ctx: ErosionTransportContext<'_>) -> f32 {
        if ctx.depth <= 1e-6 || ctx.speed <= 1e-6 {
            return 0.0;
        }
        let tau_bed =
            self.water_density.max(1.0) * self.gravity.max(0.1) * ctx.depth * ctx.sin_slope;
        let tau_crit = ctx.material.map_or(self.base_critical_shear_pa, |m| {
            if m.is_indestructible() {
                f32::INFINITY
            } else {
                self.base_critical_shear_pa
                    + self.hardness_shear_pa * m.hardness.max(0.0) * (0.5 + m.cohesion)
            }
        });
        let excess = tau_bed - tau_crit;
        if !excess.is_finite() || excess <= 0.0 {
            return 0.0;
        }
        (self.transport_coeff.max(0.0) * excess.powf(1.5) * ctx.speed.max(0.0)).max(0.0)
    }
}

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
    /// transport by `dt` seconds using the default [`StreamPowerCapacityModel`].
    ///
    /// Typically called immediately after [`WaterField::step`] so fluxes and
    /// velocities reflect the latest surface flow.
    pub fn step(
        &mut self,
        world: &mut TerrainWorld,
        water: &WaterField,
        dt: f32,
        config: HydraulicErosionConfig,
    ) -> HydraulicErosionReport {
        self.step_with_model(world, water, dt, config, &StreamPowerCapacityModel)
    }

    /// Advances hydraulic erosion, deposition, and flux-driven sediment
    /// transport by `dt` seconds using a caller-supplied [`ErosionTransportModel`].
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn step_with_model<E: ErosionTransportModel + ?Sized>(
        &mut self,
        world: &mut TerrainWorld,
        water: &WaterField,
        dt: f32,
        config: HydraulicErosionConfig,
        transport_model: &E,
    ) -> HydraulicErosionReport {
        let mut report = HydraulicErosionReport::default();
        if self.width == 0 || self.length == 0 || !dt.is_finite() || dt <= 0.0 {
            report.suspended_volume = self.total_suspended_volume();
            return report;
        }

        self.sync_heights(world);
        self.apply_erosion_and_deposition(world, water, dt, config, transport_model, &mut report);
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
        clippy::cast_precision_loss,
        clippy::too_many_arguments
    )]
    fn apply_erosion_and_deposition<E: ErosionTransportModel + ?Sized>(
        &mut self,
        world: &mut TerrainWorld,
        water: &WaterField,
        dt: f32,
        config: HydraulicErosionConfig,
        transport_model: &E,
        report: &mut HydraulicErosionReport,
    ) {
        let min_slope = config.min_slope.clamp(0.0, 1.0);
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
                let top_mat_props = world
                    .column(cx, cz)
                    .and_then(|col| col.intervals().last())
                    .and_then(|iv| world.materials().get(iv.material));
                let capacity = transport_model.transport_capacity(ErosionTransportContext {
                    depth,
                    speed,
                    sin_slope: sin_alpha,
                    material: top_mat_props,
                    config,
                });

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

/// Configuration parameters for the interactive Lagrangian raindrop erosion
/// brush ([`erode_droplets`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropletErosionConfig {
    /// Directional inertia in `[0.0, 0.99]` controlling how smoothly raindrops
    /// bend around ridges (default `0.15`).
    pub inertia: f32,
    /// Sediment carrying capacity multiplier (default `4.0`).
    pub sediment_capacity: f32,
    /// Minimum slope used when computing transport capacity (default `0.01`).
    pub min_slope: f32,
    /// Fraction of excess capacity eroded per step in `[0.0, 1.0]` (default `0.30`).
    pub erode_speed: f32,
    /// Fraction of excess sediment deposited per step in `[0.0, 1.0]` (default `0.30`).
    pub deposit_speed: f32,
    /// Fractional water loss per step due to evaporation in `[0.0, 1.0]` (default `0.02`).
    pub evaporate_speed: f32,
    /// Gravitational acceleration along slopes (default `4.0`).
    pub gravity: f32,
    /// Initial droplet water volume (default `1.0`).
    pub initial_water: f32,
    /// Initial droplet speed (default `1.0`).
    pub initial_speed: f32,
    /// Maximum advection steps per droplet (default `48`).
    pub max_lifetime: u32,
    /// Soft erosion brush radius in grid cells (default `2`).
    pub erode_radius: i32,
    /// Deterministic PRNG seed for reproducible droplet spawning (default `0x5EED_CAFE`).
    pub seed: u64,
}

impl Default for DropletErosionConfig {
    fn default() -> Self {
        Self {
            inertia: 0.15,
            sediment_capacity: 4.0,
            min_slope: 0.01,
            erode_speed: 0.30,
            deposit_speed: 0.30,
            evaporate_speed: 0.02,
            gravity: 4.0,
            initial_water: 1.0,
            initial_speed: 1.0,
            max_lifetime: 48,
            erode_radius: 2,
            seed: 0x5EED_CAFE,
        }
    }
}

/// Summary statistics returned by [`erode_droplets`] and
/// [`erode_droplets_with_moisture`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DropletErosionReport {
    /// Number of droplets spawned and simulated.
    pub droplets_simulated: usize,
    /// Total advection steps executed across all droplets.
    pub total_steps: usize,
    /// Total solid terrain volume eroded by droplets.
    pub eroded_volume: f32,
    /// Total sediment volume deposited back onto the terrain.
    pub deposited_volume: f32,
    /// Total number of column writes performed.
    pub column_writes: usize,
}

/// Deterministic zero-dependency `SplitMix64` PRNG for droplet spawning.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform float in `[0.0, 1.0)`.
    #[allow(clippy::cast_precision_loss)]
    fn next_f32(&mut self) -> f32 {
        // Use top 24 bits for exact IEEE-754 f32 mantissa coverage.
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Bilinearly samples `(height, grad_x, grad_z)` in column-center coordinates
/// `(gx, gz)` where column `(cx, cz)` sits at `(cx, cz)`.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn sample_height_and_grad(world: &TerrainWorld, gx: f32, gz: f32) -> Option<(f32, f32, f32)> {
    let ix = gx.floor() as i32;
    let iz = gz.floor() as i32;
    let u = gx - ix as f32;
    let v = gz - iz as f32;

    let h00 = world.column(ix, iz)?.intervals().last()?.y_max;
    let h10 = world.column(ix + 1, iz)?.intervals().last()?.y_max;
    let h01 = world.column(ix, iz + 1)?.intervals().last()?.y_max;
    let h11 = world.column(ix + 1, iz + 1)?.intervals().last()?.y_max;

    let grad_x = (h10 - h00) * (1.0 - v) + (h11 - h01) * v;
    let grad_z = (h01 - h00) * (1.0 - u) + (h11 - h10) * u;
    let height =
        h00 * (1.0 - u) * (1.0 - v) + h10 * u * (1.0 - v) + h01 * (1.0 - u) * v + h11 * u * v;
    Some((height, grad_x, grad_z))
}

/// Deposits `amount` vertical thickness across the 4 bilinear neighbor columns.
fn deposit_bilinear(
    world: &mut TerrainWorld,
    cell: (i32, i32),
    uv: (f32, f32),
    amount: f32,
    mat: MaterialId,
    report: &mut DropletErosionReport,
) -> f32 {
    let (ix, iz) = cell;
    let (u, v) = uv;
    let cell_area = world.cell_size() * world.cell_size();
    let weights = [
        (ix, iz, (1.0 - u) * (1.0 - v)),
        (ix + 1, iz, u * (1.0 - v)),
        (ix, iz + 1, (1.0 - u) * v),
        (ix + 1, iz + 1, u * v),
    ];
    let mut actual_deposited = 0.0_f32;
    for (cx, cz, w) in weights {
        let delta = amount * w;
        if delta <= INTERVAL_EPSILON {
            continue;
        }
        let Some(top_y) = world
            .column(cx, cz)
            .and_then(|col| col.intervals().last())
            .map(|iv| iv.y_max)
        else {
            continue;
        };
        world
            .column_mut(cx, cz)
            .insert_material(top_y, top_y + delta, mat);
        actual_deposited += delta;
        report.deposited_volume += delta * cell_area;
        report.column_writes += 1;
    }
    actual_deposited
}

/// Erodes up to `amount` vertical thickness across a soft disk of radius
/// `radius_cells` centered at `center`, respecting per-material erodibility,
/// moisture weakening, and indestructible bedrock.
#[allow(clippy::cast_precision_loss)]
fn erode_disk(
    world: &mut TerrainWorld,
    center: (i32, i32),
    radius_cells: i32,
    amount: f32,
    moisture: Option<&dyn MoistureField>,
    report: &mut DropletErosionReport,
) -> (f32, Option<MaterialId>) {
    let (center_cx, center_cz) = center;
    let r = radius_cells.clamp(0, 6);
    let r_f = (r as f32) + 0.5;
    let cs = world.cell_size();
    let cell_area = cs * cs;

    let mut weight_sum = 0.0_f32;
    for dz in -r..=r {
        for dx in -r..=r {
            let dist = ((dx * dx + dz * dz) as f32).sqrt();
            if dist < r_f {
                weight_sum += r_f - dist;
            }
        }
    }
    if weight_sum <= 1e-6 {
        return (0.0, None);
    }

    let mut total_eroded = 0.0_f32;
    let mut best_eroded = 0.0_f32;
    let mut dominant_mat = None;

    for dz in -r..=r {
        for dx in -r..=r {
            let dist = ((dx * dx + dz * dz) as f32).sqrt();
            if dist >= r_f {
                continue;
            }
            let w = (r_f - dist) / weight_sum;
            let cx = center_cx + dx;
            let cz = center_cz + dz;

            let Some(top_iv) = world
                .column(cx, cz)
                .and_then(|col| col.intervals().last().copied())
            else {
                continue;
            };
            let wet = moisture.map_or(0.0, |m| {
                m.sample((cx as f32 + 0.5) * cs, top_iv.y_max, (cz as f32 + 0.5) * cs)
            });
            let Some((eff_erod, dissolution, weathered)) =
                world.materials().get(top_iv.material).and_then(|props| {
                    if props.is_indestructible() {
                        None
                    } else {
                        Some((
                            props.effective_erodibility(wet),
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

            let remove = (amount * w * eff_erod * dissolution).min(top_iv.thickness());
            if remove <= INTERVAL_EPSILON {
                continue;
            }
            let _ = world
                .column_mut(cx, cz)
                .carve_range(top_iv.y_max - remove, top_iv.y_max);
            total_eroded += remove;
            if remove > best_eroded {
                best_eroded = remove;
                dominant_mat = Some(weathered);
            }
            report.eroded_volume += remove * cell_area;
            report.column_writes += 1;
        }
    }

    (total_eroded, dominant_mat)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn simulate_single_droplet(
    world: &mut TerrainWorld,
    start: (f32, f32),
    config: DropletErosionConfig,
    moisture: Option<&dyn MoistureField>,
    rng: &mut SplitMix64,
    report: &mut DropletErosionReport,
) {
    let (mut gx, mut gz) = start;
    let inertia = config.inertia.clamp(0.0, 0.99);
    let min_slope = config.min_slope.clamp(1e-4, 1.0);
    let cap_k = config.sediment_capacity.max(0.0);
    let erode_speed = config.erode_speed.clamp(0.0, 1.0);
    let deposit_speed = config.deposit_speed.clamp(0.0, 1.0);
    let evap_speed = config.evaporate_speed.clamp(0.0, 1.0);
    let gravity = config.gravity.max(0.0);

    let (mut dir_x, mut dir_z) = (0.0_f32, 0.0_f32);
    let mut speed = config.initial_speed.max(0.01);
    let mut water = config.initial_water.max(0.01);
    let mut sediment = 0.0_f32;
    let mut carried_mat = presets::SAND;

    for _ in 0..config.max_lifetime {
        let Some((old_h, grad_x, grad_z)) = sample_height_and_grad(world, gx, gz) else {
            break;
        };
        let (ix, iz) = (gx.floor() as i32, gz.floor() as i32);
        let (u, v) = (gx - ix as f32, gz - iz as f32);

        dir_x = dir_x * inertia - grad_x * (1.0 - inertia);
        dir_z = dir_z * inertia - grad_z * (1.0 - inertia);
        let len = (dir_x * dir_x + dir_z * dir_z).sqrt();
        if len < 1e-6 {
            let angle = rng.next_f32() * std::f32::consts::TAU;
            (dir_x, dir_z) = (angle.cos(), angle.sin());
        } else {
            (dir_x, dir_z) = (dir_x / len, dir_z / len);
        }

        let (next_gx, next_gz) = (gx + dir_x, gz + dir_z);
        let Some((new_h, _, _)) = sample_height_and_grad(world, next_gx, next_gz) else {
            break;
        };

        report.total_steps += 1;
        let delta_h = new_h - old_h;
        let capacity = (-delta_h).max(min_slope) * speed * water * cap_k;

        if sediment > capacity || delta_h > 0.0 {
            let to_deposit = if delta_h > 0.0 {
                delta_h.min(sediment)
            } else {
                (sediment - capacity) * deposit_speed
            };
            let placed = deposit_bilinear(world, (ix, iz), (u, v), to_deposit, carried_mat, report);
            sediment = (sediment - placed).max(0.0);
        } else {
            let to_erode = ((capacity - sediment) * erode_speed).min(-delta_h);
            if to_erode > INTERVAL_EPSILON {
                let center = (gx.round() as i32, gz.round() as i32);
                let (removed, mat_opt) = erode_disk(
                    world,
                    center,
                    config.erode_radius,
                    to_erode,
                    moisture,
                    report,
                );
                if let Some(m) = mat_opt
                    && (sediment <= INTERVAL_EPSILON || removed >= sediment)
                {
                    carried_mat = m;
                }
                sediment += removed;
            }
        }

        (gx, gz) = (next_gx, next_gz);
        speed = (speed * speed + (-delta_h).max(0.0) * gravity).sqrt();
        water *= 1.0 - evap_speed;
        if water < 1e-4 {
            break;
        }
    }

    if sediment > INTERVAL_EPSILON {
        let (ix, iz) = (gx.floor() as i32, gz.floor() as i32);
        let uv = (
            (gx - ix as f32).clamp(0.0, 1.0),
            (gz - iz as f32).clamp(0.0, 1.0),
        );
        let _ = deposit_bilinear(world, (ix, iz), uv, sediment, carried_mat, report);
    }
}

/// Interactive Lagrangian raindrop erosion brush that spawns `droplet_count`
/// deterministic raindrops inside the world-space disk `(center_x, center_z, spawn_radius)`
/// to carve alpine gullies, rills, and alluvial aprons in milliseconds on CPU.
pub fn erode_droplets(
    world: &mut TerrainWorld,
    center_x: f32,
    center_z: f32,
    spawn_radius: f32,
    droplet_count: usize,
    config: DropletErosionConfig,
) -> DropletErosionReport {
    erode_droplets_with_moisture(
        world,
        center_x,
        center_z,
        spawn_radius,
        droplet_count,
        config,
        None,
    )
}

/// Same as [`erode_droplets`], optionally sampling a [`MoistureField`] so
/// saturated slopes erode faster via [`crate::material::MaterialProperties::effective_erodibility`].
pub fn erode_droplets_with_moisture(
    world: &mut TerrainWorld,
    center_x: f32,
    center_z: f32,
    spawn_radius: f32,
    droplet_count: usize,
    config: DropletErosionConfig,
    moisture: Option<&dyn MoistureField>,
) -> DropletErosionReport {
    let mut report = DropletErosionReport::default();
    if droplet_count == 0
        || !center_x.is_finite()
        || !center_z.is_finite()
        || !spawn_radius.is_finite()
        || spawn_radius < 0.0
    {
        return report;
    }

    let cs = world.cell_size().max(1e-3);
    let mut rng = SplitMix64::new(config.seed);

    for _ in 0..droplet_count {
        let angle = rng.next_f32() * std::f32::consts::TAU;
        let dist = rng.next_f32().sqrt() * spawn_radius;
        let wx = center_x + angle.cos() * dist;
        let wz = center_z + angle.sin() * dist;
        let start = (wx / cs - 0.5, wz / cs - 0.5);

        simulate_single_droplet(world, start, config, moisture, &mut rng, &mut report);
        report.droplets_simulated += 1;
    }

    report
}

/// Configuration for wet thermal weathering and river-bank undercutting
/// ([`apply_bank_undercutting`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BankUndercutConfig {
    /// Minimum horizontal water speed (m/s) required to undercut an adjacent
    /// cliff or bank (default `0.15`).
    pub min_flow_speed: f32,
    /// Minimum cliff elevation above the adjacent water surface (world units)
    /// required to form a basal undercut notch (default `1.2`).
    pub min_bank_height: f32,
    /// Basal notch carving rate per second scaled by flow speed and effective
    /// material erodibility (default `0.65`).
    pub undercut_rate: f32,
    /// Maximum vertical notch height carved in a single step (default `1.4`).
    pub max_notch_height: f32,
    /// Minimum roof thickness left above the carved notch so tall banks form a
    /// true 2.5D overhang that can subsequently collapse (default `0.35`).
    pub min_overhang_thickness: f32,
    /// When `true`, sample live moisture from [`WaterField`] via
    /// [`MoistureField`] to soften saturated banks (default `true`).
    pub use_moisture: bool,
}

impl Default for BankUndercutConfig {
    fn default() -> Self {
        Self {
            min_flow_speed: 0.15,
            min_bank_height: 1.2,
            undercut_rate: 0.65,
            max_notch_height: 1.4,
            min_overhang_thickness: 0.35,
            use_moisture: true,
        }
    }
}

/// Summary statistics returned by [`apply_bank_undercutting`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BankUndercutReport {
    /// Number of cliff/bank columns whose base was undercut.
    pub undercut_columns: usize,
    /// Total solid volume carved from undercut bank bases.
    pub undercut_volume: f32,
    /// Number of bank columns that now contain an overhang void (`intervals > 1`).
    pub overhangs_created: usize,
}

/// Combined summary returned by [`step_coupled_erosion_and_mechanics`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CoupledErosionReport {
    /// Flux-driven hydraulic erosion and sediment transport summary.
    pub hydraulic: HydraulicErosionReport,
    /// Wet bank undercutting summary.
    pub undercut: BankUndercutReport,
    /// Moisture-aware overhang collapse and talus slumping summary.
    pub mechanics: MechanicsReport,
}

/// Evaluates whether bank column `(nx, nz)` adjacent to flowing water should
/// receive a basal undercut notch `[lo, hi]`.
#[allow(clippy::cast_precision_loss)]
fn compute_bank_notch(
    world: &TerrainWorld,
    water: &WaterField,
    bank: (i32, i32),
    water_band: (f32, f32),
    speed: f32,
    dt: f32,
    config: BankUndercutConfig,
) -> Option<(f32, f32)> {
    let (nx, nz) = bank;
    let (water_bed, water_surface) = water_band;
    let min_bank_h = config.min_bank_height.max(0.1);
    let min_roof = config.min_overhang_thickness.max(0.05);

    let n_col = world.column(nx, nz)?;
    let n_top = n_col.intervals().last()?.y_max;
    if n_top < water_surface + min_bank_h {
        return None;
    }

    let band_min = water_bed;
    let band_max = (water_surface + 0.35).min(n_top - min_roof);
    if band_max <= band_min + INTERVAL_EPSILON {
        return None;
    }
    let target_iv = n_col
        .intervals()
        .iter()
        .find(|iv| iv.y_max > band_min + INTERVAL_EPSILON && iv.y_min < band_max)
        .copied()?;

    let cs = water.cell_size();
    let moisture = if config.use_moisture {
        water.sample(
            (nx as f32 + 0.5) * cs,
            band_min.max(target_iv.y_min),
            (nz as f32 + 0.5) * cs,
        )
    } else {
        0.0
    };
    let eff_erod = world.materials().get(target_iv.material).map_or(0.0, |p| {
        if p.is_indestructible() {
            0.0
        } else {
            p.effective_erodibility(moisture)
        }
    });
    if eff_erod <= 0.0 {
        return None;
    }

    let notch_lo = band_min.max(target_iv.y_min);
    let desired_h = (speed * eff_erod * config.undercut_rate.max(0.0) * dt)
        .min(config.max_notch_height.max(INTERVAL_EPSILON));
    let notch_hi = (notch_lo + desired_h)
        .min(target_iv.y_max)
        .min(n_top - min_roof);
    (notch_hi - notch_lo > INTERVAL_EPSILON).then_some((notch_lo, notch_hi))
}

/// Carves basal undercut notches into steep erodible banks adjacent to flowing
/// water in `water`, creating 2.5D overhangs that couple directly into
/// `TerraSculpt`'s overhang collapse and talus rubble spreading.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
pub fn apply_bank_undercutting(
    world: &mut TerrainWorld,
    water: &WaterField,
    dt: f32,
    config: BankUndercutConfig,
) -> BankUndercutReport {
    let mut report = BankUndercutReport::default();
    let (width, length) = water.dims();
    if width == 0 || length == 0 || !dt.is_finite() || dt <= 0.0 {
        return report;
    }

    let (origin_x, origin_z) = water.origin();
    let cell_area = water.cell_size() * water.cell_size();
    let min_speed = config.min_flow_speed.max(0.0);
    let mut carvings: Vec<(i32, i32, f32, f32)> = Vec::new();
    let dirs = [(-1_i32, 0_i32), (1, 0), (0, -1), (0, 1)];

    for lz in 0..length {
        let cz = origin_z + lz as i32;
        for lx in 0..width {
            let cx = origin_x + lx as i32;
            let depth = water.depth_at(cx, cz);
            if depth <= 1e-3 {
                continue;
            }
            let vel = water.velocity_at(cx, cz);
            let speed = (vel[0] * vel[0] + vel[1] * vel[1]).sqrt();
            if speed < min_speed {
                continue;
            }
            let Some(water_bed) = world
                .column(cx, cz)
                .and_then(|c| c.intervals().last())
                .map(|iv| iv.y_max)
            else {
                continue;
            };
            let water_band = (water_bed, water_bed + depth);

            for (dx, dz) in dirs {
                let bank = (cx + dx, cz + dz);
                if let Some((lo, hi)) =
                    compute_bank_notch(world, water, bank, water_band, speed, dt, config)
                {
                    carvings.push((bank.0, bank.1, lo, hi));
                }
            }
        }
    }

    for (nx, nz, lo, hi) in carvings {
        let col = world.column_mut(nx, nz);
        let removed = col.carve_range(lo, hi);
        let thick: f32 = removed.iter().map(|s| s.thickness).sum();
        if thick > INTERVAL_EPSILON {
            report.undercut_columns += 1;
            report.undercut_volume += thick * cell_area;
            if col.intervals().len() > 1 {
                report.overhangs_created += 1;
            }
        }
    }

    report
}

/// Bundled configuration for [`step_coupled_erosion_and_mechanics`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CoupledErosionConfig {
    /// Flux-driven hydraulic erosion and sediment transport settings.
    pub hydraulic: HydraulicErosionConfig,
    /// River-bank basal undercutting settings.
    pub undercut: BankUndercutConfig,
    /// Overhang collapse stability settings.
    pub collapse: CollapseConfig,
    /// Talus slumping relaxation settings.
    pub slump: SlumpConfig,
}

/// Runs a coupled step of flux-driven hydraulic erosion, wet river-bank
/// undercutting, and moisture-aware geotechnical mechanics (overhang collapse
/// and talus slumping) using `water` as the live [`MoistureField`].
pub fn step_coupled_erosion_and_mechanics(
    world: &mut TerrainWorld,
    water: &WaterField,
    erosion: &mut HydraulicErosionField,
    dt: f32,
    config: CoupledErosionConfig,
) -> CoupledErosionReport {
    let hydraulic = erosion.step(world, water, dt, config.hydraulic);
    let undercut = apply_bank_undercutting(world, water, dt, config.undercut);
    let chunks: Vec<ChunkCoord> = world.chunks().map(|(c, _)| c).collect();
    let mut hook = NoopMechanicsHook;
    let mechanics = step_mechanics_with_moisture(
        world,
        &chunks,
        config.slump,
        config.collapse,
        water,
        &mut hook,
    );
    CoupledErosionReport {
        hydraulic,
        undercut,
        mechanics,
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

    fn build_conical_hill(material: MaterialId) -> TerrainWorld {
        let mut world =
            TerrainWorld::new(1.0, crate::material::MaterialRegistry::with_earth_presets());
        for z in 0..24 {
            for x in 0..24 {
                let dx = (x as f32) - 11.5;
                let dz = (z as f32) - 11.5;
                let r = (dx * dx + dz * dz).sqrt();
                let h = (14.0 - r * 0.8).max(4.0);
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 2.0, presets::BEDROCK);
                col.insert_material(2.0, h, material);
            }
        }
        world
    }

    #[test]
    fn droplet_brush_is_deterministic_and_carves_hill_into_apron() {
        let mut w1 = build_conical_hill(presets::SAND);
        let mut w2 = build_conical_hill(presets::SAND);
        let before_solid = solid_volume(&w1, 24, 24);
        let peak_before = w1.column(11, 11).unwrap().intervals().last().unwrap().y_max;

        let cfg = DropletErosionConfig {
            seed: 42,
            ..DropletErosionConfig::default()
        };
        let r1 = erode_droplets(&mut w1, 12.0, 12.0, 5.0, 350, cfg);
        let r2 = erode_droplets(&mut w2, 12.0, 12.0, 5.0, 350, cfg);

        assert_eq!(r1, r2, "same seed must produce identical erosion reports");
        assert_eq!(r1.droplets_simulated, 350);
        assert!(r1.eroded_volume > 0.5, "droplets should carve sandy hill");
        assert!(
            r1.deposited_volume > 0.2,
            "droplets should deposit eroded sediment in lower apron"
        );

        let peak_after = w1.column(11, 11).unwrap().intervals().last().unwrap().y_max;
        assert!(peak_after < peak_before, "hill summit should wear down");

        let after_solid = solid_volume(&w1, 24, 24);
        let net_delta = (before_solid - after_solid) - (r1.eroded_volume - r1.deposited_volume);
        assert!(
            net_delta.abs() < 5e-2,
            "reported eroded/deposited volumes must match actual solid volume change (err={net_delta})"
        );
    }

    #[test]
    fn droplet_brush_respects_material_hardness_bedrock_and_weathers_limestone() {
        let mut sand_world = build_conical_hill(presets::SAND);
        let mut limestone_world = build_conical_hill(presets::LIMESTONE);
        let mut bedrock_world = build_conical_hill(presets::BEDROCK);

        let cfg = DropletErosionConfig {
            seed: 99,
            ..DropletErosionConfig::default()
        };
        let r_sand = erode_droplets(&mut sand_world, 12.0, 12.0, 4.5, 250, cfg);
        let r_lime = erode_droplets(&mut limestone_world, 12.0, 12.0, 4.5, 250, cfg);
        let r_bed = erode_droplets(&mut bedrock_world, 12.0, 12.0, 4.5, 250, cfg);

        assert!(
            r_sand.eroded_volume > r_lime.eroded_volume * 2.0,
            "sand ({}) should erode faster than limestone ({})",
            r_sand.eroded_volume,
            r_lime.eroded_volume
        );
        assert!(
            r_bed.eroded_volume.abs() < f32::EPSILON,
            "bedrock hill must not erode"
        );

        // At least one lower-apron column on the limestone hill should now have
        // weathered SAND deposited on top of limestone.
        let mut found_sand_apron = false;
        for z in 0..24 {
            for x in 0..24 {
                if let Some(top) = limestone_world
                    .column(x, z)
                    .and_then(|c| c.intervals().last())
                    && top.material == presets::SAND
                {
                    found_sand_apron = true;
                }
            }
        }
        assert!(
            found_sand_apron,
            "eroded limestone should deposit weathered SAND on the lower apron"
        );
    }

    #[test]
    fn river_flow_undercuts_steep_bank_and_triggers_overhang_collapse() {
        let mut world =
            TerrainWorld::new(1.0, crate::material::MaterialRegistry::with_earth_presets());

        // Channel along z in 6..=9 sloping down +X; steep sandy cliff bank at z >= 10.
        for z in 0..16 {
            for x in 0..16 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 2.0, presets::BEDROCK);
                if (6..=9).contains(&z) {
                    let bed = 6.0 - (x as f32) * 0.2;
                    col.insert_material(2.0, bed, presets::GRANITE);
                } else {
                    col.insert_material(2.0, 11.0, presets::SAND);
                }
            }
        }

        let mut water = WaterField::from_world_chunks(&world);
        let mut erosion = HydraulicErosionField::aligned_to(&water);
        let wcfg = WaterSimConfig::default();

        // Build up fast river current along the channel.
        for _ in 0..16 {
            water.add_spring(&world, 2.5, 8.0, 1.5, 0.9, 0.1);
            let _ = water.step(&world, 0.1, wcfg);
        }

        // First verify direct undercutting carves a basal notch and creates an overhang.
        let undercut_rep = apply_bank_undercutting(
            &mut world,
            &water,
            0.25,
            BankUndercutConfig {
                undercut_rate: 1.5,
                ..BankUndercutConfig::default()
            },
        );
        assert!(
            undercut_rep.undercut_columns > 0,
            "fast river flow should undercut adjacent sandy cliff bank"
        );
        assert!(
            undercut_rep.overhangs_created > 0,
            "undercutting a tall bank should carve a basal notch leaving an overhang"
        );

        // Now run the coupled erosion + undercutting + moisture-aware mechanics step.
        let coupled = step_coupled_erosion_and_mechanics(
            &mut world,
            &water,
            &mut erosion,
            0.1,
            CoupledErosionConfig::default(),
        );
        assert!(
            coupled.mechanics.collapsed_intervals > 0 || coupled.mechanics.slumped_volume > 0.0,
            "coupled mechanics should collapse or slump the undercut sandy bank"
        );

        // Bedrock at the base of the cliff must remain intact.
        let bed_iv = world.column(6, 10).unwrap().intervals()[0];
        assert_eq!(bed_iv.material, presets::BEDROCK);
        assert!((bed_iv.y_max - 2.0).abs() < f32::EPSILON);
    }

    #[test]
    fn shields_shear_model_spares_hard_granite_below_critical_shear_while_eroding_sand() {
        let mats = crate::MaterialRegistry::with_earth_presets();
        let sand = mats.get(presets::SAND).expect("sand");
        let granite = mats.get(presets::GRANITE).expect("granite");
        let shields = ShieldsShearTransportModel::default();
        let cfg = HydraulicErosionConfig::default();

        // Gentle shallow runoff: tau_bed = 1000 * 9.81 * 0.08 * 0.04 ≈ 31.4 Pa.
        // Above sand threshold (~4 Pa), well below granite threshold (~300+ Pa).
        let cap_sand = shields.transport_capacity(ErosionTransportContext {
            depth: 0.08,
            speed: 0.8,
            sin_slope: 0.04,
            material: Some(sand),
            config: cfg,
        });
        let cap_granite = shields.transport_capacity(ErosionTransportContext {
            depth: 0.08,
            speed: 0.8,
            sin_slope: 0.04,
            material: Some(granite),
            config: cfg,
        });
        assert!(
            cap_sand > 0.0,
            "expected sand to erode above Shields threshold"
        );
        assert!(
            cap_granite.abs() < 1e-6,
            "expected hard granite to remain intact below critical shear, got {cap_granite}"
        );
    }

    #[test]
    fn custom_erosion_transport_model_plugs_into_step_with_model() {
        struct ZeroCapacityModel;
        impl ErosionTransportModel for ZeroCapacityModel {
            fn transport_capacity(&self, _ctx: ErosionTransportContext<'_>) -> f32 {
                0.0
            }
        }

        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        for z in 0..8 {
            for x in 0..8 {
                #[allow(clippy::cast_precision_loss)]
                let h = 10.0 - x as f32 * 0.4;
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::SAND);
            }
        }
        let mut water = WaterField::from_world_chunks(&world);
        for z in 1..7 {
            water.add_water(1, z, 1.0);
        }
        let _ = water.step(&world, 0.1, WaterSimConfig::default());

        let mut erosion = HydraulicErosionField::aligned_to(&water);
        let rep = erosion.step_with_model(
            &mut world,
            &water,
            0.1,
            HydraulicErosionConfig::default(),
            &ZeroCapacityModel,
        );
        assert!(
            rep.eroded_volume.abs() < 1e-6,
            "expected zero erosion with ZeroCapacityModel, got {}",
            rep.eroded_volume
        );
    }
}
