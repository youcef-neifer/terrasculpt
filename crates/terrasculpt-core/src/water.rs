//! Pure-CPU shallow-water pipe-model surface flow simulation.
//!
//! Implements a mass-conserving 2D virtual-pipe shallow-water solver (Mei, Decaudin
//! & Hu, 2007) coupled directly to [`TerrainWorld`]'s 2.5D interval stacks:
//!
//! - Per-column water depth `d(x, z)`, 4-way outflow pipe fluxes `[L, R, B, F]`,
//!   and horizontal discharge velocity `(u, v)`.
//! - CFL mass-conservation flux scaling guarantees `d >= 0.0` and exact volume
//!   conservation at any timestep without numerical explosions.
//! - Implements [`MoistureField`] so `TerraSculpt`'s geotechnical soil mechanics
//!   can directly sample live surface wetness.

use crate::mechanics::MoistureField;
use crate::world::{CHUNK_SIZE, TerrainWorld};

/// Cardinal outflow flux indices within [`WaterField`]'s 4-way pipe array.
const DIR_LEFT: usize = 0; // -X
const DIR_RIGHT: usize = 1; // +X
const DIR_BACK: usize = 2; // -Z
const DIR_FRONT: usize = 3; // +Z

/// Configuration parameters for [`WaterField::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterSimConfig {
    /// Gravitational acceleration in m/s² (default `9.81`).
    pub gravity: f32,
    /// Virtual pipe cross-sectional area scaling factor (default `1.0`).
    pub pipe_area: f32,
    /// Virtual pipe length in world units (`<= 0.0` auto-uses `world.cell_size()`).
    pub pipe_length: f32,
    /// Multiplicative flux damping factor per step in `[0.0, 1.0]` (default `0.98`)
    /// to damp standing-wave oscillations in calm pools.
    pub damping: f32,
    /// Exponential evaporation rate per second in `[0.0, +inf)` (default `0.0`).
    pub evaporation_rate: f32,
    /// When `true`, water reaching the outer perimeter of the [`WaterField`] grid
    /// drains out freely; when `false`, perimeter edges behave as closed walls.
    pub open_boundaries: bool,
}

impl Default for WaterSimConfig {
    fn default() -> Self {
        Self {
            gravity: 9.81,
            pipe_area: 1.0,
            pipe_length: 0.0,
            damping: 0.98,
            evaporation_rate: 0.0,
            open_boundaries: false,
        }
    }
}

/// Summary statistics returned by [`WaterField::step`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WaterStepReport {
    /// Total surface water volume remaining in the grid (`sum(depth) * cell_area`).
    pub total_volume: f32,
    /// Maximum water column depth (world units) anywhere in the grid.
    pub max_depth: f32,
    /// Maximum horizontal flow speed (world units / second).
    pub max_speed: f32,
    /// Water volume lost to evaporation during this step.
    pub evaporated_volume: f32,
    /// Water volume drained across open grid boundaries during this step.
    pub drained_volume: f32,
}

/// Bounded 2D shallow-water virtual-pipe grid coupled to [`TerrainWorld`].
#[derive(Debug, Clone)]
pub struct WaterField {
    origin_x: i32,
    origin_z: i32,
    width: usize,
    length: usize,
    cell_size: f32,
    depth: Vec<f32>,
    /// Outflow fluxes `[Left(-X), Right(+X), Back(-Z), Front(+Z)]` in m³/s.
    flux: Vec<[f32; 4]>,
    /// Horizontal discharge velocity `[u, v]` in m/s.
    velocity: Vec<[f32; 2]>,
    /// Cached terrain top elevation per cell from the latest step.
    terrain_height: Vec<f32>,
}

impl WaterField {
    /// Creates an empty [`WaterField`] covering column coordinates
    /// `[origin_x .. origin_x + width)` × `[origin_z .. origin_z + length)`.
    #[must_use]
    pub fn new(origin_x: i32, origin_z: i32, width: usize, length: usize, cell_size: f32) -> Self {
        let clamped_cs = if cell_size.is_finite() && cell_size >= 1e-3 {
            cell_size
        } else {
            1.0
        };
        let count = width.saturating_mul(length);
        Self {
            origin_x,
            origin_z,
            width,
            length,
            cell_size: clamped_cs,
            depth: vec![0.0; count],
            flux: vec![[0.0; 4]; count],
            velocity: vec![[0.0; 2]; count],
            terrain_height: vec![0.0; count],
        }
    }

    /// Creates a [`WaterField`] sized to cover the bounding box of all currently
    /// allocated chunks in `world`.
    ///
    /// Returns an empty `0 × 0` field if `world` has no allocated chunks.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    pub fn from_world_chunks(world: &TerrainWorld) -> Self {
        let mut min_cx = i32::MAX;
        let mut max_cx = i32::MIN;
        let mut min_cz = i32::MAX;
        let mut max_cz = i32::MIN;
        let mut any = false;

        for (coord, _) in world.chunks() {
            any = true;
            min_cx = min_cx.min(coord.x);
            max_cx = max_cx.max(coord.x);
            min_cz = min_cz.min(coord.z);
            max_cz = max_cz.max(coord.z);
        }

        if !any {
            return Self::new(0, 0, 0, 0, world.cell_size());
        }

        let size_i = CHUNK_SIZE as i32;
        let origin_x = min_cx * size_i;
        let origin_z = min_cz * size_i;
        let width = ((max_cx - min_cx + 1) * size_i).max(0) as usize;
        let length = ((max_cz - min_cz + 1) * size_i).max(0) as usize;

        let mut field = Self::new(origin_x, origin_z, width, length, world.cell_size());
        field.sync_terrain_heights(world);
        field
    }

    /// Returns the column-space origin `(origin_x, origin_z)`.
    #[must_use]
    pub const fn origin(&self) -> (i32, i32) {
        (self.origin_x, self.origin_z)
    }

    /// Returns the grid dimensions `(width_x, length_z)` in columns.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        (self.width, self.length)
    }

    /// Returns the horizontal column spacing in world units.
    #[must_use]
    pub const fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// Returns `true` if the field covers zero columns.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.length == 0
    }

    /// Returns the water depth at column `(cx, cz)`, or `0.0` if out of bounds.
    #[must_use]
    pub fn depth_at(&self, cx: i32, cz: i32) -> f32 {
        self.index_of(cx, cz).map_or(0.0, |idx| self.depth[idx])
    }

    /// Returns the horizontal velocity `[u, v]` (m/s) at column `(cx, cz)`.
    #[must_use]
    pub fn velocity_at(&self, cx: i32, cz: i32) -> [f32; 2] {
        self.index_of(cx, cz)
            .map_or([0.0, 0.0], |idx| self.velocity[idx])
    }

    /// Returns the water surface elevation `terrain_height + depth` at `(cx, cz)`
    /// if the column is inside the grid and holds positive water depth.
    #[must_use]
    pub fn water_surface_y(&self, cx: i32, cz: i32) -> Option<f32> {
        let idx = self.index_of(cx, cz)?;
        let d = self.depth[idx];
        if d > 1e-6 {
            Some(self.terrain_height[idx] + d)
        } else {
            None
        }
    }

    /// Returns the total surface water volume across all cells (`sum(d) * cell_size²`).
    #[must_use]
    pub fn total_volume(&self) -> f32 {
        let area = self.cell_size * self.cell_size;
        let sum: f32 = self.depth.iter().copied().sum();
        sum * area
    }

    /// Adds `depth_m` of water to column `(cx, cz)` if in bounds and finite.
    pub fn add_water(&mut self, cx: i32, cz: i32, depth_m: f32) {
        if !depth_m.is_finite() || depth_m <= 0.0 {
            return;
        }
        if let Some(idx) = self.index_of(cx, cz) {
            self.depth[idx] += depth_m;
        }
    }

    /// Adds uniform rainfall (`amount_m` meters of water depth) to every solid
    /// column in `world` covered by this field.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn add_rain(&mut self, world: &TerrainWorld, amount_m: f32) {
        if !amount_m.is_finite() || amount_m <= 0.0 {
            return;
        }
        for lz in 0..self.length {
            let cz = self.origin_z + lz as i32;
            for lx in 0..self.width {
                let cx = self.origin_x + lx as i32;
                if world.column(cx, cz).is_some_and(|c| !c.is_empty()) {
                    self.depth[lz * self.width + lx] += amount_m;
                }
            }
        }
    }

    /// Emits water from a circular spring centered at world `(center_x, center_z)`
    /// with radius `radius` and vertical discharge rate `rate_m_per_sec` over `dt`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss
    )]
    pub fn add_spring(
        &mut self,
        world: &TerrainWorld,
        center_x: f32,
        center_z: f32,
        radius: f32,
        rate_m_per_sec: f32,
        dt: f32,
    ) {
        if !center_x.is_finite()
            || !center_z.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !rate_m_per_sec.is_finite()
            || rate_m_per_sec <= 0.0
            || !dt.is_finite()
            || dt <= 0.0
        {
            return;
        }

        let r2 = radius * radius;
        let cs = self.cell_size;
        let add_peak = rate_m_per_sec * dt;

        for lz in 0..self.length {
            let cz = self.origin_z + lz as i32;
            let wz = (cz as f32 + 0.5) * cs;
            let dz = wz - center_z;
            if dz * dz > r2 {
                continue;
            }
            for lx in 0..self.width {
                let cx = self.origin_x + lx as i32;
                let wx = (cx as f32 + 0.5) * cs;
                let dx = wx - center_x;
                let dist2 = dx * dx + dz * dz;
                if dist2 <= r2 && world.column(cx, cz).is_some_and(|c| !c.is_empty()) {
                    let falloff = 1.0 - (dist2.sqrt() / radius);
                    self.depth[lz * self.width + lx] += add_peak * falloff;
                }
            }
        }
    }

    /// Advances the shallow-water pipe simulation by `dt` seconds against `world`.
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        world: &TerrainWorld,
        dt: f32,
        config: WaterSimConfig,
    ) -> WaterStepReport {
        if self.is_empty() || !dt.is_finite() || dt <= 0.0 {
            return WaterStepReport {
                total_volume: self.total_volume(),
                ..WaterStepReport::default()
            };
        }

        self.sync_terrain_heights(world);

        let width = self.width;
        let length = self.length;
        let cs = self.cell_size;
        let cell_area = cs * cs;
        let gravity = if config.gravity.is_finite() && config.gravity > 0.0 {
            config.gravity
        } else {
            9.81
        };
        let pipe_area = if config.pipe_area.is_finite() && config.pipe_area > 0.0 {
            config.pipe_area * cell_area
        } else {
            cell_area
        };
        let pipe_len = if config.pipe_length.is_finite() && config.pipe_length > 1e-4 {
            config.pipe_length
        } else {
            cs
        };
        let damping = if config.damping.is_finite() {
            config.damping.clamp(0.0, 1.0)
        } else {
            0.98
        };
        let flux_factor = dt * pipe_area * gravity / pipe_len;

        // 1. Update 4-way outflow pipe fluxes with CFL mass-conservation scaling.
        for lz in 0..length {
            for lx in 0..width {
                let idx = lz * width + lx;
                let d_cur = self.depth[idx];
                if d_cur <= 1e-7 {
                    self.flux[idx] = [0.0; 4];
                    continue;
                }
                let h_cur = self.terrain_height[idx] + d_cur;
                let mut flux = self.flux[idx];

                // Left (-X)
                flux[DIR_LEFT] = if lx > 0 {
                    let nb = idx - 1;
                    let dh = h_cur - (self.terrain_height[nb] + self.depth[nb]);
                    (damping * flux[DIR_LEFT] + flux_factor * dh).max(0.0)
                } else if config.open_boundaries {
                    (damping * flux[DIR_LEFT] + flux_factor * d_cur).max(0.0)
                } else {
                    0.0
                };

                // Right (+X)
                flux[DIR_RIGHT] = if lx + 1 < width {
                    let nb = idx + 1;
                    let dh = h_cur - (self.terrain_height[nb] + self.depth[nb]);
                    (damping * flux[DIR_RIGHT] + flux_factor * dh).max(0.0)
                } else if config.open_boundaries {
                    (damping * flux[DIR_RIGHT] + flux_factor * d_cur).max(0.0)
                } else {
                    0.0
                };

                // Back (-Z)
                flux[DIR_BACK] = if lz > 0 {
                    let nb = idx - width;
                    let dh = h_cur - (self.terrain_height[nb] + self.depth[nb]);
                    (damping * flux[DIR_BACK] + flux_factor * dh).max(0.0)
                } else if config.open_boundaries {
                    (damping * flux[DIR_BACK] + flux_factor * d_cur).max(0.0)
                } else {
                    0.0
                };

                // Front (+Z)
                flux[DIR_FRONT] = if lz + 1 < length {
                    let nb = idx + width;
                    let dh = h_cur - (self.terrain_height[nb] + self.depth[nb]);
                    (damping * flux[DIR_FRONT] + flux_factor * dh).max(0.0)
                } else if config.open_boundaries {
                    (damping * flux[DIR_FRONT] + flux_factor * d_cur).max(0.0)
                } else {
                    0.0
                };

                let out_vol = (flux[0] + flux[1] + flux[2] + flux[3]) * dt;
                let max_vol = d_cur * cell_area;
                if out_vol > max_vol && out_vol > 1e-12 {
                    let scale = (max_vol / out_vol).min(1.0);
                    flux[0] *= scale;
                    flux[1] *= scale;
                    flux[2] *= scale;
                    flux[3] *= scale;
                }
                self.flux[idx] = flux;
            }
        }

        // 2. Apply net inflow/outflow to water depths and compute velocities.
        let evap_frac = if config.evaporation_rate.is_finite() && config.evaporation_rate > 0.0 {
            (1.0 - (-config.evaporation_rate * dt).exp()).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut total_vol = 0.0_f32;
        let mut max_depth = 0.0_f32;
        let mut max_speed = 0.0_f32;
        let mut evaporated_vol = 0.0_f32;
        let mut drained_vol = 0.0_f32;

        for lz in 0..length {
            for lx in 0..width {
                let idx = lz * width + lx;
                let flux = self.flux[idx];

                let in_l = if lx > 0 {
                    self.flux[idx - 1][DIR_RIGHT]
                } else {
                    0.0
                };
                let in_r = if lx + 1 < width {
                    self.flux[idx + 1][DIR_LEFT]
                } else {
                    0.0
                };
                let in_b = if lz > 0 {
                    self.flux[idx - width][DIR_FRONT]
                } else {
                    0.0
                };
                let in_f = if lz + 1 < length {
                    self.flux[idx + width][DIR_BACK]
                } else {
                    0.0
                };

                if config.open_boundaries {
                    if lx == 0 {
                        drained_vol += flux[DIR_LEFT] * dt;
                    }
                    if lx + 1 == width {
                        drained_vol += flux[DIR_RIGHT] * dt;
                    }
                    if lz == 0 {
                        drained_vol += flux[DIR_BACK] * dt;
                    }
                    if lz + 1 == length {
                        drained_vol += flux[DIR_FRONT] * dt;
                    }
                }

                let inflow = in_l + in_r + in_b + in_f;
                let outflow = flux[0] + flux[1] + flux[2] + flux[3];
                let d_old = self.depth[idx];
                let mut d_new = (d_old + dt * (inflow - outflow) / cell_area).max(0.0);

                if evap_frac > 0.0 && d_new > 0.0 {
                    let evap = d_new * evap_frac;
                    d_new = (d_new - evap).max(0.0);
                    evaporated_vol += evap * cell_area;
                }

                let d_avg = f32::midpoint(d_old, d_new);
                let (vel_x, vel_z) = if d_avg > 1e-4 {
                    let qx = f32::midpoint(in_l - flux[DIR_LEFT], flux[DIR_RIGHT] - in_r);
                    let qz = f32::midpoint(in_b - flux[DIR_BACK], flux[DIR_FRONT] - in_f);
                    (qx / (cs * d_avg), qz / (cs * d_avg))
                } else {
                    (0.0, 0.0)
                };

                self.depth[idx] = d_new;
                self.velocity[idx] = [vel_x, vel_z];

                total_vol += d_new * cell_area;
                if d_new > max_depth {
                    max_depth = d_new;
                }
                let speed = (vel_x * vel_x + vel_z * vel_z).sqrt();
                if speed > max_speed {
                    max_speed = speed;
                }
            }
        }

        WaterStepReport {
            total_volume: total_vol,
            max_depth,
            max_speed,
            evaporated_volume: evaporated_vol,
            drained_volume: drained_vol,
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn sync_terrain_heights(&mut self, world: &TerrainWorld) {
        for lz in 0..self.length {
            let cz = self.origin_z + lz as i32;
            for lx in 0..self.width {
                let cx = self.origin_x + lx as i32;
                let h = world
                    .column(cx, cz)
                    .and_then(|c| c.intervals().last())
                    .map_or(0.0, |iv| iv.y_max);
                self.terrain_height[lz * self.width + lx] = h;
            }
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

impl MoistureField for WaterField {
    #[allow(clippy::cast_possible_truncation)]
    fn sample(&self, x: f32, y: f32, z: f32) -> f32 {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let cx = (x / self.cell_size).floor() as i32;
        let cz = (z / self.cell_size).floor() as i32;
        let Some(idx) = self.index_of(cx, cz) else {
            return 0.0;
        };
        let d = self.depth[idx];
        if d <= 1e-4 {
            return 0.0;
        }
        // Surface water saturates the ground down to ~2 * cell_size beneath the bed.
        let bed_y = self.terrain_height[idx];
        let depth_factor = (d / 0.15).clamp(0.0, 1.0);
        if y >= bed_y {
            depth_factor
        } else {
            let below = bed_y - y;
            let reach = (2.0 * self.cell_size).max(1.0);
            depth_factor * (1.0 - below / reach).clamp(0.0, 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::presets;

    fn make_flat_world(size: i32, cell_size: f32, height: f32) -> TerrainWorld {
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
    fn water_field_conserves_volume_exactly_with_closed_boundaries() {
        let world = make_flat_world(16, 0.5, 5.0);
        let mut water = WaterField::from_world_chunks(&world);
        water.add_water(8, 8, 2.0);
        let initial_vol = water.total_volume();
        assert!((initial_vol - 2.0 * 0.25).abs() < 1e-5);

        let cfg = WaterSimConfig::default();
        let mut report = WaterStepReport::default();
        for _ in 0..60 {
            report = water.step(&world, 0.05, cfg);
        }

        // Total volume must stay conserved to floating-point precision, and the
        // central spike must have spread outward across neighbors.
        assert!(
            (report.total_volume - initial_vol).abs() < 1e-4,
            "volume drift: initial={initial_vol}, final={}",
            report.total_volume
        );
        assert!(water.depth_at(8, 8) < 1.0);
        assert!(water.depth_at(6, 8) > 0.0);
    }

    #[test]
    fn water_flows_downhill_and_pools_in_valley_basin() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        // Parabolic bowl centered at (8, 8): lowest at (8, 8), highest at edges.
        for z in 0..16 {
            for x in 0..16 {
                #[allow(clippy::cast_precision_loss)]
                let dx = (x - 8) as f32;
                #[allow(clippy::cast_precision_loss)]
                let dz = (z - 8) as f32;
                let h = 4.0 + 0.12 * (dx * dx + dz * dz);
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::LIMESTONE);
            }
        }

        let mut water = WaterField::from_world_chunks(&world);
        // Pour water high up on the rim at (2, 8).
        water.add_water(2, 8, 3.0);
        let initial_vol = water.total_volume();

        let cfg = WaterSimConfig::default();
        for _ in 0..160 {
            let _ = water.step(&world, 0.05, cfg);
        }

        // Volume conserved, rim drained, and basin center pooled deep water.
        assert!((water.total_volume() - initial_vol).abs() < 1e-3);
        assert!(water.depth_at(2, 8) < 0.05);
        assert!(
            water.depth_at(8, 8) > 0.25,
            "expected water pooled in basin center, got {}",
            water.depth_at(8, 8)
        );
    }

    #[test]
    fn water_spring_and_open_boundaries_drain_smoothly() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        // Sloped ramp tilting down toward +X.
        for z in 0..16 {
            for x in 0..16 {
                #[allow(clippy::cast_precision_loss)]
                let h = 10.0 - 0.35 * (x as f32);
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::SAND);
            }
        }

        let mut water = WaterField::from_world_chunks(&world);
        let cfg = WaterSimConfig {
            open_boundaries: true,
            ..WaterSimConfig::default()
        };
        let mut total_drained = 0.0_f32;
        for _ in 0..120 {
            water.add_spring(&world, 2.5, 8.0, 2.0, 0.4, 0.05);
            let r = water.step(&world, 0.05, cfg);
            total_drained += r.drained_volume;
        }

        // Flow velocity mid-ramp must point downslope (+X), and water must drain off +X edge.
        let vel = water.velocity_at(10, 8);
        assert!(vel[0] > 0.1, "expected +X downhill velocity, got {vel:?}");
        assert!(total_drained > 0.0, "expected open-boundary drainage");
    }

    #[test]
    fn water_evaporation_reduces_volume_and_reports_loss() {
        let world = make_flat_world(16, 1.0, 5.0);
        let mut water = WaterField::from_world_chunks(&world);
        water.add_rain(&world, 0.5);
        let initial = water.total_volume();

        let cfg = WaterSimConfig {
            evaporation_rate: 0.5,
            ..WaterSimConfig::default()
        };
        let mut total_evap = 0.0_f32;
        for _ in 0..20 {
            let r = water.step(&world, 0.1, cfg);
            total_evap += r.evaporated_volume;
        }

        assert!(water.total_volume() < initial * 0.5);
        assert!((water.total_volume() + total_evap - initial).abs() < 1e-2);
    }

    #[test]
    fn water_field_implements_moisture_field_for_soil_mechanics() {
        let world = make_flat_world(16, 1.0, 6.0);
        let mut water = WaterField::from_world_chunks(&world);
        water.add_water(5, 5, 0.5);
        let _ = water.step(&world, 0.01, WaterSimConfig::default());

        // Wet column (5, 5) has high moisture at surface; dry column (12, 12) has 0.
        assert!(water.sample(5.5, 6.0, 5.5) > 0.8);
        assert!(water.sample(5.5, 5.0, 5.5) > 0.3);
        assert!(water.sample(12.5, 6.0, 12.5) < 1e-4);
    }
}
