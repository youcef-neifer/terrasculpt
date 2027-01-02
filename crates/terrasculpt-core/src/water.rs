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

use crate::material::presets;
use crate::mechanics::MoistureField;
use crate::world::{CHUNK_SIZE, TerrainWorld};

/// Cardinal outflow flux indices within [`WaterField`]'s 4-way pipe array.
const DIR_LEFT: usize = 0; // -X
const DIR_RIGHT: usize = 1; // +X
const DIR_BACK: usize = 2; // -Z
const DIR_FRONT: usize = 3; // +Z

/// Physical state passed to a [`HydraulicFlowModel`] when computing directional
/// outflow discharge across a cell face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydraulicFluxContext {
    /// Previous directional outflow flux in m³/s.
    pub prev_flux: f32,
    /// Water surface elevation difference `h_src - h_dst` in meters.
    pub head_diff: f32,
    /// Source water column depth in meters.
    pub depth: f32,
    /// Effective flow depth across the cell face (`max(h_src, h_dst) - max(z_src, z_dst)`) in meters.
    pub face_depth: f32,
    /// Gravitational acceleration in m/s².
    pub gravity: f32,
    /// Cell spacing / flow length in meters.
    pub cell_size: f32,
    /// Effective Manning's bed-roughness coefficient `n` (s / m^(1/3)).
    pub roughness: f32,
    /// Multiplicative damping fallback in `[0.0, 1.0]` (used by legacy pipe models).
    pub damping: f32,
    /// Cross-sectional pipe scaling factor (used by legacy pipe models).
    pub pipe_area_scale: f32,
    /// Simulation timestep in seconds.
    pub dt: f32,
}

/// Pluggable hydraulic flow and bed-friction formula for [`WaterField`].
///
/// Allows callers to use the built-in physically grounded [`ManningFlowModel`]
/// (local-inertial Saint-Venant with semi-implicit Manning bed friction) or
/// inject any custom hydrological resistance/discharge equation via
/// [`WaterField::step_with_model`].
pub trait HydraulicFlowModel {
    /// Computes the updated non-negative outflow volumetric flux (m³/s) across a cell face.
    fn update_flux(&self, ctx: HydraulicFluxContext) -> f32;
}

/// Local-inertial Saint-Venant flow model with semi-implicit Manning bed friction
/// (Bates, Horritt & Fewtrell, 2010).
///
/// Updates unit discharge `q = Q / dx` as:
/// `q_new = (q_prev + g * h_f * dt * (dh / dx)) / (1 + g * dt * n^2 * |q_prev| / h_f^(7/3))`
///
/// This formulation is unconditionally stable for bed friction at shallow depths,
/// naturally slows thin sheet flow over rough topsoil/rock while preserving
/// momentum in deeper channels, and runs in sub-millisecond CPU time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManningFlowModel {
    /// Multiplier applied to per-material Manning's roughness `n` (default `1.0`).
    pub roughness_scale: f32,
    /// Minimum hydraulic depth floor in meters to avoid singular friction (default `0.01`).
    pub min_flow_depth: f32,
}

impl Default for ManningFlowModel {
    fn default() -> Self {
        Self {
            roughness_scale: 1.0,
            min_flow_depth: 0.01,
        }
    }
}

impl HydraulicFlowModel for ManningFlowModel {
    #[inline]
    fn update_flux(&self, ctx: HydraulicFluxContext) -> f32 {
        let cs = ctx.cell_size.max(1e-4);
        let dt = ctx.dt.max(1e-5);
        let h_f = ctx.face_depth.max(self.min_flow_depth.max(1e-4));
        let q_prev = (ctx.prev_flux / cs) * ctx.damping.clamp(0.0, 1.0);
        let slope = ctx.head_diff / cs;
        // Analytical 2D local-inertial CFL condition: g * h_f * dt^2 / dx^2 <= 0.24.
        // Leaves shallow/channelized flow completely untouched (g_eff == g) while
        // preventing checkerboard wave blowups in deep basins at large timesteps.
        let g_cfl = 0.24 * cs * cs / (h_f * dt * dt);
        let g_eff = ctx.gravity.min(g_cfl);
        let q_num = q_prev + g_eff * h_f * dt * slope;
        if q_num <= 0.0 {
            return 0.0;
        }
        let n = (ctx.roughness * self.roughness_scale).max(0.0);
        let denom = if n > 0.0 {
            let h_pow = h_f.powf(7.0 / 3.0).max(1e-6);
            1.0 + g_eff * dt * n * n * q_prev.abs() / h_pow
        } else {
            1.0
        };
        let q_raw = q_num / denom;
        let q_froude = h_f * (g_eff * h_f).sqrt();
        ((q_raw.min(q_froude)) * cs).max(0.0)
    }
}

/// Legacy uniform-damping virtual-pipe flow model (Mei, Decaudin & Hu, 2007).
///
/// Retained as an optional [`HydraulicFlowModel`] for callers that prefer
/// constant-damping pipe behavior or A/B benchmarking against [`ManningFlowModel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VirtualPipeFlowModel;

impl HydraulicFlowModel for VirtualPipeFlowModel {
    #[inline]
    fn update_flux(&self, ctx: HydraulicFluxContext) -> f32 {
        let cs = ctx.cell_size.max(1e-4);
        let pipe_area = ctx.pipe_area_scale.max(1e-4) * cs * cs;
        let flux_factor = ctx.dt * pipe_area * ctx.gravity / cs;
        (ctx.damping * ctx.prev_flux + flux_factor * ctx.head_diff).max(0.0)
    }
}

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
    /// Vertical infiltration rate in m/s at `permeability = 1.0` (`0.0` disables).
    pub infiltration_rate: f32,
    /// Lateral Darcy aquifer diffusivity in m²/s at `permeability = 1.0` (`0.0` disables).
    pub seepage_diffusivity: f32,
    /// Spring exfiltration rate (1/s) when groundwater rises above terrain height (`0.0` disables).
    pub spring_emergence_rate: f32,
    /// Effective subsurface pore storage fraction in `(0.05, 1.0]` (default `0.35`).
    pub aquifer_porosity: f32,
    /// Capillary fringe height above the aquifer water table in world units (default `2.5`).
    pub capillary_height: f32,
    /// When `true`, surface runoff entering sinkholes or cave portals drains into
    /// connected underground interval voids and pools on cave floors (default `true`).
    pub cave_drainage: bool,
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
            infiltration_rate: 0.0,
            seepage_diffusivity: 0.0,
            spring_emergence_rate: 0.0,
            aquifer_porosity: 0.35,
            capillary_height: 2.5,
            cave_drainage: true,
        }
    }
}

impl WaterSimConfig {
    /// Preset enabling coupled surface runoff, porous soil infiltration,
    /// lateral Darcy aquifer seepage, natural spring emergence, and cave flooding.
    #[must_use]
    pub const fn hydrological() -> Self {
        Self {
            gravity: 9.81,
            pipe_area: 1.0,
            pipe_length: 0.0,
            damping: 0.98,
            evaporation_rate: 0.0,
            open_boundaries: false,
            infiltration_rate: 0.25,
            seepage_diffusivity: 0.60,
            spring_emergence_rate: 1.2,
            aquifer_porosity: 0.35,
            capillary_height: 2.5,
            cave_drainage: true,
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
    /// Surface water volume infiltrated into the subsurface aquifer during this step.
    pub infiltrated_volume: f32,
    /// Subsurface aquifer water volume emerged back onto the surface as springs.
    pub emerged_volume: f32,
    /// Total water volume stored in the subsurface aquifer (`sum(gw * porosity) * cell_area`).
    pub aquifer_volume: f32,
    /// Total water volume currently pooled inside underground cave voids.
    pub cave_volume: f32,
    /// Surface runoff volume that drained into cave portals/sinkholes during this step.
    pub cave_inflow_volume: f32,
}

/// A single vertex in an extracted water surface mesh.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WaterMeshVertex {
    /// World-space `[x, y, z]` position on the water surface.
    pub position: [f32; 3],
    /// Outward-facing (`+Y`) unit surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Horizontal flow discharge velocity `[u, v]` in m/s.
    pub velocity: [f32; 2],
    /// Water column depth beneath this vertex in world units.
    pub depth: f32,
}

/// Indexed triangle mesh representing simulated surface pools, streams, and
/// flooded underground cavern pools extracted from a [`WaterField`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaterMeshBuffer {
    /// Water surface vertices.
    pub vertices: Vec<WaterMeshVertex>,
    /// Counter-clockwise upward-facing triangle indices (`3 * triangle_count`).
    pub indices: Vec<u32>,
}

impl WaterMeshBuffer {
    /// Creates an empty [`WaterMeshBuffer`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    /// Returns `true` if the mesh contains no triangles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Returns the number of triangles in the water mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Bounded 2D shallow-water virtual-pipe grid, coupled dynamic aquifer, and
/// underground cave-flooding layer synchronized with [`TerrainWorld`].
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
    /// Cached top-stratum hydraulic permeability per cell in `[0.0, 1.0]`.
    permeability: Vec<f32>,
    /// Cached top-stratum Manning's bed roughness `n` (s / m^(1/3)) per cell.
    roughness: Vec<f32>,
    /// Subsurface aquifer water-table elevation `y_gw(x, z)` in world units.
    groundwater: Vec<f32>,
    /// Reusable scratch buffer for conservative Darcy seepage deltas.
    groundwater_scratch: Vec<f32>,
    /// Cached capillary fringe height for [`MoistureField::sample`].
    capillary_height: f32,
    /// Cached underground cave-void floor elevation (`f32::NAN` if no cave void).
    cave_floor: Vec<f32>,
    /// Cached underground cave-void ceiling elevation (`f32::NAN` if no cave void).
    cave_ceiling: Vec<f32>,
    /// Underground water depth pooled on `cave_floor` in world units.
    cave_depth: Vec<f32>,
    /// Underground 4-way pipe outflow fluxes `[L, R, B, F]` in m³/s.
    cave_flux: Vec<[f32; 4]>,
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
            permeability: vec![0.2; count],
            roughness: vec![0.035; count],
            groundwater: vec![0.0; count],
            groundwater_scratch: vec![0.0; count],
            capillary_height: 2.5,
            cave_floor: vec![f32::NAN; count],
            cave_ceiling: vec![f32::NAN; count],
            cave_depth: vec![0.0; count],
            cave_flux: vec![[0.0; 4]; count],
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

    /// Returns the 4-way cardinal outflow fluxes `[Left(-X), Right(+X), Back(-Z), Front(+Z)]`
    /// in m³/s at column `(cx, cz)`, or `[0.0; 4]` if out of bounds.
    #[must_use]
    pub fn flux_at(&self, cx: i32, cz: i32) -> [f32; 4] {
        self.index_of(cx, cz).map_or([0.0; 4], |idx| self.flux[idx])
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

    /// Returns the subsurface aquifer water-table elevation at column `(cx, cz)`.
    #[must_use]
    pub fn aquifer_at(&self, cx: i32, cz: i32) -> f32 {
        self.index_of(cx, cz)
            .map_or(0.0, |idx| self.groundwater[idx])
    }

    /// Initializes the entire subsurface aquifer to a uniform elevation `water_level`.
    pub fn set_aquifer_level(&mut self, water_level: f32) {
        let level = if water_level.is_finite() {
            water_level.max(0.0)
        } else {
            0.0
        };
        self.groundwater.fill(level);
    }

    /// Sets the subsurface aquifer water-table elevation at column `(cx, cz)`.
    pub fn set_aquifer_at(&mut self, cx: i32, cz: i32, water_level: f32) {
        if !water_level.is_finite() {
            return;
        }
        if let Some(idx) = self.index_of(cx, cz) {
            self.groundwater[idx] = water_level.max(0.0);
        }
    }

    /// Returns total subsurface water volume stored in the aquifer for `porosity`.
    #[must_use]
    pub fn aquifer_volume(&self, porosity: f32) -> f32 {
        let p = if porosity.is_finite() {
            porosity.clamp(0.05, 1.0)
        } else {
            0.35
        };
        let area = self.cell_size * self.cell_size;
        let sum: f32 = self.groundwater.iter().copied().sum();
        sum * p * area
    }

    /// Returns the underground cave-floor water depth at column `(cx, cz)`, or
    /// `0.0` if out of bounds or if the column contains no cave void.
    #[must_use]
    pub fn cave_depth_at(&self, cx: i32, cz: i32) -> f32 {
        self.index_of(cx, cz)
            .map_or(0.0, |idx| self.cave_depth[idx])
    }

    /// Returns the underground cave water surface elevation `cave_floor + cave_depth`
    /// at `(cx, cz)` if the column has a flooded cave void.
    #[must_use]
    pub fn cave_water_surface_y(&self, cx: i32, cz: i32) -> Option<f32> {
        let idx = self.index_of(cx, cz)?;
        let floor = self.cave_floor[idx];
        let d = self.cave_depth[idx];
        if floor.is_finite() && d > 1e-6 {
            Some(floor + d)
        } else {
            None
        }
    }

    /// Returns total water volume currently pooled inside underground cave voids.
    #[must_use]
    pub fn cave_volume(&self) -> f32 {
        let area = self.cell_size * self.cell_size;
        let sum: f32 = self.cave_depth.iter().copied().sum();
        sum * area
    }

    /// Adds `depth_m` of water directly onto the underground cave floor at `(cx, cz)`
    /// (clamped to the void's ceiling headroom if a cave void exists).
    pub fn add_cave_water(&mut self, cx: i32, cz: i32, depth_m: f32) {
        if !depth_m.is_finite() || depth_m <= 0.0 {
            return;
        }
        if let Some(idx) = self.index_of(cx, cz) {
            let floor = self.cave_floor[idx];
            let ceil = self.cave_ceiling[idx];
            if floor.is_finite() && ceil.is_finite() && ceil > floor {
                self.cave_depth[idx] = (self.cave_depth[idx] + depth_m).min(ceil - floor);
            }
        }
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

    /// Advances the coupled hydrological simulation by `dt` seconds against
    /// `world` using the default local-inertial [`ManningFlowModel`].
    pub fn step(
        &mut self,
        world: &TerrainWorld,
        dt: f32,
        config: WaterSimConfig,
    ) -> WaterStepReport {
        self.step_with_model(world, dt, config, &ManningFlowModel::default())
    }

    /// Advances the coupled hydrological simulation by `dt` seconds against
    /// `world` using a caller-supplied [`HydraulicFlowModel`] formula.
    #[allow(clippy::too_many_lines)]
    pub fn step_with_model<M: HydraulicFlowModel + ?Sized>(
        &mut self,
        world: &TerrainWorld,
        dt: f32,
        config: WaterSimConfig,
        flow_model: &M,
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
        let pipe_area_scale = if config.pipe_area.is_finite() && config.pipe_area > 0.0 {
            config.pipe_area
        } else {
            1.0
        };
        let pipe_area = pipe_area_scale * cell_area;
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

        // 1. Update 4-way outflow fluxes via the pluggable HydraulicFlowModel with CFL scaling.
        for lz in 0..length {
            for lx in 0..width {
                let idx = lz * width + lx;
                let d_cur = self.depth[idx];
                if d_cur <= 1e-7 {
                    self.flux[idx] = [0.0; 4];
                    continue;
                }
                let z_cur = self.terrain_height[idx];
                let h_cur = z_cur + d_cur;
                let rough_cur = self.roughness[idx];
                let mut flux = self.flux[idx];

                let compute_face = |prev_flux: f32, nb_opt: Option<usize>| -> f32 {
                    if let Some(nb) = nb_opt {
                        let z_nb = self.terrain_height[nb];
                        let h_nb = z_nb + self.depth[nb];
                        let head_diff = h_cur - h_nb;
                        let face_depth = (h_cur.max(h_nb) - z_cur.max(z_nb)).max(0.0);
                        let roughness = f32::midpoint(rough_cur, self.roughness[nb]);
                        flow_model.update_flux(HydraulicFluxContext {
                            prev_flux,
                            head_diff,
                            depth: d_cur,
                            face_depth,
                            gravity,
                            cell_size: pipe_len,
                            roughness,
                            damping,
                            pipe_area_scale,
                            dt,
                        })
                    } else if config.open_boundaries {
                        flow_model.update_flux(HydraulicFluxContext {
                            prev_flux,
                            head_diff: d_cur,
                            depth: d_cur,
                            face_depth: d_cur,
                            gravity,
                            cell_size: pipe_len,
                            roughness: rough_cur,
                            damping,
                            pipe_area_scale,
                            dt,
                        })
                    } else {
                        0.0
                    }
                };

                flux[DIR_LEFT] = compute_face(flux[DIR_LEFT], (lx > 0).then(|| idx - 1));
                flux[DIR_RIGHT] = compute_face(flux[DIR_RIGHT], (lx + 1 < width).then(|| idx + 1));
                flux[DIR_BACK] = compute_face(flux[DIR_BACK], (lz > 0).then(|| idx - width));
                flux[DIR_FRONT] =
                    compute_face(flux[DIR_FRONT], (lz + 1 < length).then(|| idx + width));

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

                let speed = (vel_x * vel_x + vel_z * vel_z).sqrt();
                if speed > max_speed {
                    max_speed = speed;
                }
            }
        }

        // 3. Subsurface infiltration, lateral Darcy seepage, and natural spring emergence.
        let porosity = if config.aquifer_porosity.is_finite() {
            config.aquifer_porosity.clamp(0.05, 1.0)
        } else {
            0.35
        };
        if config.capillary_height.is_finite() && config.capillary_height >= 0.0 {
            self.capillary_height = config.capillary_height;
        }
        let (infiltrated_vol, emerged_vol) =
            self.step_subsurface_hydrology(dt, config, porosity, cell_area);

        // 4. Sinkhole/portal drainage, underground cave pipe flow, and aquifer-to-cavern seepage.
        let cave_inflow_vol = if config.cave_drainage {
            self.step_cave_water(dt, config, flux_factor, damping, porosity, cell_area)
        } else {
            0.0
        };

        // Recompute final surface + aquifer + cave totals after all exchanges.
        let mut total_vol = 0.0_f32;
        let mut max_depth = 0.0_f32;
        let mut gw_sum = 0.0_f32;
        let mut cave_sum = 0.0_f32;
        for idx in 0..self.depth.len() {
            let d = self.depth[idx];
            total_vol += d * cell_area;
            if d > max_depth {
                max_depth = d;
            }
            gw_sum += self.groundwater[idx];
            cave_sum += self.cave_depth[idx];
        }

        WaterStepReport {
            total_volume: total_vol,
            max_depth,
            max_speed,
            evaporated_volume: evaporated_vol,
            drained_volume: drained_vol,
            infiltrated_volume: infiltrated_vol,
            emerged_volume: emerged_vol,
            aquifer_volume: gw_sum * porosity * cell_area,
            cave_volume: cave_sum * cell_area,
            cave_inflow_volume: cave_inflow_vol,
        }
    }

    fn step_subsurface_hydrology(
        &mut self,
        dt: f32,
        config: WaterSimConfig,
        porosity: f32,
        cell_area: f32,
    ) -> (f32, f32) {
        let infil_rate = if config.infiltration_rate.is_finite() {
            config.infiltration_rate.max(0.0)
        } else {
            0.0
        };
        let seepage_diff = if config.seepage_diffusivity.is_finite() {
            config.seepage_diffusivity.max(0.0)
        } else {
            0.0
        };
        let spring_rate = if config.spring_emergence_rate.is_finite() {
            config.spring_emergence_rate.max(0.0)
        } else {
            0.0
        };
        if infil_rate == 0.0 && seepage_diff == 0.0 && spring_rate == 0.0 {
            return (0.0, 0.0);
        }

        let mut infiltrated_vol = 0.0_f32;
        let mut emerged_vol = 0.0_f32;

        // 3a. Surface-to-aquifer porous infiltration.
        if infil_rate > 0.0 {
            for idx in 0..self.depth.len() {
                let d_cur = self.depth[idx];
                let head_room = self.terrain_height[idx] - self.groundwater[idx];
                if d_cur <= 1e-7 || head_room <= 1e-5 {
                    continue;
                }
                let perm = self.permeability[idx];
                if perm <= 0.0 {
                    continue;
                }
                let max_absorb = head_room * porosity;
                let infil_d = (infil_rate * perm * dt).min(d_cur).min(max_absorb);
                if infil_d > 0.0 {
                    self.depth[idx] = (d_cur - infil_d).max(0.0);
                    self.groundwater[idx] += infil_d / porosity;
                    infiltrated_vol += infil_d * cell_area;
                }
            }
        }

        // 3b. Conservative lateral Darcy seepage along interior grid edges.
        if seepage_diff > 0.0 {
            self.groundwater_scratch.fill(0.0);
            let width = self.width;
            let length = self.length;
            let coeff = seepage_diff * dt / cell_area;

            for lz in 0..length {
                for lx in 0..width {
                    let idx = lz * width + lx;
                    // +X edge
                    if lx + 1 < width {
                        let nb = idx + 1;
                        let k_eff = f32::midpoint(self.permeability[idx], self.permeability[nb]);
                        let alpha = (coeff * k_eff).min(0.20);
                        let transfer = alpha * (self.groundwater[idx] - self.groundwater[nb]);
                        self.groundwater_scratch[idx] -= transfer;
                        self.groundwater_scratch[nb] += transfer;
                    }
                    // +Z edge
                    if lz + 1 < length {
                        let nb = idx + width;
                        let k_eff = f32::midpoint(self.permeability[idx], self.permeability[nb]);
                        let alpha = (coeff * k_eff).min(0.20);
                        let transfer = alpha * (self.groundwater[idx] - self.groundwater[nb]);
                        self.groundwater_scratch[idx] -= transfer;
                        self.groundwater_scratch[nb] += transfer;
                    }
                }
            }

            for (gw, &delta) in self
                .groundwater
                .iter_mut()
                .zip(self.groundwater_scratch.iter())
            {
                *gw = (*gw + delta).max(0.0);
            }
        }

        // 3c. Natural spring emergence where groundwater rises above carved terrain.
        if spring_rate > 0.0 {
            let emerge_frac = (1.0 - (-spring_rate * dt).exp()).clamp(0.0, 1.0);
            for idx in 0..self.depth.len() {
                let excess = self.groundwater[idx] - self.terrain_height[idx];
                if excess > 1e-5 {
                    let emerge_h = excess * emerge_frac;
                    let surface_d = emerge_h * porosity;
                    self.groundwater[idx] = (self.groundwater[idx] - emerge_h).max(0.0);
                    self.depth[idx] += surface_d;
                    emerged_vol += surface_d * cell_area;
                }
            }
        }

        (infiltrated_vol, emerged_vol)
    }

    #[allow(clippy::too_many_lines)]
    fn step_cave_water(
        &mut self,
        dt: f32,
        config: WaterSimConfig,
        flux_factor: f32,
        damping: f32,
        porosity: f32,
        cell_area: f32,
    ) -> f32 {
        let width = self.width;
        let length = self.length;
        let mut cave_inflow_vol = 0.0_f32;

        // 4a. Bidirectional sinkhole / cave-portal exchange between open surface
        //     columns and adjacent underground cave voids.
        let portal_alpha = (dt * 4.0).clamp(0.0, 0.25);
        for lz in 0..length {
            for lx in 0..width {
                let idx = lz * width + lx;
                if lx + 1 < width {
                    cave_inflow_vol +=
                        self.exchange_portal_pair(idx, idx + 1, portal_alpha, cell_area);
                }
                if lz + 1 < length {
                    cave_inflow_vol +=
                        self.exchange_portal_pair(idx, idx + width, portal_alpha, cell_area);
                }
            }
        }

        // 4b. Underground cave-to-cave virtual-pipe shallow-water flow.
        for lz in 0..length {
            for lx in 0..width {
                let idx = lz * width + lx;
                let floor = self.cave_floor[idx];
                let d_cur = self.cave_depth[idx];
                if !floor.is_finite() || d_cur <= 1e-7 {
                    self.cave_flux[idx] = [0.0; 4];
                    continue;
                }
                let ceil = self.cave_ceiling[idx];
                let h_cur = floor + d_cur;
                let mut flux = self.cave_flux[idx];

                let neighbors = [
                    (DIR_LEFT, if lx > 0 { Some(idx - 1) } else { None }),
                    (DIR_RIGHT, if lx + 1 < width { Some(idx + 1) } else { None }),
                    (DIR_BACK, if lz > 0 { Some(idx - width) } else { None }),
                    (
                        DIR_FRONT,
                        if lz + 1 < length {
                            Some(idx + width)
                        } else {
                            None
                        },
                    ),
                ];

                for (dir, nb_opt) in neighbors {
                    flux[dir] = if let Some(nb) = nb_opt {
                        let nb_floor = self.cave_floor[nb];
                        let nb_ceil = self.cave_ceiling[nb];
                        if nb_floor.is_finite() && floor < nb_ceil && nb_floor < ceil {
                            let nb_headroom = (nb_ceil - nb_floor - self.cave_depth[nb]).max(0.0);
                            if nb_headroom > 1e-6 {
                                let dh = h_cur - (nb_floor + self.cave_depth[nb]);
                                let raw = (damping * flux[dir] + flux_factor * dh).max(0.0);
                                // Cap pipe outflow to destination ceiling headroom for strict mass conservation.
                                raw.min((nb_headroom * cell_area) / (4.0 * dt))
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                }

                let out_vol = (flux[0] + flux[1] + flux[2] + flux[3]) * dt;
                let max_vol = d_cur * cell_area;
                if out_vol > max_vol && out_vol > 1e-12 {
                    let scale = (max_vol / out_vol).min(1.0);
                    flux[0] *= scale;
                    flux[1] *= scale;
                    flux[2] *= scale;
                    flux[3] *= scale;
                }
                self.cave_flux[idx] = flux;
            }
        }

        for lz in 0..length {
            for lx in 0..width {
                let idx = lz * width + lx;
                let floor = self.cave_floor[idx];
                if !floor.is_finite() {
                    continue;
                }
                let max_h = (self.cave_ceiling[idx] - floor).max(0.0);
                let flux = self.cave_flux[idx];
                let in_l = if lx > 0 {
                    self.cave_flux[idx - 1][DIR_RIGHT]
                } else {
                    0.0
                };
                let in_r = if lx + 1 < width {
                    self.cave_flux[idx + 1][DIR_LEFT]
                } else {
                    0.0
                };
                let in_b = if lz > 0 {
                    self.cave_flux[idx - width][DIR_FRONT]
                } else {
                    0.0
                };
                let in_f = if lz + 1 < length {
                    self.cave_flux[idx + width][DIR_BACK]
                } else {
                    0.0
                };
                let inflow = in_l + in_r + in_b + in_f;
                let outflow = flux[0] + flux[1] + flux[2] + flux[3];
                self.cave_depth[idx] =
                    (self.cave_depth[idx] + dt * (inflow - outflow) / cell_area).clamp(0.0, max_h);
            }
        }

        // 4c. Subsurface aquifer seepage into deep underground caverns.
        if config.spring_emergence_rate.is_finite() && config.spring_emergence_rate > 0.0 {
            let seep_frac = (1.0 - (-config.spring_emergence_rate * dt).exp()).clamp(0.0, 1.0);
            for idx in 0..self.cave_depth.len() {
                let floor = self.cave_floor[idx];
                if !floor.is_finite() {
                    continue;
                }
                let ceil = self.cave_ceiling[idx];
                let target = self.groundwater[idx].min(ceil);
                let water_y = floor + self.cave_depth[idx];
                let excess = target - water_y;
                if excess > 1e-5 {
                    let headroom = (ceil - water_y).max(0.0);
                    let add_d = (excess * seep_frac * porosity).min(headroom);
                    if add_d > 0.0 {
                        self.cave_depth[idx] += add_d;
                        self.groundwater[idx] = (self.groundwater[idx] - add_d / porosity).max(0.0);
                    }
                }
            }
        }

        cave_inflow_vol
    }

    #[inline]
    fn exchange_portal_pair(&mut self, a: usize, b: usize, alpha: f32, cell_area: f32) -> f32 {
        let a_has_cave = self.cave_floor[a].is_finite();
        let b_has_cave = self.cave_floor[b].is_finite();
        if a_has_cave == b_has_cave {
            return 0.0;
        }
        let (open_idx, cave_idx) = if a_has_cave { (b, a) } else { (a, b) };
        let open_h = self.terrain_height[open_idx];
        let cave_floor = self.cave_floor[cave_idx];
        let cave_ceil = self.cave_ceiling[cave_idx];

        // Open surface must drop below the cave overhang ceiling to connect to the portal.
        if open_h >= cave_ceil {
            return 0.0;
        }

        let w_open = open_h + self.depth[open_idx];
        let w_cave = cave_floor + self.cave_depth[cave_idx];
        let dh = w_open - w_cave;
        if dh > 1e-6 && self.depth[open_idx] > 1e-7 {
            let headroom = (cave_ceil - w_cave).max(0.0);
            let move_d = (alpha * dh).min(self.depth[open_idx]).min(headroom);
            if move_d > 0.0 {
                self.depth[open_idx] -= move_d;
                self.cave_depth[cave_idx] += move_d;
                return move_d * cell_area;
            }
        } else if dh < -1e-6 && self.cave_depth[cave_idx] > 1e-7 {
            let move_d = (alpha * (-dh)).min(self.cave_depth[cave_idx]);
            if move_d > 0.0 {
                self.cave_depth[cave_idx] -= move_d;
                self.depth[open_idx] += move_d;
            }
        }
        0.0
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn sync_terrain_heights(&mut self, world: &TerrainWorld) {
        let mats = world.materials();
        for lz in 0..self.length {
            let cz = self.origin_z + lz as i32;
            for lx in 0..self.width {
                let cx = self.origin_x + lx as i32;
                let idx = lz * self.width + lx;
                if let Some(col) = world.column(cx, cz)
                    && let Some(top_iv) = col.intervals().last()
                {
                    self.terrain_height[idx] = top_iv.y_max;
                    self.permeability[idx] = mats
                        .get(top_iv.material)
                        .map_or(0.2, |props| props.permeability);
                    self.roughness[idx] = match top_iv.material {
                        presets::CLAY => 0.024,
                        presets::SAND => 0.028,
                        presets::LIMESTONE => 0.036,
                        presets::GRANITE | presets::BEDROCK => 0.042,
                        presets::TOPSOIL => 0.055,
                        _ => 0.035,
                    };

                    // Locate the lowest underground air void between consecutive solid intervals.
                    let mut found_void = None;
                    for pair in col.intervals().windows(2) {
                        if pair[1].y_min - pair[0].y_max > 1e-3 {
                            found_void = Some((pair[0].y_max, pair[1].y_min));
                            break;
                        }
                    }
                    if let Some((floor, ceil)) = found_void {
                        self.cave_floor[idx] = floor;
                        self.cave_ceiling[idx] = ceil;
                        self.cave_depth[idx] = self.cave_depth[idx].clamp(0.0, ceil - floor);
                    } else {
                        self.cave_floor[idx] = f32::NAN;
                        self.cave_ceiling[idx] = f32::NAN;
                        self.cave_depth[idx] = 0.0;
                        self.cave_flux[idx] = [0.0; 4];
                    }
                } else {
                    self.terrain_height[idx] = 0.0;
                    self.permeability[idx] = 0.0;
                    self.cave_floor[idx] = f32::NAN;
                    self.cave_ceiling[idx] = f32::NAN;
                    self.cave_depth[idx] = 0.0;
                    self.cave_flux[idx] = [0.0; 4];
                }
            }
        }
    }

    /// Extracts a closed, watertight **3D volumetric** water mesh using on-the-fly
    /// **Surface Nets** over a transient narrow-band 3D signed distance field of
    /// all wet surface pools/streams (`depth >= min_depth`) and flooded underground
    /// caverns (`cave_depth >= min_depth`).
    ///
    /// Produces smooth organic 3D shorelines, rounded water volume walls, and real
    /// vertical thickness from bed to surface—matching `TerraSculpt`'s Surface Nets
    /// terrain extractor with zero persistent 3D voxel memory.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    pub fn extract_mesh(&self, min_depth: f32) -> WaterMeshBuffer {
        const NO_VERT: u32 = u32::MAX;
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ];
        const CORNERS_F: [[f32; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        const EDGES: [[usize; 2]; 12] = [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7],
            [0, 2],
            [1, 3],
            [4, 6],
            [5, 7],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];

        let mut out = WaterMeshBuffer::new();
        if self.is_empty() {
            return out;
        }
        let thresh = if min_depth.is_finite() {
            min_depth.max(1e-5)
        } else {
            1e-3
        };

        let cs = self.cell_size;
        let vy = (cs * 0.5).clamp(0.125, 0.25);
        let min_slab = vy * 1.25;

        // 1. Find tight 3D bounding box of all active wet surface & cave water spans.
        let mut min_lx = self.width;
        let mut max_lx = 0usize;
        let mut min_lz = self.length;
        let mut max_lz = 0usize;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut any_wet = false;

        for lz in 0..self.length {
            for lx in 0..self.width {
                let idx = lz * self.width + lx;
                let mut col_wet = false;
                if self.depth[idx] >= thresh {
                    let top = self.terrain_height[idx] + self.depth[idx];
                    let bot = self.terrain_height[idx].min(top - min_slab);
                    min_y = min_y.min(bot);
                    max_y = max_y.max(top);
                    col_wet = true;
                }
                if self.cave_floor[idx].is_finite() && self.cave_depth[idx] >= thresh {
                    let top = self.cave_floor[idx] + self.cave_depth[idx];
                    let bot = self.cave_floor[idx].min(top - min_slab);
                    min_y = min_y.min(bot);
                    max_y = max_y.max(top);
                    col_wet = true;
                }
                if col_wet {
                    any_wet = true;
                    min_lx = min_lx.min(lx);
                    max_lx = max_lx.max(lx);
                    min_lz = min_lz.min(lz);
                    max_lz = max_lz.max(lz);
                }
            }
        }
        if !any_wet || !min_y.is_finite() || !max_y.is_finite() {
            return out;
        }

        // 2. Build a transient padded 3D water SDF grid over only the active wet region.
        let pad_xz = 2i32;
        let x_start = (self.origin_x + min_lx as i32) - pad_xz;
        let x_end = (self.origin_x + max_lx as i32 + 1) + pad_xz;
        let z_start = (self.origin_z + min_lz as i32) - pad_xz;
        let z_end = (self.origin_z + max_lz as i32 + 1) + pad_xz;
        let y_start = (min_y / vy).floor() as i32 - 2;
        let y_end = (max_y / vy).ceil() as i32 + 2;

        let nx = (x_end - x_start + 1).max(3) as usize;
        let ny = (y_end - y_start + 1).max(3) as usize;
        let nz = (z_end - z_start + 1).max(3) as usize;

        let origin_x = (x_start as f32 + 0.5) * cs;
        let origin_y = y_start as f32 * vy;
        let origin_z = (z_start as f32 + 0.5) * cs;
        let band = (1.5 * cs).max(vy * 2.0);

        // Precompute 1-ring shoreline bank extensions so water planes extend
        // horizontally into rising terrain banks and cavern walls instead of
        // pulling inward with serrated wet/dry steps.
        let cell_count = self.width * self.length;
        let mut bank_surf_top = vec![f32::NAN; cell_count];
        let mut bank_cave_top = vec![f32::NAN; cell_count];
        for lz in 0..self.length {
            for lx in 0..self.width {
                let idx = lz * self.width + lx;
                let mut surf_sum = 0.0_f32;
                let mut surf_cnt = 0u32;
                let mut cave_sum = 0.0_f32;
                let mut cave_cnt = 0u32;
                let check_nb = |nb: usize,
                                s_sum: &mut f32,
                                s_cnt: &mut u32,
                                c_sum: &mut f32,
                                c_cnt: &mut u32| {
                    if self.depth[idx] < thresh && self.depth[nb] >= thresh {
                        let w_top = self.terrain_height[nb] + self.depth[nb];
                        if self.terrain_height[idx] > w_top + 0.05 * cs {
                            *s_sum += w_top;
                            *s_cnt += 1;
                        }
                    }
                    let cur_has_cave =
                        self.cave_floor[idx].is_finite() && self.cave_depth[idx] >= thresh;
                    if !cur_has_cave
                        && self.cave_floor[nb].is_finite()
                        && self.cave_depth[nb] >= thresh
                    {
                        let c_top = self.cave_floor[nb] + self.cave_depth[nb];
                        let is_wall_or_bank = !self.cave_floor[idx].is_finite()
                            || self.cave_floor[idx] > c_top + 0.05 * cs;
                        if is_wall_or_bank {
                            *c_sum += c_top;
                            *c_cnt += 1;
                        }
                    }
                };
                if lx > 0 {
                    check_nb(
                        idx - 1,
                        &mut surf_sum,
                        &mut surf_cnt,
                        &mut cave_sum,
                        &mut cave_cnt,
                    );
                }
                if lx + 1 < self.width {
                    check_nb(
                        idx + 1,
                        &mut surf_sum,
                        &mut surf_cnt,
                        &mut cave_sum,
                        &mut cave_cnt,
                    );
                }
                if lz > 0 {
                    check_nb(
                        idx - self.width,
                        &mut surf_sum,
                        &mut surf_cnt,
                        &mut cave_sum,
                        &mut cave_cnt,
                    );
                }
                if lz + 1 < self.length {
                    check_nb(
                        idx + self.width,
                        &mut surf_sum,
                        &mut surf_cnt,
                        &mut cave_sum,
                        &mut cave_cnt,
                    );
                }
                if surf_cnt > 0 {
                    bank_surf_top[idx] = surf_sum / surf_cnt as f32;
                }
                if cave_cnt > 0 {
                    bank_cave_top[idx] = cave_sum / cave_cnt as f32;
                }
            }
        }

        let mut sdf = vec![band; nx * nz * ny];
        for sz in 0..nz {
            let wz = origin_z + sz as f32 * cs;
            let fz = wz / cs - 0.5;
            let z0 = fz.floor() as i32;
            let tz = (fz - z0 as f32).clamp(0.0, 1.0);
            for sx in 0..nx {
                let wx = origin_x + sx as f32 * cs;
                let fx = wx / cs - 0.5;
                let x0 = fx.floor() as i32;
                let tx = (fx - x0 as f32).clamp(0.0, 1.0);

                let c_idxs = [
                    self.index_of(x0, z0),
                    self.index_of(x0 + 1, z0),
                    self.index_of(x0, z0 + 1),
                    self.index_of(x0 + 1, z0 + 1),
                ];
                let col_base = (sz * nx + sx) * ny;
                for sy in 0..ny {
                    let wy = origin_y + sy as f32 * vy;
                    let v00 = self.column_water_sdf(
                        c_idxs[0],
                        wy,
                        thresh,
                        min_slab,
                        band,
                        &bank_surf_top,
                        &bank_cave_top,
                    );
                    let v10 = self.column_water_sdf(
                        c_idxs[1],
                        wy,
                        thresh,
                        min_slab,
                        band,
                        &bank_surf_top,
                        &bank_cave_top,
                    );
                    let v01 = self.column_water_sdf(
                        c_idxs[2],
                        wy,
                        thresh,
                        min_slab,
                        band,
                        &bank_surf_top,
                        &bank_cave_top,
                    );
                    let v11 = self.column_water_sdf(
                        c_idxs[3],
                        wy,
                        thresh,
                        min_slab,
                        band,
                        &bank_surf_top,
                        &bank_cave_top,
                    );
                    let dx0 = v00 + (v10 - v00) * tx;
                    let dx1 = v01 + (v11 - v01) * tx;
                    sdf[col_base + sy] = dx0 + (dx1 - dx0) * tz;
                }
            }
        }

        let sample_grid =
            |sx: usize, sy: usize, sz: usize| -> f32 { sdf[(sz * nx + sx) * ny + sy] };
        let grid_grad = |sx: usize, sy: usize, sz: usize| -> [f32; 3] {
            let x0 = sx.saturating_sub(1);
            let x1 = (sx + 1).min(nx - 1);
            let y0 = sy.saturating_sub(1);
            let y1 = (sy + 1).min(ny - 1);
            let z0 = sz.saturating_sub(1);
            let z1 = (sz + 1).min(nz - 1);
            let gx = (sample_grid(x1, sy, sz) - sample_grid(x0, sy, sz)) / cs;
            let gy = (sample_grid(sx, y1, sz) - sample_grid(sx, y0, sz)) / vy;
            let gz = (sample_grid(sx, sy, z1) - sample_grid(sx, sy, z0)) / cs;
            let len = (gx * gx + gy * gy + gz * gz).sqrt();
            if len > 1e-6 && len.is_finite() {
                [gx / len, gy / len, gz / len]
            } else {
                [0.0, 1.0, 0.0]
            }
        };

        // 3. Surface Nets Pass 1: Place one dual vertex per sign-changing 3D cell.
        let cx_count = nx - 1;
        let cy_count = ny - 1;
        let cz_count = nz - 1;
        let mut cell_to_vert = vec![NO_VERT; cx_count * cy_count * cz_count];

        for cz in 0..cz_count {
            for cx in 0..cx_count {
                let col_base = (cz * cx_count + cx) * cy_count;
                for cy in 0..cy_count {
                    let mut d = [0.0_f32; 8];
                    let mut mask = 0u8;
                    for (i, &[ox, oy, oz]) in CORNERS.iter().enumerate() {
                        let val = sample_grid(cx + ox, cy + oy, cz + oz);
                        d[i] = val;
                        if val < 0.0 {
                            mask |= 1u8 << i;
                        }
                    }
                    if mask == 0 || mask == 0xFF {
                        continue;
                    }

                    let mut sum = [0.0_f32; 3];
                    let mut crossings = 0u32;
                    for &[a, b] in &EDGES {
                        if (d[a] < 0.0) != (d[b] < 0.0) {
                            let denom = d[a] - d[b];
                            let t = if denom.abs() > 1e-12 {
                                (d[a] / denom).clamp(0.0, 1.0)
                            } else {
                                0.5
                            };
                            let pa = CORNERS_F[a];
                            let pb = CORNERS_F[b];
                            sum[0] += pa[0] + (pb[0] - pa[0]) * t;
                            sum[1] += pa[1] + (pb[1] - pa[1]) * t;
                            sum[2] += pa[2] + (pb[2] - pa[2]) * t;
                            crossings += 1;
                        }
                    }
                    if crossings == 0 {
                        continue;
                    }

                    let inv = 1.0 / (crossings as f32);
                    let lx = (sum[0] * inv).clamp(0.0, 1.0);
                    let ly = (sum[1] * inv).clamp(0.0, 1.0);
                    let lz = (sum[2] * inv).clamp(0.0, 1.0);

                    let wx = origin_x + (cx as f32 + lx) * cs;
                    let wy = origin_y + (cy as f32 + ly) * vy;
                    let wz = origin_z + (cz as f32 + lz) * cs;

                    // Trilinear analytical ∇SDF normal.
                    let mut n = [0.0_f32; 3];
                    for &[ox, oy, oz] in &CORNERS {
                        let w_x = if ox == 0 { 1.0 - lx } else { lx };
                        let w_y = if oy == 0 { 1.0 - ly } else { ly };
                        let w_z = if oz == 0 { 1.0 - lz } else { lz };
                        let weight = w_x * w_y * w_z;
                        let g = grid_grad(cx + ox, cy + oy, cz + oz);
                        n[0] += g[0] * weight;
                        n[1] += g[1] * weight;
                        n[2] += g[2] * weight;
                    }
                    let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    let normal = if n_len > 1e-6 && n_len.is_finite() {
                        [n[0] / n_len, n[1] / n_len, n[2] / n_len]
                    } else {
                        [0.0, 1.0, 0.0]
                    };

                    let (depth, velocity) = self.sample_water_attributes(wx, wy, wz, thresh);
                    if let Ok(vid) = u32::try_from(out.vertices.len()) {
                        out.vertices.push(WaterMeshVertex {
                            position: [wx, wy, wz],
                            normal,
                            velocity,
                            depth,
                        });
                        cell_to_vert[col_base + cy] = vid;
                    }
                }
            }
        }

        if out.vertices.is_empty() {
            return out;
        }

        // 4. Surface Nets Pass 2: Emit closed, outward-wound quads across crossing edges.
        let lookup = |cx: usize, cy: usize, cz: usize| -> u32 {
            cell_to_vert[(cz * cx_count + cx) * cy_count + cy]
        };
        let mut emit_quad = |ids: [u32; 4], flip: bool| {
            if ids[0] == NO_VERT || ids[1] == NO_VERT || ids[2] == NO_VERT || ids[3] == NO_VERT {
                return;
            }
            let q = if flip {
                [ids[0], ids[3], ids[2], ids[1]]
            } else {
                ids
            };
            out.indices
                .extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        };

        // X-aligned edges
        for z in 1..(nz - 1) {
            for x in 0..(nx - 1) {
                for y in 1..(ny - 1) {
                    let d0 = sample_grid(x, y, z);
                    let d1 = sample_grid(x + 1, y, z);
                    if (d0 < 0.0) != (d1 < 0.0) {
                        emit_quad(
                            [
                                lookup(x, y - 1, z - 1),
                                lookup(x, y, z - 1),
                                lookup(x, y, z),
                                lookup(x, y - 1, z),
                            ],
                            d0 >= 0.0,
                        );
                    }
                }
            }
        }

        // Y-aligned edges
        for z in 1..(nz - 1) {
            for x in 1..(nx - 1) {
                for y in 0..(ny - 1) {
                    let d0 = sample_grid(x, y, z);
                    let d1 = sample_grid(x, y + 1, z);
                    if (d0 < 0.0) != (d1 < 0.0) {
                        emit_quad(
                            [
                                lookup(x - 1, y, z - 1),
                                lookup(x - 1, y, z),
                                lookup(x, y, z),
                                lookup(x, y, z - 1),
                            ],
                            d0 >= 0.0,
                        );
                    }
                }
            }
        }

        // Z-aligned edges
        for z in 0..(nz - 1) {
            for x in 1..(nx - 1) {
                for y in 1..(ny - 1) {
                    let d0 = sample_grid(x, y, z);
                    let d1 = sample_grid(x, y, z + 1);
                    if (d0 < 0.0) != (d1 < 0.0) {
                        emit_quad(
                            [
                                lookup(x - 1, y - 1, z),
                                lookup(x, y - 1, z),
                                lookup(x, y, z),
                                lookup(x - 1, y, z),
                            ],
                            d0 >= 0.0,
                        );
                    }
                }
            }
        }

        out
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn column_water_sdf(
        &self,
        idx_opt: Option<usize>,
        wy: f32,
        thresh: f32,
        min_slab: f32,
        band: f32,
        bank_surf_top: &[f32],
        bank_cave_top: &[f32],
    ) -> f32 {
        let Some(idx) = idx_opt else {
            return band;
        };
        let mut best = band;
        if self.depth[idx] >= thresh {
            let top = self.terrain_height[idx] + self.depth[idx];
            let bot = self.terrain_height[idx].min(top - min_slab);
            let d = (bot - wy).max(wy - top);
            best = best.min(d);
        } else if bank_surf_top[idx].is_finite() {
            let top = bank_surf_top[idx];
            let bot = top - min_slab;
            let d = (bot - wy).max(wy - top);
            best = best.min(d);
        }
        if self.cave_floor[idx].is_finite() && self.cave_depth[idx] >= thresh {
            let top = self.cave_floor[idx] + self.cave_depth[idx];
            let bot = self.cave_floor[idx].min(top - min_slab);
            let d = (bot - wy).max(wy - top);
            best = best.min(d);
        } else if bank_cave_top[idx].is_finite() {
            let top = bank_cave_top[idx];
            let bot = top - min_slab;
            let d = (bot - wy).max(wy - top);
            best = best.min(d);
        }
        best.clamp(-band, band)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn sample_water_attributes(&self, wx: f32, wy: f32, wz: f32, thresh: f32) -> (f32, [f32; 2]) {
        let cx = (wx / self.cell_size).floor() as i32;
        let cz = (wz / self.cell_size).floor() as i32;
        if let Some(idx) = self.index_of(cx, cz) {
            let has_surf = self.depth[idx] >= thresh;
            let has_cave = self.cave_floor[idx].is_finite() && self.cave_depth[idx] >= thresh;
            if has_surf && has_cave {
                let surf_dist = (self.terrain_height[idx] + self.depth[idx] - wy).abs();
                let cave_dist = (self.cave_floor[idx] + self.cave_depth[idx] - wy).abs();
                if cave_dist < surf_dist {
                    return (self.cave_depth[idx], [0.0, 0.0]);
                }
                return (self.depth[idx], self.velocity[idx]);
            }
            if has_surf {
                return (self.depth[idx], self.velocity[idx]);
            }
            if has_cave {
                return (self.cave_depth[idx], [0.0, 0.0]);
            }
        }
        (thresh, [0.0, 0.0])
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

        // 1. Surface water wetness (saturating down ~2 * cell_size beneath the bed).
        let d = self.depth[idx];
        let surface_m = if d > 1e-4 {
            let bed_y = self.terrain_height[idx];
            let depth_factor = (d / 0.15).clamp(0.0, 1.0);
            if y >= bed_y {
                depth_factor
            } else {
                let below = bed_y - y;
                let reach = (2.0 * self.cell_size).max(1.0);
                depth_factor * (1.0 - below / reach).clamp(0.0, 1.0)
            }
        } else {
            0.0
        };

        // 2. Subsurface aquifer saturation + capillary fringe above groundwater table.
        let gw = self.groundwater[idx];
        let aquifer_m = if gw > 1e-4 {
            if y <= gw {
                1.0
            } else if self.capillary_height > 1e-4 {
                (1.0 - (y - gw) / self.capillary_height).clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            0.0
        };

        // 3. Flooded underground cave-floor wetness.
        let cave_d = self.cave_depth[idx];
        let cave_floor = self.cave_floor[idx];
        let cave_m = if cave_floor.is_finite() && cave_d > 1e-4 {
            let cave_water_y = cave_floor + cave_d;
            let depth_factor = (cave_d / 0.15).clamp(0.0, 1.0);
            let dist = if y >= cave_floor && y <= cave_water_y {
                0.0
            } else if y < cave_floor {
                cave_floor - y
            } else {
                y - cave_water_y
            };
            let reach = (2.0 * self.cell_size).max(1.0);
            depth_factor * (1.0 - dist / reach).clamp(0.0, 1.0)
        } else {
            0.0
        };

        surface_m.max(aquifer_m).max(cave_m)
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

    #[test]
    fn sand_infiltrates_faster_than_clay_and_conserves_total_hydrological_mass() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        for z in 0..16 {
            for x in 0..16 {
                let mat = if x < 8 { presets::SAND } else { presets::CLAY };
                world.column_mut(x, z).insert_material(0.0, 10.0, mat);
            }
        }
        let mut water = WaterField::from_world_chunks(&world);
        water.add_rain(&world, 1.0);
        let initial_total = water.total_volume();

        let cfg = WaterSimConfig {
            infiltration_rate: 0.4,
            seepage_diffusivity: 0.0,
            spring_emergence_rate: 0.0,
            ..WaterSimConfig::hydrological()
        };
        let mut report = WaterStepReport::default();
        for _ in 0..10 {
            report = water.step(&world, 0.1, cfg);
        }

        // Sand side absorbs far more into the aquifer than low-permeability clay.
        assert!(
            water.aquifer_at(3, 8) > water.aquifer_at(12, 8) * 3.0,
            "expected sand aquifer {} >> clay aquifer {}",
            water.aquifer_at(3, 8),
            water.aquifer_at(12, 8)
        );
        // Combined surface + subsurface aquifer water volume is conserved.
        assert!(
            (report.total_volume + report.aquifer_volume - initial_total).abs() < 1e-2,
            "mass drift: surface={} + aquifer={} vs initial={}",
            report.total_volume,
            report.aquifer_volume,
            initial_total
        );
    }

    #[test]
    fn darcy_seepage_levels_aquifer_head_while_conserving_volume() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        for z in 0..16 {
            for x in 0..16 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 12.0, presets::SAND);
            }
        }
        let mut water = WaterField::from_world_chunks(&world);
        // High groundwater mound on the left half, dry on the right half.
        for z in 0..16 {
            for x in 0..8 {
                water.set_aquifer_at(x, z, 8.0);
            }
        }
        let cfg = WaterSimConfig::hydrological();
        let initial_aq = water.aquifer_volume(cfg.aquifer_porosity);

        let mut report = WaterStepReport::default();
        for _ in 0..80 {
            report = water.step(&world, 0.1, cfg);
        }

        // Groundwater must have seeped laterally across the step while conserving volume.
        assert!(water.aquifer_at(10, 8) > 1.0);
        assert!(water.aquifer_at(6, 8) < 7.0);
        assert!((report.aquifer_volume - initial_aq).abs() < 1e-2);
    }

    #[test]
    fn digging_below_aquifer_triggers_natural_spring_emergence() {
        let mut world = make_flat_world(16, 1.0, 10.0);
        let mut water = WaterField::from_world_chunks(&world);
        water.set_aquifer_level(8.0);

        // Carve a quarry pit in the center down to y = 5.0 (below the y = 8.0 aquifer).
        for z in 6..10 {
            for x in 6..10 {
                let _ = world.column_mut(x, z).carve_range(5.0, 10.5);
            }
        }

        let cfg = WaterSimConfig::hydrological();
        let mut total_emerged = 0.0_f32;
        for _ in 0..25 {
            let r = water.step(&world, 0.1, cfg);
            total_emerged += r.emerged_volume;
        }

        assert!(
            total_emerged > 1.0,
            "expected spring emergence into dug pit"
        );
        assert!(
            water.depth_at(8, 8) > 0.2,
            "expected pooled spring water in pit, got {}",
            water.depth_at(8, 8)
        );
    }

    #[test]
    fn moisture_field_reflects_subsurface_aquifer_and_capillary_fringe() {
        let world = make_flat_world(16, 1.0, 12.0);
        let mut water = WaterField::from_world_chunks(&world);
        water.set_aquifer_level(6.0);
        let _ = water.step(&world, 0.01, WaterSimConfig::hydrological());

        // Below water table (y = 4.0) is fully saturated (1.0).
        assert!((water.sample(8.5, 4.0, 8.5) - 1.0).abs() < 1e-5);
        // Inside capillary fringe (y = 7.25, halfway through 2.5 m fringe) is ~0.5.
        let fringe = water.sample(8.5, 7.25, 8.5);
        assert!(fringe > 0.4 && fringe < 0.6, "unexpected fringe={fringe}");
        // Well above capillary fringe (y = 11.0) is dry (0.0).
        assert!(water.sample(8.5, 11.0, 8.5) < 1e-4);
    }

    #[test]
    fn surface_runoff_drains_into_cave_portal_and_floods_cavern_conserving_mass() {
        let mut world = make_flat_world(16, 1.0, 12.0);
        // Carve an open sinkhole portal at x = 4..6, z = 6..10 down to y = 4.0,
        // connected horizontally to an underground cave at x = 6..12, z = 6..10 (void [4.0, 8.0]).
        for z in 6..10 {
            for x in 4..6 {
                let _ = world.column_mut(x, z).carve_range(4.0, 12.5);
            }
            for x in 6..12 {
                let _ = world.column_mut(x, z).carve_range(4.0, 8.0);
            }
        }

        let mut water = WaterField::from_world_chunks(&world);
        // Pour surface water into the sinkhole portal opening.
        for z in 6..10 {
            water.add_water(5, z, 2.5);
        }
        let initial_vol = water.total_volume();

        let cfg = WaterSimConfig::default();
        let mut total_inflow = 0.0_f32;
        let mut report = WaterStepReport::default();
        for _ in 0..80 {
            report = water.step(&world, 0.05, cfg);
            total_inflow += report.cave_inflow_volume;
        }

        // Water must have drained from the portal into the underground cavern and
        // flowed deep inside while conserving total (surface + cave) volume.
        assert!(total_inflow > 1.0, "expected portal inflow into cave");
        assert!(
            water.cave_depth_at(9, 8) > 0.1,
            "expected deep cave floor to flood, got {}",
            water.cave_depth_at(9, 8)
        );
        assert!(
            (report.total_volume + report.cave_volume - initial_vol).abs() < 1e-2,
            "mass drift: surface={} + cave={} vs initial={}",
            report.total_volume,
            report.cave_volume,
            initial_vol
        );
    }

    #[test]
    fn underground_cave_water_flows_downhill_and_respects_ceiling_headroom() {
        let mut world = make_flat_world(16, 1.0, 12.0);
        // Sloped cave floor from y = 5.0 at x = 4 down to y = 2.5 at x = 11, ceiling at y = 7.0.
        for z in 6..10 {
            for x in 4..12 {
                #[allow(clippy::cast_precision_loss)]
                let floor = 5.0 - 0.35 * ((x - 4) as f32);
                let _ = world.column_mut(x, z).carve_range(floor, 7.0);
            }
        }

        let mut water = WaterField::from_world_chunks(&world);
        water.add_cave_water(4, 8, 10.0); // Clamped to ceiling headroom (7.0 - 5.0 = 2.0).
        assert!((water.cave_depth_at(4, 8) - 2.0).abs() < 1e-4);

        let cfg = WaterSimConfig::default();
        for _ in 0..80 {
            let _ = water.step(&world, 0.05, cfg);
        }

        // Water must pool at the lowest cave floor (x = 11) and never exceed ceiling.
        assert!(water.cave_depth_at(11, 8) > water.cave_depth_at(4, 8));
        assert!(water.cave_water_surface_y(11, 8).unwrap_or(0.0) <= 7.0 + 1e-4);
    }

    #[test]
    fn aquifer_seepage_floods_deep_underground_cavern_and_saturates_moisture() {
        let mut world = make_flat_world(16, 1.0, 14.0);
        for z in 6..10 {
            for x in 6..10 {
                let _ = world.column_mut(x, z).carve_range(4.0, 8.0);
            }
        }

        let mut water = WaterField::from_world_chunks(&world);
        water.set_aquifer_level(7.0);

        let cfg = WaterSimConfig::hydrological();
        let mut report = WaterStepReport::default();
        for _ in 0..30 {
            report = water.step(&world, 0.1, cfg);
        }

        assert!(report.cave_volume > 1.0, "expected aquifer to flood cavern");
        assert!(water.cave_depth_at(8, 8) > 0.3);
        assert!(water.sample(8.5, 4.2, 8.5) > 0.9);
    }

    #[test]
    fn water_extract_mesh_emits_surface_and_flooded_cave_quads() {
        let mut world = make_flat_world(16, 1.0, 12.0);
        for z in 6..10 {
            for x in 6..10 {
                let _ = world.column_mut(x, z).carve_range(4.0, 8.0);
            }
        }
        let mut water = WaterField::from_world_chunks(&world);
        water.add_water(2, 2, 0.8);
        water.add_cave_water(8, 8, 1.5);
        let _ = water.step(&world, 0.05, WaterSimConfig::default());

        let mesh = water.extract_mesh(0.05);
        assert!(!mesh.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);

        let has_surface = mesh
            .vertices
            .iter()
            .any(|v| v.position[1] > 12.0 && v.normal[1] > 0.7 && v.depth >= 0.05);
        let has_cave = mesh
            .vertices
            .iter()
            .any(|v| v.position[1] > 4.0 && v.position[1] < 8.0 && v.normal[1] > 0.7);
        let has_bottom = mesh.vertices.iter().any(|v| v.normal[1] < -0.7);
        let has_sides = mesh
            .vertices
            .iter()
            .any(|v| v.normal[0].abs() > 0.5 || v.normal[2].abs() > 0.5);
        assert!(has_surface, "expected surface pool vertices in water mesh");
        assert!(
            has_cave,
            "expected underground cave pool vertices in water mesh"
        );
        assert!(has_bottom, "expected 3D water volume bottom faces");
        assert!(has_sides, "expected 3D water volume side walls");
    }

    #[test]
    fn manning_roughness_slows_flow_on_rough_topsoil_versus_smooth_clay() {
        let build_slope = |mat| {
            let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
            for z in 0..8 {
                for x in 0..16 {
                    #[allow(clippy::cast_precision_loss)]
                    let h = 10.0 - (x as f32) * 0.04;
                    world.column_mut(x, z).insert_material(0.0, h, mat);
                }
            }
            let mut water = WaterField::from_world_chunks(&world);
            for z in 1..7 {
                for x in 0..14 {
                    water.add_water(x, z, 0.12);
                }
            }
            let cfg = WaterSimConfig {
                open_boundaries: true,
                ..WaterSimConfig::default()
            };
            for _ in 0..40 {
                let _ = water.step(&world, 0.04, cfg);
            }
            water.velocity_at(7, 4)[0]
        };

        let clay_speed = build_slope(presets::CLAY);
        let topsoil_speed = build_slope(presets::TOPSOIL);
        assert!(
            clay_speed > topsoil_speed * 1.05,
            "expected smooth clay ({clay_speed:.3} m/s) to flow faster than rough topsoil ({topsoil_speed:.3} m/s)"
        );
    }

    #[test]
    fn deep_pool_manning_flow_remains_flat_and_stable_at_large_dt() {
        let mut world = TerrainWorld::new(0.5, crate::MaterialRegistry::with_earth_presets());
        for z in 0..32 {
            for x in 0..32 {
                #[allow(clippy::cast_precision_loss)]
                let r = ((x as f32 - 16.0).hypot(z as f32 - 16.0)) * 0.5;
                let h = if r < 4.5 { 8.0 + r * 0.6 } else { 14.0 };
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::CLAY);
            }
        }
        let mut water = WaterField::from_world_chunks(&world);
        let cfg = WaterSimConfig::hydrological();
        for step in 0..100 {
            if step < 70 {
                water.add_spring(&world, 8.0, 8.0, 2.0, 2.8, 0.08);
            }
            let r = water.step(&world, 0.08, cfg);
            assert!(
                r.max_depth < 6.0,
                "expected deep pool to stay flat without CFL spikes, got max_depth={:.2} at step {step}",
                r.max_depth
            );
        }
    }

    #[test]
    fn custom_hydraulic_flow_model_can_be_plugged_into_step_with_model() {
        struct ScaledPipeModel(f32);
        impl HydraulicFlowModel for ScaledPipeModel {
            fn update_flux(&self, ctx: HydraulicFluxContext) -> f32 {
                VirtualPipeFlowModel.update_flux(ctx) * self.0
            }
        }

        let world = make_flat_world(16, 1.0, 10.0);
        let mut slow = WaterField::from_world_chunks(&world);
        let mut fast = WaterField::from_world_chunks(&world);
        slow.add_water(8, 8, 2.0);
        fast.add_water(8, 8, 2.0);

        let initial_vol = slow.total_volume();
        for _ in 0..10 {
            let _ = slow.step_with_model(
                &world,
                0.05,
                WaterSimConfig::default(),
                &ScaledPipeModel(0.25),
            );
            let _ = fast.step_with_model(
                &world,
                0.05,
                WaterSimConfig::default(),
                &ScaledPipeModel(1.0),
            );
        }

        assert!(
            (slow.total_volume() - initial_vol).abs() < 1e-3,
            "expected exact mass conservation with custom flow model"
        );
        assert!(
            slow.depth_at(8, 8) > fast.depth_at(8, 8),
            "expected slower custom flow model to retain more center depth"
        );
    }

    #[test]
    fn shoreline_bank_extension_reaches_rising_bank_smoothly() {
        let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
        for z in 0..16 {
            for x in 0..16 {
                #[allow(clippy::cast_precision_loss)]
                let dist = ((x as f32 - 7.5).hypot(z as f32 - 7.5)).max(0.0);
                let h = if dist < 2.5 { 8.0 } else { 11.0 };
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::CLAY);
            }
        }
        let mut water = WaterField::from_world_chunks(&world);
        for z in 6..10 {
            for x in 6..10 {
                let top_y = world
                    .column(x, z)
                    .and_then(|c| c.intervals().last().map(|iv| iv.y_max))
                    .unwrap_or(11.0);
                if top_y < 9.0 {
                    water.add_water(x, z, 1.5);
                }
            }
        }
        let _ = water.step(&world, 0.05, WaterSimConfig::default());
        let mesh = water.extract_mesh(0.05);
        assert!(!mesh.is_empty());

        // Bank extension should push water surface vertices cleanly to/past radius 2.5
        // so the water plane meets the rising basin wall without a gap.
        let max_r = mesh
            .vertices
            .iter()
            .filter(|v| v.normal[1] > 0.5)
            .map(|v| (v.position[0] - 8.0).hypot(v.position[2] - 8.0))
            .fold(0.0_f32, f32::max);
        assert!(
            max_r >= 2.3,
            "expected shoreline water surface to reach rising bank (r >= 2.3), got {max_r:.2}"
        );
    }
}
