//! C ABI bindings for `terrasculpt-core`.
//!
//! Exposes a stable `extern "C"` interface matching `include/terrasculpt.h` so
//! C, C++, and game engine integrations can consume `TerraSculpt` without
//! depending directly on Rust.

use std::ptr;

use terrasculpt_core::{
    CarveCapsule, CarveSphere, ChunkCoord, CollapseConfig, DigBrush, DropletErosionConfig,
    DropletErosionReport, Falloff, HydraulicErosionConfig, HydraulicErosionField,
    HydraulicErosionReport, MaterialId, MaterialRegistry, MeshExtractionMode, MeshingConfig,
    NoopMechanicsHook, RaiseBrush, SlumpConfig, TerrainWorld, Vec3, WaterField, WaterSimConfig,
    WaterStepReport, WaterTableMoisture, erode_droplets, extract_chunk_mesh_buffer_with_config,
    raycast, step_mechanics, step_mechanics_with_moisture,
};

/// Current C ABI version number.
pub const ABI_VERSION: u32 = 1;

/// Stepped column mesh extraction mode (`TsMeshingConfig::mode`).
pub const TS_MESH_MODE_STEPPED: u8 = 0;

/// Smooth organic mesh extraction mode (`TsMeshingConfig::mode`).
pub const TS_MESH_MODE_SMOOTH: u8 = 1;

/// On-the-fly 3D Surface Nets isosurface extraction mode (`TsMeshingConfig::mode`).
pub const TS_MESH_MODE_SURFACE_NETS: u8 = 2;

/// Opaque handle owning a [`TerrainWorld`].
pub struct TsWorld {
    inner: TerrainWorld,
}

/// Opaque handle owning an extracted C-compatible chunk mesh.
pub struct TsMeshBuffer {
    vertices: Vec<TsVertex>,
    indices: Vec<u32>,
}

/// Opaque handle owning a [`WaterField`] hydrology simulation grid.
pub struct TsWaterField {
    inner: WaterField,
}

/// Opaque handle owning an extracted 3D volumetric water mesh.
pub struct TsWaterMeshBuffer {
    vertices: Vec<TsWaterMeshVertex>,
    indices: Vec<u32>,
}

/// Opaque handle owning a [`HydraulicErosionField`] sediment transport grid.
pub struct TsHydraulicErosionField {
    inner: HydraulicErosionField,
}

/// C-compatible 3D vector (`x`, `y` up, `z`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsVec3 {
    /// Horizontal X coordinate.
    pub x: f32,
    /// Vertical Y coordinate.
    pub y: f32,
    /// Horizontal Z coordinate.
    pub z: f32,
}

impl From<TsVec3> for Vec3 {
    fn from(v: TsVec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<Vec3> for TsVec3 {
    fn from(v: Vec3) -> Self {
        Self {
            x: v.x,
            y: v.y,
            z: v.z,
        }
    }
}

/// C-compatible extracted mesh vertex.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsVertex {
    /// World-space `[x, y, z]` position.
    pub position: [f32; 3],
    /// Outward-facing unit normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Dominant material identifier for this face.
    pub material_id: u16,
    /// Secondary material blended across strata boundaries.
    pub blend_material_id: u16,
    /// Blend weight in `[0.0, 1.0]` weighting `blend_material_id` over `material_id`.
    pub blend_weight: f32,
}

/// C-compatible chunk mesh extraction configuration.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsMeshingConfig {
    /// Extraction style (`TS_MESH_MODE_STEPPED` or `TS_MESH_MODE_SMOOTH`).
    pub mode: u8,
    /// Power-of-two level-of-detail index in `0..=4`.
    pub lod: u8,
    /// Number of watertight Taubin surface fairing iterations (`0` disables).
    pub surface_smoothing: u8,
    /// Explicit padding for stable C ABI alignment.
    pub reserved: u8,
    /// Maximum vertical jump (world units) stitched smoothly rather than forming a cliff.
    pub stitch_threshold: f32,
    /// Downward perimeter skirt depth (world units) for mixed-LOD seams (`0.0` disables).
    pub border_skirt_depth: f32,
    /// Horizontal XZ wall corner smoothing strength in `[0.0, 0.35]`.
    pub wall_smoothing: f32,
}

impl From<TsMeshingConfig> for MeshingConfig {
    fn from(cfg: TsMeshingConfig) -> Self {
        let base = match cfg.mode {
            TS_MESH_MODE_SMOOTH => Self::smooth(),
            TS_MESH_MODE_SURFACE_NETS => Self::surface_nets(),
            _ => Self::stepped(),
        };
        Self {
            mode: match cfg.mode {
                TS_MESH_MODE_SMOOTH => MeshExtractionMode::Smooth,
                TS_MESH_MODE_SURFACE_NETS => MeshExtractionMode::SurfaceNets,
                _ => MeshExtractionMode::Stepped,
            },
            stitch_threshold: cfg.stitch_threshold,
            ..base
        }
        .with_lod(cfg.lod)
        .with_border_skirt(cfg.border_skirt_depth)
        .with_wall_smoothing(cfg.wall_smoothing)
        .with_surface_smoothing(cfg.surface_smoothing)
    }
}

impl From<MeshingConfig> for TsMeshingConfig {
    fn from(cfg: MeshingConfig) -> Self {
        Self {
            mode: match cfg.mode {
                MeshExtractionMode::Stepped => TS_MESH_MODE_STEPPED,
                MeshExtractionMode::Smooth => TS_MESH_MODE_SMOOTH,
                MeshExtractionMode::SurfaceNets => TS_MESH_MODE_SURFACE_NETS,
            },
            lod: cfg.lod,
            surface_smoothing: cfg.surface_smoothing,
            reserved: 0,
            stitch_threshold: cfg.stitch_threshold,
            border_skirt_depth: cfg.border_skirt_depth,
            wall_smoothing: cfg.wall_smoothing,
        }
    }
}

/// C-compatible raycast hit result.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsRaycastHit {
    /// World-space hit position.
    pub position: TsVec3,
    /// Outward-facing surface normal at the hit point.
    pub normal: TsVec3,
    /// Distance along the normalized ray from `origin`.
    pub distance: f32,
    /// Struck material identifier.
    pub material_id: u16,
    /// Explicit padding.
    pub reserved: u16,
    /// Column X coordinate of the hit.
    pub column_x: i32,
    /// Column Z coordinate of the hit.
    pub column_z: i32,
}

/// C-compatible summary returned by localized soil mechanics passes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsMechanicsReport {
    /// Total earth volume redistributed by angle-of-repose slumping.
    pub slumped_volume: f32,
    /// Number of unsupported intervals that collapsed.
    pub collapsed_intervals: usize,
    /// Total earth volume detached by overhang collapse.
    pub collapsed_volume: f32,
}

/// C-compatible groundwater table moisture configuration.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsWaterTableConfig {
    /// World-space elevation at or below which ground is fully saturated (`1.0`).
    pub water_level: f32,
    /// Height above `water_level` over which capillary moisture decays to `0.0`.
    pub capillary_height: f32,
}

/// Returns the `TerraSculpt` C ABI version.
#[unsafe(no_mangle)]
pub extern "C" fn terrasculpt_abi_version() -> u32 {
    ABI_VERSION
}

/// Allocates a new [`TsWorld`] pre-populated with built-in earth material
/// presets and horizontal column spacing `cell_size`.
///
/// Must be freed with [`terrasculpt_world_free`].
#[unsafe(no_mangle)]
pub extern "C" fn terrasculpt_world_new(cell_size: f32) -> *mut TsWorld {
    let world = TerrainWorld::new(cell_size, MaterialRegistry::with_earth_presets());
    Box::into_raw(Box::new(TsWorld { inner: world }))
}

/// Frees a [`TsWorld`] previously allocated by [`terrasculpt_world_new`].
///
/// # Safety
///
/// `world` must be either null or a valid pointer returned by
/// [`terrasculpt_world_new`] that has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_free(world: *mut TsWorld) {
    if !world.is_null() {
        // SAFETY: Caller guarantees `world` came from `Box::into_raw` and is not double-freed.
        unsafe {
            drop(Box::from_raw(world));
        }
    }
}

/// Inserts a vertical material span `[y_min, y_max]` into column `(cx, cz)`.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_insert_column_material(
    world: *mut TsWorld,
    cx: i32,
    cz: i32,
    y_min: f32,
    y_max: f32,
    material_id: u16,
) {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_mut() }) else {
        return;
    };
    w.inner
        .column_mut(cx, cz)
        .insert_material(y_min, y_max, MaterialId::new(material_id));
}

/// Raises the top ground surface with a smooth circular brush and returns the
/// number of modified columns.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_raise(
    world: *mut TsWorld,
    center_x: f32,
    center_z: f32,
    radius: f32,
    strength: f32,
    material_id: u16,
) -> usize {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_mut() }) else {
        return 0;
    };
    let brush = RaiseBrush {
        center_x,
        center_z,
        radius,
        strength,
        material: MaterialId::new(material_id),
        falloff: Falloff::Smooth,
    };
    w.inner.apply_sculpt(&brush).columns_modified
}

/// Digs downward from the top ground surface with a smooth circular brush and
/// returns the total excavated volume.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_dig(
    world: *mut TsWorld,
    center_x: f32,
    center_z: f32,
    radius: f32,
    depth: f32,
    respect_hardness: bool,
) -> f32 {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_mut() }) else {
        return 0.0;
    };
    let brush = DigBrush {
        center_x,
        center_z,
        radius,
        depth,
        falloff: Falloff::Smooth,
        respect_hardness,
    };
    w.inner.apply_sculpt(&brush).total_excavated_volume()
}

/// Carves a 3D spherical cavern at `center` and returns total excavated volume.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_carve_sphere(
    world: *mut TsWorld,
    center: TsVec3,
    radius: f32,
    respect_hardness: bool,
) -> f32 {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_mut() }) else {
        return 0.0;
    };
    let op = CarveSphere {
        center: center.into(),
        radius,
        respect_hardness,
    };
    w.inner.apply_sculpt(&op).total_excavated_volume()
}

/// Carves a 3D capsule tunnel from `start` to `end` and returns total excavated
/// volume.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_carve_capsule(
    world: *mut TsWorld,
    start: TsVec3,
    end: TsVec3,
    radius: f32,
    respect_hardness: bool,
) -> f32 {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_mut() }) else {
        return 0.0;
    };
    let op = CarveCapsule {
        start: start.into(),
        end: end.into(),
        radius,
        respect_hardness,
    };
    w.inner.apply_sculpt(&op).total_excavated_volume()
}

/// Runs localized overhang collapse and angle-of-repose slumping on all
/// currently dirty chunks, draining the dirty set.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_step_mechanics_dirty(
    world: *mut TsWorld,
    slump_iterations: usize,
    max_cohesion_span: usize,
    settle_as_rubble: bool,
) -> TsMechanicsReport {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_mut() }) else {
        return TsMechanicsReport::default();
    };
    let dirty = w.inner.take_dirty_chunks();
    let mut hook = NoopMechanicsHook;
    let report = step_mechanics(
        &mut w.inner,
        &dirty,
        SlumpConfig {
            iterations: slump_iterations,
            ..SlumpConfig::default()
        },
        CollapseConfig {
            max_cohesion_span,
            settle_as_rubble,
            ..CollapseConfig::default()
        },
        &mut hook,
    );
    TsMechanicsReport {
        slumped_volume: report.slumped_volume,
        collapsed_intervals: report.collapsed_intervals,
        collapsed_volume: report.collapsed_volume,
    }
}

/// Runs moisture-aware overhang collapse (with configurable talus `rubble_spread`)
/// and angle-of-repose slumping on all currently dirty chunks using a groundwater
/// table moisture field, draining the dirty set.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_step_mechanics_dirty_with_water_table(
    world: *mut TsWorld,
    slump_iterations: usize,
    max_cohesion_span: usize,
    settle_as_rubble: bool,
    rubble_spread: f32,
    water_table: TsWaterTableConfig,
) -> TsMechanicsReport {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_mut() }) else {
        return TsMechanicsReport::default();
    };
    let dirty = w.inner.take_dirty_chunks();
    let mut hook = NoopMechanicsHook;
    let moisture = WaterTableMoisture {
        water_level: water_table.water_level,
        capillary_height: water_table.capillary_height,
    };
    let report = step_mechanics_with_moisture(
        &mut w.inner,
        &dirty,
        SlumpConfig {
            iterations: slump_iterations,
            ..SlumpConfig::default()
        },
        CollapseConfig {
            max_cohesion_span,
            settle_as_rubble,
            rubble_spread,
        },
        &moisture,
        &mut hook,
    );
    TsMechanicsReport {
        slumped_volume: report.slumped_volume,
        collapsed_intervals: report.collapsed_intervals,
        collapsed_volume: report.collapsed_volume,
    }
}

/// Returns `true` if continuous world coordinate `(x, y, z)` is solid.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_is_solid(
    world: *const TsWorld,
    x: f32,
    y: f32,
    z: f32,
) -> bool {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_ref() }) else {
        return false;
    };
    w.inner.is_solid_at(x, y, z)
}

/// Casts a ray into `world`. Returns `true` and writes `out_hit` if solid
/// terrain is struck within `max_distance`.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`]. When
/// `out_hit` is non-null, it must be properly aligned and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_raycast(
    world: *const TsWorld,
    origin: TsVec3,
    direction: TsVec3,
    max_distance: f32,
    out_hit: *mut TsRaycastHit,
) -> bool {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_ref() }) else {
        return false;
    };
    let Some(hit) = raycast(&w.inner, origin.into(), direction.into(), max_distance) else {
        return false;
    };
    if !out_hit.is_null() {
        // SAFETY: Caller guarantees `out_hit` is writable and aligned.
        unsafe {
            *out_hit = TsRaycastHit {
                position: hit.position.into(),
                normal: hit.normal.into(),
                distance: hit.distance,
                material_id: hit.material.raw(),
                reserved: 0,
                column_x: hit.column.0,
                column_z: hit.column.1,
            };
        }
    }
    true
}

/// Returns the default smooth organic [`TsMeshingConfig`] preset.
#[unsafe(no_mangle)]
pub extern "C" fn terrasculpt_meshing_config_smooth() -> TsMeshingConfig {
    MeshingConfig::smooth().into()
}

/// Returns the default on-the-fly 3D Surface Nets [`TsMeshingConfig`] preset.
#[unsafe(no_mangle)]
pub extern "C" fn terrasculpt_meshing_config_surface_nets() -> TsMeshingConfig {
    MeshingConfig::surface_nets().into()
}

/// Extracts the exposed surface mesh for chunk `(chunk_x, chunk_z)` using the
/// default stepped extraction preset into a newly allocated [`TsMeshBuffer`].
///
/// Must be freed with [`terrasculpt_mesh_free`].
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_extract_chunk_mesh(
    world: *const TsWorld,
    chunk_x: i32,
    chunk_z: i32,
) -> *mut TsMeshBuffer {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    unsafe {
        terrasculpt_world_extract_chunk_mesh_with_config(
            world,
            chunk_x,
            chunk_z,
            MeshingConfig::stepped().into(),
        )
    }
}

/// Extracts the exposed surface mesh for chunk `(chunk_x, chunk_z)` using
/// `config` (supporting smooth mode, LOD, border skirts, and XZ wall smoothing)
/// into a newly allocated [`TsMeshBuffer`].
///
/// Must be freed with [`terrasculpt_mesh_free`].
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_extract_chunk_mesh_with_config(
    world: *const TsWorld,
    chunk_x: i32,
    chunk_z: i32,
    config: TsMeshingConfig,
) -> *mut TsMeshBuffer {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_ref() }) else {
        return ptr::null_mut();
    };
    let buf = extract_chunk_mesh_buffer_with_config(
        &w.inner,
        ChunkCoord::new(chunk_x, chunk_z),
        config.into(),
    );
    let vertices = buf
        .vertices
        .into_iter()
        .map(|v| TsVertex {
            position: v.position,
            normal: v.normal,
            material_id: v.material.raw(),
            blend_material_id: v.blend_material.raw(),
            blend_weight: v.blend_weight,
        })
        .collect();
    Box::into_raw(Box::new(TsMeshBuffer {
        vertices,
        indices: buf.indices,
    }))
}

/// Returns the number of vertices in `mesh`.
///
/// # Safety
///
/// `mesh` must be null or a valid pointer to a live [`TsMeshBuffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_mesh_vertex_count(mesh: *const TsMeshBuffer) -> usize {
    // SAFETY: Caller guarantees `mesh` is valid when non-null.
    unsafe { mesh.as_ref() }.map_or(0, |m| m.vertices.len())
}

/// Returns a pointer to the contiguous [`TsVertex`] array in `mesh` (or null if
/// empty). Valid until [`terrasculpt_mesh_free`] is called.
///
/// # Safety
///
/// `mesh` must be null or a valid pointer to a live [`TsMeshBuffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_mesh_vertices(mesh: *const TsMeshBuffer) -> *const TsVertex {
    // SAFETY: Caller guarantees `mesh` is valid when non-null.
    unsafe { mesh.as_ref() }.map_or(ptr::null(), |m| m.vertices.as_ptr())
}

/// Returns the number of triangle indices in `mesh`.
///
/// # Safety
///
/// `mesh` must be null or a valid pointer to a live [`TsMeshBuffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_mesh_index_count(mesh: *const TsMeshBuffer) -> usize {
    // SAFETY: Caller guarantees `mesh` is valid when non-null.
    unsafe { mesh.as_ref() }.map_or(0, |m| m.indices.len())
}

/// Returns a pointer to the contiguous `u32` triangle index array in `mesh`.
/// Valid until [`terrasculpt_mesh_free`] is called.
///
/// # Safety
///
/// `mesh` must be null or a valid pointer to a live [`TsMeshBuffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_mesh_indices(mesh: *const TsMeshBuffer) -> *const u32 {
    // SAFETY: Caller guarantees `mesh` is valid when non-null.
    unsafe { mesh.as_ref() }.map_or(ptr::null(), |m| m.indices.as_ptr())
}

/// Frees a [`TsMeshBuffer`] previously returned by
/// [`terrasculpt_world_extract_chunk_mesh`].
///
/// # Safety
///
/// `mesh` must be either null or a valid pointer returned by
/// [`terrasculpt_world_extract_chunk_mesh`] that has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_mesh_free(mesh: *mut TsMeshBuffer) {
    if !mesh.is_null() {
        // SAFETY: Caller guarantees `mesh` came from `Box::into_raw` and is not double-freed.
        unsafe {
            drop(Box::from_raw(mesh));
        }
    }
}

/// C-compatible hydrology simulation parameters matching [`WaterSimConfig`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsWaterSimConfig {
    /// Gravitational acceleration in m/s².
    pub gravity: f32,
    /// Virtual pipe cross-sectional area scaling factor.
    pub pipe_area: f32,
    /// Virtual pipe length (`<= 0.0` auto-uses `world.cell_size()`).
    pub pipe_length: f32,
    /// Multiplicative flux damping factor per step in `[0.0, 1.0]`.
    pub damping: f32,
    /// Exponential evaporation rate per second.
    pub evaporation_rate: f32,
    /// When `true`, perimeter edges drain freely.
    pub open_boundaries: bool,
    /// Vertical infiltration rate in m/s at `permeability = 1.0`.
    pub infiltration_rate: f32,
    /// Lateral Darcy aquifer diffusivity in m²/s at `permeability = 1.0`.
    pub seepage_diffusivity: f32,
    /// Spring exfiltration rate (1/s) when groundwater exceeds terrain height.
    pub spring_emergence_rate: f32,
    /// Effective subsurface pore storage fraction in `(0.05, 1.0]`.
    pub aquifer_porosity: f32,
    /// Capillary fringe height above the aquifer water table.
    pub capillary_height: f32,
    /// When `true`, surface runoff drains into cave portals and floods caverns.
    pub cave_drainage: bool,
}

impl From<WaterSimConfig> for TsWaterSimConfig {
    fn from(c: WaterSimConfig) -> Self {
        Self {
            gravity: c.gravity,
            pipe_area: c.pipe_area,
            pipe_length: c.pipe_length,
            damping: c.damping,
            evaporation_rate: c.evaporation_rate,
            open_boundaries: c.open_boundaries,
            infiltration_rate: c.infiltration_rate,
            seepage_diffusivity: c.seepage_diffusivity,
            spring_emergence_rate: c.spring_emergence_rate,
            aquifer_porosity: c.aquifer_porosity,
            capillary_height: c.capillary_height,
            cave_drainage: c.cave_drainage,
        }
    }
}

impl From<TsWaterSimConfig> for WaterSimConfig {
    fn from(c: TsWaterSimConfig) -> Self {
        Self {
            gravity: c.gravity,
            pipe_area: c.pipe_area,
            pipe_length: c.pipe_length,
            damping: c.damping,
            evaporation_rate: c.evaporation_rate,
            open_boundaries: c.open_boundaries,
            infiltration_rate: c.infiltration_rate,
            seepage_diffusivity: c.seepage_diffusivity,
            spring_emergence_rate: c.spring_emergence_rate,
            aquifer_porosity: c.aquifer_porosity,
            capillary_height: c.capillary_height,
            cave_drainage: c.cave_drainage,
        }
    }
}

/// C-compatible summary returned by [`terrasculpt_water_field_step`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsWaterStepReport {
    /// Total surface water volume remaining in the grid.
    pub total_volume: f32,
    /// Maximum surface water column depth.
    pub max_depth: f32,
    /// Maximum horizontal flow speed.
    pub max_speed: f32,
    /// Water volume lost to evaporation during this step.
    pub evaporated_volume: f32,
    /// Water volume drained across open grid boundaries.
    pub drained_volume: f32,
    /// Surface water volume infiltrated into the subsurface aquifer.
    pub infiltrated_volume: f32,
    /// Subsurface aquifer volume emerged back as springs.
    pub emerged_volume: f32,
    /// Total water volume stored in the subsurface aquifer.
    pub aquifer_volume: f32,
    /// Total water volume pooled inside underground cave voids.
    pub cave_volume: f32,
    /// Surface runoff volume drained into cave portals during this step.
    pub cave_inflow_volume: f32,
}

impl From<WaterStepReport> for TsWaterStepReport {
    fn from(r: WaterStepReport) -> Self {
        Self {
            total_volume: r.total_volume,
            max_depth: r.max_depth,
            max_speed: r.max_speed,
            evaporated_volume: r.evaporated_volume,
            drained_volume: r.drained_volume,
            infiltrated_volume: r.infiltrated_volume,
            emerged_volume: r.emerged_volume,
            aquifer_volume: r.aquifer_volume,
            cave_volume: r.cave_volume,
            cave_inflow_volume: r.cave_inflow_volume,
        }
    }
}

/// C-compatible vertex in an extracted 3D volumetric water mesh.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsWaterMeshVertex {
    /// World-space `[x, y, z]` position.
    pub position: [f32; 3],
    /// Outward-facing unit normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Horizontal flow velocity `[u, v]` in m/s.
    pub velocity: [f32; 2],
    /// Water column depth at this vertex.
    pub depth: f32,
}

/// C-compatible flux-driven hydraulic erosion parameters.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsHydraulicErosionConfig {
    /// Sediment transport capacity multiplier.
    pub sediment_capacity: f32,
    /// Minimum effective slope `sin(alpha)`.
    pub min_slope: f32,
    /// Water depth scale at which capacity reaches full strength.
    pub depth_scale: f32,
    /// Maximum vertical terrain thickness eroded per column per step.
    pub max_erosion_per_step: f32,
    /// Maximum fraction of suspended sediment transported per step.
    pub max_transport_fraction: f32,
    /// When `true`, sample live surface wetness from `WaterField`.
    pub use_moisture: bool,
}

impl From<HydraulicErosionConfig> for TsHydraulicErosionConfig {
    fn from(c: HydraulicErosionConfig) -> Self {
        Self {
            sediment_capacity: c.sediment_capacity,
            min_slope: c.min_slope,
            depth_scale: c.depth_scale,
            max_erosion_per_step: c.max_erosion_per_step,
            max_transport_fraction: c.max_transport_fraction,
            use_moisture: c.use_moisture,
        }
    }
}

impl From<TsHydraulicErosionConfig> for HydraulicErosionConfig {
    fn from(c: TsHydraulicErosionConfig) -> Self {
        Self {
            sediment_capacity: c.sediment_capacity,
            min_slope: c.min_slope,
            depth_scale: c.depth_scale,
            max_erosion_per_step: c.max_erosion_per_step,
            max_transport_fraction: c.max_transport_fraction,
            use_moisture: c.use_moisture,
        }
    }
}

/// C-compatible summary returned by [`terrasculpt_erosion_field_step`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsHydraulicErosionReport {
    /// Solid terrain volume eroded into suspension.
    pub eroded_volume: f32,
    /// Sediment volume deposited back onto the terrain.
    pub deposited_volume: f32,
    /// Suspended sediment volume remaining in the water column.
    pub suspended_volume: f32,
    /// Suspended sediment volume drained across open grid boundaries.
    pub drained_sediment_volume: f32,
    /// Number of terrain columns modified during this step.
    pub modified_columns: usize,
}

impl From<HydraulicErosionReport> for TsHydraulicErosionReport {
    fn from(r: HydraulicErosionReport) -> Self {
        Self {
            eroded_volume: r.eroded_volume,
            deposited_volume: r.deposited_volume,
            suspended_volume: r.suspended_volume,
            drained_sediment_volume: r.drained_sediment_volume,
            modified_columns: r.modified_columns,
        }
    }
}

/// C-compatible interactive Lagrangian droplet erosion brush parameters.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsDropletErosionConfig {
    /// Directional inertia in `[0.0, 0.99]`.
    pub inertia: f32,
    /// Sediment carrying capacity multiplier.
    pub sediment_capacity: f32,
    /// Minimum slope used for transport capacity.
    pub min_slope: f32,
    /// Fraction of excess capacity eroded per step.
    pub erode_speed: f32,
    /// Fraction of excess sediment deposited per step.
    pub deposit_speed: f32,
    /// Fractional water loss per step due to evaporation.
    pub evaporate_speed: f32,
    /// Gravitational acceleration along slopes.
    pub gravity: f32,
    /// Initial droplet water volume.
    pub initial_water: f32,
    /// Initial droplet speed.
    pub initial_speed: f32,
    /// Maximum advection steps per droplet.
    pub max_lifetime: u32,
    /// Soft erosion brush radius in grid cells.
    pub erode_radius: i32,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl From<DropletErosionConfig> for TsDropletErosionConfig {
    fn from(c: DropletErosionConfig) -> Self {
        Self {
            inertia: c.inertia,
            sediment_capacity: c.sediment_capacity,
            min_slope: c.min_slope,
            erode_speed: c.erode_speed,
            deposit_speed: c.deposit_speed,
            evaporate_speed: c.evaporate_speed,
            gravity: c.gravity,
            initial_water: c.initial_water,
            initial_speed: c.initial_speed,
            max_lifetime: c.max_lifetime,
            erode_radius: c.erode_radius,
            seed: c.seed,
        }
    }
}

impl From<TsDropletErosionConfig> for DropletErosionConfig {
    fn from(c: TsDropletErosionConfig) -> Self {
        Self {
            inertia: c.inertia,
            sediment_capacity: c.sediment_capacity,
            min_slope: c.min_slope,
            erode_speed: c.erode_speed,
            deposit_speed: c.deposit_speed,
            evaporate_speed: c.evaporate_speed,
            gravity: c.gravity,
            initial_water: c.initial_water,
            initial_speed: c.initial_speed,
            max_lifetime: c.max_lifetime,
            erode_radius: c.erode_radius,
            seed: c.seed,
        }
    }
}

/// C-compatible summary returned by [`terrasculpt_world_erode_droplets`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TsDropletErosionReport {
    /// Number of droplets simulated.
    pub droplets_simulated: usize,
    /// Total advection steps executed across all droplets.
    pub total_steps: usize,
    /// Total solid terrain volume eroded.
    pub eroded_volume: f32,
    /// Total sediment volume deposited.
    pub deposited_volume: f32,
    /// Total column writes performed.
    pub column_writes: usize,
}

impl From<DropletErosionReport> for TsDropletErosionReport {
    fn from(r: DropletErosionReport) -> Self {
        Self {
            droplets_simulated: r.droplets_simulated,
            total_steps: r.total_steps,
            eroded_volume: r.eroded_volume,
            deposited_volume: r.deposited_volume,
            column_writes: r.column_writes,
        }
    }
}

/// Returns the default coupled hydrological [`TsWaterSimConfig`] preset.
#[unsafe(no_mangle)]
pub extern "C" fn terrasculpt_water_sim_config_hydrological() -> TsWaterSimConfig {
    WaterSimConfig::hydrological().into()
}

/// Creates a new [`TsWaterField`] covering all currently allocated chunks in `world`.
///
/// Must be freed with [`terrasculpt_water_field_free`].
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_from_world(
    world: *const TsWorld,
) -> *mut TsWaterField {
    // SAFETY: Caller guarantees `world` is valid when non-null.
    let Some(w) = (unsafe { world.as_ref() }) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(TsWaterField {
        inner: WaterField::from_world_chunks(&w.inner),
    }))
}

/// Frees a [`TsWaterField`] returned by [`terrasculpt_water_field_from_world`].
///
/// # Safety
///
/// `field` must be null or a live pointer not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_free(field: *mut TsWaterField) {
    if !field.is_null() {
        // SAFETY: Caller guarantees `field` came from `Box::into_raw` and is not double-freed.
        unsafe {
            drop(Box::from_raw(field));
        }
    }
}

/// Initializes the subsurface aquifer water-table elevation uniformly to `water_level`.
///
/// # Safety
///
/// `field` must be a valid non-null pointer to a live [`TsWaterField`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_set_aquifer_level(
    field: *mut TsWaterField,
    water_level: f32,
) {
    // SAFETY: Caller guarantees `field` is valid and exclusively borrowed.
    if let Some(f) = unsafe { field.as_mut() } {
        f.inner.set_aquifer_level(water_level);
    }
}

/// Applies uniform rainfall (`amount_m` meters of depth) across all solid columns in `world`.
///
/// # Safety
///
/// `field` and `world` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_add_rain(
    field: *mut TsWaterField,
    world: *const TsWorld,
    amount_m: f32,
) {
    // SAFETY: Caller guarantees both pointers are valid when non-null.
    if let (Some(f), Some(w)) = (unsafe { field.as_mut() }, unsafe { world.as_ref() }) {
        f.inner.add_rain(&w.inner, amount_m);
    }
}

/// Injects water from a circular spring source centered at `(center_x, center_z)`.
///
/// # Safety
///
/// `field` and `world` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_add_spring(
    field: *mut TsWaterField,
    world: *const TsWorld,
    center_x: f32,
    center_z: f32,
    radius: f32,
    rate_m_per_sec: f32,
    dt: f32,
) {
    // SAFETY: Caller guarantees both pointers are valid when non-null.
    let (Some(f), Some(w)) = (unsafe { field.as_mut() }, unsafe { world.as_ref() }) else {
        return;
    };
    f.inner
        .add_spring(&w.inner, center_x, center_z, radius, rate_m_per_sec, dt);
}

/// Advances the coupled hydrology simulation by `dt` seconds.
///
/// # Safety
///
/// `field` and `world` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_step(
    field: *mut TsWaterField,
    world: *const TsWorld,
    dt: f32,
    config: TsWaterSimConfig,
) -> TsWaterStepReport {
    // SAFETY: Caller guarantees both pointers are valid when non-null.
    let (Some(f), Some(w)) = (unsafe { field.as_mut() }, unsafe { world.as_ref() }) else {
        return TsWaterStepReport::default();
    };
    f.inner.step(&w.inner, dt, config.into()).into()
}

/// Returns surface water depth at column `(cx, cz)`, or `0.0` if out of bounds.
///
/// # Safety
///
/// `field` must be null or a valid pointer to a live [`TsWaterField`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_depth_at(
    field: *const TsWaterField,
    cx: i32,
    cz: i32,
) -> f32 {
    // SAFETY: Caller guarantees `field` is valid when non-null.
    unsafe { field.as_ref() }.map_or(0.0, |f| f.inner.depth_at(cx, cz))
}

/// Returns underground cave water depth at column `(cx, cz)`, or `0.0` if out of bounds.
///
/// # Safety
///
/// `field` must be null or a valid pointer to a live [`TsWaterField`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_cave_depth_at(
    field: *const TsWaterField,
    cx: i32,
    cz: i32,
) -> f32 {
    // SAFETY: Caller guarantees `field` is valid when non-null.
    unsafe { field.as_ref() }.map_or(0.0, |f| f.inner.cave_depth_at(cx, cz))
}

/// Extracts a closed 3D volumetric Surface Nets water mesh from `field`.
///
/// Must be freed with [`terrasculpt_water_mesh_free`].
///
/// # Safety
///
/// `field` must be a valid non-null pointer to a live [`TsWaterField`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_field_extract_mesh(
    field: *const TsWaterField,
    min_depth: f32,
) -> *mut TsWaterMeshBuffer {
    // SAFETY: Caller guarantees `field` is valid when non-null.
    let Some(f) = (unsafe { field.as_ref() }) else {
        return ptr::null_mut();
    };
    let wm = f.inner.extract_mesh(min_depth);
    let vertices = wm
        .vertices
        .into_iter()
        .map(|v| TsWaterMeshVertex {
            position: v.position,
            normal: v.normal,
            velocity: v.velocity,
            depth: v.depth,
        })
        .collect();
    Box::into_raw(Box::new(TsWaterMeshBuffer {
        vertices,
        indices: wm.indices,
    }))
}

/// Returns the number of vertices in a [`TsWaterMeshBuffer`].
///
/// # Safety
///
/// `mesh` must be null or a valid pointer to a live [`TsWaterMeshBuffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_mesh_vertex_count(
    mesh: *const TsWaterMeshBuffer,
) -> usize {
    // SAFETY: Caller guarantees `mesh` is valid when non-null.
    unsafe { mesh.as_ref() }.map_or(0, |m| m.vertices.len())
}

/// Returns a pointer to the contiguous [`TsWaterMeshVertex`] array in `mesh`.
///
/// # Safety
///
/// `mesh` must be null or a valid pointer to a live [`TsWaterMeshBuffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_mesh_vertices(
    mesh: *const TsWaterMeshBuffer,
) -> *const TsWaterMeshVertex {
    // SAFETY: Caller guarantees `mesh` is valid when non-null.
    unsafe { mesh.as_ref() }.map_or(ptr::null(), |m| m.vertices.as_ptr())
}

/// Returns the number of triangle indices in a [`TsWaterMeshBuffer`].
///
/// # Safety
///
/// `mesh` must be null or a valid pointer to a live [`TsWaterMeshBuffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_mesh_index_count(
    mesh: *const TsWaterMeshBuffer,
) -> usize {
    // SAFETY: Caller guarantees `mesh` is valid when non-null.
    unsafe { mesh.as_ref() }.map_or(0, |m| m.indices.len())
}

/// Returns a pointer to the contiguous `u32` triangle index array in `mesh`.
///
/// # Safety
///
/// `mesh` must be null or a valid pointer to a live [`TsWaterMeshBuffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_mesh_indices(
    mesh: *const TsWaterMeshBuffer,
) -> *const u32 {
    // SAFETY: Caller guarantees `mesh` is valid when non-null.
    unsafe { mesh.as_ref() }.map_or(ptr::null(), |m| m.indices.as_ptr())
}

/// Frees a [`TsWaterMeshBuffer`] returned by [`terrasculpt_water_field_extract_mesh`].
///
/// # Safety
///
/// `mesh` must be null or a live pointer not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_water_mesh_free(mesh: *mut TsWaterMeshBuffer) {
    if !mesh.is_null() {
        // SAFETY: Caller guarantees `mesh` came from `Box::into_raw` and is not double-freed.
        unsafe {
            drop(Box::from_raw(mesh));
        }
    }
}

/// Returns the default [`TsHydraulicErosionConfig`].
#[unsafe(no_mangle)]
pub extern "C" fn terrasculpt_hydraulic_erosion_config_default() -> TsHydraulicErosionConfig {
    HydraulicErosionConfig::default().into()
}

/// Creates a [`TsHydraulicErosionField`] aligned to `water`'s grid bounds.
///
/// Must be freed with [`terrasculpt_erosion_field_free`].
///
/// # Safety
///
/// `water` must be a valid non-null pointer to a live [`TsWaterField`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_erosion_field_aligned_to(
    water: *const TsWaterField,
) -> *mut TsHydraulicErosionField {
    // SAFETY: Caller guarantees `water` is valid when non-null.
    let Some(w) = (unsafe { water.as_ref() }) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(TsHydraulicErosionField {
        inner: HydraulicErosionField::aligned_to(&w.inner),
    }))
}

/// Frees a [`TsHydraulicErosionField`] returned by [`terrasculpt_erosion_field_aligned_to`].
///
/// # Safety
///
/// `erosion` must be null or a live pointer not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_erosion_field_free(erosion: *mut TsHydraulicErosionField) {
    if !erosion.is_null() {
        // SAFETY: Caller guarantees `erosion` came from `Box::into_raw` and is not double-freed.
        unsafe {
            drop(Box::from_raw(erosion));
        }
    }
}

/// Advances flux-driven hydraulic erosion and weathered sediment transport by `dt` seconds.
///
/// # Safety
///
/// `erosion`, `world`, and `water` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_erosion_field_step(
    erosion: *mut TsHydraulicErosionField,
    world: *mut TsWorld,
    water: *const TsWaterField,
    dt: f32,
    config: TsHydraulicErosionConfig,
) -> TsHydraulicErosionReport {
    // SAFETY: Caller guarantees all pointers are valid and `erosion`/`world` are exclusively borrowed.
    let (Some(e), Some(w), Some(wf)) = (
        unsafe { erosion.as_mut() },
        unsafe { world.as_mut() },
        unsafe { water.as_ref() },
    ) else {
        return TsHydraulicErosionReport::default();
    };
    e.inner
        .step(&mut w.inner, &wf.inner, dt, config.into())
        .into()
}

/// Returns the default [`TsDropletErosionConfig`].
#[unsafe(no_mangle)]
pub extern "C" fn terrasculpt_droplet_erosion_config_default() -> TsDropletErosionConfig {
    DropletErosionConfig::default().into()
}

/// Runs the deterministic Lagrangian raindrop erosion brush inside `(center_x, center_z, spawn_radius)`.
///
/// # Safety
///
/// `world` must be a valid non-null pointer to a live [`TsWorld`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn terrasculpt_world_erode_droplets(
    world: *mut TsWorld,
    center_x: f32,
    center_z: f32,
    spawn_radius: f32,
    droplet_count: usize,
    config: TsDropletErosionConfig,
) -> TsDropletErosionReport {
    // SAFETY: Caller guarantees `world` is valid and exclusively borrowed.
    let Some(w) = (unsafe { world.as_mut() }) else {
        return TsDropletErosionReport::default();
    };
    erode_droplets(
        &mut w.inner,
        center_x,
        center_z,
        spawn_radius,
        droplet_count,
        config.into(),
    )
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use terrasculpt_core::presets;

    #[test]
    fn abi_version_matches_constant() {
        assert_eq!(terrasculpt_abi_version(), ABI_VERSION);
    }

    #[test]
    fn ffi_world_roundtrip_sculpt_raycast_and_mesh() {
        let world = terrasculpt_world_new(1.0);
        assert!(!world.is_null());

        unsafe {
            for z in 0..8 {
                for x in 0..8 {
                    terrasculpt_world_insert_column_material(
                        world,
                        x,
                        z,
                        0.0,
                        10.0,
                        presets::LIMESTONE.raw(),
                    );
                }
            }
            let dug = terrasculpt_world_carve_sphere(
                world,
                TsVec3 {
                    x: 4.5,
                    y: 5.0,
                    z: 4.5,
                },
                2.0,
                true,
            );
            assert!(dug > 0.0);
            assert!(!terrasculpt_world_is_solid(world, 4.5, 5.0, 4.5));

            let mut hit = TsRaycastHit::default();
            let did_hit = terrasculpt_world_raycast(
                world,
                TsVec3 {
                    x: 4.5,
                    y: 5.0,
                    z: 4.5,
                },
                TsVec3 {
                    x: 0.0,
                    y: 1.0,
                    z: 0.0,
                },
                10.0,
                &raw mut hit,
            );
            assert!(did_hit);
            assert_eq!(hit.material_id, presets::LIMESTONE.raw());
            assert!(hit.normal.y < -0.9);

            let mesh = terrasculpt_world_extract_chunk_mesh(world, 0, 0);
            assert!(!mesh.is_null());
            assert!(terrasculpt_mesh_vertex_count(mesh) > 0);
            assert!(terrasculpt_mesh_index_count(mesh) > 0);
            assert!(!terrasculpt_mesh_vertices(mesh).is_null());
            assert!(!terrasculpt_mesh_indices(mesh).is_null());

            terrasculpt_mesh_free(mesh);
            terrasculpt_world_free(world);
        }
    }

    #[test]
    fn ffi_smooth_meshing_lod_skirts_and_blend_weights() {
        let world = terrasculpt_world_new(1.0);
        assert!(!world.is_null());

        unsafe {
            for z in 0..16 {
                for x in 0..16 {
                    let mat = if x < 8 {
                        presets::TOPSOIL.raw()
                    } else {
                        presets::SAND.raw()
                    };
                    terrasculpt_world_insert_column_material(world, x, z, 0.0, 5.0, mat);
                }
            }

            let smooth_cfg = terrasculpt_meshing_config_smooth();
            assert_eq!(smooth_cfg.mode, TS_MESH_MODE_SMOOTH);
            assert_eq!(smooth_cfg.lod, 0);

            let lod0 = terrasculpt_world_extract_chunk_mesh_with_config(world, 0, 0, smooth_cfg);
            let mut lod1_cfg = smooth_cfg;
            lod1_cfg.lod = 1;
            let lod1 = terrasculpt_world_extract_chunk_mesh_with_config(world, 0, 0, lod1_cfg);
            let mut skirt_cfg = lod1_cfg;
            skirt_cfg.border_skirt_depth = 2.0;
            let lod1_skirt =
                terrasculpt_world_extract_chunk_mesh_with_config(world, 0, 0, skirt_cfg);

            let n0 = terrasculpt_mesh_index_count(lod0);
            let n1 = terrasculpt_mesh_index_count(lod1);
            let n1_skirt = terrasculpt_mesh_index_count(lod1_skirt);
            assert!(
                n1 < n0,
                "LOD 1 ({n1}) should emit fewer indices than LOD 0 ({n0})"
            );
            assert!(
                n1_skirt > n1,
                "border skirt ({n1_skirt}) should add perimeter indices over ({n1})"
            );

            // Verify non-zero blend weights across the topsoil/sand boundary.
            let vcount = terrasculpt_mesh_vertex_count(lod0);
            let verts = std::slice::from_raw_parts(terrasculpt_mesh_vertices(lod0), vcount);
            assert!(
                verts
                    .iter()
                    .any(|v| v.blend_weight > 0.0 && v.blend_material_id != v.material_id),
                "expected blended vertices along topsoil/sand border"
            );

            terrasculpt_mesh_free(lod0);
            terrasculpt_mesh_free(lod1);
            terrasculpt_mesh_free(lod1_skirt);
            terrasculpt_world_free(world);
        }
    }

    #[test]
    fn ffi_water_table_mechanics_collapses_saturated_clay_arch() {
        let world = terrasculpt_world_new(1.0);
        assert!(!world.is_null());

        unsafe {
            for z in 0..16 {
                for x in 0..16 {
                    terrasculpt_world_insert_column_material(
                        world,
                        x,
                        z,
                        0.0,
                        10.0,
                        presets::CLAY.raw(),
                    );
                }
            }
            // Carve a wide underground chamber beneath clay so saturation weakens cohesion.
            let carved = terrasculpt_world_carve_sphere(
                world,
                TsVec3 {
                    x: 8.0,
                    y: 4.5,
                    z: 8.0,
                },
                3.5,
                false,
            );
            assert!(carved > 0.0);

            let report = terrasculpt_world_step_mechanics_dirty_with_water_table(
                world,
                4,
                6,
                true,
                0.45,
                TsWaterTableConfig {
                    water_level: 12.0,
                    capillary_height: 3.0,
                },
            );
            assert!(
                report.collapsed_intervals > 0 && report.collapsed_volume > 0.0,
                "expected saturated clay ceiling to collapse, got {report:?}"
            );

            terrasculpt_world_free(world);
        }
    }

    #[test]
    fn ffi_water_hydrology_mesh_and_erosion_roundtrip() {
        let world = terrasculpt_world_new(1.0);
        assert!(!world.is_null());

        unsafe {
            for z in 0..16 {
                for x in 0..16 {
                    let h = if x < 10 {
                        12.0 - f32::from(u8::try_from(x).unwrap()) * 0.6
                    } else {
                        6.0
                    };
                    terrasculpt_world_insert_column_material(
                        world,
                        x,
                        z,
                        0.0,
                        2.0,
                        presets::BEDROCK.raw(),
                    );
                    terrasculpt_world_insert_column_material(
                        world,
                        x,
                        z,
                        2.0,
                        h,
                        presets::SAND.raw(),
                    );
                }
            }

            let water = terrasculpt_water_field_from_world(world);
            assert!(!water.is_null());
            let erosion = terrasculpt_erosion_field_aligned_to(water);
            assert!(!erosion.is_null());

            terrasculpt_water_field_set_aquifer_level(water, 5.0);
            let wcfg = terrasculpt_water_sim_config_hydrological();
            let ecfg = terrasculpt_hydraulic_erosion_config_default();

            let mut total_eroded = 0.0_f32;
            for _ in 0..25 {
                terrasculpt_water_field_add_spring(water, world, 2.5, 8.0, 2.2, 2.5, 0.1);
                let wrep = terrasculpt_water_field_step(water, world, 0.1, wcfg);
                assert!(wrep.total_volume > 0.0);
                let erep = terrasculpt_erosion_field_step(erosion, world, water, 0.1, ecfg);
                total_eroded += erep.eroded_volume;
            }
            assert!(total_eroded > 0.0);

            let wmesh = terrasculpt_water_field_extract_mesh(water, 0.02);
            assert!(!wmesh.is_null());
            assert!(terrasculpt_water_mesh_index_count(wmesh) > 0);
            assert!(!terrasculpt_water_mesh_vertices(wmesh).is_null());
            assert!(!terrasculpt_water_mesh_indices(wmesh).is_null());

            let dcfg = terrasculpt_droplet_erosion_config_default();
            let drep = terrasculpt_world_erode_droplets(world, 6.0, 8.0, 4.0, 120, dcfg);
            assert_eq!(drep.droplets_simulated, 120);
            assert!(drep.eroded_volume > 0.0);

            terrasculpt_water_mesh_free(wmesh);
            terrasculpt_erosion_field_free(erosion);
            terrasculpt_water_field_free(water);
            terrasculpt_world_free(world);
        }
    }
}
