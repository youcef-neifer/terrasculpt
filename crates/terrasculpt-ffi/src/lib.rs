//! C ABI bindings for `terrasculpt-core`.
//!
//! Exposes a stable `extern "C"` interface matching `include/terrasculpt.h` so
//! C, C++, and game engine integrations can consume `TerraSculpt` without
//! depending directly on Rust.

use std::ptr;

use terrasculpt_core::{
    CarveCapsule, CarveSphere, ChunkCoord, CollapseConfig, DigBrush, Falloff, MaterialId,
    MaterialRegistry, NoopMechanicsHook, RaiseBrush, SlumpConfig, TerrainWorld, Vec3,
    extract_chunk_mesh_buffer, raycast, step_mechanics,
};

/// Current C ABI version number.
pub const ABI_VERSION: u32 = 1;

/// Opaque handle owning a [`TerrainWorld`].
pub struct TsWorld {
    inner: TerrainWorld,
}

/// Opaque handle owning an extracted C-compatible chunk mesh.
pub struct TsMeshBuffer {
    vertices: Vec<TsVertex>,
    indices: Vec<u32>,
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
    /// Explicit struct padding for stable C ABI alignment.
    pub reserved: u16,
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

/// Extracts the exposed surface mesh for chunk `(chunk_x, chunk_z)` into a
/// newly allocated [`TsMeshBuffer`].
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
    let Some(w) = (unsafe { world.as_ref() }) else {
        return ptr::null_mut();
    };
    let buf = extract_chunk_mesh_buffer(&w.inner, ChunkCoord::new(chunk_x, chunk_z));
    let vertices = buf
        .vertices
        .into_iter()
        .map(|v| TsVertex {
            position: v.position,
            normal: v.normal,
            material_id: v.material.raw(),
            reserved: 0,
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
}
