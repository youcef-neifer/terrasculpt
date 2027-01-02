//! Zero-dependency WebAssembly bridge for interactive browser sculpting with
//! `TerraSculpt`.
//!
//! Exposes a flat `extern "C"` ABI over WASM linear memory so any WebGL viewer
//! can perform live 3D raycasting, digging, elevating, cave carving, droplet
//! erosion, coupled hydrology, and incremental dirty-chunk Surface Nets
//! remeshing without external JS/WASM toolchains.

use std::collections::BTreeMap;
use std::ptr;
use std::sync::{Mutex, OnceLock};

use terrasculpt_core::material::presets;
use terrasculpt_core::{
    CarveCapsule, CarveSphere, ChunkCoord, ChunkSdfGrid, CollapseConfig, DigBrush,
    DropletErosionConfig, Falloff, HydraulicErosionConfig, HydraulicErosionField, MaterialId,
    MaterialRegistry, MeshBuffer, RaiseBrush, SdfConfig, SlumpConfig, TerrainWorld, Vec3,
    WaterField, WaterSimConfig, WaterTableMoisture, erode_droplets_with_moisture,
    extract_chunk_surface_nets_with_scratch, raycast, step_mechanics_with_moisture,
};

const WATER_LEVEL: f32 = 10.5;

fn material_rgb(id: MaterialId) -> [f32; 3] {
    match id {
        presets::TOPSOIL => [0.34, 0.56, 0.25],
        presets::SAND => [0.85, 0.76, 0.52],
        presets::CLAY => [0.68, 0.42, 0.28],
        presets::LIMESTONE => [0.73, 0.71, 0.64],
        presets::GRANITE => [0.43, 0.45, 0.49],
        presets::BEDROCK => [0.18, 0.19, 0.22],
        _ => [0.62, 0.60, 0.58],
    }
}

fn water_vertex_rgb(depth: f32, velocity: [f32; 2]) -> [f32; 3] {
    let depth_t = (depth / 2.8).clamp(0.0, 1.0);
    let speed = (velocity[0] * velocity[0] + velocity[1] * velocity[1]).sqrt();
    let foam = ((speed - 0.35) * 0.45).clamp(0.0, 0.45);
    let base = [
        0.16 + (0.04 - 0.16) * depth_t,
        0.76 + (0.34 - 0.76) * depth_t,
        0.92 + (0.72 - 0.92) * depth_t,
    ];
    [
        base[0] + (0.94 - base[0]) * foam,
        base[1] + (0.98 - base[1]) * foam,
        base[2] + (1.00 - base[2]) * foam,
    ]
}

struct WasmApp {
    world: TerrainWorld,
    water: WaterField,
    erosion: HydraulicErosionField,
    scratch: ChunkSdfGrid,
    chunk_meshes: BTreeMap<ChunkCoord, MeshBuffer>,
    /// Flat interleaved terrain vertices `[x, y, z, nx, ny, nz, r, g, b]`.
    mesh_verts: Vec<f32>,
    mesh_indices: Vec<u32>,
    /// Flat interleaved 3D water vertices `[x, y, z, nx, ny, nz, r, g, b]`.
    water_verts: Vec<f32>,
    water_indices: Vec<u32>,
    /// Last successful raycast hit `[x, y, z]`.
    last_hit: [f32; 3],
    /// Monotonic seed counter for droplet erosion strokes.
    droplet_seed: u64,
}

impl WasmApp {
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn new_showcase() -> Self {
        let mut world = TerrainWorld::new(0.5, MaterialRegistry::with_earth_presets());
        let cell = world.cell_size();
        for z in 0..64_i32 {
            for x in 0..64_i32 {
                let wx = (x as f32 + 0.5) * cell;
                let wz = (z as f32 + 0.5) * cell;
                let wave = (wx * 0.22).sin() * 0.8 + (wz * 0.19).cos() * 0.8;
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 2.0, presets::BEDROCK);
                col.insert_material(2.0, 9.0 + wave * 0.4, presets::GRANITE);
                col.insert_material(9.0 + wave * 0.4, 13.0 + wave * 0.6, presets::LIMESTONE);
                col.insert_material(13.0 + wave * 0.6, 15.0 + wave * 0.8, presets::CLAY);
                col.insert_material(15.0 + wave * 0.8, 16.8 + wave, presets::TOPSOIL);
            }
        }

        // NW mountain peak, SW sand dune, SE quarry pit, underground cavern + tunnel.
        let _ = world.apply_sculpt(&RaiseBrush {
            center_x: 9.5,
            center_z: 9.5,
            radius: 8.5,
            strength: 9.5,
            material: presets::LIMESTONE,
            falloff: Falloff::Smooth,
        });
        let _ = world.apply_sculpt(&RaiseBrush {
            center_x: 9.5,
            center_z: 9.5,
            radius: 5.0,
            strength: 4.5,
            material: presets::GRANITE,
            falloff: Falloff::Smooth,
        });
        let _ = world.apply_sculpt(&RaiseBrush {
            center_x: 8.5,
            center_z: 23.0,
            radius: 5.0,
            strength: 8.0,
            material: presets::SAND,
            falloff: Falloff::Smooth,
        });
        let _ = world.apply_sculpt(&DigBrush {
            center_x: 22.5,
            center_z: 22.5,
            radius: 4.5,
            depth: 7.5,
            falloff: Falloff::Smooth,
            respect_hardness: true,
        });
        let _ = world.apply_sculpt(&CarveSphere {
            center: Vec3::new(12.5, 9.0, 10.5),
            radius: 4.5,
            respect_hardness: false,
        });
        let _ = world.apply_sculpt(&CarveCapsule {
            start: Vec3::new(18.5, 16.8, 12.0),
            end: Vec3::new(13.0, 9.8, 10.5),
            radius: 1.9,
            respect_hardness: false,
        });

        let water_table = WaterTableMoisture {
            water_level: WATER_LEVEL,
            capillary_height: 3.5,
        };
        let dirty = world.take_dirty_chunks();
        let mut events = Vec::new();
        let _ = step_mechanics_with_moisture(
            &mut world,
            &dirty,
            SlumpConfig {
                iterations: 8,
                transfer_rate: 0.35,
                min_transfer: 0.01,
            },
            CollapseConfig {
                max_cohesion_span: 10,
                ..CollapseConfig::default()
            },
            &water_table,
            &mut events,
        );

        let _ = erode_droplets_with_moisture(
            &mut world,
            9.5,
            9.5,
            8.0,
            500,
            DropletErosionConfig {
                erode_speed: 0.38,
                deposit_speed: 0.32,
                erode_radius: 1,
                seed: 0x7E57_2027,
                ..DropletErosionConfig::default()
            },
            Some(&water_table),
        );

        let mut water = WaterField::from_world_chunks(&world);
        water.set_aquifer_level(WATER_LEVEL);
        let wcfg = WaterSimConfig {
            infiltration_rate: 0.03,
            spring_emergence_rate: 4.5,
            aquifer_porosity: 0.65,
            ..WaterSimConfig::hydrological()
        };
        for step in 0..80 {
            if step < 65 {
                water.add_spring(&world, 21.0, 21.5, 2.5, 2.8, 0.08);
            }
            let _ = water.step(&world, 0.08, wcfg);
        }
        let erosion = HydraulicErosionField::aligned_to(&water);

        let mut app = Self {
            world,
            water,
            erosion,
            scratch: ChunkSdfGrid::new(),
            chunk_meshes: BTreeMap::new(),
            mesh_verts: Vec::new(),
            mesh_indices: Vec::new(),
            water_verts: Vec::new(),
            water_indices: Vec::new(),
            last_hit: [0.0; 3],
            droplet_seed: 1,
        };
        app.remesh_all();
        app.rebuild_water_mesh();
        app
    }

    fn remesh_all(&mut self) {
        let mut coords: Vec<ChunkCoord> = self.world.chunks().map(|(c, _)| c).collect();
        coords.sort_unstable();
        self.chunk_meshes.clear();
        let sdf_cfg = SdfConfig::default();
        for coord in coords {
            let mut buf = MeshBuffer::new();
            extract_chunk_surface_nets_with_scratch(
                &self.world,
                coord,
                0,
                sdf_cfg,
                &mut self.scratch,
                &mut buf,
            );
            self.chunk_meshes.insert(coord, buf);
        }
        let _ = self.world.take_dirty_chunks();
        self.pack_terrain_buffers();
    }

    fn remesh_dirty(&mut self) {
        let dirty = self.world.take_dirty_chunks();
        if dirty.is_empty() {
            return;
        }
        let sdf_cfg = SdfConfig::default();
        for coord in dirty {
            if self.world.chunk(coord).is_some() {
                let mut buf = MeshBuffer::new();
                extract_chunk_surface_nets_with_scratch(
                    &self.world,
                    coord,
                    0,
                    sdf_cfg,
                    &mut self.scratch,
                    &mut buf,
                );
                self.chunk_meshes.insert(coord, buf);
            }
        }
        self.pack_terrain_buffers();
    }

    #[allow(clippy::cast_possible_truncation)]
    fn pack_terrain_buffers(&mut self) {
        self.mesh_verts.clear();
        self.mesh_indices.clear();
        for buf in self.chunk_meshes.values() {
            let base = (self.mesh_verts.len() / 9) as u32;
            for v in &buf.vertices {
                let c0 = material_rgb(v.material);
                let c1 = material_rgb(v.blend_material);
                let t = v.blend_weight.clamp(0.0, 1.0);
                self.mesh_verts.extend_from_slice(&[
                    v.position[0],
                    v.position[1],
                    v.position[2],
                    v.normal[0],
                    v.normal[1],
                    v.normal[2],
                    c0[0] + (c1[0] - c0[0]) * t,
                    c0[1] + (c1[1] - c0[1]) * t,
                    c0[2] + (c1[2] - c0[2]) * t,
                ]);
            }
            for &idx in &buf.indices {
                self.mesh_indices.push(base + idx);
            }
        }
    }

    fn rebuild_water_mesh(&mut self) {
        self.water_verts.clear();
        self.water_indices.clear();
        let wm = self.water.extract_mesh(0.025);
        for v in &wm.vertices {
            let rgb = water_vertex_rgb(v.depth, v.velocity);
            self.water_verts.extend_from_slice(&[
                v.position[0],
                v.position[1],
                v.position[2],
                v.normal[0],
                v.normal[1],
                v.normal[2],
                rgb[0],
                rgb[1],
                rgb[2],
            ]);
        }
        self.water_indices.extend_from_slice(&wm.indices);
    }

    fn settle_dirty_and_remesh(&mut self) {
        let dirty = self.world.take_dirty_chunks();
        if dirty.is_empty() {
            return;
        }
        let mut events = Vec::new();
        let _ = step_mechanics_with_moisture(
            &mut self.world,
            &dirty,
            SlumpConfig {
                iterations: 4,
                transfer_rate: 0.35,
                min_transfer: 0.01,
            },
            CollapseConfig {
                max_cohesion_span: 10,
                ..CollapseConfig::default()
            },
            &self.water,
            &mut events,
        );
        // Re-mark the originally sculpted chunks alongside any mechanics-dirty chunks.
        for coord in dirty {
            self.world.mark_dirty(coord);
        }
        self.remesh_dirty();
    }
}

static APP: OnceLock<Mutex<Option<WasmApp>>> = OnceLock::new();

fn with_app<R>(f: impl FnOnce(&mut WasmApp) -> R) -> Option<R> {
    let lock = APP.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().ok()?;
    let app = guard.as_mut()?;
    Some(f(app))
}

/// Initializes (or resets) the interactive showcase world, hydrology, and meshes.
#[unsafe(no_mangle)]
pub extern "C" fn ts_init_showcase() {
    let lock = APP.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = lock.lock() {
        *guard = Some(WasmApp::new_showcase());
    }
}

/// Resets the interactive showcase world back to its initial state.
#[unsafe(no_mangle)]
pub extern "C" fn ts_reset() {
    ts_init_showcase();
}

/// Raycasts into the terrain from `(ox, oy, oz)` along `(dx, dy, dz)`.
///
/// Returns `1` on hit (storing `[x, y, z]` at [`ts_hit_ptr`]) or `0` on miss.
#[unsafe(no_mangle)]
pub extern "C" fn ts_raycast(
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    max_dist: f32,
) -> i32 {
    with_app(|app| {
        if let Some(hit) = raycast(
            &app.world,
            Vec3::new(ox, oy, oz),
            Vec3::new(dx, dy, dz),
            max_dist,
        ) {
            app.last_hit = [hit.position.x, hit.position.y, hit.position.z];
            1
        } else {
            0
        }
    })
    .unwrap_or(0)
}

/// Returns a pointer to the 3-float `[x, y, z]` result of the last [`ts_raycast`].
#[unsafe(no_mangle)]
pub extern "C" fn ts_hit_ptr() -> *const f32 {
    with_app(|app| app.last_hit.as_ptr()).unwrap_or(ptr::null())
}

/// Digs into the terrain at world `(x, z)` and incrementally remeshes dirty chunks.
#[unsafe(no_mangle)]
pub extern "C" fn ts_sculpt_dig(x: f32, z: f32, radius: f32, depth: f32) -> f32 {
    with_app(|app| {
        let res = app.world.apply_sculpt(&DigBrush {
            center_x: x,
            center_z: z,
            radius: radius.clamp(0.6, 8.0),
            depth: depth.clamp(0.2, 6.0),
            falloff: Falloff::Smooth,
            respect_hardness: true,
        });
        app.settle_dirty_and_remesh();
        res.total_excavated_volume()
    })
    .unwrap_or(0.0)
}

/// Elevates the terrain at world `(x, z)` with `material_id` and incrementally remeshes.
#[unsafe(no_mangle)]
pub extern "C" fn ts_sculpt_raise(
    x: f32,
    z: f32,
    radius: f32,
    strength: f32,
    material_id: u16,
) -> usize {
    with_app(|app| {
        let mat = MaterialId::new(material_id.min(4));
        let res = app.world.apply_sculpt(&RaiseBrush {
            center_x: x,
            center_z: z,
            radius: radius.clamp(0.6, 8.0),
            strength: strength.clamp(0.2, 6.0),
            material: mat,
            falloff: Falloff::Smooth,
        });
        app.settle_dirty_and_remesh();
        res.columns_modified
    })
    .unwrap_or(0)
}

/// Carves a 3D spherical cave/tunnel centered at `(x, y, z)` and incrementally remeshes.
#[unsafe(no_mangle)]
pub extern "C" fn ts_sculpt_carve_cave(x: f32, y: f32, z: f32, radius: f32) -> f32 {
    with_app(|app| {
        let res = app.world.apply_sculpt(&CarveSphere {
            center: Vec3::new(x, y, z),
            radius: radius.clamp(0.8, 6.0),
            respect_hardness: true,
        });
        app.settle_dirty_and_remesh();
        res.total_excavated_volume()
    })
    .unwrap_or(0.0)
}

/// Runs the interactive Lagrangian raindrop erosion brush at `(x, z)` and remeshes.
#[unsafe(no_mangle)]
pub extern "C" fn ts_sculpt_erode(x: f32, z: f32, radius: f32, droplets: u32) -> f32 {
    with_app(|app| {
        app.droplet_seed = app.droplet_seed.wrapping_add(1);
        let rep = erode_droplets_with_moisture(
            &mut app.world,
            x,
            z,
            radius.clamp(1.0, 10.0),
            (droplets as usize).clamp(10, 600),
            DropletErosionConfig {
                erode_speed: 0.42,
                deposit_speed: 0.35,
                erode_radius: 1,
                seed: 0x5EED_0000 ^ app.droplet_seed,
                ..DropletErosionConfig::default()
            },
            Some(&app.water),
        );
        app.remesh_dirty();
        rep.eroded_volume
    })
    .unwrap_or(0.0)
}

/// Injects water from a spring at `(x, z)`, advances hydrology & flux erosion
/// by `steps`, and refreshes the 3D volumetric water mesh.
#[unsafe(no_mangle)]
pub extern "C" fn ts_add_spring_and_step(x: f32, z: f32, radius: f32, steps: u32) -> f32 {
    with_app(|app| {
        let wcfg = WaterSimConfig {
            infiltration_rate: 0.03,
            spring_emergence_rate: 4.5,
            aquifer_porosity: 0.65,
            ..WaterSimConfig::hydrological()
        };
        let ecfg = HydraulicErosionConfig::default();
        let n = steps.clamp(1, 20);
        let mut last_vol = 0.0_f32;
        for _ in 0..n {
            app.water
                .add_spring(&app.world, x, z, radius.clamp(0.8, 5.0), 3.0, 0.08);
            let rep = app.water.step(&app.world, 0.08, wcfg);
            let _ = app.erosion.step(&mut app.world, &app.water, 0.08, ecfg);
            last_vol = rep.total_volume + rep.cave_volume;
        }
        app.remesh_dirty();
        app.rebuild_water_mesh();
        last_vol
    })
    .unwrap_or(0.0)
}

/// Pointer to interleaved terrain vertices (`9 * f32` per vertex).
#[unsafe(no_mangle)]
pub extern "C" fn ts_mesh_verts_ptr() -> *const f32 {
    with_app(|app| app.mesh_verts.as_ptr()).unwrap_or(ptr::null())
}

/// Number of `f32` elements in [`ts_mesh_verts_ptr`].
#[unsafe(no_mangle)]
pub extern "C" fn ts_mesh_verts_len() -> usize {
    with_app(|app| app.mesh_verts.len()).unwrap_or(0)
}

/// Pointer to terrain `u32` triangle indices.
#[unsafe(no_mangle)]
pub extern "C" fn ts_mesh_indices_ptr() -> *const u32 {
    with_app(|app| app.mesh_indices.as_ptr()).unwrap_or(ptr::null())
}

/// Number of `u32` indices in [`ts_mesh_indices_ptr`].
#[unsafe(no_mangle)]
pub extern "C" fn ts_mesh_indices_len() -> usize {
    with_app(|app| app.mesh_indices.len()).unwrap_or(0)
}

/// Pointer to interleaved 3D water vertices (`9 * f32` per vertex).
#[unsafe(no_mangle)]
pub extern "C" fn ts_water_verts_ptr() -> *const f32 {
    with_app(|app| app.water_verts.as_ptr()).unwrap_or(ptr::null())
}

/// Number of `f32` elements in [`ts_water_verts_ptr`].
#[unsafe(no_mangle)]
pub extern "C" fn ts_water_verts_len() -> usize {
    with_app(|app| app.water_verts.len()).unwrap_or(0)
}

/// Pointer to 3D water `u32` triangle indices.
#[unsafe(no_mangle)]
pub extern "C" fn ts_water_indices_ptr() -> *const u32 {
    with_app(|app| app.water_indices.as_ptr()).unwrap_or(ptr::null())
}

/// Number of `u32` indices in [`ts_water_indices_ptr`].
#[unsafe(no_mangle)]
pub extern "C" fn ts_water_indices_len() -> usize {
    with_app(|app| app.water_indices.len()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_bridge_init_raycast_sculpt_and_water_roundtrip() {
        ts_init_showcase();
        assert!(ts_mesh_verts_len() > 0);
        assert!(ts_mesh_indices_len() > 0);
        assert_eq!(ts_mesh_indices_len() % 3, 0);
        assert!(ts_water_indices_len() > 0);

        // Raycast downward onto the terrain center.
        let hit = ts_raycast(16.0, 40.0, 16.0, 0.0, -1.0, 0.0, 60.0);
        assert_eq!(hit, 1);

        // Dig, elevate, carve cave, erode droplets, and add spring water.
        let dug = ts_sculpt_dig(16.0, 16.0, 2.5, 2.0);
        assert!(dug > 0.0);
        let raised = ts_sculpt_raise(16.0, 24.0, 2.5, 2.5, presets::SAND.raw());
        assert!(raised > 0);
        let carved = ts_sculpt_carve_cave(16.0, 10.0, 16.0, 2.0);
        assert!(carved > 0.0);
        let eroded = ts_sculpt_erode(9.5, 9.5, 4.0, 80);
        assert!(eroded > 0.0);
        let water_vol = ts_add_spring_and_step(16.0, 16.0, 2.0, 4);
        assert!(water_vol > 0.0);
        assert!(ts_mesh_indices_len() > 0);
        assert!(ts_water_indices_len() > 0);
    }
}
