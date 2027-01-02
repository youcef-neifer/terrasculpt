//! Stateful terrain scene session for interactive MCP inspection and sculpting.

use terrasculpt_core::material::presets;
use terrasculpt_core::{
    CarveCapsule, CarveSphere, ChunkCoord, ChunkSdfGrid, CollapseConfig, DigBrush,
    DropletErosionConfig, Falloff, MaterialId, MaterialRegistry, MeshBuffer, RaiseBrush, SdfConfig,
    SlumpConfig, TerrainWorld, Vec3, WaterField, WaterMeshBuffer, WaterSimConfig,
    WaterTableMoisture, erode_droplets_with_moisture, extract_chunk_surface_nets_with_scratch,
    step_mechanics_with_moisture,
};

/// Default water level used for the showcase scene.
pub const DEFAULT_WATER_LEVEL: f32 = 10.5;

/// Summary statistics for the currently loaded terrain scene.
#[derive(Debug, Clone)]
pub struct SceneInfo {
    /// Active preset name (`"showcase"`, `"flat"`, or `"hill"`).
    pub scene_name: String,
    /// Number of loaded terrain chunks.
    pub chunk_count: usize,
    /// Total terrain mesh vertices.
    pub terrain_vertices: usize,
    /// Total terrain mesh triangles.
    pub terrain_triangles: usize,
    /// Total water mesh vertices.
    pub water_vertices: usize,
    /// Total water mesh triangles.
    pub water_triangles: usize,
    /// Axis-aligned bounding box minimum `[x, y, z]`.
    pub bounds_min: [f32; 3],
    /// Axis-aligned bounding box maximum `[x, y, z]`.
    pub bounds_max: [f32; 3],
}

/// A live, mutable `TerrainWorld` paired with its cached mesh and water state.
pub struct SceneSession {
    scene_name: String,
    world: TerrainWorld,
    mesh: MeshBuffer,
    water_field: Option<WaterField>,
    water_mesh: Option<WaterMeshBuffer>,
    water_level: Option<f32>,
}

impl Default for SceneSession {
    fn default() -> Self {
        Self::new("showcase", Some(DEFAULT_WATER_LEVEL))
    }
}

impl SceneSession {
    /// Creates a new scene session from a named preset (`"showcase"`, `"flat"`, `"hill"`).
    #[must_use]
    pub fn new(preset: &str, water_level: Option<f32>) -> Self {
        let mut session = Self {
            scene_name: String::new(),
            world: TerrainWorld::new(0.5, MaterialRegistry::with_earth_presets()),
            mesh: MeshBuffer::new(),
            water_field: None,
            water_mesh: None,
            water_level: None,
        };
        session.load_scene(preset, water_level);
        session
    }

    /// Loads or resets the session to a named terrain preset.
    pub fn load_scene(&mut self, preset: &str, water_level: Option<f32>) {
        let (canonical, world, default_water) = match preset {
            "flat" => ("flat", build_flat_world(), None),
            "hill" => ("hill", build_hill_world(), Some(9.5)),
            _ => (
                "showcase",
                build_showcase_world(),
                Some(DEFAULT_WATER_LEVEL),
            ),
        };
        self.scene_name = canonical.to_owned();
        self.world = world;
        self.water_level = water_level.or(default_water);
        self.rebuild_meshes();
    }

    /// Re-extracts the terrain mesh and water mesh from the current world state.
    pub fn rebuild_meshes(&mut self) {
        self.mesh = extract_full_mesh(&self.world);
        if let Some(level) = self.water_level {
            let (field, wmesh) = simulate_water(&self.world, level);
            self.water_field = Some(field);
            self.water_mesh = Some(wmesh);
        } else {
            self.water_field = None;
            self.water_mesh = None;
        }
    }

    /// Applies a sculpting operation to the active world and refreshes the mesh.
    ///
    /// Supported `op` values: `"raise"`, `"dig"`, `"carve_sphere"`, `"carve_capsule"`.
    ///
    /// # Errors
    /// Returns an error string if `op` is unknown.
    #[allow(clippy::too_many_arguments)]
    pub fn sculpt(
        &mut self,
        op: &str,
        center: Vec3,
        end: Option<Vec3>,
        radius: f32,
        strength: f32,
        material: MaterialId,
        mechanics_steps: usize,
        droplet_count: usize,
    ) -> Result<(), String> {
        match op {
            "raise" => {
                let _ = self.world.apply_sculpt(&RaiseBrush {
                    center_x: center.x,
                    center_z: center.z,
                    radius,
                    strength,
                    falloff: Falloff::Smooth,
                    material,
                });
            }
            "dig" => {
                let _ = self.world.apply_sculpt(&DigBrush {
                    center_x: center.x,
                    center_z: center.z,
                    radius,
                    depth: strength,
                    falloff: Falloff::Smooth,
                    respect_hardness: true,
                });
            }
            "carve_sphere" => {
                let _ = self.world.apply_sculpt(&CarveSphere {
                    center,
                    radius,
                    respect_hardness: true,
                });
            }
            "carve_capsule" => {
                let p1 = end.unwrap_or_else(|| Vec3::new(center.x + radius, center.y, center.z));
                let _ = self.world.apply_sculpt(&CarveCapsule {
                    start: center,
                    end: p1,
                    radius,
                    respect_hardness: true,
                });
            }
            other => {
                return Err(format!(
                    "unknown sculpt op '{other}'; expected raise, dig, carve_sphere, or carve_capsule"
                ));
            }
        }

        if mechanics_steps > 0 {
            let dirty = self.world.take_dirty_chunks();
            let mut events = Vec::new();
            let moisture = WaterTableMoisture {
                water_level: self.water_level.unwrap_or(0.0),
                capillary_height: 2.5,
            };
            let slump = SlumpConfig {
                iterations: mechanics_steps,
                transfer_rate: 0.35,
                min_transfer: 0.01,
            };
            let _ = step_mechanics_with_moisture(
                &mut self.world,
                &dirty,
                slump,
                CollapseConfig::default(),
                &moisture,
                &mut events,
            );
        }

        if droplet_count > 0 {
            let moisture = WaterTableMoisture {
                water_level: self.water_level.unwrap_or(0.0),
                capillary_height: 2.5,
            };
            let _ = erode_droplets_with_moisture(
                &mut self.world,
                center.x,
                center.z,
                radius.max(4.0),
                droplet_count,
                DropletErosionConfig::default(),
                Some(&moisture),
            );
        }

        self.rebuild_meshes();
        Ok(())
    }

    /// Returns the cached terrain mesh.
    #[must_use]
    pub const fn mesh(&self) -> &MeshBuffer {
        &self.mesh
    }

    /// Returns the cached water field, if water is active.
    #[must_use]
    pub const fn water_field(&self) -> Option<&WaterField> {
        self.water_field.as_ref()
    }

    /// Returns the cached water mesh, if water is active.
    #[must_use]
    pub const fn water_mesh(&self) -> Option<&WaterMeshBuffer> {
        self.water_mesh.as_ref()
    }

    /// Returns diagnostic statistics for the active scene.
    #[must_use]
    pub fn info(&self) -> SceneInfo {
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for v in &self.mesh.vertices {
            for i in 0..3 {
                bmin[i] = bmin[i].min(v.position[i]);
                bmax[i] = bmax[i].max(v.position[i]);
            }
        }
        if self.mesh.vertices.is_empty() {
            bmin = [0.0; 3];
            bmax = [0.0; 3];
        }
        SceneInfo {
            scene_name: self.scene_name.clone(),
            chunk_count: self.world.chunks().count(),
            terrain_vertices: self.mesh.vertices.len(),
            terrain_triangles: self.mesh.indices.len() / 3,
            water_vertices: self.water_mesh.as_ref().map_or(0, |w| w.vertices.len()),
            water_triangles: self.water_mesh.as_ref().map_or(0, |w| w.indices.len() / 3),
            bounds_min: bmin,
            bounds_max: bmax,
        }
    }
}

/// Resolves a material name (`"bedrock"`, `"granite"`, `"limestone"`, `"clay"`, `"sand"`, `"topsoil"`).
#[must_use]
pub fn parse_material(name: &str) -> MaterialId {
    match name {
        "bedrock" => presets::BEDROCK,
        "granite" | "stone" => presets::GRANITE,
        "limestone" => presets::LIMESTONE,
        "clay" => presets::CLAY,
        "sand" => presets::SAND,
        _ => presets::TOPSOIL,
    }
}

fn build_flat_world() -> TerrainWorld {
    let mut world = TerrainWorld::new(0.5, MaterialRegistry::with_earth_presets());
    for z in 0..64_i32 {
        for x in 0..64_i32 {
            let col = world.column_mut(x, z);
            col.insert_material(0.0, 2.0, presets::BEDROCK);
            col.insert_material(2.0, 10.0, presets::GRANITE);
            col.insert_material(10.0, 12.0, presets::TOPSOIL);
        }
    }
    world
}

fn build_hill_world() -> TerrainWorld {
    let mut world = build_flat_world();
    let _ = world.apply_sculpt(&RaiseBrush {
        center_x: 16.0,
        center_z: 16.0,
        radius: 10.0,
        strength: 7.5,
        falloff: Falloff::Smooth,
        material: presets::TOPSOIL,
    });
    let _ = world.apply_sculpt(&DigBrush {
        center_x: 8.0,
        center_z: 22.0,
        radius: 5.5,
        depth: 4.0,
        falloff: Falloff::Smooth,
        respect_hardness: true,
    });
    world
}

#[allow(clippy::cast_precision_loss)]
fn build_showcase_world() -> TerrainWorld {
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

    let _ = world.apply_sculpt(&RaiseBrush {
        center_x: 9.5,
        center_z: 9.5,
        radius: 8.5,
        strength: 9.5,
        material: presets::LIMESTONE,
        falloff: Falloff::Smooth,
    });
    let _ = world.apply_sculpt(&DigBrush {
        center_x: 23.5,
        center_z: 22.5,
        radius: 6.5,
        depth: 10.0,
        falloff: Falloff::Smooth,
        respect_hardness: true,
    });
    let _ = world.apply_sculpt(&CarveSphere {
        center: Vec3::new(11.5, 9.5, 11.5),
        radius: 4.2,
        respect_hardness: true,
    });
    let _ = world.apply_sculpt(&CarveCapsule {
        start: Vec3::new(19.5, 17.0, 12.5),
        end: Vec3::new(11.5, 9.5, 11.5),
        radius: 2.1,
        respect_hardness: true,
    });
    world
}

fn extract_full_mesh(world: &TerrainWorld) -> MeshBuffer {
    let mut combined = MeshBuffer::new();
    let mut coords: Vec<ChunkCoord> = world.chunks().map(|(c, _)| c).collect();
    coords.sort_unstable();

    let mut scratch = ChunkSdfGrid::new();
    let sdf_config = SdfConfig::default();
    for coord in coords {
        extract_chunk_surface_nets_with_scratch(
            world,
            coord,
            0,
            sdf_config,
            &mut scratch,
            &mut combined,
        );
    }
    combined
}

fn simulate_water(world: &TerrainWorld, water_level: f32) -> (WaterField, WaterMeshBuffer) {
    let mut water = WaterField::from_world_chunks(world);
    water.set_aquifer_level(water_level);
    let cfg = WaterSimConfig {
        infiltration_rate: 0.03,
        spring_emergence_rate: 4.5,
        aquifer_porosity: 0.65,
        ..WaterSimConfig::hydrological()
    };
    for step in 0..80 {
        if step < 60 {
            water.add_spring(world, 21.0, 21.5, 2.5, 2.8, 0.08);
        }
        let _ = water.step(world, 0.08, cfg);
    }
    let mesh = water.extract_mesh(0.025);
    (water, mesh)
}
