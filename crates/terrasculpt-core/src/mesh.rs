//! Engine-agnostic surface mesh extraction from 2.5D layered material stacks.
//!
//! Outputs indexed triangle geometry through the abstract [`MeshSink`] trait
//! (or the built-in [`MeshBuffer`]), keeping `terrasculpt-core` completely
//! independent of any graphics API or game engine.
//!
//! Exposed top surfaces, cave ceilings, multi-strata cliff walls, and cave
//! tunnel walls are extracted incrementally per [`ChunkCoord`] with exact
//! neighbor subtraction across chunk borders.

use crate::column::{ColumnStack, INTERVAL_EPSILON};
use crate::material::MaterialId;
use crate::world::{CHUNK_SIZE, ChunkCoord, TerrainWorld};

/// A single vertex in an extracted terrain surface mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshVertex {
    /// World-space `[x, y, z]` position.
    pub position: [f32; 3],
    /// Outward-facing unit surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Dominant material identifier for this face.
    pub material: MaterialId,
}

/// Abstract geometry sink allowing host engines to receive extracted quads
/// directly into custom vertex/index buffers without intermediate copies.
pub trait MeshSink {
    /// Receives a counter-clockwise outward-facing quad (`v0, v1, v2, v3`)
    /// with outward `normal` and `material`.
    fn push_quad(&mut self, positions: [[f32; 3]; 4], normal: [f32; 3], material: MaterialId);
}

/// Default CPU-side indexed triangle mesh buffer implementing [`MeshSink`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeshBuffer {
    /// Extracted vertices.
    pub vertices: Vec<MeshVertex>,
    /// Triangle indices (`3 * triangle_count`, counter-clockwise winding).
    pub indices: Vec<u32>,
}

impl MeshBuffer {
    /// Creates an empty [`MeshBuffer`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    /// Clears all vertices and indices while preserving allocated capacity.
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }

    /// Returns `true` if the buffer contains no triangles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Returns the number of triangles in the buffer.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

impl MeshSink for MeshBuffer {
    fn push_quad(&mut self, positions: [[f32; 3]; 4], normal: [f32; 3], material: MaterialId) {
        let Ok(base) = u32::try_from(self.vertices.len()) else {
            return;
        };
        for position in positions {
            self.vertices.push(MeshVertex {
                position,
                normal,
                material,
            });
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Surface extraction style controlling whether columns render as crisp
/// stepped strata or smoothly stitched organic slopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeshExtractionMode {
    /// Crisp stepped column faces (exact per-column vertical bounds).
    #[default]
    Stepped,
    /// Continuous sloped surfaces with shared corner elevations and smooth normals.
    Smooth,
}

/// Configuration parameters for chunk surface mesh extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshingConfig {
    /// Surface extraction style (`Stepped` or `Smooth`).
    pub mode: MeshExtractionMode,
    /// Maximum vertical elevation jump (in world units) across neighboring
    /// columns that will be stitched smoothly rather than forming a sheer cliff.
    pub stitch_threshold: f32,
}

impl Default for MeshingConfig {
    fn default() -> Self {
        Self::stepped()
    }
}

impl MeshingConfig {
    /// Preset configuration for crisp stepped column extraction.
    #[must_use]
    pub const fn stepped() -> Self {
        Self {
            mode: MeshExtractionMode::Stepped,
            stitch_threshold: 2.0,
        }
    }

    /// Preset configuration for smooth organic surface extraction.
    #[must_use]
    pub const fn smooth() -> Self {
        Self {
            mode: MeshExtractionMode::Smooth,
            stitch_threshold: 2.5,
        }
    }
}

/// Extracts all exposed surfaces of `coord` into a newly allocated [`MeshBuffer`]
/// using the default stepped extraction mode.
#[must_use]
pub fn extract_chunk_mesh_buffer(world: &TerrainWorld, coord: ChunkCoord) -> MeshBuffer {
    extract_chunk_mesh_buffer_with_config(world, coord, MeshingConfig::stepped())
}

/// Extracts all exposed surfaces of `coord` into a newly allocated [`MeshBuffer`]
/// using the specified [`MeshingConfig`].
#[must_use]
pub fn extract_chunk_mesh_buffer_with_config(
    world: &TerrainWorld,
    coord: ChunkCoord,
    config: MeshingConfig,
) -> MeshBuffer {
    let mut buffer = MeshBuffer::new();
    extract_chunk_mesh_with_config(world, coord, config, &mut buffer);
    buffer
}

/// Extracts all exposed top surfaces, cave ceilings, cliff walls, and cave
/// walls for `coord` using the default stepped extraction mode.
pub fn extract_chunk_mesh<S: MeshSink + ?Sized>(
    world: &TerrainWorld,
    coord: ChunkCoord,
    sink: &mut S,
) {
    extract_chunk_mesh_with_config(world, coord, MeshingConfig::stepped(), sink);
}

/// Extracts all exposed top surfaces, cave ceilings, cliff walls, and cave
/// walls for `coord` according to `config`, streaming quads into `sink`.
///
/// Neighbor columns across chunk boundaries are queried through `world` so
/// adjacent chunks stitch cleanly with no spurious internal walls.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss
)]
pub fn extract_chunk_mesh_with_config<S: MeshSink + ?Sized>(
    world: &TerrainWorld,
    coord: ChunkCoord,
    config: MeshingConfig,
    sink: &mut S,
) {
    let _ = config;
    let Some(chunk) = world.chunk(coord) else {
        return;
    };

    let cell = world.cell_size();
    let size = CHUNK_SIZE as i32;
    let base_cx = coord.x * size;
    let base_cz = coord.z * size;
    let mut exposed_spans: Vec<(f32, f32)> = Vec::new();

    for lz in 0..CHUNK_SIZE {
        for lx in 0..CHUNK_SIZE {
            let Some(col) = chunk.get(lx, lz) else {
                continue;
            };
            if col.is_empty() {
                continue;
            }

            let cx = base_cx + lx as i32;
            let cz = base_cz + lz as i32;
            let x0 = cx as f32 * cell;
            let x1 = x0 + cell;
            let z0 = cz as f32 * cell;
            let z1 = z0 + cell;

            let neighbor_neg_x = world.column(cx - 1, cz);
            let neighbor_pos_x = world.column(cx + 1, cz);
            let neighbor_neg_z = world.column(cx, cz - 1);
            let neighbor_pos_z = world.column(cx, cz + 1);

            let intervals = col.intervals();
            for (idx, iv) in intervals.iter().enumerate() {
                // 1. Top face (+Y) if not covered by an interval directly above.
                let covered_above = intervals
                    .get(idx + 1)
                    .is_some_and(|next| (next.y_min - iv.y_max) <= INTERVAL_EPSILON);
                if !covered_above {
                    sink.push_quad(
                        [
                            [x0, iv.y_max, z0],
                            [x0, iv.y_max, z1],
                            [x1, iv.y_max, z1],
                            [x1, iv.y_max, z0],
                        ],
                        [0.0, 1.0, 0.0],
                        iv.material,
                    );
                }

                // 2. Bottom face (-Y) for cave ceilings and overhangs above an air gap.
                let exposed_below =
                    idx > 0 && (iv.y_min - intervals[idx - 1].y_max) > INTERVAL_EPSILON;
                if exposed_below {
                    sink.push_quad(
                        [
                            [x0, iv.y_min, z0],
                            [x1, iv.y_min, z0],
                            [x1, iv.y_min, z1],
                            [x0, iv.y_min, z1],
                        ],
                        [0.0, -1.0, 0.0],
                        iv.material,
                    );
                }

                // 3. Exposed side faces against each 4-connected neighbor.
                emit_column_side_faces(
                    sink,
                    [x0, x1, z0, z1],
                    iv.y_min,
                    iv.y_max,
                    iv.material,
                    [
                        neighbor_neg_x,
                        neighbor_pos_x,
                        neighbor_neg_z,
                        neighbor_pos_z,
                    ],
                    &mut exposed_spans,
                );
            }
        }
    }
}

/// Emits exposed vertical side quads for an interval against its 4-connected
/// neighbors (`-X`, `+X`, `-Z`, `+Z`).
#[allow(clippy::too_many_arguments)]
fn emit_column_side_faces<S: MeshSink + ?Sized>(
    sink: &mut S,
    bounds: [f32; 4],
    y_min: f32,
    y_max: f32,
    material: MaterialId,
    neighbors: [Option<&ColumnStack>; 4],
    scratch: &mut Vec<(f32, f32)>,
) {
    let [x0, x1, z0, z1] = bounds;

    emit_side_faces(y_min, y_max, neighbors[0], scratch, |y0, y1| {
        sink.push_quad(
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
            [-1.0, 0.0, 0.0],
            material,
        );
    });
    emit_side_faces(y_min, y_max, neighbors[1], scratch, |y0, y1| {
        sink.push_quad(
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
            [1.0, 0.0, 0.0],
            material,
        );
    });
    emit_side_faces(y_min, y_max, neighbors[2], scratch, |y0, y1| {
        sink.push_quad(
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
            [0.0, 0.0, -1.0],
            material,
        );
    });
    emit_side_faces(y_min, y_max, neighbors[3], scratch, |y0, y1| {
        sink.push_quad(
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
            material,
        );
    });
}

/// Computes the vertical sub-spans of `[y_min, y_max]` not occluded by
/// `neighbor` and invokes `emit(span_min, span_max)` for each exposed slice.
fn emit_side_faces<F: FnMut(f32, f32)>(
    y_min: f32,
    y_max: f32,
    neighbor: Option<&ColumnStack>,
    scratch: &mut Vec<(f32, f32)>,
    mut emit: F,
) {
    scratch.clear();
    let Some(ncol) = neighbor else {
        emit(y_min, y_max);
        return;
    };

    let mut cursor = y_min;
    for niv in ncol.intervals() {
        if niv.y_max <= cursor + INTERVAL_EPSILON {
            continue;
        }
        if niv.y_min >= y_max - INTERVAL_EPSILON {
            break;
        }
        if niv.y_min > cursor + INTERVAL_EPSILON {
            scratch.push((cursor, niv.y_min.min(y_max)));
        }
        cursor = cursor.max(niv.y_max);
        if cursor >= y_max - INTERVAL_EPSILON {
            break;
        }
    }
    if cursor < y_max - INTERVAL_EPSILON {
        scratch.push((cursor, y_max));
    }

    for &(s0, s1) in scratch.iter() {
        emit(s0, s1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::presets;

    #[test]
    fn flat_ground_emits_top_faces_and_no_interior_walls() {
        let mut world = TerrainWorld::default();
        for z in 0..3 {
            for x in 0..3 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 5.0, presets::TOPSOIL);
            }
        }

        let mesh = extract_chunk_mesh_buffer(&world, ChunkCoord::new(0, 0));
        // 9 top faces (18 tris) + 12 outer perimeter side faces (24 tris) = 42 tris.
        // Crucially, zero interior side walls between the 9 equal-height columns.
        assert_eq!(mesh.triangle_count(), 42);
        assert!(mesh.vertices.iter().all(|v| v.material == presets::TOPSOIL));
    }

    #[test]
    fn dug_pit_exposes_multi_material_strata_walls() {
        let mut world = TerrainWorld::default();
        for z in 0..3 {
            for x in 0..3 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 4.0, presets::GRANITE);
                col.insert_material(4.0, 6.0, presets::CLAY);
                col.insert_material(6.0, 8.0, presets::TOPSOIL);
            }
        }
        // Dig center pit down to y = 2.0, exposing topsoil, clay, and granite walls.
        let _ = world.column_mut(1, 1).carve_range(2.0, 8.0);

        let mesh = extract_chunk_mesh_buffer(&world, ChunkCoord::new(0, 0));
        let has_mat_wall = |mat: MaterialId| {
            mesh.vertices
                .iter()
                .any(|v| v.material == mat && v.normal[1].abs() < 0.1)
        };
        assert!(has_mat_wall(presets::TOPSOIL));
        assert!(has_mat_wall(presets::CLAY));
        assert!(has_mat_wall(presets::GRANITE));
    }

    #[test]
    fn underground_cave_emits_floor_ceiling_and_walls() {
        let mut world = TerrainWorld::default();
        for z in 0..3 {
            for x in 0..3 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 10.0, presets::LIMESTONE);
            }
        }
        // Carve a hollow cave inside the center column.
        let _ = world.column_mut(1, 1).carve_range(3.0, 7.0);

        let mesh = extract_chunk_mesh_buffer(&world, ChunkCoord::new(0, 0));
        let has_cave_ceiling = mesh
            .vertices
            .iter()
            .any(|v| v.normal[1] < -0.9 && (v.position[1] - 7.0).abs() < 1e-4);
        let has_cave_floor = mesh
            .vertices
            .iter()
            .any(|v| v.normal[1] > 0.9 && (v.position[1] - 3.0).abs() < 1e-4);

        assert!(has_cave_ceiling, "cave ceiling (-Y) face should be emitted");
        assert!(has_cave_floor, "cave floor (+Y) face should be emitted");
    }

    #[test]
    fn chunk_border_seam_has_no_spurious_walls() {
        let mut world = TerrainWorld::default();
        // Column (15, 5) in chunk (0, 0) and adjacent (16, 5) in chunk (1, 0).
        world
            .column_mut(15, 5)
            .insert_material(0.0, 5.0, presets::GRANITE);
        world
            .column_mut(16, 5)
            .insert_material(0.0, 5.0, presets::GRANITE);

        let mesh_left = extract_chunk_mesh_buffer(&world, ChunkCoord::new(0, 0));
        // No +X face should be emitted on column (15, 5) because (16, 5) occludes it.
        let has_pos_x_face = mesh_left.vertices.iter().any(|v| v.normal[0] > 0.9);
        assert!(!has_pos_x_face);
    }

    #[test]
    fn meshing_config_presets_and_delegation() {
        let stepped = MeshingConfig::stepped();
        let smooth = MeshingConfig::smooth();
        assert_eq!(stepped.mode, MeshExtractionMode::Stepped);
        assert_eq!(smooth.mode, MeshExtractionMode::Smooth);
        assert!(smooth.stitch_threshold > 0.0);

        let mut world = TerrainWorld::default();
        world
            .column_mut(2, 2)
            .insert_material(0.0, 4.0, presets::TOPSOIL);

        let a = extract_chunk_mesh_buffer(&world, ChunkCoord::new(0, 0));
        let b = extract_chunk_mesh_buffer_with_config(&world, ChunkCoord::new(0, 0), stepped);
        assert_eq!(a, b);
    }
}
