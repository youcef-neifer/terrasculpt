//! Engine-agnostic surface mesh extraction from 2.5D layered material stacks.
//!
//! Outputs indexed triangle geometry through the abstract [`MeshSink`] trait
//! (or the built-in [`MeshBuffer`]), keeping `terrasculpt-core` completely
//! independent of any graphics API or game engine.
//!
//! Exposed top surfaces, cave ceilings, multi-strata cliff walls, and cave
//! tunnel walls are extracted incrementally per [`ChunkCoord`] with exact
//! neighbor subtraction across chunk borders.

use std::collections::HashMap;

use crate::column::{ColumnStack, INTERVAL_EPSILON};
use crate::material::MaterialId;
use crate::math::fbm_2d;
use crate::world::{CHUNK_SIZE, ChunkCoord, TerrainWorld};

/// A single vertex in an extracted terrain surface mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshVertex {
    /// World-space `[x, y, z]` position.
    pub position: [f32; 3],
    /// Outward-facing unit surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Primary material identifier for this face (highest splat weight).
    pub material: MaterialId,
    /// Secondary material blended at this vertex across strata transitions.
    pub blend_material: MaterialId,
    /// Blend factor in `[0.0, 1.0]` weighting `blend_material` over `material`.
    pub blend_weight: f32,
    /// Top-4 geological materials influencing this vertex, sorted descending by weight.
    pub splat_materials: [MaterialId; 4],
    /// Normalized 4-channel material blend weights summing to `1.0`.
    pub splat_weights: [f32; 4],
}

/// Abstract geometry sink allowing host engines to receive extracted quads
/// directly into custom vertex/index buffers without intermediate copies.
pub trait MeshSink {
    /// Receives a counter-clockwise outward-facing quad (`v0, v1, v2, v3`)
    /// with a single flat outward `normal` and `material`.
    fn push_quad(&mut self, positions: [[f32; 3]; 4], normal: [f32; 3], material: MaterialId);

    /// Receives a counter-clockwise outward-facing quad (`v0, v1, v2, v3`)
    /// with distinct per-vertex `normals` and `material`.
    ///
    /// Defaults to delegating to [`Self::push_quad`] using `normals[0]`.
    fn push_smooth_quad(
        &mut self,
        positions: [[f32; 3]; 4],
        normals: [[f32; 3]; 4],
        material: MaterialId,
    ) {
        self.push_quad(positions, normals[0], material);
    }

    /// Receives a counter-clockwise outward-facing quad (`v0, v1, v2, v3`)
    /// with per-vertex normals and secondary material blend weights.
    ///
    /// Defaults to delegating to [`Self::push_smooth_quad`] ignoring blend weights.
    fn push_blended_quad(
        &mut self,
        positions: [[f32; 3]; 4],
        normals: [[f32; 3]; 4],
        material: MaterialId,
        blend_materials: [MaterialId; 4],
        blend_weights: [f32; 4],
    ) {
        let _ = (blend_materials, blend_weights);
        self.push_smooth_quad(positions, normals, material);
    }

    /// Receives a counter-clockwise outward-facing quad (`v0, v1, v2, v3`)
    /// with per-vertex normals and full 4-channel normalized material splat weights.
    ///
    /// Defaults to delegating to [`Self::push_blended_quad`] using the top two
    /// channels so existing 2-way sinks remain fully compatible.
    fn push_splat_quad(
        &mut self,
        positions: [[f32; 3]; 4],
        normals: [[f32; 3]; 4],
        splat_materials: [[MaterialId; 4]; 4],
        splat_weights: [[f32; 4]; 4],
    ) {
        let primary = splat_materials[0][0];
        let mut blend_mats = [primary; 4];
        let mut blend_ws = [0.0_f32; 4];
        for i in 0..4 {
            let m0 = splat_materials[i][0];
            let m1 = splat_materials[i][1];
            let w0 = splat_weights[i][0];
            let w1 = splat_weights[i][1];
            if m0 == primary {
                blend_mats[i] = m1;
                let denom = w0 + w1;
                blend_ws[i] = if denom > 1e-5 {
                    (w1 / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            } else if m1 == primary {
                blend_mats[i] = m0;
                let denom = w0 + w1;
                blend_ws[i] = if denom > 1e-5 {
                    (w0 / denom).clamp(0.0, 1.0)
                } else {
                    1.0
                };
            } else {
                blend_mats[i] = m0;
                blend_ws[i] = 1.0;
            }
        }
        self.push_blended_quad(positions, normals, primary, blend_mats, blend_ws);
    }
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
        self.push_smooth_quad(positions, [normal; 4], material);
    }

    fn push_smooth_quad(
        &mut self,
        positions: [[f32; 3]; 4],
        normals: [[f32; 3]; 4],
        material: MaterialId,
    ) {
        self.push_blended_quad(positions, normals, material, [material; 4], [0.0; 4]);
    }

    fn push_blended_quad(
        &mut self,
        positions: [[f32; 3]; 4],
        normals: [[f32; 3]; 4],
        material: MaterialId,
        blend_materials: [MaterialId; 4],
        blend_weights: [f32; 4],
    ) {
        let Ok(base) = u32::try_from(self.vertices.len()) else {
            return;
        };
        for i in 0..4 {
            let w = if blend_weights[i].is_finite() {
                blend_weights[i].clamp(0.0, 1.0)
            } else {
                0.0
            };
            let bm = blend_materials[i];
            let (splat_materials, splat_weights) = if bm == material || w <= 1e-6 {
                ([material; 4], [1.0, 0.0, 0.0, 0.0])
            } else if w >= 1.0 - 1e-6 {
                ([bm; 4], [1.0, 0.0, 0.0, 0.0])
            } else if 1.0 - w >= w {
                ([material, bm, material, material], [1.0 - w, w, 0.0, 0.0])
            } else {
                ([bm, material, bm, bm], [w, 1.0 - w, 0.0, 0.0])
            };
            self.vertices.push(MeshVertex {
                position: positions[i],
                normal: normals[i],
                material,
                blend_material: bm,
                blend_weight: w,
                splat_materials,
                splat_weights,
            });
        }
        let d02 = (positions[0][1] - positions[2][1]).abs();
        let d13 = (positions[1][1] - positions[3][1]).abs();
        if d02 <= d13 + 1e-5 {
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            self.indices.extend_from_slice(&[
                base,
                base + 1,
                base + 3,
                base + 1,
                base + 2,
                base + 3,
            ]);
        }
    }

    fn push_splat_quad(
        &mut self,
        positions: [[f32; 3]; 4],
        normals: [[f32; 3]; 4],
        splat_materials: [[MaterialId; 4]; 4],
        splat_weights: [[f32; 4]; 4],
    ) {
        let Ok(base) = u32::try_from(self.vertices.len()) else {
            return;
        };
        for i in 0..4 {
            let mats = splat_materials[i];
            let mut ws = splat_weights[i];
            let mut sum = 0.0_f32;
            for w in &mut ws {
                *w = if w.is_finite() { w.max(0.0) } else { 0.0 };
                sum += *w;
            }
            if sum > 1e-6 {
                for w in &mut ws {
                    *w /= sum;
                }
            } else {
                ws = [1.0, 0.0, 0.0, 0.0];
            }
            let top2_sum = ws[0] + ws[1];
            let (blend_material, blend_weight) = if mats[1] != mats[0] && top2_sum > 1e-5 {
                (mats[1], (ws[1] / top2_sum).clamp(0.0, 1.0))
            } else {
                (mats[0], 0.0)
            };
            self.vertices.push(MeshVertex {
                position: positions[i],
                normal: normals[i],
                material: mats[0],
                blend_material,
                blend_weight,
                splat_materials: mats,
                splat_weights: ws,
            });
        }
        let d02 = (positions[0][1] - positions[2][1]).abs();
        let d13 = (positions[1][1] - positions[3][1]).abs();
        if d02 <= d13 + 1e-5 {
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            self.indices.extend_from_slice(&[
                base,
                base + 1,
                base + 3,
                base + 1,
                base + 2,
                base + 3,
            ]);
        }
    }
}

/// Surface extraction style controlling whether columns render as crisp
/// stepped strata, smoothly stitched 2.5D slopes, or true 3D Surface Nets
/// isosurfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeshExtractionMode {
    /// Crisp stepped column faces (exact per-column vertical bounds).
    #[default]
    Stepped,
    /// Continuous sloped surfaces with shared corner elevations and smooth normals.
    Smooth,
    /// On-the-fly 3D Surface Nets isosurface extracted directly from 2.5D interval
    /// stacks with sub-cell zero-crossings and analytical `∇SDF` normals.
    SurfaceNets,
}

/// Maximum supported power-of-two chunk mesh LOD level (`2^4 = 16 = CHUNK_SIZE`).
pub const MAX_MESH_LOD: u8 = 4;

/// Configuration parameters for chunk surface mesh extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshingConfig {
    /// Surface extraction style (`Stepped`, `Smooth`, or `SurfaceNets`).
    pub mode: MeshExtractionMode,
    /// Maximum vertical elevation jump (in world units) across neighboring
    /// columns that will be stitched smoothly rather than forming a sheer cliff.
    pub stitch_threshold: f32,
    /// Power-of-two level-of-detail index in `0..=MAX_MESH_LOD`.
    /// `0` extracts every column (`step = 1`), `1` steps by `2`, up to `4` (`step = 16`).
    pub lod: u8,
    /// Vertical depth (in world units) of downward perimeter skirt quads emitted
    /// along chunk borders to hide T-junction cracks across mixed-LOD seams.
    /// `0.0` disables border skirts.
    pub border_skirt_depth: f32,
    /// Horizontal XZ corner bevel/relaxation strength in `[0.0, 0.35]` applied
    /// to vertical cave and cliff walls in [`MeshExtractionMode::Smooth`].
    /// `0.25` turns 90-degree diagonal staircases into straight 45-degree walls.
    pub wall_smoothing: f32,
    /// Number of watertight volume-preserving Taubin surface fairing iterations
    /// applied to extracted smooth or Surface Nets chunk meshes (`0` disables fairing).
    pub surface_smoothing: u8,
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
            lod: 0,
            border_skirt_depth: 0.0,
            wall_smoothing: 0.0,
            surface_smoothing: 0,
        }
    }

    /// Preset configuration for smooth organic surface extraction.
    #[must_use]
    pub const fn smooth() -> Self {
        Self {
            mode: MeshExtractionMode::Smooth,
            stitch_threshold: 2.5,
            lod: 0,
            border_skirt_depth: 0.0,
            wall_smoothing: 0.25,
            surface_smoothing: 0,
        }
    }

    /// Preset configuration for on-the-fly 3D Surface Nets isosurface extraction.
    #[must_use]
    pub const fn surface_nets() -> Self {
        Self {
            mode: MeshExtractionMode::SurfaceNets,
            stitch_threshold: 2.5,
            lod: 0,
            border_skirt_depth: 0.0,
            wall_smoothing: 0.0,
            surface_smoothing: 0,
        }
    }

    /// Returns a copy of this configuration with `lod` clamped to `0..=MAX_MESH_LOD`.
    #[must_use]
    pub const fn with_lod(mut self, lod: u8) -> Self {
        self.lod = if lod > MAX_MESH_LOD {
            MAX_MESH_LOD
        } else {
            lod
        };
        self
    }

    /// Returns a copy of this configuration with downward chunk border skirts
    /// of height `depth` (clamped to `>= 0.0`).
    #[must_use]
    pub const fn with_border_skirt(mut self, depth: f32) -> Self {
        self.border_skirt_depth = if depth > 0.0 { depth } else { 0.0 };
        self
    }

    /// Returns a copy of this configuration with horizontal wall corner
    /// smoothing strength clamped to `[0.0, 0.35]`.
    #[must_use]
    pub const fn with_wall_smoothing(mut self, strength: f32) -> Self {
        self.wall_smoothing = if strength <= 0.0 {
            0.0
        } else if strength >= 0.35 {
            0.35
        } else {
            strength
        };
        self
    }

    /// Returns a copy of this configuration with `iterations` passes of
    /// watertight volume-preserving Taubin surface fairing.
    #[must_use]
    pub const fn with_surface_smoothing(mut self, iterations: u8) -> Self {
        self.surface_smoothing = iterations;
        self
    }

    /// Returns the column stride (`1, 2, 4, 8, or 16`) corresponding to `self.lod`.
    #[must_use]
    pub const fn lod_step(self) -> usize {
        let clamped = if self.lod > MAX_MESH_LOD {
            MAX_MESH_LOD
        } else {
            self.lod
        };
        1usize << clamped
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
#[allow(clippy::cast_precision_loss)]
pub fn extract_chunk_mesh_buffer_with_config(
    world: &TerrainWorld,
    coord: ChunkCoord,
    config: MeshingConfig,
) -> MeshBuffer {
    let mut buffer = MeshBuffer::new();
    extract_chunk_mesh_with_config(world, coord, config, &mut buffer);
    if config.surface_smoothing > 0 && config.mode != MeshExtractionMode::Stepped {
        let cell = world.cell_size();
        let chunk_span = CHUNK_SIZE as f32 * cell;
        let x0 = coord.x as f32 * chunk_span;
        let z0 = coord.z as f32 * chunk_span;
        fair_mesh_buffer(
            &mut buffer,
            ([x0, x0 + chunk_span], [z0, z0 + chunk_span]),
            config.surface_smoothing,
        );
    }
    buffer
}

/// Applies `iterations` passes of watertight, volume-preserving Taubin
/// (`lambda / mu`) surface fairing to `mesh`, smoothing 90-degree Manhattan
/// staircase silhouettes on cliffs, sinkhole rims, and cavern interiors without
/// opening tears or shrinking mountains.
///
/// Vertices lying on `pinned_bounds_xz` (`([min_x, max_x], [min_z, max_z])`)
/// or on the `y = 0` bedrock plane remain strictly pinned so chunk borders and
/// outer cutaway skirts stay razor-straight and seam-free.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn fair_mesh_buffer(
    mesh: &mut MeshBuffer,
    pinned_bounds_xz: ([f32; 2], [f32; 2]),
    iterations: u8,
) {
    if iterations == 0 || mesh.vertices.is_empty() || mesh.indices.len() < 3 {
        return;
    }

    let ([min_x, max_x], [min_z, max_z]) = pinned_bounds_xz;
    let eps = 1e-3_f32;

    // 1. Weld co-located vertex positions into canonical position IDs so every
    //    incident quad/triangle moves in exact lockstep (watertight by construction).
    let mut pos_map: HashMap<(i64, i64, i64), usize> = HashMap::with_capacity(mesh.vertices.len());
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(mesh.vertices.len() / 2);
    let mut vertex_to_pos: Vec<usize> = Vec::with_capacity(mesh.vertices.len());

    for v in &mesh.vertices {
        let key = (
            (f64::from(v.position[0]) * 1000.0).round() as i64,
            (f64::from(v.position[1]) * 1000.0).round() as i64,
            (f64::from(v.position[2]) * 1000.0).round() as i64,
        );
        let pid = *pos_map.entry(key).or_insert_with(|| {
            let id = positions.len();
            positions.push(v.position);
            id
        });
        vertex_to_pos.push(pid);
    }

    let n_pos = positions.len();
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n_pos];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = vertex_to_pos[tri[0] as usize];
        let b = vertex_to_pos[tri[1] as usize];
        let c = vertex_to_pos[tri[2] as usize];
        if a == b || b == c || c == a {
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if !neighbors[u].contains(&v) {
                neighbors[u].push(v);
            }
            if !neighbors[v].contains(&u) {
                neighbors[v].push(u);
            }
        }
    }

    let pinned: Vec<bool> = positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            neighbors[i].is_empty()
                || p[0] <= min_x + eps
                || p[0] >= max_x - eps
                || p[2] <= min_z + eps
                || p[2] >= max_z - eps
                || p[1] <= eps
        })
        .collect();

    // 2. Volume-preserving Taubin smoothing (shrink lambda=0.50, inflate mu=-0.53).
    let mut scratch = positions.clone();
    for _ in 0..iterations {
        taubin_laplacian_pass(&positions, &neighbors, &pinned, 0.50, &mut scratch);
        taubin_laplacian_pass(&scratch, &neighbors, &pinned, -0.53, &mut positions);
    }

    // 3. Write smoothed positions back to all mesh vertices.
    for (v, &pid) in mesh.vertices.iter_mut().zip(&vertex_to_pos) {
        v.position = positions[pid];
    }

    // 4. Recompute smooth area-weighted vertex normals for interior vertices.
    let mut accum_normals: Vec<[f32; 3]> = vec![[0.0, 0.0, 0.0]; n_pos];
    for tri in mesh.indices.as_chunks::<3>().0 {
        let a = vertex_to_pos[tri[0] as usize];
        let b = vertex_to_pos[tri[1] as usize];
        let c = vertex_to_pos[tri[2] as usize];
        let p0 = positions[a];
        let p1 = positions[b];
        let p2 = positions[c];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let fn_x = e1[1] * e2[2] - e1[2] * e2[1];
        let fn_y = e1[2] * e2[0] - e1[0] * e2[2];
        let fn_z = e1[0] * e2[1] - e1[1] * e2[0];
        for pid in [a, b, c] {
            accum_normals[pid][0] += fn_x;
            accum_normals[pid][1] += fn_y;
            accum_normals[pid][2] += fn_z;
        }
    }

    for (v, &pid) in mesh.vertices.iter_mut().zip(&vertex_to_pos) {
        if pinned[pid] {
            continue;
        }
        let n = accum_normals[pid];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1e-6 {
            v.normal = [n[0] / len, n[1] / len, n[2] / len];
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn taubin_laplacian_pass(
    src: &[[f32; 3]],
    neighbors: &[Vec<usize>],
    pinned: &[bool],
    weight: f32,
    dst: &mut [[f32; 3]],
) {
    for i in 0..src.len() {
        if pinned[i] {
            dst[i] = src[i];
            continue;
        }
        let nbrs = &neighbors[i];
        let mut avg = [0.0_f32; 3];
        for &j in nbrs {
            avg[0] += src[j][0];
            avg[1] += src[j][1];
            avg[2] += src[j][2];
        }
        let inv = 1.0 / nbrs.len() as f32;
        avg[0] *= inv;
        avg[1] *= inv;
        avg[2] *= inv;
        dst[i] = [
            src[i][0] + weight * (avg[0] - src[i][0]),
            src[i][1] + weight * (avg[1] - src[i][1]),
            src[i][2] + weight * (avg[2] - src[i][2]),
        ];
    }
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
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn extract_chunk_mesh_with_config<S: MeshSink + ?Sized>(
    world: &TerrainWorld,
    coord: ChunkCoord,
    config: MeshingConfig,
    sink: &mut S,
) {
    if config.mode == MeshExtractionMode::SurfaceNets {
        let mut scratch = crate::sdf::ChunkSdfGrid::new();
        crate::surface_nets::extract_chunk_surface_nets_with_scratch(
            world,
            coord,
            config.lod,
            crate::sdf::SdfConfig::default(),
            &mut scratch,
            sink,
        );
        return;
    }

    let Some(chunk) = world.chunk(coord) else {
        return;
    };

    let cell = world.cell_size();
    let step = config.lod_step();
    let step_i = step as i32;
    let cell_span = cell * step as f32;
    let size = CHUNK_SIZE as i32;
    let base_cx = coord.x * size;
    let base_cz = coord.z * size;
    let mut exposed_spans: Vec<(f32, f32)> = Vec::new();

    for lz in (0..CHUNK_SIZE).step_by(step) {
        for lx in (0..CHUNK_SIZE).step_by(step) {
            let Some(col) = chunk.get(lx, lz) else {
                continue;
            };
            if col.is_empty() {
                continue;
            }

            let cx = base_cx + lx as i32;
            let cz = base_cz + lz as i32;
            let x0 = cx as f32 * cell;
            let x1 = x0 + cell_span;
            let z0 = cz as f32 * cell;
            let z1 = z0 + cell_span;
            let bounds = [x0, x1, z0, z1];

            let neighbors = [
                world.column(cx - step_i, cz),
                world.column(cx + step_i, cz),
                world.column(cx, cz - step_i),
                world.column(cx, cz + step_i),
            ];

            let intervals = col.intervals();
            for (idx, iv) in intervals.iter().enumerate() {
                // 1. Top face (+Y) if not covered by an interval directly above.
                let covered_above = intervals
                    .get(idx + 1)
                    .is_some_and(|next| (next.y_min - iv.y_max) <= INTERVAL_EPSILON);
                let top_hs = if covered_above {
                    None
                } else {
                    emit_horizontal_face(
                        world,
                        sink,
                        (cx, cz),
                        bounds,
                        iv.y_max,
                        iv.material,
                        config,
                        true,
                    )
                };

                // 2. Bottom face (-Y) for cave ceilings and overhangs above an air gap.
                let exposed_below =
                    idx > 0 && (iv.y_min - intervals[idx - 1].y_max) > INTERVAL_EPSILON;
                let bot_hs = if exposed_below {
                    emit_horizontal_face(
                        world,
                        sink,
                        (cx, cz),
                        bounds,
                        iv.y_min,
                        iv.material,
                        config,
                        false,
                    )
                } else {
                    None
                };

                // 3. Exposed side faces against each 4-connected neighbor.
                let span_bounds = contiguous_span_bounds(intervals, idx);
                emit_column_side_faces(
                    world,
                    sink,
                    (cx, cz),
                    bounds,
                    iv.y_min,
                    iv.y_max,
                    span_bounds,
                    iv.material,
                    neighbors,
                    top_hs,
                    bot_hs,
                    config,
                    &mut exposed_spans,
                );

                // 4. Optional downward perimeter skirt for mixed-LOD crack hiding.
                if !covered_above && config.border_skirt_depth > INTERVAL_EPSILON {
                    let skirt_hs = top_hs.unwrap_or([iv.y_max; 4]);
                    emit_border_skirts(
                        sink,
                        (lx, lz),
                        step,
                        bounds,
                        skirt_hs,
                        iv.material,
                        config.border_skirt_depth,
                    );
                }
            }
        }
    }
}

/// Emits downward vertical skirt quads along any chunk perimeter edges touched
/// by local cell `(lx, lz)` of stride `step` to hide mixed-LOD seam cracks.
fn emit_border_skirts<S: MeshSink + ?Sized>(
    sink: &mut S,
    local: (usize, usize),
    step: usize,
    bounds: [f32; 4],
    hs: [f32; 4],
    material: MaterialId,
    depth: f32,
) {
    let (lx, lz) = local;
    let [x0, x1, z0, z1] = bounds;

    let perimeter_edges = [
        (lx == 0, [x0, z0], [x0, z1], hs[0], hs[1], [-1.0, 0.0, 0.0]),
        (
            lx + step >= CHUNK_SIZE,
            [x1, z1],
            [x1, z0],
            hs[2],
            hs[3],
            [1.0, 0.0, 0.0],
        ),
        (lz == 0, [x1, z0], [x0, z0], hs[3], hs[0], [0.0, 0.0, -1.0]),
        (
            lz + step >= CHUNK_SIZE,
            [x0, z1],
            [x1, z1],
            hs[1],
            hs[2],
            [0.0, 0.0, 1.0],
        ),
    ];

    for (on_border, [xa, za], [xb, zb], ya, yb, normal) in perimeter_edges {
        if on_border {
            sink.push_quad(
                [
                    [xa, ya - depth, za],
                    [xb, yb - depth, zb],
                    [xb, yb, zb],
                    [xa, ya, za],
                ],
                normal,
                material,
            );
        }
    }
}

/// Returns `(span_bot, span_top, has_air_below)` for the contiguous solid
/// vertical span containing `intervals[idx]`.
fn contiguous_span_bounds(intervals: &[crate::column::Interval], idx: usize) -> (f32, f32, bool) {
    let mut lo = idx;
    while lo > 0 && (intervals[lo].y_min - intervals[lo - 1].y_max) <= INTERVAL_EPSILON {
        lo -= 1;
    }
    let mut hi = idx;
    while hi + 1 < intervals.len()
        && (intervals[hi + 1].y_min - intervals[hi].y_max) <= INTERVAL_EPSILON
    {
        hi += 1;
    }
    (intervals[lo].y_min, intervals[hi].y_max, lo > 0)
}

/// Emits a top surface (`is_top == true`) or cave-ceiling underside
/// (`is_top == false`) quad using either stepped or smooth corner heights and
/// normals according to `config`.
///
/// Returns the 4 smoothed corner heights when in [`MeshExtractionMode::Smooth`].
#[allow(clippy::too_many_arguments)]
fn emit_horizontal_face<S: MeshSink + ?Sized>(
    world: &TerrainWorld,
    sink: &mut S,
    column: (i32, i32),
    bounds: [f32; 4],
    y: f32,
    material: MaterialId,
    config: MeshingConfig,
    is_top: bool,
) -> Option<[f32; 4]> {
    let [x0, x1, z0, z1] = bounds;
    match config.mode {
        MeshExtractionMode::Stepped => {
            if is_top {
                sink.push_quad(
                    [[x0, y, z0], [x0, y, z1], [x1, y, z1], [x1, y, z0]],
                    [0.0, 1.0, 0.0],
                    material,
                );
            } else {
                sink.push_quad(
                    [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]],
                    [0.0, -1.0, 0.0],
                    material,
                );
            }
            None
        }
        MeshExtractionMode::Smooth => {
            let (cx, cz) = column;
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let step_i = config.lod_step() as i32;
            let hs = smooth_quad_corner_heights_step(
                world,
                cx,
                cz,
                step_i,
                y,
                config.stitch_threshold,
                is_top,
            );
            let ns = smooth_quad_corner_normals_step(
                world,
                cx,
                cz,
                step_i,
                y,
                config.stitch_threshold,
                is_top,
            );
            let (bm, bw) = smooth_quad_material_blends_step(
                world,
                cx,
                cz,
                step_i,
                material,
                y,
                config.stitch_threshold,
                is_top,
            );
            if is_top {
                sink.push_blended_quad(
                    [
                        [x0, hs[0], z0],
                        [x0, hs[1], z1],
                        [x1, hs[2], z1],
                        [x1, hs[3], z0],
                    ],
                    ns,
                    material,
                    bm,
                    bw,
                );
            } else {
                sink.push_blended_quad(
                    [
                        [x0, hs[0], z0],
                        [x1, hs[3], z0],
                        [x1, hs[2], z1],
                        [x0, hs[1], z1],
                    ],
                    [ns[0], ns[3], ns[2], ns[1]],
                    material,
                    [bm[0], bm[3], bm[2], bm[1]],
                    [bw[0], bw[3], bw[2], bw[1]],
                );
            }
            Some(hs)
        }
        MeshExtractionMode::SurfaceNets => None,
    }
}

/// Returns the material of the contiguous stratum directly beneath `horizon_y`
/// in `col` if it differs from `material`.
fn underlying_stratum_material(
    col: &ColumnStack,
    horizon_y: f32,
    material: MaterialId,
) -> Option<MaterialId> {
    col.intervals()
        .iter()
        .find(|iv| (iv.y_max - horizon_y).abs() <= INTERVAL_EPSILON && iv.material != material)
        .map(|iv| iv.material)
}

/// Geometry descriptor for one of the 4 vertical column edges.
struct SideEdge {
    p_a: [f32; 2],
    p_b: [f32; 2],
    v_a: (i32, i32),
    v_b: (i32, i32),
    corner_a: usize,
    corner_b: usize,
    normal: [f32; 3],
}

/// Emits exposed vertical side quads for an interval against its 4-connected
/// neighbors (`-X`, `+X`, `-Z`, `+Z`), stitching to smoothed corner heights and
/// skipping redundant micro-step slivers when in [`MeshExtractionMode::Smooth`].
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments
)]
fn emit_column_side_faces<S: MeshSink + ?Sized>(
    world: &TerrainWorld,
    sink: &mut S,
    column: (i32, i32),
    bounds: [f32; 4],
    y_min: f32,
    y_max: f32,
    span_bounds: (f32, f32, bool),
    material: MaterialId,
    neighbors: [Option<&ColumnStack>; 4],
    top_hs: Option<[f32; 4]>,
    bot_hs: Option<[f32; 4]>,
    config: MeshingConfig,
    scratch: &mut Vec<(f32, f32)>,
) {
    let [x0, x1, z0, z1] = bounds;
    let (cx, cz) = column;
    let step_i = config.lod_step() as i32;

    let edges = [
        SideEdge {
            p_a: [x0, z0],
            p_b: [x0, z1],
            v_a: (cx, cz),
            v_b: (cx, cz + step_i),
            corner_a: 0,
            corner_b: 1,
            normal: [-1.0, 0.0, 0.0],
        },
        SideEdge {
            p_a: [x1, z1],
            p_b: [x1, z0],
            v_a: (cx + step_i, cz + step_i),
            v_b: (cx + step_i, cz),
            corner_a: 2,
            corner_b: 3,
            normal: [1.0, 0.0, 0.0],
        },
        SideEdge {
            p_a: [x1, z0],
            p_b: [x0, z0],
            v_a: (cx + step_i, cz),
            v_b: (cx, cz),
            corner_a: 3,
            corner_b: 0,
            normal: [0.0, 0.0, -1.0],
        },
        SideEdge {
            p_a: [x0, z1],
            p_b: [x1, z1],
            v_a: (cx, cz + step_i),
            v_b: (cx + step_i, cz + step_i),
            corner_a: 1,
            corner_b: 2,
            normal: [0.0, 0.0, 1.0],
        },
    ];

    let lower_material = world
        .column(cx, cz)
        .and_then(|col| underlying_stratum_material(col, y_min, material));
    let upper_material = world.column(cx, cz).and_then(|col| {
        col.intervals()
            .iter()
            .find(|iv| (iv.y_min - y_max).abs() <= INTERVAL_EPSILON && iv.material != material)
            .map(|iv| iv.material)
    });

    for (edge, neighbor) in edges.iter().zip(neighbors) {
        emit_side_faces(y_min, y_max, neighbor, scratch, |s0, s1| {
            emit_stitched_side_quad(
                world,
                sink,
                edge,
                neighbor,
                y_min,
                y_max,
                span_bounds,
                s0,
                s1,
                material,
                (lower_material, upper_material),
                top_hs,
                bot_hs,
                config,
            );
        });
    }
}

/// Emits a single vertical side quad for exposed span `[s0, s1]`, applying
/// smooth-mode micro-step suppression and corner height stitching.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn emit_stitched_side_quad<S: MeshSink + ?Sized>(
    world: &TerrainWorld,
    sink: &mut S,
    edge: &SideEdge,
    neighbor: Option<&ColumnStack>,
    iv_y_min: f32,
    iv_y_max: f32,
    span_bounds: (f32, f32, bool),
    s0: f32,
    s1: f32,
    material: MaterialId,
    adjacent_materials: (Option<MaterialId>, Option<MaterialId>),
    top_hs: Option<[f32; 4]>,
    bot_hs: Option<[f32; 4]>,
    config: MeshingConfig,
) {
    let (lower_material, upper_material) = adjacent_materials;
    let [xa, za] = edge.p_a;
    let [xb, zb] = edge.p_b;

    if config.mode == MeshExtractionMode::Stepped {
        sink.push_quad(
            [[xa, s0, za], [xb, s0, zb], [xb, s1, zb], [xa, s1, za]],
            edge.normal,
            material,
        );
        return;
    }

    let (span_bot, span_top, span_has_air_below) = span_bounds;
    let at_top = top_hs.is_some() && (iv_y_max - s1).abs() <= INTERVAL_EPSILON;
    let at_bot = bot_hs.is_some() && (s0 - iv_y_min).abs() <= INTERVAL_EPSILON;
    let (span_top_a, span_top_b) = if let Some(hs) = top_hs {
        (hs[edge.corner_a], hs[edge.corner_b])
    } else {
        sample_edge_heights(world, edge, span_top, config.stitch_threshold, true)
    };

    let neighbor_floor_ys = match check_side_wall_bridged(
        world,
        edge,
        neighbor,
        span_bounds,
        (s0, s1),
        (span_top_a, span_top_b),
        config,
    ) {
        SideBridge::Suppressed => return,
        SideBridge::Keep(floor_ys) => floor_ys,
    };

    let (mut y1_a, mut y1_b) = if at_top {
        (span_top_a, span_top_b)
    } else if let Some(ncol) = neighbor
        && closest_exposed_elevation(ncol, s1, INTERVAL_EPSILON * 10.0, false).is_some()
    {
        sample_edge_heights(world, edge, s1, config.stitch_threshold, false)
    } else if (iv_y_max - s1).abs() <= INTERVAL_EPSILON
        && s1 > INTERVAL_EPSILON
        && let Some(upper_mat) = upper_material
    {
        sample_seam_edge_heights(
            world,
            edge,
            s1,
            (material, upper_mat),
            config.stitch_threshold,
        )
    } else {
        (s1, s1)
    };

    let (mut y0_a, mut y0_b) = if let Some(hs) = bot_hs
        && at_bot
    {
        (hs[edge.corner_a], hs[edge.corner_b])
    } else if let Some(ncol) = neighbor
        && closest_exposed_elevation(ncol, s0, INTERVAL_EPSILON * 10.0, true).is_some()
    {
        sample_edge_heights(world, edge, s0, config.stitch_threshold, true)
    } else if (s0 - iv_y_min).abs() <= INTERVAL_EPSILON
        && s0 > INTERVAL_EPSILON
        && let Some(lower_mat) = lower_material
    {
        sample_seam_edge_heights(
            world,
            edge,
            s0,
            (lower_mat, material),
            config.stitch_threshold,
        )
    } else {
        (s0, s0)
    };

    if let Some((na, nb)) = neighbor_floor_ys
        && !at_bot
        && (y0_a < na || y0_b < nb)
    {
        y0_a = y0_a.max(na);
        y0_b = y0_b.max(nb);
    }

    // Never allow lower-stratum side walls to protrude above the column's
    // smoothed top surface (or below its smoothed cave ceiling).
    y1_a = y1_a.min(span_top_a);
    y1_b = y1_b.min(span_top_b);
    y0_a = y0_a.min(span_top_a);
    y0_b = y0_b.min(span_top_b);

    if span_has_air_below {
        let (span_bot_a, span_bot_b) = if let Some(hs) = bot_hs {
            (hs[edge.corner_a], hs[edge.corner_b])
        } else {
            sample_edge_heights(world, edge, span_bot, config.stitch_threshold, false)
        };
        y0_a = y0_a.max(span_bot_a);
        y0_b = y0_b.max(span_bot_b);
        y1_a = y1_a.max(span_bot_a);
        y1_b = y1_b.max(span_bot_b);
    }

    y1_a = y1_a.max(y0_a);
    y1_b = y1_b.max(y0_b);
    if (y1_a - y0_a).max(y1_b - y0_b) <= INTERVAL_EPSILON {
        return;
    }

    let pinch_below = if at_top {
        lower_material.map(|m| (iv_y_min, m))
    } else {
        None
    };

    push_smoothed_side_quad(
        world,
        sink,
        edge,
        [y0_a, y0_b, y1_b, y1_a],
        material,
        pinch_below,
        neighbor.is_some_and(|n| !n.is_empty()),
        config,
    );
}

/// Result of checking whether an exposed vertical side sub-span is already
/// bridged by smooth horizontal caps across `edge`.
enum SideBridge {
    Suppressed,
    Keep(Option<(f32, f32)>),
}

/// Checks whether exposed side sub-span `[s0, s1]` is bridged smoothly by
/// adjacent top surfaces or cave ceilings, returning `SideBridge::Suppressed`
/// or the neighbor's smoothed floor edge heights when applicable.
#[allow(clippy::cast_precision_loss)]
fn check_side_wall_bridged(
    world: &TerrainWorld,
    edge: &SideEdge,
    neighbor: Option<&ColumnStack>,
    span_bounds: (f32, f32, bool),
    sub_span: (f32, f32),
    span_top_ys: (f32, f32),
    config: MeshingConfig,
) -> SideBridge {
    let Some(ncol) = neighbor else {
        return SideBridge::Keep(None);
    };
    let (span_bot, span_top, span_has_air_below) = span_bounds;
    let (s0, s1) = sub_span;
    let (span_top_a, span_top_b) = span_top_ys;
    let neighbor_threshold = config.stitch_threshold * config.lod_step() as f32;

    if let Some(ny) = closest_exposed_elevation(ncol, span_top, neighbor_threshold, true)
        && ny <= span_top + INTERVAL_EPSILON
        && s0 >= ny - INTERVAL_EPSILON
        && s1 <= span_top + INTERVAL_EPSILON
    {
        let (na, nb) = sample_edge_heights(world, edge, ny, config.stitch_threshold, true);
        if (na - span_top_a).abs() <= INTERVAL_EPSILON
            && (nb - span_top_b).abs() <= INTERVAL_EPSILON
        {
            return SideBridge::Suppressed;
        }
        return SideBridge::Keep(Some((na, nb)));
    }
    if span_has_air_below
        && let Some(ny) = closest_exposed_elevation(ncol, span_bot, neighbor_threshold, false)
        && ny >= span_bot - INTERVAL_EPSILON
        && s0 >= span_bot - INTERVAL_EPSILON
        && s1 <= ny + INTERVAL_EPSILON
    {
        let (ba, bb) = sample_edge_heights(world, edge, span_bot, config.stitch_threshold, false);
        let (na, nb) = sample_edge_heights(world, edge, ny, config.stitch_threshold, false);
        if (na - ba).abs() <= INTERVAL_EPSILON && (nb - bb).abs() <= INTERVAL_EPSILON {
            return SideBridge::Suppressed;
        }
    }
    if let Some(ny) = highest_exposed_top_at_or_below(ncol, s0)
        && (!span_has_air_below || ny >= span_bot - INTERVAL_EPSILON)
    {
        let (na, nb) = sample_edge_heights(world, edge, ny, config.stitch_threshold, true);
        if (na - span_top_a).abs() <= INTERVAL_EPSILON
            && (nb - span_top_b).abs() <= INTERVAL_EPSILON
            && s1 <= span_top + INTERVAL_EPSILON
        {
            return SideBridge::Suppressed;
        }
        return SideBridge::Keep(Some((na, nb)));
    }
    SideBridge::Keep(None)
}

/// Returns the highest exposed top surface elevation in `col` at or below `y`.
fn highest_exposed_top_at_or_below(col: &ColumnStack, y: f32) -> Option<f32> {
    let intervals = col.intervals();
    let mut best: Option<f32> = None;
    for (idx, iv) in intervals.iter().enumerate() {
        let covered_above = intervals
            .get(idx + 1)
            .is_some_and(|next| (next.y_min - iv.y_max) <= INTERVAL_EPSILON);
        if !covered_above && iv.y_max <= y + INTERVAL_EPSILON {
            best = Some(iv.y_max);
        }
    }
    best
}

fn sample_edge_heights(
    world: &TerrainWorld,
    edge: &SideEdge,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> (f32, f32) {
    (
        sample_smooth_corner_height(
            world,
            edge.v_a.0,
            edge.v_a.1,
            reference_y,
            stitch_threshold,
            is_top,
        ),
        sample_smooth_corner_height(
            world,
            edge.v_b.0,
            edge.v_b.1,
            reference_y,
            stitch_threshold,
            is_top,
        ),
    )
}

fn sample_seam_edge_heights(
    world: &TerrainWorld,
    edge: &SideEdge,
    reference_y: f32,
    seam_mats: (MaterialId, MaterialId),
    stitch_threshold: f32,
) -> (f32, f32) {
    (
        sample_smooth_seam_height(
            world,
            edge.v_a.0,
            edge.v_a.1,
            reference_y,
            seam_mats,
            stitch_threshold,
        ),
        sample_smooth_seam_height(
            world,
            edge.v_b.0,
            edge.v_b.1,
            reference_y,
            seam_mats,
            stitch_threshold,
        ),
    )
}

#[allow(clippy::cast_precision_loss)]
fn sample_smooth_seam_height(
    world: &TerrainWorld,
    vx: i32,
    vz: i32,
    reference_y: f32,
    seam_mats: (MaterialId, MaterialId),
    stitch_threshold: f32,
) -> f32 {
    let thresh = stitch_threshold.max(0.0);
    let (lower_mat, upper_mat) = seam_mats;
    let mut candidates: Vec<f32> = Vec::with_capacity(8);
    for (cx, cz) in [(vx - 1, vz - 1), (vx, vz - 1), (vx - 1, vz), (vx, vz)] {
        let Some(col) = world.column(cx, cz) else {
            continue;
        };
        let ivs = col.intervals();
        for (idx, iv) in ivs.iter().enumerate() {
            if let Some(next) = ivs.get(idx + 1)
                && (next.y_min - iv.y_max) <= INTERVAL_EPSILON
                && iv.material == lower_mat
                && next.material == upper_mat
            {
                candidates.push(iv.y_max);
            }
        }
    }
    if candidates.is_empty() {
        return reference_y;
    }
    candidates.sort_unstable_by(f32::total_cmp);
    let mut best_idx: Option<usize> = None;
    let mut best_diff = thresh;
    for (i, &y) in candidates.iter().enumerate() {
        let diff = (y - reference_y).abs();
        if diff <= best_diff {
            best_diff = diff;
            best_idx = Some(i);
        }
    }
    let Some(anchor) = best_idx else {
        return reference_y;
    };
    let mut lo = anchor;
    while lo > 0 && (candidates[lo] - candidates[lo - 1]) <= thresh {
        lo -= 1;
    }
    let mut hi = anchor;
    while hi + 1 < candidates.len() && (candidates[hi + 1] - candidates[hi]) <= thresh {
        hi += 1;
    }
    let slice = &candidates[lo..=hi];
    slice.iter().sum::<f32>() / slice.len() as f32
}

/// Emits a vertical side quad with grid-aligned watertight XZ corners and
/// smooth per-vertex horizontal normals, subdividing tall walls along global
/// horizontal ring planes (`1.5 * cell_size * lod_step`) so adjacent walls
/// share identical intermediate vertex heights with zero T-junctions.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn push_smoothed_side_quad<S: MeshSink + ?Sized>(
    world: &TerrainWorld,
    sink: &mut S,
    edge: &SideEdge,
    ys: [f32; 4],
    material: MaterialId,
    pinch_below: Option<(f32, MaterialId)>,
    subdivide_rings: bool,
    config: MeshingConfig,
) {
    let [xa, za] = edge.p_a;
    let [xb, zb] = edge.p_b;
    let [y0_a, y0_b, y1_b, y1_a] = ys;

    let probe_a = ((y1_a - y0_a) * 0.25).min(WALL_PROBE_EPS);
    let probe_b = ((y1_b - y0_b) * 0.25).min(WALL_PROBE_EPS);
    let probe_y0_a = y0_a + probe_a;
    let probe_y0_b = y0_b + probe_b;
    let probe_y1_b = y1_b - probe_b;
    let probe_y1_a = y1_a - probe_a;

    let aligned_normal = |vx: i32, vz: i32, y: f32| {
        let n = sample_wall_corner_normal(world, vx, vz, y, edge.normal);
        if n[0] * edge.normal[0] + n[2] * edge.normal[2] > 0.1 {
            n
        } else {
            edge.normal
        }
    };

    let normals = if config.wall_smoothing > 0.0 {
        [
            aligned_normal(edge.v_a.0, edge.v_a.1, probe_y0_a),
            aligned_normal(edge.v_b.0, edge.v_b.1, probe_y0_b),
            aligned_normal(edge.v_b.0, edge.v_b.1, probe_y1_b),
            aligned_normal(edge.v_a.0, edge.v_a.1, probe_y1_a),
        ]
    } else {
        [edge.normal; 4]
    };

    let mut bm = [material; 4];
    let mut bw = [0.0_f32; 4];
    if let Some((horizon_y, lower_mat)) = pinch_below {
        for k in 0..4 {
            if ys[k] < horizon_y - INTERVAL_EPSILON {
                bm[k] = lower_mat;
                bw[k] = 1.0;
            }
        }
    }

    let ring_step = (world.cell_size() * config.lod_step() as f32 * 1.5).max(0.25);
    let min_y = y0_a.min(y0_b);
    let max_y = y1_a.max(y1_b);
    let first_k = ((min_y + INTERVAL_EPSILON) / ring_step).floor() as i32 + 1;
    let last_k = ((max_y - INTERVAL_EPSILON) / ring_step).ceil() as i32 - 1;

    if !subdivide_rings || first_k > last_k {
        sink.push_blended_quad(
            [
                [xa, y0_a, za],
                [xb, y0_b, zb],
                [xb, y1_b, zb],
                [xa, y1_a, za],
            ],
            normals,
            material,
            bm,
            bw,
        );
        return;
    }

    let interp_n = |n0: [f32; 3], n1: [f32; 3], t: f32| {
        let nx = n0[0] + (n1[0] - n0[0]) * t;
        let ny = n0[1] + (n1[1] - n0[1]) * t;
        let nz = n0[2] + (n1[2] - n0[2]) * t;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-6 {
            [nx / len, ny / len, nz / len]
        } else {
            n0
        }
    };
    let frac = |y: f32, y0: f32, y1: f32| {
        let d = y1 - y0;
        if d > INTERVAL_EPSILON {
            ((y - y0) / d).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };

    let mut cur_a = y0_a;
    let mut cur_b = y0_b;
    for k in first_k..=last_k + 1 {
        let (next_a, next_b) = if k <= last_k {
            let y_ring = k as f32 * ring_step;
            (y_ring.clamp(y0_a, y1_a), y_ring.clamp(y0_b, y1_b))
        } else {
            (y1_a, y1_b)
        };
        if (next_a - cur_a).max(next_b - cur_b) <= INTERVAL_EPSILON {
            continue;
        }
        let ta0 = frac(cur_a, y0_a, y1_a);
        let ta1 = frac(next_a, y0_a, y1_a);
        let tb0 = frac(cur_b, y0_b, y1_b);
        let tb1 = frac(next_b, y0_b, y1_b);
        let ring_normals = [
            interp_n(normals[0], normals[3], ta0),
            interp_n(normals[1], normals[2], tb0),
            interp_n(normals[1], normals[2], tb1),
            interp_n(normals[0], normals[3], ta1),
        ];
        let ring_bw = [
            bw[0] + (bw[3] - bw[0]) * ta0,
            bw[1] + (bw[2] - bw[1]) * tb0,
            bw[1] + (bw[2] - bw[1]) * tb1,
            bw[0] + (bw[3] - bw[0]) * ta1,
        ];
        let ring_bm = [
            if ring_bw[0] > 0.0 { bm[0] } else { material },
            if ring_bw[1] > 0.0 { bm[1] } else { material },
            if ring_bw[2] > 0.0 { bm[2] } else { material },
            if ring_bw[3] > 0.0 { bm[3] } else { material },
        ];
        sink.push_blended_quad(
            [
                [xa, cur_a, za],
                [xb, cur_b, zb],
                [xb, next_b, zb],
                [xa, next_a, za],
            ],
            ring_normals,
            material,
            ring_bm,
            ring_bw,
        );
        cur_a = next_a;
        cur_b = next_b;
    }
}

/// Vertical probe offset (in world units) used to sample solid occupancy just
/// inside a vertical wall or beneath/above a horizontal surface cap so adjacent
/// faces share identical corner relaxation offsets.
const WALL_PROBE_EPS: f32 = 0.05;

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

/// Computes the continuous elevation at grid corner `(vx, vz)` by clustering
/// exposed surface (`is_top == true`) or cave-ceiling (`is_top == false`)
/// elevations from the 4 columns incident to `(vx, vz)` into connected groups
/// separated by jumps greater than `stitch_threshold`, and returning the mean
/// of the cluster containing `reference_y`.
///
/// Because clustering depends only on the incident elevations at `(vx, vz)`,
/// every column belonging to the same cluster computes the exact same shared
/// corner height—preventing triangular tears on steep slopes while preserving
/// crisp breaks at sheer cliffs and cave portals.
#[must_use]
pub fn sample_smooth_corner_height(
    world: &TerrainWorld,
    vx: i32,
    vz: i32,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> f32 {
    sample_smooth_corner_height_with_tolerance(
        world,
        vx,
        vz,
        reference_y,
        stitch_threshold,
        stitch_threshold,
        is_top,
    )
}

#[derive(Clone, Copy)]
struct SurfaceCandidate {
    y: f32,
    min_bound: Option<f32>,
    max_bound: Option<f32>,
}

#[allow(clippy::cast_precision_loss)]
fn sample_smooth_corner_height_with_tolerance(
    world: &TerrainWorld,
    vx: i32,
    vz: i32,
    reference_y: f32,
    cluster_threshold: f32,
    anchor_tolerance: f32,
    is_top: bool,
) -> f32 {
    let cluster_thresh = cluster_threshold.max(0.0);
    let anchor_tol = anchor_tolerance.max(cluster_thresh);
    let mut candidates: Vec<SurfaceCandidate> = Vec::with_capacity(8);

    for (cx, cz) in [(vx - 1, vz - 1), (vx, vz - 1), (vx - 1, vz), (vx, vz)] {
        if let Some(col) = world.column(cx, cz) {
            collect_exposed_elevations(col, is_top, &mut candidates);
        }
    }

    if candidates.is_empty() {
        return reference_y;
    }

    candidates.sort_unstable_by(|a, b| a.y.total_cmp(&b.y));

    // Find the candidate closest to `reference_y` within `anchor_tol`.
    let mut best_idx: Option<usize> = None;
    let mut best_diff = anchor_tol;
    for (i, c) in candidates.iter().enumerate() {
        let diff = (c.y - reference_y).abs();
        if diff <= best_diff {
            best_diff = diff;
            best_idx = Some(i);
        }
    }

    let Some(anchor) = best_idx else {
        return reference_y;
    };

    // Partition sorted elevations into continuous surface runs. Cut between
    // adjacent candidates when their gap exceeds `cluster_thresh` OR when
    // merging would drag a surface across its own opposing cave floor/ceiling
    // or roof bound.
    let mut cuts = vec![false; candidates.len()];
    let mut active_min = candidates[candidates.len() - 1].min_bound;
    for i in (1..candidates.len()).rev() {
        let gap_cut = (candidates[i].y - candidates[i - 1].y) > cluster_thresh;
        let min_cut = active_min.is_some_and(|m| candidates[i - 1].y < m - INTERVAL_EPSILON);
        if gap_cut || min_cut {
            cuts[i] = true;
            active_min = candidates[i - 1].min_bound;
        } else if let Some(m) = candidates[i - 1].min_bound {
            active_min = Some(active_min.map_or(m, |prev| prev.max(m)));
        }
    }

    let mut active_max = candidates[0].max_bound;
    for i in 1..candidates.len() {
        if cuts[i] {
            active_max = candidates[i].max_bound;
            continue;
        }
        if active_max.is_some_and(|m| candidates[i].y > m + INTERVAL_EPSILON) {
            cuts[i] = true;
            active_max = candidates[i].max_bound;
        } else if let Some(m) = candidates[i].max_bound {
            active_max = Some(active_max.map_or(m, |prev| prev.min(m)));
        }
    }

    let mut lo = anchor;
    while lo > 0 && !cuts[lo] {
        lo -= 1;
    }
    let mut hi = anchor;
    while hi + 1 < candidates.len() && !cuts[hi + 1] {
        hi += 1;
    }

    let slice = &candidates[lo..=hi];
    let sum: f32 = slice.iter().map(|c| c.y).sum();
    sum / slice.len() as f32
}

/// Appends all exposed top (`is_top == true`) or underside (`is_top == false`)
/// elevations from `col` into `out`, paired with physical vertical bounds so
/// overhang roofs, cave ceilings, and cave floors never invert across each other.
fn collect_exposed_elevations(col: &ColumnStack, is_top: bool, out: &mut Vec<SurfaceCandidate>) {
    let intervals = col.intervals();
    let mut span_start = 0usize;
    for (idx, iv) in intervals.iter().enumerate() {
        if idx > 0 && (iv.y_min - intervals[idx - 1].y_max) > INTERVAL_EPSILON {
            span_start = idx;
        }
        if is_top {
            let covered_above = intervals
                .get(idx + 1)
                .is_some_and(|next| (next.y_min - iv.y_max) <= INTERVAL_EPSILON);
            if !covered_above {
                let min_bound = (span_start > 0).then_some(intervals[span_start].y_min);
                let max_bound = intervals.get(idx + 1).map(|next| next.y_min);
                out.push(SurfaceCandidate {
                    y: iv.y_max,
                    min_bound,
                    max_bound,
                });
            }
        } else {
            let exposed_below = idx > 0 && (iv.y_min - intervals[idx - 1].y_max) > INTERVAL_EPSILON;
            if exposed_below {
                let mut span_end = idx;
                while span_end + 1 < intervals.len()
                    && (intervals[span_end + 1].y_min - intervals[span_end].y_max)
                        <= INTERVAL_EPSILON
                {
                    span_end += 1;
                }
                out.push(SurfaceCandidate {
                    y: iv.y_min,
                    min_bound: Some(intervals[idx - 1].y_max),
                    max_bound: Some(intervals[span_end].y_max),
                });
            }
        }
    }
}

/// Returns the 4 smoothed corner elevations `[y(cx,cz), y(cx,cz+1), y(cx+1,cz+1), y(cx+1,cz)]`
/// matching the CCW quad vertex layout for column `(cx, cz)`.
#[must_use]
pub fn smooth_quad_corner_heights(
    world: &TerrainWorld,
    cx: i32,
    cz: i32,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> [f32; 4] {
    smooth_quad_corner_heights_step(world, cx, cz, 1, reference_y, stitch_threshold, is_top)
}

/// Returns the 4 smoothed corner elevations for a macro-cell spanning
/// `[cx, cx + step] x [cz, cz + step]`.
#[allow(clippy::cast_precision_loss)]
fn smooth_quad_corner_heights_step(
    world: &TerrainWorld,
    cx: i32,
    cz: i32,
    step: i32,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> [f32; 4] {
    let anchor_tol = stitch_threshold * step as f32;
    [
        sample_smooth_corner_height_with_tolerance(
            world,
            cx,
            cz,
            reference_y,
            stitch_threshold,
            anchor_tol,
            is_top,
        ),
        sample_smooth_corner_height_with_tolerance(
            world,
            cx,
            cz + step,
            reference_y,
            stitch_threshold,
            anchor_tol,
            is_top,
        ),
        sample_smooth_corner_height_with_tolerance(
            world,
            cx + step,
            cz + step,
            reference_y,
            stitch_threshold,
            anchor_tol,
            is_top,
        ),
        sample_smooth_corner_height_with_tolerance(
            world,
            cx + step,
            cz,
            reference_y,
            stitch_threshold,
            anchor_tol,
            is_top,
        ),
    ]
}

/// Computes a smooth outward-facing unit normal at grid corner `(vx, vz)` using
/// central finite differences of neighboring smoothed corner elevations.
///
/// Adjacent columns and chunks sharing `(vx, vz)` compute identical normals,
/// producing seamless organic shading across hills, valleys, and cave vaults.
#[must_use]
pub fn sample_smooth_corner_normal(
    world: &TerrainWorld,
    vx: i32,
    vz: i32,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> [f32; 3] {
    sample_smooth_corner_normal_step(world, vx, vz, 1, reference_y, stitch_threshold, is_top)
}

/// Computes a smooth outward-facing unit normal at grid corner `(vx, vz)` using
/// central finite differences across `±step` grid columns.
#[allow(clippy::cast_precision_loss)]
fn sample_smooth_corner_normal_step(
    world: &TerrainWorld,
    vx: i32,
    vz: i32,
    step: i32,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> [f32; 3] {
    let span = world.cell_size() * step as f32;
    let anchor_tol = stitch_threshold * (step * 2) as f32;
    let h_neg_x = sample_smooth_corner_height_with_tolerance(
        world,
        vx - step,
        vz,
        reference_y,
        stitch_threshold,
        anchor_tol,
        is_top,
    );
    let h_pos_x = sample_smooth_corner_height_with_tolerance(
        world,
        vx + step,
        vz,
        reference_y,
        stitch_threshold,
        anchor_tol,
        is_top,
    );
    let h_neg_z = sample_smooth_corner_height_with_tolerance(
        world,
        vx,
        vz - step,
        reference_y,
        stitch_threshold,
        anchor_tol,
        is_top,
    );
    let h_pos_z = sample_smooth_corner_height_with_tolerance(
        world,
        vx,
        vz + step,
        reference_y,
        stitch_threshold,
        anchor_tol,
        is_top,
    );

    let dh_dx = (h_pos_x - h_neg_x) / (2.0 * span);
    let dh_dz = (h_pos_z - h_neg_z) / (2.0 * span);

    let sign = if is_top { 1.0_f32 } else { -1.0_f32 };
    let nx = -dh_dx * sign;
    let ny = sign;
    let nz = -dh_dz * sign;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-6 {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, sign, 0.0]
    }
}

/// Returns the 4 smoothed outward-facing corner normals matching the CCW quad
/// vertex layout `[n(cx,cz), n(cx,cz+1), n(cx+1,cz+1), n(cx+1,cz)]`.
#[must_use]
pub fn smooth_quad_corner_normals(
    world: &TerrainWorld,
    cx: i32,
    cz: i32,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> [[f32; 3]; 4] {
    smooth_quad_corner_normals_step(world, cx, cz, 1, reference_y, stitch_threshold, is_top)
}

/// Returns the 4 smoothed corner normals for a macro-cell spanning
/// `[cx, cx + step] x [cz, cz + step]`.
fn smooth_quad_corner_normals_step(
    world: &TerrainWorld,
    cx: i32,
    cz: i32,
    step: i32,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> [[f32; 3]; 4] {
    [
        sample_smooth_corner_normal_step(
            world,
            cx,
            cz,
            step,
            reference_y,
            stitch_threshold,
            is_top,
        ),
        sample_smooth_corner_normal_step(
            world,
            cx,
            cz + step,
            step,
            reference_y,
            stitch_threshold,
            is_top,
        ),
        sample_smooth_corner_normal_step(
            world,
            cx + step,
            cz + step,
            step,
            reference_y,
            stitch_threshold,
            is_top,
        ),
        sample_smooth_corner_normal_step(
            world,
            cx + step,
            cz,
            step,
            reference_y,
            stitch_threshold,
            is_top,
        ),
    ]
}

/// Finds the exposed top (`is_top == true`) or underside (`is_top == false`)
/// elevation in `col` closest to `reference_y` within `threshold`.
fn closest_exposed_elevation(
    col: &ColumnStack,
    reference_y: f32,
    threshold: f32,
    is_top: bool,
) -> Option<f32> {
    let intervals = col.intervals();
    let mut best_y: Option<f32> = None;
    let mut best_diff = threshold;

    for (idx, iv) in intervals.iter().enumerate() {
        let candidate = if is_top {
            let covered_above = intervals
                .get(idx + 1)
                .is_some_and(|next| (next.y_min - iv.y_max) <= INTERVAL_EPSILON);
            if covered_above {
                continue;
            }
            iv.y_max
        } else {
            let exposed_below = idx > 0 && (iv.y_min - intervals[idx - 1].y_max) > INTERVAL_EPSILON;
            if !exposed_below {
                continue;
            }
            iv.y_min
        };

        let diff = (candidate - reference_y).abs();
        if diff <= best_diff {
            best_diff = diff;
            best_y = Some(candidate);
        }
    }

    best_y
}

/// Computes a non-uniform `(blend_material, blend_weight)` pair at grid corner
/// `(vx, vz)` by sampling matching exposed materials across the 4 incident
/// columns and perturbing the blend weight with deterministic 2D fBm noise.
///
/// Returns `(primary, 0.0)` when all matching incident columns share `primary`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn sample_corner_material_blend(
    world: &TerrainWorld,
    vx: i32,
    vz: i32,
    primary: MaterialId,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> (MaterialId, f32) {
    let threshold = stitch_threshold.max(0.0);
    let mut total = 0u32;
    let mut foreign: [(MaterialId, u32); 4] = [(primary, 0); 4];
    let mut foreign_kinds = 0usize;

    for (cx, cz) in [(vx - 1, vz - 1), (vx, vz - 1), (vx - 1, vz), (vx, vz)] {
        let Some(col) = world.column(cx, cz) else {
            continue;
        };
        let Some(mat) = closest_exposed_material(col, reference_y, threshold, is_top) else {
            continue;
        };
        total += 1;
        if mat != primary {
            if let Some(slot) = foreign[..foreign_kinds].iter_mut().find(|(m, _)| *m == mat) {
                slot.1 += 1;
            } else if foreign_kinds < 4 {
                foreign[foreign_kinds] = (mat, 1);
                foreign_kinds += 1;
            }
        }
    }

    if total == 0 || foreign_kinds == 0 {
        return (primary, 0.0);
    }

    // Pick the most frequent foreign material (tie-broken deterministically by MaterialId).
    let (secondary, sec_count) = foreign[..foreign_kinds]
        .iter()
        .copied()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap_or((primary, 0));

    let base = sec_count as f32 / total as f32;
    let noise = fbm_2d(vx as f32 * 0.45, vz as f32 * 0.45, 0x5453_4D42, 3);
    let weight = (base + (noise - 0.5) * 0.55).clamp(0.05, 0.95);
    (secondary, weight)
}

/// Returns the 4 `(blend_materials, blend_weights)` arrays matching the CCW
/// quad vertex layout for column `(cx, cz)`.
#[must_use]
pub fn smooth_quad_material_blends(
    world: &TerrainWorld,
    cx: i32,
    cz: i32,
    primary: MaterialId,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> ([MaterialId; 4], [f32; 4]) {
    smooth_quad_material_blends_step(
        world,
        cx,
        cz,
        1,
        primary,
        reference_y,
        stitch_threshold,
        is_top,
    )
}

/// Returns the 4 `(blend_materials, blend_weights)` arrays for a macro-cell
/// spanning `[cx, cx + step] x [cz, cz + step]`.
#[allow(clippy::too_many_arguments)]
fn smooth_quad_material_blends_step(
    world: &TerrainWorld,
    cx: i32,
    cz: i32,
    step: i32,
    primary: MaterialId,
    reference_y: f32,
    stitch_threshold: f32,
    is_top: bool,
) -> ([MaterialId; 4], [f32; 4]) {
    let corners = [
        (cx, cz),
        (cx, cz + step),
        (cx + step, cz + step),
        (cx + step, cz),
    ];
    let mut mats = [primary; 4];
    let mut weights = [0.0_f32; 4];
    for (i, (vx, vz)) in corners.into_iter().enumerate() {
        let (m, w) = sample_corner_material_blend(
            world,
            vx,
            vz,
            primary,
            reference_y,
            stitch_threshold,
            is_top,
        );
        mats[i] = m;
        weights[i] = w;
    }
    (mats, weights)
}

/// Finds the material of the exposed top (`is_top == true`) or underside
/// (`is_top == false`) interval in `col` closest to `reference_y` within `threshold`.
fn closest_exposed_material(
    col: &ColumnStack,
    reference_y: f32,
    threshold: f32,
    is_top: bool,
) -> Option<MaterialId> {
    let intervals = col.intervals();
    let mut best_mat: Option<MaterialId> = None;
    let mut best_diff = threshold;

    for (idx, iv) in intervals.iter().enumerate() {
        let candidate = if is_top {
            let covered_above = intervals
                .get(idx + 1)
                .is_some_and(|next| (next.y_min - iv.y_max) <= INTERVAL_EPSILON);
            if covered_above {
                continue;
            }
            iv.y_max
        } else {
            let exposed_below = idx > 0 && (iv.y_min - intervals[idx - 1].y_max) > INTERVAL_EPSILON;
            if !exposed_below {
                continue;
            }
            iv.y_min
        };

        let diff = (candidate - reference_y).abs();
        if diff <= best_diff {
            best_diff = diff;
            best_mat = Some(iv.material);
        }
    }

    best_mat
}

/// Returns `(solid_count, sx, sz)` summarizing which of the 4 columns incident
/// to grid corner `(vx, vz)` are solid at elevation `y`.
///
/// `(sx, sz)` points from `(vx, vz)` toward the solid quadrants.
fn corner_solid_occupancy(world: &TerrainWorld, vx: i32, vz: i32, y: f32) -> (u8, f32, f32) {
    let solid = |cx: i32, cz: i32| {
        world
            .column(cx, cz)
            .is_some_and(|col| col.query_at_y(y).is_some())
    };
    let nw = solid(vx - 1, vz - 1);
    let ne = solid(vx, vz - 1);
    let sw = solid(vx - 1, vz);
    let se = solid(vx, vz);

    let count = u8::from(nw) + u8::from(ne) + u8::from(sw) + u8::from(se);
    let sx = f32::from(ne) + f32::from(se) - f32::from(nw) - f32::from(sw);
    let sz = f32::from(sw) + f32::from(se) - f32::from(nw) - f32::from(ne);
    (count, sx, sz)
}

/// Computes a deterministic horizontal `[dx, dz]` relaxation offset (in world
/// units) for grid corner `(vx, vz)` at elevation `y` from the local 2x2 solid
/// occupancy.
///
/// Straight walls and interior/exterior corners return `[0.0, 0.0]`. Convex
/// (`1` solid) and concave (`3` solid) 90-degree corners shift along the
/// 45-degree diagonal toward the chord of their adjacent wall segments; at
/// `strength = 0.25`, a 90-degree staircase collapses into a straight 45-degree
/// wall while remaining watertight across all faces sharing `(vx, vz)`.
#[must_use]
pub fn sample_wall_corner_offset(
    world: &TerrainWorld,
    vx: i32,
    vz: i32,
    y: f32,
    strength: f32,
) -> [f32; 2] {
    let s = strength.clamp(0.0, 0.35);
    if s <= 0.0 {
        return [0.0, 0.0];
    }
    let (count, sx, sz) = corner_solid_occupancy(world, vx, vz, y);
    let scale = s * world.cell_size();
    match count {
        1 => [sx * scale, sz * scale],
        3 => [-sx * scale, -sz * scale],
        _ => [0.0, 0.0],
    }
}

/// Computes a smooth outward-facing horizontal unit normal at grid corner
/// `(vx, vz)` and elevation `y` from the local 2x2 solid occupancy, returning
/// `fallback` when the occupancy gradient is degenerate.
#[must_use]
pub fn sample_wall_corner_normal(
    world: &TerrainWorld,
    vx: i32,
    vz: i32,
    y: f32,
    fallback: [f32; 3],
) -> [f32; 3] {
    let (_, sx, sz) = corner_solid_occupancy(world, vx, vz, y);
    let nx = -sx;
    let nz = -sz;
    let len = (nx * nx + nz * nz).sqrt();
    if len > 1e-6 {
        [nx / len, 0.0, nz / len]
    } else {
        fallback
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

    #[test]
    fn smooth_corner_preserves_flat_plane() {
        let mut world = TerrainWorld::default();
        for z in 0..4 {
            for x in 0..4 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 6.0, presets::TOPSOIL);
            }
        }
        let corners = smooth_quad_corner_heights(&world, 1, 1, 6.0, 2.5, true);
        for h in corners {
            assert!((h - 6.0).abs() < 1e-4);
        }
    }

    #[test]
    fn smooth_corner_averages_gentle_slope_continuously() {
        let mut world = TerrainWorld::default();
        for z in 0..4 {
            for x in 0..4 {
                #[allow(clippy::cast_precision_loss)]
                let h = 4.0 + x as f32 * 0.5;
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::TOPSOIL);
            }
        }
        // Columns (1, 1) (height 4.5) and (2, 1) (height 5.0) share corner (2, 2).
        let left_corners = smooth_quad_corner_heights(&world, 1, 1, 4.5, 2.5, true);
        let right_corners = smooth_quad_corner_heights(&world, 2, 1, 5.0, 2.5, true);

        // Shared edge corners: left[2] == right[1] and left[3] == right[0], both averaging 4.75.
        assert!((left_corners[2] - 4.75).abs() < 1e-4);
        assert!((left_corners[2] - right_corners[1]).abs() < 1e-4);
        assert!((left_corners[3] - right_corners[0]).abs() < 1e-4);
    }

    #[test]
    fn smooth_corner_respects_cliff_discontinuity() {
        let mut world = TerrainWorld::default();
        // High plateau at x <= 1 (y = 12.0), sheer drop at x >= 2 (y = 2.0).
        for z in 0..4 {
            for x in 0..4 {
                let h = if x <= 1 { 12.0 } else { 2.0 };
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::GRANITE);
            }
        }
        // Threshold 2.5 < cliff drop 10.0: plateau corner stays at 12.0, floor stays at 2.0.
        let top_h = sample_smooth_corner_height(&world, 2, 2, 12.0, 2.5, true);
        let bot_h = sample_smooth_corner_height(&world, 2, 2, 2.0, 2.5, true);
        assert!((top_h - 12.0).abs() < 1e-4);
        assert!((bot_h - 2.0).abs() < 1e-4);
    }

    #[test]
    fn smooth_corner_handles_cave_ceilings_independently() {
        let mut world = TerrainWorld::default();
        for z in 0..4 {
            for x in 0..4 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 15.0, presets::LIMESTONE);
                #[allow(clippy::cast_precision_loss)]
                let ceil = 7.0 + x as f32 * 0.5;
                let _ = col.carve_range(3.0, ceil);
            }
        }
        // Cave ceiling at corner (2, 2) averages columns x=1 (7.5) and x=2 (8.0) -> 7.75,
        // ignoring the top ground surface at y = 15.0.
        let ceil_h = sample_smooth_corner_height(&world, 2, 2, 7.5, 2.5, false);
        assert!((ceil_h - 7.75).abs() < 1e-4);
    }

    #[test]
    fn smooth_normal_flat_plane_points_up_or_down() {
        let mut world = TerrainWorld::default();
        for z in 0..5 {
            for x in 0..5 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 12.0, presets::LIMESTONE);
                let _ = col.carve_range(3.0, 7.0);
            }
        }
        let n_top = sample_smooth_corner_normal(&world, 2, 2, 12.0, 2.5, true);
        let n_ceil = sample_smooth_corner_normal(&world, 2, 2, 7.0, 2.5, false);
        assert!(n_top[0].abs() < 1e-4 && (n_top[1] - 1.0).abs() < 1e-4 && n_top[2].abs() < 1e-4);
        assert!(n_ceil[0].abs() < 1e-4 && (n_ceil[1] + 1.0).abs() < 1e-4 && n_ceil[2].abs() < 1e-4);
    }

    #[test]
    fn smooth_normal_tilts_accurately_on_sloped_ramp() {
        let mut world = TerrainWorld::default();
        // 45-degree ramp rising in +X: h(x) = 2.0 + x.
        for z in 0..6 {
            for x in 0..6 {
                #[allow(clippy::cast_precision_loss)]
                let h = 2.0 + x as f32;
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::TOPSOIL);
            }
        }
        let n = sample_smooth_corner_normal(&world, 3, 3, 5.0, 2.5, true);
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4);
        // Normal for y = x + c is (-1/sqrt(2), 1/sqrt(2), 0).
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        assert!((n[0] + inv_sqrt2).abs() < 1e-3);
        assert!((n[1] - inv_sqrt2).abs() < 1e-3);
        assert!(n[2].abs() < 1e-4);
    }

    #[test]
    fn push_smooth_quad_preserves_distinct_per_vertex_normals() {
        let mut buf = MeshBuffer::new();
        let normals = [
            [0.0, 1.0, 0.0],
            [0.1, 0.99, 0.0],
            [-0.1, 0.99, 0.0],
            [0.0, 0.99, 0.1],
        ];
        buf.push_smooth_quad(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ],
            normals,
            presets::TOPSOIL,
        );
        assert_eq!(buf.vertices.len(), 4);
        assert_eq!(buf.triangle_count(), 2);
        for (v, expected) in buf.vertices.iter().zip(normals) {
            assert!((v.normal[0] - expected[0]).abs() < 1e-5);
            assert!((v.normal[1] - expected[1]).abs() < 1e-5);
            assert!((v.normal[2] - expected[2]).abs() < 1e-5);
        }
    }

    #[test]
    fn smooth_mode_emits_sloped_top_quads_with_tilted_normals() {
        let mut world = TerrainWorld::default();
        for z in 0..5 {
            for x in 0..5 {
                #[allow(clippy::cast_precision_loss)]
                let h = 3.0 + x as f32 * 0.6;
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::TOPSOIL);
            }
        }

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );
        // Smooth top surface should have tilted normals (nx < -0.1, ny > 0.5).
        let has_sloped_top = mesh
            .vertices
            .iter()
            .any(|v| v.normal[0] < -0.1 && v.normal[1] > 0.5);
        assert!(
            has_sloped_top,
            "expected smoothly tilted top surface normals"
        );
    }

    #[test]
    fn smooth_mode_matches_corner_heights_across_chunk_border() {
        let mut world = TerrainWorld::default();
        // Sloped terrain crossing chunk border between x=15 (chunk 0) and x=16 (chunk 1).
        for z in 4..8 {
            for x in 14..18 {
                #[allow(clippy::cast_precision_loss)]
                let h = 5.0 + (x - 14) as f32 * 0.5;
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::TOPSOIL);
            }
        }

        let left = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );
        let right = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(1, 0),
            MeshingConfig::smooth(),
        );

        // Compare top-surface vertices lying on the shared border x = 16.0, z = 6.0.
        let left_v = left
            .vertices
            .iter()
            .find(|v| {
                (v.position[0] - 16.0).abs() < 1e-4
                    && (v.position[2] - 6.0).abs() < 1e-4
                    && v.normal[1] > 0.5
            })
            .expect("left border vertex");
        let right_v = right
            .vertices
            .iter()
            .find(|v| {
                (v.position[0] - 16.0).abs() < 1e-4
                    && (v.position[2] - 6.0).abs() < 1e-4
                    && v.normal[1] > 0.5
            })
            .expect("right border vertex");

        assert!((left_v.position[1] - right_v.position[1]).abs() < 1e-4);
        assert!((left_v.normal[0] - right_v.normal[0]).abs() < 1e-4);
        assert!((left_v.normal[1] - right_v.normal[1]).abs() < 1e-4);
    }

    #[test]
    fn smooth_mode_suppresses_interior_micro_step_walls_on_gentle_slope() {
        let mut world = TerrainWorld::default();
        for z in 0..4 {
            for x in 0..4 {
                #[allow(clippy::cast_precision_loss)]
                let h = 4.0 + x as f32 * 0.4;
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::TOPSOIL);
            }
        }

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );
        // 16 smooth top quads (32 tris) + 16 outer perimeter walls (32 tris) = 64 tris.
        // Zero interior vertical micro-step walls should be emitted.
        assert_eq!(mesh.triangle_count(), 64);
    }

    #[test]
    fn smooth_mode_keeps_and_stitches_sheer_cliff_walls() {
        let mut world = TerrainWorld::default();
        // Sheer 8-unit cliff between x <= 1 (y = 10.0) and x >= 2 (y = 2.0).
        for z in 0..4 {
            for x in 0..4 {
                let h = if x <= 1 { 10.0 } else { 2.0 };
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::GRANITE);
            }
        }

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );
        // Interior cliff face along x = 2.0 facing +X must still be emitted.
        let has_cliff_wall = mesh
            .vertices
            .iter()
            .any(|v| (v.position[0] - 2.0).abs() < 1e-4 && v.normal[0] > 0.9);
        assert!(has_cliff_wall, "sheer cliff wall should be preserved");
    }

    #[test]
    fn smooth_corner_clustering_agrees_across_steep_slope() {
        let mut world = TerrainWorld::default();
        // Steep 2x2 corner with heights 24.0, 26.2, 26.2, 28.0: total spread (4.0)
        // exceeds stitch_threshold (2.5), yet consecutive steps (2.2, 1.8) are
        // within threshold so all 4 columns belong to one connected cluster.
        world
            .column_mut(0, 0)
            .insert_material(0.0, 24.0, presets::GRANITE);
        world
            .column_mut(1, 0)
            .insert_material(0.0, 26.2, presets::GRANITE);
        world
            .column_mut(0, 1)
            .insert_material(0.0, 26.2, presets::GRANITE);
        world
            .column_mut(1, 1)
            .insert_material(0.0, 28.0, presets::GRANITE);

        let h_from_low = sample_smooth_corner_height(&world, 1, 1, 24.0, 2.5, true);
        let h_from_mid = sample_smooth_corner_height(&world, 1, 1, 26.2, 2.5, true);
        let h_from_high = sample_smooth_corner_height(&world, 1, 1, 28.0, 2.5, true);
        let expected = (24.0 + 26.2 + 26.2 + 28.0) / 4.0;

        assert!((h_from_low - expected).abs() < 1e-4);
        assert!((h_from_mid - expected).abs() < 1e-4);
        assert!((h_from_high - expected).abs() < 1e-4);
    }

    #[test]
    fn smooth_mode_suppresses_multi_strata_fins_on_sloped_quarry_rim() {
        let mut world = TerrainWorld::default();
        // Column (0, 0) has stacked clay + topsoil (top = 16.5).
        // Neighbor (1, 0) is dug slightly lower into clay (top = 14.5), within stitch_threshold (2.5).
        let c0 = world.column_mut(0, 0);
        c0.insert_material(0.0, 15.0, presets::CLAY);
        c0.insert_material(15.0, 16.5, presets::TOPSOIL);
        world
            .column_mut(1, 0)
            .insert_material(0.0, 14.5, presets::CLAY);

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );
        // No interior +X vertical side wall should be emitted at x = 1.0 between
        // the two smoothly bridged columns (neither clay [14.5..15] nor topsoil [15..16.5]).
        let has_interior_fin = mesh
            .vertices
            .iter()
            .any(|v| (v.position[0] - 1.0).abs() < 1e-4 && v.normal[0] > 0.9);
        assert!(
            !has_interior_fin,
            "multi-strata side fin inside smoothly bridged slope should be suppressed"
        );
    }

    #[test]
    fn push_blended_quad_preserves_and_clamps_material_weights() {
        let mut buf = MeshBuffer::new();
        buf.push_blended_quad(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ],
            [[0.0, 1.0, 0.0]; 4],
            presets::TOPSOIL,
            [presets::SAND, presets::SAND, presets::CLAY, presets::CLAY],
            [-0.5, 0.35, 1.8, f32::NAN],
        );

        assert_eq!(buf.vertices.len(), 4);
        assert_eq!(buf.vertices[0].blend_material, presets::SAND);
        assert!((buf.vertices[0].blend_weight - 0.0).abs() < 1e-5);
        assert!((buf.vertices[1].blend_weight - 0.35).abs() < 1e-5);
        assert_eq!(buf.vertices[2].blend_material, presets::CLAY);
        assert!((buf.vertices[2].blend_weight - 1.0).abs() < 1e-5);
        assert!((buf.vertices[3].blend_weight - 0.0).abs() < 1e-5);
    }

    #[test]
    fn uniform_terrain_has_zero_material_blend_weight() {
        let mut world = TerrainWorld::default();
        for z in 0..4 {
            for x in 0..4 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 5.0, presets::TOPSOIL);
            }
        }
        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );
        assert!(mesh.vertices.iter().all(|v| v.blend_weight.abs() < 1e-5));
    }

    #[test]
    fn material_boundary_emits_non_uniform_blend_weights() {
        let mut world = TerrainWorld::default();
        for z in 0..8 {
            for x in 0..4 {
                let mat = if x < 2 {
                    presets::TOPSOIL
                } else {
                    presets::SAND
                };
                world.column_mut(x, z).insert_material(0.0, 5.0, mat);
            }
        }

        // Sample corners along the topsoil/sand boundary at x = 2 for z = 1..=6.
        let mut weights = Vec::new();
        for z in 1..=6 {
            let (mat, w) =
                sample_corner_material_blend(&world, 2, z, presets::TOPSOIL, 5.0, 2.5, true);
            assert_eq!(mat, presets::SAND);
            assert!(w > 0.0 && w < 1.0, "expected partial blend weight, got {w}");
            weights.push(w);
        }
        // Noise perturbation should produce non-uniform weights along the straight boundary.
        let min_w = weights.iter().copied().fold(f32::INFINITY, f32::min);
        let max_w = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (max_w - min_w) > 0.02,
            "expected non-uniform blend variation along border: {weights:?}"
        );
    }

    #[test]
    fn meshing_config_lod_clamping_and_step_sizes() {
        let base = MeshingConfig::smooth();
        assert_eq!(base.lod, 0);
        assert_eq!(base.lod_step(), 1);

        assert_eq!(base.with_lod(1).lod_step(), 2);
        assert_eq!(base.with_lod(2).lod_step(), 4);
        assert_eq!(base.with_lod(3).lod_step(), 8);
        assert_eq!(base.with_lod(MAX_MESH_LOD).lod_step(), CHUNK_SIZE);

        let clamped = base.with_lod(99);
        assert_eq!(clamped.lod, MAX_MESH_LOD);
        assert_eq!(clamped.lod_step(), CHUNK_SIZE);

        // Even if the field is set directly past MAX_MESH_LOD, lod_step stays safe.
        let mut raw = MeshingConfig::stepped();
        raw.lod = 12;
        assert_eq!(raw.lod_step(), CHUNK_SIZE);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn chunk_lod_reduces_triangles_and_aligns_chunk_borders() {
        let mut world = TerrainWorld::default();
        // Build a 2x1 chunk sloped ramp (32x16 columns) rising along +X.
        for z in 0..16 {
            for x in 0..32 {
                let h = 4.0 + x as f32 * 0.4;
                world
                    .column_mut(x, z)
                    .insert_material(0.0, h, presets::TOPSOIL);
            }
        }

        let mut prev_tris = usize::MAX;
        for lod in 0..=MAX_MESH_LOD {
            let cfg = MeshingConfig::smooth().with_lod(lod);
            let left = extract_chunk_mesh_buffer_with_config(&world, ChunkCoord::new(0, 0), cfg);
            let right = extract_chunk_mesh_buffer_with_config(&world, ChunkCoord::new(1, 0), cfg);

            assert!(!left.is_empty(), "LOD {lod} should emit triangles");
            assert!(
                left.triangle_count() < prev_tris,
                "LOD {lod} ({}) should have fewer triangles than LOD {} ({prev_tris})",
                left.triangle_count(),
                lod.saturating_sub(1),
            );
            prev_tris = left.triangle_count();

            // Verify sloped normals tilt toward -X on the +X rising ramp.
            let top_verts: Vec<&MeshVertex> =
                left.vertices.iter().filter(|v| v.normal[1] > 0.5).collect();
            assert_ne!(top_verts.len(), 0);
            assert!(
                top_verts.iter().any(|v| v.normal[0] < -0.15),
                "LOD {lod} smooth ramp should have tilted -X normals"
            );

            // Verify shared border x = 16.0 has matching heights on left & right chunks.
            let left_border_ys: Vec<f32> = left
                .vertices
                .iter()
                .filter(|v| (v.position[0] - 16.0).abs() < 1e-4 && v.normal[1] > 0.5)
                .map(|v| v.position[1])
                .collect();
            let right_border_ys: Vec<f32> = right
                .vertices
                .iter()
                .filter(|v| (v.position[0] - 16.0).abs() < 1e-4 && v.normal[1] > 0.5)
                .map(|v| v.position[1])
                .collect();
            assert_ne!(left_border_ys.len(), 0);
            assert_eq!(left_border_ys.len(), right_border_ys.len());
            for y in &left_border_ys {
                assert!(
                    right_border_ys.iter().any(|ry| (ry - y).abs() < 1e-4),
                    "LOD {lod} border height {y} missing on adjacent chunk"
                );
            }
        }
    }

    #[test]
    fn border_skirts_emit_only_on_chunk_perimeter_when_enabled() {
        let mut world = TerrainWorld::default();
        // Flat 3x3 chunk world so chunk (1, 1) has zero exposed side walls without skirts.
        for z in 0..48 {
            for x in 0..48 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 6.0, presets::TOPSOIL);
            }
        }

        let center = ChunkCoord::new(1, 1);
        let no_skirt = extract_chunk_mesh_buffer_with_config(
            &world,
            center,
            MeshingConfig::smooth().with_lod(1),
        );
        let with_skirt = extract_chunk_mesh_buffer_with_config(
            &world,
            center,
            MeshingConfig::smooth().with_lod(1).with_border_skirt(2.0),
        );

        // At LOD 1 (8x8 cells), perimeter has 4 * 8 = 32 skirt quads = 64 extra triangles.
        assert_eq!(no_skirt.triangle_count(), 8 * 8 * 2);
        assert_eq!(
            with_skirt.triangle_count(),
            no_skirt.triangle_count() + 32 * 2
        );

        // Every skirt vertex must lie on the chunk's outer perimeter [16..=32] and y in [4.0, 6.0].
        let skirt_verts: Vec<&MeshVertex> = with_skirt
            .vertices
            .iter()
            .filter(|v| v.normal[1].abs() < 0.1)
            .collect();
        assert_eq!(skirt_verts.len(), 32 * 4);
        for v in skirt_verts {
            let on_x_edge =
                (v.position[0] - 16.0).abs() < 1e-4 || (v.position[0] - 32.0).abs() < 1e-4;
            let on_z_edge =
                (v.position[2] - 16.0).abs() < 1e-4 || (v.position[2] - 32.0).abs() < 1e-4;
            assert!(
                on_x_edge || on_z_edge,
                "skirt vertex must lie on chunk perimeter, got {:?}",
                v.position
            );
            assert!(
                (v.position[1] - 4.0).abs() < 1e-4 || (v.position[1] - 6.0).abs() < 1e-4,
                "expected skirt y of 4.0 or 6.0, got {}",
                v.position[1]
            );
        }
    }

    #[test]
    fn wall_corner_offset_and_normal_smooth_staircase_diagonals() {
        let mut world = TerrainWorld::default();
        // Diagonal solid half-space: columns with x + z < 10 are solid up to y = 8.0.
        for z in 0..12 {
            for x in 0..12 {
                if x + z < 10 {
                    world
                        .column_mut(x, z)
                        .insert_material(0.0, 8.0, presets::GRANITE);
                }
            }
        }

        // Strength 0.0 always produces zero offset.
        assert_eq!(
            sample_wall_corner_offset(&world, 5, 5, 4.0, 0.0),
            [0.0, 0.0]
        );

        // At strength = 0.25, both concave (5, 5) and convex (6, 5) staircase corners
        // relax onto the exact 45-degree diagonal x + z = 10.5 with diagonal unit normal.
        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
        for (vx, vz) in [(5, 5), (6, 4), (6, 5), (5, 6)] {
            let [dx, dz] = sample_wall_corner_offset(&world, vx, vz, 4.0, 0.25);
            #[allow(clippy::cast_precision_loss)]
            let rx = vx as f32 + dx;
            #[allow(clippy::cast_precision_loss)]
            let rz = vz as f32 + dz;
            assert!(
                ((rx + rz) - 10.5).abs() < 1e-4,
                "corner ({vx}, {vz}) relaxed to ({rx}, {rz}), expected x + z == 10.5"
            );

            let n = sample_wall_corner_normal(&world, vx, vz, 4.0, [1.0, 0.0, 0.0]);
            assert!((n[0] - inv_sqrt2).abs() < 1e-4);
            assert!(n[1].abs() < 1e-4);
            assert!((n[2] - inv_sqrt2).abs() < 1e-4);
        }

        // Straight axis-aligned wall (x < 4) has zero bevel offset and +X normal.
        let mut flat = TerrainWorld::default();
        for z in 0..8 {
            for x in 0..4 {
                flat.column_mut(x, z)
                    .insert_material(0.0, 8.0, presets::GRANITE);
            }
        }
        assert_eq!(
            sample_wall_corner_offset(&flat, 4, 4, 4.0, 0.25),
            [0.0, 0.0]
        );
        let flat_n = sample_wall_corner_normal(&flat, 4, 4, 4.0, [0.0, 0.0, 1.0]);
        assert!((flat_n[0] - 1.0).abs() < 1e-4);
        assert!(flat_n[2].abs() < 1e-4);
    }

    #[test]
    fn smooth_mode_bevels_carved_cave_walls_with_diagonal_normals() {
        let mut world = TerrainWorld::default();
        for z in 0..16 {
            for x in 0..16 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 5.5, presets::GRANITE);
                col.insert_material(5.5, 12.0, presets::CLAY);
            }
        }
        // Carve a roughly circular vertical shaft at (8, 8) radius 3.2.
        for z in 4..=12 {
            for x in 4..=12 {
                let dx = x - 8;
                let dz = z - 8;
                if dx * dx + dz * dz <= 10 {
                    let _ = world.column_mut(x, z).carve_range(2.0, 9.0);
                }
            }
        }

        let smoothed = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );
        let unsmoothed = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth().with_wall_smoothing(0.0),
        );

        let smooth_wall_verts: Vec<&MeshVertex> = smoothed
            .vertices
            .iter()
            .filter(|v| v.normal[1].abs() < 0.1)
            .collect();
        assert_ne!(smooth_wall_verts.len(), 0);

        // Smoothed shaft walls must have smooth diagonal normals while keeping
        // grid-aligned XZ coordinates so adjacent wall strata remain watertight.
        assert!(
            smooth_wall_verts
                .iter()
                .any(|v| v.normal[0].abs() > 0.5 && v.normal[2].abs() > 0.5),
            "expected smooth diagonal normals on circular cave wall"
        );
        assert!(
            smooth_wall_verts
                .iter()
                .all(|v| v.position[0].fract().abs() < 1e-4 && v.position[2].fract().abs() < 1e-4),
            "expected grid-aligned XZ coordinates on vertical cave walls"
        );

        // With wall_smoothing = 0.0, all vertical wall normals stay axis-aligned.
        let unsmoothed_wall_verts: Vec<&MeshVertex> = unsmoothed
            .vertices
            .iter()
            .filter(|v| v.normal[1].abs() < 0.1)
            .collect();
        assert_ne!(unsmoothed_wall_verts.len(), 0);
        assert!(
            unsmoothed_wall_verts
                .iter()
                .all(|v| v.normal[0].abs() < 1e-4 || v.normal[2].abs() < 1e-4),
            "wall_smoothing = 0.0 should keep wall normals axis-aligned"
        );
    }

    #[test]
    fn overhang_roof_never_plunges_below_its_cave_ceiling() {
        let mut world = TerrainWorld::default();
        // Column (4, 4): overhang roof [14.5..15.2] over cave floor [0..8.0].
        {
            let col = world.column_mut(4, 4);
            col.insert_material(0.0, 8.0, presets::GRANITE);
            col.insert_material(14.5, 15.2, presets::TOPSOIL);
        }
        // Adjacent collapsed basin columns whose tops lie below the overhang ceiling (14.5)
        // yet could chain within stitch_threshold = 2.0 via the intermediate step (13.3).
        world
            .column_mut(5, 4)
            .insert_material(0.0, 13.3, presets::TOPSOIL);
        world
            .column_mut(4, 5)
            .insert_material(0.0, 11.8, presets::TOPSOIL);
        world
            .column_mut(5, 5)
            .insert_material(0.0, 11.2, presets::TOPSOIL);

        let roof_y = sample_smooth_corner_height(&world, 5, 5, 15.2, 2.0, true);
        let ceil_y = sample_smooth_corner_height(&world, 5, 5, 14.5, 2.0, false);
        assert!(
            roof_y >= ceil_y,
            "overhang roof corner ({roof_y}) must never plunge below its cave ceiling ({ceil_y})"
        );
        assert!(
            (roof_y - 15.2).abs() < 1e-4,
            "overhang roof corner should stay isolated from collapsed floor beneath its ceiling, got {roof_y}"
        );
    }

    #[test]
    fn cave_ceiling_never_plunges_below_its_cave_floor() {
        let mut world = TerrainWorld::default();
        // Column (4, 4): shallow cave with floor at 11.7 and ceiling at 12.4.
        {
            let col = world.column_mut(4, 4);
            col.insert_material(0.0, 11.7, presets::LIMESTONE);
            col.insert_material(12.4, 15.0, presets::CLAY);
        }
        // Adjacent column (5, 4): deeper cave whose ceiling drops to 10.6 (below
        // column (4, 4)'s cave floor 11.7, yet within stitch_threshold = 2.0 of 12.4).
        {
            let col = world.column_mut(5, 4);
            col.insert_material(0.0, 7.0, presets::GRANITE);
            col.insert_material(10.6, 15.0, presets::CLAY);
        }

        let floor_y = sample_smooth_corner_height(&world, 5, 5, 11.7, 2.0, true);
        let ceil_y = sample_smooth_corner_height(&world, 5, 5, 12.4, 2.0, false);
        assert!(
            ceil_y >= floor_y,
            "cave ceiling corner ({ceil_y}) must never plunge below its cave floor ({floor_y})"
        );
        assert!(
            (ceil_y - 12.4).abs() < 1e-4,
            "cave ceiling should stay isolated from neighbor ceiling below its floor, got {ceil_y}"
        );
    }

    #[test]
    fn cave_walls_match_floor_and_ceiling_rim_corners_watertight() {
        let mut world = TerrainWorld::default();
        for z in 0..16 {
            for x in 0..16 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 12.0, presets::GRANITE);
            }
        }
        // Carve a circular underground chamber with floor y = 2.0 and ceiling y = 9.0.
        for z in 4..=12 {
            for x in 4..=12 {
                let dx = x - 8;
                let dz = z - 8;
                if dx * dx + dz * dz <= 10 {
                    let _ = world.column_mut(x, z).carve_range(2.0, 9.0);
                }
            }
        }

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );

        let floor_verts: Vec<[f32; 3]> = mesh
            .vertices
            .iter()
            .filter(|v| v.normal[1] > 0.5 && (v.position[1] - 2.0).abs() < 0.5)
            .map(|v| v.position)
            .collect();
        let ceiling_verts: Vec<[f32; 3]> = mesh
            .vertices
            .iter()
            .filter(|v| v.normal[1] < -0.5 && (v.position[1] - 9.0).abs() < 0.5)
            .map(|v| v.position)
            .collect();
        assert_ne!(floor_verts.len(), 0);
        assert_ne!(ceiling_verts.len(), 0);

        // Every interior cave wall vertex at the floor or ceiling seam must match
        // a floor or ceiling vertex to within 1e-4 (zero tears).
        let cave_wall_verts: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| {
                v.normal[1].abs() < 0.1
                    && v.position[0] > 2.0
                    && v.position[0] < 14.0
                    && v.position[2] > 2.0
                    && v.position[2] < 14.0
            })
            .collect();
        assert_ne!(cave_wall_verts.len(), 0);

        for v in cave_wall_verts {
            let p = v.position;
            if (p[1] - 2.0).abs() < 0.5 {
                assert!(
                    floor_verts.iter().any(|fp| (fp[0] - p[0]).abs() < 1e-4
                        && (fp[1] - p[1]).abs() < 1e-4
                        && (fp[2] - p[2]).abs() < 1e-4),
                    "cave wall floor vertex {p:?} detached from floor mesh"
                );
            } else if (p[1] - 9.0).abs() < 0.5 {
                assert!(
                    ceiling_verts.iter().any(|cp| (cp[0] - p[0]).abs() < 1e-4
                        && (cp[1] - p[1]).abs() < 1e-4
                        && (cp[2] - p[2]).abs() < 1e-4),
                    "cave wall ceiling vertex {p:?} detached from ceiling mesh"
                );
            }
        }
    }

    #[test]
    fn lower_stratum_wall_never_protrudes_above_smoothed_top_surface() {
        let mut world = TerrainWorld::default();
        // Steep multi-strata cliff rim: column (4, 4) has clay [0..9.5] + thin topsoil [9.5..10.0],
        // adjacent column (3, 4) slopes down to 8.0 (within stitch_threshold = 2.5 so corner (4, 4)
        // smooths down to ~9.0, below the clay/topsoil boundary at 9.5), while (4, 5) drops to 2.0
        // creating an exposed sheer cliff face on +Z.
        for z in 0..8 {
            for x in 0..8 {
                let col = world.column_mut(x, z);
                if z >= 5 {
                    col.insert_material(0.0, 2.0, presets::GRANITE);
                } else if x <= 3 {
                    col.insert_material(0.0, 8.0, presets::CLAY);
                } else {
                    col.insert_material(0.0, 9.5, presets::CLAY);
                    col.insert_material(9.5, 10.0, presets::TOPSOIL);
                }
            }
        }

        let cfg = MeshingConfig::smooth();
        let mesh = extract_chunk_mesh_buffer_with_config(&world, ChunkCoord::new(0, 0), cfg);
        let expected_rim_y =
            sample_smooth_corner_height(&world, 4, 5, 10.0, cfg.stitch_threshold, true);
        assert!(
            expected_rim_y < 9.5,
            "test setup expects smoothed rim ({expected_rim_y}) below clay/topsoil seam 9.5"
        );

        // No vertical wall vertex near corner (4, 5) may protrude above expected_rim_y.
        for v in &mesh.vertices {
            if v.normal[1].abs() < 0.1
                && (v.position[0] - 4.0).abs() < 0.4
                && (v.position[2] - 5.0).abs() < 0.4
            {
                assert!(
                    v.position[1] <= expected_rim_y + 1e-3,
                    "lower-stratum wall vertex {:?} poked above smoothed rim {expected_rim_y}",
                    v.position
                );
            }
        }
    }

    #[test]
    fn diagonal_bridged_multi_strata_rim_emits_no_side_wall_teeth() {
        let mut world = TerrainWorld::default();
        // Build a 4x4 interior patch where (4,4) is at 16.8 (clay + topsoil) and (5,4) is at 13.8
        // (3.0 m drop > stitch_threshold 2.5), while diagonal neighbors (4,3)/(5,3)/(4,5)/(5,5)
        // sit at 15.2 so BOTH shared corners (5,4) and (5,5) bridge smoothly into one surface.
        for z in 2..=7 {
            for x in 2..=7 {
                let col = world.column_mut(x, z);
                let h = if (x, z) == (4, 4) {
                    16.8
                } else if (x, z) == (5, 4) {
                    13.8
                } else {
                    15.2
                };
                col.insert_material(0.0, 15.0_f32.min(h), presets::CLAY);
                if h > 15.0 {
                    col.insert_material(15.0, h, presets::TOPSOIL);
                }
            }
        }

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );

        // No vertical side-wall quad should be emitted on the bridged interior edge x = 5, z in [4, 5].
        let interior_wall_verts: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| {
                v.normal[1].abs() < 0.1
                    && (v.position[0] - 5.0).abs() < 0.35
                    && v.position[2] >= 3.7
                    && v.position[2] <= 5.3
            })
            .collect();
        assert_eq!(
            interior_wall_verts.len(),
            0,
            "bridged multi-strata rim should emit zero interior side-wall teeth, got {interior_wall_verts:?}"
        );
    }

    #[test]
    fn pinched_rim_topsoil_blends_to_underlying_stratum() {
        let mut world = TerrainWorld::default();
        // Column (4, 4): clay [0..15.0] + thin topsoil [15.0..15.6].
        {
            let col = world.column_mut(4, 4);
            col.insert_material(0.0, 15.0, presets::CLAY);
            col.insert_material(15.0, 15.6, presets::TOPSOIL);
        }
        // Sheer pit on +X (5, 4) at y = 10.0 emits a vertical side wall on x = 5,
        // while (4, 5) and (5, 5) at y = 14.0 pull corner (5, 5) below y = 15.0.
        world
            .column_mut(5, 4)
            .insert_material(0.0, 10.0, presets::CLAY);
        world
            .column_mut(4, 5)
            .insert_material(0.0, 14.0, presets::CLAY);
        world
            .column_mut(5, 5)
            .insert_material(0.0, 14.0, presets::CLAY);

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );

        let pinched_wall: Vec<&MeshVertex> = mesh
            .vertices
            .iter()
            .filter(|v| {
                v.normal[1].abs() < 0.1
                    && v.material == presets::TOPSOIL
                    && v.position[1] < 15.0 - INTERVAL_EPSILON
                    && (v.position[0] - 5.0).abs() < 0.01
                    && (v.position[2] - 5.0).abs() < 0.01
            })
            .collect();
        assert_ne!(
            pinched_wall.len(),
            0,
            "expected pinched vertical topsoil side-wall vertex"
        );
        assert!(
            pinched_wall
                .iter()
                .all(|v| v.blend_material == presets::CLAY && (v.blend_weight - 1.0).abs() < 1e-4),
            "pinched vertical topsoil wall vertices below y=15.0 must blend 100% into CLAY: {pinched_wall:?}"
        );
    }

    #[test]
    fn smooth_mode_interpolates_interior_stratum_seams_across_columns() {
        let mut world = TerrainWorld::default();
        // Two adjacent cliff columns with sloping clay/topsoil horizon (14.0 -> 15.0)
        // facing an open pit at z = 5.
        {
            let c0 = world.column_mut(4, 4);
            c0.insert_material(0.0, 14.0, presets::CLAY);
            c0.insert_material(14.0, 16.0, presets::TOPSOIL);
        }
        {
            let c1 = world.column_mut(5, 4);
            c1.insert_material(0.0, 15.0, presets::CLAY);
            c1.insert_material(15.0, 17.0, presets::TOPSOIL);
        }

        let seam_y =
            sample_smooth_seam_height(&world, 5, 5, 14.0, (presets::CLAY, presets::TOPSOIL), 2.0);
        assert!(
            (seam_y - 14.5).abs() < 1e-4,
            "shared clay/topsoil seam corner should average to 14.5, got {seam_y}"
        );
    }

    #[test]
    fn push_blended_quad_chooses_shortest_vertical_diagonal() {
        // Saddle A: diagonal (0, 2) is level (y=1.0), (1, 3) spans 0.0..2.0 -> split on (0, 2).
        let mut a = MeshBuffer::new();
        a.push_quad(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 2.0, 0.0],
            ],
            [0.0, 1.0, 0.0],
            presets::TOPSOIL,
        );
        assert_eq!(a.indices, vec![0, 1, 2, 0, 2, 3]);

        // Saddle B (90-deg rotated): diagonal (1, 3) is level (y=1.0), (0, 2) spans 0.0..2.0 -> split on (1, 3).
        let mut b = MeshBuffer::new();
        b.push_quad(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0],
                [1.0, 2.0, 1.0],
                [1.0, 1.0, 0.0],
            ],
            [0.0, 1.0, 0.0],
            presets::TOPSOIL,
        );
        assert_eq!(b.indices, vec![0, 1, 3, 1, 2, 3]);
    }

    #[test]
    fn tall_cave_walls_subdivide_at_matching_global_ring_elevations() {
        let mut world = TerrainWorld::default();
        // Tall 6m interior cliff at x=4..5 facing an allocated pit floor at x=5..6
        // (cell_size = 1.0 -> ring_step = 1.5).
        world
            .column_mut(4, 4)
            .insert_material(0.0, 6.0, presets::GRANITE);
        world
            .column_mut(4, 5)
            .insert_material(0.0, 6.0, presets::GRANITE);
        world
            .column_mut(5, 4)
            .insert_material(0.0, 0.5, presets::BEDROCK);
        world
            .column_mut(5, 5)
            .insert_material(0.0, 0.5, presets::BEDROCK);

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );

        let mut shared_edge_ys: Vec<f32> = mesh
            .vertices
            .iter()
            .filter(|v| {
                v.normal[1].abs() < 0.1
                    && (v.position[0] - 5.0).abs() < 1e-4
                    && (v.position[2] - 5.0).abs() < 1e-4
            })
            .map(|v| v.position[1])
            .collect();
        shared_edge_ys.sort_by(f32::total_cmp);
        shared_edge_ys.dedup_by(|a, b| (*a - *b).abs() < 1e-3);

        // Expect intermediate global ring elevations at 1.5, 3.0, and 4.5 between 0.5 and 6.0.
        for expected in [0.5_f32, 1.5, 3.0, 4.5, 6.0] {
            assert!(
                shared_edge_ys.iter().any(|&y| (y - expected).abs() < 1e-3),
                "expected subdivided ring elevation {expected}, got {shared_edge_ys:?}"
            );
        }
    }

    #[test]
    fn taubin_surface_fairing_rounds_staircase_cave_walls_and_pins_chunk_borders() {
        let mut world = TerrainWorld::default();
        for z in 0..16 {
            for x in 0..16 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 12.0, presets::GRANITE);
            }
        }
        // Carve a circular vertical chamber in the chunk interior.
        for z in 4..=12 {
            for x in 4..=12 {
                let dx = x - 8;
                let dz = z - 8;
                if dx * dx + dz * dz <= 10 {
                    let _ = world.column_mut(x, z).carve_range(2.0, 9.0);
                }
            }
        }

        let raw = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth(),
        );
        let faired = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::smooth().with_surface_smoothing(2),
        );

        assert_eq!(raw.vertices.len(), faired.vertices.len());
        assert_eq!(raw.indices.len(), faired.indices.len());

        // Interior carved cave vertices should relax off the integer Manhattan grid.
        let moved_interior = faired.vertices.iter().any(|v| {
            v.position[0] > 3.0
                && v.position[0] < 13.0
                && v.position[2] > 3.0
                && v.position[2] < 13.0
                && v.position[1] > 2.5
                && v.position[1] < 8.5
                && (v.position[0].fract().abs() > 0.05 || v.position[2].fract().abs() > 0.05)
        });
        assert!(
            moved_interior,
            "expected Taubin surface fairing to round interior staircase cave walls"
        );

        // Chunk border and y=0 bedrock vertices must stay strictly pinned.
        for (rv, fv) in raw.vertices.iter().zip(&faired.vertices) {
            let on_border = rv.position[0] <= 1e-3
                || rv.position[0] >= 16.0 - 1e-3
                || rv.position[2] <= 1e-3
                || rv.position[2] >= 16.0 - 1e-3
                || rv.position[1] <= 1e-3;
            if on_border {
                assert_eq!(
                    rv.position, fv.position,
                    "chunk border / bedrock vertex must stay pinned during fairing"
                );
            }
            let nlen = (fv.normal[0] * fv.normal[0]
                + fv.normal[1] * fv.normal[1]
                + fv.normal[2] * fv.normal[2])
                .sqrt();
            assert!(
                (nlen - 1.0).abs() < 1e-3,
                "faired normal must remain unit length, got {nlen}"
            );
        }
    }
}
