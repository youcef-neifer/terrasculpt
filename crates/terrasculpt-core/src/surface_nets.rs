//! On-the-fly 3D Surface Nets isosurface extraction over 2.5D interval stacks.
//!
//! Converts a transient padded [`ChunkSdfGrid`] into a smooth, watertight,
//! outward-wound quad mesh streamed through [`MeshSink`] without allocating any
//! persistent 3D voxel memory inside [`TerrainWorld`].
//!
//! # Algorithm Overview
//! 1. **Dual Vertex Placement:** Every active 3D cell whose 8 SDF corners straddle
//!    `0.0` receives a single dual vertex positioned at the average of its
//!    sign-changing cube-edge zero-crossings (`t = d0 / (d0 - d1)`).
//! 2. **Analytical `∇SDF` Normals:** Smooth outward unit normals are trilinearly
//!    interpolated from the scratch grid's central-difference gradients at the
//!    dual vertex's sub-cell coordinates.
//! 3. **Single-Owner Edge Quads:** Every sign-changing interior lattice edge
//!    owned by the chunk connects its 4 incident active cells into a
//!    counter-clockwise outward-facing quad emitted via [`MeshSink::push_blended_quad`],
//!    which automatically selects the curvature-aligned diagonal.

use crate::material::{MaterialId, presets};
use crate::mesh::{MeshSink, MeshVertex};
use crate::sdf::{ChunkSdfGrid, SdfConfig, sample_sdf_material};
use crate::world::{ChunkCoord, TerrainWorld};

const NO_VERTEX: u32 = u32::MAX;

/// Local `(ox, oy, oz)` offsets for the 8 corners of a unit Surface Nets cell.
const CORNER_OFFSETS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Floating-point local offsets matching [`CORNER_OFFSETS`].
const CORNER_OFFSETS_F: [[f32; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];

/// The 12 edges of a unit cube as pairs of corner indices into [`CORNER_OFFSETS`].
const CUBE_EDGES: [[usize; 2]; 12] = [
    // X-aligned edges
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    // Y-aligned edges
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    // Z-aligned edges
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

#[derive(Debug, Clone, Copy)]
struct SnVertex {
    position: [f32; 3],
    normal: [f32; 3],
    material: MaterialId,
    blend_material: MaterialId,
    blend_weight: f32,
}

/// Extracts a smooth 3D Surface Nets isosurface mesh for `coord` at `lod` using
/// a reusable transient [`ChunkSdfGrid`] scratch buffer.
///
/// Streams outward-wound, curvature-aligned quads into `sink` with analytical
/// `∇SDF` vertex normals and projected geological strata material blend weights.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn extract_chunk_surface_nets_with_scratch<S: MeshSink + ?Sized>(
    world: &TerrainWorld,
    coord: ChunkCoord,
    lod: u8,
    sdf_config: SdfConfig,
    scratch: &mut ChunkSdfGrid,
    sink: &mut S,
) {
    scratch.populate(world, coord, lod, sdf_config);
    if scratch.is_empty() {
        return;
    }

    let (nx, ny, nz) = scratch.dims();
    if nx < 3 || ny < 3 || nz < 3 {
        return;
    }

    let cx_count = nx - 1;
    let cy_count = ny - 1;
    let cz_count = nz - 1;

    let mut cell_to_vert = vec![NO_VERTEX; cx_count * cy_count * cz_count];
    let mut verts: Vec<SnVertex> = Vec::with_capacity(cx_count * cz_count * 2);

    let origin = scratch.origin();
    let vs = scratch.voxel_size();

    // Pass 1: Place one dual vertex per sign-changing 3D cell.
    for cz in 0..cz_count {
        for cx in 0..cx_count {
            let col_base = (cz * cx_count + cx) * cy_count;
            for cy in 0..cy_count {
                let mut d = [0.0_f32; 8];
                let mut mask = 0u8;
                for (i, &[ox, oy, oz]) in CORNER_OFFSETS.iter().enumerate() {
                    let val = scratch.get(cx + ox, cy + oy, cz + oz);
                    d[i] = val;
                    if val < 0.0 {
                        mask |= 1u8 << i;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                let mut sum_x = 0.0_f32;
                let mut sum_y = 0.0_f32;
                let mut sum_z = 0.0_f32;
                let mut crossings = 0u32;

                for &[a, b] in &CUBE_EDGES {
                    let solid_a = d[a] < 0.0;
                    let solid_b = d[b] < 0.0;
                    if solid_a != solid_b {
                        let denom = d[a] - d[b];
                        let t = if denom.abs() > 1e-12 {
                            (d[a] / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let pa = CORNER_OFFSETS_F[a];
                        let pb = CORNER_OFFSETS_F[b];
                        sum_x += pa[0] + (pb[0] - pa[0]) * t;
                        sum_y += pa[1] + (pb[1] - pa[1]) * t;
                        sum_z += pa[2] + (pb[2] - pa[2]) * t;
                        crossings += 1;
                    }
                }

                if crossings == 0 {
                    continue;
                }

                let inv = 1.0 / (crossings as f32);
                let lx = (sum_x * inv).clamp(0.0, 1.0);
                let ly = (sum_y * inv).clamp(0.0, 1.0);
                let lz = (sum_z * inv).clamp(0.0, 1.0);

                let wx = origin.x + (cx as f32 + lx) * vs;
                let wy = origin.y + (cy as f32 + ly) * vs;
                let wz = origin.z + (cz as f32 + lz) * vs;

                let normal = trilinear_cell_gradient(scratch, cx, cy, cz, lx, ly, lz);
                let (material, blend_material, blend_weight) =
                    sample_smooth_surface_material(world, wx, wy, wz);

                if let Ok(vid) = u32::try_from(verts.len()) {
                    verts.push(SnVertex {
                        position: [wx, wy, wz],
                        normal,
                        material,
                        blend_material,
                        blend_weight,
                    });
                    cell_to_vert[col_base + cy] = vid;
                }
            }
        }
    }

    if verts.is_empty() {
        return;
    }

    let pad = scratch.pad();
    let end_xz = pad + scratch.cells_xz();
    let has_pos_x = world.chunk(ChunkCoord::new(coord.x + 1, coord.z)).is_some();
    let has_pos_z = world.chunk(ChunkCoord::new(coord.x, coord.z + 1)).is_some();
    let has_pos_xz = world
        .chunk(ChunkCoord::new(coord.x + 1, coord.z + 1))
        .is_some();

    let lookup = |cx: usize, cy: usize, cz: usize| -> u32 {
        cell_to_vert[(cz * cx_count + cx) * cy_count + cy]
    };

    let mut emitted = vec![NO_VERTEX; verts.len()];
    let mut indexed_supported: Option<bool> = None;

    // Pass 2a: X-aligned sign-changing edges (x, y, z) -> (x + 1, y, z).
    let z_end_x = end_xz + usize::from(!has_pos_z);
    for z in pad..z_end_x {
        for x in pad..end_xz {
            for y in 1..(ny - 1) {
                let d0 = scratch.get(x, y, z);
                let d1 = scratch.get(x + 1, y, z);
                if (d0 < 0.0) != (d1 < 0.0) {
                    let ids = [
                        lookup(x, y - 1, z - 1),
                        lookup(x, y, z - 1),
                        lookup(x, y, z),
                        lookup(x, y - 1, z),
                    ];
                    emit_sn_quad(
                        ids,
                        d0 >= 0.0,
                        &verts,
                        &mut emitted,
                        &mut indexed_supported,
                        sink,
                    );
                }
            }
        }
    }

    // Pass 2b: Y-aligned sign-changing edges (x, y, z) -> (x, y + 1, z).
    let x_end_y = end_xz + usize::from(!has_pos_x);
    let z_end_y = end_xz + usize::from(!has_pos_z);
    for z in pad..z_end_y {
        for x in pad..x_end_y {
            if x == end_xz && z == end_xz && has_pos_xz {
                continue;
            }
            for y in 0..(ny - 1) {
                let d0 = scratch.get(x, y, z);
                let d1 = scratch.get(x, y + 1, z);
                if (d0 < 0.0) != (d1 < 0.0) {
                    let ids = [
                        lookup(x - 1, y, z - 1),
                        lookup(x - 1, y, z),
                        lookup(x, y, z),
                        lookup(x, y, z - 1),
                    ];
                    emit_sn_quad(
                        ids,
                        d0 >= 0.0,
                        &verts,
                        &mut emitted,
                        &mut indexed_supported,
                        sink,
                    );
                }
            }
        }
    }

    // Pass 2c: Z-aligned sign-changing edges (x, y, z) -> (x, y, z + 1).
    let x_end_z = end_xz + usize::from(!has_pos_x);
    for z in pad..end_xz {
        for x in pad..x_end_z {
            for y in 1..(ny - 1) {
                let d0 = scratch.get(x, y, z);
                let d1 = scratch.get(x, y, z + 1);
                if (d0 < 0.0) != (d1 < 0.0) {
                    let ids = [
                        lookup(x - 1, y - 1, z),
                        lookup(x, y - 1, z),
                        lookup(x, y, z),
                        lookup(x - 1, y, z),
                    ];
                    emit_sn_quad(
                        ids,
                        d0 >= 0.0,
                        &verts,
                        &mut emitted,
                        &mut indexed_supported,
                        sink,
                    );
                }
            }
        }
    }
}

#[inline]
fn trilinear_cell_gradient(
    grid: &ChunkSdfGrid,
    cx: usize,
    cy: usize,
    cz: usize,
    lx: f32,
    ly: f32,
    lz: f32,
) -> [f32; 3] {
    let mut nx = 0.0_f32;
    let mut ny = 0.0_f32;
    let mut nz = 0.0_f32;
    for &[ox, oy, oz] in &CORNER_OFFSETS {
        let wx = if ox == 0 { 1.0 - lx } else { lx };
        let wy = if oy == 0 { 1.0 - ly } else { ly };
        let wz = if oz == 0 { 1.0 - lz } else { lz };
        let w = wx * wy * wz;
        let g = grid.gradient_at(cx + ox, cy + oy, cz + oz);
        nx += g.x * w;
        ny += g.y * w;
        nz += g.z * w;
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-6 && len.is_finite() {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn emit_sn_quad<S: MeshSink + ?Sized>(
    ids: [u32; 4],
    flip: bool,
    verts: &[SnVertex],
    emitted: &mut [u32],
    indexed_supported: &mut Option<bool>,
    sink: &mut S,
) {
    if ids[0] == NO_VERTEX || ids[1] == NO_VERTEX || ids[2] == NO_VERTEX || ids[3] == NO_VERTEX {
        return;
    }
    let ordered = if flip {
        [ids[0], ids[3], ids[2], ids[1]]
    } else {
        ids
    };
    let v = [
        verts[ordered[0] as usize],
        verts[ordered[1] as usize],
        verts[ordered[2] as usize],
        verts[ordered[3] as usize],
    ];

    if *indexed_supported != Some(false) {
        let mut sink_ids = [NO_VERTEX; 4];
        let mut all_ok = true;
        for i in 0..4 {
            let local_id = ordered[i] as usize;
            let existing = emitted[local_id];
            if existing == NO_VERTEX {
                let sv = v[i];
                let mv = MeshVertex {
                    position: sv.position,
                    normal: sv.normal,
                    material: sv.material,
                    blend_material: sv.blend_material,
                    blend_weight: sv.blend_weight,
                };
                if let Some(sink_idx) = sink.push_vertex(mv) {
                    emitted[local_id] = sink_idx;
                    sink_ids[i] = sink_idx;
                    *indexed_supported = Some(true);
                } else {
                    *indexed_supported = Some(false);
                    all_ok = false;
                    break;
                }
            } else {
                sink_ids[i] = existing;
            }
        }
        if all_ok {
            let d02 = (v[0].position[1] - v[2].position[1]).abs();
            let d13 = (v[1].position[1] - v[3].position[1]).abs();
            if d02 <= d13 + 1e-5 {
                sink.push_triangle([sink_ids[0], sink_ids[1], sink_ids[2]]);
                sink.push_triangle([sink_ids[0], sink_ids[2], sink_ids[3]]);
            } else {
                sink.push_triangle([sink_ids[0], sink_ids[1], sink_ids[3]]);
                sink.push_triangle([sink_ids[1], sink_ids[2], sink_ids[3]]);
            }
            return;
        }
    }

    let positions = [v[0].position, v[1].position, v[2].position, v[3].position];
    let normals = [v[0].normal, v[1].normal, v[2].normal, v[3].normal];

    let quad_mat = dominant_material([v[0].material, v[1].material, v[2].material, v[3].material]);
    let mut blend_materials = [quad_mat; 4];
    let mut blend_weights = [0.0_f32; 4];
    for i in 0..4 {
        if v[i].material == quad_mat {
            blend_materials[i] = v[i].blend_material;
            blend_weights[i] = v[i].blend_weight;
        } else if v[i].blend_material == quad_mat {
            blend_materials[i] = v[i].material;
            blend_weights[i] = (1.0 - v[i].blend_weight).clamp(0.0, 1.0);
        } else {
            blend_materials[i] = v[i].material;
            blend_weights[i] = 1.0;
        }
    }
    sink.push_blended_quad(positions, normals, quad_mat, blend_materials, blend_weights);
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn sample_smooth_surface_material(
    world: &TerrainWorld,
    wx: f32,
    wy: f32,
    wz: f32,
) -> (MaterialId, MaterialId, f32) {
    let cs = world.cell_size();
    let fx = wx / cs - 0.5;
    let fz = wz / cs - 0.5;
    let x0 = fx.floor() as i32;
    let z0 = fz.floor() as i32;
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let tz = (fz - z0 as f32).clamp(0.0, 1.0);

    let corners = [
        (x0, z0, (1.0 - tx) * (1.0 - tz)),
        (x0 + 1, z0, tx * (1.0 - tz)),
        (x0, z0 + 1, (1.0 - tx) * tz),
        (x0 + 1, z0 + 1, tx * tz),
    ];

    // Accumulate weighted material contributions across the 4 surrounding columns,
    // including smooth vertical seam blending near internal stratum boundaries.
    let seam_half = (0.35 * cs).max(0.05);
    let mut accum: [(MaterialId, f32); 8] = [(presets::GRANITE, 0.0); 8];
    let mut count = 0usize;
    let mut add_weight = |mat: MaterialId, w: f32| {
        if w <= 1e-5 {
            return;
        }
        for slot in &mut accum[..count] {
            if slot.0 == mat {
                slot.1 += w;
                return;
            }
        }
        if count < accum.len() {
            accum[count] = (mat, w);
            count += 1;
        }
    };

    for (gx, gz, bw) in corners {
        let Some(stack) = world.column(gx, gz) else {
            continue;
        };
        if stack.is_empty() {
            continue;
        }
        let intervals = stack.intervals();
        // Find the interval containing `wy` or vertically closest to `wy`.
        let mut best_idx = 0usize;
        let mut best_dist = f32::INFINITY;
        for (idx, iv) in intervals.iter().enumerate() {
            if wy >= iv.y_min && wy <= iv.y_max {
                best_idx = idx;
                best_dist = 0.0;
                break;
            }
            let dist = (iv.y_min - wy).max(wy - iv.y_max);
            if dist < best_dist {
                best_dist = dist;
                best_idx = idx;
            }
        }
        // Weight down columns whose surface is far away vertically so cliff rims
        // don't pull deep pit-floor materials onto upper cliff faces.
        let vert_atten = 1.0 / (1.0 + (best_dist / cs) * (best_dist / cs));
        let col_w = bw * vert_atten;
        let iv = intervals[best_idx];

        // Smoothly blend across touching vertical stratum seams within `seam_half`.
        if best_idx + 1 < intervals.len()
            && (intervals[best_idx + 1].y_min - iv.y_max).abs() <= 1e-3
            && (iv.y_max - wy).abs() < seam_half
        {
            let t = ((wy - (iv.y_max - seam_half)) / (2.0 * seam_half)).clamp(0.0, 1.0);
            add_weight(iv.material, col_w * (1.0 - t));
            add_weight(intervals[best_idx + 1].material, col_w * t);
        } else if best_idx > 0
            && (iv.y_min - intervals[best_idx - 1].y_max).abs() <= 1e-3
            && (wy - iv.y_min).abs() < seam_half
        {
            let t = ((wy - (iv.y_min - seam_half)) / (2.0 * seam_half)).clamp(0.0, 1.0);
            add_weight(intervals[best_idx - 1].material, col_w * (1.0 - t));
            add_weight(iv.material, col_w * t);
        } else {
            add_weight(iv.material, col_w);
        }
    }

    if count == 0 {
        let fallback = sample_sdf_material(world, wx, wy, wz).unwrap_or(presets::GRANITE);
        return (fallback, fallback, 0.0);
    }

    // Pick top 2 materials by accumulated weight.
    let mut top1 = (accum[0].0, accum[0].1);
    let mut top2 = (accum[0].0, 0.0_f32);
    for &(mat, w) in &accum[1..count] {
        if w > top1.1 {
            top2 = top1;
            top1 = (mat, w);
        } else if w > top2.1 {
            top2 = (mat, w);
        }
    }

    let total = top1.1 + top2.1;
    if top2.1 > 1e-4 && total > 1e-5 && top2.0 != top1.0 {
        (top1.0, top2.0, (top2.1 / total).clamp(0.0, 0.5))
    } else {
        (top1.0, top1.0, 0.0)
    }
}

#[inline]
fn dominant_material(mats: [MaterialId; 4]) -> MaterialId {
    let mut best = mats[0];
    let mut best_count = 0u8;
    for &candidate in &mats {
        let mut count = 0u8;
        for &m in &mats {
            if m == candidate {
                count += 1;
            }
        }
        if count > best_count {
            best_count = count;
            best = candidate;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{MeshBuffer, MeshingConfig, extract_chunk_mesh_buffer_with_config};
    use crate::sculpt::CarveSphere;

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
    fn surface_nets_flat_ground_places_top_vertices_at_exact_height_with_up_normals() {
        let world = make_flat_world(16, 0.5, 6.25);
        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::surface_nets(),
        );
        assert!(!mesh.is_empty());

        let top_verts: Vec<_> = mesh
            .vertices
            .iter()
            .filter(|v| {
                v.normal[1] > 0.9
                    && v.position[0] > 1.0
                    && v.position[0] < 7.0
                    && v.position[2] > 1.0
                    && v.position[2] < 7.0
            })
            .collect();
        assert!(top_verts.len() > 10);
        for v in top_verts {
            assert!(
                (v.position[1] - 6.25).abs() < 1e-3,
                "expected top y=6.25, got {}",
                v.position[1]
            );
            assert!(v.normal[1] > 0.99);
            assert_eq!(v.material, presets::TOPSOIL);
        }
    }

    #[test]
    fn surface_nets_triangle_winding_matches_outward_normals() {
        let mut world = make_flat_world(16, 0.5, 8.0);
        // Carve an underground spherical cave to exercise +Y, -Y, +X, -X, +Z, -Z faces.
        let _ = world.apply_sculpt(&CarveSphere {
            center: crate::Vec3::new(4.0, 4.0, 4.0),
            radius: 2.0,
            respect_hardness: false,
        });

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::surface_nets(),
        );
        assert!(!mesh.is_empty());

        let mut checked = 0usize;
        let mut aligned = 0usize;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let p0 = mesh.vertices[tri[0] as usize].position;
            let p1 = mesh.vertices[tri[1] as usize].position;
            let p2 = mesh.vertices[tri[2] as usize].position;
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cr = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if area2 < 1e-6 {
                continue;
            }
            let n_avg = [
                (mesh.vertices[tri[0] as usize].normal[0]
                    + mesh.vertices[tri[1] as usize].normal[0]
                    + mesh.vertices[tri[2] as usize].normal[0])
                    / 3.0,
                (mesh.vertices[tri[0] as usize].normal[1]
                    + mesh.vertices[tri[1] as usize].normal[1]
                    + mesh.vertices[tri[2] as usize].normal[1])
                    / 3.0,
                (mesh.vertices[tri[0] as usize].normal[2]
                    + mesh.vertices[tri[1] as usize].normal[2]
                    + mesh.vertices[tri[2] as usize].normal[2])
                    / 3.0,
            ];
            let dot = cr[0] * n_avg[0] + cr[1] * n_avg[1] + cr[2] * n_avg[2];
            checked += 1;
            if dot > 0.0 {
                aligned += 1;
            }
        }
        assert!(checked > 200);
        // Every non-degenerate triangle's geometric winding must agree with the SDF outward normal.
        assert_eq!(
            aligned, checked,
            "inverted winding detected: {aligned}/{checked} aligned"
        );
    }

    #[test]
    fn surface_nets_underground_cave_has_floor_and_downward_ceiling() {
        let mut world = make_flat_world(16, 0.5, 10.0);
        let _ = world.apply_sculpt(&CarveSphere {
            center: crate::Vec3::new(4.0, 5.0, 4.0),
            radius: 2.2,
            respect_hardness: false,
        });

        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::surface_nets(),
        );

        let has_cave_ceiling = mesh.vertices.iter().any(|v| {
            v.normal[1] < -0.7
                && v.position[1] > 5.5
                && v.position[1] < 8.5
                && (v.position[0] - 4.0).abs() < 2.0
                && (v.position[2] - 4.0).abs() < 2.0
        });
        let has_cave_floor = mesh.vertices.iter().any(|v| {
            v.normal[1] > 0.7
                && v.position[1] > 2.0
                && v.position[1] < 4.5
                && (v.position[0] - 4.0).abs() < 2.0
                && (v.position[2] - 4.0).abs() < 2.0
        });
        assert!(has_cave_ceiling, "expected downward-facing cave ceiling");
        assert!(has_cave_floor, "expected upward-facing cave floor");
    }

    #[test]
    fn surface_nets_multi_chunk_seam_is_watertight_without_duplicate_border_quads() {
        type QPos = (i64, i64, i64);

        let world = make_flat_world(32, 0.5, 6.0);
        let mut scratch = ChunkSdfGrid::new();
        let mut combined = MeshBuffer::new();
        for cz in 0..2 {
            for cx in 0..2 {
                extract_chunk_surface_nets_with_scratch(
                    &world,
                    ChunkCoord::new(cx, cz),
                    0,
                    SdfConfig::default(),
                    &mut scratch,
                    &mut combined,
                );
            }
        }
        assert!(!combined.is_empty());

        // Every undirected interior edge on the top plane (y ≈ 6.0) must be shared
        // by exactly 2 triangles (watertight, zero cracks, zero duplicate quads).
        let mut edge_counts: std::collections::HashMap<(QPos, QPos), u32> =
            std::collections::HashMap::new();
        let quantize = |p: [f32; 3]| -> QPos {
            #[allow(clippy::cast_possible_truncation)]
            (
                (f64::from(p[0]) * 1000.0).round() as i64,
                (f64::from(p[1]) * 1000.0).round() as i64,
                (f64::from(p[2]) * 1000.0).round() as i64,
            )
        };
        for tri in combined.indices.as_chunks::<3>().0 {
            let ks = [
                quantize(combined.vertices[tri[0] as usize].position),
                quantize(combined.vertices[tri[1] as usize].position),
                quantize(combined.vertices[tri[2] as usize].position),
            ];
            for e in [(ks[0], ks[1]), (ks[1], ks[2]), (ks[2], ks[0])] {
                let ordered = if e.0 <= e.1 { e } else { (e.1, e.0) };
                *edge_counts.entry(ordered).or_insert(0) += 1;
            }
        }

        // Across the entire closed 2x2 chunk block, every undirected mesh edge must
        // have multiplicity == 2 (closed 2-manifold!).
        let bad_edges: Vec<_> = edge_counts.iter().filter(|&(_, &c)| c != 2).collect();
        assert!(
            bad_edges.is_empty(),
            "expected closed watertight 2-manifold across 2x2 chunks, found {} non-manifold edges (first: {:?})",
            bad_edges.len(),
            bad_edges.first()
        );
    }

    #[test]
    fn surface_nets_projects_multi_strata_materials_and_blends() {
        let mut world = TerrainWorld::new(0.5, crate::MaterialRegistry::with_earth_presets());
        for z in 0..16 {
            for x in 0..16 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 4.0, presets::GRANITE);
                col.insert_material(4.0, 7.0, presets::CLAY);
                col.insert_material(7.0, 9.0, presets::TOPSOIL);
            }
        }
        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::surface_nets(),
        );
        let has_granite = mesh.vertices.iter().any(|v| v.material == presets::GRANITE);
        let has_clay = mesh.vertices.iter().any(|v| v.material == presets::CLAY);
        let has_topsoil = mesh.vertices.iter().any(|v| v.material == presets::TOPSOIL);
        assert!(has_granite && has_clay && has_topsoil);
    }

    #[test]
    fn surface_nets_shares_indexed_vertices_with_zero_orphans() {
        let world = make_flat_world(16, 0.5, 8.0);
        let mesh = extract_chunk_mesh_buffer_with_config(
            &world,
            ChunkCoord::new(0, 0),
            MeshingConfig::surface_nets(),
        );
        let tri_count = mesh.triangle_count();
        assert!(tri_count > 100);
        // Unshared quads emit 2.0 vertices per triangle; shared dual vertices emit ~0.5.
        assert!(
            mesh.vertices.len() * 100 < tri_count * 65,
            "expected shared-vertex ratio < 0.65 verts/tri, got {} verts for {} tris",
            mesh.vertices.len(),
            tri_count
        );

        let mut referenced = vec![false; mesh.vertices.len()];
        for &idx in &mesh.indices {
            referenced[idx as usize] = true;
        }
        assert!(
            referenced.iter().all(|&used| used),
            "expected zero orphan vertices in indexed Surface Nets output"
        );
    }

    #[test]
    fn surface_nets_falls_back_to_quad_sink_when_push_vertex_unimplemented() {
        struct QuadCounter(usize);
        impl MeshSink for QuadCounter {
            fn push_quad(
                &mut self,
                _positions: [[f32; 3]; 4],
                _normal: [f32; 3],
                _material: MaterialId,
            ) {
                self.0 += 1;
            }
        }

        let world = make_flat_world(16, 0.5, 6.0);
        let mut scratch = ChunkSdfGrid::new();
        let mut counter = QuadCounter(0);
        extract_chunk_surface_nets_with_scratch(
            &world,
            ChunkCoord::new(0, 0),
            0,
            SdfConfig::default(),
            &mut scratch,
            &mut counter,
        );
        assert!(
            counter.0 > 100,
            "expected quad-only MeshSink fallback to receive quads, got {}",
            counter.0
        );
    }
}
