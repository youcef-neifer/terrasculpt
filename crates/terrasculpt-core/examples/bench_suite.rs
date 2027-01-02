//! Reproducible zero-dependency CPU & memory benchmark suite for `TerraSculpt`.
//!
//! Compares `TerraSculpt`'s 2.5D Layered Material Interval Stacks, on-the-fly 3D
//! Surface Nets mesher, coupled hydrology, and hydraulic/droplet erosion engine
//! against a dense 3D voxel baseline (`f32` SDF + `u16` `MaterialId` = 6 B/voxel).
//!
//! Usage:
//! ```bash
//! cargo run --release -p terrasculpt-core --example bench_suite
//! ```

use std::hint::black_box;
use std::mem::{size_of, size_of_val};
use std::time::{Duration, Instant};

use terrasculpt_core::material::presets;
use terrasculpt_core::{
    CHUNK_SIZE, CarveCapsule, CarveSphere, ChunkCoord, ChunkSdfGrid, CollapseConfig,
    CoupledErosionConfig, DigBrush, DropletErosionConfig, Falloff, HydraulicErosionConfig,
    HydraulicErosionField, Interval, MaterialRegistry, MeshBuffer, RaiseBrush, SdfConfig,
    SlumpConfig, TerrainWorld, Vec3, WaterField, WaterSimConfig, WaterTableMoisture,
    erode_droplets_with_moisture, extract_chunk_surface_nets_with_scratch,
    step_coupled_erosion_and_mechanics, step_mechanics_with_moisture,
};

struct BenchMs {
    median: f64,
    p95: f64,
    min: f64,
}

#[allow(clippy::cast_precision_loss)]
fn measure<F: FnMut()>(warmup: usize, samples: usize, mut f: F) -> BenchMs {
    for _ in 0..warmup {
        f();
    }
    let mut times: Vec<Duration> = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed());
    }
    times.sort_unstable();
    let to_ms = |d: Duration| d.as_secs_f64() * 1_000.0;
    let median = to_ms(times[samples / 2]);
    let p95_idx = ((samples * 95) / 100).min(samples - 1);
    let p95 = to_ms(times[p95_idx]);
    let min = to_ms(times[0]);
    BenchMs { median, p95, min }
}

#[allow(clippy::cast_precision_loss)]
fn build_benchmark_world() -> TerrainWorld {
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
    let _ = world.apply_sculpt(&DigBrush {
        center_x: 21.5,
        center_z: 22.0,
        radius: 4.2,
        depth: 6.5,
        falloff: Falloff::Smooth,
        respect_hardness: true,
    });
    world
}

#[allow(clippy::cast_precision_loss)]
fn measure_world_memory(world: &TerrainWorld) -> (usize, usize, f64) {
    let mut total_intervals = 0_usize;
    let mut interval_bytes = 0_usize;
    let mut col_vec_headers = 0_usize;
    for (_, chunk) in world.chunks() {
        for lz in 0..CHUNK_SIZE {
            for lx in 0..CHUNK_SIZE {
                if let Some(col) = chunk.get(lx, lz) {
                    let n = col.intervals().len();
                    total_intervals += n;
                    interval_bytes += size_of_val(col.intervals());
                    col_vec_headers += size_of::<Vec<Interval>>();
                }
            }
        }
    }
    let total_cols = world.chunk_count() * CHUNK_SIZE * CHUNK_SIZE;
    let avg_k = (total_intervals as f64) / (total_cols.max(1) as f64);
    (interval_bytes + col_vec_headers, total_intervals, avg_k)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn main() {
    println!("=== TerraSculpt Single-Core CPU & Memory Benchmark Suite ===\n");

    let base_world = build_benchmark_world();
    let mut coords: Vec<ChunkCoord> = base_world.chunks().map(|(c, _)| c).collect();
    coords.sort_unstable();

    // 1. Memory footprint comparison vs dense 3D voxels.
    let (ts_bytes, total_intervals, avg_k) = measure_world_memory(&base_world);
    let cols_per_side = 64_usize;
    let y_slices_showcase = 64_usize; // 32 m vertical span @ 0.5 m
    let dense_voxel_bytes_per_cell = 6_usize; // f32 SDF + u16 MaterialId
    let dense_showcase_bytes =
        cols_per_side * cols_per_side * y_slices_showcase * dense_voxel_bytes_per_cell;
    let showcase_ratio = (dense_showcase_bytes as f64) / (ts_bytes as f64);

    // Extrapolated 1 km x 1 km x 256 m world @ 0.5 m resolution (2000 x 2000 x 512 voxels).
    let km_cols: u64 = 2_000 * 2_000;
    let km_ts_bytes = (km_cols as f64)
        * (size_of::<Vec<Interval>>() as f64 + avg_k * size_of::<Interval>() as f64);
    let km_dense_bytes = (km_cols * 512 * dense_voxel_bytes_per_cell as u64) as f64;
    let km_ratio = km_dense_bytes / km_ts_bytes;

    println!("1. Memory Footprint (2.5D Interval Stacks vs. Dense 3D Voxels @ 6 B/voxel)");
    println!(
        "   - Showcase 64x64 (32m x 32m x 32m @ 0.5 m, avg {avg_k:.2} intervals/col, {total_intervals} intervals):"
    );
    println!("       TerraSculpt : {:7.1} KB", ts_bytes as f64 / 1024.0);
    println!(
        "       Dense 3D    : {:7.1} KB  ({showcase_ratio:.1}x larger)",
        dense_showcase_bytes as f64 / 1024.0
    );
    println!("   - Large World 1 km x 1 km x 256 m @ 0.5 m (2000x2000 cols, 2.05B voxels):");
    println!(
        "       TerraSculpt : {:7.1} MB",
        km_ts_bytes / (1024.0 * 1024.0)
    );
    println!(
        "       Dense 3D    : {:7.1} MB  ({km_ratio:.1}x larger)\n",
        km_dense_bytes / (1024.0 * 1024.0)
    );

    // 2. On-the-fly 3D Surface Nets chunk meshing.
    let mut scratch = ChunkSdfGrid::new();
    let mut mesh = MeshBuffer::new();
    let sdf_cfg = SdfConfig::default();
    let mut tris_per_pass = 0_usize;
    let sn_stats = measure(3, 25, || {
        mesh.vertices.clear();
        mesh.indices.clear();
        for &coord in &coords {
            extract_chunk_surface_nets_with_scratch(
                &base_world,
                coord,
                0,
                sdf_cfg,
                &mut scratch,
                &mut mesh,
            );
        }
        tris_per_pass = mesh.triangle_count();
        black_box(&mesh);
    });
    let per_chunk_ms = sn_stats.median / (coords.len() as f64);
    let mtris_per_sec = (tris_per_pass as f64 / 1e6) / (sn_stats.median / 1000.0);
    println!(
        "2. On-the-Fly 3D Surface Nets Meshing ({} chunks, {tris_per_pass} tris)",
        coords.len()
    );
    println!(
        "   - Full scene : median {:.2} ms (p95 {:.2} ms, min {:.2} ms)",
        sn_stats.median, sn_stats.p95, sn_stats.min
    );
    println!(
        "   - Per chunk  : {per_chunk_ms:.3} ms/chunk  ({mtris_per_sec:.2} M tris/sec, 0 persistent 3D RAM)\n"
    );

    // 3. Sculpting & soil mechanics.
    let sculpt_stats = measure(3, 30, || {
        let mut w = base_world.clone();
        let res = w.apply_sculpt(&CarveSphere {
            center: Vec3::new(18.0, 12.0, 18.0),
            radius: 3.5,
            respect_hardness: false,
        });
        black_box(res);
    });
    let water_table = WaterTableMoisture {
        water_level: 10.5,
        capillary_height: 3.5,
    };
    let mech_stats = measure(2, 15, || {
        let mut w = base_world.clone();
        let mut events = Vec::new();
        let rep = step_mechanics_with_moisture(
            &mut w,
            &coords,
            SlumpConfig {
                iterations: 6,
                ..SlumpConfig::default()
            },
            CollapseConfig::default(),
            &water_table,
            &mut events,
        );
        black_box(rep);
    });
    println!("3. Sculpting & Geotechnical Soil Mechanics (64x64 world)");
    println!(
        "   - CarveSphere (r=3.5m) : median {:.3} ms (p95 {:.3} ms)",
        sculpt_stats.median, sculpt_stats.p95
    );
    println!(
        "   - Soil mechanics step  : median {:.3} ms (p95 {:.3} ms)\n",
        mech_stats.median, mech_stats.p95
    );

    // 4. Hydrology & 3D volumetric water meshing.
    let mut water = WaterField::from_world_chunks(&base_world);
    water.set_aquifer_level(10.5);
    let wcfg = WaterSimConfig::hydrological();
    for _ in 0..30 {
        water.add_spring(&base_world, 21.0, 21.5, 2.5, 2.0, 0.08);
        let _ = water.step(&base_world, 0.08, wcfg);
    }
    let water_step_stats = measure(5, 40, || {
        let rep = water.step(&base_world, 0.08, wcfg);
        black_box(rep);
    });
    let mut water_tris = 0_usize;
    let water_mesh_stats = measure(3, 20, || {
        let wm = water.extract_mesh(0.025);
        water_tris = wm.triangle_count();
        black_box(wm);
    });
    println!("4. Coupled Hydrology & 3D Volumetric Water Mesh (64x64 grid)");
    println!(
        "   - WaterField::step (pipes + aquifer + caves) : median {:.3} ms (p95 {:.3} ms)",
        water_step_stats.median, water_step_stats.p95
    );
    println!(
        "   - WaterField::extract_mesh ({water_tris} tris)      : median {:.3} ms (p95 {:.3} ms)\n",
        water_mesh_stats.median, water_mesh_stats.p95
    );

    // 5. Hydraulic, droplet & coupled erosion.
    let mut erosion_world = base_world.clone();
    let mut erosion = HydraulicErosionField::aligned_to(&water);
    let ecfg = HydraulicErosionConfig::default();
    let flux_erosion_stats = measure(3, 30, || {
        let rep = erosion.step(&mut erosion_world, &water, 0.08, ecfg);
        black_box(rep);
    });
    let droplet_stats = measure(2, 15, || {
        let mut w = base_world.clone();
        let rep = erode_droplets_with_moisture(
            &mut w,
            9.5,
            9.5,
            8.0,
            1_000,
            DropletErosionConfig::default(),
            Some(&water_table),
        );
        black_box(rep);
    });
    let coupled_stats = measure(2, 15, || {
        let mut w = base_world.clone();
        let mut ef = HydraulicErosionField::aligned_to(&water);
        let rep = step_coupled_erosion_and_mechanics(
            &mut w,
            &water,
            &mut ef,
            0.08,
            CoupledErosionConfig::default(),
        );
        black_box(rep);
    });
    println!("5. Hydraulic & Thermal Erosion Engine (64x64 world)");
    println!(
        "   - HydraulicErosionField::step (64x64)   : median {:.3} ms (p95 {:.3} ms)",
        flux_erosion_stats.median, flux_erosion_stats.p95
    );
    println!(
        "   - erode_droplets (1,000 droplets)       : median {:.3} ms (p95 {:.3} ms)",
        droplet_stats.median, droplet_stats.p95
    );
    println!(
        "   - step_coupled_erosion_and_mechanics    : median {:.3} ms (p95 {:.3} ms)",
        coupled_stats.median, coupled_stats.p95
    );
}
