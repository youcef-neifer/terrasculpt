//! Visual showcase & exporter for `terrasculpt-core`.
//!
//! Builds a 64x64 (0.5 m cell size, 32m x 32m) multi-strata terrain scene
//! (mountain, terraced quarry pit, slumped sand dune, underground cavern,
//! sloped mine tunnel, and undercut NE overhang collapse), extracts the
//! surface mesh, and exports:
//! - `terrasculpt_showcase.obj` + `terrasculpt_showcase.mtl` (Wavefront 3D mesh)
//! - `terrasculpt_viewer.html` (self-contained interactive WebGL 3D viewer)
//!
//! Usage:
//!   cargo run --example showcase
//!   cargo run --example showcase -- --out-dir target/showcase

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use terrasculpt_core::{
    CarveCapsule, CarveSphere, ChunkCoord, CollapseConfig, DigBrush, DropletErosionConfig, Falloff,
    MaterialRegistry, MeshBuffer, RaiseBrush, SlumpConfig, TerrainWorld, Vec3, WaterField,
    WaterMeshBuffer, WaterSimConfig, WaterTableMoisture, erode_droplets_with_moisture, fbm_2d,
    presets, step_mechanics_with_moisture,
};

struct MaterialStyle {
    name: &'static str,
    rgb: [f32; 3],
    hex: &'static str,
}

const STYLES: [MaterialStyle; 6] = [
    MaterialStyle {
        name: "topsoil",
        rgb: [0.34, 0.56, 0.25],
        hex: "#578f40",
    },
    MaterialStyle {
        name: "sand",
        rgb: [0.85, 0.76, 0.52],
        hex: "#d9c285",
    },
    MaterialStyle {
        name: "clay",
        rgb: [0.68, 0.42, 0.28],
        hex: "#ad6b47",
    },
    MaterialStyle {
        name: "limestone",
        rgb: [0.73, 0.71, 0.64],
        hex: "#bab5a3",
    },
    MaterialStyle {
        name: "granite",
        rgb: [0.43, 0.45, 0.49],
        hex: "#6e737d",
    },
    MaterialStyle {
        name: "bedrock",
        rgb: [0.18, 0.19, 0.22],
        hex: "#2e3038",
    },
];

fn main() {
    let out_dir = parse_out_dir();
    fs::create_dir_all(&out_dir).expect("failed to create output directory");

    let (world, stats) = build_showcase_world();
    let mesh = extract_all_chunks(&world);
    let (water_field, water_mesh) = simulate_showcase_water(&world, stats.water_level);

    let obj_path = out_dir.join("terrasculpt_showcase.obj");
    let mtl_path = out_dir.join("terrasculpt_showcase.mtl");
    let html_path = out_dir.join("terrasculpt_viewer.html");

    write_mtl(&mtl_path);
    write_obj(&obj_path, "terrasculpt_showcase.mtl", &mesh);
    write_html_viewer(&html_path, &mesh, &water_field, &water_mesh, &stats);

    println!("TerraSculpt showcase exported to {}:", out_dir.display());
    println!(
        "  - {} ({} vertices, {} triangles; {} water triangles)",
        obj_path.display(),
        mesh.vertices.len(),
        mesh.triangle_count(),
        water_mesh.triangle_count(),
    );
    println!("  - {}", mtl_path.display());
    println!("  - {}", html_path.display());
}

fn parse_out_dir() -> PathBuf {
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--out-dir"
            && let Some(dir) = args.next()
        {
            return PathBuf::from(dir);
        }
    }
    PathBuf::from("target/showcase")
}

struct ShowcaseStats {
    chunks: usize,
    excavated_volume: f32,
    slumped_volume: f32,
    collapsed_intervals: usize,
    collapsed_volume: f32,
    water_level: f32,
}

#[allow(clippy::cast_precision_loss)]
fn populate_base_strata(world: &mut TerrainWorld) {
    // Base 64x64 (4x4 chunks at 0.5 m cell size = 32m x 32m) geological strata.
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
}

#[allow(clippy::too_many_lines)]
fn build_showcase_world() -> (TerrainWorld, ShowcaseStats) {
    let mut world = TerrainWorld::new(0.5, MaterialRegistry::with_earth_presets());
    populate_base_strata(&mut world);

    // 2. Raise a rocky mountain peak in the NW quadrant and top it with granite/topsoil.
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

    // 3. Dig a deep terraced quarry pit in the SE quadrant exposing all strata.
    let dig1 = world.apply_sculpt(&DigBrush {
        center_x: 23.5,
        center_z: 22.5,
        radius: 6.5,
        depth: 10.0,
        falloff: Falloff::Smooth,
        respect_hardness: true,
    });
    let dig2 = world.apply_sculpt(&DigBrush {
        center_x: 23.5,
        center_z: 22.5,
        radius: 3.5,
        depth: 14.0,
        falloff: Falloff::Linear,
        respect_hardness: true,
    });

    // 4. Carve an underground cavern beneath the mountain + sloped mine tunnel from the surface.
    let cave = world.apply_sculpt(&CarveSphere {
        center: Vec3::new(11.5, 9.5, 11.5),
        radius: 4.2,
        respect_hardness: true,
    });
    let tunnel = world.apply_sculpt(&CarveCapsule {
        start: Vec3::new(19.5, 17.0, 12.5),
        end: Vec3::new(11.5, 9.5, 11.5),
        radius: 2.1,
        respect_hardness: true,
    });

    // 5. Build a steep sand dune in the SW quadrant so slumping visibly relaxes it.
    let _ = world.apply_sculpt(&RaiseBrush {
        center_x: 9.5,
        center_z: 24.5,
        radius: 4.5,
        strength: 7.5,
        material: presets::SAND,
        falloff: Falloff::Linear,
    });

    // 5b. Build a sand-capped bluff in the NE quadrant and undercut its base near
    // the water table so overhang collapse settles into a natural talus rubble cone.
    let _ = world.apply_sculpt(&RaiseBrush {
        center_x: 25.5,
        center_z: 6.5,
        radius: 3.8,
        strength: 2.8,
        material: presets::SAND,
        falloff: Falloff::Smooth,
    });
    let undercut = world.apply_sculpt(&CarveSphere {
        center: Vec3::new(25.5, 11.2, 6.5),
        radius: 4.2,
        respect_hardness: false,
    });

    // 6. Run localized moisture-aware soil mechanics across all dirty chunks.
    let water_table = WaterTableMoisture {
        water_level: 10.5,
        capillary_height: 3.5,
    };
    let dirty = world.take_dirty_chunks();
    let mut events = Vec::new();
    let report = step_mechanics_with_moisture(
        &mut world,
        &dirty,
        SlumpConfig {
            iterations: 12,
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

    // 7. Carve natural alpine gullies and weathered alluvial aprons on the NW mountain peak.
    let _ = erode_droplets_with_moisture(
        &mut world,
        9.5,
        9.5,
        8.0,
        900,
        DropletErosionConfig {
            erode_speed: 0.38,
            deposit_speed: 0.32,
            erode_radius: 1,
            seed: 0x7E57_2027,
            ..DropletErosionConfig::default()
        },
        Some(&water_table),
    );

    let stats = ShowcaseStats {
        chunks: world.chunk_count(),
        excavated_volume: dig1.total_excavated_volume()
            + dig2.total_excavated_volume()
            + cave.total_excavated_volume()
            + tunnel.total_excavated_volume()
            + undercut.total_excavated_volume(),
        slumped_volume: report.slumped_volume,
        collapsed_intervals: report.collapsed_intervals,
        collapsed_volume: report.collapsed_volume,
        water_level: water_table.water_level,
    };

    (world, stats)
}

fn extract_all_chunks(world: &TerrainWorld) -> MeshBuffer {
    let mut combined = MeshBuffer::new();
    let mut coords: Vec<ChunkCoord> = world.chunks().map(|(c, _)| c).collect();
    coords.sort_unstable();

    let mut scratch = terrasculpt_core::ChunkSdfGrid::new();
    let sdf_config = terrasculpt_core::SdfConfig::default();
    for coord in coords {
        terrasculpt_core::extract_chunk_surface_nets_with_scratch(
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

fn write_mtl(path: &Path) {
    let mut out = String::from("# TerraSculpt Material Library\n");
    for style in &STYLES {
        let [r, g, b] = style.rgb;
        let _ = writeln!(out, "\nnewmtl {}", style.name);
        let _ = writeln!(out, "Kd {r:.4} {g:.4} {b:.4}");
        let _ = writeln!(out, "Ka {:.4} {:.4} {:.4}", r * 0.2, g * 0.2, b * 0.2);
        let _ = writeln!(out, "Ks 0.0500 0.0500 0.0500");
        let _ = writeln!(out, "Ns 16.0");
    }
    fs::write(path, out).expect("failed to write MTL file");
}

fn write_obj(path: &Path, mtl_filename: &str, mesh: &MeshBuffer) {
    let mut out = String::with_capacity(mesh.vertices.len() * 48);
    let _ = writeln!(out, "# TerraSculpt Showcase Mesh");
    let _ = writeln!(out, "mtllib {mtl_filename}");

    for v in &mesh.vertices {
        let _ = writeln!(
            out,
            "v {:.4} {:.4} {:.4}",
            v.position[0], v.position[1], v.position[2]
        );
    }
    for v in &mesh.vertices {
        let _ = writeln!(
            out,
            "vn {:.4} {:.4} {:.4}",
            v.normal[0], v.normal[1], v.normal[2]
        );
    }

    let mut current_mat: Option<u16> = None;
    for &tri in mesh.indices.as_chunks::<3>().0 {
        let mat_id = mesh.vertices[tri[0] as usize].material.raw();
        if current_mat != Some(mat_id) {
            let name = STYLES
                .get(usize::from(mat_id))
                .map_or("granite", |s| s.name);
            let _ = writeln!(out, "usemtl {name}");
            current_mat = Some(mat_id);
        }
        let a = tri[0] + 1;
        let b = tri[1] + 1;
        let c = tri[2] + 1;
        let _ = writeln!(out, "f {a}//{a} {b}//{b} {c}//{c}");
    }

    fs::write(path, out).expect("failed to write OBJ file");
}

fn simulate_showcase_water(
    world: &TerrainWorld,
    water_level: f32,
) -> (WaterField, WaterMeshBuffer) {
    let mut water = WaterField::from_world_chunks(world);
    water.set_aquifer_level(water_level);
    let cfg = WaterSimConfig {
        infiltration_rate: 0.03,
        spring_emergence_rate: 4.5,
        aquifer_porosity: 0.65,
        ..WaterSimConfig::hydrological()
    };
    for step in 0..140 {
        if step < 110 {
            water.add_spring(world, 21.0, 21.5, 2.5, 2.8, 0.08);
        }
        let _ = water.step(world, 0.08, cfg);
    }
    let mesh = water.extract_mesh(0.025);
    (water, mesh)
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

#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn write_html_viewer(
    path: &Path,
    mesh: &MeshBuffer,
    water_field: &WaterField,
    water_mesh: &WaterMeshBuffer,
    stats: &ShowcaseStats,
) {
    // Pack flat vertex attributes: [x, y, z, nx, ny, nz, r, g, b] per vertex.
    let mut vdata = String::with_capacity(mesh.vertices.len() * 42);
    for (i, v) in mesh.vertices.iter().enumerate() {
        if i > 0 {
            vdata.push(',');
        }
        let p_rgb = STYLES
            .get(usize::from(v.material.raw()))
            .map_or([0.5, 0.5, 0.5], |s| s.rgb);
        let s_rgb = STYLES
            .get(usize::from(v.blend_material.raw()))
            .map_or(p_rgb, |s| s.rgb);
        let w = v.blend_weight;
        let tint = 0.94 + fbm_2d(v.position[0] * 0.35, v.position[2] * 0.35, 0x1A2B_3C4D, 3) * 0.12;
        let rgb = [
            ((p_rgb[0] * (1.0 - w) + s_rgb[0] * w) * tint).clamp(0.0, 1.0),
            ((p_rgb[1] * (1.0 - w) + s_rgb[1] * w) * tint).clamp(0.0, 1.0),
            ((p_rgb[2] * (1.0 - w) + s_rgb[2] * w) * tint).clamp(0.0, 1.0),
        ];
        let _ = write!(
            vdata,
            "{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{:.3},{:.3},{:.3}",
            v.position[0],
            v.position[1],
            v.position[2],
            v.normal[0],
            v.normal[1],
            v.normal[2],
            rgb[0],
            rgb[1],
            rgb[2]
        );
    }

    let mut idata = String::with_capacity(mesh.indices.len() * 6);
    for (i, &idx) in mesh.indices.iter().enumerate() {
        if i > 0 {
            idata.push(',');
        }
        let _ = write!(idata, "{idx}");
    }

    let mut wvdata = String::with_capacity(water_mesh.vertices.len() * 42);
    for (i, v) in water_mesh.vertices.iter().enumerate() {
        if i > 0 {
            wvdata.push(',');
        }
        let rgb = water_vertex_rgb(v.depth, v.velocity);
        let _ = write!(
            wvdata,
            "{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{:.3},{:.3},{:.3}",
            v.position[0],
            v.position[1],
            v.position[2],
            v.normal[0],
            v.normal[1],
            v.normal[2],
            rgb[0],
            rgb[1],
            rgb[2]
        );
    }

    let mut widata = String::with_capacity(water_mesh.indices.len() * 6);
    for (i, &idx) in water_mesh.indices.iter().enumerate() {
        if i > 0 {
            widata.push(',');
        }
        let _ = write!(widata, "{idx}");
    }

    // Compact wet column spans [cx, cz, y_bot, y_top] for live cutaway cross-section volume caps.
    let mut wspans = String::new();
    let (ox, oz) = water_field.origin();
    let (w_cols, l_cols) = water_field.dims();
    for lz in 0..l_cols {
        let cz = oz + lz as i32;
        for lx in 0..w_cols {
            let cx = ox + lx as i32;
            let spans = [
                water_field
                    .water_surface_y(cx, cz)
                    .map(|top| (top - water_field.depth_at(cx, cz), top)),
                water_field
                    .cave_water_surface_y(cx, cz)
                    .map(|top| (top - water_field.cave_depth_at(cx, cz), top)),
            ];
            for (y_bot, y_top) in spans.into_iter().flatten() {
                if y_top - y_bot >= 0.05 {
                    if !wspans.is_empty() {
                        wspans.push(',');
                    }
                    let _ = write!(wspans, "{cx},{cz},{y_bot:.3},{y_top:.3}");
                }
            }
        }
    }

    let mut legend_html = String::new();
    for style in &STYLES {
        let _ = write!(
            legend_html,
            r#"<div class="swatch"><span style="background:{}"></span>{}</div>"#,
            style.hex, style.name
        );
    }

    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover" />
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%23141922'/><path d='M4 24L13 10l6 8 4-5 5 11z' fill='%2356b6c2'/></svg>" />
<title>TerraSculpt — Interactive 3D Showcase</title>
<style>
  :root {{
    --bg: #0f131a;
    --panel: rgba(20, 25, 34, 0.90);
    --border: rgba(255, 255, 255, 0.14);
    --text: #e8edf5;
    --muted: #9aa6b8;
    --accent: #56b6c2;
  }}
  * {{ box-sizing: border-box; -webkit-tap-highlight-color: transparent; }}
  html, body {{
    margin: 0; width: 100%; height: 100%; height: 100dvh; overflow: hidden;
    overscroll-behavior: none;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  canvas {{
    display: block; width: 100%; height: 100%;
    cursor: grab; touch-action: none; user-select: none;
  }}
  canvas:active {{ cursor: grabbing; }}
  .hud-toggle {{
    position: fixed;
    top: max(12px, env(safe-area-inset-top));
    left: max(12px, env(safe-area-inset-left));
    z-index: 30;
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 999px;
    padding: 8px 13px; font-size: 12px; font-weight: 600;
    cursor: pointer; backdrop-filter: blur(10px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
  }}
  .hud-toggle:hover {{ border-color: var(--accent); }}
  .hud {{
    position: fixed;
    top: max(14px, env(safe-area-inset-top));
    left: max(14px, env(safe-area-inset-left));
    z-index: 20;
    width: 290px;
    max-height: calc(100dvh - 28px - env(safe-area-inset-top) - env(safe-area-inset-bottom));
    overflow-y: auto; -webkit-overflow-scrolling: touch;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 16px; backdrop-filter: blur(10px);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    transition: transform 0.2s ease, opacity 0.2s ease;
  }}
  .hud.collapsed {{
    transform: translateX(-115%);
    opacity: 0;
    pointer-events: none;
  }}
  .hud-header {{
    display: flex; align-items: flex-start; justify-content: space-between; gap: 8px;
  }}
  .hud-close {{
    background: transparent; border: 1px solid var(--border);
    color: var(--muted); border-radius: 6px; padding: 3px 8px;
    font-size: 12px; cursor: pointer; flex-shrink: 0;
  }}
  .hud-close:hover {{ color: var(--text); border-color: var(--accent); }}
  h1 {{ margin: 0 0 4px; font-size: 16px; letter-spacing: 0.02em; }}
  .sub {{ font-size: 12px; color: var(--muted); margin-bottom: 12px; }}
  .stats {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px;
    font-size: 11px; margin-bottom: 12px;
    padding: 8px; border-radius: 8px; background: rgba(255,255,255,0.04);
  }}
  .stats b {{ color: var(--accent); display: block; font-size: 13px; }}
  .section-title {{
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted); margin: 10px 0 6px;
  }}
  .presets {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  button {{
    background: rgba(255,255,255,0.07); color: var(--text);
    border: 1px solid var(--border); border-radius: 7px;
    padding: 7px 8px; font-size: 12px; cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }}
  button:hover {{ background: rgba(86,182,194,0.22); border-color: var(--accent); }}
  .slider-row {{ display: flex; align-items: center; gap: 8px; font-size: 12px; margin: 6px 0; }}
  .slider-row label {{ width: 52px; color: var(--muted); }}
  .slider-row input {{ flex: 1; accent-color: var(--accent); min-height: 28px; }}
  .slider-row span {{ width: 32px; text-align: right; font-variant-numeric: tabular-nums; }}
  .toggle-row {{
    display: flex; align-items: center; gap: 8px; font-size: 12px;
    color: var(--text); margin: 8px 0 4px; cursor: pointer; user-select: none;
  }}
  .toggle-row input {{ accent-color: var(--accent); margin: 0; width: 16px; height: 16px; }}
  .legend {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 5px 10px;
    margin-top: 8px; font-size: 12px; text-transform: capitalize;
  }}
  .swatch {{ display: flex; align-items: center; gap: 6px; }}
  .swatch span {{
    width: 11px; height: 11px; border-radius: 3px;
    border: 1px solid rgba(255,255,255,0.25); display: inline-block;
  }}
  .hint {{
    position: fixed;
    bottom: max(12px, env(safe-area-inset-bottom));
    left: 50%; transform: translateX(-50%);
    max-width: calc(100vw - 24px);
    text-align: center;
    background: var(--panel); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 999px; font-size: 12px; color: var(--muted);
    pointer-events: none;
  }}
  .mobile-presets {{
    display: none;
    position: fixed;
    bottom: max(12px, env(safe-area-inset-bottom));
    left: 10px; right: 10px;
    z-index: 15;
    gap: 6px; overflow-x: auto; padding: 6px;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; backdrop-filter: blur(10px);
    -webkit-overflow-scrolling: touch;
  }}
  .mobile-presets button {{ flex: 0 0 auto; padding: 8px 12px; font-size: 12px; }}
  @media (max-width: 768px) {{
    .hud {{
      width: min(320px, calc(100vw - 24px));
      max-height: calc(100dvh - 80px - env(safe-area-inset-top) - env(safe-area-inset-bottom));
    }}
    button {{ min-height: 36px; }}
    .hint {{ display: none; }}
    .mobile-presets {{ display: flex; }}
  }}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<button id="hudToggle" class="hud-toggle" aria-expanded="true" aria-controls="hudPanel">&#9776; Controls</button>
<div id="hudPanel" class="hud">
  <div class="hud-header">
    <div>
      <h1>TerraSculpt Showcase</h1>
      <div class="sub">Real 2.5D Layered Interval Mesh (64&times;64 columns @ 0.5 m)</div>
    </div>
    <button id="hudClose" class="hud-close" title="Hide panel" aria-label="Hide controls">&times;</button>
  </div>
  <div class="stats">
    <div><b>{verts}</b>Vertices</div>
    <div><b>{tris}</b>Triangles</div>
    <div><b>{chunks}</b>Chunks</div>
    <div><b>{excavated:.0} m&sup3;</b>Excavated</div>
    <div><b>{slumped:.1} m&sup3;</b>Sand Slumped</div>
    <div><b>{collapsed}</b>Collapsed Spans</div>
    <div><b>{collapsed_vol:.1} m&sup3;</b>Collapsed Rubble</div>
    <div><b>y = {water_level:.1} m</b>Water Table</div>
  </div>

  <div class="section-title">Camera Views</div>
  <div class="presets">
    <button onclick="setView('overview')">Overview</button>
    <button onclick="setView('cave')">Cave Slice</button>
    <button onclick="setView('quarry')">Strata Quarry</button>
    <button onclick="setView('sand')">Mountain &amp; Sand</button>
    <button onclick="setView('talus')">Talus Collapse</button>
  </div>

  <div class="section-title">Cross-Section Cutaway</div>
  <div class="slider-row">
    <label for="clipX">X Slice</label>
    <input id="clipX" type="range" min="1" max="33" step="0.5" value="33" />
    <span id="clipXVal">33</span>
  </div>
  <div class="slider-row">
    <label for="clipZ">Z Slice</label>
    <input id="clipZ" type="range" min="1" max="33" step="0.5" value="33" />
    <span id="clipZVal">33</span>
  </div>
  <label class="toggle-row">
    <input id="showWater" type="checkbox" checked />
    Show Water Table (y = {water_level:.1} m)
  </label>
  <label class="toggle-row">
    <input id="showDetail" type="checkbox" checked />
    Triplanar Detail &amp; AO
  </label>

  <div class="section-title">Materials</div>
  <div class="legend">{legend_html}</div>
</div>
<div class="mobile-presets" aria-label="Quick camera views">
  <button onclick="setView('overview')">Overview</button>
  <button onclick="setView('cave')">Cave Slice</button>
  <button onclick="setView('quarry')">Quarry</button>
  <button onclick="setView('sand')">Mountain</button>
  <button onclick="setView('talus')">Talus</button>
</div>
<div class="hint">Drag to orbit &bull; Scroll or pinch to zoom &bull; Use X/Z Slice sliders to inspect the underground cave &amp; tunnel</div>

<script>
const VDATA = new Float32Array([{vdata}]);
const IDATA = new Uint32Array([{idata}]);

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
if (!gl) {{
  document.body.innerHTML = '<p style="padding:24px">WebGL is required to view this 3D showcase.</p>';
  throw new Error('WebGL unavailable');
}}
const isWebGL2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
if (!isWebGL2 && !gl.getExtension('OES_element_index_uint')) {{
  throw new Error('OES_element_index_uint required');
}}

const vsSrc = `
  attribute vec3 aPos;
  attribute vec3 aNorm;
  attribute vec3 aCol;
  uniform mat4 uMVP;
  varying vec3 vPos;
  varying vec3 vNorm;
  varying vec3 vCol;
  void main() {{
    vPos = aPos;
    vNorm = aNorm;
    vCol = aCol;
    gl_Position = uMVP * vec4(aPos, 1.0);
  }}
`;

const fsSrc = `
  precision mediump float;
  uniform float uClipX;
  uniform float uClipZ;
  uniform float uAlpha;
  uniform float uDetail;
  uniform float uWaterY;
  uniform vec3 uEye;
  varying vec3 vPos;
  varying vec3 vNorm;
  varying vec3 vCol;

  float hash21(vec2 p) {{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }}

  float vnoise(vec2 p) {{
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }}

  float fbm(vec2 p) {{
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 3; i++) {{
      v += a * vnoise(p);
      p = p * 2.03 + vec2(17.1, 31.7);
      a *= 0.5;
    }}
    return v;
  }}

  float triplanarFbm(vec3 p, vec3 n) {{
    vec3 w = pow(abs(n), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-4);
    return fbm(p.yz) * w.x + fbm(p.xz) * w.y + fbm(p.xy) * w.z;
  }}

  void main() {{
    if (vPos.x > uClipX - 0.002 || vPos.z > uClipZ - 0.002) discard;
    vec3 baseN = normalize(vNorm);
    vec3 viewDir = normalize(uEye - vPos);
    vec3 sun = normalize(vec3(0.55, 0.82, 0.42));
    vec3 halfVec = normalize(sun + viewDir);

    if (uAlpha < 0.99) {{
      float fresnel = pow(1.0 - abs(dot(baseN, viewDir)), 3.0);
      float ripple = fbm(vPos.xz * 1.9);
      float spec = pow(max(dot(baseN, halfVec), 0.0), 48.0) * 0.65;
      vec3 waterCol = mix(vCol * 0.80, vec3(0.58, 0.86, 0.98), fresnel * 0.62 + ripple * 0.16) + vec3(spec);
      gl_FragColor = vec4(clamp(waterCol, 0.0, 1.0), clamp(uAlpha + fresnel * 0.24, 0.0, 0.86));
      return;
    }}

    vec3 n = baseN;
    vec3 albedo = vCol;
    float ao = 1.0;
    float wet = 0.0;
    if (uDetail > 0.5) {{
      float macro = triplanarFbm(vPos * 0.85, baseN);
      float micro = triplanarFbm(vPos * 3.4, baseN);
      float eps = 0.08;
      float gx = (triplanarFbm((vPos + vec3(eps, 0.0, 0.0)) * 2.2, baseN) - macro) / eps;
      float gy = (triplanarFbm((vPos + vec3(0.0, eps, 0.0)) * 2.2, baseN) - macro) / eps;
      float gz = (triplanarFbm((vPos + vec3(0.0, 0.0, eps)) * 2.2, baseN) - macro) / eps;
      vec3 grad = vec3(gx, gy, gz);
      grad -= baseN * dot(grad, baseN);
      float steep = 1.0 - abs(baseN.y);
      n = normalize(baseN - grad * (0.04 + 0.05 * steep));

      float strata = 0.5 + 0.5 * sin(vPos.y * 4.8 + macro * 2.6);
      float grain = 0.86 + 0.22 * macro + 0.10 * (micro - 0.5);
      grain *= mix(1.0, 0.88 + 0.22 * strata, steep * 0.85);
      albedo *= grain;
      // Dampen earth/rock near and below the groundwater table.
      wet = 1.0 - smoothstep(uWaterY - 0.4, uWaterY + 1.1, vPos.y);
      albedo *= mix(1.0, 0.82, wet);
      // Cavity & underside ambient occlusion.
      float hemi = 0.5 + 0.5 * n.y;
      ao = mix(0.76, 1.0, clamp(0.25 + hemi * 0.75, 0.0, 1.0)) * (0.92 + 0.14 * macro);
    }}

    float diff = max(dot(n, sun), 0.0);
    float hemi = 0.5 + 0.5 * n.y;
    float shininess = mix(14.0, 38.0, wet);
    float spec = pow(max(dot(n, halfVec), 0.0), shininess) * mix(0.05, 0.22, wet) * uDetail;

    // Warm sun + cool sky bounce + soft underside fill so cave vaults and cliffs remain legible.
    vec3 ambient = mix(vec3(0.26, 0.24, 0.22), vec3(0.34, 0.39, 0.46), hemi);
    float fill = max(dot(n, normalize(vec3(-0.45, -0.55, -0.45))), 0.0) * 0.24;
    float rim = pow(1.0 - max(dot(n, viewDir), 0.0), 4.0) * max(n.y, 0.0) * 0.10 * uDetail;
    vec3 sunCol = vec3(1.0, 0.96, 0.88);
    vec3 color = albedo * (ambient * ao + sunCol * diff * 0.82 + fill) + sunCol * spec + vec3(0.45, 0.58, 0.72) * rim;
    float shade = clamp(0.78 + vPos.y * 0.011, 0.76, 1.12);
    gl_FragColor = vec4(clamp(color * shade, 0.0, 1.0), uAlpha);
  }}
`;

function compile(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
gl.linkProgram(prog);
gl.useProgram(prog);

const vbo = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
gl.bufferData(gl.ARRAY_BUFFER, VDATA, gl.STATIC_DRAW);

const ibo = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, IDATA, gl.STATIC_DRAW);

const WATER_Y = {water_level};
const WVDATA = new Float32Array([{wvdata}]);
const WIDATA = new Uint32Array([{widata}]);
const WSPANS = [{wspans}];
const waterVbo = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, waterVbo);
gl.bufferData(gl.ARRAY_BUFFER, WVDATA, gl.STATIC_DRAW);
const waterIbo = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, waterIbo);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, WIDATA, gl.STATIC_DRAW);
const waterCapVbo = gl.createBuffer();

const stride = 9 * 4;
const aPos = gl.getAttribLocation(prog, 'aPos');
const aNorm = gl.getAttribLocation(prog, 'aNorm');
const aCol = gl.getAttribLocation(prog, 'aCol');
gl.enableVertexAttribArray(aPos);
gl.enableVertexAttribArray(aNorm);
gl.enableVertexAttribArray(aCol);
function bindAttribs(buf) {{
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, stride, 0);
  gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, stride, 12);
  gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, stride, 24);
}}

const uMVP = gl.getUniformLocation(prog, 'uMVP');
const uClipX = gl.getUniformLocation(prog, 'uClipX');
const uClipZ = gl.getUniformLocation(prog, 'uClipZ');
const uAlpha = gl.getUniformLocation(prog, 'uAlpha');
const uDetail = gl.getUniformLocation(prog, 'uDetail');
const uWaterY = gl.getUniformLocation(prog, 'uWaterY');
const uEye = gl.getUniformLocation(prog, 'uEye');

let yaw = 0.78, pitch = 0.50, dist = 56.0;
let target = [16, 13, 16];
const clipXEl = document.getElementById('clipX');
const clipZEl = document.getElementById('clipZ');
const clipXVal = document.getElementById('clipXVal');
const clipZVal = document.getElementById('clipZVal');
const showWaterEl = document.getElementById('showWater');
const showDetailEl = document.getElementById('showDetail');

clipXEl.addEventListener('input', () => {{ clipXVal.textContent = clipXEl.value; draw(); }});
clipZEl.addEventListener('input', () => {{ clipZVal.textContent = clipZEl.value; draw(); }});
showWaterEl.addEventListener('change', () => {{ draw(); }});
showDetailEl.addEventListener('change', () => {{ draw(); }});

window.setView = function(name) {{
  if (name === 'overview') {{
    yaw = 0.78; pitch = 0.50; dist = 56; target = [16, 13, 16];
    clipXEl.value = 33; clipZEl.value = 33;
  }} else if (name === 'cave') {{
    yaw = 0.35; pitch = 0.26; dist = 38; target = [14, 12, 12];
    clipXEl.value = 33; clipZEl.value = 12.5;
  }} else if (name === 'quarry') {{
    yaw = 2.35; pitch = 0.62; dist = 28; target = [23, 11, 22];
    clipXEl.value = 33; clipZEl.value = 33;
  }} else if (name === 'sand') {{
    yaw = -0.75; pitch = 0.48; dist = 38; target = [10, 14, 17];
    clipXEl.value = 33; clipZEl.value = 33;
  }} else if (name === 'talus') {{
    yaw = 2.45; pitch = 0.48; dist = 28; target = [25, 13, 7];
    clipXEl.value = 33; clipZEl.value = 33;
  }}
  clipXVal.textContent = clipXEl.value;
  clipZVal.textContent = clipZEl.value;
  draw();
}};

const hudPanel = document.getElementById('hudPanel');
const hudToggle = document.getElementById('hudToggle');
const hudClose = document.getElementById('hudClose');
function setHudOpen(open) {{
  hudPanel.classList.toggle('collapsed', !open);
  hudToggle.style.display = open ? 'none' : 'inline-flex';
  hudToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
}}
hudToggle.addEventListener('click', () => setHudOpen(true));
hudClose.addEventListener('click', () => setHudOpen(false));
setHudOpen(window.innerWidth > 768);

const activePointers = new Map();
let prevPinchDist = null;
function pointerDistance() {{
  const pts = Array.from(activePointers.values());
  if (pts.length < 2) return null;
  return Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
}}
canvas.addEventListener('pointerdown', e => {{
  canvas.setPointerCapture(e.pointerId);
  activePointers.set(e.pointerId, {{ x: e.clientX, y: e.clientY }});
  prevPinchDist = pointerDistance();
}});
function endPointer(e) {{
  activePointers.delete(e.pointerId);
  prevPinchDist = pointerDistance();
}}
canvas.addEventListener('pointerup', endPointer);
canvas.addEventListener('pointercancel', endPointer);
canvas.addEventListener('pointermove', e => {{
  const prev = activePointers.get(e.pointerId);
  if (!prev) return;
  const dx = e.clientX - prev.x;
  const dy = e.clientY - prev.y;
  activePointers.set(e.pointerId, {{ x: e.clientX, y: e.clientY }});
  if (activePointers.size === 1) {{
    yaw -= dx * 0.008;
    pitch = Math.max(-1.2, Math.min(1.45, pitch + dy * 0.008));
    draw();
  }} else if (activePointers.size >= 2) {{
    const nextDist = pointerDistance();
    if (prevPinchDist && nextDist && nextDist > 1) {{
      dist = Math.max(10, Math.min(110, dist * (prevPinchDist / nextDist)));
      draw();
    }}
    prevPinchDist = nextDist;
  }}
}});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  dist = Math.max(10, Math.min(110, dist * (1 + e.deltaY * 0.0012)));
  draw();
}}, {{ passive: false }});

function perspective(fov, aspect, near, far) {{
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return [
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0
  ];
}}

function lookAt(eye, ctr, up) {{
  const zx = eye[0]-ctr[0], zy = eye[1]-ctr[1], zz = eye[2]-ctr[2];
  let zl = Math.hypot(zx, zy, zz);
  const z0 = zx/zl, z1 = zy/zl, z2 = zz/zl;
  let xx = up[1]*z2 - up[2]*z1, xy = up[2]*z0 - up[0]*z2, xz = up[0]*z1 - up[1]*z0;
  let xl = Math.hypot(xx, xy, xz);
  const x0 = xx/xl, x1 = xy/xl, x2 = xz/xl;
  const y0 = z1*x2 - z2*x1, y1 = z2*x0 - z0*x2, y2 = z0*x1 - z1*x0;
  return [
    x0, y0, z0, 0,
    x1, y1, z1, 0,
    x2, y2, z2, 0,
    -(x0*eye[0]+x1*eye[1]+x2*eye[2]),
    -(y0*eye[0]+y1*eye[1]+y2*eye[2]),
    -(z0*eye[0]+z1*eye[1]+z2*eye[2]),
    1
  ];
}}

function mul4(a, b) {{
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {{
    for (let r = 0; r < 4; r++) {{
      out[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    }}
  }}
  return out;
}}

function resize() {{
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(canvas.clientWidth * dpr);
  canvas.height = Math.floor(canvas.clientHeight * dpr);
  gl.viewport(0, 0, canvas.width, canvas.height);
  draw();
}}

function draw() {{
  gl.clearColor(0.06, 0.075, 0.10, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);

  const eye = [
    target[0] + dist * Math.cos(pitch) * Math.sin(yaw),
    target[1] + dist * Math.sin(pitch),
    target[2] + dist * Math.cos(pitch) * Math.cos(yaw),
  ];
  const proj = perspective(Math.PI / 4, canvas.width / Math.max(1, canvas.height), 0.2, 300);
  const view = lookAt(eye, target, [0, 1, 0]);
  const mvp = mul4(proj, view);

  gl.uniformMatrix4fv(uMVP, false, mvp);
  gl.uniform1f(uClipX, parseFloat(clipXEl.value));
  gl.uniform1f(uClipZ, parseFloat(clipZEl.value));
  gl.uniform1f(uDetail, showDetailEl.checked ? 1.0 : 0.0);
  gl.uniform1f(uWaterY, WATER_Y);
  gl.uniform3fv(uEye, eye);

  gl.disable(gl.BLEND);
  gl.depthMask(true);
  gl.uniform1f(uAlpha, 1.0);
  bindAttribs(vbo);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.drawElements(gl.TRIANGLES, IDATA.length, gl.UNSIGNED_INT, 0);

  if (showWaterEl.checked && WIDATA.length > 0) {{
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.uniform1f(uAlpha, 0.62);
    bindAttribs(waterVbo);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, waterIbo);
    gl.drawElements(gl.TRIANGLES, WIDATA.length, gl.UNSIGNED_INT, 0);

    const cxLim = parseFloat(clipXEl.value);
    const czLim = parseFloat(clipZEl.value);
    if (czLim < 32.0 || cxLim < 32.0) {{
      const cap = [];
      const cs = 0.5;
      const czIdx = Math.floor((czLim - 0.01) / cs);
      const cxIdx = Math.floor((cxLim - 0.01) / cs);
      for (let i = 0; i < WSPANS.length; i += 4) {{
        const cx = WSPANS[i], cz = WSPANS[i+1], yb = WSPANS[i+2], yt = WSPANS[i+3];
        if (czLim < 32.0 && cz === czIdx && cx * cs < cxLim) {{
          const x0 = cx * cs, x1 = x0 + cs, zc = czLim - 0.01;
          cap.push(
            x0, yb, zc, 0, 0, 1, 0.05, 0.42, 0.78,
            x1, yb, zc, 0, 0, 1, 0.05, 0.42, 0.78,
            x1, yt, zc, 0, 0, 1, 0.18, 0.74, 0.92,
            x0, yb, zc, 0, 0, 1, 0.05, 0.42, 0.78,
            x1, yt, zc, 0, 0, 1, 0.18, 0.74, 0.92,
            x0, yt, zc, 0, 0, 1, 0.18, 0.74, 0.92,
          );
        }}
        if (cxLim < 32.0 && cx === cxIdx && cz * cs < czLim) {{
          const z0 = cz * cs, z1 = z0 + cs, xc = cxLim - 0.01;
          cap.push(
            xc, yb, z0, 1, 0, 0, 0.05, 0.42, 0.78,
            xc, yb, z1, 1, 0, 0, 0.05, 0.42, 0.78,
            xc, yt, z1, 1, 0, 0, 0.18, 0.74, 0.92,
            xc, yb, z0, 1, 0, 0, 0.05, 0.42, 0.78,
            xc, yt, z1, 1, 0, 0, 0.18, 0.74, 0.92,
            xc, yt, z0, 1, 0, 0, 0.18, 0.74, 0.92,
          );
        }}
      }}
      if (cap.length > 0) {{
        gl.uniform1f(uAlpha, 0.78);
        gl.bindBuffer(gl.ARRAY_BUFFER, waterCapVbo);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cap), gl.DYNAMIC_DRAW);
        bindAttribs(waterCapVbo);
        gl.drawArrays(gl.TRIANGLES, 0, cap.length / 9);
      }}
    }}

    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }}
}}

window.addEventListener('resize', resize);
resize();
</script>
</body>
</html>
"#,
        verts = mesh.vertices.len(),
        tris = mesh.triangle_count(),
        chunks = stats.chunks,
        excavated = stats.excavated_volume,
        slumped = stats.slumped_volume,
        collapsed = stats.collapsed_intervals,
        collapsed_vol = stats.collapsed_volume,
        water_level = stats.water_level,
        legend_html = legend_html,
        vdata = vdata,
        idata = idata,
        wvdata = wvdata,
        widata = widata,
        wspans = wspans,
    );

    fs::write(path, html).expect("failed to write HTML viewer");
}
