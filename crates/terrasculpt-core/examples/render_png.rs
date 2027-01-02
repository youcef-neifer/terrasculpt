//! Headless CPU PNG screenshot renderer for the `TerraSculpt` 3D showcase.
//!
//! Renders multi-angle 3D PNG screenshots directly on the CPU with zero browser
//! or external crate dependencies:
//!
//! ```bash
//! cargo run --release -p terrasculpt-core --example render_png -- \
//!     --out-dir target/showcase/screenshots --width 960 --height 540
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;

use terrasculpt_core::material::presets;
use terrasculpt_core::{
    CarveCapsule, CarveSphere, ChunkCoord, CollapseConfig, DigBrush, DropletErosionConfig, Falloff,
    MaterialId, MaterialRegistry, MeshBuffer, RaiseBrush, SlumpConfig, TerrainWorld, Vec3,
    WaterField, WaterMeshBuffer, WaterSimConfig, WaterTableMoisture, erode_droplets_with_moisture,
    step_mechanics_with_moisture,
};

const WATER_LEVEL: f32 = 10.5;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RenderMode {
    Shaded,
    Wireframe,
    Normals,
}

#[derive(Clone, Copy)]
struct CameraPreset {
    name: &'static str,
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: [f32; 3],
    clip_x: f32,
    clip_z: f32,
}

const PRESETS: &[CameraPreset] = &[
    CameraPreset {
        name: "overview",
        yaw: 0.78,
        pitch: 0.50,
        dist: 56.0,
        target: [16.0, 13.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraPreset {
        name: "rear_overview",
        yaw: -2.35,
        pitch: 0.48,
        dist: 56.0,
        target: [16.0, 13.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraPreset {
        name: "cave_slice",
        yaw: 0.35,
        pitch: 0.26,
        dist: 38.0,
        target: [14.0, 12.0, 12.0],
        clip_x: 33.0,
        clip_z: 12.5,
    },
    CameraPreset {
        name: "cavern_closeup",
        yaw: 0.28,
        pitch: 0.16,
        dist: 17.0,
        target: [12.5, 9.8, 10.5],
        clip_x: 33.0,
        clip_z: 12.5,
    },
    CameraPreset {
        name: "strata_quarry",
        yaw: 2.35,
        pitch: 0.62,
        dist: 28.0,
        target: [23.0, 11.0, 22.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraPreset {
        name: "mountain_sand",
        yaw: -0.75,
        pitch: 0.48,
        dist: 38.0,
        target: [10.0, 14.0, 17.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraPreset {
        name: "talus_collapse",
        yaw: 2.45,
        pitch: 0.48,
        dist: 28.0,
        target: [25.0, 13.0, 7.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraPreset {
        name: "talus_closeup",
        yaw: 2.55,
        pitch: 0.72,
        dist: 13.5,
        target: [25.5, 13.5, 6.5],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraPreset {
        name: "cave_portal",
        yaw: 0.95,
        pitch: 0.55,
        dist: 15.0,
        target: [17.0, 14.5, 11.5],
        clip_x: 33.0,
        clip_z: 33.0,
    },
];

#[allow(clippy::too_many_lines)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out_dir = PathBuf::from("target/showcase/screenshots");
    let mut width: usize = 960;
    let mut height: usize = 540;
    let mut preset_filter: Option<String> = None;
    let mut mode = RenderMode::Shaded;
    let mut contact_sheet = false;
    let mut custom = CameraPreset {
        name: "custom",
        yaw: 0.78,
        pitch: 0.50,
        dist: 40.0,
        target: [16.0, 13.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    };

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-dir" => {
                if let Some(val) = args.next() {
                    out_dir = PathBuf::from(val);
                }
            }
            "--width" => {
                if let Some(val) = args.next() {
                    width = val.parse()?;
                }
            }
            "--height" => {
                if let Some(val) = args.next() {
                    height = val.parse()?;
                }
            }
            "--preset" => {
                if let Some(val) = args.next() {
                    preset_filter = Some(val);
                }
            }
            "--mode" => {
                if let Some(val) = args.next() {
                    mode = match val.as_str() {
                        "wireframe" => RenderMode::Wireframe,
                        "normals" => RenderMode::Normals,
                        _ => RenderMode::Shaded,
                    };
                }
            }
            "--contact-sheet" => contact_sheet = true,
            "--yaw" => {
                if let Some(val) = args.next() {
                    custom.yaw = val.parse()?;
                }
            }
            "--pitch" => {
                if let Some(val) = args.next() {
                    custom.pitch = val.parse()?;
                }
            }
            "--dist" => {
                if let Some(val) = args.next() {
                    custom.dist = val.parse()?;
                }
            }
            "--clip-x" => {
                if let Some(val) = args.next() {
                    custom.clip_x = val.parse()?;
                }
            }
            "--clip-z" => {
                if let Some(val) = args.next() {
                    custom.clip_z = val.parse()?;
                }
            }
            "--target" => {
                if let Some(val) = args.next() {
                    let parts: Vec<f32> = val
                        .split(',')
                        .filter_map(|s| s.trim().parse::<f32>().ok())
                        .collect();
                    if parts.len() == 3 {
                        custom.target = [parts[0], parts[1], parts[2]];
                    }
                }
            }
            _ => {}
        }
    }

    fs::create_dir_all(&out_dir)?;
    let world = build_showcase_world();
    let mesh = extract_full_mesh(&world);
    let (water_field, water_mesh) = simulate_showcase_water(&world);

    if preset_filter.as_deref() == Some("custom") {
        let rgb = render_scene(
            &mesh,
            &water_field,
            &water_mesh,
            width,
            height,
            custom,
            mode,
        );
        let png = encode_png_rgb(width, height, &rgb);
        let path = out_dir.join("custom.png");
        fs::write(&path, &png)?;
        println!(
            "Rendered {} ({width}x{height}, {} bytes)",
            path.display(),
            png.len()
        );
        return Ok(());
    }

    if contact_sheet {
        let tile_w = width / 3;
        let tile_h = height / 3;
        let tiles: Vec<Vec<u8>> = PRESETS
            .iter()
            .map(|&p| render_scene(&mesh, &water_field, &water_mesh, tile_w, tile_h, p, mode))
            .collect();
        let (sheet_w, sheet_h, sheet_rgb) = compose_contact_sheet(&tiles, tile_w, tile_h, 3, 3, 3);
        let png = encode_png_rgb(sheet_w, sheet_h, &sheet_rgb);
        let suffix = match mode {
            RenderMode::Shaded => "contact_sheet",
            RenderMode::Wireframe => "contact_sheet_wireframe",
            RenderMode::Normals => "contact_sheet_normals",
        };
        let path = out_dir.join(format!("{suffix}.png"));
        fs::write(&path, &png)?;
        println!(
            "Rendered {} ({sheet_w}x{sheet_h}, {} bytes)",
            path.display(),
            png.len()
        );
    }

    for preset in PRESETS {
        if let Some(ref filter) = preset_filter
            && filter != "all"
            && filter != preset.name
        {
            continue;
        }
        if contact_sheet && preset_filter.is_none() {
            continue;
        }
        let rgb = render_scene(
            &mesh,
            &water_field,
            &water_mesh,
            width,
            height,
            *preset,
            mode,
        );
        let png = encode_png_rgb(width, height, &rgb);
        let path = out_dir.join(format!("{}.png", preset.name));
        fs::write(&path, &png)?;
        println!(
            "Rendered {} ({width}x{height}, {} bytes)",
            path.display(),
            png.len()
        );
    }

    Ok(())
}

fn compose_contact_sheet(
    tiles: &[Vec<u8>],
    tile_w: usize,
    tile_h: usize,
    cols: usize,
    rows: usize,
    gap: usize,
) -> (usize, usize, Vec<u8>) {
    let sheet_w = cols * tile_w + (cols + 1) * gap;
    let sheet_h = rows * tile_h + (rows + 1) * gap;
    let mut out = vec![24_u8; sheet_w * sheet_h * 3];

    for (idx, tile) in tiles.iter().enumerate() {
        let r = idx / cols;
        let c = idx % cols;
        if r >= rows {
            break;
        }
        let ox = gap + c * (tile_w + gap);
        let oy = gap + r * (tile_h + gap);
        for y in 0..tile_h {
            let src_start = y * tile_w * 3;
            let dst_start = ((oy + y) * sheet_w + ox) * 3;
            out[dst_start..dst_start + tile_w * 3]
                .copy_from_slice(&tile[src_start..src_start + tile_w * 3]);
        }
    }

    (sheet_w, sheet_h, out)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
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
    let _ = world.apply_sculpt(&RaiseBrush {
        center_x: 9.5,
        center_z: 9.5,
        radius: 5.0,
        strength: 4.5,
        material: presets::GRANITE,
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
    let _ = world.apply_sculpt(&DigBrush {
        center_x: 23.5,
        center_z: 22.5,
        radius: 3.5,
        depth: 14.0,
        falloff: Falloff::Linear,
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
    let _ = world.apply_sculpt(&RaiseBrush {
        center_x: 9.5,
        center_z: 24.5,
        radius: 4.5,
        strength: 7.5,
        material: presets::SAND,
        falloff: Falloff::Linear,
    });
    let _ = world.apply_sculpt(&RaiseBrush {
        center_x: 25.5,
        center_z: 6.5,
        radius: 3.8,
        strength: 2.8,
        material: presets::SAND,
        falloff: Falloff::Smooth,
    });
    let _ = world.apply_sculpt(&CarveSphere {
        center: Vec3::new(25.5, 11.2, 6.5),
        radius: 4.2,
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
    world
}

fn extract_full_mesh(world: &TerrainWorld) -> MeshBuffer {
    let mut combined = MeshBuffer::new();
    let mut coords: Vec<ChunkCoord> = world.chunks().map(|(c, _)| c).collect();
    coords.sort_unstable();

    let mut scratch = terrasculpt_core::ChunkSdfGrid::new();
    let sdf_config = terrasculpt_core::SdfConfig::default()
        .with_boundary_mode(terrasculpt_core::SdfBoundaryMode::CrispCut);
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

fn material_rgb(id: MaterialId) -> [f32; 3] {
    match id {
        presets::TOPSOIL => [0.34, 0.56, 0.25],
        presets::SAND => [0.85, 0.76, 0.52],
        presets::CLAY => [0.64, 0.36, 0.23],
        presets::LIMESTONE => [0.76, 0.74, 0.68],
        presets::GRANITE => [0.46, 0.48, 0.52],
        presets::BEDROCK => [0.16, 0.17, 0.20],
        _ => [0.62, 0.60, 0.58],
    }
}

fn simulate_showcase_water(world: &TerrainWorld) -> (WaterField, WaterMeshBuffer) {
    let mut water = WaterField::from_world_chunks(world);
    water.set_aquifer_level(WATER_LEVEL);
    // Let subsurface aquifer seepage fill the deep underground cavern up to ~y = 10.2 m
    // while a strong mountain spring fills the excavated quarry basin (~2.5 m deep).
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

#[derive(Clone, Copy)]
struct ShadeVert {
    pos: [f32; 3],
    norm: [f32; 3],
    col: [f32; 3],
    clip: [f32; 4],
}

const SHADOW_RES: usize = 768;

struct ShadowMap {
    size: usize,
    light_mvp: [f32; 16],
    depth: Vec<f32>,
}

impl ShadowMap {
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn build(mesh: &MeshBuffer, sun: [f32; 3], preset: CameraPreset) -> Self {
        let size = SHADOW_RES;
        let center = [16.0_f32, 13.0, 16.0];
        let light_eye = [
            center[0] + sun[0] * 42.0,
            center[1] + sun[1] * 42.0,
            center[2] + sun[2] * 42.0,
        ];
        let light_mvp = mul4(
            ortho(-27.0, 27.0, -27.0, 27.0, 1.0, 95.0),
            look_at(light_eye, center, [0.0, 1.0, 0.0]),
        );
        let mut depth = vec![1.0_f32; size * size];
        let projected: Vec<([f32; 3], [f32; 4])> = mesh
            .vertices
            .iter()
            .map(|v| (v.position, transform_point(light_mvp, v.position)))
            .collect();

        let sf = size as f32;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let p = [
                projected[tri[0] as usize].0,
                projected[tri[1] as usize].0,
                projected[tri[2] as usize].0,
            ];
            let c = [
                projected[tri[0] as usize].1,
                projected[tri[1] as usize].1,
                projected[tri[2] as usize].1,
            ];
            let mut sx = [0.0_f32; 3];
            let mut sy = [0.0_f32; 3];
            let mut sz = [0.0_f32; 3];
            for i in 0..3 {
                sx[i] = (c[i][0] * 0.5 + 0.5) * sf;
                sy[i] = (0.5 - c[i][1] * 0.5) * sf;
                sz[i] = c[i][2] * 0.5 + 0.5;
            }
            let area = edge_fn(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
            if area.abs() < 1e-4 {
                continue;
            }
            let inv_area = 1.0 / area;
            let min_x = sx[0].min(sx[1]).min(sx[2]).floor().max(0.0) as usize;
            let max_x = sx[0].max(sx[1]).max(sx[2]).ceil().min((size - 1) as f32) as usize;
            let min_y = sy[0].min(sy[1]).min(sy[2]).floor().max(0.0) as usize;
            let max_y = sy[0].max(sy[1]).max(sy[2]).ceil().min((size - 1) as f32) as usize;

            for py in min_y..=max_y {
                let fy = py as f32 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f32 + 0.5;
                    let w0 = edge_fn(sx[1], sy[1], sx[2], sy[2], fx, fy) * inv_area;
                    let w1 = edge_fn(sx[2], sy[2], sx[0], sy[0], fx, fy) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                        continue;
                    }
                    let wx = p[0][0] * w0 + p[1][0] * w1 + p[2][0] * w2;
                    let wz = p[0][2] * w0 + p[1][2] * w1 + p[2][2] * w2;
                    if wx > preset.clip_x - 0.002 || wz > preset.clip_z - 0.002 {
                        continue;
                    }
                    let z = w0 * sz[0] + w1 * sz[1] + w2 * sz[2];
                    let idx = py * size + px;
                    if z >= 0.0 && z < depth[idx] {
                        depth[idx] = z;
                    }
                }
            }
        }
        Self {
            size,
            light_mvp,
            depth,
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    fn sample_pcf(&self, pos: [f32; 3], norm: [f32; 3], sun: [f32; 3]) -> f32 {
        let lp = transform_point(self.light_mvp, pos);
        let u = lp[0] * 0.5 + 0.5;
        let v = 0.5 - lp[1] * 0.5;
        let z = lp[2] * 0.5 + 0.5;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) || !(0.0..=1.0).contains(&z) {
            return 1.0;
        }
        let ndl = dot3(norm, sun).clamp(0.0, 1.0);
        let bias = 0.0025 + 0.0075 * (1.0 - ndl);
        let cx = (u * self.size as f32).floor() as i32;
        let cy = (v * self.size as f32).floor() as i32;
        let max_i = (self.size as i32) - 1;
        let mut lit = 0.0_f32;
        for dy in -1..=1 {
            let sy = (cy + dy).clamp(0, max_i) as usize;
            let row = sy * self.size;
            for dx in -1..=1 {
                let sx = (cx + dx).clamp(0, max_i) as usize;
                if z - bias <= self.depth[row + sx] {
                    lit += 1.0;
                }
            }
        }
        lit / 9.0
    }
}

/// Evaluates an organic triplanar `fbm_2d` + subtle geological strata relief
/// field for PBR normal perturbation (zero periodic corduroy artifacts).
fn micro_height_field(p: [f32; 3], norm: [f32; 3]) -> f32 {
    let wx = norm[0].abs().powi(2);
    let wy = norm[1].abs().powi(2);
    let wz = norm[2].abs().powi(2);
    let inv = 1.0 / (wx + wy + wz).max(1e-4);
    let n_xy = terrasculpt_core::fbm_2d(p[0] * 1.4, p[1] * 1.4, 17, 3);
    let n_yz = terrasculpt_core::fbm_2d(p[1] * 1.4, p[2] * 1.4, 31, 3);
    let n_xz = terrasculpt_core::fbm_2d(p[0] * 1.4, p[2] * 1.4, 47, 3);
    let tri = (n_yz * wx + n_xz * wy + n_xy * wz) * inv;
    let steep = 1.0 - norm[1].abs();
    let strata = (p[1] * 2.8 + tri * 1.4).sin() * 0.22 * steep;
    tri * 0.75 + strata
}

/// Perturbs a smooth surface normal with finite-difference procedural PBR
/// micro-relief gradient.
fn perturb_micro_normal(pos: [f32; 3], norm: [f32; 3], strength: f32) -> [f32; 3] {
    let eps = 0.08;
    let h0 = micro_height_field(pos, norm);
    let gx = (micro_height_field([pos[0] + eps, pos[1], pos[2]], norm) - h0) / eps;
    let gy = (micro_height_field([pos[0], pos[1] + eps, pos[2]], norm) - h0) / eps;
    let gz = (micro_height_field([pos[0], pos[1], pos[2] + eps], norm) - h0) / eps;
    // Project gradient onto the tangent plane so normals stay well-behaved.
    let g_dot_n = gx * norm[0] + gy * norm[1] + gz * norm[2];
    normalize3([
        norm[0] - (gx - g_dot_n * norm[0]) * strength,
        norm[1] - (gy - g_dot_n * norm[1]) * strength,
        norm[2] - (gz - g_dot_n * norm[2]) * strength,
    ])
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]
fn render_scene(
    mesh: &MeshBuffer,
    water_field: &WaterField,
    water_mesh: &WaterMeshBuffer,
    width: usize,
    height: usize,
    preset: CameraPreset,
    mode: RenderMode,
) -> Vec<u8> {
    let mut color_buf = vec![[0.06_f32, 0.075, 0.10]; width * height];
    let mut depth_buf = vec![f32::INFINITY; width * height];

    let sun = normalize3([0.55, 0.82, 0.42]);
    let shadow_map = (mode != RenderMode::Normals).then(|| ShadowMap::build(mesh, sun, preset));

    let eye = [
        preset.target[0] + preset.dist * preset.pitch.cos() * preset.yaw.sin(),
        preset.target[1] + preset.dist * preset.pitch.sin(),
        preset.target[2] + preset.dist * preset.pitch.cos() * preset.yaw.cos(),
    ];
    let aspect = (width as f32) / (height.max(1) as f32);
    let mvp = mul4(
        perspective(45.0_f32.to_radians(), aspect, 0.5, 250.0),
        look_at(eye, preset.target, [0.0, 1.0, 0.0]),
    );

    let projected: Vec<ShadeVert> = mesh
        .vertices
        .iter()
        .map(|v| {
            let mut col = [0.0_f32; 3];
            for k in 0..4 {
                let c = material_rgb(v.splat_materials[k]);
                let w = v.splat_weights[k];
                col[0] += c[0] * w;
                col[1] += c[1] * w;
                col[2] += c[2] * w;
            }
            ShadeVert {
                pos: v.position,
                norm: v.normal,
                col,
                clip: transform_point(mvp, v.position),
            }
        })
        .collect();

    for tri in mesh.indices.as_chunks::<3>().0 {
        let v0 = projected[tri[0] as usize];
        let v1 = projected[tri[1] as usize];
        let v2 = projected[tri[2] as usize];
        rasterize_triangle(
            [v0, v1, v2],
            width,
            height,
            preset,
            eye,
            false,
            mode,
            shadow_map.as_ref(),
            &mut color_buf,
            &mut depth_buf,
        );
    }

    // Composite physically simulated 3D volumetric water mesh.
    if mode != RenderMode::Normals && !water_mesh.is_empty() {
        let w_proj: Vec<ShadeVert> = water_mesh
            .vertices
            .iter()
            .map(|v| ShadeVert {
                pos: v.position,
                norm: v.normal,
                col: water_vertex_rgb(v.depth, v.velocity),
                clip: transform_point(mvp, v.position),
            })
            .collect();
        for tri in water_mesh.indices.as_chunks::<3>().0 {
            let v0 = w_proj[tri[0] as usize];
            let v1 = w_proj[tri[1] as usize];
            let v2 = w_proj[tri[2] as usize];
            rasterize_triangle(
                [v0, v1, v2],
                width,
                height,
                preset,
                eye,
                true,
                mode,
                shadow_map.as_ref(),
                &mut color_buf,
                &mut depth_buf,
            );
        }

        // If a Z cutaway slice intersects the water volume, cap the cross-section
        // at z = clip_z - 0.01 so the full 3D water depth from floor to surface is visible.
        if preset.clip_z < 32.0 {
            let cs = water_field.cell_size();
            let z_cap = preset.clip_z - 0.01;
            let cz = (z_cap / cs).floor() as i32;
            let (ox, _) = water_field.origin();
            let (w_cols, _) = water_field.dims();
            for lx in 0..w_cols {
                let cx = ox + lx as i32;
                let x0 = cx as f32 * cs;
                let x1 = x0 + cs;
                if x0 > preset.clip_x {
                    continue;
                }
                let spans = [
                    water_field
                        .water_surface_y(cx, cz)
                        .map(|top| (top - water_field.depth_at(cx, cz), top)),
                    water_field
                        .cave_water_surface_y(cx, cz)
                        .map(|top| (top - water_field.cave_depth_at(cx, cz), top)),
                ];
                for span in spans.into_iter().flatten() {
                    let (y_bot, y_top) = span;
                    let d = y_top - y_bot;
                    if d < 0.05 {
                        continue;
                    }
                    let top_col = water_vertex_rgb(d * 0.4, [0.0, 0.0]);
                    let bot_col = water_vertex_rgb(d * 1.4, [0.0, 0.0]);
                    let pts = [
                        ([x0, y_bot, z_cap], bot_col),
                        ([x1, y_bot, z_cap], bot_col),
                        ([x1, y_top, z_cap], top_col),
                        ([x0, y_top, z_cap], top_col),
                    ];
                    let cap_v: [ShadeVert; 4] = pts.map(|(p, col)| ShadeVert {
                        pos: p,
                        norm: [0.0, 0.0, 1.0],
                        col,
                        clip: transform_point(mvp, p),
                    });
                    for tri in [[0, 1, 2], [0, 2, 3]] {
                        rasterize_triangle(
                            [cap_v[tri[0]], cap_v[tri[1]], cap_v[tri[2]]],
                            width,
                            height,
                            preset,
                            eye,
                            true,
                            mode,
                            shadow_map.as_ref(),
                            &mut color_buf,
                            &mut depth_buf,
                        );
                    }
                }
            }
        }
    }

    let mut rgb = Vec::with_capacity(width * height * 3);
    for c in color_buf {
        rgb.push(to_u8(c[0]));
        rgb.push(to_u8(c[1]));
        rgb.push(to_u8(c[2]));
    }
    rgb
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn rasterize_triangle(
    verts: [ShadeVert; 3],
    width: usize,
    height: usize,
    preset: CameraPreset,
    eye: [f32; 3],
    is_water: bool,
    mode: RenderMode,
    shadow_map: Option<&ShadowMap>,
    color_buf: &mut [[f32; 3]],
    depth_buf: &mut [f32],
) {
    if verts[0].clip[3] <= 0.1 || verts[1].clip[3] <= 0.1 || verts[2].clip[3] <= 0.1 {
        return;
    }

    let inv_w = [
        1.0 / verts[0].clip[3],
        1.0 / verts[1].clip[3],
        1.0 / verts[2].clip[3],
    ];
    let mut sx = [0.0_f32; 3];
    let mut sy = [0.0_f32; 3];
    let mut sz = [0.0_f32; 3];
    for i in 0..3 {
        let ndc_x = verts[i].clip[0] * inv_w[i];
        let ndc_y = verts[i].clip[1] * inv_w[i];
        let ndc_z = verts[i].clip[2] * inv_w[i];
        sx[i] = (ndc_x * 0.5 + 0.5) * width as f32;
        sy[i] = (0.5 - ndc_y * 0.5) * height as f32;
        sz[i] = ndc_z * 0.5 + 0.5;
    }

    let area = edge_fn(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
    if area.abs() < 1e-4 {
        return;
    }
    let inv_area = 1.0 / area;

    let min_x = sx[0].min(sx[1]).min(sx[2]).floor().max(0.0) as usize;
    let max_x = sx[0]
        .max(sx[1])
        .max(sx[2])
        .ceil()
        .min((width.saturating_sub(1)) as f32) as usize;
    let min_y = sy[0].min(sy[1]).min(sy[2]).floor().max(0.0) as usize;
    let max_y = sy[0]
        .max(sy[1])
        .max(sy[2])
        .ceil()
        .min((height.saturating_sub(1)) as f32) as usize;

    let sun = normalize3([0.55, 0.82, 0.42]);

    for py in min_y..=max_y {
        let fy = py as f32 + 0.5;
        for px in min_x..=max_x {
            let fx = px as f32 + 0.5;
            let w0 = edge_fn(sx[1], sy[1], sx[2], sy[2], fx, fy) * inv_area;
            let w1 = edge_fn(sx[2], sy[2], sx[0], sy[0], fx, fy) * inv_area;
            let w2 = 1.0 - w0 - w1;
            if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                continue;
            }

            let z = w0 * sz[0] + w1 * sz[1] + w2 * sz[2];
            let idx = py * width + px;
            if z < 0.0 || z > 1.0 || z >= depth_buf[idx] {
                continue;
            }

            // Perspective-correct interpolation weights.
            let pw0 = w0 * inv_w[0];
            let pw1 = w1 * inv_w[1];
            let pw2 = w2 * inv_w[2];
            let inv_pw = 1.0 / (pw0 + pw1 + pw2);
            let b0 = pw0 * inv_pw;
            let b1 = pw1 * inv_pw;
            let b2 = pw2 * inv_pw;

            let pos = interp3(verts[0].pos, verts[1].pos, verts[2].pos, b0, b1, b2);
            if pos[0] > preset.clip_x - 0.002 || pos[2] > preset.clip_z - 0.002 {
                continue;
            }

            let view_dir = normalize3([eye[0] - pos[0], eye[1] - pos[1], eye[2] - pos[2]]);
            let base_n = normalize3(interp3(
                verts[0].norm,
                verts[1].norm,
                verts[2].norm,
                b0,
                b1,
                b2,
            ));

            if is_water {
                let half_v = normalize3([
                    sun[0] + view_dir[0],
                    sun[1] + view_dir[1],
                    sun[2] + view_dir[2],
                ]);
                let ndv = dot3(base_n, view_dir).abs().clamp(0.0, 1.0);
                let fresnel = (1.0 - ndv).powi(3);
                let ripple = ((pos[0] * 1.6 + pos[2] * 1.2).sin() * 0.5 + 0.5) * 0.12;
                let spec = dot3(base_n, half_v).max(0.0).powf(48.0) * 0.65;
                let w_col = [
                    (lerp(verts[0].col[0] * 0.80, 0.58, fresnel * 0.62 + ripple) + spec).min(1.0),
                    (lerp(verts[0].col[1] * 0.82, 0.86, fresnel * 0.62 + ripple) + spec).min(1.0),
                    (lerp(verts[0].col[2] * 0.86, 0.98, fresnel * 0.62 + ripple) + spec * 0.95)
                        .min(1.0),
                ];
                let alpha = (0.44 + fresnel * 0.24).clamp(0.0, 0.86);
                let dst = color_buf[idx];
                color_buf[idx] = [
                    lerp(dst[0], w_col[0], alpha),
                    lerp(dst[1], w_col[1], alpha),
                    lerp(dst[2], w_col[2], alpha),
                ];
                continue;
            }

            let wall_factor = 1.0 - base_n[1].abs();
            let n = perturb_micro_normal(pos, base_n, 0.025 + 0.045 * wall_factor);
            let base_col = interp3(verts[0].col, verts[1].col, verts[2].col, b0, b1, b2);

            // Strata banding & subtle damp waterline darkening.
            let strata = (pos[1] * 2.4 + (pos[0] * 0.35 + pos[2] * 0.35).sin() * 0.7).sin() * 0.045;
            let grain = strata * (0.45 + 0.55 * wall_factor);
            let damp = 1.0 - smoothstep(WATER_LEVEL - 0.5, WATER_LEVEL + 1.8, pos[1]);
            let damp_mul = 1.0 - damp * 0.22;

            let albedo = [
                (base_col[0] + grain).clamp(0.0, 1.0) * damp_mul,
                (base_col[1] + grain).clamp(0.0, 1.0) * damp_mul,
                (base_col[2] + grain).clamp(0.0, 1.0) * damp_mul,
            ];

            let shadow = shadow_map.map_or(1.0, |sm| sm.sample_pcf(pos, base_n, sun));
            let diff = dot3(n, sun).max(0.0) * shadow;
            let half_v = normalize3([
                sun[0] + view_dir[0],
                sun[1] + view_dir[1],
                sun[2] + view_dir[2],
            ]);
            let shininess = lerp(14.0, 38.0, damp);
            let spec_strength = lerp(0.05, 0.22, damp) * shadow;
            let spec = dot3(n, half_v).max(0.0).powf(shininess) * spec_strength;

            let cave_fill = dot3(n, view_dir).abs() * 0.14;
            let cavity_ao = 0.74 + 0.26 * smoothstep(5.5, 16.0, pos[1]);
            let sky_weight = n[1] * 0.5 + 0.5;
            let amb = [
                lerp(0.24, 0.34, sky_weight) * cavity_ao,
                lerp(0.25, 0.40, sky_weight) * cavity_ao,
                lerp(0.30, 0.48, sky_weight) * cavity_ao,
            ];

            depth_buf[idx] = z;
            if mode == RenderMode::Normals {
                color_buf[idx] = [n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5, n[2] * 0.5 + 0.5];
                continue;
            }
            let sun_r = diff * 0.88 + cave_fill;
            let sun_g = diff * 0.85 + cave_fill;
            let sun_b = diff * 0.78 + cave_fill;
            let mut final_col = [
                (albedo[0] * (amb[0] + sun_r) + spec * 1.00).min(1.0),
                (albedo[1] * (amb[1] + sun_g) + spec * 0.96).min(1.0),
                (albedo[2] * (amb[2] + sun_b) + spec * 0.90).min(1.0),
            ];
            if mode == RenderMode::Wireframe && w0.min(w1).min(w2) < 0.045 {
                final_col = [
                    final_col[0] * 0.25,
                    final_col[1] * 0.25,
                    final_col[2] * 0.25,
                ];
            }
            color_buf[idx] = final_col;
        }
    }
}

fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

fn interp3(a: [f32; 3], b: [f32; 3], c: [f32; 3], w0: f32, w1: f32, w2: f32) -> [f32; 3] {
    [
        a[0] * w0 + b[0] * w1 + c[0] * w2,
        a[1] * w0 + b[1] * w1 + c[1] * w2,
        a[2] * w0 + b[2] * w1 + c[2] * w2,
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn perspective(fov: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
    let f = 1.0 / (fov * 0.5).tan();
    let nf = 1.0 / (near - far);
    [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        (far + near) * nf,
        -1.0,
        0.0,
        0.0,
        2.0 * far * near * nf,
        0.0,
    ]
}

fn ortho(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> [f32; 16] {
    let rl = 1.0 / (right - left);
    let tb = 1.0 / (top - bottom);
    let fn_ = 1.0 / (far - near);
    [
        2.0 * rl,
        0.0,
        0.0,
        0.0,
        0.0,
        2.0 * tb,
        0.0,
        0.0,
        0.0,
        0.0,
        -2.0 * fn_,
        0.0,
        -(right + left) * rl,
        -(top + bottom) * tb,
        -(far + near) * fn_,
        1.0,
    ]
}

fn look_at(eye: [f32; 3], ctr: [f32; 3], up: [f32; 3]) -> [f32; 16] {
    let z = normalize3([eye[0] - ctr[0], eye[1] - ctr[1], eye[2] - ctr[2]]);
    let x = normalize3([
        up[1] * z[2] - up[2] * z[1],
        up[2] * z[0] - up[0] * z[2],
        up[0] * z[1] - up[1] * z[0],
    ]);
    let y = [
        z[1] * x[2] - z[2] * x[1],
        z[2] * x[0] - z[0] * x[2],
        z[0] * x[1] - z[1] * x[0],
    ];
    [
        x[0],
        y[0],
        z[0],
        0.0,
        x[1],
        y[1],
        z[1],
        0.0,
        x[2],
        y[2],
        z[2],
        0.0,
        -dot3(x, eye),
        -dot3(y, eye),
        -dot3(z, eye),
        1.0,
    ]
}

fn mul4(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    out
}

fn transform_point(m: [f32; 16], p: [f32; 3]) -> [f32; 4] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15],
    ]
}

/// Encodes an 8-bit RGB image into a valid standalone PNG byte stream using
/// stored (uncompressed) zlib/DEFLATE blocks—zero external crate dependencies.
#[allow(clippy::cast_possible_truncation)]
fn encode_png_rgb(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(height * (1 + width * 3));
    for y in 0..height {
        raw.push(0); // filter type 0 (None)
        let row_start = y * width * 3;
        raw.extend_from_slice(&rgb[row_start..row_start + width * 3]);
    }

    // Wrap raw scanlines in a valid zlib stream of stored DEFLATE blocks.
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65535);
        let is_final = u8::from(offset + len >= raw.len());
        zlib.push(is_final);
        let len16 = len as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: Truecolor RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_png_chunk(&mut png, *b"IHDR", &ihdr);
    write_png_chunk(&mut png, *b"IDAT", &zlib);
    write_png_chunk(&mut png, *b"IEND", &[]);
    png
}

#[allow(clippy::cast_possible_truncation)]
fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

fn crc32(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
