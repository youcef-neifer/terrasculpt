//! Headless CPU 3D software rasterizer and PNG encoder for visual inspection.

use terrasculpt_core::material::presets;
use terrasculpt_core::{MaterialId, MeshBuffer, WaterField, WaterMeshBuffer};

/// Visual shading mode for rendered screenshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderMode {
    /// Directional + hemisphere-lit terrain with material colors and water.
    Shaded,
    /// Triangle edge wireframe overlay for inspecting mesh topology.
    Wireframe,
    /// World-space surface normals mapped to RGB for spotting normal defects.
    Normals,
}

impl RenderMode {
    /// Parses a render mode from a string (`"shaded"`, `"wireframe"`, `"normals"`).
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name {
            "wireframe" => Self::Wireframe,
            "normals" => Self::Normals,
            _ => Self::Shaded,
        }
    }

    /// Returns the canonical string name of the mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shaded => "shaded",
            Self::Wireframe => "wireframe",
            Self::Normals => "normals",
        }
    }
}

/// Orbit camera configuration and optional axis-aligned cross-section clip planes.
#[derive(Debug, Clone, Copy)]
pub struct CameraView {
    /// Human-readable name for this view.
    pub name: &'static str,
    /// Horizontal orbit angle in radians.
    pub yaw: f32,
    /// Vertical elevation angle in radians.
    pub pitch: f32,
    /// Distance from the target point.
    pub dist: f32,
    /// World-space look-at target `[x, y, z]`.
    pub target: [f32; 3],
    /// Maximum X coordinate rendered (cross-section clip plane).
    pub clip_x: f32,
    /// Maximum Z coordinate rendered (cross-section clip plane).
    pub clip_z: f32,
}

/// Named camera presets covering the showcase and standard inspection angles.
pub const CAMERA_PRESETS: &[CameraView] = &[
    CameraView {
        name: "overview",
        yaw: 0.78,
        pitch: 0.50,
        dist: 56.0,
        target: [16.0, 13.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraView {
        name: "rear_overview",
        yaw: -2.35,
        pitch: 0.48,
        dist: 56.0,
        target: [16.0, 13.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraView {
        name: "front",
        yaw: 0.0,
        pitch: 0.32,
        dist: 50.0,
        target: [16.0, 12.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraView {
        name: "right",
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.32,
        dist: 50.0,
        target: [16.0, 12.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraView {
        name: "back",
        yaw: std::f32::consts::PI,
        pitch: 0.32,
        dist: 50.0,
        target: [16.0, 12.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraView {
        name: "left",
        yaw: -std::f32::consts::FRAC_PI_2,
        pitch: 0.32,
        dist: 50.0,
        target: [16.0, 12.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraView {
        name: "top",
        yaw: 0.0,
        pitch: 1.48,
        dist: 54.0,
        target: [16.0, 12.0, 16.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
    CameraView {
        name: "cave_slice",
        yaw: 0.35,
        pitch: 0.26,
        dist: 38.0,
        target: [14.0, 12.0, 12.0],
        clip_x: 33.0,
        clip_z: 12.5,
    },
    CameraView {
        name: "strata_quarry",
        yaw: 2.35,
        pitch: 0.62,
        dist: 28.0,
        target: [23.0, 11.0, 22.0],
        clip_x: 33.0,
        clip_z: 33.0,
    },
];

/// Finds a named camera preset, if it exists.
#[must_use]
pub fn find_preset(name: &str) -> Option<CameraView> {
    CAMERA_PRESETS.iter().copied().find(|p| p.name == name)
}

/// Returns the 6-angle turnaround cameras (front, right, back, left, top, overview).
#[must_use]
pub fn turnaround_views(target: [f32; 3], dist: f32) -> [CameraView; 6] {
    [
        CameraView {
            name: "front",
            yaw: 0.0,
            pitch: 0.34,
            dist,
            target,
            clip_x: 33.0,
            clip_z: 33.0,
        },
        CameraView {
            name: "right",
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: 0.34,
            dist,
            target,
            clip_x: 33.0,
            clip_z: 33.0,
        },
        CameraView {
            name: "back",
            yaw: std::f32::consts::PI,
            pitch: 0.34,
            dist,
            target,
            clip_x: 33.0,
            clip_z: 33.0,
        },
        CameraView {
            name: "left",
            yaw: -std::f32::consts::FRAC_PI_2,
            pitch: 0.34,
            dist,
            target,
            clip_x: 33.0,
            clip_z: 33.0,
        },
        CameraView {
            name: "top",
            yaw: 0.0,
            pitch: 1.48,
            dist: dist * 1.05,
            target,
            clip_x: 33.0,
            clip_z: 33.0,
        },
        CameraView {
            name: "isometric",
            yaw: 0.78,
            pitch: 0.50,
            dist: dist * 1.05,
            target,
            clip_x: 33.0,
            clip_z: 33.0,
        },
    ]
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

fn water_vertex_rgb(depth: f32, velocity: [f32; 2]) -> [f32; 3] {
    let speed = (velocity[0] * velocity[0] + velocity[1] * velocity[1]).sqrt();
    let foam = (speed * 0.45).clamp(0.0, 1.0);
    let depth_t = (depth * 0.22).clamp(0.0, 1.0);
    let shallow = [0.22, 0.58, 0.68];
    let deep = [0.06, 0.20, 0.36];
    [
        lerp(lerp(shallow[0], deep[0], depth_t), 0.90, foam),
        lerp(lerp(shallow[1], deep[1], depth_t), 0.94, foam),
        lerp(lerp(shallow[2], deep[2], depth_t), 0.98, foam),
    ]
}

#[derive(Clone, Copy)]
struct ShadeVert {
    sx: f32,
    sy: f32,
    ndc_z: f32,
    world: [f32; 3],
    norm: [f32; 3],
    color: [f32; 3],
}

/// Renders the terrain and water meshes into an RGB24 buffer (`width * height * 3` bytes).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn render_scene(
    mesh: &MeshBuffer,
    water_field: Option<&WaterField>,
    water_mesh: Option<&WaterMeshBuffer>,
    width: usize,
    height: usize,
    cam: CameraView,
    mode: RenderMode,
) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * 3];
    let mut depth = vec![f32::INFINITY; width * height];

    // Sky gradient background.
    for y in 0..height {
        let t = y as f32 / height.max(1) as f32;
        let bg = if mode == RenderMode::Shaded {
            [
                lerp(0.68, 0.88, t),
                lerp(0.80, 0.92, t),
                lerp(0.95, 0.97, t),
            ]
        } else {
            [0.09, 0.11, 0.14]
        };
        let r = to_u8(bg[0]);
        let g = to_u8(bg[1]);
        let b = to_u8(bg[2]);
        for x in 0..width {
            let idx = (y * width + x) * 3;
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }

    let eye = [
        cam.target[0] + cam.dist * cam.pitch.cos() * cam.yaw.sin(),
        cam.target[1] + cam.dist * cam.pitch.sin(),
        cam.target[2] + cam.dist * cam.pitch.cos() * cam.yaw.cos(),
    ];
    let aspect = width as f32 / height.max(1) as f32;
    let vp = mul4(
        perspective(42.0_f32.to_radians(), aspect, 0.5, 250.0),
        look_at(eye, cam.target, [0.0, 1.0, 0.0]),
    );
    let sun_dir = normalize3([0.55, 0.82, 0.42]);

    // Terrain triangles.
    for tri in mesh.indices.as_chunks::<3>().0 {
        let v0 = &mesh.vertices[tri[0] as usize];
        let v1 = &mesh.vertices[tri[1] as usize];
        let v2 = &mesh.vertices[tri[2] as usize];

        let cx = (v0.position[0] + v1.position[0] + v2.position[0]) / 3.0;
        let cz = (v0.position[2] + v1.position[2] + v2.position[2]) / 3.0;
        if cx > cam.clip_x || cz > cam.clip_z {
            continue;
        }

        let Some(p0) = project_vertex(
            vp,
            v0.position,
            v0.normal,
            blended_material_rgb(v0.material, v0.blend_material, v0.blend_weight),
            width,
            height,
        ) else {
            continue;
        };
        let Some(p1) = project_vertex(
            vp,
            v1.position,
            v1.normal,
            blended_material_rgb(v1.material, v1.blend_material, v1.blend_weight),
            width,
            height,
        ) else {
            continue;
        };
        let Some(p2) = project_vertex(
            vp,
            v2.position,
            v2.normal,
            blended_material_rgb(v2.material, v2.blend_material, v2.blend_weight),
            width,
            height,
        ) else {
            continue;
        };

        rasterize_triangle(
            [p0, p1, p2],
            width,
            height,
            &mut rgb,
            &mut depth,
            sun_dir,
            eye,
            mode,
            false,
            water_field,
        );
    }

    // Water triangles (alpha-blended over terrain).
    if let Some(wm) = water_mesh {
        for tri in wm.indices.as_chunks::<3>().0 {
            let v0 = &wm.vertices[tri[0] as usize];
            let v1 = &wm.vertices[tri[1] as usize];
            let v2 = &wm.vertices[tri[2] as usize];

            let cx = (v0.position[0] + v1.position[0] + v2.position[0]) / 3.0;
            let cz = (v0.position[2] + v1.position[2] + v2.position[2]) / 3.0;
            if cx > cam.clip_x || cz > cam.clip_z {
                continue;
            }

            let c0 = water_vertex_rgb(v0.depth, v0.velocity);
            let c1 = water_vertex_rgb(v1.depth, v1.velocity);
            let c2 = water_vertex_rgb(v2.depth, v2.velocity);

            let Some(p0) = project_vertex(vp, v0.position, v0.normal, c0, width, height) else {
                continue;
            };
            let Some(p1) = project_vertex(vp, v1.position, v1.normal, c1, width, height) else {
                continue;
            };
            let Some(p2) = project_vertex(vp, v2.position, v2.normal, c2, width, height) else {
                continue;
            };

            rasterize_triangle(
                [p0, p1, p2],
                width,
                height,
                &mut rgb,
                &mut depth,
                sun_dir,
                eye,
                mode,
                true,
                None,
            );
        }
    }

    rgb
}

fn blended_material_rgb(primary: MaterialId, blend: MaterialId, weight: f32) -> [f32; 3] {
    let c0 = material_rgb(primary);
    let c1 = material_rgb(blend);
    let t = weight.clamp(0.0, 1.0);
    [
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
    ]
}

#[allow(clippy::cast_precision_loss)]
fn project_vertex(
    vp: [f32; 16],
    world: [f32; 3],
    norm: [f32; 3],
    color: [f32; 3],
    width: usize,
    height: usize,
) -> Option<ShadeVert> {
    let clip = transform_point(vp, world);
    if clip[3] <= 0.1 {
        return None;
    }
    let inv_w = 1.0 / clip[3];
    let ndc_x = clip[0] * inv_w;
    let ndc_y = clip[1] * inv_w;
    let ndc_z = clip[2] * inv_w;
    if !(-1.2..=1.2).contains(&ndc_z) {
        return None;
    }
    Some(ShadeVert {
        sx: (ndc_x * 0.5 + 0.5) * width as f32,
        sy: (1.0 - (ndc_y * 0.5 + 0.5)) * height as f32,
        ndc_z,
        world,
        norm,
        color,
    })
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn rasterize_triangle(
    verts: [ShadeVert; 3],
    width: usize,
    height: usize,
    rgb: &mut [u8],
    depth: &mut [f32],
    sun_dir: [f32; 3],
    eye: [f32; 3],
    mode: RenderMode,
    is_water: bool,
    water_field: Option<&WaterField>,
) {
    let [v0, v1, v2] = verts;
    let area = edge_fn(v0.sx, v0.sy, v1.sx, v1.sy, v2.sx, v2.sy);
    if area.abs() < 1e-4 {
        return;
    }
    let inv_area = 1.0 / area;

    let min_x = v0.sx.min(v1.sx).min(v2.sx).floor().max(0.0) as usize;
    let max_x = v0.sx.max(v1.sx).max(v2.sx).ceil().min((width - 1) as f32) as usize;
    let min_y = v0.sy.min(v1.sy).min(v2.sy).floor().max(0.0) as usize;
    let max_y = v0.sy.max(v1.sy).max(v2.sy).ceil().min((height - 1) as f32) as usize;

    for py in min_y..=max_y {
        let fy = py as f32 + 0.5;
        for px in min_x..=max_x {
            let fx = px as f32 + 0.5;
            let w0 = edge_fn(v1.sx, v1.sy, v2.sx, v2.sy, fx, fy) * inv_area;
            let w1 = edge_fn(v2.sx, v2.sy, v0.sx, v0.sy, fx, fy) * inv_area;
            let w2 = edge_fn(v0.sx, v0.sy, v1.sx, v1.sy, fx, fy) * inv_area;
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }

            let z = v0.ndc_z * w0 + v1.ndc_z * w1 + v2.ndc_z * w2;
            let pix = py * width + px;
            if z >= depth[pix] {
                continue;
            }

            let norm = normalize3(interp3(v0.norm, v1.norm, v2.norm, w0, w1, w2));
            let world = interp3(v0.world, v1.world, v2.world, w0, w1, w2);
            let base = interp3(v0.color, v1.color, v2.color, w0, w1, w2);

            let shaded = match mode {
                RenderMode::Normals => [
                    norm[0] * 0.5 + 0.5,
                    norm[1] * 0.5 + 0.5,
                    norm[2] * 0.5 + 0.5,
                ],
                RenderMode::Wireframe => {
                    let edge_min = w0.min(w1).min(w2);
                    if edge_min < 0.045 {
                        if is_water {
                            [0.35, 0.78, 0.95]
                        } else {
                            [0.88, 0.92, 0.98]
                        }
                    } else {
                        let ndl = dot3(norm, sun_dir).max(0.0);
                        let lum = 0.14 + 0.20 * ndl;
                        [lum, lum * 1.05, lum * 1.15]
                    }
                }
                RenderMode::Shaded => {
                    let ndl = dot3(norm, sun_dir).max(0.0);
                    let hemi = 0.30 + 0.22 * (norm[1] * 0.5 + 0.5);
                    let mut col = [
                        base[0] * (hemi + 0.72 * ndl),
                        base[1] * (hemi + 0.70 * ndl),
                        base[2] * (hemi + 0.65 * ndl),
                    ];
                    if is_water {
                        let view =
                            normalize3([eye[0] - world[0], eye[1] - world[1], eye[2] - world[2]]);
                        let half = normalize3([
                            sun_dir[0] + view[0],
                            sun_dir[1] + view[1],
                            sun_dir[2] + view[2],
                        ]);
                        let spec = dot3(norm, half).max(0.0).powf(28.0) * 0.45;
                        col[0] += spec;
                        col[1] += spec;
                        col[2] += spec;
                    } else if let Some(wf) = water_field {
                        let gx = (world[0] * 2.0).floor() as i32;
                        let gz = (world[2] * 2.0).floor() as i32;
                        if wf.depth_at(gx, gz) > 0.02 {
                            col[0] *= 0.76;
                            col[1] *= 0.78;
                            col[2] *= 0.82;
                        }
                    }
                    col
                }
            };

            let idx = pix * 3;
            if is_water && mode == RenderMode::Shaded {
                let alpha = 0.74;
                let bg = [
                    f32::from(rgb[idx]) / 255.0,
                    f32::from(rgb[idx + 1]) / 255.0,
                    f32::from(rgb[idx + 2]) / 255.0,
                ];
                rgb[idx] = to_u8(lerp(bg[0], shaded[0], alpha));
                rgb[idx + 1] = to_u8(lerp(bg[1], shaded[1], alpha));
                rgb[idx + 2] = to_u8(lerp(bg[2], shaded[2], alpha));
            } else {
                depth[pix] = z;
                rgb[idx] = to_u8(shaded[0]);
                rgb[idx + 1] = to_u8(shaded[1]);
                rgb[idx + 2] = to_u8(shaded[2]);
            }
        }
    }
}

/// Composes equal-sized RGB24 tiles into a `cols x rows` contact sheet with 2px dividers.
#[must_use]
pub fn compose_grid(
    tiles: &[Vec<u8>],
    tile_w: usize,
    tile_h: usize,
    cols: usize,
    rows: usize,
) -> (usize, usize, Vec<u8>) {
    let out_w = tile_w * cols;
    let out_h = tile_h * rows;
    let mut out = vec![24u8; out_w * out_h * 3];

    for (idx, tile) in tiles.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        if row >= rows {
            break;
        }
        let ox = col * tile_w;
        let oy = row * tile_h;
        for y in 0..tile_h {
            let src_start = y * tile_w * 3;
            let dst_start = ((oy + y) * out_w + ox) * 3;
            out[dst_start..dst_start + tile_w * 3]
                .copy_from_slice(&tile[src_start..src_start + tile_w * 3]);
        }
    }

    // Thin dark borders between tiles for readability.
    for c in 1..cols {
        let x = c * tile_w;
        for y in 0..out_h {
            let i = (y * out_w + x) * 3;
            out[i] = 18;
            out[i + 1] = 20;
            out[i + 2] = 26;
        }
    }
    for r in 1..rows {
        let y = r * tile_h;
        for x in 0..out_w {
            let i = (y * out_w + x) * 3;
            out[i] = 18;
            out[i + 1] = 20;
            out[i + 2] = 26;
        }
    }

    (out_w, out_h, out)
}

/// Encodes an RGB24 pixel buffer into a valid PNG byte stream with zero external crates.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn encode_png_rgb(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 3 + 128);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_png_chunk(&mut out, *b"IHDR", &ihdr);

    let row_bytes = width * 3;
    let mut raw = Vec::with_capacity((row_bytes + 1) * height);
    for y in 0..height {
        raw.push(0); // filter type 0 (None)
        let start = y * row_bytes;
        raw.extend_from_slice(&rgb[start..start + row_bytes]);
    }

    // Stored zlib stream (no compression, valid RFC 1950 + RFC 1951).
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65535);
        let is_final = offset + len >= raw.len();
        zlib.push(u8::from(is_final));
        let len16 = len as u16;
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    write_png_chunk(&mut out, *b"IDAT", &zlib);
    write_png_chunk(&mut out, *b"IEND", &[]);
    out
}

#[allow(clippy::cast_possible_truncation)]
fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(chunk_type, data).to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

fn crc32(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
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

fn look_at(eye: [f32; 3], ctr: [f32; 3], up: [f32; 3]) -> [f32; 16] {
    let f = normalize3([ctr[0] - eye[0], ctr[1] - eye[1], ctr[2] - eye[2]]);
    let s = normalize3([
        f[1] * up[2] - f[2] * up[1],
        f[2] * up[0] - f[0] * up[2],
        f[0] * up[1] - f[1] * up[0],
    ]);
    let u = [
        s[1] * f[2] - s[2] * f[1],
        s[2] * f[0] - s[0] * f[2],
        s[0] * f[1] - s[1] * f[0],
    ];
    [
        s[0],
        u[0],
        -f[0],
        0.0,
        s[1],
        u[1],
        -f[1],
        0.0,
        s[2],
        u[2],
        -f[2],
        0.0,
        -dot3(s, eye),
        -dot3(u, eye),
        dot3(f, eye),
        1.0,
    ]
}

fn mul4(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut out = [0.0; 16];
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
