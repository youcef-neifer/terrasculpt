//! Model Context Protocol (MCP) JSON-RPC 2.0 server for `TerraSculpt`.

use std::fs;
use std::path::Path;

use terrasculpt_core::Vec3;

use crate::json::{JsonValue, encode_base64, parse_json};
use crate::renderer::{
    CAMERA_PRESETS, CameraView, RenderMode, compose_grid, encode_png_rgb, find_preset,
    render_scene, turnaround_views,
};
use crate::scene::{SceneSession, parse_material};

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Stateful MCP server wrapping a [`SceneSession`].
#[derive(Default)]
pub struct McpServer {
    session: SceneSession,
}

impl McpServer {
    /// Creates a new MCP server initialized with the default showcase scene.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Processes a single JSON-RPC 2.0 request line and returns an optional JSON response string.
    ///
    /// Notifications (requests without an `id`) return `None`.
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let req = match parse_json(trimmed) {
            Ok(val) => val,
            Err(err) => {
                return Some(error_response(
                    JsonValue::Null,
                    -32700,
                    &format!("Parse error: {err}"),
                ));
            }
        };
        let id = req.get("id").cloned();
        let Some(method) = req.get("method").and_then(JsonValue::as_str) else {
            return id
                .map(|req_id| error_response(req_id, -32600, "Invalid Request: missing method"));
        };
        let params = req.get("params");

        // Notifications do not expect a response.
        let req_id = id?;

        let response = match method {
            "initialize" => ok_response(req_id, build_initialize_result()),
            "ping" => ok_response(req_id, JsonValue::object()),
            "tools/list" => ok_response(req_id, build_tools_list()),
            "tools/call" => match self.handle_tool_call(params) {
                Ok(result) => ok_response(req_id, result),
                Err(msg) => ok_response(req_id, tool_error_result(&msg)),
            },
            other => error_response(req_id, -32601, &format!("Method not found: {other}")),
        };
        Some(response)
    }

    #[allow(clippy::too_many_lines)]
    fn handle_tool_call(&mut self, params: Option<&JsonValue>) -> Result<JsonValue, String> {
        let params = params.ok_or_else(|| "missing params".to_owned())?;
        let name = params
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "missing tool name".to_owned())?;
        let args = params.get("arguments");

        match name {
            "load_scene" => {
                let preset = arg_str(args, "preset").unwrap_or("showcase");
                let water_level = arg_f32(args, "water_level");
                self.session.load_scene(preset, water_level);
                let info = self.session.info();
                Ok(tool_text_result(&format!(
                    "Loaded scene '{}': {} chunks, {} terrain tris, {} water tris.",
                    info.scene_name, info.chunk_count, info.terrain_triangles, info.water_triangles
                )))
            }
            "get_scene_info" => {
                let info = self.session.info();
                let preset_names: Vec<&str> = CAMERA_PRESETS.iter().map(|p| p.name).collect();
                let text = format!(
                    "scene: {}\nchunks: {}\nterrain_vertices: {}\nterrain_triangles: {}\nwater_vertices: {}\nwater_triangles: {}\nbounds_min: [{:.2}, {:.2}, {:.2}]\nbounds_max: [{:.2}, {:.2}, {:.2}]\ncamera_presets: {}",
                    info.scene_name,
                    info.chunk_count,
                    info.terrain_vertices,
                    info.terrain_triangles,
                    info.water_vertices,
                    info.water_triangles,
                    info.bounds_min[0],
                    info.bounds_min[1],
                    info.bounds_min[2],
                    info.bounds_max[0],
                    info.bounds_max[1],
                    info.bounds_max[2],
                    preset_names.join(", "),
                );
                Ok(tool_text_result(&text))
            }
            "sculpt" => {
                let op = arg_str(args, "op").ok_or_else(|| "missing 'op' argument".to_owned())?;
                let x = arg_f32(args, "x").unwrap_or(16.0);
                let y = arg_f32(args, "y").unwrap_or(12.0);
                let z = arg_f32(args, "z").unwrap_or(16.0);
                let end = match (
                    arg_f32(args, "end_x"),
                    arg_f32(args, "end_y"),
                    arg_f32(args, "end_z"),
                ) {
                    (Some(ex), Some(ey), Some(ez)) => Some(Vec3::new(ex, ey, ez)),
                    _ => None,
                };
                let radius = arg_f32(args, "radius").unwrap_or(4.0).clamp(0.5, 24.0);
                let strength = arg_f32(args, "strength").unwrap_or(3.0).clamp(0.1, 20.0);
                let material = parse_material(arg_str(args, "material").unwrap_or("topsoil"));
                let mechanics_steps = arg_usize(args, "mechanics_steps").unwrap_or(0).min(20);
                let droplet_count = arg_usize(args, "droplet_count").unwrap_or(0).min(2000);

                self.session.sculpt(
                    op,
                    Vec3::new(x, y, z),
                    end,
                    radius,
                    strength,
                    material,
                    mechanics_steps,
                    droplet_count,
                )?;
                let info = self.session.info();
                Ok(tool_text_result(&format!(
                    "Applied '{op}' at ({x:.1}, {y:.1}, {z:.1}) r={radius:.1}: {} terrain tris, {} water tris.",
                    info.terrain_triangles, info.water_triangles
                )))
            }
            "render_view" => {
                let width = arg_usize(args, "width").unwrap_or(640).clamp(64, 1920);
                let height = arg_usize(args, "height").unwrap_or(360).clamp(64, 1080);
                let mode = RenderMode::from_name(arg_str(args, "mode").unwrap_or("shaded"));
                let cam = resolve_camera(args);
                let rgb = render_scene(
                    self.session.mesh(),
                    self.session.water_field(),
                    self.session.water_mesh(),
                    width,
                    height,
                    cam,
                    mode,
                );
                let png = encode_png_rgb(width, height, &rgb);
                let saved = maybe_save_png(arg_str(args, "save_path"), &png)?;
                let summary = format!(
                    "Rendered '{}' ({}x{}, mode={}, {} bytes){}",
                    cam.name,
                    width,
                    height,
                    mode.as_str(),
                    png.len(),
                    saved
                );
                Ok(tool_image_result(&png, &summary))
            }
            "render_turnaround" => {
                let tile_w = arg_usize(args, "tile_width").unwrap_or(320).clamp(64, 960);
                let tile_h = arg_usize(args, "tile_height").unwrap_or(200).clamp(64, 600);
                let mode = RenderMode::from_name(arg_str(args, "mode").unwrap_or("shaded"));
                let target = arg_vec3(args, "target").unwrap_or([16.0, 12.5, 16.0]);
                let dist = arg_f32(args, "dist").unwrap_or(50.0).clamp(8.0, 140.0);
                let views = turnaround_views(target, dist);
                let tiles: Vec<Vec<u8>> = views
                    .iter()
                    .map(|&cam| {
                        render_scene(
                            self.session.mesh(),
                            self.session.water_field(),
                            self.session.water_mesh(),
                            tile_w,
                            tile_h,
                            cam,
                            mode,
                        )
                    })
                    .collect();
                let (w, h, grid) = compose_grid(&tiles, tile_w, tile_h, 3, 2);
                let png = encode_png_rgb(w, h, &grid);
                let saved = maybe_save_png(arg_str(args, "save_path"), &png)?;
                let summary = format!(
                    "Rendered 6-angle turnaround (front, right, back, left, top, isometric) ({w}x{h}, mode={}, {} bytes){saved}",
                    mode.as_str(),
                    png.len()
                );
                Ok(tool_image_result(&png, &summary))
            }
            "render_diagnostic" => {
                let tile_w = arg_usize(args, "tile_width").unwrap_or(320).clamp(64, 960);
                let tile_h = arg_usize(args, "tile_height").unwrap_or(220).clamp(64, 600);
                let cam = resolve_camera(args);
                let modes = [
                    RenderMode::Shaded,
                    RenderMode::Wireframe,
                    RenderMode::Normals,
                ];
                let tiles: Vec<Vec<u8>> = modes
                    .iter()
                    .map(|&m| {
                        render_scene(
                            self.session.mesh(),
                            self.session.water_field(),
                            self.session.water_mesh(),
                            tile_w,
                            tile_h,
                            cam,
                            m,
                        )
                    })
                    .collect();
                let (w, h, strip) = compose_grid(&tiles, tile_w, tile_h, 3, 1);
                let png = encode_png_rgb(w, h, &strip);
                let saved = maybe_save_png(arg_str(args, "save_path"), &png)?;
                let summary = format!(
                    "Rendered 3-panel diagnostic (shaded | wireframe | normals) for '{}' ({w}x{h}, {} bytes){saved}",
                    cam.name,
                    png.len()
                );
                Ok(tool_image_result(&png, &summary))
            }
            other => Err(format!("unknown tool '{other}'")),
        }
    }
}

fn resolve_camera(args: Option<&JsonValue>) -> CameraView {
    let mut cam = arg_str(args, "preset")
        .and_then(find_preset)
        .unwrap_or(CAMERA_PRESETS[0]);
    if let Some(yaw) = arg_f32(args, "yaw") {
        cam.yaw = yaw;
        cam.name = "custom";
    }
    if let Some(pitch) = arg_f32(args, "pitch") {
        cam.pitch = pitch;
        cam.name = "custom";
    }
    if let Some(dist) = arg_f32(args, "dist") {
        cam.dist = dist.clamp(4.0, 180.0);
        cam.name = "custom";
    }
    if let Some(target) = arg_vec3(args, "target") {
        cam.target = target;
        cam.name = "custom";
    }
    if let Some(clip_x) = arg_f32(args, "clip_x") {
        cam.clip_x = clip_x;
    }
    if let Some(clip_z) = arg_f32(args, "clip_z") {
        cam.clip_z = clip_z;
    }
    cam
}

fn maybe_save_png(save_path: Option<&str>, png: &[u8]) -> Result<String, String> {
    let Some(path_str) = save_path else {
        return Ok(String::new());
    };
    let path = Path::new(path_str);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create directory: {e}"))?;
    }
    fs::write(path, png).map_err(|e| format!("failed to write PNG '{path_str}': {e}"))?;
    Ok(format!(" -> saved to {path_str}"))
}

fn arg_str<'a>(args: Option<&'a JsonValue>, key: &str) -> Option<&'a str> {
    args?.get(key)?.as_str()
}

fn arg_f32(args: Option<&JsonValue>, key: &str) -> Option<f32> {
    args?.get(key)?.as_f32()
}

fn arg_usize(args: Option<&JsonValue>, key: &str) -> Option<usize> {
    args?.get(key)?.as_usize()
}

fn arg_vec3(args: Option<&JsonValue>, key: &str) -> Option<[f32; 3]> {
    let arr = args?.get(key)?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([arr[0].as_f32()?, arr[1].as_f32()?, arr[2].as_f32()?])
}

fn ok_response(id: JsonValue, result: JsonValue) -> String {
    let mut obj = JsonValue::object();
    obj.insert("jsonrpc", JsonValue::from("2.0"));
    obj.insert("id", id);
    obj.insert("result", result);
    obj.to_json_string()
}

fn error_response(id: JsonValue, code: i32, message: &str) -> String {
    let mut err = JsonValue::object();
    err.insert("code", JsonValue::from(code));
    err.insert("message", JsonValue::from(message));

    let mut obj = JsonValue::object();
    obj.insert("jsonrpc", JsonValue::from("2.0"));
    obj.insert("id", id);
    obj.insert("error", err);
    obj.to_json_string()
}

fn tool_text_result(text: &str) -> JsonValue {
    let mut item = JsonValue::object();
    item.insert("type", JsonValue::from("text"));
    item.insert("text", JsonValue::from(text));

    let mut res = JsonValue::object();
    res.insert("content", JsonValue::Array(vec![item]));
    res.insert("isError", JsonValue::from(false));
    res
}

fn tool_error_result(text: &str) -> JsonValue {
    let mut item = JsonValue::object();
    item.insert("type", JsonValue::from("text"));
    item.insert("text", JsonValue::from(text));

    let mut res = JsonValue::object();
    res.insert("content", JsonValue::Array(vec![item]));
    res.insert("isError", JsonValue::from(true));
    res
}

fn tool_image_result(png: &[u8], summary: &str) -> JsonValue {
    let mut img = JsonValue::object();
    img.insert("type", JsonValue::from("image"));
    img.insert("data", JsonValue::from(encode_base64(png)));
    img.insert("mimeType", JsonValue::from("image/png"));

    let mut txt = JsonValue::object();
    txt.insert("type", JsonValue::from("text"));
    txt.insert("text", JsonValue::from(summary));

    let mut res = JsonValue::object();
    res.insert("content", JsonValue::Array(vec![img, txt]));
    res.insert("isError", JsonValue::from(false));
    res
}

fn build_initialize_result() -> JsonValue {
    let mut server_info = JsonValue::object();
    server_info.insert("name", JsonValue::from("terrasculpt-mcp"));
    server_info.insert("version", JsonValue::from(env!("CARGO_PKG_VERSION")));

    let mut capabilities = JsonValue::object();
    capabilities.insert("tools", JsonValue::object());

    let mut result = JsonValue::object();
    result.insert("protocolVersion", JsonValue::from(MCP_PROTOCOL_VERSION));
    result.insert("capabilities", capabilities);
    result.insert("serverInfo", server_info);
    result
}

#[allow(clippy::too_many_lines)]
fn build_tools_list() -> JsonValue {
    let tools = vec![
        tool_def(
            "load_scene",
            "Load or reset a terrain scene preset (showcase, flat, hill) with optional water level.",
            &[
                ("preset", "string", "Scene preset: showcase, flat, or hill"),
                ("water_level", "number", "Optional water surface elevation"),
            ],
            &[],
        ),
        tool_def(
            "get_scene_info",
            "Return chunk count, terrain/water triangle counts, world bounds, and camera presets.",
            &[],
            &[],
        ),
        tool_def(
            "sculpt",
            "Apply a sculpting brush (raise, dig, carve_sphere, carve_capsule) and optionally step mechanics or droplet erosion.",
            &[
                (
                    "op",
                    "string",
                    "Operation: raise, dig, carve_sphere, or carve_capsule",
                ),
                ("x", "number", "Center X coordinate"),
                ("y", "number", "Center Y coordinate"),
                ("z", "number", "Center Z coordinate"),
                ("radius", "number", "Brush radius"),
                ("strength", "number", "Brush strength"),
                (
                    "material",
                    "string",
                    "Material name: topsoil, stone, sand, clay, gravel, bedrock",
                ),
                (
                    "mechanics_steps",
                    "number",
                    "Optional slumping/collapse steps after sculpting",
                ),
                (
                    "droplet_count",
                    "number",
                    "Optional hydraulic droplet count after sculpting",
                ),
            ],
            &["op"],
        ),
        tool_def(
            "render_view",
            "Render a single PNG screenshot from a preset or custom orbit camera and return it as an image.",
            &[
                (
                    "preset",
                    "string",
                    "Camera preset: overview, rear_overview, front, right, back, left, top, cave_slice, strata_quarry",
                ),
                ("yaw", "number", "Custom orbit yaw in radians"),
                ("pitch", "number", "Custom orbit pitch in radians"),
                ("dist", "number", "Custom camera distance"),
                ("clip_x", "number", "Cross-section clip plane X"),
                ("clip_z", "number", "Cross-section clip plane Z"),
                (
                    "mode",
                    "string",
                    "Render mode: shaded, wireframe, or normals",
                ),
                ("width", "number", "Output width in pixels"),
                ("height", "number", "Output height in pixels"),
                (
                    "save_path",
                    "string",
                    "Optional file path to also save the PNG",
                ),
            ],
            &[],
        ),
        tool_def(
            "render_turnaround",
            "Render a 6-angle turnaround contact sheet (front, right, back, left, top, isometric) to inspect all sides at once.",
            &[
                (
                    "mode",
                    "string",
                    "Render mode: shaded, wireframe, or normals",
                ),
                ("dist", "number", "Camera distance from target"),
                ("tile_width", "number", "Width of each tile in pixels"),
                ("tile_height", "number", "Height of each tile in pixels"),
                (
                    "save_path",
                    "string",
                    "Optional file path to also save the PNG",
                ),
            ],
            &[],
        ),
        tool_def(
            "render_diagnostic",
            "Render a 3-panel side-by-side comparison (shaded | wireframe | normals) from the same camera angle.",
            &[
                ("preset", "string", "Camera preset name"),
                ("yaw", "number", "Custom orbit yaw in radians"),
                ("pitch", "number", "Custom orbit pitch in radians"),
                ("dist", "number", "Custom camera distance"),
                ("tile_width", "number", "Width of each panel in pixels"),
                ("tile_height", "number", "Height of each panel in pixels"),
                (
                    "save_path",
                    "string",
                    "Optional file path to also save the PNG",
                ),
            ],
            &[],
        ),
    ];

    let mut result = JsonValue::object();
    result.insert("tools", JsonValue::Array(tools));
    result
}

fn tool_def(
    name: &str,
    description: &str,
    properties: &[(&str, &str, &str)],
    required: &[&str],
) -> JsonValue {
    let mut props = JsonValue::object();
    for &(key, ty, desc) in properties {
        let mut p = JsonValue::object();
        p.insert("type", JsonValue::from(ty));
        p.insert("description", JsonValue::from(desc));
        props.insert(key, p);
    }

    let mut schema = JsonValue::object();
    schema.insert("type", JsonValue::from("object"));
    schema.insert("properties", props);
    if !required.is_empty() {
        schema.insert(
            "required",
            JsonValue::Array(required.iter().map(|&r| JsonValue::from(r)).collect()),
        );
    }

    let mut tool = JsonValue::object();
    tool.insert("name", JsonValue::from(name));
    tool.insert("description", JsonValue::from(description));
    tool.insert("inputSchema", schema);
    tool
}
