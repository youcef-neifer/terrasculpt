//! Generates a self-contained, resolution-adaptive interactive WebGL + WASM
//! sculpting playground (`terrasculpt_playground.html`) with the compiled
//! `terrasculpt_wasm.wasm` binary embedded inline.
//!
//! Usage:
//! ```bash
//! cargo build --release --target wasm32-unknown-unknown -p terrasculpt-wasm
//! cargo run --release -p terrasculpt-wasm --example build_playground -- \
//!     --wasm target/wasm32-unknown-unknown/release/terrasculpt_wasm.wasm \
//!     --out target/showcase/terrasculpt_playground.html
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, rem) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 63) as usize] as char);
        out.push(B64_TABLE[(n & 63) as usize] as char);
    }
    match rem.len() {
        1 => {
            let n = u32::from(rem[0]) << 16;
            out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
            out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
            out.push(B64_TABLE[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut wasm_path =
        PathBuf::from("target/wasm32-unknown-unknown/release/terrasculpt_wasm.wasm");
    let mut out_path = PathBuf::from("target/showcase/terrasculpt_playground.html");

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--wasm" => {
                if let Some(p) = args.next() {
                    wasm_path = PathBuf::from(p);
                }
            }
            "--out" => {
                if let Some(p) = args.next() {
                    out_path = PathBuf::from(p);
                }
            }
            _ => {}
        }
    }

    let wasm_bytes = fs::read(&wasm_path).map_err(|e| {
        format!(
            "failed to read WASM binary at {} ({e}). Run `cargo build --release --target wasm32-unknown-unknown -p terrasculpt-wasm` first.",
            wasm_path.display()
        )
    })?;
    let wasm_b64 = encode_base64(&wasm_bytes);
    let html = HTML_TEMPLATE.replace("__WASM_BASE64__", &wasm_b64);

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, &html)?;
    println!(
        "Built interactive WASM sculpting playground: {} ({} KB total, {} KB embedded WASM)",
        out_path.display(),
        html.len() / 1024,
        wasm_bytes.len() / 1024,
    );
    Ok(())
}

const HTML_TEMPLATE: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover" />
<title>TerraSculpt — Live WASM Sculpting Playground</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpolygon points='16,3 30,27 2,27' fill='%234ecdc4'/%3E%3C/svg%3E" />
<style>
  :root {
    --bg: #0e131b;
    --panel: rgba(15, 22, 34, 0.88);
    --border: rgba(255, 255, 255, 0.14);
    --text: #e8eef6;
    --muted: #93a4bc;
    --accent: #4ecdc4;
    --accent-bg: rgba(78, 205, 196, 0.22);
    --danger: #ff6b6b;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0; padding: 0;
    width: 100%; height: 100%; height: 100dvh;
    overflow: hidden; overscroll-behavior: none;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  canvas {
    display: block; width: 100%; height: 100%;
    touch-action: none; user-select: none;
  }
  canvas.mode-orbit { cursor: grab; }
  canvas.mode-orbit:active { cursor: grabbing; }
  canvas.mode-sculpt { cursor: crosshair; }

  .top-bar {
    position: fixed;
    top: max(10px, env(safe-area-inset-top));
    left: max(10px, env(safe-area-inset-left));
    right: max(10px, env(safe-area-inset-right));
    z-index: 30;
    display: flex; align-items: center; justify-content: space-between;
    gap: 8px; pointer-events: none;
  }
  .pill {
    pointer-events: auto;
    display: inline-flex; align-items: center; gap: 8px;
    background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 999px;
    padding: 7px 13px; font-size: 12px; font-weight: 600;
    backdrop-filter: blur(10px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
  }
  button.pill { cursor: pointer; }
  button.pill:hover { border-color: var(--accent); }
  .status-pill {
    font-weight: 500; color: var(--muted);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    max-width: 55vw;
  }
  .status-pill b { color: var(--accent); }

  .drawer {
    position: fixed;
    top: calc(max(10px, env(safe-area-inset-top)) + 44px);
    left: max(10px, env(safe-area-inset-left));
    z-index: 25;
    width: min(296px, calc(100vw - 20px));
    max-height: calc(100dvh - 135px - env(safe-area-inset-top) - env(safe-area-inset-bottom));
    overflow-y: auto; -webkit-overflow-scrolling: touch;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 12px 14px;
    backdrop-filter: blur(12px);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.5);
    transition: transform 0.2s ease, opacity 0.2s ease;
  }
  .drawer.collapsed {
    transform: translateX(-115%);
    opacity: 0; pointer-events: none;
  }
  .sec-title {
    font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted); margin: 10px 0 6px;
  }
  .sec-title:first-child { margin-top: 2px; }
  .slider-row {
    display: flex; align-items: center; gap: 8px;
    font-size: 12px; margin: 5px 0;
  }
  .slider-row label { width: 58px; color: var(--muted); flex-shrink: 0; }
  .slider-row input { flex: 1; accent-color: var(--accent); min-height: 26px; }
  .slider-row span { width: 38px; text-align: right; font-variant-numeric: tabular-nums; }

  .mat-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px;
  }
  .mat-btn, .action-btn {
    background: rgba(255,255,255,0.06); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 6px; font-size: 11px; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; gap: 5px;
    transition: background 0.15s, border-color 0.15s;
  }
  .mat-btn:hover, .action-btn:hover { border-color: var(--accent); background: var(--accent-bg); }
  .mat-btn.active { border-color: var(--accent); background: var(--accent-bg); font-weight: 600; }
  .swatch { width: 9px; height: 9px; border-radius: 2px; border: 1px solid rgba(255,255,255,0.3); }

  .toggle-row {
    display: flex; align-items: center; gap: 8px;
    font-size: 12px; margin: 6px 0; cursor: pointer; user-select: none;
  }
  .toggle-row input { accent-color: var(--accent); width: 15px; height: 15px; margin: 0; }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }
  .action-btn.danger:hover { border-color: var(--danger); background: rgba(255, 107, 107, 0.22); }

  .tool-dock {
    position: fixed;
    bottom: max(12px, env(safe-area-inset-bottom));
    left: 50%; transform: translateX(-50%);
    z-index: 30;
    display: flex; align-items: center; gap: 5px;
    max-width: calc(100vw - 16px);
    overflow-x: auto; -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 6px 8px;
    backdrop-filter: blur(12px);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.5);
  }
  .tool-dock::-webkit-scrollbar { display: none; }
  .tool-btn {
    background: rgba(255,255,255,0.06); color: var(--text);
    border: 1px solid transparent; border-radius: 10px;
    padding: 8px 12px; font-size: 12px; font-weight: 600;
    cursor: pointer; white-space: nowrap; flex-shrink: 0;
    transition: background 0.15s, border-color 0.15s, transform 0.1s;
  }
  .tool-btn:hover { background: rgba(255,255,255,0.12); }
  .tool-btn.active {
    background: var(--accent-bg); border-color: var(--accent); color: #fff;
  }
  .tool-btn:active { transform: scale(0.96); }

  .loader {
    position: fixed; inset: 0; z-index: 50;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    background: var(--bg); color: var(--text); gap: 10px; font-size: 14px;
  }
  .loader.hidden { display: none; }

  @media (max-width: 600px) {
    .pill { padding: 6px 10px; font-size: 11px; gap: 5px; }
    .status-pill { max-width: calc(100vw - 122px); }
    .tool-dock { padding: 5px 6px; gap: 4px; }
    .tool-btn { padding: 6px 7px; font-size: 11px; }
  }
</style>
</head>
<body>
<div class="loader" id="loader">
  <div>Loading TerraSculpt Rust/WASM Engine…</div>
</div>

<canvas id="gl" class="mode-sculpt"></canvas>

<div class="top-bar">
  <button class="pill" id="drawerToggle" type="button">☰ Controls</button>
  <div class="pill status-pill" id="statusPill">Initializing…</div>
</div>

<aside class="drawer" id="drawer">
  <div class="sec-title">Brush Settings</div>
  <div class="slider-row">
    <label for="brushRadius">Radius</label>
    <input id="brushRadius" type="range" min="0.8" max="6.0" step="0.2" value="2.4" />
    <span id="brushRadiusVal">2.4m</span>
  </div>
  <div class="slider-row">
    <label for="brushStrength">Strength</label>
    <input id="brushStrength" type="range" min="0.4" max="4.5" step="0.1" value="1.6" />
    <span id="brushStrengthVal">1.6m</span>
  </div>

  <div class="sec-title">Elevate Material</div>
  <div class="mat-grid" id="matGrid">
    <button class="mat-btn active" data-mat="0" type="button"><span class="swatch" style="background:#578f40"></span>Topsoil</button>
    <button class="mat-btn" data-mat="1" type="button"><span class="swatch" style="background:#d9c285"></span>Sand</button>
    <button class="mat-btn" data-mat="2" type="button"><span class="swatch" style="background:#ad6b47"></span>Clay</button>
    <button class="mat-btn" data-mat="3" type="button"><span class="swatch" style="background:#bab5a3"></span>Limestone</button>
    <button class="mat-btn" data-mat="4" type="button"><span class="swatch" style="background:#6e737d"></span>Granite</button>
  </div>

  <div class="sec-title">Cutaway &amp; Shading</div>
  <div class="slider-row">
    <label for="clipX">Slice X</label>
    <input id="clipX" type="range" min="2" max="33" step="0.5" value="33" />
    <span id="clipXVal">33m</span>
  </div>
  <div class="slider-row">
    <label for="clipZ">Slice Z</label>
    <input id="clipZ" type="range" min="2" max="33" step="0.5" value="33" />
    <span id="clipZVal">33m</span>
  </div>
  <label class="toggle-row"><input id="showWater" type="checkbox" checked /> Show 3D Water Mesh</label>
  <label class="toggle-row"><input id="showDetail" type="checkbox" checked /> PBR Micro-Normal Detail</label>

  <div class="sec-title">View &amp; Scene</div>
  <div class="btn-row">
    <button class="action-btn" id="btnOverview" type="button">Overview</button>
    <button class="action-btn" id="btnCaveSlice" type="button">Cave Slice</button>
    <button class="action-btn danger" id="btnReset" type="button" style="grid-column: span 2;">↺ Reset Terrain</button>
  </div>
  <div style="margin-top:8px; font-size:11px; color:var(--muted); line-height:1.4;">
    Tip: Click/touch to sculpt with active tool. Right-drag (or 2-finger drag/pinch) orbits &amp; zooms anytime.
  </div>
</aside>

<nav class="tool-dock" id="toolDock" aria-label="Sculpting Tools">
  <button class="tool-btn" data-tool="orbit" type="button">🧭 Orbit</button>
  <button class="tool-btn active" data-tool="dig" type="button">⛏️ Dig</button>
  <button class="tool-btn" data-tool="raise" type="button">⛰️ Elevate</button>
  <button class="tool-btn" data-tool="cave" type="button">🕳️ Cave</button>
  <button class="tool-btn" data-tool="erode" type="button">🌧️ Erode</button>
  <button class="tool-btn" data-tool="water" type="button">💧 Water</button>
</nav>

<script>
const WASM_B64 = "__WASM_BASE64__";

function decodeBase64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl', { antialias: true, alpha: false, preserveDrawingBuffer: true });
if (!gl) { document.getElementById('loader').textContent = 'WebGL is required.'; throw new Error('No WebGL'); }
gl.getExtension('OES_element_index_uint');

const vsSrc = `
  attribute vec3 aPos;
  attribute vec3 aNorm;
  attribute vec3 aCol;
  uniform mat4 uMvp;
  varying vec3 vPos;
  varying vec3 vNorm;
  varying vec3 vCol;
  void main() {
    vPos = aPos;
    vNorm = aNorm;
    vCol = aCol;
    gl_Position = uMvp * vec4(aPos, 1.0);
  }
`;

const fsSrc = `
  precision mediump float;
  varying vec3 vPos;
  varying vec3 vNorm;
  varying vec3 vCol;
  uniform float uClipX;
  uniform float uClipZ;
  uniform float uAlpha;
  uniform float uDetail;
  uniform vec3 uEye;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }
  float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }
  float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 3; i++) {
      v += a * vnoise(p);
      p = p * 2.03 + vec2(17.1, 31.7);
      a *= 0.5;
    }
    return v;
  }
  float triplanarFbm(vec3 p, vec3 n) {
    vec3 w = pow(abs(n), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-4);
    return fbm(p.yz) * w.x + fbm(p.xz) * w.y + fbm(p.xy) * w.z;
  }

  void main() {
    if (vPos.x > uClipX - 0.002 || vPos.z > uClipZ - 0.002) discard;
    vec3 baseN = normalize(vNorm);
    vec3 viewDir = normalize(uEye - vPos);
    vec3 sun = normalize(vec3(0.55, 0.82, 0.42));
    vec3 halfVec = normalize(sun + viewDir);

    if (uAlpha < 0.99) {
      float fresnel = pow(1.0 - abs(dot(baseN, viewDir)), 3.0);
      float ripple = fbm(vPos.xz * 1.9);
      float spec = pow(max(dot(baseN, halfVec), 0.0), 48.0) * 0.65;
      vec3 waterCol = mix(vCol * 0.80, vec3(0.58, 0.86, 0.98), fresnel * 0.62 + ripple * 0.16) + vec3(spec);
      gl_FragColor = vec4(clamp(waterCol, 0.0, 1.0), clamp(uAlpha + fresnel * 0.24, 0.0, 0.86));
      return;
    }

    vec3 n = baseN;
    vec3 albedo = vCol;
    float ao = 1.0;
    float wet = 0.0;
    if (uDetail > 0.5) {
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
      wet = 1.0 - smoothstep(10.1, 11.6, vPos.y);
      albedo *= mix(1.0, 0.82, wet);
      float hemi = 0.5 + 0.5 * n.y;
      ao = mix(0.76, 1.0, clamp(0.25 + hemi * 0.75, 0.0, 1.0)) * (0.92 + 0.14 * macro);
    }

    float diff = max(dot(n, sun), 0.0);
    float hemi = 0.5 + 0.5 * n.y;
    float shininess = mix(14.0, 38.0, wet);
    float spec = pow(max(dot(n, halfVec), 0.0), shininess) * mix(0.05, 0.22, wet) * uDetail;
    vec3 ambient = mix(vec3(0.26, 0.24, 0.22), vec3(0.34, 0.39, 0.46), hemi);
    float fill = max(dot(n, normalize(vec3(-0.45, -0.55, -0.45))), 0.0) * 0.24;
    vec3 sunCol = vec3(1.0, 0.96, 0.88);
    vec3 color = albedo * (ambient * ao + sunCol * diff * 0.82 + fill) + sunCol * spec;
    float shade = clamp(0.78 + vPos.y * 0.011, 0.76, 1.12);
    gl_FragColor = vec4(clamp(color * shade, 0.0, 1.0), uAlpha);
  }
`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
gl.linkProgram(prog);
gl.useProgram(prog);

const terrainVbo = gl.createBuffer();
const terrainIbo = gl.createBuffer();
const waterVbo = gl.createBuffer();
const waterIbo = gl.createBuffer();
let terrainIndexCount = 0;
let waterIndexCount = 0;

const stride = 9 * 4;
const aPos = gl.getAttribLocation(prog, 'aPos');
const aNorm = gl.getAttribLocation(prog, 'aNorm');
const aCol = gl.getAttribLocation(prog, 'aCol');
gl.enableVertexAttribArray(aPos);
gl.enableVertexAttribArray(aNorm);
gl.enableVertexAttribArray(aCol);

const uMvp = gl.getUniformLocation(prog, 'uMvp');
const uClipX = gl.getUniformLocation(prog, 'uClipX');
const uClipZ = gl.getUniformLocation(prog, 'uClipZ');
const uAlpha = gl.getUniformLocation(prog, 'uAlpha');
const uDetail = gl.getUniformLocation(prog, 'uDetail');
const uEye = gl.getUniformLocation(prog, 'uEye');

function bindInterleaved(vbo, ibo) {
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, stride, 0);
  gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, stride, 12);
  gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, stride, 24);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
}

// Camera & UI state
const FOV_RAD = Math.PI / 4;
const cam = { yaw: 0.78, pitch: 0.52, dist: 50, target: [16, 13, 16] };
const state = {
  tool: 'dig',
  material: 0,
  radius: 2.4,
  strength: 1.6,
  clipX: 33,
  clipZ: 33,
  showWater: true,
  detail: true,
};

function getCameraVectors() {
  const eye = [
    cam.target[0] + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw),
    cam.target[1] + cam.dist * Math.sin(cam.pitch),
    cam.target[2] + cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw),
  ];
  const f = norm3([cam.target[0] - eye[0], cam.target[1] - eye[1], cam.target[2] - eye[2]]);
  const r = norm3(cross3(f, [0, 1, 0]));
  const u = cross3(r, f);
  return { eye, f, r, u };
}

function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}
function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return [f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0];
}
function lookAt(eye, ctr) {
  const z = norm3([eye[0]-ctr[0], eye[1]-ctr[1], eye[2]-ctr[2]]);
  const x = norm3(cross3([0,1,0], z));
  const y = cross3(z, x);
  return [x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -dot3(x,eye),-dot3(y,eye),-dot3(z,eye),1];
}
function mul4(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return o;
}

function screenToRay(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const nx = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
  const ny = 1 - ((clientY - rect.top) / Math.max(1, rect.height)) * 2;
  const aspect = Math.max(1, rect.width) / Math.max(1, rect.height);
  const tanHalf = Math.tan(FOV_RAD * 0.5);
  const { eye, f, r, u } = getCameraVectors();
  const dir = norm3([
    f[0] + r[0] * nx * aspect * tanHalf + u[0] * ny * tanHalf,
    f[1] + r[1] * nx * aspect * tanHalf + u[1] * ny * tanHalf,
    f[2] + r[2] * nx * aspect * tanHalf + u[2] * ny * tanHalf,
  ]);
  return { eye, dir };
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    gl.viewport(0, 0, w, h);
  }
  draw();
}

function draw() {
  gl.clearColor(0.055, 0.075, 0.105, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);

  const { eye } = getCameraVectors();
  const aspect = canvas.width / Math.max(1, canvas.height);
  const mvp = mul4(perspective(FOV_RAD, aspect, 0.5, 250), lookAt(eye, cam.target));
  gl.uniformMatrix4fv(uMvp, false, mvp);
  gl.uniform1f(uClipX, state.clipX);
  gl.uniform1f(uClipZ, state.clipZ);
  gl.uniform1f(uDetail, state.detail ? 1.0 : 0.0);
  gl.uniform3f(uEye, eye[0], eye[1], eye[2]);

  if (terrainIndexCount > 0) {
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.uniform1f(uAlpha, 1.0);
    bindInterleaved(terrainVbo, terrainIbo);
    gl.drawElements(gl.TRIANGLES, terrainIndexCount, gl.UNSIGNED_INT, 0);
  }

  if (state.showWater && waterIndexCount > 0) {
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.uniform1f(uAlpha, 0.52);
    bindInterleaved(waterVbo, waterIbo);
    gl.drawElements(gl.TRIANGLES, waterIndexCount, gl.UNSIGNED_INT, 0);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }
}

let wasm = null;

function uploadMeshes(lastMs) {
  const mem = wasm.memory.buffer;
  const vPtr = wasm.ts_mesh_verts_ptr();
  const vLen = wasm.ts_mesh_verts_len();
  const iPtr = wasm.ts_mesh_indices_ptr();
  const iLen = wasm.ts_mesh_indices_len();
  gl.bindBuffer(gl.ARRAY_BUFFER, terrainVbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mem, vPtr, vLen), gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, terrainIbo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(mem, iPtr, iLen), gl.DYNAMIC_DRAW);
  terrainIndexCount = iLen;

  const wvPtr = wasm.ts_water_verts_ptr();
  const wvLen = wasm.ts_water_verts_len();
  const wiPtr = wasm.ts_water_indices_ptr();
  const wiLen = wasm.ts_water_indices_len();
  gl.bindBuffer(gl.ARRAY_BUFFER, waterVbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mem, wvPtr, wvLen), gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, waterIbo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(mem, wiPtr, wiLen), gl.DYNAMIC_DRAW);
  waterIndexCount = wiLen;

  const tris = Math.floor(terrainIndexCount / 3).toLocaleString();
  const wtris = Math.floor(waterIndexCount / 3).toLocaleString();
  const timing = lastMs != null ? ` · <b>${lastMs.toFixed(1)} ms</b>` : '';
  document.getElementById('statusPill').innerHTML =
    `<b>${tris}</b> tris · <b>${wtris}</b> water${timing}`;
  draw();
}

function applyToolAt(clientX, clientY) {
  if (!wasm || state.tool === 'orbit') return false;
  const { eye, dir } = screenToRay(clientX, clientY);
  const hit = wasm.ts_raycast(eye[0], eye[1], eye[2], dir[0], dir[1], dir[2], 140.0);
  if (!hit) return false;
  const hp = new Float32Array(wasm.memory.buffer, wasm.ts_hit_ptr(), 3);
  const hx = hp[0], hy = hp[1], hz = hp[2];

  const t0 = performance.now();
  if (state.tool === 'dig') {
    wasm.ts_sculpt_dig(hx, hz, state.radius, state.strength);
  } else if (state.tool === 'raise') {
    wasm.ts_sculpt_raise(hx, hz, state.radius, state.strength, state.material);
  } else if (state.tool === 'cave') {
    wasm.ts_sculpt_carve_cave(hx, Math.max(3.0, hy - state.radius * 0.5), hz, state.radius);
  } else if (state.tool === 'erode') {
    wasm.ts_sculpt_erode(hx, hz, Math.max(2.0, state.radius * 1.4), 160);
  } else if (state.tool === 'water') {
    wasm.ts_add_spring_and_step(hx, hz, Math.max(1.5, state.radius * 0.8), 6);
  }
  const elapsed = performance.now() - t0;
  uploadMeshes(elapsed);
  return true;
}

// Unified pointer handling: single-finger/left-click sculpts or orbits; right-drag or 2-finger pinch always orbits/zooms.
const activePointers = new Map();
let interactionMode = 'none'; // 'orbit' | 'sculpt' | 'pinch'
let lastX = 0, lastY = 0, lastPinchDist = 0, lastSculptTime = 0;

canvas.addEventListener('contextmenu', e => e.preventDefault());

canvas.addEventListener('pointerdown', e => {
  canvas.setPointerCapture(e.pointerId);
  activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (activePointers.size === 2) {
    const pts = [...activePointers.values()];
    lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    lastX = (pts[0].x + pts[1].x) * 0.5;
    lastY = (pts[0].y + pts[1].y) * 0.5;
    interactionMode = 'pinch';
    return;
  }
  lastX = e.clientX;
  lastY = e.clientY;
  const forceOrbit = e.button === 2 || e.altKey || state.tool === 'orbit';
  if (forceOrbit) {
    interactionMode = 'orbit';
  } else {
    interactionMode = 'sculpt';
    lastSculptTime = performance.now();
    applyToolAt(e.clientX, e.clientY);
  }
});

canvas.addEventListener('pointermove', e => {
  if (!activePointers.has(e.pointerId)) return;
  activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (interactionMode === 'pinch' && activePointers.size === 2) {
    const pts = [...activePointers.values()];
    const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    const cx = (pts[0].x + pts[1].x) * 0.5;
    const cy = (pts[0].y + pts[1].y) * 0.5;
    cam.dist = Math.max(12, Math.min(115, cam.dist * (lastPinchDist / Math.max(1, dist))));
    cam.yaw -= (cx - lastX) * 0.007;
    cam.pitch = Math.max(-0.4, Math.min(1.48, cam.pitch + (cy - lastY) * 0.007));
    lastPinchDist = dist; lastX = cx; lastY = cy;
    draw();
    return;
  }
  if (interactionMode === 'orbit') {
    cam.yaw -= (e.clientX - lastX) * 0.008;
    cam.pitch = Math.max(-0.4, Math.min(1.48, cam.pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX; lastY = e.clientY;
    draw();
  } else if (interactionMode === 'sculpt') {
    const now = performance.now();
    if (now - lastSculptTime >= 40) {
      lastSculptTime = now;
      applyToolAt(e.clientX, e.clientY);
    }
  }
});

function endPointer(e) {
  activePointers.delete(e.pointerId);
  if (activePointers.size === 0) interactionMode = 'none';
}
canvas.addEventListener('pointerup', endPointer);
canvas.addEventListener('pointercancel', endPointer);
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  cam.dist = Math.max(12, Math.min(115, cam.dist * (1 + e.deltaY * 0.0012)));
  draw();
}, { passive: false });

// UI wiring
const drawer = document.getElementById('drawer');
let wasCompact = window.innerWidth < 900 || window.innerHeight < 600;
if (wasCompact) drawer.classList.add('collapsed');
function syncResponsiveDrawer() {
  const compact = window.innerWidth < 900 || window.innerHeight < 600;
  if (compact && !wasCompact) drawer.classList.add('collapsed');
  wasCompact = compact;
}
document.getElementById('drawerToggle').addEventListener('click', () => {
  drawer.classList.toggle('collapsed');
});

document.querySelectorAll('.tool-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tool-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.tool = btn.dataset.tool;
    canvas.className = state.tool === 'orbit' ? 'mode-orbit' : 'mode-sculpt';
  });
});

document.querySelectorAll('.mat-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.mat-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.material = Number(btn.dataset.mat);
  });
});

function bindSlider(id, valId, suffix, onChange) {
  const el = document.getElementById(id);
  const val = document.getElementById(valId);
  el.addEventListener('input', () => {
    const v = Number(el.value);
    val.textContent = v.toFixed(1) + suffix;
    onChange(v);
  });
}
bindSlider('brushRadius', 'brushRadiusVal', 'm', v => { state.radius = v; });
bindSlider('brushStrength', 'brushStrengthVal', 'm', v => { state.strength = v; });
bindSlider('clipX', 'clipXVal', 'm', v => { state.clipX = v; draw(); });
bindSlider('clipZ', 'clipZVal', 'm', v => { state.clipZ = v; draw(); });

document.getElementById('showWater').addEventListener('change', e => {
  state.showWater = e.target.checked; draw();
});
document.getElementById('showDetail').addEventListener('change', e => {
  state.detail = e.target.checked; draw();
});

document.getElementById('btnOverview').addEventListener('click', () => {
  cam.yaw = 0.78; cam.pitch = 0.52; cam.dist = 50; cam.target = [16, 13, 16];
  state.clipX = 33; state.clipZ = 33;
  document.getElementById('clipX').value = 33; document.getElementById('clipXVal').textContent = '33.0m';
  document.getElementById('clipZ').value = 33; document.getElementById('clipZVal').textContent = '33.0m';
  draw();
});
document.getElementById('btnCaveSlice').addEventListener('click', () => {
  cam.yaw = 0.35; cam.pitch = 0.24; cam.dist = 36; cam.target = [14, 12, 12];
  state.clipX = 33; state.clipZ = 12.5;
  document.getElementById('clipX').value = 33; document.getElementById('clipXVal').textContent = '33.0m';
  document.getElementById('clipZ').value = 12.5; document.getElementById('clipZVal').textContent = '12.5m';
  draw();
});
document.getElementById('btnReset').addEventListener('click', () => {
  if (!wasm) return;
  const t0 = performance.now();
  wasm.ts_reset();
  uploadMeshes(performance.now() - t0);
});

function handleViewportChange() {
  syncResponsiveDrawer();
  resize();
}
new ResizeObserver(handleViewportChange).observe(document.documentElement);
window.addEventListener('resize', handleViewportChange);
window.addEventListener('orientationchange', () => setTimeout(handleViewportChange, 80));

// Boot WASM
(async () => {
  try {
    const bytes = decodeBase64(WASM_B64);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasm = instance.exports;
    const t0 = performance.now();
    wasm.ts_init_showcase();
    resize();
    uploadMeshes(performance.now() - t0);
    document.getElementById('loader').classList.add('hidden');
  } catch (err) {
    document.getElementById('loader').textContent = 'Failed to start WASM: ' + err;
    console.error(err);
  }
})();
</script>
</body>
</html>
"#;
