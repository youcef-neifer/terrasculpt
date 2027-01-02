# TerraSculpt Architecture

## 1. Design Goals

**TerraSculpt** is an open-source, engine-agnostic terrain sculpting library focused specifically on **creating, elevating, digging, and mining earth** with realistic material connections and fast destructibility.

Key design constraints:
- **No dense 3D voxel grids:** Avoid $O(N^3)$ memory and compute overhead while still supporting **caves, tunnels, overhangs, and mountains**.
- **Connected, realistic materials:** Model geological strata (`topsoil`, `sand`, `clay`, `rock`, `ore`, `bedrock`) with physical properties (hardness, cohesion, angle of repose) that govern how easily earth digs, slumps, or collapses.
- **CPU-first performance:** Designed to run smoothly on multi-core CPUs via localized dirty-chunk updates without requiring a dedicated GPU.
- **Strict renderer & engine abstraction:** `terrasculpt-core` has zero graphics or physics engine dependencies. External engines (C++, Godot, Unreal, Unity, Bevy, WebGL/WASM) integrate through clean data buffers and a stable C ABI.

---

## 2. Terrain Representation: Layered Material Stacks (2.5D Intervals)

Rather than storing a dense 3D grid of voxels or limiting the world to a single-value 2D heightmap, TerraSculpt uses a **Chunked 2D Grid of Layered Material Intervals** (a run-length encoded 2.5D column stack):

- Each `(x, z)` column stores an ordered list of continuous vertical spans:
  ```text
  Interval { y_min: f32, y_max: f32, material: MaterialId }
  ```
- **Air gaps** are implicit gaps between consecutive solid intervals (or explicit air intervals during intermediate operations).
- **Invariants per column:**
  1. Intervals are strictly sorted by `y_min`.
  2. Intervals never overlap (`prev.y_max <= next.y_min`).
  3. Adjacent intervals with the same `MaterialId` and touching boundaries (`prev.y_max == next.y_min`) are coalesced.
  4. Zero-thickness intervals (`y_max <= y_min`) are discarded.

### Why This Representation

| Property | 2D Heightmap | Dense 3D Voxels | Layered Material Stacks (TerraSculpt) |
| :--- | :--- | :--- | :--- |
| Memory complexity | $O(N^2)$ | $O(N^3)$ | $O(N^2 \cdot k)$, typically $k \in [2, 6]$ |
| Caves, tunnels & overhangs | No | Yes | **Yes** (interval split creates floor + air gap + ceiling) |
| Vertical precision | Continuous (`f32`) | Discrete grid | **Continuous (`f32`)** — smooth slopes, no staircasing |
| Geological strata | Awkward | Expensive | **Native** (each stratum is a stacked interval) |
| Local slumping / erosion | Easy | Expensive | **Fast** (2D column neighborhood pass) |

---

## 3. Core Subsystems

```text
+-------------------------------------------------------------------+
|  Language & Engine Bindings (optional, thin)                      |
|  C ABI (terrasculpt.h) | C++ (terrasculpt.hpp) | WASM | Engines   |
+-------------------------------------------------------------------+
|  terrasculpt-core (Pure Rust, zero renderer/physics lock-in)      |
|                                                                   |
|  1. Storage:     Chunked 2D grid of ColumnStack + dirty tracking  |
|  2. Materials:   MaterialRegistry (hardness, cohesion, repose)    |
|  3. Sculpting:   Brush & CSG ops (Raise, Dig, Tunnel, Deposit)    |
|  4. Mechanics:   Local angle-of-repose slumping & overhang collapse|
|  5. Extraction:  Abstract MeshSink + Raycast & Solidity queries   |
+-------------------------------------------------------------------+
```

### 3.1 Chunked World Storage
- The world is partitioned into fixed-size 2D chunks (e.g., `16 x 16` or `32 x 32` columns) stored in a sparse map indexed by `(chunk_x, chunk_z)`.
- Every mutation marks affected chunks (and border neighbors when touching chunk edges) as **dirty** so meshing and physics only process changed regions.

### 3.2 Material Registry
Each `MaterialId` maps to physical properties in `MaterialRegistry`:
- **`hardness` (dig resistance):** Scales how much material a dig/mine operation removes per pass (soft soil excavates rapidly; granite resists).
- **`cohesion`:** Determines how wide an unsupported span (cave ceiling or cliff overhang) can remain stable before collapsing.
- **`angle_of_repose`:** Maximum stable slope angle for loose materials (e.g., ~34° for dry sand, steeper for damp sand or clay, ~90° for solid rock).
- **`density`:** Used for mass conservation and debris metadata.
- **`porosity` & `wet_cohesion_delta`:** Moisture-response profile powering `effective_cohesion(moisture)`, `effective_repose_deg(moisture)`, and `effective_max_slope_tan(moisture)`. Porous granular materials (e.g., damp sand) gain capillary cohesion at moderate moisture before weakening when saturated, whereas cohesive clays soften monotonically when waterlogged and solid rock stays unaffected.

### 3.3 Sculpting & CSG Operations
Sculpting tools operate through an abstract `SculptOp` interface:
- **Surface ops:** `RaiseBrush`, `DigBrush`, `FlattenBrush`, `SmoothBrush`, `DepositBrush` (adding material onto the top surface or cave floor).
- **Volumetric/CSG ops:** `CarveSphere`, `CarveCapsule` (for continuous mine shafts and tunnels).
- **Mass conservation:** Excavation operations return removed material volume per `MaterialId` so callers can deposit that earth elsewhere to build mounds or mountains.

### 3.4 Localized Multiscale Soil Dynamics & Destructibility
Inspired by multiscale earthmoving models, physical relaxation runs **only in the local dirty neighborhood** of recent edits:
1. **Slumping (thermal / angle-of-repose relaxation):** Loose surface intervals exceeding their material's effective repose angle transfer material to lower neighboring columns while conserving total volume.
2. **Overhang stability, collapse & talus cones:** Carved ceilings and overhangs whose unsupported span exceeds their material's effective cohesion threshold detach from the column stack and emit structured `CollapseEvent` records through an abstract `MechanicsHook` callback—allowing host engines to spawn debris or rigid bodies without coupling `terrasculpt-core` to any physics engine. When `CollapseConfig::settle_as_rubble` is enabled, collapsed volume disperses across the impact column and lower 4-connected neighbors (`CollapseConfig::rubble_spread`) into natural talus cones while respecting neighbor headroom and conserving 100% of total volume.
3. **Abstract moisture coupling (`MoistureField`):** Callers can supply any spatial moisture source (rainfall maps, rivers, groundwater) via `MoistureField::sample(x, y, z) -> f32` (with built-in `UniformMoisture` and `WaterTableMoisture`) to `relax_slumping_with_moisture`, `resolve_overhang_collapse_with_moisture`, and `step_mechanics_with_moisture`. Default dry entry points delegate to `UniformMoisture::DRY`.

### 3.5 Engine-Agnostic Surface Extraction & Queries
- **`MeshSink` / `MeshBuffer`:** Outputs standard indexed triangle buffers (`MeshVertex` with `position`, `normal`, `material`, `blend_material`, `blend_weight`, plus triangle `indices`) per dirty chunk.
- **Extraction modes (`MeshingConfig`):**
  - `MeshExtractionMode::Smooth`: Connected-component corner height clustering across neighboring columns (preserving sharp cliff discontinuities and cave ceilings), smooth finite-difference per-vertex normals, multi-strata slope fin suppression, and horizontal XZ wall corner beveling (`wall_smoothing`, default `0.25`) with smooth per-vertex diagonal wall normals so carved caves and quarry cliffs avoid 90-degree staircase edges while remaining watertight.
  - `MeshExtractionMode::Stepped`: Direct flat-topped column faces for debugging or stylized rendering.
- **Power-of-two Chunk LOD & mixed-LOD border skirts:** `MeshingConfig::with_lod(0..=MAX_MESH_LOD)` steps extraction by `1, 2, 4, 8, or 16` columns per chunk with LOD-strided corner/normal sampling and exact equal-LOD border alignment. Optional downward perimeter skirts (`MeshingConfig::with_border_skirt(depth)`) hide T-junction cracks where adjacent chunks are extracted at different LODs.
- **Non-uniform material blending:** Deterministic 2D value noise and multi-octave fBm (`math::value_noise_2d`, `math::fbm_2d`) modulate per-corner secondary material weights so transitions between adjacent strata follow organic, irregular boundaries without per-column sawtooth artifacts.
- **Spatial queries:** `sample_material(x, y, z)`, `is_solid(x, y, z)`, `surface_height(x, z)`, `aabb_intersects_solid(min, max)`, and `raycast(origin, dir, max_dist)` for interactive brush targeting and collision integration.

### 3.6 Pluggable Physics Formula Architecture
To satisfy both **real-time game workloads** (fast, tunable, predictable) and **physically rigorous Earth-science / geotechnical simulations** (SI-calibrated continuum and hydrological laws) without forcing one model on everyone, physical laws in `terrasculpt-core` follow a **trait-based formula injection** pattern (extending the existing `MoistureField` and `MechanicsHook` design):
- **Default fast models:** Ship zero-overhead built-in implementations for interactive sculpting, slumping, overhang collapse, lightweight multi-layer free-surface/subsurface hydrology, and hydraulic/droplet erosion.
- **Custom & SI formula plugins:** Callers can inject custom implementations of domain traits—such as slope stability (angle-of-repose vs. Mohr–Coulomb with overburden stress and pore-water pressure), overhang stability (span heuristic vs. roof-thickness/tensile beam), erosion transport (heuristic capacity vs. Stream Power / Shields critical shear stress), and hydraulic flow/resistance (replacing the legacy 2D virtual-pipe shallow-water approximation with a fast, lightweight, momentum- and bed-friction-aware multi-layer hydrological model supporting Manning's $n$ and multi-stratum aquitards)—directly into the same `TerrainWorld` and `WaterField` simulation loop.

### 3.7 Persistence & Chunk-Delta Undo/Redo
Persistence and edit history are intentionally decoupled for speed and low memory overhead:
- **Latest-State Persistence:** World serialization saves and restores the **latest world snapshot** (compact binary encoding of allocated chunks, `ColumnStack` intervals, and optional `WaterField` state) so games and long-running simulations can checkpoint cleanly.
- **Modified-Chunk Undo/Redo:** The Undo/Redo history stack never clones the entire world. Instead, each edit transaction snapshots **only the chunks modified** by that operation (pre-edit and post-edit chunk deltas), allowing instant backward/forward history traversal with minimal memory footprint.
- **Dirty-Region AABBs:** Sculpting, mechanics, and erosion passes report modified world-space `Aabb` bounds alongside dirty chunk coordinates so host engines can incrementally refresh collision meshes, NavMesh tiles, and foliage placement.

---

## 4. Workspace Layout & Language Strategy

TerraSculpt is implemented once in **Rust** for memory safety, data-race-free parallel chunk processing, and clean cross-compilation (including WebAssembly), and exposed to C/C++, browsers, and automated visual-inspection tooling via thin workspace crates:

```text
terrasculpt/
├── Cargo.toml
├── docs/
│   └── ARCHITECTURE.md
├── include/
│   ├── terrasculpt.h           # Stable C ABI header
│   └── terrasculpt.hpp         # Header-only C++17 RAII wrapper
├── examples/
│   └── cpp/
│       └── smoke_test.cpp      # End-to-end C++17 integration smoke test
└── crates/
    ├── terrasculpt-core/       # Pure Rust core library (no GPU/renderer deps)
    │   └── examples/
    │       ├── showcase.rs     # 64x64 @ 0.5m .obj/.mtl + WebGL viewer
    │       ├── render_png.rs   # Headless CPU PNG renderer & contact sheets
    │       └── bench_suite.rs  # Reproducible CPU & memory benchmarks
    ├── terrasculpt-ffi/        # C ABI cdylib/staticlib crate
    ├── terrasculpt-wasm/       # Zero-dependency WebAssembly bridge & playground
    └── terrasculpt-mcp/        # Zero-dependency MCP stdio server for visual inspection
```

---

## 5. Research & Technical References

- **Galin, E., Guérin, E., Peytavie, A., Cordonnier, G., Cani, M.-P., Benes, B., & Gain, J. (2019).** *A Review of Digital Terrain Modeling.* Computer Graphics Forum (Eurographics STAR) — layered material stacks and run-length encoded 2.5D terrain representations.
- **Peytavie, A., Galin, E., Grosjean, J., & Merillou, S. (2009).** *Arches: a Framework for Modeling Complex Terrains.* Computer Graphics Forum — discrete material stacks with air intervals for overhangs, caves, and arches.
- **Paris, A., Galin, E., Peytavie, A., Guérin, E., & Gain, J. (2019).** *Terrain Amplification with Implicit 3D Features.* ACM Transactions on Graphics — combining lightweight base terrain with localized implicit 3D features.
- **Servin, M., & Berglund, T. (2021).** *A Multiscale Model of Terrain Dynamics for Real-Time Earthmoving.* (`arXiv:2011.00459`) — real-time localized soil digging resistance, displacement, and mass-conserving earthmoving.
