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
- **`angle_of_repose`:** Maximum stable slope angle for loose materials (e.g., ~34° for dry sand, steeper for wet clay, ~90° for solid rock).
- **`density`:** Used for mass conservation and debris metadata.

### 3.3 Sculpting & CSG Operations
Sculpting tools operate through an abstract `SculptOp` interface:
- **Surface ops:** `Raise`, `Dig`, `Flatten`, `Smooth`, `Deposit` (adding material onto the top surface or floor).
- **Volumetric/CSG ops:** `CarveSphere`, `CarveCapsule` (for continuous mine shafts and tunnels).
- **Mass conservation:** Excavation operations can return the removed material volume per `MaterialId` so callers can deposit that earth elsewhere to build mounds or mountains.

### 3.4 Localized Multiscale Soil Dynamics & Destructibility
Inspired by multiscale earthmoving models, physical relaxation runs **only in the local dirty neighborhood** of recent edits:
1. **Slumping (thermal / angle-of-repose relaxation):** Loose surface intervals exceeding their material's `angle_of_repose` transfer material to lower neighboring columns.
2. **Overhang stability & collapse:** Carved ceilings and overhangs whose unsupported span exceeds their material's `cohesion` threshold detach from the column stack and emit structured `CollapseEvent` records through an abstract callback/event stream—allowing host engines to spawn debris or rigid bodies without coupling `terrasculpt-core` to any physics engine.

### 3.5 Engine-Agnostic Surface Extraction & Queries
- **`MeshSink` / `MeshBuffer`:** Outputs standard indexed triangle buffers (`positions`, `normals`, `material_ids`, `material_weights`, `indices`) per dirty chunk.
- **Spatial queries:** `sample_material(x, y, z)`, `is_solid(x, y, z)`, `surface_height(x, z)`, and `raycast(origin, dir, max_dist)` for interactive brush targeting and collision integration.

---

## 4. Workspace Layout & Language Strategy

TerraSculpt is implemented once in **Rust** for memory safety, data-race-free parallel chunk processing, and clean cross-compilation (including WebAssembly), and exposed to C/C++ and game engines via a thin FFI crate:

```text
terrasculpt/
├── Cargo.toml
├── docs/
│   └── ARCHITECTURE.md
└── crates/
    ├── terrasculpt-core/   # Pure Rust core library (no GPU/renderer deps)
    └── terrasculpt-ffi/    # C ABI (terrasculpt.h via cbindgen) + C++ wrapper (terrasculpt.hpp)
```

---

## 5. Research & Technical References

- **Galin, E., Guérin, E., Peytavie, A., Cordonnier, G., Cani, M.-P., Benes, B., & Gain, J. (2019).** *A Review of Digital Terrain Modeling.* Computer Graphics Forum (Eurographics STAR) — layered material stacks and run-length encoded 2.5D terrain representations.
- **Peytavie, A., Galin, E., Grosjean, J., & Merillou, S. (2009).** *Arches: a Framework for Modeling Complex Terrains.* Computer Graphics Forum — discrete material stacks with air intervals for overhangs, caves, and arches.
- **Paris, A., Galin, E., Peytavie, A., Guérin, E., & Gain, J. (2019).** *Terrain Amplification with Implicit 3D Features.* ACM Transactions on Graphics — combining lightweight base terrain with localized implicit 3D features.
- **Servin, M., & Berglund, T. (2021).** *A Multiscale Model of Terrain Dynamics for Real-Time Earthmoving.* (`arXiv:2011.00459`) — real-time localized soil digging resistance, displacement, and mass-conserving earthmoving.
