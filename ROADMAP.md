# TerraSculpt Roadmap

This roadmap outlines the engineering milestones guiding **TerraSculpt** from its current 2.5D Layered Material Interval Stack core toward a **hybrid on-the-fly 3D isosurface mesher**, **physically coupled water simulation**, and **multi-strata hydraulic & thermal erosion**—while preserving its **Apache-2.0**, **zero-dependency**, **CPU-first**, and **engine-agnostic** Rust + C/C++17 architecture.

Work is delivered iteratively through small, focused GitHub issues and pull requests.

---

## Completed Foundation (v0.1 – v0.9)

- [x] **2.5D Layered Material Interval Stack Core (`terrasculpt-core`)**: Chunked column stacks supporting arbitrary caves, tunnels, overhangs, and ordered geological strata (`O(X · Z · K)` memory).
- [x] **Sculpting & Mining Brushes**: `RaiseBrush`, `DigBrush`, `FlattenBrush`, `SmoothBrush`, `DepositBrush`, `CarveSphere`, and `CarveCapsule` with material hardness resistance and mass conservation.
- [x] **Geotechnical Soil Mechanics**: Moisture-aware angle-of-repose slumping (surface & underground cave floors), overhang structural collapse, mass-conserving talus cone rubble spreading, and abstract `MoistureField` (`UniformMoisture`, `WaterTableMoisture`).
- [x] **Smooth Organic Meshing & LOD**: Connected-component corner height clustering, curvature-aligned quad diagonals, global-ring interior vertical wall subdivision, watertight volume-preserving Taubin surface fairing (`fair_mesh_buffer`), power-of-two Chunk LOD (`lod = 0..=4`) with mixed-LOD border skirts, and fBm-modulated material blending.
- [x] **Engine-Agnostic C/C++17 FFI (`terrasculpt-ffi`)**: Zero-dependency C ABI (`include/terrasculpt.h`) and header-only C++17 RAII wrapper (`include/terrasculpt.hpp`).
- [x] **Interactive 3D Showcase & Headless CPU PNG Backend**: Mobile-responsive WebGL viewer (`examples/showcase.rs`) and zero-dependency pure-Rust 9-angle diagnostic PNG renderer (`examples/render_png.rs`).

---

## Phase 1 — Hybrid On-the-Fly 3D Surface Nets Isosurface Mesher

*Goal: Eliminate 2.5D XZ grid-staircase topology on curved cave portals, circular sinkholes, and steep diagonal rims—matching 3D voxel smoothness while keeping 2.5D interval-stack memory (10–50× smaller than dense 3D voxel grids) and full geotechnical physics.*

- [x] **1.1 — Continuous 3D SDF Evaluator (`sdf.rs`)**: Pure-function signed distance evaluator over `TerrainWorld` 2.5D interval stacks (vertical signed distance to interval roofs/floors + smooth horizontal blending across neighbor columns) with zero persistent 3D voxel storage.
- [x] **1.2 — Transient Chunk SDF Scratch Grid (`ChunkSdfGrid`)**: Temporary padded `(N+3) × H × (N+3)` scratch slice allocated only during chunk meshing, auto-bounded to the chunk's active `[min_y..max_y]` elevation band.
- [x] **1.3 — Surface Nets Isosurface Extractor (`MeshExtractionMode::SurfaceNets`)**: One vertex per sign-changing 3D cell at the weighted centroid of edge zero-crossings, watertight curvature-aligned quads, analytical `∇SDF` vertex normals, and projected strata material blend weights.
- [x] **1.4 — Seamless Cross-Chunk Stitching & LOD**: Single-owner boundary quads + padded halo sampling for crack-free chunk borders and power-of-two LOD stepping.
- [x] **1.5 — Showcase, CPU PNG Renderer & FFI Integration**: Wire `SurfaceNets` into `showcase.rs`, `render_png.rs`, and `terrasculpt-ffi`, and refresh `README.md` showcase renders.

---

## Phase 2 — Realistic Water Simulation (Surface Runoff, Infiltration & Cave Flooding)

*Goal: Replace the static flat water plane with a physically coupled, mass-conserving hydrological simulation.*

- [x] **2.1 — Shallow-Water Pipe-Model Grid (`WaterField`)**: Per-column surface water depth `d(x, z)`, outflow flux pipes (`f_L, f_R, f_T, f_B`), velocity field `(u, v)`, rainfall/spring sources, and evaporation—pure CPU and mass-conserving.
- [x] **2.2 — Infiltration, Seepage & Dynamic Aquifer**: Surface water infiltrates porous strata (`Sand > Topsoil > Clay > Limestone > Granite`), dynamically driving subsurface moisture and local water-table height; springs emerge where the aquifer intersects carved walls.
- [x] **2.3 — Sinkhole Drainage & Underground Cave Flooding**: Surface runoff entering sinkholes or cave portals drains into lower interval voids, pooling realistically on cave floors and filling underground caverns.
- [x] **2.4 — Water Surface Mesh Extraction & Showcase Integration**: Extract flow-annotated water meshes (streams, surface pools, flooded cavern pools) and refresh `README.md` renders.

---

## Phase 3 — Hydraulic & Thermal Erosion Engine

*Goal: Let water and gravity naturally carve valleys, gullies, riverbeds, alluvial fans, and weathered cliffs across multi-strata geology.*

- [x] **3.1 — Material Erodibility & Sediment Mapping**: Extend `MaterialProperties` with `erodibility`, `dissolution_rate`, `deposition_rate`, and `sediment_material` (e.g., eroded rock → gravel/sand; eroded soil → alluvium/silt).
- [x] **3.2 — Flux-Driven Hydraulic Erosion & Sediment Transport**: Coupled to Phase 2's shallow-water velocity field: erode top strata by material hardness, advect suspended sediment downstream, and deposit alluvial fans where flow slows or pools.
- [x] **3.3 — Interactive Droplet Erosion Brush**: Fast Lagrangian raindrop erosion pass for carving alpine ridges, rills, and canyons in milliseconds on CPU.
- [x] **3.4 — Wet Thermal Weathering & Bank Undercutting**: High-velocity flow and saturated banks undercut cliffs and cave walls, coupling directly into TerraSculpt's overhang collapse and talus rubble spreading.

---

## Phase 4 — Visual Polish, Benchmarks & Engine Integration

- [x] **4.1 — Showcase Lighting & Surface Fidelity**: Directional shadow mapping, procedural PBR triplanar normal/roughness detail, water flow shading, and refreshed `README.md` renders.
- [x] **4.2 — CPU & Memory Benchmark Suite (`examples/bench_suite.rs`)**: Reproducible zero-dependency benchmarks comparing TerraSculpt (2.5D + Surface Nets + Water/Erosion) against dense 3D voxel grids in RAM and ms/chunk.
- [x] **4.3 — C/C++17 FFI Parity & Examples**: Expose `SurfaceNets`, `WaterField`, and Hydraulic Erosion in `terrasculpt.h` / `terrasculpt.hpp` with end-to-end C++17 examples.
