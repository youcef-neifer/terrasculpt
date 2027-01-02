# TerraSculpt

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/youcef-neifer/terrasculpt/actions/workflows/ci.yml/badge.svg)](https://github.com/youcef-neifer/terrasculpt/actions/workflows/ci.yml)

**TerraSculpt** is an open-source, CPU-first, engine-agnostic terrain sculpting and geotechnical simulation library written in Rust with a C ABI and header-only C++17 wrapper.

![TerraSculpt 3D Showcase Overview](docs/images/showcase_hero.png)

## Vision

Most real-time diggable terrain engines force a choice between **flat 2D heightmaps** (fast and compact, but no caves, overhangs, or underground strata) and **dense 3D voxel grids** (smooth caves, but heavy RAM usage and inert clay without soil physics).

TerraSculpt bridges that gap by combining:

- **Compact 2.5D Layered Material Interval Stacks (`O(X · Z · K)` RAM)** — **35.7× smaller memory footprint** than dense 3D voxel grids at `1 km × 1 km × 256 m` (`0.5 m` cell), with native geological strata, caves, tunnels, and overhangs.
- **Geotechnical, Hydrological & Erosion Realism** — moisture-aware angle-of-repose slumping, structural overhang collapse with talus rubble spreading, **coupled shallow-water pipe flow + porous Darcy aquifer + sinkhole/cave flooding + 3D volumetric water meshing**, and **multi-strata hydraulic, droplet, and bank-undercutting erosion**.
- **True 3D Surface Quality Without 3D Voxel Bloat** — **On-the-Fly 3D Surface Nets isosurface meshing** (`1.97 ms/chunk`, `0` persistent 3D voxel RAM) directly over 2.5D interval stacks, alongside Smooth and Blocky modes.
- **Zero-Dependency, CPU-Friendly Portability** — pure Rust core (`terrasculpt-core`) plus C/C++17 FFI (`terrasculpt-ffi`) that integrates cleanly into Unreal, Unity, Godot, Bevy, custom C++ engines, or headless servers.

See [ROADMAP.md](ROADMAP.md) for the full phased v2.0 roadmap and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the technical specification.

## Latest Showcase Renders (9-Angle Diagnostic View)

Rendered directly on CPU via `terrasculpt-core`'s zero-dependency headless PNG renderer (`examples/render_png.rs`) with `768×768` 3×3 PCF directional shadow mapping and procedural triplanar `fbm_2d` PBR micro-normals:

![TerraSculpt 9-Angle Diagnostic Contact Sheet](docs/images/showcase_contact_sheet.png)

## Current Capabilities

- **Sculpting & mining brushes:** `RaiseBrush`, `DigBrush`, `FlattenBrush`, `SmoothBrush`, `DepositBrush`, `CarveSphere`, and `CarveCapsule` with hardness resistance and mass conservation.
- **On-the-fly 3D Surface Nets & Chunk LOD:** Watertight 3D isosurface extraction directly over 2.5D interval stacks (`MeshExtractionMode::SurfaceNets`, `ChunkSdfGrid`) with continuous multi-strata material blending, plus Smooth/Blocky modes, Taubin surface fairing, and power-of-two Chunk LOD (`lod = 0..=4`) with border skirts.
- **Coupled hydrology & 3D volumetric water:** Mass-conserving shallow-water virtual-pipe solver (`WaterField`), porous soil infiltration, conservative Darcy lateral aquifer seepage, natural spring emergence, sinkhole/cave-portal drainage & cavern flooding, and closed 3D volumetric Surface Nets water mesh extraction (`WaterField::extract_mesh`).
- **Hydraulic & thermal erosion engine:** Per-material erodibility & weathered sediment mapping (`Limestone`/`Granite` → `Sand`), flux-driven hydraulic erosion & mass-conserving upwind sediment transport (`HydraulicErosionField`), deterministic interactive Lagrangian raindrop brush (`erode_droplets`), and wet river-bank undercutting coupled to overhang collapse (`step_coupled_erosion_and_mechanics`).
- **Moisture-aware geotechnical mechanics:** Localized angle-of-repose slumping (open surface and underground cave floors), overhang structural collapse with talus cone rubble dispersion, and an abstract `MoistureField` trait (`UniformMoisture`, `WaterTableMoisture`, `WaterField`).
- **Interactive showcase & headless CPU renderer:** Self-contained mobile-responsive WebGL viewer (`examples/showcase.rs`) with cutaway sliders, dynamic water cross-section caps, and PBR micro-normal shading, plus a zero-dependency headless CPU PNG renderer (`examples/render_png.rs`) with 3×3 PCF directional shadows and 9-angle contact sheets.
- **Engine-agnostic C/C++17 integration:** Zero dependencies in `terrasculpt-core`, with C ABI (`include/terrasculpt.h`) and header-only C++17 RAII (`include/terrasculpt.hpp`) wrappers.

## Single-Core CPU & Memory Benchmarks

Reproducible zero-dependency benchmark suite (`cargo run --release -p terrasculpt-core --example bench_suite`):

| Benchmark (Single CPU Core, Release Build) | TerraSculpt | Baseline / Notes |
| :--- | :---: | :--- |
| **Memory: `1 km × 1 km × 256 m` @ `0.5 m`** | **328.6 MB** | **11,718.8 MB** dense 3D voxels @ 6 B/voxel (**35.7× smaller**) |
| **Memory: `64×64` showcase (`32³ m` @ `0.5 m`)** | **344.5 KB** | **1,536.0 KB** dense 3D voxels (**4.5× smaller**, avg 5.18 intervals/col) |
| **On-the-Fly 3D Surface Nets Meshing** | **1.97 ms/chunk** | **1.30 M tris/sec**, 0 persistent 3D RAM |
| **`CarveSphere` Sculpt (`r = 3.5 m`)** | **0.27 ms** | Local 2.5D interval CSG |
| **`WaterField::step` (`64×64` full hydrology)** | **0.34 ms** | Shallow-water pipes + infiltration + Darcy aquifer + cave flooding |
| **`WaterField::extract_mesh` (3D volumetric)** | **2.96 ms** | Closed 3D Surface Nets water surface & cavern pools |
| **`HydraulicErosionField::step` (`64×64`)** | **0.24 ms** | Flux-driven erosion + mass-conserving upwind sediment transport |

## Quick Start

```bash
# Run formatting, lints, and Rust unit tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Run the single-core CPU & memory benchmark suite
cargo run --release -p terrasculpt-core --example bench_suite

# Build and run the C++17 integration smoke test
cargo build -p terrasculpt-ffi
g++ -std=c++17 -Wall -Wextra -Werror -Iinclude examples/cpp/smoke_test.cpp target/debug/libterrasculpt_ffi.a -lpthread -ldl -lm -o target/cpp_smoke_test
./target/cpp_smoke_test

# Generate the 64x64 (@ 0.5 m) interactive 3D showcase (.obj/.mtl + mobile-responsive WebGL viewer)
cargo run --release -p terrasculpt-core --example showcase -- --out-dir target/showcase

# Build the interactive live-sculpting WASM playground (Dig, Elevate, Cave, Erode, Water)
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown -p terrasculpt-wasm
cargo run --release -p terrasculpt-wasm --example build_playground

# Render headless CPU PNG screenshots and a 3x3 diagnostic contact sheet
cargo run --release -p terrasculpt-core --example render_png -- --out-dir target/showcase/screenshots --contact-sheet --width 1440 --height 810

# Start the zero-dependency MCP stdio server for interactive sculpting & multi-angle PNG inspection
cargo run --release -p terrasculpt-mcp
```

Open `target/showcase/terrasculpt_playground.html` in any desktop or mobile browser to interactively **Dig**, **Elevate**, **Carve Caves**, **Droplet Erode**, and **Pour Water** in real time via WebAssembly, or open `target/showcase/terrasculpt_viewer.html` for the static exported showcase.

For automated visual inspection and tooling, `terrasculpt-mcp` exposes a JSON-RPC 2.0 stdio MCP server with `load_scene`, `get_scene_info`, `sculpt`, `render_view`, `render_turnaround` (6-angle contact sheet), and `render_diagnostic` (`shaded` | `wireframe` | `normals` strip), returning base64 `image/png` blocks directly.

## Roadmap & Project Status

TerraSculpt is in active development. Follow our phased roadmap in [ROADMAP.md](ROADMAP.md) and track iterative issues and pull requests on [GitHub Issues](https://github.com/youcef-neifer/terrasculpt/issues).

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before opening an issue or pull request.

## Security

If you discover a security vulnerability, please follow the reporting instructions in [SECURITY.md](SECURITY.md).

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
