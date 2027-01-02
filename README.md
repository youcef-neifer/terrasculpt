# TerraSculpt

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/youcef-neifer/terrasculpt/actions/workflows/ci.yml/badge.svg)](https://github.com/youcef-neifer/terrasculpt/actions/workflows/ci.yml)

**TerraSculpt** is an open-source, CPU-first, engine-agnostic terrain sculpting and geotechnical simulation library written in Rust with a C ABI and header-only C++17 wrapper.

![TerraSculpt 3D Showcase Overview](docs/images/showcase_hero.png)

## Vision

Most real-time diggable terrain engines force a choice between **flat 2D heightmaps** (fast and compact, but no caves, overhangs, or underground strata) and **dense 3D voxel grids** (smooth caves, but heavy RAM usage and inert clay without soil physics).

TerraSculpt bridges that gap by combining:

- **Compact 2.5D Layered Material Interval Stacks (`O(X · Z · K)` RAM)** — 10–50× smaller memory footprint than dense 3D voxel grids, with native geological strata, caves, tunnels, and overhangs.
- **Geotechnical & Hydrological Realism** — moisture-aware angle-of-repose slumping, structural overhang collapse with talus rubble spreading, and an upcoming roadmap for **realistic shallow-water flow, aquifer seepage, cave flooding, and multi-strata hydraulic erosion**.
- **True 3D Surface Quality Without 3D Voxel Bloat** — moving from smoothed 2.5D meshing with watertight Taubin fairing toward an **on-the-fly 3D Surface Nets isosurface mesher** directly over 2.5D interval stacks.
- **Zero-Dependency, CPU-Friendly Portability** — pure Rust core (`terrasculpt-core`) plus C/C++17 FFI (`terrasculpt-ffi`) that integrates cleanly into Unreal, Unity, Godot, Bevy, custom C++ engines, or headless servers.

See [ROADMAP.md](ROADMAP.md) for the full phased v2.0 roadmap and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the technical specification.

## Latest Showcase Renders (9-Angle Diagnostic View)

Rendered directly on CPU via `terrasculpt-core`'s zero-dependency headless PNG renderer (`examples/render_png.rs`):

![TerraSculpt 9-Angle Diagnostic Contact Sheet](docs/images/showcase_contact_sheet.png)

## Current Capabilities

- **Sculpting & mining brushes:** `RaiseBrush`, `DigBrush`, `FlattenBrush`, `SmoothBrush`, `DepositBrush`, `CarveSphere`, and `CarveCapsule` with hardness resistance and mass conservation.
- **Moisture-aware geotechnical mechanics:** Localized angle-of-repose slumping (both open surface and underground cave floors), overhang structural collapse with talus cone rubble dispersion (`CollapseConfig::rubble_spread`), and an abstract `MoistureField` trait (`UniformMoisture`, `WaterTableMoisture`).
- **High-quality smooth meshing & Chunk LOD:** `MeshExtractionMode::Smooth` with connected-component corner height clustering, curvature-aligned quad diagonals, global-ring vertical wall subdivision, watertight volume-preserving Taubin surface fairing (`fair_mesh_buffer` / `MeshingConfig::surface_smoothing`), horizontal XZ wall beveling (`wall_smoothing`), power-of-two Chunk LOD (`lod = 0..=4`) with mixed-LOD border skirts, and fBm-modulated secondary material blend weights.
- **Interactive mobile-responsive showcase & headless CPU renderer:** Self-contained WebGL viewer (`examples/showcase.rs`) with touch orbit/pinch-zoom, cutaway sliders, and translucent water-table toggle, plus a zero-dependency headless CPU PNG renderer (`examples/render_png.rs`) supporting 9 camera presets, 3×3 contact sheets, and shaded/wireframe/normals diagnostic modes.
- **Engine-agnostic C/C++17 integration:** Zero renderer/physics dependencies in `terrasculpt-core`, with full C ABI (`include/terrasculpt.h`) and header-only C++17 RAII (`include/terrasculpt.hpp`) parity.

## Quick Start

```bash
# Run formatting, lints, and Rust unit tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Build and run the C++17 integration smoke test
cargo build -p terrasculpt-ffi
g++ -std=c++17 -Wall -Wextra -Werror -Iinclude examples/cpp/smoke_test.cpp target/debug/libterrasculpt_ffi.a -lpthread -ldl -lm -o target/cpp_smoke_test
./target/cpp_smoke_test

# Generate the 64x64 (@ 0.5 m) interactive 3D showcase (.obj/.mtl + mobile-responsive WebGL viewer)
cargo run --release -p terrasculpt-core --example showcase -- --out-dir target/showcase

# Render headless CPU PNG screenshots and a 3x3 diagnostic contact sheet
cargo run --release -p terrasculpt-core --example render_png -- --out-dir target/showcase/screenshots --contact-sheet --width 1440 --height 810
```

Open `target/showcase/terrasculpt_viewer.html` in a browser (or serve `target/showcase` over HTTP) to inspect the terrain interactively with orbit/zoom controls, X/Z cutaway slice sliders, translucent water-table toggle, and procedural triplanar shading toggle.

## Roadmap & Project Status

TerraSculpt is in active development. Follow our phased roadmap in [ROADMAP.md](ROADMAP.md) and track iterative issues and pull requests on [GitHub Issues](https://github.com/youcef-neifer/terrasculpt/issues).

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before opening an issue or pull request.

## Security

If you discover a security vulnerability, please follow the reporting instructions in [SECURITY.md](SECURITY.md).

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
