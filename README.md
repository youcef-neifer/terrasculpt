# TerraSculpt

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/youcef-neifer/terrasculpt/actions/workflows/ci.yml/badge.svg)](https://github.com/youcef-neifer/terrasculpt/actions/workflows/ci.yml)

**TerraSculpt** is an open-source ground and terrain sculpting project designed to make creating, elevating, and digging earth simple, intuitive, and fast.

## Vision

Traditional terrain tools often make basic ground shaping—raising hills, carving trenches, digging pits, and blending soil—harder than it needs to be. TerraSculpt focuses specifically on **ground creation and manipulation**, prioritizing:

- **Effortless elevation & digging** — responsive, intuitive tools for raising and carving earth.
- **Clean, open architecture** — modular design built for contributors and experimentation.
- **CPU-friendly workflows** — accessible development and rendering without requiring specialized GPU hardware.

## Architecture

TerraSculpt uses a **Layered Material Stack (2.5D interval)** representation in a pure Rust core (`terrasculpt-core`) with a C ABI and header-only C++17 wrapper (`terrasculpt-ffi`). This enables caves, tunnels, overhangs, mountains, geological strata, and localized destructibility without the memory overhead of dense 3D voxel grids.

### Key Capabilities

- **Sculpting & mining brushes:** `RaiseBrush`, `DigBrush`, `FlattenBrush`, `SmoothBrush`, `DepositBrush`, `CarveSphere`, and `CarveCapsule` with hardness resistance and mass conservation.
- **Moisture-aware soil mechanics:** Localized angle-of-repose slumping, overhang structural collapse with talus cone rubble dispersion (`CollapseConfig::rubble_spread`), and an abstract `MoistureField` trait (`UniformMoisture`, `WaterTableMoisture`).
- **Smooth organic meshing, Chunk LOD & XZ wall smoothing:** `MeshExtractionMode::Smooth` with connected-component corner height clustering, smooth per-vertex normals, horizontal XZ wall beveling (`wall_smoothing`) for rounded caves and quarry walls, power-of-two Chunk LOD (`lod = 0..=4`) with optional mixed-LOD border skirts (`border_skirt_depth`), and deterministic fBm-modulated secondary material blend weights.
- **Engine-agnostic C/C++17 integration:** Zero renderer/physics dependencies in `terrasculpt-core`, with full C ABI (`include/terrasculpt.h`) and header-only C++17 RAII (`include/terrasculpt.hpp`) parity for smooth meshing, LOD, blend weights, and water-table mechanics.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical specification.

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

# Generate the 64x64 (@ 0.5 m) 3D terrain showcase (.obj/.mtl + procedural triplanar WebGL viewer)
cargo run -p terrasculpt-core --example showcase -- --out-dir target/showcase
```

Open `target/showcase/terrasculpt_viewer.html` in a browser (or serve `target/showcase` over HTTP) to inspect the terrain with orbit/zoom controls, X/Z cutaway slice sliders, translucent water-table toggle, and procedural triplanar shading toggle.

## Project Status

TerraSculpt is in active development. Milestones and tasks are tracked iteratively via [GitHub Issues](https://github.com/youcef-neifer/terrasculpt/issues).

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before opening an issue or pull request.

## Security

If you discover a security vulnerability, please follow the reporting instructions in [SECURITY.md](SECURITY.md).

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
