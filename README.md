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

TerraSculpt uses a **Layered Material Stack (2.5D interval)** representation in a pure Rust core (`terrasculpt-core`) with a C ABI and C++ header wrapper (`terrasculpt-ffi`). This enables caves, tunnels, overhangs, mountains, geological strata, and localized destructibility without the memory overhead of dense 3D voxel grids.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical specification.

## Project Status

TerraSculpt is in active early development. Milestones and tasks are tracked iteratively via [GitHub Issues](https://github.com/youcef-neifer/terrasculpt/issues).

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before opening an issue or pull request.

## Security

If you discover a security vulnerability, please follow the reporting instructions in [SECURITY.md](SECURITY.md).

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
