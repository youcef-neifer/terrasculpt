//! Core engine-agnostic terrain sculpting library for `TerraSculpt`.
//!
//! `TerraSculpt` represents ground and underground structures using a chunked 2D grid
//! of continuous layered material intervals, enabling mountains, caves, tunnels,
//! overhangs, and localized soil mechanics without dense 3D voxel grids.

pub mod column;
pub mod material;

pub use column::{ColumnStack, INTERVAL_EPSILON, Interval, RemovedSlice};
pub use material::MaterialId;

/// Returns the crate semantic version string.
#[must_use]
pub const fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(version(), "");
    }
}
