//! Core engine-agnostic terrain sculpting library for `TerraSculpt`.
//!
//! `TerraSculpt` represents ground and underground structures using a chunked 2D grid
//! of continuous layered material intervals, enabling mountains, caves, tunnels,
//! overhangs, and localized soil mechanics without dense 3D voxel grids.

pub mod column;
pub mod erosion;
pub mod material;
pub mod math;
pub mod mechanics;
pub mod mesh;
pub mod query;
pub mod sculpt;
pub mod sdf;
pub mod surface_nets;
pub mod water;
pub mod world;

pub use column::{ColumnStack, INTERVAL_EPSILON, Interval, RemovedSlice};
pub use erosion::{
    BankUndercutConfig, BankUndercutReport, CoupledErosionConfig, CoupledErosionReport,
    DropletErosionConfig, DropletErosionReport, ErosionTransportContext, ErosionTransportModel,
    HydraulicErosionConfig, HydraulicErosionField, HydraulicErosionReport,
    ShieldsShearTransportModel, StreamPowerCapacityModel, apply_bank_undercutting, erode_droplets,
    erode_droplets_with_moisture, step_coupled_erosion_and_mechanics,
};
pub use material::{MaterialId, MaterialProperties, MaterialRegistry, presets};
pub use math::{Vec3, fbm_2d, value_noise_2d};
pub use mechanics::{
    AngleOfReposeModel, CohesionSpanModel, CollapseConfig, CollapseEvent, MechanicsHook,
    MechanicsReport, MohrCoulombSlopeModel, MoistureField, NoopMechanicsHook, OverburdenBeamModel,
    OverhangStabilityContext, OverhangStabilityModel, SlopeStabilityContext, SlopeStabilityModel,
    SlumpConfig, UniformMoisture, WaterTableMoisture, relax_slumping, relax_slumping_with_model,
    relax_slumping_with_moisture, resolve_overhang_collapse, resolve_overhang_collapse_with_model,
    resolve_overhang_collapse_with_moisture, step_mechanics, step_mechanics_with_moisture,
};
pub use mesh::{
    MAX_MESH_LOD, MeshBuffer, MeshExtractionMode, MeshSink, MeshVertex, MeshingConfig,
    extract_chunk_mesh, extract_chunk_mesh_buffer, extract_chunk_mesh_buffer_with_config,
    extract_chunk_mesh_with_config, fair_mesh_buffer,
};
pub use query::{RaycastHit, aabb_intersects_solid, raycast};
pub use sculpt::{
    CarveCapsule, CarveSphere, DepositBrush, DigBrush, Falloff, FlattenBrush, RaiseBrush, SculptOp,
    SculptResult, SmoothBrush, dig_efficiency,
};
pub use sdf::{
    ChunkSdfGrid, DEFAULT_SDF_PAD, SdfBoundaryMode, SdfConfig, column_nearest_material,
    column_signed_distance, sample_sdf, sample_sdf_gradient, sample_sdf_material,
};
pub use surface_nets::extract_chunk_surface_nets_with_scratch;
pub use water::{WaterField, WaterMeshBuffer, WaterMeshVertex, WaterSimConfig, WaterStepReport};
pub use world::{CHUNK_SIZE, Chunk, ChunkCoord, TerrainWorld};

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
