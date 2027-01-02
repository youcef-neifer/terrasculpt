/*
 * TerraSculpt C ABI Header (Apache License 2.0)
 *
 * Matches the exported `extern "C"` symbols of `crates/terrasculpt-ffi`.
 */

#ifndef TERRASCULPT_H
#define TERRASCULPT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Built-in earth material preset IDs. */
#define TS_MATERIAL_TOPSOIL   ((uint16_t)0)
#define TS_MATERIAL_SAND      ((uint16_t)1)
#define TS_MATERIAL_CLAY      ((uint16_t)2)
#define TS_MATERIAL_LIMESTONE ((uint16_t)3)
#define TS_MATERIAL_GRANITE   ((uint16_t)4)
#define TS_MATERIAL_BEDROCK   ((uint16_t)5)

/* Mesh extraction modes for TsMeshingConfig::mode. */
#define TS_MESH_MODE_STEPPED       ((uint8_t)0)
#define TS_MESH_MODE_SMOOTH        ((uint8_t)1)
#define TS_MESH_MODE_SURFACE_NETS  ((uint8_t)2)

/* Opaque handles. */
typedef struct TsWorld TsWorld;
typedef struct TsMeshBuffer TsMeshBuffer;

typedef struct TsVec3 {
    float x;
    float y;
    float z;
} TsVec3;

typedef struct TsVertex {
    float position[3];
    float normal[3];
    uint16_t material_id;
    uint16_t blend_material_id;
    float blend_weight;
} TsVertex;

typedef struct TsMeshingConfig {
    uint8_t mode;
    uint8_t lod;
    uint8_t surface_smoothing;
    uint8_t reserved;
    float stitch_threshold;
    float border_skirt_depth;
    float wall_smoothing;
} TsMeshingConfig;

typedef struct TsRaycastHit {
    TsVec3 position;
    TsVec3 normal;
    float distance;
    uint16_t material_id;
    uint16_t reserved;
    int32_t column_x;
    int32_t column_z;
} TsRaycastHit;

typedef struct TsMechanicsReport {
    float slumped_volume;
    size_t collapsed_intervals;
    float collapsed_volume;
} TsMechanicsReport;

typedef struct TsWaterTableConfig {
    float water_level;
    float capillary_height;
} TsWaterTableConfig;

/* ABI version */
uint32_t terrasculpt_abi_version(void);

/* World lifecycle & direct column mutation */
TsWorld *terrasculpt_world_new(float cell_size);
void terrasculpt_world_free(TsWorld *world);
void terrasculpt_world_insert_column_material(
    TsWorld *world,
    int32_t cx,
    int32_t cz,
    float y_min,
    float y_max,
    uint16_t material_id);

/* Sculpting & 3D CSG operations */
size_t terrasculpt_world_raise(
    TsWorld *world,
    float center_x,
    float center_z,
    float radius,
    float strength,
    uint16_t material_id);

float terrasculpt_world_dig(
    TsWorld *world,
    float center_x,
    float center_z,
    float radius,
    float depth,
    bool respect_hardness);

float terrasculpt_world_carve_sphere(
    TsWorld *world,
    TsVec3 center,
    float radius,
    bool respect_hardness);

float terrasculpt_world_carve_capsule(
    TsWorld *world,
    TsVec3 start,
    TsVec3 end,
    float radius,
    bool respect_hardness);

/* Localized soil mechanics */
TsMechanicsReport terrasculpt_world_step_mechanics_dirty(
    TsWorld *world,
    size_t slump_iterations,
    size_t max_cohesion_span,
    bool settle_as_rubble);

TsMechanicsReport terrasculpt_world_step_mechanics_dirty_with_water_table(
    TsWorld *world,
    size_t slump_iterations,
    size_t max_cohesion_span,
    bool settle_as_rubble,
    float rubble_spread,
    TsWaterTableConfig water_table);

/* Spatial queries */
bool terrasculpt_world_is_solid(const TsWorld *world, float x, float y, float z);
bool terrasculpt_world_raycast(
    const TsWorld *world,
    TsVec3 origin,
    TsVec3 direction,
    float max_distance,
    TsRaycastHit *out_hit);

/* Chunk surface mesh extraction */
TsMeshingConfig terrasculpt_meshing_config_smooth(void);
TsMeshingConfig terrasculpt_meshing_config_surface_nets(void);

TsMeshBuffer *terrasculpt_world_extract_chunk_mesh(
    const TsWorld *world,
    int32_t chunk_x,
    int32_t chunk_z);

TsMeshBuffer *terrasculpt_world_extract_chunk_mesh_with_config(
    const TsWorld *world,
    int32_t chunk_x,
    int32_t chunk_z,
    TsMeshingConfig config);

size_t terrasculpt_mesh_vertex_count(const TsMeshBuffer *mesh);
const TsVertex *terrasculpt_mesh_vertices(const TsMeshBuffer *mesh);
size_t terrasculpt_mesh_index_count(const TsMeshBuffer *mesh);
const uint32_t *terrasculpt_mesh_indices(const TsMeshBuffer *mesh);
void terrasculpt_mesh_free(TsMeshBuffer *mesh);

/* Coupled hydrology & 3D volumetric water */
typedef struct TsWaterField TsWaterField;
typedef struct TsWaterMeshBuffer TsWaterMeshBuffer;
typedef struct TsHydraulicErosionField TsHydraulicErosionField;

typedef struct TsWaterSimConfig {
    float gravity;
    float pipe_area;
    float pipe_length;
    float damping;
    float evaporation_rate;
    bool open_boundaries;
    float infiltration_rate;
    float seepage_diffusivity;
    float spring_emergence_rate;
    float aquifer_porosity;
    float capillary_height;
    bool cave_drainage;
} TsWaterSimConfig;

typedef struct TsWaterStepReport {
    float total_volume;
    float max_depth;
    float max_speed;
    float evaporated_volume;
    float drained_volume;
    float infiltrated_volume;
    float emerged_volume;
    float aquifer_volume;
    float cave_volume;
    float cave_inflow_volume;
} TsWaterStepReport;

typedef struct TsWaterMeshVertex {
    float position[3];
    float normal[3];
    float velocity[2];
    float depth;
} TsWaterMeshVertex;

typedef struct TsHydraulicErosionConfig {
    float sediment_capacity;
    float min_slope;
    float depth_scale;
    float max_erosion_per_step;
    float max_transport_fraction;
    bool use_moisture;
} TsHydraulicErosionConfig;

typedef struct TsHydraulicErosionReport {
    float eroded_volume;
    float deposited_volume;
    float suspended_volume;
    float drained_sediment_volume;
    size_t modified_columns;
} TsHydraulicErosionReport;

typedef struct TsDropletErosionConfig {
    float inertia;
    float sediment_capacity;
    float min_slope;
    float erode_speed;
    float deposit_speed;
    float evaporate_speed;
    float gravity;
    float initial_water;
    float initial_speed;
    uint32_t max_lifetime;
    int32_t erode_radius;
    uint64_t seed;
} TsDropletErosionConfig;

typedef struct TsDropletErosionReport {
    size_t droplets_simulated;
    size_t total_steps;
    float eroded_volume;
    float deposited_volume;
    size_t column_writes;
} TsDropletErosionReport;

TsWaterSimConfig terrasculpt_water_sim_config_hydrological(void);
TsWaterField *terrasculpt_water_field_from_world(const TsWorld *world);
void terrasculpt_water_field_free(TsWaterField *field);
void terrasculpt_water_field_set_aquifer_level(TsWaterField *field, float water_level);
void terrasculpt_water_field_add_rain(
    TsWaterField *field,
    const TsWorld *world,
    float amount_m);
void terrasculpt_water_field_add_spring(
    TsWaterField *field,
    const TsWorld *world,
    float center_x,
    float center_z,
    float radius,
    float rate_m_per_sec,
    float dt);
TsWaterStepReport terrasculpt_water_field_step(
    TsWaterField *field,
    const TsWorld *world,
    float dt,
    TsWaterSimConfig config);
float terrasculpt_water_field_depth_at(const TsWaterField *field, int32_t cx, int32_t cz);
float terrasculpt_water_field_cave_depth_at(const TsWaterField *field, int32_t cx, int32_t cz);

TsWaterMeshBuffer *terrasculpt_water_field_extract_mesh(
    const TsWaterField *field,
    float min_depth);
size_t terrasculpt_water_mesh_vertex_count(const TsWaterMeshBuffer *mesh);
const TsWaterMeshVertex *terrasculpt_water_mesh_vertices(const TsWaterMeshBuffer *mesh);
size_t terrasculpt_water_mesh_index_count(const TsWaterMeshBuffer *mesh);
const uint32_t *terrasculpt_water_mesh_indices(const TsWaterMeshBuffer *mesh);
void terrasculpt_water_mesh_free(TsWaterMeshBuffer *mesh);

/* Hydraulic & interactive droplet erosion */
TsHydraulicErosionConfig terrasculpt_hydraulic_erosion_config_default(void);
TsHydraulicErosionField *terrasculpt_erosion_field_aligned_to(const TsWaterField *water);
void terrasculpt_erosion_field_free(TsHydraulicErosionField *erosion);
TsHydraulicErosionReport terrasculpt_erosion_field_step(
    TsHydraulicErosionField *erosion,
    TsWorld *world,
    const TsWaterField *water,
    float dt,
    TsHydraulicErosionConfig config);

TsDropletErosionConfig terrasculpt_droplet_erosion_config_default(void);
TsDropletErosionReport terrasculpt_world_erode_droplets(
    TsWorld *world,
    float center_x,
    float center_z,
    float spawn_radius,
    size_t droplet_count,
    TsDropletErosionConfig config);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TERRASCULPT_H */
