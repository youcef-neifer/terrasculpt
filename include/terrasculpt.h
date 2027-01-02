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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* TERRASCULPT_H */
