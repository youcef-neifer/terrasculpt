/*
 * TerraSculpt Header-Only C++17 Wrapper (Apache License 2.0)
 *
 * Thin RAII wrapper over `terrasculpt.h` for idiomatic C++ integration.
 */

#ifndef TERRASCULPT_HPP
#define TERRASCULPT_HPP

#include "terrasculpt.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace terrasculpt {

namespace presets {
inline constexpr uint16_t Topsoil = TS_MATERIAL_TOPSOIL;
inline constexpr uint16_t Sand = TS_MATERIAL_SAND;
inline constexpr uint16_t Clay = TS_MATERIAL_CLAY;
inline constexpr uint16_t Limestone = TS_MATERIAL_LIMESTONE;
inline constexpr uint16_t Granite = TS_MATERIAL_GRANITE;
inline constexpr uint16_t Bedrock = TS_MATERIAL_BEDROCK;
} // namespace presets

using Vec3 = TsVec3;
using Vertex = TsVertex;
using MeshingConfig = TsMeshingConfig;
using RaycastHit = TsRaycastHit;
using MechanicsReport = TsMechanicsReport;
using WaterTableConfig = TsWaterTableConfig;

[[nodiscard]] inline MeshingConfig smooth_meshing_config() noexcept {
    return terrasculpt_meshing_config_smooth();
}

[[nodiscard]] inline MeshingConfig surface_nets_meshing_config() noexcept {
    return terrasculpt_meshing_config_surface_nets();
}

/// RAII wrapper owning an extracted chunk mesh buffer.
class MeshBuffer {
public:
    explicit MeshBuffer(TsMeshBuffer *raw = nullptr) noexcept : handle_(raw) {}

    ~MeshBuffer() {
        reset();
    }

    MeshBuffer(const MeshBuffer &) = delete;
    MeshBuffer &operator=(const MeshBuffer &) = delete;

    MeshBuffer(MeshBuffer &&other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    MeshBuffer &operator=(MeshBuffer &&other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    [[nodiscard]] size_t vertex_count() const noexcept {
        return terrasculpt_mesh_vertex_count(handle_);
    }

    [[nodiscard]] const Vertex *vertices() const noexcept {
        return terrasculpt_mesh_vertices(handle_);
    }

    [[nodiscard]] size_t index_count() const noexcept {
        return terrasculpt_mesh_index_count(handle_);
    }

    [[nodiscard]] const uint32_t *indices() const noexcept {
        return terrasculpt_mesh_indices(handle_);
    }

    [[nodiscard]] bool empty() const noexcept {
        return index_count() == 0;
    }

    void reset() noexcept {
        if (handle_ != nullptr) {
            terrasculpt_mesh_free(handle_);
            handle_ = nullptr;
        }
    }

private:
    TsMeshBuffer *handle_;
};

/// RAII wrapper owning a `TsWorld`.
class World {
public:
    explicit World(float cell_size = 1.0f) noexcept
        : handle_(terrasculpt_world_new(cell_size)) {}

    ~World() {
        reset();
    }

    World(const World &) = delete;
    World &operator=(const World &) = delete;

    World(World &&other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    World &operator=(World &&other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void insert_column_material(
        int32_t cx,
        int32_t cz,
        float y_min,
        float y_max,
        uint16_t material_id) noexcept {
        terrasculpt_world_insert_column_material(handle_, cx, cz, y_min, y_max, material_id);
    }

    size_t raise(
        float center_x,
        float center_z,
        float radius,
        float strength,
        uint16_t material_id) noexcept {
        return terrasculpt_world_raise(handle_, center_x, center_z, radius, strength, material_id);
    }

    float dig(
        float center_x,
        float center_z,
        float radius,
        float depth,
        bool respect_hardness = true) noexcept {
        return terrasculpt_world_dig(handle_, center_x, center_z, radius, depth, respect_hardness);
    }

    float carve_sphere(Vec3 center, float radius, bool respect_hardness = true) noexcept {
        return terrasculpt_world_carve_sphere(handle_, center, radius, respect_hardness);
    }

    float carve_capsule(
        Vec3 start,
        Vec3 end,
        float radius,
        bool respect_hardness = true) noexcept {
        return terrasculpt_world_carve_capsule(handle_, start, end, radius, respect_hardness);
    }

    MechanicsReport step_mechanics_dirty(
        size_t slump_iterations = 4,
        size_t max_cohesion_span = 6,
        bool settle_as_rubble = true) noexcept {
        return terrasculpt_world_step_mechanics_dirty(
            handle_, slump_iterations, max_cohesion_span, settle_as_rubble);
    }

    MechanicsReport step_mechanics_dirty_with_water_table(
        WaterTableConfig water_table,
        size_t slump_iterations = 4,
        size_t max_cohesion_span = 6,
        bool settle_as_rubble = true,
        float rubble_spread = 0.45f) noexcept {
        return terrasculpt_world_step_mechanics_dirty_with_water_table(
            handle_,
            slump_iterations,
            max_cohesion_span,
            settle_as_rubble,
            rubble_spread,
            water_table);
    }

    [[nodiscard]] bool is_solid(float x, float y, float z) const noexcept {
        return terrasculpt_world_is_solid(handle_, x, y, z);
    }

    [[nodiscard]] std::optional<RaycastHit> raycast(
        Vec3 origin,
        Vec3 direction,
        float max_distance) const noexcept {
        RaycastHit hit{};
        if (terrasculpt_world_raycast(handle_, origin, direction, max_distance, &hit)) {
            return hit;
        }
        return std::nullopt;
    }

    [[nodiscard]] MeshBuffer extract_chunk_mesh(int32_t chunk_x, int32_t chunk_z) const noexcept {
        return MeshBuffer(terrasculpt_world_extract_chunk_mesh(handle_, chunk_x, chunk_z));
    }

    [[nodiscard]] MeshBuffer extract_chunk_mesh(
        int32_t chunk_x,
        int32_t chunk_z,
        MeshingConfig config) const noexcept {
        return MeshBuffer(
            terrasculpt_world_extract_chunk_mesh_with_config(handle_, chunk_x, chunk_z, config));
    }

    TsDropletErosionReport erode_droplets(
        float center_x,
        float center_z,
        float spawn_radius,
        size_t droplet_count,
        TsDropletErosionConfig config = terrasculpt_droplet_erosion_config_default()) noexcept {
        return terrasculpt_world_erode_droplets(
            handle_, center_x, center_z, spawn_radius, droplet_count, config);
    }

    [[nodiscard]] TsWorld *raw() noexcept { return handle_; }
    [[nodiscard]] const TsWorld *raw() const noexcept { return handle_; }

    void reset() noexcept {
        if (handle_ != nullptr) {
            terrasculpt_world_free(handle_);
            handle_ = nullptr;
        }
    }

private:
    TsWorld *handle_;
};

/// Move-only RAII wrapper around an extracted 3D volumetric water mesh.
class WaterMeshBuffer {
public:
    WaterMeshBuffer() noexcept : handle_(nullptr) {}
    explicit WaterMeshBuffer(TsWaterMeshBuffer *handle) noexcept : handle_(handle) {}
    ~WaterMeshBuffer() { reset(); }

    WaterMeshBuffer(const WaterMeshBuffer &) = delete;
    WaterMeshBuffer &operator=(const WaterMeshBuffer &) = delete;

    WaterMeshBuffer(WaterMeshBuffer &&other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    WaterMeshBuffer &operator=(WaterMeshBuffer &&other) noexcept {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] size_t vertex_count() const noexcept {
        return terrasculpt_water_mesh_vertex_count(handle_);
    }

    [[nodiscard]] const TsWaterMeshVertex *vertices() const noexcept {
        return terrasculpt_water_mesh_vertices(handle_);
    }

    [[nodiscard]] size_t index_count() const noexcept {
        return terrasculpt_water_mesh_index_count(handle_);
    }

    [[nodiscard]] const uint32_t *indices() const noexcept {
        return terrasculpt_water_mesh_indices(handle_);
    }

    [[nodiscard]] bool empty() const noexcept { return index_count() == 0; }

    void reset() noexcept {
        if (handle_ != nullptr) {
            terrasculpt_water_mesh_free(handle_);
            handle_ = nullptr;
        }
    }

private:
    TsWaterMeshBuffer *handle_;
};

/// Move-only RAII wrapper around a coupled shallow-water, aquifer, and cave-flooding field.
class WaterField {
public:
    explicit WaterField(const World &world) noexcept
        : handle_(terrasculpt_water_field_from_world(world.raw())) {}
    ~WaterField() { reset(); }

    WaterField(const WaterField &) = delete;
    WaterField &operator=(const WaterField &) = delete;

    WaterField(WaterField &&other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    WaterField &operator=(WaterField &&other) noexcept {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    void set_aquifer_level(float water_level) noexcept {
        terrasculpt_water_field_set_aquifer_level(handle_, water_level);
    }

    void add_rain(const World &world, float amount_m) noexcept {
        terrasculpt_water_field_add_rain(handle_, world.raw(), amount_m);
    }

    void add_spring(
        const World &world,
        float center_x,
        float center_z,
        float radius,
        float rate_m_per_sec,
        float dt) noexcept {
        terrasculpt_water_field_add_spring(
            handle_, world.raw(), center_x, center_z, radius, rate_m_per_sec, dt);
    }

    TsWaterStepReport step(
        const World &world,
        float dt,
        TsWaterSimConfig config = terrasculpt_water_sim_config_hydrological()) noexcept {
        return terrasculpt_water_field_step(handle_, world.raw(), dt, config);
    }

    [[nodiscard]] float depth_at(int32_t cx, int32_t cz) const noexcept {
        return terrasculpt_water_field_depth_at(handle_, cx, cz);
    }

    [[nodiscard]] float cave_depth_at(int32_t cx, int32_t cz) const noexcept {
        return terrasculpt_water_field_cave_depth_at(handle_, cx, cz);
    }

    [[nodiscard]] WaterMeshBuffer extract_mesh(float min_depth = 0.02f) const noexcept {
        return WaterMeshBuffer(terrasculpt_water_field_extract_mesh(handle_, min_depth));
    }

    [[nodiscard]] const TsWaterField *raw() const noexcept { return handle_; }

    void reset() noexcept {
        if (handle_ != nullptr) {
            terrasculpt_water_field_free(handle_);
            handle_ = nullptr;
        }
    }

private:
    TsWaterField *handle_;
};

/// Move-only RAII wrapper around a flux-driven hydraulic erosion & sediment field.
class HydraulicErosionField {
public:
    explicit HydraulicErosionField(const WaterField &water) noexcept
        : handle_(terrasculpt_erosion_field_aligned_to(water.raw())) {}
    ~HydraulicErosionField() { reset(); }

    HydraulicErosionField(const HydraulicErosionField &) = delete;
    HydraulicErosionField &operator=(const HydraulicErosionField &) = delete;

    HydraulicErosionField(HydraulicErosionField &&other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    HydraulicErosionField &operator=(HydraulicErosionField &&other) noexcept {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    TsHydraulicErosionReport step(
        World &world,
        const WaterField &water,
        float dt,
        TsHydraulicErosionConfig config = terrasculpt_hydraulic_erosion_config_default()) noexcept {
        return terrasculpt_erosion_field_step(handle_, world.raw(), water.raw(), dt, config);
    }

    void reset() noexcept {
        if (handle_ != nullptr) {
            terrasculpt_erosion_field_free(handle_);
            handle_ = nullptr;
        }
    }

private:
    TsHydraulicErosionField *handle_;
};

} // namespace terrasculpt

#endif // TERRASCULPT_HPP
