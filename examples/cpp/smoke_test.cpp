#include "terrasculpt.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    assert(terrasculpt_abi_version() == 1);

    terrasculpt::World world(1.0f);

    // Populate a 16x16 multi-strata terrain patch (bedrock -> granite -> topsoil).
    for (int32_t z = 0; z < 16; ++z) {
        for (int32_t x = 0; x < 16; ++x) {
            world.insert_column_material(x, z, 0.0f, 2.0f, terrasculpt::presets::Bedrock);
            world.insert_column_material(x, z, 2.0f, 12.0f, terrasculpt::presets::Granite);
            world.insert_column_material(x, z, 12.0f, 15.0f, terrasculpt::presets::Topsoil);
        }
    }

    // Raise a hill and dig a small crater.
    const size_t raised = world.raise(4.5f, 4.5f, 3.0f, 4.0f, terrasculpt::presets::Topsoil);
    assert(raised > 0);
    const float dug_vol = world.dig(12.5f, 12.5f, 2.0f, 3.0f, true);
    assert(dug_vol > 0.0f);

    // Carve an underground cave chamber and a sloped mine tunnel into it.
    const float cave_vol = world.carve_sphere({8.5f, 6.0f, 8.5f}, 2.5f, true);
    assert(cave_vol > 0.0f);
    const float tunnel_vol =
        world.carve_capsule({2.5f, 14.0f, 8.5f}, {8.5f, 6.0f, 8.5f}, 1.5f, true);
    assert(tunnel_vol > 0.0f);

    // Run localized soil mechanics on dirty chunks (loose topsoil entrance lip may
    // settle while the granite cave roof holds).
    const auto report = world.step_mechanics_dirty(4, 6, true);
    (void)report;

    // Verify cave air space and raycast upward to hit the granite cave ceiling.
    assert(!world.is_solid(8.5f, 6.0f, 8.5f));
    const auto hit = world.raycast({8.5f, 6.0f, 8.5f}, {0.0f, 1.0f, 0.0f}, 10.0f);
    assert(hit.has_value());
    assert(hit->material_id == terrasculpt::presets::Granite);
    assert(hit->normal.y < -0.9f);

    // Extract smooth LOD 0 and LOD 1 meshes and verify geometry, LOD reduction,
    // border skirts, and secondary material blend weights.
    const auto smooth_cfg = terrasculpt::smooth_meshing_config();
    const auto mesh = world.extract_chunk_mesh(0, 0, smooth_cfg);
    assert(!mesh.empty());
    assert(mesh.vertex_count() > 0);
    assert(mesh.index_count() % 3 == 0);
    assert(mesh.vertices() != nullptr);
    assert(mesh.indices() != nullptr);

    auto lod1_cfg = smooth_cfg;
    lod1_cfg.lod = 1;
    const auto lod1_mesh = world.extract_chunk_mesh(0, 0, lod1_cfg);
    assert(!lod1_mesh.empty());
    assert(lod1_mesh.index_count() < mesh.index_count());

    auto skirt_cfg = lod1_cfg;
    skirt_cfg.border_skirt_depth = 2.0f;
    const auto skirt_mesh = world.extract_chunk_mesh(0, 0, skirt_cfg);
    assert(skirt_mesh.index_count() > lod1_mesh.index_count());

    bool found_blended = false;
    for (size_t i = 0; i < mesh.vertex_count(); ++i) {
        const auto &v = mesh.vertices()[i];
        if (v.blend_weight > 0.0f && v.blend_material_id != v.material_id) {
            found_blended = true;
            break;
        }
    }
    assert(found_blended);

    // Exercise moisture-aware mechanics with a high water table on a clay cavern.
    terrasculpt::World wet_world(1.0f);
    for (int32_t z = 0; z < 16; ++z) {
        for (int32_t x = 0; x < 16; ++x) {
            wet_world.insert_column_material(x, z, 0.0f, 10.0f, terrasculpt::presets::Clay);
        }
    }
    assert(wet_world.carve_sphere({8.0f, 4.5f, 8.0f}, 3.5f, false) > 0.0f);
    const auto wet_report =
        wet_world.step_mechanics_dirty_with_water_table({12.0f, 3.0f}, 4, 6, true, 0.45f);
    assert(wet_report.collapsed_intervals > 0);
    assert(wet_report.collapsed_volume > 0.0f);

    const auto sn_cfg = terrasculpt::surface_nets_meshing_config();
    assert(sn_cfg.mode == TS_MESH_MODE_SURFACE_NETS);
    const auto sn_mesh = world.extract_chunk_mesh(0, 0, sn_cfg);
    assert(!sn_mesh.empty());
    assert(sn_mesh.index_count() % 3 == 0);

    // Exercise coupled hydrology, 3D volumetric water meshing, flux erosion, and droplet erosion.
    terrasculpt::WaterField water(world);
    terrasculpt::HydraulicErosionField erosion(water);
    water.set_aquifer_level(10.0f);
    float eroded_total = 0.0f;
    for (int step = 0; step < 20; ++step) {
        water.add_spring(world, 4.5f, 4.5f, 2.2f, 2.5f, 0.1f);
        const auto wrep = water.step(world, 0.1f);
        assert(wrep.total_volume > 0.0f);
        const auto erep = erosion.step(world, water, 0.1f);
        eroded_total += erep.eroded_volume;
    }
    assert(eroded_total > 0.0f);

    const auto water_mesh = water.extract_mesh(0.02f);
    assert(!water_mesh.empty());
    assert(water_mesh.index_count() % 3 == 0);

    const auto droplet_rep = world.erode_droplets(4.5f, 4.5f, 3.5f, 100);
    assert(droplet_rep.droplets_simulated == 100);
    assert(droplet_rep.eroded_volume > 0.0f);

    std::cout << "TerraSculpt C++ smoke test passed: "
              << mesh.vertex_count() << " smooth verts ("
              << (mesh.index_count() / 3) << " tris at LOD0, "
              << (lod1_mesh.index_count() / 3) << " tris at LOD1), "
              << (sn_mesh.index_count() / 3) << " SurfaceNets tris, "
              << (water_mesh.index_count() / 3) << " 3D water tris, "
              << wet_report.collapsed_intervals << " wet clay collapses, "
              << droplet_rep.droplets_simulated << " erosion droplets.\n";
    return 0;
}
