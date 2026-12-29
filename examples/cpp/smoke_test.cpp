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

    // Extract chunk mesh and verify geometry was generated.
    const auto mesh = world.extract_chunk_mesh(0, 0);
    assert(!mesh.empty());
    assert(mesh.vertex_count() > 0);
    assert(mesh.index_count() % 3 == 0);
    assert(mesh.vertices() != nullptr);
    assert(mesh.indices() != nullptr);

    std::cout << "TerraSculpt C++ smoke test passed: "
              << mesh.vertex_count() << " vertices, "
              << (mesh.index_count() / 3) << " triangles.\n";
    return 0;
}
