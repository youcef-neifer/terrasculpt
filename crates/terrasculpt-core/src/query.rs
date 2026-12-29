//! Spatial queries (raycasting and AABB solidity tests) over [`TerrainWorld`].

use crate::column::INTERVAL_EPSILON;
use crate::material::MaterialId;
use crate::math::Vec3;
use crate::world::TerrainWorld;

/// Result of a ray intersecting solid terrain in a [`TerrainWorld`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastHit {
    /// World-space intersection point.
    pub position: Vec3,
    /// Outward-facing surface normal at the hit point.
    pub normal: Vec3,
    /// Distance along the normalized ray from `origin` to `position`.
    pub distance: f32,
    /// Material of the struck interval.
    pub material: MaterialId,
    /// Discrete column `(cx, cz)` where the hit occurred.
    pub column: (i32, i32),
}

/// Casts a ray from `origin` along `direction` up to `max_distance` and returns
/// the closest solid terrain hit (surface, cliff wall, cave floor, or cave ceiling).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn raycast(
    world: &TerrainWorld,
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
) -> Option<RaycastHit> {
    if !origin.is_finite()
        || !direction.is_finite()
        || !max_distance.is_finite()
        || max_distance <= 0.0
    {
        return None;
    }

    let dir = direction.normalize_or_zero();
    if dir.length_squared() <= 1e-12 {
        return None;
    }

    let cell = world.cell_size();
    let (mut cx, mut cz) = world.world_to_column(origin.x, origin.z);

    // Purely vertical ray: check only the starting column.
    if dir.x.abs() <= 1e-7 && dir.z.abs() <= 1e-7 {
        return intersect_column_ray(world, cx, cz, origin, dir, 0.0, max_distance, Vec3::ZERO);
    }

    let step_x: i32 = if dir.x > 0.0 { 1 } else { -1 };
    let step_z: i32 = if dir.z > 0.0 { 1 } else { -1 };

    let t_delta_x = if dir.x.abs() > 1e-7 {
        (cell / dir.x).abs()
    } else {
        f32::INFINITY
    };
    let t_delta_z = if dir.z.abs() > 1e-7 {
        (cell / dir.z).abs()
    } else {
        f32::INFINITY
    };

    let next_x_boundary = if step_x > 0 {
        (cx + 1) as f32 * cell
    } else {
        cx as f32 * cell
    };
    let next_z_boundary = if step_z > 0 {
        (cz + 1) as f32 * cell
    } else {
        cz as f32 * cell
    };

    let mut t_max_x = if dir.x.abs() > 1e-7 {
        (next_x_boundary - origin.x) / dir.x
    } else {
        f32::INFINITY
    };
    let mut t_max_z = if dir.z.abs() > 1e-7 {
        (next_z_boundary - origin.z) / dir.z
    } else {
        f32::INFINITY
    };

    let mut t_enter = 0.0_f32;
    let mut enter_normal = Vec3::ZERO;

    // 2D Amanatides-Woo DDA stepping across columns.
    while t_enter <= max_distance {
        let t_exit = t_max_x.min(t_max_z).min(max_distance);

        if let Some(hit) =
            intersect_column_ray(world, cx, cz, origin, dir, t_enter, t_exit, enter_normal)
        {
            return Some(hit);
        }

        if t_exit >= max_distance {
            break;
        }

        if t_max_x < t_max_z {
            t_enter = t_max_x;
            t_max_x += t_delta_x;
            cx += step_x;
            enter_normal = Vec3::new(-step_x as f32, 0.0, 0.0);
        } else {
            t_enter = t_max_z;
            t_max_z += t_delta_z;
            cz += step_z;
            enter_normal = Vec3::new(0.0, 0.0, -step_z as f32);
        }
    }

    None
}

/// Checks whether an axis-aligned bounding box `[min, max]` overlaps any solid
/// terrain interval in `world`.
#[must_use]
pub fn aabb_intersects_solid(world: &TerrainWorld, min: Vec3, max: Vec3) -> bool {
    if !min.is_finite() || !max.is_finite() {
        return false;
    }
    let lo_x = min.x.min(max.x);
    let hi_x = min.x.max(max.x);
    let lo_y = min.y.min(max.y);
    let hi_y = min.y.max(max.y);
    let lo_z = min.z.min(max.z);
    let hi_z = min.z.max(max.z);

    let (min_cx, min_cz) = world.world_to_column(lo_x, lo_z);
    let (max_cx, max_cz) = world.world_to_column(hi_x, hi_z);

    for cz in min_cz..=max_cz {
        for cx in min_cx..=max_cx {
            let Some(col) = world.column(cx, cz) else {
                continue;
            };
            for iv in col.intervals() {
                if iv.y_min < hi_y && lo_y < iv.y_max {
                    return true;
                }
            }
        }
    }
    false
}

/// Intersects the ray segment `t in [t_enter, t_exit]` with all solid intervals
/// in column `(cx, cz)`, returning the closest hit.
#[allow(clippy::too_many_arguments)]
fn intersect_column_ray(
    world: &TerrainWorld,
    cx: i32,
    cz: i32,
    origin: Vec3,
    dir: Vec3,
    t_enter: f32,
    t_exit: f32,
    enter_normal: Vec3,
) -> Option<RaycastHit> {
    let col = world.column(cx, cz)?;
    let y_enter = origin.y + dir.y * t_enter;

    // 1. Check if the ray enters the column already inside a solid interval
    //    (side-wall hit, or ray starting inside solid ground).
    if let Some(mat) = col.query_at_y(y_enter) {
        let normal = if enter_normal.length_squared() > 0.0 {
            enter_normal
        } else {
            dir.scale(-1.0)
        };
        return Some(RaycastHit {
            position: origin + dir.scale(t_enter),
            normal,
            distance: t_enter,
            material: mat,
            column: (cx, cz),
        });
    }

    if dir.y.abs() <= 1e-7 {
        return None;
    }

    // 2. Ray entered in air: test vertical crossings against interval roofs (+Y)
    //    when descending, or interval undersides (-Y) when ascending.
    let mut best: Option<RaycastHit> = None;

    for iv in col.intervals() {
        let (plane_y, normal) = if dir.y < 0.0 {
            (iv.y_max, Vec3::new(0.0, 1.0, 0.0))
        } else {
            (iv.y_min, Vec3::new(0.0, -1.0, 0.0))
        };

        let t = (plane_y - origin.y) / dir.y;
        if t >= t_enter - INTERVAL_EPSILON && t <= t_exit + INTERVAL_EPSILON {
            let clamped_t = t.clamp(t_enter, t_exit);
            let is_closer = best.as_ref().is_none_or(|b| clamped_t < b.distance);
            if is_closer {
                best = Some(RaycastHit {
                    position: origin + dir.scale(clamped_t),
                    normal,
                    distance: clamped_t,
                    material: iv.material,
                    column: (cx, cz),
                });
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::presets;

    fn make_world_with_cave() -> TerrainWorld {
        let mut world = TerrainWorld::default();
        for z in 0..8 {
            for x in 0..8 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 10.0, presets::LIMESTONE);
                col.insert_material(10.0, 12.0, presets::TOPSOIL);
            }
        }
        // Carve cave chamber at x in 3..=5, z in 3..=5, y in 3.0..7.0.
        for z in 3..=5 {
            for x in 3..=5 {
                let _ = world.column_mut(x, z).carve_range(3.0, 7.0);
            }
        }
        world
    }

    #[test]
    fn raycast_hits_top_surface_with_up_normal() {
        let world = make_world_with_cave();
        let hit = raycast(
            &world,
            Vec3::new(4.5, 20.0, 4.5),
            Vec3::new(0.0, -1.0, 0.0),
            30.0,
        )
        .expect("should hit topsoil surface");

        assert_eq!(hit.material, presets::TOPSOIL);
        assert_eq!(hit.normal, Vec3::new(0.0, 1.0, 0.0));
        assert!((hit.position.y - 12.0).abs() < 1e-3);
        assert!((hit.distance - 8.0).abs() < 1e-3);
    }

    #[test]
    fn raycast_inside_cave_hits_ceiling_with_down_normal() {
        let world = make_world_with_cave();
        let hit = raycast(
            &world,
            Vec3::new(4.5, 5.0, 4.5),
            Vec3::new(0.0, 1.0, 0.0),
            10.0,
        )
        .expect("should hit cave ceiling");

        assert_eq!(hit.material, presets::LIMESTONE);
        assert_eq!(hit.normal, Vec3::new(0.0, -1.0, 0.0));
        assert!((hit.position.y - 7.0).abs() < 1e-3);
        assert!((hit.distance - 2.0).abs() < 1e-3);
    }

    #[test]
    fn raycast_inside_cave_hits_side_wall_with_horizontal_normal() {
        let world = make_world_with_cave();
        // Shoot horizontally in +X from inside the cave toward wall at x = 6.0.
        let hit = raycast(
            &world,
            Vec3::new(4.5, 5.0, 4.5),
            Vec3::new(1.0, 0.0, 0.0),
            10.0,
        )
        .expect("should hit cave east wall");

        assert_eq!(hit.material, presets::LIMESTONE);
        assert_eq!(hit.normal, Vec3::new(-1.0, 0.0, 0.0));
        assert!((hit.position.x - 6.0).abs() < 1e-3);
        assert_eq!(hit.column, (6, 4));
    }

    #[test]
    fn raycast_misses_air_and_respects_max_distance() {
        let world = make_world_with_cave();
        // Above terrain shooting horizontally: no hit.
        assert_eq!(
            raycast(
                &world,
                Vec3::new(1.0, 20.0, 1.0),
                Vec3::new(1.0, 0.0, 0.0),
                50.0,
            ),
            None
        );
        // Shooting down from y=20 toward y=12 with max_distance=5: too short.
        assert_eq!(
            raycast(
                &world,
                Vec3::new(4.5, 20.0, 4.5),
                Vec3::new(0.0, -1.0, 0.0),
                5.0,
            ),
            None
        );
    }

    #[test]
    fn aabb_intersects_solid_detects_ground_and_clears_cave_interior() {
        let world = make_world_with_cave();

        // Box floating cleanly inside the cave air gap (y in 3.5..6.5).
        assert!(!aabb_intersects_solid(
            &world,
            Vec3::new(3.2, 3.5, 3.2),
            Vec3::new(5.8, 6.5, 5.8),
        ));

        // Box dipping into the cave floor (y = 2.5).
        assert!(aabb_intersects_solid(
            &world,
            Vec3::new(4.0, 2.5, 4.0),
            Vec3::new(4.8, 4.5, 4.8),
        ));

        // Box well above the ground.
        assert!(!aabb_intersects_solid(
            &world,
            Vec3::new(1.0, 15.0, 1.0),
            Vec3::new(5.0, 18.0, 5.0),
        ));
    }
}
