//! Localized multiscale earth mechanics: angle-of-repose soil slumping and
//! cohesion-driven overhang/cave-ceiling collapse.
//!
//! All simulation passes operate strictly on caller-specified [`ChunkCoord`]
//! regions (typically the dirty chunks from recent sculpting edits) and emit
//! structured [`CollapseEvent`]s through an abstract [`MechanicsHook`] so host
//! engines can spawn debris or rigid bodies without coupling to a specific
//! physics engine.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::column::{INTERVAL_EPSILON, Interval};
use crate::material::MaterialId;
use crate::world::{CHUNK_SIZE, ChunkCoord, TerrainWorld};

/// Structured event emitted whenever an unsupported overhang or detached earth
/// span collapses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollapseEvent {
    /// Discrete column X coordinate of the collapsed interval.
    pub column_x: i32,
    /// Discrete column Z coordinate of the collapsed interval.
    pub column_z: i32,
    /// Lower elevation of the collapsed interval before detaching.
    pub y_min: f32,
    /// Upper elevation of the collapsed interval before detaching.
    pub y_max: f32,
    /// Material of the collapsed span.
    pub material: MaterialId,
    /// World-space volume of the collapsed span (`thickness * cell_size^2`).
    pub volume: f32,
}

/// Abstract callback hook receiving collapse events from local earth mechanics.
pub trait MechanicsHook {
    /// Called once for each interval that detaches due to insufficient support.
    fn on_collapse(&mut self, event: CollapseEvent);
}

/// No-op [`MechanicsHook`] that discards collapse events.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopMechanicsHook;

impl MechanicsHook for NoopMechanicsHook {
    fn on_collapse(&mut self, _event: CollapseEvent) {}
}

impl MechanicsHook for Vec<CollapseEvent> {
    fn on_collapse(&mut self, event: CollapseEvent) {
        self.push(event);
    }
}

/// Configuration for localized angle-of-repose slumping passes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlumpConfig {
    /// Number of relaxation iterations per step.
    pub iterations: usize,
    /// Fraction of excess slope height transferred per iteration in `(0.0, 0.5]`.
    pub transfer_rate: f32,
    /// Minimum vertical height transfer required to apply an update.
    pub min_transfer: f32,
}

impl Default for SlumpConfig {
    fn default() -> Self {
        Self {
            iterations: 4,
            transfer_rate: 0.4,
            min_transfer: 0.01,
        }
    }
}

/// Configuration for localized overhang and cave-ceiling structural collapse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollapseConfig {
    /// Maximum unsupported horizontal reach (in columns) for a material with
    /// cohesion `1.0`. Materials with cohesion `c` support up to
    /// `floor(c * max_cohesion_span)` columns from a grounded column.
    pub max_cohesion_span: usize,
    /// When `true`, collapsed material settles onto the floor beneath the air
    /// gap (conserving mass) in addition to emitting [`CollapseEvent`].
    /// When `false`, the collapsed interval is removed so a host physics engine
    /// can spawn rigid-body debris instead.
    pub settle_as_rubble: bool,
    /// Fraction of collapsed rubble thickness in `[0.0, 1.0]` dispersed to
    /// lower 4-connected neighbors around the landing column to form a natural
    /// talus cone. `0.0` stacks all rubble directly on the impact column.
    pub rubble_spread: f32,
}

impl Default for CollapseConfig {
    fn default() -> Self {
        Self {
            max_cohesion_span: 6,
            settle_as_rubble: true,
            rubble_spread: 0.45,
        }
    }
}

/// Abstract spatial moisture field sampled by localized earth mechanics.
///
/// Returned moisture values are normalized in `[0.0, 1.0]`, where `0.0` is dry,
/// `0.5` is moderately damp, and `1.0` is fully water-saturated.
pub trait MoistureField {
    /// Samples normalized ground moisture at world-space coordinate `(x, y, z)`.
    fn sample(&self, x: f32, y: f32, z: f32) -> f32;
}

/// Spatially constant [`MoistureField`] returning a single moisture level
/// everywhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformMoisture(pub f32);

impl UniformMoisture {
    /// Completely dry moisture field (`0.0`).
    pub const DRY: Self = Self(0.0);
}

impl Default for UniformMoisture {
    fn default() -> Self {
        Self::DRY
    }
}

impl MoistureField for UniformMoisture {
    fn sample(&self, _x: f32, _y: f32, _z: f32) -> f32 {
        if self.0.is_finite() {
            self.0.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Elevation-driven [`MoistureField`] modeling a horizontal groundwater table.
///
/// Elevations at or below `water_level` are fully saturated (`1.0`); moisture
/// tapers linearly from `1.0` down to `0.0` across `capillary_height` above
/// `water_level`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterTableMoisture {
    /// World-space elevation of the water table.
    pub water_level: f32,
    /// Height of the capillary fringe above `water_level` where soil stays damp.
    pub capillary_height: f32,
}

impl MoistureField for WaterTableMoisture {
    fn sample(&self, _x: f32, y: f32, _z: f32) -> f32 {
        if !y.is_finite() || !self.water_level.is_finite() {
            return 0.0;
        }
        if y <= self.water_level {
            return 1.0;
        }
        let cap = self.capillary_height.max(0.0);
        if cap <= INTERVAL_EPSILON {
            return 0.0;
        }
        (1.0 - (y - self.water_level) / cap).clamp(0.0, 1.0)
    }
}

/// Context passed to a [`SlopeStabilityModel`] when evaluating the maximum
/// stable height difference between adjacent columns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlopeStabilityContext<'a> {
    /// Physical properties of the exposed top interval's material.
    pub material: &'a crate::material::MaterialProperties,
    /// Normalized ground moisture in `[0.0, 1.0]` at the interval surface.
    pub moisture: f32,
    /// Horizontal spacing between neighboring columns in meters.
    pub cell_size: f32,
    /// Vertical thickness of the exposed top interval in meters.
    pub interval_thickness: f32,
}

/// Pluggable slope-stability formula governing angle-of-repose / soil slumping.
pub trait SlopeStabilityModel {
    /// Returns the maximum stable vertical height difference (meters) across
    /// `ctx.cell_size`. Return `f32::INFINITY` for self-supporting rock that
    /// never slumps.
    fn max_stable_height_diff(&self, ctx: SlopeStabilityContext<'_>) -> f32;
}

/// Default fast granular slope-stability model using effective angle of repose.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AngleOfReposeModel;

impl SlopeStabilityModel for AngleOfReposeModel {
    #[inline]
    fn max_stable_height_diff(&self, ctx: SlopeStabilityContext<'_>) -> f32 {
        let tan = ctx.material.effective_max_slope_tan(ctx.moisture);
        if tan.is_finite() {
            tan * ctx.cell_size
        } else {
            f32::INFINITY
        }
    }
}

/// Cohesive-frictional Mohr–Coulomb slope stability model incorporating
/// effective cohesion, internal friction angle, bulk density, and pore-water
/// weakening.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MohrCoulombSlopeModel {
    /// Cohesion scale in Pascals for `cohesion == 1.0` (default `25_000.0` Pa).
    pub cohesion_pa_scale: f32,
    /// Gravitational acceleration in m/s² (default `9.81`).
    pub gravity: f32,
}

impl Default for MohrCoulombSlopeModel {
    fn default() -> Self {
        Self {
            cohesion_pa_scale: 25_000.0,
            gravity: 9.81,
        }
    }
}

impl SlopeStabilityModel for MohrCoulombSlopeModel {
    #[inline]
    fn max_stable_height_diff(&self, ctx: SlopeStabilityContext<'_>) -> f32 {
        if ctx.material.angle_of_repose_deg >= 89.99 {
            return f32::INFINITY;
        }
        let m = ctx.moisture.clamp(0.0, 1.0);
        let eff_c = ctx.material.effective_cohesion(m);
        let tan_phi = ctx.material.effective_max_slope_tan(m);
        if !tan_phi.is_finite() {
            return f32::INFINITY;
        }
        let c_pa = eff_c * self.cohesion_pa_scale.max(0.0);
        let unit_weight = (ctx.material.density.max(1.0) * self.gravity.max(0.1)).max(1.0);
        // Critical vertical cut height contribution (2 c' / (rho * g)) reduced by pore saturation.
        let pore_factor = (1.0 - 0.5 * m * ctx.material.porosity).clamp(0.1, 1.0);
        let cohesive_height = (2.0 * c_pa / unit_weight) * pore_factor;
        (tan_phi * ctx.cell_size + cohesive_height).max(0.0)
    }
}

/// Context passed to an [`OverhangStabilityModel`] when determining how far a
/// suspended ceiling or cliff overhang can reach from grounded support.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverhangStabilityContext<'a> {
    /// Physical properties of the suspended interval's material.
    pub material: &'a crate::material::MaterialProperties,
    /// Normalized ground moisture in `[0.0, 1.0]` at the interval midpoint.
    pub moisture: f32,
    /// Vertical thickness of this suspended interval in meters.
    pub roof_thickness: f32,
    /// Total solid thickness resting directly above this interval in meters.
    pub overburden_thickness: f32,
    /// Horizontal cell spacing in meters.
    pub cell_size: f32,
    /// Configured maximum horizontal reach in columns for cohesion `1.0`.
    pub max_cohesion_span: usize,
}

/// Pluggable structural overhang / cave-roof stability formula.
pub trait OverhangStabilityModel {
    /// Returns the maximum supported horizontal distance (in columns) from a
    /// grounded column before this interval collapses.
    fn max_supported_span(&self, ctx: OverhangStabilityContext<'_>) -> usize;
}

/// Default fast overhang stability model scaling `max_cohesion_span` linearly
/// with effective material cohesion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CohesionSpanModel;

impl OverhangStabilityModel for CohesionSpanModel {
    #[inline]
    fn max_supported_span(&self, ctx: OverhangStabilityContext<'_>) -> usize {
        let eff_c = ctx.material.effective_cohesion(ctx.moisture);
        max_supported_span(eff_c, ctx.max_cohesion_span)
    }
}

/// Beam-bending overhang stability model accounting for roof thickness and
/// overburden weight ($\sigma = \rho g h$): thicker roofs span wider while heavy
/// overburden reduces the unsupported span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverburdenBeamModel {
    /// Reference roof thickness in meters where span matches `CohesionSpanModel` (default `1.5`).
    pub reference_thickness: f32,
    /// Overburden load sensitivity factor (default `0.35`).
    pub overburden_penalty: f32,
}

impl Default for OverburdenBeamModel {
    fn default() -> Self {
        Self {
            reference_thickness: 1.5,
            overburden_penalty: 0.35,
        }
    }
}

impl OverhangStabilityModel for OverburdenBeamModel {
    #[inline]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn max_supported_span(&self, ctx: OverhangStabilityContext<'_>) -> usize {
        let eff_c = ctx.material.effective_cohesion(ctx.moisture);
        if eff_c <= 0.0 || ctx.max_cohesion_span == 0 {
            return 0;
        }
        let ref_t = self.reference_thickness.max(0.1);
        let thick_ratio = (ctx.roof_thickness.max(0.05) / ref_t).sqrt();
        let load_ratio =
            1.0 + self.overburden_penalty.max(0.0) * (ctx.overburden_thickness / ref_t);
        let raw = (eff_c * ctx.max_cohesion_span as f32 * thick_ratio / load_ratio).floor();
        (raw.max(0.0) as usize).min(ctx.max_cohesion_span * 2)
    }
}

/// Summary returned by [`step_mechanics`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MechanicsReport {
    /// Total earth volume redistributed by angle-of-repose slumping.
    pub slumped_volume: f32,
    /// Number of unsupported intervals that collapsed.
    pub collapsed_intervals: usize,
    /// Total earth volume detached by overhang/island collapse.
    pub collapsed_volume: f32,
}

/// Runs localized overhang collapse followed by angle-of-repose slumping on
/// `chunks` in dry conditions.
pub fn step_mechanics<H: MechanicsHook + ?Sized>(
    world: &mut TerrainWorld,
    chunks: &[ChunkCoord],
    slump: SlumpConfig,
    collapse: CollapseConfig,
    hook: &mut H,
) -> MechanicsReport {
    step_mechanics_with_moisture(world, chunks, slump, collapse, &UniformMoisture::DRY, hook)
}

/// Runs localized overhang collapse followed by angle-of-repose slumping on
/// `chunks`, consulting `moisture` for material cohesion and angle of repose.
pub fn step_mechanics_with_moisture<H: MechanicsHook + ?Sized, M: MoistureField + ?Sized>(
    world: &mut TerrainWorld,
    chunks: &[ChunkCoord],
    slump: SlumpConfig,
    collapse: CollapseConfig,
    moisture: &M,
    hook: &mut H,
) -> MechanicsReport {
    let (collapsed_intervals, collapsed_volume) =
        resolve_overhang_collapse_with_moisture(world, chunks, collapse, moisture, hook);
    let slumped_volume = relax_slumping_with_moisture(world, chunks, slump, moisture);
    MechanicsReport {
        slumped_volume,
        collapsed_intervals,
        collapsed_volume,
    }
}

/// Performs localized angle-of-repose thermal relaxation over columns in
/// `chunks` in dry conditions, conserving total volume.
pub fn relax_slumping(world: &mut TerrainWorld, chunks: &[ChunkCoord], config: SlumpConfig) -> f32 {
    relax_slumping_with_moisture(world, chunks, config, &UniformMoisture::DRY)
}

#[derive(Clone, Copy)]
struct SlumpDeposit {
    probe_y: f32,
    material: MaterialId,
    amount: f32,
}

/// Performs localized angle-of-repose thermal relaxation over columns in
/// `chunks` using `moisture` to modulate each material's effective repose angle.
///
/// Relaxes both surface terrain and exposed underground cave-floor rubble spans
/// while respecting overhead ceiling headroom and strictly conserving volume.
///
/// Returns the total volume redistributed across all iterations.
/// Performs localized angle-of-repose thermal relaxation over columns in
/// `chunks` using `moisture` to modulate material repose angles, conserving
/// total volume.
pub fn relax_slumping_with_moisture<M: MoistureField + ?Sized>(
    world: &mut TerrainWorld,
    chunks: &[ChunkCoord],
    config: SlumpConfig,
    moisture: &M,
) -> f32 {
    relax_slumping_with_model(world, chunks, config, moisture, &AngleOfReposeModel)
}

/// Performs localized slope relaxation over columns in `chunks` using a
/// caller-supplied [`SlopeStabilityModel`] formula, conserving total volume.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn relax_slumping_with_model<M: MoistureField + ?Sized, S: SlopeStabilityModel + ?Sized>(
    world: &mut TerrainWorld,
    chunks: &[ChunkCoord],
    config: SlumpConfig,
    moisture: &M,
    slope_model: &S,
) -> f32 {
    if chunks.is_empty() || config.iterations == 0 {
        return 0.0;
    }

    let rate = config.transfer_rate.clamp(0.0, 0.5);
    let min_transfer = config.min_transfer.max(INTERVAL_EPSILON);
    if rate <= 0.0 {
        return 0.0;
    }

    let cell = world.cell_size();
    let cell_area = cell * cell;
    let active_columns = collect_chunk_columns(world, chunks);
    let mut total_moved_volume = 0.0_f32;

    for _ in 0..config.iterations {
        // Compute all outgoing transfers from a read-only pass so relaxation is
        // symmetric and order-independent.
        let mut outgoing: Vec<(i32, i32, f32, f32)> = Vec::new();
        let mut incoming: HashMap<(i32, i32), Vec<SlumpDeposit>> = HashMap::new();

        for &(cx, cz) in &active_columns {
            let Some(col) = world.column(cx, cz) else {
                continue;
            };
            let ivs = col.intervals();
            for (idx, &top_iv) in ivs.iter().enumerate() {
                let is_ground_top = idx + 1 == ivs.len();
                let is_exposed_top =
                    is_ground_top || (ivs[idx + 1].y_min - top_iv.y_max) > INTERVAL_EPSILON;
                if !is_exposed_top {
                    continue;
                }
                let Some(props) = world.materials().get(top_iv.material) else {
                    continue;
                };
                let m = moisture.sample(
                    (cx as f32 + 0.5) * cell,
                    top_iv.y_max,
                    (cz as f32 + 0.5) * cell,
                );
                let max_diff = slope_model.max_stable_height_diff(SlopeStabilityContext {
                    material: props,
                    moisture: m,
                    cell_size: cell,
                    interval_thickness: top_iv.thickness(),
                });
                if !max_diff.is_finite() {
                    continue;
                }
                let mut lower_neighbors: [(i32, i32, f32, f32, f32); 4] =
                    [(0, 0, 0.0, 0.0, 0.0); 4];
                let mut count = 0usize;
                let mut sum_excess = 0.0_f32;
                let mut max_excess = 0.0_f32;
                let probe_y = if is_ground_top {
                    f32::INFINITY
                } else {
                    top_iv.y_max
                };

                for (nx, nz) in [(cx - 1, cz), (cx + 1, cz), (cx, cz - 1), (cx, cz + 1)] {
                    // Only slump into allocated columns so we do not spontaneously
                    // expand the sparse world infinitely into unallocated chunks.
                    if world.column(nx, nz).is_none() {
                        continue;
                    }
                    let (nh, headroom) = floor_and_headroom_below(world, nx, nz, probe_y);
                    let cap = headroom * 0.25;
                    let diff = top_iv.y_max - nh;
                    if diff > max_diff && cap > INTERVAL_EPSILON {
                        let excess = diff - max_diff;
                        lower_neighbors[count] = (nx, nz, excess, cap, probe_y);
                        count += 1;
                        sum_excess += excess;
                        max_excess = max_excess.max(excess);
                    }
                }

                if count == 0 || sum_excess <= INTERVAL_EPSILON {
                    continue;
                }

                let desired_remove = (max_excess * rate).min(top_iv.thickness());
                if desired_remove < min_transfer {
                    continue;
                }

                let mut actual_remove = 0.0_f32;
                for &(nx, nz, excess, cap, n_probe_y) in &lower_neighbors[..count] {
                    let share = (desired_remove * (excess / sum_excess)).min(cap);
                    if share > INTERVAL_EPSILON {
                        incoming.entry((nx, nz)).or_default().push(SlumpDeposit {
                            probe_y: n_probe_y,
                            material: top_iv.material,
                            amount: share,
                        });
                        actual_remove += share;
                    }
                }
                if actual_remove > INTERVAL_EPSILON {
                    outgoing.push((cx, cz, top_iv.y_max, actual_remove));
                }
            }
        }

        if outgoing.is_empty() {
            break;
        }

        for (cx, cz, y_top, amount) in outgoing {
            let _ = world.column_mut(cx, cz).carve_range(y_top - amount, y_top);
            total_moved_volume += amount * cell_area;
        }

        for ((nx, nz), deposits) in incoming {
            for deposit in deposits {
                if deposit.probe_y.is_infinite() {
                    world
                        .column_mut(nx, nz)
                        .raise_top(deposit.amount, deposit.material);
                } else {
                    let (floor_y, _) = floor_and_headroom_below(world, nx, nz, deposit.probe_y);
                    world.column_mut(nx, nz).insert_material(
                        floor_y,
                        floor_y + deposit.amount,
                        deposit.material,
                    );
                }
            }
        }
    }

    total_moved_volume
}

/// Key identifying a single vertical interval inside a column `(cx, cz)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct NodeKey {
    cx: i32,
    cz: i32,
    idx: usize,
}

/// Checks structural support for all suspended intervals (cave ceilings,
/// overhangs, and detached islands) within `chunks` in dry conditions and
/// collapses any span whose distance from a grounded support exceeds its
/// material's cohesion limit.
///
/// Returns `(collapsed_intervals, collapsed_volume)`.
pub fn resolve_overhang_collapse<H: MechanicsHook + ?Sized>(
    world: &mut TerrainWorld,
    chunks: &[ChunkCoord],
    config: CollapseConfig,
    hook: &mut H,
) -> (usize, f32) {
    resolve_overhang_collapse_with_moisture(world, chunks, config, &UniformMoisture::DRY, hook)
}

/// Checks structural support for all suspended intervals within `chunks` using
/// `moisture` to modulate each material's effective cohesion, collapsing any
/// span whose distance from a grounded support exceeds its cohesion limit.
///
/// Returns `(collapsed_intervals, collapsed_volume)`.
pub fn resolve_overhang_collapse_with_moisture<
    H: MechanicsHook + ?Sized,
    M: MoistureField + ?Sized,
>(
    world: &mut TerrainWorld,
    chunks: &[ChunkCoord],
    config: CollapseConfig,
    moisture: &M,
    hook: &mut H,
) -> (usize, f32) {
    resolve_overhang_collapse_with_model(world, chunks, config, moisture, &CohesionSpanModel, hook)
}

/// Checks structural support for all suspended intervals within `chunks` using
/// a caller-supplied [`OverhangStabilityModel`] formula, collapsing any span
/// whose distance from grounded support exceeds its stability limit.
///
/// Returns `(collapsed_intervals, collapsed_volume)`.
pub fn resolve_overhang_collapse_with_model<
    H: MechanicsHook + ?Sized,
    M: MoistureField + ?Sized,
    O: OverhangStabilityModel + ?Sized,
>(
    world: &mut TerrainWorld,
    chunks: &[ChunkCoord],
    config: CollapseConfig,
    moisture: &M,
    overhang_model: &O,
    hook: &mut H,
) -> (usize, f32) {
    if chunks.is_empty() {
        return (0, 0.0);
    }

    let target_set: HashSet<ChunkCoord> = chunks.iter().copied().collect();
    let search_list = collect_halo_chunks(world, &target_set);
    let columns = collect_chunk_columns(world, &search_list);

    // Snapshot intervals per column in the search region and determine which
    // intervals are directly grounded (connected to the base of their column
    // without crossing an air gap).
    let mut intervals_map: HashMap<(i32, i32), Vec<Interval>> =
        HashMap::with_capacity(columns.len());
    let mut dist_map: HashMap<NodeKey, usize> = HashMap::new();
    let mut queue: VecDeque<NodeKey> = VecDeque::new();

    for &(cx, cz) in &columns {
        let Some(col) = world.column(cx, cz) else {
            continue;
        };
        if col.is_empty() {
            continue;
        }
        let ivs = col.intervals().to_vec();

        // Grounded spans: every interval starting from index 0 while touching
        // the previous interval without an air gap.
        let mut grounded = true;
        for (idx, iv) in ivs.iter().enumerate() {
            if idx > 0 && (iv.y_min - ivs[idx - 1].y_max) > INTERVAL_EPSILON {
                grounded = false;
            }
            if grounded {
                let key = NodeKey { cx, cz, idx };
                dist_map.insert(key, 0);
                queue.push_back(key);
            }
        }

        intervals_map.insert((cx, cz), ivs);
    }

    let dist_map = propagate_support_distances(
        &intervals_map,
        dist_map,
        queue,
        config.max_cohesion_span * 2,
    );

    let cell = world.cell_size();
    let cell_area = cell * cell;
    let to_collapse = collect_unsupported_intervals(
        world,
        &columns,
        &target_set,
        &intervals_map,
        &dist_map,
        config.max_cohesion_span,
        moisture,
        overhang_model,
    );

    let mut collapsed_intervals = 0usize;
    let mut collapsed_volume = 0.0_f32;

    for (cx, cz, iv) in to_collapse {
        let volume = iv.thickness() * cell_area;
        let _ = world.column_mut(cx, cz).carve_range(iv.y_min, iv.y_max);

        hook.on_collapse(CollapseEvent {
            column_x: cx,
            column_z: cz,
            y_min: iv.y_min,
            y_max: iv.y_max,
            material: iv.material,
            volume,
        });

        if config.settle_as_rubble {
            settle_rubble_talus(world, cx, cz, iv, config.rubble_spread);
        }

        collapsed_intervals += 1;
        collapsed_volume += volume;
    }

    (collapsed_intervals, collapsed_volume)
}

/// Returns `(floor_y, headroom)` for the highest surface in column `(cx, cz)`
/// at or below `ceiling_y`, along with the vertical clearance before any solid
/// interval above it.
fn floor_and_headroom_below(world: &TerrainWorld, cx: i32, cz: i32, ceiling_y: f32) -> (f32, f32) {
    let Some(col) = world.column(cx, cz) else {
        return (0.0, f32::INFINITY);
    };
    let mut floor_y = 0.0_f32;
    let mut next_ceiling = f32::INFINITY;
    for iv in col.intervals() {
        if iv.y_max <= ceiling_y + INTERVAL_EPSILON {
            floor_y = iv.y_max;
        } else {
            next_ceiling = iv.y_min;
            break;
        }
    }
    (floor_y, (next_ceiling - floor_y).max(0.0))
}

/// Settles a collapsed interval onto the floor beneath `(cx, cz)` and disperses
/// up to `spread_fraction` of its thickness onto lower 4-connected neighbors
/// proportionally to their height drop, strictly conserving 100% of volume.
fn settle_rubble_talus(
    world: &mut TerrainWorld,
    cx: i32,
    cz: i32,
    iv: Interval,
    spread_fraction: f32,
) {
    let thickness = iv.thickness();
    let (center_floor, _) = floor_and_headroom_below(world, cx, cz, iv.y_min);
    let spread = spread_fraction.clamp(0.0, 1.0);

    let mut dispersed = 0.0_f32;
    if spread > 0.0 {
        let impact_peak = center_floor + thickness;
        let mut targets: [(i32, i32, f32, f32, f32); 4] = [(0, 0, 0.0, 0.0, 0.0); 4];
        let mut count = 0usize;
        let mut total_drop = 0.0_f32;

        for (dx, dz) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx + dx;
            let nz = cz + dz;
            let (n_floor, headroom) = floor_and_headroom_below(world, nx, nz, iv.y_min);
            let drop = impact_peak - n_floor;
            if drop > INTERVAL_EPSILON && headroom > INTERVAL_EPSILON {
                targets[count] = (nx, nz, n_floor, headroom, drop);
                count += 1;
                total_drop += drop;
            }
        }

        if count > 0 && total_drop > INTERVAL_EPSILON {
            let desired_spread = thickness * spread;
            for &(nx, nz, n_floor, headroom, drop) in &targets[..count] {
                let share = (desired_spread * (drop / total_drop))
                    .min(headroom)
                    .min(drop);
                if share > INTERVAL_EPSILON {
                    world
                        .column_mut(nx, nz)
                        .insert_material(n_floor, n_floor + share, iv.material);
                    dispersed += share;
                }
            }
        }
    }

    let center_thickness = (thickness - dispersed).max(0.0);
    if center_thickness > INTERVAL_EPSILON {
        world.column_mut(cx, cz).insert_material(
            center_floor,
            center_floor + center_thickness,
            iv.material,
        );
    }
}

/// Identifies intervals in `target_set` that exceed their material's effective
/// cohesion reach without resting on a stable lower interval in the same column.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn collect_unsupported_intervals<M: MoistureField + ?Sized, O: OverhangStabilityModel + ?Sized>(
    world: &TerrainWorld,
    columns: &[(i32, i32)],
    target_set: &HashSet<ChunkCoord>,
    intervals_map: &HashMap<(i32, i32), Vec<Interval>>,
    dist_map: &HashMap<NodeKey, usize>,
    max_cohesion_span: usize,
    moisture: &M,
    overhang_model: &O,
) -> Vec<(i32, i32, Interval)> {
    let cell = world.cell_size();
    let mut to_collapse = Vec::new();
    for &(cx, cz) in columns {
        let (chunk_coord, _, _) = TerrainWorld::column_to_chunk(cx, cz);
        if !target_set.contains(&chunk_coord) {
            continue;
        }
        let Some(ivs) = intervals_map.get(&(cx, cz)) else {
            continue;
        };
        let wx = (cx as f32 + 0.5) * cell;
        let wz = (cz as f32 + 0.5) * cell;
        let mut lower_stable = false;
        for (idx, &iv) in ivs.iter().enumerate() {
            let touching_below = idx > 0 && (iv.y_min - ivs[idx - 1].y_max) <= INTERVAL_EPSILON;
            if touching_below && lower_stable {
                continue;
            }
            let support_dist = dist_map
                .get(&NodeKey { cx, cz, idx })
                .copied()
                .unwrap_or(usize::MAX);
            if support_dist == 0 {
                lower_stable = true;
                continue;
            }
            let m = moisture.sample(wx, f32::midpoint(iv.y_min, iv.y_max), wz);
            let overburden_thickness: f32 = ivs[(idx + 1)..]
                .iter()
                .take_while(|above| above.y_min >= iv.y_max - INTERVAL_EPSILON)
                .map(Interval::thickness)
                .sum();
            let max_span = world.materials().get(iv.material).map_or(0, |mat| {
                overhang_model.max_supported_span(OverhangStabilityContext {
                    material: mat,
                    moisture: m,
                    roof_thickness: iv.thickness(),
                    overburden_thickness,
                    cell_size: cell,
                    max_cohesion_span,
                })
            });
            if support_dist > max_span {
                to_collapse.push((cx, cz, iv));
                lower_stable = false;
            } else {
                lower_stable = true;
            }
        }
    }
    to_collapse
}

/// Multi-source 0-1 BFS propagating horizontal overhang distance from grounded
/// intervals across touching vertical and overlapping 4-connected neighbors.
fn propagate_support_distances(
    intervals_map: &HashMap<(i32, i32), Vec<Interval>>,
    mut dist_map: HashMap<NodeKey, usize>,
    mut queue: VecDeque<NodeKey>,
    max_cohesion_span: usize,
) -> HashMap<NodeKey, usize> {
    while let Some(node) = queue.pop_front() {
        let cur_dist = dist_map[&node];
        let Some(col_ivs) = intervals_map.get(&(node.cx, node.cz)) else {
            continue;
        };
        let cur_iv = col_ivs[node.idx];

        // Vertical touching neighbors in the same column share support distance.
        if node.idx > 0 && (cur_iv.y_min - col_ivs[node.idx - 1].y_max) <= INTERVAL_EPSILON {
            let below = NodeKey {
                cx: node.cx,
                cz: node.cz,
                idx: node.idx - 1,
            };
            if dist_map.get(&below).copied().unwrap_or(usize::MAX) > cur_dist {
                dist_map.insert(below, cur_dist);
                queue.push_front(below);
            }
        }
        if node.idx + 1 < col_ivs.len()
            && (col_ivs[node.idx + 1].y_min - cur_iv.y_max) <= INTERVAL_EPSILON
        {
            let above = NodeKey {
                cx: node.cx,
                cz: node.cz,
                idx: node.idx + 1,
            };
            if dist_map.get(&above).copied().unwrap_or(usize::MAX) > cur_dist {
                dist_map.insert(above, cur_dist);
                queue.push_front(above);
            }
        }

        // Horizontal 4-connected neighbors increment horizontal overhang distance by 1.
        let next_dist = cur_dist + 1;
        if next_dist > max_cohesion_span {
            continue;
        }
        for (nx, nz) in [
            (node.cx - 1, node.cz),
            (node.cx + 1, node.cz),
            (node.cx, node.cz - 1),
            (node.cx, node.cz + 1),
        ] {
            let Some(neighbor_ivs) = intervals_map.get(&(nx, nz)) else {
                continue;
            };
            for (nidx, niv) in neighbor_ivs.iter().enumerate() {
                if cur_iv.y_min < niv.y_max && niv.y_min < cur_iv.y_max {
                    let nkey = NodeKey {
                        cx: nx,
                        cz: nz,
                        idx: nidx,
                    };
                    if dist_map.get(&nkey).copied().unwrap_or(usize::MAX) > next_dist {
                        dist_map.insert(nkey, next_dist);
                        queue.push_back(nkey);
                    }
                }
            }
        }
    }
    dist_map
}

/// Collects allocated chunks within a 1-chunk halo around `targets`.
fn collect_halo_chunks(world: &TerrainWorld, targets: &HashSet<ChunkCoord>) -> Vec<ChunkCoord> {
    let mut search_chunks = HashSet::new();
    for &coord in targets {
        for dx in -1..=1 {
            for dz in -1..=1 {
                let neighbor = ChunkCoord::new(coord.x + dx, coord.z + dz);
                if world.chunk(neighbor).is_some() {
                    search_chunks.insert(neighbor);
                }
            }
        }
    }
    search_chunks.into_iter().collect()
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn max_supported_span(cohesion: f32, max_cohesion_span: usize) -> usize {
    (cohesion.clamp(0.0, 1.0) * max_cohesion_span as f32).floor() as usize
}

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn collect_chunk_columns(world: &TerrainWorld, chunks: &[ChunkCoord]) -> Vec<(i32, i32)> {
    let size = CHUNK_SIZE as i32;
    let mut cols = Vec::with_capacity(chunks.len() * CHUNK_SIZE * CHUNK_SIZE);
    let mut seen: HashSet<ChunkCoord> = HashSet::with_capacity(chunks.len());

    for &coord in chunks {
        if !seen.insert(coord) || world.chunk(coord).is_none() {
            continue;
        }
        let base_x = coord.x * size;
        let base_z = coord.z * size;
        for lz in 0..size {
            for lx in 0..size {
                cols.push((base_x + lx, base_z + lz));
            }
        }
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::presets;

    fn total_world_volume(world: &TerrainWorld) -> f32 {
        let cell_area = world.cell_size() * world.cell_size();
        world
            .chunks()
            .flat_map(|(_, chunk)| chunk.columns().iter())
            .map(|col| col.total_solid_thickness() * cell_area)
            .sum()
    }

    #[test]
    fn sand_tower_slumps_and_conserves_mass() {
        let mut world = TerrainWorld::default();
        for z in 0..16 {
            for x in 0..16 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 2.0, presets::SAND);
            }
        }
        // Build a sharp sand spire in the center.
        world.column_mut(8, 8).raise_top(10.0, presets::SAND);
        let volume_before = total_world_volume(&world);
        let dirty = world.take_dirty_chunks();

        let moved = relax_slumping(
            &mut world,
            &dirty,
            SlumpConfig {
                iterations: 20,
                transfer_rate: 0.4,
                min_transfer: 0.005,
            },
        );
        assert!(moved > 0.0);

        let center_h = world.column(8, 8).unwrap().top_height().unwrap();
        let neighbor_h = world.column(9, 8).unwrap().top_height().unwrap();
        assert!(center_h < 12.0, "spire should slump downward");
        assert!(neighbor_h > 2.0, "neighbors should receive slumped sand");

        let volume_after = total_world_volume(&world);
        assert!(
            (volume_before - volume_after).abs() < 1e-2,
            "mass should be conserved: before={volume_before}, after={volume_after}"
        );
    }

    #[test]
    fn granite_pillar_does_not_slump() {
        let mut world = TerrainWorld::default();
        for z in 0..16 {
            for x in 0..16 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 2.0, presets::BEDROCK);
            }
        }
        world.column_mut(8, 8).raise_top(10.0, presets::BEDROCK);
        let dirty = world.take_dirty_chunks();

        let moved = relax_slumping(&mut world, &dirty, SlumpConfig::default());
        assert!(moved.abs() < f32::EPSILON);
        assert!((world.column(8, 8).unwrap().top_height().unwrap() - 12.0).abs() < 1e-4);
    }

    #[test]
    fn sand_overhang_collapses_and_settles_as_rubble() {
        let mut world = TerrainWorld::default();
        for z in 0..16 {
            for x in 0..16 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 10.0, presets::SAND);
            }
        }
        // Carve a hollow chamber under sand at (8, 8).
        let _ = world.column_mut(8, 8).carve_range(2.0, 6.0);
        assert_eq!(world.column(8, 8).unwrap().air_gaps().len(), 1);

        let volume_before = total_world_volume(&world);
        let dirty = world.take_dirty_chunks();
        let mut events: Vec<CollapseEvent> = Vec::new();

        let (count, vol) =
            resolve_overhang_collapse(&mut world, &dirty, CollapseConfig::default(), &mut events);

        assert_eq!(count, 1);
        assert!((vol - 4.0).abs() < 1e-3);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].material, presets::SAND);

        // Air gap is eliminated and mass settled onto the floor.
        assert_eq!(
            world.column(8, 8).unwrap().air_gaps(),
            [] as [(f32, f32); 0]
        );
        let volume_after = total_world_volume(&world);
        assert!((volume_before - volume_after).abs() < 1e-3);
    }

    #[test]
    fn granite_cave_arch_remains_stable() {
        let mut world = TerrainWorld::default();
        for z in 0..16 {
            for x in 0..16 {
                world
                    .column_mut(x, z)
                    .insert_material(0.0, 12.0, presets::GRANITE);
            }
        }
        // Carve a 3-column-wide tunnel under granite: well within granite's cohesion span.
        for x in 7..=9 {
            let _ = world.column_mut(x, 8).carve_range(3.0, 7.0);
        }
        let dirty = world.take_dirty_chunks();
        let mut events: Vec<CollapseEvent> = Vec::new();

        let (count, _vol) =
            resolve_overhang_collapse(&mut world, &dirty, CollapseConfig::default(), &mut events);

        assert_eq!(count, 0);
        assert_eq!(events, Vec::new());
        assert_eq!(world.column(8, 8).unwrap().air_gaps(), vec![(3.0, 7.0)]);
    }

    #[test]
    fn floating_rock_island_collapses_despite_high_cohesion() {
        let mut world = TerrainWorld::default();
        // Create a completely detached floating granite block at (8, 8) with air below.
        world
            .column_mut(8, 8)
            .insert_material(0.0, 2.0, presets::BEDROCK);
        world
            .column_mut(8, 8)
            .insert_material(8.0, 11.0, presets::GRANITE);

        let dirty = world.take_dirty_chunks();
        let mut events: Vec<CollapseEvent> = Vec::new();

        let report = step_mechanics(
            &mut world,
            &dirty,
            SlumpConfig::default(),
            CollapseConfig {
                max_cohesion_span: 6,
                settle_as_rubble: false,
                ..CollapseConfig::default()
            },
            &mut events,
        );

        assert_eq!(report.collapsed_intervals, 1);
        assert!((report.collapsed_volume - 3.0).abs() < 1e-3);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].material, presets::GRANITE);
        // Since settle_as_rubble is false, only bedrock remains.
        assert!((world.column(8, 8).unwrap().top_height().unwrap() - 2.0).abs() < 1e-4);
    }

    #[test]
    fn topsoil_resting_on_stable_granite_cave_roof_does_not_collapse() {
        let mut world = TerrainWorld::default();
        for z in 0..16 {
            for x in 0..16 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 12.0, presets::GRANITE);
                col.insert_material(12.0, 14.0, presets::TOPSOIL);
            }
        }
        // Carve a 5-column-wide cave under granite + topsoil: granite holds (span 2 <= 5),
        // so the topsoil resting directly on top of it must stay intact.
        for x in 6..=10 {
            let _ = world.column_mut(x, 8).carve_range(3.0, 7.0);
        }
        let dirty = world.take_dirty_chunks();
        let mut events: Vec<CollapseEvent> = Vec::new();

        let (count, _vol) =
            resolve_overhang_collapse(&mut world, &dirty, CollapseConfig::default(), &mut events);

        assert_eq!(count, 0);
        assert_eq!(events, Vec::new());
        assert_eq!(
            world.column(8, 8).unwrap().query_at_y(13.0),
            Some(presets::TOPSOIL)
        );
        assert_eq!(world.column(8, 8).unwrap().air_gaps(), vec![(3.0, 7.0)]);
    }

    #[test]
    fn damp_sand_tower_stays_steeper_than_dry_sand() {
        let build = || {
            let mut w = TerrainWorld::default();
            for z in 0..16 {
                for x in 0..16 {
                    w.column_mut(x, z).insert_material(0.0, 2.0, presets::SAND);
                }
            }
            w.column_mut(8, 8).raise_top(8.0, presets::SAND);
            let dirty = w.take_dirty_chunks();
            (w, dirty)
        };

        let (mut dry_world, dry_dirty) = build();
        let (mut damp_world, damp_dirty) = build();
        let cfg = SlumpConfig {
            iterations: 16,
            transfer_rate: 0.4,
            min_transfer: 0.005,
        };

        let _ =
            relax_slumping_with_moisture(&mut dry_world, &dry_dirty, cfg, &UniformMoisture::DRY);
        let _ =
            relax_slumping_with_moisture(&mut damp_world, &damp_dirty, cfg, &UniformMoisture(0.5));

        let dry_peak = dry_world.column(8, 8).unwrap().top_height().unwrap();
        let damp_peak = damp_world.column(8, 8).unwrap().top_height().unwrap();
        assert!(
            damp_peak > dry_peak,
            "damp sand should hold a steeper peak: damp={damp_peak}, dry={dry_peak}"
        );
    }

    #[test]
    fn water_table_moisture_weakens_saturated_clay_arch() {
        let build = || {
            let mut w = TerrainWorld::default();
            for z in 0..16 {
                for x in 0..16 {
                    w.column_mut(x, z).insert_material(0.0, 10.0, presets::CLAY);
                }
            }
            // Carve a 5x5 clay chamber (center support_dist = 3: holds when dry, collapses when wet).
            for z in 6..=10 {
                for x in 6..=10 {
                    let _ = w.column_mut(x, z).carve_range(2.0, 6.0);
                }
            }
            let dirty = w.take_dirty_chunks();
            (w, dirty)
        };

        let (mut dry_world, dry_dirty) = build();
        let (mut wet_world, wet_dirty) = build();
        let mut dry_events = Vec::new();
        let mut wet_events = Vec::new();

        let (dry_collapsed, _) = resolve_overhang_collapse_with_moisture(
            &mut dry_world,
            &dry_dirty,
            CollapseConfig::default(),
            &UniformMoisture::DRY,
            &mut dry_events,
        );
        let water_table = WaterTableMoisture {
            water_level: 12.0,
            capillary_height: 3.0,
        };
        let (wet_collapsed, _) = resolve_overhang_collapse_with_moisture(
            &mut wet_world,
            &wet_dirty,
            CollapseConfig::default(),
            &water_table,
            &mut wet_events,
        );

        assert_eq!(dry_collapsed, 0, "dry clay arch should hold");
        assert!(wet_collapsed > 0, "saturated clay arch should collapse");
    }

    #[test]
    fn collapsed_overhang_spreads_into_talus_cone_and_conserves_mass() {
        let build = || {
            let mut w = TerrainWorld::default();
            for z in 0..16 {
                for x in 0..16 {
                    w.column_mut(x, z).insert_material(0.0, 2.0, presets::SAND);
                }
            }
            // Detached sand overhang suspended at [6.0, 10.0] above a flat 2.0 floor.
            w.column_mut(8, 8).insert_material(6.0, 10.0, presets::SAND);
            let dirty = w.take_dirty_chunks();
            (w, dirty)
        };

        let (mut spire_world, spire_dirty) = build();
        let (mut talus_world, talus_dirty) = build();
        let volume_before = total_world_volume(&talus_world);

        let mut spire_events = Vec::new();
        let mut talus_events = Vec::new();

        let (spire_count, _) = resolve_overhang_collapse(
            &mut spire_world,
            &spire_dirty,
            CollapseConfig {
                rubble_spread: 0.0,
                ..CollapseConfig::default()
            },
            &mut spire_events,
        );
        let (talus_count, _) = resolve_overhang_collapse(
            &mut talus_world,
            &talus_dirty,
            CollapseConfig::default(),
            &mut talus_events,
        );

        assert_eq!(spire_count, 1);
        assert_eq!(talus_count, 1);

        let volume_after = total_world_volume(&talus_world);
        assert!(
            (volume_before - volume_after).abs() < 1e-3,
            "talus spread must conserve volume: before={volume_before}, after={volume_after}"
        );

        let spire_peak = spire_world.column(8, 8).unwrap().top_height().unwrap();
        let talus_peak = talus_world.column(8, 8).unwrap().top_height().unwrap();
        assert!(
            talus_peak < spire_peak,
            "talus cone should have a lower peak than a single-column spire: talus={talus_peak}, spire={spire_peak}"
        );

        for (nx, nz) in [(7, 8), (9, 8), (8, 7), (8, 9)] {
            let neighbor_h = talus_world.column(nx, nz).unwrap().top_height().unwrap();
            assert!(
                neighbor_h > 2.0 + INTERVAL_EPSILON,
                "neighbor ({nx}, {nz}) should receive talus rubble, got {neighbor_h}"
            );
            assert!(
                neighbor_h < talus_peak,
                "talus skirt ({neighbor_h}) should stay below center peak ({talus_peak})"
            );
        }
    }

    #[test]
    fn cave_floor_rubble_slumps_without_exceeding_ceiling_and_conserves_mass() {
        let mut world = TerrainWorld::default();
        // Build an underground chamber (floor y=2, ceiling y=9..12) across 5x5 columns,
        // with a steep 4m tall topsoil rubble pile on the center cave floor (8, 8).
        for z in 6..=10 {
            for x in 6..=10 {
                let col = world.column_mut(x, z);
                col.insert_material(0.0, 2.0, presets::GRANITE);
                if (x, z) == (8, 8) {
                    col.insert_material(2.0, 6.0, presets::TOPSOIL);
                }
                col.insert_material(9.0, 12.0, presets::GRANITE);
            }
        }

        let vol_before = total_world_volume(&world);
        let moved = relax_slumping(
            &mut world,
            &[ChunkCoord::new(0, 0)],
            SlumpConfig {
                iterations: 12,
                transfer_rate: 0.35,
                min_transfer: 0.01,
            },
        );
        let vol_after = total_world_volume(&world);

        assert!(
            moved > 0.5,
            "expected cave-floor rubble to slump, moved={moved}"
        );
        assert!(
            (vol_before - vol_after).abs() < 1e-3,
            "cave-floor slumping must conserve mass: before={vol_before}, after={vol_after}"
        );

        let center_floor = floor_and_headroom_below(&world, 8, 8, 8.9).0;
        assert!(
            center_floor < 5.0,
            "center cave-floor rubble peak should slump down from 6.0, got {center_floor}"
        );
        for (nx, nz) in [(7, 8), (9, 8), (8, 7), (8, 9)] {
            let (n_floor, headroom) = floor_and_headroom_below(&world, nx, nz, 8.9);
            assert!(
                n_floor > 2.0 + INTERVAL_EPSILON,
                "neighbor cave floor ({nx}, {nz}) should receive slumped rubble, got {n_floor}"
            );
            assert!(
                headroom > 2.0,
                "cave ceiling headroom must be preserved, got {headroom}"
            );
        }
    }

    #[test]
    fn mohr_coulomb_slope_model_holds_cohesive_clay_steeper_than_granular_repose() {
        let build_clay_step = || {
            let mut world = TerrainWorld::new(1.0, crate::MaterialRegistry::with_earth_presets());
            for z in 0..8 {
                for x in 0..8 {
                    let h = if x < 4 { 6.0 } else { 3.5 };
                    world
                        .column_mut(x, z)
                        .insert_material(0.0, h, presets::CLAY);
                }
            }
            world
        };
        let chunks = vec![ChunkCoord::new(0, 0)];
        let cfg = SlumpConfig {
            iterations: 8,
            transfer_rate: 0.4,
            min_transfer: 0.01,
        };

        let mut world_repose = build_clay_step();
        let moved_repose = relax_slumping_with_model(
            &mut world_repose,
            &chunks,
            cfg,
            &UniformMoisture::DRY,
            &AngleOfReposeModel,
        );

        let mut world_mc = build_clay_step();
        let moved_mc = relax_slumping_with_model(
            &mut world_mc,
            &chunks,
            cfg,
            &UniformMoisture::DRY,
            &MohrCoulombSlopeModel::default(),
        );

        assert!(
            moved_repose > moved_mc,
            "expected Mohr–Coulomb cohesion to hold clay steeper than pure angle-of-repose (repose={moved_repose:.2}, mc={moved_mc:.2})"
        );
    }

    #[test]
    fn overburden_beam_model_supports_thick_roof_better_than_thin_loaded_roof() {
        let mats = crate::MaterialRegistry::with_earth_presets();
        let limestone = mats.get(presets::LIMESTONE).expect("limestone preset");
        let model = OverburdenBeamModel::default();

        let thick_unloaded = model.max_supported_span(OverhangStabilityContext {
            material: limestone,
            moisture: 0.0,
            roof_thickness: 3.5,
            overburden_thickness: 0.0,
            cell_size: 1.0,
            max_cohesion_span: 6,
        });
        let thin_overburdened = model.max_supported_span(OverhangStabilityContext {
            material: limestone,
            moisture: 0.0,
            roof_thickness: 0.5,
            overburden_thickness: 6.0,
            cell_size: 1.0,
            max_cohesion_span: 6,
        });

        assert!(
            thick_unloaded > thin_overburdened,
            "expected thick unloaded roof (span={thick_unloaded}) to exceed thin overburdened roof (span={thin_overburdened})"
        );
    }
}
