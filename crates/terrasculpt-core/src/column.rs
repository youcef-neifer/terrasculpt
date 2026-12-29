//! 2.5D layered material interval stacks for vertical terrain columns.
//!
//! Each `(x, z)` column stores an ordered list of continuous vertical spans
//! `[y_min, y_max]` tagged with a [`MaterialId`]. Air gaps (caves, tunnels,
//! overhangs) are represented naturally by gaps between consecutive solid
//! intervals.

use crate::material::MaterialId;

/// Minimum thickness for a valid solid interval and touch threshold for
/// coalescing adjacent intervals of the same material.
pub const INTERVAL_EPSILON: f32 = 1e-5;

/// A continuous vertical span of a single solid material within a column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    /// Lower elevation bound (inclusive).
    pub y_min: f32,
    /// Upper elevation bound (exclusive for point queries, except at the
    /// exact top boundary when desired).
    pub y_max: f32,
    /// Material filling this vertical span.
    pub material: MaterialId,
}

impl Interval {
    /// Creates a new valid interval if both bounds are finite and
    /// `y_max - y_min > INTERVAL_EPSILON`.
    #[must_use]
    pub fn new(y_min: f32, y_max: f32, material: MaterialId) -> Option<Self> {
        if !y_min.is_finite() || !y_max.is_finite() || (y_max - y_min) <= INTERVAL_EPSILON {
            return None;
        }
        Some(Self {
            y_min,
            y_max,
            material,
        })
    }

    /// Returns the vertical thickness (`y_max - y_min`) of this interval.
    #[must_use]
    pub fn thickness(&self) -> f32 {
        self.y_max - self.y_min
    }

    /// Returns `true` if `y` lies within `[y_min, y_max]`.
    #[must_use]
    pub fn contains_y(&self, y: f32) -> bool {
        y >= self.y_min && y <= self.y_max
    }
}

/// Amount of a single material removed during a carve operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemovedSlice {
    /// Material that was excavated.
    pub material: MaterialId,
    /// Total vertical thickness removed from the column for this material.
    pub thickness: f32,
}

/// Ordered vertical stack of non-overlapping solid material intervals.
///
/// # Invariants
///
/// 1. Intervals are strictly sorted by `y_min`.
/// 2. Intervals never overlap (`prev.y_max <= next.y_min`).
/// 3. Adjacent touching intervals (`next.y_min - prev.y_max <= INTERVAL_EPSILON`)
///    with the same [`MaterialId`] are coalesced into a single interval.
/// 4. Every interval has finite bounds and thickness `> INTERVAL_EPSILON`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ColumnStack {
    intervals: Vec<Interval>,
}

impl ColumnStack {
    /// Creates an empty column (all air).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            intervals: Vec::new(),
        }
    }

    /// Constructs a column by inserting an iterator of intervals in order.
    ///
    /// Later intervals overwrite overlapping portions of earlier ones, and all
    /// stack invariants are enforced.
    #[must_use]
    pub fn from_intervals(iter: impl IntoIterator<Item = Interval>) -> Self {
        let mut stack = Self::new();
        for iv in iter {
            stack.insert_material(iv.y_min, iv.y_max, iv.material);
        }
        stack
    }

    /// Returns the underlying sorted slice of solid intervals.
    #[must_use]
    pub fn intervals(&self) -> &[Interval] {
        &self.intervals
    }

    /// Returns `true` if the column contains no solid intervals.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    /// Returns the number of solid intervals in the column.
    #[must_use]
    pub fn len(&self) -> usize {
        self.intervals.len()
    }

    /// Removes all intervals from the column.
    pub fn clear(&mut self) {
        self.intervals.clear();
    }

    /// Inserts a solid material span `[y_min, y_max]`, overwriting any existing
    /// material in that range and coalescing adjacent identical materials.
    ///
    /// Does nothing if bounds are non-finite or `y_max - y_min <= INTERVAL_EPSILON`.
    pub fn insert_material(&mut self, y_min: f32, y_max: f32, material: MaterialId) {
        let Some(new_iv) = Interval::new(y_min, y_max, material) else {
            return;
        };

        // Remove any existing solid material inside [y_min, y_max].
        let _ = self.carve_range(new_iv.y_min, new_iv.y_max);

        // Find sorted insertion point by y_min.
        let pos = self.intervals.partition_point(|iv| iv.y_min < new_iv.y_min);
        self.intervals.insert(pos, new_iv);
        self.coalesce();
    }

    /// Carves (removes) all solid material within `[y_min, y_max]`.
    ///
    /// Carving inside the middle of a solid interval splits it into a floor and
    /// ceiling separated by an air gap (forming a cave or overhang). Returns
    /// the removed thickness aggregated per [`MaterialId`].
    pub fn carve_range(&mut self, y_min: f32, y_max: f32) -> Vec<RemovedSlice> {
        if !y_min.is_finite() || !y_max.is_finite() || (y_max - y_min) <= INTERVAL_EPSILON {
            return Vec::new();
        }

        let mut removed: Vec<RemovedSlice> = Vec::new();
        let mut next: Vec<Interval> = Vec::with_capacity(self.intervals.len() + 1);

        for iv in &self.intervals {
            // Completely outside the carve range.
            if iv.y_max <= y_min || iv.y_min >= y_max {
                next.push(*iv);
                continue;
            }

            // Record the overlapping thickness removed from this interval.
            let overlap_min = iv.y_min.max(y_min);
            let overlap_max = iv.y_max.min(y_max);
            let overlap = overlap_max - overlap_min;
            if overlap > INTERVAL_EPSILON {
                record_removed(&mut removed, iv.material, overlap);
            }

            // Keep lower remainder if thick enough.
            if let Some(lower) = Interval::new(iv.y_min, y_min, iv.material) {
                next.push(lower);
            }
            // Keep upper remainder if thick enough.
            if let Some(upper) = Interval::new(y_max, iv.y_max, iv.material) {
                next.push(upper);
            }
        }

        self.intervals = next;
        self.coalesce();
        removed
    }

    /// Raises the top of the column by `delta` with `material`.
    ///
    /// If the column is empty, inserts `[0.0, delta]`. If the topmost interval
    /// already has the same `material`, it is extended seamlessly; otherwise a
    /// new stratum is stacked directly on top.
    pub fn raise_top(&mut self, delta: f32, material: MaterialId) {
        if !delta.is_finite() || delta <= INTERVAL_EPSILON {
            return;
        }

        let base = self.top_height().unwrap_or(0.0);
        self.insert_material(base, base + delta, material);
    }

    /// Queries the material at elevation `y`, returning `None` if `y` is in air.
    #[must_use]
    pub fn query_at_y(&self, y: f32) -> Option<MaterialId> {
        if !y.is_finite() || self.intervals.is_empty() {
            return None;
        }

        // First interval whose y_max >= y.
        let idx = self.intervals.partition_point(|iv| iv.y_max < y);
        let iv = self.intervals.get(idx)?;
        if iv.contains_y(y) {
            Some(iv.material)
        } else {
            None
        }
    }

    /// Returns `true` if elevation `y` is inside any solid interval.
    #[must_use]
    pub fn is_solid_at(&self, y: f32) -> bool {
        self.query_at_y(y).is_some()
    }

    /// Returns the highest solid elevation in the column, if non-empty.
    #[must_use]
    pub fn top_height(&self) -> Option<f32> {
        self.intervals.last().map(|iv| iv.y_max)
    }

    /// Returns the lowest solid elevation in the column, if non-empty.
    #[must_use]
    pub fn bottom_height(&self) -> Option<f32> {
        self.intervals.first().map(|iv| iv.y_min)
    }

    /// Returns the top elevation of every contiguous solid span separated by an
    /// air gap (e.g., cave floors and the top ground surface), sorted ascending.
    #[must_use]
    pub fn surface_heights(&self) -> Vec<f32> {
        let mut surfaces = Vec::new();
        for (i, iv) in self.intervals.iter().enumerate() {
            let is_top_of_span = match self.intervals.get(i + 1) {
                None => true,
                Some(next) => (next.y_min - iv.y_max) > INTERVAL_EPSILON,
            };
            if is_top_of_span {
                surfaces.push(iv.y_max);
            }
        }
        surfaces
    }

    /// Returns all interior air gaps `(floor_y, ceiling_y)` between consecutive
    /// solid spans (caves, tunnels, and overhangs), sorted ascending.
    #[must_use]
    pub fn air_gaps(&self) -> Vec<(f32, f32)> {
        let mut gaps = Vec::new();
        for pair in self.intervals.windows(2) {
            let lower = pair[0];
            let upper = pair[1];
            if (upper.y_min - lower.y_max) > INTERVAL_EPSILON {
                gaps.push((lower.y_max, upper.y_min));
            }
        }
        gaps
    }

    /// Returns the sum of thicknesses of all solid intervals in the column.
    #[must_use]
    pub fn total_solid_thickness(&self) -> f32 {
        self.intervals.iter().map(Interval::thickness).sum()
    }

    /// Coalesces adjacent touching intervals that share the same `MaterialId`.
    fn coalesce(&mut self) {
        if self.intervals.len() < 2 {
            return;
        }

        let mut write = 0;
        for read in 1..self.intervals.len() {
            let cur = self.intervals[read];
            let prev = &mut self.intervals[write];
            if prev.material == cur.material && (cur.y_min - prev.y_max) <= INTERVAL_EPSILON {
                prev.y_max = prev.y_max.max(cur.y_max);
            } else {
                write += 1;
                self.intervals[write] = cur;
            }
        }
        self.intervals.truncate(write + 1);
    }
}

fn record_removed(removed: &mut Vec<RemovedSlice>, material: MaterialId, thickness: f32) {
    if let Some(existing) = removed.iter_mut().find(|r| r.material == material) {
        existing.thickness += thickness;
    } else {
        removed.push(RemovedSlice {
            material,
            thickness,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BEDROCK: MaterialId = MaterialId::new(1);
    const ROCK: MaterialId = MaterialId::new(2);
    const CLAY: MaterialId = MaterialId::new(3);
    const TOPSOIL: MaterialId = MaterialId::new(4);
    const ORE: MaterialId = MaterialId::new(5);

    fn assert_invariants(stack: &ColumnStack) {
        for iv in stack.intervals() {
            assert!(iv.y_min.is_finite() && iv.y_max.is_finite());
            assert!(
                iv.thickness() > INTERVAL_EPSILON,
                "interval too thin: {iv:?}"
            );
        }
        for pair in stack.intervals().windows(2) {
            let a = pair[0];
            let b = pair[1];
            assert!(
                a.y_max <= b.y_min + INTERVAL_EPSILON,
                "overlapping intervals: {a:?} and {b:?}"
            );
            if (b.y_min - a.y_max) <= INTERVAL_EPSILON {
                assert_ne!(
                    a.material, b.material,
                    "uncoalesced adjacent intervals: {a:?} and {b:?}"
                );
            }
        }
    }

    fn approx_eq(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-4, "expected {b}, got {a}");
    }

    #[test]
    fn empty_column_queries() {
        let stack = ColumnStack::new();
        assert!(stack.is_empty());
        assert_eq!(stack.len(), 0);
        assert_eq!(stack.top_height(), None);
        assert_eq!(stack.bottom_height(), None);
        assert_eq!(stack.query_at_y(0.0), None);
        assert!(!stack.is_solid_at(0.0));
        assert_eq!(stack.surface_heights(), [] as [f32; 0]);
        assert_eq!(stack.air_gaps(), [] as [(f32, f32); 0]);
        approx_eq(stack.total_solid_thickness(), 0.0);
    }

    #[test]
    fn stacked_strata_and_queries() {
        let mut col = ColumnStack::new();
        col.insert_material(0.0, 2.0, BEDROCK);
        col.insert_material(2.0, 10.0, ROCK);
        col.insert_material(10.0, 12.0, CLAY);
        col.insert_material(12.0, 13.5, TOPSOIL);
        assert_invariants(&col);

        assert_eq!(col.len(), 4);
        assert_eq!(col.bottom_height(), Some(0.0));
        assert_eq!(col.top_height(), Some(13.5));
        assert_eq!(col.query_at_y(-1.0), None);
        assert_eq!(col.query_at_y(1.0), Some(BEDROCK));
        assert_eq!(col.query_at_y(6.0), Some(ROCK));
        assert_eq!(col.query_at_y(11.0), Some(CLAY));
        assert_eq!(col.query_at_y(13.0), Some(TOPSOIL));
        assert_eq!(col.query_at_y(14.0), None);

        // No air gaps: single top surface.
        assert_eq!(col.surface_heights(), vec![13.5]);
        assert_eq!(col.air_gaps(), [] as [(f32, f32); 0]);
        approx_eq(col.total_solid_thickness(), 13.5);
    }

    #[test]
    fn carve_cave_splits_rock_and_creates_air_gap() {
        let mut col = ColumnStack::new();
        col.insert_material(0.0, 20.0, ROCK);
        col.insert_material(20.0, 22.0, TOPSOIL);

        let removed = col.carve_range(6.0, 11.0);
        assert_invariants(&col);

        assert_eq!(removed.len(), 1);
        assert_eq!(removed[0].material, ROCK);
        approx_eq(removed[0].thickness, 5.0);

        assert_eq!(col.len(), 3);
        assert_eq!(col.query_at_y(4.0), Some(ROCK));
        assert_eq!(col.query_at_y(8.5), None);
        assert_eq!(col.query_at_y(15.0), Some(ROCK));
        assert_eq!(col.query_at_y(21.0), Some(TOPSOIL));

        assert_eq!(col.air_gaps(), vec![(6.0, 11.0)]);
        assert_eq!(col.surface_heights(), vec![6.0, 22.0]);
        approx_eq(col.total_solid_thickness(), 17.0);
    }

    #[test]
    fn carve_across_multiple_strata_reports_each_material() {
        let mut col = ColumnStack::new();
        col.insert_material(0.0, 10.0, ROCK);
        col.insert_material(10.0, 14.0, CLAY);
        col.insert_material(14.0, 16.0, TOPSOIL);

        let removed = col.carve_range(8.0, 15.0);
        assert_invariants(&col);

        assert_eq!(removed.len(), 3);
        assert_eq!(removed[0].material, ROCK);
        approx_eq(removed[0].thickness, 2.0);
        assert_eq!(removed[1].material, CLAY);
        approx_eq(removed[1].thickness, 4.0);
        assert_eq!(removed[2].material, TOPSOIL);
        approx_eq(removed[2].thickness, 1.0);

        assert_eq!(col.air_gaps(), vec![(8.0, 15.0)]);
        assert_eq!(col.surface_heights(), vec![8.0, 16.0]);
    }

    #[test]
    fn insert_ore_vein_splits_and_coalesces_cleanly() {
        let mut col = ColumnStack::new();
        col.insert_material(0.0, 20.0, ROCK);
        col.insert_material(5.0, 9.0, ORE);
        assert_invariants(&col);
        assert_eq!(col.len(), 3);
        assert_eq!(col.query_at_y(7.0), Some(ORE));

        // Refill the ore vein back with rock -> should coalesce into one interval.
        col.insert_material(5.0, 9.0, ROCK);
        assert_invariants(&col);
        assert_eq!(col.len(), 1);
        assert_eq!(col.intervals()[0], Interval::new(0.0, 20.0, ROCK).unwrap());
    }

    #[test]
    fn raise_top_extends_same_material_or_stacks_new() {
        let mut col = ColumnStack::new();
        col.raise_top(3.0, ROCK);
        col.raise_top(2.5, ROCK);
        assert_invariants(&col);
        assert_eq!(col.len(), 1);
        approx_eq(col.top_height().unwrap(), 5.5);

        col.raise_top(1.5, TOPSOIL);
        assert_invariants(&col);
        assert_eq!(col.len(), 2);
        approx_eq(col.top_height().unwrap(), 7.0);
        assert_eq!(col.query_at_y(6.5), Some(TOPSOIL));
    }

    #[test]
    fn multiple_stacked_caves() {
        let mut col = ColumnStack::new();
        col.insert_material(0.0, 30.0, ROCK);
        let _ = col.carve_range(5.0, 10.0);
        let _ = col.carve_range(15.0, 22.0);
        assert_invariants(&col);

        assert_eq!(col.air_gaps(), vec![(5.0, 10.0), (15.0, 22.0)]);
        assert_eq!(col.surface_heights(), vec![5.0, 15.0, 30.0]);
    }

    #[test]
    fn edge_cases_invalid_and_full_carve() {
        let mut col = ColumnStack::new();
        col.insert_material(f32::NAN, 5.0, ROCK);
        col.insert_material(0.0, f32::INFINITY, ROCK);
        col.insert_material(5.0, 5.0, ROCK);
        col.insert_material(10.0, 2.0, ROCK);
        col.raise_top(-3.0, ROCK);
        col.raise_top(f32::NAN, ROCK);
        assert!(col.is_empty());

        col.insert_material(0.0, 10.0, ROCK);
        let removed = col.carve_range(-5.0, 25.0);
        assert_invariants(&col);
        assert!(col.is_empty());
        assert_eq!(removed.len(), 1);
        approx_eq(removed[0].thickness, 10.0);
    }

    #[test]
    fn from_intervals_enforces_invariants() {
        let col = ColumnStack::from_intervals([
            Interval::new(0.0, 10.0, ROCK).unwrap(),
            Interval::new(8.0, 15.0, ROCK).unwrap(),
            Interval::new(4.0, 6.0, ORE).unwrap(),
        ]);
        assert_invariants(&col);
        assert_eq!(col.len(), 3);
        assert_eq!(col.query_at_y(5.0), Some(ORE));
        assert_eq!(col.query_at_y(12.0), Some(ROCK));
    }
}
