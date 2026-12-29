//! Chunked 2D sparse terrain world storage with dirty-chunk tracking.

use std::collections::{HashMap, HashSet};

use crate::column::ColumnStack;
use crate::material::{MaterialId, MaterialRegistry};

/// Number of columns along each horizontal axis (`x` and `z`) in a [`Chunk`].
pub const CHUNK_SIZE: usize = 16;

/// Signed 2D chunk coordinate in chunk-space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ChunkCoord {
    /// Chunk index along the X axis.
    pub x: i32,
    /// Chunk index along the Z axis.
    pub z: i32,
}

impl ChunkCoord {
    /// Creates a new [`ChunkCoord`].
    #[must_use]
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }
}

/// Fixed `CHUNK_SIZE x CHUNK_SIZE` 2D grid of vertical [`ColumnStack`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    columns: Vec<ColumnStack>,
}

impl Default for Chunk {
    fn default() -> Self {
        Self::new()
    }
}

impl Chunk {
    /// Creates a new empty chunk (all columns are air).
    #[must_use]
    pub fn new() -> Self {
        Self {
            columns: vec![ColumnStack::new(); CHUNK_SIZE * CHUNK_SIZE],
        }
    }

    /// Returns a reference to the column at local coordinates `(lx, lz)`.
    ///
    /// Returns `None` if `lx >= CHUNK_SIZE` or `lz >= CHUNK_SIZE`.
    #[must_use]
    pub fn get(&self, lx: usize, lz: usize) -> Option<&ColumnStack> {
        if lx >= CHUNK_SIZE || lz >= CHUNK_SIZE {
            return None;
        }
        Some(&self.columns[Self::index(lx, lz)])
    }

    /// Returns a mutable reference to the column at local coordinates `(lx, lz)`.
    ///
    /// Returns `None` if `lx >= CHUNK_SIZE` or `lz >= CHUNK_SIZE`.
    #[must_use]
    pub fn get_mut(&mut self, lx: usize, lz: usize) -> Option<&mut ColumnStack> {
        if lx >= CHUNK_SIZE || lz >= CHUNK_SIZE {
            return None;
        }
        let idx = Self::index(lx, lz);
        Some(&mut self.columns[idx])
    }

    /// Returns all columns in row-major (`z * CHUNK_SIZE + x`) order.
    #[must_use]
    pub fn columns(&self) -> &[ColumnStack] {
        &self.columns
    }

    #[inline]
    const fn index(lx: usize, lz: usize) -> usize {
        lz * CHUNK_SIZE + lx
    }
}

/// Sparse 2D chunked terrain world storing layered material columns and
/// tracking dirty chunks for incremental meshing and soil mechanics.
#[derive(Debug, Clone)]
pub struct TerrainWorld {
    cell_size: f32,
    materials: MaterialRegistry,
    chunks: HashMap<ChunkCoord, Chunk>,
    dirty_chunks: HashSet<ChunkCoord>,
}

impl Default for TerrainWorld {
    fn default() -> Self {
        Self::new(1.0, MaterialRegistry::with_earth_presets())
    }
}

impl TerrainWorld {
    /// Creates a new empty [`TerrainWorld`] with horizontal column spacing
    /// `cell_size` (clamped to `>= 1e-3`) and the given [`MaterialRegistry`].
    #[must_use]
    pub fn new(cell_size: f32, materials: MaterialRegistry) -> Self {
        let clamped_cell = if cell_size.is_finite() && cell_size >= 1e-3 {
            cell_size
        } else {
            1.0
        };
        Self {
            cell_size: clamped_cell,
            materials,
            chunks: HashMap::new(),
            dirty_chunks: HashSet::new(),
        }
    }

    /// Returns the horizontal world-space spacing between adjacent columns.
    #[must_use]
    pub const fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// Returns a reference to the world's [`MaterialRegistry`].
    #[must_use]
    pub const fn materials(&self) -> &MaterialRegistry {
        &self.materials
    }

    /// Returns a mutable reference to the world's [`MaterialRegistry`].
    #[must_use]
    pub const fn materials_mut(&mut self) -> &mut MaterialRegistry {
        &mut self.materials
    }

    /// Converts continuous world `(x, z)` coordinates to discrete column indices.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn world_to_column(&self, x: f32, z: f32) -> (i32, i32) {
        let cx = (x / self.cell_size).floor() as i32;
        let cz = (z / self.cell_size).floor() as i32;
        (cx, cz)
    }

    /// Splits a discrete column coordinate `(cx, cz)` into its owning
    /// [`ChunkCoord`] and local `(lx, lz)` indices within `0..CHUNK_SIZE`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub const fn column_to_chunk(cx: i32, cz: i32) -> (ChunkCoord, usize, usize) {
        let size = CHUNK_SIZE as i32;
        let chunk_x = cx.div_euclid(size);
        let chunk_z = cz.div_euclid(size);
        let lx = cx.rem_euclid(size).cast_unsigned() as usize;
        let lz = cz.rem_euclid(size).cast_unsigned() as usize;
        (ChunkCoord::new(chunk_x, chunk_z), lx, lz)
    }

    /// Returns a reference to the chunk at `coord`, if allocated.
    #[must_use]
    pub fn chunk(&self, coord: ChunkCoord) -> Option<&Chunk> {
        self.chunks.get(&coord)
    }

    /// Returns the number of currently allocated chunks.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Iterates over all allocated `(ChunkCoord, &Chunk)` pairs.
    pub fn chunks(&self) -> impl Iterator<Item = (ChunkCoord, &Chunk)> {
        self.chunks.iter().map(|(&coord, chunk)| (coord, chunk))
    }

    /// Returns a reference to the column at `(cx, cz)`, if its chunk exists.
    #[must_use]
    pub fn column(&self, cx: i32, cz: i32) -> Option<&ColumnStack> {
        let (coord, lx, lz) = Self::column_to_chunk(cx, cz);
        self.chunks.get(&coord)?.get(lx, lz)
    }

    /// Returns a mutable reference to the column at `(cx, cz)`, allocating its
    /// chunk if absent and marking the chunk (plus any neighboring chunks if
    /// `(cx, cz)` lies on a chunk border) as dirty.
    pub fn column_mut(&mut self, cx: i32, cz: i32) -> &mut ColumnStack {
        let (coord, lx, lz) = Self::column_to_chunk(cx, cz);
        self.mark_dirty_with_neighbors(coord, lx, lz);
        let chunk = self.chunks.entry(coord).or_default();
        &mut chunk.columns[Chunk::index(lx, lz)]
    }

    /// Queries the material at continuous world position `(x, y, z)`.
    ///
    /// Returns `None` if the point is in air or in an unallocated chunk.
    #[must_use]
    pub fn query_material_at(&self, x: f32, y: f32, z: f32) -> Option<MaterialId> {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return None;
        }
        let (cx, cz) = self.world_to_column(x, z);
        self.column(cx, cz)?.query_at_y(y)
    }

    /// Returns `true` if continuous world position `(x, y, z)` is solid.
    #[must_use]
    pub fn is_solid_at(&self, x: f32, y: f32, z: f32) -> bool {
        self.query_material_at(x, y, z).is_some()
    }

    /// Explicitly marks `coord` as dirty.
    pub fn mark_dirty(&mut self, coord: ChunkCoord) {
        self.dirty_chunks.insert(coord);
    }

    /// Returns an iterator over all currently dirty [`ChunkCoord`]s.
    pub fn dirty_chunks(&self) -> impl Iterator<Item = ChunkCoord> + '_ {
        self.dirty_chunks.iter().copied()
    }

    /// Drains and returns all dirty [`ChunkCoord`]s sorted deterministically.
    pub fn take_dirty_chunks(&mut self) -> Vec<ChunkCoord> {
        let mut dirty: Vec<ChunkCoord> = self.dirty_chunks.drain().collect();
        dirty.sort_unstable();
        dirty
    }

    /// Applies a [`crate::sculpt::SculptOp`] to this world and returns its
    /// excavation summary.
    pub fn apply_sculpt<O: crate::sculpt::SculptOp + ?Sized>(
        &mut self,
        op: &O,
    ) -> crate::sculpt::SculptResult {
        op.apply(self)
    }

    /// Marks `coord` dirty, plus adjacent neighbor chunks whenever `(lx, lz)`
    /// touches a chunk boundary so border stitching and slumping stay consistent.
    fn mark_dirty_with_neighbors(&mut self, coord: ChunkCoord, lx: usize, lz: usize) {
        self.dirty_chunks.insert(coord);

        let x_offsets = -i32::from(lx == 0)..=i32::from(lx + 1 == CHUNK_SIZE);
        let z_offsets = -i32::from(lz == 0)..=i32::from(lz + 1 == CHUNK_SIZE);

        for ox in x_offsets {
            for oz in z_offsets.clone() {
                if ox != 0 || oz != 0 {
                    self.dirty_chunks
                        .insert(ChunkCoord::new(coord.x + ox, coord.z + oz));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::presets;

    #[test]
    fn column_to_chunk_handles_positive_and_negative_coords() {
        assert_eq!(
            TerrainWorld::column_to_chunk(0, 0),
            (ChunkCoord::new(0, 0), 0, 0)
        );
        assert_eq!(
            TerrainWorld::column_to_chunk(15, 16),
            (ChunkCoord::new(0, 1), 15, 0)
        );
        assert_eq!(
            TerrainWorld::column_to_chunk(-1, -1),
            (ChunkCoord::new(-1, -1), CHUNK_SIZE - 1, CHUNK_SIZE - 1)
        );
        assert_eq!(
            TerrainWorld::column_to_chunk(-16, -17),
            (ChunkCoord::new(-1, -2), 0, CHUNK_SIZE - 1)
        );
    }

    #[test]
    fn sparse_allocation_and_world_queries() {
        let mut world = TerrainWorld::default();
        assert_eq!(world.chunk_count(), 0);
        assert!(!world.is_solid_at(-2.5, 5.0, 3.2));

        let col = world.column_mut(-3, 3);
        col.insert_material(0.0, 10.0, presets::LIMESTONE);
        let _ = col.carve_range(3.0, 6.0);

        assert_eq!(world.chunk_count(), 1);
        assert_eq!(
            world.query_material_at(-2.5, 2.0, 3.2),
            Some(presets::LIMESTONE)
        );
        assert_eq!(world.query_material_at(-2.5, 4.5, 3.2), None);
        assert!(world.is_solid_at(-2.5, 8.0, 3.2));
    }

    #[test]
    fn dirty_tracking_marks_interior_edge_and_corner_neighbors() {
        let mut world = TerrainWorld::default();

        // Interior column: only owning chunk is dirty.
        let _ = world.column_mut(5, 5);
        assert_eq!(world.take_dirty_chunks(), vec![ChunkCoord::new(0, 0)]);
        assert_eq!(world.take_dirty_chunks(), Vec::<ChunkCoord>::new());

        // Edge column (lx = 0, interior lz = 5): owning chunk + (-1, 0).
        let _ = world.column_mut(0, 5);
        assert_eq!(
            world.take_dirty_chunks(),
            vec![ChunkCoord::new(-1, 0), ChunkCoord::new(0, 0)]
        );

        // Corner column (lx = 0, lz = 0): owning chunk + 3 neighbors.
        let _ = world.column_mut(0, 0);
        assert_eq!(
            world.take_dirty_chunks(),
            vec![
                ChunkCoord::new(-1, -1),
                ChunkCoord::new(-1, 0),
                ChunkCoord::new(0, -1),
                ChunkCoord::new(0, 0),
            ]
        );
    }

    #[test]
    fn custom_cell_size_mapping() {
        let world = TerrainWorld::new(0.5, MaterialRegistry::with_earth_presets());
        assert!((world.cell_size() - 0.5).abs() < f32::EPSILON);
        assert_eq!(world.world_to_column(1.25, -0.25), (2, -1));
    }
}
