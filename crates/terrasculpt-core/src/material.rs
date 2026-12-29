//! Material identifier types for terrain strata.

/// Compact identifier referencing a material definition in a terrain world.
///
/// Air/empty space is represented by the absence of an interval (`Option::None`)
/// rather than a dedicated `MaterialId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct MaterialId(pub u16);

impl MaterialId {
    /// Creates a new `MaterialId` from a raw `u16` index.
    #[must_use]
    pub const fn new(id: u16) -> Self {
        Self(id)
    }

    /// Returns the underlying raw `u16` identifier.
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }
}
