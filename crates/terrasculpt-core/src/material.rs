//! Material identifiers, physical properties, and registry for terrain strata.

/// Compact identifier referencing a material definition in a [`MaterialRegistry`].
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

/// Built-in preset [`MaterialId`] constants registered by
/// [`MaterialRegistry::with_earth_presets`].
pub mod presets {
    use super::MaterialId;

    /// Loose organic surface soil (easy to dig, moderate repose).
    pub const TOPSOIL: MaterialId = MaterialId::new(0);
    /// Granular dry sand (very easy to dig, low angle of repose, no cohesion).
    pub const SAND: MaterialId = MaterialId::new(1);
    /// Cohesive clay (moderate dig resistance, holds steeper walls).
    pub const CLAY: MaterialId = MaterialId::new(2);
    /// Sedimentary limestone (harder to mine, supports moderate overhangs).
    pub const LIMESTONE: MaterialId = MaterialId::new(3);
    /// Dense igneous granite (high dig resistance, strong cave ceilings).
    pub const GRANITE: MaterialId = MaterialId::new(4);
    /// Indestructible deep bedrock layer.
    pub const BEDROCK: MaterialId = MaterialId::new(5);
}

/// Physical properties governing how a material behaves during sculpting,
/// excavation, slumping, and structural collapse.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialProperties {
    /// Human-readable material name (e.g., `"topsoil"`, `"granite"`).
    pub name: String,
    /// Excavation resistance in `[0.0, +inf)`.
    ///
    /// Lower values dig rapidly; `f32::INFINITY` marks an indestructible
    /// material such as bedrock.
    pub hardness: f32,
    /// Structural cohesion in `[0.0, 1.0]` controlling overhang and cave-roof
    /// stability. `0.0` represents loose granular soil; `1.0` represents solid
    /// self-supporting rock.
    pub cohesion: f32,
    /// Maximum stable surface slope angle in degrees `(0.0, 90.0]`.
    pub angle_of_repose_deg: f32,
    /// Bulk material density in kg/m³.
    pub density: f32,
}

impl MaterialProperties {
    /// Creates a new [`MaterialProperties`] definition with clamped physical bounds.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        hardness: f32,
        cohesion: f32,
        angle_of_repose_deg: f32,
        density: f32,
    ) -> Self {
        Self {
            name: name.into(),
            hardness: if hardness.is_nan() {
                0.0
            } else {
                hardness.max(0.0)
            },
            cohesion: cohesion.clamp(0.0, 1.0),
            angle_of_repose_deg: angle_of_repose_deg.clamp(1.0, 90.0),
            density: density.max(1.0),
        }
    }

    /// Returns `true` if this material cannot be excavated (`hardness` is infinite).
    #[must_use]
    pub fn is_indestructible(&self) -> bool {
        self.hardness.is_infinite()
    }

    /// Returns the tangent of [`Self::angle_of_repose_deg`], representing the
    /// maximum stable vertical rise per unit horizontal distance.
    ///
    /// Returns `f32::INFINITY` when `angle_of_repose_deg >= 90.0`.
    #[must_use]
    pub fn max_slope_tan(&self) -> f32 {
        if self.angle_of_repose_deg >= 89.99 {
            f32::INFINITY
        } else {
            self.angle_of_repose_deg.to_radians().tan()
        }
    }
}

/// Registry mapping [`MaterialId`]s to their [`MaterialProperties`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MaterialRegistry {
    materials: Vec<MaterialProperties>,
}

impl MaterialRegistry {
    /// Creates an empty material registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            materials: Vec::new(),
        }
    }

    /// Creates a registry pre-populated with standard earth and rock presets
    /// matching the constants in [`presets`].
    #[must_use]
    pub fn with_earth_presets() -> Self {
        let mut reg = Self::new();
        let id = reg.register(MaterialProperties::new("topsoil", 0.25, 0.20, 40.0, 1300.0));
        debug_assert_eq!(id, presets::TOPSOIL);
        let id = reg.register(MaterialProperties::new("sand", 0.15, 0.05, 34.0, 1600.0));
        debug_assert_eq!(id, presets::SAND);
        let id = reg.register(MaterialProperties::new("clay", 0.45, 0.55, 62.0, 1850.0));
        debug_assert_eq!(id, presets::CLAY);
        let id = reg.register(MaterialProperties::new(
            "limestone",
            0.75,
            0.85,
            85.0,
            2400.0,
        ));
        debug_assert_eq!(id, presets::LIMESTONE);
        let id = reg.register(MaterialProperties::new("granite", 0.95, 0.95, 89.0, 2650.0));
        debug_assert_eq!(id, presets::GRANITE);
        let id = reg.register(MaterialProperties::new(
            "bedrock",
            f32::INFINITY,
            1.0,
            90.0,
            3000.0,
        ));
        debug_assert_eq!(id, presets::BEDROCK);
        reg
    }

    /// Registers a new material and returns its assigned [`MaterialId`].
    ///
    /// # Panics
    ///
    /// Panics if more than `u16::MAX` materials are registered.
    pub fn register(&mut self, props: MaterialProperties) -> MaterialId {
        let idx = u16::try_from(self.materials.len())
            .expect("MaterialRegistry exceeded u16::MAX materials");
        self.materials.push(props);
        MaterialId::new(idx)
    }

    /// Looks up the properties for `id`, returning `None` if unregistered.
    #[must_use]
    pub fn get(&self, id: MaterialId) -> Option<&MaterialProperties> {
        self.materials.get(usize::from(id.raw()))
    }

    /// Returns the number of registered materials.
    #[must_use]
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    /// Returns `true` if no materials are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    /// Iterates over all `(MaterialId, &MaterialProperties)` entries.
    pub fn iter(&self) -> impl Iterator<Item = (MaterialId, &MaterialProperties)> {
        self.materials.iter().enumerate().map(|(i, props)| {
            let id = u16::try_from(i).unwrap_or(u16::MAX);
            (MaterialId::new(id), props)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earth_presets_match_constants_and_ordering() {
        let reg = MaterialRegistry::with_earth_presets();
        assert_eq!(reg.len(), 6);
        assert!(!reg.is_empty());

        let sand = reg.get(presets::SAND).unwrap();
        let topsoil = reg.get(presets::TOPSOIL).unwrap();
        let granite = reg.get(presets::GRANITE).unwrap();
        let bedrock = reg.get(presets::BEDROCK).unwrap();

        assert_eq!(sand.name, "sand");
        assert!(sand.hardness < topsoil.hardness);
        assert!(topsoil.hardness < granite.hardness);
        assert!(!granite.is_indestructible());
        assert!(bedrock.is_indestructible());
        assert!(sand.max_slope_tan() < topsoil.max_slope_tan());
        assert!(bedrock.max_slope_tan().is_infinite());
    }

    #[test]
    fn custom_material_registration_and_clamping() {
        let mut reg = MaterialRegistry::with_earth_presets();
        let ore = reg.register(MaterialProperties::new("iron_ore", -1.0, 2.5, 120.0, 0.0));
        assert_eq!(ore.raw(), 6);

        let props = reg.get(ore).unwrap();
        assert_eq!(props.name, "iron_ore");
        assert!((props.hardness - 0.0).abs() < f32::EPSILON);
        assert!((props.cohesion - 1.0).abs() < f32::EPSILON);
        assert!((props.angle_of_repose_deg - 90.0).abs() < f32::EPSILON);
        assert!((props.density - 1.0).abs() < f32::EPSILON);
        assert_eq!(reg.get(MaterialId::new(999)), None);
    }
}
