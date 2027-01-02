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
    /// Void fraction in `[0.0, 1.0]` representing how much water the material
    /// can absorb before pore pressure destabilizes it.
    pub porosity: f32,
    /// Cohesion adjustment in `[-1.0, 1.0]` at moderate dampness (`moisture = 0.5`).
    ///
    /// Positive values model capillary binding (e.g., damp sand holding steeper
    /// slopes); negative values model softening (e.g., slippery wet clay).
    pub wet_cohesion_delta: f32,
    /// Hydraulic conductivity / permeability in `[0.0, 1.0]` controlling how
    /// rapidly surface water infiltrates and groundwater seeps laterally through
    /// this stratum (`0.0` = impermeable bedrock, `1.0` = loose gravel/sand).
    pub permeability: f32,
    /// Overall susceptibility to hydraulic and thermal erosion in `[0.0, 1.0]`
    /// (`0.0` = immune bedrock, `1.0` = loose unconsolidated sand/silt).
    pub erodibility: f32,
    /// Hydraulic sediment pickup (dissolution) rate in `[0.0, 1.0]`.
    pub dissolution_rate: f32,
    /// Suspended sediment settling (deposition) rate in `[0.0, 1.0]`.
    pub deposition_rate: f32,
    /// Target deposited sediment material when this stratum is eroded and
    /// redeposited downstream (e.g., weathered rock depositing as sand/gravel).
    /// `None` deposits back as this material itself.
    pub sediment_material: Option<MaterialId>,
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
            porosity: 0.0,
            wet_cohesion_delta: 0.0,
            permeability: 0.2,
            erodibility: 0.3,
            dissolution_rate: 0.3,
            deposition_rate: 0.5,
            sediment_material: None,
        }
    }

    /// Configures `porosity` (`[0.0, 1.0]`) and `wet_cohesion_delta` (`[-1.0, 1.0]`).
    #[must_use]
    pub fn with_moisture_profile(mut self, porosity: f32, wet_cohesion_delta: f32) -> Self {
        self.porosity = if porosity.is_finite() {
            porosity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.wet_cohesion_delta = if wet_cohesion_delta.is_finite() {
            wet_cohesion_delta.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Configures hydraulic `permeability` clamped to `[0.0, 1.0]`.
    #[must_use]
    pub fn with_permeability(mut self, permeability: f32) -> Self {
        self.permeability = if permeability.is_finite() {
            permeability.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Configures hydraulic/thermal erosion parameters and optional weathered
    /// `sediment_material` deposited downstream.
    #[must_use]
    pub fn with_erosion_profile(
        mut self,
        erodibility: f32,
        dissolution_rate: f32,
        deposition_rate: f32,
        sediment_material: Option<MaterialId>,
    ) -> Self {
        self.erodibility = if erodibility.is_finite() {
            erodibility.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.dissolution_rate = if dissolution_rate.is_finite() {
            dissolution_rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.deposition_rate = if deposition_rate.is_finite() {
            deposition_rate.clamp(0.0, 1.0)
        } else {
            0.5
        };
        self.sediment_material = sediment_material;
        self
    }

    /// Computes effective erodibility in `[0.0, 1.0]` at normalized `moisture`.
    ///
    /// Wet, porous strata erode more readily as pore water weakens inter-grain
    /// binding, while immune materials (`erodibility == 0.0` or indestructible
    /// bedrock) always return `0.0`.
    #[must_use]
    pub fn effective_erodibility(&self, moisture: f32) -> f32 {
        if self.is_indestructible() || self.erodibility <= 0.0 {
            return 0.0;
        }
        let m = if moisture.is_finite() {
            moisture.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let wet_boost = 1.0 + 0.5 * m * (0.3 + self.porosity);
        (self.erodibility * wet_boost).clamp(0.0, 1.0)
    }

    /// Returns `true` if this material cannot be excavated (`hardness` is infinite).
    #[must_use]
    pub fn is_indestructible(&self) -> bool {
        self.hardness.is_infinite()
    }

    /// Computes effective cohesion in `[0.0, 1.0]` at normalized `moisture` in `[0.0, 1.0]`.
    ///
    /// Moderate moisture (`0.0..=0.5`) applies `wet_cohesion_delta`, while
    /// saturation (`0.5..=1.0`) introduces pore-water weakening proportional to
    /// [`Self::porosity`].
    #[must_use]
    pub fn effective_cohesion(&self, moisture: f32) -> f32 {
        let m = if moisture.is_finite() {
            moisture.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let damp_factor = (m * 2.0).min(1.0);
        let sat_factor = ((m - 0.5) * 2.0).max(0.0);
        let capillary = self.wet_cohesion_delta * damp_factor * (1.0 - sat_factor);
        let liquefaction = self.porosity * sat_factor * 0.65;
        (self.cohesion + capillary - liquefaction).clamp(0.0, 1.0)
    }

    /// Computes effective angle of repose in degrees `(1.0..=90.0)` at `moisture`.
    #[must_use]
    pub fn effective_repose_deg(&self, moisture: f32) -> f32 {
        if self.angle_of_repose_deg >= 89.99 {
            return 90.0;
        }
        let delta_c = self.effective_cohesion(moisture) - self.cohesion;
        (self.angle_of_repose_deg + delta_c * 35.0).clamp(1.0, 90.0)
    }

    /// Returns the tangent of [`Self::angle_of_repose_deg`], representing the
    /// maximum stable vertical rise per unit horizontal distance in dry conditions.
    ///
    /// Returns `f32::INFINITY` when `angle_of_repose_deg >= 90.0`.
    #[must_use]
    pub fn max_slope_tan(&self) -> f32 {
        self.effective_max_slope_tan(0.0)
    }

    /// Returns the tangent of [`Self::effective_repose_deg`] at `moisture`.
    #[must_use]
    pub fn effective_max_slope_tan(&self, moisture: f32) -> f32 {
        let deg = self.effective_repose_deg(moisture);
        if deg >= 89.99 {
            f32::INFINITY
        } else {
            deg.to_radians().tan()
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
        let id = reg.register(
            MaterialProperties::new("topsoil", 0.25, 0.20, 40.0, 1300.0)
                .with_moisture_profile(0.45, 0.10)
                .with_permeability(0.45)
                .with_erosion_profile(0.70, 0.65, 0.55, Some(presets::TOPSOIL)),
        );
        debug_assert_eq!(id, presets::TOPSOIL);
        let id = reg.register(
            MaterialProperties::new("sand", 0.15, 0.05, 34.0, 1600.0)
                .with_moisture_profile(0.40, 0.25)
                .with_permeability(0.85)
                .with_erosion_profile(0.90, 0.85, 0.65, Some(presets::SAND)),
        );
        debug_assert_eq!(id, presets::SAND);
        let id = reg.register(
            MaterialProperties::new("clay", 0.45, 0.55, 62.0, 1850.0)
                .with_moisture_profile(0.35, -0.25)
                .with_permeability(0.08)
                .with_erosion_profile(0.35, 0.30, 0.45, Some(presets::CLAY)),
        );
        debug_assert_eq!(id, presets::CLAY);
        let id = reg.register(
            MaterialProperties::new("limestone", 0.75, 0.85, 85.0, 2400.0)
                .with_moisture_profile(0.12, -0.05)
                .with_permeability(0.15)
                .with_erosion_profile(0.15, 0.12, 0.50, Some(presets::SAND)),
        );
        debug_assert_eq!(id, presets::LIMESTONE);
        let id = reg.register(
            MaterialProperties::new("granite", 0.95, 0.95, 89.0, 2650.0)
                .with_moisture_profile(0.02, 0.0)
                .with_permeability(0.02)
                .with_erosion_profile(0.05, 0.04, 0.60, Some(presets::SAND)),
        );
        debug_assert_eq!(id, presets::GRANITE);
        let id = reg.register(
            MaterialProperties::new("bedrock", f32::INFINITY, 1.0, 90.0, 3000.0)
                .with_moisture_profile(0.0, 0.0)
                .with_permeability(0.0)
                .with_erosion_profile(0.0, 0.0, 0.50, None),
        );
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

    /// Resolves the target alluvial/weathered sediment [`MaterialId`] deposited
    /// when `id` is eroded and transported downstream.
    #[must_use]
    pub fn sediment_for(&self, id: MaterialId) -> MaterialId {
        self.get(id)
            .and_then(|props| props.sediment_material)
            .unwrap_or(id)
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

    #[test]
    fn damp_sand_gains_cohesion_and_steeper_repose_than_dry_or_saturated() {
        let reg = MaterialRegistry::with_earth_presets();
        let sand = reg.get(presets::SAND).unwrap();

        let c_dry = sand.effective_cohesion(0.0);
        let c_damp = sand.effective_cohesion(0.5);
        let c_sat = sand.effective_cohesion(1.0);

        assert!(c_damp > c_dry, "damp sand should gain capillary cohesion");
        assert!(
            c_sat < c_damp,
            "saturated sand should weaken from liquefaction"
        );
        assert!(sand.effective_repose_deg(0.5) > sand.effective_repose_deg(0.0));
        assert!(sand.effective_max_slope_tan(0.5) > sand.max_slope_tan());
    }

    #[test]
    fn wet_clay_softens_while_bedrock_stays_unaffected() {
        let reg = MaterialRegistry::with_earth_presets();
        let clay = reg.get(presets::CLAY).unwrap();
        let bedrock = reg.get(presets::BEDROCK).unwrap();

        assert!(clay.effective_cohesion(0.5) < clay.effective_cohesion(0.0));
        assert!(clay.effective_repose_deg(1.0) < clay.effective_repose_deg(0.0));
        assert!((bedrock.effective_cohesion(1.0) - 1.0).abs() < 1e-5);
        assert!(bedrock.effective_max_slope_tan(1.0).is_infinite());
    }

    #[test]
    fn earth_presets_erodibility_ordering_and_sediment_mapping() {
        let reg = MaterialRegistry::with_earth_presets();
        let sand = reg.get(presets::SAND).unwrap();
        let topsoil = reg.get(presets::TOPSOIL).unwrap();
        let clay = reg.get(presets::CLAY).unwrap();
        let limestone = reg.get(presets::LIMESTONE).unwrap();
        let granite = reg.get(presets::GRANITE).unwrap();
        let bedrock = reg.get(presets::BEDROCK).unwrap();

        assert!(sand.erodibility > topsoil.erodibility);
        assert!(topsoil.erodibility > clay.erodibility);
        assert!(clay.erodibility > limestone.erodibility);
        assert!(limestone.erodibility > granite.erodibility);
        assert!(granite.erodibility > bedrock.erodibility);
        assert!((bedrock.erodibility - 0.0).abs() < f32::EPSILON);

        assert_eq!(reg.sediment_for(presets::LIMESTONE), presets::SAND);
        assert_eq!(reg.sediment_for(presets::GRANITE), presets::SAND);
        assert_eq!(reg.sediment_for(presets::TOPSOIL), presets::TOPSOIL);
        assert_eq!(reg.sediment_for(presets::BEDROCK), presets::BEDROCK);
    }

    #[test]
    fn wet_soil_erodes_faster_while_bedrock_remains_non_erodible() {
        let reg = MaterialRegistry::with_earth_presets();
        let topsoil = reg.get(presets::TOPSOIL).unwrap();
        let bedrock = reg.get(presets::BEDROCK).unwrap();

        assert!(topsoil.effective_erodibility(1.0) > topsoil.effective_erodibility(0.0));
        assert!(topsoil.effective_erodibility(1.0) <= 1.0);
        assert!((bedrock.effective_erodibility(1.0) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn erosion_profile_builder_clamps_invalid_inputs() {
        let props = MaterialProperties::new("silt", 0.2, 0.1, 30.0, 1400.0).with_erosion_profile(
            f32::NAN,
            2.5,
            -0.5,
            Some(presets::SAND),
        );
        assert!((props.erodibility - 0.0).abs() < f32::EPSILON);
        assert!((props.dissolution_rate - 1.0).abs() < f32::EPSILON);
        assert!((props.deposition_rate - 0.0).abs() < f32::EPSILON);
        assert_eq!(props.sediment_material, Some(presets::SAND));
    }
}
