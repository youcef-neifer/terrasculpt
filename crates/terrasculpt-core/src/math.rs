//! Minimal 3D vector math primitives with zero external dependencies.

/// 3D floating-point vector in world space (`x`, `y` up, `z`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    /// Horizontal X coordinate.
    pub x: f32,
    /// Vertical Y elevation coordinate.
    pub y: f32,
    /// Horizontal Z coordinate.
    pub z: f32,
}

impl Vec3 {
    /// Zero vector `(0.0, 0.0, 0.0)`.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    /// Creates a new [`Vec3`].
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Returns `true` if all three components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Scalar multiplication.
    #[must_use]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    /// Dot product.
    #[must_use]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Squared Euclidean length.
    #[must_use]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    /// Euclidean length.
    #[must_use]
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    /// Returns a unit-length vector, or [`Self::ZERO`] if length is zero.
    #[must_use]
    pub fn normalize_or_zero(self) -> Self {
        let len = self.length();
        if len > 1e-6 {
            self.scale(1.0 / len)
        } else {
            Self::ZERO
        }
    }

    /// Linearly interpolates between `self` and `other` by `t`.
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        self + (other - self).scale(t)
    }

    /// Returns `[x, y, z]` array representation.
    #[must_use]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

impl std::ops::Add for Vec3 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl std::ops::Sub for Vec3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

/// Deterministic 2D value noise in `[0.0, 1.0]` using quintic Hermite
/// interpolation across integer lattice corners.
///
/// Works consistently across positive and negative coordinates as well as chunk
/// boundaries without external dependencies.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn value_noise_2d(x: f32, z: f32, seed: u32) -> f32 {
    if !x.is_finite() || !z.is_finite() {
        return 0.5;
    }
    let fx = x.floor();
    let fz = z.floor();
    let ix = fx as i32;
    let iz = fz as i32;

    let tx = quintic(x - fx);
    let tz = quintic(z - fz);

    let v00 = lattice_hash_01(ix, iz, seed);
    let v10 = lattice_hash_01(ix.wrapping_add(1), iz, seed);
    let v01 = lattice_hash_01(ix, iz.wrapping_add(1), seed);
    let v11 = lattice_hash_01(ix.wrapping_add(1), iz.wrapping_add(1), seed);

    let nx0 = v00 + (v10 - v00) * tx;
    let nx1 = v01 + (v11 - v01) * tx;
    nx0 + (nx1 - nx0) * tz
}

/// Deterministic 2D fractional Brownian motion (fBm) in `[0.0, 1.0]` combining
/// `octaves` layers of [`value_noise_2d`] (lacunarity `2.0`, gain `0.5`).
#[must_use]
pub fn fbm_2d(x: f32, z: f32, seed: u32, octaves: u32) -> f32 {
    if octaves == 0 || !x.is_finite() || !z.is_finite() {
        return 0.5;
    }
    let mut freq = 1.0_f32;
    let mut amp = 1.0_f32;
    let mut sum = 0.0_f32;
    let mut norm = 0.0_f32;

    for octave in 0..octaves {
        let oct_seed = seed.wrapping_add(octave.wrapping_mul(0x9E37_79B9));
        sum += value_noise_2d(x * freq, z * freq, oct_seed) * amp;
        norm += amp;
        freq *= 2.0;
        amp *= 0.5;
    }

    (sum / norm).clamp(0.0, 1.0)
}

#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Deterministic integer lattice hash mapped uniformly into `[0.0, 1.0]`.
#[inline]
#[allow(clippy::cast_precision_loss)]
fn lattice_hash_01(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut h = ix.cast_unsigned().wrapping_mul(0x27D4_EB2D)
        ^ iz.cast_unsigned().wrapping_mul(0x1656_67B1)
        ^ seed.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    // Use top 24 bits for exact IEEE-754 f32 representation in [0.0, 1.0].
    (h >> 8) as f32 / 16_777_215.0_f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_noise_2d_is_deterministic_and_bounded() {
        for z in -12..=12 {
            for x in -12..=12 {
                #[allow(clippy::cast_precision_loss)]
                let (fx, fz) = (x as f32 * 0.37, z as f32 * 0.43);
                let a = value_noise_2d(fx, fz, 42);
                let b = value_noise_2d(fx, fz, 42);
                assert!((0.0..=1.0).contains(&a));
                assert!((a - b).abs() < f32::EPSILON);
            }
        }
    }

    #[test]
    fn value_noise_2d_is_spatially_continuous() {
        let a = value_noise_2d(3.49, -2.10, 7);
        let b = value_noise_2d(3.51, -2.10, 7);
        assert!(
            (a - b).abs() < 0.05,
            "nearby noise samples should vary smoothly: a={a}, b={b}"
        );
    }

    #[test]
    fn fbm_2d_is_bounded_and_varies_with_seed() {
        let v1 = fbm_2d(4.2, 7.8, 1, 4);
        let v2 = fbm_2d(4.2, 7.8, 99, 4);
        assert!((0.0..=1.0).contains(&v1));
        assert!((0.0..=1.0).contains(&v2));
        assert!((v1 - v2).abs() > 1e-4);
    }
}
