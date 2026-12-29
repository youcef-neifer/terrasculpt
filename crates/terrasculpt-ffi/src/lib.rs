//! C ABI bindings for `terrasculpt-core`.
//!
//! Exposes a stable `extern "C"` interface so C, C++, and game engine integrations
//! can consume `TerraSculpt` without depending directly on Rust.

/// Current C ABI version number.
pub const ABI_VERSION: u32 = 1;

/// Returns the `TerraSculpt` C ABI version.
#[unsafe(no_mangle)]
pub extern "C" fn terrasculpt_abi_version() -> u32 {
    let _ = terrasculpt_core::version();
    ABI_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_matches_constant() {
        assert_eq!(terrasculpt_abi_version(), ABI_VERSION);
    }
}
