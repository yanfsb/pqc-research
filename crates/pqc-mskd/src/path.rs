//! BIP-32-compatible child numbers and derivation paths for MSKD trees.

use core::fmt;
use core::str::FromStr;
use thiserror::Error;

/// Bit 31 mask denoting a hardened child index (`2^31`).
pub const HARDENED_BIT: u32 = 0x8000_0000;

/// Experimental BIP-360 P2MR purpose index (`360'`).
pub const BIP360_PURPOSE: u32 = 360;

/// Errors returned when constructing or parsing derivation paths.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PathError {
    /// Child index value is `>= 2^31`.
    #[error("child index {0} exceeds 31-bit maximum")]
    IndexOutOfRange(u32),
    /// Path string is syntactically invalid.
    #[error("invalid derivation path component: {0}")]
    InvalidFormat(String),
}

/// A single BIP-32 / MSKD child index (either normal or hardened).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChildNumber {
    /// Unhardened child index `0 .. 2^31`.
    Normal(u32),
    /// Hardened child index `0 .. 2^31` (serialized with bit 31 set).
    Hardened(u32),
}

impl ChildNumber {
    /// Constructs a normal (unhardened) child index.
    pub const fn normal(index: u32) -> Result<Self, PathError> {
        if index >= HARDENED_BIT {
            Err(PathError::IndexOutOfRange(index))
        } else {
            Ok(Self::Normal(index))
        }
    }

    /// Constructs a hardened child index (`index'`).
    pub const fn hardened(index: u32) -> Result<Self, PathError> {
        if index >= HARDENED_BIT {
            Err(PathError::IndexOutOfRange(index))
        } else {
            Ok(Self::Hardened(index))
        }
    }

    /// Reconstructs a [`ChildNumber`] from its serialized 32-bit BIP-32 encoding.
    pub const fn from_u32(raw: u32) -> Self {
        if raw & HARDENED_BIT != 0 {
            Self::Hardened(raw & !HARDENED_BIT)
        } else {
            Self::Normal(raw)
        }
    }

    /// Returns the 32-bit BIP-32 wire value (`i` or `i + 2^31`).
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::Normal(i) => i,
            Self::Hardened(i) => i | HARDENED_BIT,
        }
    }

    /// Returns `ser32(i)` in big-endian bytes.
    pub const fn to_be_bytes(self) -> [u8; 4] {
        self.to_u32().to_be_bytes()
    }

    /// Returns `true` if this step is hardened.
    pub const fn is_hardened(self) -> bool {
        matches!(self, Self::Hardened(_))
    }

    /// Returns the unshifted 31-bit index value.
    pub const fn index(self) -> u32 {
        match self {
            Self::Normal(i) | Self::Hardened(i) => i,
        }
    }
}

impl fmt::Display for ChildNumber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Normal(i) => write!(f, "{i}"),
            Self::Hardened(i) => write!(f, "{i}'"),
        }
    }
}

impl FromStr for ChildNumber {
    type Err = PathError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(num) = s.strip_suffix('\'').or_else(|| s.strip_suffix('h')) {
            let idx = num
                .parse::<u32>()
                .map_err(|_| PathError::InvalidFormat(s.to_owned()))?;
            Self::hardened(idx)
        } else {
            let idx = s
                .parse::<u32>()
                .map_err(|_| PathError::InvalidFormat(s.to_owned()))?;
            Self::normal(idx)
        }
    }
}

/// Ordered sequence of [`ChildNumber`] derivation steps relative to an algorithm master node.
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct DerivationPath(Vec<ChildNumber>);

impl DerivationPath {
    /// Creates an empty (master) path `m`.
    pub const fn master() -> Self {
        Self(Vec::new())
    }

    /// Creates a path from an explicit vector of steps.
    pub const fn new(steps: Vec<ChildNumber>) -> Self {
        Self(steps)
    }

    /// Builds a standard BIP-44-shaped hardened account prefix: `m / purpose' / coin' / account'`.
    pub fn bip44_account(purpose: u32, coin_type: u32, account: u32) -> Result<Self, PathError> {
        Ok(Self(vec![
            ChildNumber::hardened(purpose)?,
            ChildNumber::hardened(coin_type)?,
            ChildNumber::hardened(account)?,
        ]))
    }

    /// Returns a new path with `child` appended.
    pub fn extend_child(&self, child: ChildNumber) -> Self {
        let mut next = self.0.clone();
        next.push(child);
        Self(next)
    }

    /// Returns a slice of the path components.
    pub fn as_slice(&self) -> &[ChildNumber] {
        &self.0
    }

    /// Returns `true` if all steps up to `min(len, count)` are hardened.
    pub fn is_hardened_prefix(&self, count: usize) -> bool {
        self.0.iter().take(count).all(|c| c.is_hardened())
    }
}

impl fmt::Display for DerivationPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("m")?;
        for step in &self.0 {
            write!(f, "/{step}")?;
        }
        Ok(())
    }
}

impl FromStr for DerivationPath {
    type Err = PathError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed == "m" || trimmed.is_empty() {
            return Ok(Self::master());
        }
        let rest = trimmed
            .strip_prefix("m/")
            .ok_or_else(|| PathError::InvalidFormat(s.to_owned()))?;
        let mut steps = Vec::new();
        for part in rest.split('/') {
            if part.is_empty() {
                return Err(PathError::InvalidFormat(s.to_owned()));
            }
            steps.push(part.parse::<ChildNumber>()?);
        }
        Ok(Self(steps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_parse_and_display_roundtrip() {
        let path: DerivationPath = "m/360'/0'/0'/0/42".parse().expect("valid path");
        assert_eq!(path.to_string(), "m/360'/0'/0'/0/42");
        assert!(path.is_hardened_prefix(3));
        assert!(!path.is_hardened_prefix(4));
    }

    #[test]
    fn supports_h_hardened_notation() {
        let path: DerivationPath = "m/360h/1h/0h".parse().expect("valid h path");
        assert_eq!(path.to_string(), "m/360'/1'/0'");
    }
}
