//! Pluggable cryptographic scheme profiles for Multi-Scheme Key Derivation (MSKD).
//!
//! This crate isolates all algorithm-specific key representation, scalar parsing, and homomorphic
//! group arithmetic behind two traits defined directly from `mit-dci/P2MR-Wallet-Proposals#2`:
//!
//! - [`SchemeProfile`]: supported by every signature algorithm (hardened derivation only).
//! - [`UnhardenedSchemeProfile`]: opt-in extension for homomorphic schemes (e.g., NIST P-521)
//!   supporting watch-only public key derivation.
//!
//! Hash-based schemes such as SHRINCS intentionally do **not** implement
//! [`UnhardenedSchemeProfile`], making accidental unhardened derivation a compile-time error.

pub mod p521_profile;
pub mod shrincs_profile;

use core::fmt;
use pqc_kdf::AlgId;
use thiserror::Error;

pub use p521_profile::{P521Profile, P521PublicKey, P521SecretKey};
pub use shrincs_profile::{ShrincsTestProfile, ShrincsTestPublicKey, ShrincsTestSecretKey};

/// Errors returned by [`SchemeProfile`] and [`UnhardenedSchemeProfile`] operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SchemeError {
    /// Input key material or tweak length does not match the profile's required byte count.
    #[error("invalid byte length: expected {expected}, got {actual}")]
    InvalidLength {
        /// Expected byte length.
        expected: usize,
        /// Actual byte length provided.
        actual: usize,
    },
    /// Derived scalar or secret key material is invalid (e.g. zero or `>= n` in P-521).
    #[error("invalid secret key material for scheme")]
    InvalidSecretKey,
    /// Serialized public key is malformed or not on the curve / identity point.
    #[error("invalid public key encoding for scheme")]
    InvalidPublicKey,
    /// Derived tweak is invalid or produces the identity/zero key when combined.
    #[error("invalid tweak for homomorphic key combination")]
    InvalidTweak,
}

/// Algorithm-specific profile for hardened MSKD key derivation.
///
/// Mirrors the "Algorithm Profiles" contract of `mit-dci/P2MR-Wallet-Proposals#2`.
pub trait SchemeProfile {
    /// Secret key type for this scheme.
    type SecretKey: Clone + PartialEq + Eq;
    /// Public key type for this scheme.
    type PublicKey: Clone + PartialEq + Eq + fmt::Debug;

    /// Unique 31-bit algorithm identifier.
    const ALG_ID: AlgId;
    /// Human-readable scheme name (e.g., `"p521-sec1"`, `"shrincs-test"`).
    const NAME: &'static str;
    /// Number of pseudo-random bytes `ToKey` consumes from the KDF (`n_key`).
    const N_KEY: usize;

    /// Converts `N_KEY` pseudo-random bytes into a secret key, or returns [`SchemeError`] if the
    /// material is invalid in the scheme's domain.
    fn to_key(bytes: &[u8]) -> Result<Self::SecretKey, SchemeError>;

    /// Serializes a secret key (`ser_sk`).
    fn ser_sk(sk: &Self::SecretKey) -> Vec<u8>;

    /// Deserializes a secret key produced by [`Self::ser_sk`].
    fn deser_sk(bytes: &[u8]) -> Result<Self::SecretKey, SchemeError>;

    /// Computes the public key corresponding to `sk` (`PublicKey(sk)`).
    fn public_key(sk: &Self::SecretKey) -> Self::PublicKey;

    /// Serializes a public key (`ser_pk`).
    fn ser_pk(pk: &Self::PublicKey) -> Vec<u8>;

    /// Deserializes a public key produced by [`Self::ser_pk`].
    fn deser_pk(bytes: &[u8]) -> Result<Self::PublicKey, SchemeError>;
}

/// Extension trait for schemes that support homomorphic unhardened (watch-only) derivation.
///
/// Implementations MUST satisfy the homomorphic invariant for all valid `(sk, tweak)`:
/// ```text
/// combine_public(&public_key(sk), tweak) == Ok(public_key(&combine_secret(sk, tweak)?))
/// ```
pub trait UnhardenedSchemeProfile: SchemeProfile {
    /// Number of pseudo-random bytes consumed as tweak (`n_tweak`).
    const N_TWEAK: usize;

    /// Combines a parent secret key with `N_TWEAK` pseudo-random bytes (`CombineSecret`).
    fn combine_secret(
        sk_par: &Self::SecretKey,
        tweak: &[u8],
    ) -> Result<Self::SecretKey, SchemeError>;

    /// Combines a parent public key with `N_TWEAK` pseudo-random bytes (`CombinePublic`).
    fn combine_public(
        pk_par: &Self::PublicKey,
        tweak: &[u8],
    ) -> Result<Self::PublicKey, SchemeError>;
}
