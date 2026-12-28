//! Multi-Scheme Key Derivation (MSKD) and Recovery Sub-Accounts for Bitcoin P2MR wallets.
//!
//! Implements:
//! - Per-algorithm master domain separation from a single BIP-39 seed (`mit-dci/P2MR-Wallet-Proposals#2`).
//! - Hardened derivation for all [`pqc_schemes::SchemeProfile`]s and compile-time-enforced
//!   unhardened watch-only derivation for [`pqc_schemes::UnhardenedSchemeProfile`]s.
//! - Watch-only per-address tapleaf blinding nonce derivation for static SHRINCS fallback leaves
//!   (mitigating cross-address clustering raised in Delving Bitcoin `#3338/203`).
//! - Experimental Bech32m extended key serialization (`xsk`/`xpk`) for empirically evaluating
//!   payload sizes past Bech32m's 90-character error-detection bound.
//! - Recovery Sub-Account IDs, authenticated 12-byte masked `OP_RETURN` announcements, and
//!   confirmation/reorg state machine (Delving Bitcoin `#3666`, incorporating `Specter1` and
//!   `bruce-104` safety mitigations).

pub mod encoding;
pub mod path;
pub mod recovery;
pub mod tree;

use pqc_kdf::KdfError;
use pqc_schemes::SchemeError;
use thiserror::Error;

pub use encoding::{
    decode_extended_public_key, decode_extended_secret_key, encode_extended_public_key,
    encode_extended_secret_key, ExtendedKeyNetwork, BECH32M_GUARANTEED_MAX_CHARS,
};
pub use path::{ChildNumber, DerivationPath, PathError, BIP360_PURPOSE, HARDENED_BIT};
pub use recovery::{
    AnnouncementKey, AnnouncementPayload, RecoveryError, RecoverySubaccountTracker, SigningPolicy,
    SubaccountId, SubaccountState, ANNOUNCEMENT_LEN, REQUIRED_CONFIRMATIONS,
};
pub use tree::{
    derive_leaf_blinding_nonce, ExtendedPublicKey, ExtendedSecretKey, KeyOrigin,
    MasterFingerprintKind, MASTER_KEY_PREFIX,
};

/// Top-level error type for MSKD operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MskdError {
    /// Underlying KDF failure.
    #[error("kdf error: {0}")]
    Kdf(#[from] KdfError),
    /// Underlying cryptographic scheme error.
    #[error("scheme error: {0}")]
    Scheme(#[from] SchemeError),
    /// Derivation path parsing or validation error.
    #[error("path error: {0}")]
    Path(#[from] PathError),
    /// Seed is too short (BIP-32 minimum is 16 bytes).
    #[error("seed length {0} is below minimum 16 bytes")]
    SeedTooShort(usize),
    /// Attempted to derive past maximum BIP-32 depth (255).
    #[error("maximum derivation depth (255) exceeded")]
    MaxDepthExceeded,
    /// Attempted unhardened derivation with a hardened child index or vice versa.
    #[error("child index hardened flag mismatch")]
    HardenedMismatch,
    /// Account-level path violated the rule that all steps up to `account'` must be hardened.
    #[error("path up to account level must be strictly hardened")]
    UnhardenedAccountPath,
    /// Extended key encoding/decoding error.
    #[error("extended key encoding error: {0}")]
    Encoding(String),
}
