//! UXMSS-254 SHRINCS state counter compression, Merkle offloading, and authenticated remote
//! storage envelopes (`BIP-363 docs/state.md`, PR #190 and PR #198).
//!
//! Follows the experimental discipline of `indianboy.sh/blog/descriptor-metadata`:
//! - Every codec reports both `core_bytes` (pure entropy-coded payload) and `framed.len()`
//!   (total self-describing serialized bytes including length/headers).
//! - All codecs are strictly lossless and round-trip verified across edge cases (all-zero,
//!   all-exhausted, single non-zero, sparse merchant gaps, and dense RBF tails).

pub mod auth;
pub mod codecs;
pub mod distributions;
pub mod merkle;

use thiserror::Error;

pub use auth::{
    decrypt_blob, decrypt_key_counter, encrypt_blob, encrypt_key_counter, reconcile_replicas,
    AuthenticatedBlob, AuthenticatedKeyCounter, StateAuthKey,
};
pub use codecs::{
    AdaptiveBlockCodec, CanonicalHuffmanCodec, CounterCodec, DeflateCodec, EliasFanoValuesCodec,
    EncodedPayload, GzipCodec, IndexedAdaptiveStore, PartitionedEliasFanoCodec, RawU8Codec,
    SparseBitmapPackedCodec, ZstdCodec, DEFAULT_ADAPTIVE_BLOCK_SIZE, DEFAULT_PEF_CHUNK_SIZE,
};
pub use distributions::{
    generate_density_sweep, generate_distribution, DistributionKind, DENSITY_SWEEP_BPS,
    HAND_CHECK_FIXTURE,
};
pub use merkle::{MerkleProof, OffloadedStateTree, OffloadingWireBreakdown, ProofNode};

/// Terminal exhausted value for a 1-byte UXMSS-254 state counter (`BIP-363 docs/state.md` PR #190).
///
/// A UXMSS-254 tree has a 255-signature budget (`0..=254`); `255` (`0xff`) encodes exhaustion.
pub const UXMSS_254_EXHAUSTED: u8 = 0xff;

/// 1-byte state counter for a UXMSS-254 keypair (`0..=254` active, `255` exhausted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Uxmss254Counter(u8);

impl Uxmss254Counter {
    /// Fresh unused keypair (counter = 0).
    pub const ZERO: Self = Self(0);
    /// Terminal exhausted state (`0xff`).
    pub const EXHAUSTED: Self = Self(UXMSS_254_EXHAUSTED);

    /// Wraps a raw 1-byte UXMSS-254 counter (`0..=255`).
    pub const fn new(raw: u8) -> Self {
        Self(raw)
    }

    /// Returns the raw `u8` representation.
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    /// Returns `true` if this keypair has exhausted its 255-signature UXMSS-254 budget.
    pub const fn is_exhausted(self) -> bool {
        self.0 == UXMSS_254_EXHAUSTED
    }

    /// Advances the counter by 1, transitioning `254 -> 255 (EXHAUSTED)` and rejecting attempts
    /// to advance past exhaustion.
    pub const fn advance(self) -> Result<Self, CounterError> {
        if self.0 == UXMSS_254_EXHAUSTED {
            Err(CounterError::AlreadyExhausted)
        } else {
            Ok(Self(self.0 + 1))
        }
    }
}

/// Errors returned by state compression, Merkle offloading, and authenticated storage operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CounterError {
    /// Attempted to advance a UXMSS-254 keypair that is already in the terminal `0xff` state.
    #[error("UXMSS-254 keypair is already exhausted (0xff)")]
    AlreadyExhausted,
    /// Attempted a non-monotonic state transition (`new <= old`).
    #[error("non-monotonic counter update: old={old}, new={new}")]
    NonMonotonicUpdate {
        /// Current committed counter.
        old: u8,
        /// Proposed counter.
        new: u8,
    },
    /// Key or block index out of range for the offloaded Merkle tree.
    #[error("index {index} out of bounds (capacity {capacity})")]
    IndexOutOfBounds {
        /// Requested index.
        index: usize,
        /// Total capacity.
        capacity: usize,
    },
    /// Invalid tree parameter (e.g. zero block size or non-power-of-two leaf count).
    #[error("invalid Merkle tree configuration: {0}")]
    InvalidTreeConfig(String),
    /// Merkle proof failed verification against the signer's committed 32-byte root.
    #[error("Merkle proof root mismatch")]
    InvalidProof,
    /// Malformed or truncated compressed payload.
    #[error("codec decoding error: {0}")]
    Decode(String),
    /// AEAD authentication failure or tampered remote replica.
    #[error("AEAD authentication failed")]
    AuthenticationFailed,
    /// No authentic replica was available during $n$-redundancy reconciliation.
    #[error("no authentic state replicas available")]
    NoAuthenticReplica,
}
