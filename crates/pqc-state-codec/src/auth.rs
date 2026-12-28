//! Authenticated remote state storage envelopes and $n$-redundancy reconciliation
//! (`BIP-363 docs/state.md#redundancy`, PR #198).
//!
//! Implements the two bulk/multi-counter options clarified in PR #198:
//! - Whole-blob authenticated encryption (`encrypt_blob` / `decrypt_blob`, Option 2).
//! - Per-keypair AEAD binding counter to `(keypair_pubkey, block_index)` via AAD
//!   (`encrypt_key_counter` / `decrypt_key_counter`, Option 3), preventing an adversary on remote
//!   storage from swapping a valid encrypted counter from key A onto key B.

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::ChaCha20Poly1305;
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::{CounterError, Uxmss254Counter};

const BLOB_AAD_PREFIX: &[u8] = b"SHRINCS-STATE-BLOB/v0";
const KEY_AAD_PREFIX: &[u8] = b"SHRINCS-STATE-KEY/v0";

/// 32-byte symmetric key for encrypting and authenticating offloaded SHRINCS state.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct StateAuthKey([u8; 32]);

impl StateAuthKey {
    /// Wraps a 32-byte symmetric AEAD key.
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

/// Encrypted and authenticated state blob (PR #198 Option 2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedBlob {
    /// 12-byte AEAD nonce.
    pub nonce: [u8; 12],
    /// Monotonic epoch/version number bound into AAD.
    pub epoch: u64,
    /// Ciphertext + 16-byte Poly1305 authentication tag.
    pub ciphertext: Vec<u8>,
}

/// Encrypted and authenticated per-keypair counter bound to `pubkey` via AAD (PR #198 Option 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedKeyCounter {
    /// 12-byte AEAD nonce.
    pub nonce: [u8; 12],
    /// Ciphertext (1 byte counter + 16-byte Poly1305 tag = 17 bytes).
    pub ciphertext: Vec<u8>,
}

/// Encrypts and authenticates a compressed counter blob under `(key, nonce, epoch)`.
pub fn encrypt_blob(
    key: &StateAuthKey,
    nonce: [u8; 12],
    epoch: u64,
    plaintext: &[u8],
) -> Result<AuthenticatedBlob, CounterError> {
    let cipher = ChaCha20Poly1305::new((&key.0).into());
    let mut aad = Vec::with_capacity(BLOB_AAD_PREFIX.len() + 8);
    aad.extend_from_slice(BLOB_AAD_PREFIX);
    aad.extend_from_slice(&epoch.to_le_bytes());

    let ciphertext = cipher
        .encrypt(
            (&nonce).into(),
            Payload {
                msg: plaintext,
                aad: &aad,
            },
        )
        .map_err(|_| CounterError::AuthenticationFailed)?;
    Ok(AuthenticatedBlob {
        nonce,
        epoch,
        ciphertext,
    })
}

/// Verifies and decrypts an [`AuthenticatedBlob`].
pub fn decrypt_blob(key: &StateAuthKey, blob: &AuthenticatedBlob) -> Result<Vec<u8>, CounterError> {
    let cipher = ChaCha20Poly1305::new((&key.0).into());
    let mut aad = Vec::with_capacity(BLOB_AAD_PREFIX.len() + 8);
    aad.extend_from_slice(BLOB_AAD_PREFIX);
    aad.extend_from_slice(&blob.epoch.to_le_bytes());

    cipher
        .decrypt(
            (&blob.nonce).into(),
            Payload {
                msg: &blob.ciphertext,
                aad: &aad,
            },
        )
        .map_err(|_| CounterError::AuthenticationFailed)
}

/// Encrypts a single UXMSS-254 counter bound via AAD to its 48-byte SHRINCS `pubkey` (PR #198).
pub fn encrypt_key_counter(
    key: &StateAuthKey,
    nonce: [u8; 12],
    pubkey: &[u8; 48],
    counter: Uxmss254Counter,
) -> Result<AuthenticatedKeyCounter, CounterError> {
    let cipher = ChaCha20Poly1305::new((&key.0).into());
    let mut aad = Vec::with_capacity(KEY_AAD_PREFIX.len() + 48);
    aad.extend_from_slice(KEY_AAD_PREFIX);
    aad.extend_from_slice(pubkey);

    let msg = [counter.as_u8()];
    let ciphertext = cipher
        .encrypt(
            (&nonce).into(),
            Payload {
                msg: &msg,
                aad: &aad,
            },
        )
        .map_err(|_| CounterError::AuthenticationFailed)?;
    Ok(AuthenticatedKeyCounter { nonce, ciphertext })
}

/// Verifies AAD binding to `pubkey` and decrypts an [`AuthenticatedKeyCounter`].
pub fn decrypt_key_counter(
    key: &StateAuthKey,
    pubkey: &[u8; 48],
    record: &AuthenticatedKeyCounter,
) -> Result<Uxmss254Counter, CounterError> {
    let cipher = ChaCha20Poly1305::new((&key.0).into());
    let mut aad = Vec::with_capacity(KEY_AAD_PREFIX.len() + 48);
    aad.extend_from_slice(KEY_AAD_PREFIX);
    aad.extend_from_slice(pubkey);

    let pt = cipher
        .decrypt(
            (&record.nonce).into(),
            Payload {
                msg: &record.ciphertext,
                aad: &aad,
            },
        )
        .map_err(|_| CounterError::AuthenticationFailed)?;
    if pt.len() != 1 {
        return Err(CounterError::AuthenticationFailed);
    }
    Ok(Uxmss254Counter::new(pt[0]))
}

/// $n$-redundancy reconciliation rule (`BIP-363 docs/state.md#redundancy`):
/// - Ignores failed/unauthenticated (`Err`) replicas.
/// - Any authentic [`Uxmss254Counter::EXHAUSTED`] (`0xff`) takes strict precedence.
/// - Otherwise selects the highest authentic counter across all $n$ media.
pub fn reconcile_replicas(
    replicas: &[Result<Uxmss254Counter, CounterError>],
) -> Result<Uxmss254Counter, CounterError> {
    let mut best: Option<Uxmss254Counter> = None;
    for rep in replicas {
        if let Ok(counter) = *rep {
            if counter.is_exhausted() {
                return Ok(Uxmss254Counter::EXHAUSTED);
            }
            best = Some(match best {
                Some(cur) => cur.max(counter),
                None => counter,
            });
        }
    }
    best.ok_or(CounterError::NoAuthenticReplica)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_keypair_aead_prevents_cross_key_counter_swap() {
        let key = StateAuthKey::new([0x77u8; 32]);
        let pk_a = [0xAAu8; 48];
        let pk_b = [0xBBu8; 48];
        let rec_a = encrypt_key_counter(&key, [1u8; 12], &pk_a, Uxmss254Counter::new(3))
            .expect("encrypt a");

        assert_eq!(
            decrypt_key_counter(&key, &pk_a, &rec_a).expect("decrypt a"),
            Uxmss254Counter::new(3)
        );
        // Swapping key A's ciphertext onto key B MUST fail AAD verification (PR #198).
        assert_eq!(
            decrypt_key_counter(&key, &pk_b, &rec_a),
            Err(CounterError::AuthenticationFailed)
        );
    }

    #[test]
    fn blob_aead_and_n_redundancy_reconciliation() {
        let key = StateAuthKey::new([0x44u8; 32]);
        let blob = encrypt_blob(&key, [2u8; 12], 42, b"compressed-state").expect("enc");
        assert_eq!(decrypt_blob(&key, &blob).expect("dec"), b"compressed-state");

        // Tampered epoch fails AAD.
        let mut bad = blob;
        bad.epoch = 41;
        assert_eq!(
            decrypt_blob(&key, &bad),
            Err(CounterError::AuthenticationFailed)
        );

        // Highest authentic wins; unauthenticated replicas ignored; exhausted wins all.
        let merged = reconcile_replicas(&[
            Err(CounterError::AuthenticationFailed),
            Ok(Uxmss254Counter::new(2)),
            Ok(Uxmss254Counter::new(5)),
        ])
        .expect("reconcile");
        assert_eq!(merged, Uxmss254Counter::new(5));

        let exhausted = reconcile_replicas(&[
            Ok(Uxmss254Counter::new(4)),
            Ok(Uxmss254Counter::EXHAUSTED),
            Ok(Uxmss254Counter::new(10)),
        ])
        .expect("exhausted");
        assert_eq!(exhausted, Uxmss254Counter::EXHAUSTED);
    }
}
