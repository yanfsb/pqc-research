//! Isolated monotonic SHRINCS signing counter store.
//!
//! # Security Model
//!
//! SHRINCS stateful (FXMSS) signatures use WOTS+C one-time keys indexed by a monotonic counter.
//! Reusing a counter across two distinct messages allows an observer to forge signatures.
//!
//! Therefore this crate strictly enforces:
//! 1. **Separation from chain-recoverable wallet state (`bdk_chain::ChangeSet`)** — counter state
//!    MUST NEVER be rolled back when restoring backups or replaying chain state.
//! 2. **Reserve-before-sign** — [`ShrincsCounterStore::reserve_for_signing`] durably advances the
//!    persisted counter *before* returning [`CounterDecision::Stateful`].
//! 3. **Mandatory stateless fallback** — unknown keys, restored/historical sub-accounts
//!    ([`SigningPolicy::StatelessOnly`]), or exhausted stateful trees deterministically yield
//!    [`CounterDecision::StatelessFallback`].
//! 4. **Sighash idempotency** — re-running signing on the exact same `(pubkey, sighash)` reuses the
//!    previous reservation without consuming another WOTS+C leaf, while any modified tx (e.g. RBF
//!    fee bump) consumes a fresh counter.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use pqc_mskd::SigningPolicy;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Byte length of a SHRINCS public key used as store key.
pub const SHRINCS_PUBKEY_LEN: usize = 48;

/// Reason a signing request fell back to the 5,777-byte stateless SHRINCS path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    /// Sub-account policy forbids stateful signing (e.g. historical sub-account after seed restore).
    PolicyStatelessOnly,
    /// Store holds no local provenance record for this public key.
    UnknownKey,
    /// Stateful FXMSS leaf budget for this key has been exhausted.
    CapacityExhausted {
        /// Configured maximum number of stateful leaves for this key.
        limit: u64,
    },
}

/// Result of reserving signing state for a `(pubkey, sighash)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CounterDecision {
    /// Safe to produce a compact stateful SHRINCS signature using `counter`.
    Stateful {
        /// Monotonic FXMSS leaf index exclusively reserved for this sighash.
        counter: u64,
        /// `true` if this reservation was served from the idempotency cache for an identical sighash.
        reused_same_sighash: bool,
    },
    /// Signer MUST use the stateless 5,777-byte SHRINCS path.
    StatelessFallback(FallbackReason),
}

/// Errors returned by [`ShrincsCounterStore`] implementations.
#[derive(Debug, Error)]
pub enum StateError {
    /// Key was already registered in this store (refusing to reset its counter).
    #[error("SHRINCS key {0} is already registered; refusing to reset counter")]
    AlreadyRegistered(String),
    /// Detected an attempted rollback of a persisted counter on disk.
    #[error(
        "monotonicity violation for key {key}: persisted counter {persisted} > incoming {incoming}"
    )]
    MonotonicityViolation {
        /// Hex-encoded SHRINCS public key.
        key: String,
        /// Higher counter already on disk.
        persisted: u64,
        /// Lower counter attempted to write.
        incoming: u64,
    },
    /// Filesystem I/O failure during atomic commit.
    #[error("counter store I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Serialization or deserialization error.
    #[error("counter store serialization error: {0}")]
    Serde(#[from] serde_json::Error),
}

/// Abstraction over durable monotonic SHRINCS counter persistence.
pub trait ShrincsCounterStore {
    /// Registers a newly generated SHRINCS public key owned by this device starting at counter `0`.
    /// Fails with [`StateError::AlreadyRegistered`] if the key already exists.
    fn register_new_key(
        &mut self,
        pubkey: [u8; SHRINCS_PUBKEY_LEN],
        max_leaves: u64,
    ) -> Result<(), StateError>;

    /// Reserves a stateful counter *before* signing, or directs the caller to sign statelessly.
    fn reserve_for_signing(
        &mut self,
        pubkey: [u8; SHRINCS_PUBKEY_LEN],
        sighash: [u8; 32],
        policy: SigningPolicy,
    ) -> Result<CounterDecision, StateError>;

    /// Returns the next unused counter for `pubkey`, or `None` if untracked.
    fn next_counter(&self, pubkey: [u8; SHRINCS_PUBKEY_LEN]) -> Option<u64>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct KeyRecord {
    next_counter: u64,
    max_leaves: u64,
    /// Maps hex-encoded 32-byte sighash -> reserved stateful counter for idempotent re-signing.
    reserved_sighashes: BTreeMap<String, u64>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct StoreSnapshot {
    version: u32,
    keys: BTreeMap<String, KeyRecord>,
}

impl StoreSnapshot {
    fn new() -> Self {
        Self {
            version: 1,
            keys: BTreeMap::new(),
        }
    }

    fn register_key(
        &mut self,
        pubkey: [u8; SHRINCS_PUBKEY_LEN],
        max_leaves: u64,
    ) -> Result<(), StateError> {
        let key_hex = hex::encode(pubkey);
        if self.keys.contains_key(&key_hex) {
            return Err(StateError::AlreadyRegistered(key_hex));
        }
        self.keys.insert(
            key_hex,
            KeyRecord {
                next_counter: 0,
                max_leaves,
                reserved_sighashes: BTreeMap::new(),
            },
        );
        Ok(())
    }

    fn reserve(
        &mut self,
        pubkey: [u8; SHRINCS_PUBKEY_LEN],
        sighash: [u8; 32],
        policy: SigningPolicy,
    ) -> CounterDecision {
        if policy == SigningPolicy::StatelessOnly {
            return CounterDecision::StatelessFallback(FallbackReason::PolicyStatelessOnly);
        }
        let key_hex = hex::encode(pubkey);
        let Some(record) = self.keys.get_mut(&key_hex) else {
            return CounterDecision::StatelessFallback(FallbackReason::UnknownKey);
        };

        let sh_hex = hex::encode(sighash);
        if let Some(&existing_counter) = record.reserved_sighashes.get(&sh_hex) {
            return CounterDecision::Stateful {
                counter: existing_counter,
                reused_same_sighash: true,
            };
        }

        if record.next_counter >= record.max_leaves {
            return CounterDecision::StatelessFallback(FallbackReason::CapacityExhausted {
                limit: record.max_leaves,
            });
        }

        let counter = record.next_counter;
        record.next_counter = counter.saturating_add(1);
        record.reserved_sighashes.insert(sh_hex, counter);
        CounterDecision::Stateful {
            counter,
            reused_same_sighash: false,
        }
    }

    fn next_counter(&self, pubkey: [u8; SHRINCS_PUBKEY_LEN]) -> Option<u64> {
        self.keys.get(&hex::encode(pubkey)).map(|r| r.next_counter)
    }

    fn verify_monotonic_over(&self, previous: &Self) -> Result<(), StateError> {
        for (key, prev_rec) in &previous.keys {
            let incoming = self.keys.get(key).map(|r| r.next_counter).unwrap_or(0);
            if incoming < prev_rec.next_counter {
                return Err(StateError::MonotonicityViolation {
                    key: key.clone(),
                    persisted: prev_rec.next_counter,
                    incoming,
                });
            }
        }
        Ok(())
    }
}

/// Fast in-memory [`ShrincsCounterStore`] for deterministic tests.
#[derive(Debug, Clone)]
pub struct MemoryCounterStore {
    snapshot: StoreSnapshot,
}

impl Default for MemoryCounterStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryCounterStore {
    /// Creates an empty in-memory counter store.
    pub fn new() -> Self {
        Self {
            snapshot: StoreSnapshot::new(),
        }
    }
}

impl ShrincsCounterStore for MemoryCounterStore {
    fn register_new_key(
        &mut self,
        pubkey: [u8; SHRINCS_PUBKEY_LEN],
        max_leaves: u64,
    ) -> Result<(), StateError> {
        self.snapshot.register_key(pubkey, max_leaves)
    }

    fn reserve_for_signing(
        &mut self,
        pubkey: [u8; SHRINCS_PUBKEY_LEN],
        sighash: [u8; 32],
        policy: SigningPolicy,
    ) -> Result<CounterDecision, StateError> {
        Ok(self.snapshot.reserve(pubkey, sighash, policy))
    }

    fn next_counter(&self, pubkey: [u8; SHRINCS_PUBKEY_LEN]) -> Option<u64> {
        self.snapshot.next_counter(pubkey)
    }
}

/// Durable file-backed [`ShrincsCounterStore`] using atomic temp-file + `sync_all` + rename commits
/// and on-disk monotonicity verification before every write.
#[derive(Debug)]
pub struct FileCounterStore {
    path: PathBuf,
    snapshot: StoreSnapshot,
}

impl FileCounterStore {
    /// Opens an existing durable counter store or initializes a new one at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StateError> {
        let path = path.as_ref().to_path_buf();
        let snapshot = if path.exists() {
            let raw = fs::read_to_string(&path)?;
            serde_json::from_str(&raw)?
        } else {
            StoreSnapshot::new()
        };
        Ok(Self { path, snapshot })
    }

    fn persist(&self) -> Result<(), StateError> {
        // Re-read disk state before committing to detect any concurrent/external rollback.
        if self.path.exists() {
            let on_disk: StoreSnapshot = serde_json::from_str(&fs::read_to_string(&self.path)?)?;
            self.snapshot.verify_monotonic_over(&on_disk)?;
        }

        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = self.path.with_extension("tmp");
        let serialized = serde_json::to_vec_pretty(&self.snapshot)?;
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&serialized)?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, &self.path)?;
        Ok(())
    }
}

impl ShrincsCounterStore for FileCounterStore {
    fn register_new_key(
        &mut self,
        pubkey: [u8; SHRINCS_PUBKEY_LEN],
        max_leaves: u64,
    ) -> Result<(), StateError> {
        self.snapshot.register_key(pubkey, max_leaves)?;
        self.persist()
    }

    fn reserve_for_signing(
        &mut self,
        pubkey: [u8; SHRINCS_PUBKEY_LEN],
        sighash: [u8; 32],
        policy: SigningPolicy,
    ) -> Result<CounterDecision, StateError> {
        let decision = self.snapshot.reserve(pubkey, sighash, policy);
        if matches!(
            decision,
            CounterDecision::Stateful {
                reused_same_sighash: false,
                ..
            }
        ) {
            self.persist()?;
        }
        Ok(decision)
    }

    fn next_counter(&self, pubkey: [u8; SHRINCS_PUBKEY_LEN]) -> Option<u64> {
        self.snapshot.next_counter(pubkey)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_store_enforces_idempotency_policy_and_capacity() {
        let mut store = MemoryCounterStore::new();
        let pk = [0x11u8; SHRINCS_PUBKEY_LEN];
        let sh1 = [0x01u8; 32];
        let sh2 = [0x02u8; 32];
        let sh3 = [0x03u8; 32];

        // Unknown key -> stateless fallback.
        assert_eq!(
            store
                .reserve_for_signing(pk, sh1, SigningPolicy::StatefulAllowed)
                .expect("reserve"),
            CounterDecision::StatelessFallback(FallbackReason::UnknownKey)
        );

        store.register_new_key(pk, 2).expect("register");
        assert!(matches!(
            store.register_new_key(pk, 2),
            Err(StateError::AlreadyRegistered(_))
        ));

        // StatelessOnly policy overrides local state.
        assert_eq!(
            store
                .reserve_for_signing(pk, sh1, SigningPolicy::StatelessOnly)
                .expect("policy"),
            CounterDecision::StatelessFallback(FallbackReason::PolicyStatelessOnly)
        );
        assert_eq!(store.next_counter(pk), Some(0));

        // First sighash reserves counter 0; re-signing same sighash reuses counter 0.
        assert_eq!(
            store
                .reserve_for_signing(pk, sh1, SigningPolicy::StatefulAllowed)
                .expect("c0"),
            CounterDecision::Stateful {
                counter: 0,
                reused_same_sighash: false
            }
        );
        assert_eq!(
            store
                .reserve_for_signing(pk, sh1, SigningPolicy::StatefulAllowed)
                .expect("c0 replay"),
            CounterDecision::Stateful {
                counter: 0,
                reused_same_sighash: true
            }
        );
        assert_eq!(store.next_counter(pk), Some(1));

        // Fee bump (distinct sighash) consumes counter 1.
        assert_eq!(
            store
                .reserve_for_signing(pk, sh2, SigningPolicy::StatefulAllowed)
                .expect("c1"),
            CounterDecision::Stateful {
                counter: 1,
                reused_same_sighash: false
            }
        );

        // Exhausted capacity (limit = 2) forces stateless fallback.
        assert_eq!(
            store
                .reserve_for_signing(pk, sh3, SigningPolicy::StatefulAllowed)
                .expect("exhausted"),
            CounterDecision::StatelessFallback(FallbackReason::CapacityExhausted { limit: 2 })
        );
    }

    #[test]
    fn file_store_persists_atomically_and_detects_rollback() {
        let dir = std::env::temp_dir().join(format!("pqc-state-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("counters.json");

        let pk = [0x22u8; SHRINCS_PUBKEY_LEN];
        {
            let mut store = FileCounterStore::open(&path).expect("open");
            store.register_new_key(pk, 16).expect("register");
            let d = store
                .reserve_for_signing(pk, [0xAA; 32], SigningPolicy::StatefulAllowed)
                .expect("reserve 0");
            assert_eq!(
                d,
                CounterDecision::Stateful {
                    counter: 0,
                    reused_same_sighash: false
                }
            );
        }

        // Reopen from disk and confirm persistence.
        let mut stale = FileCounterStore::open(&path).expect("reopen stale");
        let mut live = FileCounterStore::open(&path).expect("reopen live");
        assert_eq!(live.next_counter(pk), Some(1));

        // Advance `live` to counter 2 on disk.
        live.reserve_for_signing(pk, [0xBB; 32], SigningPolicy::StatefulAllowed)
            .expect("reserve 1");
        assert_eq!(live.next_counter(pk), Some(2));

        // Advance `live` once more to counter 3, while `stale` tries to write counter 2 -> must reject!
        live.reserve_for_signing(pk, [0xCC; 32], SigningPolicy::StatefulAllowed)
            .expect("reserve 2");
        let err = stale
            .reserve_for_signing(pk, [0xDD; 32], SigningPolicy::StatefulAllowed)
            .unwrap_err();
        assert!(matches!(err, StateError::MonotonicityViolation { .. }));

        let _ = fs::remove_dir_all(&dir);
    }
}
