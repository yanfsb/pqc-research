//! SHRINCS Recovery Sub-Accounts (`Delving Bitcoin #3666`, harmonized with MSKD).
//!
//! Models recovery sub-accounts `m / X' / coin' / account' / g1' / g2' / ...` inside the SHRINCS
//! algorithm tree (`alg_id` domain-separated at master, per `apoelstra` + MIT-DCI PR #2):
//!
//! - Initial wallet that generated the seed uses [`SubaccountId::GENESIS`] (`0'/0'`).
//! - Any wallet restored from seed MUST NOT reuse `0'/0'`; it draws a fresh random 62-bit
//!   `(g1', g2')` (optionally mixed with spent outpoint entropy per `Specter1` `#3666/7`),
//!   signs old sub-account coins **statelessly**, embeds a masked 12-byte `OP_RETURN`
//!   announcement, and only issues fresh receive addresses under `(g1', g2')` after
//!   [`REQUIRED_CONFIRMATIONS`] (6) confirmations.
//! - **Improvement over Sjors rev. 14 (`bruce-104` `#3666/3`):** the 12-byte announcement encodes
//!   `8-byte (g1 || g2) || 4-byte truncated HMAC tag` masked with an outpoint-keyed stream derived
//!   from the wallet's account chain code, authenticating the announcement against accidental
//!   false positives while keeping the exact 12-byte `OP_RETURN` footprint.

use std::collections::BTreeMap;

use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::{ChildNumber, DerivationPath, HARDENED_BIT};

/// Total byte size of the masked `OP_RETURN` recovery sub-account announcement.
pub const ANNOUNCEMENT_LEN: usize = 12;

/// Minimum confirmations required before issuing receive addresses in a new recovery sub-account.
pub const REQUIRED_CONFIRMATIONS: u32 = 6;

const MASK_DOMAIN: &[u8] = b"SHRINCS-SUBACCOUNT-MASK/v0";
const MAC_DOMAIN: &[u8] = b"SHRINCS-SUBACCOUNT-MAC/v0";
const ENTROPY_MIX_DOMAIN: &[u8] = b"SHRINCS-SUBACCOUNT-ENTROPY/v0";

/// Errors returned by recovery sub-account operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RecoveryError {
    /// One of `g1` or `g2` exceeded the 31-bit hardened index range (`< 2^31`).
    #[error("sub-account component exceeds 31-bit hardened limit")]
    ComponentOutOfRange,
    /// Attempted to register `0'/0'` as a newly restored sub-account.
    #[error("restored device must not reuse genesis sub-account 0'/0'")]
    GenesisForbiddenOnRestore,
    /// Newly generated sub-account collided with an already discovered on-chain sub-account.
    #[error(
        "sub-account {0:?} already exists on-chain; regenerate before enabling stateful signing"
    )]
    SubaccountCollision(SubaccountId),
    /// Referenced sub-account is not tracked by this wallet.
    #[error("unknown sub-account {0:?}")]
    UnknownSubaccount(SubaccountId),
    /// Cannot issue receive addresses before the announcement reaches 6 confirmations.
    #[error("sub-account {0:?} is not yet active for receive address issuance")]
    SubaccountNotActive(SubaccountId),
}

/// A 62-bit recovery sub-account identifier `(g1', g2')`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubaccountId {
    g1: u32,
    g2: u32,
}

impl SubaccountId {
    /// Genesis sub-account `0'/0'` reserved exclusively for the device that generated the seed.
    pub const GENESIS: Self = Self { g1: 0, g2: 0 };

    /// Constructs a validated 62-bit [`SubaccountId`] (`g1 < 2^31`, `g2 < 2^31`).
    pub const fn new(g1: u32, g2: u32) -> Result<Self, RecoveryError> {
        if g1 >= HARDENED_BIT || g2 >= HARDENED_BIT {
            Err(RecoveryError::ComponentOutOfRange)
        } else {
            Ok(Self { g1, g2 })
        }
    }

    /// Derives a collision-resistant non-genesis [`SubaccountId`] by mixing device RNG bytes with
    /// the spent outpoint (`txid || vout`) of the planned announcement transaction.
    ///
    /// Mitigates `Specter1`'s factory-reset deterministic-RNG failure (`Delving #3666/7`): even
    /// if device RNG repeats after reset, spending a distinct outpoint yields a fresh `(g1', g2')`.
    pub fn from_rng_and_outpoint(
        device_rng: &[u8; 32],
        spent_txid: &[u8; 32],
        spent_vout: u32,
    ) -> Self {
        let mut h = Sha256::new();
        h.update(ENTROPY_MIX_DOMAIN);
        h.update(device_rng);
        h.update(spent_txid);
        h.update(spent_vout.to_le_bytes());
        let digest = h.finalize();

        let g1 = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) & !HARDENED_BIT;
        let g2 = u32::from_be_bytes([digest[4], digest[5], digest[6], digest[7]]) & !HARDENED_BIT;
        // Guarantee non-genesis even in the 2^-62 chance both are zero.
        if g1 == 0 && g2 == 0 {
            Self { g1: 0, g2: 1 }
        } else {
            Self { g1, g2 }
        }
    }

    /// Returns `true` if this is the genesis sub-account `0'/0'`.
    pub const fn is_genesis(self) -> bool {
        self.g1 == 0 && self.g2 == 0
    }

    /// Returns `(g1, g2)` raw 31-bit values.
    pub const fn parts(self) -> (u32, u32) {
        (self.g1, self.g2)
    }

    /// Encodes `(g1, g2)` as 8 big-endian bytes.
    pub fn to_be_bytes(self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[..4].copy_from_slice(&self.g1.to_be_bytes());
        out[4..].copy_from_slice(&self.g2.to_be_bytes());
        out
    }

    /// Decodes `(g1, g2)` from 8 big-endian bytes, validating both 31-bit bounds.
    pub fn from_be_bytes(bytes: &[u8; 8]) -> Result<Self, RecoveryError> {
        let g1 = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let g2 = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        Self::new(g1, g2)
    }

    /// Appends `/g1'/g2'` to an account-level [`DerivationPath`].
    pub fn append_to_account_path(self, account_path: &DerivationPath) -> DerivationPath {
        // g1 and g2 are invariant-guaranteed < HARDENED_BIT.
        account_path
            .extend_child(ChildNumber::Hardened(self.g1))
            .extend_child(ChildNumber::Hardened(self.g2))
    }
}

/// Account-scoped symmetric key used to mask and authenticate 12-byte `OP_RETURN` announcements.
///
/// Derived from the SHRINCS account node's chain code so any restore from the same seed can
/// scan the chain and recognize its own announcements while third parties see uniform random bytes.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct AnnouncementKey([u8; 32]);

impl AnnouncementKey {
    /// Derives an [`AnnouncementKey`] from the SHRINCS account node's 32-byte chain code.
    pub fn from_account_chain_code(account_chain_code: &[u8; 32]) -> Self {
        let mut h = Sha256::new();
        h.update(b"SHRINCS-ANNOUNCEMENT-KEY/v0");
        h.update(account_chain_code);
        let digest = h.finalize();
        let mut key = [0u8; 32];
        key.copy_from_slice(&digest);
        Self(key)
    }

    /// Masks and authenticates `subaccount` bound to the announcement transaction's first input
    /// outpoint (`prev_txid || prev_vout`).
    pub fn encode_announcement(
        &self,
        subaccount: SubaccountId,
        first_input_txid: &[u8; 32],
        first_input_vout: u32,
    ) -> AnnouncementPayload {
        let id_bytes = subaccount.to_be_bytes();
        let tag = self.compute_tag(&id_bytes, first_input_txid, first_input_vout);
        let mask = self.compute_mask(first_input_txid, first_input_vout);

        let mut plain = [0u8; ANNOUNCEMENT_LEN];
        plain[..8].copy_from_slice(&id_bytes);
        plain[8..12].copy_from_slice(&tag);

        let mut masked = [0u8; ANNOUNCEMENT_LEN];
        for i in 0..ANNOUNCEMENT_LEN {
            masked[i] = plain[i] ^ mask[i];
        }
        AnnouncementPayload(masked)
    }

    /// Attempts to unmask and authenticate a 12-byte `OP_RETURN` payload against the transaction's
    /// first input outpoint. Returns `Some(SubaccountId)` iff both the 32-bit MAC tag and 31-bit
    /// `(g1, g2)` bounds validate.
    pub fn try_decode_announcement(
        &self,
        payload: &AnnouncementPayload,
        first_input_txid: &[u8; 32],
        first_input_vout: u32,
    ) -> Option<SubaccountId> {
        let mask = self.compute_mask(first_input_txid, first_input_vout);
        let mut plain = [0u8; ANNOUNCEMENT_LEN];
        for i in 0..ANNOUNCEMENT_LEN {
            plain[i] = payload.0[i] ^ mask[i];
        }

        let mut id_bytes = [0u8; 8];
        id_bytes.copy_from_slice(&plain[..8]);
        let expected_tag = self.compute_tag(&id_bytes, first_input_txid, first_input_vout);

        // Constant-time-style XOR equality check on the 4-byte tag.
        let diff = (plain[8] ^ expected_tag[0])
            | (plain[9] ^ expected_tag[1])
            | (plain[10] ^ expected_tag[2])
            | (plain[11] ^ expected_tag[3]);
        if diff != 0 {
            return None;
        }
        SubaccountId::from_be_bytes(&id_bytes).ok()
    }

    fn compute_mask(&self, txid: &[u8; 32], vout: u32) -> [u8; ANNOUNCEMENT_LEN] {
        let mut mac = match Hmac::<Sha256>::new_from_slice(&self.0) {
            Ok(m) => m,
            Err(_) => unreachable!("HMAC accepts keys of any length"),
        };
        mac.update(MASK_DOMAIN);
        mac.update(txid);
        mac.update(&vout.to_le_bytes());
        let bytes = mac.finalize().into_bytes();
        let mut out = [0u8; ANNOUNCEMENT_LEN];
        out.copy_from_slice(&bytes[..ANNOUNCEMENT_LEN]);
        out
    }

    fn compute_tag(&self, id_bytes: &[u8; 8], txid: &[u8; 32], vout: u32) -> [u8; 4] {
        let mut mac = match Hmac::<Sha256>::new_from_slice(&self.0) {
            Ok(m) => m,
            Err(_) => unreachable!("HMAC accepts keys of any length"),
        };
        mac.update(MAC_DOMAIN);
        mac.update(id_bytes);
        mac.update(txid);
        mac.update(&vout.to_le_bytes());
        let bytes = mac.finalize().into_bytes();
        [bytes[0], bytes[1], bytes[2], bytes[3]]
    }
}

/// 12-byte masked `OP_RETURN` announcement payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AnnouncementPayload(pub [u8; ANNOUNCEMENT_LEN]);

impl AnnouncementPayload {
    /// Returns the raw 12-byte slice suitable for an `OP_RETURN` push.
    pub const fn as_bytes(&self) -> &[u8; ANNOUNCEMENT_LEN] {
        &self.0
    }
}

/// Signing policy allowed for a given sub-account on this device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigningPolicy {
    /// Device generated this sub-account itself and owns durable monotonic state -> stateful OK.
    StatefulAllowed,
    /// Sub-account was discovered from seed/chain without trusted local counter -> stateless ONLY.
    StatelessOnly,
}

/// Lifecycle state of a recovery sub-account tracked by this wallet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubaccountState {
    /// Discovered on-chain (or historical `0'/0'` on a restored device): spend statelessly only.
    HistoricalStateless,
    /// Locally generated fresh sub-account; announcement tx not yet confirmed.
    PendingAnnouncement,
    /// Announcement tx confirmed at `confirmed_height`, waiting for 6 confirmations.
    Announced {
        /// Block height at which the announcement transaction confirmed.
        confirmed_height: u32,
    },
    /// Announcement reached >= 6 confirmations (or genesis on original seed-generating device).
    ActiveForReceive {
        /// Confirmation height of the announcement (`None` for original genesis device).
        confirmed_height: Option<u32>,
    },
    /// Previously confirmed announcement was orphaned by a chain reorg; halt receive issuance until
    /// re-announced and re-confirmed to 6 blocks (`bruce-104` `#3666/3`).
    ReorgedNeedsRebroadcast,
}

/// Pure state machine managing SHRINCS recovery sub-accounts, signing policy, and reorg safety.
#[derive(Debug, Clone)]
pub struct RecoverySubaccountTracker {
    own_subaccount: SubaccountId,
    subaccounts: BTreeMap<SubaccountId, SubaccountState>,
}

impl RecoverySubaccountTracker {
    /// Initializes a tracker for a **brand-new seed generated on this device** (`0'/0'` active).
    pub fn new_genesis_device() -> Self {
        let mut subaccounts = BTreeMap::new();
        subaccounts.insert(
            SubaccountId::GENESIS,
            SubaccountState::ActiveForReceive {
                confirmed_height: None,
            },
        );
        Self {
            own_subaccount: SubaccountId::GENESIS,
            subaccounts,
        }
    }

    /// Initializes a tracker for a **restored device**.
    ///
    /// - Marks `0'/0'` and every `discovered_on_chain` sub-account as [`SubaccountState::HistoricalStateless`].
    /// - Rejects `new_own_subaccount == 0'/0'` and any collision with `discovered_on_chain`.
    /// - Starts `new_own_subaccount` in [`SubaccountState::PendingAnnouncement`] (cannot hand out
    ///   receive addresses until its announcement reaches 6 confirmations).
    pub fn new_restored_device(
        new_own_subaccount: SubaccountId,
        discovered_on_chain: &[SubaccountId],
    ) -> Result<Self, RecoveryError> {
        if new_own_subaccount.is_genesis() {
            return Err(RecoveryError::GenesisForbiddenOnRestore);
        }
        let mut subaccounts = BTreeMap::new();
        subaccounts.insert(SubaccountId::GENESIS, SubaccountState::HistoricalStateless);
        for &id in discovered_on_chain {
            if id == new_own_subaccount {
                return Err(RecoveryError::SubaccountCollision(id));
            }
            subaccounts.insert(id, SubaccountState::HistoricalStateless);
        }
        subaccounts.insert(new_own_subaccount, SubaccountState::PendingAnnouncement);
        Ok(Self {
            own_subaccount: new_own_subaccount,
            subaccounts,
        })
    }

    /// Returns this device's own sub-account ID.
    pub const fn own_subaccount(&self) -> SubaccountId {
        self.own_subaccount
    }

    /// Returns the current lifecycle state of `id`.
    pub fn state(&self, id: SubaccountId) -> Option<SubaccountState> {
        self.subaccounts.get(&id).copied()
    }

    /// Records a newly discovered on-chain sub-account from a scanned `OP_RETURN`.
    /// Never upgrades a historical sub-account to stateful.
    pub fn record_discovered(&mut self, id: SubaccountId) -> Result<(), RecoveryError> {
        if id == self.own_subaccount {
            return Ok(());
        }
        self.subaccounts
            .entry(id)
            .or_insert(SubaccountState::HistoricalStateless);
        Ok(())
    }

    /// Records that this device's own sub-account announcement confirmed at `confirmed_height`.
    pub fn record_own_announcement_confirmed(
        &mut self,
        confirmed_height: u32,
        current_tip_height: u32,
    ) {
        let confs = confirmations(confirmed_height, current_tip_height);
        let next = if confs >= REQUIRED_CONFIRMATIONS {
            SubaccountState::ActiveForReceive {
                confirmed_height: Some(confirmed_height),
            }
        } else {
            SubaccountState::Announced { confirmed_height }
        };
        self.subaccounts.insert(self.own_subaccount, next);
    }

    /// Updates confirmation depth when a new chain tip height is observed.
    pub fn on_new_tip(&mut self, current_tip_height: u32) {
        if let Some(SubaccountState::Announced { confirmed_height }) =
            self.subaccounts.get(&self.own_subaccount).copied()
        {
            if confirmations(confirmed_height, current_tip_height) >= REQUIRED_CONFIRMATIONS {
                self.subaccounts.insert(
                    self.own_subaccount,
                    SubaccountState::ActiveForReceive {
                        confirmed_height: Some(confirmed_height),
                    },
                );
            }
        }
    }

    /// Handles a chain reorg that evicted our announcement transaction.
    ///
    /// Immediately halts receive address issuance for `own_subaccount` until re-confirmed.
    pub fn on_announcement_reorged(&mut self) {
        if self.own_subaccount != SubaccountId::GENESIS {
            self.subaccounts.insert(
                self.own_subaccount,
                SubaccountState::ReorgedNeedsRebroadcast,
            );
        }
    }

    /// Returns whether this device is allowed to issue fresh receive addresses on `own_subaccount`.
    pub fn can_issue_receive_address(&self) -> bool {
        matches!(
            self.subaccounts.get(&self.own_subaccount),
            Some(SubaccountState::ActiveForReceive { .. })
        )
    }

    /// Returns the enforced [`SigningPolicy`] for spending coins belonging to `id`.
    ///
    /// Note: Even while `own_subaccount` is `PendingAnnouncement` or `Announced`, change sent to
    /// `own_subaccount` by this device can be spent statefully because *this device* created the
    /// sub-account and owns its counter. Historical sub-accounts are strictly `StatelessOnly`.
    pub fn signing_policy(&self, id: SubaccountId) -> Result<SigningPolicy, RecoveryError> {
        match self.subaccounts.get(&id) {
            None => Err(RecoveryError::UnknownSubaccount(id)),
            Some(SubaccountState::HistoricalStateless) => Ok(SigningPolicy::StatelessOnly),
            Some(
                SubaccountState::PendingAnnouncement
                | SubaccountState::Announced { .. }
                | SubaccountState::ActiveForReceive { .. }
                | SubaccountState::ReorgedNeedsRebroadcast,
            ) => Ok(SigningPolicy::StatefulAllowed),
        }
    }
}

const fn confirmations(confirmed_height: u32, tip_height: u32) -> u32 {
    if tip_height < confirmed_height {
        0
    } else {
        tip_height - confirmed_height + 1
    }
}
