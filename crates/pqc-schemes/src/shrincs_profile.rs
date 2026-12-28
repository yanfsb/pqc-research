//! SHRINCS (BIP 363) hardened-only MSKD profile.
//!
//! Matches the exact key material sizes of SHRINCS BIP 0.2.0 (`SEED_SIZE = 48`,
//! `PUBLIC_KEY_SIZE = 48`). Intentionally does **not** implement
//! [`crate::UnhardenedSchemeProfile`], enforcing hardened-only derivation at compile time.
//!
//! [`ShrincsTestProfile`] provides a fast deterministic SHA-256 public-key derivation for HD
//! derivation, sub-account discovery, and wallet-layer testing without paying full FXMSS/SLH-DSA
//! tree generation on every unit test. A full `bdk_shrincs` / `libshrincs` signing backend plugs
//! into the identical [`SchemeProfile`] boundary.

use core::fmt;
use pqc_kdf::AlgId;
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::{SchemeError, SchemeProfile};

/// Byte length of a SHRINCS key generation seed (`SK.seed || SK.prf || PK.seed`, 3 * 16 bytes).
pub const SHRINCS_SEED_LEN: usize = 48;

/// Byte length of a SHRINCS public key (`PK.seed || PK.root` / BIP 0.2.0 48-byte public key).
pub const SHRINCS_PUBLIC_KEY_LEN: usize = 48;

/// 48-byte SHRINCS secret seed material (`sk_seed || sk_prf || pk_seed`).
#[derive(Clone, PartialEq, Eq, Zeroize, ZeroizeOnDrop)]
pub struct ShrincsTestSecretKey {
    seed: [u8; SHRINCS_SEED_LEN],
}

impl fmt::Debug for ShrincsTestSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ShrincsTestSecretKey([REDACTED])")
    }
}

impl ShrincsTestSecretKey {
    /// Constructs a SHRINCS secret seed from 48 bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SchemeError> {
        if bytes.len() != SHRINCS_SEED_LEN {
            return Err(SchemeError::InvalidLength {
                expected: SHRINCS_SEED_LEN,
                actual: bytes.len(),
            });
        }
        let mut seed = [0u8; SHRINCS_SEED_LEN];
        seed.copy_from_slice(bytes);
        Ok(Self { seed })
    }

    /// Returns the raw 48-byte seed (`sk_seed || sk_prf || pk_seed`).
    pub const fn to_bytes(&self) -> [u8; SHRINCS_SEED_LEN] {
        self.seed
    }
}

/// 48-byte SHRINCS public key representation.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShrincsTestPublicKey {
    bytes: [u8; SHRINCS_PUBLIC_KEY_LEN],
}

impl fmt::Debug for ShrincsTestPublicKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ShrincsTestPublicKey({:02x}{:02x}..)",
            self.bytes[0], self.bytes[1]
        )
    }
}

impl ShrincsTestPublicKey {
    /// Parses a 48-byte public key.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SchemeError> {
        if bytes.len() != SHRINCS_PUBLIC_KEY_LEN {
            return Err(SchemeError::InvalidLength {
                expected: SHRINCS_PUBLIC_KEY_LEN,
                actual: bytes.len(),
            });
        }
        let mut out = [0u8; SHRINCS_PUBLIC_KEY_LEN];
        out.copy_from_slice(bytes);
        Ok(Self { bytes: out })
    }

    /// Returns the 48-byte serialized public key.
    pub const fn to_bytes(&self) -> [u8; SHRINCS_PUBLIC_KEY_LEN] {
        self.bytes
    }
}

/// Fast deterministic hardened-only SHRINCS profile for HD/sub-account/descriptor testing.
///
/// Public key layout mirrors BIP 0.2.0 sizing (48 bytes):
/// `pk_seed (16 bytes from seed[32..48]) || SHA256("SHRINCS-TEST-PK" || seed) (32 bytes)`.
///
/// **Not a real SHRINCS signer** — use `bdk_shrincs` (or `libshrincs` once complete) when
/// producing consensus signatures.
#[derive(Debug, Default, Clone, Copy)]
pub struct ShrincsTestProfile;

impl SchemeProfile for ShrincsTestProfile {
    type SecretKey = ShrincsTestSecretKey;
    type PublicKey = ShrincsTestPublicKey;

    const ALG_ID: AlgId = AlgId::SHRINCS;
    const NAME: &'static str = "shrincs-bip020-test";
    const N_KEY: usize = SHRINCS_SEED_LEN;

    fn to_key(bytes: &[u8]) -> Result<Self::SecretKey, SchemeError> {
        ShrincsTestSecretKey::from_bytes(bytes)
    }

    fn ser_sk(sk: &Self::SecretKey) -> Vec<u8> {
        sk.to_bytes().to_vec()
    }

    fn deser_sk(bytes: &[u8]) -> Result<Self::SecretKey, SchemeError> {
        ShrincsTestSecretKey::from_bytes(bytes)
    }

    fn public_key(sk: &Self::SecretKey) -> Self::PublicKey {
        let mut hasher = Sha256::new();
        hasher.update(b"SHRINCS-TEST-PK");
        hasher.update(sk.seed);
        let root = hasher.finalize();

        let mut bytes = [0u8; SHRINCS_PUBLIC_KEY_LEN];
        bytes[..16].copy_from_slice(&sk.seed[32..48]);
        bytes[16..].copy_from_slice(&root);
        ShrincsTestPublicKey { bytes }
    }

    fn ser_pk(pk: &Self::PublicKey) -> Vec<u8> {
        pk.to_bytes().to_vec()
    }

    fn deser_pk(bytes: &[u8]) -> Result<Self::PublicKey, SchemeError> {
        ShrincsTestPublicKey::from_bytes(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_pubkey_and_roundtrip() {
        let seed = [0x42u8; SHRINCS_SEED_LEN];
        let sk = ShrincsTestProfile::to_key(&seed).expect("sk");
        let pk1 = ShrincsTestProfile::public_key(&sk);
        let pk2 = ShrincsTestProfile::public_key(&sk);
        assert_eq!(pk1, pk2);
        assert_eq!(pk1.to_bytes().len(), SHRINCS_PUBLIC_KEY_LEN);
        assert_eq!(
            ShrincsTestProfile::deser_pk(&ShrincsTestProfile::ser_pk(&pk1)).expect("roundtrip"),
            pk1
        );
    }

    #[test]
    fn rejects_wrong_lengths() {
        assert!(matches!(
            ShrincsTestProfile::to_key(&[0u8; 32]),
            Err(SchemeError::InvalidLength {
                expected: 48,
                actual: 32
            })
        ));
    }
}
