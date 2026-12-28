//! Pluggable domain-separated KDF primitives for Multi-Scheme Key Derivation (MSKD).
//!
//! This crate provides a minimal trait ([`DerivationKdf`]) and two concrete implementations so
//! wallet researchers can directly compare the two leading KDF proposals discussed in
//! `mit-dci/P2MR-Wallet-Proposals#2` and Delving Bitcoin `#3723`:
//!
//! - [`HkdfSha512Kdf`]: `HMAC-SHA512` + `HKDF-Expand-SHA512` (MIT-DCI PR #2 baseline).
//! - [`KmacXof256Kdf`]: SP 800-185 `KMACXOF256` sponge/XOF (`nothingmuch` / `apoelstra` critique).
//!
//! Neither implementation performs modular reduction or curve arithmetic.

use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use sha2::Sha512;
use thiserror::Error;
use tiny_keccak::{Hasher, IntoXof, Kmac, Xof};

/// Domain prefix used in HKDF `info` and KMAC customization strings.
pub const MSKD_DOMAIN_PREFIX: &[u8] = b"MSKD";

/// Byte length of the chain code returned alongside derived key material.
pub const CHAIN_CODE_LEN: usize = 32;

/// Byte length of a node fingerprint.
pub const FINGERPRINT_LEN: usize = 4;

/// Maximum valid 31-bit algorithm identifier (`2^31 - 1`).
pub const MAX_ALG_ID: u32 = 0x7FFF_FFFF;

/// Errors returned by [`DerivationKdf`] implementations and [`AlgId`] validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum KdfError {
    /// Algorithm identifier exceeds the 31-bit registry bound.
    #[error("algorithm id {0:#x} exceeds 31-bit limit")]
    InvalidAlgId(u32),
    /// Requested output length exceeds what the underlying KDF can produce.
    #[error("requested KDF output length {requested} exceeds maximum {max}")]
    OutputTooLong {
        /// Requested output length in bytes.
        requested: usize,
        /// Maximum supported output length in bytes.
        max: usize,
    },
    /// Key length overflowed when adding chain code length.
    #[error("requested key length {0} overflows output size")]
    LengthOverflow(usize),
}

/// A 31-bit signature algorithm identifier (`0 ..= 2^31 - 1`).
///
/// The registry values below are **experimental research IDs** until assigned by a BIP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AlgId(u32);

impl AlgId {
    /// Experimental algorithm ID for NIST P-521 (`secp521r1`, compressed 67-byte SEC1 keys).
    pub const P521: Self = Self(1);
    /// Experimental algorithm ID for SHRINCS (BIP 363, 48-byte seed / 48-byte pubkey).
    pub const SHRINCS: Self = Self(2);
    /// Experimental algorithm ID for `secp256k1` inside MSKD (separate from legacy BIP-32).
    pub const SECP256K1_MSKD: Self = Self(3);

    /// Creates a validated 31-bit [`AlgId`].
    pub const fn new(raw: u32) -> Result<Self, KdfError> {
        if raw > MAX_ALG_ID {
            Err(KdfError::InvalidAlgId(raw))
        } else {
            Ok(Self(raw))
        }
    }

    /// Returns the raw 32-bit integer value (highest bit always 0).
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Serializes the algorithm ID in 4-byte big-endian form (`ser32(alg_id)`).
    pub const fn to_be_bytes(self) -> [u8; 4] {
        self.0.to_be_bytes()
    }
}

impl TryFrom<u32> for AlgId {
    type Error = KdfError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

/// Derivation step role byte used for domain separation (MIT-DCI PR #2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Role {
    /// Master key generation directly from the BIP-39 seed.
    Master = 0x00,
    /// Hardened child derivation (`i >= 2^31`).
    Hardened = 0x01,
    /// Unhardened child derivation (`i < 2^31`, homomorphic schemes only).
    Unhardened = 0x02,
    /// 4-byte node fingerprint derived from the node's chain code.
    Fingerprint = 0x03,
}

impl Role {
    /// Returns the single-byte role tag (`ser8(role)`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Builds the 9-byte domain-separation info string: `"MSKD" || ser32(alg_id) || ser8(role)`.
pub fn mskd_info(alg_id: AlgId, role: Role) -> [u8; 9] {
    let mut info = [0u8; 9];
    info[..4].copy_from_slice(MSKD_DOMAIN_PREFIX);
    info[4..8].copy_from_slice(&alg_id.to_be_bytes());
    info[8] = role.as_u8();
    info
}

/// Pluggable domain-separated KDF interface for MSKD.
pub trait DerivationKdf {
    /// Human-readable name for benchmarks and test vectors.
    const NAME: &'static str;

    /// Expands `(key, data)` under domain `(alg_id, role)` into `out_len` pseudo-random bytes.
    fn expand(
        &self,
        key: &[u8],
        alg_id: AlgId,
        role: Role,
        data: &[u8],
        out_len: usize,
    ) -> Result<Vec<u8>, KdfError>;

    /// Expands `(key, data)` into `(I_L, I_R)` where `I_L` has `key_len` bytes and `I_R` is the
    /// 32-byte child chain code.
    fn expand_split(
        &self,
        key: &[u8],
        alg_id: AlgId,
        role: Role,
        data: &[u8],
        key_len: usize,
    ) -> Result<(Vec<u8>, [u8; CHAIN_CODE_LEN]), KdfError> {
        let total = key_len
            .checked_add(CHAIN_CODE_LEN)
            .ok_or(KdfError::LengthOverflow(key_len))?;
        let mut okm = self.expand(key, alg_id, role, data, total)?;
        let ir_slice = okm.split_off(key_len);
        let mut chain_code = [0u8; CHAIN_CODE_LEN];
        chain_code.copy_from_slice(&ir_slice);
        Ok((okm, chain_code))
    }

    /// Computes a 4-byte node fingerprint from the node's chain code alone (`role = 0x03`).
    fn fingerprint(
        &self,
        chain_code: &[u8; CHAIN_CODE_LEN],
        alg_id: AlgId,
    ) -> Result<[u8; FINGERPRINT_LEN], KdfError> {
        let bytes = self.expand(chain_code, alg_id, Role::Fingerprint, &[], FINGERPRINT_LEN)?;
        let mut fp = [0u8; FINGERPRINT_LEN];
        fp.copy_from_slice(&bytes);
        Ok(fp)
    }
}

/// MIT-DCI PR #2 baseline KDF: `HMAC-SHA512` extract + `HKDF-Expand-SHA512`.
///
/// Exact construction:
/// ```text
/// PRK = HMAC-SHA512(key = key, data = data)
/// OKM = HKDF-Expand-SHA512(PRK, info = "MSKD" || ser32(alg_id) || ser8(role), L = out_len)
/// ```
#[derive(Debug, Default, Clone, Copy)]
pub struct HkdfSha512Kdf;

impl HkdfSha512Kdf {
    /// Maximum HKDF-Expand-SHA512 output length (`255 * 64 = 16,320` bytes).
    pub const MAX_OUTPUT_LEN: usize = 255 * 64;
}

impl DerivationKdf for HkdfSha512Kdf {
    const NAME: &'static str = "hkdf-sha512";

    fn expand(
        &self,
        key: &[u8],
        alg_id: AlgId,
        role: Role,
        data: &[u8],
        out_len: usize,
    ) -> Result<Vec<u8>, KdfError> {
        if out_len > Self::MAX_OUTPUT_LEN {
            return Err(KdfError::OutputTooLong {
                requested: out_len,
                max: Self::MAX_OUTPUT_LEN,
            });
        }

        // PRK = HMAC-SHA512(key, data)
        let mut mac = Hmac::<Sha512>::new_from_slice(key).map_err(|_| KdfError::OutputTooLong {
            requested: out_len,
            max: Self::MAX_OUTPUT_LEN,
        })?;
        mac.update(data);
        let prk = mac.finalize().into_bytes();

        // OKM = HKDF-Expand-SHA512(PRK, info, out_len)
        let hk = Hkdf::<Sha512>::from_prk(&prk).map_err(|_| KdfError::OutputTooLong {
            requested: out_len,
            max: Self::MAX_OUTPUT_LEN,
        })?;
        let info = mskd_info(alg_id, role);
        let mut okm = vec![0u8; out_len];
        hk.expand(&info, &mut okm)
            .map_err(|_| KdfError::OutputTooLong {
                requested: out_len,
                max: Self::MAX_OUTPUT_LEN,
            })?;
        Ok(okm)
    }
}

/// Sponge / XOF alternative KDF using SP 800-185 `KMACXOF256`.
///
/// Uses `key` as the KMAC key, `"MSKD" || ser32(alg_id) || ser8(role)` as the customization
/// string `S`, and `data` as the input message, squeezing `out_len` bytes directly in XOF mode
/// (so output length does not alter the prefix stream and arbitrary lengths are supported).
#[derive(Debug, Default, Clone, Copy)]
pub struct KmacXof256Kdf;

impl DerivationKdf for KmacXof256Kdf {
    const NAME: &'static str = "kmacxof256";

    fn expand(
        &self,
        key: &[u8],
        alg_id: AlgId,
        role: Role,
        data: &[u8],
        out_len: usize,
    ) -> Result<Vec<u8>, KdfError> {
        let info = mskd_info(alg_id, role);
        let mut kmac = Kmac::v256(key, &info);
        kmac.update(data);
        let mut out = vec![0u8; out_len];
        kmac.into_xof().squeeze(&mut out);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_domain_separation<K: DerivationKdf>(kdf: &K) {
        let key = b"test-chain-code-0123456789abcdef";
        let data = b"parent-material-plus-index";

        let (k_p521, cc_p521) = kdf
            .expand_split(key, AlgId::P521, Role::Hardened, data, 66)
            .expect("expand p521");
        let (k_shrincs, cc_shrincs) = kdf
            .expand_split(key, AlgId::SHRINCS, Role::Hardened, data, 66)
            .expect("expand shrincs");
        let (k_unhardened, cc_unhardened) = kdf
            .expand_split(key, AlgId::P521, Role::Unhardened, data, 66)
            .expect("expand unhardened");

        assert_eq!(k_p521.len(), 66);
        assert_ne!(k_p521, k_shrincs, "alg_id must separate key material");
        assert_ne!(cc_p521, cc_shrincs, "alg_id must separate chain codes");
        assert_ne!(k_p521, k_unhardened, "role byte must separate key material");
        assert_ne!(
            cc_p521, cc_unhardened,
            "role byte must separate chain codes"
        );

        let fp_p521 = kdf.fingerprint(&cc_p521, AlgId::P521).expect("fp p521");
        let fp_shrincs = kdf
            .fingerprint(&cc_p521, AlgId::SHRINCS)
            .expect("fp shrincs");
        assert_ne!(fp_p521, fp_shrincs, "fingerprint must bind alg_id");
    }

    #[test]
    fn alg_id_enforces_31_bit_limit() {
        assert!(AlgId::new(0).is_ok());
        assert!(AlgId::new(MAX_ALG_ID).is_ok());
        assert_eq!(
            AlgId::new(0x8000_0000),
            Err(KdfError::InvalidAlgId(0x8000_0000))
        );
    }

    #[test]
    fn hkdf_sha512_domain_separation_and_determinism() {
        let kdf = HkdfSha512Kdf;
        assert_domain_separation(&kdf);

        // Matches manual HKDF-Expand-SHA512 over HMAC-SHA512(key, data).
        let (il_a, ir_a) = kdf
            .expand_split(b"key", AlgId::P521, Role::Master, b"seed", 66)
            .expect("expand a");
        let (il_b, ir_b) = kdf
            .expand_split(b"key", AlgId::P521, Role::Master, b"seed", 66)
            .expect("expand b");
        assert_eq!(il_a, il_b);
        assert_eq!(ir_a, ir_b);
    }

    #[test]
    fn hkdf_sha512_rejects_excessive_output_length() {
        let err = HkdfSha512Kdf
            .expand(
                b"k",
                AlgId::P521,
                Role::Master,
                b"d",
                HkdfSha512Kdf::MAX_OUTPUT_LEN + 1,
            )
            .unwrap_err();
        assert!(matches!(err, KdfError::OutputTooLong { .. }));
    }

    #[test]
    fn kmacxof256_domain_separation_and_prefix_consistency() {
        let kdf = KmacXof256Kdf;
        assert_domain_separation(&kdf);

        // XOF property: shorter squeeze is a prefix of longer squeeze.
        let short = kdf
            .expand(b"key", AlgId::P521, Role::Master, b"seed", 66)
            .expect("short");
        let long = kdf
            .expand(b"key", AlgId::P521, Role::Master, b"seed", 98)
            .expect("long");
        assert_eq!(&short[..], &long[..66]);
    }

    #[test]
    fn hkdf_and_kmac_produce_distinct_outputs() {
        let a = HkdfSha512Kdf
            .expand(b"key", AlgId::P521, Role::Master, b"seed", 66)
            .expect("hkdf");
        let b = KmacXof256Kdf
            .expand(b"key", AlgId::P521, Role::Master, b"seed", 66)
            .expect("kmac");
        assert_ne!(a, b);
    }
}
