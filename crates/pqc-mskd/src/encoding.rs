//! Experimental Bech32m extended key serialization (`mit-dci/P2MR-Wallet-Proposals#2`).
//!
//! Payload layout:
//! ```text
//! type (1B: 0x01=secret, 0x02=public)
//! || alg_id (4B BE)
//! || depth (1B)
//! || parent_fingerprint (4B)
//! || child_number (4B BE)
//! || chain_code (32B)
//! || key_data (L bytes)
//! ```
//!
//! **Empirical research note (PR #2 Open Question #4):**
//! Bech32m guarantees strong error detection only up to [`BECH32M_GUARANTEED_MAX_CHARS`] (90)
//! characters. Serialized P-521 extended keys (`46 + 67 = 113` payload bytes -> `~191` Bech32m
//! chars) exceed this limit; `bech32::encode::<Bech32m>` is used here with an explicit warning
//! helper so our benchmark/findings report captures the exact character counts.

use bech32::{Bech32m, Hrp};
use pqc_kdf::{AlgId, CHAIN_CODE_LEN, FINGERPRINT_LEN};
use pqc_schemes::{SchemeProfile, UnhardenedSchemeProfile};

use crate::{ChildNumber, ExtendedPublicKey, ExtendedSecretKey, MskdError};

/// Bech32m guaranteed error-detection ceiling (BIP 350).
pub const BECH32M_GUARANTEED_MAX_CHARS: usize = 90;

const TYPE_SECRET: u8 = 0x01;
const TYPE_PUBLIC: u8 = 0x02;
const HEADER_LEN: usize = 1 + 4 + 1 + FINGERPRINT_LEN + 4 + CHAIN_CODE_LEN; // 46 bytes

/// Network selector controlling the human-readable prefix (`xsk`/`xpk` vs `tsk`/`tpk`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtendedKeyNetwork {
    /// Mainnet (`xsk` / `xpk`).
    Mainnet,
    /// Testnet / Signet / Regtest (`tsk` / `tpk`).
    Testnet,
}

impl ExtendedKeyNetwork {
    const fn secret_hrp(self) -> &'static str {
        match self {
            Self::Mainnet => "xsk",
            Self::Testnet => "tsk",
        }
    }

    const fn public_hrp(self) -> &'static str {
        match self {
            Self::Mainnet => "xpk",
            Self::Testnet => "tpk",
        }
    }
}

/// Encodes an [`ExtendedSecretKey`] into a Bech32m string (`xsk1...` / `tsk1...`).
pub fn encode_extended_secret_key<P: SchemeProfile>(
    key: &ExtendedSecretKey<P>,
    network: ExtendedKeyNetwork,
) -> Result<String, MskdError> {
    let sk_bytes = P::ser_sk(key.secret_key());
    let payload = build_payload(
        TYPE_SECRET,
        P::ALG_ID,
        key.depth(),
        key.parent_fingerprint(),
        key.child_number(),
        key.chain_code(),
        &sk_bytes,
    );
    encode_bech32m(network.secret_hrp(), &payload)
}

/// Encodes an [`ExtendedPublicKey`] into a Bech32m string (`xpk1...` / `tpk1...`).
pub fn encode_extended_public_key<P: UnhardenedSchemeProfile>(
    key: &ExtendedPublicKey<P>,
    network: ExtendedKeyNetwork,
) -> Result<String, MskdError> {
    let pk_bytes = P::ser_pk(key.public_key());
    let payload = build_payload(
        TYPE_PUBLIC,
        P::ALG_ID,
        key.depth(),
        key.parent_fingerprint(),
        key.child_number(),
        key.chain_code(),
        &pk_bytes,
    );
    encode_bech32m(network.public_hrp(), &payload)
}

/// Decodes an [`ExtendedSecretKey`] from Bech32m, verifying `type == 0x01` and `alg_id == P::ALG_ID`
/// directly from the payload (never inferring type from HRP, per MIT-DCI PR #2).
pub fn decode_extended_secret_key<P: SchemeProfile>(
    encoded: &str,
) -> Result<ExtendedSecretKey<P>, MskdError> {
    let (_hrp, payload) = decode_bech32m(encoded)?;
    let parsed = parse_payload(&payload)?;
    if parsed.key_type != TYPE_SECRET {
        return Err(MskdError::Encoding(format!(
            "expected secret key type {TYPE_SECRET:#04x}, got {:#04x}",
            parsed.key_type
        )));
    }
    if parsed.alg_id != P::ALG_ID {
        return Err(MskdError::Encoding(format!(
            "alg_id mismatch: expected {}, got {}",
            P::ALG_ID.as_u32(),
            parsed.alg_id.as_u32()
        )));
    }
    let sk = P::deser_sk(parsed.key_data)?;
    Ok(ExtendedSecretKey::from_parts(
        parsed.depth,
        parsed.parent_fingerprint,
        parsed.child_number,
        parsed.chain_code,
        sk,
    ))
}

/// Decodes an [`ExtendedPublicKey`] from Bech32m, verifying `type == 0x02` and `alg_id == P::ALG_ID`
/// directly from the payload.
pub fn decode_extended_public_key<P: UnhardenedSchemeProfile>(
    encoded: &str,
) -> Result<ExtendedPublicKey<P>, MskdError> {
    let (_hrp, payload) = decode_bech32m(encoded)?;
    let parsed = parse_payload(&payload)?;
    if parsed.key_type != TYPE_PUBLIC {
        return Err(MskdError::Encoding(format!(
            "expected public key type {TYPE_PUBLIC:#04x}, got {:#04x}",
            parsed.key_type
        )));
    }
    if parsed.alg_id != P::ALG_ID {
        return Err(MskdError::Encoding(format!(
            "alg_id mismatch: expected {}, got {}",
            P::ALG_ID.as_u32(),
            parsed.alg_id.as_u32()
        )));
    }
    let pk = P::deser_pk(parsed.key_data)?;
    Ok(ExtendedPublicKey::from_parts(
        parsed.depth,
        parsed.parent_fingerprint,
        parsed.child_number,
        parsed.chain_code,
        pk,
    ))
}

fn build_payload(
    key_type: u8,
    alg_id: AlgId,
    depth: u8,
    parent_fingerprint: [u8; FINGERPRINT_LEN],
    child_number: ChildNumber,
    chain_code: &[u8; CHAIN_CODE_LEN],
    key_data: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + key_data.len());
    out.push(key_type);
    out.extend_from_slice(&alg_id.to_be_bytes());
    out.push(depth);
    out.extend_from_slice(&parent_fingerprint);
    out.extend_from_slice(&child_number.to_be_bytes());
    out.extend_from_slice(chain_code);
    out.extend_from_slice(key_data);
    out
}

struct ParsedPayload<'a> {
    key_type: u8,
    alg_id: AlgId,
    depth: u8,
    parent_fingerprint: [u8; FINGERPRINT_LEN],
    child_number: ChildNumber,
    chain_code: [u8; CHAIN_CODE_LEN],
    key_data: &'a [u8],
}

fn parse_payload(payload: &[u8]) -> Result<ParsedPayload<'_>, MskdError> {
    if payload.len() <= HEADER_LEN {
        return Err(MskdError::Encoding(format!(
            "payload too short: {} bytes",
            payload.len()
        )));
    }
    let key_type = payload[0];
    let alg_raw = u32::from_be_bytes([payload[1], payload[2], payload[3], payload[4]]);
    let alg_id = AlgId::new(alg_raw)?;
    let depth = payload[5];

    let mut parent_fingerprint = [0u8; FINGERPRINT_LEN];
    parent_fingerprint.copy_from_slice(&payload[6..10]);

    let child_raw = u32::from_be_bytes([payload[10], payload[11], payload[12], payload[13]]);
    let child_number = ChildNumber::from_u32(child_raw);

    let mut chain_code = [0u8; CHAIN_CODE_LEN];
    chain_code.copy_from_slice(&payload[14..46]);

    Ok(ParsedPayload {
        key_type,
        alg_id,
        depth,
        parent_fingerprint,
        child_number,
        chain_code,
        key_data: &payload[46..],
    })
}

fn encode_bech32m(hrp_str: &str, payload: &[u8]) -> Result<String, MskdError> {
    let hrp = Hrp::parse(hrp_str).map_err(|e| MskdError::Encoding(e.to_string()))?;
    bech32::encode::<Bech32m>(hrp, payload).map_err(|e| MskdError::Encoding(e.to_string()))
}

fn decode_bech32m(encoded: &str) -> Result<(Hrp, Vec<u8>), MskdError> {
    // Use `decode_unchecked` on length limit so payloads >90 chars decode, while still verifying
    // the Bech32m polymod checksum.
    let checked = bech32::primitives::decode::CheckedHrpstring::new::<Bech32m>(encoded)
        .map_err(|e| MskdError::Encoding(e.to_string()))?;
    let hrp = checked.hrp();
    let data = checked.byte_iter().collect::<Vec<u8>>();
    Ok((hrp, data))
}
