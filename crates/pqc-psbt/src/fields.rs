//! Exact wire encoding/decoding for MIT-DCI PR #6 PSBT fields.

use bitcoin::consensus::{Decodable, Encodable};
use bitcoin::hashes::Hash;
use bitcoin::psbt::raw::ProprietaryKey;
use bitcoin::psbt::{Input, Output};
use bitcoin::taproot::TapLeafHash;
use bitcoin::{ScriptBuf, VarInt};
use pqc_kdf::AlgId;
use pqc_mskd::{ChildNumber, DerivationPath};
use pqc_p2mr::{P2mrControlBlock, P2mrLeafVersion};

use crate::PsbtPqcError;

/// Proprietary PSBT prefix isolating experimental MIT-DCI PR #6 fields until BIP keytypes are
/// formally assigned.
pub const PSBT_PQC_PROPRIETARY_PREFIX: &[u8] = b"PQC_PR6";

/// Subtype for `PSBT_IN_ALG_KEY_ORIGIN`.
pub const SUBTYPE_IN_ALG_KEY_ORIGIN: u8 = 0x01;
/// Subtype for `PSBT_IN_ALG_SCRIPT_SIG`.
pub const SUBTYPE_IN_ALG_SCRIPT_SIG: u8 = 0x02;
/// Subtype for `PSBT_IN_P2MR_LEAF_SCRIPT`.
pub const SUBTYPE_IN_P2MR_LEAF_SCRIPT: u8 = 0x03;
/// Subtype for `PSBT_OUT_ALG_KEY_ORIGIN`.
pub const SUBTYPE_OUT_ALG_KEY_ORIGIN: u8 = 0x04;

/// Converts a 31-bit MSKD [`AlgId`] to the 1-byte `alg_id` specified in MIT-DCI PR #6.
pub fn alg_id_to_psbt_byte(alg_id: AlgId) -> Result<u8, PsbtPqcError> {
    u8::try_from(alg_id.as_u32()).map_err(|_| PsbtPqcError::AlgIdTooWide(alg_id.as_u32()))
}

/// Decoded `PSBT_IN_ALG_KEY_ORIGIN` or `PSBT_OUT_ALG_KEY_ORIGIN` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlgKeyOriginEntry {
    /// 1-byte PR #6 algorithm ID.
    pub alg_id: AlgId,
    /// Variable-length non-empty public key bytes.
    pub pubkey: Vec<u8>,
    /// Tapleaf hashes in which this key participates.
    pub leaf_hashes: Vec<TapLeafHash>,
    /// 4-byte master fingerprint.
    pub master_fingerprint: [u8; 4],
    /// Derivation path elements.
    pub path: DerivationPath,
}

/// Decoded `PSBT_IN_ALG_SCRIPT_SIG` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlgScriptSigEntry {
    /// 1-byte PR #6 algorithm ID.
    pub alg_id: AlgId,
    /// Public key bytes.
    pub pubkey: Vec<u8>,
    /// Leaf hash signed over.
    pub leaf_hash: TapLeafHash,
    /// Raw signature bytes.
    pub signature: Vec<u8>,
}

/// Decoded `PSBT_IN_P2MR_LEAF_SCRIPT` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2mrLeafScriptEntry {
    /// Validated P2MR control block (`1 + 32*m` bytes, LSB = 1, no internal key).
    pub control_block: P2mrControlBlock,
    /// Witness script of the leaf.
    pub script: ScriptBuf,
    /// Leaf version byte (validated to equal `control_byte & 0xfe`).
    pub leaf_version: P2mrLeafVersion,
}

/// Writes `PSBT_IN_ALG_KEY_ORIGIN` onto a PSBT input.
pub fn write_input_alg_key_origin(
    input: &mut Input,
    entry: &AlgKeyOriginEntry,
) -> Result<(), PsbtPqcError> {
    let (key, val) = encode_key_origin(SUBTYPE_IN_ALG_KEY_ORIGIN, entry)?;
    input.proprietary.insert(key, val);
    Ok(())
}

/// Writes `PSBT_OUT_ALG_KEY_ORIGIN` onto a PSBT output.
pub fn write_output_alg_key_origin(
    output: &mut Output,
    entry: &AlgKeyOriginEntry,
) -> Result<(), PsbtPqcError> {
    let (key, val) = encode_key_origin(SUBTYPE_OUT_ALG_KEY_ORIGIN, entry)?;
    output.proprietary.insert(key, val);
    Ok(())
}

/// Writes `PSBT_IN_ALG_SCRIPT_SIG` onto a PSBT input.
pub fn write_input_alg_script_sig(
    input: &mut Input,
    entry: &AlgScriptSigEntry,
) -> Result<(), PsbtPqcError> {
    if entry.pubkey.is_empty() {
        return Err(PsbtPqcError::MalformedField("empty pubkey".into()));
    }
    let alg_byte = alg_id_to_psbt_byte(entry.alg_id)?;
    let mut key_bytes = Vec::with_capacity(1 + entry.pubkey.len() + 32);
    key_bytes.push(alg_byte);
    key_bytes.extend_from_slice(&entry.pubkey);
    key_bytes.extend_from_slice(entry.leaf_hash.as_byte_array());

    let pkey = ProprietaryKey {
        prefix: PSBT_PQC_PROPRIETARY_PREFIX.to_vec(),
        subtype: SUBTYPE_IN_ALG_SCRIPT_SIG,
        key: key_bytes,
    };
    input.proprietary.insert(pkey, entry.signature.clone());
    Ok(())
}

/// Writes `PSBT_IN_P2MR_LEAF_SCRIPT` onto a PSBT input (`key = control_block`, `val = script || leaf_version`).
pub fn write_input_p2mr_leaf_script(
    input: &mut Input,
    control_block: &P2mrControlBlock,
    script: &ScriptBuf,
) -> Result<(), PsbtPqcError> {
    let pkey = ProprietaryKey {
        prefix: PSBT_PQC_PROPRIETARY_PREFIX.to_vec(),
        subtype: SUBTYPE_IN_P2MR_LEAF_SCRIPT,
        key: control_block.to_bytes(),
    };
    let mut val = Vec::with_capacity(script.len() + 1);
    val.extend_from_slice(script.as_bytes());
    val.push(control_block.leaf_version.to_consensus());
    input.proprietary.insert(pkey, val);
    Ok(())
}

/// Reads all `PSBT_IN_ALG_KEY_ORIGIN` entries from a PSBT input.
pub fn read_input_alg_key_origins(input: &Input) -> Result<Vec<AlgKeyOriginEntry>, PsbtPqcError> {
    let mut out = Vec::new();
    for (k, v) in &input.proprietary {
        if k.prefix == PSBT_PQC_PROPRIETARY_PREFIX && k.subtype == SUBTYPE_IN_ALG_KEY_ORIGIN {
            out.push(decode_key_origin(&k.key, v)?);
        }
    }
    Ok(out)
}

/// Reads all `PSBT_OUT_ALG_KEY_ORIGIN` entries from a PSBT output.
pub fn read_output_alg_key_origins(
    output: &Output,
) -> Result<Vec<AlgKeyOriginEntry>, PsbtPqcError> {
    let mut out = Vec::new();
    for (k, v) in &output.proprietary {
        if k.prefix == PSBT_PQC_PROPRIETARY_PREFIX && k.subtype == SUBTYPE_OUT_ALG_KEY_ORIGIN {
            out.push(decode_key_origin(&k.key, v)?);
        }
    }
    Ok(out)
}

/// Reads all `PSBT_IN_ALG_SCRIPT_SIG` entries from a PSBT input.
pub fn read_input_alg_script_sigs(input: &Input) -> Result<Vec<AlgScriptSigEntry>, PsbtPqcError> {
    let mut out = Vec::new();
    for (k, v) in &input.proprietary {
        if k.prefix == PSBT_PQC_PROPRIETARY_PREFIX && k.subtype == SUBTYPE_IN_ALG_SCRIPT_SIG {
            if k.key.len() < 1 + 1 + 32 {
                return Err(PsbtPqcError::MalformedField(
                    "PSBT_IN_ALG_SCRIPT_SIG keydata too short".into(),
                ));
            }
            let alg_id = AlgId::new(u32::from(k.key[0]))
                .map_err(|e| PsbtPqcError::MalformedField(e.to_string()))?;
            let split = k.key.len() - 32;
            let pubkey = k.key[1..split].to_vec();
            let leaf_hash = TapLeafHash::from_slice(&k.key[split..])
                .map_err(|e| PsbtPqcError::MalformedField(e.to_string()))?;
            out.push(AlgScriptSigEntry {
                alg_id,
                pubkey,
                leaf_hash,
                signature: v.clone(),
            });
        }
    }
    Ok(out)
}

/// Reads and validates all `PSBT_IN_P2MR_LEAF_SCRIPT` entries from a PSBT input.
pub fn read_input_p2mr_leaf_scripts(
    input: &Input,
) -> Result<Vec<P2mrLeafScriptEntry>, PsbtPqcError> {
    let mut out = Vec::new();
    for (k, v) in &input.proprietary {
        if k.prefix == PSBT_PQC_PROPRIETARY_PREFIX && k.subtype == SUBTYPE_IN_P2MR_LEAF_SCRIPT {
            let control_block = P2mrControlBlock::from_bytes(&k.key)?;
            if v.is_empty() {
                return Err(PsbtPqcError::MalformedField(
                    "PSBT_IN_P2MR_LEAF_SCRIPT value empty".into(),
                ));
            }
            let leaf_ver_byte = *v
                .last()
                .ok_or_else(|| PsbtPqcError::MalformedField("missing leaf version byte".into()))?;
            if leaf_ver_byte != control_block.leaf_version.to_consensus() {
                return Err(PsbtPqcError::MalformedField(format!(
                    "leaf version {leaf_ver_byte:#04x} != control block version {:#04x}",
                    control_block.leaf_version.to_consensus()
                )));
            }
            let script = ScriptBuf::from_bytes(v[..v.len() - 1].to_vec());
            out.push(P2mrLeafScriptEntry {
                leaf_version: control_block.leaf_version,
                control_block,
                script,
            });
        }
    }
    Ok(out)
}

/// Removes all PR #6 proprietary fields from a finalized PSBT input (per BIP 174 / PR #6).
pub fn strip_input_pqc_fields(input: &mut Input) {
    input
        .proprietary
        .retain(|k, _| k.prefix != PSBT_PQC_PROPRIETARY_PREFIX);
}

fn encode_key_origin(
    subtype: u8,
    entry: &AlgKeyOriginEntry,
) -> Result<(ProprietaryKey, Vec<u8>), PsbtPqcError> {
    if entry.pubkey.is_empty() {
        return Err(PsbtPqcError::MalformedField("empty pubkey".into()));
    }
    let alg_byte = alg_id_to_psbt_byte(entry.alg_id)?;
    let mut key_bytes = Vec::with_capacity(1 + entry.pubkey.len());
    key_bytes.push(alg_byte);
    key_bytes.extend_from_slice(&entry.pubkey);

    let mut val = Vec::new();
    VarInt(entry.leaf_hashes.len() as u64)
        .consensus_encode(&mut val)
        .map_err(|e| PsbtPqcError::MalformedField(e.to_string()))?;
    for lh in &entry.leaf_hashes {
        val.extend_from_slice(lh.as_byte_array());
    }
    val.extend_from_slice(&entry.master_fingerprint);
    for step in entry.path.as_slice() {
        val.extend_from_slice(&step.to_u32().to_le_bytes());
    }

    let pkey = ProprietaryKey {
        prefix: PSBT_PQC_PROPRIETARY_PREFIX.to_vec(),
        subtype,
        key: key_bytes,
    };
    Ok((pkey, val))
}

fn decode_key_origin(key: &[u8], val: &[u8]) -> Result<AlgKeyOriginEntry, PsbtPqcError> {
    if key.len() < 2 {
        return Err(PsbtPqcError::MalformedField(
            "ALG_KEY_ORIGIN keydata must have 1B alg_id + non-empty pubkey".into(),
        ));
    }
    let alg_id =
        AlgId::new(u32::from(key[0])).map_err(|e| PsbtPqcError::MalformedField(e.to_string()))?;
    let pubkey = key[1..].to_vec();

    let mut cursor = val;
    let count = VarInt::consensus_decode(&mut cursor)
        .map_err(|e| PsbtPqcError::MalformedField(e.to_string()))?
        .0 as usize;

    let hashes_bytes = count
        .checked_mul(32)
        .ok_or_else(|| PsbtPqcError::MalformedField("leaf hash count overflow".into()))?;
    if cursor.len() < hashes_bytes + 4 {
        return Err(PsbtPqcError::MalformedField(
            "ALG_KEY_ORIGIN value truncated".into(),
        ));
    }

    let mut leaf_hashes = Vec::with_capacity(count);
    for chunk in cursor[..hashes_bytes].chunks_exact(32) {
        let lh = TapLeafHash::from_slice(chunk)
            .map_err(|e| PsbtPqcError::MalformedField(e.to_string()))?;
        leaf_hashes.push(lh);
    }
    cursor = &cursor[hashes_bytes..];

    let mut master_fingerprint = [0u8; 4];
    master_fingerprint.copy_from_slice(&cursor[..4]);
    cursor = &cursor[4..];

    if cursor.len() % 4 != 0 {
        return Err(PsbtPqcError::MalformedField(
            "derivation path byte length not divisible by 4".into(),
        ));
    }
    let mut steps = Vec::with_capacity(cursor.len() / 4);
    for chunk in cursor.chunks_exact(4) {
        let raw = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        steps.push(ChildNumber::from_u32(raw));
    }

    Ok(AlgKeyOriginEntry {
        alg_id,
        pubkey,
        leaf_hashes,
        master_fingerprint,
        path: DerivationPath::new(steps),
    })
}
