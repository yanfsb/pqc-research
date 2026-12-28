//! Pay-to-Merkle-Root (P2MR / BIP 360) output construction, control block verification,
//! sub-account layouts, and witness weight estimation.
//!
//! Key security & privacy properties enforced by construction:
//! - Witness v2 outputs require **at least 2 leaves** (a single-leaf P2MR tree is rejected).
//! - P2MR control blocks have length `1 + 32 * m` (`m <= 128`) with LSB `= 1` and **no internal
//!   key** (matching BIP 360 and MIT-DCI PR #6).
//! - **Layout A** ([`WatchOnlyHybridAccount`]) enforces per-address tapleaf blinding (`<16B nonce>
//!   OP_DROP`, Delving `#3338/203`) and distinct P-521 derivation branches (`<0;1>/*` vs `<2;3>/*`)
//!   between ECC-only and PQC-hybrid leaves (Delving `#3338/212`).
//! - **Layout B** ([`HardenedRecoveryAccount`]) models per-address hardened SHRINCS leaves under
//!   recovery sub-accounts `(g1', g2')` plus authenticated 12-byte `OP_RETURN` announcement scripts.

pub mod layouts;
pub mod weight;

use bitcoin::hashes::Hash;
use bitcoin::opcodes::all::{OP_CHECKSIG, OP_DROP, OP_RETURN};
use bitcoin::script::{Instruction, PushBytesBuf};
use bitcoin::taproot::{LeafVersion, TapLeafHash, TapNodeHash};
use bitcoin::{Script, ScriptBuf, WitnessProgram, WitnessVersion};
use pqc_mskd::{AnnouncementPayload, ANNOUNCEMENT_LEN};
use pqc_schemes::{P521PublicKey, ShrincsTestPublicKey};
use thiserror::Error;

pub use layouts::{
    DerivedKeyInfo, DerivedP2mrOutput, HardenedRecoveryAccount, WatchOnlyHybridAccount,
};
pub use weight::{estimate_input_weight, SpendPathKind};

/// P2MR witness version (BIP 360: SegWit v2).
pub const P2MR_WITNESS_VERSION: WitnessVersion = WitnessVersion::V2;

/// Consensus leaf version byte for PQC leaves (`SHRINCS` and `SHRINCS + P-521` hybrids).
pub const LEAF_VERSION_PQC: u8 = 0xc2;

/// Consensus leaf version byte for ECC leaves (`P-521`, subject to Tripwire).
pub const LEAF_VERSION_ECC: u8 = 0xc4;

/// `CHECKSIGMUX` key type byte for standalone SHRINCS public keys in leaf `0xc2`.
pub const KEY_TYPE_SHRINCS: u8 = 0x01;

/// `CHECKSIGMUX` key type byte for hybrid `SHRINCS + P-521` public keys in leaf `0xc2`.
pub const KEY_TYPE_HYBRID_SHRINCS_P521: u8 = 0x03;

/// Maximum Merkle path depth allowed in a P2MR control block (matching BIP 341 / PR #6).
pub const MAX_MERKLE_DEPTH: usize = 128;

/// Errors returned by P2MR construction and verification routines.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum P2mrError {
    /// P2MR trees require at least two leaves (single-leaf trees are anyone-can-spend).
    #[error("P2MR tree requires at least 2 leaves, got {0}")]
    TooFewLeaves(usize),
    /// Merkle path exceeds 128 nodes.
    #[error("P2MR Merkle depth {0} exceeds maximum {MAX_MERKLE_DEPTH}")]
    MerkleDepthExceeded(usize),
    /// Key type does not match the leaf version (e.g., P-521-only key in leaf `0xc2`).
    #[error("key kind incompatible with P2MR leaf version {0:#04x}")]
    IncompatibleLeafVersion(u8),
    /// Malformed P2MR control block bytes.
    #[error("invalid P2MR control block: {0}")]
    InvalidControlBlock(String),
    /// Underlying script push error.
    #[error("script push failed: {0}")]
    ScriptPush(String),
    /// Underlying MSKD derivation error.
    #[error("mskd error: {0}")]
    Mskd(#[from] pqc_mskd::MskdError),
}

/// Supported P2MR leaf versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum P2mrLeafVersion {
    /// PQC leaf (`0xc2`): SHRINCS or hybrid `SHRINCS + P-521`.
    Pqc,
    /// ECC leaf (`0xc4`): P-521 (subject to consensus Tripwire).
    Ecc,
}

impl P2mrLeafVersion {
    /// Returns the consensus even leaf version byte (`0xc2` or `0xc4`).
    pub const fn to_consensus(self) -> u8 {
        match self {
            Self::Pqc => LEAF_VERSION_PQC,
            Self::Ecc => LEAF_VERSION_ECC,
        }
    }

    /// Parses a leaf version byte (`0xc2` or `0xc4`).
    pub const fn from_consensus(byte: u8) -> Option<Self> {
        match byte {
            LEAF_VERSION_PQC => Some(Self::Pqc),
            LEAF_VERSION_ECC => Some(Self::Ecc),
            _ => None,
        }
    }

    /// Converts to `bitcoin::taproot::LeafVersion`.
    pub fn to_taproot_leaf_version(self) -> LeafVersion {
        match LeafVersion::from_consensus(self.to_consensus()) {
            Ok(v) => v,
            Err(_) => unreachable!("0xc2 and 0xc4 are valid even Tapscript leaf versions"),
        }
    }
}

/// Typed P2MR public key embedded inside a script leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum P2mrKey {
    /// Compressed 67-byte SEC1 P-521 key (for ECC leaf `0xc4`).
    P521(P521PublicKey),
    /// 48-byte SHRINCS key (for PQC leaf `0xc2`, encoded as `0x01 || SHRINCS`).
    Shrincs(ShrincsTestPublicKey),
    /// Hybrid SHRINCS + P-521 key (for PQC leaf `0xc2`, encoded as `0x03 || SHRINCS || P521`).
    HybridShrincsP521 {
        /// Post-quantum SHRINCS component.
        shrincs: ShrincsTestPublicKey,
        /// Classical P-521 component (must NOT be reused from the ECC-only leaf).
        p521: P521PublicKey,
    },
}

impl P2mrKey {
    /// Returns the required leaf version for this key.
    pub const fn required_leaf_version(&self) -> P2mrLeafVersion {
        match self {
            Self::P521(_) => P2mrLeafVersion::Ecc,
            Self::Shrincs(_) | Self::HybridShrincsP521 { .. } => P2mrLeafVersion::Pqc,
        }
    }

    /// Encodes the script-level public key bytes (with `CHECKSIGMUX` type byte for leaf `0xc2`).
    pub fn to_script_bytes(&self) -> Vec<u8> {
        match self {
            Self::P521(pk) => pk.to_bytes().to_vec(),
            Self::Shrincs(pk) => {
                let mut out = Vec::with_capacity(1 + 48);
                out.push(KEY_TYPE_SHRINCS);
                out.extend_from_slice(&pk.to_bytes());
                out
            }
            Self::HybridShrincsP521 { shrincs, p521 } => {
                let mut out = Vec::with_capacity(1 + 48 + 67);
                out.push(KEY_TYPE_HYBRID_SHRINCS_P521);
                out.extend_from_slice(&shrincs.to_bytes());
                out.extend_from_slice(&p521.to_bytes());
                out
            }
        }
    }
}

/// A single P2MR script leaf with optional 16-byte per-address blinding nonce (`<nonce> OP_DROP`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2mrLeaf {
    /// Leaf version (`0xc2` PQC or `0xc4` ECC).
    pub leaf_version: P2mrLeafVersion,
    /// Public key checked by `OP_CHECKSIG`.
    pub key: P2mrKey,
    /// Optional 16-byte blinding tag pushed and dropped before `OP_CHECKSIG` to randomize the
    /// tapleaf hash across addresses sharing a static fallback key.
    pub blinding_nonce: Option<[u8; 16]>,
}

impl P2mrLeaf {
    /// Constructs a validated [`P2mrLeaf`], ensuring the key matches `leaf_version`.
    pub fn new(
        leaf_version: P2mrLeafVersion,
        key: P2mrKey,
        blinding_nonce: Option<[u8; 16]>,
    ) -> Result<Self, P2mrError> {
        if key.required_leaf_version() != leaf_version {
            return Err(P2mrError::IncompatibleLeafVersion(
                leaf_version.to_consensus(),
            ));
        }
        Ok(Self {
            leaf_version,
            key,
            blinding_nonce,
        })
    }

    /// Compiles this leaf into its witness script: `[<16B nonce> OP_DROP] <key_bytes> OP_CHECKSIG`.
    pub fn script(&self) -> Result<ScriptBuf, P2mrError> {
        let mut builder = ScriptBuf::builder();
        if let Some(nonce) = self.blinding_nonce {
            let push = PushBytesBuf::try_from(nonce.to_vec())
                .map_err(|e| P2mrError::ScriptPush(e.to_string()))?;
            builder = builder.push_slice(push).push_opcode(OP_DROP);
        }
        let key_push = PushBytesBuf::try_from(self.key.to_script_bytes())
            .map_err(|e| P2mrError::ScriptPush(e.to_string()))?;
        Ok(builder
            .push_slice(key_push)
            .push_opcode(OP_CHECKSIG)
            .into_script())
    }

    /// Computes the BIP-341 `TapLeafHash` for this leaf.
    pub fn leaf_hash(&self) -> Result<TapLeafHash, P2mrError> {
        let script = self.script()?;
        Ok(TapLeafHash::from_script(
            &script,
            self.leaf_version.to_taproot_leaf_version(),
        ))
    }
}

/// P2MR control block (MIT-DCI PR #6 / BIP 360): `(leaf_version | 0x01) || 32*m` Merkle path.
///
/// Unlike BIP 341 Taproot control blocks (`33 + 32*m` bytes), a P2MR control block omits the
/// 32-byte internal key completely.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct P2mrControlBlock {
    /// Leaf version byte (`control_byte & 0xfe`).
    pub leaf_version: P2mrLeafVersion,
    /// Sibling Merkle hashes from leaf up to the P2MR root.
    pub merkle_path: Vec<TapNodeHash>,
}

impl P2mrControlBlock {
    /// Serializes the control block (`1 + 32 * merkle_path.len()` bytes, LSB of control byte = 1).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + 32 * self.merkle_path.len());
        out.push(self.leaf_version.to_consensus() | 0x01);
        for node in &self.merkle_path {
            out.extend_from_slice(node.as_byte_array());
        }
        out
    }

    /// Parses and validates a P2MR control block according to MIT-DCI PR #6 rules:
    /// - length `1 + 32 * m` for `0 <= m <= 128`;
    /// - LSB of control byte MUST be `1`;
    /// - `control_byte & 0xfe` MUST be a recognized leaf version (`0xc2` or `0xc4`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, P2mrError> {
        if bytes.is_empty() || (bytes.len() - 1) % 32 != 0 {
            return Err(P2mrError::InvalidControlBlock(format!(
                "length {} is not 1 + 32*m",
                bytes.len()
            )));
        }
        let m = (bytes.len() - 1) / 32;
        if m > MAX_MERKLE_DEPTH {
            return Err(P2mrError::MerkleDepthExceeded(m));
        }
        let control_byte = bytes[0];
        if control_byte & 0x01 != 1 {
            return Err(P2mrError::InvalidControlBlock(format!(
                "control byte {control_byte:#04x} LSB must be 1"
            )));
        }
        let version_byte = control_byte & 0xfe;
        let leaf_version = P2mrLeafVersion::from_consensus(version_byte).ok_or_else(|| {
            P2mrError::InvalidControlBlock(format!("unsupported leaf version {version_byte:#04x}"))
        })?;

        let mut merkle_path = Vec::with_capacity(m);
        for chunk in bytes[1..].chunks_exact(32) {
            let hash = TapNodeHash::from_slice(chunk)
                .map_err(|e| P2mrError::InvalidControlBlock(e.to_string()))?;
            merkle_path.push(hash);
        }
        Ok(Self {
            leaf_version,
            merkle_path,
        })
    }

    /// Computes the P2MR Merkle root from `script` and this control block's Merkle path.
    pub fn compute_merkle_root(&self, script: &Script) -> TapNodeHash {
        let leaf_hash =
            TapLeafHash::from_script(script, self.leaf_version.to_taproot_leaf_version());
        let mut acc = TapNodeHash::from_byte_array(leaf_hash.to_byte_array());
        for &sibling in &self.merkle_path {
            acc = TapNodeHash::from_node_hashes(acc, sibling);
        }
        acc
    }

    /// Verifies that `(self, script)` commits to the witness v2 P2MR `script_pubkey`.
    pub fn verify_commitment(&self, script: &Script, script_pubkey: &Script) -> bool {
        let Some(expected_root) = extract_p2mr_root(script_pubkey) else {
            return false;
        };
        self.compute_merkle_root(script) == expected_root
    }
}

/// A leaf bundled with its compiled script, hash, and control block inside a [`P2mrTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2mrLeafEntry {
    /// Logical leaf definition.
    pub leaf: P2mrLeaf,
    /// Compiled witness script.
    pub script: ScriptBuf,
    /// BIP-341 tapleaf hash.
    pub leaf_hash: TapLeafHash,
    /// P2MR control block proving inclusion in the tree's root.
    pub control_block: P2mrControlBlock,
}

/// Complete P2MR script tree (`>= 2` leaves) and its witness v2 `script_pubkey`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2mrTree {
    merkle_root: TapNodeHash,
    script_pubkey: ScriptBuf,
    entries: Vec<P2mrLeafEntry>,
}

impl P2mrTree {
    /// Builds a balanced P2MR Merkle tree from `leaves` (requires `leaves.len() >= 2`).
    pub fn from_leaves(leaves: Vec<P2mrLeaf>) -> Result<Self, P2mrError> {
        if leaves.len() < 2 {
            return Err(P2mrError::TooFewLeaves(leaves.len()));
        }

        let mut compiled = Vec::with_capacity(leaves.len());
        let mut leaf_hashes = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            let script = leaf.script()?;
            let lh = TapLeafHash::from_script(&script, leaf.leaf_version.to_taproot_leaf_version());
            leaf_hashes.push(TapNodeHash::from_byte_array(lh.to_byte_array()));
            compiled.push((leaf, script, lh));
        }

        let mut paths: Vec<Vec<TapNodeHash>> = vec![Vec::new(); compiled.len()];
        let merkle_root = build_merkle_recursive(&leaf_hashes, 0, &mut paths);

        let script_pubkey = p2mr_script_pubkey(merkle_root)?;
        let entries = compiled
            .into_iter()
            .zip(paths)
            .map(|((leaf, script, leaf_hash), merkle_path)| {
                let control_block = P2mrControlBlock {
                    leaf_version: leaf.leaf_version,
                    merkle_path,
                };
                P2mrLeafEntry {
                    leaf,
                    script,
                    leaf_hash,
                    control_block,
                }
            })
            .collect();

        Ok(Self {
            merkle_root,
            script_pubkey,
            entries,
        })
    }

    /// Returns the 32-byte P2MR Merkle root committed in the witness v2 program.
    pub const fn merkle_root(&self) -> TapNodeHash {
        self.merkle_root
    }

    /// Returns the witness v2 P2MR `ScriptBuf` (`OP_PUSHNUM_2 <32B merkle_root>`).
    pub fn script_pubkey(&self) -> &ScriptBuf {
        &self.script_pubkey
    }

    /// Returns all leaves with their scripts, hashes, and control blocks.
    pub fn entries(&self) -> &[P2mrLeafEntry] {
        &self.entries
    }
}

/// Builds a witness v2 P2MR `ScriptBuf` from a 32-byte Merkle root.
pub fn p2mr_script_pubkey(merkle_root: TapNodeHash) -> Result<ScriptBuf, P2mrError> {
    let program = WitnessProgram::new(P2MR_WITNESS_VERSION, merkle_root.as_byte_array())
        .map_err(|e| P2mrError::ScriptPush(e.to_string()))?;
    Ok(ScriptBuf::new_witness_program(&program))
}

/// Extracts the 32-byte Merkle root from a witness v2 P2MR `Script`, returning `None` if the
/// script is not a valid 34-byte SegWit v2 program.
pub fn extract_p2mr_root(script: &Script) -> Option<TapNodeHash> {
    let bytes = script.as_bytes();
    // OP_PUSHNUM_2 (0x52) || OP_PUSHBYTES_32 (0x20) || 32-byte root
    if bytes.len() == 34 && bytes[0] == 0x52 && bytes[1] == 0x20 {
        TapNodeHash::from_slice(&bytes[2..34]).ok()
    } else {
        None
    }
}

/// Builds a standard `OP_RETURN <12-byte masked announcement>` script (Delving `#3666`).
pub fn build_announcement_script(payload: &AnnouncementPayload) -> Result<ScriptBuf, P2mrError> {
    let push = PushBytesBuf::try_from(payload.as_bytes().to_vec())
        .map_err(|e| P2mrError::ScriptPush(e.to_string()))?;
    Ok(ScriptBuf::builder()
        .push_opcode(OP_RETURN)
        .push_slice(push)
        .into_script())
}

/// Extracts a 12-byte [`AnnouncementPayload`] from an `OP_RETURN` output script, if present.
pub fn parse_announcement_script(script: &Script) -> Option<AnnouncementPayload> {
    if !script.is_op_return() {
        return None;
    }
    let mut instructions = script.instructions();
    match instructions.next()? {
        Ok(Instruction::Op(op)) if op == OP_RETURN => {}
        _ => return None,
    }
    let push = match instructions.next()? {
        Ok(Instruction::PushBytes(bytes)) if bytes.len() == ANNOUNCEMENT_LEN => bytes,
        _ => return None,
    };
    if instructions.next().is_some() {
        return None;
    }
    let mut raw = [0u8; ANNOUNCEMENT_LEN];
    raw.copy_from_slice(push.as_bytes());
    Some(AnnouncementPayload(raw))
}

fn build_merkle_recursive(
    hashes: &[TapNodeHash],
    offset: usize,
    paths: &mut [Vec<TapNodeHash>],
) -> TapNodeHash {
    if hashes.len() == 1 {
        return hashes[0];
    }
    let mid = hashes.len() / 2;
    let left = build_merkle_recursive(&hashes[..mid], offset, paths);
    let right = build_merkle_recursive(&hashes[mid..], offset + mid, paths);

    for p in &mut paths[offset..offset + mid] {
        p.push(right);
    }
    for p in &mut paths[offset + mid..offset + hashes.len()] {
        p.push(left);
    }
    TapNodeHash::from_node_hashes(left, right)
}
