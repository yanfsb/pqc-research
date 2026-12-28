//! Live Bitcoin Core & `shrincsnet` P2MR/SHRINCS/P-521 `getblock <hash> 3` JSON -> Apache Parquet
//! ETL pipeline (foundation for a Rust BlockSci replacement).
//!
//! Parses standard Bitcoin Core `getblock <hash> 3` JSON streams (both `Bitcoin Core 32.1` and
//! `shrincsnet/bitcoin-dev` P2MR+SHRINCS+P-521 regtest blocks, plus Waystone `#3789` single-leaf
//! encodings), extracts all P2MR/CHECKSIGMUX/SHRINCS/P-521 witness features, writes four Snappy
//! Apache Parquet tables (`blocks.parquet`, `txs.parquet`, `inputs.parquet`, `outputs.parquet`),
//! and computes an on-chain PQ privacy audit summary.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, Int32Array, RecordBatch, StringArray, UInt32Array, UInt64Array,
    UInt8Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde::Deserialize;

use crate::model::WaystoneKeyType;
use crate::PrivacyEvalError;

/// Parsed block row for `blocks.parquet`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EtlBlockRow {
    /// Block height.
    pub height: u64,
    /// Block hash hex.
    pub block_hash: String,
    /// Block header timestamp (UNIX seconds).
    pub time: u64,
    /// Serialized block size in bytes.
    pub size: u32,
    /// Block weight units (WU).
    pub weight: u32,
    /// Number of transactions in the block.
    pub tx_count: u32,
}

/// Parsed transaction row for `txs.parquet`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EtlTxRow {
    /// Enclosing block height.
    pub block_height: u64,
    /// Transaction ID hex.
    pub txid: String,
    /// Transaction `nVersion`.
    pub version: i32,
    /// Serialized size in bytes.
    pub size: u32,
    /// Virtual size in vbytes.
    pub vsize: u32,
    /// Transaction weight units (WU).
    pub weight: u32,
    /// Transaction `nLockTime`.
    pub locktime: u32,
    /// `true` iff this transaction is the block coinbase.
    pub is_coinbase: bool,
    /// Number of inputs.
    pub input_count: u32,
    /// Number of outputs.
    pub output_count: u32,
}

/// Decoded P2MR / CHECKSIGMUX / Waystone witness fields extracted from a single transaction input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecodedP2mrWitness {
    /// Control-block leaf version (`cb[0] & 0xfe`, e.g. `0xc2` PQC/CHECKSIGMUX or `0xc4` ECC).
    pub leaf_version: Option<u8>,
    /// Resolved Waystone / CHECKSIGMUX key type.
    pub waystone_key_type: Option<WaystoneKeyType>,
    /// Control-block Merkle depth (`(cb.len() - 1) / 32`).
    pub merkle_depth: Option<u8>,
    /// `true` iff the leaf script starts with a Conduition `<16B nonce> OP_DROP` blinding prefix.
    pub has_leaf_blinding: bool,
    /// First 32-byte sibling hash from the control block (`cb[1..33]`), hex-encoded.
    pub sibling_hash_hex: Option<String>,
    /// Extracted 48-byte SHRINCS public key, hex-encoded.
    pub revealed_shrincs_pk_hex: Option<String>,
    /// Extracted 66-byte P-521 public key, hex-encoded.
    pub revealed_p521_pk_hex: Option<String>,
    /// Byte 0 of the SHRINCS signature (`0..=254` UXMSS leaf height, `0xff` stateless fallback).
    pub shrincs_leaf_height: Option<u8>,
    /// UXMSS-254 signing counter (`254 - leaf_height`) when stateful.
    pub shrincs_counter: Option<u8>,
    /// `true` iff the SHRINCS signature used the 5,777-byte stateless fallback (`0xff`).
    pub shrincs_is_stateless: bool,
}

/// Parsed transaction input row for `inputs.parquet`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EtlInputRow {
    /// Enclosing block height.
    pub block_height: u64,
    /// Spending transaction ID hex.
    pub txid: String,
    /// Zero-based input index.
    pub vin: u32,
    /// `true` iff coinbase input.
    pub is_coinbase: bool,
    /// Spent outpoint txid (`None` for coinbase).
    pub prev_txid: Option<String>,
    /// Spent outpoint vout (`None` for coinbase).
    pub prev_vout: Option<u32>,
    /// Normalized spent `scriptPubKey` type (e.g. `p2wpkh`, `p2tr`, `p2mr`, `p2pkh`).
    pub prev_script_kind: Option<String>,
    /// Spent output address if available.
    pub prev_address: Option<String>,
    /// Spent output `scriptPubKey` hex if available.
    pub prev_spk_hex: Option<String>,
    /// Spent output value in satoshis (`None` if prevout unavailable).
    pub prev_value_sats: Option<u64>,
    /// Input `nSequence`.
    pub sequence: u32,
    /// Total witness byte length across all witness stack items.
    pub witness_bytes: u32,
    /// Decoded P2MR / SHRINCS / P-521 witness fields.
    pub p2mr: DecodedP2mrWitness,
}

/// Parsed transaction output row for `outputs.parquet`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EtlOutputRow {
    /// Enclosing block height.
    pub block_height: u64,
    /// Transaction ID hex.
    pub txid: String,
    /// Zero-based output index.
    pub vout: u32,
    /// Normalized `scriptPubKey` type (`p2mr`, `p2tr`, `p2wpkh`, `p2pkh`, `op_return`, ...).
    pub script_kind: String,
    /// Address string if standard.
    pub address: Option<String>,
    /// Raw `scriptPubKey` hex.
    pub spk_hex: String,
    /// Value in satoshis.
    pub value_sats: u64,
    /// Data payload length in bytes when `script_kind == "op_return"`.
    pub op_return_len: Option<u32>,
}

/// Complete parsed chain dataset ready for Parquet export and privacy auditing.
#[derive(Debug, Default, Clone)]
pub struct ParsedChain {
    /// Parsed block headers.
    pub blocks: Vec<EtlBlockRow>,
    /// Parsed transactions.
    pub txs: Vec<EtlTxRow>,
    /// Parsed transaction inputs.
    pub inputs: Vec<EtlInputRow>,
    /// Parsed transaction outputs.
    pub outputs: Vec<EtlOutputRow>,
}

/// Paths written by [`export_chain_to_parquet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainParquetPaths {
    /// `blocks.parquet`
    pub blocks: PathBuf,
    /// `txs.parquet`
    pub txs: PathBuf,
    /// `inputs.parquet`
    pub inputs: PathBuf,
    /// `outputs.parquet`
    pub outputs: PathBuf,
}

/// Automated PQ privacy & security audit summary computed directly over a [`ParsedChain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainAuditSummary {
    /// Total blocks parsed.
    pub block_count: usize,
    /// Total transactions parsed (including coinbases).
    pub total_txs: usize,
    /// Non-coinbase transactions parsed.
    pub non_coinbase_txs: usize,
    /// Total non-coinbase outputs by normalized `script_kind`.
    pub output_counts_by_script: BTreeMap<String, usize>,
    /// Total P2MR spends decoded, grouped by [`WaystoneKeyType`].
    pub p2mr_spends_by_key_type: BTreeMap<WaystoneKeyType, usize>,
    /// Number of distinct P2MR `scriptPubKey`s funded more than once (address reuse).
    pub reused_p2mr_spks: usize,
    /// Number of P2MR inputs sharing an identical control-block sibling hash (`#3338/203` Leak #1).
    pub shared_sibling_hash_inputs: usize,
    /// Number of distinct 48B SHRINCS pubkeys revealed in >1 spend (`#3338/203` Leak #2).
    pub reused_shrincs_pubkeys: usize,
    /// Number of distinct 66B P-521 pubkeys reused across >=2 **distinct** key types
    /// (`#3338/212` `oryhp` cross-leaf RBF leak!).
    pub cross_leaf_reused_p521_pubkeys: usize,
    /// Number of P2MR spends carrying a Conduition `<16B nonce> OP_DROP` leaf blinding prefix.
    pub blinded_p2mr_spends: usize,
    /// Number of stateless SHRINCS spends (`sig[offset] == 0xff`).
    pub stateless_shrincs_spends: usize,
    /// Number of Sjors recovery-sweep candidates (`0xff` stateless input + 12B `OP_RETURN`).
    pub recovery_sweep_candidates: usize,
}

/// Parses a stream of one or more Bitcoin Core `getblock <hash> 3` JSON objects into a
/// [`ParsedChain`].
pub fn parse_rpc_block_stream<R: Read>(reader: R) -> Result<ParsedChain, PrivacyEvalError> {
    let mut chain = ParsedChain::default();
    let stream = serde_json::Deserializer::from_reader(reader).into_iter::<RpcBlock>();
    for item in stream {
        let blk = item?;
        ingest_rpc_block(&mut chain, blk);
    }
    Ok(chain)
}

/// Decodes a P2MR (`witness_v2_p2mr`, `OP_2 <32B>`) witness stack from hex-encoded stack items.
///
/// Supports:
/// - `shrincsnet/bitcoin-dev` (`52785a9`) leaf `0xc4` (`66B` P-521, `98B` P-521+k1, `132B` P-521 sig)
///   and leaf `0xc2` `CHECKSIGMUX` (`0x01` SHRINCS, `0x03` P-521+SHRINCS, `0x07` k1+P-521+SHRINCS);
/// - Waystone (`Delving #3789`) unified single-leaf 6-key-type encodings (`131B` P-521 Schnorr);
/// - Conduition `<16B nonce> OP_DROP` leaf blinding prefixes.
pub fn decode_p2mr_witness(witness_hex: &[String]) -> DecodedP2mrWitness {
    let mut items: Vec<Vec<u8>> = Vec::with_capacity(witness_hex.len());
    for h in witness_hex {
        match hex::decode(h) {
            Ok(b) => items.push(b),
            Err(_) => return DecodedP2mrWitness::default(),
        }
    }

    // Strip optional BIP-341 annex (starts with 0x50) if >= 3 items remain.
    if items.len() >= 3 && items.last().is_some_and(|a| a.first() == Some(&0x50)) {
        items.pop();
    }
    if items.len() < 2 {
        return DecodedP2mrWitness::default();
    }

    let control_block = &items[items.len() - 1];
    let leaf_script = &items[items.len() - 2];
    let sig_bytes = if items.len() >= 3 {
        Some(items[0].as_slice())
    } else {
        None
    };

    if control_block.is_empty() || (control_block.len() - 1) % 32 != 0 {
        return DecodedP2mrWitness::default();
    }

    let leaf_version = control_block[0] & 0xfe;
    let merkle_depth = ((control_block.len() - 1) / 32) as u8;
    let sibling_hash_hex = if control_block.len() >= 33 {
        Some(hex::encode(&control_block[1..33]))
    } else {
        None
    };

    let (has_leaf_blinding, key_push) = extract_leaf_pubkey_push(leaf_script);
    let mut out = DecodedP2mrWitness {
        leaf_version: Some(leaf_version),
        waystone_key_type: None,
        merkle_depth: Some(merkle_depth),
        has_leaf_blinding,
        sibling_hash_hex,
        revealed_shrincs_pk_hex: None,
        revealed_p521_pk_hex: None,
        shrincs_leaf_height: None,
        shrincs_counter: None,
        shrincs_is_stateless: false,
    };

    let Some(pk) = key_push else {
        return out;
    };

    match leaf_version {
        0xc4 => match pk.len() {
            66 => {
                out.waystone_key_type = Some(WaystoneKeyType::P521);
                out.revealed_p521_pk_hex = Some(hex::encode(pk));
            }
            98 => {
                out.waystone_key_type = Some(WaystoneKeyType::K1P521);
                out.revealed_p521_pk_hex = Some(hex::encode(&pk[0..66]));
            }
            _ => {}
        },
        0xc2 => {
            if let Some((&flag, body)) = pk.split_first() {
                match (flag, body.len()) {
                    (0x01, 48) => {
                        out.waystone_key_type = Some(WaystoneKeyType::Shrincs);
                        out.revealed_shrincs_pk_hex = Some(hex::encode(body));
                        extract_shrincs_state(&mut out, sig_bytes, &[0]);
                    }
                    (0x02, 66) => {
                        out.waystone_key_type = Some(WaystoneKeyType::P521);
                        out.revealed_p521_pk_hex = Some(hex::encode(body));
                    }
                    (0x03, 114) => {
                        out.waystone_key_type = Some(WaystoneKeyType::P521Shrincs);
                        out.revealed_shrincs_pk_hex = Some(hex::encode(&body[0..48]));
                        out.revealed_p521_pk_hex = Some(hex::encode(&body[48..114]));
                        // shrincsnet uses 132B P-521 sig; Waystone uses 131B P-521 Schnorr.
                        extract_shrincs_state(&mut out, sig_bytes, &[132, 131]);
                    }
                    (0x05, 80) => {
                        out.waystone_key_type = Some(WaystoneKeyType::K1Shrincs);
                        out.revealed_shrincs_pk_hex = Some(hex::encode(&body[0..48]));
                        extract_shrincs_state(&mut out, sig_bytes, &[64]);
                    }
                    (0x06, 98) => {
                        out.waystone_key_type = Some(WaystoneKeyType::K1P521);
                        out.revealed_p521_pk_hex = Some(hex::encode(&body[0..66]));
                    }
                    (0x07, 146) => {
                        out.waystone_key_type = Some(WaystoneKeyType::K1P521Shrincs);
                        out.revealed_shrincs_pk_hex = Some(hex::encode(&body[0..48]));
                        out.revealed_p521_pk_hex = Some(hex::encode(&body[48..114]));
                        // 64B k1 + 132B P-521 (`shrincsnet`) or 64B k1 + 131B P-521 (Waystone).
                        extract_shrincs_state(&mut out, sig_bytes, &[196, 195]);
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }

    out
}

/// Computes an automated PQ privacy & security audit over `chain`.
pub fn audit_parsed_chain(chain: &ParsedChain) -> ChainAuditSummary {
    let mut output_counts_by_script: BTreeMap<String, usize> = BTreeMap::new();
    let mut p2mr_spends_by_key_type: BTreeMap<WaystoneKeyType, usize> = BTreeMap::new();
    let mut p2mr_spk_funding_counts: HashMap<&str, usize> = HashMap::new();
    let mut sibling_counts: HashMap<&str, usize> = HashMap::new();
    let mut shrincs_pk_counts: HashMap<&str, usize> = HashMap::new();
    let mut p521_pk_key_types: HashMap<&str, BTreeSet<WaystoneKeyType>> = HashMap::new();
    let mut blinded_p2mr_spends = 0usize;
    let mut stateless_shrincs_spends = 0usize;

    let coinbase_txids: BTreeSet<&str> = chain
        .txs
        .iter()
        .filter(|t| t.is_coinbase)
        .map(|t| t.txid.as_str())
        .collect();

    for out in &chain.outputs {
        if coinbase_txids.contains(out.txid.as_str()) {
            continue;
        }
        *output_counts_by_script
            .entry(out.script_kind.clone())
            .or_insert(0) += 1;
        if out.script_kind == "p2mr" {
            *p2mr_spk_funding_counts
                .entry(out.spk_hex.as_str())
                .or_insert(0) += 1;
        }
    }

    let mut tx_has_stateless: BTreeSet<&str> = BTreeSet::new();
    for inp in &chain.inputs {
        if inp.is_coinbase {
            continue;
        }
        if let Some(kt) = inp.p2mr.waystone_key_type {
            *p2mr_spends_by_key_type.entry(kt).or_insert(0) += 1;
            if let Some(ref p521) = inp.p2mr.revealed_p521_pk_hex {
                p521_pk_key_types
                    .entry(p521.as_str())
                    .or_default()
                    .insert(kt);
            }
        }
        if inp.p2mr.has_leaf_blinding {
            blinded_p2mr_spends += 1;
        }
        if let Some(ref sib) = inp.p2mr.sibling_hash_hex {
            *sibling_counts.entry(sib.as_str()).or_insert(0) += 1;
        }
        if let Some(ref pk) = inp.p2mr.revealed_shrincs_pk_hex {
            *shrincs_pk_counts.entry(pk.as_str()).or_insert(0) += 1;
        }
        if inp.p2mr.shrincs_is_stateless {
            stateless_shrincs_spends += 1;
            tx_has_stateless.insert(inp.txid.as_str());
        }
    }

    let tx_has_opret_12: BTreeSet<&str> = chain
        .outputs
        .iter()
        .filter(|o| o.script_kind == "op_return" && o.op_return_len == Some(12))
        .map(|o| o.txid.as_str())
        .collect();
    let recovery_sweep_candidates = tx_has_stateless
        .iter()
        .filter(|txid| tx_has_opret_12.contains(*txid))
        .count();

    let reused_p2mr_spks = p2mr_spk_funding_counts.values().filter(|&&c| c > 1).count();
    let shared_sibling_hash_inputs: usize =
        sibling_counts.values().filter(|&&c| c > 1).copied().sum();
    let reused_shrincs_pubkeys = shrincs_pk_counts.values().filter(|&&c| c > 1).count();
    let cross_leaf_reused_p521_pubkeys = p521_pk_key_types
        .values()
        .filter(|set| set.len() > 1)
        .count();

    let non_coinbase_txs = chain.txs.iter().filter(|t| !t.is_coinbase).count();

    ChainAuditSummary {
        block_count: chain.blocks.len(),
        total_txs: chain.txs.len(),
        non_coinbase_txs,
        output_counts_by_script,
        p2mr_spends_by_key_type,
        reused_p2mr_spks,
        shared_sibling_hash_inputs,
        reused_shrincs_pubkeys,
        cross_leaf_reused_p521_pubkeys,
        blinded_p2mr_spends,
        stateless_shrincs_spends,
        recovery_sweep_candidates,
    }
}

/// Exports `chain` into four Snappy-compressed Apache Parquet files (`blocks.parquet`,
/// `txs.parquet`, `inputs.parquet`, `outputs.parquet`) under `dir`.
pub fn export_chain_to_parquet(
    chain: &ParsedChain,
    dir: impl AsRef<Path>,
) -> Result<ChainParquetPaths, PrivacyEvalError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;

    let blocks_path = dir.join("blocks.parquet");
    let txs_path = dir.join("txs.parquet");
    let inputs_path = dir.join("inputs.parquet");
    let outputs_path = dir.join("outputs.parquet");

    write_blocks_parquet(&chain.blocks, &blocks_path)?;
    write_chain_txs_parquet(&chain.txs, &txs_path)?;
    write_chain_inputs_parquet(&chain.inputs, &inputs_path)?;
    write_chain_outputs_parquet(&chain.outputs, &outputs_path)?;

    Ok(ChainParquetPaths {
        blocks: blocks_path,
        txs: txs_path,
        inputs: inputs_path,
        outputs: outputs_path,
    })
}

fn extract_shrincs_state(
    out: &mut DecodedP2mrWitness,
    sig_bytes: Option<&[u8]>,
    candidate_offsets: &[usize],
) {
    let Some(sig) = sig_bytes else {
        return;
    };
    for &off in candidate_offsets {
        if sig.len() <= off {
            continue;
        }
        let rem = sig.len() - off;
        // Valid SHRINCS sig length is either 5,777 (+ optional 1B sighash) for stateless,
        // or 548 + 16*counter (+ optional 1B sighash) for stateful UXMSS-254.
        let lh = sig[off];
        let matches_stateless = lh == 0xff && (rem == 5777 || rem == 5778);
        let matches_stateful = if lh <= 254 {
            let expected = 548 + usize::from(254 - lh) * 16;
            rem == expected || rem == expected + 1
        } else {
            false
        };
        if matches_stateless || matches_stateful {
            out.shrincs_leaf_height = Some(lh);
            out.shrincs_is_stateless = lh == 0xff;
            out.shrincs_counter = if lh <= 254 { Some(254 - lh) } else { None };
            return;
        }
    }
}

fn extract_leaf_pubkey_push(script: &[u8]) -> (bool, Option<&[u8]>) {
    let mut cursor = script;
    let mut has_blinding = false;

    // Detect Conduition `<16B nonce> OP_DROP` (0x10 <16 bytes> 0x75) prefix.
    if cursor.len() >= 18 && cursor[0] == 0x10 && cursor[17] == 0x75 {
        has_blinding = true;
        cursor = &cursor[18..];
    }

    let Some((push, _rest)) = read_script_push(cursor) else {
        return (has_blinding, None);
    };
    (has_blinding, Some(push))
}

fn read_script_push(script: &[u8]) -> Option<(&[u8], &[u8])> {
    let (&op, rest) = script.split_first()?;
    match op {
        0x01..=0x4b => {
            let len = op as usize;
            if rest.len() < len {
                None
            } else {
                Some((&rest[..len], &rest[len..]))
            }
        }
        0x4c => {
            let (&len_u8, rest) = rest.split_first()?;
            let len = len_u8 as usize;
            if rest.len() < len {
                None
            } else {
                Some((&rest[..len], &rest[len..]))
            }
        }
        0x4d => {
            if rest.len() < 2 {
                return None;
            }
            let len = u16::from_le_bytes([rest[0], rest[1]]) as usize;
            let rest = &rest[2..];
            if rest.len() < len {
                None
            } else {
                Some((&rest[..len], &rest[len..]))
            }
        }
        _ => None,
    }
}

fn normalize_script_kind(rpc_type: Option<&str>, spk_hex: &str) -> String {
    if spk_hex.len() == 68 && spk_hex.starts_with("5220") {
        return "p2mr".to_string();
    }
    match rpc_type {
        Some("witness_v2_p2mr") => "p2mr".to_string(),
        Some("witness_v1_taproot") => "p2tr".to_string(),
        Some("witness_v0_keyhash") => "p2wpkh".to_string(),
        Some("witness_v0_scripthash") => "p2wsh".to_string(),
        Some("pubkeyhash") => "p2pkh".to_string(),
        Some("scripthash") => "p2sh".to_string(),
        Some("nulldata") => "op_return".to_string(),
        Some(other) => other.to_string(),
        None => {
            if spk_hex.starts_with("6a") {
                "op_return".to_string()
            } else {
                "unknown".to_string()
            }
        }
    }
}

fn op_return_payload_len(spk_hex: &str) -> Option<u32> {
    let bytes = hex::decode(spk_hex).ok()?;
    if bytes.first() != Some(&0x6a) {
        return None;
    }
    if let Some((push, _)) = read_script_push(&bytes[1..]) {
        Some(push.len() as u32)
    } else {
        Some(bytes.len().saturating_sub(1) as u32)
    }
}

fn btc_to_sats(btc: f64) -> u64 {
    (btc * 100_000_000.0).round().max(0.0) as u64
}

fn ingest_rpc_block(chain: &mut ParsedChain, blk: RpcBlock) {
    let height = blk.height;
    let tx_count = blk.n_tx.unwrap_or(blk.tx.len() as u32);
    chain.blocks.push(EtlBlockRow {
        height,
        block_hash: blk.hash,
        time: blk.time,
        size: blk.size,
        weight: blk.weight,
        tx_count,
    });

    for tx in blk.tx {
        let is_coinbase = tx.vin.first().is_some_and(|v| v.coinbase.is_some());
        let txid = tx.txid;

        chain.txs.push(EtlTxRow {
            block_height: height,
            txid: txid.clone(),
            version: tx.version,
            size: tx.size,
            vsize: tx.vsize,
            weight: tx.weight,
            locktime: tx.locktime,
            is_coinbase,
            input_count: tx.vin.len() as u32,
            output_count: tx.vout.len() as u32,
        });

        for (vin_idx, vin) in tx.vin.into_iter().enumerate() {
            let wit_items = vin.txinwitness.unwrap_or_default();
            let witness_bytes: u32 = wit_items.iter().map(|h| (h.len() / 2) as u32).sum();

            let (prev_script_kind, prev_address, prev_spk_hex, prev_value_sats) =
                if let Some(po) = vin.prevout {
                    let kind = normalize_script_kind(
                        po.script_pub_key.kind.as_deref(),
                        &po.script_pub_key.hex,
                    );
                    (
                        Some(kind),
                        po.script_pub_key.address,
                        Some(po.script_pub_key.hex),
                        Some(btc_to_sats(po.value)),
                    )
                } else {
                    (None, None, None, None)
                };

            let p2mr = if prev_script_kind.as_deref() == Some("p2mr") {
                decode_p2mr_witness(&wit_items)
            } else {
                DecodedP2mrWitness::default()
            };

            chain.inputs.push(EtlInputRow {
                block_height: height,
                txid: txid.clone(),
                vin: vin_idx as u32,
                is_coinbase: vin.coinbase.is_some(),
                prev_txid: vin.txid,
                prev_vout: vin.vout,
                prev_script_kind,
                prev_address,
                prev_spk_hex,
                prev_value_sats,
                sequence: vin.sequence,
                witness_bytes,
                p2mr,
            });
        }

        for (vout_idx, vout) in tx.vout.into_iter().enumerate() {
            let kind = normalize_script_kind(
                vout.script_pub_key.kind.as_deref(),
                &vout.script_pub_key.hex,
            );
            let op_return_len = if kind == "op_return" {
                op_return_payload_len(&vout.script_pub_key.hex)
            } else {
                None
            };
            chain.outputs.push(EtlOutputRow {
                block_height: height,
                txid: txid.clone(),
                vout: vout.n.unwrap_or(vout_idx as u32),
                script_kind: kind,
                address: vout.script_pub_key.address,
                spk_hex: vout.script_pub_key.hex,
                value_sats: btc_to_sats(vout.value),
                op_return_len,
            });
        }
    }
}

fn write_blocks_parquet(rows: &[EtlBlockRow], path: &Path) -> Result<(), PrivacyEvalError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("height", DataType::UInt64, false),
        Field::new("block_hash", DataType::Utf8, false),
        Field::new("time", DataType::UInt64, false),
        Field::new("size", DataType::UInt32, false),
        Field::new("weight", DataType::UInt32, false),
        Field::new("tx_count", DataType::UInt32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.height))) as ArrayRef,
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.block_hash.as_str()),
            )),
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.time))),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.size))),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.weight))),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.tx_count),
            )),
        ],
    )?;
    write_batch(path, schema, &batch)
}

fn write_chain_txs_parquet(rows: &[EtlTxRow], path: &Path) -> Result<(), PrivacyEvalError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("block_height", DataType::UInt64, false),
        Field::new("txid", DataType::Utf8, false),
        Field::new("version", DataType::Int32, false),
        Field::new("size", DataType::UInt32, false),
        Field::new("vsize", DataType::UInt32, false),
        Field::new("weight", DataType::UInt32, false),
        Field::new("locktime", DataType::UInt32, false),
        Field::new("is_coinbase", DataType::Boolean, false),
        Field::new("input_count", DataType::UInt32, false),
        Field::new("output_count", DataType::UInt32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|r| r.block_height),
            )) as ArrayRef,
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.txid.as_str()),
            )),
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.version))),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.size))),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.vsize))),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.weight))),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.locktime),
            )),
            Arc::new(BooleanArray::from_iter(
                rows.iter().map(|r| Some(r.is_coinbase)),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.input_count),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.output_count),
            )),
        ],
    )?;
    write_batch(path, schema, &batch)
}

fn write_chain_inputs_parquet(rows: &[EtlInputRow], path: &Path) -> Result<(), PrivacyEvalError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("block_height", DataType::UInt64, false),
        Field::new("txid", DataType::Utf8, false),
        Field::new("vin", DataType::UInt32, false),
        Field::new("is_coinbase", DataType::Boolean, false),
        Field::new("prev_txid", DataType::Utf8, true),
        Field::new("prev_vout", DataType::UInt32, true),
        Field::new("prev_script_kind", DataType::Utf8, true),
        Field::new("prev_address", DataType::Utf8, true),
        Field::new("prev_value_sats", DataType::UInt64, true),
        Field::new("sequence", DataType::UInt32, false),
        Field::new("witness_bytes", DataType::UInt32, false),
        Field::new("leaf_version", DataType::UInt8, true),
        Field::new("waystone_key_type", DataType::Utf8, true),
        Field::new("p2mr_merkle_depth", DataType::UInt8, true),
        Field::new("has_leaf_blinding", DataType::Boolean, false),
        Field::new("control_block_sibling_hash", DataType::Utf8, true),
        Field::new("revealed_shrincs_pk", DataType::Utf8, true),
        Field::new("revealed_p521_pk", DataType::Utf8, true),
        Field::new("shrincs_leaf_height", DataType::UInt8, true),
        Field::new("shrincs_counter", DataType::UInt8, true),
        Field::new("shrincs_is_stateless", DataType::Boolean, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|r| r.block_height),
            )) as ArrayRef,
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.txid.as_str()),
            )),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.vin))),
            Arc::new(BooleanArray::from_iter(
                rows.iter().map(|r| Some(r.is_coinbase)),
            )),
            Arc::new(StringArray::from_iter(
                rows.iter().map(|r| r.prev_txid.as_deref()),
            )),
            Arc::new(UInt32Array::from_iter(rows.iter().map(|r| r.prev_vout))),
            Arc::new(StringArray::from_iter(
                rows.iter().map(|r| r.prev_script_kind.as_deref()),
            )),
            Arc::new(StringArray::from_iter(
                rows.iter().map(|r| r.prev_address.as_deref()),
            )),
            Arc::new(UInt64Array::from_iter(
                rows.iter().map(|r| r.prev_value_sats),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.sequence),
            )),
            Arc::new(UInt32Array::from_iter_values(
                rows.iter().map(|r| r.witness_bytes),
            )),
            Arc::new(UInt8Array::from_iter(
                rows.iter().map(|r| r.p2mr.leaf_version),
            )),
            Arc::new(StringArray::from_iter(
                rows.iter()
                    .map(|r| r.p2mr.waystone_key_type.map(|k| k.as_str())),
            )),
            Arc::new(UInt8Array::from_iter(
                rows.iter().map(|r| r.p2mr.merkle_depth),
            )),
            Arc::new(BooleanArray::from_iter(
                rows.iter().map(|r| Some(r.p2mr.has_leaf_blinding)),
            )),
            Arc::new(StringArray::from_iter(
                rows.iter().map(|r| r.p2mr.sibling_hash_hex.as_deref()),
            )),
            Arc::new(StringArray::from_iter(
                rows.iter()
                    .map(|r| r.p2mr.revealed_shrincs_pk_hex.as_deref()),
            )),
            Arc::new(StringArray::from_iter(
                rows.iter().map(|r| r.p2mr.revealed_p521_pk_hex.as_deref()),
            )),
            Arc::new(UInt8Array::from_iter(
                rows.iter().map(|r| r.p2mr.shrincs_leaf_height),
            )),
            Arc::new(UInt8Array::from_iter(
                rows.iter().map(|r| r.p2mr.shrincs_counter),
            )),
            Arc::new(BooleanArray::from_iter(
                rows.iter().map(|r| Some(r.p2mr.shrincs_is_stateless)),
            )),
        ],
    )?;
    write_batch(path, schema, &batch)
}

fn write_chain_outputs_parquet(rows: &[EtlOutputRow], path: &Path) -> Result<(), PrivacyEvalError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("block_height", DataType::UInt64, false),
        Field::new("txid", DataType::Utf8, false),
        Field::new("vout", DataType::UInt32, false),
        Field::new("script_kind", DataType::Utf8, false),
        Field::new("address", DataType::Utf8, true),
        Field::new("spk_hex", DataType::Utf8, false),
        Field::new("value_sats", DataType::UInt64, false),
        Field::new("op_return_len", DataType::UInt32, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|r| r.block_height),
            )) as ArrayRef,
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.txid.as_str()),
            )),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.vout))),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.script_kind.as_str()),
            )),
            Arc::new(StringArray::from_iter(
                rows.iter().map(|r| r.address.as_deref()),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| r.spk_hex.as_str()),
            )),
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|r| r.value_sats),
            )),
            Arc::new(UInt32Array::from_iter(rows.iter().map(|r| r.op_return_len))),
        ],
    )?;
    write_batch(path, schema, &batch)
}

fn write_batch(
    path: &Path,
    schema: Arc<Schema>,
    batch: &RecordBatch,
) -> Result<(), PrivacyEvalError> {
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))?;
    writer.write(batch)?;
    writer.close()?;
    Ok(())
}

#[derive(Debug, Deserialize)]
struct RpcBlock {
    hash: String,
    height: u64,
    time: u64,
    size: u32,
    weight: u32,
    #[serde(rename = "nTx")]
    n_tx: Option<u32>,
    tx: Vec<RpcTx>,
}

#[derive(Debug, Deserialize)]
struct RpcTx {
    txid: String,
    version: i32,
    size: u32,
    vsize: u32,
    weight: u32,
    locktime: u32,
    vin: Vec<RpcVin>,
    vout: Vec<RpcVout>,
}

#[derive(Debug, Deserialize)]
struct RpcVin {
    coinbase: Option<String>,
    txid: Option<String>,
    vout: Option<u32>,
    sequence: u32,
    txinwitness: Option<Vec<String>>,
    prevout: Option<RpcPrevout>,
}

#[derive(Debug, Deserialize)]
struct RpcPrevout {
    value: f64,
    #[serde(rename = "scriptPubKey")]
    script_pub_key: RpcScriptPubKey,
}

#[derive(Debug, Deserialize)]
struct RpcVout {
    value: f64,
    n: Option<u32>,
    #[serde(rename = "scriptPubKey")]
    script_pub_key: RpcScriptPubKey,
}

#[derive(Debug, Deserialize)]
struct RpcScriptPubKey {
    hex: String,
    #[serde(rename = "type")]
    kind: Option<String>,
    address: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_sig(prefix_bytes: usize, leaf_height: u8, counter: u8) -> String {
        let shrincs_len = if leaf_height == 0xff {
            5777
        } else {
            548 + usize::from(counter) * 16
        };
        let mut sig = vec![0x11u8; prefix_bytes + shrincs_len + 1];
        sig[prefix_bytes] = leaf_height;
        *sig.last_mut().expect("non-empty") = 0x01; // SIGHASH_ALL
        hex::encode(sig)
    }

    #[test]
    fn decodes_all_five_shrincsnet_block_103_key_types_and_waystone_variants() {
        // 1. Leaf 0xc4 P-521 standalone (66B pk, depth 3 control block = 97B)
        let p521_script = format!("42{}ac", "01".repeat(66));
        let cb3 = format!("c5{}", "aa".repeat(96));
        let w1 = decode_p2mr_witness(&["00".repeat(133), p521_script, cb3.clone()]);
        assert_eq!(w1.leaf_version, Some(0xc4));
        assert_eq!(w1.waystone_key_type, Some(WaystoneKeyType::P521));
        assert_eq!(w1.merkle_depth, Some(3));
        assert_eq!(w1.revealed_p521_pk_hex.as_deref().map(str::len), Some(132));
        assert!(!w1.has_leaf_blinding);

        // 2. Leaf 0xc4 k1+P-521 hybrid (98B pk)
        let k1_p521_script = format!("4c62{}{}ac", "01".repeat(66), "22".repeat(32));
        let w2 = decode_p2mr_witness(&["00".repeat(197), k1_p521_script, cb3]);
        assert_eq!(w2.waystone_key_type, Some(WaystoneKeyType::K1P521));
        assert_eq!(w2.merkle_depth, Some(3));

        // 3. Leaf 0xc2 CHECKSIGMUX flag 0x01 SHRINCS standalone (counter = 0 -> leaf_height = 0xfe)
        let cb2 = format!("c3{}", "bb".repeat(64));
        let shrincs_script = format!("3101{}ac", "33".repeat(48));
        let w3 = decode_p2mr_witness(&[synthetic_sig(0, 0xfe, 0), shrincs_script, cb2.clone()]);
        assert_eq!(w3.leaf_version, Some(0xc2));
        assert_eq!(w3.waystone_key_type, Some(WaystoneKeyType::Shrincs));
        assert_eq!(w3.merkle_depth, Some(2));
        assert_eq!(w3.shrincs_leaf_height, Some(0xfe));
        assert_eq!(w3.shrincs_counter, Some(0));
        assert!(!w3.shrincs_is_stateless);

        // 4. Leaf 0xc2 flag 0x03 P-521 + SHRINCS hybrid (132B P-521 sig offset, counter = 3)
        let p521_shrincs_script = format!("4c7303{}{}ac", "44".repeat(48), "01".repeat(66));
        let w4 =
            decode_p2mr_witness(&[synthetic_sig(132, 251, 3), p521_shrincs_script, cb2.clone()]);
        assert_eq!(w4.waystone_key_type, Some(WaystoneKeyType::P521Shrincs));
        assert_eq!(w4.shrincs_counter, Some(3));
        assert!(!w4.shrincs_is_stateless);

        // 5. Leaf 0xc2 flag 0x07 k1+P-521+SHRINCS triple hybrid with Conduition 16B leaf blinding
        //    and Waystone 131B P-521 Schnorr stateless fallback (offset 195, leaf_height = 0xff)
        let blinded_triple = format!(
            "10{}754c9307{}{}{}ac",
            "99".repeat(16),
            "55".repeat(48),
            "01".repeat(66),
            "22".repeat(32)
        );
        let w5 = decode_p2mr_witness(&[synthetic_sig(195, 0xff, 0), blinded_triple, cb2]);
        assert_eq!(w5.waystone_key_type, Some(WaystoneKeyType::K1P521Shrincs));
        assert!(w5.has_leaf_blinding);
        assert_eq!(w5.shrincs_leaf_height, Some(0xff));
        assert_eq!(w5.shrincs_counter, None);
        assert!(w5.shrincs_is_stateless);
    }

    #[test]
    fn parses_rpc_stream_audits_cross_leaf_reuse_and_exports_parquet() {
        let p521_pk = "01".repeat(66);
        let shrincs_pk = "77".repeat(48);
        let script_p521 = format!("42{p521_pk}ac");
        let script_hybrid = format!("4c7303{shrincs_pk}{p521_pk}ac");
        let sig_p521 = "00".repeat(133);
        let sig_hybrid = synthetic_sig(132, 0xfe, 0);
        let cb_a = format!("c5{}", "aa".repeat(96));
        let cb_b = format!("c3{}", "bb".repeat(64));

        let json = format!(
            r#"{{
              "hash": "0000000000000000000000000000000000000000000000000000000000000103",
              "height": 103,
              "time": 1797478106,
              "size": 1200,
              "weight": 2400,
              "nTx": 2,
              "tx": [
                {{
                  "txid": "tx1",
                  "version": 2, "size": 200, "vsize": 158, "weight": 632, "locktime": 0,
                  "vin": [{{
                    "txid": "prev1", "vout": 0, "sequence": 4294967293,
                    "txinwitness": ["{sig_p521}", "{script_p521}", "{cb_a}"],
                    "prevout": {{ "value": 0.001, "scriptPubKey": {{ "hex": "5220{spk}", "type": "witness_v2_p2mr", "address": "bcrt1ztest" }} }}
                  }}],
                  "vout": [{{ "value": 0.0009, "n": 0, "scriptPubKey": {{ "hex": "0014{pkh}", "type": "witness_v0_keyhash", "address": "bcrt1qout" }} }}]
                }},
                {{
                  "txid": "tx2",
                  "version": 2, "size": 800, "vsize": 300, "weight": 1200, "locktime": 0,
                  "vin": [{{
                    "txid": "prev2", "vout": 0, "sequence": 4294967293,
                    "txinwitness": ["{sig_hybrid}", "{script_hybrid}", "{cb_b}"],
                    "prevout": {{ "value": 0.001, "scriptPubKey": {{ "hex": "5220{spk}", "type": "witness_v2_p2mr", "address": "bcrt1ztest" }} }}
                  }}],
                  "vout": [{{ "value": 0.0009, "n": 0, "scriptPubKey": {{ "hex": "5220{spk}", "type": "witness_v2_p2mr", "address": "bcrt1ztest" }} }}]
                }}
              ]
            }}"#,
            spk = "43".repeat(32),
            pkh = "12".repeat(20),
        );

        let chain = parse_rpc_block_stream(json.as_bytes()).expect("parse");
        assert_eq!(chain.blocks.len(), 1);
        assert_eq!(chain.txs.len(), 2);
        assert_eq!(chain.inputs.len(), 2);

        let audit = audit_parsed_chain(&chain);
        assert_eq!(
            audit.p2mr_spends_by_key_type.get(&WaystoneKeyType::P521),
            Some(&1)
        );
        assert_eq!(
            audit
                .p2mr_spends_by_key_type
                .get(&WaystoneKeyType::P521Shrincs),
            Some(&1)
        );
        assert_eq!(audit.cross_leaf_reused_p521_pubkeys, 1);

        let tmp = std::env::temp_dir().join("pqc_privacy_eval_etl_unit_test");
        let paths = export_chain_to_parquet(&chain, &tmp).expect("parquet");
        for p in [&paths.blocks, &paths.txs, &paths.inputs, &paths.outputs] {
            assert!(p.exists());
            assert!(fs::metadata(p).expect("meta").len() > 0);
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}
