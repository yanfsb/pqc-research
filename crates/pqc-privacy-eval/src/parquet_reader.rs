//! Apache Parquet reader and BlockSci-style multi-heuristic analyzer over exported chain tables
//! (`blocks.parquet`, `txs.parquet`, `inputs.parquet`, `outputs.parquet`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::Path;

use arrow_array::{
    Array, BooleanArray, Int32Array, RecordBatch, StringArray, UInt32Array, UInt64Array, UInt8Array,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::etl::{
    audit_parsed_chain, ChainAuditSummary, DecodedP2mrWitness, EtlBlockRow, EtlInputRow,
    EtlOutputRow, EtlTxRow, ParsedChain,
};
use crate::model::WaystoneKeyType;
use crate::PrivacyEvalError;

/// Full BlockSci-style analytical report computed directly from Parquet chain tables.
#[derive(Debug, Clone, PartialEq)]
pub struct ParquetChainAnalysis {
    /// Core P2MR/SHRINCS/P-521 privacy & security audit summary (`H2`, `H3`, `H5`, `H7`).
    pub audit: ChainAuditSummary,
    /// Total non-coinbase inputs analyzed by `H1` (CIOH + address-reuse closure).
    pub non_coinbase_inputs: usize,
    /// Number of input clusters under `H1` (multi-input CIOH + shared spent address).
    pub cioh_clusters: usize,
    /// Number of input clusters under combined `H1 + H2 (sibling) + H3 (SHRINCS pk)`.
    pub combined_pq_clusters: usize,
    /// Size (in inputs) of the largest combined cluster.
    pub largest_cluster_inputs: usize,
    /// Shannon entropy (bits) across decoded `WaystoneKeyType` spends (`H6`).
    pub waystone_key_entropy_bits: f64,
    /// Shannon entropy (bits) across `(WaystoneKeyType, merkle_depth)` spends (`H6`).
    pub waystone_key_depth_entropy_bits: f64,
    /// Number of 2-output spendable non-coinbase transactions inspected by `H8`.
    pub two_output_txs_inspected: usize,
    /// `H8a`: 2-output transactions where immediate `script_kind` mismatch identified a unique change output.
    pub h8a_script_mismatch_change_hits: usize,
    /// `H8b`: 2-output P2MR transactions indistinguishable at creation where a 2-hop post-spend
    /// `WaystoneKeyType` match identified a unique change output.
    pub h8b_waystone_two_hop_change_hits: usize,
}

/// Loads a [`ParsedChain`] back from the four Snappy Apache Parquet files written by
/// [`crate::export_chain_to_parquet`].
pub fn load_chain_from_parquet(dir: impl AsRef<Path>) -> Result<ParsedChain, PrivacyEvalError> {
    let dir = dir.as_ref();
    let blocks = read_blocks_parquet(&dir.join("blocks.parquet"))?;
    let txs = read_txs_parquet(&dir.join("txs.parquet"))?;
    let inputs = read_inputs_parquet(&dir.join("inputs.parquet"))?;
    let outputs = read_outputs_parquet(&dir.join("outputs.parquet"))?;
    Ok(ParsedChain {
        blocks,
        txs,
        inputs,
        outputs,
    })
}

/// Runs BlockSci-style columnar clustering (`H1`, `H2`, `H3`), Waystone cohort entropy (`H6`),
/// cross-leaf P-521 key reuse (`H7`), and immediate + 2-hop change-output detection (`H8`)
/// directly over a [`ParsedChain`] (loaded from Parquet or streamed from RPC).
pub fn analyze_parquet_chain(chain: &ParsedChain) -> ParquetChainAnalysis {
    let audit = audit_parsed_chain(chain);

    // Filter non-coinbase inputs for H1/H2/H3 graph clustering.
    let non_cb_inputs: Vec<&EtlInputRow> = chain.inputs.iter().filter(|i| !i.is_coinbase).collect();
    let n = non_cb_inputs.len();
    let mut uf_cioh = UnionFind::new(n);
    let mut uf_combined = UnionFind::new(n);

    // Group non-coinbase input indices by txid (H1 multi-input) and by prev_address (address reuse).
    let mut by_tx: HashMap<&str, usize> = HashMap::new();
    let mut by_addr: HashMap<&str, usize> = HashMap::new();
    let mut by_sib: HashMap<&str, usize> = HashMap::new();
    let mut by_shrincs: HashMap<&str, usize> = HashMap::new();

    for (idx, inp) in non_cb_inputs.iter().enumerate() {
        if let Some(&first) = by_tx.get(inp.txid.as_str()) {
            uf_cioh.union(first, idx);
            uf_combined.union(first, idx);
        } else {
            by_tx.insert(inp.txid.as_str(), idx);
        }

        if let Some(ref addr) = inp.prev_address {
            if let Some(&first) = by_addr.get(addr.as_str()) {
                uf_cioh.union(first, idx);
                uf_combined.union(first, idx);
            } else {
                by_addr.insert(addr.as_str(), idx);
            }
        }

        if let Some(ref sib) = inp.p2mr.sibling_hash_hex {
            if let Some(&first) = by_sib.get(sib.as_str()) {
                uf_combined.union(first, idx);
            } else {
                by_sib.insert(sib.as_str(), idx);
            }
        }

        if let Some(ref pk) = inp.p2mr.revealed_shrincs_pk_hex {
            if let Some(&first) = by_shrincs.get(pk.as_str()) {
                uf_combined.union(first, idx);
            } else {
                by_shrincs.insert(pk.as_str(), idx);
            }
        }
    }

    let mut cioh_sizes: HashMap<usize, usize> = HashMap::new();
    let mut comb_sizes: HashMap<usize, usize> = HashMap::new();
    for i in 0..n {
        *cioh_sizes.entry(uf_cioh.find(i)).or_insert(0) += 1;
        *comb_sizes.entry(uf_combined.find(i)).or_insert(0) += 1;
    }
    let largest_cluster_inputs = comb_sizes.values().copied().max().unwrap_or(0);

    // H6: Shannon entropy across decoded Waystone key types and (key_type, merkle_depth).
    let mut total_ws = 0usize;
    let mut by_kt: BTreeMap<WaystoneKeyType, usize> = BTreeMap::new();
    let mut by_kt_d: BTreeMap<(WaystoneKeyType, u8), usize> = BTreeMap::new();
    for inp in &non_cb_inputs {
        if let Some(kt) = inp.p2mr.waystone_key_type {
            total_ws += 1;
            *by_kt.entry(kt).or_insert(0) += 1;
            *by_kt_d
                .entry((kt, inp.p2mr.merkle_depth.unwrap_or(0)))
                .or_insert(0) += 1;
        }
    }
    let waystone_key_entropy_bits = shannon_entropy_bits(by_kt.values().copied(), total_ws);
    let waystone_key_depth_entropy_bits = shannon_entropy_bits(by_kt_d.values().copied(), total_ws);

    // H8: Build outpoint -> spending input index + per-tx input/output lookup.
    let mut spend_of: HashMap<(&str, u32), &EtlInputRow> = HashMap::new();
    let mut tx_inputs: HashMap<&str, Vec<&EtlInputRow>> = HashMap::new();
    for inp in &non_cb_inputs {
        tx_inputs.entry(inp.txid.as_str()).or_default().push(inp);
        if let (Some(ref ptx), Some(pvout)) = (&inp.prev_txid, inp.prev_vout) {
            spend_of.insert((ptx.as_str(), pvout), inp);
        }
    }

    let mut tx_outputs: HashMap<&str, Vec<&EtlOutputRow>> = HashMap::new();
    for out in &chain.outputs {
        tx_outputs.entry(out.txid.as_str()).or_default().push(out);
    }

    let mut two_output_txs_inspected = 0usize;
    let mut h8a_script_mismatch_change_hits = 0usize;
    let mut h8b_waystone_two_hop_change_hits = 0usize;

    for tx in &chain.txs {
        if tx.is_coinbase {
            continue;
        }
        let Some(outs) = tx_outputs.get(tx.txid.as_str()) else {
            continue;
        };
        let spendable: Vec<&EtlOutputRow> = outs
            .iter()
            .copied()
            .filter(|o| o.script_kind != "op_return")
            .collect();
        if spendable.len() != 2 {
            continue;
        }
        let Some(ins) = tx_inputs.get(tx.txid.as_str()) else {
            continue;
        };
        two_output_txs_inspected += 1;

        // H8a: uniform input script_kind matches exactly one of the two outputs.
        let uniform_in_kind = ins
            .first()
            .and_then(|i| i.prev_script_kind.as_deref())
            .filter(|&k| ins.iter().all(|i| i.prev_script_kind.as_deref() == Some(k)));
        if let Some(in_kind) = uniform_in_kind {
            let m0 = spendable[0].script_kind == in_kind;
            let m1 = spendable[1].script_kind == in_kind;
            if m0 ^ m1 {
                h8a_script_mismatch_change_hits += 1;
                continue;
            }
        }

        // H8b: both outputs are p2mr (indistinguishable at creation), input revealed a uniform
        // WaystoneKeyType, and later spends of both outputs reveal matching key type on exactly one.
        if spendable[0].script_kind == "p2mr" && spendable[1].script_kind == "p2mr" {
            let uniform_in_ws = ins
                .first()
                .and_then(|i| i.p2mr.waystone_key_type)
                .filter(|&k| ins.iter().all(|i| i.p2mr.waystone_key_type == Some(k)));
            if let Some(in_ws) = uniform_in_ws {
                let s0 = spend_of
                    .get(&(tx.txid.as_str(), spendable[0].vout))
                    .and_then(|s| s.p2mr.waystone_key_type);
                let s1 = spend_of
                    .get(&(tx.txid.as_str(), spendable[1].vout))
                    .and_then(|s| s.p2mr.waystone_key_type);
                if let (Some(k0), Some(k1)) = (s0, s1) {
                    if (k0 == in_ws) ^ (k1 == in_ws) {
                        h8b_waystone_two_hop_change_hits += 1;
                    }
                }
            }
        }
    }

    ParquetChainAnalysis {
        audit,
        non_coinbase_inputs: n,
        cioh_clusters: cioh_sizes.len(),
        combined_pq_clusters: comb_sizes.len(),
        largest_cluster_inputs,
        waystone_key_entropy_bits,
        waystone_key_depth_entropy_bits,
        two_output_txs_inspected,
        h8a_script_mismatch_change_hits,
        h8b_waystone_two_hop_change_hits,
    }
}

fn shannon_entropy_bits<I: IntoIterator<Item = usize>>(counts: I, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let mut h = 0.0;
    for c in counts {
        if c > 0 {
            let p = (c as f64) / (total as f64);
            h -= p * p.log2();
        }
    }
    h
}

fn parse_waystone_key_type(s: &str) -> Option<WaystoneKeyType> {
    match s {
        "p521" => Some(WaystoneKeyType::P521),
        "shrincs" => Some(WaystoneKeyType::Shrincs),
        "p521+shrincs" => Some(WaystoneKeyType::P521Shrincs),
        "k1+p521" => Some(WaystoneKeyType::K1P521),
        "k1+shrincs" => Some(WaystoneKeyType::K1Shrincs),
        "k1+p521+shrincs" => Some(WaystoneKeyType::K1P521Shrincs),
        _ => None,
    }
}

fn read_batches(path: &Path) -> Result<Vec<RecordBatch>, PrivacyEvalError> {
    let file = File::open(path)?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
    let mut batches = Vec::new();
    for batch in reader {
        batches.push(batch?);
    }
    Ok(batches)
}

fn col_u64<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a UInt64Array, PrivacyEvalError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<UInt64Array>())
        .ok_or_else(|| PrivacyEvalError::Schema(format!("missing/invalid UInt64 column `{name}`")))
}

fn col_u32<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a UInt32Array, PrivacyEvalError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        .ok_or_else(|| PrivacyEvalError::Schema(format!("missing/invalid UInt32 column `{name}`")))
}

fn col_i32<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Int32Array, PrivacyEvalError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
        .ok_or_else(|| PrivacyEvalError::Schema(format!("missing/invalid Int32 column `{name}`")))
}

fn col_u8<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a UInt8Array, PrivacyEvalError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<UInt8Array>())
        .ok_or_else(|| PrivacyEvalError::Schema(format!("missing/invalid UInt8 column `{name}`")))
}

fn col_bool<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a BooleanArray, PrivacyEvalError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<BooleanArray>())
        .ok_or_else(|| PrivacyEvalError::Schema(format!("missing/invalid Boolean column `{name}`")))
}

fn col_str<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray, PrivacyEvalError> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| PrivacyEvalError::Schema(format!("missing/invalid Utf8 column `{name}`")))
}

fn opt_str(arr: &StringArray, row: usize) -> Option<String> {
    if arr.is_null(row) {
        None
    } else {
        Some(arr.value(row).to_string())
    }
}

fn opt_u32(arr: &UInt32Array, row: usize) -> Option<u32> {
    if arr.is_null(row) {
        None
    } else {
        Some(arr.value(row))
    }
}

fn opt_u64(arr: &UInt64Array, row: usize) -> Option<u64> {
    if arr.is_null(row) {
        None
    } else {
        Some(arr.value(row))
    }
}

fn opt_u8(arr: &UInt8Array, row: usize) -> Option<u8> {
    if arr.is_null(row) {
        None
    } else {
        Some(arr.value(row))
    }
}

fn read_blocks_parquet(path: &Path) -> Result<Vec<EtlBlockRow>, PrivacyEvalError> {
    let mut rows = Vec::new();
    for batch in read_batches(path)? {
        let height = col_u64(&batch, "height")?;
        let hash = col_str(&batch, "block_hash")?;
        let time = col_u64(&batch, "time")?;
        let size = col_u32(&batch, "size")?;
        let weight = col_u32(&batch, "weight")?;
        let tx_count = col_u32(&batch, "tx_count")?;
        for i in 0..batch.num_rows() {
            rows.push(EtlBlockRow {
                height: height.value(i),
                block_hash: hash.value(i).to_string(),
                time: time.value(i),
                size: size.value(i),
                weight: weight.value(i),
                tx_count: tx_count.value(i),
            });
        }
    }
    Ok(rows)
}

fn read_txs_parquet(path: &Path) -> Result<Vec<EtlTxRow>, PrivacyEvalError> {
    let mut rows = Vec::new();
    for batch in read_batches(path)? {
        let bh = col_u64(&batch, "block_height")?;
        let txid = col_str(&batch, "txid")?;
        let version = col_i32(&batch, "version")?;
        let size = col_u32(&batch, "size")?;
        let vsize = col_u32(&batch, "vsize")?;
        let weight = col_u32(&batch, "weight")?;
        let locktime = col_u32(&batch, "locktime")?;
        let is_cb = col_bool(&batch, "is_coinbase")?;
        let in_cnt = col_u32(&batch, "input_count")?;
        let out_cnt = col_u32(&batch, "output_count")?;
        for i in 0..batch.num_rows() {
            rows.push(EtlTxRow {
                block_height: bh.value(i),
                txid: txid.value(i).to_string(),
                version: version.value(i),
                size: size.value(i),
                vsize: vsize.value(i),
                weight: weight.value(i),
                locktime: locktime.value(i),
                is_coinbase: is_cb.value(i),
                input_count: in_cnt.value(i),
                output_count: out_cnt.value(i),
            });
        }
    }
    Ok(rows)
}

fn read_inputs_parquet(path: &Path) -> Result<Vec<EtlInputRow>, PrivacyEvalError> {
    let mut rows = Vec::new();
    for batch in read_batches(path)? {
        let bh = col_u64(&batch, "block_height")?;
        let txid = col_str(&batch, "txid")?;
        let vin = col_u32(&batch, "vin")?;
        let is_cb = col_bool(&batch, "is_coinbase")?;
        let prev_txid = col_str(&batch, "prev_txid")?;
        let prev_vout = col_u32(&batch, "prev_vout")?;
        let prev_kind = col_str(&batch, "prev_script_kind")?;
        let prev_addr = col_str(&batch, "prev_address")?;
        let prev_val = col_u64(&batch, "prev_value_sats")?;
        let seq = col_u32(&batch, "sequence")?;
        let wit_b = col_u32(&batch, "witness_bytes")?;
        let leaf_v = col_u8(&batch, "leaf_version")?;
        let ws_kt = col_str(&batch, "waystone_key_type")?;
        let depth = col_u8(&batch, "p2mr_merkle_depth")?;
        let blinded = col_bool(&batch, "has_leaf_blinding")?;
        let sib = col_str(&batch, "control_block_sibling_hash")?;
        let spk = col_str(&batch, "revealed_shrincs_pk")?;
        let p521 = col_str(&batch, "revealed_p521_pk")?;
        let lh = col_u8(&batch, "shrincs_leaf_height")?;
        let ctr = col_u8(&batch, "shrincs_counter")?;
        let sl = col_bool(&batch, "shrincs_is_stateless")?;

        for i in 0..batch.num_rows() {
            rows.push(EtlInputRow {
                block_height: bh.value(i),
                txid: txid.value(i).to_string(),
                vin: vin.value(i),
                is_coinbase: is_cb.value(i),
                prev_txid: opt_str(prev_txid, i),
                prev_vout: opt_u32(prev_vout, i),
                prev_script_kind: opt_str(prev_kind, i),
                prev_address: opt_str(prev_addr, i),
                prev_spk_hex: None,
                prev_value_sats: opt_u64(prev_val, i),
                sequence: seq.value(i),
                witness_bytes: wit_b.value(i),
                p2mr: DecodedP2mrWitness {
                    leaf_version: opt_u8(leaf_v, i),
                    waystone_key_type: opt_str(ws_kt, i)
                        .as_deref()
                        .and_then(parse_waystone_key_type),
                    merkle_depth: opt_u8(depth, i),
                    has_leaf_blinding: blinded.value(i),
                    sibling_hash_hex: opt_str(sib, i),
                    revealed_shrincs_pk_hex: opt_str(spk, i),
                    revealed_p521_pk_hex: opt_str(p521, i),
                    shrincs_leaf_height: opt_u8(lh, i),
                    shrincs_counter: opt_u8(ctr, i),
                    shrincs_is_stateless: sl.value(i),
                },
            });
        }
    }
    Ok(rows)
}

fn read_outputs_parquet(path: &Path) -> Result<Vec<EtlOutputRow>, PrivacyEvalError> {
    let mut rows = Vec::new();
    for batch in read_batches(path)? {
        let bh = col_u64(&batch, "block_height")?;
        let txid = col_str(&batch, "txid")?;
        let vout = col_u32(&batch, "vout")?;
        let kind = col_str(&batch, "script_kind")?;
        let addr = col_str(&batch, "address")?;
        let spk = col_str(&batch, "spk_hex")?;
        let val = col_u64(&batch, "value_sats")?;
        let opret = col_u32(&batch, "op_return_len")?;
        for i in 0..batch.num_rows() {
            rows.push(EtlOutputRow {
                block_height: bh.value(i),
                txid: txid.value(i).to_string(),
                vout: vout.value(i),
                script_kind: kind.value(i).to_string(),
                address: opt_str(addr, i),
                spk_hex: spk.value(i).to_string(),
                value_sats: val.value(i),
                op_return_len: opt_u32(opret, i),
            });
        }
    }
    Ok(rows)
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::etl::export_chain_to_parquet;

    #[test]
    fn parquet_roundtrip_and_h8_two_hop_change_detection() {
        let chain = ParsedChain {
            blocks: vec![EtlBlockRow {
                height: 200,
                block_hash: "00".repeat(32),
                time: 1_797_500_000,
                size: 1000,
                weight: 2500,
                tx_count: 3,
            }],
            txs: vec![
                // tx_spend: P2MR(P521) -> [P2MR(change: P521), P2MR(payee: K1P521)]
                EtlTxRow {
                    block_height: 200,
                    txid: "tx_pay".into(),
                    version: 2,
                    size: 220,
                    vsize: 170,
                    weight: 680,
                    locktime: 0,
                    is_coinbase: false,
                    input_count: 1,
                    output_count: 2,
                },
                EtlTxRow {
                    block_height: 200,
                    txid: "tx_hop2_change".into(),
                    version: 2,
                    size: 200,
                    vsize: 158,
                    weight: 632,
                    locktime: 0,
                    is_coinbase: false,
                    input_count: 1,
                    output_count: 1,
                },
                EtlTxRow {
                    block_height: 200,
                    txid: "tx_hop2_payee".into(),
                    version: 2,
                    size: 240,
                    vsize: 183,
                    weight: 729,
                    locktime: 0,
                    is_coinbase: false,
                    input_count: 1,
                    output_count: 1,
                },
            ],
            inputs: vec![
                EtlInputRow {
                    block_height: 200,
                    txid: "tx_pay".into(),
                    vin: 0,
                    is_coinbase: false,
                    prev_txid: Some("funding".into()),
                    prev_vout: Some(0),
                    prev_script_kind: Some("p2mr".into()),
                    prev_address: Some("bcrt1z_in".into()),
                    prev_spk_hex: None,
                    prev_value_sats: Some(100_000),
                    sequence: 0xffff_fffe,
                    witness_bytes: 298,
                    p2mr: DecodedP2mrWitness {
                        leaf_version: Some(0xc4),
                        waystone_key_type: Some(WaystoneKeyType::P521),
                        merkle_depth: Some(1),
                        ..Default::default()
                    },
                },
                EtlInputRow {
                    block_height: 200,
                    txid: "tx_hop2_change".into(),
                    vin: 0,
                    is_coinbase: false,
                    prev_txid: Some("tx_pay".into()),
                    prev_vout: Some(0),
                    prev_script_kind: Some("p2mr".into()),
                    prev_address: Some("bcrt1z_chg".into()),
                    prev_spk_hex: None,
                    prev_value_sats: Some(40_000),
                    sequence: 0xffff_fffe,
                    witness_bytes: 298,
                    p2mr: DecodedP2mrWitness {
                        leaf_version: Some(0xc4),
                        waystone_key_type: Some(WaystoneKeyType::P521),
                        merkle_depth: Some(1),
                        ..Default::default()
                    },
                },
                EtlInputRow {
                    block_height: 200,
                    txid: "tx_hop2_payee".into(),
                    vin: 0,
                    is_coinbase: false,
                    prev_txid: Some("tx_pay".into()),
                    prev_vout: Some(1),
                    prev_script_kind: Some("p2mr".into()),
                    prev_address: Some("bcrt1z_payee".into()),
                    prev_spk_hex: None,
                    prev_value_sats: Some(59_000),
                    sequence: 0xffff_fffe,
                    witness_bytes: 395,
                    p2mr: DecodedP2mrWitness {
                        leaf_version: Some(0xc4),
                        waystone_key_type: Some(WaystoneKeyType::K1P521),
                        merkle_depth: Some(1),
                        ..Default::default()
                    },
                },
            ],
            outputs: vec![
                EtlOutputRow {
                    block_height: 200,
                    txid: "tx_pay".into(),
                    vout: 0,
                    script_kind: "p2mr".into(),
                    address: Some("bcrt1z_chg".into()),
                    spk_hex: format!("5220{}", "11".repeat(32)),
                    value_sats: 40_000,
                    op_return_len: None,
                },
                EtlOutputRow {
                    block_height: 200,
                    txid: "tx_pay".into(),
                    vout: 1,
                    script_kind: "p2mr".into(),
                    address: Some("bcrt1z_payee".into()),
                    spk_hex: format!("5220{}", "22".repeat(32)),
                    value_sats: 59_000,
                    op_return_len: None,
                },
            ],
        };

        let tmp = std::env::temp_dir().join("pqc_privacy_eval_parquet_reader_test");
        export_chain_to_parquet(&chain, &tmp).expect("export");
        let loaded = load_chain_from_parquet(&tmp).expect("load");
        let _ = std::fs::remove_dir_all(&tmp);

        assert_eq!(loaded.blocks, chain.blocks);
        assert_eq!(loaded.txs, chain.txs);
        assert_eq!(loaded.inputs, chain.inputs);
        assert_eq!(loaded.outputs, chain.outputs);

        let report = analyze_parquet_chain(&loaded);
        assert_eq!(report.two_output_txs_inspected, 1);
        assert_eq!(report.h8a_script_mismatch_change_hits, 0);
        assert_eq!(report.h8b_waystone_two_hop_change_hits, 1);
        assert!(report.waystone_key_entropy_bits > 0.9);
    }
}
