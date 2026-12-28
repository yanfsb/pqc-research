//! Apache Parquet columnar exporter for simulated P2MR/SHRINCS ledgers (foundation for a Rust
//! BlockSci ETL pipeline).

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, RecordBatch, StringArray, UInt32Array,
    UInt64Array, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use crate::model::SimLedger;
use crate::PrivacyEvalError;

/// File paths written by [`export_ledger_to_parquet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParquetExportPaths {
    /// Transactions table (`txs.parquet`).
    pub txs: PathBuf,
    /// Inputs + parsed P2MR/SHRINCS witness features table (`inputs.parquet`).
    pub inputs: PathBuf,
    /// Outputs table (`outputs.parquet`).
    pub outputs: PathBuf,
}

/// Exports `ledger` into three strongly typed Apache Parquet files (`txs.parquet`, `inputs.parquet`,
/// `outputs.parquet`) under `dir` using Snappy compression.
pub fn export_ledger_to_parquet(
    ledger: &SimLedger,
    dir: impl AsRef<Path>,
) -> Result<ParquetExportPaths, PrivacyEvalError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;

    let txs_path = dir.join("txs.parquet");
    let inputs_path = dir.join("inputs.parquet");
    let outputs_path = dir.join("outputs.parquet");

    write_txs_parquet(ledger, &txs_path)?;
    write_inputs_parquet(ledger, &inputs_path)?;
    write_outputs_parquet(ledger, &outputs_path)?;

    Ok(ParquetExportPaths {
        txs: txs_path,
        inputs: inputs_path,
        outputs: outputs_path,
    })
}

fn write_txs_parquet(ledger: &SimLedger, path: &Path) -> Result<(), PrivacyEvalError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("tx_id", DataType::UInt64, false),
        Field::new("version", DataType::Int32, false),
        Field::new("locktime", DataType::UInt32, false),
        Field::new("feerate_sat_vb", DataType::Float64, false),
        Field::new("vbytes", DataType::UInt32, false),
        Field::new("input_count", DataType::UInt32, false),
        Field::new("output_count", DataType::UInt32, false),
    ]));

    let tx_ids = UInt64Array::from_iter_values(ledger.txs.iter().map(|t| t.tx_id));
    let versions = Int32Array::from_iter_values(ledger.txs.iter().map(|t| t.version));
    let locktimes = UInt32Array::from_iter_values(ledger.txs.iter().map(|t| t.locktime));
    let feerates = Float64Array::from_iter_values(ledger.txs.iter().map(|t| t.feerate_sat_vb));
    let vbytes = UInt32Array::from_iter_values(ledger.txs.iter().map(|t| t.vbytes as u32));
    let in_cnt = UInt32Array::from_iter_values(ledger.txs.iter().map(|t| t.inputs.len() as u32));
    let out_cnt = UInt32Array::from_iter_values(ledger.txs.iter().map(|t| t.outputs.len() as u32));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(tx_ids) as ArrayRef,
            Arc::new(versions),
            Arc::new(locktimes),
            Arc::new(feerates),
            Arc::new(vbytes),
            Arc::new(in_cnt),
            Arc::new(out_cnt),
        ],
    )?;

    write_single_batch(path, schema, &batch)
}

fn write_inputs_parquet(ledger: &SimLedger, path: &Path) -> Result<(), PrivacyEvalError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("tx_id", DataType::UInt64, false),
        Field::new("vin", DataType::UInt32, false),
        Field::new("prev_outpoint_id", DataType::UInt64, false),
        Field::new("ground_truth_wallet_id", DataType::UInt32, false),
        Field::new("prev_spk_id", DataType::UInt64, false),
        Field::new("prev_script_kind", DataType::Utf8, false),
        Field::new("leaf_version", DataType::UInt8, true),
        Field::new("waystone_key_type", DataType::Utf8, true),
        Field::new("p2mr_merkle_depth", DataType::UInt8, true),
        Field::new("control_block_sibling_hash", DataType::Utf8, true),
        Field::new("revealed_shrincs_pk", DataType::Utf8, true),
        Field::new("shrincs_leaf_height", DataType::UInt8, true),
        Field::new("shrincs_counter", DataType::UInt8, true),
        Field::new("shrincs_is_stateless", DataType::Boolean, false),
        Field::new("witness_bytes", DataType::UInt32, false),
        Field::new("sequence", DataType::UInt32, false),
    ]));

    let mut tx_ids = Vec::new();
    let mut vins = Vec::new();
    let mut prev_ops = Vec::new();
    let mut wallets = Vec::new();
    let mut spks = Vec::new();
    let mut kinds = Vec::new();
    let mut leaf_vers: Vec<Option<u8>> = Vec::new();
    let mut key_types: Vec<Option<&'static str>> = Vec::new();
    let mut merkle_depths: Vec<Option<u8>> = Vec::new();
    let mut siblings: Vec<Option<String>> = Vec::new();
    let mut shrincs_pks: Vec<Option<String>> = Vec::new();
    let mut leaf_heights: Vec<Option<u8>> = Vec::new();
    let mut counters: Vec<Option<u8>> = Vec::new();
    let mut stateless = Vec::new();
    let mut wit_bytes = Vec::new();
    let mut seqs = Vec::new();

    for tx in &ledger.txs {
        for (vin, inp) in tx.inputs.iter().enumerate() {
            tx_ids.push(tx.tx_id);
            vins.push(vin as u32);
            prev_ops.push(inp.prev_outpoint_id);
            wallets.push(inp.prev_wallet_id);
            spks.push(inp.prev_spk_id);
            kinds.push(inp.prev_script_kind.as_str());
            leaf_vers.push(inp.leaf_version);
            key_types.push(inp.waystone_key_type.map(|k| k.as_str()));
            merkle_depths.push(inp.p2mr_merkle_depth);
            siblings.push(inp.control_block_sibling_hash.map(hex::encode));
            shrincs_pks.push(inp.revealed_shrincs_pk.map(hex::encode));
            leaf_heights.push(inp.shrincs_leaf_height);
            counters.push(inp.shrincs_counter);
            stateless.push(inp.shrincs_is_stateless);
            wit_bytes.push(inp.witness_bytes as u32);
            seqs.push(inp.sequence);
        }
    }

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(UInt64Array::from(tx_ids)) as ArrayRef,
            Arc::new(UInt32Array::from(vins)),
            Arc::new(UInt64Array::from(prev_ops)),
            Arc::new(UInt32Array::from(wallets)),
            Arc::new(UInt64Array::from(spks)),
            Arc::new(StringArray::from(kinds)),
            Arc::new(UInt8Array::from(leaf_vers)),
            Arc::new(StringArray::from(key_types)),
            Arc::new(UInt8Array::from(merkle_depths)),
            Arc::new(StringArray::from(siblings)),
            Arc::new(StringArray::from(shrincs_pks)),
            Arc::new(UInt8Array::from(leaf_heights)),
            Arc::new(UInt8Array::from(counters)),
            Arc::new(BooleanArray::from(stateless)),
            Arc::new(UInt32Array::from(wit_bytes)),
            Arc::new(UInt32Array::from(seqs)),
        ],
    )?;

    write_single_batch(path, schema, &batch)
}

fn write_outputs_parquet(ledger: &SimLedger, path: &Path) -> Result<(), PrivacyEvalError> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("tx_id", DataType::UInt64, false),
        Field::new("vout", DataType::UInt32, false),
        Field::new("outpoint_id", DataType::UInt64, false),
        Field::new("ground_truth_wallet_id", DataType::UInt32, true),
        Field::new("spk_id", DataType::UInt64, false),
        Field::new("script_kind", DataType::Utf8, false),
        Field::new("value_sats", DataType::UInt64, false),
        Field::new("op_return_len", DataType::UInt32, true),
    ]));

    let mut tx_ids = Vec::new();
    let mut vouts = Vec::new();
    let mut ops = Vec::new();
    let mut wallets: Vec<Option<u32>> = Vec::new();
    let mut spks = Vec::new();
    let mut kinds = Vec::new();
    let mut vals = Vec::new();
    let mut opret_lens: Vec<Option<u32>> = Vec::new();

    for tx in &ledger.txs {
        for (vout, out) in tx.outputs.iter().enumerate() {
            tx_ids.push(tx.tx_id);
            vouts.push(vout as u32);
            ops.push(out.outpoint_id);
            wallets.push(out.wallet_id);
            spks.push(out.spk_id);
            kinds.push(out.script_kind.as_str());
            vals.push(out.value_sats);
            opret_lens.push(out.op_return_len.map(|l| l as u32));
        }
    }

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(UInt64Array::from(tx_ids)) as ArrayRef,
            Arc::new(UInt32Array::from(vouts)),
            Arc::new(UInt64Array::from(ops)),
            Arc::new(UInt32Array::from(wallets)),
            Arc::new(UInt64Array::from(spks)),
            Arc::new(StringArray::from(kinds)),
            Arc::new(UInt64Array::from(vals)),
            Arc::new(UInt32Array::from(opret_lens)),
        ],
    )?;

    write_single_batch(path, schema, &batch)
}

fn write_single_batch(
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
