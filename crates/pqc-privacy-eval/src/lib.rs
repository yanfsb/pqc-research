//! Blind-observer privacy & migration evaluator for Bitcoin P2MR + P-521 + SHRINCS wallets,
//! streaming Bitcoin Core v2 `dumptxoutset` / AssumeUTXO reader, and Apache Parquet ETL.
//!
//! Empirically evaluates:
//! - **MIT-DCI PR #4** (`output-type-migration-privacy.md` by `nothingmuch`, with `bc1cindy`'s
//!   BIP-68 `nSequence` aggregation improvement and `oakagent`'s pre-segwit `SIGHASH_SINGLE`
//!   constraint) via exact consensus-clock simulation (`clock_migration`) and type-enforced blind
//!   observers (`blind_eval`).
//! - **Delving Bitcoin `#3338/203` & `#3881`:** P2MR control-block sibling hash clustering
//!   (blinded vs unblinded Layout A), static SHRINCS pubkey reuse, and UXMSS stateful counter
//!   fingerprinting in 2-party PayJoin transactions.
//! - **Delving Bitcoin `#3789` (Waystone), `#3835` (Hashstone), and `#3967` (Waycover):**
//!   100%-population second-spend inference across spend horizons and adoption regimes.
//! - **Delving Bitcoin `#3666`** (`sjors`): on-chain detectability of stateless recovery sweeps
//!   combining `sig[0] == 0xff` (5,777 B) with a 12-byte masked `OP_RETURN`.

pub mod blind_eval;
pub mod clock_migration;
pub mod etl;
pub mod heuristics;
pub mod model;
pub mod parquet_export;
pub mod parquet_reader;
pub mod simulator;
pub mod utxo_snapshot;

use thiserror::Error;

pub use blind_eval::{
    build_layout_a_3881_fixture, has_heterogeneous_bip68_sequences,
    is_recognizable_pr4_aggregation, run_blind_heuristic, score_clustering, BlindClusteringScore,
    BlindHeuristic, ClusteringDecision, GroundTruthLabels, LayoutA3881Fixture, ObservableInput,
    ObservableKeyType, ObservableLedger, ObservableOutput, ObservableSecondSpend, ObservableTx,
};
pub use clock_migration::{
    bip68_relative_blocks, build_bip68_clock_fixture, evaluate_second_spend_grid,
    generate_timed_utxo_population, quantize_height_up, simulate_clock_migration, AdoptionRegime,
    ClockMigrationPolicy, ClockMigrationResult, SecondSpendGridRow, SecondSpendPoolingArm,
    TimedUtxo, BIP68_MAX_RELATIVE_BLOCKS, DEFAULT_PR4_MAX_PAIR_FEE_SATS, FEERATE_BANDS_SAT_VB,
};
pub use etl::{
    audit_parsed_chain, decode_p2mr_witness, export_chain_to_parquet, parse_rpc_block_stream,
    ChainAuditSummary, ChainParquetPaths, DecodedP2mrWitness, EtlBlockRow, EtlInputRow,
    EtlOutputRow, EtlTxRow, ParsedChain,
};
pub use heuristics::{
    evaluate_clustering, evaluate_payjoin_separation, evaluate_recovery_sweep_detection,
    evaluate_waystone_fragmentation, BinaryClassificationMetrics, ClusteringMetrics, HeuristicKind,
    PayJoinSeparationMetrics, WaystoneCohortStats, WaystoneFragmentationReport,
};
pub use model::{ScriptKind, SimInput, SimLedger, SimOutput, SimTx, SimUtxo, WaystoneKeyType};
pub use parquet_export::{export_ledger_to_parquet, ParquetExportPaths};
pub use parquet_reader::{analyze_parquet_chain, load_chain_from_parquet, ParquetChainAnalysis};
pub use simulator::{
    simulate_ecc_spends, simulate_payjoin_counter_leak, simulate_recovery_sweeps,
    simulate_shrincs_emergency, simulate_waystone_ecosystem_fragmentation,
};
pub use utxo_snapshot::{
    compress_amount, decompress_amount, read_utxo_snapshot_file, read_utxo_snapshot_v2,
    SnapshotScriptKind, UtxoAgeBucket, UtxoAgeScriptHistogram, UtxoBucketStats, SNAPSHOT_MAGIC,
    SNAPSHOT_VERSION_V2,
};

/// Errors returned by simulation, migration planning, live block ETL, snapshot parsing, or Parquet I/O.
#[derive(Debug, Error)]
pub enum PrivacyEvalError {
    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON decoding error while parsing Bitcoin Core `getblock <hash> 3` streams.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    /// Apache Arrow error.
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    /// Apache Parquet error.
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    /// Unexpected or missing schema / population / binary format field.
    #[error("Schema or format error: {0}")]
    Schema(String),
}
