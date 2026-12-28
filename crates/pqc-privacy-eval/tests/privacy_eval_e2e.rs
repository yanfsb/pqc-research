//! Integration tests verifying Track B blind-observer migration evaluation, structural PQ
//! privacy scenarios (Layout A blinding, PayJoin counters, recovery sweeps), and Apache Parquet
//! round-trip readback.

use std::fs::File;

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use pqc_privacy_eval::{
    evaluate_clustering, evaluate_payjoin_separation, evaluate_recovery_sweep_detection,
    export_ledger_to_parquet, generate_timed_utxo_population, simulate_clock_migration,
    simulate_ecc_spends, simulate_payjoin_counter_leak, simulate_recovery_sweeps,
    simulate_shrincs_emergency, ClockMigrationPolicy, HeuristicKind, DEFAULT_PR4_MAX_PAIR_FEE_SATS,
};

#[test]
fn scenario1_unblinded_vs_blinded_p2mr_sibling_hash_clustering() {
    let unblinded = simulate_ecc_spends(40, 8, false);
    let blinded = simulate_ecc_spends(40, 8, true);

    let m_unblinded = evaluate_clustering(&unblinded, HeuristicKind::P2mrSiblingHash);
    let m_blinded = evaluate_clustering(&blinded, HeuristicKind::P2mrSiblingHash);

    assert!((m_unblinded.precision - 1.0).abs() < 1e-9);
    assert!((m_unblinded.recall - 1.0).abs() < 1e-9);
    assert!((m_unblinded.ari - 1.0).abs() < 1e-9);

    assert_eq!(m_blinded.recall, 0.0);
    assert_eq!(m_blinded.ari, 0.0);
}

#[test]
fn blind_clock_migration_enforces_population_and_pr4_aware_abstention() {
    let utxos = generate_timed_utxo_population(0x2026_1224, 60, 5, 900_000, 144, 50, 15, 15);
    let r_quant = simulate_clock_migration(
        &utxos,
        ClockMigrationPolicy::LocktimeQuantized,
        8,
        6,
        DEFAULT_PR4_MAX_PAIR_FEE_SATS,
    )
    .expect("quantized");
    let r_bip68 = simulate_clock_migration(
        &utxos,
        ClockMigrationPolicy::Bip68Relative,
        8,
        6,
        DEFAULT_PR4_MAX_PAIR_FEE_SATS,
    )
    .expect("bip68");

    assert_eq!(r_quant.total_inputs, 300);
    assert_eq!(r_bip68.total_inputs, 300);
    assert!(r_quant.max_observed_extra_delay_blocks <= 6);
    assert!(r_bip68.max_observed_extra_delay_blocks <= 6);
    assert_eq!(r_quant.cioh_pr4_aware.fp_pairs, 0);
    assert_eq!(r_bip68.cioh_pr4_aware.fp_pairs, 0);
    assert!(r_quant.cioh_naive.fp_pairs > 0);
    assert!(r_bip68.cioh_naive.fp_pairs > 0);
    assert!(r_bip68.pre_segwit_isolated_inputs > 0);
}

#[test]
fn scenario3_shrincs_emergency_and_payjoin_counter_separation() {
    let static_em = simulate_shrincs_emergency(30, 6, true);
    let fresh_em = simulate_shrincs_emergency(30, 6, false);
    assert!(
        (evaluate_clustering(&static_em, HeuristicKind::ShrincsPubkeyReuse).ari - 1.0).abs() < 1e-9
    );
    assert_eq!(
        evaluate_clustering(&fresh_em, HeuristicKind::ShrincsPubkeyReuse).recall,
        0.0
    );

    let pj_static = simulate_payjoin_counter_leak(200, true, 0xBEEF);
    let pj_fresh = simulate_payjoin_counter_leak(200, false, 0xBEEF);
    let m_static = evaluate_payjoin_separation(&pj_static);
    let m_fresh = evaluate_payjoin_separation(&pj_fresh);

    assert!(m_static.exact_separation_accuracy > 0.85);
    assert!(m_static.precision_when_decisive > 0.95);
    assert!(m_fresh.exact_separation_accuracy < 0.05);
}

#[test]
fn scenario4_recovery_sweep_detection_and_parquet_roundtrip() {
    let ledger = simulate_recovery_sweeps(400, 40, 0xFEED);
    let det = evaluate_recovery_sweep_detection(&ledger);
    assert_eq!(det.tp, 40);
    assert_eq!(det.fp, 0);
    assert_eq!(det.fn_count, 0);

    let out_dir = std::env::temp_dir().join(format!("pqc-parquet-test-{}", std::process::id()));
    let paths = export_ledger_to_parquet(&ledger, &out_dir).expect("export parquet");

    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&paths.inputs).expect("open"))
        .expect("builder")
        .build()
        .expect("reader");
    let total_input_rows: usize = reader.map(|b| b.expect("batch").num_rows()).sum();
    assert_eq!(total_input_rows, 440);

    let _ = std::fs::remove_dir_all(&out_dir);
}
