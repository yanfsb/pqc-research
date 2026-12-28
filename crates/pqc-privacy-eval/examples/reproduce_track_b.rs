//! Reproducible Track B privacy evaluation CLI.
//!
//! Generates deterministic, blind-observer artifacts with explicit provenance tagging:
//! - `manifest.json`: parameter provenance (`consensus_rule` vs `sensitivity_hypothesis`)
//! - `hand_fixtures.md`: hand-verifiable walkthroughs for Fixture 1 (`Layout A × #3881`) & Fixture 2 (`BIP-68 clock`)
//! - `clock_migration.csv`: paired `old_utxo_pct × max_extra_delay × 4 policies` sweep
//! - `second_spend_grid.csv`: 100%-population `4 regimes × 2 pooling arms × 4 spend horizons` grid
//! - `utxo_snapshot_histogram.csv`: optional pinned `dumptxoutset` v2 `age × script` histogram
//! - `report.md`: concise human-readable audit summary
//!
//! Usage:
//!   cargo run --release -p pqc-privacy-eval --example reproduce_track_b -- --out results/track-b
//!   cargo run --release -p pqc-privacy-eval --example reproduce_track_b -- \
//!       --out results/track-b --utxo-snapshot /path/to/utxo.dat

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use pqc_privacy_eval::{
    bip68_relative_blocks, build_bip68_clock_fixture, build_layout_a_3881_fixture,
    evaluate_second_spend_grid, generate_timed_utxo_population, read_utxo_snapshot_file,
    run_blind_heuristic, score_clustering, simulate_clock_migration, AdoptionRegime,
    BlindHeuristic, ClockMigrationPolicy, SecondSpendPoolingArm, SnapshotScriptKind, UtxoAgeBucket,
    UtxoAgeScriptHistogram, BIP68_MAX_RELATIVE_BLOCKS, DEFAULT_PR4_MAX_PAIR_FEE_SATS,
    FEERATE_BANDS_SAT_VB,
};
use serde::Serialize;

const DEFAULT_SEED: u64 = 0x2026_1224;
const TIP_HEIGHT: u32 = 900_000;
const CLOCK_WALLETS: u32 = 100;
const CLOCK_UTXOS_PER_WALLET: usize = 5;
const CLOCK_STAGGER_WINDOW: u32 = 144;
const CLOCK_PRE_SEGWIT_PCT: u32 = 15;
const CLOCK_REUSED_SPK_PCT: u32 = 15;
const MAX_AGG_BATCH: usize = 8;
const OLD_UTXO_PCTS: [u32; 4] = [10, 30, 50, 70];
const MAX_EXTRA_DELAYS: [u32; 3] = [0, 6, 18];

const SECOND_SPEND_WALLETS: u32 = 60;
const SECOND_SPEND_UTXOS_PER_WALLET: usize = 5;

#[derive(Serialize)]
struct ProvenanceEntry {
    name: &'static str,
    value: String,
    kind: &'static str,
    evidence: &'static str,
}

#[derive(Serialize)]
struct SnapshotManifestSummary {
    status: &'static str,
    path: Option<String>,
    network: Option<String>,
    base_blockhash_hex: Option<String>,
    snapshot_height: Option<u32>,
    total_coins: Option<u64>,
    total_sats: Option<u64>,
    old_utxo_count_share_pct: Option<f64>,
    old_btc_balance_share_pct: Option<f64>,
}

#[derive(Serialize)]
struct TrackBManifest {
    pipeline: &'static str,
    methodology: &'static str,
    seed_hex: String,
    coin_selection_status: &'static str,
    blind_observer_guarantee: &'static str,
    population_accounting_guarantee: &'static str,
    parameters: Vec<ProvenanceEntry>,
    utxo_snapshot: SnapshotManifestSummary,
}

struct CliConfig {
    out_dir: PathBuf,
    seed: u64,
    utxo_snapshot: Option<PathBuf>,
    snapshot_height: Option<u32>,
}

fn parse_args() -> Result<CliConfig, String> {
    let mut out_dir = PathBuf::from("results/track-b");
    let mut seed = DEFAULT_SEED;
    let mut utxo_snapshot = None;
    let mut snapshot_height = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                let v = args.next().ok_or("--out requires a directory path")?;
                out_dir = PathBuf::from(v);
            }
            "--seed" => {
                let v = args.next().ok_or("--seed requires an integer")?;
                seed = if let Some(hex_str) = v.strip_prefix("0x") {
                    u64::from_str_radix(hex_str, 16)
                        .map_err(|e| format!("invalid hex --seed: {e}"))?
                } else {
                    v.parse::<u64>()
                        .map_err(|e| format!("invalid --seed: {e}"))?
                };
            }
            "--utxo-snapshot" => {
                let v = args.next().ok_or("--utxo-snapshot requires a file path")?;
                utxo_snapshot = Some(PathBuf::from(v));
            }
            "--snapshot-height" => {
                let v = args.next().ok_or("--snapshot-height requires a u32")?;
                snapshot_height = Some(
                    v.parse::<u32>()
                        .map_err(|e| format!("invalid --snapshot-height: {e}"))?,
                );
            }
            "--help" | "-h" => {
                return Err(
                    "Usage: reproduce_track_b [--out DIR] [--seed HEX|DEC] [--utxo-snapshot FILE] [--snapshot-height H]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(CliConfig {
        out_dir,
        seed,
        utxo_snapshot,
        snapshot_height,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    fs::create_dir_all(&cfg.out_dir)?;

    // Optional Bitcoin Core v2 UTXO snapshot histogram.
    let snapshot_hist: Option<(String, UtxoAgeScriptHistogram)> =
        if let Some(ref snap_path) = cfg.utxo_snapshot {
            let hist = read_utxo_snapshot_file(snap_path, cfg.snapshot_height)?;
            write_snapshot_csv(&cfg.out_dir.join("utxo_snapshot_histogram.csv"), &hist)?;
            Some((snap_path.display().to_string(), hist))
        } else {
            None
        };

    // 1. Hand-verifiable fixtures (Fixture 1 & Fixture 2).
    let hand_md = render_hand_fixtures()?;
    fs::write(cfg.out_dir.join("hand_fixtures.md"), &hand_md)?;

    // 2. Clock migration sensitivity sweep (paired population per old_utxo_pct).
    let mut clock_csv = String::from(
        "old_utxo_pct,max_extra_delay,policy,total_inputs,tx_count,total_vbytes,multi_input_tx_count,inputs_in_multi_input_txs,bip68_eligible_inputs,bip68_fallback_inputs,pre_segwit_isolated_inputs,reused_spk_isolated_inputs,mean_extra_delay_blocks,max_observed_extra_delay_blocks,h1_naive_precision,h1_naive_recall,h1_naive_fp_pairs,h1_naive_ari,h1_pr4_aware_precision,h1_pr4_aware_recall,h1_pr4_aware_fp_pairs,h1_pr4_aware_ari,h1_pr4_aware_tx_coverage,h1_pr4_aware_input_coverage,h1_pr4_seq_fp_pairs,h1_pr4_seq_tx_coverage\n",
    );
    let mut clock_summary_rows = Vec::new();

    for (o_idx, &old_pct) in OLD_UTXO_PCTS.iter().enumerate() {
        let pop_seed = cfg
            .seed
            .wrapping_add((o_idx as u64 + 1).wrapping_mul(0x1000_0001));
        let utxos = generate_timed_utxo_population(
            pop_seed,
            CLOCK_WALLETS,
            CLOCK_UTXOS_PER_WALLET,
            TIP_HEIGHT,
            CLOCK_STAGGER_WINDOW,
            old_pct,
            CLOCK_PRE_SEGWIT_PCT,
            CLOCK_REUSED_SPK_PCT,
        );

        for &max_delay in &MAX_EXTRA_DELAYS {
            for &policy in &ClockMigrationPolicy::ALL {
                let res = simulate_clock_migration(
                    &utxos,
                    policy,
                    MAX_AGG_BATCH,
                    max_delay,
                    DEFAULT_PR4_MAX_PAIR_FEE_SATS,
                )?;
                let _ = writeln!(
                    clock_csv,
                    "{},{},{},{},{},{},{},{},{},{},{},{},{:.4},{},{:.6},{:.6},{},{:.6},{:.6},{:.6},{},{:.6},{:.6},{:.6},{},{:.6}",
                    old_pct,
                    max_delay,
                    policy.label(),
                    res.total_inputs,
                    res.tx_count,
                    res.total_vbytes,
                    res.multi_input_tx_count,
                    res.inputs_in_multi_input_txs,
                    res.bip68_eligible_inputs,
                    res.bip68_fallback_inputs,
                    res.pre_segwit_isolated_inputs,
                    res.reused_spk_isolated_inputs,
                    res.mean_extra_delay_blocks,
                    res.max_observed_extra_delay_blocks,
                    res.cioh_naive.precision,
                    res.cioh_naive.recall,
                    res.cioh_naive.fp_pairs,
                    res.cioh_naive.ari,
                    res.cioh_pr4_aware.precision,
                    res.cioh_pr4_aware.recall,
                    res.cioh_pr4_aware.fp_pairs,
                    res.cioh_pr4_aware.ari,
                    res.cioh_pr4_aware.tx_coverage,
                    res.cioh_pr4_aware.input_coverage,
                    res.cioh_pr4_aware_seq.fp_pairs,
                    res.cioh_pr4_aware_seq.tx_coverage,
                );
                if max_delay == 6 && (old_pct == 10 || old_pct == 50 || old_pct == 70) {
                    clock_summary_rows.push((old_pct, max_delay, res));
                }
            }
        }
    }
    fs::write(cfg.out_dir.join("clock_migration.csv"), &clock_csv)?;

    // 3. 100%-population second-spend grid (4 adoption regimes × 2 arms × 4 horizons).
    let second_rows = evaluate_second_spend_grid(
        cfg.seed ^ 0x5EED_0002,
        SECOND_SPEND_WALLETS,
        SECOND_SPEND_UTXOS_PER_WALLET,
        MAX_AGG_BATCH,
    )?;
    let mut second_csv = String::from(
        "regime,pooling_arm,spend_horizon_pct,total_inputs,tx_count,single_input_tx_inputs,single_wallet_multi_input_tx_inputs,observed_spent_outputs,h1_naive_precision,h1_naive_recall,h1_naive_fp_pairs,h1_naive_ari,h1_pr4_aware_fp_pairs,h1_pr4_aware_tx_coverage,h1_hop2_precision,h1_hop2_recall,h1_hop2_tp_pairs,h1_hop2_fp_pairs,h1_hop2_ari,h1_hop2_tx_coverage,h1_hop2_input_coverage\n",
    );
    for r in &second_rows {
        let _ = writeln!(
            second_csv,
            "{},{},{},{},{},{},{},{},{:.6},{:.6},{},{:.6},{},{:.6},{:.6},{:.6},{},{},{:.6},{:.6},{:.6}",
            r.regime.label(),
            r.pooling_arm.label(),
            r.spend_horizon_pct,
            r.total_inputs,
            r.tx_count,
            r.single_input_tx_inputs,
            r.single_wallet_multi_input_tx_inputs,
            r.observed_spent_outputs,
            r.cioh_naive.precision,
            r.cioh_naive.recall,
            r.cioh_naive.fp_pairs,
            r.cioh_naive.ari,
            r.cioh_pr4_aware.fp_pairs,
            r.cioh_pr4_aware.tx_coverage,
            r.cioh_pr4_hop2_cohort.precision,
            r.cioh_pr4_hop2_cohort.recall,
            r.cioh_pr4_hop2_cohort.tp_pairs,
            r.cioh_pr4_hop2_cohort.fp_pairs,
            r.cioh_pr4_hop2_cohort.ari,
            r.cioh_pr4_hop2_cohort.tx_coverage,
            r.cioh_pr4_hop2_cohort.input_coverage,
        );
    }
    fs::write(cfg.out_dir.join("second_spend_grid.csv"), &second_csv)?;

    // 4. Provenance manifest.
    let manifest = build_manifest(cfg.seed, snapshot_hist.as_ref());
    fs::write(
        cfg.out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    // 5. Human-readable report.
    let report_md = render_report(
        cfg.seed,
        &clock_summary_rows,
        &second_rows,
        snapshot_hist.as_ref().map(|(_, h)| h),
    );
    fs::write(cfg.out_dir.join("report.md"), &report_md)?;

    println!(
        "Track B reproducible artifacts written to {}",
        cfg.out_dir.display()
    );
    Ok(())
}

fn build_manifest(
    seed: u64,
    snapshot_hist: Option<&(String, UtxoAgeScriptHistogram)>,
) -> TrackBManifest {
    let utxo_snapshot = if let Some((path, h)) = snapshot_hist {
        SnapshotManifestSummary {
            status: "pinned_v2_snapshot",
            path: Some(path.clone()),
            network: Some(h.network.clone()),
            base_blockhash_hex: Some(h.base_blockhash_hex.clone()),
            snapshot_height: Some(h.snapshot_height),
            total_coins: Some(h.total_coins),
            total_sats: Some(h.total_sats),
            old_utxo_count_share_pct: Some(h.old_utxo_count_share_pct),
            old_btc_balance_share_pct: Some(h.old_btc_balance_share_pct),
        }
    } else {
        SnapshotManifestSummary {
            status: "not_provided_using_sensitivity_grid",
            path: None,
            network: None,
            base_blockhash_hex: None,
            snapshot_height: None,
            total_coins: None,
            total_sats: None,
            old_utxo_count_share_pct: None,
            old_btc_balance_share_pct: None,
        }
    };

    TrackBManifest {
        pipeline: "pqc-privacy-eval::reproduce_track_b",
        methodology: "blind observer, exact BIP-68 clock, 100%-population second-spend grid",
        seed_hex: format!("0x{seed:016x}"),
        coin_selection_status: "frozen_excluded_from_public_pipeline",
        blind_observer_guarantee: "ObservableLedger contains zero wallet_id fields; heuristics never receive GroundTruthLabels",
        population_accounting_guarantee: "score_clustering enforces 100% key equality between ClusteringDecision and GroundTruthLabels (0 dropped inputs)",
        parameters: vec![
            ProvenanceEntry {
                name: "bip68_max_relative_blocks",
                value: BIP68_MAX_RELATIVE_BLOCKS.to_string(),
                kind: "consensus_rule",
                evidence: "BIP-68 16-bit block-based relative locktime mask (0x0000ffff = 65,535 blocks)",
            },
            ProvenanceEntry {
                name: "pre_segwit_sighash_single_exclusion",
                value: "true".to_string(),
                kind: "consensus_rule",
                evidence: "MIT-DCI P2MR-Wallet-Proposals PR #4:39 (oakagent): legacy SIGHASH_SINGLE binds input/output index",
            },
            ProvenanceEntry {
                name: "clock_population_size",
                value: format!("{CLOCK_WALLETS} wallets x {CLOCK_UTXOS_PER_WALLET} UTXOs = {} inputs", (CLOCK_WALLETS as usize) * CLOCK_UTXOS_PER_WALLET),
                kind: "sensitivity_hypothesis",
                evidence: "Synthetic paired wallet cohort shared identically across all 4 clock policies",
            },
            ProvenanceEntry {
                name: "clock_old_utxo_pct_grid",
                value: format!("{OLD_UTXO_PCTS:?}"),
                kind: "sensitivity_hypothesis",
                evidence: "Unverified synthetic sweep until calibrated from a pinned mainnet dumptxoutset snapshot (separating UTXO count from BTC balance)",
            },
            ProvenanceEntry {
                name: "clock_max_extra_delay_blocks_grid",
                value: format!("{MAX_EXTRA_DELAYS:?}"),
                kind: "sensitivity_hypothesis",
                evidence: "Explicit batching delay SLA shared identically between nlocktime-quantized and bip68-relative",
            },
            ProvenanceEntry {
                name: "clock_stagger_window_blocks",
                value: CLOCK_STAGGER_WINDOW.to_string(),
                kind: "sensitivity_hypothesis",
                evidence: "144-block (~1 day) synthetic staggering horizon",
            },
            ProvenanceEntry {
                name: "clock_feerate_bands_sat_vb",
                value: format!("{FEERATE_BANDS_SAT_VB:?}"),
                kind: "sensitivity_hypothesis",
                evidence: "Three discrete feerate bands preventing artificial cross-feerate aggregation",
            },
            ProvenanceEntry {
                name: "clock_pre_segwit_and_reused_spk_pct",
                value: format!("pre_segwit={CLOCK_PRE_SEGWIT_PCT}%, reused_spk={CLOCK_REUSED_SPK_PCT}%"),
                kind: "sensitivity_hypothesis",
                evidence: "Synthetic mix introducing realistic non-aggregatable inputs without claiming mainnet adoption share",
            },
            ProvenanceEntry {
                name: "second_spend_adoption_regimes",
                value: "dominant-85, bimodal-50-40, waystone-6way, hashstone-7way-k1-dom".to_string(),
                kind: "sensitivity_hypothesis",
                evidence: "Four synthetic adoption distributions testing non-monotonicity between Waystone (#3789) and Hashstone (#3835)",
            },
            ProvenanceEntry {
                name: "second_spend_horizons_pct",
                value: "[0, 25, 50, 100]".to_string(),
                kind: "sensitivity_hypothesis",
                evidence: "Monotone nested spend horizons; unspent outputs carry second_spend = None",
            },
        ],
        utxo_snapshot,
    }
}

fn render_hand_fixtures() -> Result<String, Box<dyn std::error::Error>> {
    let mut md = String::new();
    let _ = writeln!(md, "# Track B Hand-Verifiable Minimal Fixtures\n");
    let _ = writeln!(
        md,
        "Every number below is computed by the blind observer (`ObservableLedger` carries zero `wallet_id` fields) and can be verified on paper.\n"
    );

    // Fixture 1: Layout A x Delving #3881
    let f1 = build_layout_a_3881_fixture();
    let s_unb = score_clustering(
        &run_blind_heuristic(&f1.unblinded_ecc_ledger, BlindHeuristic::P2mrSiblingHash),
        &f1.truth,
    )?;
    let s_bld = score_clustering(
        &run_blind_heuristic(&f1.blinded_ecc_ledger, BlindHeuristic::P2mrSiblingHash),
        &f1.truth,
    )?;
    let s_sh_h2 = score_clustering(
        &run_blind_heuristic(&f1.blinded_shrincs_ledger, BlindHeuristic::P2mrSiblingHash),
        &f1.truth,
    )?;
    let s_sh_h3 = score_clustering(
        &run_blind_heuristic(
            &f1.blinded_shrincs_ledger,
            BlindHeuristic::ShrincsPubkeyReuse,
        ),
        &f1.truth,
    )?;

    let _ = writeln!(
        md,
        "## Fixture 1: Layout A x Delving #3881 (2 Wallets x 3 Spends = 6 Inputs)\n"
    );
    let _ = writeln!(
        md,
        "- Ground truth: `outpoints 1,2,3 -> wallet 0`; `outpoints 4,5,6 -> wallet 1`."
    );
    let _ = writeln!(
        md,
        "- Total input pairs `C(6,2) = 15`; true same-wallet pairs `C(3,2) + C(3,2) = 6`.\n"
    );
    let _ = writeln!(
        md,
        "| Case | Blind Heuristic | Pred Clusters | TP | FP | FN | Precision | Recall | ARI |"
    );
    let _ = writeln!(
        md,
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for (name, s) in [
        ("A: Unblinded ECC spends", &s_unb),
        ("B: Blinded ECC spends (16B nonce)", &s_bld),
        ("C1: Blinded SHRINCS fallback (H2 only)", &s_sh_h2),
        ("C2: Blinded SHRINCS fallback (H3 fixed 48B PK)", &s_sh_h3),
    ] {
        let _ = writeln!(
            md,
            "| {} | `{}` | {} | {} | {} | {} | {:.3} | {:.3} | {:.3} |",
            name,
            s.heuristic_label,
            s.predicted_clusters,
            s.tp_pairs,
            s.fp_pairs,
            s.fn_pairs,
            s.precision,
            s.recall,
            s.ari
        );
    }

    // Fixture 2: 4-UTXO BIP-68 clock
    let f2_utxos = build_bip68_clock_fixture();
    let _ = writeln!(
        md,
        "\n## Fixture 2: Exact BIP-68 Consensus Clock (`tip = 900,000`, `max_extra_delay = 6`, 4 UTXOs)\n"
    );
    let _ = writeln!(
        md,
        "| UTXO | Wallet | Script | `confirm_height` | `confirmations` | `desired_target` | `rel = target - confirm` | BIP-68 Eligible (`<= 65,535`)? |"
    );
    let _ = writeln!(md, "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |");
    for u in &f2_utxos {
        let confs = TIP_HEIGHT - u.confirm_height;
        let rel = u.desired_target_height - u.confirm_height;
        let elig = if !u.script_kind.supports_pr4_aggregation() {
            "No (pre-SegWit isolated)"
        } else if bip68_relative_blocks(u.confirm_height, u.desired_target_height).is_some() {
            "Yes"
        } else {
            "No (`> 65,535` -> `nLocktime` fallback)"
        };
        let _ = writeln!(
            md,
            "| `U{}` | {} | `{}` | {} | {} | {} | {} | {} |",
            u.outpoint_id,
            u.wallet_id,
            u.script_kind.as_str(),
            u.confirm_height,
            confs,
            u.desired_target_height,
            rel,
            elig
        );
    }

    let _ = writeln!(
        md,
        "\n| Policy | Inputs | Txs | Multi-In Txs | Max Extra Delay | `H1-naive` FP | `H1-pr4-aware` FP | `H1-pr4-aware` Tx Cov |"
    );
    let _ = writeln!(
        md,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for &policy in &ClockMigrationPolicy::ALL {
        let r = simulate_clock_migration(
            &f2_utxos,
            policy,
            MAX_AGG_BATCH,
            6,
            DEFAULT_PR4_MAX_PAIR_FEE_SATS,
        )?;
        let _ = writeln!(
            md,
            "| `{}` | {} | {} | {} | {} | {} | {} | {:.1}% |",
            policy.label(),
            r.total_inputs,
            r.tx_count,
            r.multi_input_tx_count,
            r.max_observed_extra_delay_blocks,
            r.cioh_naive.fp_pairs,
            r.cioh_pr4_aware.fp_pairs,
            100.0 * r.cioh_pr4_aware.tx_coverage
        );
    }

    Ok(md)
}

fn render_report(
    seed: u64,
    clock_rows: &[(u32, u32, pqc_privacy_eval::ClockMigrationResult)],
    second_rows: &[pqc_privacy_eval::SecondSpendGridRow],
    snapshot: Option<&UtxoAgeScriptHistogram>,
) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Track B Reproducible Evaluation Report\n");
    let _ = writeln!(
        md,
        "- **Seed:** `0x{seed:016x}`\n- **Coin selection (Scenario 7):** Frozen / excluded.\n- **Observer boundary:** Strict blind `ObservableLedger` (0 `wallet_id` fields); external scorer enforces 100% population equality.\n"
    );

    if let Some(h) = snapshot {
        let _ = writeln!(
            md,
            "## Pinned UTXO Snapshot Calibration\n- Network: `{}` | Height: `{}` | Blockhash: `{}`\n- Total UTXOs: `{}` | Total sats: `{}`\n- `>= 65,535` blocks share by **UTXO count**: `{:.2}%` vs by **BTC balance**: `{:.2}%`\n",
            h.network,
            h.snapshot_height,
            h.base_blockhash_hex,
            h.total_coins,
            h.total_sats,
            h.old_utxo_count_share_pct,
            h.old_btc_balance_share_pct
        );
    } else {
        let _ = writeln!(
            md,
            "## Mainnet UTXO Snapshot Calibration\n- **Status:** No `--utxo-snapshot` supplied. All age/script shares below are synthetic **sensitivity hypotheses**, not mainnet measurements.\n"
        );
    }

    let _ = writeln!(
        md,
        "## 1. Exact BIP-68 Clock Migration Sweep (`max_extra_delay = 6` blocks, 500 paired inputs)\n"
    );
    let _ = writeln!(
        md,
        "| Old UTXO % | Policy | Inputs | Txs | Total vB | Multi-In Txs | BIP-68 Elig / Fallback | Mean Delay (blk) | `H1-naive` Prec / FP / ARI | `H1-pr4-aware` Prec / FP / ARI / TxCov |"
    );
    let _ = writeln!(
        md,
        "| ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |"
    );
    for (old_pct, _delay, r) in clock_rows {
        let _ = writeln!(
            md,
            "| {}% | `{}` | {} | {} | {} | {} | {} / {} | {:.2} | {:.3} / {} / {:.3} | {:.3} / {} / {:.3} / {:.1}% |",
            old_pct,
            r.policy.label(),
            r.total_inputs,
            r.tx_count,
            r.total_vbytes,
            r.multi_input_tx_count,
            r.bip68_eligible_inputs,
            r.bip68_fallback_inputs,
            r.mean_extra_delay_blocks,
            r.cioh_naive.precision,
            r.cioh_naive.fp_pairs,
            r.cioh_naive.ari,
            r.cioh_pr4_aware.precision,
            r.cioh_pr4_aware.fp_pairs,
            r.cioh_pr4_aware.ari,
            100.0 * r.cioh_pr4_aware.tx_coverage
        );
    }

    let _ = writeln!(
        md,
        "\n## 2. Second-Spend 100%-Population Grid (300 Inputs per Arm, Zero Dropped Inputs)\n"
    );
    let _ = writeln!(
        md,
        "Highlights at `0%`, `50%`, and `100%` spent horizons (full grid including `25%` is in `second_spend_grid.csv`):\n"
    );
    let _ = writeln!(
        md,
        "| Adoption Regime | Arm | Horizon | Inputs | Txs | 1-In Tx Inputs | 1-Wallet Multi-In Inputs | `H1-hop2` TP / FP | `H1-hop2` Prec / Rec / ARI | `H1-hop2` Input Cov |"
    );
    let _ = writeln!(
        md,
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |"
    );
    for &regime in &AdoptionRegime::ALL {
        for &arm in &SecondSpendPoolingArm::ALL {
            for r in second_rows.iter().filter(|row| {
                row.regime == regime
                    && row.pooling_arm == arm
                    && matches!(row.spend_horizon_pct, 0 | 50 | 100)
            }) {
                let _ = writeln!(
                    md,
                    "| `{}` | `{}` | {}% | {} | {} | {} | {} | {} / {} | {:.3} / {:.3} / {:.3} | {:.1}% |",
                    r.regime.label(),
                    r.pooling_arm.label(),
                    r.spend_horizon_pct,
                    r.total_inputs,
                    r.tx_count,
                    r.single_input_tx_inputs,
                    r.single_wallet_multi_input_tx_inputs,
                    r.cioh_pr4_hop2_cohort.tp_pairs,
                    r.cioh_pr4_hop2_cohort.fp_pairs,
                    r.cioh_pr4_hop2_cohort.precision,
                    r.cioh_pr4_hop2_cohort.recall,
                    r.cioh_pr4_hop2_cohort.ari,
                    100.0 * r.cioh_pr4_hop2_cohort.input_coverage
                );
            }
        }
    }

    md
}

fn write_snapshot_csv(
    path: &Path,
    hist: &UtxoAgeScriptHistogram,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut csv =
        String::from("age_bucket,script_kind,utxo_count,total_sats,utxo_share_pct,btc_share_pct\n");
    for &age in &UtxoAgeBucket::ALL {
        for &script in &SnapshotScriptKind::ALL {
            let stats = hist.cells.get(&(age, script)).copied().unwrap_or_default();
            if stats.utxo_count == 0 {
                continue;
            }
            let u_pct = if hist.total_coins == 0 {
                0.0
            } else {
                100.0 * (stats.utxo_count as f64) / (hist.total_coins as f64)
            };
            let b_pct = if hist.total_sats == 0 {
                0.0
            } else {
                100.0 * (stats.total_sats as f64) / (hist.total_sats as f64)
            };
            let _ = writeln!(
                csv,
                "{},{},{},{},{:.6},{:.6}",
                age.label(),
                script.label(),
                stats.utxo_count,
                stats.total_sats,
                u_pct,
                b_pct
            );
        }
    }
    fs::write(path, csv)?;
    Ok(())
}
