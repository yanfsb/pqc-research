//! Consensus-faithful BIP-68 / `nLocktime` migration clock and 100%-population second-spend
//! evaluation grid.
//!
//! # Key Methodological Fixes over the Quarantined Prototype (`migration.rs`, `coin_selection.rs`)
//! 1. **Exact BIP-68 consensus clock:** A UTXO confirmed at `confirm_height` targeting
//!    `desired_target_height = tip_height + delta` requires relative locktime
//!    `rel = desired_target_height - confirm_height = confirmations + delta`, which is valid under
//!    BIP-68 block-based `nSequence` **iff `rel <= 65_535`**. Otherwise it must fall back to
//!    `nLocktime = desired_target_height` (`nSequence = 0xffff_fffe`).
//! 2. **Paired population & fair `nLocktime` control:** Every policy runs on the **exact same**
//!    pre-generated [`TimedUtxo`] slice (same `confirm_height`, `desired_target_height`, and
//!    `feerate_band`), and `Bip68Relative` is compared against **both** `LocktimeExact` and
//!    `LocktimeQuantized` (matching the exact same `max_extra_delay` SLA).
//! 3. **Zero dropped inputs:** 100% of UTXOs appear in every arm's [`ObservableLedger`], enforced
//!    structurally by [`score_clustering`]. One-wallet remainder chunks in `CohortMatched` remain
//!    explicit isolated transactions rather than being deleted.
//! 4. **Explicit horizons & non-monotonic adoption sensitivity:** Second-spend inference is
//!    evaluated across `0% / 25% / 50% / 100%` spent horizons and four explicit adoption regimes,
//!    including a 7-option Hashstone regime concentrated on `StandaloneK1`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::blind_eval::{
    run_blind_heuristic, score_clustering, BlindClusteringScore, BlindHeuristic, GroundTruthLabels,
    ObservableInput, ObservableKeyType, ObservableLedger, ObservableOutput, ObservableSecondSpend,
    ObservableTx,
};
use crate::model::ScriptKind;
use crate::PrivacyEvalError;

/// Maximum block-based relative locktime representable in BIP-68 `nSequence` (16-bit mask).
pub const BIP68_MAX_RELATIVE_BLOCKS: u32 = 65_535;

/// Transaction overhead (version + segwit marker/flag + counts + locktime) in vbytes.
const TX_OVERHEAD_VB: usize = 11;
/// P2MR witness v2 output size in vbytes (`8B value + 1B len + 34B spk = 43 vB`).
const P2MR_OUTPUT_VB: usize = 43;
/// Default maximum per-pair fee delta recognized by the blind PR #4 observer (satoshis).
pub const DEFAULT_PR4_MAX_PAIR_FEE_SATS: u64 = 10_000;

/// Discrete feerate bands (sat/vB) shared identically across all migration policies.
pub const FEERATE_BANDS_SAT_VB: [f64; 3] = [3.0, 5.0, 10.0];

/// Returns the exact BIP-68 block-based relative locktime (`u16`) required to make a UTXO
/// confirmed at `confirm_height` spendable starting at `desired_target_height`.
///
/// Returns `None` if `desired_target_height < confirm_height` or if
/// `desired_target_height - confirm_height > 65_535` (requiring `nLocktime` fallback).
pub fn bip68_relative_blocks(confirm_height: u32, desired_target_height: u32) -> Option<u16> {
    let rel = desired_target_height.checked_sub(confirm_height)?;
    u16::try_from(rel).ok()
}

/// Rounds `height` up to the smallest multiple of `quantum` (`>= height`).
///
/// When `quantum = max_extra_delay + 1`, every height incurs `0 <= quantized - height <= max_extra_delay`.
pub const fn quantize_height_up(height: u32, quantum: u32) -> u32 {
    if quantum <= 1 {
        return height;
    }
    let rem = height % quantum;
    if rem == 0 {
        height
    } else {
        height.saturating_add(quantum - rem)
    }
}

/// Pre-generated UTXO with explicit confirmation height, target migration height, and feerate band.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimedUtxo {
    /// Globally unique outpoint identifier.
    pub outpoint_id: u64,
    /// Ground-truth owning wallet ID (kept out of [`ObservableLedger`]).
    pub wallet_id: u32,
    /// Logical `scriptPubKey` identifier (shared across UTXOs iff the address was reused).
    pub spk_id: u64,
    /// Script type of the UTXO.
    pub script_kind: ScriptKind,
    /// Value in satoshis.
    pub value_sats: u64,
    /// Block height at which this UTXO was confirmed.
    pub confirm_height: u32,
    /// Earliest block height at which the wallet intends to broadcast/confirm the migration spend.
    pub desired_target_height: u32,
    /// Discrete feerate band index into [`FEERATE_BANDS_SAT_VB`].
    pub feerate_band: u8,
}

/// Paired migration scheduling policies evaluated on the exact same [`TimedUtxo`] population.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClockMigrationPolicy {
    /// PR #4 core isolation: one transaction per `scriptPubKey` group, no cross-wallet batching.
    PerSpkIsolated,
    /// PR #4 `SIGHASH_SINGLE` aggregation using exact `(desired_target_height, feerate_band)`.
    LocktimeExact,
    /// Fair `nLocktime` control: rounds `desired_target_height` up to a multiple of
    /// `max_extra_delay + 1` (identical `<= max_extra_delay` SLA as `Bip68Relative`) and aggregates
    /// pairs sharing `(quantized_locktime, feerate_band)`.
    LocktimeQuantized,
    /// `bc1cindy` BIP-68 `nSequence` aggregation: UTXOs with `confirmations + delta <= 65_535`
    /// use exact per-input `nSequence = desired_target_height - confirm_height`, `locktime = 0`,
    /// and batch within `feerate_band` while `batch_max_target - batch_min_target <= max_extra_delay`.
    /// Coins exceeding `65_535` fall back to quantized `nLocktime` under the same delay budget.
    Bip68Relative,
}

impl ClockMigrationPolicy {
    /// All four paired policies in report order.
    pub const ALL: [Self; 4] = [
        Self::PerSpkIsolated,
        Self::LocktimeExact,
        Self::LocktimeQuantized,
        Self::Bip68Relative,
    ];

    /// Stable lowercase identifier for CSV/JSON outputs.
    pub const fn label(self) -> &'static str {
        match self {
            Self::PerSpkIsolated => "per-spk-isolated",
            Self::LocktimeExact => "nlocktime-exact",
            Self::LocktimeQuantized => "nlocktime-quantized",
            Self::Bip68Relative => "bip68-relative",
        }
    }
}

/// Complete blind-evaluated result of running one [`ClockMigrationPolicy`] on a [`TimedUtxo`] set.
#[derive(Debug, Clone)]
pub struct ClockMigrationResult {
    /// Policy executed.
    pub policy: ClockMigrationPolicy,
    /// Blind observable ledger produced (contains zero wallet IDs).
    pub ledger: ObservableLedger,
    /// Ground-truth wallet map for 100% of inputs.
    pub truth: GroundTruthLabels,
    /// Total inputs in the ledger (guaranteed equal to input slice length).
    pub total_inputs: usize,
    /// Total transactions produced.
    pub tx_count: usize,
    /// Total virtual size across all transactions.
    pub total_vbytes: usize,
    /// Transactions containing `>= 2` inputs.
    pub multi_input_tx_count: usize,
    /// Inputs residing inside multi-input transactions.
    pub inputs_in_multi_input_txs: usize,
    /// Eligible SegWit/Taproot single-UTXO inputs that satisfied `confirmations + delta <= 65_535`.
    pub bip68_eligible_inputs: usize,
    /// Eligible SegWit/Taproot single-UTXO inputs that exceeded `65_535` and fell back to `nLocktime`.
    pub bip68_fallback_inputs: usize,
    /// Inputs isolated because their script type is pre-SegWit (`SIGHASH_SINGLE` constraint).
    pub pre_segwit_isolated_inputs: usize,
    /// Inputs isolated because multiple UTXOs shared the same reused `scriptPubKey`.
    pub reused_spk_isolated_inputs: usize,
    /// Mean extra confirmation delay (`mined_height - desired_target_height`) across all inputs.
    pub mean_extra_delay_blocks: f64,
    /// Maximum extra confirmation delay observed for any input.
    pub max_observed_extra_delay_blocks: u32,
    /// Blind `H1-naive` clustering score.
    pub cioh_naive: BlindClusteringScore,
    /// Blind `H1-pr4-aware` clustering score (with explicit abstention/coverage).
    pub cioh_pr4_aware: BlindClusteringScore,
    /// Blind `H1-pr4-aware-seq` clustering score (abstains on PR #4 shape or heterogeneous BIP-68).
    pub cioh_pr4_aware_seq: BlindClusteringScore,
}

/// Executes `policy` over 100% of `utxos` and evaluates blind heuristics (`H1-naive`,
/// `H1-pr4-aware`, `H1-pr4-aware-seq`) against external ground truth.
pub fn simulate_clock_migration(
    utxos: &[TimedUtxo],
    policy: ClockMigrationPolicy,
    max_agg_batch: usize,
    max_extra_delay: u32,
    max_pair_fee_sats: u64,
) -> Result<ClockMigrationResult, PrivacyEvalError> {
    let batch_cap = max_agg_batch.max(1);
    let quantum = max_extra_delay.saturating_add(1);

    let mut truth = GroundTruthLabels::default();
    for u in utxos {
        truth.input_wallets.insert(u.outpoint_id, u.wallet_id);
    }

    // Group by (wallet_id, spk_id) deterministically so reused-address UTXOs always spend together.
    let mut by_wallet_spk: BTreeMap<(u32, u64), Vec<&TimedUtxo>> = BTreeMap::new();
    for u in utxos {
        by_wallet_spk
            .entry((u.wallet_id, u.spk_id))
            .or_default()
            .push(u);
    }

    let mut next_tx_id = 1u64;
    let mut next_out_id = 10_000_000u64;
    let mut next_spk_id = 10_000_000u64;
    let mut txs: Vec<ObservableTx> = Vec::new();

    let mut bip68_eligible_inputs = 0usize;
    let mut bip68_fallback_inputs = 0usize;
    let mut pre_segwit_isolated_inputs = 0usize;
    let mut reused_spk_isolated_inputs = 0usize;
    let mut extra_delay_sum = 0u64;
    let mut max_observed_extra_delay_blocks = 0u32;

    // Candidate single-UTXO SegWit/Taproot pairs eligible for PR #4 aggregation.
    let mut locktime_buckets: BTreeMap<(u32, u8), Vec<(&TimedUtxo, u32)>> = BTreeMap::new();
    let mut bip68_by_band: BTreeMap<u8, Vec<(&TimedUtxo, u16)>> = BTreeMap::new();

    for group in by_wallet_spk.into_values() {
        let is_single = group.len() == 1;
        let script_ok = group[0].script_kind.supports_pr4_aggregation();

        if !script_ok {
            pre_segwit_isolated_inputs += group.len();
        } else if !is_single {
            reused_spk_isolated_inputs += group.len();
        }

        if policy == ClockMigrationPolicy::PerSpkIsolated || !is_single || !script_ok {
            let mined_height = group
                .iter()
                .map(|u| u.desired_target_height)
                .max()
                .unwrap_or(0);
            for u in &group {
                let extra = mined_height.saturating_sub(u.desired_target_height);
                extra_delay_sum += u64::from(extra);
                max_observed_extra_delay_blocks = max_observed_extra_delay_blocks.max(extra);
            }
            let feerate = band_feerate(group[0].feerate_band);
            txs.push(build_isolated_observable_tx(
                &mut next_tx_id,
                &mut next_out_id,
                &mut next_spk_id,
                &group,
                mined_height,
                0xffff_fffe,
                mined_height,
                feerate,
            ));
            continue;
        }

        let u = group[0];
        let bip68_opt = bip68_relative_blocks(u.confirm_height, u.desired_target_height);
        if bip68_opt.is_some() {
            bip68_eligible_inputs += 1;
        } else {
            bip68_fallback_inputs += 1;
        }

        match policy {
            ClockMigrationPolicy::LocktimeExact => {
                locktime_buckets
                    .entry((u.desired_target_height, u.feerate_band))
                    .or_default()
                    .push((u, 0xffff_fffe));
            }
            ClockMigrationPolicy::LocktimeQuantized => {
                let q_lock = quantize_height_up(u.desired_target_height, quantum);
                locktime_buckets
                    .entry((q_lock, u.feerate_band))
                    .or_default()
                    .push((u, 0xffff_fffe));
            }
            ClockMigrationPolicy::Bip68Relative => {
                if let Some(rel) = bip68_opt {
                    bip68_by_band
                        .entry(u.feerate_band)
                        .or_default()
                        .push((u, rel));
                } else {
                    // Coins with confirmations + delta > 65_535 fall back to nLocktime under the
                    // exact same max_extra_delay SLA.
                    let q_lock = quantize_height_up(u.desired_target_height, quantum);
                    locktime_buckets
                        .entry((q_lock, u.feerate_band))
                        .or_default()
                        .push((u, 0xffff_fffe));
                }
            }
            ClockMigrationPolicy::PerSpkIsolated => unreachable!(),
        }
    }

    // Emit locktime-keyed buckets (deterministically ordered by outpoint_id inside each bucket).
    for ((locktime, band), mut pairs) in locktime_buckets {
        pairs.sort_by_key(|(u, _)| u.outpoint_id);
        let feerate = band_feerate(band);
        for chunk in pairs.chunks(batch_cap) {
            for &(u, _) in chunk {
                let extra = locktime.saturating_sub(u.desired_target_height);
                extra_delay_sum += u64::from(extra);
                max_observed_extra_delay_blocks = max_observed_extra_delay_blocks.max(extra);
            }
            txs.push(build_pr4_observable_tx(
                &mut next_tx_id,
                &mut next_out_id,
                &mut next_spk_id,
                chunk,
                locktime,
                locktime,
                feerate,
            ));
        }
    }

    // Emit BIP-68 relative-locktime batches grouped by feerate_band and bounded by max_extra_delay.
    for (band, mut entries) in bip68_by_band {
        entries.sort_by_key(|(u, _)| (u.desired_target_height, u.outpoint_id));
        let feerate = band_feerate(band);
        let mut idx = 0usize;
        while idx < entries.len() {
            let batch_min_target = entries[idx].0.desired_target_height;
            let mut end = idx + 1;
            while end < entries.len()
                && (end - idx) < batch_cap
                && entries[end]
                    .0
                    .desired_target_height
                    .saturating_sub(batch_min_target)
                    <= max_extra_delay
            {
                end += 1;
            }
            let slice = &entries[idx..end];
            let mined_height = slice
                .iter()
                .map(|(u, _)| u.desired_target_height)
                .max()
                .unwrap_or(batch_min_target);
            let mut chunk: Vec<(&TimedUtxo, u32)> = Vec::with_capacity(slice.len());
            for &(u, rel) in slice {
                let extra = mined_height.saturating_sub(u.desired_target_height);
                extra_delay_sum += u64::from(extra);
                max_observed_extra_delay_blocks = max_observed_extra_delay_blocks.max(extra);
                chunk.push((u, u32::from(rel)));
            }
            txs.push(build_pr4_observable_tx(
                &mut next_tx_id,
                &mut next_out_id,
                &mut next_spk_id,
                &chunk,
                0, // shared uniform nLocktime = 0 for BIP-68 pool
                mined_height,
                feerate,
            ));
            idx = end;
        }
    }

    let ledger = ObservableLedger { txs };
    let total_inputs = ledger.total_inputs();
    if total_inputs != utxos.len() {
        return Err(PrivacyEvalError::Schema(format!(
            "clock migration dropped or duplicated inputs: got {total_inputs}, expected {}",
            utxos.len()
        )));
    }

    let multi_input_tx_count = ledger.txs.iter().filter(|t| t.inputs.len() >= 2).count();
    let inputs_in_multi_input_txs = ledger
        .txs
        .iter()
        .filter(|t| t.inputs.len() >= 2)
        .map(|t| t.inputs.len())
        .sum();
    let mean_extra_delay_blocks = if total_inputs == 0 {
        0.0
    } else {
        (extra_delay_sum as f64) / (total_inputs as f64)
    };

    let cioh_naive = score_clustering(
        &run_blind_heuristic(&ledger, BlindHeuristic::CiohNaive),
        &truth,
    )?;
    let cioh_pr4_aware = score_clustering(
        &run_blind_heuristic(&ledger, BlindHeuristic::CiohPr4Aware { max_pair_fee_sats }),
        &truth,
    )?;
    let cioh_pr4_aware_seq = score_clustering(
        &run_blind_heuristic(
            &ledger,
            BlindHeuristic::CiohPr4AwareSequence { max_pair_fee_sats },
        ),
        &truth,
    )?;

    let tx_count = ledger.txs.len();
    let total_vbytes = ledger.total_vbytes();

    Ok(ClockMigrationResult {
        policy,
        ledger,
        truth,
        total_inputs,
        tx_count,
        total_vbytes,
        multi_input_tx_count,
        inputs_in_multi_input_txs,
        bip68_eligible_inputs,
        bip68_fallback_inputs,
        pre_segwit_isolated_inputs,
        reused_spk_isolated_inputs,
        mean_extra_delay_blocks,
        max_observed_extra_delay_blocks,
        cioh_naive,
        cioh_pr4_aware,
        cioh_pr4_aware_seq,
    })
}

/// Deterministic generator for paired [`TimedUtxo`] sensitivity sweeps.
///
/// All parameters here are explicitly synthetic sensitivity hypotheses (not calibrated from mainnet
/// unless replaced by a pinned UTXO snapshot histogram):
/// - `old_utxo_pct`: fraction (`0..=100`) of UTXOs confirmed `>= 65_535` blocks ago.
/// - `pre_segwit_pct`: fraction (`0..=100`) of UTXOs using legacy P2PKH.
/// - `reused_spk_pct`: probability (`0..=100`) a non-first UTXO of a wallet reuses an earlier SPK.
#[allow(clippy::too_many_arguments)]
pub fn generate_timed_utxo_population(
    seed: u64,
    num_wallets: u32,
    utxos_per_wallet: usize,
    tip_height: u32,
    stagger_window_blocks: u32,
    old_utxo_pct: u32,
    pre_segwit_pct: u32,
    reused_spk_pct: u32,
) -> Vec<TimedUtxo> {
    let window = stagger_window_blocks.max(1);
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity((num_wallets as usize) * utxos_per_wallet);
    let mut next_outpoint_id = 1u64;
    let mut next_spk_id = 1u64;

    for wallet_id in 0..num_wallets {
        // Track (spk_id, script_kind, desired_target_height, feerate_band) so UTXOs sharing a
        // reused SPK share the SPK's planned migration height & feerate band (keeping extra_delay
        // strictly a measure of cross-wallet batching delay rather than intra-SPK clock skew).
        let mut wallet_spks: Vec<(u64, ScriptKind, u32, u8)> = Vec::new();
        for _ in 0..utxos_per_wallet {
            let reuse = !wallet_spks.is_empty() && (rng.next_u32() % 100) < reused_spk_pct;
            let (spk_id, script_kind, desired_target_height, feerate_band) = if reuse {
                let idx = (rng.next_u32() as usize) % wallet_spks.len();
                wallet_spks[idx]
            } else {
                let r = rng.next_u32() % 100;
                let kind = if r < pre_segwit_pct {
                    ScriptKind::PreSegwitP2pkh
                } else if r < pre_segwit_pct + (100 - pre_segwit_pct) / 2 {
                    ScriptKind::SegwitV0P2wpkh
                } else {
                    ScriptKind::TaprootP2tr
                };
                let spk = next_spk_id;
                next_spk_id += 1;
                let delta = rng.next_u32() % window;
                let target_h = tip_height.saturating_add(delta);
                let band = (rng.next_u32() % (FEERATE_BANDS_SAT_VB.len() as u32)) as u8;
                wallet_spks.push((spk, kind, target_h, band));
                (spk, kind, target_h, band)
            };

            let is_old = (rng.next_u32() % 100) < old_utxo_pct;
            let confirmations = if is_old {
                BIP68_MAX_RELATIVE_BLOCKS + (rng.next_u32() % 200_000)
            } else {
                // Span fresh to near-boundary coins so confirms + delta crosses 65,535 realistically.
                100 + (rng.next_u32() % (BIP68_MAX_RELATIVE_BLOCKS - 100))
            };
            let confirm_height = tip_height.saturating_sub(confirmations);
            let value_sats = 100_000 + u64::from(rng.next_u32() % 9_900_000);

            out.push(TimedUtxo {
                outpoint_id: next_outpoint_id,
                wallet_id,
                spk_id,
                script_kind,
                value_sats,
                confirm_height,
                desired_target_height,
                feerate_band,
            });
            next_outpoint_id += 1;
        }
    }

    out
}

/// Hand-verifiable Fixture 2 (4-UTXO BIP-68 clock at `tip_height = 900_000`, `max_extra_delay = 6`):
///
/// - `U1` (wallet 0, P2WPKH): `confirm = 890_000` (`10_000` confs), `target = 900_500` (`delta = 500`)
///   -> `rel = 10_500 <= 65_535` (BIP-68 eligible, `nSequence = 10_500`).
/// - `U2` (wallet 1, P2TR): `confirm = 899_000` (`1_000` confs), `target = 900_504` (`delta = 504`)
///   -> `rel = 1_504 <= 65_535` (BIP-68 eligible, `nSequence = 1_504`).
///   Delta between `U1` and `U2` is `4 <= 6`, so `Bip68Relative` batches `{U1, U2}` at `mined_height = 900_504`
///   (`U1` extra delay `4`, `U2` extra delay `0`), while `LocktimeExact` cannot batch them (`900_500 != 900_504`).
/// - `U3` (wallet 2, P2WPKH): `confirm = 834_900` (`65_100` confs), `target = 900_500` (`delta = 500`)
///   -> `rel = 65_600 > 65_535` -> **falls back to `nLocktime`** even though `confirmations < 65_535`!
/// - `U4` (wallet 3, PreSegwitP2pkh): `confirm = 895_000`, `target = 900_500` -> isolated by pre-SegWit rule.
pub fn build_bip68_clock_fixture() -> Vec<TimedUtxo> {
    vec![
        TimedUtxo {
            outpoint_id: 1,
            wallet_id: 0,
            spk_id: 101,
            script_kind: ScriptKind::SegwitV0P2wpkh,
            value_sats: 200_000,
            confirm_height: 890_000,
            desired_target_height: 900_500,
            feerate_band: 1,
        },
        TimedUtxo {
            outpoint_id: 2,
            wallet_id: 1,
            spk_id: 102,
            script_kind: ScriptKind::TaprootP2tr,
            value_sats: 250_000,
            confirm_height: 899_000,
            desired_target_height: 900_504,
            feerate_band: 1,
        },
        TimedUtxo {
            outpoint_id: 3,
            wallet_id: 2,
            spk_id: 103,
            script_kind: ScriptKind::SegwitV0P2wpkh,
            value_sats: 300_000,
            confirm_height: 834_900,
            desired_target_height: 900_500,
            feerate_band: 1,
        },
        TimedUtxo {
            outpoint_id: 4,
            wallet_id: 3,
            spk_id: 104,
            script_kind: ScriptKind::PreSegwitP2pkh,
            value_sats: 350_000,
            confirm_height: 895_000,
            desired_target_height: 900_500,
            feerate_band: 1,
        },
    ]
}

/// Ecosystem adoption regimes evaluated in the 100%-population second-spend grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdoptionRegime {
    /// Single dominant wallet default (`85%` P-521 depth 1, `15%` split across 5 other Waystone types).
    Dominant85,
    /// Two large wallet ecosystems (`50%` P-521 depth 1, `40%` k1+P-521 depth 1, `10%` minority).
    Bimodal5040,
    /// Dispersed 6-way Waystone split across all 6 `bc1z` key types and Merkle depths `0..=2`.
    Waystone6Way,
    /// Hashstone (`#3835`) 7-option regime where standalone `secp256k1` becomes the dominant `80%`
    /// default — demonstrating that adding a 7th option does not monotonically worsen privacy when
    /// adoption concentrates.
    Hashstone7WayK1Dominant,
}

impl AdoptionRegime {
    /// All four adoption sensitivity regimes in report order.
    pub const ALL: [Self; 4] = [
        Self::Dominant85,
        Self::Bimodal5040,
        Self::Waystone6Way,
        Self::Hashstone7WayK1Dominant,
    ];

    /// Stable lowercase identifier for CSV/JSON outputs.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dominant85 => "dominant-85",
            Self::Bimodal5040 => "bimodal-50-40",
            Self::Waystone6Way => "waystone-6way",
            Self::Hashstone7WayK1Dominant => "hashstone-7way-k1-dom",
        }
    }
}

/// Pooling arm for the second-spend evaluation grid (both arms cover 100% of inputs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecondSpendPoolingArm {
    /// Unsegregated PR #4 pool: pairs batched up to `max_agg_batch` regardless of future spend type.
    Unsegregated,
    /// Cohort-matched PR #4 pool: pairs partitioned by `(ObservableKeyType, p2mr_merkle_depth)`
    /// prior to batching. Any 1-input or 1-wallet remainder stays as an explicit isolated tx
    /// (zero dropped inputs).
    CohortMatched,
}

impl SecondSpendPoolingArm {
    /// Both arms in report order.
    pub const ALL: [Self; 2] = [Self::Unsegregated, Self::CohortMatched];

    /// Stable lowercase identifier.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unsegregated => "unsegregated",
            Self::CohortMatched => "cohort-matched",
        }
    }
}

/// One cell of the 100%-population second-spend evaluation grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecondSpendGridRow {
    /// Adoption sensitivity regime.
    pub regime: AdoptionRegime,
    /// Pooling arm (`unsegregated` vs `cohort-matched`).
    pub pooling_arm: SecondSpendPoolingArm,
    /// Percentage of migrated outputs observed spent at the evaluation horizon (`0, 25, 50, 100`).
    pub spend_horizon_pct: u8,
    /// Total inputs in the ledger (guaranteed 100% of population across all arms).
    pub total_inputs: usize,
    /// Total transactions produced.
    pub tx_count: usize,
    /// Number of inputs whose transaction ended up with only 1 input (remainder or isolated).
    pub single_input_tx_inputs: usize,
    /// Number of inputs inside multi-input transactions whose ground-truth wallet set has size 1.
    /// Reported strictly as a scenario descriptor, never as "wallet identification".
    pub single_wallet_multi_input_tx_inputs: usize,
    /// Number of inputs inside transactions where only 1 observed cohort was revealed at this horizon
    /// AND the tx had >= 2 inputs.
    pub observed_spent_outputs: usize,
    /// Blind `H1-naive` score over 100% of inputs.
    pub cioh_naive: BlindClusteringScore,
    /// Blind `H1-pr4-aware` score over 100% of inputs.
    pub cioh_pr4_aware: BlindClusteringScore,
    /// Blind `H1-pr4-hop2-cohort` score over 100% of inputs (measures incremental 2nd-spend inference).
    pub cioh_pr4_hop2_cohort: BlindClusteringScore,
}

/// Runs the full 100%-population second-spend grid across all 4 [`AdoptionRegime`]s, 2
/// [`SecondSpendPoolingArm`]s, and 4 spend horizons (`0%`, `25%`, `50%`, `100%`).
pub fn evaluate_second_spend_grid(
    seed: u64,
    num_wallets: u32,
    utxos_per_wallet: usize,
    max_agg_batch: usize,
) -> Result<Vec<SecondSpendGridRow>, PrivacyEvalError> {
    let horizons: [u8; 4] = [0, 25, 50, 100];
    let batch_cap = max_agg_batch.max(1);
    let mut rows = Vec::with_capacity(AdoptionRegime::ALL.len() * 2 * horizons.len());

    for (r_idx, &regime) in AdoptionRegime::ALL.iter().enumerate() {
        let mut rng =
            SplitMix64::new(seed ^ ((r_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));

        // Assign each wallet a deterministic spend cohort (key_type, merkle_depth).
        let mut wallet_cohort: BTreeMap<u32, ObservableSecondSpend> = BTreeMap::new();
        for w in 0..num_wallets {
            wallet_cohort.insert(w, sample_wallet_cohort(regime, &mut rng));
        }

        // Generate the exact shared UTXO population for BOTH pooling arms (100% SegWit/Taproot
        // single-SPK UTXOs so we isolate the second-spend effect cleanly).
        let mut utxos = Vec::with_capacity((num_wallets as usize) * utxos_per_wallet);
        let mut truth = GroundTruthLabels::default();
        let mut outpoint_id = 1u64;
        for w in 0..num_wallets {
            for _ in 0..utxos_per_wallet {
                let kind = if (rng.next_u32() & 1) == 0 {
                    ScriptKind::SegwitV0P2wpkh
                } else {
                    ScriptKind::TaprootP2tr
                };
                utxos.push(TimedUtxo {
                    outpoint_id,
                    wallet_id: w,
                    spk_id: outpoint_id,
                    script_kind: kind,
                    value_sats: 150_000 + u64::from(rng.next_u32() % 500_000),
                    confirm_height: 895_000,
                    desired_target_height: 900_000,
                    feerate_band: 1,
                });
                truth.input_wallets.insert(outpoint_id, w);
                outpoint_id += 1;
            }
        }

        // Deterministic permutation of UTXO outpoint IDs used to choose which outputs are spent at
        // each horizon monotonically (25% subset of 50% subset of 100%).
        let mut spend_order: Vec<u64> = utxos.iter().map(|u| u.outpoint_id).collect();
        shuffle_deterministic(&mut spend_order, &mut rng);

        // Deterministic permutation for unsegregated batching (interleaves wallets cleanly).
        let mut unseg_order: Vec<usize> = (0..utxos.len()).collect();
        shuffle_deterministic(&mut unseg_order, &mut rng);

        for &arm in &SecondSpendPoolingArm::ALL {
            // Partition UTXO indices into transaction chunks (preserving 100% of UTXOs!).
            let chunks: Vec<Vec<usize>> = match arm {
                SecondSpendPoolingArm::Unsegregated => {
                    unseg_order.chunks(batch_cap).map(|c| c.to_vec()).collect()
                }
                SecondSpendPoolingArm::CohortMatched => {
                    let mut by_cohort: BTreeMap<ObservableSecondSpend, Vec<usize>> =
                        BTreeMap::new();
                    for &idx in &unseg_order {
                        let cohort = wallet_cohort[&utxos[idx].wallet_id];
                        by_cohort.entry(cohort).or_default().push(idx);
                    }
                    let mut out_chunks = Vec::new();
                    for indices in by_cohort.into_values() {
                        for c in indices.chunks(batch_cap) {
                            // NEVER drop 1-input or 1-wallet remainder chunks!
                            out_chunks.push(c.to_vec());
                        }
                    }
                    out_chunks
                }
            };

            for &horizon_pct in &horizons {
                let spent_target = (spend_order.len() * usize::from(horizon_pct)) / 100;
                let spent_set: BTreeSet<u64> =
                    spend_order.iter().take(spent_target).copied().collect();

                let mut next_tx_id = 1u64;
                let mut next_out_id = 20_000_000u64;
                let mut next_spk_id = 20_000_000u64;
                let mut txs = Vec::with_capacity(chunks.len());
                let mut single_input_tx_inputs = 0usize;
                let mut single_wallet_multi_input_tx_inputs = 0usize;

                for chunk in &chunks {
                    let mut distinct_wallets = BTreeSet::new();
                    let pairs: Vec<(&TimedUtxo, u32)> = chunk
                        .iter()
                        .map(|&idx| {
                            distinct_wallets.insert(utxos[idx].wallet_id);
                            (&utxos[idx], 5_000u32)
                        })
                        .collect();

                    if chunk.len() == 1 {
                        single_input_tx_inputs += 1;
                    } else if distinct_wallets.len() == 1 {
                        single_wallet_multi_input_tx_inputs += chunk.len();
                    }

                    let mut tx = build_pr4_observable_tx(
                        &mut next_tx_id,
                        &mut next_out_id,
                        &mut next_spk_id,
                        &pairs,
                        0,
                        900_000,
                        5.0,
                    );
                    for (pos, &idx) in chunk.iter().enumerate() {
                        let u = &utxos[idx];
                        if spent_set.contains(&u.outpoint_id) {
                            tx.outputs[pos].second_spend = Some(wallet_cohort[&u.wallet_id]);
                        }
                    }
                    txs.push(tx);
                }

                let ledger = ObservableLedger { txs };
                let total_inputs = ledger.total_inputs();
                if total_inputs != utxos.len() {
                    return Err(PrivacyEvalError::Schema(format!(
                        "second-spend grid population mismatch: got {total_inputs}, expected {}",
                        utxos.len()
                    )));
                }

                let cioh_naive = score_clustering(
                    &run_blind_heuristic(&ledger, BlindHeuristic::CiohNaive),
                    &truth,
                )?;
                let cioh_pr4_aware = score_clustering(
                    &run_blind_heuristic(
                        &ledger,
                        BlindHeuristic::CiohPr4Aware {
                            max_pair_fee_sats: DEFAULT_PR4_MAX_PAIR_FEE_SATS,
                        },
                    ),
                    &truth,
                )?;
                let cioh_pr4_hop2_cohort = score_clustering(
                    &run_blind_heuristic(
                        &ledger,
                        BlindHeuristic::CiohPr4Hop2CohortRefined {
                            max_pair_fee_sats: DEFAULT_PR4_MAX_PAIR_FEE_SATS,
                        },
                    ),
                    &truth,
                )?;

                rows.push(SecondSpendGridRow {
                    regime,
                    pooling_arm: arm,
                    spend_horizon_pct: horizon_pct,
                    total_inputs,
                    tx_count: ledger.txs.len(),
                    single_input_tx_inputs,
                    single_wallet_multi_input_tx_inputs,
                    observed_spent_outputs: cioh_pr4_hop2_cohort.observed_second_spend_outputs,
                    cioh_naive,
                    cioh_pr4_aware,
                    cioh_pr4_hop2_cohort,
                });
            }
        }
    }

    Ok(rows)
}

fn sample_wallet_cohort(regime: AdoptionRegime, rng: &mut SplitMix64) -> ObservableSecondSpend {
    let r = rng.next_u32() % 100;
    let (key_type, depth) = match regime {
        AdoptionRegime::Dominant85 => match r {
            0..=84 => (ObservableKeyType::P521, 1),
            85..=89 => (ObservableKeyType::K1P521, 1),
            90..=92 => (ObservableKeyType::P521Shrincs, 1),
            93..=95 => (ObservableKeyType::Shrincs, 0),
            96..=97 => (ObservableKeyType::K1P521Shrincs, 2),
            _ => (ObservableKeyType::K1Shrincs, 1),
        },
        AdoptionRegime::Bimodal5040 => match r {
            0..=49 => (ObservableKeyType::P521, 1),
            50..=89 => (ObservableKeyType::K1P521, 1),
            90..=93 => (ObservableKeyType::P521Shrincs, 1),
            94..=96 => (ObservableKeyType::Shrincs, 0),
            97..=98 => (ObservableKeyType::K1P521Shrincs, 2),
            _ => (ObservableKeyType::K1Shrincs, 1),
        },
        AdoptionRegime::Waystone6Way => match r {
            0..=29 => (ObservableKeyType::P521, if r < 20 { 1 } else { 2 }),
            30..=54 => (ObservableKeyType::K1P521, if r < 45 { 1 } else { 2 }),
            55..=72 => (ObservableKeyType::P521Shrincs, 1),
            73..=84 => (ObservableKeyType::K1P521Shrincs, 2),
            85..=94 => (ObservableKeyType::Shrincs, 0),
            _ => (ObservableKeyType::K1Shrincs, 1),
        },
        AdoptionRegime::Hashstone7WayK1Dominant => match r {
            0..=79 => (ObservableKeyType::StandaloneK1, 1),
            80..=89 => (ObservableKeyType::P521, 1),
            90..=92 => (ObservableKeyType::K1P521, 1),
            93..=94 => (ObservableKeyType::P521Shrincs, 1),
            95..=96 => (ObservableKeyType::Shrincs, 0),
            97..=98 => (ObservableKeyType::K1P521Shrincs, 2),
            _ => (ObservableKeyType::K1Shrincs, 1),
        },
    };
    ObservableSecondSpend {
        key_type,
        p2mr_merkle_depth: depth,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_isolated_observable_tx(
    next_tx_id: &mut u64,
    next_out_id: &mut u64,
    next_spk_id: &mut u64,
    utxos: &[&TimedUtxo],
    locktime: u32,
    sequence: u32,
    mined_height: u32,
    feerate_sat_vb: f64,
) -> ObservableTx {
    let mut inputs = Vec::with_capacity(utxos.len());
    let mut total_in = 0u64;
    let mut vbytes = TX_OVERHEAD_VB + P2MR_OUTPUT_VB;

    for &u in utxos {
        total_in = total_in.saturating_add(u.value_sats);
        vbytes += input_vbytes(u.script_kind);
        inputs.push(ObservableInput {
            prev_outpoint_id: u.outpoint_id,
            prev_spk_id: u.spk_id,
            prev_script_kind: u.script_kind,
            prev_value_sats: u.value_sats,
            sequence,
            control_block_sibling_hash: None,
            revealed_shrincs_pk: None,
            key_type: None,
            p2mr_merkle_depth: None,
        });
    }

    let fee_sats = ((vbytes as f64) * feerate_sat_vb).ceil() as u64;
    let tx_id = *next_tx_id;
    *next_tx_id += 1;
    let out_id = *next_out_id;
    *next_out_id += 1;
    let spk_id = *next_spk_id;
    *next_spk_id += 1;

    ObservableTx {
        tx_id,
        version: 2,
        locktime,
        mined_height,
        feerate_sat_vb,
        vbytes,
        inputs,
        outputs: vec![ObservableOutput {
            outpoint_id: out_id,
            spk_id,
            script_kind: ScriptKind::P2mrWitnessV2,
            value_sats: total_in.saturating_sub(fee_sats),
            second_spend: None,
        }],
    }
}

fn build_pr4_observable_tx(
    next_tx_id: &mut u64,
    next_out_id: &mut u64,
    next_spk_id: &mut u64,
    chunk: &[(&TimedUtxo, u32)],
    locktime: u32,
    mined_height: u32,
    feerate_sat_vb: f64,
) -> ObservableTx {
    let mut inputs = Vec::with_capacity(chunk.len());
    let mut outputs = Vec::with_capacity(chunk.len());
    let mut vbytes = TX_OVERHEAD_VB;
    let overhead_share = TX_OVERHEAD_VB.div_ceil(chunk.len().max(1));

    for &(u, seq) in chunk {
        let pair_vb = input_vbytes(u.script_kind) + P2MR_OUTPUT_VB;
        vbytes += pair_vb;
        let pair_fee_sats = (((pair_vb + overhead_share) as f64) * feerate_sat_vb).ceil() as u64;

        inputs.push(ObservableInput {
            prev_outpoint_id: u.outpoint_id,
            prev_spk_id: u.spk_id,
            prev_script_kind: u.script_kind,
            prev_value_sats: u.value_sats,
            sequence: seq,
            control_block_sibling_hash: None,
            revealed_shrincs_pk: None,
            key_type: None,
            p2mr_merkle_depth: None,
        });
        let out_id = *next_out_id;
        *next_out_id += 1;
        let spk_id = *next_spk_id;
        *next_spk_id += 1;
        outputs.push(ObservableOutput {
            outpoint_id: out_id,
            spk_id,
            script_kind: ScriptKind::P2mrWitnessV2,
            value_sats: u.value_sats.saturating_sub(pair_fee_sats),
            second_spend: None,
        });
    }

    let tx_id = *next_tx_id;
    *next_tx_id += 1;
    ObservableTx {
        tx_id,
        version: 2,
        locktime,
        mined_height,
        feerate_sat_vb,
        vbytes,
        inputs,
        outputs,
    }
}

const fn band_feerate(band: u8) -> f64 {
    match band {
        0 => FEERATE_BANDS_SAT_VB[0],
        1 => FEERATE_BANDS_SAT_VB[1],
        _ => FEERATE_BANDS_SAT_VB[2],
    }
}

const fn input_vbytes(kind: ScriptKind) -> usize {
    match kind {
        ScriptKind::PreSegwitP2pkh => 148,
        ScriptKind::SegwitV0P2wpkh => 68,
        ScriptKind::TaprootP2tr => 58,
        ScriptKind::P2mrWitnessV2 => 101,
        ScriptKind::OpReturn => 0,
    }
}

fn shuffle_deterministic<T>(slice: &mut [T], rng: &mut SplitMix64) {
    for i in (1..slice.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        slice.swap(i, j);
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture2_bip68_clock_matches_exact_hand_calculations() {
        let utxos = build_bip68_clock_fixture();

        // Direct BIP-68 helper boundary checks.
        assert_eq!(bip68_relative_blocks(890_000, 900_500), Some(10_500));
        assert_eq!(bip68_relative_blocks(899_000, 900_504), Some(1_504));
        assert_eq!(bip68_relative_blocks(834_900, 900_500), None); // 65_600 > 65_535!

        // Exact nLocktime: U1 (900_500) and U3 (900_500) share exact height -> 1 aggregated tx;
        // U2 (900_504) isolated; U4 (P2PKH) isolated -> 3 txs total, 0 extra delay.
        let r_exact = simulate_clock_migration(
            &utxos,
            ClockMigrationPolicy::LocktimeExact,
            8,
            6,
            DEFAULT_PR4_MAX_PAIR_FEE_SATS,
        )
        .expect("ok");
        assert_eq!(r_exact.total_inputs, 4);
        assert_eq!(r_exact.tx_count, 3);
        assert_eq!(r_exact.multi_input_tx_count, 1);
        assert_eq!(r_exact.pre_segwit_isolated_inputs, 1);
        assert_eq!(r_exact.max_observed_extra_delay_blocks, 0);

        // BIP-68 relative (max_extra_delay = 6):
        // - U1 & U2 both <= 65_535 and |900_504 - 900_500| = 4 <= 6 -> combined tx at locktime=0,
        //   mined_height=900_504 (U1 extra delay = 4, U2 extra delay = 0), nSeq = 10_500 and 1_504!
        // - U3 exceeds 65_535 -> fallback to quantized nLocktime (`quantize_height_up(900_500, 7) = 900_501`, extra = 1).
        // - U4 pre-segwit -> isolated at 900_500 (extra = 0).
        let r_bip68 = simulate_clock_migration(
            &utxos,
            ClockMigrationPolicy::Bip68Relative,
            8,
            6,
            DEFAULT_PR4_MAX_PAIR_FEE_SATS,
        )
        .expect("ok");
        assert_eq!(r_bip68.total_inputs, 4);
        assert_eq!(r_bip68.tx_count, 3);
        assert_eq!(r_bip68.bip68_eligible_inputs, 2);
        assert_eq!(r_bip68.bip68_fallback_inputs, 1);
        assert_eq!(r_bip68.pre_segwit_isolated_inputs, 1);
        assert_eq!(r_bip68.max_observed_extra_delay_blocks, 4);

        // Verify the BIP-68 combined tx carries exact nSequence values and locktime = 0.
        let bip68_tx = r_bip68
            .ledger
            .txs
            .iter()
            .find(|t| t.inputs.len() == 2)
            .expect("U1+U2 combined");
        assert_eq!(bip68_tx.locktime, 0);
        assert_eq!(bip68_tx.mined_height, 900_504);
        assert_eq!(bip68_tx.inputs[0].sequence, 10_500);
        assert_eq!(bip68_tx.inputs[1].sequence, 1_504);

        // H1-naive merges U1 & U2 (1 FP pair); H1-pr4-aware abstains (0 FP pairs, 0% coverage).
        assert_eq!(r_bip68.cioh_naive.fp_pairs, 1);
        assert_eq!(r_bip68.cioh_pr4_aware.fp_pairs, 0);
        assert!((r_bip68.cioh_pr4_aware.tx_coverage - 0.0).abs() < 1e-12);
    }

    #[test]
    fn second_spend_grid_preserves_100_percent_population_and_monotone_horizons() {
        let rows = evaluate_second_spend_grid(0x2026_1224, 30, 4, 8).expect("ok");
        assert_eq!(rows.len(), 4 * 2 * 4);
        for row in &rows {
            assert_eq!(row.total_inputs, 120, "zero inputs may ever be dropped");
            assert_eq!(row.cioh_naive.total_inputs, 120);
            assert_eq!(row.cioh_pr4_aware.total_inputs, 120);
            assert_eq!(row.cioh_pr4_hop2_cohort.total_inputs, 120);
        }

        // Verify horizon 0% observes 0 spent outputs and 100% observes all 120.
        let h0 = rows
            .iter()
            .find(|r| {
                r.regime == AdoptionRegime::Waystone6Way
                    && r.pooling_arm == SecondSpendPoolingArm::Unsegregated
                    && r.spend_horizon_pct == 0
            })
            .expect("h0");
        assert_eq!(h0.observed_spent_outputs, 0);
        assert_eq!(h0.cioh_pr4_hop2_cohort.tp_pairs, 0);
        assert_eq!(h0.cioh_pr4_hop2_cohort.fp_pairs, 0);

        let h100 = rows
            .iter()
            .find(|r| {
                r.regime == AdoptionRegime::Waystone6Way
                    && r.pooling_arm == SecondSpendPoolingArm::Unsegregated
                    && r.spend_horizon_pct == 100
            })
            .expect("h100");
        assert_eq!(h100.observed_spent_outputs, 120);
    }

    #[test]
    fn clock_policies_strictly_respect_max_extra_delay_sla() {
        let utxos = generate_timed_utxo_population(0x2026_1224, 50, 5, 900_000, 144, 30, 15, 15);
        for &max_delay in &[0u32, 6, 18] {
            for &policy in &ClockMigrationPolicy::ALL {
                let res = simulate_clock_migration(
                    &utxos,
                    policy,
                    8,
                    max_delay,
                    DEFAULT_PR4_MAX_PAIR_FEE_SATS,
                )
                .expect("ok");
                assert_eq!(res.total_inputs, 250);
                if matches!(
                    policy,
                    ClockMigrationPolicy::PerSpkIsolated | ClockMigrationPolicy::LocktimeExact
                ) {
                    assert_eq!(res.max_observed_extra_delay_blocks, 0);
                    assert!((res.mean_extra_delay_blocks - 0.0).abs() < 1e-12);
                } else {
                    assert!(res.max_observed_extra_delay_blocks <= max_delay);
                }
            }
        }
    }
}
