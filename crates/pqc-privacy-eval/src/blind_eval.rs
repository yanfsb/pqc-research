//! Type-enforced blind-observer privacy evaluator and external ground-truth scorer.
//!
//! # Architectural Guarantee
//! Every clustering heuristic in this module accepts **only** [`ObservableLedger`], whose types
//! (`ObservableTx`, `ObservableInput`, `ObservableOutput`) carry **zero ground-truth wallet IDs**.
//! [`GroundTruthLabels`] is supplied **exclusively** to [`score_clustering`], which enforces a
//! strict 100% population match (`decision.input_cluster.keys() == truth.input_wallets.keys()`)
//! so inputs can never be silently dropped between comparative arms.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::model::{ScriptKind, WaystoneKeyType};
use crate::PrivacyEvalError;

/// Spend-time key type visible to an on-chain observer on a P2MR (`bc1z`) spend.
///
/// Extends [`WaystoneKeyType`] (6 options, standalone `secp256k1` omitted per Delving `#3789`)
/// with `StandaloneK1` to model Hashstone (`Delving #3835`) adoption-concentration comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ObservableKeyType {
    /// Standalone `secp521r1` (P-521) Schnorr.
    P521,
    /// Standalone SHRINCS (BIP-363).
    Shrincs,
    /// P-521 + SHRINCS hybrid.
    P521Shrincs,
    /// `secp256k1` + P-521 additive hybrid.
    K1P521,
    /// `secp256k1` + SHRINCS additive hybrid.
    K1Shrincs,
    /// Triple additive hybrid: `secp256k1` + P-521 + SHRINCS.
    K1P521Shrincs,
    /// Standalone `secp256k1` inside `bc1z` (Hashstone `#3835` 7th option).
    StandaloneK1,
}

impl ObservableKeyType {
    /// Stable lowercase identifier for CSV/JSON outputs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::P521 => "p521",
            Self::Shrincs => "shrincs",
            Self::P521Shrincs => "p521+shrincs",
            Self::K1P521 => "k1+p521",
            Self::K1Shrincs => "k1+shrincs",
            Self::K1P521Shrincs => "k1+p521+shrincs",
            Self::StandaloneK1 => "standalone-k1",
        }
    }
}

impl From<WaystoneKeyType> for ObservableKeyType {
    fn from(value: WaystoneKeyType) -> Self {
        match value {
            WaystoneKeyType::P521 => Self::P521,
            WaystoneKeyType::Shrincs => Self::Shrincs,
            WaystoneKeyType::P521Shrincs => Self::P521Shrincs,
            WaystoneKeyType::K1P521 => Self::K1P521,
            WaystoneKeyType::K1Shrincs => Self::K1Shrincs,
            WaystoneKeyType::K1P521Shrincs => Self::K1P521Shrincs,
        }
    }
}

/// Downstream second-spend metadata visible to an observer for a transaction output at the
/// evaluation horizon.
///
/// Unspent outputs carry `None` so an observer can never peek at future, unconfirmed spend types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObservableSecondSpend {
    /// Key type revealed when the output was subsequently spent.
    pub key_type: ObservableKeyType,
    /// P2MR control-block Merkle depth revealed when the output was subsequently spent.
    pub p2mr_merkle_depth: u8,
}

/// On-chain observable transaction input (intentionally contains **no** ground-truth wallet ID).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservableInput {
    /// Globally unique spent outpoint ID.
    pub prev_outpoint_id: u64,
    /// Observed `scriptPubKey` identifier of the spent UTXO.
    pub prev_spk_id: u64,
    /// Observed script type of the spent UTXO.
    pub prev_script_kind: ScriptKind,
    /// Observed value of the spent UTXO in satoshis.
    pub prev_value_sats: u64,
    /// Transaction input `nSequence` (bit 31 clear encodes a BIP-68 relative locktime).
    pub sequence: u32,
    /// Sibling tapleaf hash revealed in the P2MR control block (`control_block[1..33]`).
    pub control_block_sibling_hash: Option<[u8; 32]>,
    /// Raw 48-byte SHRINCS public key revealed in a `0xc2` leaf spend.
    pub revealed_shrincs_pk: Option<[u8; 48]>,
    /// Key type revealed on a P2MR spend, if applicable.
    pub key_type: Option<ObservableKeyType>,
    /// P2MR control-block Merkle depth revealed on spend, if applicable.
    pub p2mr_merkle_depth: Option<u8>,
}

/// On-chain observable transaction output (intentionally contains **no** ground-truth wallet ID).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservableOutput {
    /// Newly created outpoint ID.
    pub outpoint_id: u64,
    /// Observed output `scriptPubKey` identifier.
    pub spk_id: u64,
    /// Observed output script type.
    pub script_kind: ScriptKind,
    /// Output value in satoshis.
    pub value_sats: u64,
    /// Downstream spend features observed within the evaluation horizon (`None` if still unspent).
    pub second_spend: Option<ObservableSecondSpend>,
}

/// On-chain observable transaction.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservableTx {
    /// Transaction identifier.
    pub tx_id: u64,
    /// Transaction `nVersion`.
    pub version: i32,
    /// Transaction `nLockTime`.
    pub locktime: u32,
    /// Block height at which the transaction was confirmed.
    pub mined_height: u32,
    /// Effective feerate in sat/vB.
    pub feerate_sat_vb: f64,
    /// Transaction virtual size in vbytes.
    pub vbytes: usize,
    /// Observable inputs.
    pub inputs: Vec<ObservableInput>,
    /// Observable outputs.
    pub outputs: Vec<ObservableOutput>,
}

/// Complete on-chain observable ledger passed to blind clustering heuristics.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ObservableLedger {
    /// Ordered transactions visible to a chain-analysis observer.
    pub txs: Vec<ObservableTx>,
}

impl ObservableLedger {
    /// Total number of spent inputs across all transactions.
    pub fn total_inputs(&self) -> usize {
        self.txs.iter().map(|t| t.inputs.len()).sum()
    }

    /// Total virtual size across all transactions.
    pub fn total_vbytes(&self) -> usize {
        self.txs.iter().map(|t| t.vbytes).sum()
    }
}

/// External ground-truth ownership map held strictly outside [`ObservableLedger`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct GroundTruthLabels {
    /// Maps each spent `prev_outpoint_id` to its ground-truth owning `wallet_id`.
    pub input_wallets: BTreeMap<u64, u32>,
}

/// Blind chain-analysis heuristics operating strictly on [`ObservableLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlindHeuristic {
    /// Naive Common Input Ownership Heuristic (`H1-naive`): links all inputs of every multi-input
    /// transaction without checking for collaborative or PR #4 aggregation signatures.
    CiohNaive,
    /// PR #4-aware CIOH (`H1-pr4-aware`): abstains on transactions matching the recognizable
    /// `SIGHASH_SINGLE` 1-to-1 PR #4 migration shape (`n_in == n_out >= 2`, all SegWit/Taproot
    /// inputs -> all P2MR outputs, every positional pair `(vin[i], vout[i])` has
    /// `0 < in_val - out_val <= max_pair_fee_sats`), and applies CIOH elsewhere.
    CiohPr4Aware {
        /// Maximum per-pair fee delta (satoshis) accepted as a 1-to-1 PR #4 pair.
        max_pair_fee_sats: u64,
    },
    /// PR #4-aware + heterogeneous BIP-68 `nSequence` abstention (`H1-pr4-aware-seq`): abstains on
    /// PR #4 1-to-1 shape OR whenever a multi-input transaction carries heterogeneous active
    /// BIP-68 relative locktimes across inputs.
    CiohPr4AwareSequence {
        /// Maximum per-pair fee delta (satoshis) accepted as a 1-to-1 PR #4 pair.
        max_pair_fee_sats: u64,
    },
    /// Second-spend cohort refinement on PR #4 transactions (`H1-pr4-hop2-cohort`):
    ///
    /// - On non-PR #4 multi-input transactions, applies standard CIOH.
    /// - On recognized PR #4 aggregated transactions, leverages the positional `vin[i] -> vout[i]`
    ///   binding created by `SIGHASH_SINGLE` and links two inputs `(i, j)` in the same transaction
    ///   **iff** both corresponding outputs have been spent within the observed horizon AND reveal
    ///   the exact same `(ObservableKeyType, p2mr_merkle_depth)` cohort. Unspent outputs remain
    ///   unlinked (`None`).
    CiohPr4Hop2CohortRefined {
        /// Maximum per-pair fee delta (satoshis) accepted as a 1-to-1 PR #4 pair.
        max_pair_fee_sats: u64,
    },
    /// `H2`: P2MR control-block sibling tapleaf hash clustering (`Delving #3338/203`, `#3881`).
    P2mrSiblingHash,
    /// `H3`: Revealed 48-byte SHRINCS public key reuse clustering (`Delving #3338/203`, `#3881`).
    ShrincsPubkeyReuse,
    /// Combined `H1-pr4-aware + H2 + H3`.
    CombinedPr4AwareAndPq {
        /// Maximum per-pair fee delta (satoshis) accepted as a 1-to-1 PR #4 pair.
        max_pair_fee_sats: u64,
    },
}

impl BlindHeuristic {
    /// Stable short identifier for CSV/JSON/Markdown outputs.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CiohNaive => "H1-naive",
            Self::CiohPr4Aware { .. } => "H1-pr4-aware",
            Self::CiohPr4AwareSequence { .. } => "H1-pr4-aware-seq",
            Self::CiohPr4Hop2CohortRefined { .. } => "H1-pr4-hop2-cohort",
            Self::P2mrSiblingHash => "H2-p2mr-sibling-hash",
            Self::ShrincsPubkeyReuse => "H3-shrincs-pk-reuse",
            Self::CombinedPr4AwareAndPq { .. } => "H1-pr4-aware+H2+H3",
        }
    }
}

/// Output of a blind clustering heuristic prior to ground-truth scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusteringDecision {
    /// Heuristic identifier.
    pub heuristic_label: String,
    /// Predicted cluster label for every `prev_outpoint_id` in the ledger.
    pub input_cluster: BTreeMap<u64, u64>,
    /// Total inputs observed in the ledger.
    pub total_inputs: usize,
    /// Total multi-input transactions (`inputs.len() >= 2`) in the ledger.
    pub multi_input_tx_count: usize,
    /// Multi-input transactions on which the heuristic abstained from full CIOH merging.
    pub abstained_tx_count: usize,
    /// Total inputs belonging to multi-input transactions.
    pub multi_input_inputs_total: usize,
    /// Inputs belonging to multi-input transactions where the heuristic abstained from merging.
    pub abstained_inputs_count: usize,
    /// Fraction of multi-input transactions on which the heuristic acted (`1.0` if none exist).
    pub tx_coverage: f64,
    /// Fraction of multi-input transaction inputs on which the heuristic acted (`1.0` if none).
    pub input_coverage: f64,
    /// Number of outputs with observed `second_spend` metadata (populated for hop-2 diagnostics).
    pub observed_second_spend_outputs: usize,
}

/// Ground-truth evaluation metrics for a [`ClusteringDecision`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlindClusteringScore {
    /// Heuristic identifier.
    pub heuristic_label: String,
    /// Total spent inputs evaluated (verified equal to 100% of `GroundTruthLabels`).
    pub total_inputs: usize,
    /// Number of distinct ground-truth wallets.
    pub true_clusters: usize,
    /// Number of predicted clusters.
    pub predicted_clusters: usize,
    /// True-positive same-wallet input pairs.
    pub tp_pairs: u64,
    /// False-positive cross-wallet input merges.
    pub fp_pairs: u64,
    /// False-negative missed same-wallet pairs.
    pub fn_pairs: u64,
    /// Pairwise precision (`TP / (TP + FP)`; `1.0` when `TP + FP == 0`).
    pub precision: f64,
    /// Pairwise recall (`TP / (TP + FN)`; `1.0` when `TP + FN == 0`).
    pub recall: f64,
    /// Pairwise F1 score.
    pub f1: f64,
    /// Hubert–Arabie Adjusted Rand Index (`1.0` = exact ground truth, `0.0` = chance).
    pub ari: f64,
    /// Multi-input transactions present in the ledger.
    pub multi_input_tx_count: usize,
    /// Multi-input transactions where the heuristic abstained.
    pub abstained_tx_count: usize,
    /// Fraction of multi-input transactions covered (not abstained).
    pub tx_coverage: f64,
    /// Fraction of multi-input inputs covered (not abstained).
    pub input_coverage: f64,
    /// Count of outputs with observed downstream spends at the evaluation horizon.
    pub observed_second_spend_outputs: usize,
}

/// Returns `true` iff `tx` matches the on-chain recognizable PR #4 `SIGHASH_SINGLE` 1-to-1
/// migration aggregation shape using **only** observable transaction fields.
pub fn is_recognizable_pr4_aggregation(tx: &ObservableTx, max_pair_fee_sats: u64) -> bool {
    if tx.inputs.len() < 2 || tx.inputs.len() != tx.outputs.len() {
        return false;
    }
    tx.inputs.iter().zip(tx.outputs.iter()).all(|(inp, out)| {
        inp.prev_script_kind.supports_pr4_aggregation()
            && out.script_kind == ScriptKind::P2mrWitnessV2
            && inp.prev_value_sats > out.value_sats
            && (inp.prev_value_sats - out.value_sats) <= max_pair_fee_sats
    })
}

/// Returns `true` iff `tx` carries at least two distinct active BIP-68 relative locktime
/// `nSequence` values (bit 31 clear, i.e., `(seq & 0x8000_0000) == 0`).
pub fn has_heterogeneous_bip68_sequences(tx: &ObservableTx) -> bool {
    let mut distinct_active = BTreeSet::new();
    for inp in &tx.inputs {
        if (inp.sequence & 0x8000_0000) == 0 {
            distinct_active.insert(inp.sequence);
        }
    }
    distinct_active.len() >= 2
}

/// Runs `heuristic` blindly over `ledger` without any access to ground-truth wallet IDs.
pub fn run_blind_heuristic(
    ledger: &ObservableLedger,
    heuristic: BlindHeuristic,
) -> ClusteringDecision {
    let mut flat_inputs: Vec<&ObservableInput> = Vec::new();
    let mut tx_ranges: Vec<(usize, usize)> = Vec::with_capacity(ledger.txs.len());
    let mut observed_second_spend_outputs = 0usize;

    for tx in &ledger.txs {
        let start = flat_inputs.len();
        for inp in &tx.inputs {
            flat_inputs.push(inp);
        }
        for out in &tx.outputs {
            if out.second_spend.is_some() {
                observed_second_spend_outputs += 1;
            }
        }
        tx_ranges.push((start, flat_inputs.len()));
    }

    let n = flat_inputs.len();
    let mut uf = UnionFind::new(n);

    let mut multi_input_tx_count = 0usize;
    let mut abstained_tx_count = 0usize;
    let mut multi_input_inputs_total = 0usize;
    let mut abstained_inputs_count = 0usize;

    for (tx, &(start, end)) in ledger.txs.iter().zip(tx_ranges.iter()) {
        let m = end - start;
        if m < 2 {
            continue;
        }
        multi_input_tx_count += 1;
        multi_input_inputs_total += m;

        match heuristic {
            BlindHeuristic::CiohNaive => {
                for idx in (start + 1)..end {
                    uf.union(start, idx);
                }
            }
            BlindHeuristic::CiohPr4Aware { max_pair_fee_sats }
            | BlindHeuristic::CombinedPr4AwareAndPq { max_pair_fee_sats } => {
                if is_recognizable_pr4_aggregation(tx, max_pair_fee_sats) {
                    abstained_tx_count += 1;
                    abstained_inputs_count += m;
                } else {
                    for idx in (start + 1)..end {
                        uf.union(start, idx);
                    }
                }
            }
            BlindHeuristic::CiohPr4AwareSequence { max_pair_fee_sats } => {
                if is_recognizable_pr4_aggregation(tx, max_pair_fee_sats)
                    || has_heterogeneous_bip68_sequences(tx)
                {
                    abstained_tx_count += 1;
                    abstained_inputs_count += m;
                } else {
                    for idx in (start + 1)..end {
                        uf.union(start, idx);
                    }
                }
            }
            BlindHeuristic::CiohPr4Hop2CohortRefined { max_pair_fee_sats } => {
                if is_recognizable_pr4_aggregation(tx, max_pair_fee_sats) {
                    // Positional SIGHASH_SINGLE binds vin[i] -> vout[i]. Group inputs inside this
                    // tx whose corresponding outputs were spent within the horizon AND share the
                    // same revealed (ObservableKeyType, p2mr_merkle_depth).
                    let mut by_cohort: BTreeMap<ObservableSecondSpend, Vec<usize>> =
                        BTreeMap::new();
                    let mut unspent_or_unlinked = 0usize;
                    for offset in 0..m {
                        if let Some(spend) = tx.outputs[offset].second_spend {
                            by_cohort.entry(spend).or_default().push(start + offset);
                        } else {
                            unspent_or_unlinked += 1;
                        }
                    }
                    let mut linked_any = false;
                    for members in by_cohort.values() {
                        if members.len() >= 2 {
                            linked_any = true;
                            for &idx in &members[1..] {
                                uf.union(members[0], idx);
                            }
                        } else {
                            unspent_or_unlinked += members.len();
                        }
                    }
                    if !linked_any {
                        abstained_tx_count += 1;
                    }
                    abstained_inputs_count += unspent_or_unlinked;
                } else {
                    for idx in (start + 1)..end {
                        uf.union(start, idx);
                    }
                }
            }
            BlindHeuristic::P2mrSiblingHash | BlindHeuristic::ShrincsPubkeyReuse => {
                // Non-CIOH heuristics do not merge inputs purely from shared tx membership.
                abstained_tx_count += 1;
                abstained_inputs_count += m;
            }
        }
    }

    if matches!(
        heuristic,
        BlindHeuristic::P2mrSiblingHash | BlindHeuristic::CombinedPr4AwareAndPq { .. }
    ) {
        let mut by_sibling: HashMap<[u8; 32], usize> = HashMap::new();
        for (idx, inp) in flat_inputs.iter().enumerate() {
            if let Some(hash) = inp.control_block_sibling_hash {
                if let Some(&first) = by_sibling.get(&hash) {
                    uf.union(first, idx);
                } else {
                    by_sibling.insert(hash, idx);
                }
            }
        }
    }

    if matches!(
        heuristic,
        BlindHeuristic::ShrincsPubkeyReuse | BlindHeuristic::CombinedPr4AwareAndPq { .. }
    ) {
        let mut by_pk: HashMap<[u8; 48], usize> = HashMap::new();
        for (idx, inp) in flat_inputs.iter().enumerate() {
            if let Some(pk) = inp.revealed_shrincs_pk {
                if let Some(&first) = by_pk.get(&pk) {
                    uf.union(first, idx);
                } else {
                    by_pk.insert(pk, idx);
                }
            }
        }
    }

    // Canonicalize predicted cluster IDs deterministically.
    let mut root_to_id: BTreeMap<usize, u64> = BTreeMap::new();
    let mut next_cluster_id = 0u64;
    let mut input_cluster: BTreeMap<u64, u64> = BTreeMap::new();

    for (idx, inp) in flat_inputs.iter().enumerate() {
        let root = uf.find(idx);
        let cid = *root_to_id.entry(root).or_insert_with(|| {
            let assigned = next_cluster_id;
            next_cluster_id += 1;
            assigned
        });
        input_cluster.insert(inp.prev_outpoint_id, cid);
    }

    let tx_coverage = if multi_input_tx_count == 0 {
        1.0
    } else {
        ((multi_input_tx_count - abstained_tx_count) as f64) / (multi_input_tx_count as f64)
    };
    let input_coverage = if multi_input_inputs_total == 0 {
        1.0
    } else {
        ((multi_input_inputs_total - abstained_inputs_count) as f64)
            / (multi_input_inputs_total as f64)
    };

    ClusteringDecision {
        heuristic_label: heuristic.label().to_string(),
        input_cluster,
        total_inputs: n,
        multi_input_tx_count,
        abstained_tx_count,
        multi_input_inputs_total,
        abstained_inputs_count,
        tx_coverage,
        input_coverage,
        observed_second_spend_outputs,
    }
}

/// Scores a blind [`ClusteringDecision`] externally against [`GroundTruthLabels`].
///
/// Returns an error if the decision's outpoint set does not match **100%** of `truth.input_wallets`,
/// making silent input dropping (survivorship bias) structurally impossible.
pub fn score_clustering(
    decision: &ClusteringDecision,
    truth: &GroundTruthLabels,
) -> Result<BlindClusteringScore, PrivacyEvalError> {
    if decision.input_cluster.len() != truth.input_wallets.len() {
        return Err(PrivacyEvalError::Schema(format!(
            "population mismatch: decision has {} inputs, ground truth has {}",
            decision.input_cluster.len(),
            truth.input_wallets.len()
        )));
    }

    let mut pred_counts: BTreeMap<u64, u64> = BTreeMap::new();
    let mut true_counts: BTreeMap<u32, u64> = BTreeMap::new();
    let mut cell_counts: BTreeMap<(u64, u32), u64> = BTreeMap::new();

    for (&outpoint_id, &true_wallet) in &truth.input_wallets {
        let Some(&pred_cluster) = decision.input_cluster.get(&outpoint_id) else {
            return Err(PrivacyEvalError::Schema(format!(
                "missing outpoint_id {outpoint_id} in clustering decision"
            )));
        };
        *pred_counts.entry(pred_cluster).or_insert(0) += 1;
        *true_counts.entry(true_wallet).or_insert(0) += 1;
        *cell_counts.entry((pred_cluster, true_wallet)).or_insert(0) += 1;
    }

    let n = truth.input_wallets.len();
    let tp_pairs: u64 = cell_counts.values().map(|&c| comb2(c)).sum();
    let pred_pairs: u64 = pred_counts.values().map(|&c| comb2(c)).sum();
    let true_pairs: u64 = true_counts.values().map(|&c| comb2(c)).sum();
    let total_pairs: u64 = comb2(n as u64);

    let fp_pairs = pred_pairs.saturating_sub(tp_pairs);
    let fn_pairs = true_pairs.saturating_sub(tp_pairs);

    let precision = if pred_pairs == 0 {
        1.0
    } else {
        (tp_pairs as f64) / (pred_pairs as f64)
    };
    let recall = if true_pairs == 0 {
        1.0
    } else {
        (tp_pairs as f64) / (true_pairs as f64)
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };

    let ari = if total_pairs == 0 {
        1.0
    } else {
        let expected = (pred_pairs as f64) * (true_pairs as f64) / (total_pairs as f64);
        let max_idx = 0.5 * ((pred_pairs as f64) + (true_pairs as f64));
        let denom = max_idx - expected;
        if denom.abs() < f64::EPSILON {
            if tp_pairs == true_pairs && fp_pairs == 0 && fn_pairs == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            ((tp_pairs as f64) - expected) / denom
        }
    };

    Ok(BlindClusteringScore {
        heuristic_label: decision.heuristic_label.clone(),
        total_inputs: n,
        true_clusters: true_counts.len(),
        predicted_clusters: pred_counts.len(),
        tp_pairs,
        fp_pairs,
        fn_pairs,
        precision,
        recall,
        f1,
        ari,
        multi_input_tx_count: decision.multi_input_tx_count,
        abstained_tx_count: decision.abstained_tx_count,
        tx_coverage: decision.tx_coverage,
        input_coverage: decision.input_coverage,
        observed_second_spend_outputs: decision.observed_second_spend_outputs,
    })
}

/// Hand-verifiable Fixture 1 (`Layout A × Delving #3881`): 2 wallets × 3 single-input spends
/// demonstrating the exact separation between leaf-blinding (`H2` on ECC path) and fixed SHRINCS
/// public key exposure (`H3` when the fallback leaf is opened).
#[derive(Debug, Clone)]
pub struct LayoutA3881Fixture {
    /// Ground-truth wallet labels (`outpoints 1..=3 -> wallet 0`, `outpoints 4..=6 -> wallet 1`).
    pub truth: GroundTruthLabels,
    /// Case A: Unblinded ECC spends revealing identical sibling SHRINCS leaf hash per wallet.
    pub unblinded_ecc_ledger: ObservableLedger,
    /// Case B: Blinded ECC spends (`<16B nonce> OP_DROP`) yielding 6 unique sibling leaf hashes.
    pub blinded_ecc_ledger: ObservableLedger,
    /// Case C: Blinded SHRINCS fallback spends revealing unique sibling hashes yet fixed 48B PKs.
    pub blinded_shrincs_ledger: ObservableLedger,
}

/// Builds hand-verifiable Fixture 1 (`Layout A × Delving #3881`, 6 inputs total, 2 wallets × 3).
///
/// Hand calculation:
/// - Total inputs `N = 6`, total pairs `C(6, 2) = 15`.
/// - Ground-truth same-wallet pairs: `C(3, 2) + C(3, 2) = 3 + 3 = 6` (`true_clusters = 2`).
/// - Unblinded ECC (`H2`): `TP = 6, FP = 0, FN = 0 -> Precision = 1.0, Recall = 1.0, ARI = 1.0`.
/// - Blinded ECC (`H2`): `TP = 0, FP = 0, FN = 6 -> Precision = 1.0, Recall = 0.0, ARI = 0.0` (6 singletons).
/// - Blinded SHRINCS (`H2`): `ARI = 0.0`, whereas (`H3`): `TP = 6, FP = 0, FN = 0 -> ARI = 1.0`.
pub fn build_layout_a_3881_fixture() -> LayoutA3881Fixture {
    let mut truth = GroundTruthLabels::default();
    let mut unblinded_ecc_txs = Vec::with_capacity(6);
    let mut blinded_ecc_txs = Vec::with_capacity(6);
    let mut blinded_shrincs_txs = Vec::with_capacity(6);

    for i in 0u64..6 {
        let outpoint_id = i + 1;
        let wallet_id = (i / 3) as u32; // 1..=3 -> wallet 0; 4..=6 -> wallet 1
        truth.input_wallets.insert(outpoint_id, wallet_id);

        let unblinded_sibling = [if wallet_id == 0 { 0xAA } else { 0xBB }; 32];
        let mut unique_sibling = [0xC0u8; 32];
        unique_sibling[0] = outpoint_id as u8;
        let fixed_shrincs_pk = [if wallet_id == 0 { 0x11 } else { 0x22 }; 48];

        let mk_tx = |sibling: [u8; 32], pk: Option<[u8; 48]>, kt: ObservableKeyType| ObservableTx {
            tx_id: outpoint_id,
            version: 2,
            locktime: 0,
            mined_height: 900_000 + outpoint_id as u32,
            feerate_sat_vb: 5.0,
            vbytes: 160,
            inputs: vec![ObservableInput {
                prev_outpoint_id: outpoint_id,
                prev_spk_id: 100 + outpoint_id,
                prev_script_kind: ScriptKind::P2mrWitnessV2,
                prev_value_sats: 100_000,
                sequence: 0xffff_fffe,
                control_block_sibling_hash: Some(sibling),
                revealed_shrincs_pk: pk,
                key_type: Some(kt),
                p2mr_merkle_depth: Some(1),
            }],
            outputs: vec![ObservableOutput {
                outpoint_id: 1_000 + outpoint_id,
                spk_id: 2_000 + outpoint_id,
                script_kind: ScriptKind::P2mrWitnessV2,
                value_sats: 99_200,
                second_spend: None,
            }],
        };

        unblinded_ecc_txs.push(mk_tx(unblinded_sibling, None, ObservableKeyType::P521));
        blinded_ecc_txs.push(mk_tx(unique_sibling, None, ObservableKeyType::P521));
        blinded_shrincs_txs.push(mk_tx(
            unique_sibling,
            Some(fixed_shrincs_pk),
            ObservableKeyType::Shrincs,
        ));
    }

    LayoutA3881Fixture {
        truth,
        unblinded_ecc_ledger: ObservableLedger {
            txs: unblinded_ecc_txs,
        },
        blinded_ecc_ledger: ObservableLedger {
            txs: blinded_ecc_txs,
        },
        blinded_shrincs_ledger: ObservableLedger {
            txs: blinded_shrincs_txs,
        },
    }
}

const fn comb2(n: u64) -> u64 {
    if n < 2 {
        0
    } else {
        n * (n - 1) / 2
    }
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

    #[test]
    fn fixture1_layout_a_3881_matches_exact_hand_calculations() {
        let f = build_layout_a_3881_fixture();

        // Case A: Unblinded ECC spends -> H2 recovers exact ground truth (ARI = 1.0).
        let d_unblinded =
            run_blind_heuristic(&f.unblinded_ecc_ledger, BlindHeuristic::P2mrSiblingHash);
        let s_unblinded = score_clustering(&d_unblinded, &f.truth).expect("exact population");
        assert_eq!(s_unblinded.total_inputs, 6);
        assert_eq!(s_unblinded.true_clusters, 2);
        assert_eq!(s_unblinded.predicted_clusters, 2);
        assert_eq!(s_unblinded.tp_pairs, 6);
        assert_eq!(s_unblinded.fp_pairs, 0);
        assert_eq!(s_unblinded.fn_pairs, 0);
        assert!((s_unblinded.ari - 1.0).abs() < 1e-12);

        // Case B: Blinded ECC spends -> H2 finds zero links (ARI = 0.0, 6 singletons).
        let d_blinded_ecc =
            run_blind_heuristic(&f.blinded_ecc_ledger, BlindHeuristic::P2mrSiblingHash);
        let s_blinded_ecc = score_clustering(&d_blinded_ecc, &f.truth).expect("exact population");
        assert_eq!(s_blinded_ecc.predicted_clusters, 6);
        assert_eq!(s_blinded_ecc.tp_pairs, 0);
        assert_eq!(s_blinded_ecc.fp_pairs, 0);
        assert_eq!(s_blinded_ecc.fn_pairs, 6);
        assert!((s_blinded_ecc.recall - 0.0).abs() < 1e-12);
        assert!((s_blinded_ecc.ari - 0.0).abs() < 1e-12);

        // Case C: Blinded SHRINCS spends -> H2 stays at ARI = 0.0, but H3 links fixed 48B PKs (ARI = 1.0).
        let d_shrincs_h2 =
            run_blind_heuristic(&f.blinded_shrincs_ledger, BlindHeuristic::P2mrSiblingHash);
        let s_shrincs_h2 = score_clustering(&d_shrincs_h2, &f.truth).expect("exact population");
        assert!((s_shrincs_h2.ari - 0.0).abs() < 1e-12);

        let d_shrincs_h3 = run_blind_heuristic(
            &f.blinded_shrincs_ledger,
            BlindHeuristic::ShrincsPubkeyReuse,
        );
        let s_shrincs_h3 = score_clustering(&d_shrincs_h3, &f.truth).expect("exact population");
        assert_eq!(s_shrincs_h3.predicted_clusters, 2);
        assert_eq!(s_shrincs_h3.tp_pairs, 6);
        assert_eq!(s_shrincs_h3.fp_pairs, 0);
        assert!((s_shrincs_h3.ari - 1.0).abs() < 1e-12);
    }

    #[test]
    fn scorer_rejects_dropped_inputs_population_mismatch() {
        let f = build_layout_a_3881_fixture();
        let mut decision = run_blind_heuristic(&f.blinded_ecc_ledger, BlindHeuristic::CiohNaive);
        decision.input_cluster.remove(&6);
        let err = score_clustering(&decision, &f.truth).expect_err("must reject dropped input");
        assert!(err.to_string().contains("population mismatch"));
    }

    #[test]
    fn pr4_aware_abstains_while_naive_commits_fp_merges_and_hop2_tracks_horizon() {
        // One 4-input PR #4 tx containing 2 inputs from wallet 0 (both P521 depth 1) and 2 inputs
        // from wallet 1 (one P521 depth 1, one Shrincs depth 2).
        let mut truth = GroundTruthLabels::default();
        truth.input_wallets.insert(1, 0);
        truth.input_wallets.insert(2, 0);
        truth.input_wallets.insert(3, 1);
        truth.input_wallets.insert(4, 1);

        let make_ledger = |spends: [Option<ObservableSecondSpend>; 4]| ObservableLedger {
            txs: vec![ObservableTx {
                tx_id: 1,
                version: 2,
                locktime: 0,
                mined_height: 900_010,
                feerate_sat_vb: 5.0,
                vbytes: 460,
                inputs: (1u64..=4)
                    .map(|id| ObservableInput {
                        prev_outpoint_id: id,
                        prev_spk_id: id,
                        prev_script_kind: ScriptKind::SegwitV0P2wpkh,
                        prev_value_sats: 100_000,
                        sequence: 1_000 + id as u32,
                        control_block_sibling_hash: None,
                        revealed_shrincs_pk: None,
                        key_type: None,
                        p2mr_merkle_depth: None,
                    })
                    .collect(),
                outputs: (0..4)
                    .map(|idx| ObservableOutput {
                        outpoint_id: 100 + idx as u64,
                        spk_id: 100 + idx as u64,
                        script_kind: ScriptKind::P2mrWitnessV2,
                        value_sats: 99_400,
                        second_spend: spends[idx],
                    })
                    .collect(),
            }],
        };

        // Horizon 0% spent: naive links all 6 pairs (2 TP, 4 FP); pr4-aware abstains (0 FP, 0% cov).
        let l0 = make_ledger([None, None, None, None]);
        let s_naive =
            score_clustering(&run_blind_heuristic(&l0, BlindHeuristic::CiohNaive), &truth)
                .expect("ok");
        assert_eq!(s_naive.tp_pairs, 2);
        assert_eq!(s_naive.fp_pairs, 4);
        assert!((s_naive.tx_coverage - 1.0).abs() < 1e-12);

        let s_aware = score_clustering(
            &run_blind_heuristic(
                &l0,
                BlindHeuristic::CiohPr4Aware {
                    max_pair_fee_sats: 5_000,
                },
            ),
            &truth,
        )
        .expect("ok");
        assert_eq!(s_aware.tp_pairs, 0);
        assert_eq!(s_aware.fp_pairs, 0);
        assert!((s_aware.tx_coverage - 0.0).abs() < 1e-12);

        // Horizon 100% spent: inputs 1, 2 (wallet 0) and 3 (wallet 1) reveal (P521, 1); input 4
        // reveals (Shrincs, 2). Hop-2 links {1, 2, 3} -> 1 TP (1,2) and 2 FP (1,3), (2,3).
        let c_p521 = Some(ObservableSecondSpend {
            key_type: ObservableKeyType::P521,
            p2mr_merkle_depth: 1,
        });
        let c_shrincs = Some(ObservableSecondSpend {
            key_type: ObservableKeyType::Shrincs,
            p2mr_merkle_depth: 2,
        });
        let l100 = make_ledger([c_p521, c_p521, c_p521, c_shrincs]);
        let s_hop2 = score_clustering(
            &run_blind_heuristic(
                &l100,
                BlindHeuristic::CiohPr4Hop2CohortRefined {
                    max_pair_fee_sats: 5_000,
                },
            ),
            &truth,
        )
        .expect("ok");
        assert_eq!(s_hop2.tp_pairs, 1);
        assert_eq!(s_hop2.fp_pairs, 2);
        assert_eq!(s_hop2.observed_second_spend_outputs, 4);
    }
}
