//! Classical and PQ-specific chain-analysis clustering heuristics evaluated against exact
//! ground truth (`Precision`, `Recall`, `F1`, `Adjusted Rand Index`, and `FP Merge Rate`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::model::{ScriptKind, SimLedger, TxGroundTruthKind, WaystoneKeyType};

/// Selectable chain-analysis clustering heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeuristicKind {
    /// `H1`: Classic Multi-Input / Common Input Ownership Heuristic (CIOH).
    CiohMultiInput,
    /// `H2`: P2MR Control-Block Sibling Tapleaf Hash clustering (`Delving #3338/203` Leak #1).
    P2mrSiblingHash,
    /// `H3`: Revealed 48-byte SHRINCS Public Key reuse clustering (`Delving #3338/203` Leak #2).
    ShrincsPubkeyReuse,
    /// Combined `H1 + H2 + H3`.
    CombinedCiohP2mrShrincs,
}

impl HeuristicKind {
    /// Short report identifier.
    pub const fn label(self) -> &'static str {
        match self {
            Self::CiohMultiInput => "H1-CIOH",
            Self::P2mrSiblingHash => "H2-P2MR-SiblingHash",
            Self::ShrincsPubkeyReuse => "H3-SHRINCS-Pubkey",
            Self::CombinedCiohP2mrShrincs => "H1+H2+H3-Combined",
        }
    }
}

/// Pairwise clustering & Adjusted Rand Index (ARI) metrics against ground-truth wallet IDs.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusteringMetrics {
    /// Total spent inputs evaluated.
    pub num_inputs: usize,
    /// Ground-truth wallet count.
    pub true_clusters: usize,
    /// Predicted cluster count.
    pub predicted_clusters: usize,
    /// Pairwise precision (`TP / (TP + FP)`). Returns `1.0` when `TP + FP == 0` (no merges made).
    pub precision: f64,
    /// Pairwise recall (`TP / (TP + FN)`).
    pub recall: f64,
    /// Pairwise F1 score.
    pub f1: f64,
    /// Hubert–Arabie Adjusted Rand Index (`1.0` = exact ground truth, `0.0` = chance).
    pub ari: f64,
    /// Number of false-positive cross-wallet input merges (`FP` pairs).
    pub false_positive_pairs: u64,
}

/// Evaluates `heuristic` over all inputs in `ledger` against ground-truth `prev_wallet_id`.
pub fn evaluate_clustering(ledger: &SimLedger, heuristic: HeuristicKind) -> ClusteringMetrics {
    // Assign each input in the ledger a sequential node index 0..N.
    let mut true_wallets: Vec<u32> = Vec::new();
    let mut tx_input_ranges: Vec<(usize, usize)> = Vec::with_capacity(ledger.txs.len());
    let mut flat_inputs = Vec::new();

    for tx in &ledger.txs {
        let start = flat_inputs.len();
        for inp in &tx.inputs {
            true_wallets.push(inp.prev_wallet_id);
            flat_inputs.push(inp);
        }
        tx_input_ranges.push((start, flat_inputs.len()));
    }

    let n = flat_inputs.len();
    let mut uf = UnionFind::new(n);

    // H1: Multi-input CIOH (link all inputs in the same transaction).
    if matches!(
        heuristic,
        HeuristicKind::CiohMultiInput | HeuristicKind::CombinedCiohP2mrShrincs
    ) {
        for (start, end) in tx_input_ranges {
            if end > start + 1 {
                for idx in (start + 1)..end {
                    uf.union(start, idx);
                }
            }
        }
    }

    // H2: Link any two inputs revealing the exact same P2MR control-block sibling tapleaf hash.
    if matches!(
        heuristic,
        HeuristicKind::P2mrSiblingHash | HeuristicKind::CombinedCiohP2mrShrincs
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

    // H3: Link any two inputs revealing the exact same 48-byte SHRINCS public key.
    if matches!(
        heuristic,
        HeuristicKind::ShrincsPubkeyReuse | HeuristicKind::CombinedCiohP2mrShrincs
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

    // Build contingency table n_ij = count of inputs in (predicted cluster i, true wallet j).
    let mut pred_counts: BTreeMap<usize, u64> = BTreeMap::new();
    let mut true_counts: BTreeMap<u32, u64> = BTreeMap::new();
    let mut cell_counts: BTreeMap<(usize, u32), u64> = BTreeMap::new();

    for (idx, &w) in true_wallets.iter().enumerate() {
        let root = uf.find(idx);
        *pred_counts.entry(root).or_insert(0) += 1;
        *true_counts.entry(w).or_insert(0) += 1;
        *cell_counts.entry((root, w)).or_insert(0) += 1;
    }

    let tp: u64 = cell_counts.values().map(|&c| comb2(c)).sum();
    let pred_pairs: u64 = pred_counts.values().map(|&c| comb2(c)).sum();
    let true_pairs: u64 = true_counts.values().map(|&c| comb2(c)).sum();
    let total_pairs: u64 = comb2(n as u64);

    let fp = pred_pairs.saturating_sub(tp);
    let fn_pairs = true_pairs.saturating_sub(tp);

    let precision = if pred_pairs == 0 {
        1.0
    } else {
        (tp as f64) / (pred_pairs as f64)
    };
    let recall = if true_pairs == 0 {
        1.0
    } else {
        (tp as f64) / (true_pairs as f64)
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };

    // Hubert-Arabie Adjusted Rand Index.
    let ari = if total_pairs == 0 {
        1.0
    } else {
        let expected = (pred_pairs as f64) * (true_pairs as f64) / (total_pairs as f64);
        let max_idx = 0.5 * ((pred_pairs as f64) + (true_pairs as f64));
        let denom = max_idx - expected;
        if denom.abs() < f64::EPSILON {
            if tp == true_pairs && fp == 0 && fn_pairs == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            ((tp as f64) - expected) / denom
        }
    };

    ClusteringMetrics {
        num_inputs: n,
        true_clusters: true_counts.len(),
        predicted_clusters: pred_counts.len(),
        precision,
        recall,
        f1,
        ari,
        false_positive_pairs: fp,
    }
}

/// Metrics for `H4`: separating sender vs receiver inputs in 2-party PayJoin transactions using
/// UXMSS stateful counter progression (`|c_i - c_j| == 1` identifies the 2 sequential sender inputs
/// vs the outlier receiver input).
#[derive(Debug, Clone, PartialEq)]
pub struct PayJoinSeparationMetrics {
    /// Total PayJoin transactions evaluated.
    pub total_payjoins: usize,
    /// Fraction where `H4` made a confident separation guess (not abstaining on ties).
    pub decisive_rate: f64,
    /// Exact sender/receiver partition accuracy across all PayJoins (chance for 3 inputs = 33.3%).
    pub exact_separation_accuracy: f64,
    /// Accuracy conditioned on decisive guesses.
    pub precision_when_decisive: f64,
}

/// Evaluates `H4` (UXMSS stateful counter progression) on 3-input 2-party PayJoin transactions.
pub fn evaluate_payjoin_separation(ledger: &SimLedger) -> PayJoinSeparationMetrics {
    let mut total = 0usize;
    let mut decisive = 0usize;
    let mut correct = 0usize;

    for tx in &ledger.txs {
        let TxGroundTruthKind::PayJoin {
            sender_wallet,
            receiver_wallet,
        } = tx.kind
        else {
            continue;
        };
        if tx.inputs.len() != 3 {
            continue;
        }
        total += 1;

        let c: Vec<i32> = tx
            .inputs
            .iter()
            .map(|inp| inp.shrincs_counter.map(i32::from).unwrap_or(-100))
            .collect();

        // Find the unique pair (i, j) whose counters are adjacent (|c[i] - c[j]| == 1) while the
        // 3rd input (k) is NOT adjacent to either — indicating (i, j) came from the same stateful
        // wallet signing two inputs sequentially!
        let mut candidate_receiver: Option<usize> = None;
        let mut ambiguous = false;
        for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            let pair_adj = (c[i] - c[j]).abs() == 1;
            let k_far = (c[k] - c[i]).abs() > 1 && (c[k] - c[j]).abs() > 1;
            if pair_adj && k_far {
                if candidate_receiver.is_some() {
                    ambiguous = true;
                } else {
                    candidate_receiver = Some(k);
                }
            }
        }

        if let (Some(pred_r), false) = (candidate_receiver, ambiguous) {
            decisive += 1;
            let r_ok = tx.inputs[pred_r].prev_wallet_id == receiver_wallet;
            let s_ok = tx
                .inputs
                .iter()
                .enumerate()
                .filter(|&(idx, _)| idx != pred_r)
                .all(|(_, inp)| inp.prev_wallet_id == sender_wallet);
            if r_ok && s_ok {
                correct += 1;
            }
        }
    }

    let decisive_rate = if total == 0 {
        0.0
    } else {
        (decisive as f64) / (total as f64)
    };
    let exact_separation_accuracy = if total == 0 {
        0.0
    } else {
        (correct as f64) / (total as f64)
    };
    let precision_when_decisive = if decisive == 0 {
        0.0
    } else {
        (correct as f64) / (decisive as f64)
    };

    PayJoinSeparationMetrics {
        total_payjoins: total,
        decisive_rate,
        exact_separation_accuracy,
        precision_when_decisive,
    }
}

/// Binary classification metrics for `H5` (recovery sweep detection: `stateless 0xff` + `12B OP_RETURN`).
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryClassificationMetrics {
    /// True positives.
    pub tp: usize,
    /// False positives.
    pub fp: usize,
    /// False negatives.
    pub fn_count: usize,
    /// True negatives.
    pub tn: usize,
    /// Precision (`TP / (TP + FP)`).
    pub precision: f64,
    /// Recall (`TP / (TP + FN)`).
    pub recall: f64,
    /// F1 score.
    pub f1: f64,
}

/// Evaluates `H5` (`Delving #3666` × `#3338/203`): flags a transaction as a Sjors recovery sweep
/// iff it has >= 1 stateless SHRINCS input (`leaf_height == 0xff`) AND a 12-byte `OP_RETURN` output
/// AND >= 1 P2MR change output.
pub fn evaluate_recovery_sweep_detection(ledger: &SimLedger) -> BinaryClassificationMetrics {
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_count = 0usize;
    let mut tn = 0usize;

    for tx in &ledger.txs {
        let is_true = matches!(tx.kind, TxGroundTruthKind::RecoverySweep);
        let has_stateless = tx.inputs.iter().any(|i| i.shrincs_is_stateless);
        let has_opret_12 = tx
            .outputs
            .iter()
            .any(|o| o.script_kind == ScriptKind::OpReturn && o.op_return_len == Some(12));
        let has_p2mr_out = tx
            .outputs
            .iter()
            .any(|o| o.script_kind == ScriptKind::P2mrWitnessV2);

        let predicted = has_stateless && has_opret_12 && has_p2mr_out;
        match (predicted, is_true) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_count += 1,
            (false, false) => tn += 1,
        }
    }

    let precision = if tp + fp == 0 {
        1.0
    } else {
        (tp as f64) / ((tp + fp) as f64)
    };
    let recall = if tp + fn_count == 0 {
        1.0
    } else {
        (tp as f64) / ((tp + fn_count) as f64)
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };

    BinaryClassificationMetrics {
        tp,
        fp,
        fn_count,
        tn,
        precision,
        recall,
        f1,
    }
}

/// Per-cohort summary for Waystone (`Delving #3789` post `#115`) spend-type fragmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct WaystoneCohortStats {
    /// Revealed Waystone key type.
    pub key_type: WaystoneKeyType,
    /// Revealed control-block Merkle depth (`None` when aggregated across depths).
    pub merkle_depth: Option<u8>,
    /// Number of P2MR inputs observed in this cohort.
    pub input_count: usize,
    /// Distinct ground-truth wallets present in this cohort (true cohort anonymity set).
    pub distinct_wallets: usize,
    /// Fraction of all P2MR inputs falling into this cohort.
    pub input_share: f64,
}

/// Ecosystem anonymity-set fragmentation report quantifying `H6` (Waystone spend-type + Merkle
/// depth fingerprinting).
#[derive(Debug, Clone, PartialEq)]
pub struct WaystoneFragmentationReport {
    /// Total P2MR inputs evaluated.
    pub total_p2mr_inputs: usize,
    /// Total distinct ground-truth wallets across all P2MR inputs (uniform baseline anonymity set).
    pub total_wallets: usize,
    /// Number of distinct observed key-type cohorts (`1..=6`).
    pub key_type_cohorts: usize,
    /// Number of distinct observed `(key_type, merkle_depth)` cohorts.
    pub key_and_depth_cohorts: usize,
    /// Shannon entropy (bits) of the key-type distribution (`0.0` = uniform, `log2(6)=2.585` = max split).
    pub key_type_entropy_bits: f64,
    /// Shannon entropy (bits) of the joint `(key_type, merkle_depth)` distribution.
    pub key_and_depth_entropy_bits: f64,
    /// Input-weighted mean wallet anonymity set under key-type observation alone.
    pub mean_wallet_anon_set_by_key_type: f64,
    /// Input-weighted mean wallet anonymity set under joint `(key_type, merkle_depth)` observation.
    pub mean_wallet_anon_set_by_key_and_depth: f64,
    /// Smallest (worst-case minority) wallet anonymity set across `(key_type, merkle_depth)` cohorts.
    pub min_cohort_wallets: usize,
    /// Fraction of uniform baseline anonymity set lost on average (`1 - mean_anon / total_wallets`).
    pub anonymity_loss_pct: f64,
    /// Detailed breakdown per `WaystoneKeyType`.
    pub cohorts_by_key_type: Vec<WaystoneCohortStats>,
    /// Detailed breakdown per `(WaystoneKeyType, merkle_depth)`.
    pub cohorts_by_key_and_depth: Vec<WaystoneCohortStats>,
}

/// Evaluates `H6`: quantifies Waystone (`Delving #3789` post `#115`) anonymity-set fragmentation
/// caused by spends revealing both [`WaystoneKeyType`] and P2MR control-block Merkle depth.
pub fn evaluate_waystone_fragmentation(ledger: &SimLedger) -> WaystoneFragmentationReport {
    let mut total_p2mr_inputs = 0usize;
    let mut all_wallets: BTreeSet<u32> = BTreeSet::new();
    let mut by_key: BTreeMap<WaystoneKeyType, (usize, BTreeSet<u32>)> = BTreeMap::new();
    let mut by_key_depth: BTreeMap<(WaystoneKeyType, u8), (usize, BTreeSet<u32>)> = BTreeMap::new();

    for tx in &ledger.txs {
        for inp in &tx.inputs {
            if let Some(kt) = inp.waystone_key_type {
                total_p2mr_inputs += 1;
                all_wallets.insert(inp.prev_wallet_id);

                let e_k = by_key.entry(kt).or_default();
                e_k.0 += 1;
                e_k.1.insert(inp.prev_wallet_id);

                let depth = inp.p2mr_merkle_depth.unwrap_or(0);
                let e_kd = by_key_depth.entry((kt, depth)).or_default();
                e_kd.0 += 1;
                e_kd.1.insert(inp.prev_wallet_id);
            }
        }
    }

    let total_wallets = all_wallets.len();
    let mut key_type_entropy_bits = 0.0;
    let mut weighted_wallets_key = 0.0;
    let mut cohorts_by_key_type = Vec::with_capacity(by_key.len());

    for (kt, (cnt, wallets)) in &by_key {
        let p = (*cnt as f64) / (total_p2mr_inputs.max(1) as f64);
        if p > 0.0 {
            key_type_entropy_bits -= p * p.log2();
        }
        weighted_wallets_key += p * (wallets.len() as f64);
        cohorts_by_key_type.push(WaystoneCohortStats {
            key_type: *kt,
            merkle_depth: None,
            input_count: *cnt,
            distinct_wallets: wallets.len(),
            input_share: p,
        });
    }

    let mut key_and_depth_entropy_bits = 0.0;
    let mut weighted_wallets_kd = 0.0;
    let mut min_cohort_wallets = usize::MAX;
    let mut cohorts_by_key_and_depth = Vec::with_capacity(by_key_depth.len());

    for ((kt, depth), (cnt, wallets)) in &by_key_depth {
        let p = (*cnt as f64) / (total_p2mr_inputs.max(1) as f64);
        if p > 0.0 {
            key_and_depth_entropy_bits -= p * p.log2();
        }
        weighted_wallets_kd += p * (wallets.len() as f64);
        min_cohort_wallets = min_cohort_wallets.min(wallets.len());
        cohorts_by_key_and_depth.push(WaystoneCohortStats {
            key_type: *kt,
            merkle_depth: Some(*depth),
            input_count: *cnt,
            distinct_wallets: wallets.len(),
            input_share: p,
        });
    }
    if min_cohort_wallets == usize::MAX {
        min_cohort_wallets = 0;
    }

    let anonymity_loss_pct = if total_wallets == 0 {
        0.0
    } else {
        100.0 * (1.0 - weighted_wallets_kd / (total_wallets as f64))
    };

    WaystoneFragmentationReport {
        total_p2mr_inputs,
        total_wallets,
        key_type_cohorts: by_key.len(),
        key_and_depth_cohorts: by_key_depth.len(),
        key_type_entropy_bits,
        key_and_depth_entropy_bits,
        mean_wallet_anon_set_by_key_type: weighted_wallets_key,
        mean_wallet_anon_set_by_key_and_depth: weighted_wallets_kd,
        min_cohort_wallets,
        anonymity_loss_pct,
        cohorts_by_key_type,
        cohorts_by_key_and_depth,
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
    use crate::simulator::simulate_waystone_ecosystem_fragmentation;

    #[test]
    fn waystone_six_key_split_quantifiably_reduces_anonymity_set() {
        let base = simulate_waystone_ecosystem_fragmentation(120, 5, true, 0x2026_1220);
        let split = simulate_waystone_ecosystem_fragmentation(120, 5, false, 0x2026_1220);

        let r_base = evaluate_waystone_fragmentation(&base);
        let r_split = evaluate_waystone_fragmentation(&split);

        assert_eq!(r_base.key_type_cohorts, 1);
        assert_eq!(r_base.total_wallets, 120);
        assert!((r_base.anonymity_loss_pct - 0.0).abs() < 1e-9);

        assert_eq!(r_split.key_type_cohorts, 6);
        assert!(r_split.key_and_depth_cohorts > 6);
        assert!(r_split.key_type_entropy_bits > 1.5);
        assert!(r_split.mean_wallet_anon_set_by_key_and_depth < 40.0);
        assert!(r_split.min_cohort_wallets < 10);
        assert!(r_split.anonymity_loss_pct > 70.0);
    }
}
