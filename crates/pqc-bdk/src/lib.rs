//! BDK (`bdk_chain`) integration for P2MR + P-521 + SHRINCS wallets.
//!
//! Connects directly to our clean upstream `forks/bdk/crates/chain` (`bdk_chain`) via
//! [`P2mrTxOutIndex`], which implements [`bdk_chain::Indexer`] over
//! [`bdk_chain::spk_txout::SpkTxOutIndex`]:
//!
//! - **Layout A (Watch-Only Hybrid):** derives blinded P2MR scripts strictly from P-521 `xpk` +
//!   static SHRINCS pubkey with lookahead replenishment.
//! - **Layout B (Hardened SHRINCS Recovery Sub-Accounts):** detects authenticated 12-byte
//!   `OP_RETURN` announcements inside `index_tx`, widens the tracked script set dynamically,
//!   overrides [`bdk_chain::Indexer::rescan`] for fixed-point convergence over out-of-order
//!   `TxGraph` walks, and drives [`RecoverySubaccountTracker`] confirmation / reorg transitions
//!   from [`bdk_chain::local_chain::LocalChain`].
//! - **Counter State Isolation:** [`P2mrIndexChangeSet`] stores ONLY chain-recoverable discovery
//!   state (last revealed indexes and discovered sub-account announcements). Monotonic SHRINCS
//!   counters remain strictly isolated inside [`pqc_state::ShrincsCounterStore`].

use std::collections::BTreeMap;

use bdk_chain::indexer::spk_txout::SpkTxOutIndex;
use bdk_chain::local_chain::LocalChain;
use bdk_chain::tx_graph::TxGraph;
use bdk_chain::{CanonicalParams, CanonicalReason, ConfirmationBlockTime, Indexer, Merge};
use bitcoin::hashes::Hash;
use bitcoin::{OutPoint, ScriptBuf, Transaction, TxOut, Txid};
use pqc_kdf::DerivationKdf;
use pqc_mskd::{AnnouncementKey, RecoverySubaccountTracker, SubaccountId};
use pqc_p2mr::{
    parse_announcement_script, DerivedP2mrOutput, HardenedRecoveryAccount, P2mrError,
    WatchOnlyHybridAccount,
};

/// Default lookahead gap maintained above the highest revealed index per chain.
pub const DEFAULT_P2MR_LOOKAHEAD: u32 = 20;

/// Unique script index key stored inside `bdk_chain::SpkTxOutIndex<P2mrSpkId>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum P2mrSpkId {
    /// Layout A watch-only hybrid P2MR output (`is_change`, derivation `index`).
    LayoutA {
        /// `false` for receive (`0`), `true` for change (`1`).
        is_change: bool,
        /// Address derivation index.
        index: u32,
    },
    /// Layout B hardened SHRINCS recovery sub-account output.
    LayoutB {
        /// 62-bit recovery sub-account `(g1', g2')`.
        subaccount: SubaccountId,
        /// `false` for receive (`0'`), `true` for change (`1'`).
        is_change: bool,
        /// Hardened address index.
        index: u32,
    },
}

/// Chain-recoverable changeset emitted by [`P2mrTxOutIndex`].
///
/// Intentionally excludes SHRINCS stateful signing counters (which live solely in `pqc-state`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct P2mrIndexChangeSet {
    /// Highest revealed index per Layout A branch (`is_change -> last_revealed`).
    pub layout_a_last_revealed: BTreeMap<bool, u32>,
    /// Recovery sub-accounts discovered from authenticated on-chain `OP_RETURN` announcements.
    pub discovered_subaccounts: BTreeMap<SubaccountId, Txid>,
    /// Highest revealed index per Layout B `(subaccount, is_change)`.
    pub layout_b_last_revealed: BTreeMap<(SubaccountId, bool), u32>,
}

impl Merge for P2mrIndexChangeSet {
    fn merge(&mut self, other: Self) {
        for (k, v) in other.layout_a_last_revealed {
            self.layout_a_last_revealed
                .entry(k)
                .and_modify(|cur| *cur = (*cur).max(v))
                .or_insert(v);
        }
        for (sub, txid) in other.discovered_subaccounts {
            self.discovered_subaccounts.entry(sub).or_insert(txid);
        }
        for (k, v) in other.layout_b_last_revealed {
            self.layout_b_last_revealed
                .entry(k)
                .and_modify(|cur| *cur = (*cur).max(v))
                .or_insert(v);
        }
    }

    fn is_empty(&self) -> bool {
        self.layout_a_last_revealed.is_empty()
            && self.discovered_subaccounts.is_empty()
            && self.layout_b_last_revealed.is_empty()
    }
}

/// Scheme-agnostic P2MR [`bdk_chain::Indexer`] supporting Layout A watch-only lookahead and
/// Layout B automatic `OP_RETURN` recovery sub-account discovery.
pub struct P2mrTxOutIndex<K: DerivationKdf + Clone> {
    kdf: K,
    lookahead: u32,
    spk_index: SpkTxOutIndex<P2mrSpkId>,
    derived_outputs: BTreeMap<P2mrSpkId, DerivedP2mrOutput>,

    layout_a: Option<WatchOnlyHybridAccount>,
    layout_a_last_revealed: BTreeMap<bool, u32>,
    layout_a_stored_up_to: BTreeMap<bool, u32>,

    layout_b: Option<(HardenedRecoveryAccount, AnnouncementKey)>,
    discovered_subaccounts: BTreeMap<SubaccountId, Txid>,
    layout_b_last_revealed: BTreeMap<(SubaccountId, bool), u32>,
    layout_b_stored_up_to: BTreeMap<(SubaccountId, bool), u32>,
}

impl<K: DerivationKdf + Clone> P2mrTxOutIndex<K> {
    /// Creates an empty [`P2mrTxOutIndex`] with `lookahead` gap per keychain.
    pub fn new(kdf: K, lookahead: u32) -> Self {
        Self {
            kdf,
            lookahead,
            spk_index: SpkTxOutIndex::default(),
            derived_outputs: BTreeMap::new(),
            layout_a: None,
            layout_a_last_revealed: BTreeMap::new(),
            layout_a_stored_up_to: BTreeMap::new(),
            layout_b: None,
            discovered_subaccounts: BTreeMap::new(),
            layout_b_last_revealed: BTreeMap::new(),
            layout_b_stored_up_to: BTreeMap::new(),
        }
    }

    /// Attaches a Layout A watch-only hybrid account and populates its initial lookahead window.
    pub fn with_layout_a(mut self, account: WatchOnlyHybridAccount) -> Result<Self, P2mrError> {
        self.layout_a = Some(account);
        self.replenish_layout_a(false)?;
        self.replenish_layout_a(true)?;
        Ok(self)
    }

    /// Attaches a Layout B hardened recovery account (seeding genesis `0'/0'` lookahead).
    pub fn with_layout_b(
        mut self,
        account: HardenedRecoveryAccount,
        announcement_key: AnnouncementKey,
    ) -> Result<Self, P2mrError> {
        self.layout_b = Some((account, announcement_key));
        self.ensure_layout_b_subaccount_lookahead(SubaccountId::GENESIS)?;
        Ok(self)
    }

    /// Explicitly tracks a locally generated recovery sub-account (e.g., before its announcement
    /// confirms) so change sent to `(g1', g2')` is indexed immediately.
    pub fn track_local_subaccount(&mut self, subaccount: SubaccountId) -> Result<(), P2mrError> {
        self.ensure_layout_b_subaccount_lookahead(subaccount)
    }

    /// Reveals the next unused Layout A address on `(is_change)` and returns its index, derived
    /// output, and changeset.
    pub fn reveal_next_layout_a(
        &mut self,
        is_change: bool,
    ) -> Result<(u32, DerivedP2mrOutput, P2mrIndexChangeSet), P2mrError> {
        let next = self
            .layout_a_last_revealed
            .get(&is_change)
            .map(|n| n.saturating_add(1))
            .unwrap_or(0);
        self.layout_a_last_revealed.insert(is_change, next);
        self.replenish_layout_a(is_change)?;

        let id = P2mrSpkId::LayoutA {
            is_change,
            index: next,
        };
        let out = self
            .derived_outputs
            .get(&id)
            .cloned()
            .ok_or_else(|| P2mrError::ScriptPush("Layout A not configured".into()))?;

        let mut cs = P2mrIndexChangeSet::default();
        cs.layout_a_last_revealed.insert(is_change, next);
        Ok((next, out, cs))
    }

    /// Reveals the next unused Layout B address on `(subaccount, is_change)`.
    pub fn reveal_next_layout_b(
        &mut self,
        subaccount: SubaccountId,
        is_change: bool,
    ) -> Result<(u32, DerivedP2mrOutput, P2mrIndexChangeSet), P2mrError> {
        let next = self
            .layout_b_last_revealed
            .get(&(subaccount, is_change))
            .map(|n| n.saturating_add(1))
            .unwrap_or(0);
        self.layout_b_last_revealed
            .insert((subaccount, is_change), next);
        self.replenish_layout_b(subaccount, is_change)?;

        let id = P2mrSpkId::LayoutB {
            subaccount,
            is_change,
            index: next,
        };
        let out = self
            .derived_outputs
            .get(&id)
            .cloned()
            .ok_or_else(|| P2mrError::ScriptPush("Layout B not configured".into()))?;

        let mut cs = P2mrIndexChangeSet::default();
        cs.layout_b_last_revealed
            .insert((subaccount, is_change), next);
        Ok((next, out, cs))
    }

    /// Returns a reference to the underlying `bdk_chain::SpkTxOutIndex`.
    pub fn spk_index(&self) -> &SpkTxOutIndex<P2mrSpkId> {
        &self.spk_index
    }

    /// Returns the full derived P2MR metadata (tree + key origins) for an indexed [`P2mrSpkId`].
    pub fn derived_output(&self, id: &P2mrSpkId) -> Option<&DerivedP2mrOutput> {
        self.derived_outputs.get(id)
    }

    /// Returns all recovery sub-accounts discovered from authenticated `OP_RETURN` announcements.
    pub fn discovered_subaccounts(&self) -> &BTreeMap<SubaccountId, Txid> {
        &self.discovered_subaccounts
    }

    /// Synchronizes [`RecoverySubaccountTracker`] confirmation depth and reorg status against a
    /// real `bdk_chain::LocalChain` + `TxGraph<ConfirmationBlockTime>`.
    pub fn sync_recovery_tracker(
        &self,
        tracker: &mut RecoverySubaccountTracker,
        graph: &TxGraph<ConfirmationBlockTime>,
        chain: &LocalChain,
    ) {
        let chain_tip = chain.tip().block_id();
        let tip_height = chain_tip.height;

        // Register all discovered historical sub-accounts.
        for &sub in self.discovered_subaccounts.keys() {
            let _ = tracker.record_discovered(sub);
        }

        let own = tracker.own_subaccount();
        if own.is_genesis() {
            return;
        }

        if let Some(&ann_txid) = self.discovered_subaccounts.get(&own) {
            let task = graph.canonical_task(chain_tip, CanonicalParams::default());
            let view = chain.canonicalize(task);
            let confirmed_height = view.txs().find_map(|ctx| {
                if ctx.txid == ann_txid {
                    match ctx.pos {
                        CanonicalReason::Anchor { anchor, .. } => Some(anchor.block_id.height),
                        _ => None,
                    }
                } else {
                    None
                }
            });

            if let Some(height) = confirmed_height {
                tracker.record_own_announcement_confirmed(height, tip_height);
            } else if tracker.can_issue_receive_address()
                || matches!(
                    tracker.state(own),
                    Some(pqc_mskd::SubaccountState::Announced { .. })
                )
            {
                // Previously seen announcement is no longer confirmed in the active chain tip
                // (e.g., evicted by a reorg) -> halt receive address issuance immediately!
                tracker.on_announcement_reorged();
            }
        }
    }

    fn detect_announcement(&self, tx: &Transaction) -> Option<SubaccountId> {
        let (_, ann_key) = self.layout_b.as_ref()?;
        let first_in = tx.input.first()?;
        let prev_txid = first_in.previous_output.txid.to_byte_array();
        let prev_vout = first_in.previous_output.vout;

        for out in &tx.output {
            if let Some(payload) = parse_announcement_script(&out.script_pubkey) {
                if let Some(sub) = ann_key.try_decode_announcement(&payload, &prev_txid, prev_vout)
                {
                    return Some(sub);
                }
            }
        }
        None
    }

    fn replenish_layout_a(&mut self, is_change: bool) -> Result<(), P2mrError> {
        let Some(account) = self.layout_a.clone() else {
            return Ok(());
        };
        let target = self
            .layout_a_last_revealed
            .get(&is_change)
            .map(|n| n.saturating_add(self.lookahead))
            .unwrap_or(self.lookahead);
        let start = self
            .layout_a_stored_up_to
            .get(&is_change)
            .map(|n| n.saturating_add(1))
            .unwrap_or(0);

        for idx in start..=target {
            let out = account.derive_output(&self.kdf, is_change, idx)?;
            let spk: ScriptBuf = out.script_pubkey().clone();
            let id = P2mrSpkId::LayoutA {
                is_change,
                index: idx,
            };
            self.spk_index.insert_spk(id, spk);
            self.derived_outputs.insert(id, out);
            self.layout_a_stored_up_to.insert(is_change, idx);
        }
        Ok(())
    }

    fn ensure_layout_b_subaccount_lookahead(
        &mut self,
        subaccount: SubaccountId,
    ) -> Result<(), P2mrError> {
        self.replenish_layout_b(subaccount, false)?;
        self.replenish_layout_b(subaccount, true)?;
        Ok(())
    }

    fn replenish_layout_b(
        &mut self,
        subaccount: SubaccountId,
        is_change: bool,
    ) -> Result<(), P2mrError> {
        let Some((account, _)) = self.layout_b.as_ref().cloned() else {
            return Ok(());
        };
        let key = (subaccount, is_change);
        let target = self
            .layout_b_last_revealed
            .get(&key)
            .map(|n| n.saturating_add(self.lookahead))
            .unwrap_or(self.lookahead);
        let start = self
            .layout_b_stored_up_to
            .get(&key)
            .map(|n| n.saturating_add(1))
            .unwrap_or(0);

        for idx in start..=target {
            let out = account.derive_shrincs_only_output(&self.kdf, subaccount, is_change, idx)?;
            let spk: ScriptBuf = out.script_pubkey().clone();
            let id = P2mrSpkId::LayoutB {
                subaccount,
                is_change,
                index: idx,
            };
            self.spk_index.insert_spk(id, spk);
            self.derived_outputs.insert(id, out);
            self.layout_b_stored_up_to.insert(key, idx);
        }
        Ok(())
    }

    fn bump_revealed_for_matched(&mut self, matched: P2mrSpkId, cs: &mut P2mrIndexChangeSet) {
        match matched {
            P2mrSpkId::LayoutA { is_change, index } => {
                let entry = self.layout_a_last_revealed.entry(is_change).or_insert(0);
                if index >= *entry {
                    *entry = index;
                    cs.layout_a_last_revealed.insert(is_change, index);
                    let _ = self.replenish_layout_a(is_change);
                }
            }
            P2mrSpkId::LayoutB {
                subaccount,
                is_change,
                index,
            } => {
                let key = (subaccount, is_change);
                let entry = self.layout_b_last_revealed.entry(key).or_insert(0);
                if index >= *entry {
                    *entry = index;
                    cs.layout_b_last_revealed.insert(key, index);
                    let _ = self.replenish_layout_b(subaccount, is_change);
                }
            }
        }
    }
}

impl<K: DerivationKdf + Clone> Indexer for P2mrTxOutIndex<K> {
    type ChangeSet = P2mrIndexChangeSet;

    fn index_txout(&mut self, outpoint: OutPoint, txout: &TxOut) -> Self::ChangeSet {
        let mut cs = P2mrIndexChangeSet::default();
        if let Some(&matched) = self.spk_index.scan_txout(outpoint, txout) {
            self.bump_revealed_for_matched(matched, &mut cs);
        }
        cs
    }

    fn index_tx(&mut self, tx: &Transaction) -> Self::ChangeSet {
        let mut cs = P2mrIndexChangeSet::default();

        // Step 1: Detect authenticated 12-byte OP_RETURN recovery sub-account announcements FIRST,
        // widening our tracked script set before scanning this transaction's outputs (so change
        // sent to the newly announced sub-account in the SAME transaction is indexed immediately!).
        if let Some(sub) = self.detect_announcement(tx) {
            let txid = tx.compute_txid();
            let is_new = !self.discovered_subaccounts.contains_key(&sub);
            self.discovered_subaccounts.entry(sub).or_insert(txid);
            if is_new {
                cs.discovered_subaccounts.insert(sub, txid);
                let _ = self.ensure_layout_b_subaccount_lookahead(sub);
            }
        }

        // Step 2: Scan all outputs against SpkTxOutIndex and replenish lookahead on hits.
        let txid = tx.compute_txid();
        for (vout, txout) in tx.output.iter().enumerate() {
            let op = OutPoint::new(txid, vout as u32);
            if let Some(&matched) = self.spk_index.scan_txout(op, txout) {
                self.bump_revealed_for_matched(matched, &mut cs);
            }
        }
        cs
    }

    fn apply_changeset(&mut self, changeset: Self::ChangeSet) {
        for (is_change, idx) in changeset.layout_a_last_revealed {
            self.layout_a_last_revealed
                .entry(is_change)
                .and_modify(|cur| *cur = (*cur).max(idx))
                .or_insert(idx);
            let _ = self.replenish_layout_a(is_change);
        }
        for (sub, txid) in changeset.discovered_subaccounts {
            self.discovered_subaccounts.entry(sub).or_insert(txid);
            let _ = self.ensure_layout_b_subaccount_lookahead(sub);
        }
        for ((sub, is_change), idx) in changeset.layout_b_last_revealed {
            self.layout_b_last_revealed
                .entry((sub, is_change))
                .and_modify(|cur| *cur = (*cur).max(idx))
                .or_insert(idx);
            let _ = self.replenish_layout_b(sub, is_change);
        }
    }

    fn initial_changeset(&self) -> Self::ChangeSet {
        P2mrIndexChangeSet {
            layout_a_last_revealed: self.layout_a_last_revealed.clone(),
            discovered_subaccounts: self.discovered_subaccounts.clone(),
            layout_b_last_revealed: self.layout_b_last_revealed.clone(),
        }
    }

    fn is_tx_relevant(&self, tx: &Transaction) -> bool {
        self.spk_index.is_relevant(tx) || self.detect_announcement(tx).is_some()
    }

    /// Fixed-point rescan: re-walks `graph` whenever a pass discovers new recovery sub-accounts
    /// or widens lookahead, guaranteeing that out-of-order transactions paying to a newly
    /// discovered `(g1', g2')` sub-account are always indexed.
    fn rescan<A>(&mut self, graph: &TxGraph<A>) -> Self::ChangeSet {
        let mut total = P2mrIndexChangeSet::default();
        loop {
            let prev_sub_count = self.discovered_subaccounts.len();
            let prev_txout_count = self.spk_index.txouts().count();

            let mut pass = P2mrIndexChangeSet::default();
            for tx in graph.full_txs() {
                pass.merge(self.index_tx(&tx));
            }
            for (op, txout) in graph.floating_txouts() {
                pass.merge(self.index_txout(op, txout));
            }
            total.merge(pass);

            let grew = self.discovered_subaccounts.len() > prev_sub_count
                || self.spk_index.txouts().count() > prev_txout_count;
            if !grew {
                break;
            }
        }
        total
    }
}
