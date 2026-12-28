//! End-to-end in-memory integration tests against `forks/bdk` (`bdk_chain`).
//!
//! Covers Layout A watch-only indexing, leaf blinding, and PSBT PR #6 ECC spends, as well as
//! Layout B seed restore, stateless sweep with 12B authenticated `OP_RETURN`, `IndexedTxGraph`
//! `Indexer::rescan` out-of-order discovery, `LocalChain` 6-conf activation, reorg halt, and
//! stateful spending on the restored device's new sub-account.

use bdk_chain::local_chain::LocalChain;
use bdk_chain::{BlockId, ConfirmationBlockTime, IndexedTxGraph, Merge};
use bitcoin::absolute::LockTime;
use bitcoin::hashes::Hash;
use bitcoin::transaction::Version;
use bitcoin::{
    Amount, BlockHash, OutPoint, Psbt, ScriptBuf, Sequence, Transaction, TxIn, TxOut, Witness,
};
use pqc_bdk::{P2mrSpkId, P2mrTxOutIndex, DEFAULT_P2MR_LOOKAHEAD};
use pqc_kdf::HkdfSha512Kdf;
use pqc_mskd::{
    AnnouncementKey, DerivationPath, ExtendedSecretKey, KeyOrigin, MasterFingerprintKind,
    RecoverySubaccountTracker, SigningPolicy, SubaccountId, SubaccountState, BIP360_PURPOSE,
};
use pqc_p2mr::{
    build_announcement_script, HardenedRecoveryAccount, P2mrLeafVersion, WatchOnlyHybridAccount,
};
use pqc_psbt::{
    finalize_p2mr_input, sign_p2mr_input_p521, sign_p2mr_input_shrincs, update_p2mr_input,
    update_p2mr_output, verify_p2mr_change_output,
};
use pqc_schemes::{P521Profile, SchemeProfile, ShrincsTestProfile};
use pqc_state::{CounterDecision, FallbackReason, MemoryCounterStore, ShrincsCounterStore};

const SEED: [u8; 16] = [0x42u8; 16];

fn block_hash(tag: u8) -> BlockHash {
    BlockHash::from_byte_array([tag; 32])
}

fn make_funding_tx(spk: ScriptBuf, sats: u64, nonce: u32) -> Transaction {
    Transaction {
        version: Version::TWO,
        lock_time: LockTime::from_consensus(nonce),
        input: vec![TxIn {
            previous_output: OutPoint::new(bitcoin::Txid::from_byte_array([nonce as u8; 32]), 0),
            script_sig: ScriptBuf::new(),
            sequence: Sequence::MAX,
            witness: Witness::new(),
        }],
        output: vec![TxOut {
            value: Amount::from_sat(sats),
            script_pubkey: spk,
        }],
    }
}

#[test]
fn layout_a_watch_only_bdk_chain_and_pr6_psbt_flow() {
    let kdf = HkdfSha512Kdf;
    let acc_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0).expect("acc");

    let p521_master = ExtendedSecretKey::<P521Profile>::from_seed(&kdf, &SEED).expect("p521 m");
    let p521_mfp = MasterFingerprintKind::AlgorithmTree(p521_master.fingerprint(&kdf).expect("fp"));
    let p521_xpk = p521_master
        .derive_hardened_path(&kdf, &acc_path)
        .expect("acc")
        .to_extended_public_key();

    let shrincs_master =
        ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &SEED).expect("shrincs m");
    let shrincs_mfp =
        MasterFingerprintKind::AlgorithmTree(shrincs_master.fingerprint(&kdf).expect("fp"));
    let shrincs_pk = shrincs_master
        .derive_hardened_path(&kdf, &acc_path)
        .expect("acc")
        .public_key();

    let watch_only = WatchOnlyHybridAccount::new(
        p521_xpk,
        p521_mfp,
        acc_path.clone(),
        shrincs_pk,
        KeyOrigin {
            alg_id: ShrincsTestProfile::ALG_ID,
            master_fingerprint: shrincs_mfp,
            path: acc_path,
        },
        true,
    );

    let index = P2mrTxOutIndex::new(kdf, DEFAULT_P2MR_LOOKAHEAD)
        .with_layout_a(watch_only)
        .expect("layout a");
    let mut graph = IndexedTxGraph::<ConfirmationBlockTime, _>::new(index);

    // Reveal receive #0 and change #0 purely watch-only.
    let (idx0, recv0, _) = graph.index.reveal_next_layout_a(false).expect("recv0");
    let (_, change0, _) = graph.index.reveal_next_layout_a(true).expect("change0");
    assert_eq!(idx0, 0);

    // Receive funding tx into bdk_chain::IndexedTxGraph.
    let fund_tx = make_funding_tx(recv0.script_pubkey().clone(), 200_000, 1);
    let fund_txid = fund_tx.compute_txid();
    let cs = graph.insert_tx(fund_tx.clone());
    assert!(!cs.tx_graph.is_empty());

    let matched = graph
        .index
        .spk_index()
        .txout(OutPoint::new(fund_txid, 0))
        .expect("indexed utxo");
    assert_eq!(
        *matched.0,
        P2mrSpkId::LayoutA {
            is_change: false,
            index: 0
        }
    );

    // Build PSBT spending fund_tx -> change0, sign externally with P-521, finalize!
    let spend_unsigned = Transaction {
        version: Version::TWO,
        lock_time: LockTime::ZERO,
        input: vec![TxIn {
            previous_output: OutPoint::new(fund_txid, 0),
            script_sig: ScriptBuf::new(),
            sequence: Sequence::ENABLE_RBF_NO_LOCKTIME,
            witness: Witness::new(),
        }],
        output: vec![TxOut {
            value: Amount::from_sat(198_000),
            script_pubkey: change0.script_pubkey().clone(),
        }],
    };
    let mut psbt = Psbt::from_unsigned_tx(spend_unsigned).expect("psbt");
    psbt.inputs[0].witness_utxo = Some(fund_tx.output[0].clone());
    update_p2mr_input(&mut psbt, 0, &recv0).expect("update in");
    update_p2mr_output(&mut psbt, 0, &change0).expect("update out");

    assert!(verify_p2mr_change_output(&psbt, 0, &kdf, Some(&p521_master), None).expect("change"));
    sign_p2mr_input_p521(&mut psbt, 0, &kdf, &p521_master).expect("sign");
    let fin = finalize_p2mr_input(&mut psbt, 0, Some(P2mrLeafVersion::Ecc)).expect("finalize");
    assert_eq!(fin.leaf_version, P2mrLeafVersion::Ecc);
}

#[test]
fn layout_b_seed_restore_op_return_rescan_6conf_and_reorg_lifecycle() {
    let kdf = HkdfSha512Kdf;
    let acc_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0).expect("acc");

    let shrincs_master =
        ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &SEED).expect("shrincs m");
    let shrincs_mfp =
        MasterFingerprintKind::AlgorithmTree(shrincs_master.fingerprint(&kdf).expect("fp"));
    let shrincs_acc = shrincs_master
        .derive_hardened_path(&kdf, &acc_path)
        .expect("acc");
    let ann_key = AnnouncementKey::from_account_chain_code(shrincs_acc.chain_code());

    let account = HardenedRecoveryAccount::new(shrincs_acc, shrincs_mfp, acc_path);

    // 1. Original genesis device receives 500,000 sats on sub-account 0'/0' index 0.
    let genesis_recv0 = account
        .derive_shrincs_only_output(&kdf, SubaccountId::GENESIS, false, 0)
        .expect("genesis recv0");
    let genesis_fund_tx = make_funding_tx(genesis_recv0.script_pubkey().clone(), 500_000, 10);
    let genesis_outpoint = OutPoint::new(genesis_fund_tx.compute_txid(), 0);

    // 2. Seed is restored onto a fresh device (local counters are GONE!).
    //    Device derives fresh sub-account (g1', g2') mixing RNG + spent outpoint (Specter1).
    let restored_sub = SubaccountId::from_rng_and_outpoint(
        &[0xDE; 32],
        &genesis_outpoint.txid.to_byte_array(),
        genesis_outpoint.vout,
    );
    let mut tracker =
        RecoverySubaccountTracker::new_restored_device(restored_sub, &[]).expect("tracker");
    assert!(!tracker.can_issue_receive_address());

    // Restored device builds a sweep tx spending 0'/0' -> change on restored_sub + 12B OP_RETURN.
    let restored_change0 = account
        .derive_shrincs_only_output(&kdf, restored_sub, true, 0)
        .expect("restored change0");
    let payload = ann_key.encode_announcement(
        restored_sub,
        &genesis_outpoint.txid.to_byte_array(),
        genesis_outpoint.vout,
    );
    let op_return_spk = build_announcement_script(&payload).expect("op_return");

    let sweep_unsigned = Transaction {
        version: Version::TWO,
        lock_time: LockTime::ZERO,
        input: vec![TxIn {
            previous_output: genesis_outpoint,
            script_sig: ScriptBuf::new(),
            sequence: Sequence::ENABLE_RBF_NO_LOCKTIME,
            witness: Witness::new(),
        }],
        output: vec![
            TxOut {
                value: Amount::from_sat(490_000),
                script_pubkey: restored_change0.script_pubkey().clone(),
            },
            TxOut {
                value: Amount::ZERO,
                script_pubkey: op_return_spk,
            },
        ],
    };

    // Sign sweep tx using PR #6 + pqc-state: MUST fall back to stateless because 0'/0' is historical!
    let mut psbt = Psbt::from_unsigned_tx(sweep_unsigned).expect("psbt");
    psbt.inputs[0].witness_utxo = Some(genesis_fund_tx.output[0].clone());
    update_p2mr_input(&mut psbt, 0, &genesis_recv0).expect("update in");

    let mut counter_store = MemoryCounterStore::new();
    let policy_genesis = tracker
        .signing_policy(SubaccountId::GENESIS)
        .expect("genesis policy");
    assert_eq!(policy_genesis, SigningPolicy::StatelessOnly);

    let reports = sign_p2mr_input_shrincs(
        &mut psbt,
        0,
        &kdf,
        &shrincs_master,
        &mut counter_store,
        policy_genesis,
    )
    .expect("sign stateless");
    assert_eq!(reports.len(), 1);
    assert_eq!(
        reports[0].decision,
        CounterDecision::StatelessFallback(FallbackReason::PolicyStatelessOnly)
    );
    finalize_p2mr_input(&mut psbt, 0, Some(P2mrLeafVersion::Pqc)).expect("finalize sweep");
    let sweep_tx = psbt.extract_tx().expect("extract sweep tx");
    let sweep_txid = sweep_tx.compute_txid();

    // 3. Test a THIRD fresh wallet scanning from scratch with OUT-OF-ORDER TxGraph insertion:
    //    Suppose a tx paying to restored_sub receive #0 is inserted BEFORE the announcement tx!
    let future_recv0 = account
        .derive_shrincs_only_output(&kdf, restored_sub, false, 0)
        .expect("future recv0");
    let future_fund_tx = make_funding_tx(future_recv0.script_pubkey().clone(), 75_000, 99);
    let future_txid = future_fund_tx.compute_txid();

    let fresh_index = P2mrTxOutIndex::new(kdf, DEFAULT_P2MR_LOOKAHEAD)
        .with_layout_b(account.clone(), ann_key)
        .expect("layout b");
    let mut graph = IndexedTxGraph::<ConfirmationBlockTime, _>::new(fresh_index);

    // Insert future_fund_tx BEFORE sweep_tx (restored_sub is NOT known yet!).
    let _ = graph.insert_tx(future_fund_tx);
    assert!(
        graph
            .index
            .spk_index()
            .txout(OutPoint::new(future_txid, 0))
            .is_none(),
        "unknown sub-account output not yet indexed"
    );

    // Now insert sweep_tx carrying the 12B authenticated OP_RETURN, anchored at height 100.
    let anchor_100 = ConfirmationBlockTime {
        block_id: BlockId {
            height: 100,
            hash: block_hash(100),
        },
        confirmation_time: 1_700_000_100,
    };
    let _ = graph.insert_tx(sweep_tx.clone());
    let _ = graph.insert_anchor(sweep_txid, anchor_100);

    // `OP_RETURN` discovered restored_sub AND indexed its change output immediately!
    assert_eq!(
        graph.index.discovered_subaccounts().get(&restored_sub),
        Some(&sweep_txid)
    );
    assert!(graph
        .index
        .spk_index()
        .txout(OutPoint::new(sweep_txid, 0))
        .is_some());

    // Now run `IndexedTxGraph::reindex()` (invoking `Indexer::rescan` fixed-point) -> discovers out-of-order future_fund_tx!
    let _rescan_cs = graph.reindex();
    assert_eq!(
        *graph
            .index
            .spk_index()
            .txout(OutPoint::new(future_txid, 0))
            .expect("rescan must find previously unseen subaccount utxo")
            .0,
        P2mrSpkId::LayoutB {
            subaccount: restored_sub,
            is_change: false,
            index: 0
        }
    );

    // 4. Drive `RecoverySubaccountTracker` against a real `bdk_chain::LocalChain`:
    //    Chain heights: 0 -> 100 (sweep_tx) -> 104 (5 confs -> still gated!) -> 105 (6 confs -> ACTIVE!).
    let mut chain = LocalChain::from_blocks(
        [
            (0, block_hash(0)),
            (100, block_hash(100)),
            (104, block_hash(104)),
        ]
        .into_iter()
        .collect(),
    )
    .expect("chain");

    graph
        .index
        .sync_recovery_tracker(&mut tracker, graph.graph(), &chain);
    assert_eq!(
        tracker.state(restored_sub),
        Some(SubaccountState::Announced {
            confirmed_height: 100
        })
    );
    assert!(
        !tracker.can_issue_receive_address(),
        "5 confirmations must still gate receive issuance"
    );

    // Advance tip to height 105 (6 confirmations) -> receive issuance unlocked!
    chain
        .insert_block(105, block_hash(105))
        .expect("insert 105");
    graph
        .index
        .sync_recovery_tracker(&mut tracker, graph.graph(), &chain);
    assert!(
        tracker.can_issue_receive_address(),
        "6 confirmations must activate restored_sub"
    );

    // 5. Simulate a deep reorg replacing blocks 100..105 with a competing chain (hash 200..205)
    //    where sweep_tx is NO LONGER confirmed -> tracker immediately halts receive issuance!
    let reorg_blocks: std::collections::BTreeMap<u32, BlockHash> = [
        (0, block_hash(0)),
        (100, block_hash(200)),
        (105, block_hash(205)),
    ]
    .into_iter()
    .collect();
    let reorged_chain = LocalChain::from_blocks(reorg_blocks).expect("reorg chain");
    graph
        .index
        .sync_recovery_tracker(&mut tracker, graph.graph(), &reorged_chain);
    assert_eq!(
        tracker.state(restored_sub),
        Some(SubaccountState::ReorgedNeedsRebroadcast)
    );
    assert!(
        !tracker.can_issue_receive_address(),
        "reorg removing announcement must immediately halt receive issuance"
    );

    // 6. Meanwhile, spending the restored device's OWN change output on `restored_sub` uses
    //    StatefulAllowed and reserves monotonic counter 0!
    let change_pk = restored_change0.keys[0].pubkey_bytes.clone();
    let mut change_pk_arr = [0u8; 48];
    change_pk_arr.copy_from_slice(&change_pk);
    counter_store
        .register_new_key(change_pk_arr, 64)
        .expect("register own subaccount key");

    let spend_change_unsigned = Transaction {
        version: Version::TWO,
        lock_time: LockTime::ZERO,
        input: vec![TxIn {
            previous_output: OutPoint::new(sweep_txid, 0),
            script_sig: ScriptBuf::new(),
            sequence: Sequence::ENABLE_RBF_NO_LOCKTIME,
            witness: Witness::new(),
        }],
        output: vec![TxOut {
            value: Amount::from_sat(485_000),
            script_pubkey: future_recv0.script_pubkey().clone(),
        }],
    };
    let mut spend_psbt = Psbt::from_unsigned_tx(spend_change_unsigned).expect("spend psbt");
    spend_psbt.inputs[0].witness_utxo = Some(sweep_tx.output[0].clone());
    update_p2mr_input(&mut spend_psbt, 0, &restored_change0).expect("update change in");

    let own_policy = tracker.signing_policy(restored_sub).expect("own policy");
    assert_eq!(own_policy, SigningPolicy::StatefulAllowed);

    let own_reports = sign_p2mr_input_shrincs(
        &mut spend_psbt,
        0,
        &kdf,
        &shrincs_master,
        &mut counter_store,
        own_policy,
    )
    .expect("sign stateful");
    assert_eq!(
        own_reports[0].decision,
        CounterDecision::Stateful {
            counter: 0,
            reused_same_sighash: false
        }
    );
    assert_eq!(counter_store.next_counter(change_pk_arr), Some(1));
}
