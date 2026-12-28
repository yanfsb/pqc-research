//! Deterministic multi-wallet ground-truth scenario generators for Track B.

use pqc_p2mr::{LEAF_VERSION_ECC, LEAF_VERSION_PQC};
use sha2::{Digest, Sha256};

use crate::model::{
    ScriptKind, SimInput, SimLedger, SimOutput, SimTx, TxGroundTruthKind, WaystoneKeyType,
};

/// Scenario 1 (`Delving #3338/203` Leak #1): Everyday P2MR ECC (`0xc4`) spends across `num_wallets`
/// wallets (`txs_per_wallet` single-input spends each), comparing unblinded static SHRINCS leaf
/// vs Conduition per-address leaf blinding (`<16B nonce> OP_DROP`).
pub fn simulate_ecc_spends(num_wallets: u32, txs_per_wallet: u32, blinded: bool) -> SimLedger {
    let mut txs = Vec::with_capacity((num_wallets * txs_per_wallet) as usize);
    let mut next_tx = 1u64;
    let mut next_op = 1u64;

    for w in 0..num_wallets {
        for idx in 0..txs_per_wallet {
            let sibling_hash = if blinded {
                hash32(format!("p2mr-blinded-leaf:{w}:{idx}").as_bytes())
            } else {
                // Static unblinded SHRINCS fallback leaf -> identical tapleaf hash across all addresses!
                hash32(format!("p2mr-static-unblinded-leaf:{w}").as_bytes())
            };

            let prev_op = next_op;
            next_op += 1;
            let out_op = next_op;
            next_op += 1;
            let tx_id = next_tx;
            next_tx += 1;

            txs.push(SimTx {
                tx_id,
                version: 2,
                locktime: 0,
                feerate_sat_vb: 5.0,
                vbytes: 155,
                kind: TxGroundTruthKind::NormalSpend,
                inputs: vec![SimInput {
                    prev_outpoint_id: prev_op,
                    prev_wallet_id: w,
                    prev_spk_id: prev_op,
                    prev_script_kind: ScriptKind::P2mrWitnessV2,
                    leaf_version: Some(LEAF_VERSION_ECC),
                    waystone_key_type: Some(WaystoneKeyType::P521),
                    p2mr_merkle_depth: Some(1),
                    control_block_sibling_hash: Some(sibling_hash),
                    revealed_shrincs_pk: None,
                    shrincs_leaf_height: None,
                    shrincs_counter: None,
                    shrincs_is_stateless: false,
                    witness_bytes: 235,
                    sequence: 0xffff_fffe,
                }],
                outputs: vec![SimOutput {
                    outpoint_id: out_op,
                    wallet_id: Some(w),
                    spk_id: out_op,
                    script_kind: ScriptKind::P2mrWitnessV2,
                    value_sats: 90_000,
                    op_return_len: None,
                }],
            });
        }
    }

    SimLedger { txs }
}

/// Scenario 3a (`Delving #3338/203` Leaks #2 & #3): Emergency SHRINCS (`0xc2`) spends comparing
/// static account-level SHRINCS keys (monotonically incrementing UXMSS counters + reused 48B pk)
/// vs per-address hardened SHRINCS keys (fresh 48B pk, counter = 0 per address).
pub fn simulate_shrincs_emergency(
    num_wallets: u32,
    txs_per_wallet: u32,
    static_key_per_wallet: bool,
) -> SimLedger {
    let mut txs = Vec::with_capacity((num_wallets * txs_per_wallet) as usize);
    let mut next_tx = 1u64;
    let mut next_op = 1u64;

    for w in 0..num_wallets {
        for idx in 0..txs_per_wallet {
            let (pk, counter) = if static_key_per_wallet {
                (
                    hash48(format!("static-shrincs-pk:{w}").as_bytes()),
                    idx as u8,
                )
            } else {
                (
                    hash48(format!("per-addr-shrincs-pk:{w}:{idx}").as_bytes()),
                    0u8,
                )
            };
            // UXMSS-254: leaf_height = 254 - counter, sig size grows by 16B per counter step.
            let leaf_height = 254u8.saturating_sub(counter);
            let witness_bytes = 548 + (counter as usize) * 16 + 100;

            let prev_op = next_op;
            next_op += 1;
            let out_op = next_op;
            next_op += 1;
            let tx_id = next_tx;
            next_tx += 1;

            txs.push(SimTx {
                tx_id,
                version: 2,
                locktime: 0,
                feerate_sat_vb: 5.0,
                vbytes: 41 + witness_bytes.div_ceil(4) + 54,
                kind: TxGroundTruthKind::NormalSpend,
                inputs: vec![SimInput {
                    prev_outpoint_id: prev_op,
                    prev_wallet_id: w,
                    prev_spk_id: prev_op,
                    prev_script_kind: ScriptKind::P2mrWitnessV2,
                    leaf_version: Some(LEAF_VERSION_PQC),
                    waystone_key_type: Some(WaystoneKeyType::Shrincs),
                    p2mr_merkle_depth: Some(1),
                    control_block_sibling_hash: Some(hash32(
                        format!("emerg-sib:{w}:{idx}").as_bytes(),
                    )),
                    revealed_shrincs_pk: Some(pk),
                    shrincs_leaf_height: Some(leaf_height),
                    shrincs_counter: Some(counter),
                    shrincs_is_stateless: false,
                    witness_bytes,
                    sequence: 0xffff_fffe,
                }],
                outputs: vec![SimOutput {
                    outpoint_id: out_op,
                    wallet_id: Some(w),
                    spk_id: out_op,
                    script_kind: ScriptKind::P2mrWitnessV2,
                    value_sats: 85_000,
                    op_return_len: None,
                }],
            });
        }
    }

    SimLedger { txs }
}

/// Scenario 3b (`Delving #3338/203` Leak #3 — PayJoin Input Indistinguishability):
/// Simulates `num_payjoins` 2-party PayJoin transactions (2 sender inputs + 1 receiver input).
/// - When `static_keys == true`: sender and receiver have distinct wallet signing histories
///   (`sender_ctr` vs `receiver_ctr` with realistic counter gap), exposing which inputs belong
///   to which party via UXMSS `leaf_height` / counter!
/// - When `static_keys == false` (fresh per-address keys): all inputs sign at `counter = 0`
///   (unless occasional RBF bumps to `1`), restoring input indistinguishability.
pub fn simulate_payjoin_counter_leak(
    num_payjoins: usize,
    static_keys: bool,
    seed: u64,
) -> SimLedger {
    let mut rng = Rng(seed);
    let mut txs = Vec::with_capacity(num_payjoins);
    let mut next_op = 1u64;

    for i in 0..num_payjoins {
        let sender = (i as u32) * 2;
        let receiver = sender + 1;

        let (s_ctr_0, s_ctr_1, r_ctr) = if static_keys {
            // Sender signs two inputs sequentially (c, c+1) from a matured wallet; receiver has
            // an independent signing history counter.
            let sc = 1 + (rng.next() % 40) as u8;
            let rc = 1 + (rng.next() % 40) as u8;
            (sc, sc.saturating_add(1), rc)
        } else {
            // Fresh per-address keys: almost always counter 0 for both parties!
            let s0 = if rng.next() % 20 == 0 { 1 } else { 0 };
            let s1 = if rng.next() % 20 == 0 { 1 } else { 0 };
            let r0 = if rng.next() % 20 == 0 { 1 } else { 0 };
            (s0, s1, r0)
        };

        let mut inputs = vec![
            make_shrincs_input(&mut next_op, sender, s_ctr_0, false),
            make_shrincs_input(&mut next_op, sender, s_ctr_1, false),
            make_shrincs_input(&mut next_op, receiver, r_ctr, false),
        ];
        // Shuffle input ordering deterministically so position does not leak role.
        let swap_idx = (rng.next() as usize) % 3;
        inputs.swap(swap_idx, 2);

        let out1 = next_op;
        next_op += 1;
        let out2 = next_op;
        next_op += 1;
        txs.push(SimTx {
            tx_id: (i + 1) as u64,
            version: 2,
            locktime: 0,
            feerate_sat_vb: 5.0,
            vbytes: 750,
            kind: TxGroundTruthKind::PayJoin {
                sender_wallet: sender,
                receiver_wallet: receiver,
            },
            inputs,
            outputs: vec![
                SimOutput {
                    outpoint_id: out1,
                    wallet_id: Some(sender),
                    spk_id: out1,
                    script_kind: ScriptKind::P2mrWitnessV2,
                    value_sats: 120_000,
                    op_return_len: None,
                },
                SimOutput {
                    outpoint_id: out2,
                    wallet_id: Some(receiver),
                    spk_id: out2,
                    script_kind: ScriptKind::P2mrWitnessV2,
                    value_sats: 200_000,
                    op_return_len: None,
                },
            ],
        });
    }

    SimLedger { txs }
}

/// Scenario 4 (`Delving #3666` × `#3338/203`): Recovery Sweep detectability.
/// Mixes `normal_txs` stateful P2MR spends (including 5% noise txs with unrelated 12B `OP_RETURN`
/// and 5% standalone stateless fallback spends without `OP_RETURN`) with `recovery_sweeps`
/// Sjors-style recovery announcements (`stateless 0xff` 5,777 B input + 12B masked `OP_RETURN`
/// + P2MR change output).
pub fn simulate_recovery_sweeps(normal_txs: usize, recovery_sweeps: usize, seed: u64) -> SimLedger {
    let mut rng = Rng(seed);
    let mut txs = Vec::with_capacity(normal_txs + recovery_sweeps);
    let mut next_tx = 1u64;
    let mut next_op = 1u64;

    for i in 0..normal_txs {
        let w = (i % 50) as u32;
        let roll = rng.next() % 100;
        let is_stateless_no_opret = roll < 5;
        let has_noise_opret_12 = (5..10).contains(&roll);

        let inp = make_shrincs_input(&mut next_op, w, 0, is_stateless_no_opret);
        let out_op = next_op;
        next_op += 1;
        let mut outputs = vec![SimOutput {
            outpoint_id: out_op,
            wallet_id: Some(w),
            spk_id: out_op,
            script_kind: ScriptKind::P2mrWitnessV2,
            value_sats: 100_000,
            op_return_len: None,
        }];
        if has_noise_opret_12 {
            let opret_op = next_op;
            next_op += 1;
            outputs.push(SimOutput {
                outpoint_id: opret_op,
                wallet_id: None,
                spk_id: opret_op,
                script_kind: ScriptKind::OpReturn,
                value_sats: 0,
                op_return_len: Some(12),
            });
        }
        let tx_id = next_tx;
        next_tx += 1;
        txs.push(SimTx {
            tx_id,
            version: 2,
            locktime: 0,
            feerate_sat_vb: 5.0,
            vbytes: if is_stateless_no_opret { 1550 } else { 260 },
            kind: TxGroundTruthKind::NormalSpend,
            inputs: vec![inp],
            outputs,
        });
    }

    for i in 0..recovery_sweeps {
        let w = (i % 50) as u32;
        let inp = make_shrincs_input(&mut next_op, w, 0, true);
        let change_op = next_op;
        next_op += 1;
        let opret_op = next_op;
        next_op += 1;
        let tx_id = next_tx;
        next_tx += 1;
        txs.push(SimTx {
            tx_id,
            version: 2,
            locktime: 0,
            feerate_sat_vb: 5.0,
            vbytes: 1580,
            kind: TxGroundTruthKind::RecoverySweep,
            inputs: vec![inp],
            outputs: vec![
                SimOutput {
                    outpoint_id: change_op,
                    wallet_id: Some(w),
                    spk_id: change_op,
                    script_kind: ScriptKind::P2mrWitnessV2,
                    value_sats: 90_000,
                    op_return_len: None,
                },
                SimOutput {
                    outpoint_id: opret_op,
                    wallet_id: None,
                    spk_id: opret_op,
                    script_kind: ScriptKind::OpReturn,
                    value_sats: 0,
                    op_return_len: Some(12),
                },
            ],
        });
    }

    SimLedger { txs }
}

/// Scenario 5 (`Delving #3789` Waystone post `#115` — Spend Indistinguishability Fragmentation):
/// Simulates `num_wallets` wallets (`txs_per_wallet` spends each) under either:
/// - `uniform_baseline == true`: single spend type (`P-521`, depth 1) representing Taproot-like
///   spend indistinguishability, OR
/// - `uniform_baseline == false`: realistic Waystone 6-key-type ecosystem split (informed by
///   `#3789` posts `#3`, `#80`, `#84`):
///   - `45%` `k1+p521` (depth 0/1 conservative default wallets),
///   - `30%` `p521` (depth 0/1 fee-optimized wallets),
///   - `10%` `p521+shrincs` (depth 1 PQ cold storage),
///   - `8%` `k1+p521+shrincs` (depth 1/2 triple-hybrid custodians),
///   - `4%` `shrincs` (depth 0/1 pure hash-based specialty wallets),
///   - `3%` `k1+shrincs` (depth 1 minimal ECC + PQ wallets).
pub fn simulate_waystone_ecosystem_fragmentation(
    num_wallets: u32,
    txs_per_wallet: u32,
    uniform_baseline: bool,
    seed: u64,
) -> SimLedger {
    let mut rng = Rng(seed);
    let mut txs = Vec::with_capacity((num_wallets * txs_per_wallet) as usize);
    let mut next_tx = 1u64;
    let mut next_op = 1u64;

    for w in 0..num_wallets {
        let (key_type, depth) = if uniform_baseline {
            (WaystoneKeyType::P521, 1u8)
        } else {
            let bucket = (w * 100) / num_wallets.max(1);
            match bucket {
                0..=44 => (
                    WaystoneKeyType::K1P521,
                    if rng.next() % 2 == 0 { 0 } else { 1 },
                ),
                45..=74 => (
                    WaystoneKeyType::P521,
                    if rng.next() % 2 == 0 { 0 } else { 1 },
                ),
                75..=84 => (WaystoneKeyType::P521Shrincs, 1),
                85..=92 => (
                    WaystoneKeyType::K1P521Shrincs,
                    if rng.next() % 2 == 0 { 1 } else { 2 },
                ),
                93..=96 => (WaystoneKeyType::Shrincs, 1),
                _ => (WaystoneKeyType::K1Shrincs, 1),
            }
        };

        let leaf_ver = if key_type.includes_shrincs() {
            LEAF_VERSION_PQC
        } else {
            LEAF_VERSION_ECC
        };
        let witness_wu = key_type.waystone_min_witness_wu(depth);

        for idx in 0..txs_per_wallet {
            let prev_op = next_op;
            next_op += 1;
            let out_op = next_op;
            next_op += 1;
            let tx_id = next_tx;
            next_tx += 1;

            let (shrincs_pk, leaf_height, counter) = if key_type.includes_shrincs() {
                (
                    Some(hash48(format!("ws-shrincs:{w}:{idx}").as_bytes())),
                    Some(254u8),
                    Some(0u8),
                )
            } else {
                (None, None, None)
            };

            txs.push(SimTx {
                tx_id,
                version: 2,
                locktime: 0,
                feerate_sat_vb: 5.0,
                vbytes: 41 + witness_wu.div_ceil(4) + 54,
                kind: TxGroundTruthKind::NormalSpend,
                inputs: vec![SimInput {
                    prev_outpoint_id: prev_op,
                    prev_wallet_id: w,
                    prev_spk_id: prev_op,
                    prev_script_kind: ScriptKind::P2mrWitnessV2,
                    leaf_version: Some(leaf_ver),
                    waystone_key_type: Some(key_type),
                    p2mr_merkle_depth: Some(depth),
                    control_block_sibling_hash: if depth > 0 {
                        Some(hash32(format!("ws-sib:{w}:{idx}").as_bytes()))
                    } else {
                        None
                    },
                    revealed_shrincs_pk: shrincs_pk,
                    shrincs_leaf_height: leaf_height,
                    shrincs_counter: counter,
                    shrincs_is_stateless: false,
                    witness_bytes: witness_wu,
                    sequence: 0xffff_fffe,
                }],
                outputs: vec![SimOutput {
                    outpoint_id: out_op,
                    wallet_id: Some(w),
                    spk_id: out_op,
                    script_kind: ScriptKind::P2mrWitnessV2,
                    value_sats: 100_000,
                    op_return_len: None,
                }],
            });
        }
    }

    SimLedger { txs }
}

fn make_shrincs_input(next_op: &mut u64, wallet_id: u32, counter: u8, stateless: bool) -> SimInput {
    let op = *next_op;
    *next_op += 1;
    let (leaf_height, ctr_opt, witness_bytes) = if stateless {
        (0xff, None, 5777 + 100)
    } else {
        (
            254u8.saturating_sub(counter),
            Some(counter),
            548 + (counter as usize) * 16 + 100,
        )
    };
    SimInput {
        prev_outpoint_id: op,
        prev_wallet_id: wallet_id,
        prev_spk_id: op,
        prev_script_kind: ScriptKind::P2mrWitnessV2,
        leaf_version: Some(LEAF_VERSION_PQC),
        waystone_key_type: Some(WaystoneKeyType::Shrincs),
        p2mr_merkle_depth: Some(1),
        control_block_sibling_hash: Some(hash32(format!("sib:{op}").as_bytes())),
        revealed_shrincs_pk: Some(hash48(format!("pk:{op}").as_bytes())),
        shrincs_leaf_height: Some(leaf_height),
        shrincs_counter: ctr_opt,
        shrincs_is_stateless: stateless,
        witness_bytes,
        sequence: 0xffff_fffe,
    }
}

fn hash32(input: &[u8]) -> [u8; 32] {
    Sha256::digest(input).into()
}

fn hash48(input: &[u8]) -> [u8; 48] {
    let h1 = Sha256::digest(input);
    let mut h2_in = Vec::with_capacity(input.len() + 1);
    h2_in.extend_from_slice(input);
    h2_in.push(0x01);
    let h2 = Sha256::digest(&h2_in);
    let mut out = [0u8; 48];
    out[..32].copy_from_slice(&h1);
    out[32..48].copy_from_slice(&h2[..16]);
    out
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}
