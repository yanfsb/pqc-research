//! Witness and input weight estimation for P2MR spend paths.
//!
//! Used by `TxBuilder` / coin selection to compare fees across ECC everyday spends, compact
//! stateful SHRINCS spends, and 5,777-byte stateless recovery spends.

use bitcoin::Weight;

/// P-521 Schnorr signature byte size (`r || s`, 66 + 66 bytes).
pub const P521_SIG_BYTES: usize = 132;

/// Minimum SHRINCS stateful (FXMSS) signature size in bytes (BIP 0.2.0).
pub const SHRINCS_STATEFUL_MIN_BYTES: usize = 548;

/// Maximum SHRINCS stateful (FXMSS) signature size in bytes (BIP 0.2.0).
pub const SHRINCS_STATEFUL_MAX_BYTES: usize = 4_619;

/// SHRINCS stateless (SLH-DSA fallback) signature size in bytes (BIP 0.2.0).
pub const SHRINCS_STATELESS_BYTES: usize = 5_777;

/// Spend path selection for weight/fee modeling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpendPathKind {
    /// ECC leaf (`0xc4`) with compressed 67B P-521 key (132B sig, `SIGHASH_DEFAULT`).
    EccP521,
    /// PQC leaf (`0xc2`) with standalone SHRINCS key, compact stateful signature (min 548B + 1B sighash).
    PqcShrincsStatefulMin,
    /// PQC leaf (`0xc2`) with standalone SHRINCS key, worst-case stateful signature (4,619B + 1B sighash).
    PqcShrincsStatefulMax,
    /// PQC leaf (`0xc2`) with standalone SHRINCS key, stateless recovery signature (5,777B + 1B sighash).
    PqcShrincsStateless,
    /// PQC leaf (`0xc2`) with hybrid `SHRINCS + P-521` key, stateful SHRINCS + P-521 sig.
    PqcHybridStatefulMin,
    /// PQC leaf (`0xc2`) with hybrid `SHRINCS + P-521` key, stateless SHRINCS + P-521 sig.
    PqcHybridStateless,
}

/// Estimates total transaction input [`Weight`] (41 non-witness bytes + witness bytes) for a P2MR
/// spend at `merkle_depth` (e.g., `1` for a 2-leaf tree).
///
/// Non-witness input overhead: 32B txid + 4B vout + 1B empty scriptSig + 4B sequence = 41 bytes
/// (`164 WU`). Witness stack: `[sig, leaf_script, control_block]`.
pub fn estimate_input_weight(path: SpendPathKind, merkle_depth: usize, blinded: bool) -> Weight {
    let base_non_witness_wu = 41u64 * 4;

    let (sig_bytes, pubkey_script_bytes) = match path {
        SpendPathKind::EccP521 => (P521_SIG_BYTES, 1 + 67 + 1), // push67 + pk + OP_CHECKSIG
        SpendPathKind::PqcShrincsStatefulMin => (SHRINCS_STATEFUL_MIN_BYTES + 1, 1 + 49 + 1),
        SpendPathKind::PqcShrincsStatefulMax => (SHRINCS_STATEFUL_MAX_BYTES + 1, 1 + 49 + 1),
        SpendPathKind::PqcShrincsStateless => (SHRINCS_STATELESS_BYTES + 1, 1 + 49 + 1),
        SpendPathKind::PqcHybridStatefulMin => {
            (P521_SIG_BYTES + SHRINCS_STATEFUL_MIN_BYTES + 1, 2 + 116 + 1)
        }
        SpendPathKind::PqcHybridStateless => {
            (P521_SIG_BYTES + SHRINCS_STATELESS_BYTES + 1, 2 + 116 + 1)
        }
    };

    // Optional `<16B nonce> OP_DROP` adds 18 bytes to the leaf script.
    let script_bytes = pubkey_script_bytes + if blinded { 18 } else { 0 };
    let control_block_bytes = 1 + 32 * merkle_depth;

    // Witness stack item count (1 byte = 3 items) + compact-size prefixes + item bytes.
    let witness_bytes = 1
        + compact_size_len(sig_bytes)
        + sig_bytes
        + compact_size_len(script_bytes)
        + script_bytes
        + compact_size_len(control_block_bytes)
        + control_block_bytes;

    Weight::from_wu(base_non_witness_wu + witness_bytes as u64)
}

const fn compact_size_len(n: usize) -> usize {
    if n < 253 {
        1
    } else if n <= 0xffff {
        3
    } else {
        5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spend_weights_follow_expected_cost_ordering() {
        let ecc = estimate_input_weight(SpendPathKind::EccP521, 1, false);
        let sf_min = estimate_input_weight(SpendPathKind::PqcShrincsStatefulMin, 1, true);
        let hyb_sf = estimate_input_weight(SpendPathKind::PqcHybridStatefulMin, 1, true);
        let sl = estimate_input_weight(SpendPathKind::PqcShrincsStateless, 1, true);
        let hyb_sl = estimate_input_weight(SpendPathKind::PqcHybridStateless, 1, true);

        assert!(ecc < sf_min);
        assert!(sf_min < hyb_sf);
        assert!(hyb_sf < sl);
        assert!(sl < hyb_sl);
        // Sanity check vbytes: ECC P-521 input is ~101 vB, stateless SHRINCS is ~1,500 vB.
        assert!(ecc.to_vbytes_ceil() < 120);
        assert!(sl.to_vbytes_ceil() > 1400);
    }
}
