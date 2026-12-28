//! Strongly typed ledger, P2MR witness, and ground-truth ownership models.

/// Cryptosystem key type revealed when spending a Waystone (`Delving #3789`) or `shrincsnet`
/// `CHECKSIGMUX` P2MR (`bc1z`) leaf.
///
/// Standalone `secp256k1` is intentionally absent from `bc1z` per Waystone (`#3789` post `#1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WaystoneKeyType {
    /// Standalone `secp521r1` (P-521) Schnorr (66 B pubkey, 131 B Waystone / 132 B `shrincsnet` sig).
    P521,
    /// Standalone SHRINCS (BIP-363, 48 B pubkey, 548..4,615 B stateful / 5,777 B stateless).
    Shrincs,
    /// P-521 + SHRINCS hybrid (114 B pubkey, SHRINCS sig covers P-521 sig).
    P521Shrincs,
    /// `secp256k1` (BIP-340) + P-521 additive hybrid (98 B pubkey).
    K1P521,
    /// `secp256k1` (BIP-340) + SHRINCS additive hybrid (80 B pubkey).
    K1Shrincs,
    /// Triple additive hybrid: `secp256k1` + P-521 + SHRINCS (146 B pubkey).
    K1P521Shrincs,
}

impl WaystoneKeyType {
    /// All 6 Waystone `bc1z` key types in canonical order.
    pub const ALL: [Self; 6] = [
        Self::P521,
        Self::Shrincs,
        Self::P521Shrincs,
        Self::K1P521,
        Self::K1Shrincs,
        Self::K1P521Shrincs,
    ];

    /// Stable string label for Parquet export and cohort reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::P521 => "p521",
            Self::Shrincs => "shrincs",
            Self::P521Shrincs => "p521+shrincs",
            Self::K1P521 => "k1+p521",
            Self::K1Shrincs => "k1+shrincs",
            Self::K1P521Shrincs => "k1+p521+shrincs",
        }
    }

    /// Returns `true` if this key type includes a SHRINCS component.
    pub const fn includes_shrincs(self) -> bool {
        matches!(
            self,
            Self::Shrincs | Self::P521Shrincs | Self::K1Shrincs | Self::K1P521Shrincs
        )
    }

    /// Returns `true` if this key type includes a `secp521r1` component.
    pub const fn includes_p521(self) -> bool {
        matches!(
            self,
            Self::P521 | Self::P521Shrincs | Self::K1P521 | Self::K1P521Shrincs
        )
    }

    /// Returns `true` if this key type includes an additive `secp256k1` component.
    pub const fn includes_secp256k1(self) -> bool {
        matches!(self, Self::K1P521 | Self::K1Shrincs | Self::K1P521Shrincs)
    }

    /// Minimum witness weight units (WU) under Waystone (`Delving #3789` posts `#1` & `#107`),
    /// assuming stateful counter `0` (548 B SHRINCS sig) when SHRINCS is present and `depth`
    /// Merkle control-block siblings.
    pub const fn waystone_min_witness_wu(self, merkle_depth: u8) -> usize {
        // Pubkey bytes + 1B prefix + script push/OP_CHECKSIG (~3-4 WU) + sig bytes + control block
        let (pk_bytes, sig_bytes) = match self {
            Self::P521 => (1 + 66, 131),
            Self::Shrincs => (1 + 48, 548),
            Self::P521Shrincs => (1 + 66 + 48, 131 + 548),
            Self::K1P521 => (1 + 32 + 66, 64 + 131),
            Self::K1Shrincs => (1 + 32 + 48, 64 + 548),
            Self::K1P521Shrincs => (1 + 32 + 66 + 48, 64 + 131 + 548),
        };
        let script_wu = pk_bytes + 3; // push opcode + OP_CHECKSIG
        let cb_wu = 1 + (merkle_depth as usize) * 32;
        script_wu + sig_bytes + cb_wu + 6 // stack item compact sizes
    }
}

/// Script type of a UTXO / output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScriptKind {
    /// Legacy pre-SegWit P2PKH (cannot be reordered under `SIGHASH_SINGLE | SIGHASH_ANYONECANPAY`).
    PreSegwitP2pkh,
    /// SegWit v0 P2WPKH (eligible for PR #4 non-interactive aggregation).
    SegwitV0P2wpkh,
    /// SegWit v1 Taproot P2TR (eligible for PR #4 non-interactive aggregation).
    TaprootP2tr,
    /// SegWit v2 P2MR (BIP 360).
    P2mrWitnessV2,
    /// `OP_RETURN` data carrier output (e.g., 12-byte recovery sub-account announcement).
    OpReturn,
}

impl ScriptKind {
    /// Returns `true` if `SIGHASH_SINGLE | SIGHASH_ANYONECANPAY` allows non-interactive pair
    /// reordering/aggregation (SegWit v0 / Taproot only; `false` for pre-SegWit per PR #4:39).
    pub const fn supports_pr4_aggregation(self) -> bool {
        matches!(self, Self::SegwitV0P2wpkh | Self::TaprootP2tr)
    }

    /// Short string label for Parquet export.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PreSegwitP2pkh => "p2pkh",
            Self::SegwitV0P2wpkh => "p2wpkh",
            Self::TaprootP2tr => "p2tr",
            Self::P2mrWitnessV2 => "p2mr",
            Self::OpReturn => "op_return",
        }
    }
}

/// Unspent output held by a simulated wallet prior to spending or migration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimUtxo {
    /// Globally unique synthetic outpoint identifier.
    pub outpoint_id: u64,
    /// Ground-truth owning wallet ID.
    pub wallet_id: u32,
    /// Script type of this UTXO.
    pub script_kind: ScriptKind,
    /// Logical `scriptPubKey` identifier (shared across UTXOs iff the address was reused).
    pub spk_id: u64,
    /// Value in satoshis.
    pub value_sats: u64,
    /// Current confirmation depth (determines BIP-68 `nSequence` eligibility `< 65,535`).
    pub confirmations: u32,
}

/// Simulated transaction input carrying parsed witness features relevant to chain analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimInput {
    /// Outpoint being spent.
    pub prev_outpoint_id: u64,
    /// Ground-truth wallet ID that owns this input.
    pub prev_wallet_id: u32,
    /// Script pubkey ID being spent.
    pub prev_spk_id: u64,
    /// Script type of the spent UTXO.
    pub prev_script_kind: ScriptKind,
    /// P2MR leaf version (`Some(0xc2)` PQC or `Some(0xc4)` ECC) if spending P2MR.
    pub leaf_version: Option<u8>,
    /// Waystone / `CHECKSIGMUX` key type revealed on spend (`None` for legacy/Taproot spends).
    pub waystone_key_type: Option<WaystoneKeyType>,
    /// P2MR control-block Merkle depth `m = (control_block.len() - 1) / 32`.
    pub p2mr_merkle_depth: Option<u8>,
    /// Sibling tapleaf hash revealed in the P2MR control block (`control_block[1..33]`).
    pub control_block_sibling_hash: Option<[u8; 32]>,
    /// Raw 48-byte SHRINCS public key revealed in the leaf script when spending leaf `0xc2`.
    pub revealed_shrincs_pk: Option<[u8; 48]>,
    /// Byte 0 of a SHRINCS signature (`leaf_height`; `0xff` denotes stateless fallback).
    pub shrincs_leaf_height: Option<u8>,
    /// Exact UXMSS-254 signing counter exposed on-chain (`0..=254`) when spending statefully.
    pub shrincs_counter: Option<u8>,
    /// `true` iff this input spent via the 5,777-byte stateless SHRINCS fallback (`sig[0] == 0xff`).
    pub shrincs_is_stateless: bool,
    /// Total witness byte length for this input.
    pub witness_bytes: usize,
    /// `nSequence` value (carries BIP-68 relative locktime when bit 31 is clear).
    pub sequence: u32,
}

/// Simulated transaction output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimOutput {
    /// Newly created outpoint ID.
    pub outpoint_id: u64,
    /// Ground-truth owning wallet ID (`None` for unspendable `OP_RETURN`).
    pub wallet_id: Option<u32>,
    /// Logical `scriptPubKey` identifier.
    pub spk_id: u64,
    /// Script type of this output.
    pub script_kind: ScriptKind,
    /// Value in satoshis.
    pub value_sats: u64,
    /// Payload length if `script_kind == ScriptKind::OpReturn`.
    pub op_return_len: Option<usize>,
}

/// Ground-truth transaction tag for specialized detector evaluations (PayJoin, recovery sweeps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxGroundTruthKind {
    /// Standard single-wallet spend.
    NormalSpend,
    /// Migration transaction (isolated or aggregated).
    Migration,
    /// 2-party PayJoin transaction combining sender + receiver inputs.
    PayJoin {
        /// Ground-truth sender wallet ID.
        sender_wallet: u32,
        /// Ground-truth receiver wallet ID.
        receiver_wallet: u32,
    },
    /// Seed-restore recovery sweep (stateless input + 12B masked `OP_RETURN` + change).
    RecoverySweep,
}

/// Complete simulated transaction with ground truth.
#[derive(Debug, Clone, PartialEq)]
pub struct SimTx {
    /// Synthetic transaction ID.
    pub tx_id: u64,
    /// Transaction `nVersion`.
    pub version: i32,
    /// Transaction `nLockTime`.
    pub locktime: u32,
    /// Feerate in sat/vB.
    pub feerate_sat_vb: f64,
    /// Estimated virtual size in vbytes.
    pub vbytes: usize,
    /// Ground-truth classification.
    pub kind: TxGroundTruthKind,
    /// Transaction inputs.
    pub inputs: Vec<SimInput>,
    /// Transaction outputs.
    pub outputs: Vec<SimOutput>,
}

/// Full simulated ledger ready for heuristic evaluation and Apache Parquet export.
#[derive(Debug, Default, Clone)]
pub struct SimLedger {
    /// Ordered simulated transactions.
    pub txs: Vec<SimTx>,
}

impl SimLedger {
    /// Total virtual size across all transactions in the ledger.
    pub fn total_vbytes(&self) -> usize {
        self.txs.iter().map(|t| t.vbytes).sum()
    }
}
