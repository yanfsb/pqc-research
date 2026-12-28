//! Algorithm-agnostic PSBT fields (MIT-DCI PR #6) and P2MR signing/finalization roles.
//!
//! Implements the four PSBT fields proposed in `mit-dci/P2MR-Wallet-Proposals#6`
//! (`generic-psbt-signing-fields.md`):
//! - `PSBT_IN_ALG_KEY_ORIGIN`
//! - `PSBT_IN_ALG_SCRIPT_SIG`
//! - `PSBT_IN_P2MR_LEAF_SCRIPT`
//! - `PSBT_OUT_ALG_KEY_ORIGIN`
//!
//! Because BIP keytype numbers are still `TBD` in PR #6, fields are carried inside BIP-174
//! proprietary maps (`prefix = b"PQC_PR6"`) using the exact PR #6 `keydata` and `valuedata`
//! layouts. Swapping to assigned standard keytypes later requires changing only the map lookup
//! wrapper in [`fields`].
//!
//! **Upstream discrepancy noted:** MIT-DCI PR #2 defines `alg_id` as 31-bit (4 bytes), while PR #6
//! defines `alg_id` as 1 byte. [`fields::alg_id_to_psbt_byte`] checks `alg_id <= 0xff` explicitly.

pub mod fields;
pub mod roles;

use pqc_mskd::MskdError;
use pqc_p2mr::P2mrError;
use pqc_state::StateError;
use thiserror::Error;

pub use fields::{
    read_input_alg_key_origins, read_input_alg_script_sigs, read_input_p2mr_leaf_scripts,
    read_output_alg_key_origins, strip_input_pqc_fields, write_input_alg_key_origin,
    write_input_alg_script_sig, write_input_p2mr_leaf_script, write_output_alg_key_origin,
    AlgKeyOriginEntry, AlgScriptSigEntry, P2mrLeafScriptEntry, PSBT_PQC_PROPRIETARY_PREFIX,
};
pub use roles::{
    compute_p2mr_sighash, finalize_p2mr_input, sign_p2mr_input_p521, sign_p2mr_input_shrincs,
    update_p2mr_input, update_p2mr_output, verify_p2mr_change_output, verify_p521_signature,
    FinalizedLeafReport, ShrincsSignedReport,
};

/// Errors returned by P2MR PSBT field parsing, signing, and finalization.
#[derive(Debug, Error)]
pub enum PsbtPqcError {
    /// `alg_id` exceeds the 1-byte limit assumed by MIT-DCI PR #6.
    #[error("alg_id {0} exceeds 1-byte PR #6 PSBT encoding")]
    AlgIdTooWide(u32),
    /// Malformed PSBT proprietary field payload.
    #[error("malformed PSBT PQC field: {0}")]
    MalformedField(String),
    /// Requested PSBT input or output index does not exist.
    #[error("PSBT index {0} out of bounds")]
    IndexOutOfBounds(usize),
    /// Missing `witness_utxo` required for sighash and P2MR commitment verification.
    #[error("missing witness_utxo for input {0}")]
    MissingWitnessUtxo(usize),
    /// Tapscript sighash computation failed.
    #[error("sighash error: {0}")]
    Sighash(String),
    /// Underlying P2MR error.
    #[error("p2mr error: {0}")]
    P2mr(#[from] P2mrError),
    /// Underlying MSKD derivation error.
    #[error("mskd error: {0}")]
    Mskd(#[from] MskdError),
    /// Underlying SHRINCS counter store error.
    #[error("counter store error: {0}")]
    State(#[from] StateError),
    /// Underlying P-521 signing error.
    #[error("p521 signing error: {0}")]
    P521Sign(String),
    /// No P2MR leaf had a complete valid set of signatures to finalize.
    #[error("no satisfied P2MR leaf available to finalize input {0}")]
    NoSatisfiedLeaf(usize),
}
