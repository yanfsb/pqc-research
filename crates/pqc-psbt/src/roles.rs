//! BIP-174 / MIT-DCI PR #6 Updater, External Signer, and Finalizer roles for P2MR PSBTs.

use bitcoin::hashes::Hash;
use bitcoin::sighash::{Prevouts, SighashCache, TapSighashType};
use bitcoin::taproot::TapLeafHash;
use bitcoin::{Psbt, TxOut, Witness};
use p521::ecdsa::signature::{Signer as _, Verifier as _};
use p521::ecdsa::{
    Signature as P521EcdsaSig, SigningKey as P521SigningKey, VerifyingKey as P521VerifyingKey,
};
use pqc_kdf::DerivationKdf;
use pqc_mskd::{ExtendedSecretKey, MasterFingerprintKind, SigningPolicy};
use pqc_p2mr::{DerivedP2mrOutput, P2mrLeafVersion};
use pqc_schemes::{P521Profile, P521PublicKey, SchemeProfile, ShrincsTestProfile};
use pqc_state::{CounterDecision, ShrincsCounterStore};
use sha2::{Digest, Sha256};

use crate::fields::{
    read_input_alg_key_origins, read_input_alg_script_sigs, read_input_p2mr_leaf_scripts,
    read_output_alg_key_origins, strip_input_pqc_fields, write_input_alg_key_origin,
    write_input_alg_script_sig, write_input_p2mr_leaf_script, write_output_alg_key_origin,
    AlgKeyOriginEntry, AlgScriptSigEntry,
};
use crate::PsbtPqcError;

/// Tag byte marking a stateful test SHRINCS signature produced by [`sign_p2mr_input_shrincs`].
pub const TEST_SHRINCS_TAG_STATEFUL: u8 = 0x01;

/// Tag byte marking a stateless fallback test SHRINCS signature produced by [`sign_p2mr_input_shrincs`].
pub const TEST_SHRINCS_TAG_STATELESS: u8 = 0xff;

/// Report returned when signing a P2MR input with a SHRINCS key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShrincsSignedReport {
    /// Leaf hash signed.
    pub leaf_hash: TapLeafHash,
    /// Counter decision enforced by [`ShrincsCounterStore`].
    pub decision: CounterDecision,
}

/// Report returned after finalizing a P2MR PSBT input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinalizedLeafReport {
    /// Chosen leaf version (`0xc2` PQC or `0xc4` ECC).
    pub leaf_version: P2mrLeafVersion,
    /// Chosen tapleaf hash.
    pub leaf_hash: TapLeafHash,
    /// Total witness byte length of the finalized input.
    pub witness_size: usize,
}

/// **Updater role (input):** populates `PSBT_IN_P2MR_LEAF_SCRIPT` and `PSBT_IN_ALG_KEY_ORIGIN`
/// from a derived P2MR output.
pub fn update_p2mr_input(
    psbt: &mut Psbt,
    input_index: usize,
    output: &DerivedP2mrOutput,
) -> Result<(), PsbtPqcError> {
    let input = psbt
        .inputs
        .get_mut(input_index)
        .ok_or(PsbtPqcError::IndexOutOfBounds(input_index))?;

    for entry in output.tree.entries() {
        write_input_p2mr_leaf_script(input, &entry.control_block, &entry.script)?;
    }

    for k in &output.keys {
        let mfp = match k.origin.master_fingerprint {
            MasterFingerprintKind::AlgorithmTree(fp) | MasterFingerprintKind::Bip32Root(fp) => fp,
        };
        write_input_alg_key_origin(
            input,
            &AlgKeyOriginEntry {
                alg_id: k.alg_id,
                pubkey: k.pubkey_bytes.clone(),
                leaf_hashes: k.leaf_hashes.clone(),
                master_fingerprint: mfp,
                path: k.origin.path.clone(),
            },
        )?;
    }
    Ok(())
}

/// **Updater role (output):** populates `PSBT_OUT_ALG_KEY_ORIGIN` for change output verification.
pub fn update_p2mr_output(
    psbt: &mut Psbt,
    output_index: usize,
    output: &DerivedP2mrOutput,
) -> Result<(), PsbtPqcError> {
    let psbt_out = psbt
        .outputs
        .get_mut(output_index)
        .ok_or(PsbtPqcError::IndexOutOfBounds(output_index))?;

    for k in &output.keys {
        let mfp = match k.origin.master_fingerprint {
            MasterFingerprintKind::AlgorithmTree(fp) | MasterFingerprintKind::Bip32Root(fp) => fp,
        };
        write_output_alg_key_origin(
            psbt_out,
            &AlgKeyOriginEntry {
                alg_id: k.alg_id,
                pubkey: k.pubkey_bytes.clone(),
                leaf_hashes: k.leaf_hashes.clone(),
                master_fingerprint: mfp,
                path: k.origin.path.clone(),
            },
        )?;
    }
    Ok(())
}

/// Computes the 32-byte BIP-342 tapscript sighash for `input_index` and `leaf_hash`.
pub fn compute_p2mr_sighash(
    psbt: &Psbt,
    input_index: usize,
    leaf_hash: TapLeafHash,
    sighash_type: TapSighashType,
) -> Result<[u8; 32], PsbtPqcError> {
    let mut prevouts = Vec::with_capacity(psbt.inputs.len());
    for (idx, inp) in psbt.inputs.iter().enumerate() {
        let utxo = inp
            .witness_utxo
            .as_ref()
            .ok_or(PsbtPqcError::MissingWitnessUtxo(idx))?;
        prevouts.push(utxo.clone());
    }
    let mut cache = SighashCache::new(&psbt.unsigned_tx);
    let sighash = cache
        .taproot_script_spend_signature_hash(
            input_index,
            &Prevouts::All(&prevouts),
            leaf_hash,
            sighash_type,
        )
        .map_err(|e| PsbtPqcError::Sighash(e.to_string()))?;
    Ok(sighash.to_byte_array())
}

/// **External Signer role (P-521):** follows MIT-DCI PR #6 steps 1–6 using real `RustCrypto/p521`
/// signatures over the BIP-342 tapscript sighash.
///
/// Only signs leaves whose `PSBT_IN_P2MR_LEAF_SCRIPT` control block and script cryptographically
/// commit to `witness_utxo.script_pubkey`.
pub fn sign_p2mr_input_p521<K: DerivationKdf>(
    psbt: &mut Psbt,
    input_index: usize,
    kdf: &K,
    p521_master: &ExtendedSecretKey<P521Profile>,
) -> Result<Vec<TapLeafHash>, PsbtPqcError> {
    let my_mfp = p521_master.fingerprint(kdf)?;
    let prevout_spk = input_prevout_spk(psbt, input_index)?;

    let (origins, leaf_scripts) = {
        let input = psbt
            .inputs
            .get(input_index)
            .ok_or(PsbtPqcError::IndexOutOfBounds(input_index))?;
        (
            read_input_alg_key_origins(input)?,
            read_input_p2mr_leaf_scripts(input)?,
        )
    };

    let mut signed_leaves = Vec::new();
    for origin in origins {
        // Step 1: skip mismatched fingerprint or alg_id.
        if origin.master_fingerprint != my_mfp || origin.alg_id != P521Profile::ALG_ID {
            continue;
        }
        // Step 2 & 3: derive along path and confirm pubkey matches.
        let derived = p521_master.derive_path(kdf, &origin.path)?;
        let expected_pk = P521Profile::ser_pk(&derived.public_key());
        if expected_pk != origin.pubkey {
            continue;
        }

        let signing_key = P521SigningKey::from_slice(&derived.secret_key().to_bytes())
            .map_err(|e| PsbtPqcError::P521Sign(e.to_string()))?;

        // Step 4 & 5: verify P2MR commitment for every listed leaf before signing.
        for &leaf_hash in &origin.leaf_hashes {
            let Some(leaf_entry) = find_committed_leaf(&leaf_scripts, leaf_hash, &prevout_spk)
            else {
                continue;
            };
            let sighash_type = match leaf_entry.leaf_version {
                P2mrLeafVersion::Ecc => TapSighashType::Default,
                P2mrLeafVersion::Pqc => TapSighashType::All,
            };
            let sighash = compute_p2mr_sighash(psbt, input_index, leaf_hash, sighash_type)?;
            let sig: P521EcdsaSig = signing_key.sign(&sighash);
            let sig_bytes = sig.to_bytes().to_vec();

            let input = psbt
                .inputs
                .get_mut(input_index)
                .ok_or(PsbtPqcError::IndexOutOfBounds(input_index))?;
            write_input_alg_script_sig(
                input,
                &AlgScriptSigEntry {
                    alg_id: P521Profile::ALG_ID,
                    pubkey: origin.pubkey.clone(),
                    leaf_hash,
                    signature: sig_bytes,
                },
            )?;
            signed_leaves.push(leaf_hash);
        }
    }
    Ok(signed_leaves)
}

/// Verifies a `RustCrypto/p521` signature produced by [`sign_p2mr_input_p521`] against `pubkey`
/// and `sighash`.
pub fn verify_p521_signature(pubkey: &P521PublicKey, sighash: &[u8; 32], sig_bytes: &[u8]) -> bool {
    let Ok(vk) = P521VerifyingKey::from_sec1_bytes(&pubkey.to_bytes()) else {
        return false;
    };
    let Ok(sig) = P521EcdsaSig::from_slice(sig_bytes) else {
        return false;
    };
    vk.verify(sighash, &sig).is_ok()
}

/// **External Signer role (SHRINCS):** verifies P2MR commitment *before* reserving a monotonic
/// counter from `counter_store` under `policy`, then writes `PSBT_IN_ALG_SCRIPT_SIG`.
///
/// Uses a deterministic test signature envelope (`[mode_tag, counter_or_zero(8B), sha256_tag(32B), sighash_type]`)
/// until a consensus SHRINCS signing backend is wired in Phase 3.
pub fn sign_p2mr_input_shrincs<K: DerivationKdf, S: ShrincsCounterStore>(
    psbt: &mut Psbt,
    input_index: usize,
    kdf: &K,
    shrincs_master: &ExtendedSecretKey<ShrincsTestProfile>,
    counter_store: &mut S,
    policy: SigningPolicy,
) -> Result<Vec<ShrincsSignedReport>, PsbtPqcError> {
    let my_mfp = shrincs_master.fingerprint(kdf)?;
    let prevout_spk = input_prevout_spk(psbt, input_index)?;

    let (origins, leaf_scripts) = {
        let input = psbt
            .inputs
            .get(input_index)
            .ok_or(PsbtPqcError::IndexOutOfBounds(input_index))?;
        (
            read_input_alg_key_origins(input)?,
            read_input_p2mr_leaf_scripts(input)?,
        )
    };

    let mut reports = Vec::new();
    for origin in origins {
        if origin.master_fingerprint != my_mfp || origin.alg_id != ShrincsTestProfile::ALG_ID {
            continue;
        }
        let derived = shrincs_master.derive_hardened_path(kdf, &origin.path)?;
        let pk = derived.public_key();
        let expected_pk = ShrincsTestProfile::ser_pk(&pk);
        if expected_pk != origin.pubkey {
            continue;
        }

        for &leaf_hash in &origin.leaf_hashes {
            // CRITICAL: verify commitment to witness_utxo BEFORE reserving any stateful counter!
            let Some(_leaf_entry) = find_committed_leaf(&leaf_scripts, leaf_hash, &prevout_spk)
            else {
                continue;
            };
            let sighash = compute_p2mr_sighash(psbt, input_index, leaf_hash, TapSighashType::All)?;
            let decision = counter_store.reserve_for_signing(pk.to_bytes(), sighash, policy)?;

            let sig_bytes =
                build_test_shrincs_sig(derived.secret_key().to_bytes(), sighash, decision);
            let input = psbt
                .inputs
                .get_mut(input_index)
                .ok_or(PsbtPqcError::IndexOutOfBounds(input_index))?;
            write_input_alg_script_sig(
                input,
                &AlgScriptSigEntry {
                    alg_id: ShrincsTestProfile::ALG_ID,
                    pubkey: origin.pubkey.clone(),
                    leaf_hash,
                    signature: sig_bytes,
                },
            )?;
            reports.push(ShrincsSignedReport {
                leaf_hash,
                decision,
            });
        }
    }
    Ok(reports)
}

/// **Signer change-output verification (PR #6 steps 1–3 on `PSBT_OUT_ALG_KEY_ORIGIN`):**
/// confirms that every `PSBT_OUT_ALG_KEY_ORIGIN` matching our P-521 or SHRINCS master fingerprint
/// derives the exact pubkey claimed in the output.
pub fn verify_p2mr_change_output<K: DerivationKdf>(
    psbt: &Psbt,
    output_index: usize,
    kdf: &K,
    p521_master: Option<&ExtendedSecretKey<P521Profile>>,
    shrincs_master: Option<&ExtendedSecretKey<ShrincsTestProfile>>,
) -> Result<bool, PsbtPqcError> {
    let psbt_out = psbt
        .outputs
        .get(output_index)
        .ok_or(PsbtPqcError::IndexOutOfBounds(output_index))?;
    let origins = read_output_alg_key_origins(psbt_out)?;
    if origins.is_empty() {
        return Ok(false);
    }

    let mut verified_any = false;
    for origin in origins {
        if let Some(pm) = p521_master {
            if origin.alg_id == P521Profile::ALG_ID
                && origin.master_fingerprint == pm.fingerprint(kdf)?
            {
                let derived = pm.derive_path(kdf, &origin.path)?;
                if P521Profile::ser_pk(&derived.public_key()) != origin.pubkey {
                    return Ok(false);
                }
                verified_any = true;
            }
        }
        if let Some(sm) = shrincs_master {
            if origin.alg_id == ShrincsTestProfile::ALG_ID
                && origin.master_fingerprint == sm.fingerprint(kdf)?
            {
                let derived = sm.derive_hardened_path(kdf, &origin.path)?;
                if ShrincsTestProfile::ser_pk(&derived.public_key()) != origin.pubkey {
                    return Ok(false);
                }
                verified_any = true;
            }
        }
    }
    Ok(verified_any)
}

/// **Finalizer role (PR #6):** picks a committed leaf with a complete signature stack (preferring
/// `preferred_leaf` if satisfied, otherwise smallest witness), constructs
/// `PSBT_IN_FINAL_SCRIPTWITNESS`, and strips all intermediate `PQC_PR6` fields.
pub fn finalize_p2mr_input(
    psbt: &mut Psbt,
    input_index: usize,
    preferred_leaf: Option<P2mrLeafVersion>,
) -> Result<FinalizedLeafReport, PsbtPqcError> {
    let prevout_spk = input_prevout_spk(psbt, input_index)?;

    let (leaf_scripts, sigs) = {
        let input = psbt
            .inputs
            .get(input_index)
            .ok_or(PsbtPqcError::IndexOutOfBounds(input_index))?;
        (
            read_input_p2mr_leaf_scripts(input)?,
            read_input_alg_script_sigs(input)?,
        )
    };

    let mut candidates: Vec<(P2mrLeafVersion, TapLeafHash, Witness)> = Vec::new();

    for entry in &leaf_scripts {
        if !entry
            .control_block
            .verify_commitment(&entry.script, &prevout_spk)
        {
            continue;
        }
        let lh =
            TapLeafHash::from_script(&entry.script, entry.leaf_version.to_taproot_leaf_version());
        let leaf_sigs: Vec<&AlgScriptSigEntry> =
            sigs.iter().filter(|s| s.leaf_hash == lh).collect();
        if leaf_sigs.is_empty() {
            continue;
        }

        // Order weakest-first if hybrid (P-521 then SHRINCS), matching hybrid spec.
        let mut combined_sig = Vec::new();
        if let Some(p521_sig) = leaf_sigs.iter().find(|s| s.alg_id == P521Profile::ALG_ID) {
            // Cryptographically verify P-521 signatures before accepting as finalizable!
            let sh_type = match entry.leaf_version {
                P2mrLeafVersion::Ecc => TapSighashType::Default,
                P2mrLeafVersion::Pqc => TapSighashType::All,
            };
            let sighash = compute_p2mr_sighash(psbt, input_index, lh, sh_type)?;
            let pk = P521PublicKey::from_compressed_bytes(&p521_sig.pubkey)
                .map_err(|e| PsbtPqcError::MalformedField(e.to_string()))?;
            if !verify_p521_signature(&pk, &sighash, &p521_sig.signature) {
                continue;
            }
            combined_sig.extend_from_slice(&p521_sig.signature);
        }
        if let Some(sh_sig) = leaf_sigs
            .iter()
            .find(|s| s.alg_id == ShrincsTestProfile::ALG_ID)
        {
            combined_sig.extend_from_slice(&sh_sig.signature);
        }

        // For PQC leaves, require a SHRINCS signature; for ECC leaves, require a P-521 signature.
        let has_required = match entry.leaf_version {
            P2mrLeafVersion::Ecc => leaf_sigs.iter().any(|s| s.alg_id == P521Profile::ALG_ID),
            P2mrLeafVersion::Pqc => leaf_sigs
                .iter()
                .any(|s| s.alg_id == ShrincsTestProfile::ALG_ID),
        };
        if !has_required {
            continue;
        }

        let mut witness = Witness::new();
        witness.push(combined_sig);
        witness.push(entry.script.as_bytes());
        witness.push(entry.control_block.to_bytes());
        candidates.push((entry.leaf_version, lh, witness));
    }

    if candidates.is_empty() {
        return Err(PsbtPqcError::NoSatisfiedLeaf(input_index));
    }

    // Prefer caller's requested leaf version if present; otherwise pick smallest witness.
    candidates.sort_by_key(|(ver, _, w)| {
        let pref = if preferred_leaf == Some(*ver) {
            0u8
        } else {
            1u8
        };
        (pref, w.size())
    });

    let (leaf_version, leaf_hash, witness) = candidates.remove(0);
    let witness_size = witness.size();

    let input = psbt
        .inputs
        .get_mut(input_index)
        .ok_or(PsbtPqcError::IndexOutOfBounds(input_index))?;
    input.final_script_witness = Some(witness);
    strip_input_pqc_fields(input);

    Ok(FinalizedLeafReport {
        leaf_version,
        leaf_hash,
        witness_size,
    })
}

fn input_prevout_spk(psbt: &Psbt, input_index: usize) -> Result<bitcoin::ScriptBuf, PsbtPqcError> {
    let input = psbt
        .inputs
        .get(input_index)
        .ok_or(PsbtPqcError::IndexOutOfBounds(input_index))?;
    let utxo: &TxOut = input
        .witness_utxo
        .as_ref()
        .ok_or(PsbtPqcError::MissingWitnessUtxo(input_index))?;
    Ok(utxo.script_pubkey.clone())
}

fn find_committed_leaf<'a>(
    leaves: &'a [crate::fields::P2mrLeafScriptEntry],
    leaf_hash: TapLeafHash,
    prevout_spk: &bitcoin::Script,
) -> Option<&'a crate::fields::P2mrLeafScriptEntry> {
    leaves.iter().find(|entry| {
        let lh =
            TapLeafHash::from_script(&entry.script, entry.leaf_version.to_taproot_leaf_version());
        lh == leaf_hash
            && entry
                .control_block
                .verify_commitment(&entry.script, prevout_spk)
    })
}

fn build_test_shrincs_sig(
    sk_seed: [u8; 48],
    sighash: [u8; 32],
    decision: CounterDecision,
) -> Vec<u8> {
    let (mode_tag, counter_val) = match decision {
        CounterDecision::Stateful { counter, .. } => (TEST_SHRINCS_TAG_STATEFUL, counter),
        CounterDecision::StatelessFallback(_) => (TEST_SHRINCS_TAG_STATELESS, u64::MAX),
    };
    let mut h = Sha256::new();
    h.update(b"TEST-SHRINCS-SIG/v0");
    h.update(sk_seed);
    h.update(sighash);
    h.update([mode_tag]);
    h.update(counter_val.to_le_bytes());
    let digest = h.finalize();

    let mut out = Vec::with_capacity(1 + 8 + 32 + 1);
    out.push(mode_tag);
    out.extend_from_slice(&counter_val.to_le_bytes());
    out.extend_from_slice(&digest);
    out.push(TapSighashType::All as u8);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitcoin::absolute::LockTime;
    use bitcoin::transaction::Version;
    use bitcoin::{Amount, OutPoint, ScriptBuf, Sequence, Transaction, TxIn};
    use pqc_kdf::HkdfSha512Kdf;
    use pqc_mskd::{DerivationPath, BIP360_PURPOSE};
    use pqc_p2mr::WatchOnlyHybridAccount;
    use pqc_state::{FallbackReason, MemoryCounterStore};

    const SEED: [u8; 16] = [0x33u8; 16];

    fn make_psbt(prevout_spk: ScriptBuf, change_spk: ScriptBuf) -> Psbt {
        let unsigned_tx = Transaction {
            version: Version::TWO,
            lock_time: LockTime::ZERO,
            input: vec![TxIn {
                previous_output: OutPoint::null(),
                script_sig: ScriptBuf::new(),
                sequence: Sequence::ENABLE_RBF_NO_LOCKTIME,
                witness: Witness::new(),
            }],
            output: vec![TxOut {
                value: Amount::from_sat(90_000),
                script_pubkey: change_spk,
            }],
        };
        let mut psbt = Psbt::from_unsigned_tx(unsigned_tx).expect("psbt");
        psbt.inputs[0].witness_utxo = Some(TxOut {
            value: Amount::from_sat(100_000),
            script_pubkey: prevout_spk,
        });
        psbt
    }

    #[test]
    fn full_pr6_psbt_roundtrip_ecc_and_pqc_paths() {
        let kdf = HkdfSha512Kdf;
        let acc_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0).expect("acc");

        let p521_master = ExtendedSecretKey::<P521Profile>::from_seed(&kdf, &SEED).expect("p521");
        let p521_mfp =
            MasterFingerprintKind::AlgorithmTree(p521_master.fingerprint(&kdf).expect("fp"));
        let p521_xpk = p521_master
            .derive_hardened_path(&kdf, &acc_path)
            .expect("acc")
            .to_extended_public_key();

        let shrincs_master =
            ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &SEED).expect("shrincs");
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
            pqc_mskd::KeyOrigin {
                alg_id: ShrincsTestProfile::ALG_ID,
                master_fingerprint: shrincs_mfp,
                path: acc_path,
            },
            true,
        );

        let recv_out = watch_only.derive_output(&kdf, false, 0).expect("recv");
        let change_out = watch_only.derive_output(&kdf, true, 0).expect("change");

        // --- Flow 1: Everyday ECC P-521 spend + change output verification ---
        let mut psbt = make_psbt(
            recv_out.script_pubkey().clone(),
            change_out.script_pubkey().clone(),
        );
        update_p2mr_input(&mut psbt, 0, &recv_out).expect("update in");
        update_p2mr_output(&mut psbt, 0, &change_out).expect("update out");

        assert!(verify_p2mr_change_output(
            &psbt,
            0,
            &kdf,
            Some(&p521_master),
            Some(&shrincs_master)
        )
        .expect("verify change"));

        let signed = sign_p2mr_input_p521(&mut psbt, 0, &kdf, &p521_master).expect("sign p521");
        assert_eq!(signed.len(), 2, "both ECC leaf and hybrid P-521 key signed");

        let report =
            finalize_p2mr_input(&mut psbt, 0, Some(P2mrLeafVersion::Ecc)).expect("finalize");
        assert_eq!(report.leaf_version, P2mrLeafVersion::Ecc);
        assert!(psbt.inputs[0].final_script_witness.is_some());
        assert!(
            psbt.inputs[0].proprietary.is_empty(),
            "PR #6 fields stripped"
        );

        // --- Flow 2: Post-restore PQC fallback (StatelessOnly policy -> counter never incremented) ---
        let mut psbt_pqc = make_psbt(
            recv_out.script_pubkey().clone(),
            change_out.script_pubkey().clone(),
        );
        update_p2mr_input(&mut psbt_pqc, 0, &recv_out).expect("update in");

        let mut store = MemoryCounterStore::new();
        store
            .register_new_key(shrincs_pk.to_bytes(), 10)
            .expect("reg");

        let sh_reports = sign_p2mr_input_shrincs(
            &mut psbt_pqc,
            0,
            &kdf,
            &shrincs_master,
            &mut store,
            SigningPolicy::StatelessOnly,
        )
        .expect("sign shrincs stateless");
        assert_eq!(sh_reports.len(), 1);
        assert_eq!(
            sh_reports[0].decision,
            CounterDecision::StatelessFallback(FallbackReason::PolicyStatelessOnly)
        );
        assert_eq!(store.next_counter(shrincs_pk.to_bytes()), Some(0));

        // Also sign the P-521 hybrid half and finalize the PQC leaf.
        sign_p2mr_input_p521(&mut psbt_pqc, 0, &kdf, &p521_master).expect("sign p521");
        let pqc_report = finalize_p2mr_input(&mut psbt_pqc, 0, Some(P2mrLeafVersion::Pqc))
            .expect("finalize pqc");
        assert_eq!(pqc_report.leaf_version, P2mrLeafVersion::Pqc);
    }

    #[test]
    fn signer_refuses_uncommitted_leaf_without_burning_shrincs_counter() {
        let kdf = HkdfSha512Kdf;
        let acc_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0).expect("acc");
        let p521_master = ExtendedSecretKey::<P521Profile>::from_seed(&kdf, &SEED).expect("p521");
        let p521_mfp =
            MasterFingerprintKind::AlgorithmTree(p521_master.fingerprint(&kdf).expect("fp"));
        let p521_xpk = p521_master
            .derive_hardened_path(&kdf, &acc_path)
            .expect("acc")
            .to_extended_public_key();
        let shrincs_master =
            ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &SEED).expect("shrincs");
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
            pqc_mskd::KeyOrigin {
                alg_id: ShrincsTestProfile::ALG_ID,
                master_fingerprint: shrincs_mfp,
                path: acc_path,
            },
            false,
        );
        let out0 = watch_only.derive_output(&kdf, false, 0).expect("out0");
        let out1 = watch_only.derive_output(&kdf, false, 1).expect("out1");

        // Malicious PSBT: prevout is out1, but leaf scripts / origins belong to out0!
        let mut psbt = make_psbt(out1.script_pubkey().clone(), out1.script_pubkey().clone());
        update_p2mr_input(&mut psbt, 0, &out0).expect("update forged");

        let mut store = MemoryCounterStore::new();
        store
            .register_new_key(shrincs_pk.to_bytes(), 10)
            .expect("reg");

        let reports = sign_p2mr_input_shrincs(
            &mut psbt,
            0,
            &kdf,
            &shrincs_master,
            &mut store,
            SigningPolicy::StatefulAllowed,
        )
        .expect("signer runs");
        assert!(reports.is_empty(), "must refuse to sign uncommitted leaf");
        assert_eq!(
            store.next_counter(shrincs_pk.to_bytes()),
            Some(0),
            "must NOT burn stateful counter on uncommitted leaf!"
        );
    }
}
