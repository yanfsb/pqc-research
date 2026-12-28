//! Concrete P2MR sub-account layouts (Layout A watch-only hybrid and Layout B hardened recovery).

use bitcoin::taproot::TapLeafHash;
use bitcoin::ScriptBuf;
use pqc_kdf::{AlgId, DerivationKdf};
use pqc_mskd::{
    derive_leaf_blinding_nonce, ChildNumber, DerivationPath, ExtendedPublicKey, ExtendedSecretKey,
    KeyOrigin, MasterFingerprintKind, SubaccountId,
};
use pqc_schemes::{P521Profile, SchemeProfile, ShrincsTestProfile, ShrincsTestPublicKey};

use crate::{P2mrError, P2mrKey, P2mrLeaf, P2mrLeafVersion, P2mrTree};

/// Per-key origin metadata emitted alongside a derived P2MR output for PSBT Updater population.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedKeyInfo {
    /// Algorithm identifier.
    pub alg_id: AlgId,
    /// Raw serialized public key bytes (`67B` P-521 SEC1 or `48B` SHRINCS).
    pub pubkey_bytes: Vec<u8>,
    /// Key origin (`alg_id`, master fingerprint, full derivation path).
    pub origin: KeyOrigin,
    /// Tapleaf hashes in which this key participates.
    pub leaf_hashes: Vec<TapLeafHash>,
}

/// Complete derived P2MR receive/change output ready for indexing and PSBT construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedP2mrOutput {
    /// Complete P2MR script tree (`>= 2` leaves) and witness v2 `script_pubkey`.
    pub tree: P2mrTree,
    /// Key origin metadata for every key appearing in `tree`.
    pub keys: Vec<DerivedKeyInfo>,
}

impl DerivedP2mrOutput {
    /// Convenience accessor for the witness v2 `ScriptBuf`.
    pub fn script_pubkey(&self) -> &ScriptBuf {
        self.tree.script_pubkey()
    }
}

/// **Layout A — Watch-Only Friendly Hybrid Sub-Account.**
///
/// Combines:
/// - **ECC leaf (`0xc4`):** unhardened P-521 key at `<0;1>/index` (watch-only derivable).
/// - **PQC leaf (`0xc2`):** static account SHRINCS key (standalone or hybrid with a **separate**
///   P-521 branch `<2;3>/index`, preventing `oryhp` `#3338/212` RBF key reuse) blinded with a
///   watch-only 16-byte nonce `<nonce> OP_DROP` (preventing `bitgould` `#3338/203` clustering).
#[derive(Debug, Clone)]
pub struct WatchOnlyHybridAccount {
    p521_account_xpk: ExtendedPublicKey<P521Profile>,
    p521_master_fp: MasterFingerprintKind,
    p521_account_path: DerivationPath,
    shrincs_static_pk: ShrincsTestPublicKey,
    shrincs_static_origin: KeyOrigin,
    hybrid_pqc_leaf: bool,
}

impl WatchOnlyHybridAccount {
    /// Creates a watch-only Layout A sub-account descriptor.
    pub fn new(
        p521_account_xpk: ExtendedPublicKey<P521Profile>,
        p521_master_fp: MasterFingerprintKind,
        p521_account_path: DerivationPath,
        shrincs_static_pk: ShrincsTestPublicKey,
        shrincs_static_origin: KeyOrigin,
        hybrid_pqc_leaf: bool,
    ) -> Self {
        Self {
            p521_account_xpk,
            p521_master_fp,
            p521_account_path,
            shrincs_static_pk,
            shrincs_static_origin,
            hybrid_pqc_leaf,
        }
    }

    /// Derives the complete P2MR output for `(is_change, index)` strictly from watch-only data.
    pub fn derive_output<K: DerivationKdf>(
        &self,
        kdf: &K,
        is_change: bool,
        index: u32,
    ) -> Result<DerivedP2mrOutput, P2mrError> {
        let ecc_change = if is_change { 1 } else { 0 };
        let ecc_rel = DerivationPath::new(vec![
            ChildNumber::normal(ecc_change).map_err(pqc_mskd::MskdError::from)?,
            ChildNumber::normal(index).map_err(pqc_mskd::MskdError::from)?,
        ]);
        let ecc_xpk = self
            .p521_account_xpk
            .derive_unhardened_path(kdf, &ecc_rel)?;
        let ecc_pk = *ecc_xpk.public_key();
        let ecc_full_path = self
            .p521_account_path
            .extend_child(ChildNumber::Normal(ecc_change))
            .extend_child(ChildNumber::Normal(index));

        let ecc_leaf = P2mrLeaf::new(P2mrLeafVersion::Ecc, P2mrKey::P521(ecc_pk), None)?;

        // Always blind the static SHRINCS fallback leaf per address (Delving #3338/203).
        let blinding_nonce = derive_leaf_blinding_nonce(&self.p521_account_xpk, ecc_change, index);

        let (pqc_leaf, hybrid_p521_info) = if self.hybrid_pqc_leaf {
            // Distinct BIP-389 multipath branch <2;3>/* prevents ECC/PQC key reuse (oryhp #3338/212).
            let hyb_change = if is_change { 3 } else { 2 };
            let hyb_rel = DerivationPath::new(vec![
                ChildNumber::normal(hyb_change).map_err(pqc_mskd::MskdError::from)?,
                ChildNumber::normal(index).map_err(pqc_mskd::MskdError::from)?,
            ]);
            let hyb_xpk = self
                .p521_account_xpk
                .derive_unhardened_path(kdf, &hyb_rel)?;
            let hyb_pk = *hyb_xpk.public_key();
            let hyb_full_path = self
                .p521_account_path
                .extend_child(ChildNumber::Normal(hyb_change))
                .extend_child(ChildNumber::Normal(index));

            let leaf = P2mrLeaf::new(
                P2mrLeafVersion::Pqc,
                P2mrKey::HybridShrincsP521 {
                    shrincs: self.shrincs_static_pk,
                    p521: hyb_pk,
                },
                Some(blinding_nonce),
            )?;
            (leaf, Some((hyb_pk, hyb_full_path)))
        } else {
            let leaf = P2mrLeaf::new(
                P2mrLeafVersion::Pqc,
                P2mrKey::Shrincs(self.shrincs_static_pk),
                Some(blinding_nonce),
            )?;
            (leaf, None)
        };

        let tree = P2mrTree::from_leaves(vec![ecc_leaf, pqc_leaf])?;
        let ecc_lh = tree.entries()[0].leaf_hash;
        let pqc_lh = tree.entries()[1].leaf_hash;

        let mut keys = vec![
            DerivedKeyInfo {
                alg_id: P521Profile::ALG_ID,
                pubkey_bytes: P521Profile::ser_pk(&ecc_pk),
                origin: KeyOrigin {
                    alg_id: P521Profile::ALG_ID,
                    master_fingerprint: self.p521_master_fp,
                    path: ecc_full_path,
                },
                leaf_hashes: vec![ecc_lh],
            },
            DerivedKeyInfo {
                alg_id: ShrincsTestProfile::ALG_ID,
                pubkey_bytes: ShrincsTestProfile::ser_pk(&self.shrincs_static_pk),
                origin: self.shrincs_static_origin.clone(),
                leaf_hashes: vec![pqc_lh],
            },
        ];

        if let Some((hyb_pk, hyb_full_path)) = hybrid_p521_info {
            keys.push(DerivedKeyInfo {
                alg_id: P521Profile::ALG_ID,
                pubkey_bytes: P521Profile::ser_pk(&hyb_pk),
                origin: KeyOrigin {
                    alg_id: P521Profile::ALG_ID,
                    master_fingerprint: self.p521_master_fp,
                    path: hyb_full_path,
                },
                leaf_hashes: vec![pqc_lh],
            });
        }

        Ok(DerivedP2mrOutput { tree, keys })
    }
}

/// **Layout B — Per-Address Hardened SHRINCS Recovery Sub-Account (`Delving #3666`).**
///
/// Derives hardened SHRINCS keys at `m / X' / coin' / account' / g1' / g2' / change' / index'`.
/// Because BIP-360 forbids single-leaf trees, a standalone SHRINCS output duplicates the leaf
/// (with distinct blinding tags so the two siblings are well-formed) or pairs with a P-521 ECC
/// leaf.
#[derive(Clone)]
pub struct HardenedRecoveryAccount {
    shrincs_account_sk: ExtendedSecretKey<ShrincsTestProfile>,
    shrincs_master_fp: MasterFingerprintKind,
    account_path: DerivationPath,
}

impl HardenedRecoveryAccount {
    /// Creates a Layout B account controller from the hardened SHRINCS account node.
    pub fn new(
        shrincs_account_sk: ExtendedSecretKey<ShrincsTestProfile>,
        shrincs_master_fp: MasterFingerprintKind,
        account_path: DerivationPath,
    ) -> Self {
        Self {
            shrincs_account_sk,
            shrincs_master_fp,
            account_path,
        }
    }

    /// Derives a standalone hardened SHRINCS P2MR output under `subaccount` `(g1', g2')`.
    ///
    /// Uses two leaves (one unblinded primary leaf + one blinded duplicate leaf) to satisfy
    /// BIP-360's `>= 2` leaf rule without introducing any ECC assumption.
    pub fn derive_shrincs_only_output<K: DerivationKdf>(
        &self,
        kdf: &K,
        subaccount: SubaccountId,
        is_change: bool,
        index: u32,
    ) -> Result<DerivedP2mrOutput, P2mrError> {
        let (g1, g2) = subaccount.parts();
        let change = if is_change { 1 } else { 0 };
        let rel = DerivationPath::new(vec![
            ChildNumber::hardened(g1).map_err(pqc_mskd::MskdError::from)?,
            ChildNumber::hardened(g2).map_err(pqc_mskd::MskdError::from)?,
            ChildNumber::hardened(change).map_err(pqc_mskd::MskdError::from)?,
            ChildNumber::hardened(index).map_err(pqc_mskd::MskdError::from)?,
        ]);
        let child_sk = self.shrincs_account_sk.derive_hardened_path(kdf, &rel)?;
        let pk = child_sk.public_key();

        let full_path = subaccount
            .append_to_account_path(&self.account_path)
            .extend_child(ChildNumber::Hardened(change))
            .extend_child(ChildNumber::Hardened(index));

        let primary = P2mrLeaf::new(P2mrLeafVersion::Pqc, P2mrKey::Shrincs(pk), None)?;
        let secondary = P2mrLeaf::new(P2mrLeafVersion::Pqc, P2mrKey::Shrincs(pk), Some([0u8; 16]))?;
        let tree = P2mrTree::from_leaves(vec![primary, secondary])?;
        let primary_lh = tree.entries()[0].leaf_hash;

        Ok(DerivedP2mrOutput {
            tree,
            keys: vec![DerivedKeyInfo {
                alg_id: ShrincsTestProfile::ALG_ID,
                pubkey_bytes: ShrincsTestProfile::ser_pk(&pk),
                origin: KeyOrigin {
                    alg_id: ShrincsTestProfile::ALG_ID,
                    master_fingerprint: self.shrincs_master_fp,
                    path: full_path,
                },
                leaf_hashes: vec![primary_lh],
            }],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_announcement_script, parse_announcement_script, P2mrControlBlock};
    use pqc_kdf::HkdfSha512Kdf;
    use pqc_mskd::{AnnouncementKey, BIP360_PURPOSE};

    const SEED: [u8; 16] = [7u8; 16];

    #[test]
    fn layout_a_blinds_static_shrincs_leaf_and_separates_hybrid_p521_keys() {
        let kdf = HkdfSha512Kdf;
        let acc_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0).expect("path");

        let p521_m = ExtendedSecretKey::<P521Profile>::from_seed(&kdf, &SEED).expect("p521 m");
        let p521_mfp = MasterFingerprintKind::AlgorithmTree(p521_m.fingerprint(&kdf).expect("fp"));
        let p521_xpk = p521_m
            .derive_hardened_path(&kdf, &acc_path)
            .expect("acc")
            .to_extended_public_key();

        let shrincs_m =
            ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &SEED).expect("shrincs m");
        let shrincs_mfp =
            MasterFingerprintKind::AlgorithmTree(shrincs_m.fingerprint(&kdf).expect("fp"));
        let shrincs_pk = shrincs_m
            .derive_hardened_path(&kdf, &acc_path)
            .expect("acc")
            .public_key();

        let account = WatchOnlyHybridAccount::new(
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

        let out0 = account.derive_output(&kdf, false, 0).expect("out0");
        let out1 = account.derive_output(&kdf, false, 1).expect("out1");

        // Distinct addresses AND distinct blinded PQC tapleaf hashes (Delving #3338/203).
        assert_ne!(out0.script_pubkey(), out1.script_pubkey());
        assert_ne!(
            out0.tree.entries()[1].leaf_hash,
            out1.tree.entries()[1].leaf_hash,
            "static SHRINCS fallback leaf must have distinct tapleaf hash per address"
        );

        // ECC leaf key != PQC hybrid leaf P-521 key (Delving #3338/212).
        let ecc_pk_bytes = &out0.keys[0].pubkey_bytes;
        let hyb_p521_bytes = &out0.keys[2].pubkey_bytes;
        assert_ne!(ecc_pk_bytes, hyb_p521_bytes);

        // Every leaf's control block verifies against the P2MR witness v2 script_pubkey and round-trips.
        for entry in out0.tree.entries() {
            assert!(entry
                .control_block
                .verify_commitment(&entry.script, out0.script_pubkey()));
            let raw_cb = entry.control_block.to_bytes();
            assert_eq!(raw_cb.len(), 1 + 32);
            assert_eq!(
                P2mrControlBlock::from_bytes(&raw_cb).expect("cb"),
                entry.control_block
            );
        }
    }

    #[test]
    fn layout_b_and_op_return_announcement_roundtrip() {
        let kdf = HkdfSha512Kdf;
        let acc_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0).expect("path");
        let shrincs_m =
            ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &SEED).expect("shrincs m");
        let shrincs_mfp =
            MasterFingerprintKind::AlgorithmTree(shrincs_m.fingerprint(&kdf).expect("fp"));
        let shrincs_acc = shrincs_m
            .derive_hardened_path(&kdf, &acc_path)
            .expect("acc");

        let ann_key = AnnouncementKey::from_account_chain_code(shrincs_acc.chain_code());
        let sub = SubaccountId::from_rng_and_outpoint(&[0x55; 32], &[0x99; 32], 1);
        let payload = ann_key.encode_announcement(sub, &[0x99; 32], 1);
        let op_ret_script = build_announcement_script(&payload).expect("op_return");
        let parsed = parse_announcement_script(&op_ret_script).expect("parsed");
        assert_eq!(
            ann_key.try_decode_announcement(&parsed, &[0x99; 32], 1),
            Some(sub)
        );

        let account = HardenedRecoveryAccount::new(shrincs_acc, shrincs_mfp, acc_path);
        let g_out = account
            .derive_shrincs_only_output(&kdf, SubaccountId::GENESIS, false, 0)
            .expect("genesis out");
        let r_out = account
            .derive_shrincs_only_output(&kdf, sub, false, 0)
            .expect("recovery out");
        assert_ne!(g_out.script_pubkey(), r_out.script_pubkey());
        assert!(g_out.tree.entries()[0]
            .control_block
            .verify_commitment(&g_out.tree.entries()[0].script, g_out.script_pubkey()));
    }
}
