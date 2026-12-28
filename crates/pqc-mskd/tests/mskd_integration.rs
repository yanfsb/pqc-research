//! Integration tests for MSKD derivation, Layout A/B sub-accounts, watch-only blinding,
//! extended key serialization, and SHRINCS recovery sub-account lifecycle.

use pqc_kdf::{AlgId, DerivationKdf, HkdfSha512Kdf, KmacXof256Kdf};
use pqc_mskd::{
    decode_extended_public_key, decode_extended_secret_key, derive_leaf_blinding_nonce,
    encode_extended_public_key, encode_extended_secret_key, AnnouncementKey, AnnouncementPayload,
    ChildNumber, DerivationPath, ExtendedKeyNetwork, ExtendedSecretKey, KeyOrigin,
    MasterFingerprintKind, MskdError, RecoveryError, RecoverySubaccountTracker, SigningPolicy,
    SubaccountId, SubaccountState, BECH32M_GUARANTEED_MAX_CHARS, BIP360_PURPOSE,
};
use pqc_schemes::{P521Profile, SchemeProfile, ShrincsTestProfile};

/// Standard BIP-32 test vector 1 seed (16 bytes).
const TEST_SEED: [u8; 16] = [
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
];

fn run_full_mskd_flow<K: DerivationKdf>(kdf: &K) {
    // 1. Independent master trees forked directly from the BIP-39 seed.
    let p521_master = ExtendedSecretKey::<P521Profile>::from_seed(kdf, &TEST_SEED).expect("p521 m");
    let shrincs_master =
        ExtendedSecretKey::<ShrincsTestProfile>::from_seed(kdf, &TEST_SEED).expect("shrincs m");

    assert_ne!(
        p521_master.chain_code(),
        shrincs_master.chain_code(),
        "master chain codes must be domain-separated per alg_id"
    );
    let p521_mfp = p521_master.fingerprint(kdf).expect("p521 mfp");
    let shrincs_mfp = shrincs_master.fingerprint(kdf).expect("shrincs mfp");
    assert_ne!(p521_mfp, shrincs_mfp);

    // 2. Account level: m / 360' / 0' / 0' (strictly hardened).
    let account_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0).expect("account path");
    assert!(account_path.is_hardened_prefix(3));

    let p521_account_sk = p521_master
        .derive_hardened_path(kdf, &account_path)
        .expect("p521 account sk");
    let p521_account_pk = p521_account_sk.to_extended_public_key();
    assert_eq!(
        p521_account_sk.fingerprint(kdf).expect("sk fp"),
        p521_account_pk.fingerprint(kdf).expect("pk fp"),
        "watch-only xpk must compute identical fingerprint from chain code"
    );

    // 3. Layout A: watch-only unhardened P-521 derivation for ECC leaf (<0;1>/*)
    //    AND distinct P-521 branch (<2;3>/*) for PQC-hybrid leaf (mitigates oryhp #3338/212 RBF).
    for idx in 0u32..5 {
        let ecc_rel: DerivationPath = format!("m/0/{idx}").parse().expect("ecc rel");
        let hyb_rel: DerivationPath = format!("m/2/{idx}").parse().expect("hyb rel");

        let ecc_from_sk = p521_account_sk
            .derive_path(kdf, &ecc_rel)
            .expect("ecc sk")
            .public_key();
        let ecc_from_pk = *p521_account_pk
            .derive_unhardened_path(kdf, &ecc_rel)
            .expect("ecc pk")
            .public_key();
        assert_eq!(ecc_from_sk, ecc_from_pk);

        let hyb_from_sk = p521_account_sk
            .derive_path(kdf, &hyb_rel)
            .expect("hyb sk")
            .public_key();
        let hyb_from_pk = *p521_account_pk
            .derive_unhardened_path(kdf, &hyb_rel)
            .expect("hyb pk")
            .public_key();
        assert_eq!(hyb_from_sk, hyb_from_pk);
        assert_ne!(
            ecc_from_pk, hyb_from_pk,
            "ECC leaf and PQC hybrid leaf must use distinct derived P-521 keys"
        );
    }

    // 4. Watch-only leaf blinding nonces for static account SHRINCS key (Delving #3338/203).
    let n0 = derive_leaf_blinding_nonce(&p521_account_pk, 0, 0);
    let n1 = derive_leaf_blinding_nonce(&p521_account_pk, 0, 1);
    let n_change = derive_leaf_blinding_nonce(&p521_account_pk, 1, 0);
    assert_ne!(n0, n1);
    assert_ne!(n0, n_change);
    assert_eq!(n0, derive_leaf_blinding_nonce(&p521_account_pk, 0, 0));

    // 5. Hardened-only SHRINCS account + Layout B recovery sub-account derivation.
    let shrincs_account = shrincs_master
        .derive_hardened_path(kdf, &account_path)
        .expect("shrincs account");
    let sub_path = SubaccountId::GENESIS.append_to_account_path(&account_path);
    assert_eq!(sub_path.to_string(), "m/360'/0'/0'/0'/0'");
    let shrincs_genesis = shrincs_master
        .derive_hardened_path(kdf, &sub_path)
        .expect("shrincs genesis subaccount");
    assert_ne!(shrincs_account.public_key(), shrincs_genesis.public_key());

    // Passing a normal (unhardened) child to hardened derivation must error.
    assert_eq!(
        shrincs_account
            .derive_hardened(kdf, ChildNumber::Normal(0))
            .err(),
        Some(MskdError::HardenedMismatch)
    );

    // 6. Key origin explicitly distinguishes alg_id + master fingerprint kind.
    let origin = KeyOrigin {
        alg_id: AlgId::P521,
        master_fingerprint: MasterFingerprintKind::AlgorithmTree(p521_mfp),
        path: account_path,
    };
    assert_eq!(origin.alg_id, P521Profile::ALG_ID);
}

#[test]
fn mskd_flow_works_for_both_hkdf_sha512_and_kmacxof256() {
    run_full_mskd_flow(&HkdfSha512Kdf);
    run_full_mskd_flow(&KmacXof256Kdf);
}

#[test]
fn extended_key_serialization_roundtrip_and_length_measurement() {
    let kdf = HkdfSha512Kdf;
    let p521_master = ExtendedSecretKey::<P521Profile>::from_seed(&kdf, &TEST_SEED).expect("p521");
    let p521_xpk = p521_master.to_extended_public_key();
    let shrincs_master =
        ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &TEST_SEED).expect("shrincs");

    let p521_xsk_str =
        encode_extended_secret_key(&p521_master, ExtendedKeyNetwork::Mainnet).expect("encode xsk");
    let p521_xpk_str =
        encode_extended_public_key(&p521_xpk, ExtendedKeyNetwork::Mainnet).expect("encode xpk");
    let shrincs_xsk_str = encode_extended_secret_key(&shrincs_master, ExtendedKeyNetwork::Testnet)
        .expect("encode shrincs xsk");

    assert!(p521_xsk_str.starts_with("xsk1"));
    assert!(p521_xpk_str.starts_with("xpk1"));
    assert!(shrincs_xsk_str.starts_with("tsk1"));

    // Empirical verification of PR #2 Open Question #4: all MSKD keys exceed Bech32m's 90-char
    // guaranteed error-detection ceiling (P-521 xpk = 113B payload -> 191 chars).
    assert!(p521_xpk_str.len() > BECH32M_GUARANTEED_MAX_CHARS);
    assert!(p521_xsk_str.len() > BECH32M_GUARANTEED_MAX_CHARS);
    assert!(shrincs_xsk_str.len() > BECH32M_GUARANTEED_MAX_CHARS);

    // Exact round-trip decoding.
    let decoded_xsk = decode_extended_secret_key::<P521Profile>(&p521_xsk_str).expect("decode xsk");
    let decoded_xpk = decode_extended_public_key::<P521Profile>(&p521_xpk_str).expect("decode xpk");
    let decoded_shrincs =
        decode_extended_secret_key::<ShrincsTestProfile>(&shrincs_xsk_str).expect("decode shrincs");
    assert_eq!(decoded_xsk.secret_key(), p521_master.secret_key());
    assert_eq!(decoded_xsk.chain_code(), p521_master.chain_code());
    assert_eq!(decoded_xpk.public_key(), p521_xpk.public_key());
    assert_eq!(decoded_shrincs.secret_key(), shrincs_master.secret_key());

    // Type and alg_id are enforced from payload bytes (never HRP).
    assert!(decode_extended_secret_key::<P521Profile>(&p521_xpk_str).is_err());
    assert!(decode_extended_public_key::<P521Profile>(&p521_xsk_str).is_err());
    assert!(decode_extended_secret_key::<P521Profile>(&shrincs_xsk_str).is_err());
}

#[test]
fn recovery_subaccount_announcement_and_lifecycle_with_reorg() {
    let kdf = HkdfSha512Kdf;
    let account_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0).expect("path");
    let shrincs_account = ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &TEST_SEED)
        .expect("m")
        .derive_hardened_path(&kdf, &account_path)
        .expect("account");
    let other_account = ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &[0xFF; 16])
        .expect("other m")
        .derive_hardened_path(&kdf, &account_path)
        .expect("other account");

    let ann_key = AnnouncementKey::from_account_chain_code(shrincs_account.chain_code());
    let other_key = AnnouncementKey::from_account_chain_code(other_account.chain_code());

    // Broken RNG mitigation (Specter1 #3666/7): identical RNG + distinct outpoints -> distinct IDs.
    let broken_rng = [0xAAu8; 32];
    let txid_a = [0x11u8; 32];
    let txid_b = [0x22u8; 32];
    let sub_a = SubaccountId::from_rng_and_outpoint(&broken_rng, &txid_a, 0);
    let sub_b = SubaccountId::from_rng_and_outpoint(&broken_rng, &txid_b, 0);
    assert!(!sub_a.is_genesis());
    assert_ne!(sub_a, sub_b);

    // Authenticated 12-byte masked OP_RETURN announcement.
    let payload = ann_key.encode_announcement(sub_a, &txid_a, 0);
    assert_eq!(payload.as_bytes().len(), 12);
    assert_eq!(
        ann_key.try_decode_announcement(&payload, &txid_a, 0),
        Some(sub_a)
    );
    // Wrong outpoint, wrong wallet key, or 1-bit tamper must all fail authentication.
    assert_eq!(ann_key.try_decode_announcement(&payload, &txid_b, 0), None);
    assert_eq!(
        other_key.try_decode_announcement(&payload, &txid_a, 0),
        None
    );
    let mut tampered = payload.0;
    tampered[3] ^= 0x01;
    assert_eq!(
        ann_key.try_decode_announcement(&AnnouncementPayload(tampered), &txid_a, 0),
        None
    );

    // Genesis device starts active on 0'/0'.
    let genesis_tracker = RecoverySubaccountTracker::new_genesis_device();
    assert!(genesis_tracker.can_issue_receive_address());
    assert_eq!(
        genesis_tracker
            .signing_policy(SubaccountId::GENESIS)
            .expect("genesis policy"),
        SigningPolicy::StatefulAllowed
    );

    // Restored device forbids genesis 0'/0' and any on-chain collision.
    assert_eq!(
        RecoverySubaccountTracker::new_restored_device(SubaccountId::GENESIS, &[]).unwrap_err(),
        RecoveryError::GenesisForbiddenOnRestore
    );
    assert_eq!(
        RecoverySubaccountTracker::new_restored_device(sub_a, &[sub_a]).unwrap_err(),
        RecoveryError::SubaccountCollision(sub_a)
    );

    // Restored device lifecycle: Pending -> Announced (1..5 confs) -> Active (6 confs) -> Reorged.
    let mut restored =
        RecoverySubaccountTracker::new_restored_device(sub_b, &[sub_a]).expect("restored");
    assert_eq!(
        restored
            .signing_policy(SubaccountId::GENESIS)
            .expect("0'/0'"),
        SigningPolicy::StatelessOnly
    );
    assert_eq!(
        restored.signing_policy(sub_a).expect("historical"),
        SigningPolicy::StatelessOnly
    );
    assert_eq!(
        restored.signing_policy(sub_b).expect("own"),
        SigningPolicy::StatefulAllowed
    );
    assert!(!restored.can_issue_receive_address());

    // Confirmed at height 100 -> tip 104 is 5 confirmations -> still gated!
    restored.record_own_announcement_confirmed(100, 104);
    assert_eq!(
        restored.state(sub_b),
        Some(SubaccountState::Announced {
            confirmed_height: 100
        })
    );
    assert!(!restored.can_issue_receive_address());

    // Tip 105 -> 6 confirmations -> active!
    restored.on_new_tip(105);
    assert!(restored.can_issue_receive_address());

    // Deep reorg evicts announcement -> immediately halts receive issuance!
    restored.on_announcement_reorged();
    assert_eq!(
        restored.state(sub_b),
        Some(SubaccountState::ReorgedNeedsRebroadcast)
    );
    assert!(!restored.can_issue_receive_address());

    // Re-confirmed at height 106, tip 111 (6 confs) -> active again.
    restored.record_own_announcement_confirmed(106, 111);
    assert!(restored.can_issue_receive_address());
}
