//! Prints reproducible MSKD test vectors and empirical encoding length measurements.

use pqc_kdf::{HkdfSha512Kdf, KmacXof256Kdf};
use pqc_mskd::{
    derive_leaf_blinding_nonce, encode_extended_public_key, encode_extended_secret_key,
    AnnouncementKey, DerivationPath, ExtendedKeyNetwork, ExtendedSecretKey, SubaccountId,
    BECH32M_GUARANTEED_MAX_CHARS, BIP360_PURPOSE,
};
use pqc_schemes::{P521Profile, SchemeProfile, ShrincsTestProfile};

const SEED: [u8; 16] = [
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let account_path = DerivationPath::bip44_account(BIP360_PURPOSE, 0, 0)?;

    for (label, kdf_is_kmac) in [("hkdf-sha512", false), ("kmacxof256", true)] {
        println!("=== KDF: {label} ===");
        let (p521_m, shrincs_m, p521_acc_sk, shrincs_acc_sk, p521_mfp, shrincs_mfp) = if kdf_is_kmac
        {
            let kdf = KmacXof256Kdf;
            let pm = ExtendedSecretKey::<P521Profile>::from_seed(&kdf, &SEED)?;
            let sm = ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &SEED)?;
            let pa = pm.derive_hardened_path(&kdf, &account_path)?;
            let sa = sm.derive_hardened_path(&kdf, &account_path)?;
            let pfp = pm.fingerprint(&kdf)?;
            let sfp = sm.fingerprint(&kdf)?;
            (pm, sm, pa, sa, pfp, sfp)
        } else {
            let kdf = HkdfSha512Kdf;
            let pm = ExtendedSecretKey::<P521Profile>::from_seed(&kdf, &SEED)?;
            let sm = ExtendedSecretKey::<ShrincsTestProfile>::from_seed(&kdf, &SEED)?;
            let pa = pm.derive_hardened_path(&kdf, &account_path)?;
            let sa = sm.derive_hardened_path(&kdf, &account_path)?;
            let pfp = pm.fingerprint(&kdf)?;
            let sfp = sm.fingerprint(&kdf)?;
            (pm, sm, pa, sa, pfp, sfp)
        };

        let p521_acc_pk = p521_acc_sk.to_extended_public_key();
        let p521_xsk = encode_extended_secret_key(&p521_m, ExtendedKeyNetwork::Mainnet)?;
        let p521_xpk = encode_extended_public_key(&p521_acc_pk, ExtendedKeyNetwork::Mainnet)?;
        let shrincs_xsk = encode_extended_secret_key(&shrincs_m, ExtendedKeyNetwork::Mainnet)?;
        let nonce_0_0 = derive_leaf_blinding_nonce(&p521_acc_pk, 0, 0);

        let ann_key = AnnouncementKey::from_account_chain_code(shrincs_acc_sk.chain_code());
        let sub = SubaccountId::from_rng_and_outpoint(&[0xAA; 32], &[0x11; 32], 0);
        let ann = ann_key.encode_announcement(sub, &[0x11; 32], 0);

        println!("p521_master_fp:     {}", hex::encode(p521_mfp));
        println!("shrincs_master_fp:  {}", hex::encode(shrincs_mfp));
        println!(
            "p521_acc_pk (67B):  {}",
            hex::encode(P521Profile::ser_pk(p521_acc_pk.public_key()))
        );
        println!(
            "shrincs_acc_pk(48B):{}",
            hex::encode(ShrincsTestProfile::ser_pk(&shrincs_acc_sk.public_key()))
        );
        println!("leaf_blinding(0,0): {}", hex::encode(nonce_0_0));
        println!(
            "recovery_subaccount:{:?} op_return(12B)={}",
            sub.parts(),
            hex::encode(ann.as_bytes())
        );
        println!(
            "bech32m_lens:       p521_xsk={} p521_xpk={} shrincs_xsk={} (bech32m_max={})",
            p521_xsk.len(),
            p521_xpk.len(),
            shrincs_xsk.len(),
            BECH32M_GUARANTEED_MAX_CHARS
        );
    }
    Ok(())
}
