//! MSKD hierarchical key tree, key origins, and watch-only tapleaf blinding.

use core::fmt;
use core::marker::PhantomData;
use pqc_kdf::{AlgId, DerivationKdf, Role, CHAIN_CODE_LEN, FINGERPRINT_LEN};
use pqc_schemes::{SchemeProfile, UnhardenedSchemeProfile};
use sha2::{Digest, Sha256};

use crate::{ChildNumber, DerivationPath, MskdError};

/// Master HMAC key prefix specified by `mit-dci/P2MR-Wallet-Proposals#2`.
pub const MASTER_KEY_PREFIX: &[u8] = b"MSKD seed";

/// Minimum BIP-39 / BIP-32 seed length in bytes.
pub const MIN_SEED_LEN: usize = 16;

/// Domain tag for deterministic watch-only tapleaf blinding nonces (Delving `#3338/203`).
pub const LEAF_BLINDING_TAG: &[u8] = b"P2MR/leaf-blinding/v0";

/// Distinguishes the two fingerprint conventions under discussion in MIT-DCI PR #2 Open Questions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MasterFingerprintKind {
    /// 4-byte fingerprint of the algorithm's own MSKD master node (`role = 0x03`).
    AlgorithmTree([u8; FINGERPRINT_LEN]),
    /// Legacy 4-byte BIP-32 `secp256k1` master fingerprint paired with `alg_id` (HWW identity).
    Bip32Root([u8; FINGERPRINT_LEN]),
}

/// Typed key origin carrying `alg_id`, master fingerprint, and derivation path.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KeyOrigin {
    /// Algorithm identifier identifying which tree `path` belongs to.
    pub alg_id: AlgId,
    /// Master fingerprint identifying the root signer or algorithm tree.
    pub master_fingerprint: MasterFingerprintKind,
    /// Derivation path from the master node.
    pub path: DerivationPath,
}

/// Extended secret key node for any [`SchemeProfile`].
pub struct ExtendedSecretKey<P: SchemeProfile> {
    depth: u8,
    parent_fingerprint: [u8; FINGERPRINT_LEN],
    child_number: ChildNumber,
    chain_code: [u8; CHAIN_CODE_LEN],
    secret_key: P::SecretKey,
    _profile: PhantomData<P>,
}

impl<P: SchemeProfile> Clone for ExtendedSecretKey<P> {
    fn clone(&self) -> Self {
        Self {
            depth: self.depth,
            parent_fingerprint: self.parent_fingerprint,
            child_number: self.child_number,
            chain_code: self.chain_code,
            secret_key: self.secret_key.clone(),
            _profile: PhantomData,
        }
    }
}

impl<P: SchemeProfile> PartialEq for ExtendedSecretKey<P> {
    fn eq(&self, other: &Self) -> bool {
        self.depth == other.depth
            && self.parent_fingerprint == other.parent_fingerprint
            && self.child_number == other.child_number
            && self.chain_code == other.chain_code
            && self.secret_key == other.secret_key
    }
}

impl<P: SchemeProfile> Eq for ExtendedSecretKey<P> {}

impl<P: SchemeProfile> fmt::Debug for ExtendedSecretKey<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtendedSecretKey")
            .field("alg_id", &P::ALG_ID)
            .field("depth", &self.depth)
            .field("child_number", &self.child_number)
            .field("secret_key", &"[REDACTED]")
            .finish()
    }
}

impl<P: SchemeProfile> ExtendedSecretKey<P> {
    /// Derives the algorithm's master extended secret key directly from `seed`.
    ///
    /// Exact formula (MIT-DCI PR #2):
    /// ```text
    /// key_m      = "MSKD seed" || ser32(P::ALG_ID)
    /// (I_L, I_R) = E(key_m, P::ALG_ID, role=0x00, seed, P::N_KEY)
    /// sk_m       = P::to_key(I_L)
    /// c_m        = I_R
    /// ```
    pub fn from_seed<K: DerivationKdf>(kdf: &K, seed: &[u8]) -> Result<Self, MskdError> {
        if seed.len() < MIN_SEED_LEN {
            return Err(MskdError::SeedTooShort(seed.len()));
        }
        let mut key_m = Vec::with_capacity(MASTER_KEY_PREFIX.len() + 4);
        key_m.extend_from_slice(MASTER_KEY_PREFIX);
        key_m.extend_from_slice(&P::ALG_ID.to_be_bytes());

        let (il, chain_code) = kdf.expand_split(&key_m, P::ALG_ID, Role::Master, seed, P::N_KEY)?;
        let secret_key = P::to_key(&il)?;

        Ok(Self {
            depth: 0,
            parent_fingerprint: [0u8; FINGERPRINT_LEN],
            child_number: ChildNumber::Normal(0),
            chain_code,
            secret_key,
            _profile: PhantomData,
        })
    }

    /// Reconstructs an [`ExtendedSecretKey`] from validated components (used by decoders).
    pub const fn from_parts(
        depth: u8,
        parent_fingerprint: [u8; FINGERPRINT_LEN],
        child_number: ChildNumber,
        chain_code: [u8; CHAIN_CODE_LEN],
        secret_key: P::SecretKey,
    ) -> Self {
        Self {
            depth,
            parent_fingerprint,
            child_number,
            chain_code,
            secret_key,
            _profile: PhantomData,
        }
    }

    /// Returns this node's tree depth (`0` for master).
    pub const fn depth(&self) -> u8 {
        self.depth
    }

    /// Returns the 4-byte parent fingerprint (`[0; 4]` for master).
    pub const fn parent_fingerprint(&self) -> [u8; FINGERPRINT_LEN] {
        self.parent_fingerprint
    }

    /// Returns the child number used to derive this node.
    pub const fn child_number(&self) -> ChildNumber {
        self.child_number
    }

    /// Returns the 32-byte chain code.
    pub const fn chain_code(&self) -> &[u8; CHAIN_CODE_LEN] {
        &self.chain_code
    }

    /// Returns a reference to the underlying scheme secret key.
    pub const fn secret_key(&self) -> &P::SecretKey {
        &self.secret_key
    }

    /// Computes this node's 4-byte fingerprint from `chain_code` alone (`role = 0x03`).
    pub fn fingerprint<K: DerivationKdf>(
        &self,
        kdf: &K,
    ) -> Result<[u8; FINGERPRINT_LEN], MskdError> {
        Ok(kdf.fingerprint(&self.chain_code, P::ALG_ID)?)
    }

    /// Derives the scheme public key corresponding to this node.
    pub fn public_key(&self) -> P::PublicKey {
        P::public_key(&self.secret_key)
    }

    /// Derives a hardened child node (`i >= 2^31`), supported by every [`SchemeProfile`].
    pub fn derive_hardened<K: DerivationKdf>(
        &self,
        kdf: &K,
        child: ChildNumber,
    ) -> Result<Self, MskdError> {
        if !child.is_hardened() {
            return Err(MskdError::HardenedMismatch);
        }
        let next_depth = self
            .depth
            .checked_add(1)
            .ok_or(MskdError::MaxDepthExceeded)?;
        let parent_fp = self.fingerprint(kdf)?;

        let sk_bytes = P::ser_sk(&self.secret_key);
        let mut data = Vec::with_capacity(sk_bytes.len() + 4);
        data.extend_from_slice(&sk_bytes);
        data.extend_from_slice(&child.to_be_bytes());

        let (il, chain_code) =
            kdf.expand_split(&self.chain_code, P::ALG_ID, Role::Hardened, &data, P::N_KEY)?;
        let secret_key = P::to_key(&il)?;

        Ok(Self {
            depth: next_depth,
            parent_fingerprint: parent_fp,
            child_number: child,
            chain_code,
            secret_key,
            _profile: PhantomData,
        })
    }

    /// Derives a purely hardened [`DerivationPath`] from this node.
    pub fn derive_hardened_path<K: DerivationKdf>(
        &self,
        kdf: &K,
        path: &DerivationPath,
    ) -> Result<Self, MskdError> {
        let mut node = self.clone();
        for &step in path.as_slice() {
            node = node.derive_hardened(kdf, step)?;
        }
        Ok(node)
    }
}

impl<P: UnhardenedSchemeProfile> ExtendedSecretKey<P> {
    /// Converts this extended secret key into a watch-only [`ExtendedPublicKey`].
    pub fn to_extended_public_key(&self) -> ExtendedPublicKey<P> {
        ExtendedPublicKey {
            depth: self.depth,
            parent_fingerprint: self.parent_fingerprint,
            child_number: self.child_number,
            chain_code: self.chain_code,
            public_key: P::public_key(&self.secret_key),
            _profile: PhantomData,
        }
    }

    /// Derives an unhardened child node (`i < 2^31`) using homomorphic secret combination.
    pub fn derive_unhardened<K: DerivationKdf>(
        &self,
        kdf: &K,
        child: ChildNumber,
    ) -> Result<Self, MskdError> {
        if child.is_hardened() {
            return Err(MskdError::HardenedMismatch);
        }
        let next_depth = self
            .depth
            .checked_add(1)
            .ok_or(MskdError::MaxDepthExceeded)?;
        let parent_fp = self.fingerprint(kdf)?;

        let pk_bytes = P::ser_pk(&P::public_key(&self.secret_key));
        let mut data = Vec::with_capacity(pk_bytes.len() + 4);
        data.extend_from_slice(&pk_bytes);
        data.extend_from_slice(&child.to_be_bytes());

        let (il, chain_code) = kdf.expand_split(
            &self.chain_code,
            P::ALG_ID,
            Role::Unhardened,
            &data,
            P::N_TWEAK,
        )?;
        let secret_key = P::combine_secret(&self.secret_key, &il)?;

        Ok(Self {
            depth: next_depth,
            parent_fingerprint: parent_fp,
            child_number: child,
            chain_code,
            secret_key,
            _profile: PhantomData,
        })
    }

    /// Derives any mixed (hardened + unhardened) [`DerivationPath`] for homomorphic schemes.
    pub fn derive_path<K: DerivationKdf>(
        &self,
        kdf: &K,
        path: &DerivationPath,
    ) -> Result<Self, MskdError> {
        let mut node = self.clone();
        for &step in path.as_slice() {
            node = if step.is_hardened() {
                node.derive_hardened(kdf, step)?
            } else {
                node.derive_unhardened(kdf, step)?
            };
        }
        Ok(node)
    }
}

/// Watch-only extended public key node — available **only** for [`UnhardenedSchemeProfile`].
pub struct ExtendedPublicKey<P: UnhardenedSchemeProfile> {
    depth: u8,
    parent_fingerprint: [u8; FINGERPRINT_LEN],
    child_number: ChildNumber,
    chain_code: [u8; CHAIN_CODE_LEN],
    public_key: P::PublicKey,
    _profile: PhantomData<P>,
}

impl<P: UnhardenedSchemeProfile> Clone for ExtendedPublicKey<P> {
    fn clone(&self) -> Self {
        Self {
            depth: self.depth,
            parent_fingerprint: self.parent_fingerprint,
            child_number: self.child_number,
            chain_code: self.chain_code,
            public_key: self.public_key.clone(),
            _profile: PhantomData,
        }
    }
}

impl<P: UnhardenedSchemeProfile> PartialEq for ExtendedPublicKey<P> {
    fn eq(&self, other: &Self) -> bool {
        self.depth == other.depth
            && self.parent_fingerprint == other.parent_fingerprint
            && self.child_number == other.child_number
            && self.chain_code == other.chain_code
            && self.public_key == other.public_key
    }
}

impl<P: UnhardenedSchemeProfile> Eq for ExtendedPublicKey<P> {}

impl<P: UnhardenedSchemeProfile> fmt::Debug for ExtendedPublicKey<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtendedPublicKey")
            .field("alg_id", &P::ALG_ID)
            .field("depth", &self.depth)
            .field("child_number", &self.child_number)
            .field("public_key", &self.public_key)
            .finish()
    }
}

impl<P: UnhardenedSchemeProfile> ExtendedPublicKey<P> {
    /// Reconstructs an [`ExtendedPublicKey`] from validated components (used by decoders).
    pub const fn from_parts(
        depth: u8,
        parent_fingerprint: [u8; FINGERPRINT_LEN],
        child_number: ChildNumber,
        chain_code: [u8; CHAIN_CODE_LEN],
        public_key: P::PublicKey,
    ) -> Self {
        Self {
            depth,
            parent_fingerprint,
            child_number,
            chain_code,
            public_key,
            _profile: PhantomData,
        }
    }

    /// Returns this node's tree depth.
    pub const fn depth(&self) -> u8 {
        self.depth
    }

    /// Returns the 4-byte parent fingerprint.
    pub const fn parent_fingerprint(&self) -> [u8; FINGERPRINT_LEN] {
        self.parent_fingerprint
    }

    /// Returns the child number used to derive this node.
    pub const fn child_number(&self) -> ChildNumber {
        self.child_number
    }

    /// Returns the 32-byte chain code.
    pub const fn chain_code(&self) -> &[u8; CHAIN_CODE_LEN] {
        &self.chain_code
    }

    /// Returns a reference to the underlying scheme public key.
    pub const fn public_key(&self) -> &P::PublicKey {
        &self.public_key
    }

    /// Computes this node's 4-byte fingerprint from `chain_code` alone (`role = 0x03`).
    pub fn fingerprint<K: DerivationKdf>(
        &self,
        kdf: &K,
    ) -> Result<[u8; FINGERPRINT_LEN], MskdError> {
        Ok(kdf.fingerprint(&self.chain_code, P::ALG_ID)?)
    }

    /// Derives an unhardened child public key without touching any secret material.
    pub fn derive_unhardened<K: DerivationKdf>(
        &self,
        kdf: &K,
        child: ChildNumber,
    ) -> Result<Self, MskdError> {
        if child.is_hardened() {
            return Err(MskdError::HardenedMismatch);
        }
        let next_depth = self
            .depth
            .checked_add(1)
            .ok_or(MskdError::MaxDepthExceeded)?;
        let parent_fp = self.fingerprint(kdf)?;

        let pk_bytes = P::ser_pk(&self.public_key);
        let mut data = Vec::with_capacity(pk_bytes.len() + 4);
        data.extend_from_slice(&pk_bytes);
        data.extend_from_slice(&child.to_be_bytes());

        let (il, chain_code) = kdf.expand_split(
            &self.chain_code,
            P::ALG_ID,
            Role::Unhardened,
            &data,
            P::N_TWEAK,
        )?;
        let public_key = P::combine_public(&self.public_key, &il)?;

        Ok(Self {
            depth: next_depth,
            parent_fingerprint: parent_fp,
            child_number: child,
            chain_code,
            public_key,
            _profile: PhantomData,
        })
    }

    /// Derives a sequence of unhardened child indices from this watch-only node.
    pub fn derive_unhardened_path<K: DerivationKdf>(
        &self,
        kdf: &K,
        path: &DerivationPath,
    ) -> Result<Self, MskdError> {
        let mut node = self.clone();
        for &step in path.as_slice() {
            node = node.derive_unhardened(kdf, step)?;
        }
        Ok(node)
    }
}

/// Derives a deterministic 16-byte per-address blinding nonce from a watch-only homomorphic
/// account extended public key (e.g., P-521 account `xpk`) for `(change, index)`.
///
/// Purpose (Layout A — Delving Bitcoin `#3338/203`):
/// When a P2MR output combines an unhardened ECC leaf with a static account-level SHRINCS leaf,
/// spending the ECC leaf reveals the SHRINCS tapleaf hash. Embedding `<nonce> OP_DROP` in the
/// SHRINCS leaf ensures each address produces a unique tapleaf hash while preserving watch-only
/// address derivation.
pub fn derive_leaf_blinding_nonce<P: UnhardenedSchemeProfile>(
    account_xpk: &ExtendedPublicKey<P>,
    change: u32,
    index: u32,
) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(LEAF_BLINDING_TAG);
    hasher.update(P::ALG_ID.to_be_bytes());
    hasher.update(account_xpk.chain_code());
    hasher.update(P::ser_pk(account_xpk.public_key()));
    hasher.update(change.to_be_bytes());
    hasher.update(index.to_be_bytes());
    let digest = hasher.finalize();
    let mut nonce = [0u8; 16];
    nonce.copy_from_slice(&digest[..16]);
    nonce
}
