//! NIST P-521 (`secp521r1`) MSKD profile backed by `RustCrypto/p521`.
//!
//! Design choices grounded in Delving Bitcoin `#3723` (`nothingmuch` #3, `sipa` #4):
//! - **Compressed 67-byte SEC1 public keys** (`0x02`/`0x03 || 66-byte big-endian X`) — explicitly
//!   avoiding x-only keys for P-521.
//! - **Direct 521-bit scalar extraction**: mask the top 7 unused bits of the 66-byte big-endian
//!   KDF output (`buf[0] &= 0x01`) and verify `0 < scalar < n` (bias `2^-262.49`, no rejection
//!   sampling loop needed).

use core::fmt;
use p521::elliptic_curve::point::AffineCoordinates;
use p521::elliptic_curve::sec1::{FromEncodedPoint, ToEncodedPoint};
use p521::elliptic_curve::{Group, PrimeField};
use p521::{AffinePoint, EncodedPoint, FieldBytes, ProjectivePoint, Scalar};
use pqc_kdf::AlgId;
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::{SchemeError, SchemeProfile, UnhardenedSchemeProfile};

/// Byte length of a P-521 scalar (big-endian, top 7 bits of byte 0 always zero).
pub const P521_SECRET_KEY_LEN: usize = 66;

/// Byte length of a compressed SEC1 P-521 public key (`0x02`/`0x03 || 66-byte X`).
pub const P521_PUBLIC_KEY_LEN: usize = 67;

/// NIST P-521 secret key (non-zero scalar modulo group order `n`).
#[derive(Clone, PartialEq, Eq, Zeroize, ZeroizeOnDrop)]
pub struct P521SecretKey {
    bytes: [u8; P521_SECRET_KEY_LEN],
}

impl fmt::Debug for P521SecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("P521SecretKey([REDACTED])")
    }
}

impl P521SecretKey {
    /// Parses an exact canonical 66-byte big-endian non-zero scalar `< n` (without masking).
    pub fn from_exact_bytes(bytes: &[u8]) -> Result<Self, SchemeError> {
        if bytes.len() != P521_SECRET_KEY_LEN {
            return Err(SchemeError::InvalidLength {
                expected: P521_SECRET_KEY_LEN,
                actual: bytes.len(),
            });
        }
        let scalar = parse_nonzero_scalar(bytes).ok_or(SchemeError::InvalidSecretKey)?;
        Ok(Self::from_scalar(scalar))
    }

    /// Parses 66 bytes of KDF output by masking to 521 bits (`byte[0] &= 0x01`) and checking
    /// `0 < scalar < n`.
    pub fn from_kdf_bytes(bytes: &[u8]) -> Result<Self, SchemeError> {
        let scalar = kdf_bytes_to_scalar(bytes).ok_or(SchemeError::InvalidSecretKey)?;
        Ok(Self::from_scalar(scalar))
    }

    /// Returns the canonical 66-byte big-endian scalar bytes.
    pub fn to_bytes(&self) -> [u8; P521_SECRET_KEY_LEN] {
        self.bytes
    }

    fn to_scalar(&self) -> Result<Scalar, SchemeError> {
        parse_nonzero_scalar(&self.bytes).ok_or(SchemeError::InvalidSecretKey)
    }

    fn from_scalar(scalar: Scalar) -> Self {
        let repr = scalar.to_repr();
        let mut bytes = [0u8; P521_SECRET_KEY_LEN];
        bytes.copy_from_slice(&repr);
        Self { bytes }
    }
}

/// Compressed 67-byte SEC1 NIST P-521 public key (`0x02`/`0x03 || X`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct P521PublicKey {
    bytes: [u8; P521_PUBLIC_KEY_LEN],
}

impl fmt::Debug for P521PublicKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "P521PublicKey({:02x}{:02x}..)",
            self.bytes[0], self.bytes[1]
        )
    }
}

impl P521PublicKey {
    /// Parses and validates a 67-byte compressed SEC1 P-521 point (rejecting identity and
    /// uncompressed points).
    pub fn from_compressed_bytes(bytes: &[u8]) -> Result<Self, SchemeError> {
        if bytes.len() != P521_PUBLIC_KEY_LEN {
            return Err(SchemeError::InvalidLength {
                expected: P521_PUBLIC_KEY_LEN,
                actual: bytes.len(),
            });
        }
        if bytes[0] != 0x02 && bytes[0] != 0x03 {
            return Err(SchemeError::InvalidPublicKey);
        }
        let encoded = EncodedPoint::from_bytes(bytes).map_err(|_| SchemeError::InvalidPublicKey)?;
        let affine: Option<AffinePoint> = AffinePoint::from_encoded_point(&encoded).into();
        let point = affine.ok_or(SchemeError::InvalidPublicKey)?;
        // Reject identity and verify canonical round-trip encoding.
        let canonical = Self::from_affine(point)?;
        if canonical.bytes != bytes {
            return Err(SchemeError::InvalidPublicKey);
        }
        Ok(canonical)
    }

    /// Returns the 67-byte compressed SEC1 encoding.
    pub const fn to_bytes(&self) -> [u8; P521_PUBLIC_KEY_LEN] {
        self.bytes
    }

    fn to_projective(self) -> Result<ProjectivePoint, SchemeError> {
        let encoded =
            EncodedPoint::from_bytes(self.bytes).map_err(|_| SchemeError::InvalidPublicKey)?;
        let affine: Option<AffinePoint> = AffinePoint::from_encoded_point(&encoded).into();
        let point = affine.ok_or(SchemeError::InvalidPublicKey)?;
        let proj = ProjectivePoint::from(point);
        if bool::from(proj.is_identity()) {
            return Err(SchemeError::InvalidPublicKey);
        }
        Ok(proj)
    }

    fn from_affine(point: AffinePoint) -> Result<Self, SchemeError> {
        let proj = ProjectivePoint::from(point);
        if bool::from(proj.is_identity()) {
            return Err(SchemeError::InvalidPublicKey);
        }
        let encoded = point.to_encoded_point(true);
        let slice = encoded.as_bytes();
        if slice.len() != P521_PUBLIC_KEY_LEN {
            return Err(SchemeError::InvalidPublicKey);
        }
        // Double-check parity bit matches affine y_is_odd.
        let expected_tag = if bool::from(point.y_is_odd()) {
            0x03
        } else {
            0x02
        };
        if slice[0] != expected_tag {
            return Err(SchemeError::InvalidPublicKey);
        }
        let mut bytes = [0u8; P521_PUBLIC_KEY_LEN];
        bytes.copy_from_slice(slice);
        Ok(Self { bytes })
    }
}

/// MSKD profile for NIST P-521 (`secp521r1`) with homomorphic unhardened derivation.
#[derive(Debug, Default, Clone, Copy)]
pub struct P521Profile;

impl SchemeProfile for P521Profile {
    type SecretKey = P521SecretKey;
    type PublicKey = P521PublicKey;

    const ALG_ID: AlgId = AlgId::P521;
    const NAME: &'static str = "p521-sec1";
    const N_KEY: usize = P521_SECRET_KEY_LEN;

    fn to_key(bytes: &[u8]) -> Result<Self::SecretKey, SchemeError> {
        if bytes.len() != Self::N_KEY {
            return Err(SchemeError::InvalidLength {
                expected: Self::N_KEY,
                actual: bytes.len(),
            });
        }
        P521SecretKey::from_kdf_bytes(bytes)
    }

    fn ser_sk(sk: &Self::SecretKey) -> Vec<u8> {
        sk.to_bytes().to_vec()
    }

    fn deser_sk(bytes: &[u8]) -> Result<Self::SecretKey, SchemeError> {
        P521SecretKey::from_exact_bytes(bytes)
    }

    fn public_key(sk: &Self::SecretKey) -> Self::PublicKey {
        // SecretKey invariant guarantees a valid non-zero scalar; multiplication by G cannot be
        // the identity point.
        let scalar = parse_nonzero_scalar(&sk.bytes).unwrap_or(Scalar::ONE);
        let point = (ProjectivePoint::GENERATOR * scalar).to_affine();
        P521PublicKey::from_affine(point).unwrap_or(P521PublicKey {
            bytes: [0u8; P521_PUBLIC_KEY_LEN],
        })
    }

    fn ser_pk(pk: &Self::PublicKey) -> Vec<u8> {
        pk.to_bytes().to_vec()
    }

    fn deser_pk(bytes: &[u8]) -> Result<Self::PublicKey, SchemeError> {
        P521PublicKey::from_compressed_bytes(bytes)
    }
}

impl UnhardenedSchemeProfile for P521Profile {
    const N_TWEAK: usize = P521_SECRET_KEY_LEN;

    fn combine_secret(
        sk_par: &Self::SecretKey,
        tweak: &[u8],
    ) -> Result<Self::SecretKey, SchemeError> {
        if tweak.len() != Self::N_TWEAK {
            return Err(SchemeError::InvalidLength {
                expected: Self::N_TWEAK,
                actual: tweak.len(),
            });
        }
        let sk_scalar = sk_par.to_scalar()?;
        let tweak_scalar = kdf_bytes_to_scalar(tweak).ok_or(SchemeError::InvalidTweak)?;
        let child = sk_scalar + tweak_scalar;
        if bool::from(child.is_zero()) {
            return Err(SchemeError::InvalidTweak);
        }
        Ok(P521SecretKey::from_scalar(child))
    }

    fn combine_public(
        pk_par: &Self::PublicKey,
        tweak: &[u8],
    ) -> Result<Self::PublicKey, SchemeError> {
        if tweak.len() != Self::N_TWEAK {
            return Err(SchemeError::InvalidLength {
                expected: Self::N_TWEAK,
                actual: tweak.len(),
            });
        }
        let pk_proj = pk_par.to_projective()?;
        let tweak_scalar = kdf_bytes_to_scalar(tweak).ok_or(SchemeError::InvalidTweak)?;
        let child_proj = pk_proj + (ProjectivePoint::GENERATOR * tweak_scalar);
        if bool::from(child_proj.is_identity()) {
            return Err(SchemeError::InvalidTweak);
        }
        P521PublicKey::from_affine(child_proj.to_affine())
    }
}

fn parse_nonzero_scalar(bytes: &[u8]) -> Option<Scalar> {
    if bytes.len() != P521_SECRET_KEY_LEN {
        return None;
    }
    let mut repr = FieldBytes::default();
    repr.copy_from_slice(bytes);
    let scalar: Option<Scalar> = Scalar::from_repr(repr).into();
    scalar.filter(|s| !bool::from(s.is_zero()))
}

fn kdf_bytes_to_scalar(bytes: &[u8]) -> Option<Scalar> {
    if bytes.len() != P521_SECRET_KEY_LEN {
        return None;
    }
    let mut masked = [0u8; P521_SECRET_KEY_LEN];
    masked.copy_from_slice(bytes);
    // Keep only the low 521 bits (clear top 7 bits of byte 0).
    masked[0] &= 0x01;
    let res = parse_nonzero_scalar(&masked);
    masked.zeroize();
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha512};

    fn det_66(label: &[u8]) -> [u8; 66] {
        let h1 = Sha512::digest(label);
        let mut out = [0u8; 66];
        out[..64].copy_from_slice(&h1);
        out[64] = h1[0] ^ 0x5A;
        out[65] = h1[1] ^ 0xA5;
        out
    }

    #[test]
    fn homomorphic_derivation_matches_secret_and_public_paths() {
        for i in 0u32..32 {
            let sk_bytes = det_66(&format!("parent-{i}").into_bytes());
            let tweak_bytes = det_66(&format!("tweak-{i}").into_bytes());

            let sk_par = P521Profile::to_key(&sk_bytes).expect("valid parent sk");
            let pk_par = P521Profile::public_key(&sk_par);

            let sk_child =
                P521Profile::combine_secret(&sk_par, &tweak_bytes).expect("valid child sk");
            let pk_from_sk = P521Profile::public_key(&sk_child);
            let pk_from_pk =
                P521Profile::combine_public(&pk_par, &tweak_bytes).expect("valid child pk");

            assert_eq!(pk_from_sk, pk_from_pk, "mismatch at iteration {i}");
            assert_eq!(P521Profile::ser_pk(&pk_from_pk).len(), P521_PUBLIC_KEY_LEN);
            assert_eq!(
                P521Profile::deser_pk(&P521Profile::ser_pk(&pk_from_pk)).expect("roundtrip pk"),
                pk_from_pk
            );
        }
    }

    #[test]
    fn rejects_zero_scalar_and_canceling_tweak() {
        let zero = [0u8; 66];
        assert_eq!(
            P521Profile::to_key(&zero),
            Err(SchemeError::InvalidSecretKey)
        );

        // Masking byte[0] &= 0x01 means 0xFE followed by zeros also reduces to zero.
        let mut masked_zero = [0u8; 66];
        masked_zero[0] = 0xFE;
        assert_eq!(
            P521Profile::to_key(&masked_zero),
            Err(SchemeError::InvalidSecretKey)
        );

        // Negating tweak (-sk mod n) must fail both secret and public combination.
        let sk = P521Profile::to_key(&det_66(b"cancel-parent")).expect("sk");
        let pk = P521Profile::public_key(&sk);
        let neg_scalar = -sk.to_scalar().expect("scalar");
        let neg_bytes = neg_scalar.to_repr();

        assert_eq!(
            P521Profile::combine_secret(&sk, &neg_bytes),
            Err(SchemeError::InvalidTweak)
        );
        assert_eq!(
            P521Profile::combine_public(&pk, &neg_bytes),
            Err(SchemeError::InvalidTweak)
        );
    }

    #[test]
    fn rejects_invalid_sec1_encodings() {
        let sk = P521Profile::to_key(&det_66(b"valid-key")).expect("sk");
        let mut pk_bytes = P521Profile::ser_pk(&P521Profile::public_key(&sk));

        // Bad prefix (uncompressed marker 0x04 or invalid 0x01).
        pk_bytes[0] = 0x04;
        assert_eq!(
            P521Profile::deser_pk(&pk_bytes),
            Err(SchemeError::InvalidPublicKey)
        );

        // Wrong length (66-byte x-only must be rejected).
        assert!(matches!(
            P521Profile::deser_pk(&pk_bytes[1..]),
            Err(SchemeError::InvalidLength {
                expected: 67,
                actual: 66
            })
        ));
    }
}
