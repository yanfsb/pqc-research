//! Deterministic synthetic UXMSS-254 wallet counter distributions for reproducible benchmarks.

use crate::UXMSS_254_EXHAUSTED;

/// Five representative wallet counter profiles modeled after real Bitcoin wallet usage patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistributionKind {
    /// Typical retail wallet avoiding address reuse: 50% unused (`0`), 45% spent once (`1`),
    /// 4% single RBF (`2`), 1% multi-RBF (`3..=5`).
    RetailSingleUse,
    /// BTCPay-style merchant with many unpaid invoices: 85% `0`, 13% `1`, 1.5% `2`, 0.5% `3..=6`.
    MerchantBtcPaySparse,
    /// High-activity RBF / fee-bumping wallet: 40% `0`, 30% `1`, 20% `2..=4`, 9% `5..=15`, 1% `0xff`.
    RbfHighActivity,
    /// Sparse static/reused fallback keys: 98% `0`, 1.5% `10..=120`, 0.5% `0xff` exhausted.
    StaticKeyHeavy,
    /// Clustered merchant campaigns: active 256-key bursts (~85% non-zero `1..=3`) separated by
    /// 1,792-key unused gaps (~10.6% overall density, strongly clustered).
    BurstyClustered,
}

impl DistributionKind {
    /// Human-readable label for benchmark tables.
    pub const fn label(self) -> &'static str {
        match self {
            Self::RetailSingleUse => "retail-single-use",
            Self::MerchantBtcPaySparse => "merchant-btcpay-sparse",
            Self::RbfHighActivity => "rbf-high-activity",
            Self::StaticKeyHeavy => "static-key-heavy",
            Self::BurstyClustered => "bursty-clustered",
        }
    }
}

/// Minimal 16-key UXMSS-254 fixture designed to be verified by hand (`3` non-zero entries at
/// indices `1 -> 1`, `4 -> 2`, `15 -> 0xff` exhausted).
pub const HAND_CHECK_FIXTURE: [u8; 16] = [0, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff];

/// Continuous density sweep points in basis points (`50` = 0.5% non-zero up to `9000` = 90.0%).
pub const DENSITY_SWEEP_BPS: [u32; 11] =
    [50, 100, 200, 500, 1000, 1500, 2000, 3000, 5000, 7000, 9000];

/// Generates a deterministic sensitivity-sweep UXMSS-254 counter array of length `len` with
/// target non-zero density `nonzero_prob_bps / 10_000`.
///
/// Conditional on being non-zero, counters follow a representative single-use + RBF tail:
/// `85% -> 1`, `11% -> 2`, `3.5% -> 3..=6`, `0.5% -> 0xff` (exhausted).
/// Explicitly classified as a **sensitivity hypothesis** (not calibrated to internal signer state).
pub fn generate_density_sweep(len: usize, nonzero_prob_bps: u32, seed: u64) -> Vec<u8> {
    let mut rng = XorShift64::new(seed ^ u64::from(nonzero_prob_bps).wrapping_mul(0x9E37_79B9));
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let active_roll = (rng.next_u64() % 10_000) as u32;
        if active_roll >= nonzero_prob_bps {
            out.push(0);
        } else {
            let v_roll = rng.next_u64() % 1000;
            let val = match v_roll {
                0..=849 => 1,
                850..=959 => 2,
                960..=994 => 3 + (rng.next_u64() % 4) as u8,
                _ => UXMSS_254_EXHAUSTED,
            };
            out.push(val);
        }
    }
    out
}

/// Generates a deterministic `len`-element UXMSS-254 counter array using xorshift64*.
pub fn generate_distribution(kind: DistributionKind, len: usize, seed: u64) -> Vec<u8> {
    let mut rng = XorShift64::new(seed);
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let p = rng.next_u64() % 1000;
        let val = match kind {
            DistributionKind::RetailSingleUse => match p {
                0..=499 => 0,
                500..=949 => 1,
                950..=989 => 2,
                _ => 3 + (rng.next_u64() % 3) as u8,
            },
            DistributionKind::MerchantBtcPaySparse => match p {
                0..=849 => 0,
                850..=979 => 1,
                980..=994 => 2,
                _ => 3 + (rng.next_u64() % 4) as u8,
            },
            DistributionKind::RbfHighActivity => match p {
                0..=399 => 0,
                400..=699 => 1,
                700..=899 => 2 + (rng.next_u64() % 3) as u8,
                900..=989 => 5 + (rng.next_u64() % 11) as u8,
                _ => UXMSS_254_EXHAUSTED,
            },
            DistributionKind::StaticKeyHeavy => match p {
                0..=979 => 0,
                980..=994 => 10 + (rng.next_u64() % 111) as u8,
                _ => UXMSS_254_EXHAUSTED,
            },
            DistributionKind::BurstyClustered => {
                // 2,048-key cycle: 256-key active campaign burst followed by 1,792-key zero gap.
                if (idx % 2048) < 256 {
                    match p {
                        0..=149 => 0,
                        150..=919 => 1,
                        920..=979 => 2,
                        _ => 3 + (rng.next_u64() % 3) as u8,
                    }
                } else {
                    0
                }
            }
        };
        out.push(val);
    }
    out
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}
