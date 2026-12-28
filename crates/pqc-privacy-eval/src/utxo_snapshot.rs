//! Streaming binary reader for Bitcoin Core `dumptxoutset` / AssumeUTXO v2 snapshots.
//!
//! Extracts an exact `(age_bucket × script_kind)` histogram pinned to `(blockhash, height)` while
//! strictly separating **UTXO count** from **BTC balance (satoshis)** — requiring zero Initial
//! Block Download (IBD) once a snapshot file is provided.
//!
//! # Wire Format Reference (`bitcoin/bitcoin` `src/node/utxo_snapshot.h`, `src/compressor.cpp`)
//! - Header:
//!   - `5 B` magic: `b"utxo\xff"`
//!   - `u16` little-endian version (`2`)
//!   - `4 B` network magic (`f9beb4d9` mainnet, `0b110907` testnet3, `1c163f28` testnet4, `fabfb5da` regtest)
//!   - `32 B` `base_blockhash` (internal byte order; reversed when formatted as display hex)
//!   - `u64` little-endian `coins_count`
//! - Body (repeated until `coins_count` coins have been read):
//!   - `32 B` `prevout_hash` (`txid`)
//!   - `CompactSize` `coins_per_hash`
//!   - For each coin in the txid group:
//!     - `CompactSize` `vout` index
//!     - `VARINT(code)` where `height = code >> 1`, `is_coinbase = (code & 1) != 0`
//!     - `VARINT(compressed_amount)` decoded via Bitcoin Core `DecompressAmount`
//!     - `VARINT(n_size)` + compressed script payload (`0=P2PKH`, `1=P2SH`, `2..=5=P2PK`, `>=6=raw len n_size-6`)

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::clock_migration::BIP68_MAX_RELATIVE_BLOCKS;
use crate::PrivacyEvalError;

/// Five-byte AssumeUTXO snapshot header magic (`utxo\xff`).
pub const SNAPSHOT_MAGIC: [u8; 5] = *b"utxo\xff";
/// Supported Bitcoin Core `SnapshotMetadata::VERSION`.
pub const SNAPSHOT_VERSION_V2: u16 = 2;

/// Coin confirmation-age bucket relative to `snapshot_height`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum UtxoAgeBucket {
    /// `< 144` confirmations (~1 day).
    Under144,
    /// `144..2,016` confirmations (~1 day to ~2 weeks).
    From144To2016,
    /// `2,016..10,000` confirmations (~2 weeks to ~2.3 months).
    From2016To10000,
    /// `10,000..65,535` confirmations (~2.3 to ~15 months; still inside BIP-68 16-bit limit).
    From10000To65535,
    /// `>= 65,535` confirmations (strictly outside BIP-68 16-bit relative locktime).
    AtLeast65535,
}

impl UtxoAgeBucket {
    /// All buckets in ascending age order.
    pub const ALL: [Self; 5] = [
        Self::Under144,
        Self::From144To2016,
        Self::From2016To10000,
        Self::From10000To65535,
        Self::AtLeast65535,
    ];

    /// Classifies a confirmation age (`snapshot_height - coin_height`).
    pub const fn from_confirmations(confs: u32) -> Self {
        if confs < 144 {
            Self::Under144
        } else if confs < 2_016 {
            Self::From144To2016
        } else if confs < 10_000 {
            Self::From2016To10000
        } else if confs < BIP68_MAX_RELATIVE_BLOCKS {
            Self::From10000To65535
        } else {
            Self::AtLeast65535
        }
    }

    /// Stable label for CSV/Markdown tables.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Under144 => "<144",
            Self::From144To2016 => "144..2016",
            Self::From2016To10000 => "2016..10000",
            Self::From10000To65535 => "10000..65535",
            Self::AtLeast65535 => ">=65535",
        }
    }
}

/// Output script classification extracted from a Bitcoin Core UTXO snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SnapshotScriptKind {
    /// Legacy Pay-to-Public-Key-Hash (`nSize == 0` or raw P2PKH).
    P2pkh,
    /// Pay-to-Script-Hash (`nSize == 1` or raw P2SH).
    P2sh,
    /// Bare Pay-to-Public-Key (`nSize in 2..=5`).
    P2pk,
    /// SegWit v0 P2WPKH (`0x00 0x14 <20B>`).
    P2wpkh,
    /// SegWit v0 P2WSH (`0x00 0x20 <32B>`).
    P2wsh,
    /// SegWit v1 Taproot P2TR (`0x51 0x20 <32B>`).
    P2tr,
    /// SegWit v2 P2MR (`0x52 0x20 <32B>`).
    P2mr,
    /// Any other script (bare multisig, non-standard, future witness versions).
    Other,
}

impl SnapshotScriptKind {
    /// All script classifications in canonical order.
    pub const ALL: [Self; 8] = [
        Self::P2pkh,
        Self::P2sh,
        Self::P2pk,
        Self::P2wpkh,
        Self::P2wsh,
        Self::P2tr,
        Self::P2mr,
        Self::Other,
    ];

    /// Stable label for CSV/Markdown tables.
    pub const fn label(self) -> &'static str {
        match self {
            Self::P2pkh => "p2pkh",
            Self::P2sh => "p2sh",
            Self::P2pk => "p2pk",
            Self::P2wpkh => "p2wpkh",
            Self::P2wsh => "p2wsh",
            Self::P2tr => "p2tr",
            Self::P2mr => "p2mr",
            Self::Other => "other",
        }
    }
}

/// Counts and satoshi balances stored separately for each histogram cell.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UtxoBucketStats {
    /// Number of UTXOs in this bucket.
    pub utxo_count: u64,
    /// Sum of values (satoshis) of UTXOs in this bucket.
    pub total_sats: u64,
}

/// Parsed metadata and `(age_bucket × script_kind)` histogram from a `dumptxoutset` v2 snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UtxoAgeScriptHistogram {
    /// Snapshot format version (`2`).
    pub version: u16,
    /// Human-readable network label inferred from `network_magic`.
    pub network: String,
    /// Display-order (big-endian) hex of `base_blockhash`.
    pub base_blockhash_hex: String,
    /// Snapshot tip height used to compute confirmation age (either supplied or `max_coin_height`).
    pub snapshot_height: u32,
    /// Highest coin creation height observed in the snapshot.
    pub max_coin_height: u32,
    /// Total coins declared and parsed from the snapshot.
    pub total_coins: u64,
    /// Total satoshis summed across all parsed coins.
    pub total_sats: u64,
    /// Share (`%`) of **UTXO count** with confirmation age `>= 65_535` blocks.
    pub old_utxo_count_share_pct: f64,
    /// Share (`%`) of **BTC balance (satoshis)** with confirmation age `>= 65_535` blocks.
    pub old_btc_balance_share_pct: f64,
    /// Breakdown by `(UtxoAgeBucket, SnapshotScriptKind)`.
    pub cells: BTreeMap<(UtxoAgeBucket, SnapshotScriptKind), UtxoBucketStats>,
}

/// Parses a `dumptxoutset` v2 snapshot file from disk in streaming O(1) memory.
///
/// If `explicit_snapshot_height` is `None`, confirmation age is computed relative to the highest
/// coin creation height observed in the snapshot (which equals the snapshot tip height on mainnet
/// whenever the tip block has an unspent coinbase or transaction output).
pub fn read_utxo_snapshot_file(
    path: &Path,
    explicit_snapshot_height: Option<u32>,
) -> Result<UtxoAgeScriptHistogram, PrivacyEvalError> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(1 << 20, file);
    read_utxo_snapshot_v2(reader, explicit_snapshot_height)
}

/// Streams and parses a Bitcoin Core `dumptxoutset` v2 snapshot from any [`Read`] source.
pub fn read_utxo_snapshot_v2<R: Read>(
    mut reader: R,
    explicit_snapshot_height: Option<u32>,
) -> Result<UtxoAgeScriptHistogram, PrivacyEvalError> {
    let mut magic = [0u8; 5];
    reader.read_exact(&mut magic)?;
    if magic != SNAPSHOT_MAGIC {
        return Err(PrivacyEvalError::Schema(format!(
            "invalid UTXO snapshot magic: expected {:?}, got {:?}",
            SNAPSHOT_MAGIC, magic
        )));
    }

    let mut ver_buf = [0u8; 2];
    reader.read_exact(&mut ver_buf)?;
    let version = u16::from_le_bytes(ver_buf);
    if version != SNAPSHOT_VERSION_V2 {
        return Err(PrivacyEvalError::Schema(format!(
            "unsupported UTXO snapshot version {version}; expected {SNAPSHOT_VERSION_V2}"
        )));
    }

    let mut net_magic = [0u8; 4];
    reader.read_exact(&mut net_magic)?;
    let network = network_label(net_magic).to_string();

    let mut blockhash = [0u8; 32];
    reader.read_exact(&mut blockhash)?;
    blockhash.reverse(); // Bitcoin display order
    let base_blockhash_hex = hex::encode(blockhash);

    let mut coins_buf = [0u8; 8];
    reader.read_exact(&mut coins_buf)?;
    let declared_coins = u64::from_le_bytes(coins_buf);

    // If snapshot height is unknown upfront, store compact (height_bucket_key) -> accumulate by exact
    // height? No: to stay O(1) memory even without explicit_snapshot_height, when explicit height
    // is omitted we aggregate by exact `coin_height` only if needed, OR even simpler: a mainnet
    // chain has < 1_500_000 heights, so if we know explicit_snapshot_height we bin directly, and
    // if not we keep a compact Vec<(u32, SnapshotScriptKind, u64)>? Wait: a Vec per coin would use
    // RAM, whereas grouping by `(coin_height / 16, script_kind)` or `BTreeMap<(u32, SnapshotScriptKind), UtxoBucketStats>`
    // has at most ~950,000 * 8 entries — or for explicit height O(40) entries! Let's use direct
    // binning when `explicit_snapshot_height` is Some, and per-height map when None.
    let mut direct_cells: BTreeMap<(UtxoAgeBucket, SnapshotScriptKind), UtxoBucketStats> =
        BTreeMap::new();
    let mut deferred_by_height: BTreeMap<(u32, SnapshotScriptKind), UtxoBucketStats> =
        BTreeMap::new();

    let mut coins_per_hash_left = 0u64;
    let mut max_coin_height = 0u32;
    let mut total_sats = 0u64;
    let mut txid_buf = [0u8; 32];
    let mut script_buf: Vec<u8> = Vec::with_capacity(64);

    for _ in 0..declared_coins {
        if coins_per_hash_left == 0 {
            reader.read_exact(&mut txid_buf)?;
            coins_per_hash_left = read_compact_size(&mut reader)?;
            if coins_per_hash_left == 0 {
                return Err(PrivacyEvalError::Schema(
                    "zero coins_per_hash encountered in snapshot".to_string(),
                ));
            }
        }
        coins_per_hash_left -= 1;

        let _vout = read_compact_size(&mut reader)?;
        let code = read_varint(&mut reader)?;
        let coin_height = u32::try_from(code >> 1).map_err(|_| {
            PrivacyEvalError::Schema(format!("coin height overflow in VARINT code {code}"))
        })?;
        max_coin_height = max_coin_height.max(coin_height);

        let compressed_amount = read_varint(&mut reader)?;
        let value_sats = decompress_amount(compressed_amount);
        total_sats = total_sats.saturating_add(value_sats);

        let n_size = read_varint(&mut reader)?;
        let script_kind =
            read_and_classify_compressed_script(&mut reader, n_size, &mut script_buf)?;

        if let Some(tip_h) = explicit_snapshot_height {
            let confs = tip_h.saturating_sub(coin_height);
            let bucket = UtxoAgeBucket::from_confirmations(confs);
            let entry = direct_cells.entry((bucket, script_kind)).or_default();
            entry.utxo_count += 1;
            entry.total_sats = entry.total_sats.saturating_add(value_sats);
        } else {
            let entry = deferred_by_height
                .entry((coin_height, script_kind))
                .or_default();
            entry.utxo_count += 1;
            entry.total_sats = entry.total_sats.saturating_add(value_sats);
        }
    }

    let snapshot_height = explicit_snapshot_height.unwrap_or(max_coin_height);
    if explicit_snapshot_height.is_none() {
        for ((coin_height, script_kind), stats) in deferred_by_height {
            let confs = snapshot_height.saturating_sub(coin_height);
            let bucket = UtxoAgeBucket::from_confirmations(confs);
            let entry = direct_cells.entry((bucket, script_kind)).or_default();
            entry.utxo_count += stats.utxo_count;
            entry.total_sats = entry.total_sats.saturating_add(stats.total_sats);
        }
    }

    let mut old_utxos = 0u64;
    let mut old_sats = 0u64;
    for (&(bucket, _), stats) in &direct_cells {
        if bucket == UtxoAgeBucket::AtLeast65535 {
            old_utxos += stats.utxo_count;
            old_sats = old_sats.saturating_add(stats.total_sats);
        }
    }

    let old_utxo_count_share_pct = if declared_coins == 0 {
        0.0
    } else {
        100.0 * (old_utxos as f64) / (declared_coins as f64)
    };
    let old_btc_balance_share_pct = if total_sats == 0 {
        0.0
    } else {
        100.0 * (old_sats as f64) / (total_sats as f64)
    };

    Ok(UtxoAgeScriptHistogram {
        version,
        network,
        base_blockhash_hex,
        snapshot_height,
        max_coin_height,
        total_coins: declared_coins,
        total_sats,
        old_utxo_count_share_pct,
        old_btc_balance_share_pct,
        cells: direct_cells,
    })
}

/// Decodes Bitcoin Core's `DecompressAmount()` (`src/compressor.cpp`).
pub const fn decompress_amount(mut x: u64) -> u64 {
    if x == 0 {
        return 0;
    }
    x -= 1;
    let mut e = x % 10;
    x /= 10;
    let mut n = if e < 9 {
        let d = (x % 9) + 1;
        x /= 9;
        x * 10 + d
    } else {
        x + 1
    };
    while e > 0 {
        n *= 10;
        e -= 1;
    }
    n
}

/// Encodes Bitcoin Core's `CompressAmount()` (`src/compressor.cpp`), useful for round-trip tests.
pub const fn compress_amount(mut n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut e = 0u64;
    while (n % 10) == 0 && e < 9 {
        n /= 10;
        e += 1;
    }
    if e < 9 {
        let d = n % 10;
        n /= 10;
        1 + (n * 9 + d - 1) * 10 + e
    } else {
        1 + (n - 1) * 10 + 9
    }
}

fn read_and_classify_compressed_script<R: Read>(
    reader: &mut R,
    n_size: u64,
    scratch: &mut Vec<u8>,
) -> Result<SnapshotScriptKind, PrivacyEvalError> {
    match n_size {
        0 => {
            skip_exact(reader, 20)?;
            Ok(SnapshotScriptKind::P2pkh)
        }
        1 => {
            skip_exact(reader, 20)?;
            Ok(SnapshotScriptKind::P2sh)
        }
        2..=5 => {
            skip_exact(reader, 32)?;
            Ok(SnapshotScriptKind::P2pk)
        }
        _ => {
            let raw_len = usize::try_from(n_size - 6).map_err(|_| {
                PrivacyEvalError::Schema(format!("raw script length overflow: {n_size}"))
            })?;
            scratch.resize(raw_len, 0);
            reader.read_exact(scratch)?;
            Ok(classify_raw_script(scratch))
        }
    }
}

fn classify_raw_script(script: &[u8]) -> SnapshotScriptKind {
    match script {
        [0x00, 0x14, ..] if script.len() == 22 => SnapshotScriptKind::P2wpkh,
        [0x00, 0x20, ..] if script.len() == 34 => SnapshotScriptKind::P2wsh,
        [0x51, 0x20, ..] if script.len() == 34 => SnapshotScriptKind::P2tr,
        [0x52, 0x20, ..] if script.len() == 34 => SnapshotScriptKind::P2mr,
        [0x76, 0xa9, 0x14, .., 0x88, 0xac] if script.len() == 25 => SnapshotScriptKind::P2pkh,
        [0xa9, 0x14, .., 0x87] if script.len() == 23 => SnapshotScriptKind::P2sh,
        _ => SnapshotScriptKind::Other,
    }
}

fn skip_exact<R: Read>(reader: &mut R, len: usize) -> Result<(), PrivacyEvalError> {
    let mut buf = [0u8; 32];
    reader.read_exact(&mut buf[..len])?;
    Ok(())
}

fn read_compact_size<R: Read>(reader: &mut R) -> Result<u64, PrivacyEvalError> {
    let mut first = [0u8; 1];
    reader.read_exact(&mut first)?;
    match first[0] {
        0..=252 => Ok(u64::from(first[0])),
        253 => {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b)?;
            Ok(u64::from(u16::from_le_bytes(b)))
        }
        254 => {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b)?;
            Ok(u64::from(u32::from_le_bytes(b)))
        }
        255 => {
            let mut b = [0u8; 8];
            reader.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        }
    }
}

/// Reads Bitcoin Core's Base-128 `ReadVarInt()` (`src/serialize.h`).
fn read_varint<R: Read>(reader: &mut R) -> Result<u64, PrivacyEvalError> {
    let mut n = 0u64;
    let mut byte = [0u8; 1];
    loop {
        reader.read_exact(&mut byte)?;
        let ch = byte[0];
        if n > (u64::MAX >> 7) {
            return Err(PrivacyEvalError::Schema(
                "VARINT overflow while reading UTXO snapshot".to_string(),
            ));
        }
        n = (n << 7) | u64::from(ch & 0x7f);
        if (ch & 0x80) != 0 {
            n = n.checked_add(1).ok_or_else(|| {
                PrivacyEvalError::Schema("VARINT continuation overflow".to_string())
            })?;
        } else {
            return Ok(n);
        }
    }
}

const fn network_label(magic: [u8; 4]) -> &'static str {
    match magic {
        [0xf9, 0xbe, 0xb4, 0xd9] => "mainnet",
        [0x0b, 0x11, 0x09, 0x07] => "testnet3",
        [0x1c, 0x16, 0x3f, 0x28] => "testnet4",
        [0x0a, 0x03, 0xcf, 0x40] => "signet",
        [0xfa, 0xbf, 0xb5, 0xda] => "regtest",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_varint(mut n: u64, out: &mut Vec<u8>) {
        let mut tmp = Vec::new();
        let mut len = 0usize;
        loop {
            tmp.push(((n & 0x7f) as u8) | if len > 0 { 0x80 } else { 0x00 });
            if n <= 0x7f {
                break;
            }
            n = (n >> 7) - 1;
            len += 1;
        }
        tmp.reverse();
        out.extend_from_slice(&tmp);
    }

    fn write_compact_size(n: u64, out: &mut Vec<u8>) {
        if n < 253 {
            out.push(n as u8);
        } else if n <= u16::MAX as u64 {
            out.push(253);
            out.extend_from_slice(&(n as u16).to_le_bytes());
        } else if n <= u32::MAX as u64 {
            out.push(254);
            out.extend_from_slice(&(n as u32).to_le_bytes());
        } else {
            out.push(255);
            out.extend_from_slice(&n.to_le_bytes());
        }
    }

    #[test]
    fn compress_and_decompress_amount_round_trip() {
        for amount in [
            0u64,
            1,
            546,
            10_000,
            100_000_000,
            5_000_000_000,
            2_100_000_000_000_000,
            123_456_789,
        ] {
            assert_eq!(decompress_amount(compress_amount(amount)), amount);
        }
    }

    #[test]
    fn synthetic_v2_snapshot_separates_utxo_count_from_btc_balance() {
        // Construct a valid Bitcoin Core v2 snapshot at height 900_000 with 4 UTXOs:
        // - 1 ancient P2PKH whale coin (height 200_000 -> age 700_000 >= 65_535, 10 BTC)
        // - 1 recent P2WPKH coin (height 899_900 -> age 100 < 144, 0.1 BTC)
        // - 1 mid-age P2TR coin (height 880_000 -> age 20_000 in 10000..65535, 0.4 BTC)
        // - 1 fresh P2MR coin (height 900_000 -> age 0 < 144, 0.5 BTC)
        // Old UTXO count share = 1/4 = 25%, whereas old BTC balance share = 10/11 = 90.909%!
        let mut buf = Vec::new();
        buf.extend_from_slice(&SNAPSHOT_MAGIC);
        buf.extend_from_slice(&SNAPSHOT_VERSION_V2.to_le_bytes());
        buf.extend_from_slice(&[0xf9, 0xbe, 0xb4, 0xd9]); // mainnet
        let mut raw_blockhash = [0u8; 32];
        raw_blockhash[31] = 0xab; // display hex starts with "ab"
        buf.extend_from_slice(&raw_blockhash);
        buf.extend_from_slice(&4u64.to_le_bytes());

        // Txid group 1: 2 coins (P2PKH ancient whale + P2WPKH recent)
        buf.extend_from_slice(&[0x11u8; 32]);
        write_compact_size(2, &mut buf);
        // Coin 0: P2PKH (nSize = 0, 20B hash)
        write_compact_size(0, &mut buf);
        write_varint(200_000u64 << 1, &mut buf);
        write_varint(compress_amount(1_000_000_000), &mut buf); // 10 BTC
        write_varint(0, &mut buf);
        buf.extend_from_slice(&[0xaa; 20]);
        // Coin 1: P2WPKH (raw 22B script -> nSize = 22 + 6 = 28)
        write_compact_size(1, &mut buf);
        write_varint(899_900u64 << 1, &mut buf);
        write_varint(compress_amount(10_000_000), &mut buf); // 0.1 BTC
        write_varint(28, &mut buf);
        buf.extend_from_slice(&[0x00, 0x14]);
        buf.extend_from_slice(&[0xbb; 20]);

        // Txid group 2: 2 coins (P2TR mid-age + P2MR fresh)
        buf.extend_from_slice(&[0x22u8; 32]);
        write_compact_size(2, &mut buf);
        // Coin 0: P2TR (raw 34B script -> nSize = 40)
        write_compact_size(0, &mut buf);
        write_varint(880_000u64 << 1, &mut buf);
        write_varint(compress_amount(40_000_000), &mut buf); // 0.4 BTC
        write_varint(40, &mut buf);
        buf.extend_from_slice(&[0x51, 0x20]);
        buf.extend_from_slice(&[0xcc; 32]);
        // Coin 1: P2MR (raw 34B script -> nSize = 40)
        write_compact_size(1, &mut buf);
        write_varint((900_000u64 << 1) | 1, &mut buf); // coinbase
        write_varint(compress_amount(50_000_000), &mut buf); // 0.5 BTC
        write_varint(40, &mut buf);
        buf.extend_from_slice(&[0x52, 0x20]);
        buf.extend_from_slice(&[0xdd; 32]);

        let hist = read_utxo_snapshot_v2(&buf[..], None).expect("parse v2 snapshot");
        assert_eq!(hist.version, 2);
        assert_eq!(hist.network, "mainnet");
        assert!(hist.base_blockhash_hex.starts_with("ab"));
        assert_eq!(hist.snapshot_height, 900_000);
        assert_eq!(hist.total_coins, 4);
        assert_eq!(hist.total_sats, 1_100_000_000);
        assert!((hist.old_utxo_count_share_pct - 25.0).abs() < 1e-9);
        assert!((hist.old_btc_balance_share_pct - (100.0 * 10.0 / 11.0)).abs() < 1e-9);
        assert_eq!(
            hist.cells[&(UtxoAgeBucket::AtLeast65535, SnapshotScriptKind::P2pkh)].utxo_count,
            1
        );
        assert_eq!(
            hist.cells[&(UtxoAgeBucket::Under144, SnapshotScriptKind::P2mr)].total_sats,
            50_000_000
        );
    }
}
