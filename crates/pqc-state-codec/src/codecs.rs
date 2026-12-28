//! Lossless compression codecs for UXMSS-254 1-byte counter arrays.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{Read, Write};

use flate2::read::{DeflateDecoder, GzDecoder};
use flate2::write::{DeflateEncoder, GzEncoder};
use flate2::Compression;

use crate::CounterError;

/// Serialized output separating pure entropy-coded payload size from total self-describing frame
/// size (headers, lengths, dictionaries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPayload {
    /// Pure compressed body bytes excluding outer framing/length headers.
    pub core_bytes: usize,
    /// Complete self-describing byte frame decodable without out-of-band length metadata.
    pub framed: Vec<u8>,
}

impl EncodedPayload {
    /// Total framed byte size.
    pub fn framed_bytes(&self) -> usize {
        self.framed.len()
    }
}

/// Pluggable lossless codec for UXMSS-254 counter blocks (`&[u8]`).
pub trait CounterCodec {
    /// Stable benchmark identifier.
    const NAME: &'static str;

    /// Encodes a slice of 1-byte UXMSS-254 counters losslessly.
    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError>;

    /// Decodes a framed byte slice back into the exact counter array.
    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError>;
}

/// Baseline 1: raw uncompressed 1 byte per key (`4B len || counters`).
#[derive(Debug, Default, Clone, Copy)]
pub struct RawU8Codec;

impl CounterCodec for RawU8Codec {
    const NAME: &'static str = "raw-u8";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let mut framed = Vec::with_capacity(4 + counters.len());
        framed.extend_from_slice(&(counters.len() as u32).to_le_bytes());
        framed.extend_from_slice(counters);
        Ok(EncodedPayload {
            core_bytes: counters.len(),
            framed,
        })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        if framed.len() < 4 {
            return Err(CounterError::Decode("raw header truncated".into()));
        }
        let len = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        if framed.len() != 4 + len {
            return Err(CounterError::Decode("raw length mismatch".into()));
        }
        Ok(framed[4..].to_vec())
    }
}

/// Baseline 2: standard Gzip (`flate2`, default level 6), the ~3x baseline cited in `state.md`.
#[derive(Debug, Default, Clone, Copy)]
pub struct GzipCodec;

impl CounterCodec for GzipCodec {
    const NAME: &'static str = "gzip-default";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(counters)
            .map_err(|e| CounterError::Decode(e.to_string()))?;
        let framed = enc
            .finish()
            .map_err(|e| CounterError::Decode(e.to_string()))?;
        // Gzip header (10B) + trailer (8B) = 18B framing.
        let core_bytes = framed.len().saturating_sub(18);
        Ok(EncodedPayload { core_bytes, framed })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        let mut dec = GzDecoder::new(framed);
        let mut out = Vec::new();
        dec.read_to_end(&mut out)
            .map_err(|e| CounterError::Decode(e.to_string()))?;
        Ok(out)
    }
}

/// Baseline 2b: raw RFC 1951 **DEFLATE** (`flate2`, default level 6) — identical compression
/// engine to Gzip without the 18-byte RFC 1952 header/CRC trailer (isolates pure DEFLATE framing).
#[derive(Debug, Default, Clone, Copy)]
pub struct DeflateCodec;

impl CounterCodec for DeflateCodec {
    const NAME: &'static str = "deflate-raw";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(counters)
            .map_err(|e| CounterError::Decode(e.to_string()))?;
        let framed = enc
            .finish()
            .map_err(|e| CounterError::Decode(e.to_string()))?;
        // Raw DEFLATE carries no outer container header/trailer; core == framed.
        let core_bytes = framed.len();
        Ok(EncodedPayload { core_bytes, framed })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        let mut dec = DeflateDecoder::new(framed);
        let mut out = Vec::new();
        dec.read_to_end(&mut out)
            .map_err(|e| CounterError::Decode(e.to_string()))?;
        Ok(out)
    }
}

/// Baseline 3: **Zstandard** (`zstd`, default level 3) lossless compression over the same
/// UXMSS-254 1-byte counter array. Parses the exact RFC 8878 frame header length for `core_bytes`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZstdCodec;

impl CounterCodec for ZstdCodec {
    const NAME: &'static str = "zstd-default";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let framed =
            zstd::bulk::compress(counters, 3).map_err(|e| CounterError::Decode(e.to_string()))?;
        let header_len = zstd_frame_header_len(&framed).unwrap_or(0);
        let core_bytes = framed.len().saturating_sub(header_len);
        Ok(EncodedPayload { core_bytes, framed })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        zstd::stream::decode_all(framed).map_err(|e| CounterError::Decode(e.to_string()))
    }
}

/// Parses exact RFC 8878 Zstandard frame header byte length (magic + FHD + optional window,
/// dictionary ID, and frame content size fields).
fn zstd_frame_header_len(frame: &[u8]) -> Option<usize> {
    if frame.len() < 5 || frame[0..4] != [0x28, 0xb5, 0x2f, 0xfd] {
        return None;
    }
    let fhd = frame[4];
    let fcs_flag = (fhd >> 6) & 0x03;
    let single_segment = ((fhd >> 5) & 0x01) == 1;
    let dict_id_flag = fhd & 0x03;
    let checksum_flag = ((fhd >> 2) & 0x01) == 1;

    let window_bytes = usize::from(!single_segment);
    let dict_id_bytes = match dict_id_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let fcs_bytes = match (fcs_flag, single_segment) {
        (0, false) => 0,
        (0, true) => 1,
        (1, _) => 2,
        (2, _) => 4,
        _ => 8,
    };
    let trailer_bytes = if checksum_flag { 4 } else { 0 };
    Some(5 + window_bytes + dict_id_bytes + fcs_bytes + trailer_bytes)
}

/// Codec 3: dense 1-bit non-zero presence bitmap + compact value stream for non-zero entries:
/// - `0` bit -> value `1` (most common spent keypair in UXMSS!)
/// - `10` bits -> value `2` (single RBF)
/// - `11` bits + 8-bit raw value -> any counter `>= 3` (including `0xff` exhausted)
#[derive(Debug, Default, Clone, Copy)]
pub struct SparseBitmapPackedCodec;

impl CounterCodec for SparseBitmapPackedCodec {
    const NAME: &'static str = "bitmap-prefix-val";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let n = counters.len();
        let bitmap_bytes = n.div_ceil(8);
        let mut bitmap = vec![0u8; bitmap_bytes];
        let mut val_bits = BitWriter::new();

        for (i, &c) in counters.iter().enumerate() {
            if c != 0 {
                bitmap[i / 8] |= 1u8 << (i % 8);
                encode_nonzero_value(&mut val_bits, c);
            }
        }
        let val_bytes = val_bits.finish();
        let core_bytes = bitmap.len() + val_bytes.len();

        let mut framed = Vec::with_capacity(4 + core_bytes);
        framed.extend_from_slice(&(n as u32).to_le_bytes());
        framed.extend_from_slice(&bitmap);
        framed.extend_from_slice(&val_bytes);
        Ok(EncodedPayload { core_bytes, framed })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        if framed.len() < 4 {
            return Err(CounterError::Decode("bitmap header truncated".into()));
        }
        let n = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        let bitmap_bytes = n.div_ceil(8);
        if framed.len() < 4 + bitmap_bytes {
            return Err(CounterError::Decode("bitmap truncated".into()));
        }
        let bitmap = &framed[4..4 + bitmap_bytes];
        let mut reader = BitReader::new(&framed[4 + bitmap_bytes..]);

        let mut out = vec![0u8; n];
        for (i, slot) in out.iter_mut().enumerate() {
            if (bitmap[i / 8] >> (i % 8)) & 1 == 1 {
                *slot = decode_nonzero_value(&mut reader)?;
            }
        }
        Ok(out)
    }
}

/// Codec 4: **Elias–Fano** encoding of sorted non-zero key indices + compact prefix-coded values
/// (`{1 => 0, 2 => 10, >=3 => 11 || u8}`).
///
/// Directly extends the Elias–Fano index compression from `indianboy.sh/blog/descriptor-metadata`
/// to UXMSS-254 sparse counter arrays.
#[derive(Debug, Default, Clone, Copy)]
pub struct EliasFanoValuesCodec;

impl CounterCodec for EliasFanoValuesCodec {
    const NAME: &'static str = "elias-fano-val";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let n = counters.len();
        let mut positions: Vec<u32> = Vec::new();
        let mut values: Vec<u8> = Vec::new();
        for (i, &c) in counters.iter().enumerate() {
            if c != 0 {
                positions.push(i as u32);
                values.push(c);
            }
        }
        let m = positions.len();

        let mut body = BitWriter::new();
        let low_bits: u8 = if m == 0 || n <= m {
            0
        } else {
            let ratio = (n as u64) / (m as u64);
            (63 - ratio.leading_zeros()) as u8
        };

        if m > 0 {
            let low_mask = if low_bits == 0 {
                0u32
            } else {
                (1u32 << low_bits) - 1
            };

            // 1. Low bits array (m * low_bits bits).
            for &pos in &positions {
                body.write_bits(u64::from(pos & low_mask), low_bits as usize);
            }

            // 2. High bits unary bitvector: set bit at (high[i] + i).
            let max_high = (positions[m - 1] >> low_bits) as usize;
            let high_len = max_high + m + 1;
            let mut high_bv = vec![0u8; high_len.div_ceil(8)];
            for (i, &pos) in positions.iter().enumerate() {
                let bit_pos = ((pos >> low_bits) as usize) + i;
                high_bv[bit_pos / 8] |= 1u8 << (bit_pos % 8);
            }
            for bit_idx in 0..high_len {
                let bit = (high_bv[bit_idx / 8] >> (bit_idx % 8)) & 1;
                body.write_bit(bit == 1);
            }

            // 3. Compact value stream for non-zero counters.
            for &v in &values {
                encode_nonzero_value(&mut body, v);
            }
        }

        let core = body.finish();
        let core_bytes = core.len();

        // Framing: n (4B LE) || m (4B LE) || low_bits (1B) || core
        let mut framed = Vec::with_capacity(9 + core_bytes);
        framed.extend_from_slice(&(n as u32).to_le_bytes());
        framed.extend_from_slice(&(m as u32).to_le_bytes());
        framed.push(low_bits);
        framed.extend_from_slice(&core);
        Ok(EncodedPayload { core_bytes, framed })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        if framed.len() < 9 {
            return Err(CounterError::Decode("elias-fano header truncated".into()));
        }
        let n = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        let m = u32::from_le_bytes([framed[4], framed[5], framed[6], framed[7]]) as usize;
        let low_bits = framed[8];
        if low_bits > 31 || m > n {
            return Err(CounterError::Decode("invalid elias-fano header".into()));
        }

        let mut out = vec![0u8; n];
        if m == 0 {
            return Ok(out);
        }

        let mut reader = BitReader::new(&framed[9..]);
        let mut lows = Vec::with_capacity(m);
        for _ in 0..m {
            lows.push(reader.read_bits(low_bits as usize)? as u32);
        }

        // Read unary bitvector until we have seen `m` set bits.
        let mut highs = Vec::with_capacity(m);
        let mut current_high: u32 = 0;
        while highs.len() < m {
            if reader.read_bit()? {
                highs.push(current_high);
            } else {
                current_high = current_high
                    .checked_add(1)
                    .ok_or_else(|| CounterError::Decode("high-bit overflow".into()))?;
            }
        }
        // Consume the single trailing 0-terminator bit from `high_len = max_high + m + 1`.
        let _ = reader.read_bit()?;

        for i in 0..m {
            let pos = ((highs[i] << low_bits) | lows[i]) as usize;
            if pos >= n {
                return Err(CounterError::Decode(
                    "decoded elias-fano position out of bounds".into(),
                ));
            }
            out[pos] = decode_nonzero_value(&mut reader)?;
        }
        Ok(out)
    }
}

/// Codec 5: Block-adaptive **Canonical Huffman** coding over the 256-symbol UXMSS-254 alphabet.
///
/// Header stores only `(symbol, bit_length)` pairs for symbols present in the block (`1B count` +
/// `2B * k` dictionary) plus `4B n`, followed by the MSB-first canonical bitstream.
#[derive(Debug, Default, Clone, Copy)]
pub struct CanonicalHuffmanCodec;

impl CounterCodec for CanonicalHuffmanCodec {
    const NAME: &'static str = "canonical-huffman";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let n = counters.len();
        if n == 0 {
            let mut framed = Vec::with_capacity(5);
            framed.extend_from_slice(&0u32.to_le_bytes());
            framed.push(0);
            return Ok(EncodedPayload {
                core_bytes: 0,
                framed,
            });
        }

        let mut freq = [0u64; 256];
        for &b in counters {
            freq[b as usize] += 1;
        }
        let lengths = build_huffman_lengths(&freq);
        let codes = build_canonical_codes(&lengths);

        let mut writer = BitWriter::new();
        for &b in counters {
            let (code, len) = codes[b as usize];
            writer.write_bits_msb(code, len as usize);
        }
        let core = writer.finish();
        let core_bytes = core.len();

        // Compact dictionary: number of active symbols (u16 LE) + (symbol: u8, len: u8) pairs.
        let active: Vec<(u8, u8)> = lengths
            .iter()
            .enumerate()
            .filter_map(|(sym, &len)| {
                if len > 0 {
                    Some((sym as u8, len))
                } else {
                    None
                }
            })
            .collect();

        let mut framed = Vec::with_capacity(6 + active.len() * 2 + core_bytes);
        framed.extend_from_slice(&(n as u32).to_le_bytes());
        framed.extend_from_slice(&(active.len() as u16).to_le_bytes());
        for (sym, len) in active {
            framed.push(sym);
            framed.push(len);
        }
        framed.extend_from_slice(&core);
        Ok(EncodedPayload { core_bytes, framed })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        if framed.len() < 4 {
            return Err(CounterError::Decode("huffman header truncated".into()));
        }
        let n = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        if framed.len() < 6 {
            return Err(CounterError::Decode("huffman dict count truncated".into()));
        }
        let sym_count = u16::from_le_bytes([framed[4], framed[5]]) as usize;
        let dict_end = 6 + sym_count * 2;
        if framed.len() < dict_end || sym_count == 0 || sym_count > 256 {
            return Err(CounterError::Decode("invalid huffman dictionary".into()));
        }

        let mut lengths = [0u8; 256];
        for pair in framed[6..dict_end].chunks_exact(2) {
            lengths[pair[0] as usize] = pair[1];
        }
        let codes = build_canonical_codes(&lengths);

        // Build lookup map (len, code) -> symbol.
        let mut max_len = 0usize;
        let mut table: Vec<Vec<(u64, u8)>> = vec![Vec::new(); 33];
        for (sym, &(code, len)) in codes.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                if l > 32 {
                    return Err(CounterError::Decode("huffman code length > 32".into()));
                }
                max_len = max_len.max(l);
                table[l].push((code, sym as u8));
            }
        }

        let mut reader = BitReader::new(&framed[dict_end..]);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut acc = 0u64;
            let mut decoded = None;
            for entries in table.iter().take(max_len + 1).skip(1) {
                let bit = u64::from(reader.read_bit()?);
                acc = (acc << 1) | bit;
                if let Some(&(_, sym)) = entries.iter().find(|&&(c, _)| c == acc) {
                    decoded = Some(sym);
                    break;
                }
            }
            out.push(
                decoded.ok_or_else(|| CounterError::Decode("invalid huffman codeword".into()))?,
            );
        }
        Ok(out)
    }
}

/// Default non-zero elements per chunk in [`PartitionedEliasFanoCodec`].
pub const DEFAULT_PEF_CHUNK_SIZE: usize = 128;

/// Default keys per block in [`AdaptiveBlockCodec`].
pub const DEFAULT_ADAPTIVE_BLOCK_SIZE: usize = 4096;

/// Codec 6: **Gap-aware Partitioned Elias–Fano** (Ottaviano & Venturini style chunking with
/// gap-triggered partition splits, dense-run elision, and local dense bitmaps) over non-zero
/// UXMSS-254 positions + compact value stream.
///
/// Splits partitions whenever either `chunk_size` elements are reached OR the gap to the next
/// non-zero key exceeds `max_gap` (default `64`), preventing a single chunk from straddling a
/// large unused gap. Inside each partition:
/// - Contiguous run (`span == k - 1`): **0 position bits**!
/// - Dense cluster (`span + 1 < 2 * k`): compact local presence bitmap (`span - 1` inner bits).
/// - Sparse cluster: local Elias–Fano over `[1..span - 1]`.
#[derive(Debug, Clone, Copy)]
pub struct PartitionedEliasFanoCodec {
    /// Maximum number of non-zero elements encoded per local partition.
    pub chunk_size: usize,
    /// Split into a new partition whenever the index gap between adjacent non-zero keys exceeds this.
    pub max_gap: u32,
}

impl Default for PartitionedEliasFanoCodec {
    fn default() -> Self {
        Self {
            chunk_size: DEFAULT_PEF_CHUNK_SIZE,
            max_gap: 64,
        }
    }
}

impl CounterCodec for PartitionedEliasFanoCodec {
    const NAME: &'static str = "partitioned-ef-val";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let chunk_size = self.chunk_size.max(1);
        let n = counters.len();
        let mut positions: Vec<u32> = Vec::new();
        let mut values: Vec<u8> = Vec::new();
        for (i, &c) in counters.iter().enumerate() {
            if c != 0 {
                positions.push(i as u32);
                values.push(c);
            }
        }
        let m = positions.len();
        let mut core = Vec::new();

        if m > 0 {
            // Partition indices respecting both `chunk_size` and `max_gap`.
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            let mut start = 0usize;
            while start < m {
                let mut end = start + 1;
                while end < m
                    && (end - start) < chunk_size
                    && positions[end] - positions[end - 1] <= self.max_gap
                {
                    end += 1;
                }
                ranges.push((start, end));
                start = end;
            }

            write_varint(&mut core, ranges.len() as u64);

            let mut prev_end_plus_one: u32 = 0;
            for (start, end) in ranges {
                let pos_chunk = &positions[start..end];
                let val_chunk = &values[start..end];
                let k = pos_chunk.len();
                let base = pos_chunk[0];
                let last = pos_chunk[k - 1];
                let base_delta = base - prev_end_plus_one;
                let span = last - base;
                prev_end_plus_one = last + 1;

                write_varint(&mut core, u64::from(base_delta));
                write_varint(&mut core, k as u64);
                write_varint(&mut core, u64::from(span));

                let mut bits = BitWriter::new();
                let inner_count = k.saturating_sub(2);
                if inner_count > 0 && (span as usize) > (k - 1) {
                    let inner_span = (span - 1) as usize;
                    // Use local presence bitmap when denser than ~50% (smaller than unary+low EF).
                    if inner_span < inner_count * 2 {
                        core.push(0xff); // 0xff marks local bitmap mode.
                        let mut present = vec![false; inner_span];
                        for &p in &pos_chunk[1..k - 1] {
                            present[(p - base - 1) as usize] = true;
                        }
                        for bit in present {
                            bits.write_bit(bit);
                        }
                    } else {
                        let universe = inner_span as u64;
                        let low_bits: u8 = if universe <= (inner_count as u64) {
                            0
                        } else {
                            let ratio = universe / (inner_count as u64);
                            (63 - ratio.leading_zeros()) as u8
                        };
                        core.push(low_bits);
                        let low_mask = if low_bits == 0 {
                            0u32
                        } else {
                            (1u32 << low_bits) - 1
                        };
                        for &p in &pos_chunk[1..k - 1] {
                            let rel = p - base - 1;
                            bits.write_bits(u64::from(rel & low_mask), low_bits as usize);
                        }
                        let max_high = ((pos_chunk[k - 2] - base - 1) >> low_bits) as usize;
                        let high_len = max_high + inner_count + 1;
                        let mut high_bv = vec![0u8; high_len.div_ceil(8)];
                        for (j, &p) in pos_chunk[1..k - 1].iter().enumerate() {
                            let rel = p - base - 1;
                            let bit_pos = ((rel >> low_bits) as usize) + j;
                            high_bv[bit_pos / 8] |= 1u8 << (bit_pos % 8);
                        }
                        for bit_idx in 0..high_len {
                            let bit = (high_bv[bit_idx / 8] >> (bit_idx % 8)) & 1;
                            bits.write_bit(bit == 1);
                        }
                    }
                }
                for &v in val_chunk {
                    encode_nonzero_value(&mut bits, v);
                }
                let chunk_bytes = bits.finish();
                write_varint(&mut core, chunk_bytes.len() as u64);
                core.extend_from_slice(&chunk_bytes);
            }
        }

        let core_bytes = core.len();
        // Framing: n (4B LE) || m (4B LE) || core
        let mut framed = Vec::with_capacity(8 + core_bytes);
        framed.extend_from_slice(&(n as u32).to_le_bytes());
        framed.extend_from_slice(&(m as u32).to_le_bytes());
        framed.extend_from_slice(&core);
        Ok(EncodedPayload { core_bytes, framed })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        if framed.len() < 8 {
            return Err(CounterError::Decode("pef header truncated".into()));
        }
        let n = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        let m = u32::from_le_bytes([framed[4], framed[5], framed[6], framed[7]]) as usize;
        if m > n {
            return Err(CounterError::Decode("invalid pef element count".into()));
        }
        let mut out = vec![0u8; n];
        if m == 0 {
            return Ok(out);
        }

        let mut cursor = &framed[8..];
        let num_chunks = read_varint(&mut cursor)? as usize;
        let mut decoded_total = 0usize;
        let mut prev_end_plus_one: u32 = 0;

        for _ in 0..num_chunks {
            let base_delta = read_varint(&mut cursor)? as u32;
            let k = read_varint(&mut cursor)? as usize;
            let span = read_varint(&mut cursor)? as u32;
            if k == 0 {
                return Err(CounterError::Decode("empty pef chunk".into()));
            }
            let base = prev_end_plus_one
                .checked_add(base_delta)
                .ok_or_else(|| CounterError::Decode("pef base overflow".into()))?;
            let last = base
                .checked_add(span)
                .ok_or_else(|| CounterError::Decode("pef span overflow".into()))?;
            if (last as usize) >= n {
                return Err(CounterError::Decode("pef position out of bounds".into()));
            }
            prev_end_plus_one = last + 1;

            let inner_count = k.saturating_sub(2);
            let has_inner = inner_count > 0 && (span as usize) > (k - 1);
            let inner_mode = if has_inner {
                if cursor.is_empty() {
                    return Err(CounterError::Decode("pef low_bits truncated".into()));
                }
                let lb = cursor[0];
                cursor = &cursor[1..];
                if lb != 0xff && lb > 31 {
                    return Err(CounterError::Decode("invalid pef low_bits".into()));
                }
                lb
            } else {
                0
            };

            let chunk_byte_len = read_varint(&mut cursor)? as usize;
            if cursor.len() < chunk_byte_len {
                return Err(CounterError::Decode("pef chunk payload truncated".into()));
            }
            let chunk_bytes = &cursor[..chunk_byte_len];
            cursor = &cursor[chunk_byte_len..];

            let mut reader = BitReader::new(chunk_bytes);
            let mut chunk_positions = Vec::with_capacity(k);
            if k == 1 {
                chunk_positions.push(base);
            } else if !has_inner {
                if k == 2 {
                    chunk_positions.push(base);
                    chunk_positions.push(last);
                } else {
                    for offset in 0..k {
                        chunk_positions.push(base + offset as u32);
                    }
                }
            } else if inner_mode == 0xff {
                chunk_positions.push(base);
                let inner_span = (span - 1) as usize;
                for rel in 0..inner_span {
                    if reader.read_bit()? {
                        chunk_positions.push(base + 1 + rel as u32);
                    }
                }
                chunk_positions.push(last);
                if chunk_positions.len() != k {
                    return Err(CounterError::Decode(
                        "pef local bitmap count mismatch".into(),
                    ));
                }
            } else {
                let low_bits = inner_mode;
                chunk_positions.push(base);
                let mut lows = Vec::with_capacity(inner_count);
                for _ in 0..inner_count {
                    lows.push(reader.read_bits(low_bits as usize)? as u32);
                }
                let mut highs = Vec::with_capacity(inner_count);
                let mut cur_high = 0u32;
                while highs.len() < inner_count {
                    if reader.read_bit()? {
                        highs.push(cur_high);
                    } else {
                        cur_high = cur_high
                            .checked_add(1)
                            .ok_or_else(|| CounterError::Decode("pef high overflow".into()))?;
                    }
                }
                let _ = reader.read_bit()?;
                for j in 0..inner_count {
                    let rel = (highs[j] << low_bits) | lows[j];
                    let pos = base
                        .checked_add(1)
                        .and_then(|v| v.checked_add(rel))
                        .ok_or_else(|| CounterError::Decode("pef inner pos overflow".into()))?;
                    if pos >= last {
                        return Err(CounterError::Decode(
                            "pef inner position exceeds chunk span".into(),
                        ));
                    }
                    chunk_positions.push(pos);
                }
                chunk_positions.push(last);
            }

            for pos in chunk_positions {
                out[pos as usize] = decode_nonzero_value(&mut reader)?;
            }
            decoded_total += k;
        }

        if decoded_total != m {
            return Err(CounterError::Decode("pef element count mismatch".into()));
        }
        Ok(out)
    }
}

/// Minimum consecutive zero run length stripped by the `ZeroRunHuffman` block mode.
const ZERO_RUN_MIN_SKIP: usize = 32;

/// Encodes a slice by stripping runs of `>= ZERO_RUN_MIN_SKIP` zeros into `(zero_run, active_len)`
/// varints and coding all active spans together under one [`CanonicalHuffmanCodec`] table.
fn encode_zero_run_huffman(slice: &[u8]) -> Result<Vec<u8>, CounterError> {
    let mut segments: Vec<(usize, usize)> = Vec::new();
    let mut active_bytes: Vec<u8> = Vec::new();
    let mut i = 0usize;
    let n = slice.len();

    while i < n {
        // Count leading zeros at current position.
        let z_start = i;
        while i < n && slice[i] == 0 {
            i += 1;
        }
        let z_len = i - z_start;
        if z_len >= ZERO_RUN_MIN_SKIP {
            // Find active span until the next long zero run (or end).
            let a_start = i;
            while i < n {
                if slice[i] == 0 {
                    let mut look = i;
                    while look < n && slice[look] == 0 {
                        look += 1;
                    }
                    if look - i >= ZERO_RUN_MIN_SKIP {
                        break;
                    }
                    i = look;
                } else {
                    i += 1;
                }
            }
            let a_len = i - a_start;
            segments.push((z_len, a_len));
            active_bytes.extend_from_slice(&slice[a_start..a_start + a_len]);
        } else {
            // Leading zeros shorter than threshold stay inside an active span with zero_run = 0.
            let a_start = z_start;
            while i < n {
                if slice[i] == 0 {
                    let mut look = i;
                    while look < n && slice[look] == 0 {
                        look += 1;
                    }
                    if look - i >= ZERO_RUN_MIN_SKIP {
                        break;
                    }
                    i = look;
                } else {
                    i += 1;
                }
            }
            let a_len = i - a_start;
            segments.push((0, a_len));
            active_bytes.extend_from_slice(&slice[a_start..a_start + a_len]);
        }
    }

    let huff = CanonicalHuffmanCodec.encode(&active_bytes)?;
    let mut out = Vec::new();
    write_varint(&mut out, segments.len() as u64);
    for (z_len, a_len) in segments {
        write_varint(&mut out, z_len as u64);
        write_varint(&mut out, a_len as u64);
    }
    write_varint(&mut out, huff.framed.len() as u64);
    out.extend_from_slice(&huff.framed);
    Ok(out)
}

fn decode_zero_run_huffman(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, CounterError> {
    let mut cursor = payload;
    let seg_count = read_varint(&mut cursor)? as usize;
    let mut segments = Vec::with_capacity(seg_count);
    let mut total_out = 0usize;
    let mut total_active = 0usize;
    for _ in 0..seg_count {
        let z_len = read_varint(&mut cursor)? as usize;
        let a_len = read_varint(&mut cursor)? as usize;
        total_out = total_out
            .checked_add(z_len)
            .and_then(|v| v.checked_add(a_len))
            .ok_or_else(|| CounterError::Decode("zero-run-huffman length overflow".into()))?;
        total_active = total_active
            .checked_add(a_len)
            .ok_or_else(|| CounterError::Decode("zero-run-huffman active overflow".into()))?;
        segments.push((z_len, a_len));
    }
    if total_out != expected_len {
        return Err(CounterError::Decode(
            "zero-run-huffman reconstructed length mismatch".into(),
        ));
    }
    let huff_len = read_varint(&mut cursor)? as usize;
    if cursor.len() != huff_len {
        return Err(CounterError::Decode(
            "zero-run-huffman payload length mismatch".into(),
        ));
    }
    let active = CanonicalHuffmanCodec.decode(cursor)?;
    if active.len() != total_active {
        return Err(CounterError::Decode(
            "zero-run-huffman active byte count mismatch".into(),
        ));
    }

    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;
    for (z_len, a_len) in segments {
        out.resize(out.len() + z_len, 0);
        out.extend_from_slice(&active[pos..pos + a_len]);
        pos += a_len;
    }
    Ok(out)
}

/// Block mode selector byte inside [`AdaptiveBlockCodec`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdaptiveBlockMode {
    /// Entire block is zero (`0` payload bytes).
    AllZero = 0x00,
    /// Block encoded with [`EliasFanoValuesCodec`] (outer 4B length stripped).
    EliasFano = 0x01,
    /// Block encoded with [`PartitionedEliasFanoCodec`] (outer 4B length stripped).
    PartitionedEliasFano = 0x02,
    /// Block encoded with [`CanonicalHuffmanCodec`] (outer 4B length stripped).
    CanonicalHuffman = 0x03,
    /// Raw uncompressed slice (`slice.len()` payload bytes — worst-case ceiling).
    RawU8 = 0x04,
    /// Long zero runs (`>= 32`) RLE-stripped + shared [`CanonicalHuffmanCodec`] over active spans.
    ZeroRunHuffman = 0x05,
    /// Block encoded with [`SparseBitmapPackedCodec`] (outer 4B length stripped).
    BitmapPrefix = 0x06,
}

impl AdaptiveBlockMode {
    fn from_u8(byte: u8) -> Result<Self, CounterError> {
        match byte {
            0x00 => Ok(Self::AllZero),
            0x01 => Ok(Self::EliasFano),
            0x02 => Ok(Self::PartitionedEliasFano),
            0x03 => Ok(Self::CanonicalHuffman),
            0x04 => Ok(Self::RawU8),
            0x05 => Ok(Self::ZeroRunHuffman),
            0x06 => Ok(Self::BitmapPrefix),
            other => Err(CounterError::Decode(format!(
                "unknown adaptive block mode tag 0x{other:02x}"
            ))),
        }
    }
}

fn varint_len(mut v: u64) -> usize {
    let mut len = 1usize;
    while v >= 0x80 {
        v >>= 7;
        len += 1;
    }
    len
}

fn encode_adaptive_block(chunk: &[u8]) -> Result<Vec<u8>, CounterError> {
    if chunk.iter().all(|&b| b == 0) {
        return Ok(vec![AdaptiveBlockMode::AllZero as u8]);
    }

    let pef = PartitionedEliasFanoCodec::default();

    // Start with RawU8 wire cost: 1B mode + chunk.len() (no length varint needed).
    let mut best_mode = AdaptiveBlockMode::RawU8;
    let mut best_payload = chunk.to_vec();
    let mut best_wire_cost = 1 + chunk.len();

    let mut consider = |mode: AdaptiveBlockMode, body_without_n: Vec<u8>| {
        let wire_cost = 1 + varint_len(body_without_n.len() as u64) + body_without_n.len();
        if wire_cost < best_wire_cost {
            best_mode = mode;
            best_payload = body_without_n;
            best_wire_cost = wire_cost;
        }
    };

    // Strip the redundant 4-byte LE `n` prefix from each sub-codec (block decoder knows `expected`).
    let bm = SparseBitmapPackedCodec.encode(chunk)?;
    consider(AdaptiveBlockMode::BitmapPrefix, bm.framed[4..].to_vec());

    let huff = CanonicalHuffmanCodec.encode(chunk)?;
    consider(
        AdaptiveBlockMode::CanonicalHuffman,
        huff.framed[4..].to_vec(),
    );

    let nonzero = chunk.iter().filter(|&&b| b != 0).count();
    if nonzero * 2 < chunk.len() {
        let ef = EliasFanoValuesCodec.encode(chunk)?;
        consider(AdaptiveBlockMode::EliasFano, ef.framed[4..].to_vec());

        let pef_enc = pef.encode(chunk)?;
        consider(
            AdaptiveBlockMode::PartitionedEliasFano,
            pef_enc.framed[4..].to_vec(),
        );

        let zrh = encode_zero_run_huffman(chunk)?;
        consider(AdaptiveBlockMode::ZeroRunHuffman, zrh);
    }

    let mut out = Vec::with_capacity(best_wire_cost);
    out.push(best_mode as u8);
    match best_mode {
        AdaptiveBlockMode::AllZero => {}
        AdaptiveBlockMode::RawU8 => out.extend_from_slice(&best_payload),
        AdaptiveBlockMode::EliasFano
        | AdaptiveBlockMode::PartitionedEliasFano
        | AdaptiveBlockMode::CanonicalHuffman
        | AdaptiveBlockMode::ZeroRunHuffman
        | AdaptiveBlockMode::BitmapPrefix => {
            write_varint(&mut out, best_payload.len() as u64);
            out.extend_from_slice(&best_payload);
        }
    }
    Ok(out)
}

fn decode_adaptive_block(cursor: &mut &[u8], expected: usize) -> Result<Vec<u8>, CounterError> {
    if cursor.is_empty() {
        return Err(CounterError::Decode("adaptive block truncated".into()));
    }
    let mode = AdaptiveBlockMode::from_u8(cursor[0])?;
    *cursor = &cursor[1..];

    match mode {
        AdaptiveBlockMode::AllZero => Ok(vec![0u8; expected]),
        AdaptiveBlockMode::RawU8 => {
            if cursor.len() < expected {
                return Err(CounterError::Decode("adaptive raw block truncated".into()));
            }
            let out = cursor[..expected].to_vec();
            *cursor = &cursor[expected..];
            Ok(out)
        }
        AdaptiveBlockMode::EliasFano
        | AdaptiveBlockMode::PartitionedEliasFano
        | AdaptiveBlockMode::CanonicalHuffman
        | AdaptiveBlockMode::ZeroRunHuffman
        | AdaptiveBlockMode::BitmapPrefix => {
            let payload_len = read_varint(cursor)? as usize;
            if cursor.len() < payload_len {
                return Err(CounterError::Decode(
                    "adaptive block payload truncated".into(),
                ));
            }
            let payload = &cursor[..payload_len];
            *cursor = &cursor[payload_len..];

            let decoded = match mode {
                AdaptiveBlockMode::ZeroRunHuffman => decode_zero_run_huffman(payload, expected)?,
                AdaptiveBlockMode::EliasFano
                | AdaptiveBlockMode::PartitionedEliasFano
                | AdaptiveBlockMode::CanonicalHuffman
                | AdaptiveBlockMode::BitmapPrefix => {
                    let mut with_n = Vec::with_capacity(4 + payload.len());
                    with_n.extend_from_slice(&(expected as u32).to_le_bytes());
                    with_n.extend_from_slice(payload);
                    match mode {
                        AdaptiveBlockMode::EliasFano => EliasFanoValuesCodec.decode(&with_n)?,
                        AdaptiveBlockMode::PartitionedEliasFano => {
                            PartitionedEliasFanoCodec::default().decode(&with_n)?
                        }
                        AdaptiveBlockMode::CanonicalHuffman => {
                            CanonicalHuffmanCodec.decode(&with_n)?
                        }
                        AdaptiveBlockMode::BitmapPrefix => {
                            SparseBitmapPackedCodec.decode(&with_n)?
                        }
                        _ => unreachable!(),
                    }
                }
                AdaptiveBlockMode::AllZero | AdaptiveBlockMode::RawU8 => unreachable!(),
            };
            if decoded.len() != expected {
                return Err(CounterError::Decode(format!(
                    "adaptive block length mismatch: expected {expected}, got {}",
                    decoded.len()
                )));
            }
            Ok(decoded)
        }
    }
}

/// Codec 7: **Block-adaptive selector** (`BIP-363 docs/state.md#compression` candidate format).
///
/// Splits the UXMSS-254 array into fixed blocks (default `4,096` keys) with compact varint outer
/// framing (`varint(n) || varint(block_size)`) and emits a 1-byte mode tag per block selecting the
/// strictly smallest exact wire encoding among:
/// - `0x00` All-zero block (`0` payload bytes),
/// - `0x01` Elias–Fano (`elias-fano-val`, inner `n` elided),
/// - `0x02` Gap-aware Partitioned Elias–Fano (`partitioned-ef-val`, inner `n` elided),
/// - `0x03` Canonical Huffman (`canonical-huffman`, inner `n` elided),
/// - `0x04` Raw `u8` fallback (bounding worst-case expansion to 1 byte/block),
/// - `0x05` Zero-run-stripped Canonical Huffman (bursty/clustered campaigns),
/// - `0x06` Dense Presence Bitmap + Prefix Values (`bitmap-prefix-val`, inner `n` elided).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveBlockCodec {
    /// Number of UXMSS-254 counters per independently encoded block.
    pub block_size: usize,
}

impl Default for AdaptiveBlockCodec {
    fn default() -> Self {
        Self {
            block_size: DEFAULT_ADAPTIVE_BLOCK_SIZE,
        }
    }
}

impl CounterCodec for AdaptiveBlockCodec {
    const NAME: &'static str = "adaptive-block";

    fn encode(&self, counters: &[u8]) -> Result<EncodedPayload, CounterError> {
        let block_size = self.block_size.max(1);
        let n = counters.len();
        let mut body = Vec::new();
        for chunk in counters.chunks(block_size) {
            body.extend_from_slice(&encode_adaptive_block(chunk)?);
        }
        let core_bytes = body.len();
        let mut framed = Vec::with_capacity(10 + core_bytes);
        write_varint(&mut framed, n as u64);
        write_varint(&mut framed, block_size as u64);
        framed.extend_from_slice(&body);
        Ok(EncodedPayload { core_bytes, framed })
    }

    fn decode(&self, framed: &[u8]) -> Result<Vec<u8>, CounterError> {
        let mut cursor = framed;
        let n = read_varint(&mut cursor)? as usize;
        let block_size = read_varint(&mut cursor)? as usize;
        if block_size == 0 {
            return Err(CounterError::Decode("adaptive block_size is zero".into()));
        }

        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let expected = (n - out.len()).min(block_size);
            out.extend_from_slice(&decode_adaptive_block(&mut cursor, expected)?);
        }

        if !cursor.is_empty() {
            return Err(CounterError::Decode(
                "trailing bytes after adaptive stream".into(),
            ));
        }
        Ok(out)
    }
}

/// Random-access indexed counter store backed by [`AdaptiveBlockCodec`] blocks.
///
/// Enables O(1)-block single-key lookups (`get_counter`) and single-block updates (`set_counter`)
/// without decompressing the entire UXMSS-254 wallet array — ideal for host wallet software
/// maintaining state alongside [`crate::OffloadedStateTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedAdaptiveStore {
    len: usize,
    block_size: usize,
    /// Per-block encoded entries (`mode_byte || optional varint_len + payload`), directly
    /// concatenable into a valid [`AdaptiveBlockCodec`] frame.
    blocks: Vec<Vec<u8>>,
}

impl IndexedAdaptiveStore {
    /// Compresses `counters` into an indexed per-block store using `block_size` keys per block.
    pub fn from_slice(counters: &[u8], block_size: usize) -> Result<Self, CounterError> {
        let bs = block_size.max(1);
        let mut blocks = Vec::with_capacity(counters.len().div_ceil(bs));
        for chunk in counters.chunks(bs) {
            blocks.push(encode_adaptive_block(chunk)?);
        }
        Ok(Self {
            len: counters.len(),
            block_size: bs,
            blocks,
        })
    }

    /// Indexes an existing [`AdaptiveBlockCodec`] framed byte stream in a single linear pass
    /// **without** decompressing any block payloads.
    pub fn from_framed_bytes(framed: &[u8]) -> Result<Self, CounterError> {
        let mut cursor = framed;
        let len = read_varint(&mut cursor)? as usize;
        let block_size = read_varint(&mut cursor)? as usize;
        if block_size == 0 {
            return Err(CounterError::Decode("adaptive block_size is zero".into()));
        }

        let mut blocks = Vec::with_capacity(len.div_ceil(block_size));
        let mut remaining = len;

        while remaining > 0 {
            let expected = remaining.min(block_size);
            if cursor.is_empty() {
                return Err(CounterError::Decode("adaptive block truncated".into()));
            }
            let block_start = cursor;
            let mode = AdaptiveBlockMode::from_u8(cursor[0])?;
            cursor = &cursor[1..];
            match mode {
                AdaptiveBlockMode::AllZero => {}
                AdaptiveBlockMode::RawU8 => {
                    if cursor.len() < expected {
                        return Err(CounterError::Decode("adaptive raw block truncated".into()));
                    }
                    cursor = &cursor[expected..];
                }
                AdaptiveBlockMode::EliasFano
                | AdaptiveBlockMode::PartitionedEliasFano
                | AdaptiveBlockMode::CanonicalHuffman
                | AdaptiveBlockMode::ZeroRunHuffman
                | AdaptiveBlockMode::BitmapPrefix => {
                    let payload_len = read_varint(&mut cursor)? as usize;
                    if cursor.len() < payload_len {
                        return Err(CounterError::Decode(
                            "adaptive block payload truncated".into(),
                        ));
                    }
                    cursor = &cursor[payload_len..];
                }
            }
            let consumed = block_start.len() - cursor.len();
            blocks.push(block_start[..consumed].to_vec());
            remaining -= expected;
        }
        if !cursor.is_empty() {
            return Err(CounterError::Decode(
                "trailing bytes after adaptive stream".into(),
            ));
        }

        Ok(Self {
            len,
            block_size,
            blocks,
        })
    }

    /// Total number of keys tracked.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the store tracks zero keys.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total compressed payload bytes across all blocks (plus outer varint header).
    pub fn total_framed_bytes(&self) -> usize {
        varint_len(self.len as u64)
            + varint_len(self.block_size as u64)
            + self.blocks.iter().map(Vec::len).sum::<usize>()
    }

    /// Serializes the indexed store back into a standard [`AdaptiveBlockCodec`] frame.
    pub fn to_framed_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_framed_bytes());
        write_varint(&mut out, self.len as u64);
        write_varint(&mut out, self.block_size as u64);
        for blk in &self.blocks {
            out.extend_from_slice(blk);
        }
        out
    }

    /// Reads the UXMSS-254 counter at `key_idx` by decoding **only** its single enclosing block
    /// (O(1) zero-decode fast path when the block is `AllZero`).
    pub fn get_counter(&self, key_idx: usize) -> Result<u8, CounterError> {
        if key_idx >= self.len {
            return Err(CounterError::IndexOutOfBounds {
                index: key_idx,
                capacity: self.len,
            });
        }
        let blk_idx = key_idx / self.block_size;
        let offset = key_idx % self.block_size;
        let raw_blk = &self.blocks[blk_idx];
        if raw_blk.first() == Some(&(AdaptiveBlockMode::AllZero as u8)) {
            return Ok(0);
        }
        let expected = (self.len - blk_idx * self.block_size).min(self.block_size);
        let mut cur = raw_blk.as_slice();
        let decoded = decode_adaptive_block(&mut cur, expected)?;
        Ok(decoded[offset])
    }

    /// Updates a single counter at `key_idx` by re-encoding **only** its single enclosing block.
    pub fn set_counter(&mut self, key_idx: usize, value: u8) -> Result<(), CounterError> {
        if key_idx >= self.len {
            return Err(CounterError::IndexOutOfBounds {
                index: key_idx,
                capacity: self.len,
            });
        }
        let blk_idx = key_idx / self.block_size;
        let offset = key_idx % self.block_size;
        let expected = (self.len - blk_idx * self.block_size).min(self.block_size);
        let mut cur = self.blocks[blk_idx].as_slice();
        let mut decoded = decode_adaptive_block(&mut cur, expected)?;
        decoded[offset] = value;
        self.blocks[blk_idx] = encode_adaptive_block(&decoded)?;
        Ok(())
    }
}

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn read_varint(cursor: &mut &[u8]) -> Result<u64, CounterError> {
    let mut val = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        if cursor.is_empty() {
            return Err(CounterError::Decode("truncated varint".into()));
        }
        let byte = cursor[0];
        *cursor = &cursor[1..];
        val |= u64::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(CounterError::Decode("varint overflow".into()))
}

fn encode_nonzero_value(writer: &mut BitWriter, val: u8) {
    match val {
        1 => writer.write_bit(false),
        2 => {
            writer.write_bit(true);
            writer.write_bit(false);
        }
        other => {
            writer.write_bit(true);
            writer.write_bit(true);
            writer.write_bits(u64::from(other), 8);
        }
    }
}

fn decode_nonzero_value(reader: &mut BitReader<'_>) -> Result<u8, CounterError> {
    if !reader.read_bit()? {
        Ok(1)
    } else if !reader.read_bit()? {
        Ok(2)
    } else {
        Ok(reader.read_bits(8)? as u8)
    }
}

#[derive(Eq, PartialEq)]
enum HuffNode {
    Leaf {
        freq: u64,
        sym: u8,
    },
    Branch {
        freq: u64,
        left: Box<HuffNode>,
        right: Box<HuffNode>,
    },
}

impl HuffNode {
    fn freq(&self) -> u64 {
        match self {
            Self::Leaf { freq, .. } | Self::Branch { freq, .. } => *freq,
        }
    }

    fn min_sym(&self) -> u8 {
        match self {
            Self::Leaf { sym, .. } => *sym,
            Self::Branch { left, right, .. } => left.min_sym().min(right.min_sym()),
        }
    }
}

impl Ord for HuffNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.freq()
            .cmp(&other.freq())
            .then_with(|| self.min_sym().cmp(&other.min_sym()))
    }
}

impl PartialOrd for HuffNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn build_huffman_lengths(freq: &[u64; 256]) -> [u8; 256] {
    let mut heap: BinaryHeap<Reverse<HuffNode>> = BinaryHeap::new();
    for (sym, &f) in freq.iter().enumerate() {
        if f > 0 {
            heap.push(Reverse(HuffNode::Leaf {
                freq: f,
                sym: sym as u8,
            }));
        }
    }

    let mut lengths = [0u8; 256];
    if heap.len() == 1 {
        if let Some(Reverse(HuffNode::Leaf { sym, .. })) = heap.pop() {
            lengths[sym as usize] = 1;
        }
        return lengths;
    }

    while heap.len() > 1 {
        let Some(Reverse(a)) = heap.pop() else {
            break;
        };
        let Some(Reverse(b)) = heap.pop() else {
            break;
        };
        let combined = a.freq() + b.freq();
        heap.push(Reverse(HuffNode::Branch {
            freq: combined,
            left: Box::new(a),
            right: Box::new(b),
        }));
    }

    if let Some(Reverse(root)) = heap.pop() {
        assign_depths(&root, 0, &mut lengths);
    }
    lengths
}

fn assign_depths(node: &HuffNode, depth: u8, out: &mut [u8; 256]) {
    match node {
        HuffNode::Leaf { sym, .. } => out[*sym as usize] = depth.max(1),
        HuffNode::Branch { left, right, .. } => {
            assign_depths(left, depth + 1, out);
            assign_depths(right, depth + 1, out);
        }
    }
}

fn build_canonical_codes(lengths: &[u8; 256]) -> [(u64, u8); 256] {
    let mut syms: Vec<(u8, u8)> = lengths
        .iter()
        .enumerate()
        .filter_map(|(s, &l)| if l > 0 { Some((l, s as u8)) } else { None })
        .collect();
    syms.sort_unstable();

    let mut codes = [(0u64, 0u8); 256];
    let mut code = 0u64;
    let mut prev_len = 0u8;
    for (len, sym) in syms {
        if prev_len > 0 {
            code = (code + 1) << (len - prev_len);
        }
        codes[sym as usize] = (code, len);
        prev_len = len;
    }
    codes
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bit_pos: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bit_pos: 0,
        }
    }

    fn write_bit(&mut self, bit: bool) {
        if bit {
            self.cur |= 1u8 << self.bit_pos;
        }
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bit_pos = 0;
        }
    }

    fn write_bits(&mut self, val: u64, count: usize) {
        for i in 0..count {
            self.write_bit(((val >> i) & 1) == 1);
        }
    }

    fn write_bits_msb(&mut self, val: u64, count: usize) {
        for i in (0..count).rev() {
            self.write_bit(((val >> i) & 1) == 1);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_pos > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    byte_idx: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            byte_idx: 0,
            bit_pos: 0,
        }
    }

    fn read_bit(&mut self) -> Result<bool, CounterError> {
        if self.byte_idx >= self.bytes.len() {
            return Err(CounterError::Decode("unexpected end of bitstream".into()));
        }
        let bit = ((self.bytes[self.byte_idx] >> self.bit_pos) & 1) == 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.byte_idx += 1;
            self.bit_pos = 0;
        }
        Ok(bit)
    }

    fn read_bits(&mut self, count: usize) -> Result<u64, CounterError> {
        let mut out = 0u64;
        for i in 0..count {
            if self.read_bit()? {
                out |= 1u64 << i;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributions::{generate_distribution, DistributionKind};

    fn assert_all_codecs_roundtrip(data: &[u8]) {
        for (name, encoded, decoded) in [
            (
                RawU8Codec::NAME,
                RawU8Codec.encode(data).expect("raw enc"),
                RawU8Codec
                    .decode(&RawU8Codec.encode(data).expect("raw").framed)
                    .expect("raw dec"),
            ),
            (
                GzipCodec::NAME,
                GzipCodec.encode(data).expect("gz enc"),
                GzipCodec
                    .decode(&GzipCodec.encode(data).expect("gz").framed)
                    .expect("gz dec"),
            ),
            (
                DeflateCodec::NAME,
                DeflateCodec.encode(data).expect("deflate enc"),
                DeflateCodec
                    .decode(&DeflateCodec.encode(data).expect("deflate").framed)
                    .expect("deflate dec"),
            ),
            (
                ZstdCodec::NAME,
                ZstdCodec.encode(data).expect("zstd enc"),
                ZstdCodec
                    .decode(&ZstdCodec.encode(data).expect("zstd").framed)
                    .expect("zstd dec"),
            ),
            (
                SparseBitmapPackedCodec::NAME,
                SparseBitmapPackedCodec.encode(data).expect("bm enc"),
                SparseBitmapPackedCodec
                    .decode(&SparseBitmapPackedCodec.encode(data).expect("bm").framed)
                    .expect("bm dec"),
            ),
            (
                EliasFanoValuesCodec::NAME,
                EliasFanoValuesCodec.encode(data).expect("ef enc"),
                EliasFanoValuesCodec
                    .decode(&EliasFanoValuesCodec.encode(data).expect("ef").framed)
                    .expect("ef dec"),
            ),
            (
                CanonicalHuffmanCodec::NAME,
                CanonicalHuffmanCodec.encode(data).expect("huff enc"),
                CanonicalHuffmanCodec
                    .decode(&CanonicalHuffmanCodec.encode(data).expect("huff").framed)
                    .expect("huff dec"),
            ),
            (
                PartitionedEliasFanoCodec::NAME,
                PartitionedEliasFanoCodec::default()
                    .encode(data)
                    .expect("pef enc"),
                PartitionedEliasFanoCodec::default()
                    .decode(
                        &PartitionedEliasFanoCodec::default()
                            .encode(data)
                            .expect("pef")
                            .framed,
                    )
                    .expect("pef dec"),
            ),
            (
                AdaptiveBlockCodec::NAME,
                AdaptiveBlockCodec::default()
                    .encode(data)
                    .expect("adaptive enc"),
                AdaptiveBlockCodec::default()
                    .decode(
                        &AdaptiveBlockCodec::default()
                            .encode(data)
                            .expect("adaptive")
                            .framed,
                    )
                    .expect("adaptive dec"),
            ),
        ] {
            assert_eq!(decoded, data, "roundtrip mismatch for {name}");
            assert!(encoded.framed_bytes() >= encoded.core_bytes);
        }
    }

    #[test]
    fn edge_cases_roundtrip_losslessly() {
        assert_all_codecs_roundtrip(&[]);
        assert_all_codecs_roundtrip(&[0u8; 64]);
        assert_all_codecs_roundtrip(&[0xffu8; 64]);
        assert_all_codecs_roundtrip(&[1u8]);
        assert_all_codecs_roundtrip(&[0, 1, 2, 3, 4, 0, 0, 255]);
        assert_all_codecs_roundtrip(&crate::HAND_CHECK_FIXTURE);
        let mut single = vec![0u8; 512];
        single[333] = 2;
        assert_all_codecs_roundtrip(&single);
        // Contiguous active burst inside a large zero array (exercises PEF dense-run elision).
        let mut burst = vec![0u8; 8192];
        for slot in &mut burst[1000..1300] {
            *slot = 1;
        }
        assert_all_codecs_roundtrip(&burst);
        // Density sweep extremes roundtrip across every codec including Zstd.
        for bps in [50u32, 1000, 5000, 9000] {
            let sweep = crate::generate_density_sweep(2048, bps, 0x2026_1223);
            assert_all_codecs_roundtrip(&sweep);
        }
    }

    #[test]
    fn realistic_distributions_roundtrip_losslessly() {
        for kind in [
            DistributionKind::RetailSingleUse,
            DistributionKind::MerchantBtcPaySparse,
            DistributionKind::RbfHighActivity,
            DistributionKind::StaticKeyHeavy,
            DistributionKind::BurstyClustered,
        ] {
            let data = generate_distribution(kind, 8192, 0x5EED_1234);
            assert_all_codecs_roundtrip(&data);
        }
    }

    #[test]
    fn adaptive_block_beats_gzip_across_all_distributions_and_rejects_corrupt_mode() {
        let adaptive = AdaptiveBlockCodec::default();
        for kind in [
            DistributionKind::RetailSingleUse,
            DistributionKind::MerchantBtcPaySparse,
            DistributionKind::RbfHighActivity,
            DistributionKind::StaticKeyHeavy,
            DistributionKind::BurstyClustered,
        ] {
            let data = generate_distribution(kind, 20_000, 0x2026_1220);
            let ad = adaptive.encode(&data).expect("adaptive");
            let gz = GzipCodec.encode(&data).expect("gzip");
            assert!(
                ad.framed_bytes() < gz.framed_bytes(),
                "expected adaptive-block ({}) < gzip ({}) for {}",
                ad.framed_bytes(),
                gz.framed_bytes(),
                kind.label()
            );
        }
        // Corrupt mode tag 0x99 must be rejected cleanly (varint n=16, block_size=16, mode=0x99).
        let bad = vec![16u8, 16u8, 0x99];
        assert!(matches!(
            adaptive.decode(&bad),
            Err(CounterError::Decode(_))
        ));
    }

    #[test]
    fn indexed_adaptive_store_supports_random_access_read_and_single_block_update() {
        let mut data = generate_distribution(DistributionKind::BurstyClustered, 16_384, 0x2026);
        let framed = AdaptiveBlockCodec::default()
            .encode(&data)
            .expect("enc")
            .framed;
        let mut store = IndexedAdaptiveStore::from_framed_bytes(&framed).expect("index");
        assert_eq!(store.len(), data.len());
        assert_eq!(store.to_framed_bytes(), framed);

        for idx in [0usize, 17, 255, 1024, 4096, 8192, 16_383] {
            assert_eq!(store.get_counter(idx).expect("get"), data[idx]);
        }

        // Update an index inside an active block and inside an all-zero block.
        store.set_counter(100, 7).expect("set active");
        data[100] = 7;
        store.set_counter(5_000, 0xff).expect("set zero block");
        data[5_000] = 0xff;

        assert_eq!(store.get_counter(100).expect("get"), 7);
        assert_eq!(store.get_counter(5_000).expect("get"), 0xff);
        let full = AdaptiveBlockCodec::default()
            .decode(&store.to_framed_bytes())
            .expect("full decode");
        assert_eq!(full, data);
    }
}
