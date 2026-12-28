//! Public reproducible benchmark pipeline for Track A (`pqc-state-codec` — `BIP-363 docs/state.md`).
//!
//! Separates:
//! 1. Lossless correctness, deterministic `core_bytes` vs `framed_bytes`, and a 16-key
//!    hand-verifiable fixture (`hand_fixture.md`, `sizes.csv`, `density_sweep.csv`) across
//!    `raw-u8`, `gzip-default`, `deflate-raw`, `zstd-default`, and specialized UXMSS-254 codecs.
//! 2. Repeated latency measurements (`median_us` and `p95_us` over `K` runs after warmup, with
//!    isolated single-block updates) for full codecs and `IndexedAdaptiveStore` (`latency.csv`).
//! 3. Merkle offloading wire accounting separating proof-only bytes from total host <-> signer
//!    bytes under both HD sequential-prefix and scattered-uniform active layouts (`offloading.csv`).
//! 4. Explicit assumptions & sensitivity manifest (`manifest.json`) + generated `report.md`.
//!
//! Usage:
//! `cargo run --release -p pqc-state-codec --example reproduce_track_a -- --out results/track-a`

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use pqc_state_codec::{
    generate_density_sweep, generate_distribution, AdaptiveBlockCodec, CanonicalHuffmanCodec,
    CounterCodec, DeflateCodec, DistributionKind, EliasFanoValuesCodec, GzipCodec,
    IndexedAdaptiveStore, OffloadedStateTree, PartitionedEliasFanoCodec, RawU8Codec,
    SparseBitmapPackedCodec, Uxmss254Counter, ZstdCodec, DEFAULT_ADAPTIVE_BLOCK_SIZE,
    DEFAULT_PEF_CHUNK_SIZE, DENSITY_SWEEP_BPS, HAND_CHECK_FIXTURE,
};
use serde::Serialize;

const DEFAULT_SEED: u64 = 0x2026_1223;
const DEFAULT_ITERS: usize = 50;
const WARMUP_ITERS: usize = 5;

#[derive(Serialize)]
struct AssumptionEntry {
    id: &'static str,
    classification: &'static str,
    parameters: &'static str,
    motivation_and_caveat: &'static str,
}

#[derive(Serialize)]
struct Manifest {
    pipeline: &'static str,
    version: &'static str,
    seed_hex: String,
    latency_warmup_iters: usize,
    latency_measured_iters: usize,
    adaptive_block_size: usize,
    pef_chunk_size: usize,
    pef_max_gap: u32,
    policy_separation_note: &'static str,
    container_accounting_note: &'static str,
    assumptions: Vec<AssumptionEntry>,
}

struct SizeRow {
    codec: &'static str,
    core_bytes: usize,
    framed_bytes: usize,
    bits_per_key: f64,
    vs_raw: f64,
    vs_gzip: f64,
    vs_deflate: f64,
    vs_zstd: f64,
}

struct LatencyStats {
    enc_median_us: f64,
    enc_p95_us: f64,
    dec_median_us: f64,
    dec_p95_us: f64,
}

fn percentile_us(samples_ns: &mut [u128], pct: f64) -> f64 {
    samples_ns.sort_unstable();
    let idx = (((samples_ns.len() - 1) as f64) * pct).round() as usize;
    (samples_ns[idx] as f64) / 1_000.0
}

fn measure_size<C: CounterCodec>(
    codec: &C,
    data: &[u8],
    gzip_bytes: usize,
    deflate_bytes: usize,
    zstd_bytes: usize,
) -> SizeRow {
    let enc = codec.encode(data).expect("encode");
    let dec = codec.decode(&enc.framed).expect("decode");
    assert_eq!(dec, data, "lossless verification failed for {}", C::NAME);
    let framed = enc.framed_bytes();
    let n = data.len().max(1);
    SizeRow {
        codec: C::NAME,
        core_bytes: enc.core_bytes,
        framed_bytes: framed,
        bits_per_key: (framed as f64 * 8.0) / (n as f64),
        vs_raw: (n as f64) / (framed as f64),
        vs_gzip: (gzip_bytes as f64) / (framed as f64),
        vs_deflate: (deflate_bytes as f64) / (framed as f64),
        vs_zstd: (zstd_bytes as f64) / (framed as f64),
    }
}

fn measure_latency<C: CounterCodec>(codec: &C, data: &[u8], iters: usize) -> LatencyStats {
    for _ in 0..WARMUP_ITERS {
        let enc = codec.encode(data).expect("warmup enc");
        let dec = codec.decode(&enc.framed).expect("warmup dec");
        assert_eq!(dec.len(), data.len());
    }
    let framed = codec.encode(data).expect("framed").framed;
    let mut enc_ns = Vec::with_capacity(iters);
    let mut dec_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let e = codec.encode(data).expect("enc");
        enc_ns.push(t0.elapsed().as_nanos());
        std::hint::black_box(&e.framed);

        let t1 = Instant::now();
        let d = codec.decode(&framed).expect("dec");
        dec_ns.push(t1.elapsed().as_nanos());
        std::hint::black_box(&d);
    }
    LatencyStats {
        enc_median_us: percentile_us(&mut enc_ns, 0.50),
        enc_p95_us: percentile_us(&mut enc_ns, 0.95),
        dec_median_us: percentile_us(&mut dec_ns, 0.50),
        dec_p95_us: percentile_us(&mut dec_ns, 0.95),
    }
}

fn all_sizes(data: &[u8]) -> Vec<SizeRow> {
    let gz = GzipCodec.encode(data).expect("gz").framed_bytes();
    let df = DeflateCodec.encode(data).expect("deflate").framed_bytes();
    let zs = ZstdCodec.encode(data).expect("zstd").framed_bytes();
    vec![
        measure_size(&RawU8Codec, data, gz, df, zs),
        measure_size(&GzipCodec, data, gz, df, zs),
        measure_size(&DeflateCodec, data, gz, df, zs),
        measure_size(&ZstdCodec, data, gz, df, zs),
        measure_size(&SparseBitmapPackedCodec, data, gz, df, zs),
        measure_size(&EliasFanoValuesCodec, data, gz, df, zs),
        measure_size(&PartitionedEliasFanoCodec::default(), data, gz, df, zs),
        measure_size(&CanonicalHuffmanCodec, data, gz, df, zs),
        measure_size(&AdaptiveBlockCodec::default(), data, gz, df, zs),
    ]
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out_dir = PathBuf::from("results/track-a");
    let mut iters = DEFAULT_ITERS;
    let mut seed = DEFAULT_SEED;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                if let Some(v) = args.next() {
                    out_dir = PathBuf::from(v);
                }
            }
            "--iters" => {
                if let Some(v) = args.next() {
                    iters = v.parse::<usize>()?.max(5);
                }
            }
            "--seed" => {
                if let Some(v) = args.next() {
                    seed = if let Some(h) = v.strip_prefix("0x") {
                        u64::from_str_radix(h, 16)?
                    } else {
                        v.parse::<u64>()?
                    };
                }
            }
            _ => {}
        }
    }

    fs::create_dir_all(&out_dir)?;

    // 1. Manifest explicitly tagging assumptions as sensitivity hypotheses.
    let manifest = Manifest {
        pipeline: "pqc-state-codec::reproduce_track_a",
        version: env!("CARGO_PKG_VERSION"),
        seed_hex: format!("0x{seed:016x}"),
        latency_warmup_iters: WARMUP_ITERS,
        latency_measured_iters: iters,
        adaptive_block_size: DEFAULT_ADAPTIVE_BLOCK_SIZE,
        pef_chunk_size: DEFAULT_PEF_CHUNK_SIZE,
        pef_max_gap: PartitionedEliasFanoCodec::default().max_gap,
        policy_separation_note: "All codecs in sizes.csv and density_sweep.csv are strictly lossless over the full 1-byte UXMSS-254 counter domain (0..=254 active, 0xff exhausted). BIP-363 docs/state.md's 2-bit (3-signature cap) example is a distinct signing-budget policy and is intentionally excluded from lossless codec tables.",
        container_accounting_note: "gzip-default subtracts exact 18B RFC 1952 header+trailer; deflate-raw has 0B container framing (core==framed); zstd-default parses exact RFC 8878 frame header+checksum bytes; adaptive-block uses varint(n)||varint(block_size) outer framing and elides duplicate 4B inner block lengths.",
        assumptions: vec![
            AssumptionEntry {
                id: "retail-single-use",
                classification: "sensitivity_hypothesis",
                parameters: "50% 0, 45% 1, 4% 2, 1% 3..=5",
                motivation_and_caveat: "Stylized retail HD wallet avoiding address reuse. On-chain reuse stats (e.g. Delving #3808) motivate low multi-sign rates qualitatively but do NOT observe aborted counter reservations, unconfirmed RBFs, or local signer state.",
            },
            AssumptionEntry {
                id: "merchant-btcpay-sparse",
                classification: "sensitivity_hypothesis",
                parameters: "85% 0, 13% 1, 1.5% 2, 0.5% 3..=6",
                motivation_and_caveat: "Models unpaid invoice gaps; exact unpaid ratio varies widely across merchants.",
            },
            AssumptionEntry {
                id: "rbf-high-activity",
                classification: "sensitivity_hypothesis",
                parameters: "40% 0, 30% 1, 20% 2..=4, 9% 5..=15, 1% 0xff",
                motivation_and_caveat: "Stress-tests heavy multi-bump / fee-management tails and exhaustion markers.",
            },
            AssumptionEntry {
                id: "static-key-heavy",
                classification: "sensitivity_hypothesis",
                parameters: "98% 0, 1.5% 10..=120, 0.5% 0xff",
                motivation_and_caveat: "Models sparse static fallback keys with deep counter values.",
            },
            AssumptionEntry {
                id: "bursty-clustered",
                classification: "sensitivity_hypothesis",
                parameters: "256-key ~85% active bursts separated by 1,792-key zero gaps (~10.6% overall density)",
                motivation_and_caveat: "Tests spatial clustering sensitivity where global Elias-Fano wastes bits across empty spans.",
            },
            AssumptionEntry {
                id: "density-sweep",
                classification: "sensitivity_hypothesis",
                parameters: "m/N in {0.5%, 1%, 2%, 5%, 10%, 15%, 20%, 30%, 50%, 70%, 90%}; conditional non-zero: 85% 1, 11% 2, 3.5% 3..=6, 0.5% 0xff",
                motivation_and_caveat: "Continuous density sweep removing dependence on any single synthetic profile.",
            },
            AssumptionEntry {
                id: "offloading-spatial-layouts",
                classification: "sensitivity_hypothesis",
                parameters: "capacity=65,536 (block_size=256), active keys drawn from retail-single-use non-zero tail under both hd-sequential-prefix and scattered-uniform layouts",
                motivation_and_caveat: "Tests both sequential HD issuance (best case for Z[h]) and uniformly scattered keys (stress test for Z[h]).",
            },
        ],
    };
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    // 2. Hand-verifiable 16-key fixture.
    let mut hand_md = String::new();
    writeln!(
        hand_md,
        "# Hand-Verifiable 16-Key UXMSS-254 Fixture\n\nInput array (`N = 16`, 3 non-zero keys: `idx 1 = 1`, `idx 4 = 2`, `idx 15 = 0xff`):\n\n```text\n{:?}\n```\n",
        HAND_CHECK_FIXTURE
    )?;
    writeln!(hand_md, "| Codec | Core B | Framed B | Exact Framed Hex |")?;
    writeln!(hand_md, "| --- | ---: | ---: | --- |")?;
    for (name, enc) in [
        (RawU8Codec::NAME, RawU8Codec.encode(&HAND_CHECK_FIXTURE)?),
        (GzipCodec::NAME, GzipCodec.encode(&HAND_CHECK_FIXTURE)?),
        (
            DeflateCodec::NAME,
            DeflateCodec.encode(&HAND_CHECK_FIXTURE)?,
        ),
        (ZstdCodec::NAME, ZstdCodec.encode(&HAND_CHECK_FIXTURE)?),
        (
            SparseBitmapPackedCodec::NAME,
            SparseBitmapPackedCodec.encode(&HAND_CHECK_FIXTURE)?,
        ),
        (
            EliasFanoValuesCodec::NAME,
            EliasFanoValuesCodec.encode(&HAND_CHECK_FIXTURE)?,
        ),
        (
            PartitionedEliasFanoCodec::NAME,
            PartitionedEliasFanoCodec::default().encode(&HAND_CHECK_FIXTURE)?,
        ),
        (
            CanonicalHuffmanCodec::NAME,
            CanonicalHuffmanCodec.encode(&HAND_CHECK_FIXTURE)?,
        ),
        (
            AdaptiveBlockCodec::NAME,
            AdaptiveBlockCodec::default().encode(&HAND_CHECK_FIXTURE)?,
        ),
    ] {
        writeln!(
            hand_md,
            "| `{name}` | {} | {} | `{}` |",
            enc.core_bytes,
            enc.framed_bytes(),
            hex_bytes(&enc.framed)
        )?;
    }
    fs::write(out_dir.join("hand_fixture.md"), &hand_md)?;

    // 3. Deterministic sizes across 5 distributions x N in {1k, 10k, 100k}.
    let mut sizes_csv = String::from(
        "distribution,n_keys,codec,core_bytes,framed_bytes,bits_per_key,vs_raw,vs_gzip,vs_deflate,vs_zstd\n",
    );
    let mut report = String::new();
    writeln!(
        report,
        "# Track A Reproducible Benchmark Report (`pqc-state-codec`)\n\n- **Seed:** `0x{seed:016x}`\n- **Latency iterations:** `{iters}` measured (`{WARMUP_ITERS}` warmup; isolated single-block updates)\n- **Policy boundary:** All tables below compare strictly **lossless** codecs over full 1-byte UXMSS-254 counters (`0..=254`, `0xff` exhausted). `docs/state.md`'s 2-bit (3-sig cap) example is a separate signing-budget policy.\n- **Assumptions status:** All workloads are explicitly tagged `sensitivity_hypothesis` in `manifest.json`.\n"
    )?;

    let dists = [
        DistributionKind::RetailSingleUse,
        DistributionKind::MerchantBtcPaySparse,
        DistributionKind::RbfHighActivity,
        DistributionKind::StaticKeyHeavy,
        DistributionKind::BurstyClustered,
    ];

    writeln!(
        report,
        "## 1. Deterministic Lossless Sizes (`N = 100,000` UXMSS-254 keys)\n"
    )?;
    for &n in &[1_000usize, 10_000, 100_000] {
        for &kind in &dists {
            let data = generate_distribution(kind, n, seed);
            let rows = all_sizes(&data);
            if n == 100_000 {
                writeln!(report, "### `{}` (`N = 100,000`)", kind.label())?;
                writeln!(
                    report,
                    "| Codec | Core B | Framed B | Bits/key | vs Raw | vs Gzip | vs Deflate | vs Zstd |"
                )?;
                writeln!(
                    report,
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
                )?;
            }
            for r in &rows {
                writeln!(
                    sizes_csv,
                    "{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4}",
                    kind.label(),
                    n,
                    r.codec,
                    r.core_bytes,
                    r.framed_bytes,
                    r.bits_per_key,
                    r.vs_raw,
                    r.vs_gzip,
                    r.vs_deflate,
                    r.vs_zstd
                )?;
                if n == 100_000 {
                    writeln!(
                        report,
                        "| `{}` | {} | {} | {:.3} | {:.2}x | {:.2}x | {:.2}x | {:.2}x |",
                        r.codec,
                        r.core_bytes,
                        r.framed_bytes,
                        r.bits_per_key,
                        r.vs_raw,
                        r.vs_gzip,
                        r.vs_deflate,
                        r.vs_zstd
                    )?;
                }
            }
            if n == 100_000 {
                writeln!(report)?;
            }
        }
    }
    fs::write(out_dir.join("sizes.csv"), &sizes_csv)?;

    // 4. Continuous density sweep (N = 100,000).
    let mut sweep_csv = String::from(
        "density_pct,codec,core_bytes,framed_bytes,bits_per_key,vs_gzip,vs_deflate,vs_zstd\n",
    );
    writeln!(
        report,
        "## 2. Continuous Density Sweep (`N = 100,000`, bits/key framed)\n"
    )?;
    writeln!(
        report,
        "| Density `m/N` | `gzip` | `deflate` | `zstd` | `bitmap` | `elias-fano` | `part-ef` | `huffman` | `adaptive-block` | Winner |"
    )?;
    writeln!(
        report,
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    )?;
    for &bps in &DENSITY_SWEEP_BPS {
        let pct = (bps as f64) / 100.0;
        let data = generate_density_sweep(100_000, bps, seed);
        let rows = all_sizes(&data);
        for r in &rows {
            writeln!(
                sweep_csv,
                "{:.2},{},{},{},{:.4},{:.4},{:.4},{:.4}",
                pct,
                r.codec,
                r.core_bytes,
                r.framed_bytes,
                r.bits_per_key,
                r.vs_gzip,
                r.vs_deflate,
                r.vs_zstd
            )?;
        }
        let bpk = |name: &str| {
            rows.iter()
                .find(|r| r.codec == name)
                .map_or(0.0, |r| r.bits_per_key)
        };
        let winner = rows
            .iter()
            .filter(|r| r.codec != RawU8Codec::NAME)
            .min_by(|a, b| a.framed_bytes.cmp(&b.framed_bytes))
            .map_or("", |r| r.codec);
        writeln!(
            report,
            "| {:.1}% | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | `{}` |",
            pct,
            bpk(GzipCodec::NAME),
            bpk(DeflateCodec::NAME),
            bpk(ZstdCodec::NAME),
            bpk(SparseBitmapPackedCodec::NAME),
            bpk(EliasFanoValuesCodec::NAME),
            bpk(PartitionedEliasFanoCodec::NAME),
            bpk(CanonicalHuffmanCodec::NAME),
            bpk(AdaptiveBlockCodec::NAME),
            winner
        )?;
    }
    fs::write(out_dir.join("density_sweep.csv"), &sweep_csv)?;

    // 5. Repeated latency statistics (median & p95 over K runs after warmup).
    let mut latency_csv = String::from(
        "distribution,operation,codec,iters,enc_median_us,enc_p95_us,dec_median_us,dec_p95_us\n",
    );
    writeln!(
        report,
        "\n## 3. Repeated Latency Statistics (`N = 100,000`, `K = {iters}` runs after `{WARMUP_ITERS}` warmup)\n"
    )?;
    writeln!(
        report,
        "| Distribution | Codec | Enc Median (µs) | Enc p95 (µs) | Dec Median (µs) | Dec p95 (µs) |"
    )?;
    writeln!(report, "| --- | --- | ---: | ---: | ---: | ---: |")?;

    for &kind in &[
        DistributionKind::RetailSingleUse,
        DistributionKind::MerchantBtcPaySparse,
        DistributionKind::BurstyClustered,
    ] {
        let data = generate_distribution(kind, 100_000, seed);
        let codecs_lat: [(&str, LatencyStats); 8] = [
            (GzipCodec::NAME, measure_latency(&GzipCodec, &data, iters)),
            (
                DeflateCodec::NAME,
                measure_latency(&DeflateCodec, &data, iters),
            ),
            (ZstdCodec::NAME, measure_latency(&ZstdCodec, &data, iters)),
            (
                SparseBitmapPackedCodec::NAME,
                measure_latency(&SparseBitmapPackedCodec, &data, iters),
            ),
            (
                EliasFanoValuesCodec::NAME,
                measure_latency(&EliasFanoValuesCodec, &data, iters),
            ),
            (
                PartitionedEliasFanoCodec::NAME,
                measure_latency(&PartitionedEliasFanoCodec::default(), &data, iters),
            ),
            (
                CanonicalHuffmanCodec::NAME,
                measure_latency(&CanonicalHuffmanCodec, &data, iters),
            ),
            (
                AdaptiveBlockCodec::NAME,
                measure_latency(&AdaptiveBlockCodec::default(), &data, iters),
            ),
        ];
        for (name, st) in codecs_lat {
            writeln!(
                latency_csv,
                "{},full_array,{},{},{:.2},{:.2},{:.2},{:.2}",
                kind.label(),
                name,
                iters,
                st.enc_median_us,
                st.enc_p95_us,
                st.dec_median_us,
                st.dec_p95_us
            )?;
            writeln!(
                report,
                "| `{}` | `{}` | {:.1} | {:.1} | {:.1} | {:.1} |",
                kind.label(),
                name,
                st.enc_median_us,
                st.enc_p95_us,
                st.dec_median_us,
                st.dec_p95_us
            )?;
        }

        // IndexedAdaptiveStore: warmup + immutable read timing + fresh-clone single-block update.
        let framed = AdaptiveBlockCodec::default().encode(&data)?.framed;
        let base_store = IndexedAdaptiveStore::from_framed_bytes(&framed)?;
        for w in 0..WARMUP_ITERS {
            let pos = ((w + 1) * 3_989) % 100_000;
            let v = base_store.get_counter(pos)?;
            let mut tmp = base_store.clone();
            tmp.set_counter(pos, v.saturating_add(1))?;
            std::hint::black_box(&tmp);
        }

        let mut read_ns = Vec::with_capacity(iters);
        let mut upd_ns = Vec::with_capacity(iters);
        for i in 0..iters {
            let pos = ((i + 1) * 3_989) % 100_000;
            let t0 = Instant::now();
            let v = base_store.get_counter(pos)?;
            read_ns.push(t0.elapsed().as_nanos());
            std::hint::black_box(v);

            // Clone outside timer so each iteration measures an identical clean block transition.
            let mut fresh = base_store.clone();
            let next_v = if v == 0xff { 0xfe } else { v + 1 };
            let t1 = Instant::now();
            fresh.set_counter(pos, next_v)?;
            upd_ns.push(t1.elapsed().as_nanos());
            std::hint::black_box(&fresh);
        }
        let read_med = percentile_us(&mut read_ns, 0.50);
        let read_p95 = percentile_us(&mut read_ns, 0.95);
        let upd_med = percentile_us(&mut upd_ns, 0.50);
        let upd_p95 = percentile_us(&mut upd_ns, 0.95);
        writeln!(
            latency_csv,
            "{},indexed_single_key,indexed-adaptive,{},{:.2},{:.2},{:.2},{:.2}",
            kind.label(),
            iters,
            upd_med,
            upd_p95,
            read_med,
            read_p95
        )?;
        writeln!(
            report,
            "| `{}` | `indexed-adaptive (1-key upd / read)` | {:.1} | {:.1} | {:.1} | {:.1} |",
            kind.label(),
            upd_med,
            upd_p95,
            read_med,
            read_p95
        )?;
    }
    fs::write(out_dir.join("latency.csv"), &latency_csv)?;

    // 6. Merkle Offloading: realistic UXMSS counters under both HD sequential-prefix & scattered
    //    active layouts, explicitly separating proof-only vs total host -> signer wire bytes.
    let mut off_csv = String::from(
        "spatial_layout,active_keys,proof_only_naive_b,proof_only_compact_b,proof_reduction_pct,leaf_raw_b,leaf_compressed_b,host_to_signer_naive_total_b,host_to_signer_compact_raw_leaf_b,host_to_signer_compact_compressed_leaf_b,total_reduction_raw_leaf_pct,total_reduction_compressed_leaf_pct,signer_to_host_ack_b\n",
    );
    writeln!(
        report,
        "\n## 4. Merkle Offloading Wire Breakdown (`block_size = 256`, capacity = `65,536` keys / `256` blocks)\n"
    )?;
    writeln!(
        report,
        "Active keys carry realistic non-zero UXMSS-254 counters (`85% -> 1, 11% -> 2, 3.5% -> 3..=6, 0.5% -> 0xff`). Separates **proof-only bytes** from **total host → signer bytes** (`6 B` header + leaf + proof; signer ACK = `33 B`) under both sequential HD prefix and scattered-uniform layouts:\n"
    )?;
    writeln!(
        report,
        "| Layout | Active Keys | Proof Naive B | Proof `Z[h]` B | Proof Save | Leaf Raw B | Leaf Comp B | Total Naive B | Total `Z[h]` (Raw Leaf) | Total `Z[h]` (Comp Leaf) | Total Save (Comp) |"
    )?;
    writeln!(
        report,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )?;

    // Pre-generate realistic non-zero counter values (100% density sweep -> all active values).
    let realistic_vals = generate_density_sweep(65_536, 10_000, seed ^ 0x55AA);
    for layout in ["hd-sequential-prefix", "scattered-uniform"] {
        for active in [1usize, 16, 256, 2_048, 16_384, 65_536] {
            let mut tree = OffloadedStateTree::new(256, 256)?;
            let mut prove_idx = 0usize;
            if layout == "hd-sequential-prefix" {
                for (i, &v) in realistic_vals.iter().take(active).enumerate() {
                    tree.set_counter(i, Uxmss254Counter::new(v))?;
                }
                prove_idx = 0;
            } else {
                // Deterministic stride scattering `active` keys uniformly across 65,536 positions.
                let stride = (65_536 / active).max(1);
                for (k, &v) in realistic_vals.iter().take(active).enumerate() {
                    let idx = (k * stride + 17) % 65_536;
                    if k == 0 {
                        prove_idx = idx;
                    }
                    // Ignore rare stride collision if active == 65536 (covered exactly by k).
                    let target = if active == 65_536 { k } else { idx };
                    let _ = tree.set_counter(target, Uxmss254Counter::new(v));
                }
            }
            let wb = tree.wire_breakdown_for_key(prove_idx)?;
            let proof_save = 100.0
                * (1.0 - (wb.proof_only_compact_bytes as f64) / (wb.proof_only_naive_bytes as f64));
            let total_save_raw = 100.0
                * (1.0
                    - (wb.host_to_signer_compact_raw_leaf_bytes as f64)
                        / (wb.host_to_signer_naive_total_bytes as f64));
            let total_save_comp = 100.0
                * (1.0
                    - (wb.host_to_signer_compact_compressed_leaf_bytes as f64)
                        / (wb.host_to_signer_naive_total_bytes as f64));
            writeln!(
                off_csv,
                "{},{},{},{},{:.2},{},{},{},{},{},{:.2},{:.2},{}",
                layout,
                active,
                wb.proof_only_naive_bytes,
                wb.proof_only_compact_bytes,
                proof_save,
                wb.leaf_raw_bytes,
                wb.leaf_compressed_bytes,
                wb.host_to_signer_naive_total_bytes,
                wb.host_to_signer_compact_raw_leaf_bytes,
                wb.host_to_signer_compact_compressed_leaf_bytes,
                total_save_raw,
                total_save_comp,
                wb.signer_to_host_ack_bytes
            )?;
            writeln!(
                report,
                "| `{}` | {} | {} | {} | {:.1}% | {} | {} | {} | {} | {} | {:.1}% |",
                layout,
                active,
                wb.proof_only_naive_bytes,
                wb.proof_only_compact_bytes,
                proof_save,
                wb.leaf_raw_bytes,
                wb.leaf_compressed_bytes,
                wb.host_to_signer_naive_total_bytes,
                wb.host_to_signer_compact_raw_leaf_bytes,
                wb.host_to_signer_compact_compressed_leaf_bytes,
                total_save_comp
            )?;
        }
    }
    fs::write(out_dir.join("offloading.csv"), &off_csv)?;
    fs::write(out_dir.join("report.md"), &report)?;

    println!(
        "Track A reproducible benchmark artifacts written to `{}`:",
        out_dir.display()
    );
    for f in [
        "manifest.json",
        "hand_fixture.md",
        "sizes.csv",
        "density_sweep.csv",
        "latency.csv",
        "offloading.csv",
        "report.md",
    ] {
        let p = out_dir.join(f);
        println!("  - {} ({} bytes)", p.display(), fs::metadata(&p)?.len());
    }
    Ok(())
}
