# pqc-research

Rust workspace for wallet-layer post-quantum Bitcoin experiments around P2MR (BIP-360), SHRINCS (BIP-363), and P-521 (`secp521r1`). Cryptographic primitives come from existing crates (`p521`, `chacha20poly1305`, `sha2`); nothing here implements custom curve or hash-signature math.

The main runnable pieces are two offline benchmarks:

- **`crates/pqc-state-codec`**: lossless compression and Merkle state offloading for 1-byte UXMSS-254 counters (`SHRINCS/shrincs-bip` `docs/state.md`).
- **`crates/pqc-privacy-eval`**: blind-observer evaluation of `mit-dci/P2MR-Wallet-Proposals` PR #4 migration aggregation (BIP-68 `nSequence` vs. `nLocktime`), second-spend cohort leakage across spend horizons, a streaming Bitcoin Core v2 `dumptxoutset` reader, and a `getblock <hash> 3` to Snappy Parquet ETL.

## Running

Requires Rust 1.85+. Everything runs locally with no Bitcoin node or network access (only the initial `cargo` fetch pulls crates):

```bash
cargo test --workspace
```

### SHRINCS UXMSS-254 state compression & offloading

```bash
cargo run --release -p pqc-state-codec --example reproduce_track_a -- --out results/track-a
```

Writes `manifest.json`, `hand_fixture.md`, `sizes.csv`, `density_sweep.csv`, `latency.csv`, `offloading.csv`, and `report.md`.

### PQ migration privacy & UTXO snapshot reader

```bash
cargo run --release -p pqc-privacy-eval --example reproduce_track_b -- --out results/track-b
```

Writes `manifest.json`, `hand_fixtures.md`, `clock_migration.csv`, `second_spend_grid.csv`, and `report.md`.

To bin a real mainnet Bitcoin Core v2 `dumptxoutset` / AssumeUTXO file by `(age_bucket, script_kind)` (separating UTXO count from BTC balance, O(1) memory, no IBD):

```bash
cargo run --release -p pqc-privacy-eval --example reproduce_track_b -- \
    --out results/track-b --utxo-snapshot /path/to/utxo.dat
```

Parquet ETL and readback CLIs for regtest/signet `getblock <hash> 3` JSON streams:

```bash
cargo run --release -p pqc-privacy-eval --example etl_blocks_to_parquet -- <blocks.jsonl|-> <out_dir>
cargo run --release -p pqc-privacy-eval --example analyze_parquet -- <parquet_dir>
```

## Workspace layout

- `crates/pqc-state-codec`: UXMSS-254 codecs (raw, gzip, raw deflate, zstd, bitmap, Elias-Fano, partitioned Elias-Fano, canonical Huffman, block-adaptive, `IndexedAdaptiveStore`), Merkle offloading with `Z[h]` zero-subtree pointers, AEAD envelopes.
- `crates/pqc-privacy-eval`: blind clustering heuristics (`ObservableLedger` has no wallet IDs), exact BIP-68 / `nLocktime` clock simulation, 100%-population second-spend grid, `dumptxoutset` v2 reader, Parquet ETL.
- `crates/pqc-kdf`: HKDF-SHA512 and KMACXOF256 wrappers.
- `crates/pqc-schemes`: P-521 (67B SEC1) and hardened-only SHRINCS traits.
- `crates/pqc-mskd`: multi-scheme key derivation (`mit-dci` PR #2) and seed-restore recovery sub-accounts (`Delving #3666`).
- `crates/pqc-p2mr`: P2MR script builders, leaf blinding (`<16B nonce> OP_DROP`), spend weight estimates.
- `crates/pqc-state`: atomic monotonic counter store with rollback checks.
- `crates/pqc-psbt`: generic algorithm PSBT fields (`mit-dci` PR #6) with commitment checks before counter reservation.
- `crates/pqc-bdk`: `bdk_chain` indexer wiring for P2MR outputs and recovery sub-account rescanning.

## Notes

Synthetic counter distributions, UTXO age splits, and wallet adoption weights are tagged as `sensitivity_hypothesis` in each run's `manifest.json` so they are not confused with consensus constants or mainnet measurements.

Dual-licensed under MIT or Apache-2.0.
