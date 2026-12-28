//! CLI ETL runner: parses streamed Bitcoin Core / `shrincsnet` `getblock <hash> 3` JSON from a
//! file path (or stdin via `-`), writes four Snappy Apache Parquet tables (`blocks.parquet`,
//! `txs.parquet`, `inputs.parquet`, `outputs.parquet`) into a local output directory, and prints
//! an on-chain PQ privacy audit summary.
//!
//! Usage:
//! `cargo run --release -p pqc-privacy-eval --example etl_blocks_to_parquet -- <input.json|-> <out_dir>`

use std::env;
use std::fs::File;
use std::io::{self, BufReader};
use std::path::PathBuf;

use pqc_privacy_eval::{audit_parsed_chain, export_chain_to_parquet, parse_rpc_block_stream};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let input = args.next().unwrap_or_else(|| "-".to_string());
    let out_dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "data/parquet-etl".to_string()),
    );

    let chain = if input == "-" {
        let stdin = io::stdin();
        parse_rpc_block_stream(BufReader::new(stdin.lock()))?
    } else {
        let f = File::open(&input)?;
        parse_rpc_block_stream(BufReader::new(f))?
    };

    let paths = export_chain_to_parquet(&chain, &out_dir)?;
    let audit = audit_parsed_chain(&chain);

    println!("## BlockSci-style Parquet ETL Complete");
    println!(
        "- Blocks: {} | Txs: {} (non-coinbase: {})",
        audit.block_count, audit.total_txs, audit.non_coinbase_txs
    );
    println!(
        "- Inputs: {} | Outputs: {}",
        chain.inputs.len(),
        chain.outputs.len()
    );
    println!(
        "- Non-coinbase outputs by script: {:?}",
        audit.output_counts_by_script
    );
    println!(
        "- Decoded P2MR spends by WaystoneKeyType: {:?}",
        audit.p2mr_spends_by_key_type
    );
    println!(
        "- Privacy audit flags: reused_p2mr_spks={}, shared_sibling_inputs={}, reused_shrincs_pks={}, cross_leaf_reused_p521_pks={}, blinded_p2mr_spends={}, stateless_shrincs={}, recovery_sweeps={}",
        audit.reused_p2mr_spks,
        audit.shared_sibling_hash_inputs,
        audit.reused_shrincs_pubkeys,
        audit.cross_leaf_reused_p521_pubkeys,
        audit.blinded_p2mr_spends,
        audit.stateless_shrincs_spends,
        audit.recovery_sweep_candidates
    );
    for (label, p) in [
        ("blocks", &paths.blocks),
        ("txs", &paths.txs),
        ("inputs", &paths.inputs),
        ("outputs", &paths.outputs),
    ] {
        let bytes = std::fs::metadata(p)?.len();
        println!("  - {label}: {} ({bytes} bytes)", p.display());
    }
    Ok(())
}
