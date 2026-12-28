//! BlockSci-style CLI analyzer reading local Parquet tables (`blocks.parquet`, `txs.parquet`,
//! `inputs.parquet`, `outputs.parquet`) and printing clustering, Waystone cohort entropy, and
//! immediate + 2-hop change-detection metrics.
//!
//! Usage:
//! `cargo run --release -q -p pqc-privacy-eval --example analyze_parquet -- <parquet_dir>`

use std::env;
use std::path::PathBuf;

use pqc_privacy_eval::{analyze_parquet_chain, load_chain_from_parquet};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        env::args()
            .nth(1)
            .unwrap_or_else(|| "data/regtest-pqc".to_string()),
    );
    let chain = load_chain_from_parquet(&dir)?;
    let r = analyze_parquet_chain(&chain);

    println!("## BlockSci Parquet Analysis: `{}`", dir.display());
    println!(
        "- Chain: {} blocks | {} txs ({} non-coinbase) | {} non-coinbase inputs",
        r.audit.block_count, r.audit.total_txs, r.audit.non_coinbase_txs, r.non_coinbase_inputs
    );
    println!(
        "- Clustering: H1-CIOH clusters = {} | H1+H2+H3 PQ clusters = {} | largest cluster = {} inputs",
        r.cioh_clusters, r.combined_pq_clusters, r.largest_cluster_inputs
    );
    println!(
        "- Waystone (#3789) H6: key_types = {:?} | H(key) = {:.3} bits | H(key,depth) = {:.3} bits",
        r.audit.p2mr_spends_by_key_type,
        r.waystone_key_entropy_bits,
        r.waystone_key_depth_entropy_bits
    );
    println!(
        "- PQ Audit (H2/H3/H5/H7): reused_p2mr_spks={} | shared_sibling_inputs={} | reused_shrincs_pks={} | cross_leaf_p521_reuse={} | blinded_spends={} | stateless={} | recovery_sweeps={}",
        r.audit.reused_p2mr_spks,
        r.audit.shared_sibling_hash_inputs,
        r.audit.reused_shrincs_pubkeys,
        r.audit.cross_leaf_reused_p521_pubkeys,
        r.audit.blinded_p2mr_spends,
        r.audit.stateless_shrincs_spends,
        r.audit.recovery_sweep_candidates
    );
    println!(
        "- Change Detection (H8): 2-output txs inspected = {} | H8a script-mismatch = {} | H8b 2-hop Waystone = {}",
        r.two_output_txs_inspected,
        r.h8a_script_mismatch_change_hits,
        r.h8b_waystone_two_hop_change_hits
    );
    Ok(())
}
