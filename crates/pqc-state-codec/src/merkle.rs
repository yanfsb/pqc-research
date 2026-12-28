//! Merkle-committed offloaded SHRINCS state tree with compact zero-subtree pointers (`Z[h]`).
//!
//! Directly implements `BIP-363 docs/state.md#offloading`:
//! - A constrained hardware wallet / Secure Element persists only the 32-byte Merkle root.
//! - An untrusted host stores fixed-size counter blocks (`block_size` keys per leaf) and submits
//!   compact inclusion proofs where all-zero subtrees are sent as 2-byte `Z[h]` pointers rather
//!   than full 32-byte digests.

use sha2::{Digest, Sha256};

use crate::codecs::{AdaptiveBlockCodec, CounterCodec};
use crate::{CounterError, Uxmss254Counter};

const LEAF_DOMAIN: &[u8] = b"SHRINCS-STATE-LEAF/v0";
const NODE_DOMAIN: &[u8] = b"SHRINCS-STATE-NODE/v0";

/// A single sibling step in an offloaded state Merkle proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProofNode {
    /// Full 32-byte sibling digest (`1 + 32 = 33` bytes on wire).
    Hash([u8; 32]),
    /// Compact pointer to the precomputed all-zero subtree at height `h` (`1 + 1 = 2` bytes on wire).
    ZeroSubtree(u8),
}

impl ProofNode {
    /// Serialized wire size in bytes (`33` for explicit hash, `2` for zero-subtree pointer).
    pub const fn wire_bytes(self) -> usize {
        match self {
            Self::Hash(_) => 33,
            Self::ZeroSubtree(_) => 2,
        }
    }
}

/// Compact Merkle inclusion proof for one counter block (`block_index`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleProof {
    /// Leaf block index in `0..num_blocks`.
    pub block_index: usize,
    /// Sibling steps from leaf (`h = 0`) up to root (`h = depth - 1`).
    pub siblings: Vec<ProofNode>,
}

impl MerkleProof {
    /// Wire size of the proof using `Z[h]` zero-subtree pointers (4B block_index + sibling nodes).
    pub fn compact_wire_bytes(&self) -> usize {
        4 + self.siblings.iter().map(|n| n.wire_bytes()).sum::<usize>()
    }

    /// Wire size of the equivalent naive proof sending full 32-byte hashes at every level.
    pub fn naive_wire_bytes(&self) -> usize {
        4 + self.siblings.len() * 33
    }
}

/// Complete host <-> constrained-signer wire accounting for one offloaded state update,
/// explicitly separating **proof-only bytes** from **total host-to-signer message bytes**
/// (key index + counter leaf packet + Merkle proof) and signer ACK bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadingWireBreakdown {
    /// Merkle proof bytes only when sending full 32-byte hashes at every level.
    pub proof_only_naive_bytes: usize,
    /// Merkle proof bytes only when replacing zero subtrees with 2-byte `Z[h]` pointers.
    pub proof_only_compact_bytes: usize,
    /// Uncompressed counter leaf block size (`block_size` bytes).
    pub leaf_raw_bytes: usize,
    /// Losslessly compressed counter leaf block size (`AdaptiveBlockCodec` on that single leaf).
    pub leaf_compressed_bytes: usize,
    /// Total host -> signer bytes: `4B key_idx + 2B leaf_len + raw leaf + naive proof`.
    pub host_to_signer_naive_total_bytes: usize,
    /// Total host -> signer bytes: `4B key_idx + 2B leaf_len + raw leaf + compact Z[h] proof`.
    pub host_to_signer_compact_raw_leaf_bytes: usize,
    /// Total host -> signer bytes: `4B key_idx + 2B leaf_len + compressed leaf + compact Z[h] proof`.
    pub host_to_signer_compact_compressed_leaf_bytes: usize,
    /// Signer -> host response (`32B updated_root + 1B status`).
    pub signer_to_host_ack_bytes: usize,
}

/// Host-side Merkle tree over fixed-size UXMSS-254 counter blocks with cached zero-subtree roots.
#[derive(Debug, Clone)]
pub struct OffloadedStateTree {
    block_size: usize,
    num_blocks: usize,
    depth: usize,
    blocks: Vec<Vec<u8>>,
    zero_hashes: Vec<[u8; 32]>,
}

impl OffloadedStateTree {
    /// Creates an all-zero offloaded state tree covering `num_blocks * block_size` keys.
    /// `num_blocks` must be a power of two (`>= 1`) and `block_size >= 1`.
    pub fn new(block_size: usize, num_blocks: usize) -> Result<Self, CounterError> {
        if block_size == 0 || num_blocks == 0 || !num_blocks.is_power_of_two() {
            return Err(CounterError::InvalidTreeConfig(format!(
                "block_size={block_size}, num_blocks={num_blocks} (must be power of two >= 1)"
            )));
        }
        let depth = num_blocks.trailing_zeros() as usize;
        let zero_hashes = precompute_zero_hashes(block_size, depth);
        let blocks = vec![vec![0u8; block_size]; num_blocks];
        Ok(Self {
            block_size,
            num_blocks,
            depth,
            blocks,
            zero_hashes,
        })
    }

    /// Initializes the tree from a flat counter array (padding the final block with zeros if needed).
    pub fn from_counters(block_size: usize, counters: &[u8]) -> Result<Self, CounterError> {
        if block_size == 0 {
            return Err(CounterError::InvalidTreeConfig("block_size == 0".into()));
        }
        let needed_blocks = counters.len().div_ceil(block_size).max(1);
        let num_blocks = needed_blocks.next_power_of_two();
        let mut tree = Self::new(block_size, num_blocks)?;
        for (i, &c) in counters.iter().enumerate() {
            tree.blocks[i / block_size][i % block_size] = c;
        }
        Ok(tree)
    }

    /// Total key capacity (`num_blocks * block_size`).
    pub const fn capacity(&self) -> usize {
        self.num_blocks * self.block_size
    }

    /// Returns the 32-byte Merkle root committed on the constrained signer / HWW.
    pub fn root(&self) -> [u8; 32] {
        self.subtree_hash(0, self.num_blocks, self.depth)
    }

    /// Returns the raw counter block containing `key_index`.
    pub fn block_for_key(&self, key_index: usize) -> Result<&[u8], CounterError> {
        if key_index >= self.capacity() {
            return Err(CounterError::IndexOutOfBounds {
                index: key_index,
                capacity: self.capacity(),
            });
        }
        Ok(&self.blocks[key_index / self.block_size])
    }

    /// Updates a single keypair's counter in host storage (enforcing strict monotonicity).
    pub fn set_counter(
        &mut self,
        key_index: usize,
        new_counter: Uxmss254Counter,
    ) -> Result<(), CounterError> {
        if key_index >= self.capacity() {
            return Err(CounterError::IndexOutOfBounds {
                index: key_index,
                capacity: self.capacity(),
            });
        }
        let cur = self.blocks[key_index / self.block_size][key_index % self.block_size];
        if new_counter.as_u8() <= cur {
            return Err(CounterError::NonMonotonicUpdate {
                old: cur,
                new: new_counter.as_u8(),
            });
        }
        self.blocks[key_index / self.block_size][key_index % self.block_size] = new_counter.as_u8();
        Ok(())
    }

    /// Generates a compact Merkle inclusion proof for the block containing `key_index`, replacing
    /// any all-zero sibling subtree with [`ProofNode::ZeroSubtree`].
    pub fn prove_key(&self, key_index: usize) -> Result<MerkleProof, CounterError> {
        if key_index >= self.capacity() {
            return Err(CounterError::IndexOutOfBounds {
                index: key_index,
                capacity: self.capacity(),
            });
        }
        let block_index = key_index / self.block_size;
        let mut siblings = Vec::with_capacity(self.depth);

        for level in 0..self.depth {
            let span = 1usize << level;
            let node_idx = block_index >> level;
            let sibling_idx = node_idx ^ 1;
            let start = sibling_idx * span;
            let sibling_hash = self.subtree_hash(start, span, level);
            if sibling_hash == self.zero_hashes[level] {
                siblings.push(ProofNode::ZeroSubtree(level as u8));
            } else {
                siblings.push(ProofNode::Hash(sibling_hash));
            }
        }
        Ok(MerkleProof {
            block_index,
            siblings,
        })
    }

    /// Computes the separated proof-only vs total host <-> signer wire byte breakdown for
    /// updating `key_index`.
    pub fn wire_breakdown_for_key(
        &self,
        key_index: usize,
    ) -> Result<OffloadingWireBreakdown, CounterError> {
        let proof = self.prove_key(key_index)?;
        let leaf = self.block_for_key(key_index)?;
        let proof_only_naive_bytes = proof.naive_wire_bytes();
        let proof_only_compact_bytes = proof.compact_wire_bytes();
        let leaf_raw_bytes = leaf.len();
        let leaf_compressed_bytes = AdaptiveBlockCodec {
            block_size: self.block_size,
        }
        .encode(leaf)?
        .framed_bytes();

        // Envelope header: 4B key_index + 2B leaf_payload_len = 6 bytes.
        let msg_header = 6usize;
        Ok(OffloadingWireBreakdown {
            proof_only_naive_bytes,
            proof_only_compact_bytes,
            leaf_raw_bytes,
            leaf_compressed_bytes,
            host_to_signer_naive_total_bytes: msg_header + leaf_raw_bytes + proof_only_naive_bytes,
            host_to_signer_compact_raw_leaf_bytes: msg_header
                + leaf_raw_bytes
                + proof_only_compact_bytes,
            host_to_signer_compact_compressed_leaf_bytes: msg_header
                + leaf_compressed_bytes
                + proof_only_compact_bytes,
            signer_to_host_ack_bytes: 33,
        })
    }

    /// **Constrained Signer / HWW verification & atomic root update:**
    ///
    /// Holds ONLY `committed_root` (32 bytes) and verifies an untrusted host's `(old_block, proof)`
    /// for `key_index`, enforces strict UXMSS-254 monotonicity (`old -> new_counter`), and returns
    /// the updated 32-byte root without ever storing the full counter array.
    pub fn signer_verify_and_update_root(
        committed_root: [u8; 32],
        block_size: usize,
        key_index: usize,
        old_block: &[u8],
        new_counter: Uxmss254Counter,
        proof: &MerkleProof,
    ) -> Result<[u8; 32], CounterError> {
        if old_block.len() != block_size {
            return Err(CounterError::InvalidProof);
        }
        let block_index = key_index / block_size;
        if proof.block_index != block_index {
            return Err(CounterError::InvalidProof);
        }
        let offset = key_index % block_size;
        let old_val = old_block[offset];
        if old_val == crate::UXMSS_254_EXHAUSTED {
            return Err(CounterError::AlreadyExhausted);
        }
        if new_counter.as_u8() <= old_val {
            return Err(CounterError::NonMonotonicUpdate {
                old: old_val,
                new: new_counter.as_u8(),
            });
        }

        let zero_hashes = precompute_zero_hashes(block_size, proof.siblings.len());
        let computed_old = eval_proof(hash_leaf(old_block), proof, &zero_hashes)?;
        if computed_old != committed_root {
            return Err(CounterError::InvalidProof);
        }

        let mut new_block = old_block.to_vec();
        new_block[offset] = new_counter.as_u8();
        eval_proof(hash_leaf(&new_block), proof, &zero_hashes)
    }

    fn subtree_hash(&self, start_block: usize, span: usize, level: usize) -> [u8; 32] {
        if span == 1 {
            let block = &self.blocks[start_block];
            if block.iter().all(|&b| b == 0) {
                return self.zero_hashes[0];
            }
            return hash_leaf(block);
        }
        let half = span / 2;
        let left = self.subtree_hash(start_block, half, level - 1);
        let right = self.subtree_hash(start_block + half, half, level - 1);
        if left == self.zero_hashes[level - 1] && right == self.zero_hashes[level - 1] {
            return self.zero_hashes[level];
        }
        hash_node(&left, &right)
    }
}

fn eval_proof(
    leaf_hash: [u8; 32],
    proof: &MerkleProof,
    zero_hashes: &[[u8; 32]],
) -> Result<[u8; 32], CounterError> {
    let mut acc = leaf_hash;
    let mut idx = proof.block_index;
    for (level, &node) in proof.siblings.iter().enumerate() {
        let sibling = match node {
            ProofNode::Hash(h) => h,
            ProofNode::ZeroSubtree(h) => {
                if h as usize != level || h as usize >= zero_hashes.len() {
                    return Err(CounterError::InvalidProof);
                }
                zero_hashes[h as usize]
            }
        };
        acc = if idx % 2 == 0 {
            hash_node(&acc, &sibling)
        } else {
            hash_node(&sibling, &acc)
        };
        idx >>= 1;
    }
    Ok(acc)
}

fn precompute_zero_hashes(block_size: usize, max_depth: usize) -> Vec<[u8; 32]> {
    let mut z = Vec::with_capacity(max_depth + 1);
    let zero_leaf = hash_leaf(&vec![0u8; block_size]);
    z.push(zero_leaf);
    for h in 1..=max_depth {
        let prev = z[h - 1];
        z.push(hash_node(&prev, &prev));
    }
    z
}

fn hash_leaf(block: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(LEAF_DOMAIN);
    h.update(block);
    h.finalize().into()
}

fn hash_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(NODE_DOMAIN);
    h.update(left);
    h.update(right);
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merkle_offloading_zero_pointers_and_signer_root_update() {
        // 64 blocks * 256 keys = 16,384 keys; only key #3 is active!
        let mut host = OffloadedStateTree::new(256, 64).expect("tree");
        let root0 = host.root();

        let proof0 = host.prove_key(3).expect("proof0");
        // All 6 sibling levels are all-zero subtrees -> huge wire savings!
        assert_eq!(proof0.siblings.len(), 6);
        assert!(proof0
            .siblings
            .iter()
            .all(|n| matches!(n, ProofNode::ZeroSubtree(_))));
        assert!(proof0.compact_wire_bytes() < proof0.naive_wire_bytes() / 10);

        // Constrained signer verifies proof against root0 and computes root1 for counter 0 -> 1.
        let old_block = host.block_for_key(3).expect("block").to_vec();
        let signer_root1 = OffloadedStateTree::signer_verify_and_update_root(
            root0,
            256,
            3,
            &old_block,
            Uxmss254Counter::new(1),
            &proof0,
        )
        .expect("signer update");

        // Host updates its block and must reach the exact same 32-byte root!
        host.set_counter(3, Uxmss254Counter::new(1))
            .expect("host update");
        assert_eq!(host.root(), signer_root1);

        // Tampered host trying to roll counter back to 0 must fail monotonicity.
        let cur_block = host.block_for_key(3).expect("block").to_vec();
        let proof1 = host.prove_key(3).expect("proof1");
        assert!(matches!(
            OffloadedStateTree::signer_verify_and_update_root(
                signer_root1,
                256,
                3,
                &cur_block,
                Uxmss254Counter::new(1),
                &proof1
            ),
            Err(CounterError::NonMonotonicUpdate { old: 1, new: 1 })
        ));

        // Wrong root fails proof verification.
        assert_eq!(
            OffloadedStateTree::signer_verify_and_update_root(
                root0,
                256,
                3,
                &cur_block,
                Uxmss254Counter::new(2),
                &proof1
            ),
            Err(CounterError::InvalidProof)
        );

        // Wire breakdown separates proof-only bytes from total host -> signer bytes.
        let wb = host.wire_breakdown_for_key(3).expect("breakdown");
        assert_eq!(wb.leaf_raw_bytes, 256);
        assert_eq!(
            wb.host_to_signer_naive_total_bytes,
            6 + wb.leaf_raw_bytes + wb.proof_only_naive_bytes
        );
        assert_eq!(
            wb.host_to_signer_compact_raw_leaf_bytes,
            6 + wb.leaf_raw_bytes + wb.proof_only_compact_bytes
        );
        assert_eq!(
            wb.host_to_signer_compact_compressed_leaf_bytes,
            6 + wb.leaf_compressed_bytes + wb.proof_only_compact_bytes
        );
        assert!(wb.leaf_compressed_bytes < wb.leaf_raw_bytes);
        assert_eq!(wb.signer_to_host_ack_bytes, 33);
    }
}
