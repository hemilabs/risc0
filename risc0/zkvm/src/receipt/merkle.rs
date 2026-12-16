// Copyright 2024 RISC Zero, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Minimal Merkle tree implementation used in the recursion system for
//! committing to a group of control IDs.

use alloc::vec::Vec;

use anyhow::{ensure, Result};
use borsh::{BorshDeserialize, BorshSerialize};
use risc0_core::field::baby_bear::BabyBear;
use risc0_zkp::core::{digest::Digest, hash::HashFn};
use serde::{Deserialize, Serialize};

/// Depth of the Merkle tree to use for encoding the set of allowed control IDs.
// NOTE: Changing this constant must be coordinated with the circuit. In order
// to avoid needing to change the circuit later, this is set to 8 which allows
// for enough control IDs to be encoded that we are unlikely to need more.
pub const ALLOWED_CODE_MERKLE_DEPTH: usize = 8;

/// Merkle tree implementation used in the recursion system to commit to a set
/// of recursion programs, and to verify the inclusion of a given program in the
/// set.
#[non_exhaustive]
pub struct MerkleGroup {
    /// Depth of the Merkle tree.
    pub depth: u32,

    /// Ordered list of Merkle tree leaves, as Digests. It is expected that
    /// these will be the control IDs for the committed set of recursion
    /// programs.
    pub leaves: Vec<Digest>,
}

/// An inclusion proof for the [MerkleGroup]. Used to verify inclusion of a
/// given recursion program in the committed set.
#[non_exhaustive]
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, BorshSerialize, BorshDeserialize)]
pub struct MerkleProof {
    /// Index of the leaf for which inclusion is being proven.
    pub index: u32,

    /// Sibling digests on the path from the root to the leaf.
    /// Does not include the root of the leaf.
    pub digests: Vec<Digest>,
}

impl MerkleGroup {
    /// Create a new [MerkleGroup] from the given leaves.
    /// Will fail if too many leaves are given for the default depth.
    pub fn new(leaves: Vec<Digest>) -> Result<Self> {
        let max_len = 1 << ALLOWED_CODE_MERKLE_DEPTH;
        ensure!(
            leaves.len() < max_len,
            "a maximum of {max_len} leaves can be added to a MerkleGroup"
        );
        Ok(Self {
            depth: ALLOWED_CODE_MERKLE_DEPTH as u32,
            leaves,
        })
    }

    /// Calculate the root of the [MerkleGroup].
    pub fn calc_root(&self, hashfn: &dyn HashFn<BabyBear>) -> Digest {
        self.calc_range_root(0, 1 << self.depth, hashfn)
    }

    fn leaf_or_empty(&self, index: u32) -> &Digest {
        self.leaves.get(index as usize).unwrap_or(&Digest::ZERO)
    }

    fn calc_range_root(&self, start: u32, end: u32, hashfn: &dyn HashFn<BabyBear>) -> Digest {
        assert!(start < end);
        let res = if start + 1 == end {
            *self.leaf_or_empty(start)
        } else {
            let mid = (start + end) / 2;
            assert_eq!(mid - start, end - mid);

            let left = self.calc_range_root(start, mid, hashfn);
            let right = self.calc_range_root(mid, end, hashfn);
            *hashfn.hash_pair(&left, &right)
        };
        res
    }

    /// Calculate and return a [MerkleProof] for the given leaf.
    /// Will return an error if the given leaf is not in the tree.
    #[cfg(feature = "prove")]
    pub fn get_proof(
        &self,
        control_id: &Digest,
        hashfn: &dyn HashFn<BabyBear>,
    ) -> Result<MerkleProof> {
        let Some(index) = self.leaves.iter().position(|elem| elem == control_id) else {
            anyhow::bail!("Unable to find {control_id:?} in merkle group");
        };
        Ok(self.get_proof_by_index(index as u32, hashfn))
    }

    /// Calculate and return a [MerkleProof] for the given leaf.
    /// Will panic if the given index is out of the range of leaves.
    pub fn get_proof_by_index(&self, index: u32, hashfn: &dyn HashFn<BabyBear>) -> MerkleProof {
        let mut digests: Vec<Digest> = Vec::with_capacity(self.depth as usize);

        let mut cur: Digest = self.leaves[index as usize];
        let mut cur_index = index;
        for i in 0..self.depth {
            let sibling_start = (cur_index ^ 1) << i;
            let sibling_end = sibling_start + (1 << i);
            let sibling = self.calc_range_root(sibling_start, sibling_end, hashfn);
            cur = if cur_index & 1 == 0 {
                *hashfn.hash_pair(&cur, &sibling)
            } else {
                *hashfn.hash_pair(&sibling, &cur)
            };
            digests.push(sibling);
            cur_index >>= 1;
        }

        MerkleProof { digests, index }
    }
}

impl MerkleProof {
    /// Verify the Merkle inclusion proof against the given leaf and root. Returns an error,
    /// without hashing, when the leaf or a sibling is not a valid digest for `hashfn`
    /// ([MerkleProof::checked_root]).
    pub fn verify(
        &self,
        leaf: &Digest,
        root: &Digest,
        hashfn: &dyn HashFn<BabyBear>,
    ) -> Result<()> {
        // The tree of allowed control IDs has a fixed depth. Without this check, a shorter proof
        // could present an internal node of the tree as if it were a leaf, and a longer one a
        // value hashing up to a leaf.
        ensure!(
            self.digests.len() == ALLOWED_CODE_MERKLE_DEPTH,
            "merkle proof has {} digests, expected {ALLOWED_CODE_MERKLE_DEPTH}",
            self.digests.len()
        );
        ensure!(
            self.checked_root(leaf, hashfn)? == *root,
            "merkle proof verify failed"
        );
        Ok(())
    }

    /// [MerkleProof::root] of a proof that may come from outside: an error, instead of a panic,
    /// when the leaf or a sibling is not a valid digest for `hashfn`
    /// ([HashFn::is_digest_valid]; Poseidon2 needs every word below the field's modulus).
    pub fn checked_root(&self, leaf: &Digest, hashfn: &dyn HashFn<BabyBear>) -> Result<Digest> {
        ensure!(
            hashfn.is_digest_valid(leaf),
            "merkle proof leaf is not a valid digest for the hash function"
        );
        for (i, sibling) in self.digests.iter().enumerate() {
            ensure!(
                hashfn.is_digest_valid(sibling),
                "merkle proof sibling {i} is not a valid digest for the hash function"
            );
        }
        Ok(self.root(leaf, hashfn))
    }

    /// Calculate the root of this branch by iteratively hashing, starting from the leaf.
    ///
    /// # Panics
    ///
    /// When the leaf or a sibling is not a valid digest for `hashfn` (Poseidon2 and Poseidon over
    /// BN254 assert it); [MerkleProof::checked_root] returns an error instead.
    pub fn root(&self, leaf: &Digest, hashfn: &dyn HashFn<BabyBear>) -> Digest {
        let mut cur = *leaf;
        let mut cur_index = self.index;
        for sibling in &self.digests {
            cur = if cur_index & 1 == 0 {
                *hashfn.hash_pair(&cur, sibling)
            } else {
                *hashfn.hash_pair(sibling, &cur)
            };
            cur_index >>= 1;
        }
        cur
    }
}

#[cfg(test)]
#[cfg(feature = "prove")]
mod tests {
    use risc0_zkp::core::hash::poseidon2::Poseidon2HashSuite;

    use super::*;

    fn shared_levels(a: &MerkleProof, b: &MerkleProof) -> usize {
        a.digests
            .iter()
            .rev()
            .zip(b.digests.iter().rev())
            .position(|(a_elem, b_elem)| a_elem != b_elem)
            .unwrap_or(std::cmp::min(a.digests.len(), b.digests.len()))
    }

    #[test]
    fn basics() {
        let digest1 = Digest::new([1, 2, 3, 4, 5, 6, 7, 8]);
        let digest2 = Digest::new([9, 10, 11, 12, 13, 14, 15, 16]);
        let digest3 = Digest::new([17, 18, 19, 20, 21, 22, 23, 24]);

        let suite = Poseidon2HashSuite::new_suite();
        let hashfn = suite.hashfn.as_ref();

        let grp = MerkleGroup::new(Vec::from([digest1, digest2, digest3])).unwrap();
        let root = grp.calc_root(hashfn);
        tracing::trace!("Root: {root:?}");
        let proof1 = grp.get_proof_by_index(0, hashfn);
        tracing::trace!("Proof1: {proof1:?}");
        let proof2 = grp.get_proof_by_index(1, hashfn);
        tracing::trace!("Proof2: {proof2:?}");
        let proof3 = grp.get_proof_by_index(2, hashfn);
        tracing::trace!("Proof3: {proof3:?}");

        proof1.verify(&digest1, &root, hashfn).unwrap();
        proof2.verify(&digest2, &root, hashfn).unwrap();
        proof3.verify(&digest3, &root, hashfn).unwrap();
        proof1.verify(&digest2, &root, hashfn).unwrap_err();

        // Digest1 and digest2 should share all but one level of proof, whereas proof2 and
        // proof3 should share one less than that.
        assert_eq!(
            shared_levels(&proof1, &proof2),
            ALLOWED_CODE_MERKLE_DEPTH - 1
        );
        assert_eq!(
            shared_levels(&proof2, &proof3),
            ALLOWED_CODE_MERKLE_DEPTH - 2
        );
        assert_eq!(
            shared_levels(&proof1, &proof3),
            ALLOWED_CODE_MERKLE_DEPTH - 2
        );
    }

    #[test]
    fn wrong_depth_fails() {
        let digest1 = Digest::new([1, 2, 3, 4, 5, 6, 7, 8]);
        let digest2 = Digest::new([9, 10, 11, 12, 13, 14, 15, 16]);

        let suite = Poseidon2HashSuite::new_suite();
        let hashfn = suite.hashfn.as_ref();

        let grp = MerkleGroup::new(Vec::from([digest1, digest2])).unwrap();
        let root = grp.calc_root(hashfn);
        let proof = grp.get_proof_by_index(0, hashfn);
        proof.verify(&digest1, &root, hashfn).unwrap();

        // The parent of the two leaves is an internal node, which hashes up to the root with
        // the proof for a leaf minus its first sibling. It must not be accepted as a leaf.
        let parent = *hashfn.hash_pair(&digest1, &digest2);
        let short = MerkleProof {
            index: 0,
            digests: proof.digests[1..].to_vec(),
        };
        assert_eq!(short.root(&parent, hashfn), root);
        short.verify(&parent, &root, hashfn).unwrap_err();

        // Likewise for a tree that is one level deeper than the allowed depth.
        let deep = MerkleGroup {
            depth: ALLOWED_CODE_MERKLE_DEPTH as u32 + 1,
            leaves: Vec::from([digest1, digest2]),
        };
        let deep_root = deep.calc_root(hashfn);
        let long = deep.get_proof_by_index(0, hashfn);
        assert_eq!(long.root(&digest1, hashfn), deep_root);
        long.verify(&digest1, &deep_root, hashfn).unwrap_err();
    }

    /// A leaf or sibling that is not a valid digest for the hash function (a Poseidon2 word at
    /// or above P) is an error, not a panic, in `verify` and `checked_root`.
    #[test]
    fn digests_outside_the_hash_domain_are_errors() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let suite = Poseidon2HashSuite::new_suite();
        let hashfn = suite.hashfn.as_ref();
        let leaves: Vec<Digest> = (0..5u32)
            .map(|i| Digest::new([i + 1, 2, 3, 4, 5, 6, 7, 8]))
            .collect();
        // At the real depth: verify takes only proofs of ALLOWED_CODE_MERKLE_DEPTH digests.
        let grp = MerkleGroup::new(leaves.clone()).unwrap();
        let root = grp.calc_root(hashfn);
        let proof = grp.get_proof_by_index(1, hashfn);
        proof.verify(&leaves[1], &root, hashfn).unwrap();
        assert_eq!(proof.checked_root(&leaves[1], hashfn).unwrap(), root);

        let p = risc0_core::field::baby_bear::P;
        for word in [p, p + 1, 0x8000_0000, u32::MAX] {
            for k in 0..proof.digests.len() {
                let mut bad = proof.clone();
                bad.digests[k].as_mut_words()[0] = word;
                let res = catch_unwind(AssertUnwindSafe(|| bad.verify(&leaves[1], &root, hashfn)));
                assert!(matches!(res, Ok(Err(_))), "sibling {k} word {word:#x}");
                assert!(bad.checked_root(&leaves[1], hashfn).is_err());
            }
            let mut leaf = leaves[1];
            leaf.as_mut_words()[7] = word;
            let res = catch_unwind(AssertUnwindSafe(|| proof.verify(&leaf, &root, hashfn)));
            assert!(matches!(res, Ok(Err(_))), "leaf word {word:#x}");
        }
        // A reduced but wrong sibling is still an ordinary mismatch.
        let mut wrong = proof.clone();
        wrong.digests[0].as_mut_words()[0] = p - 1;
        assert!(wrong.verify(&leaves[1], &root, hashfn).is_err());
    }
}
