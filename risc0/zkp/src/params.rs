// Copyright 2026 RISC Zero, Inc.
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

//! The parameters of each STARK proof-system generation, keyed by its [ProtocolInfo].
//!
//! A prover and a verifier take every parameter from the [StarkParams] of the protocol info they
//! were given (a verifier: from its context, never from the receipt), and seed the transcript
//! with that info string.

use alloc::vec::Vec;

use crate::{
    adapter::{ProtocolInfo, K1_PROOF_SYSTEM_INFO, PROOF_SYSTEM_INFO},
    FRI_FOLD, FRI_MIN_DEGREE, INV_RATE, QUERIES, QUOTIENT_SPLIT,
};

/// The protocol parameters of one proof-system generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StarkParams {
    /// The info string that seeds the transcript and names this generation.
    pub info: ProtocolInfo,
    /// Inverse Reed-Solomon rate of every committed LDE (trace groups, check group, FRI
    /// rounds): 4, 8 or 16. The constraint quotient stays split in [QUOTIENT_SPLIT] parts.
    pub lde_inv_rate: usize,
    /// FRI queries.
    pub queries: usize,
    /// Proof-of-work bits after the final FRI coefficients' commit, before the query positions
    /// (0: none, no nonce in the seal).
    pub query_pow_bits: u32,
    /// Proof-of-work bits at site A: after the check root's commit, before the DEEP point `z`.
    pub site_a_pow_bits: u32,
    /// Proof-of-work bits at site B: after the commit of the DEEP evaluations (`hash_u`), before
    /// the DEEP batching mix.
    pub site_b_pow_bits: u32,
    /// FRI folding arities by round; rounds past the end repeat the last entry.
    pub fri_arities: &'static [usize],
    /// FRI folds while the degree is above this.
    pub fri_stop_degree: usize,
}

impl StarkParams {
    /// `RISC0_STARK:v1__`, every receipt kind but the Keccak identity stage: rate 1/4, 50
    /// queries, no proof of work, fold 16 down to degree 256.
    pub const V1: Self = Self {
        info: PROOF_SYSTEM_INFO,
        lde_inv_rate: INV_RATE,
        queries: QUERIES,
        query_pow_bits: 0,
        site_a_pow_bits: 0,
        site_b_pow_bits: 0,
        fri_arities: &[FRI_FOLD],
        fri_stop_degree: FRI_MIN_DEGREE,
    };

    /// `RISC0_STARK:k1__`, the Keccak identity stage (`identity.zkr` at po2 17 under
    /// `"keccak-256"`): rate 1/16, 17 queries, a 32-bit query proof of work, 8-bit proofs of
    /// work at sites A and B, FRI arities 16, 16, 8 down to degree 64.
    pub const K1: Self = Self {
        info: K1_PROOF_SYSTEM_INFO,
        lde_inv_rate: 16,
        queries: 17,
        query_pow_bits: 32,
        site_a_pow_bits: 8,
        site_b_pow_bits: 8,
        fri_arities: &[16, 16, 8],
        fri_stop_degree: 64,
    };

    /// The parameters of `info`, if it names a known generation.
    pub fn for_info(info: &ProtocolInfo) -> Option<&'static Self> {
        [&Self::V1, &Self::K1].into_iter().find(|p| p.info == *info)
    }

    /// The FRI arity of round `round`.
    pub fn fri_arity(&self, round: usize) -> usize {
        self.fri_arities[round.min(self.fri_arities.len() - 1)]
    }

    /// The arity of every FRI round for a polynomial of `degree` coefficients (a power of two),
    /// in order; the final polynomial has `degree / product` coefficients.
    pub fn fri_round_arities(&self, mut degree: usize) -> Vec<usize> {
        let mut out = Vec::new();
        while degree > self.fri_stop_degree {
            let arity = self.fri_arity(out.len());
            assert!(
                degree.is_multiple_of(arity),
                "FRI arity {arity} does not divide degree {degree}"
            );
            out.push(arity);
            degree /= arity;
        }
        out
    }

    /// Whether every parameter is in the range the prover and verifier implement.
    pub fn is_supported(&self) -> bool {
        matches!(self.lde_inv_rate, 4 | 8 | 16)
            && self.lde_inv_rate.is_multiple_of(QUOTIENT_SPLIT)
            && self.queries > 0
            && self.query_pow_bits <= 64
            && self.site_a_pow_bits <= 64
            && self.site_b_pow_bits <= 64
            && !self.fri_arities.is_empty()
            && self
                .fri_arities
                .iter()
                .all(|a| a.is_power_of_two() && (2..=16).contains(a))
            && self.fri_stop_degree.is_power_of_two()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v1_is_the_default_protocol() {
        let v1 = StarkParams::V1;
        assert_eq!(v1.info, PROOF_SYSTEM_INFO);
        assert_eq!((v1.lde_inv_rate, v1.queries, v1.query_pow_bits), (4, 50, 0));
        assert_eq!((v1.site_a_pow_bits, v1.site_b_pow_bits), (0, 0));
        assert_eq!(
            (v1.fri_arity(0), v1.fri_arity(9), v1.fri_stop_degree),
            (16, 16, 256)
        );
        // As the fixed-fold loop: po2 18 folds three times to degree 64.
        assert_eq!(v1.fri_round_arities(1 << 18), [16, 16, 16]);
        assert_eq!(v1.fri_round_arities(1 << 16), [16, 16]);
        assert!(v1.is_supported());
    }

    #[test]
    fn k1_parameters() {
        let k1 = StarkParams::K1;
        assert_eq!(&k1.info.0, b"RISC0_STARK:k1__");
        assert_eq!((k1.lde_inv_rate, k1.queries), (16, 17));
        assert_eq!(
            (k1.query_pow_bits, k1.site_a_pow_bits, k1.site_b_pow_bits),
            (32, 8, 8)
        );
        // po2 17: 2^17 -> 2^13 -> 2^9 -> 2^6 = 64 coefficients.
        assert_eq!(k1.fri_round_arities(1 << 17), [16, 16, 8]);
        assert!(k1.is_supported());
        assert_eq!(
            StarkParams::for_info(&K1_PROOF_SYSTEM_INFO),
            Some(&StarkParams::K1)
        );
        assert_eq!(
            StarkParams::for_info(&PROOF_SYSTEM_INFO),
            Some(&StarkParams::V1)
        );
        assert_eq!(
            StarkParams::for_info(&ProtocolInfo(*b"RISC0_STARK:k2__")),
            None
        );
    }
}
