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

use alloc::vec::Vec;

use risc0_core::{field::ExtElem, scope};
use tracing::debug;

use crate::{
    core::{digest::Digest, log2_ceil},
    hal::{Buffer, Hal},
    params::StarkParams,
    prove::{merkle::MerkleTreeProver, pow::PowGrinder, write_iop::WriteIOP},
};

struct ProveRoundInfo<H: Hal> {
    domain: usize,
    arity: usize,
    coeffs: H::Buffer<H::Elem>,
    merkle: MerkleTreeProver<H>,
}

impl<H: Hal> ProveRoundInfo<H> {
    /// Computes a round of the folding protocol. Takes in the coefficients of
    /// the current polynomial, and interacts with the IOP verifier to
    /// produce the evaluations of the polynomial, the merkle tree
    /// committing to the evaluation, and the coefficients of the folded
    /// polynomial. `arity` evaluations go in each leaf and fold into one coefficient.
    pub fn new(
        hal: &H,
        iop: &mut WriteIOP<H::Field>,
        coeffs: &H::Buffer<H::Elem>,
        arity: usize,
        params: &StarkParams,
    ) -> Self {
        debug!("Doing FRI folding");
        let ext_size = H::ExtElem::EXT_SIZE;
        // Get the number of coefficients of the polynomial over the extension field.
        let size = coeffs.size() / ext_size;
        // Get a larger domain to interpolate over.
        let domain = size * params.lde_inv_rate;
        // Allocate space in which to put the interpolated values.
        let evaluated = hal.alloc_elem("evaluated", domain * ext_size);
        // Put in the coefficients, padding out with zeros so that we are left with the
        // same polynomial represented by a larger coefficient list
        // Evaluate the NTT in-place, filling the buffer with the evaluations of the
        // polynomial.
        hal.batch_expand_into_evaluate_ntt(
            &evaluated,
            coeffs,
            ext_size,
            log2_ceil(params.lde_inv_rate),
        );
        // Compute a Merkle tree committing to the polynomial evaluations.
        let merkle = MerkleTreeProver::new(
            hal,
            &evaluated,
            domain / arity,
            arity * ext_size,
            params.queries,
        );
        // Send the merkle tree (as a commitment) to the virtual IOP verifier
        merkle.commit(iop);
        // Retrieve from the IOP verifier a random value to mix the polynomial slices.
        let fold_mix = iop.random_ext_elem();
        // Create a buffer to hold the mixture of slices.
        let out_coeffs = hal.alloc_elem("out_coeffs", size / arity * ext_size);
        // Compute the folded polynomial (the HAL reads the arity from the buffer sizes)
        hal.fri_fold(&out_coeffs, coeffs, &fold_mix);
        ProveRoundInfo {
            domain,
            arity,
            coeffs: out_coeffs,
            merkle,
        }
    }
}

/// Query openings of a set of Merkle trees: per tree (or per query), the opened rows and their
/// authentication paths.
pub type TreeOpenings<E> = Vec<Vec<(Vec<E>, Vec<Digest>)>>;

/// The FRI protocol for `coeffs` under `params` (rate, queries, arities, stop degree and the
/// query proof of work, searched from `pow_start` by `grinder` or on the CPU).
pub fn fri_prove<H: Hal, F>(
    hal: &H,
    iop: &mut WriteIOP<H::Field>,
    coeffs: &H::Buffer<H::Elem>,
    params: &StarkParams,
    grinder: Option<&dyn PowGrinder>,
    pow_start: u64,
    inner: F,
) where
    F: Fn(&[usize]) -> TreeOpenings<H::Elem>,
{
    scope!("fri_prove");
    let ext_size = H::ExtElem::EXT_SIZE;
    let orig_domain = coeffs.size() / ext_size * params.lde_inv_rate;
    let arities = params.fri_round_arities(coeffs.size() / ext_size);
    let mut rounds = Vec::with_capacity(arities.len());
    let mut coeffs = coeffs.clone();
    for (round, arity) in arities.into_iter().enumerate() {
        #[cfg(not(feature = "fault-injection"))]
        let _ = round;
        // I-DEEP (round 0), I-FOLD-r: this round's polynomial plus a random one of lower degree,
        // only when that injection is armed (a GPU buffer's view is a round trip to the host).
        #[cfg(feature = "fault-injection")]
        {
            use crate::fault::{injection, perturb, Injection};
            let which = match round {
                0 => Injection::Deep,
                r => Injection::Fold(r),
            };
            if injection() == Some(which) {
                coeffs.view_mut(|v| {
                    perturb(which, v);
                });
            }
        }
        let round = ProveRoundInfo::new(hal, iop, &coeffs, arity, params);
        coeffs = round.coeffs.clone();
        rounds.push(round);
    }
    // I-FINAL: the final polynomial plus a random one of its degree (only when armed).
    #[cfg(feature = "fault-injection")]
    if crate::fault::injection() == Some(crate::fault::Injection::Final) {
        coeffs.view_mut(|v| {
            crate::fault::perturb(crate::fault::Injection::Final, v);
        });
    }
    // Put the final coefficients into natural order (in-place, last round's
    // coeffs buffer is not accessed again — only round.merkle is used for queries).
    hal.batch_bit_reverse(&coeffs, ext_size);
    // Dump final polynomial + commit
    coeffs.view(|view| {
        iop.write_field_elem_slice::<H::Elem>(view);
        let digest = hal.get_hash_suite().hashfn.hash_elem_slice(view);
        iop.commit(&digest);
    });
    // The query proof of work: after the final coefficients' commit, before the positions.
    iop.pow(params.query_pow_bits, "query", grinder, pow_start);
    // Do queries (batched: pre-compute all positions, batch GPU work per tree)
    debug!("Doing Queries");

    // Pre-compute all query positions upfront. This is safe because random_bits
    // depends only on RNG state (advanced by commit()), not on proof writes.
    let positions: Vec<usize> = (0..params.queries)
        .map(|_| iop.random_bits(log2_ceil(orig_domain)) as usize)
        .collect();

    // Batch-collect inner tree proofs for all queries at once
    let inner_results = inner(&positions);

    // Batch-collect FRI round proofs for all queries (each round's positions follow from the
    // previous round's alone, so every round's gathers go in one batch)
    let mut round_groups: Vec<Vec<usize>> = Vec::with_capacity(rounds.len());
    let mut cur_positions = positions;
    for round in rounds.iter() {
        let groups: Vec<usize> = cur_positions
            .iter()
            .map(|&pos| pos % (round.domain / round.arity))
            .collect();
        round_groups.push(groups.clone());
        cur_positions = groups;
    }
    let round_jobs: Vec<(&MerkleTreeProver<H>, &[usize])> = rounds
        .iter()
        .zip(&round_groups)
        .map(|(round, groups)| (&round.merkle, groups.as_slice()))
        .collect();
    let round_results: TreeOpenings<H::Elem> = MerkleTreeProver::batch_prove_many(hal, &round_jobs);

    // Write to IOP in correct query-major order (matching verifier's read order)
    for q in 0..params.queries {
        for (col_data, siblings) in &inner_results[q] {
            iop.write_field_elem_slice::<H::Elem>(col_data);
            for digest in siblings {
                iop.write_pod_slice(&[*digest]);
            }
        }
        for round_data in &round_results {
            let (col_data, siblings) = &round_data[q];
            iop.write_field_elem_slice::<H::Elem>(col_data);
            for digest in siblings {
                iop.write_pod_slice(&[*digest]);
            }
        }
    }
}
