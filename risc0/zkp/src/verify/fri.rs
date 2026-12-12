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

use alloc::vec::Vec;
use core::ops::DerefMut;

use risc0_core::field::{Elem, ExtElem, Field, RootsOfUnity};

use super::Verifier;
use crate::{
    core::{
        hash::HashFn,
        log2_ceil,
        ntt::{bit_reverse, interpolate_ntt},
    },
    verify::{merkle::MerkleTreeVerifier, read_iop::ReadIOP, VerificationError},
};

/// VerifyRoundInfo contains the data against which the queries for a particular
/// round are checked. This includes the Merkle tree top row data, as well as
/// the size of the domain of the polynomial, and the mixing parameter.
struct VerifyRoundInfo<'a, F: Field> {
    domain: usize,
    arity: usize,
    merkle: MerkleTreeVerifier<'a>,
    mix: F::ExtElem,
}

impl<'a, F: Field> VerifyRoundInfo<'a, F> {
    /// A folding round of `arity` over `in_domain` points: its tree has `in_domain / arity`
    /// leaves of `arity` extension elements each.
    pub fn new(
        iop: &mut ReadIOP<'a, F>,
        hashfn: &dyn HashFn<F>,
        in_domain: usize,
        arity: usize,
        queries: usize,
        round: usize,
    ) -> Result<Self, VerificationError> {
        const NAMES: [&str; 8] = [
            "fri0", "fri1", "fri2", "fri3", "fri4", "fri5", "fri6", "fri7",
        ];
        let domain = in_domain / arity;
        let merkle = MerkleTreeVerifier::new(
            iop,
            hashfn,
            domain,
            arity * F::ExtElem::EXT_SIZE,
            queries,
            NAMES[round.min(NAMES.len() - 1)],
        )?;
        let mix = iop.random_ext_elem();
        trace_value!(
            alloc::format!("fri.{round}.mix"),
            crate::verify::trace::ext(&mix)
        );
        Ok(VerifyRoundInfo {
            domain,
            arity,
            merkle,
            mix,
        })
    }
}

impl<'a, F> Verifier<'a, F>
where
    F: Field,
{
    fn verify_query(
        &self,
        round: &mut VerifyRoundInfo<'a, F>,
        _r: usize,
        pos: &mut usize,
        goal: &mut F::ExtElem,
    ) -> Result<(), VerificationError> {
        let quot = *pos / round.domain;
        let group = *pos % round.domain;
        // Get the column data
        let hashfn = self.suite.hashfn.as_ref();
        let data = round.merkle.verify(self.iop().deref_mut(), hashfn, group)?;
        let arity = round.arity;
        let mut data_ext: Vec<F::ExtElem> = (0..arity)
            .map(|i| {
                let mut inps = Vec::with_capacity(F::ExtElem::EXT_SIZE);
                for j in 0..F::ExtElem::EXT_SIZE {
                    inps.push(data[j * arity + i]);
                }
                F::ExtElem::from_subelems(inps)
            })
            .collect();
        // Check the existing goal
        if data_ext[quot] != *goal {
            // Round 0's leaf against the DEEP value, round r's against round r - 1's fold.
            trace_fail!(match _r {
                0 => alloc::format!("deep({})", crate::verify::trace::query()),
                r => alloc::format!("fold({r},{})", crate::verify::trace::query()),
            });
            return Err(VerificationError::InvalidProof);
        }
        // Compute the new goal + pos
        let root_po2 = log2_ceil(arity * round.domain);
        let inv_wk = F::Elem::ROU_REV[root_po2].pow(group);

        interpolate_ntt::<F::Elem, F::ExtElem>(&mut data_ext);
        bit_reverse(&mut data_ext);
        *goal = self.poly_eval(&data_ext, round.mix * inv_wk);
        trace_value!(
            alloc::format!("q.{}.goal.{_r}", crate::verify::trace::query()),
            crate::verify::trace::ext(goal)
        );

        *pos = group;
        Ok(())
    }

    pub fn fri_verify<InnerFn>(&self, mut inner: InnerFn) -> Result<(), VerificationError>
    where
        InnerFn: FnMut(usize) -> Result<F::ExtElem, VerificationError>,
    {
        let mut degree: usize = self.tot_cycles;
        let hashfn = self.suite.hashfn.as_ref();
        let params = self.params;
        let orig_domain = params.lde_inv_rate * degree;
        let mut domain = orig_domain;
        // Prep the folding verifiers: arities and stop degree from the parameters.
        let arities = params.fri_round_arities(degree);
        let mut rounds = Vec::with_capacity(arities.len());
        for (round, arity) in arities.into_iter().enumerate() {
            rounds.push(VerifyRoundInfo::new(
                self.iop().deref_mut(),
                hashfn,
                domain,
                arity,
                params.queries,
                round,
            )?);
            domain /= arity;
            degree /= arity;
        }
        // Grab the final coeffs + commit
        let final_coeffs = self
            .iop()
            .read_field_elem_slice(F::ExtElem::EXT_SIZE * degree)?;
        let final_digest = hashfn.hash_elem_slice(final_coeffs);
        trace_value!("hash_final", crate::verify::trace::digest(&final_digest));
        trace_value!("final", {
            let coeffs: Vec<F::ExtElem> = (0..degree)
                .map(|i| {
                    F::ExtElem::from_subelems(
                        (0..F::ExtElem::EXT_SIZE).map(|j| final_coeffs[j * degree + i]),
                    )
                })
                .collect();
            crate::verify::trace::exts(&coeffs)
        });
        self.iop().commit(&final_digest);
        // The query proof of work: after the final coefficients, before the positions.
        self.iop().verify_pow(params.query_pow_bits, "query")?;
        // Get the generator for the final polynomial evaluations
        let gen = <F::Elem as RootsOfUnity>::ROU_FWD[log2_ceil(domain)];
        // Do queries
        let mut poly_buf: Vec<F::ExtElem> = Vec::with_capacity(degree);
        for _q in 0..params.queries {
            let mut pos = self.iop().random_bits(log2_ceil(orig_domain)) as usize;
            #[cfg(feature = "trace")]
            crate::verify::trace::set_query(Some(_q));
            trace_value!(alloc::format!("q.{_q}.pos"), alloc::format!("{pos}"));
            // Do the 'inner' verification for this index
            let mut goal = inner(pos)?;
            // Verify the per-round proofs
            for (r, round) in rounds.iter_mut().enumerate() {
                self.verify_query(round, r, &mut pos, &mut goal)?;
            }
            // Do final verification
            let x = gen.pow(pos);

            poly_buf.clear();
            poly_buf.extend((0..degree).map(|i| {
                F::ExtElem::from_subelems(
                    (0..F::ExtElem::EXT_SIZE).map(|j| final_coeffs[j * degree + i]),
                )
            }));
            let fx = self.poly_eval(poly_buf.as_slice(), F::ExtElem::from_subfield(&x));
            trace_value!(
                alloc::format!("q.{_q}.final"),
                crate::verify::trace::ext(&fx)
            );
            if fx != goal {
                trace_fail!(alloc::format!("final({_q})"));
                return Err(VerificationError::InvalidProof);
            }
        }
        #[cfg(feature = "trace")]
        crate::verify::trace::set_query(None);
        Ok(())
    }
}
