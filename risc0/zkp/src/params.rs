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
//! with that info string. The transcript absorbs only the info string, so each one names exactly
//! one parameter set and one kind of hash suite: [StarkParams::check] (by the suite's name) and
//! [StarkParams::check_suite] (also by what its hash and RNG compute) refuse any other value (the
//! verifier, the prover and the recursion prover call the latter).

use alloc::vec::Vec;
use core::fmt;

use risc0_core::field::Field;

use crate::{
    adapter::{ProtocolInfo, K1_PROOF_SYSTEM_INFO, PROOF_SYSTEM_INFO},
    core::{
        digest::Digest,
        hash::{hash_suite_from_name, keccak::KECCAK_SUITE_NAME, HashSuite},
        log2_ceil,
    },
    FRI_FOLD, FRI_MIN_DEGREE, INV_RATE, MAX_CYCLES_PO2, QUERIES, QUOTIENT_SPLIT,
};

/// Why [StarkParams::check] refuses a parameter set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParamsError {
    /// Not the parameters [StarkParams::for_info] gives for their info string: an unknown info
    /// string, or a known one with a field changed.
    NotCanonical,
    /// Outside what the prover and verifier implement ([StarkParams::is_supported]).
    Unsupported,
    /// A hash suite the parameters do not pair with: `RISC0_STARK:k1__` takes the
    /// `"keccak-256"` suite only, and no other generation takes it.
    SuiteMismatch,
}

/// Whether `suite` computes what the standard suite of its name computes (true for a name
/// [hash_suite_from_name] does not know): `hash_pair` of two fixed digests, and the RNG's
/// `random_bits(31)` and `pow_state` after mixing one. Every value compared is field-free.
fn answers_as_named<F: Field>(suite: &HashSuite<F>) -> bool {
    let Some(named) = hash_suite_from_name(&suite.name) else {
        return true;
    };
    let a = Digest::new([1, 2, 3, 4, 5, 6, 7, 8]);
    let b = Digest::new([9, 10, 11, 12, 13, 14, 15, 16]);
    if *suite.hashfn.hash_pair(&a, &b) != *named.hashfn.hash_pair(&a, &b) {
        return false;
    }
    let mut rng = suite.rng.new_rng();
    rng.mix(&a);
    let mut want = named.rng.new_rng();
    want.mix(&a);
    (rng.random_bits(31), rng.pow_state()) == (want.random_bits(31), want.pow_state())
}

impl fmt::Display for ParamsError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Self::NotCanonical => "not the parameters of their info string",
            Self::Unsupported => "parameters outside what the prover and verifier implement",
            Self::SuiteMismatch => "a hash suite these parameters do not pair with",
        })
    }
}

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
    ///
    /// These parameters bound a seal's po2 only by [Self::max_po2] (23): a verifier of k1 seals
    /// ([crate::verify::verify_with_params]) must give a `check_code` that pins the stage's
    /// control ID, its po2 (17) and the control inclusion proof (index 0, 8 siblings, the
    /// stage's control root), as risc0-zkvm's `check_keccak_identity_code` does, and then check
    /// the statement (the inner control root). A check of the control ID alone lets a seal of
    /// the stage's code root at another po2 through to the query proof of work. risc0-zkvm's
    /// `verify_keccak_identity_seal` does all of it for a seal alone.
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

    /// Whether a proof under these parameters may use the hash suite named `suite_name`: they
    /// are exactly [Self::for_info]'s for their info string, [Self::is_supported], and their
    /// generation pairs with the suite (`RISC0_STARK:k1__` with `"keccak-256"`, every other
    /// generation with any other suite).
    pub fn check(&self, suite_name: &str) -> Result<(), ParamsError> {
        if Self::for_info(&self.info) != Some(self) {
            return Err(ParamsError::NotCanonical);
        }
        if !self.is_supported() {
            return Err(ParamsError::Unsupported);
        }
        if (self.info == K1_PROOF_SYSTEM_INFO) != (suite_name == KECCAK_SUITE_NAME) {
            return Err(ParamsError::SuiteMismatch);
        }
        Ok(())
    }

    /// [Self::check] of `suite` by what it computes as well as by its name: the suite's
    /// transcript RNG must have a proof-of-work state ([crate::core::hash::Rng::pow_state])
    /// exactly when these are k1's, the only generation with proof-of-work sites (only
    /// `"keccak-256"`'s RNG has one), and a suite named as one of the standard suites
    /// ([hash_suite_from_name]: every name k1 takes, and v1's usual ones) must give that suite's
    /// known answers: its Merkle hash of two fixed digests, and its RNG's 31 bits and PoW state
    /// after mixing a fixed digest (two hashes and two transcript steps). A Keccak suite under
    /// another name, another suite named `"keccak-256"`, or a suite whose hash or RNG is not its
    /// name's (an RNG with a made-up PoW state among them) is a [ParamsError::SuiteMismatch]. A
    /// suite with another name is checked by its RNG kind only (v1 only). The verifier, the
    /// prover and the recursion prover call it.
    pub fn check_suite<F: Field>(&self, suite: &HashSuite<F>) -> Result<(), ParamsError> {
        self.check(&suite.name)?;
        let has_pow_state = suite.rng.new_rng().pow_state().is_some();
        if has_pow_state != (self.info == K1_PROOF_SYSTEM_INFO) {
            return Err(ParamsError::SuiteMismatch);
        }
        if !answers_as_named(suite) {
            return Err(ParamsError::SuiteMismatch);
        }
        Ok(())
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

    /// The largest po2 a proof under these parameters can have over a field whose roots of
    /// unity reach `2^max_rou_po2` ([risc0_core::field::RootsOfUnity::MAX_ROU_PO2]):
    /// [MAX_CYCLES_PO2], or less where the LDE domain (`2^po2 * lde_inv_rate`) would outgrow
    /// the field's roots of unity. Over BabyBear (`2^27`): 24 under [Self::V1], 23 under
    /// [Self::K1].
    pub fn max_po2(&self, max_rou_po2: usize) -> usize {
        MAX_CYCLES_PO2.min(max_rou_po2.saturating_sub(log2_ceil(self.lde_inv_rate)))
    }

    /// Whether every parameter is in the range the prover and verifier implement: every FRI
    /// round of a power-of-two degree divides it (each arity is at most the stop degree), and
    /// each po2 up to [Self::max_po2] has its LDE domain's roots of unity. A verifier also
    /// bounds the po2 a seal claims by [Self::max_po2] for its field.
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
                .all(|a| a.is_power_of_two() && (2..=16).contains(a) && *a <= self.fri_stop_degree)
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

    /// The po2 bound: the LDE domain of every po2 up to [StarkParams::max_po2] has a root of
    /// unity over BabyBear, and the next po2's does not (under k1, po2 24 would need 2^28).
    #[test]
    fn max_po2_fits_the_roots_of_unity() {
        use risc0_core::field::{baby_bear::BabyBearElem, RootsOfUnity};

        let max_rou = <BabyBearElem as RootsOfUnity>::MAX_ROU_PO2;
        assert_eq!(max_rou, 27);
        assert_eq!(BabyBearElem::ROU_FWD.len(), max_rou + 1);
        assert_eq!(BabyBearElem::ROU_REV.len(), max_rou + 1);
        assert_eq!(StarkParams::V1.max_po2(max_rou), MAX_CYCLES_PO2);
        assert_eq!(StarkParams::K1.max_po2(max_rou), 23);
        for p in [StarkParams::V1, StarkParams::K1] {
            let top = log2_ceil(p.lde_inv_rate << p.max_po2(max_rou));
            assert!(top <= max_rou, "{:?}", p.info);
            assert!(p.max_po2(max_rou) == MAX_CYCLES_PO2 || top == max_rou);
            // Every po2 up to the bound folds without a remainder.
            for po2 in 0..=p.max_po2(max_rou) {
                let degree = p.fri_round_arities(1 << po2).iter().product::<usize>();
                assert!((1usize << po2).is_multiple_of(degree));
            }
        }
    }

    /// Only the pinned parameter sets pass, each with its own kind of suite: a changed field
    /// under a known info string, an unknown info string, v1 with `"keccak-256"` and k1 with
    /// any other suite are refused.
    #[test]
    fn check_binds_values_info_and_suite() {
        for suite in ["poseidon2", "sha-256", "blake2b", "poseidon_254"] {
            assert_eq!(StarkParams::V1.check(suite), Ok(()));
            assert_eq!(
                StarkParams::K1.check(suite),
                Err(ParamsError::SuiteMismatch)
            );
        }
        assert_eq!(StarkParams::K1.check(KECCAK_SUITE_NAME), Ok(()));
        assert_eq!(
            StarkParams::V1.check(KECCAK_SUITE_NAME),
            Err(ParamsError::SuiteMismatch)
        );
        let mut weak = StarkParams::K1;
        weak.queries = 1;
        weak.query_pow_bits = 0;
        weak.site_a_pow_bits = 0;
        weak.site_b_pow_bits = 0;
        weak.lde_inv_rate = 4;
        assert!(weak.is_supported());
        assert_eq!(
            weak.check(KECCAK_SUITE_NAME),
            Err(ParamsError::NotCanonical)
        );
        let mut one = StarkParams::K1;
        one.query_pow_bits = 31;
        assert_eq!(one.check(KECCAK_SUITE_NAME), Err(ParamsError::NotCanonical));
        let mut v1_k1 = StarkParams::V1;
        v1_k1.info = K1_PROOF_SYSTEM_INFO;
        assert_eq!(
            v1_k1.check(KECCAK_SUITE_NAME),
            Err(ParamsError::NotCanonical)
        );
        let mut unknown = StarkParams::K1;
        unknown.info = ProtocolInfo(*b"RISC0_STARK:k2__");
        assert_eq!(
            unknown.check(KECCAK_SUITE_NAME),
            Err(ParamsError::NotCanonical)
        );
        let mut huge = StarkParams::K1;
        huge.query_pow_bits = 65;
        assert!(!huge.is_supported());
        assert_eq!(
            huge.check(KECCAK_SUITE_NAME),
            Err(ParamsError::NotCanonical)
        );
    }

    /// The suite pairing holds by behaviour as well as by name: a Keccak suite relabelled for v1
    /// and a Poseidon2 suite labelled `"keccak-256"` are refused.
    #[test]
    fn check_suite_pairs_by_the_rng() {
        use crate::core::hash::{keccak::KeccakHashSuite, poseidon2::Poseidon2HashSuite};

        assert_eq!(
            StarkParams::K1.check_suite(&KeccakHashSuite::new_suite()),
            Ok(())
        );
        assert_eq!(
            StarkParams::V1.check_suite(&Poseidon2HashSuite::new_suite()),
            Ok(())
        );
        let mut keccak_as_poseidon2 = KeccakHashSuite::new_suite();
        keccak_as_poseidon2.name = "poseidon2".into();
        assert_eq!(StarkParams::V1.check("poseidon2"), Ok(()));
        assert_eq!(
            StarkParams::V1.check_suite(&keccak_as_poseidon2),
            Err(ParamsError::SuiteMismatch)
        );
        let mut poseidon2_as_keccak = Poseidon2HashSuite::new_suite();
        poseidon2_as_keccak.name = KECCAK_SUITE_NAME.into();
        assert_eq!(
            StarkParams::K1.check_suite(&poseidon2_as_keccak),
            Err(ParamsError::SuiteMismatch)
        );
        // The name pairing still applies.
        assert_eq!(
            StarkParams::K1.check_suite(&Poseidon2HashSuite::new_suite()),
            Err(ParamsError::SuiteMismatch)
        );
        assert_eq!(
            StarkParams::V1.check_suite(&KeccakHashSuite::new_suite()),
            Err(ParamsError::SuiteMismatch)
        );
    }

    /// A suite's hash and RNG must be its name's: round 3's suites that passed the RNG-kind
    /// pairing (a `"keccak-256"` label over Poseidon2's or SHA-256's Merkle hash; over another
    /// RNG that reports a constant PoW state, with which one nonce passes every site; a
    /// `"poseidon2"` label over Keccak's Merkle hash) are refused, and every standard suite
    /// still pairs with its parameters.
    #[test]
    fn check_suite_pins_the_hash_and_rng_by_known_answers() {
        use alloc::{boxed::Box, sync::Arc};

        use risc0_core::field::baby_bear::{BabyBear, BabyBearElem, BabyBearExtElem};

        use crate::core::hash::{
            blake2b::Blake2bCpuHashSuite, keccak::KeccakHashSuite, poseidon2::Poseidon2HashSuite,
            sha::Sha256HashSuite, Rng, RngFactory,
        };

        struct ConstPow(Box<dyn Rng<BabyBear> + Send>);
        impl Rng<BabyBear> for ConstPow {
            fn mix(&mut self, val: &Digest) {
                self.0.mix(val)
            }
            fn random_bits(&mut self, bits: usize) -> u32 {
                self.0.random_bits(bits)
            }
            fn random_elem(&mut self) -> BabyBearElem {
                self.0.random_elem()
            }
            fn random_ext_elem(&mut self) -> BabyBearExtElem {
                self.0.random_ext_elem()
            }
            fn pow_state(&self) -> Option<[u8; 32]> {
                Some([0; 32])
            }
        }
        struct ConstPowFactory(Arc<dyn RngFactory<BabyBear> + Send + Sync>);
        impl RngFactory<BabyBear> for ConstPowFactory {
            fn new_rng(&self) -> Box<dyn Rng<BabyBear> + Send> {
                Box::new(ConstPow(self.0.new_rng()))
            }
        }
        let mixed =
            |name: &str,
             hash: &HashSuite<BabyBear>,
             rng: Arc<dyn RngFactory<BabyBear> + Send + Sync>| HashSuite {
                name: name.into(),
                hashfn: hash.hashfn.clone(),
                rng,
            };

        let keccak = KeccakHashSuite::new_suite();
        let poseidon2 = Poseidon2HashSuite::new_suite();
        let sha = Sha256HashSuite::<BabyBear>::new_suite();
        let refused = [
            (
                StarkParams::K1,
                mixed(KECCAK_SUITE_NAME, &poseidon2, keccak.rng.clone()),
            ),
            (
                StarkParams::K1,
                mixed(KECCAK_SUITE_NAME, &sha, keccak.rng.clone()),
            ),
            (
                StarkParams::K1,
                mixed(
                    KECCAK_SUITE_NAME,
                    &keccak,
                    Arc::new(ConstPowFactory(poseidon2.rng.clone())),
                ),
            ),
            (
                StarkParams::K1,
                mixed(
                    KECCAK_SUITE_NAME,
                    &keccak,
                    Arc::new(ConstPowFactory(keccak.rng.clone())),
                ),
            ),
            (
                StarkParams::V1,
                mixed("poseidon2", &keccak, poseidon2.rng.clone()),
            ),
            (StarkParams::V1, mixed("poseidon2", &sha, sha.rng.clone())),
            (
                StarkParams::V1,
                mixed("sha-256", &poseidon2, sha.rng.clone()),
            ),
        ];
        for (i, (params, suite)) in refused.iter().enumerate() {
            assert_eq!(
                params.check_suite(suite),
                Err(ParamsError::SuiteMismatch),
                "case {i}"
            );
        }
        assert_eq!(StarkParams::K1.check_suite(&keccak), Ok(()));
        for suite in [poseidon2, sha, Blake2bCpuHashSuite::new_suite()] {
            assert_eq!(
                StarkParams::V1.check_suite(&suite),
                Ok(()),
                "{}",
                suite.name
            );
        }
        #[cfg(feature = "prove")]
        assert_eq!(
            StarkParams::V1
                .check_suite(&crate::core::hash::poseidon_254::Poseidon254HashSuite::new_suite()),
            Ok(())
        );
        // A name no standard suite has is paired by its RNG kind only, as before.
        let custom = mixed("custom", &keccak, Poseidon2HashSuite::new_suite().rng);
        assert_eq!(StarkParams::V1.check_suite(&custom), Ok(()));
    }

    #[test]
    fn arity_above_the_stop_degree_is_unsupported() {
        let mut p = StarkParams::K1;
        p.fri_stop_degree = 8;
        assert!(!p.is_supported());
        p.fri_stop_degree = 16;
        assert!(p.is_supported());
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
