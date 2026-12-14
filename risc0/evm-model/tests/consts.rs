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

//! The model's pinned k1 constants (`consts.rs`, the values Facts pins) against their sources:
//! `StarkParams::K1`, and the Keccak identity stage's po2, control ID, control root and inner
//! root in risc0-circuit-recursion and risc0-zkvm. A lowered copy (a PoW width, the query count,
//! an arity) fails here even while honest seals still verify.

use risc0_circuit_recursion::{
    control_id::ALLOWED_CONTROL_ROOT,
    control_id_keccak256::{
        KECCAK_IDENTITY_CONTROL_ID, KECCAK_IDENTITY_CONTROL_ROOT, KECCAK_IDENTITY_PO2,
    },
};
use risc0_evm_model::consts::{self, Tree};
use risc0_zkp::{
    adapter::K1_PROOF_SYSTEM_INFO,
    core::{digest::Digest, hash::keccak::KeccakHashSuite},
    params::StarkParams,
};
use risc0_zkvm::SuccinctReceiptVerifierParameters;

#[test]
fn k1_parameters_are_stark_params_k1() {
    let k1 = StarkParams::K1;
    assert_eq!(consts::K1_INFO, &k1.info.0);
    assert_eq!(k1.info, K1_PROOF_SYSTEM_INFO);
    // The model's order is [A, B, query].
    assert_eq!(
        consts::POW_BITS,
        [k1.site_a_pow_bits, k1.site_b_pow_bits, k1.query_pow_bits]
    );
    assert_eq!(consts::QUERIES, k1.queries);
    assert_eq!(consts::ALL_QUERIES, (1u64 << k1.queries) - 1);
    assert_eq!(consts::ARITIES.as_slice(), k1.fri_arities);
    // At the stage's po2 the FRI rounds are exactly the arities, down to the final degree.
    let degree = 1usize << consts::PO2;
    assert_eq!(k1.fri_round_arities(degree), consts::ARITIES);
    assert_eq!(
        consts::FINAL_DEG,
        degree / consts::ARITIES.iter().product::<usize>()
    );
    assert!(consts::FINAL_DEG <= k1.fri_stop_degree);
    assert_eq!(1usize << consts::LDE_PO2, k1.lde_inv_rate << consts::PO2);
    // The trees: the four register groups over the LDE domain, each FRI round's over the
    // domain folded by the arities before it.
    let mut depth = consts::LDE_PO2;
    for t in [Tree::Accum, Tree::Code, Tree::Data, Tree::Check] {
        assert_eq!(t.depth(), depth, "{t:?}");
    }
    for (t, arity) in [Tree::Fri0, Tree::Fri1, Tree::Fri2]
        .into_iter()
        .zip(consts::ARITIES)
    {
        depth -= arity.ilog2();
        assert_eq!(t.depth(), depth, "{t:?}");
    }
}

#[test]
fn k1_control_constants_are_the_stages() {
    assert_eq!(consts::PO2 as usize, KECCAK_IDENTITY_PO2);
    assert_eq!(&consts::CONTROL_ID, KECCAK_IDENTITY_CONTROL_ID.as_bytes());
    assert_eq!(&consts::INNER_CONTROL_ROOT, ALLOWED_CONTROL_ROOT.as_bytes());

    // The control root, from the model's control ID: the depth-8 control group holding only it,
    // zero-padded, under "keccak-256" (`MerkleGroup::calc_root`).
    let hashfn = KeccakHashSuite::new_suite().hashfn;
    let mut level = vec![Digest::ZERO; 1 << 8];
    level[0] = Digest::try_from(consts::CONTROL_ID.as_slice()).unwrap();
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|p| *hashfn.hash_pair(&p[0], &p[1]))
            .collect();
    }
    assert_eq!(level[0], KECCAK_IDENTITY_CONTROL_ROOT);

    // The zkVM's verifier parameters of the stage use the same roots and protocol.
    let p = SuccinctReceiptVerifierParameters::keccak_identity();
    assert_eq!(p.control_root, KECCAK_IDENTITY_CONTROL_ROOT);
    assert_eq!(
        p.inner_control_root
            .map(|d| <[u8; 32]>::try_from(d.as_bytes()).unwrap()),
        Some(consts::INNER_CONTROL_ROOT)
    );
    assert_eq!(&p.proof_system_info.0, consts::K1_INFO);
}
