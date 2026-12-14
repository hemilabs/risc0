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
//! an arity) fails here even while honest seals still verify. Also the model's copies of the
//! recursion circuit (its info string, which STATE0 hashes, its sizes, the tap layout of
//! `data/taps.json`, the trees' leaf widths, and the constraint program `data/def.json`) against
//! risc0-circuit-recursion's own: a regenerated circuit with the same group widths fails here.

use risc0_circuit_recursion::{
    control_id::ALLOWED_CONTROL_ROOT,
    control_id_keccak256::{
        KECCAK_IDENTITY_CONTROL_ID, KECCAK_IDENTITY_CONTROL_ROOT, KECCAK_IDENTITY_PO2,
    },
    CircuitImpl, CIRCUIT,
};
use risc0_evm_model::{
    circuit::{self, ntaps, DEF, ZERO_TAP},
    consts::{self, Tree},
    field::{Ext, Fp, P},
};
use risc0_zkp::{
    adapter::{CircuitInfo, PolyExt, TapsProvider, K1_PROOF_SYSTEM_INFO},
    core::{digest::Digest, hash::keccak::KeccakHashSuite},
    field::{
        baby_bear::{BabyBear, BabyBearElem, BabyBearExtElem},
        ExtElem as _,
    },
    params::StarkParams,
    QUOTIENT_SPLIT,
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

#[test]
fn circuit_copies_are_the_recursion_circuits() {
    assert_eq!(consts::CIRCUIT_INFO, &CircuitImpl::CIRCUIT_INFO.0);
    assert_eq!(consts::OUT_SIZE, CircuitImpl::OUTPUT_SIZE);
    assert_eq!(consts::MIX_SIZE, CircuitImpl::MIX_SIZE);
    assert_eq!(consts::CHECK_SIZE, QUOTIENT_SPLIT * 4);

    // The tap layout (data/taps.json): every register's offset, group, combo, size and backs,
    // and the combos.
    let taps = CircuitImpl.get_taps();
    assert_eq!(consts::NTAPS, taps.tap_size());
    let model = &*circuit::TAPS;
    assert_eq!(model.regs.len(), taps.reg_count());
    for (i, (m, r)) in model.regs.iter().zip(taps.regs()).enumerate() {
        assert_eq!(
            (m.offset, m.group, m.combo, m.size),
            (r.offset(), r.group(), r.combo_id(), r.size()),
            "register {i}"
        );
        let backs: Vec<u32> = (0..r.size()).map(|i| r.back(i) as u32).collect();
        assert_eq!(m.backs, backs, "register {i}");
    }
    let combo_taps: Vec<u32> = taps.combo_taps.iter().map(|&b| b as u32).collect();
    assert_eq!(model.combo_taps, combo_taps);
    let combo_begin: Vec<usize> = taps.combo_begin.iter().map(|&b| b as usize).collect();
    assert_eq!(model.combo_begin, combo_begin);

    // The leaf widths of the register-group trees (accum, code, data) and the check tree.
    use risc0_circuit_recursion::{REGISTER_GROUP_ACCUM, REGISTER_GROUP_CODE, REGISTER_GROUP_DATA};
    assert_eq!(
        Tree::Accum.leaf_words(),
        taps.group_size(REGISTER_GROUP_ACCUM)
    );
    assert_eq!(
        Tree::Code.leaf_words(),
        taps.group_size(REGISTER_GROUP_CODE)
    );
    assert_eq!(
        Tree::Data.leaf_words(),
        taps.group_size(REGISTER_GROUP_DATA)
    );
    assert_eq!(Tree::Check.leaf_words(), consts::CHECK_SIZE);
}

/// xorshift64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn fp(&mut self) -> u32 {
        (self.next() % P as u64) as u32
    }

    fn ext(&mut self) -> [u32; 4] {
        [self.fp(), self.fp(), self.fp(), self.fp()]
    }
}

fn rust_ext(v: [u32; 4]) -> BabyBearExtElem {
    BabyBearExtElem::new(
        BabyBearElem::new(v[0]),
        BabyBearElem::new(v[1]),
        BabyBearElem::new(v[2]),
        BabyBearElem::new(v[3]),
    )
}

/// The recursion circuit's validity polynomial (`poly_ext`) at one point.
fn rust_eval(poly_mix: [u32; 4], u: &[[u32; 4]], out: &[u32; 32], mix: &[u32; 20]) -> [u32; 4] {
    let u: Vec<BabyBearExtElem> = u.iter().map(|v| rust_ext(*v)).collect();
    let out: Vec<BabyBearElem> = out.iter().map(|v| BabyBearElem::new(*v)).collect();
    let mix: Vec<BabyBearElem> = mix.iter().map(|v| BabyBearElem::new(*v)).collect();
    let r = PolyExt::<BabyBear>::poly_ext(&CIRCUIT, &rust_ext(poly_mix), &u, &[&out, &mix]);
    let s = r.tot.subelems();
    [s[0].as_u32(), s[1].as_u32(), s[2].as_u32(), s[3].as_u32()]
}

/// The model's constraint program (data/def.json) at the same point.
fn model_eval(poly_mix: [u32; 4], u: &[[u32; 4]], out: &[u32; 32], mix: &[u32; 20]) -> [u32; 4] {
    let u: Vec<Ext> = u.iter().map(|v| Ext::from_u32s(*v)).collect();
    let mix: Vec<Fp> = mix.iter().map(|v| Fp(*v)).collect();
    DEF.eval(Ext::from_u32s(poly_mix), &u, out, &mix)
        .0
        .map(|x| x.0)
}

/// The model's constraint program equals the circuit's `poly_ext` at random points with every
/// statement word random, and depends on each of the 32 statement words as `poly_ext` does.
#[test]
fn constraint_program_is_the_recursion_circuits() {
    let n = ntaps();
    assert_eq!(n, consts::NTAPS);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let point = |rng: &mut Rng| {
        let poly_mix = rng.ext();
        let mut u: Vec<[u32; 4]> = (0..n).map(|_| rng.ext()).collect();
        u[ZERO_TAP] = [0; 4];
        let out: [u32; 32] = core::array::from_fn(|_| rng.fp());
        let mix: [u32; 20] = core::array::from_fn(|_| rng.fp());
        (poly_mix, u, out, mix)
    };
    for trial in 0..64 {
        let (poly_mix, u, out, mix) = point(&mut rng);
        assert_eq!(
            rust_eval(poly_mix, &u, &out, &mix),
            model_eval(poly_mix, &u, &out, &mix),
            "trial {trial}"
        );
    }
    let (poly_mix, u, out, mix) = point(&mut rng);
    let base = rust_eval(poly_mix, &u, &out, &mix);
    for k in 0..out.len() {
        let mut changed = out;
        changed[k] = (changed[k] + 1) % P;
        let r = rust_eval(poly_mix, &u, &changed, &mix);
        assert_eq!(r, model_eval(poly_mix, &u, &changed, &mix), "out[{k}]");
        assert_ne!(
            r, base,
            "the constraint polynomial does not depend on out[{k}]"
        );
    }
}
