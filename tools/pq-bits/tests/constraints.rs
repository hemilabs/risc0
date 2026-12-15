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

//! The constraint-file reader against the circuits' own `poly_ext` (the keccak circuit's is
//! private): the power of `poly_mix` the result carries, the validity polynomial's exact degree
//! in `poly_mix` (finite differences over integer points), and its exact degrees in the trace
//! values and in the accumulator mix (the `mix` globals) along a random line.

use pq_bits::inputs::CircuitId;
use risc0_zkp::{
    adapter::{CircuitInfo, PolyExt, TapsProvider},
    field::{
        baby_bear::{BabyBear, BabyBearElem, BabyBearExtElem},
        Elem, ExtElem,
    },
};

type Fp = BabyBearElem;
type Fp4 = BabyBearExtElem;

/// SplitMix64, reduced into the field.
struct Rng(u64);

impl Rng {
    fn elem(&mut self) -> Fp {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Fp::from_u64(z ^ (z >> 31))
    }

    fn ext(&mut self) -> Fp4 {
        Fp4::from_subelems([self.elem(), self.elem(), self.elem(), self.elem()])
    }
}

/// The `k`-th finite difference at 0 of the values at 0, 1, ..: zero exactly when the
/// polynomial through them has degree below `k`.
fn finite_difference(vals: &[Fp4], k: usize) -> Fp4 {
    let mut acc = Fp4::ZERO;
    let mut binom = Fp::ONE;
    for (j, v) in vals[..=k].iter().enumerate() {
        let term = *v * binom;
        if (k - j).is_multiple_of(2) {
            acc += term;
        } else {
            acc -= term;
        }
        binom = binom * Fp::from_u64((k - j) as u64) * Fp::from_u64(j as u64 + 1).inv();
    }
    acc
}

fn counts_hold<C: PolyExt<BabyBear> + CircuitInfo + TapsProvider>(c: &C, id: CircuitId) {
    let k = id.constraints().unwrap();
    let mut r = Rng(0x5eed ^ k.steps as u64);
    let u: Vec<Fp4> = (0..c.get_taps().tap_size()).map(|_| r.ext()).collect();
    let out: Vec<Fp> = (0..C::OUTPUT_SIZE).map(|_| r.elem()).collect();
    let mix: Vec<Fp> = (0..C::MIX_SIZE).map(|_| r.elem()).collect();
    let args: [&[Fp]; 2] = [&out, &mix];
    let x = r.ext();
    let at = |poly_mix: Fp4, u: &[Fp4]| c.poly_ext(&poly_mix, u, &args);

    assert_eq!(at(x, &u).mul, x.pow(k.mix_powers), "{}", id.name());

    let d = k.mix_degree;
    let vals: Vec<Fp4> = (0..=d + 1)
        .map(|m| at(Fp4::from_u64(m as u64), &u).tot)
        .collect();
    assert_ne!(finite_difference(&vals, d), Fp4::ZERO, "{}", id.name());
    assert_eq!(finite_difference(&vals, d + 1), Fp4::ZERO, "{}", id.name());

    let v: Vec<Fp4> = u.iter().map(|_| r.ext()).collect();
    let e = k.max_degree;
    let line: Vec<Fp4> = (0..=e + 1)
        .map(|t| {
            let t = Fp4::from_u64(t as u64);
            let ut: Vec<Fp4> = u.iter().zip(&v).map(|(a, b)| *a + t * *b).collect();
            at(x, &ut).tot
        })
        .collect();
    assert_ne!(finite_difference(&line, e), Fp4::ZERO, "{}", id.name());
    assert_eq!(finite_difference(&line, e + 1), Fp4::ZERO, "{}", id.name());

    // Along a line in the accumulator mix, the degree is the reader's.
    let a = k.accum_degree;
    let w: Vec<Fp> = mix.iter().map(|_| r.elem()).collect();
    let line: Vec<Fp4> = (0..=a + 1)
        .map(|t| {
            let t = Fp::from_u64(t as u64);
            let mix_t: Vec<Fp> = mix.iter().zip(&w).map(|(m, w)| *m + t * *w).collect();
            c.poly_ext(&x, &u, &[&out, &mix_t]).tot
        })
        .collect();
    if a > 0 {
        assert_ne!(finite_difference(&line, a), Fp4::ZERO, "{}", id.name());
    }
    assert_eq!(finite_difference(&line, a + 1), Fp4::ZERO, "{}", id.name());
    println!(
        "{}: poly_mix^{} carried, degree {d} in poly_mix, constraint degree {e}, degree {a} in \
         the accumulator mix",
        id.name(),
        k.mix_powers
    );
}

#[test]
fn recursion_counts_are_the_circuits() {
    counts_hold(&risc0_circuit_recursion::CircuitImpl, CircuitId::Recursion);
}

#[test]
fn rv32im_counts_are_the_circuits() {
    counts_hold(&risc0_circuit_rv32im::CircuitImpl, CircuitId::Rv32im);
}
