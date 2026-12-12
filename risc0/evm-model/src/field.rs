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

//! BabyBear and its degree-4 extension (x⁴ + 11) on canonical values, with the Solidity
//! verifier's packed forms: an extension element as one 256-bit word of four 64-bit lanes
//! (lane k at bits 64k), and the blob's 16-byte form (four big-endian u32s, lane 0 first).

use core::ops::{Add, Mul, Neg, Sub};

/// The BabyBear modulus 15·2²⁷ + 1.
pub const P: u32 = 2_013_265_921;
const P64: u64 = P as u64;
/// 2⁻³² mod P: a seal word w (Montgomery form) holds the canonical value w·2⁻³².
pub const MONT_INV: u64 = 943_718_400;
/// 2³² mod P.
pub const MONT_R: u64 = (1u64 << 32) % P64;

/// Roots of unity of order 2^k (`risc0_core::field::baby_bear` ROU_FWD / ROU_REV).
pub const ROU_FWD: [u32; 28] = [
    1, 2013265920, 284861408, 1801542727, 567209306, 740045640, 918899846, 1881002012, 1453957774,
    65325759, 1538055801, 515192888, 483885487, 157393079, 1695124103, 2005211659, 1540072241,
    88064245, 1542985445, 1269900459, 1461624142, 825701067, 682402162, 1311873874, 1164520853,
    352275361, 18769, 137,
];
pub const ROU_REV: [u32; 28] = [
    1, 2013265920, 1728404513, 1592366214, 196396260, 1253260071, 72041623, 1091445674, 145223211,
    1446820157, 1030796471, 2010749425, 1827366325, 1239938613, 246299276, 596347512, 1893145354,
    246074437, 1525739923, 1194341128, 1463599021, 704606912, 95395244, 15672543, 647517488,
    584175179, 137728885, 749463956,
];

/// A Montgomery seal word as its canonical value (the word must be below P).
pub fn mont_decode(w: u32) -> u32 {
    (w as u64 * MONT_INV % P64) as u32
}

/// A canonical value as its Montgomery seal word.
pub fn mont_encode(v: u32) -> u32 {
    (v as u64 * MONT_R % P64) as u32
}

/// A BabyBear element (canonical, below P).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Fp(pub u32);

impl Fp {
    pub const ZERO: Fp = Fp(0);
    pub const ONE: Fp = Fp(1);

    pub fn new(v: u64) -> Self {
        Fp((v % P64) as u32)
    }

    pub fn pow(self, mut e: u64) -> Self {
        let (mut b, mut r) = (self, Fp::ONE);
        while e > 0 {
            if e & 1 == 1 {
                r = r * b;
            }
            b = b * b;
            e >>= 1;
        }
        r
    }

    /// The inverse, with inv(0) = 0 (`baby_bear.rs`).
    pub fn inv(self) -> Self {
        self.pow(P64 - 2)
    }
}

impl Add for Fp {
    type Output = Fp;
    fn add(self, o: Fp) -> Fp {
        Fp(((self.0 as u64 + o.0 as u64) % P64) as u32)
    }
}

impl Sub for Fp {
    type Output = Fp;
    fn sub(self, o: Fp) -> Fp {
        Fp(((self.0 as u64 + P64 - o.0 as u64) % P64) as u32)
    }
}

impl Mul for Fp {
    type Output = Fp;
    fn mul(self, o: Fp) -> Fp {
        Fp((self.0 as u64 * o.0 as u64 % P64) as u32)
    }
}

impl Neg for Fp {
    type Output = Fp;
    fn neg(self) -> Fp {
        Fp::ZERO - self
    }
}

/// An element of BabyBear[x]/(x⁴ + 11): `0[0] + 0[1]·x + 0[2]·x² + 0[3]·x³`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Ext(pub [Fp; 4]);

const NBETA: Fp = Fp(P - 11);
const BETA: Fp = Fp(11);

impl Ext {
    pub const ZERO: Ext = Ext([Fp::ZERO; 4]);
    pub const ONE: Ext = Ext([Fp::ONE, Fp::ZERO, Fp::ZERO, Fp::ZERO]);

    pub fn from_fp(a: Fp) -> Self {
        Ext([a, Fp::ZERO, Fp::ZERO, Fp::ZERO])
    }

    pub fn from_u32s(v: [u32; 4]) -> Self {
        Ext(v.map(|x| Fp(x)))
    }

    /// The basis element x^k.
    pub fn unit(k: usize) -> Self {
        let mut e = Ext::ZERO;
        e.0[k] = Fp::ONE;
        e
    }

    pub fn scale(self, s: Fp) -> Self {
        Ext(self.0.map(|x| x * s))
    }

    pub fn pow(self, mut e: u64) -> Self {
        let (mut b, mut r) = (self, Ext::ONE);
        while e > 0 {
            if e & 1 == 1 {
                r = r * b;
            }
            b = b * b;
            e >>= 1;
        }
        r
    }

    /// The inverse, with inv(0) = 0 (`baby_bear.rs:460-494`).
    pub fn inv(self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let b0 = a0 * a0 + BETA * (a1 * (a3 + a3) - a2 * a2);
        let b2 = a0 * (a2 + a2) - a1 * a1 + BETA * (a3 * a3);
        let c = b0 * b0 + BETA * b2 * b2;
        let ic = c.inv();
        let (b0, b2) = (b0 * ic, b2 * ic);
        Ext([
            a0 * b0 + BETA * a2 * b2,
            -a1 * b0 + NBETA * a3 * b2,
            -a0 * b2 + a2 * b0,
            a1 * b2 - a3 * b0,
        ])
    }

    /// The Solidity word form: lane k (the canonical sub-element k) at bits 64k.
    pub fn packed(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for k in 0..4 {
            let lane = (self.0[k].0 as u64).to_be_bytes();
            out[32 - 8 * (k + 1)..32 - 8 * k].copy_from_slice(&lane);
        }
        out
    }

    /// The blob's 16-byte form: the four sub-elements as big-endian u32s, sub-element 0 first.
    pub fn ext16(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        for k in 0..4 {
            out[4 * k..4 * k + 4].copy_from_slice(&self.0[k].0.to_be_bytes());
        }
        out
    }

    /// Reads [Self::ext16]'s form.
    pub fn from_ext16(b: &[u8]) -> Self {
        Ext(core::array::from_fn(|k| {
            Fp(u32::from_be_bytes(b[4 * k..4 * k + 4].try_into().unwrap()))
        }))
    }
}

impl Add for Ext {
    type Output = Ext;
    fn add(self, o: Ext) -> Ext {
        Ext(core::array::from_fn(|k| self.0[k] + o.0[k]))
    }
}

impl Sub for Ext {
    type Output = Ext;
    fn sub(self, o: Ext) -> Ext {
        Ext(core::array::from_fn(|k| self.0[k] - o.0[k]))
    }
}

impl Mul for Ext {
    type Output = Ext;
    fn mul(self, o: Ext) -> Ext {
        let [a0, a1, a2, a3] = self.0;
        let [b0, b1, b2, b3] = o.0;
        Ext([
            a0 * b0 + NBETA * (a1 * b3 + a2 * b2 + a3 * b1),
            a0 * b1 + a1 * b0 + NBETA * (a2 * b3 + a3 * b2),
            a0 * b2 + a1 * b1 + a2 * b0 + NBETA * (a3 * b3),
            a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0,
        ])
    }
}

/// Σ coeffs[i]·xⁱ.
pub fn poly_eval(coeffs: &[Ext], x: Ext) -> Ext {
    let (mut tot, mut m) = (Ext::ZERO, Ext::ONE);
    for c in coeffs {
        tot = tot + *c * m;
        m = m * x;
    }
    tot
}

/// The coefficients (natural order) of the polynomial taking `evals[i]` at ω_nⁱ —
/// `interpolate_ntt` then `bit_reverse` (`F/risc0/zkp/src/core/ntt.rs`), as a fold reads a
/// FRI leaf.
pub fn interpolate(evals: &[Ext]) -> Vec<Ext> {
    let n = evals.len();
    let k = n.trailing_zeros() as usize;
    let mut io = evals.to_vec();
    fn rev(io: &mut [Ext], lo: usize, nn: usize) {
        if nn == 0 {
            return;
        }
        let half = 1 << (nn - 1);
        let step = Fp(ROU_REV[nn]);
        let mut cur = Fp::ONE;
        for i in 0..half {
            let (a, b) = (io[lo + i], io[lo + i + half]);
            io[lo + i] = a + b;
            io[lo + i + half] = (a - b).scale(cur);
            cur = cur * step;
        }
        rev(io, lo, nn - 1);
        rev(io, lo + half, nn - 1);
    }
    rev(&mut io, 0, k);
    let norm = Fp(n as u32).inv();
    let mut out = vec![Ext::ZERO; n];
    for (i, v) in io.into_iter().enumerate() {
        let r = if k == 0 {
            0
        } else {
            i.reverse_bits() >> (usize::BITS as usize - k)
        };
        out[r] = v.scale(norm);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn montgomery_and_inverses() {
        assert_eq!(MONT_INV * MONT_R % P64, 1);
        // po2 17's raw seal word is the canonical value the verifier hashes (R1.1).
        assert_eq!(mont_decode(17), 1_950_351_353);
        assert_eq!(mont_encode(mont_decode(12345)), 12345);
        assert_eq!(Fp(0).inv(), Fp(0));
        let a = Ext::from_u32s([1, 2, 3, 4]);
        assert_eq!(a * a.inv(), Ext::ONE);
        assert_eq!(Ext::ZERO.inv(), Ext::ZERO);
        for k in 1..28 {
            assert_eq!(Fp(ROU_FWD[k]).pow(1 << k), Fp::ONE);
            assert_eq!(Fp(ROU_FWD[k]) * Fp(ROU_REV[k]), Fp::ONE);
        }
        // x^4 = -11
        assert_eq!(Ext::unit(1).pow(4), Ext::from_fp(Fp(P - 11)));
    }

    #[test]
    fn interpolate_inverts_evaluation() {
        let coeffs: Vec<Ext> = (0..16u32)
            .map(|i| Ext::from_u32s([i * 7 + 1, i, 3 * i, 5]))
            .collect();
        let k = 4;
        let evals: Vec<Ext> = (0..16u64)
            .map(|i| poly_eval(&coeffs, Ext::from_fp(Fp(ROU_FWD[k]).pow(i))))
            .collect();
        assert_eq!(interpolate(&evals), coeffs);
    }

    #[test]
    fn packed_forms() {
        let e = Ext::from_u32s([1, 2, 3, 4]);
        let w = e.packed();
        assert_eq!(&w[24..32], &1u64.to_be_bytes());
        assert_eq!(&w[0..8], &4u64.to_be_bytes());
        assert_eq!(Ext::from_ext16(&e.ext16()), e);
    }
}
