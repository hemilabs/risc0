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

//! The `"keccak-256"` suite as the Solidity verifier computes it (R1.1): tags, the pack form
//! of field elements (31-byte limbs < P⁸ and big-endian remainder words), Merkle nodes, the
//! transcript RNG and the proof-of-work hash.

use crate::field::{Ext, Fp, P};

pub use risc0_zkp::core::hash::keccak::keccak256;

pub const TAG_ELEMS: u8 = 0x00;
pub const TAG_NODE: u8 = 0x01;
pub const TAG_MIX: u8 = 0x02;
pub const TAG_BLOCK: u8 = 0x03;
pub const TAG_POW: u8 = 0x04;
pub const TAG_QUERY: u8 = 0x05;

pub type Digest = [u8; 32];

/// keccak256(0x01 ‖ a ‖ b).
pub fn hash_pair(a: &Digest, b: &Digest) -> Digest {
    let mut m = [0u8; 65];
    m[0] = TAG_NODE;
    m[1..33].copy_from_slice(a);
    m[33..].copy_from_slice(b);
    keccak256(&m)
}

/// A 248-bit limb as 4 little-endian u64 words (the top byte is always zero).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Limb(pub [u64; 4]);

impl Limb {
    /// A big-endian byte string of at most 32 bytes.
    pub fn from_be(b: &[u8]) -> Self {
        assert!(b.len() <= 32);
        let mut full = [0u8; 32];
        full[32 - b.len()..].copy_from_slice(b);
        Limb(core::array::from_fn(|i| {
            u64::from_be_bytes(full[32 - 8 * (i + 1)..32 - 8 * i].try_into().unwrap())
        }))
    }

    /// The low `n` bytes, big-endian.
    pub fn to_be(&self, n: usize) -> Vec<u8> {
        let mut full = [0u8; 32];
        for i in 0..4 {
            full[32 - 8 * (i + 1)..32 - 8 * i].copy_from_slice(&self.0[i].to_be_bytes());
        }
        full[32 - n..].to_vec()
    }

    fn cmp_key(&self) -> [u64; 4] {
        [self.0[3], self.0[2], self.0[1], self.0[0]]
    }

    pub fn lt(&self, o: &Limb) -> bool {
        self.cmp_key() < o.cmp_key()
    }

    /// self·m + a.
    pub fn mul_add(&self, m: u64, a: u64) -> Self {
        let mut out = [0u64; 4];
        let mut carry = a as u128;
        for (o, limb) in out.iter_mut().zip(self.0) {
            let t = limb as u128 * m as u128 + carry;
            *o = t as u64;
            carry = t >> 64;
        }
        assert_eq!(carry, 0, "limb overflow");
        Limb(out)
    }

    /// (self / d, self mod d).
    pub fn divmod(&self, d: u64) -> (Self, u64) {
        let mut out = [0u64; 4];
        let mut rem = 0u128;
        for i in (0..4).rev() {
            let cur = (rem << 64) | self.0[i] as u128;
            out[i] = (cur / d as u128) as u64;
            rem = cur % d as u128;
        }
        (Limb(out), rem as u64)
    }

    /// Σ vals[j]·Pʲ.
    pub fn from_digits(vals: &[u32]) -> Self {
        let mut acc = Limb::default();
        for v in vals.iter().rev() {
            acc = acc.mul_add(P as u64, *v as u64);
        }
        acc
    }

    /// The `n` base-P digits, least significant first (the last takes the rest).
    pub fn digits(&self, n: usize) -> Vec<u64> {
        let mut x = *self;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n - 1 {
            let (q, r) = x.divmod(P as u64);
            out.push(r);
            x = q;
        }
        // The top digit: what is left (≥ P only for a limb ≥ Pⁿ).
        assert!(x.0[1] == 0 && x.0[2] == 0 && x.0[3] == 0 || n == 0);
        out.push(x.0[0]);
        out
    }

    /// Pⁿ.
    pub fn p_pow(n: usize) -> Self {
        let mut acc = Limb([1, 0, 0, 0]);
        for _ in 0..n {
            acc = acc.mul_add(P as u64, 0);
        }
        acc
    }
}

/// The pack form (R1.1): each full group of 8 canonical values as the 31-byte big-endian
/// Σⱼ e₈ₗ₊ⱼ·Pʲ, the rest as big-endian u32s.
pub fn pack(vals: &[u32]) -> Vec<u8> {
    // A value ≥ P would pack as another slice's (the encoder refuses those words first).
    assert!(
        vals.iter().all(|&v| v < P),
        "hash::pack: a value is not below P"
    );
    let mut out = Vec::with_capacity(vals.len() / 8 * 31 + vals.len() % 8 * 4);
    let full = vals.len() / 8;
    for g in 0..full {
        out.extend(Limb::from_digits(&vals[8 * g..8 * g + 8]).to_be(31));
    }
    for v in &vals[8 * full..] {
        out.extend(v.to_be_bytes());
    }
    out
}

/// keccak256(0x00 ‖ bytes): the hash of elements already in pack form.
pub fn hash_packed(bytes: &[u8]) -> Digest {
    let mut m = Vec::with_capacity(bytes.len() + 1);
    m.push(TAG_ELEMS);
    m.extend_from_slice(bytes);
    keccak256(&m)
}

/// keccak256(0x00 ‖ pack(vals)).
pub fn hash_elems(vals: &[u32]) -> Digest {
    hash_packed(&pack(vals))
}

/// The proof-of-work hash keccak256(0x04 ‖ s ‖ BE64(hi·2³² + lo)).
pub fn pow_hash(state: &Digest, hi: u32, lo: u32) -> Digest {
    let mut m = [0u8; 41];
    m[0] = TAG_POW;
    m[1..33].copy_from_slice(state);
    m[33..].copy_from_slice(&(((hi as u64) << 32) | lo as u64).to_be_bytes());
    keccak256(&m)
}

/// Whether the first `bits` bits of `h` are zero.
pub fn pow_ok(h: &Digest, bits: u32) -> bool {
    let mut b = bits as usize;
    for byte in h {
        if b == 0 {
            return true;
        }
        if b >= 8 {
            if *byte != 0 {
                return false;
            }
            b -= 8;
        } else {
            return byte >> (8 - b) == 0;
        }
    }
    true
}

/// The transcript RNG (R1.1).
#[derive(Clone, Debug)]
pub struct Rng {
    pub s: Digest,
    ctr: u64,
    buf: Digest,
    pos: usize,
}

impl Default for Rng {
    fn default() -> Self {
        Self::new()
    }
}

impl Rng {
    pub fn new() -> Self {
        Rng {
            s: keccak256(b"RISC0-KECCAK-RNG-V1"),
            ctr: 0,
            buf: [0; 32],
            pos: 8,
        }
    }

    pub fn mix(&mut self, d: &Digest) {
        let mut m = [0u8; 65];
        m[0] = TAG_MIX;
        m[1..33].copy_from_slice(&self.s);
        m[33..].copy_from_slice(d);
        self.s = keccak256(&m);
        self.ctr = 0;
        self.pos = 8;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.pos == 8 {
            let mut m = [0u8; 41];
            m[0] = TAG_BLOCK;
            m[1..33].copy_from_slice(&self.s);
            m[33..].copy_from_slice(&self.ctr.to_be_bytes());
            self.buf = keccak256(&m);
            self.ctr += 1;
            self.pos = 0;
        }
        let w = u32::from_le_bytes(self.buf[4 * self.pos..4 * self.pos + 4].try_into().unwrap());
        self.pos += 1;
        w
    }

    pub fn random_bits(&mut self, bits: u32) -> u32 {
        let w = self.next_u32();
        if bits >= 32 {
            w
        } else {
            w & ((1 << bits) - 1)
        }
    }

    /// Six words folded as v = (v·2³² + r) mod P.
    pub fn random_elem(&mut self) -> Fp {
        let mut v = 0u64;
        for _ in 0..6 {
            v = ((v << 32) + self.next_u32() as u64) % P as u64;
        }
        Fp(v as u32)
    }

    /// Four field draws, sub-element 0 first (never reordered: V4 P-6).
    pub fn random_ext(&mut self) -> Ext {
        let a = self.random_elem();
        let b = self.random_elem();
        let c = self.random_elem();
        let d = self.random_elem();
        Ext([a, b, c, d])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suite_vectors() {
        // testdata/keccak256-suite-vectors.txt (raw Keccak-256 of "").
        assert_eq!(
            hex::encode(keccak256(b"")),
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
        );
        // pow/smallest-8: the smallest 8-bit nonce for keccak256("pow-state") is 196.
        let s = keccak256(b"pow-state");
        let first = (0..1000u32).find(|n| pow_ok(&pow_hash(&s, 0, *n), 8));
        assert_eq!(first, Some(196));
        // Packing: limbs below P⁸ round-trip through their digits.
        let vals = [P - 1, 0, 7, P - 1, 123, 456, P - 2, 1, 9];
        let b = pack(&vals);
        assert_eq!(b.len(), 31 + 4);
        let l = Limb::from_be(&b[..31]);
        assert!(l.lt(&Limb::p_pow(8)));
        let d = l.digits(8);
        assert_eq!(d, vals[..8].iter().map(|v| *v as u64).collect::<Vec<_>>());
        // The RNG draws what risc0-zkp's suite draws.
        use risc0_zkp::core::{
            digest::Digest as ZDigest,
            hash::{keccak::KeccakRng, Rng as _},
        };
        let (mut a, mut b) = (Rng::new(), KeccakRng::new());
        for round in 0..3u32 {
            let d = keccak256(&round.to_le_bytes());
            a.mix(&d);
            b.mix(&ZDigest::from(d));
            assert_eq!(a.s, b.state());
            assert_eq!(a.random_bits(21), b.random_bits(21));
            assert_eq!(a.random_elem().0, b.random_elem().as_u32());
            let (x, y) = (a.random_ext(), b.random_ext_elem());
            let y: Vec<u32> = y.elems().iter().map(|e| e.as_u32()).collect();
            assert_eq!(x.0.map(|e| e.0).to_vec(), y);
        }
    }
}
