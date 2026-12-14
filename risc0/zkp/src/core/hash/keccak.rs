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

//! The `"keccak-256"` hash suite: Keccak-256 (the EVM's `KECCAK256`, original `0x01` padding)
//! with one-byte domain tags, so an EVM verifier computes every hash with one opcode.
//!
//! | Function | Definition |
//! |---|---|
//! | digest words | 32 output bytes; word i = LE u32 of bytes 4i..4i+4 |
//! | [HashFn::hash_elem_slice] | `keccak256(0x00 ‖ pack(e))` over the canonical values ([pack]) |
//! | [HashFn::hash_ext_elem_slice] | the same over the 4 sub-elements of each extension element |
//! | [HashFn::hash_pair] | `keccak256(0x01 ‖ a ‖ b)` |
//! | RNG | `s = keccak256("RISC0-KECCAK-RNG-V1")`; `mix(d)`: `s = keccak256(0x02 ‖ s ‖ d)`, counter and buffer reset; blocks `keccak256(0x03 ‖ s ‖ BE64(ctr))`, 8 LE words each |
//! | proof of work | `keccak256(0x04 ‖ s ‖ BE64(n))`, valid when its first `bits` bits (MSB first) are zero; `n = hi·2³² + lo` with `hi, lo < P` |
//! | `0x05` | reserved for the registry's per-query digest |
//!
//! Frozen by the vectors in `risc0/zkp/testdata/keccak256-suite-vectors.txt`, which an
//! independent model (`keccak256-suite-model.py`) generates from the definitions above.

use alloc::{boxed::Box, sync::Arc, vec::Vec};

use rand_core::{impls, RngCore};
use risc0_core::field::{
    baby_bear::{BabyBear, BabyBearElem, BabyBearExtElem, P},
    Elem, ExtElem,
};

use super::{HashFn, HashSuite, Rng, RngFactory};
use crate::core::digest::Digest;

/// The suite's name, as receipts and verifier contexts carry it.
pub const KECCAK_SUITE_NAME: &str = "keccak-256";

/// Domain tag of [HashFn::hash_elem_slice] and [HashFn::hash_ext_elem_slice].
pub const TAG_ELEMS: u8 = 0x00;
/// Domain tag of [HashFn::hash_pair].
pub const TAG_PAIR: u8 = 0x01;
/// Domain tag of the RNG's `mix`.
pub const TAG_MIX: u8 = 0x02;
/// Domain tag of the RNG's output blocks.
pub const TAG_BLOCK: u8 = 0x03;
/// Domain tag of the proof-of-work hash, at every PoW site.
pub const TAG_POW: u8 = 0x04;
/// Reserved for the registry encoding's per-query digest (not used by the STARK itself).
pub const TAG_REGISTRY_DIGEST: u8 = 0x05;

/// The RNG's initial state is the Keccak-256 of this string.
pub const RNG_SEED: &[u8] = b"RISC0-KECCAK-RNG-V1";

const RATE: usize = 136;

/// Keccak-256 with the original `0x01` padding (the EVM's `KECCAK256`, not SHA3-256).
pub fn keccak256(msg: &[u8]) -> [u8; 32] {
    let mut st = [0u64; 25];
    let mut chunks = msg.chunks_exact(RATE);
    for blk in &mut chunks {
        for (i, lane) in blk.chunks_exact(8).enumerate() {
            st[i] ^= u64::from_le_bytes(lane.try_into().unwrap());
        }
        keccak::f1600(&mut st);
    }
    let rem = chunks.remainder();
    let mut last = [0u8; RATE];
    last[..rem.len()].copy_from_slice(rem);
    last[rem.len()] ^= 0x01;
    last[RATE - 1] ^= 0x80;
    for (i, lane) in last.chunks_exact(8).enumerate() {
        st[i] ^= u64::from_le_bytes(lane.try_into().unwrap());
    }
    keccak::f1600(&mut st);
    let mut out = [0u8; 32];
    for (i, lane) in st.iter().take(4).enumerate() {
        out[8 * i..8 * i + 8].copy_from_slice(&lane.to_le_bytes());
    }
    out
}

/// The packing of [HashFn::hash_elem_slice]: canonical values in order, each full group of 8 as
/// the 31-byte big-endian `Σⱼ e₈ₗ₊ⱼ·Pʲ` (< P⁸ < 2²⁴⁸), the r < 8 left over as big-endian u32s.
///
/// # Panics
///
/// On a value that is not canonical (≥ P): its packing would equal another slice's.
pub fn pack(vals: &[u32], out: &mut Vec<u8>) {
    if let Some(v) = vals.iter().find(|&&v| v >= P) {
        panic!("keccak::pack: value {v} is not below P");
    }
    pack_canonical(vals, out)
}

/// [pack] of values the caller has made canonical (the hash functions' `as_u32` decodes).
fn pack_canonical(vals: &[u32], out: &mut Vec<u8>) {
    let p = P as u128;
    let mut groups = vals.chunks_exact(8);
    for g in &mut groups {
        // Horner from the top digit: acc = ((g7·P + g6)·P + …)·P + g0, as 4 LE u64 limbs.
        let mut acc = [0u64; 4];
        for &digit in g.iter().rev() {
            debug_assert!(digit < P);
            let mut carry = digit as u128;
            for limb in acc.iter_mut() {
                let v = (*limb as u128) * p + carry;
                *limb = v as u64;
                carry = v >> 64;
            }
            debug_assert_eq!(carry, 0);
        }
        let mut be = [0u8; 32];
        for (i, limb) in acc.iter().enumerate() {
            be[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
        }
        debug_assert_eq!(be[0], 0);
        out.extend_from_slice(&be[1..]);
    }
    for v in groups.remainder() {
        out.extend_from_slice(&v.to_be_bytes());
    }
}

/// The hash of canonical values (the callers decode field elements with `as_u32`).
fn hash_canonical(vals: &[u32]) -> Digest {
    let mut buf = Vec::with_capacity(1 + 31 * (vals.len() / 8) + 4 * 7);
    buf.push(TAG_ELEMS);
    pack_canonical(vals, &mut buf);
    Digest::from(keccak256(&buf))
}

/// The proof-of-work hash `keccak256(0x04 ‖ s ‖ BE64(n))` of transcript state `s` and nonce `n`.
pub fn pow_hash(s: &[u8; 32], n: u64) -> [u8; 32] {
    let mut msg = [0u8; 41];
    msg[0] = TAG_POW;
    msg[1..33].copy_from_slice(s);
    msg[33..41].copy_from_slice(&n.to_be_bytes());
    keccak256(&msg)
}

/// Whether the first `bits` bits of `h`, read MSB first from its bytes, are zero. Proofs of work
/// are at most 64 bits wide ([crate::params::StarkParams::is_supported]): a wider `bits` is never
/// met.
pub fn pow_ok(h: &[u8; 32], bits: u32) -> bool {
    if bits > 64 {
        return false;
    }
    if bits == 0 {
        return true;
    }
    u64::from_be_bytes(h[0..8].try_into().unwrap()) >> (64 - bits) == 0
}

/// A nonce `n = hi·2³² + lo` as the two seal words `[hi, lo]`, if both are below P.
pub fn nonce_words(n: u64) -> Option<[u32; 2]> {
    let (hi, lo) = ((n >> 32) as u32, n as u32);
    (hi < P && lo < P).then_some([hi, lo])
}

/// The nonce of the two seal words `[hi, lo]`, if both are below P.
pub fn nonce_from_words(hi: u32, lo: u32) -> Option<u64> {
    (hi < P && lo < P).then_some(((hi as u64) << 32) | lo as u64)
}

/// Whether `n` is a valid proof of work of `bits` bits for state `s`: both nonce words below P
/// and [pow_ok] of its [pow_hash].
pub fn pow_valid(s: &[u8; 32], bits: u32, n: u64) -> bool {
    nonce_words(n).is_some() && pow_ok(&pow_hash(s, n), bits)
}

/// The `"keccak-256"` [HashSuite]. CPU only (no GPU HAL implements it).
pub struct KeccakHashSuite;

impl KeccakHashSuite {
    /// Create the suite.
    pub fn new_suite() -> HashSuite<BabyBear> {
        HashSuite {
            name: KECCAK_SUITE_NAME.into(),
            hashfn: Arc::new(KeccakHashFn),
            rng: Arc::new(KeccakRngFactory),
        }
    }
}

struct KeccakHashFn;

impl HashFn<BabyBear> for KeccakHashFn {
    fn hash_pair(&self, a: &Digest, b: &Digest) -> Box<Digest> {
        let mut buf = [0u8; 65];
        buf[0] = TAG_PAIR;
        buf[1..33].copy_from_slice(a.as_bytes());
        buf[33..65].copy_from_slice(b.as_bytes());
        Box::new(Digest::from(keccak256(&buf)))
    }

    fn hash_elem_slice(&self, slice: &[BabyBearElem]) -> Box<Digest> {
        let vals: Vec<u32> = slice.iter().map(|e| e.as_u32()).collect();
        Box::new(hash_canonical(&vals))
    }

    fn hash_ext_elem_slice(&self, slice: &[BabyBearExtElem]) -> Box<Digest> {
        let vals: Vec<u32> = slice
            .iter()
            .flat_map(|x| x.subelems().iter().map(|e| e.as_u32()))
            .collect();
        Box::new(hash_canonical(&vals))
    }
}

struct KeccakRngFactory;

impl RngFactory<BabyBear> for KeccakRngFactory {
    fn new_rng(&self) -> Box<dyn Rng<BabyBear> + Send> {
        Box::new(KeccakRng::new())
    }
}

/// The suite's Fiat-Shamir RNG (see the module table).
#[derive(Clone, Debug)]
pub struct KeccakRng {
    s: [u8; 32],
    ctr: u64,
    buf: [u8; 32],
    pos: usize,
}

impl KeccakRng {
    /// A fresh RNG, `s = keccak256("RISC0-KECCAK-RNG-V1")`.
    pub fn new() -> Self {
        Self {
            s: keccak256(RNG_SEED),
            ctr: 0,
            buf: [0; 32],
            pos: 8,
        }
    }

    /// The transcript state `s`.
    pub fn state(&self) -> [u8; 32] {
        self.s
    }
}

impl Default for KeccakRng {
    fn default() -> Self {
        Self::new()
    }
}

impl Rng<BabyBear> for KeccakRng {
    fn mix(&mut self, val: &Digest) {
        let mut m = [0u8; 65];
        m[0] = TAG_MIX;
        m[1..33].copy_from_slice(&self.s);
        m[33..65].copy_from_slice(val.as_bytes());
        self.s = keccak256(&m);
        self.ctr = 0;
        self.pos = 8;
    }

    fn random_bits(&mut self, bits: usize) -> u32 {
        let w = self.next_u32();
        if bits >= 32 {
            w
        } else {
            w & ((1u32 << bits) - 1)
        }
    }

    fn random_elem(&mut self) -> BabyBearElem {
        BabyBearElem::random(self)
    }

    fn random_ext_elem(&mut self) -> BabyBearExtElem {
        BabyBearExtElem::random(self)
    }

    fn pow_state(&self) -> Option<[u8; 32]> {
        Some(self.s)
    }
}

impl RngCore for KeccakRng {
    fn next_u32(&mut self) -> u32 {
        if self.pos == 8 {
            let mut m = [0u8; 41];
            m[0] = TAG_BLOCK;
            m[1..33].copy_from_slice(&self.s);
            m[33..41].copy_from_slice(&self.ctr.to_be_bytes());
            self.buf = keccak256(&m);
            self.ctr += 1;
            self.pos = 0;
        }
        let w = u32::from_le_bytes(self.buf[4 * self.pos..4 * self.pos + 4].try_into().unwrap());
        self.pos += 1;
        w
    }

    fn next_u64(&mut self) -> u64 {
        impls::next_u64_via_u32(self)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        impls::fill_bytes_via_next(self, dest);
    }
}

#[cfg(test)]
mod tests;
