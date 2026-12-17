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

//! Proof-of-work grinding for protocols with PoW sites ([crate::params::StarkParams]).
//!
//! A nonce `n = hi·2³² + lo` is valid for transcript state `s` and `bits` when both words are
//! below P and the first `bits` bits of `keccak256(0x04 ‖ s ‖ BE64(n))` are zero
//! ([crate::core::hash::keccak::pow_valid]). Nonces are searched in increasing order of `n`
//! from a start, skipping every `lo ≥ P` and wrapping from the last high word (P − 1) to 0.
//!
//! The query site's search goes to a caller-supplied [PowGrinder] (for example a GPU kernel),
//! from a start the caller chooses (`Prover::set_query_pow_start`, 0 by default, passed on
//! unreduced); the prover re-checks its nonce (any valid nonce is taken, before the start too)
//! and falls back to [CpuPowGrinder] from the same start when it is missing or wrong. Sites A
//! and B (8 bits) always use [grind_cpu] from 0.

use risc0_core::field::baby_bear::P;

#[cfg(target_arch = "x86_64")]
use crate::core::hash::keccak::TAG_POW;
use crate::core::hash::keccak::{pow_ok, pow_valid};

/// A proof-of-work search. Implementations may run anywhere (a GPU, another process); the prover
/// re-checks what they return.
pub trait PowGrinder: Send + Sync {
    /// A valid nonce for state `state` and `bits` bits, searched from `start` (in nonce order,
    /// wrapping mod P in the high word), or `None` to let the prover search on its CPU. `start`
    /// arrives as the caller set it, unreduced (its high word may be P or more: reduce it mod P
    /// as [grind_cpu] does). The prover takes any valid nonce, even one before the start; the
    /// start only steers the search.
    fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64>;
}

/// The default grinder: [grind_cpu] on the rayon pool. It returns the first valid nonce at or
/// after `start`, whatever the thread count.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuPowGrinder;

impl PowGrinder for CpuPowGrinder {
    fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64> {
        Some(grind_cpu(state, bits, start))
    }
}

/// Nonces per scan task.
const CHUNK: u64 = 1 << 13;

/// Nonces per task of a parallel grind, and tasks per pool thread in one of its waves: a wave
/// (≈2M nonces on 16 threads, ≈20 ms) is long against the imbalance of its last tasks, and a hit
/// costs at most the rest of its wave.
const GRIND_CHUNK: u64 = 1 << 12;
const WAVE_CHUNKS_PER_THREAD: u64 = 32;

/// Searches up to this many bits run on the calling thread (sites A and B: ≈2⁸ hashes).
const SERIAL_BITS: u32 = 16;

/// The first nonce at or after `n` whose low word is below P.
fn first_valid_at_or_after(n: u64) -> u64 {
    if (n as u32) < P {
        n
    } else {
        ((n >> 32) + 1) << 32
    }
}

/// Where a search from `start` begins: its high word taken mod P, then the first nonce at or
/// after it whose low word is below P (wrapping past the last high word to 0).
fn search_start(start: u64) -> u64 {
    let n = ((start >> 32) % P as u64) << 32 | (start & 0xffff_ffff);
    first_valid_at_or_after(n) % ((P as u64) << 32)
}

/// The high word after `hi`, wrapping at P (the nonce space is `hi, lo < P`).
fn next_hi(hi: u64) -> u64 {
    (hi + 1) % P as u64
}

/// The first valid nonce at or after `start` in nonce order (see the module docs), wrapping from
/// the last high word (P − 1) to 0; `start`'s high word is taken mod P. From a start below
/// (P − 1)·2³², as every caller's but a wrapping one, that is the smallest valid nonce at or
/// after `start`. Searches of more than 16 bits run on the rayon pool in waves of chunks; within
/// a wave the lowest chunk's first hit wins (never a first-match parallel search), so the result
/// does not depend on the thread count. Every hit is re-checked with the scalar Keccak.
pub fn grind_cpu(state: &[u8; 32], bits: u32, start: u64) -> u64 {
    assert!(bits <= 64);
    let t0 = std::time::Instant::now();
    let mut n = search_start(start);
    let found = if bits <= SERIAL_BITS {
        let mut words = 0u64;
        loop {
            let hi = n >> 32;
            let end = (hi << 32) | P as u64;
            if let Some(hit) = scan(state, n, end - n, bits) {
                break hit;
            }
            words += 1;
            assert!(words <= P as u64, "no valid nonce in the nonce space");
            n = next_hi(hi) << 32;
        }
    } else {
        grind_parallel(state, bits, n)
    };
    assert!(
        pow_valid(state, bits, found),
        "grinder hit failed the re-check"
    );
    tracing::debug!(
        "PoW {bits} bits: nonce {found} ({:.3} s)",
        t0.elapsed().as_secs_f64()
    );
    found
}

fn grind_parallel(state: &[u8; 32], bits: u32, mut n: u64) -> u64 {
    use rayon::prelude::*;
    // Waves of a few chunks per pool thread, so every thread works near the front of the range.
    let wave = WAVE_CHUNKS_PER_THREAD * rayon::current_num_threads() as u64;
    let mut words = 0u64;
    loop {
        let hi = n >> 32;
        let end = (hi << 32) | P as u64;
        let chunks = (end - n).div_ceil(GRIND_CHUNK);
        let mut c0 = 0;
        while c0 < chunks {
            let c1 = (c0 + wave).min(chunks);
            let hit = (c0..c1).into_par_iter().find_map_first(|c| {
                let a = n + c * GRIND_CHUNK;
                scan(state, a, GRIND_CHUNK.min(end - a), bits)
            });
            if let Some(hit) = hit {
                return hit;
            }
            c0 = c1;
        }
        words += 1;
        assert!(words <= P as u64, "no valid nonce in the nonce space");
        n = next_hi(hi) << 32;
    }
}

/// The first nonce in `[n0, n0 + count)` whose hash has `bits` leading zero bits (every nonce in
/// the range must have `lo < P`).
fn scan(state: &[u8; 32], n0: u64, count: u64, bits: u32) -> Option<u64> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        return unsafe { x4::scan(state, n0, count, bits) };
    }
    scan_scalar(state, n0, count, bits)
}

fn scan_scalar(state: &[u8; 32], n0: u64, count: u64, bits: u32) -> Option<u64> {
    (n0..n0 + count).find(|&n| pow_ok(&crate::core::hash::keccak::pow_hash(state, n), bits))
}

/// A benchmark of the CPU grinder's throughput on the current pool: hashes the first `total`
/// nonces (rounded down to whole chunks, all with `hi = 0`) without stopping at a hit. Returns
/// the nonces hashed, the seconds taken and how many had `bits` leading zero bits.
pub fn hash_rate(state: &[u8; 32], total: u64, bits: u32) -> (u64, f64, u64) {
    use rayon::prelude::*;
    let chunks = (total / CHUNK).min(P as u64 / CHUNK);
    let t0 = std::time::Instant::now();
    let hits: u64 = (0..chunks)
        .into_par_iter()
        .map(|c| {
            let (mut n, end) = (c * CHUNK, (c + 1) * CHUNK);
            let mut hits = 0;
            while let Some(hit) = scan(state, n, end - n, bits) {
                hits += 1;
                n = hit + 1;
            }
            hits
        })
        .sum();
    (chunks * CHUNK, t0.elapsed().as_secs_f64(), hits)
}

/// Four Keccak-f[1600] permutations at once (AVX2), over the one-block PoW message
/// `0x04 ‖ s ‖ BE64(n)` (41 bytes).
#[cfg(target_arch = "x86_64")]
mod x4 {
    use std::arch::x86_64::*;

    use super::TAG_POW;

    const RC: [u64; 24] = [
        0x0000000000000001,
        0x0000000000008082,
        0x800000000000808a,
        0x8000000080008000,
        0x000000000000808b,
        0x0000000080000001,
        0x8000000080008081,
        0x8000000000008009,
        0x000000000000008a,
        0x0000000000000088,
        0x0000000080008009,
        0x000000008000000a,
        0x000000008000808b,
        0x800000000000008b,
        0x8000000000008089,
        0x8000000000008003,
        0x8000000000008002,
        0x8000000000000080,
        0x000000000000800a,
        0x800000008000000a,
        0x8000000080008081,
        0x8000000000008080,
        0x0000000080000001,
        0x8000000080008008,
    ];
    const ROT: [u32; 25] = [
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56,
        14,
    ];

    #[inline(always)]
    unsafe fn rotl(x: __m256i, n: u32) -> __m256i {
        if n == 0 {
            return x;
        }
        _mm256_or_si256(
            _mm256_sll_epi64(x, _mm_cvtsi32_si128(n as i32)),
            _mm256_srl_epi64(x, _mm_cvtsi32_si128(64 - n as i32)),
        )
    }

    #[target_feature(enable = "avx2")]
    unsafe fn f1600x4(a: &mut [__m256i; 25]) {
        for rc in RC.iter() {
            let mut c = [_mm256_setzero_si256(); 5];
            for x in 0..5 {
                c[x] = _mm256_xor_si256(
                    _mm256_xor_si256(a[x], a[x + 5]),
                    _mm256_xor_si256(_mm256_xor_si256(a[x + 10], a[x + 15]), a[x + 20]),
                );
            }
            for x in 0..5 {
                let d = _mm256_xor_si256(c[(x + 4) % 5], rotl(c[(x + 1) % 5], 1));
                for y in 0..5 {
                    a[x + 5 * y] = _mm256_xor_si256(a[x + 5 * y], d);
                }
            }
            let mut b = [_mm256_setzero_si256(); 25];
            for x in 0..5 {
                for y in 0..5 {
                    b[y + 5 * ((2 * x + 3 * y) % 5)] = rotl(a[x + 5 * y], ROT[x + 5 * y]);
                }
            }
            for y in 0..5 {
                for x in 0..5 {
                    a[x + 5 * y] = _mm256_xor_si256(
                        b[x + 5 * y],
                        _mm256_andnot_si256(b[(x + 1) % 5 + 5 * y], b[(x + 2) % 5 + 5 * y]),
                    );
                }
            }
            a[0] = _mm256_xor_si256(a[0], _mm256_set1_epi64x(*rc as i64));
        }
    }

    /// The first nonce in `[n0, n0 + count)` with `bits` leading zero bits, four at a time.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scan(state: &[u8; 32], n0: u64, count: u64, bits: u32) -> Option<u64> {
        // The padded block: 0x04 ‖ s ‖ BE64(n) ‖ 0x01 … 0x80. The nonce spans lanes 4 and 5.
        const NONCE_AT: usize = 33;
        let mut msg = [0u8; 136];
        msg[0] = TAG_POW;
        msg[1..NONCE_AT].copy_from_slice(state);
        msg[NONCE_AT + 8] ^= 0x01;
        msg[135] ^= 0x80;
        let mut base = [0u64; 17];
        for (i, lane) in base.iter_mut().enumerate() {
            *lane = u64::from_le_bytes(msg[8 * i..8 * i + 8].try_into().unwrap());
        }
        let mut it = 0;
        while it < count {
            let mut st = [_mm256_setzero_si256(); 25];
            for i in 0..17 {
                st[i] = _mm256_set1_epi64x(base[i] as i64);
            }
            let mut l4 = [0u64; 4];
            let mut l5 = [0u64; 4];
            for k in 0..4 {
                let mut blk = msg;
                blk[NONCE_AT..NONCE_AT + 8].copy_from_slice(&(n0 + it + k as u64).to_be_bytes());
                l4[k] = u64::from_le_bytes(blk[32..40].try_into().unwrap());
                l5[k] = u64::from_le_bytes(blk[40..48].try_into().unwrap());
            }
            st[4] = _mm256_loadu_si256(l4.as_ptr() as *const __m256i);
            st[5] = _mm256_loadu_si256(l5.as_ptr() as *const __m256i);
            f1600x4(&mut st);
            let mut out = [0u64; 4];
            _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, st[0]);
            for (k, lane) in out.iter().enumerate() {
                let n = it + k as u64;
                if n < count && (bits == 0 || lane.swap_bytes() >> (64 - bits) == 0) {
                    return Some(n0 + n);
                }
            }
            it += 4;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::hash::keccak::keccak256;

    /// One nonce at a time from `start` (the reference for the grinders), wrapping at hi = P.
    fn reference(state: &[u8; 32], bits: u32, start: u64) -> u64 {
        let mut n = start;
        loop {
            n = first_valid_at_or_after(n);
            if n >> 32 >= P as u64 {
                n = 0;
            }
            if pow_valid(state, bits, n) {
                return n;
            }
            n += 1;
        }
    }

    #[test]
    fn grinders_return_the_smallest_valid_nonce() {
        for k in 0..64u32 {
            let s = keccak256(&k.to_le_bytes());
            let bits = 6 + k % 7;
            // Starts in the middle of a word, just below P and at the last valid low word.
            for start in [
                0,
                12345,
                (7 << 32) | (P as u64 - 3),
                (9 << 32) | (P as u64 - 1),
                (11 << 32) | P as u64,
            ] {
                let want = reference(&s, bits, start);
                assert_eq!(grind_cpu(&s, bits, start), want, "k {k} start {start}");
                assert_eq!(grind_parallel(&s, bits, search_start(start)), want);
                assert!(scan_scalar(&s, want, 1, bits).is_some());
            }
        }
    }

    #[test]
    fn vector_nonces() {
        // testdata/keccak256-suite-vectors.txt: pow/smallest-*.
        let s = keccak256(b"pow-state");
        assert_eq!(grind_cpu(&s, 8, 0), 196);
        assert_eq!(grind_cpu(&s, 16, 0), 39259);
        assert_eq!(grind_parallel(&s, 16, 0), 39259);
        assert_eq!(grind_cpu(&s, 8, (5 << 32) | (P as u64 - 1)), 25769804008);
    }

    /// A search from the last high word wraps to high word 0, and a start's high word is taken
    /// mod P (App. B.5's and E.2's starts wrap mod P).
    #[test]
    fn grinders_wrap_at_the_last_high_word() {
        let p = P as u64;
        for k in 0..16u32 {
            let s = keccak256(&(k + 1000).to_le_bytes());
            let bits = 10;
            let start = ((p - 1) << 32) | (p - 1 - k as u64);
            let want = reference(&s, bits, start);
            assert_eq!(grind_cpu(&s, bits, start), want, "k {k}");
            assert_eq!(grind_parallel(&s, bits, search_start(start)), want, "k {k}");
            if (0..=k as u64).all(|d| !pow_valid(&s, bits, start + d)) {
                assert_eq!(want >> 32, 0, "k {k}: {want} did not wrap");
            }
            // hi = P + 3 is hi = 3.
            assert_eq!(
                grind_cpu(&s, bits, (p + 3) << 32),
                grind_cpu(&s, bits, 3 << 32)
            );
        }
    }

    #[test]
    fn x4_matches_scalar() {
        let s = keccak256(b"x4");
        for (n0, count) in [(0, 4096), (5, 7), (P as u64 - 9, 9), (1 << 40, 4097)] {
            for bits in [1, 4, 9] {
                assert_eq!(
                    scan(&s, n0, count, bits),
                    scan_scalar(&s, n0, count, bits),
                    "{n0} {count} {bits}"
                );
            }
        }
    }
}
