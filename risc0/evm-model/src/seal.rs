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

//! The Rust seal of the Keccak identity stage (22,646 LE u32 words, §4.1) as fields, and back.
//! Field words stay as the seal's raw (Montgomery) words; the codec converts.

use crate::{
    consts::{Tree, QUERIES, SEAL_FIXED_WORDS, SEAL_QUERY_WORDS, SEAL_WORDS, TREES},
    hash::Digest,
};

/// One opening: the leaf's raw words and its path, bottom-up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opening {
    pub leaf: Vec<u32>,
    pub path: Vec<Digest>,
}

/// A seal's fields in seal order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seal {
    pub out: [u32; 32],
    pub po2: u32,
    pub code_top: Vec<Digest>,
    pub data_top: Vec<Digest>,
    pub accum_top: Vec<Digest>,
    pub check_top: Vec<Digest>,
    pub nonce_a: [u32; 2],
    pub coeff_u: Vec<u32>,
    pub nonce_b: [u32; 2],
    pub fri_tops: [Vec<Digest>; 3],
    pub final_coeffs: Vec<u32>,
    pub nonce_q: [u32; 2],
    /// Per query, the openings in [TREES] order.
    pub queries: Vec<Vec<Opening>>,
}

fn digests(w: &[u32]) -> Vec<Digest> {
    w.chunks_exact(8)
        .map(|c| {
            let mut d = [0u8; 32];
            for (i, x) in c.iter().enumerate() {
                d[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
            }
            d
        })
        .collect()
}

fn words_of_digests(ds: &[Digest]) -> Vec<u32> {
    ds.iter()
        .flat_map(|d| {
            d.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        })
        .collect()
}

/// LE bytes → words (the length must be a multiple of 4).
pub fn words_of(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

pub fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

impl Seal {
    /// Splits a seal of exactly [SEAL_WORDS] words (no range checks).
    pub fn parse(w: &[u32]) -> Option<Seal> {
        if w.len() != SEAL_WORDS {
            return None;
        }
        let r = |a: usize, n: usize| w[a..a + n].to_vec();
        let mut queries = Vec::with_capacity(QUERIES);
        for q in 0..QUERIES {
            let mut o = SEAL_FIXED_WORDS + q * SEAL_QUERY_WORDS;
            let mut opens = Vec::with_capacity(7);
            for t in TREES {
                let lw = t.leaf_words();
                let pl = t.path_len();
                opens.push(Opening {
                    leaf: r(o, lw),
                    path: digests(&w[o + lw..o + lw + 8 * pl]),
                });
                o += lw + 8 * pl;
            }
            debug_assert_eq!(o, SEAL_FIXED_WORDS + (q + 1) * SEAL_QUERY_WORDS);
            queries.push(opens);
        }
        Some(Seal {
            out: w[0..32].try_into().unwrap(),
            po2: w[32],
            code_top: digests(&w[33..161]),
            data_top: digests(&w[161..289]),
            accum_top: digests(&w[289..417]),
            check_top: digests(&w[417..545]),
            nonce_a: [w[545], w[546]],
            coeff_u: r(547, 2636),
            nonce_b: [w[3183], w[3184]],
            fri_tops: [
                digests(&w[3185..3313]),
                digests(&w[3313..3441]),
                digests(&w[3441..3569]),
            ],
            final_coeffs: r(3569, 256),
            nonce_q: [w[3825], w[3826]],
            queries,
        })
    }

    pub fn to_words(&self) -> Vec<u32> {
        let mut w = Vec::with_capacity(SEAL_WORDS);
        w.extend(self.out);
        w.push(self.po2);
        for t in [
            &self.code_top,
            &self.data_top,
            &self.accum_top,
            &self.check_top,
        ] {
            w.extend(words_of_digests(t));
        }
        w.extend(self.nonce_a);
        w.extend(&self.coeff_u);
        w.extend(self.nonce_b);
        for t in &self.fri_tops {
            w.extend(words_of_digests(t));
        }
        w.extend(&self.final_coeffs);
        w.extend(self.nonce_q);
        for q in &self.queries {
            for o in q {
                w.extend(&o.leaf);
                w.extend(words_of_digests(&o.path));
            }
        }
        w
    }

    pub fn opening(&self, q: usize, t: Tree) -> &Opening {
        &self.queries[q][TREES.iter().position(|x| *x == t).unwrap()]
    }
}

/// Where each region of the Rust seal starts (words), for mutation and site attribution.
pub fn query_tree_offset(q: usize, t: Tree) -> usize {
    let mut o = SEAL_FIXED_WORDS + q * SEAL_QUERY_WORDS;
    for x in TREES {
        if x == t {
            return o;
        }
        o += x.leaf_words() + 8 * x.path_len();
    }
    unreachable!()
}
