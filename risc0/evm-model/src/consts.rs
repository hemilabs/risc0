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

//! The constants Facts pins (k1 at po2 17, App. A, §4.1) and the CST-R layout (App. C.1, C.6).

use hex_literal_free::h32;

/// `KECCAK_IDENTITY_CONTROL_ID`: the code root, Facts' `CONTROL_ID`.
pub const CONTROL_ID: [u8; 32] =
    h32("d65f139e939d591f009dcb3c6d8a8cf32203d769911eea913f1bb77d67f2ca52");
/// `ALLOWED_CONTROL_ROOT`: the inner Poseidon2 control root inserted as the even `out[0..16]`
/// words (Facts' `INNER_CONTROL_ROOT`).
pub const INNER_CONTROL_ROOT: [u8; 32] =
    h32("e6feef13db7aed4a731c7b0852de1f5c89b137726073f625d05333184d3a551d");
/// The transcript state after mixing H("RISC0_STARK:k1__") and H("RECURSION:rev1v1"), which
/// Facts embeds (the model recomputes it and checks the constant).
pub const STATE0: [u8; 32] =
    h32("d4e577c0ceed7afed463c6f68d99cd15a8ac46532238354795c07d2cd2e838d8");
pub const K1_INFO: &[u8; 16] = b"RISC0_STARK:k1__";
pub const CIRCUIT_INFO: &[u8; 16] = b"RECURSION:rev1v1";

/// The inserted po2 (17) as the canonical value H(out ‖ po2) hashes (its raw seal word is 17).
pub const PO2: u32 = 17;
pub const PO2_CANON: u32 = 1_950_351_353;

/// k1: rate 1/16, 17 queries, PoW bits at A, B and the query site, FRI arities.
pub const LDE_PO2: u32 = 21;
pub const QUERIES: usize = 17;
pub const ALL_QUERIES: u64 = (1 << QUERIES) - 1;
pub const POW_BITS: [u32; 3] = [8, 8, 32];
pub const ARITIES: [usize; 3] = [16, 16, 8];
pub const FINAL_DEG: usize = 64;

/// Tap and check counts of the recursion circuit.
pub const NTAPS: usize = 643;
pub const CHECK_SIZE: usize = 16;
pub const NCOEFF_U: usize = NTAPS + CHECK_SIZE;
pub const MIX_SIZE: usize = 20;
pub const OUT_SIZE: usize = 32;

/// The fixed part (openSession) and its offsets.
pub const FIXED_LEN: usize = 14_384;
pub const O_OUT: usize = 0;
pub const O_DATA: usize = 96;
pub const O_ACCUM: usize = 608;
pub const O_CHECK: usize = 1_120;
pub const O_NA: usize = 1_632;
pub const O_CU: usize = 1_640;
pub const O_NB: usize = 11_840;
pub const O_FRI: usize = 11_848;
pub const O_FIN: usize = 13_384;
pub const O_NQ: usize = 14_376;
pub const CU_LEN: usize = 10_200;
pub const FIN_LEN: usize = 992;
/// `coeff_u` limb 11 is sent as 16 bytes (< P⁴: `coeff_u[23]` = 0, App. C.2).
pub const CU_SHORT_LIMB: usize = 11;
pub const CU_SHORT_BYTES: usize = 16;
pub const CU_SHORT_DIGITS: usize = 4;
/// The code leaf's limb 0 is sent as 28 bytes (< P⁷: column 7 = 0, App. C.2): (limb, bytes,
/// values kept).
pub const CODE_SHORT: (usize, usize, usize) = (0, 28, 7);

/// Trees in leaf-region order, their leaf words, Merkle depth and packed leaf bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tree {
    Accum,
    Code,
    Data,
    Check,
    Fri0,
    Fri1,
    Fri2,
}

pub const TREES: [Tree; 7] = [
    Tree::Accum,
    Tree::Code,
    Tree::Data,
    Tree::Check,
    Tree::Fri0,
    Tree::Fri1,
    Tree::Fri2,
];

/// The non-code trees in stream order (and the Merkle helper's tree numbers 0..5).
pub const STREAM_TREES: [Tree; 6] = [
    Tree::Accum,
    Tree::Data,
    Tree::Check,
    Tree::Fri0,
    Tree::Fri1,
    Tree::Fri2,
];

impl Tree {
    pub fn name(self) -> &'static str {
        match self {
            Tree::Accum => "accum",
            Tree::Code => "code",
            Tree::Data => "data",
            Tree::Check => "check",
            Tree::Fri0 => "fri0",
            Tree::Fri1 => "fri1",
            Tree::Fri2 => "fri2",
        }
    }

    pub fn from_name(n: &str) -> Option<Tree> {
        TREES.iter().copied().find(|t| t.name() == n)
    }

    /// Field words per leaf.
    pub fn leaf_words(self) -> usize {
        match self {
            Tree::Accum => 12,
            Tree::Code => 23,
            Tree::Data => 128,
            Tree::Check => 16,
            Tree::Fri0 | Tree::Fri1 => 64,
            Tree::Fri2 => 32,
        }
    }

    /// Merkle depth (log₂ of the leaves).
    pub fn depth(self) -> u32 {
        match self {
            Tree::Accum | Tree::Code | Tree::Data | Tree::Check => 21,
            Tree::Fri0 => 17,
            Tree::Fri1 => 13,
            Tree::Fri2 => 10,
        }
    }

    /// Siblings in a Rust path (down to the 16-node top layer, level 4).
    pub fn path_len(self) -> usize {
        self.depth() as usize - 4
    }

    /// The leaf index of a query at main-tree position `pos`.
    pub fn index(self, pos: u32) -> u32 {
        pos & ((1 << self.depth()) - 1)
    }

    /// Packed leaf bytes in the leaf region (code limb 0 as 28 B, App. C.2).
    pub fn leaf_bytes(self) -> usize {
        match self {
            Tree::Accum => 47,
            Tree::Code => 87,
            Tree::Data => 496,
            Tree::Check => 62,
            Tree::Fri0 | Tree::Fri1 => 248,
            Tree::Fri2 => 124,
        }
    }

    /// Offset of the leaf in a query's leaf region.
    pub fn leaf_offset(self) -> usize {
        match self {
            Tree::Accum => 0,
            Tree::Code => 47,
            Tree::Data => 134,
            Tree::Check => 630,
            Tree::Fri0 => 692,
            Tree::Fri1 => 940,
            Tree::Fri2 => 1_188,
        }
    }
}

/// Leaf region bytes per masked query, code siblings sent per query (levels 21..17), and the
/// minimum chunk bytes per query Facts requires.
pub const LEAF_REGION: usize = 1_312;
pub const CODE_SENT: usize = 5;
pub const CODE_SIBS_BYTES: usize = 32 * CODE_SENT;
pub const MIN_CHUNK_PER_QUERY: usize = 1_472;
/// The code table level (level 16: 65,536 digests, entry `pos >> 5`).
pub const CODE_LEVEL: u32 = 16;

/// The session blob (App. C.6): q[17] ‖ pos[17] (BE u32) ‖ z ‖ DEEP mix ‖ 3 fold mixes ‖
/// combo_u[21] (16 B each) ‖ claim digest.
pub const BLOB_LEN: usize = 1_060;
pub const B_POS: usize = 544;
pub const B_SESS: usize = 612;
pub const B_CLAIM: usize = 1_028;

/// The Rust seal: fixed words and words per query (§4.1).
pub const SEAL_FIXED_WORDS: usize = 3_827;
pub const SEAL_QUERY_WORDS: usize = 1_107;
pub const SEAL_WORDS: usize = SEAL_FIXED_WORDS + QUERIES * SEAL_QUERY_WORDS;

mod hex_literal_free {
    /// A 32-byte constant from 64 hex digits, at compile time.
    pub const fn h32(s: &str) -> [u8; 32] {
        let b = s.as_bytes();
        assert!(b.len() == 64);
        let mut out = [0u8; 32];
        let mut i = 0;
        while i < 32 {
            out[i] = (nib(b[2 * i]) << 4) | nib(b[2 * i + 1]);
            i += 1;
        }
        out
    }

    const fn nib(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("hex digit"),
        }
    }
}
