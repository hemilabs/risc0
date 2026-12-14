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

//! `risc0-evm-model`: a Rust model of the Solidity verifier of the Keccak identity stage
//! (risc0-full-plan §4, §5, App. B.3, C.1–C.6, F.2), not published (`publish = false`). It is
//! test tooling, and zk-miner's release builds link its codec ([codec]: the seal's encoding for
//! Facts and the watcher's decode) and its verdict with Facts' checks (the default [facts::Opts]);
//! the knobs that ablate checks or force refused encodings need the `test-hooks` feature, which
//! only its tests enable.
//!
//! It mirrors the Solidity structure rather than the Rust verifier's: the registry encoding
//! CST-R with multiproofs ([codec]); the session split ([facts::Facts::open_session] over the
//! 14,384-byte fixed part, [facts::Facts::verify_queries] per chunk); the helper split
//! (checker, final polynomial, Merkle, DEEP/FRI) and its check order; packed extension
//! elements in the per-query digests and the blob; the arity-8 round; and the errors the
//! contracts raise, reported with the failing transaction ([facts::Verdict]). Its trace
//! ([trace]) uses the keys of `risc0_zkp::verify::trace`, so the two compare value by value.
//!
//! Not mirrored: gas, CREATE2 and code-hash checks (no verdict depends on them for a fixed
//! deployment), and the 8-way split of the constraint polynomial into parts (one interpreter
//! over the same DEF gives the same `result`).

/// Whether this build has a test hook on, in this crate (`test-hooks`: the ablated checks and
/// forced encodings) or in risc0-zkp under it ([risc0_zkp::TEST_HOOKS]): features only tests
/// enable, or the same cfg set another way. A release binary that links the codec can assert
/// that it is false.
pub const TEST_HOOKS: bool = cfg!(feature = "test-hooks") || risc0_zkp::TEST_HOOKS;

pub mod circuit;
pub mod codec;
pub mod consts;
pub mod facts;
pub mod field;
pub mod hash;
pub mod seal;
pub mod table;
pub mod trace;

use codec::{Refusal, Session};
use facts::{Opts, Verdict};
use table::CodeTable;
use trace::Trace;

/// Encodes a Rust seal (LE words) with `plan` and runs the session; an encoder refusal is
/// returned as the error.
pub fn verify_seal(
    words: &[u32],
    table: &CodeTable,
    plan: &str,
    opts: Opts,
) -> (Result<Verdict, anyhow::Error>, Trace) {
    let mut tr = Trace::default();
    let sess = match codec::encode_session(words, table, plan) {
        Ok(s) => s,
        Err(e) => {
            tr.site = Some(format!("{e}"));
            return (Err(e), tr);
        }
    };
    let v = facts::run_session(table, opts, &sess.fixed, &sess.chunks, &mut tr);
    (Ok(v), tr)
}

/// Runs an encoded session.
pub fn verify_session(sess: &Session, table: &CodeTable, opts: Opts) -> (Verdict, Trace) {
    let mut tr = Trace::default();
    let v = facts::run_session(table, opts, &sess.fixed, &sess.chunks, &mut tr);
    (v, tr)
}

/// Whether an error is an encoder refusal (rather than an I/O or plan error).
pub fn is_refusal(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Refusal>().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests enable `test-hooks` (and risc0-zkp's hooks), and the constant says so.
    #[test]
    fn test_hooks_constant_follows_the_features() {
        assert!(TEST_HOOKS);
        assert!(risc0_zkp::TEST_HOOKS);
    }

    #[test]
    fn embedded_constants() {
        assert_eq!(facts::state0(), consts::STATE0);
        assert_eq!(circuit::ntaps(), consts::NTAPS);
        assert_eq!(circuit::TAPS.combo_taps.len() + 1, 21);
        assert_eq!(
            facts::Revert::PowError(0).selector(),
            [0xa7, 0x81, 0x19, 0x68]
        );
        assert_eq!(
            facts::Revert::FoldMismatch(0, 0).selector(),
            [0x4f, 0x79, 0xc6, 0x27]
        );
    }
}
