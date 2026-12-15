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
//! Facts and the watcher's decode) and its verdict with Facts' checks (the default [facts::Opts]).
//! The knobs that ablate checks or force refused encodings (the fields of [facts::Opts] and
//! `codec::Force`, `codec::apply_noncanon` and `codec::regrind`) need the `test-hooks` feature,
//! which only its tests enable; the registry's state ([facts::Facts], [facts::Session]) is
//! read-only outside the crate, so a fact is set only by `open_session` and `verify_queries`.
//!
//! It mirrors the Solidity structure rather than the Rust verifier's: the registry encoding
//! CST-R with multiproofs ([codec]); the session split ([facts::Facts::open_session] over the
//! 14,384-byte fixed part, [facts::Facts::verify_queries] per chunk); the helper split
//! (checker, final polynomial, Merkle, DEEP/FRI) and its check order; packed extension
//! elements in the per-query digests and the blob; the arity-8 round; and the errors the
//! contracts raise, reported with the failing transaction ([facts::Verdict]). Its trace
//! ([trace]) uses the keys of `risc0_zkp::verify::trace`, so the two compare value by value.
//!
//! Not mirrored:
//! - gas, CREATE2 and code-hash checks (no verdict depends on them for a fixed deployment);
//! - the 8-way split of the constraint polynomial into parts (one interpreter over the same DEF
//!   gives the same `result`);
//! - the helper-return binding of plan App. C.3 (a `QV_OK` digest over the helpers' outputs, an
//!   exact `returndatasize`, `HelperCallFailed`) and the top-level-caller check (`NotTopLevel`):
//!   the model calls its helpers in process, so a helper's failure is its own error here;
//! - a DEEP denominator of zero: the model, like the Rust verifier, inverts each DEEP term on its
//!   own (`inv(0) = 0`), where the DEEP/FRI helper inverts their product once (a zero factor
//!   zeroes every term). `z` is drawn after the check root and site A, so a zero denominator has
//!   probability about 2^-91 per draw.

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
use hash::Digest;
use table::CodeTable;
use trace::Trace;

/// Why [verify_seal] did not accept a seal: no fact was set.
#[derive(Debug)]
pub enum SealError {
    /// The encoder refused the seal, or the plan is unknown: no session ran ([is_refusal] tells
    /// an encoder refusal).
    Refused(anyhow::Error),
    /// The session ran and set no fact: its verdict, a [Verdict::Reject] or [Verdict::NoFact]
    /// (never [Verdict::Accept]).
    Rejected(Verdict),
}

impl SealError {
    /// The verdict of the session, if one ran.
    pub fn verdict(&self) -> Option<&Verdict> {
        match self {
            Self::Rejected(v) => Some(v),
            Self::Refused(_) => None,
        }
    }

    /// The encoder's error, if no session ran.
    pub fn refusal(&self) -> Option<&anyhow::Error> {
        match self {
            Self::Refused(e) => Some(e),
            Self::Rejected(_) => None,
        }
    }
}

impl core::fmt::Display for SealError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Refused(e) => write!(f, "{e}"),
            Self::Rejected(v) => write!(f, "the session sets no fact: {}", v.site()),
        }
    }
}

impl std::error::Error for SealError {}

/// Encodes a Rust seal (LE words) with `plan` and runs the session. `Ok` holds the claim digest
/// whose fact the session set, and is returned only then: an encoder refusal and a session that
/// sets no fact are both errors ([SealError], with the verdict). The trace records the run.
pub fn verify_seal(
    words: &[u32],
    table: &CodeTable,
    plan: &str,
    opts: Opts,
) -> (Result<Digest, SealError>, Trace) {
    let mut tr = Trace::default();
    let sess = match codec::encode_session(words, table, plan) {
        Ok(s) => s,
        Err(e) => {
            tr.site = Some(format!("{e}"));
            return (Err(SealError::Refused(e)), tr);
        }
    };
    match facts::run_session(table, opts, &sess.fixed, &sess.chunks, &mut tr) {
        Verdict::Accept { claim } => (Ok(claim), tr),
        v => (Err(SealError::Rejected(v)), tr),
    }
}

/// Runs an encoded session.
pub fn verify_session(sess: &Session, table: &CodeTable, opts: Opts) -> (Verdict, Trace) {
    let mut tr = Trace::default();
    let v = facts::run_session(table, opts, &sess.fixed, &sess.chunks, &mut tr);
    (v, tr)
}

/// Whether an error is an encoder refusal (rather than an I/O or plan error): a [Refusal], or
/// the unbound plan's [codec::WithheldPositionRepeats].
pub fn is_refusal(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Refusal>().is_some()
        || e.downcast_ref::<codec::WithheldPositionRepeats>().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests enable `test-hooks` (and risc0-zkp's hooks), and the constant says so (checked
    /// when the test build compiles).
    #[test]
    fn test_hooks_constant_follows_the_features() {
        const _: () = assert!(TEST_HOOKS && risc0_zkp::TEST_HOOKS);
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
