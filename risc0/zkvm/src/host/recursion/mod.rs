// Copyright 2025 RISC Zero, Inc.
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

//! Prover implementation for the recursion VM.
//!
//! This module contains the recursion programs used with the zkVM.
//! As examples, the [lift], [join], and [resolve] programs are used
//! oto compress a collection of STARK receipts for a composition into
//! a single succinct receipt.
//!
#[cfg(feature = "prove")]
pub(crate) mod prove;
#[cfg(test)]
#[cfg(feature = "prove")]
mod tests;
// GPU builds refuse the `"keccak-256"` suite: only a CPU-only build proves the Keccak identity
// stage. Its tests run there; CUDA, ROCm and Intel builds pin the refusal instead. A Metal build
// chooses its recursion prover at run time, so it runs neither: with Metal recursion on it
// refuses the suite, and with it off (`RISC0_METAL=0` or `RISC0_METAL_SKIP=recursion`) it proves
// the stage with the CPU prover (see `risc0_circuit_recursion::prove::recursion_prover`).
#[cfg(test)]
#[cfg(feature = "prove")]
#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "intel",
    feature = "metal"
)))]
mod tests_keccak;
#[cfg(test)]
#[cfg(any(feature = "cuda", feature = "rocm", feature = "intel"))]
mod tests_keccak_gpu;
#[cfg(test)]
#[cfg(feature = "prove")]
#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "intel",
    feature = "metal"
)))]
mod tests_keccak_injected;

// NOTE: merkle modules is next to receipts because it needs to be compiled for the zkVM, as part
// of SuccinctReceipt, but is logically part of the recursion system.
#[cfg(feature = "prove")]
pub use crate::receipt::merkle::{MerkleGroup, MerkleProof};
pub use risc0_circuit_recursion::control_id::{ALLOWED_CONTROL_IDS, ALLOWED_CONTROL_ROOT};
// Public as `risc0_zkvm::recursion::*`, which only a `prove` build has.
#[cfg(feature = "prove")]
pub use risc0_circuit_recursion::control_id_keccak256::{
    KECCAK_IDENTITY_CONTROL_ID, KECCAK_IDENTITY_CONTROL_ROOT, KECCAK_IDENTITY_PO2,
};

#[cfg(test)]
#[cfg(feature = "prove")]
pub use self::prove::test_zkr;
#[cfg(feature = "prove")]
pub use self::prove::{
    identity_keccak, identity_keccak_with_grinder, identity_keccak_with_pow_start, identity_p254,
    join, join_with_opts, keccak_seal_bytes, lift, lift_with_opts, resolve, Prover,
    UnusableInnerReceipt, KECCAK_IDENTITY_SEAL_BYTES, RECURSION_PO2,
};
#[cfg(feature = "prove")]
pub use risc0_circuit_recursion::prove::Program;
#[cfg(feature = "prove")]
pub use risc0_zkp::prove::pow::{CpuPowGrinder, PowGrinder};
