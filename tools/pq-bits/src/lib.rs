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

//! `pq-bits`: the security figures of the Keccak identity stage (`RISC0_STARK:k1__`) and of the
//! RISC Zero chain under it, computed from the pinned inputs.
//!
//! The model ([model]) is a port of RISC Zero's calculator, `risc0_zkp::prove::soundness`,
//! extended with what the k1 stage needs: the protocol's own LDE rate and query count, the three
//! proof-of-work sites of [risc0_zkp::params::StarkParams] (the query site divides the query
//! term, site A the DEEP term, site B the batching term), the FRI fold term summed over the
//! actual arities, a free Johnson parameter m, and the small-field correction of the toy figure.
//! It is generic over the float type: in `f32` with `StarkParams::V1` it performs the vendor's
//! operations in the vendor's order, and the tests require bit-equal results against
//! `risc0_zkp::prove::soundness` for every circuit and po2; the figures are computed in `f64`.
//!
//! The figures take the counts the verifier makes where the vendor's calculator takes the trace
//! columns (the ALI term's degree in `poly_mix`, the DEEP batching's function count; see
//! [model]), read from the circuits' constraint files ([constraints]).
//!
//! The inputs ([inputs]) are the circuits' generated tap files, `StarkParams::V1` and
//! `StarkParams::K1`, the programs under `ALLOWED_CONTROL_ROOT` (the inner root the stage
//! re-proves; each lift program admits the rv32im circuit at its po2) and the assumption roots
//! the guest library names (`KECCAK_CONTROL_ROOT`, the keccak circuit at `KECCAK_PO2_RANGE`).
//! Each end-to-end figure is the minimum over every admitted circuit and po2 and the k1 stage
//! (a per-stage figure: the composition of stages is not proven).
//!
//! [check] holds the pinned figures, label numbers, constants and the confirmed risc0 revision;
//! `pq-bits check` fails when any of them changes, or when a label number exceeds the floor of
//! its exact figure.

pub mod check;
pub mod constraints;
pub mod inputs;
pub mod model;
pub mod taps;
