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

#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(rustdoc::broken_intra_doc_links)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

pub mod adapter;
pub mod core;
#[cfg(feature = "fault-injection")]
pub mod fault;
#[cfg(feature = "prove")]
pub mod hal;
pub mod layout;
mod merkle;
pub mod params;
#[cfg(feature = "prove")]
pub mod prove;
pub mod taps;
pub mod verify;

pub use risc0_core::field;

pub const MIN_CYCLES_PO2: usize = 13;
pub const MIN_CYCLES: usize = 1 << MIN_CYCLES_PO2; // 8K
pub const MAX_CYCLES_PO2: usize = 24;
pub const MAX_CYCLES: usize = 1 << MAX_CYCLES_PO2; // 16M

/// 50 FRI queries is sufficient to achieve our security target of 97 bits (conjectured security)
pub const QUERIES: usize = 50;
pub const ZK_CYCLES: usize = 1024; // TODO: Ideally we'd compute ZK_CYCLES programmatically
pub const MIN_PO2: usize = core::log2_ceil(1 + ZK_CYCLES);

/// Inverse of Reed-Solomon Expansion Rate
pub const INV_RATE: usize = 4;

/// The number of parts the constraint quotient (the check polynomial, degree < 4n) is split
/// into: [QUOTIENT_SPLIT] · EXT_SIZE check columns, evaluated at `z^QUOTIENT_SPLIT`. Fixed for
/// every [params::StarkParams]; the LDE rate is separate ([params::StarkParams::lde_inv_rate]),
/// although the default protocol's equals it.
pub const QUOTIENT_SPLIT: usize = 4;

const FRI_FOLD_PO2: usize = 4;

/// FRI folding factor is 2 ^ FRI_FOLD_PO2
pub const FRI_FOLD: usize = 1 << FRI_FOLD_PO2;

/// FRI continues until the degree of the FRI polynomial reaches FRI_MIN_DEGREE
const FRI_MIN_DEGREE: usize = 256;

/// Whether this build of the crate has a test hook on (`fault-injection`, `trace` or
/// `circuit_debug`), features that only tests enable: a release binary can assert that it is
/// false (`.github/scripts/check-test-hooks-off.sh` checks the release builds' features).
pub const TEST_HOOKS: bool = cfg!(any(
    feature = "fault-injection",
    feature = "trace",
    feature = "circuit_debug"
));
