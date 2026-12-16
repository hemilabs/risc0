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

//! Control IDs of the Keccak identity stage: `identity.zkr` proved with the `"keccak-256"` suite
//! under `RISC0_STARK:k1__` ([risc0_zkp::params::StarkParams::K1]). Kept apart from
//! `control_id.rs`, which the bootstrap regenerates.

use risc0_zkp::core::digest::Digest;
use risc0_zkp::digest;

/// The po2 the Keccak identity stage proves `identity.zkr` at (the other recursion programs
/// prove at 18). The program's code rows must fit `2^17 - ZK_CYCLES`.
pub const KECCAK_IDENTITY_PO2: usize = 17;

/// Control ID of `identity.zkr` at [KECCAK_IDENTITY_PO2] under `"keccak-256"`: the code group's
/// Merkle root at k1's LDE rate 1/16.
pub const KECCAK_IDENTITY_CONTROL_ID: Digest =
    digest!("493156dd21001e549e3d3a1e9d599109af66ad976569ef03f6ecc898e2e8dde1");

/// Root of the control group holding only [KECCAK_IDENTITY_CONTROL_ID] (the zkVM's
/// `MerkleGroup` of depth 8, zero-padded) under `"keccak-256"`: the control root of the
/// Keccak identity stage's verifier parameters.
pub const KECCAK_IDENTITY_CONTROL_ROOT: Digest =
    digest!("62aaba10e854fe3b45204803dbda6b05dc42b46a95feec0bb20a416d629f3e63");

#[cfg(all(test, feature = "prove"))]
mod tests {
    use risc0_zkp::{
        core::hash::{
            keccak::KeccakHashSuite, poseidon2::Poseidon2HashSuite, sha::Sha256HashSuite,
        },
        params::StarkParams,
        ZK_CYCLES,
    };

    use super::*;
    use crate::{
        control_id::{POSEIDON2_CONTROL_IDS, SHA256_CONTROL_IDS},
        prove::zkr::get_zkr,
    };

    fn pinned(ids: &[(&str, Digest)], name: &str) -> Digest {
        ids.iter().find(|(n, _)| *n == name).unwrap().1
    }

    /// The zkr bytes are the pinned ones (their Poseidon2 and SHA-256 IDs), and under them the
    /// Keccak identity control ID is the pinned one. Runs on the CPU HAL in every build.
    #[test]
    fn keccak_identity_control_id_is_anchored() {
        let identity = get_zkr("identity.zkr", 18).unwrap();
        let p2 = identity
            .compute_control_id_with_params(Poseidon2HashSuite::new_suite(), &StarkParams::V1)
            .unwrap();
        assert_eq!(p2, pinned(&POSEIDON2_CONTROL_IDS, "identity.zkr"));
        assert_eq!(
            p2,
            digest!("90e75f00ceb8091492e1a82499d01d01f6ab520f318beb31bccde23311ca5b03")
        );
        let sha = identity
            .compute_control_id_with_params(Sha256HashSuite::new_suite(), &StarkParams::V1)
            .unwrap();
        assert_eq!(sha, pinned(&SHA256_CONTROL_IDS, "identity.zkr"));

        let program = get_zkr("identity.zkr", KECCAK_IDENTITY_PO2).unwrap();
        let rows = program.code_rows();
        let cap = (1 << KECCAK_IDENTITY_PO2) - ZK_CYCLES;
        println!("identity.zkr: {rows} code rows, po2 17 holds {cap}");
        assert!(rows <= cap);
        let keccak = program
            .compute_control_id_with_params(KeccakHashSuite::new_suite(), &StarkParams::K1)
            .unwrap();
        println!("KECCAK_IDENTITY_CONTROL_ID = {keccak}");
        assert_eq!(keccak, KECCAK_IDENTITY_CONTROL_ID);
    }

    /// The control root regenerates from the control ID: the depth-8 control group holding only
    /// it, zero-padded, under `"keccak-256"` (risc0-zkvm's `MerkleGroup::calc_root`).
    #[test]
    fn keccak_identity_control_root_regenerates() {
        let hashfn = KeccakHashSuite::new_suite().hashfn;
        let mut level = vec![Digest::ZERO; 1 << 8];
        level[0] = KECCAK_IDENTITY_CONTROL_ID;
        while level.len() > 1 {
            level = level
                .chunks(2)
                .map(|p| *hashfn.hash_pair(&p[0], &p[1]))
                .collect();
        }
        println!("KECCAK_IDENTITY_CONTROL_ROOT = {}", level[0]);
        assert_eq!(level[0], KECCAK_IDENTITY_CONTROL_ROOT);
    }
}
