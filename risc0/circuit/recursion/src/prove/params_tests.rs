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

//! The STARK parameters a prover or verifier takes are exactly their info string's, with the
//! kind of hash suite their generation pairs with (`RISC0_STARK:k1__` with `"keccak-256"`):
//! the transcript absorbs only the info string, so a parameter set changed under the k1 label
//! would otherwise prove and verify as k1.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Arc,
};

use risc0_zkp::{
    adapter::TapsProvider,
    core::hash::{keccak::KeccakHashSuite, poseidon2::Poseidon2HashSuite, HashSuite},
    field::baby_bear::BabyBear,
    hal::cpu::CpuHal,
    params::StarkParams,
    prove::Prover,
    verify::{verify, verify_with_params, VerificationError},
};

use super::{hal::cpu::CpuCircuitHal, RecursionProverImpl};
use crate::CIRCUIT;

/// k1's label with weakened values: is_supported() holds, the transcript would be seeded the
/// same.
fn weak_k1() -> StarkParams {
    let mut p = StarkParams::K1;
    p.queries = 1;
    p.query_pow_bits = 0;
    p.site_a_pow_bits = 0;
    p.site_b_pow_bits = 0;
    p.lde_inv_rate = 4;
    assert!(p.is_supported());
    p
}

fn keccak() -> HashSuite<BabyBear> {
    KeccakHashSuite::new_suite()
}

fn poseidon2() -> HashSuite<BabyBear> {
    Poseidon2HashSuite::new_suite()
}

/// The Keccak suite under the Poseidon2 suite's name.
fn keccak_as_poseidon2() -> HashSuite<BabyBear> {
    let mut s = keccak();
    s.name = "poseidon2".into();
    s
}

/// The Poseidon2 suite under the Keccak suite's name.
fn poseidon2_as_keccak() -> HashSuite<BabyBear> {
    let mut s = poseidon2();
    s.name = "keccak-256".into();
    s
}

#[test]
fn verifier_refuses_params_other_than_their_info_strings() {
    // Any seal: the parameters are checked before it is read.
    let seal = vec![0u32; 64];
    let open = |p: &StarkParams, suite: &HashSuite<BabyBear>| {
        catch_unwind(AssertUnwindSafe(|| {
            verify_with_params(p, &CIRCUIT, suite, &seal, |_, _| Ok(()))
        }))
        .expect("no panic")
    };
    assert_eq!(
        open(&weak_k1(), &keccak()),
        Err(VerificationError::ReceiptFormatError)
    );
    let mut pow65 = StarkParams::K1;
    pow65.query_pow_bits = 65;
    assert_eq!(
        open(&pow65, &keccak()),
        Err(VerificationError::ReceiptFormatError)
    );
    // The pairing: k1 only with "keccak-256", v1 never with it.
    assert_eq!(
        open(&StarkParams::K1, &poseidon2()),
        Err(VerificationError::InvalidHashSuite)
    );
    assert_eq!(
        open(&StarkParams::V1, &keccak()),
        Err(VerificationError::InvalidHashSuite)
    );
    assert_eq!(
        verify(&CIRCUIT, &keccak(), &seal, |_, _| Ok(())),
        Err(VerificationError::InvalidHashSuite)
    );
    // The pairing is by the suite's RNG as well as its name: a relabelled suite is refused
    // before the seal is read.
    assert_eq!(
        open(&StarkParams::V1, &keccak_as_poseidon2()),
        Err(VerificationError::InvalidHashSuite)
    );
    assert_eq!(
        verify(&CIRCUIT, &keccak_as_poseidon2(), &seal, |_, _| Ok(())),
        Err(VerificationError::InvalidHashSuite)
    );
    assert_eq!(
        open(&StarkParams::K1, &poseidon2_as_keccak()),
        Err(VerificationError::InvalidHashSuite)
    );
    // The pinned pairs read the seal (and fail on its zeros).
    assert_ne!(
        open(&StarkParams::K1, &keccak()),
        Err(VerificationError::InvalidHashSuite)
    );
    assert_ne!(
        open(&StarkParams::V1, &poseidon2()),
        Err(VerificationError::InvalidHashSuite)
    );
}

#[test]
fn provers_refuse_params_other_than_their_info_strings() {
    let taps = CIRCUIT.get_taps();
    let zkp = |suite: HashSuite<BabyBear>, p: StarkParams| {
        let hal = CpuHal::new(suite);
        catch_unwind(AssertUnwindSafe(|| {
            Prover::new_with_params(&hal, taps, p);
        }))
        .is_ok()
    };
    assert!(zkp(keccak(), StarkParams::K1));
    assert!(zkp(poseidon2(), StarkParams::V1));
    assert!(!zkp(keccak(), weak_k1()));
    assert!(!zkp(keccak(), StarkParams::V1));
    assert!(!zkp(poseidon2(), StarkParams::K1));
    assert!(!zkp(keccak_as_poseidon2(), StarkParams::V1));
    assert!(!zkp(poseidon2_as_keccak(), StarkParams::K1));

    let recursion = |suite: HashSuite<BabyBear>, p: StarkParams| {
        catch_unwind(AssertUnwindSafe(|| {
            RecursionProverImpl::new_with_params(
                Arc::new(CpuHal::new(suite)),
                Arc::new(CpuCircuitHal),
                p,
            );
        }))
        .is_ok()
    };
    assert!(recursion(keccak(), StarkParams::K1));
    assert!(recursion(poseidon2(), StarkParams::V1));
    assert!(!recursion(keccak(), weak_k1()));
    assert!(!recursion(keccak(), StarkParams::V1));
    assert!(!recursion(poseidon2(), StarkParams::K1));
    assert!(!recursion(keccak_as_poseidon2(), StarkParams::V1));
    assert!(!recursion(poseidon2_as_keccak(), StarkParams::K1));
}

/// A control ID is computed under the protocol its suite pairs with: `compute_control_id` with
/// the `"keccak-256"` suite gives the k1 code root a Keccak identity stage seal commits to
/// (`KECCAK_IDENTITY_CONTROL_ID` for identity.zkr), as `compute_control_id_with_params` under
/// k1 does, and the latter refuses parameters that do not pair with the suite.
#[test]
fn control_ids_follow_the_suites_protocol() {
    use crate::{
        control_id_keccak256::{KECCAK_IDENTITY_CONTROL_ID, KECCAK_IDENTITY_PO2},
        prove::zkr::get_zkr,
    };

    let program = get_zkr("identity.zkr", KECCAK_IDENTITY_PO2).unwrap();
    assert_eq!(
        program.compute_control_id(keccak()).unwrap(),
        KECCAK_IDENTITY_CONTROL_ID
    );
    assert_eq!(
        program
            .compute_control_id_with_params(keccak(), &StarkParams::K1)
            .unwrap(),
        KECCAK_IDENTITY_CONTROL_ID
    );
    for (suite, params) in [
        (keccak(), StarkParams::V1),
        (poseidon2(), StarkParams::K1),
        (keccak_as_poseidon2(), StarkParams::V1),
        (poseidon2_as_keccak(), StarkParams::K1),
    ] {
        let name = suite.name.clone();
        assert!(
            program
                .compute_control_id_with_params(suite, &params)
                .is_err(),
            "{name} under {}",
            params.info
        );
    }
}
