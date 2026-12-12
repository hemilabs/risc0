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

//! The prover-side injected seals of App. F.3 (`risc0_zkp::fault::with_injection`), replayed on
//! the CPU: the checked-in inner receipt and ZK-noise seed of `tests_keccak`, a fault seed per
//! case (derived from its name), and the query nonce the CPU grinder finds for the injected
//! transcript, which a test grinder checks and returns (sites A and B re-grind
//! deterministically). `record_injected_nonces` (ignored) grinds the nonces again.
//!
//! Each case replaces one committed object by another low-degree one before its commitment (or
//! writes a nonce valid only for one bit less, or only before the site's preceding absorb) and
//! leaves the rest honest, so exactly one check fails, at every query where it is per query.

use std::sync::{Arc, Mutex};

use risc0_circuit_recursion::prove::with_noise_seed32;
use risc0_zkp::{
    core::hash::keccak::{keccak256, pow_valid},
    fault::{self, Injection},
    prove::pow::{grind_cpu, PowGrinder},
    verify::{trace, VerificationError},
};

use super::identity_keccak_with_grinder;
use crate::{ReceiptClaim, SuccinctReceipt, VerifierContext};

/// The inner receipt and ZK-noise seed of `tests_keccak`'s replayed seal.
const INNER: &[u8] = include_bytes!("testdata/identity-keccak-inner.bin");
const NOISE_SEED: [u8; 32] = *b"keccak-identity-test-noise-seed1";

/// One injected seal.
pub(crate) struct Case {
    /// App. F.3's name.
    pub name: &'static str,
    pub injection: Injection,
    /// The query nonce the CPU grinder finds from 0 for the injected transcript (for
    /// `I-POW-R`: valid for 31 bits, not 32; for `I-POW-ORD-R`: valid for the state before the
    /// final coefficients' digest).
    pub query_nonce: u64,
    /// The verifier error.
    pub error: VerificationError,
    /// The check that fails first (the verifier trace's site).
    pub site: &'static str,
    /// What the Solidity verifier (and `risc0-evm-model`) reports: the transaction of the
    /// codec's unbound plan that reverts and its error.
    pub solidity: &'static str,
}

pub(crate) const CASES: &[Case] = &[
    Case {
        name: "I-ALI",
        injection: Injection::Ali,
        query_nonce: 4_721_628_202,
        error: VerificationError::InvalidProof,
        site: "ali",
        solidity: "openSession: ConstraintCheck()",
    },
    Case {
        name: "I-DEEP",
        injection: Injection::Deep,
        query_nonce: 65_142_120_961,
        error: VerificationError::InvalidProof,
        site: "deep(0)",
        solidity: "verifyQueries chunk 0: FoldMismatch(0,0)",
    },
    Case {
        name: "I-FOLD-1",
        injection: Injection::Fold(1),
        query_nonce: 27_240_804_571,
        error: VerificationError::InvalidProof,
        site: "fold(1,0)",
        solidity: "verifyQueries chunk 0: FoldMismatch(0,1)",
    },
    Case {
        name: "I-FOLD-2",
        injection: Injection::Fold(2),
        query_nonce: 697_065_315,
        error: VerificationError::InvalidProof,
        site: "fold(2,0)",
        solidity: "verifyQueries chunk 0: FoldMismatch(0,2)",
    },
    Case {
        name: "I-FINAL",
        injection: Injection::Final,
        query_nonce: 1_041_055_649,
        error: VerificationError::InvalidProof,
        site: "final(0)",
        solidity: "verifyQueries chunk 0: BadQuery(its first query)",
    },
    Case {
        name: "I-POW-Z",
        injection: Injection::WeakPow("A"),
        query_nonce: 5_431_939_808,
        error: VerificationError::InvalidProofOfWork { site: "A" },
        site: "pow(A)",
        solidity: "openSession: PowError(0)",
    },
    Case {
        name: "I-POW-B",
        injection: Injection::WeakPow("B"),
        query_nonce: 4_743_611_809,
        error: VerificationError::InvalidProofOfWork { site: "B" },
        site: "pow(B)",
        solidity: "openSession: PowError(1)",
    },
    Case {
        name: "I-POW-R",
        injection: Injection::WeakPow("query"),
        query_nonce: 233_704_741,
        error: VerificationError::InvalidProofOfWork { site: "query" },
        site: "pow(query)",
        solidity: "openSession: PowError(2)",
    },
    Case {
        name: "I-POW-ORD-Z",
        injection: Injection::PowOrder("A"),
        query_nonce: 1_845_732_409,
        error: VerificationError::InvalidProofOfWork { site: "A" },
        site: "pow(A)",
        solidity: "openSession: PowError(0)",
    },
    Case {
        name: "I-POW-ORD-B",
        injection: Injection::PowOrder("B"),
        query_nonce: 966_100_249,
        error: VerificationError::InvalidProofOfWork { site: "B" },
        site: "pow(B)",
        solidity: "openSession: PowError(1)",
    },
    Case {
        name: "I-POW-ORD-R",
        injection: Injection::PowOrder("query"),
        query_nonce: 5_398_852_107,
        error: VerificationError::InvalidProofOfWork { site: "query" },
        site: "pow(query)",
        solidity: "openSession: PowError(2)",
    },
];

/// A case's fault seed: keccak256("risc0-k1-injected-seal/" ‖ name).
pub(crate) fn fault_seed(name: &str) -> [u8; 32] {
    keccak256(format!("risc0-k1-injected-seal/{name}").as_bytes())
}

pub(crate) fn inner() -> SuccinctReceipt<ReceiptClaim> {
    bincode::deserialize(INNER).unwrap()
}

/// Returns the recorded nonce, which must be valid for what the prover asks.
struct Replay(u64);

impl PowGrinder for Replay {
    fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64> {
        assert_eq!(start, 0);
        assert!(
            pow_valid(state, bits, self.0),
            "recorded nonce {} is not valid for {bits} bits",
            self.0
        );
        Some(self.0)
    }
}

pub(crate) fn case(name: &str) -> &'static Case {
    CASES.iter().find(|c| c.name == name).unwrap()
}

/// The injected seal of `c`, replayed with `grinder` searching the query nonce.
fn prove_with(c: &Case, grinder: Arc<dyn PowGrinder>) -> SuccinctReceipt<ReceiptClaim> {
    with_noise_seed32(NOISE_SEED, || {
        fault::with_injection(c.injection, fault_seed(c.name), || {
            identity_keccak_with_grinder(&inner(), Some(grinder)).unwrap()
        })
    })
}

/// The injected seal of `c`, replayed.
pub(crate) fn prove_injected(c: &Case) -> SuccinctReceipt<ReceiptClaim> {
    prove_with(c, Arc::new(Replay(c.query_nonce)))
}

fn check_case(name: &str) {
    let c = case(name);
    let receipt = prove_injected(c);
    assert_eq!(receipt.seal.len(), 3_827 + 17 * 1_107);
    let ctx = VerifierContext::keccak_identity();
    let (res, t) = trace::with_trace(|| receipt.verify_integrity_with_context(&ctx));
    let err = res.unwrap_err();
    println!("{name}: {err} at {:?}", t.site);
    assert_eq!(err, c.error, "{name}");
    assert_eq!(t.site.as_deref(), Some(c.site), "{name}");
    // A PoW case is honest but for that nonce: with that site's check ablated it verifies.
    if let VerificationError::InvalidProofOfWork { site } = c.error {
        fault::with_pow_check_ablated(site, || {
            receipt.verify_integrity_with_context(&ctx).unwrap();
        });
    }
}

#[test]
fn injected_ali() {
    check_case("I-ALI");
}

#[test]
fn injected_deep() {
    check_case("I-DEEP");
}

#[test]
fn injected_fold_1() {
    check_case("I-FOLD-1");
}

#[test]
fn injected_fold_2() {
    check_case("I-FOLD-2");
}

#[test]
fn injected_final() {
    check_case("I-FINAL");
}

#[test]
fn injected_pow_z() {
    check_case("I-POW-Z");
}

#[test]
fn injected_pow_b() {
    check_case("I-POW-B");
}

#[test]
fn injected_pow_r() {
    check_case("I-POW-R");
}

#[test]
fn injected_pow_ord_z() {
    check_case("I-POW-ORD-Z");
}

#[test]
fn injected_pow_ord_b() {
    check_case("I-POW-ORD-B");
}

#[test]
fn injected_pow_ord_r() {
    check_case("I-POW-ORD-R");
}

/// Writes every case's seal (`<case>.seal`, LE words) and `manifest-prover.json` (inner
/// receipt, noise and fault seeds, query nonce, seal SHA-256, the Rust error and site, the
/// Solidity verdict expected) to `RISC0_INJECTED_OUT`.
#[test]
#[ignore = "writes files; set RISC0_INJECTED_OUT"]
fn write_injected_seals() {
    use sha2::Digest as _;
    let out = std::path::PathBuf::from(std::env::var("RISC0_INJECTED_OUT").unwrap());
    std::fs::create_dir_all(&out).unwrap();
    let ctx = VerifierContext::keccak_identity();
    let mut cases = Vec::new();
    for c in CASES {
        let receipt = prove_injected(c);
        let (res, t) = trace::with_trace(|| receipt.verify_integrity_with_context(&ctx));
        let err = res.unwrap_err();
        assert_eq!(t.site.as_deref(), Some(c.site), "{}", c.name);
        let bytes = receipt.get_seal_bytes();
        std::fs::write(out.join(format!("{}.seal", c.name)), &bytes).unwrap();
        cases.push(serde_json::json!({
            "case": c.name,
            "kind": "prover",
            "injection": format!("{:?}", c.injection),
            "seal": format!("{}.seal", c.name),
            "seal_sha256": hex::encode(sha2::Sha256::digest(&bytes)),
            "noise_seed": String::from_utf8_lossy(&NOISE_SEED),
            "fault_seed": hex::encode(fault_seed(c.name)),
            "query_pow_start": 0,
            "query_nonce": c.query_nonce,
            "query_nonce_hi_lo": [c.query_nonce >> 32, c.query_nonce & 0xffff_ffff],
            "rust_error": err.to_string(),
            "rust_site": c.site,
            "solidity": c.solidity,
        }));
        println!("{}: {err} at {}", c.name, c.site);
    }
    let m = serde_json::json!({
        "inner_receipt": "risc0/zkvm/src/host/recursion/testdata/identity-keccak-inner.bin",
        "inner_receipt_sha256": hex::encode(sha2::Sha256::digest(INNER)),
        "fault_seed_rule": "keccak256(\"risc0-k1-injected-seal/\" || case)",
        "cases": cases,
    });
    std::fs::write(
        out.join("manifest-prover.json"),
        serde_json::to_string_pretty(&m).unwrap(),
    )
    .unwrap();
}

/// Records every case's query nonce: proves it with the CPU grinder (from 0) as the query
/// search, printing the nonce it returns.
#[test]
#[ignore = "searches about 2^32 nonces per case on the CPU"]
fn record_injected_nonces() {
    #[derive(Default)]
    struct Recorder(Mutex<Vec<(u32, u64)>>);
    impl PowGrinder for Recorder {
        fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64> {
            let n = grind_cpu(state, bits, start);
            self.0.lock().unwrap().push((bits, n));
            Some(n)
        }
    }
    let only = std::env::var("RISC0_INJECTED_CASES").ok();
    for c in CASES {
        if let Some(only) = &only {
            if !only.split(',').any(|n| n == c.name) {
                continue;
            }
        }
        let recorder = Arc::new(Recorder::default());
        let t0 = std::time::Instant::now();
        prove_with(c, recorder.clone());
        let calls = recorder.0.lock().unwrap().clone();
        println!(
            "RECORDED {} query_nonce {} searches {calls:?} ({:.1} s)",
            c.name,
            calls.last().unwrap().1,
            t0.elapsed().as_secs_f64()
        );
    }
}
