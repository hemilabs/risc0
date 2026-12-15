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

//! The receipt-level trace sites (`params`, `suite`, `statement(...)`) are named whenever
//! risc0-zkp's `trace` feature is on. An integration test links risc0-zkvm without its own
//! `trace` feature (and without `cfg(test)`), while its dev-dependencies turn on risc0-zkp's.

use risc0_zkp::{
    core::{digest::Digest, hash::keccak::KeccakHashSuite},
    verify::{trace, VerificationError},
};
use risc0_zkvm::{sha::Digestible, MaybePruned, ReceiptClaim, SuccinctReceipt, VerifierContext};

/// A Poseidon2 succinct receipt of the default control root (bincode).
const INNER: &[u8] = include_bytes!("../src/host/recursion/testdata/identity-keccak-inner.bin");

fn inner() -> SuccinctReceipt<ReceiptClaim> {
    bincode::deserialize(INNER).unwrap()
}

fn site(
    receipt: &SuccinctReceipt<ReceiptClaim>,
    ctx: &VerifierContext,
) -> (Result<(), VerificationError>, Option<String>) {
    let (res, t) = trace::with_trace(|| receipt.verify_integrity_with_context(ctx));
    (res, t.site)
}

#[test]
fn receipt_level_sites_are_named_without_the_zkvm_trace_feature() {
    let ctx = VerifierContext::default().with_dev_mode(false);
    let receipt = inner();
    let (res, s) = site(&receipt, &ctx);
    res.unwrap();
    assert_eq!(s, None);

    // `params`: the Keccak context's parameters are not the receipt's.
    let (res, s) = site(&receipt, &VerifierContext::keccak_identity());
    assert!(matches!(
        res,
        Err(VerificationError::VerifierParametersMismatch { .. })
    ));
    assert_eq!(s.as_deref(), Some("params"));

    // `suite`: a context without the receipt's hash suite.
    let mut no_suite = VerifierContext::default().with_dev_mode(false);
    no_suite.suites.remove("poseidon2");
    no_suite
        .suites
        .insert("keccak-256".into(), KeccakHashSuite::new_suite());
    let (res, s) = site(&receipt, &no_suite);
    assert_eq!(res, Err(VerificationError::InvalidHashSuite));
    assert_eq!(s.as_deref(), Some("suite"));

    // `statement(claim)`: another claim digest than the seal's.
    let mut other = receipt.clone();
    other.claim = MaybePruned::Pruned(Digest::from([7u32; 8]));
    assert_ne!(other.claim.digest(), receipt.claim.digest());
    let (res, s) = site(&other, &ctx);
    assert_eq!(res, Err(VerificationError::JournalDigestMismatch));
    assert_eq!(s.as_deref(), Some("statement(claim)"));
}
