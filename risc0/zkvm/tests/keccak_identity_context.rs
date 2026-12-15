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

//! `VerifierContext::keccak_identity()` ignores `RISC0_DEV_MODE`: with the variable set (in this
//! test's own process, where nothing else reads it), the default context accepts a fake receipt
//! and the Keccak identity stage's context rejects it, and every other kind of receipt.

#![cfg(not(feature = "disable-dev-mode"))]

use risc0_zkp::verify::VerificationError;
use risc0_zkvm::{
    sha::{Digest, Digestible},
    FakeReceipt, Groth16Receipt, Groth16ReceiptVerifierParameters, InnerReceipt, Receipt,
    ReceiptClaim, VerifierContext,
};

#[test]
fn keccak_identity_context_ignores_dev_mode() {
    std::env::set_var("RISC0_DEV_MODE", "1");

    let image_id = Digest::from([7u32; 8]);
    let journal = b"journal".to_vec();
    let fake = Receipt::new(
        InnerReceipt::Fake(FakeReceipt::new(ReceiptClaim::ok(
            image_id,
            journal.clone(),
        ))),
        journal.clone(),
    );

    // The variable is in effect: the default context takes the environment's dev mode.
    let default = VerifierContext::default();
    assert!(default.dev_mode());
    fake.verify_with_context(&default, image_id).unwrap();

    let ctx = VerifierContext::keccak_identity();
    assert!(!ctx.dev_mode());
    assert_eq!(
        fake.verify_with_context(&ctx, image_id),
        Err(VerificationError::InvalidProof)
    );
    assert!(ctx.segment_verifier_parameters.is_none());
    assert!(ctx.groth16_verifier_parameters.is_none());
    let groth16 = Receipt::new(
        InnerReceipt::Groth16(Groth16Receipt::new(
            vec![0; 256],
            ReceiptClaim::ok(image_id, journal.clone()).into(),
            Groth16ReceiptVerifierParameters::default().digest(),
        )),
        journal,
    );
    assert_eq!(
        groth16.verify_with_context(&ctx, image_id),
        Err(VerificationError::VerifierParametersMissing)
    );
}
