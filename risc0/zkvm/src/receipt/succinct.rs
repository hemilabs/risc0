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

use alloc::{
    collections::{BTreeSet, VecDeque},
    format,
    string::{String, ToString},
    vec::Vec,
};

use anyhow::bail;
use borsh::{BorshDeserialize, BorshSerialize};
use derive_more::Debug;
use risc0_binfmt::{read_sha_halfs, tagged_struct, Digestible};
use risc0_circuit_keccak::KECCAK_CONTROL_ROOT;
use risc0_circuit_recursion::{
    control_id::{ALLOWED_CONTROL_ROOT, MIN_LIFT_PO2, POSEIDON2_CONTROL_IDS, SHA256_CONTROL_IDS},
    control_id_keccak256::{
        KECCAK_IDENTITY_CONTROL_ID, KECCAK_IDENTITY_CONTROL_ROOT, KECCAK_IDENTITY_PO2,
    },
    CircuitImpl, CIRCUIT,
};
use risc0_core::field::baby_bear::{BabyBear, BabyBearElem};
use risc0_zkp::{
    adapter::{CircuitInfo, ProtocolInfo, K1_PROOF_SYSTEM_INFO, PROOF_SYSTEM_INFO},
    core::{
        digest::Digest,
        hash::{
            hash_suite_from_name,
            keccak::{KeccakHashSuite, KECCAK_SUITE_NAME},
            sha::Sha256,
            HashFn,
        },
    },
    params::StarkParams,
    verify::VerificationError,
};
use serde::{Deserialize, Serialize};

use crate::{
    claim::Unknown,
    receipt::{
        merkle::{MerkleGroup, MerkleProof, ALLOWED_CODE_MERKLE_DEPTH},
        VerifierContext,
    },
    sha, MaybePruned,
};

/// Number of rows to use for the recursion circuit witness as a power of 2.
pub const RECURSION_PO2: usize = 18;

/// A succinct receipt, produced via recursion, proving the execution of the zkVM with a [STARK].
///
/// Using recursion, a [CompositeReceipt][crate::CompositeReceipt] can be compressed to form a
/// [SuccinctReceipt]. In this way, a constant sized proof can be generated for arbitrarily long
/// computations, and with an arbitrary number of segments linked via composition.
///
/// [STARK]: https://dev.risczero.com/terminology#stark
#[derive(Clone, Debug, Serialize, Deserialize, BorshSerialize, BorshDeserialize)]
#[cfg_attr(test, derive(PartialEq))]
#[non_exhaustive]
pub struct SuccinctReceipt<Claim> {
    /// The cryptographic seal of this receipt. This seal is a STARK proving an execution of the
    /// recursion circuit.
    #[debug("{} bytes", self.get_seal_bytes().len())]
    pub seal: Vec<u32>,

    /// The control ID of this receipt, identifying the recursion program that was run (e.g. lift,
    /// join, or resolve).
    pub control_id: Digest,

    /// Claim containing information about the computation that this receipt proves.
    ///
    /// The standard claim type is [ReceiptClaim][crate::ReceiptClaim], which represents a RISC-V
    /// zkVM execution.
    pub claim: MaybePruned<Claim>,

    /// Name of the hash function used to create this receipt.
    pub hashfn: String,

    /// A digest of the verifier parameters that can be used to verify this receipt.
    ///
    /// Acts as a fingerprint to identify differing proof system or circuit versions between a
    /// prover and a verifier. It is not intended to contain the full verifier parameters, which must
    /// be provided by a trusted source (e.g. packaged with the verifier code).
    pub verifier_parameters: Digest,

    /// Merkle inclusion proof for control_id against the control root for this receipt.
    pub control_inclusion_proof: MerkleProof,
}

impl<Claim> SuccinctReceipt<Claim> {
    /// Verify the integrity of this receipt, ensuring the claim is attested
    /// to by the seal.
    pub fn verify_integrity(&self) -> Result<(), VerificationError>
    where
        Claim: risc0_binfmt::Digestible + core::fmt::Debug,
    {
        self.verify_integrity_with_context(&VerifierContext::default())
    }

    /// Verify the integrity of this receipt, ensuring the claim is attested
    /// to by the seal.
    pub fn verify_integrity_with_context(
        &self,
        ctx: &VerifierContext,
    ) -> Result<(), VerificationError>
    where
        Claim: risc0_binfmt::Digestible + core::fmt::Debug,
    {
        let params = ctx.succinct_verifier_parameters.as_ref().ok_or_else(|| {
            trace_fail("params");
            VerificationError::VerifierParametersMissing
        })?;

        if params.digest::<sha::Impl>() != self.verifier_parameters {
            trace_fail("params");
            return Err(VerificationError::VerifierParametersMismatch {
                expected: params.digest::<sha::Impl>(),
                received: self.verifier_parameters,
            });
        }

        // Check that the proof system and circuit info strings match what is implemented by this
        // function. Info strings are used a version identifiers. This verify implementation
        // supports two proof systems: the default one, and k1 for the Keccak identity stage.
        // Every STARK parameter comes from the context's info string, never from the receipt
        // (whose verifier parameters digest must equal the context's, above).
        let stark_params = StarkParams::for_info(&params.proof_system_info).ok_or_else(|| {
            trace_fail("params");
            VerificationError::ProofSystemInfoMismatch {
                expected: if self.hashfn == KECCAK_SUITE_NAME {
                    K1_PROOF_SYSTEM_INFO
                } else {
                    PROOF_SYSTEM_INFO
                },
                received: params.proof_system_info,
            }
        })?;
        // Each generation pairs with one kind of hash suite: k1 receipts use "keccak-256" and no
        // other receipt does.
        if let Err(e) = stark_params.check(&self.hashfn) {
            tracing::debug!(
                "receipt hash function {} under {}: {e}",
                self.hashfn,
                params.proof_system_info
            );
            trace_fail("suite");
            return Err(VerificationError::InvalidHashSuite);
        }
        if params.circuit_info != CircuitImpl::CIRCUIT_INFO {
            trace_fail("params");
            return Err(VerificationError::CircuitInfoMismatch {
                expected: CircuitImpl::CIRCUIT_INFO,
                received: params.circuit_info,
            });
        }

        let suite = ctx.suites.get(&self.hashfn).ok_or_else(|| {
            trace_fail("suite");
            VerificationError::InvalidHashSuite
        })?;

        let keccak_identity = *stark_params == StarkParams::K1;
        let check_code = |po2: u32, &control_id: &Digest| -> Result<(), VerificationError> {
            // Every recursion program runs with a trace of exactly 2^RECURSION_PO2 rows, and a
            // control ID commits to the code of a program at that size. The one program of the
            // k1 protocol (the Keccak identity stage) runs at KECCAK_IDENTITY_PO2 instead, which
            // check_keccak_identity_code requires below.
            if !keccak_identity && po2 as usize != RECURSION_PO2 {
                tracing::debug!("succinct receipt seal has po2 {po2}, expected {RECURSION_PO2}");
                return Err(VerificationError::InvalidProof);
            }

            // Ensure that the control_id decoded from the seal matches the one in the
            // SuccinctReceipt metadata.
            if control_id != self.control_id {
                return Err(VerificationError::ControlVerificationError { control_id });
            }

            // The k1 protocol proves one program at one po2, as the on-chain verifier pins
            // both.
            if keccak_identity {
                return check_keccak_identity_code(
                    po2,
                    &control_id,
                    &self.control_inclusion_proof,
                    &params.control_root,
                    suite.hashfn.as_ref(),
                );
            }

            self.control_inclusion_proof
                .verify(&control_id, &params.control_root, suite.hashfn.as_ref())
                .map_err(|_| {
                    tracing::debug!(
                        "failed to verify control inclusion proof for {control_id} against root {} with {}",
                        params.control_root,
                        suite.name,
                    );
                    VerificationError::ControlVerificationError {
                        control_id
                    }
                })
        };

        // Verify the receipt itself is correct, and therefore the encoded globals are
        // reliable.
        risc0_zkp::verify::verify_with_params(
            stark_params,
            &CIRCUIT,
            suite,
            &self.seal,
            check_code,
        )?;

        // The statement the seal proves: its inner control root and its claim digest.
        let output_hash = seal_statement(
            &self.seal,
            &params.inner_control_root.unwrap_or(params.control_root),
        )?;
        if output_hash != self.claim.digest::<sha::Impl>() {
            trace_fail("statement(claim)");
            tracing::debug!(
                "succinct receipt claim does not match the output digest: claim: {:#?}, digest expected: {output_hash:?}",
                self.claim,
            );
            return Err(VerificationError::JournalDigestMismatch);
        }
        // Everything passed
        Ok(())
    }

    /// Return the seal for this receipt, as a vector of bytes.
    pub fn get_seal_bytes(&self) -> Vec<u8> {
        self.seal.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Number of bytes used by the seal for this receipt.
    pub fn seal_size(&self) -> usize {
        core::mem::size_of_val(self.seal.as_slice())
    }

    #[cfg(feature = "prove")]
    pub(crate) fn control_root(&self) -> anyhow::Result<Digest> {
        let hash_suite = hash_suite_from_name(&self.hashfn)
            .ok_or_else(|| anyhow::anyhow!("unsupported hash function: {}", self.hashfn))?;
        self.control_inclusion_proof
            .checked_root(&self.control_id, hash_suite.hashfn.as_ref())
    }

    #[cfg(feature = "prove")]
    pub(crate) fn to_assumption(
        &self,
        erase_control_root: bool,
    ) -> anyhow::Result<crate::Assumption>
    where
        Claim: risc0_binfmt::Digestible,
    {
        Ok(crate::Assumption {
            claim: self.claim.digest::<sha::Impl>(),
            control_root: match erase_control_root {
                false => self.control_root()?,
                true => Digest::ZERO,
            },
        })
    }

    /// Prunes the claim, retaining its digest, and converts into a [SuccinctReceipt] with an unknown
    /// claim type. Can be used to get receipts of a uniform type across heterogeneous claims.
    pub fn into_unknown(self) -> SuccinctReceipt<Unknown>
    where
        Claim: risc0_binfmt::Digestible,
    {
        SuccinctReceipt {
            claim: MaybePruned::Pruned(self.claim.digest::<sha::Impl>()),
            seal: self.seal,
            control_id: self.control_id,
            hashfn: self.hashfn,
            verifier_parameters: self.verifier_parameters,
            control_inclusion_proof: self.control_inclusion_proof,
        }
    }
}

/// The statement a verified recursion seal proves, from its output (the first
/// [CircuitImpl::OUTPUT_SIZE] words): the inner control root in `out[0, 2, .., 14]`, which must be
/// `expected_root` (else [VerificationError::ControlVerificationError], trace site
/// `statement(root)`), and the claim digest as 16 half-words in `out[16..32]` (a word above 16
/// bits is a [VerificationError::ReceiptFormatError], `statement(half)`), which it returns. The
/// odd words of `out[0..16]` are a Poseidon2 digest's padding: identity.zkr constrains each to
/// zero (the stage's proof covers them), and no verifier reads them (this one skips them; the
/// on-chain verifier and risc0-evm-model only require each below P). Call it only on a seal that
/// verified.
fn seal_statement(seal: &[u32], expected_root: &Digest) -> Result<Digest, VerificationError> {
    // Extract the globals from the seal
    let output_elems: &[BabyBearElem] =
        bytemuck::checked::cast_slice(&seal[..CircuitImpl::OUTPUT_SIZE]);
    let mut seal_claim = VecDeque::new();
    for elem in output_elems {
        seal_claim.push_back(elem.as_u32())
    }

    // Read the Poseidon2 control root digest from the first 16 words of the output.
    // NOTE: Implemented recursion programs have two output slots, each of size 16 elems.
    // A SHA2 digest is encoded as 16 half words. Poseidon digests are encoded in 8 elems,
    // but are interspersed with padding to fill out the whole 16 elems.
    let control_root: Digest = seal_claim
        .drain(0..16)
        .enumerate()
        .filter_map(|(i, word)| (i & 1 == 0).then_some(word))
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| VerificationError::ReceiptFormatError)?;

    if control_root != *expected_root {
        trace_fail("statement(root)");
        tracing::debug!(
            "succinct receipt does not match the expected control root: decoded: {:#?}, expected: {:?}",
            control_root,
            expected_root,
        );
        return Err(VerificationError::ControlVerificationError {
            control_id: control_root,
        });
    }

    // Verify the output hash matches that data
    let output_hash = read_sha_halfs(&mut seal_claim).map_err(|_| {
        trace_fail("statement(half)");
        VerificationError::ReceiptFormatError
    })?;
    risc0_zkp::verify::trace_value_with("claim_digest", || hex::encode(output_hash.as_bytes()));
    Ok(output_hash)
}

/// Verifies a Keccak identity stage seal on its own, with no receipt: the whole check
/// [SuccinctReceipt::verify_integrity_with_context] makes under
/// [VerifierContext::keccak_identity], and returns the claim digest the seal proves. This is the
/// seal-level route for a consumer that holds only the seal (a watcher re-verifying an on-chain
/// session, a relayer, `keccak_seal_bytes`' output).
///
/// It verifies `seal` (LE words, as [SuccinctReceipt::seal]) under [StarkParams::K1] with the
/// `"keccak-256"` suite and the stage's code check ([check_keccak_identity_seal_code]: its
/// control ID at po2 17, included in its control root), then reads the statement: the inner
/// control root must be [ALLOWED_CONTROL_ROOT] (the default control root, whose programs the
/// stage re-proves) and the claim digest is returned. A seal of another program, or of
/// identity.zkr over another control tree, is an error. The caller compares the returned digest
/// with the claim it expects (a `ReceiptClaim`'s digest).
pub fn verify_keccak_identity_seal(seal: &[u32]) -> Result<Digest, VerificationError> {
    let params = SuccinctReceiptVerifierParameters::keccak_identity();
    let stark_params = StarkParams::for_info(&params.proof_system_info).ok_or_else(|| {
        trace_fail("params");
        VerificationError::ProofSystemInfoMismatch {
            expected: K1_PROOF_SYSTEM_INFO,
            received: params.proof_system_info,
        }
    })?;
    risc0_zkp::verify::verify_with_params(
        stark_params,
        &CIRCUIT,
        &KeccakHashSuite::new_suite(),
        seal,
        check_keccak_identity_seal_code,
    )?;
    seal_statement(
        seal,
        &params.inner_control_root.unwrap_or(params.control_root),
    )
}

/// The code check of a Keccak identity stage seal ([StarkParams::K1]): the `check_code` that
/// [SuccinctReceipt::verify_integrity_with_context] gives `risc0_zkp::verify::verify_with_params`
/// under k1 (after it compares `code_root` with the receipt's control ID). The k1 protocol
/// proves one program at one po2, as the on-chain verifier pins both: `code_root` must be the
/// stage's control ID ([KECCAK_IDENTITY_CONTROL_ID]) at its po2 ([KECCAK_IDENTITY_PO2]),
/// included as leaf 0 of the depth-8 control group (index 0, `ALLOWED_CODE_MERKLE_DEPTH`
/// siblings) whose root `control_root` is the stage's ([KECCAK_IDENTITY_CONTROL_ROOT]), under
/// `hashfn`. Every failure is a [VerificationError::ControlVerificationError].
///
/// It checks the program only, not the statement: to verify a seal on its own, use
/// [verify_keccak_identity_seal].
pub fn check_keccak_identity_code(
    po2: u32,
    code_root: &Digest,
    control_inclusion_proof: &MerkleProof,
    control_root: &Digest,
    hashfn: &dyn HashFn<BabyBear>,
) -> Result<(), VerificationError> {
    let control_id = *code_root;
    let proof = control_inclusion_proof;
    if control_id != KECCAK_IDENTITY_CONTROL_ID
        || po2 as usize != KECCAK_IDENTITY_PO2
        || proof.index != 0
        || proof.digests.len() != ALLOWED_CODE_MERKLE_DEPTH
        || *control_root != KECCAK_IDENTITY_CONTROL_ROOT
    {
        tracing::debug!(
            "k1 seal with control ID {control_id} at po2 {po2} (inclusion index {}, {} siblings, \
             control root {control_root}); the Keccak identity stage is \
             {KECCAK_IDENTITY_CONTROL_ID} at po2 {KECCAK_IDENTITY_PO2}, index 0, \
             {ALLOWED_CODE_MERKLE_DEPTH} siblings, control root {KECCAK_IDENTITY_CONTROL_ROOT}",
            proof.index,
            proof.digests.len(),
        );
        return Err(VerificationError::ControlVerificationError { control_id });
    }
    proof
        .verify(&control_id, control_root, hashfn)
        .map_err(|_| {
            tracing::debug!(
            "failed to verify control inclusion proof for {control_id} against root {control_root}"
        );
            VerificationError::ControlVerificationError { control_id }
        })
}

/// [check_keccak_identity_code] for a seal alone, with the stage's own inclusion proof and
/// control root under the `"keccak-256"` hash: exactly the zkVM's code check of a Keccak identity
/// stage receipt. It pins the program only: a seal that passes
/// `risc0_zkp::verify::verify_with_params` with it can still state another inner control root,
/// and so a claim no zkVM execution under [ALLOWED_CONTROL_ROOT] produced. To verify a seal on
/// its own, use [verify_keccak_identity_seal], which runs this check and the statement's.
pub fn check_keccak_identity_seal_code(
    po2: u32,
    code_root: &Digest,
) -> Result<(), VerificationError> {
    let hashfn = KeccakHashSuite::new_suite().hashfn;
    let proof = MerkleGroup::new(alloc::vec![KECCAK_IDENTITY_CONTROL_ID])
        .expect("one leaf")
        .get_proof_by_index(0, hashfn.as_ref());
    check_keccak_identity_code(
        po2,
        code_root,
        &proof,
        &KECCAK_IDENTITY_CONTROL_ROOT,
        hashfn.as_ref(),
    )
}

/// Names the failing check in the verifier's trace (`risc0_zkp::verify::trace`), whenever
/// risc0-zkp's `trace` feature is on.
fn trace_fail(site: &'static str) {
    risc0_zkp::verify::trace_fail_site(site);
}

/// Constructs the set of allowed control IDs, given a maximum cycle count as a po2.
pub(crate) fn allowed_control_ids(
    hash_name: impl AsRef<str> + 'static,
    po2_max: usize,
) -> anyhow::Result<impl Iterator<Item = Digest>> {
    // Recursion programs (ZKRs) that are to be included in the allowed set.
    let po2_range = MIN_LIFT_PO2..=usize::min(po2_max, risc0_zkp::MAX_CYCLES_PO2);
    let allowed_zkr_names: BTreeSet<String> = [
        "join.zkr",
        "join_povw.zkr",
        "join_unwrap_povw.zkr",
        "resolve.zkr",
        "resolve_povw.zkr",
        "resolve_unwrap_povw.zkr",
        "identity.zkr",
        "unwrap_povw.zkr",
        "union.zkr",
    ]
    .map(str::to_string)
    .into_iter()
    .chain(po2_range.clone().map(|i| format!("lift_rv32im_v2_{i}.zkr")))
    .chain(po2_range.map(|i| format!("lift_rv32im_v2_povw_{i}.zkr")))
    .collect();

    let zkr_control_ids = match hash_name.as_ref() {
        "sha-256" => SHA256_CONTROL_IDS,
        "poseidon2" => POSEIDON2_CONTROL_IDS,
        _ => bail!(
            "unrecognized hash name for zkr control ids: {}",
            hash_name.as_ref()
        ),
    };

    Ok(allowed_zkr_names.into_iter().map(move |name| {
        *zkr_control_ids
            .iter()
            .find_map(|(zkr_name, digest)| (zkr_name == &name).then_some(digest))
            .expect("zkr name in allowed_zkr_names not found in zkr_control_ids")
    }))
}

/// Constructs the root for the set of allowed control IDs, given a maximum cycle count as a po2.
pub(crate) fn allowed_control_root(
    hash_name: impl AsRef<str> + 'static,
    po2_max: usize,
) -> anyhow::Result<Digest> {
    Ok(
        MerkleGroup::new(allowed_control_ids(hash_name.as_ref().to_string(), po2_max)?.collect())?
            .calc_root(
                hash_suite_from_name(hash_name.as_ref())
                    .unwrap()
                    .hashfn
                    .as_ref(),
            ),
    )
}

/// Verifier parameters used to verify a [SuccinctReceipt].
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct SuccinctReceiptVerifierParameters {
    /// Control root used to verify the control ID binding the executed recursion program.
    pub control_root: Digest,

    /// Control root used to verify the recursive control root in the output of the receipt.
    ///
    /// Usually, this should be set to None, which means it is equal to control_root. It may be set
    /// to a different value than control root when switching hash functions (e.g. recursively
    /// verifying a receipt produced with "poseidon2", producing a new receipt using "sha-256").
    pub inner_control_root: Option<Digest>,

    /// Protocol info string distinguishing the proof system under which the receipt should verify.
    pub proof_system_info: ProtocolInfo,

    /// Protocol info string distinguishing circuit with which the receipt should verify.
    pub circuit_info: ProtocolInfo,
}

impl SuccinctReceiptVerifierParameters {
    /// Construct verifier parameters that will accept receipts with control any of the default
    /// control ID associated with cycle counts as powers of two (po2) up to the given max
    /// inclusive.
    #[stability::unstable]
    pub fn from_max_po2(po2_max: usize) -> Self {
        Self {
            control_root: allowed_control_root("poseidon2", po2_max).unwrap(),
            inner_control_root: None,
            proof_system_info: PROOF_SYSTEM_INFO,
            circuit_info: CircuitImpl::CIRCUIT_INFO,
        }
    }

    /// Construct verifier parameters that will accept receipts with control any of the default
    /// control ID associated with cycle counts of all supported powers of two (po2).
    #[stability::unstable]
    pub fn all_po2s() -> Self {
        Self::from_max_po2(risc0_zkp::MAX_CYCLES_PO2)
    }

    /// Construct verifier parameters that will accept the Keccak identity stage's receipts
    /// (`recursion::identity_keccak`): `identity.zkr` proved with the `"keccak-256"` suite
    /// under `RISC0_STARK:k1__`, re-proving a succinct receipt of the default control root.
    pub fn keccak_identity() -> Self {
        Self {
            control_root: KECCAK_IDENTITY_CONTROL_ROOT,
            inner_control_root: Some(ALLOWED_CONTROL_ROOT),
            proof_system_info: K1_PROOF_SYSTEM_INFO,
            circuit_info: CircuitImpl::CIRCUIT_INFO,
        }
    }

    /// Construct verifier parameters that will accept lifted keccak receipts.
    pub fn for_keccak() -> Self {
        Self {
            control_root: KECCAK_CONTROL_ROOT,
            inner_control_root: None,
            proof_system_info: PROOF_SYSTEM_INFO,
            circuit_info: CircuitImpl::CIRCUIT_INFO,
        }
    }
}

impl Digestible for SuccinctReceiptVerifierParameters {
    /// Hash the [SuccinctReceiptVerifierParameters] to get a digest of the struct.
    fn digest<S: Sha256>(&self) -> Digest {
        tagged_struct::<S>(
            "risc0.SuccinctReceiptVerifierParameters",
            &[
                self.control_root,
                self.inner_control_root.unwrap_or(self.control_root),
                *S::hash_bytes(&self.proof_system_info.0),
                *S::hash_bytes(&self.circuit_info.0),
            ],
            &[],
        )
    }
}

impl Default for SuccinctReceiptVerifierParameters {
    /// Default set of parameters used to verify a [SuccinctReceipt].
    fn default() -> Self {
        Self {
            // ALLOWED_CONTROL_ROOT is a precalculated version of the control root, as calculated
            // by the allowed_control_root function above.
            control_root: ALLOWED_CONTROL_ROOT,
            inner_control_root: None,
            proof_system_info: PROOF_SYSTEM_INFO,
            circuit_info: CircuitImpl::CIRCUIT_INFO,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{allowed_control_root, SuccinctReceiptVerifierParameters, ALLOWED_CONTROL_ROOT};
    use crate::{receipt::DEFAULT_MAX_PO2, sha::Digestible};
    use risc0_zkp::core::digest::digest;

    // Check that the verifier parameters has a stable digest (and therefore a stable value). This
    // struct encodes parameters used in verification, and so this value should be updated if and
    // only if a change to the verifier parameters is expected. Updating the verifier parameters
    // will result in incompatibility with previous versions.
    #[test]
    fn succinct_receipt_verifier_parameters_is_stable() {
        assert_eq!(
            SuccinctReceiptVerifierParameters::default().digest(),
            digest!("d6f799c1857ba2e9471f6eaae59ddea2e2763c2cc9489429ae4ef10b073dd5c2")
        );
    }

    #[test]
    fn allowed_control_root_fn_matches_bootstrap() {
        assert_eq!(
            allowed_control_root("poseidon2", DEFAULT_MAX_PO2).unwrap(),
            ALLOWED_CONTROL_ROOT
        )
    }

    #[test]
    fn allowed_control_root_fn_doesnt_panic() {
        for i in 0..=24 {
            allowed_control_root("poseidon2", i)
                .unwrap_or_else(|_| panic!("allowed_control_root panicked with i = {i}"));
        }
        // When po2_max is greater than 24, this simply returns the same result as 24.
        assert_eq!(
            allowed_control_root("poseidon2", 24).unwrap(),
            allowed_control_root("poseidon2", 25).unwrap(),
        );
    }
}

#[cfg(all(test, feature = "prove"))]
mod keccak_control_root_tests {
    #[test]
    fn keccak_control_root_matches_allowed_ids() {
        use risc0_circuit_keccak::KECCAK_CONTROL_ROOT;
        use risc0_zkp::core::hash::poseidon2::Poseidon2HashSuite;

        let hashfn = Poseidon2HashSuite::new_suite().hashfn;
        // The IDs in the order prove_keccak commits to them.
        let ids = risc0_circuit_keccak::KECCAK_CONTROL_IDS.to_vec();
        let group = crate::receipt::merkle::MerkleGroup::new(ids).unwrap();
        assert_eq!(group.calc_root(hashfn.as_ref()), KECCAK_CONTROL_ROOT);
    }
}
