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

//! The Keccak identity stage (`identity_keccak`, `RISC0_STARK:k1__`): acceptance and negative
//! tests on the CPU.
//!
//! The proofs replay a recorded one: a checked-in Poseidon2 succinct receipt (the loop guest,
//! 16,384 iterations, 2 segments of po2 16, proved at 5ac79f1c9), a fixed ZK-noise seed, and the
//! query nonce the CPU grinder finds for them, which a test [PowGrinder] checks and returns
//! (sites A and B re-grind deterministically). `record_identity_keccak_nonces` (ignored) grinds
//! them again.

use std::sync::{Arc, LazyLock, Mutex};

use risc0_circuit_recursion::prove::with_noise_seed32;
use risc0_zkp::{
    core::{
        digest::digest,
        hash::keccak::{pow_valid, KeccakHashSuite},
    },
    fault,
    prove::pow::{grind_cpu, PowGrinder},
    verify::VerificationError,
};

use super::{
    identity_keccak, identity_keccak_with_grinder, identity_keccak_with_pow_start,
    keccak_seal_bytes, MerkleGroup, KECCAK_IDENTITY_CONTROL_ID, KECCAK_IDENTITY_CONTROL_ROOT,
    KECCAK_IDENTITY_SEAL_BYTES,
};
use crate::{
    sha::Digestible, ReceiptClaim, SuccinctReceipt, SuccinctReceiptVerifierParameters,
    VerifierContext, ALLOWED_CONTROL_ROOT,
};

/// A Poseidon2 succinct receipt of the default control root (bincode).
const INNER: &[u8] = include_bytes!("testdata/identity-keccak-inner.bin");

/// The ZK-noise seed of the replayed proofs.
const NOISE_SEED: [u8; 32] = *b"keccak-identity-test-noise-seed1";

/// The smallest valid 32-bit query nonce for [INNER] under [NOISE_SEED] (what the CPU grinder
/// returns).
const QUERY_NONCE: u64 = 5_879_238_445;

/// A nonce of [INNER] under [NOISE_SEED] with 31 leading zero bits but not 32 (`I-POW-R`).
const QUERY_NONCE_31: u64 = 233_704_741;

/// Another query PoW start for the same proof, and the first valid nonce from it (what the CPU
/// grinder returns from there; `record_query_nonce_from_start` grinds it again).
const QUERY_POW_START_2: u64 = QUERY_NONCE + 1;
const QUERY_NONCE_2: u64 = 9_529_537_200;

/// SHA-256 of the replayed seal (its LE bytes).
const SEAL_SHA256: &str = "53be86613b2f58c6c811f842c2e8fc3ca3b67e8a45a6fc279694a0b04e9a1cdc";

/// Seal layout (words): the fixed part, then 17 queries of 1,107 words.
const FIXED_WORDS: usize = 3_827;
const QUERY_WORDS: usize = 1_107;
const NONCE_A: usize = 545;
const NONCE_B: usize = 3_183;
const NONCE_QUERY: usize = 3_825;

/// A grinder that returns a recorded nonce, checking it is valid for `bits` (or, with
/// `require_valid` off, that it is valid for `bits - 1` but not for `bits`) and that the prover
/// asked from `start`.
struct Recorded {
    nonce: u64,
    require_valid: bool,
    start: u64,
}

impl PowGrinder for Recorded {
    fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64> {
        assert_eq!(start, self.start, "query PoW start");
        assert_eq!(
            pow_valid(state, bits, self.nonce),
            self.require_valid,
            "recorded nonce {} for {bits} bits",
            self.nonce
        );
        assert!(pow_valid(state, bits - 1, self.nonce));
        Some(self.nonce)
    }
}

fn inner() -> SuccinctReceipt<ReceiptClaim> {
    bincode::deserialize(INNER).unwrap()
}

fn prove_replayed(nonce: u64, require_valid: bool) -> SuccinctReceipt<ReceiptClaim> {
    let grinder = Arc::new(Recorded {
        nonce,
        require_valid,
        start: 0,
    });
    with_noise_seed32(NOISE_SEED, || {
        identity_keccak_with_grinder(&inner(), Some(grinder)).unwrap()
    })
}

static REPLAYED: LazyLock<SuccinctReceipt<ReceiptClaim>> =
    LazyLock::new(|| prove_replayed(QUERY_NONCE, true));

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    hex::encode(sha2::Sha256::digest(bytes))
}

fn verify_keccak(seal: &[u32]) -> Result<(), VerificationError> {
    let mut receipt = REPLAYED.clone();
    receipt.seal = seal.to_vec();
    receipt.verify_integrity_with_context(&VerifierContext::keccak_identity())
}

#[test]
fn keccak_identity_control_root_regenerates() {
    let hashfn = KeccakHashSuite::new_suite().hashfn;
    let group = MerkleGroup::new(vec![KECCAK_IDENTITY_CONTROL_ID]).unwrap();
    let root = group.calc_root(hashfn.as_ref());
    println!("KECCAK_IDENTITY_CONTROL_ROOT = {root}");
    assert_eq!(root, KECCAK_IDENTITY_CONTROL_ROOT);
}

/// The verifier parameters of the Keccak identity stage are constants: a change to any of them
/// changes this digest (as `succinct_receipt_verifier_parameters_is_stable` does for the
/// default ones).
#[test]
fn keccak_identity_verifier_parameters_are_stable() {
    let params = SuccinctReceiptVerifierParameters::keccak_identity();
    assert_eq!(params.control_root, KECCAK_IDENTITY_CONTROL_ROOT);
    assert_eq!(params.inner_control_root, Some(ALLOWED_CONTROL_ROOT));
    assert_eq!(&params.proof_system_info.0, b"RISC0_STARK:k1__");
    println!("keccak_identity() parameters digest = {}", params.digest());
    assert_eq!(
        params.digest(),
        digest!("d6e0fd48297de984071051fadf4d7c9719b0aba40939a43404a3b216b7465b3e")
    );
}

#[test]
fn test_recursion_identity_keccak() {
    let inner = inner();
    inner.verify_integrity().unwrap();
    assert_eq!(inner.control_root().unwrap(), ALLOWED_CONTROL_ROOT);

    let receipt = &*REPLAYED;
    let bytes = keccak_seal_bytes(receipt).unwrap();
    println!(
        "identity_keccak seal: {} words, {} B, sha256 {}",
        receipt.seal.len(),
        bytes.len(),
        sha256_hex(&bytes)
    );
    assert_eq!(bytes.len(), KECCAK_IDENTITY_SEAL_BYTES);
    assert_eq!(bytes.len(), 15_308 + 17 * 4_428);
    assert_eq!(receipt.seal.len(), FIXED_WORDS + 17 * QUERY_WORDS);
    assert_eq!(sha256_hex(&bytes), SEAL_SHA256);
    assert_eq!(receipt.hashfn, "keccak-256");
    assert_eq!(receipt.control_id, KECCAK_IDENTITY_CONTROL_ID);
    assert_eq!(receipt.claim.digest(), inner.claim.digest());
    // po2 17 in the seal (a raw word).
    assert_eq!(receipt.seal[32], 17);

    let ctx = VerifierContext::keccak_identity();
    receipt.verify_integrity_with_context(&ctx).unwrap();

    // The default context rejects it, and the Keccak context rejects the Poseidon2 receipt.
    assert!(matches!(
        receipt.verify_integrity(),
        Err(VerificationError::VerifierParametersMismatch { .. })
    ));
    assert!(matches!(
        inner.verify_integrity_with_context(&ctx),
        Err(VerificationError::VerifierParametersMismatch { .. })
    ));
    // A context whose parameters say k1 but whose suite set lacks keccak-256, and one with the
    // default protocol over the Keccak root, reject it too.
    let no_suite = VerifierContext::default()
        .with_succinct_verifier_parameters(SuccinctReceiptVerifierParameters::keccak_identity());
    assert!(!no_suite.suites.contains_key("keccak-256"));
    assert_eq!(
        receipt.verify_integrity_with_context(&no_suite),
        Err(VerificationError::InvalidHashSuite)
    );
    let mut v1_params = SuccinctReceiptVerifierParameters::keccak_identity();
    v1_params.proof_system_info = risc0_zkp::adapter::PROOF_SYSTEM_INFO;
    let mut relabeled = receipt.clone();
    relabeled.verifier_parameters = v1_params.digest();
    assert!(matches!(
        relabeled.verify_integrity_with_context(
            &VerifierContext::keccak_identity().with_succinct_verifier_parameters(v1_params)
        ),
        Err(VerificationError::ProofSystemInfoMismatch { .. })
    ));
    // Only Keccak identity receipts give seal bytes.
    keccak_seal_bytes(&inner).unwrap_err();
}

/// A word flipped in each region of the seal (both ends of the fixed part, each tree's leaf and
/// path in the first and last query) fails verification.
#[test]
fn test_identity_keccak_rejects_tampered_seals() {
    let honest = &REPLAYED.seal;
    let mut sites: Vec<(String, usize)> = [
        ("out[0]", 0),
        ("out[16] (claim)", 16),
        ("out[31]", 31),
        ("po2", 32),
        ("code top", 33),
        ("data top", 161),
        ("accum top", 289),
        ("check top", 417),
        ("check top end", 544),
        ("coeff_u", 547),
        ("coeff_u end", 3_182),
        ("fri round 1 top", 3_185),
        ("fri round 2 top", 3_313),
        ("fri round 3 top", 3_441),
        ("final coeffs", 3_569),
        ("final coeffs end", 3_824),
    ]
    .iter()
    .map(|(n, w)| (n.to_string(), *w))
    .collect();
    let query_parts = [
        ("accum leaf", 0),
        ("accum path", 12),
        ("code leaf", 148),
        ("code path", 171),
        ("data leaf", 307),
        ("data path", 435),
        ("check leaf", 571),
        ("check path", 587),
        ("fri 1 leaf", 723),
        ("fri 1 path", 787),
        ("fri 2 leaf", 891),
        ("fri 2 path", 955),
        ("fri 3 leaf", 1_027),
        ("fri 3 path", 1_059),
        ("query end", QUERY_WORDS - 1),
    ];
    for q in [0, 16] {
        for (name, at) in query_parts {
            sites.push((
                format!("query {q} {name}"),
                FIXED_WORDS + q * QUERY_WORDS + at,
            ));
        }
    }
    assert_eq!(sites.last().unwrap().1, honest.len() - 1);
    for (name, at) in &sites {
        let mut seal = honest.clone();
        seal[*at] ^= 1;
        let err = verify_keccak(&seal).expect_err(name);
        println!("tampered {name} (word {at}): {err}");
    }
    // A truncated or extended seal fails too.
    verify_keccak(&honest[..honest.len() - 1]).unwrap_err();
    let mut longer = honest.clone();
    longer.push(0);
    verify_keccak(&longer).unwrap_err();
}

/// A wrong nonce at each proof-of-work site fails that site's check; a nonce word >= P is a
/// format error.
#[test]
fn test_identity_keccak_rejects_wrong_nonces() {
    let honest = &REPLAYED.seal;
    for (site, at) in [("A", NONCE_A), ("B", NONCE_B), ("query", NONCE_QUERY)] {
        // The low word + 1 (still below P): the honest nonce is the smallest valid one, so a
        // larger one passes an 8-bit check with probability 2^-8; these do not.
        let mut seal = honest.clone();
        seal[at + 1] += 1;
        let err = verify_keccak(&seal).unwrap_err();
        println!("site {site}: nonce {} -> {err}", seal[at + 1]);
        assert_eq!(err, VerificationError::InvalidProofOfWork { site });
        for word in [at, at + 1] {
            let mut seal = honest.clone();
            seal[word] = risc0_core::field::baby_bear::P;
            assert_eq!(
                verify_keccak(&seal),
                Err(VerificationError::ReceiptFormatError),
                "site {site} word {word} = P"
            );
        }
    }
}

/// `I-POW-R`: a seal whose query nonce has 31 leading zero bits but not 32, with every other
/// part consistent with it. The verifier rejects it at the query site; one with that check
/// ablated accepts it.
#[test]
fn test_identity_keccak_rejects_31_bit_query_nonce() {
    let receipt = fault::with_invalid_nonces_accepted(|| prove_replayed(QUERY_NONCE_31, false));
    let words = [
        receipt.seal[NONCE_QUERY] as u64,
        receipt.seal[NONCE_QUERY + 1] as u64,
    ];
    assert_eq!((words[0] << 32) | words[1], QUERY_NONCE_31);
    let ctx = VerifierContext::keccak_identity();
    assert_eq!(
        receipt.verify_integrity_with_context(&ctx),
        Err(VerificationError::InvalidProofOfWork { site: "query" })
    );
    fault::with_pow_check_ablated("query", || {
        receipt.verify_integrity_with_context(&ctx).unwrap();
    });
    // Ablating another site does not help.
    fault::with_pow_check_ablated("A", || {
        receipt.verify_integrity_with_context(&ctx).unwrap_err();
    });
}

/// Another query PoW start (`Prover::set_query_pow_start`) gives another valid nonce, other
/// positions and another seal of the same claim; the default start 0 gives the replayed seal
/// (`test_recursion_identity_keccak`).
#[test]
fn test_identity_keccak_query_pow_start() {
    let grinder = Arc::new(Recorded {
        nonce: QUERY_NONCE_2,
        require_valid: true,
        start: QUERY_POW_START_2,
    });
    let receipt = with_noise_seed32(NOISE_SEED, || {
        identity_keccak_with_pow_start(&inner(), Some(grinder), QUERY_POW_START_2).unwrap()
    });
    let honest = &REPLAYED.seal;
    let seal = &receipt.seal;
    assert_eq!(seal.len(), honest.len());
    let nonce = ((seal[NONCE_QUERY] as u64) << 32) | seal[NONCE_QUERY + 1] as u64;
    assert_eq!(nonce, QUERY_NONCE_2);
    assert!(QUERY_NONCE_2 > QUERY_NONCE);
    // Everything before the query nonce is the replayed seal's; the queries open other rows.
    assert_eq!(seal[..NONCE_QUERY], honest[..NONCE_QUERY]);
    let differing = (0..17)
        .filter(|q| {
            let r = FIXED_WORDS + q * QUERY_WORDS..FIXED_WORDS + (q + 1) * QUERY_WORDS;
            seal[r.clone()] != honest[r]
        })
        .count();
    println!("start {QUERY_POW_START_2}: nonce {nonce}, {differing} of 17 queries differ");
    assert!(differing >= 16);
    receipt
        .verify_integrity_with_context(&VerifierContext::keccak_identity())
        .unwrap();
    assert_eq!(receipt.claim.digest(), REPLAYED.claim.digest());
}

/// Records [QUERY_NONCE_2]: the first valid query nonce from [QUERY_POW_START_2] for the
/// replayed proof, from the CPU grinder.
#[test]
#[ignore = "searches about 2^32 nonces on the CPU"]
fn record_query_nonce_from_start() {
    #[derive(Default)]
    struct Recorder(Mutex<Option<u64>>);
    impl PowGrinder for Recorder {
        fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64> {
            assert_eq!(start, QUERY_POW_START_2);
            let n = grind_cpu(state, bits, start);
            *self.0.lock().unwrap() = Some(n);
            Some(n)
        }
    }
    let recorder = Arc::new(Recorder::default());
    let t0 = std::time::Instant::now();
    with_noise_seed32(NOISE_SEED, || {
        identity_keccak_with_pow_start(&inner(), Some(recorder.clone()), QUERY_POW_START_2).unwrap()
    });
    let n = recorder.0.lock().unwrap().unwrap();
    println!(
        "QUERY_NONCE_2 = {n} from start {QUERY_POW_START_2} ({:.1} s)",
        t0.elapsed().as_secs_f64()
    );
}

/// A fresh proof: OS noise, the 2^32 query search on the CPU grinder.
#[test]
#[ignore = "searches 2^32 nonces on the CPU (about 45 s on 16 cores)"]
fn test_recursion_identity_keccak_fresh() {
    let inner = inner();
    let t0 = std::time::Instant::now();
    let receipt = identity_keccak(&inner).unwrap();
    println!("fresh identity_keccak: {:.1} s", t0.elapsed().as_secs_f64());
    assert_eq!(
        keccak_seal_bytes(&receipt).unwrap().len(),
        KECCAK_IDENTITY_SEAL_BYTES
    );
    receipt
        .verify_integrity_with_context(&VerifierContext::keccak_identity())
        .unwrap();
}

/// Records [QUERY_NONCE], [QUERY_NONCE_31] and [SEAL_SHA256]: proves [INNER] under [NOISE_SEED]
/// with the CPU grinder (its nonce is the smallest valid one), then searches a 31-bit nonce
/// that is not a 32-bit one from the same transcript state.
#[test]
#[ignore = "searches 2^32 + 2^31 nonces on the CPU"]
fn record_identity_keccak_nonces() {
    #[derive(Default)]
    struct Recorder(Mutex<Option<([u8; 32], u64)>>);
    impl PowGrinder for Recorder {
        fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64> {
            let n = grind_cpu(state, bits, start);
            *self.0.lock().unwrap() = Some((*state, n));
            Some(n)
        }
    }
    let recorder = Arc::new(Recorder::default());
    let t0 = std::time::Instant::now();
    let receipt = with_noise_seed32(NOISE_SEED, || {
        identity_keccak_with_grinder(&inner(), Some(recorder.clone())).unwrap()
    });
    let (state, nonce) = recorder.0.lock().unwrap().unwrap();
    println!(
        "QUERY_NONCE = {nonce} ({:.1} s); SEAL_SHA256 = {}",
        t0.elapsed().as_secs_f64(),
        sha256_hex(&receipt.get_seal_bytes())
    );
    receipt
        .verify_integrity_with_context(&VerifierContext::keccak_identity())
        .unwrap();
    let mut n31 = grind_cpu(&state, 31, 0);
    while pow_valid(&state, 32, n31) {
        n31 = grind_cpu(&state, 31, n31 + 1);
    }
    println!("QUERY_NONCE_31 = {n31}");
}
