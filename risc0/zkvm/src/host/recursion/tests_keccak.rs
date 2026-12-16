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
//! 16,384 iterations, 2 segments of po2 16, proved on the 3.2 circuits by
//! `record_identity_keccak_inner`), a fixed ZK-noise seed, and the query nonce the CPU grinder
//! finds for them, which a test [PowGrinder] checks and returns (sites A and B re-grind
//! deterministically). `record_identity_keccak_nonces` and `record_query_nonce_from_start`
//! (ignored) grind them again; `record_k1_seal_vectors` makes the two seal-level vectors.

use std::sync::{Arc, LazyLock, Mutex};

use risc0_circuit_recursion::prove::with_noise_seed32;
use risc0_zkp::{
    core::{
        digest::{digest, Digest},
        hash::{
            keccak::{nonce_words, pow_hash, pow_valid, KeccakHashSuite, KeccakRng},
            poseidon2::Poseidon2HashSuite,
            Rng as _,
        },
    },
    fault,
    params::StarkParams,
    prove::pow::{grind_cpu, PowGrinder},
    verify::{trace, verify_with_params, VerificationError},
};

use super::{
    identity_keccak, identity_keccak_with_grinder, identity_keccak_with_pow_start,
    keccak_seal_bytes, MerkleGroup, UnusableInnerReceipt, KECCAK_IDENTITY_CONTROL_ID,
    KECCAK_IDENTITY_CONTROL_ROOT, KECCAK_IDENTITY_PO2, KECCAK_IDENTITY_SEAL_BYTES,
};
use crate::{
    sha::Digestible, MaybePruned, ReceiptClaim, SuccinctReceipt, SuccinctReceiptVerifierParameters,
    VerifierContext, ALLOWED_CONTROL_ROOT,
};

/// A Poseidon2 succinct receipt of the default control root (bincode).
const INNER: &[u8] = include_bytes!("testdata/identity-keccak-inner.bin");

/// The ZK-noise seed of the replayed proofs.
const NOISE_SEED: [u8; 32] = *b"keccak-identity-test-noise-seed1";

/// The smallest valid 32-bit query nonce for [INNER] under [NOISE_SEED] (what the CPU grinder
/// returns).
const QUERY_NONCE: u64 = 22_392_703_170;

/// A nonce of [INNER] under [NOISE_SEED] with 31 leading zero bits but not 32 (`I-POW-R`).
const QUERY_NONCE_31: u64 = 1_923_677_545;

/// Another query PoW start for the same proof, and the first valid nonce from it (what the CPU
/// grinder returns from there; `record_query_nonce_from_start` grinds it again).
const QUERY_POW_START_2: u64 = QUERY_NONCE + 1;
const QUERY_NONCE_2: u64 = 22_741_127_927;

/// SHA-256 of the replayed seal (its LE bytes).
const SEAL_SHA256: &str = "c7ea6ea3ede1970c063ed6d88816464133eb64290c2e556d902b20c4190889f4";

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

/// [verify_keccak] with the verifier's trace.
fn trace_keccak(seal: &[u32]) -> (Result<(), VerificationError>, trace::Trace) {
    trace::with_trace(|| verify_keccak(seal))
}

/// The 17 query positions of a trace.
fn positions(t: &trace::Trace) -> Vec<u32> {
    (0..17)
        .map(|q| t.get(&format!("q.{q}.pos")).unwrap().parse().unwrap())
        .collect()
}

/// The tests enable the verifier crates' hooks (risc0-zkp's `fault-injection` and `trace`,
/// risc0-circuit-recursion's `fault-injection`), and the constants say so (checked when the test
/// build compiles).
#[test]
fn test_hooks_constants_follow_the_features() {
    const _: () =
        assert!(risc0_zkp::TEST_HOOKS && risc0_circuit_recursion::TEST_HOOKS && crate::TEST_HOOKS);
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
        digest!("6b5320a5732c6e7e13610d85be40d00c106a01f58d98b990a7b2f209c46bf05e")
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
    let (res, t) = trace::with_trace(|| receipt.verify_integrity_with_context(&no_suite));
    assert_eq!(res, Err(VerificationError::InvalidHashSuite));
    assert_eq!(t.site.as_deref(), Some("suite"));
    // A Keccak receipt under the default protocol (its parameters relabeled to match), and the
    // Poseidon2 receipt under k1 (likewise): the suite does not pair with the protocol.
    let mut v1_params = SuccinctReceiptVerifierParameters::keccak_identity();
    v1_params.proof_system_info = risc0_zkp::adapter::PROOF_SYSTEM_INFO;
    let mut relabeled = receipt.clone();
    relabeled.verifier_parameters = v1_params.digest();
    let v1_ctx = VerifierContext::keccak_identity().with_succinct_verifier_parameters(v1_params);
    let (res, t) = trace::with_trace(|| relabeled.verify_integrity_with_context(&v1_ctx));
    assert_eq!(res, Err(VerificationError::InvalidHashSuite));
    assert_eq!(t.site.as_deref(), Some("suite"));
    let mut k1_inner = inner.clone();
    k1_inner.verifier_parameters = SuccinctReceiptVerifierParameters::keccak_identity().digest();
    let mut k1_ctx = VerifierContext::keccak_identity();
    k1_ctx
        .suites
        .insert("poseidon2".into(), Poseidon2HashSuite::new_suite());
    let (res, t) = trace::with_trace(|| k1_inner.verify_integrity_with_context(&k1_ctx));
    assert_eq!(res, Err(VerificationError::InvalidHashSuite));
    assert_eq!(t.site.as_deref(), Some("suite"));
    // An unknown protocol in the context, and receipt parameters other than the context's.
    let mut k2 = SuccinctReceiptVerifierParameters::keccak_identity();
    k2.proof_system_info = risc0_zkp::adapter::ProtocolInfo(*b"RISC0_STARK:k2__");
    let mut k2_receipt = receipt.clone();
    k2_receipt.verifier_parameters = k2.digest();
    let k2_ctx = VerifierContext::keccak_identity().with_succinct_verifier_parameters(k2);
    let (res, t) = trace::with_trace(|| k2_receipt.verify_integrity_with_context(&k2_ctx));
    assert!(matches!(
        res,
        Err(VerificationError::ProofSystemInfoMismatch { .. })
    ));
    assert_eq!(t.site.as_deref(), Some("params"));
    let (res, t) = trace::with_trace(|| inner.verify_integrity_with_context(&ctx));
    assert!(matches!(
        res,
        Err(VerificationError::VerifierParametersMismatch { .. })
    ));
    assert_eq!(t.site.as_deref(), Some("params"));
    // Only Keccak identity receipts give seal bytes.
    keccak_seal_bytes(&inner).unwrap_err();
}

/// The verifier's trace of the replayed seal: every transcript value in transcript order, the
/// recorded nonces, the claim digest, and no failing site.
#[test]
fn test_identity_keccak_trace() {
    let (res, t) = trace_keccak(&REPLAYED.seal);
    res.unwrap();
    assert_eq!(t.site, None);
    let keys: Vec<&str> = t.values.iter().map(|(k, _)| k.as_str()).collect();
    let mut want = vec![
        "out",
        "po2",
        "root.code",
        "root.data",
        "mix",
        "root.accum",
        "poly_mix",
        "root.check",
        "pow.A.state",
        "pow.A.nonce",
        "pow.A.hash",
        "z",
        "hash_u",
        "pow.B.state",
        "pow.B.nonce",
        "pow.B.hash",
        "result",
        "check",
        "deep_mix",
        "combo_u",
        "root.fri0",
        "fri.0.mix",
        "root.fri1",
        "fri.1.mix",
        "root.fri2",
        "fri.2.mix",
        "hash_final",
        "final",
        "pow.query.state",
        "pow.query.nonce",
        "pow.query.hash",
    ]
    .into_iter()
    .map(String::from)
    .collect::<Vec<_>>();
    for q in 0..17 {
        want.push(format!("q.{q}.pos"));
        want.push(format!("q.{q}.deep"));
        for r in 0..3 {
            want.push(format!("q.{q}.goal.{r}"));
        }
        want.push(format!("q.{q}.final"));
    }
    want.push("claim_digest".into());
    assert_eq!(keys, want.iter().map(String::as_str).collect::<Vec<_>>());
    assert_eq!(t.get("po2"), Some("17"));
    assert_eq!(
        t.get("root.code"),
        Some(hex::encode(KECCAK_IDENTITY_CONTROL_ID.as_bytes()).as_str())
    );
    let nonce = format!("{},{}", QUERY_NONCE >> 32, QUERY_NONCE & 0xffff_ffff);
    assert_eq!(t.get("pow.query.nonce"), Some(nonce.as_str()));
    assert_eq!(t.get("mix").unwrap().split(',').count(), 20);
    assert_eq!(t.get("combo_u").unwrap().split(';').count(), 21);
    assert_eq!(t.get("final").unwrap().split(';').count(), 64);
    for q in 0..17 {
        // The last fold's goal is the final polynomial's value.
        assert_eq!(
            t.get(&format!("q.{q}.goal.2")),
            t.get(&format!("q.{q}.final"))
        );
    }
    assert_eq!(t.get("result"), t.get("check"));
    assert_eq!(
        t.get("claim_digest"),
        Some(hex::encode(REPLAYED.claim.digest().as_bytes()).as_str())
    );
    assert_eq!(trace::Trace::from_text(&t.to_text()), Some(t));
}

/// Writes the verifier trace of each seal in `RISC0_TRACE_SEALS` (comma-separated files of LE
/// seal words) to `RISC0_TRACE_OUT/<file stem>.trace`, verifying each in the replayed
/// receipt's place (`RISC0_TRACE_TEMPLATE`, a bincode receipt, for another claim), for the
/// cross-checks against the Python model and `risc0-evm-model`.
#[test]
#[ignore = "writes files; set RISC0_TRACE_SEALS and RISC0_TRACE_OUT"]
fn dump_verifier_traces() {
    let seals = std::env::var("RISC0_TRACE_SEALS").unwrap();
    let out = std::path::PathBuf::from(std::env::var("RISC0_TRACE_OUT").unwrap());
    std::fs::create_dir_all(&out).unwrap();
    let template: SuccinctReceipt<ReceiptClaim> = match std::env::var("RISC0_TRACE_TEMPLATE") {
        Ok(f) => bincode::deserialize(&std::fs::read(f).unwrap()).unwrap(),
        Err(_) => REPLAYED.clone(),
    };
    for path in seals.split(',') {
        let bytes = std::fs::read(path).unwrap();
        let mut receipt = template.clone();
        receipt.seal = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        let (res, t) = trace::with_trace(|| {
            receipt.verify_integrity_with_context(&VerifierContext::keccak_identity())
        });
        let stem = std::path::Path::new(path)
            .file_stem()
            .unwrap()
            .to_string_lossy();
        std::fs::write(out.join(format!("{stem}.trace")), t.to_text()).unwrap();
        println!("{path}: {res:?} site {:?}", t.site);
    }
}

/// A word flipped in each region of the seal (both ends of the fixed part, each tree's leaf and
/// path in the first and last query) fails verification.
#[test]
fn test_identity_keccak_rejects_tampered_seals() {
    let honest = &REPLAYED.seal;
    // (name, word, the failing site the trace names): a change to anything absorbed before a
    // PoW site fails there (V1 finding 4) but for the po2 and the code top layer (checked with
    // the control ID first); an opening fails at its own tree and query.
    let mut sites: Vec<(String, usize, String)> = [
        ("out[0]", 0, "pow(A)"),
        ("out[16] (claim)", 16, "pow(A)"),
        ("out[31]", 31, "pow(A)"),
        ("po2", 32, "control_id"),
        ("code top", 33, "control_id"),
        ("data top", 161, "pow(A)"),
        ("accum top", 289, "pow(A)"),
        ("check top", 417, "pow(A)"),
        ("check top end", 544, "pow(A)"),
        ("coeff_u", 547, "pow(B)"),
        ("coeff_u end", 3_182, "pow(B)"),
        ("fri round 1 top", 3_185, "pow(query)"),
        ("fri round 2 top", 3_313, "pow(query)"),
        ("fri round 3 top", 3_441, "pow(query)"),
        ("final coeffs", 3_569, "pow(query)"),
        ("final coeffs end", 3_824, "pow(query)"),
    ]
    .iter()
    .map(|(n, w, site)| (n.to_string(), *w, site.to_string()))
    .collect();
    let query_parts = [
        ("accum leaf", 0, "accum"),
        ("accum path", 12, "accum"),
        ("code leaf", 148, "code"),
        ("code path", 171, "code"),
        ("data leaf", 307, "data"),
        ("data path", 435, "data"),
        ("check leaf", 571, "check"),
        ("check path", 587, "check"),
        ("fri 1 leaf", 723, "fri0"),
        ("fri 1 path", 787, "fri0"),
        ("fri 2 leaf", 891, "fri1"),
        ("fri 2 path", 955, "fri1"),
        ("fri 3 leaf", 1_027, "fri2"),
        ("fri 3 path", 1_059, "fri2"),
        ("query end", QUERY_WORDS - 1, "fri2"),
    ];
    for q in [0, 16] {
        for (name, at, tree) in query_parts {
            sites.push((
                format!("query {q} {name}"),
                FIXED_WORDS + q * QUERY_WORDS + at,
                format!("merkle({tree},{q})"),
            ));
        }
    }
    assert_eq!(sites.last().unwrap().1, honest.len() - 1);
    for (name, at, site) in &sites {
        let mut seal = honest.clone();
        seal[*at] ^= 1;
        let (res, t) = trace_keccak(&seal);
        let err = res.expect_err(name);
        println!("tampered {name} (word {at}): {err} at {:?}", t.site);
        assert_eq!(t.site.as_deref(), Some(site.as_str()), "{name}");
    }
    // A truncated or extended seal is a format error.
    for seal in [
        &honest[..honest.len() - 1],
        &[honest.as_slice(), &[0]].concat(),
    ] {
        let (res, t) = trace_keccak(seal);
        assert_eq!(res, Err(VerificationError::ReceiptFormatError));
        assert_eq!(t.site.as_deref(), Some("format"));
    }
}

/// Seal layout of the fixed part (words): out, po2, the four group top layers (16 digests each
/// at po2 >= 1), nonce A, `coeff_u` (659 extension elements), nonce B.
const W_PO2: usize = 32;
const W_CODE: usize = 33;
const W_DATA: usize = 161;
const W_ACCUM: usize = 289;
const W_CHECK: usize = 417;

fn digests_of(words: &[u32]) -> Vec<Digest> {
    words
        .chunks_exact(8)
        .map(|c| Digest::from(<[u32; 8]>::try_from(c).unwrap()))
        .collect()
}

fn tree_root(layer: &[Digest]) -> Digest {
    let hashfn = KeccakHashSuite::new_suite().hashfn;
    let mut layer = layer.to_vec();
    while layer.len() > 1 {
        layer = layer
            .chunks_exact(2)
            .map(|p| *hashfn.hash_pair(&p[0], &p[1]))
            .collect();
    }
    layer[0]
}

/// The smallest valid nonce for `bits` at the transcript state, mixed in as the verifier does.
fn grind_site(rng: &mut KeccakRng, bits: u32) -> [u32; 2] {
    let state = rng.state();
    let n = grind_cpu(&state, bits, 0);
    rng.mix(&Digest::from(pow_hash(&state, n)));
    nonce_words(n).unwrap()
}

/// A seal claiming `po2` with the code top layer `code` and the replayed seal's out words and
/// other top layers: sites A and B ground for its own transcript and the constraint check
/// satisfied (one check coefficient solved for `check == result`), so verification passes
/// through site B; the FRI part is zeros up to a zero query nonce.
fn forge_seal(po2: u32, code: &[Digest]) -> Vec<u32> {
    use risc0_circuit_recursion::{CircuitImpl, CIRCUIT};
    use risc0_core::field::{
        baby_bear::{BabyBearElem, BabyBearExtElem},
        Elem as _, ExtElem as _,
    };
    use risc0_zkp::adapter::{CircuitInfo, PolyExt, TapsProvider, K1_PROOF_SYSTEM_INFO};

    let honest = &REPLAYED.seal;
    let k1 = StarkParams::K1;
    let hashfn = KeccakHashSuite::new_suite().hashfn;
    let mut rng = KeccakRng::new();
    rng.mix(&hashfn.hash_elem_slice(&K1_PROOF_SYSTEM_INFO.encode::<BabyBearElem>()));
    rng.mix(&hashfn.hash_elem_slice(&CircuitImpl::CIRCUIT_INFO.encode::<BabyBearElem>()));
    let mut seal = honest[..W_PO2].to_vec();
    seal.push(po2);
    let globals: Vec<BabyBearElem> = seal.iter().map(|&w| BabyBearElem::new_raw(w)).collect();
    rng.mix(&hashfn.hash_elem_slice(&globals));
    for d in code {
        seal.extend_from_slice(d.as_words());
    }
    rng.mix(&tree_root(code));
    seal.extend_from_slice(&honest[W_DATA..W_ACCUM]);
    rng.mix(&tree_root(&digests_of(&honest[W_DATA..W_ACCUM])));
    let mix: Vec<BabyBearElem> = (0..CircuitImpl::MIX_SIZE)
        .map(|_| rng.random_elem())
        .collect();
    seal.extend_from_slice(&honest[W_ACCUM..W_CHECK]);
    rng.mix(&tree_root(&digests_of(&honest[W_ACCUM..W_CHECK])));
    let poly_mix = rng.random_ext_elem();
    seal.extend_from_slice(&honest[W_CHECK..NONCE_A]);
    rng.mix(&tree_root(&digests_of(&honest[W_CHECK..NONCE_A])));
    seal.extend(grind_site(&mut rng, k1.site_a_pow_bits));
    let z = rng.random_ext_elem();
    // Tap values all zero; check coefficient 0 solved for the constraint check.
    let num_taps = CIRCUIT.get_taps().tap_size();
    let eval_u = vec![BabyBearExtElem::ZERO; num_taps];
    let result = CIRCUIT
        .poly_ext(&poly_mix, &eval_u, &[&globals[..W_PO2], &mix])
        .tot;
    let three = BabyBearExtElem::from_subfield(&BabyBearElem::new(3));
    let vanish = (three * z).pow(1 << po2) - BabyBearExtElem::ONE;
    let mut coeff_u = vec![BabyBearExtElem::ZERO; num_taps + 16];
    coeff_u[num_taps] = result * vanish.inv();
    for c in &coeff_u {
        seal.extend(c.subelems().iter().map(|e| e.as_u32_montgomery()));
    }
    rng.mix(&hashfn.hash_ext_elem_slice(&coeff_u));
    seal.extend(grind_site(&mut rng, k1.site_b_pow_bits));
    // FRI top layers, final coefficients and the query nonce: zeros.
    let top = |rows: usize| 8 * (1 << (rows.ilog2() as usize).saturating_sub(1).min(4));
    let (mut domain, mut degree) = (k1.lde_inv_rate << po2, 1usize << po2);
    for arity in k1.fri_round_arities(degree) {
        domain /= arity;
        degree /= arity;
        seal.extend(vec![0; top(domain)]);
    }
    seal.extend(vec![0; 4 * degree + 2]);
    seal
}

/// The po2 and code root the verifier hands to the code check for `seal` (the k1 protocol, no
/// receipt-level check).
fn code_check_input(seal: &[u32]) -> Option<(u32, Digest)> {
    let suite = KeccakHashSuite::new_suite();
    let seen = std::cell::Cell::new(None);
    let _ = verify_with_params(
        &StarkParams::K1,
        &risc0_circuit_recursion::CIRCUIT,
        &suite,
        seal,
        |po2, root| {
            seen.set(Some((po2, *root)));
            Err(VerificationError::InvalidProof)
        },
    );
    seen.get()
}

/// A seal may claim no po2 whose LDE domain outgrows BabyBear's roots of unity: under k1 (rate
/// 1/16) po2 24 needs a 2^28 domain. A seal claiming it, built to pass sites A and B and the
/// constraint check, is a format error at the po2 read (no panic), even under a code check that
/// accepts everything; po2 23 reads.
#[test]
fn test_identity_keccak_rejects_po2_above_the_domain_bound() {
    let code = digests_of(&REPLAYED.seal[W_CODE..W_DATA]);
    let seal = forge_seal(24, &code);
    let suite = KeccakHashSuite::new_suite();
    let open = |seal: &[u32]| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            verify_with_params(
                &StarkParams::K1,
                &risc0_circuit_recursion::CIRCUIT,
                &suite,
                seal,
                |_, _| Ok(()),
            )
        }))
        .expect("no panic")
    };
    assert_eq!(open(&seal), Err(VerificationError::ReceiptFormatError));
    assert_eq!(code_check_input(&seal), None);
    let (res, t) = trace_keccak(&seal);
    assert_eq!(res, Err(VerificationError::ReceiptFormatError));
    assert_eq!(t.site.as_deref(), Some("format"));
    assert_eq!(t.get("po2"), Some("24"));
    // po2 23 fits the domain: it reads and gets to the code check.
    let seal = forge_seal(23, &code);
    assert_eq!(
        code_check_input(&seal),
        Some((23, KECCAK_IDENTITY_CONTROL_ID))
    );
    assert_ne!(open(&seal), Err(VerificationError::ReceiptFormatError));
}

/// The k1 code check takes only the Keccak identity stage's control ID at its po2, with the
/// depth-8, index-0 inclusion proof. A seal of the stage's code root at another po2, or of
/// another node of the control group or of the code tree (each with an inclusion proof that
/// reaches the control root), is refused at the code check; with every pin met, a forged seal
/// gets past it to the query proof of work.
#[test]
fn test_identity_keccak_pins_control_id_and_po2() {
    let hashfn = KeccakHashSuite::new_suite().hashfn;
    let base = REPLAYED.clone();
    let code = digests_of(&base.seal[W_CODE..W_DATA]);
    let root = KECCAK_IDENTITY_CONTROL_ROOT;
    let check = |receipt: &SuccinctReceipt<ReceiptClaim>| {
        trace::with_trace(|| {
            receipt.verify_integrity_with_context(&VerifierContext::keccak_identity())
        })
    };
    let refused = |name: &str, receipt: &SuccinctReceipt<ReceiptClaim>| {
        // The seal's code root and the receipt's control ID agree, and the inclusion proof
        // reaches the control root: only the pins refuse it.
        let (_, seal_root) = code_check_input(&receipt.seal).unwrap();
        assert_eq!(seal_root, receipt.control_id, "{name}");
        assert_eq!(
            receipt
                .control_inclusion_proof
                .root(&receipt.control_id, hashfn.as_ref()),
            root,
            "{name}"
        );
        let (res, t) = check(receipt);
        println!("{name}: {res:?} at {:?}", t.site);
        assert!(
            matches!(res, Err(VerificationError::ControlVerificationError { .. })),
            "{name}: {res:?}"
        );
        assert_eq!(t.site.as_deref(), Some("control_id"), "{name}");
    };

    // Every pin met: past the code check (and sites A, B and the constraint check) to the
    // query proof of work.
    let mut r = base.clone();
    r.seal = forge_seal(KECCAK_IDENTITY_PO2 as u32, &code);
    let (res, t) = check(&r);
    assert_eq!(
        res,
        Err(VerificationError::InvalidProofOfWork { site: "query" })
    );
    assert_eq!(t.site.as_deref(), Some("pow(query)"));

    // The stage's code root at every other po2 up to the bound.
    for po2 in (1..=23).filter(|&p| p != KECCAK_IDENTITY_PO2 as u32) {
        let mut r = base.clone();
        r.seal = forge_seal(po2, &code);
        refused(&format!("po2 {po2}"), &r);
    }
    // The honest seal with only its po2 word changed.
    for po2 in [1, 16, 18, 23] {
        let mut r = base.clone();
        r.seal[W_PO2] = po2;
        refused(&format!("honest seal, po2 word {po2}"), &r);
    }

    // A node of the control group: N4 = the root of [ID, 0 x 15] (a 16-digest code top layer),
    // with the honest proof's top 4 siblings, at po2 21.
    let mut top = vec![Digest::ZERO; 16];
    top[0] = KECCAK_IDENTITY_CONTROL_ID;
    let n4 = tree_root(&top);
    let mut r = base.clone();
    r.seal = forge_seal(21, &top);
    r.control_id = n4;
    r.control_inclusion_proof.digests.drain(0..4);
    refused("control group node N4, 4 siblings", &r);

    // A node of the code tree: c2 = the root of the honest top layer's left half (a po2-0 seal
    // has an 8-digest top layer), with a 9-sibling proof [c3, honest 8].
    let c2 = tree_root(&code[..8]);
    let c3 = tree_root(&code[8..]);
    assert_eq!(*hashfn.hash_pair(&c2, &c3), KECCAK_IDENTITY_CONTROL_ID);
    let mut r = base.clone();
    r.seal = forge_seal(0, &code[..8]);
    r.control_id = c2;
    r.control_inclusion_proof.digests.insert(0, c3);
    refused("code tree node c2, 9 siblings", &r);

    // The honest receipt with another inclusion index whose low 8 bits are 0: the proof still
    // reaches the root, and the receipt is refused.
    let mut r = base.clone();
    r.control_inclusion_proof.index = 256;
    refused("inclusion index 256", &r);
    r.control_inclusion_proof.index = 0;
    check(&r).0.unwrap();
}

/// A control inclusion sibling word at or above P (not a Poseidon2 digest) is an ordinary error
/// on the default path, where Poseidon2's `hash_pair` would assert: in the default context's
/// check, in `control_root`, and under the Keccak context.
#[test]
fn test_unreduced_inclusion_digests_are_errors() {
    let inner = inner();
    let ctx = VerifierContext::default().with_dev_mode(false);
    inner.verify_integrity_with_context(&ctx).unwrap();
    let p = risc0_core::field::baby_bear::P;
    for k in 0..inner.control_inclusion_proof.digests.len() {
        for word in [p, 0x8000_0000, u32::MAX] {
            let mut r = inner.clone();
            r.control_inclusion_proof.digests[k].as_mut_words()[0] = word;
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (r.verify_integrity_with_context(&ctx), r.control_root())
            }));
            let (verified, root) = res.expect("no panic");
            assert!(
                matches!(
                    verified,
                    Err(VerificationError::ControlVerificationError { .. })
                ),
                "sibling {k} word {word:#x}: {verified:?}"
            );
            assert!(root.is_err(), "sibling {k} word {word:#x}");
        }
    }
    // The control ID (the leaf) with a word >= P is refused before the inclusion proof is
    // hashed.
    let mut r = inner.clone();
    r.control_id.as_mut_words()[3] = p;
    r.verify_integrity_with_context(&ctx).unwrap_err();
    r.control_root().unwrap_err();
    // A k1 receipt with the same change: an ordinary error too.
    let kctx = VerifierContext::keccak_identity();
    for k in 0..8 {
        let mut r = REPLAYED.clone();
        r.control_inclusion_proof.digests[k].as_mut_words()[0] = u32::MAX;
        r.verify_integrity_with_context(&kctx).unwrap_err();
    }
}

/// [identity_keccak] refuses, before proving, every inner receipt `identity.zkr` would not
/// re-prove, with [UnusableInnerReceipt] (the input's fault): some of them verify under the
/// default context.
#[test]
fn test_identity_keccak_refuses_unusable_inner_receipts() {
    let inner = inner();
    let ctx = VerifierContext::default().with_dev_mode(false);
    let refused = |name: &str, r: &SuccinctReceipt<ReceiptClaim>, want: UnusableInnerReceipt| {
        let started = std::time::Instant::now();
        let err = identity_keccak(r).unwrap_err();
        println!(
            "{name}: {err} (default context: {:?}; {:?})",
            r.verify_integrity_with_context(&ctx).err(),
            started.elapsed()
        );
        assert_eq!(
            err.downcast_ref::<UnusableInnerReceipt>(),
            Some(&want),
            "{name}"
        );
    };
    let claim = inner.claim.as_value().unwrap().clone();

    // An index with high bits set: the default context reads only the low 8 bits, so it
    // verifies; identity.zkr reads an 8-bit path.
    for high in [1 << 8, 1 << 16, 1 << 31] {
        let index = inner.control_inclusion_proof.index + high;
        let mut r = inner.clone();
        r.control_inclusion_proof.index = index;
        r.verify_integrity_with_context(&ctx).unwrap();
        refused(
            &format!("index {index}"),
            &r,
            UnusableInnerReceipt::InclusionIndex(index),
        );
    }
    // Another number of siblings.
    let mut r = inner.clone();
    r.control_inclusion_proof.digests.pop();
    refused("7 siblings", &r, UnusableInnerReceipt::InclusionDepth(7));
    let mut r = inner.clone();
    r.control_inclusion_proof.digests.push(Digest::ZERO);
    refused("9 siblings", &r, UnusableInnerReceipt::InclusionDepth(9));
    // A sibling word >= P.
    let mut r = inner.clone();
    r.control_inclusion_proof.digests[2].as_mut_words()[5] = u32::MAX;
    refused(
        "sibling word >= P",
        &r,
        UnusableInnerReceipt::InclusionDigest,
    );
    // A reduced but wrong sibling: another control root.
    let mut r = inner.clone();
    r.control_inclusion_proof.digests[2].as_mut_words()[5] ^= 1;
    refused("wrong sibling", &r, UnusableInnerReceipt::ControlRoot);
    // The claim, or its pre-state or post-state, pruned: same digest, so the default context
    // verifies it.
    let mut r = inner.clone();
    r.claim = MaybePruned::Pruned(claim.digest());
    r.verify_integrity_with_context(&ctx).unwrap();
    refused("claim pruned", &r, UnusableInnerReceipt::PrunedClaim);
    let mut pruned = claim.clone();
    pruned.pre = MaybePruned::Pruned(pruned.pre.digest());
    let mut r = inner.clone();
    r.claim = MaybePruned::Value(pruned);
    r.verify_integrity_with_context(&ctx).unwrap();
    refused("pre-state pruned", &r, UnusableInnerReceipt::PrunedState);
    let mut pruned = claim.clone();
    pruned.post = MaybePruned::Pruned(pruned.post.digest());
    let mut r = inner.clone();
    r.claim = MaybePruned::Value(pruned);
    r.verify_integrity_with_context(&ctx).unwrap();
    refused("post-state pruned", &r, UnusableInnerReceipt::PrunedState);
    // Another hash function.
    let mut r = inner.clone();
    r.hashfn = "sha-256".into();
    refused(
        "sha-256",
        &r,
        UnusableInnerReceipt::HashFunction("sha-256".into()),
    );
}

/// The zkVM's k1 code check as public functions: `check_keccak_identity_seal_code` lets a
/// seal-only consumer of `verify_with_params(&StarkParams::K1, ..)` apply exactly the receipt's
/// check. The honest seal verifies with it; a seal of the stage's code root at po2 16, which a
/// control-ID-only check passes through to the query proof of work, is refused at the code
/// check; `check_keccak_identity_code` refuses another inclusion index, depth or control root.
#[test]
fn test_keccak_identity_code_check_for_seals() {
    use crate::{check_keccak_identity_code, check_keccak_identity_seal_code};

    let suite = KeccakHashSuite::new_suite();
    let circuit = &risc0_circuit_recursion::CIRCUIT;
    let seal_only = |seal: &[u32]| {
        trace::with_trace(|| {
            verify_with_params(
                &StarkParams::K1,
                circuit,
                &suite,
                seal,
                check_keccak_identity_seal_code,
            )
        })
    };
    let (res, t) = seal_only(&REPLAYED.seal);
    res.unwrap();
    assert_eq!(t.site, None);

    let code = digests_of(&REPLAYED.seal[W_CODE..W_DATA]);
    let po2_16 = forge_seal(16, &code);
    let id_only = |_: u32, root: &Digest| {
        if *root == KECCAK_IDENTITY_CONTROL_ID {
            Ok(())
        } else {
            Err(VerificationError::ControlVerificationError { control_id: *root })
        }
    };
    let (res, t) = trace::with_trace(|| {
        verify_with_params(&StarkParams::K1, circuit, &suite, &po2_16, id_only)
    });
    assert_eq!(
        res,
        Err(VerificationError::InvalidProofOfWork { site: "query" })
    );
    assert_eq!(t.site.as_deref(), Some("pow(query)"));
    let (res, t) = seal_only(&po2_16);
    assert!(
        matches!(res, Err(VerificationError::ControlVerificationError { .. })),
        "{res:?}"
    );
    assert_eq!(t.site.as_deref(), Some("control_id"));
    // The receipt path refuses it at the same site.
    let mut r = REPLAYED.clone();
    r.seal = po2_16;
    let (res, t) =
        trace::with_trace(|| r.verify_integrity_with_context(&VerifierContext::keccak_identity()));
    assert!(matches!(
        res,
        Err(VerificationError::ControlVerificationError { .. })
    ));
    assert_eq!(t.site.as_deref(), Some("control_id"));

    // The general form, with the receipt's own inclusion proof.
    let hashfn = suite.hashfn.as_ref();
    let po2 = KECCAK_IDENTITY_PO2 as u32;
    let id = KECCAK_IDENTITY_CONTROL_ID;
    let proof = REPLAYED.control_inclusion_proof.clone();
    let root = KECCAK_IDENTITY_CONTROL_ROOT;
    check_keccak_identity_code(po2, &id, &proof, &root, hashfn).unwrap();
    check_keccak_identity_seal_code(po2, &id).unwrap();
    let mut index = proof.clone();
    index.index = 256;
    let mut short = proof.clone();
    short.digests.pop();
    let mut sibling = proof.clone();
    sibling.digests[3].as_mut_words()[0] ^= 1;
    let cases = [
        ("po2 16", 16, id, proof.clone(), root),
        ("other code root", po2, root, proof.clone(), root),
        ("index 256", po2, id, index, root),
        ("7 siblings", po2, id, short, root),
        ("wrong sibling", po2, id, sibling, root),
        (
            "other control root",
            po2,
            id,
            proof.clone(),
            ALLOWED_CONTROL_ROOT,
        ),
    ];
    for (name, po2, code_root, proof, control_root) in cases {
        let res = check_keccak_identity_code(po2, &code_root, &proof, &control_root, hashfn);
        assert!(
            matches!(res, Err(VerificationError::ControlVerificationError { .. })),
            "{name}: {res:?}"
        );
    }
    check_keccak_identity_seal_code(16, &id).unwrap_err();
    check_keccak_identity_seal_code(po2, &root).unwrap_err();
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
        let (res, t) = trace_keccak(&seal);
        let err = res.unwrap_err();
        println!("site {site}: nonce {} -> {err}", seal[at + 1]);
        assert_eq!(err, VerificationError::InvalidProofOfWork { site });
        assert_eq!(t.site, Some(format!("pow({site})")));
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

/// identity.zkr's code tree under k1 at level 16 (65,536 digests, each over 32 rows of the code
/// group's LDE), the code table of the verifier model (risc0-evm-model), which refuses a table
/// that does not hash up to [KECCAK_IDENTITY_CONTROL_ID]. Computed here as the prover commits the
/// code group, so no table file is needed.
fn model_code_table() -> risc0_evm_model::table::CodeTable {
    use rayon::prelude::*;
    use risc0_circuit_recursion::prove::zkr::get_zkr;
    use risc0_core::field::{baby_bear::BabyBearElem, Elem as _};
    use risc0_zkp::{
        hal::{cpu::CpuHal, Buffer as _, Hal as _},
        prove::poly_group::PolyGroup,
    };

    let program = get_zkr("identity.zkr", KECCAK_IDENTITY_PO2).unwrap();
    let suite = KeccakHashSuite::new_suite();
    let hal = CpuHal::new(suite.clone());
    let (cycles, cols) = (1 << program.po2, program.code_size);
    let mut code = vec![BabyBearElem::ZERO; cycles * cols];
    for (cycle, row) in program.code_by_row().enumerate() {
        for (i, elem) in row.iter().enumerate() {
            code[cycles * i + cycle] = *elem;
        }
    }
    let coeffs = hal.copy_from_elem("coeffs", &code);
    hal.batch_interpolate_ntt(&coeffs, cols);
    hal.zk_shift(&coeffs, cols);
    let k1 = StarkParams::K1;
    let group = PolyGroup::new_with_params(
        &hal,
        coeffs,
        cols,
        cycles,
        "code",
        k1.lde_inv_rate,
        k1.queries,
    );
    assert_eq!(*group.merkle.root(), KECCAK_IDENTITY_CONTROL_ID);
    // The Merkle leaves are the LDE's rows (column-major), hashed; then five levels up.
    let rows = cycles * k1.lde_inv_rate;
    let hashfn = suite.hashfn.as_ref();
    let mut level = Vec::new();
    group.evaluated.as_ref().unwrap().view(|m| {
        level = (0..rows)
            .into_par_iter()
            .map(|row| {
                let leaf: Vec<BabyBearElem> = (0..cols).map(|c| m[c * rows + row]).collect();
                *hashfn.hash_elem_slice(&leaf)
            })
            .collect::<Vec<Digest>>();
    });
    while level.len() > 1 << 16 {
        level = level
            .chunks_exact(2)
            .map(|p| *hashfn.hash_pair(&p[0], &p[1]))
            .collect();
    }
    let bytes: Vec<u8> = level.iter().flat_map(|d| d.as_bytes().to_vec()).collect();
    risc0_evm_model::table::CodeTable::from_level16(&bytes).unwrap()
}

/// [model_code_table], computed once per test binary.
static MODEL_TABLE: LazyLock<risc0_evm_model::table::CodeTable> = LazyLock::new(model_code_table);

/// The verifier model (risc0-evm-model, the Rust mirror of the Solidity verifier) on the
/// replayed seal: the encoded session is accepted for the receipt's claim under both chunk plans,
/// and a wrong nonce at each proof-of-work site is refused at that site's check
/// (`openSession` reverts `PowError(0)`, `PowError(1)`, `PowError(2)` for A, B, query), as the
/// Rust verifier refuses it at `pow(site)` ([test_identity_keccak_rejects_wrong_nonces]).
#[test]
fn test_model_verdicts_on_the_replayed_seal() {
    use risc0_evm_model::{
        codec::encode_session,
        consts::{O_NA, O_NB, O_NQ},
        facts::{Opts, Verdict},
        verify_session,
    };

    let table = &*MODEL_TABLE;
    let claim: [u8; 32] = REPLAYED.claim.digest().as_bytes().try_into().unwrap();
    for plan in ["unbound", "bound"] {
        let sess = encode_session(&REPLAYED.seal, table, plan).unwrap();
        let (verdict, _) = verify_session(&sess, table, Opts::default());
        assert_eq!(verdict, Verdict::Accept { claim }, "{plan} plan");
    }
    // The same wrong nonces as test_identity_keccak_rejects_wrong_nonces (the low word + 1), in
    // the session's fixed part, where each nonce is two big-endian words (high, low).
    let honest = encode_session(&REPLAYED.seal, table, "bound").unwrap();
    for (i, (site, at)) in [("A", O_NA), ("B", O_NB), ("query", O_NQ)]
        .into_iter()
        .enumerate()
    {
        let mut sess = honest.clone();
        let lo = &mut sess.fixed[at + 4..at + 8];
        let word = u32::from_be_bytes(lo.try_into().unwrap()) + 1;
        lo.copy_from_slice(&word.to_be_bytes());
        let (verdict, _) = verify_session(&sess, table, Opts::default());
        println!("site {site}: model {}", verdict.site());
        assert_eq!(
            verdict.site(),
            format!("openSession:PowError({i})"),
            "{site}"
        );
    }
}

/// Round 3's seal-level vectors (proved with public APIs, every proof of work ground for real):
/// identity.zkr under k1 over a control tree of the default IDs plus one more (its statement
/// names that tree's root, not [ALLOWED_CONTROL_ROOT]), and test_recursion_circuit.zkr proved
/// under k1 at po2 17 over (ALLOWED_CONTROL_ROOT, a digest). LE words, as the replayed seal.
const OTHER_TREE_SEAL: &[u8] = include_bytes!("testdata/k1-identity-other-control-tree.seal");
const OTHER_PROGRAM_SEAL: &[u8] = include_bytes!("testdata/k1-test-recursion-circuit.seal");

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The inner control root a seal's statement names (the even words of `out[0..16]`).
fn statement_root(seal: &[u32]) -> Digest {
    let out: &[risc0_core::field::baby_bear::BabyBearElem] =
        bytemuck::checked::cast_slice(&seal[..16]);
    let words: Vec<u32> = out.iter().step_by(2).map(|e| e.as_u32()).collect();
    Digest::try_from(words).unwrap()
}

/// The seal-level route, [crate::verify_keccak_identity_seal]: it returns the replayed seal's
/// claim digest, and refuses round 3's two seals that a seal-level check of the program alone,
/// or of nothing, accepts: identity.zkr over another control tree (at `statement(root)`, as the
/// receipt route) and another recursion program proved under k1 (at `control_id`). The second's
/// code root is what [risc0_circuit_recursion::prove::Program::compute_control_id] gives under
/// the `"keccak-256"` suite.
#[test]
fn test_verify_keccak_identity_seal() {
    use crate::verify_keccak_identity_seal;
    use risc0_circuit_recursion::prove::zkr::get_zkr;

    let (res, t) = trace::with_trace(|| verify_keccak_identity_seal(&REPLAYED.seal));
    assert_eq!(res, Ok(REPLAYED.claim.digest()));
    assert_eq!(t.site, None);
    assert_eq!(statement_root(&REPLAYED.seal), ALLOWED_CONTROL_ROOT);

    let suite = KeccakHashSuite::new_suite();
    let circuit = &risc0_circuit_recursion::CIRCUIT;
    let seal_code = |seal: &[u32]| {
        verify_with_params(
            &StarkParams::K1,
            circuit,
            &suite,
            seal,
            crate::check_keccak_identity_seal_code,
        )
    };

    // identity.zkr over another control tree: the program and every proof of work check out;
    // only its statement's root differs.
    let other_tree = words(OTHER_TREE_SEAL);
    seal_code(&other_tree).unwrap();
    let root = statement_root(&other_tree);
    assert_ne!(root, ALLOWED_CONTROL_ROOT);
    let (res, t) = trace::with_trace(|| verify_keccak_identity_seal(&other_tree));
    assert_eq!(
        res,
        Err(VerificationError::ControlVerificationError { control_id: root })
    );
    assert_eq!(t.site.as_deref(), Some("statement(root)"));
    let mut receipt = REPLAYED.clone();
    receipt.seal = other_tree;
    let (res, t) = trace::with_trace(|| {
        receipt.verify_integrity_with_context(&VerifierContext::keccak_identity())
    });
    assert_eq!(
        res,
        Err(VerificationError::ControlVerificationError { control_id: root })
    );
    assert_eq!(t.site.as_deref(), Some("statement(root)"));

    // Another program under k1: a valid proof (a check_code that accepts any program passes it)
    // whose statement names ALLOWED_CONTROL_ROOT.
    let other_program = words(OTHER_PROGRAM_SEAL);
    verify_with_params(&StarkParams::K1, circuit, &suite, &other_program, |_, _| {
        Ok(())
    })
    .unwrap();
    assert_eq!(statement_root(&other_program), ALLOWED_CONTROL_ROOT);
    let code_root = get_zkr("test_recursion_circuit.zkr", KECCAK_IDENTITY_PO2)
        .unwrap()
        .compute_control_id(KeccakHashSuite::new_suite())
        .unwrap();
    let (res, t) = trace::with_trace(|| verify_keccak_identity_seal(&other_program));
    assert_eq!(
        res,
        Err(VerificationError::ControlVerificationError {
            control_id: code_root
        })
    );
    assert_eq!(t.site.as_deref(), Some("control_id"));

    // Not k1 seals at all.
    assert!(verify_keccak_identity_seal(&inner().seal).is_err());
    assert_eq!(
        verify_keccak_identity_seal(&[]),
        Err(VerificationError::ReceiptFormatError)
    );
}

/// [keccak_seal_bytes] reads the receipt's labels only: for the replayed receipt relabelled with
/// another claim it still returns the seal's bytes, the receipt route refuses the receipt, and
/// the bytes verify for the claim the seal proves, not the label.
#[test]
fn test_keccak_seal_bytes_reads_labels_only() {
    let mut relabelled = REPLAYED.clone();
    let label = digest!("00000000000000000000000000000000000000000000000000000000000000ff");
    relabelled.claim = MaybePruned::Pruned(label);
    let bytes = keccak_seal_bytes(&relabelled).unwrap();
    assert_eq!(
        relabelled.verify_integrity_with_context(&VerifierContext::keccak_identity()),
        Err(VerificationError::JournalDigestMismatch)
    );
    let proven = crate::verify_keccak_identity_seal(&words(&bytes)).unwrap();
    assert_eq!(proven, REPLAYED.claim.digest());
    assert_ne!(proven, label);
}

/// risc0-evm-model's `verify_seal` returns `Ok` only with the claim whose fact the session set:
/// a rejected session is an error carrying its verdict, and so is an encoder refusal.
#[test]
fn test_model_verify_seal_ok_is_acceptance() {
    use risc0_evm_model::{facts::Opts, verify_seal, SealError};

    let table = &*MODEL_TABLE;
    let claim: [u8; 32] = REPLAYED.claim.digest().as_bytes().try_into().unwrap();
    let (res, _) = verify_seal(&REPLAYED.seal, table, "bound", Opts::default());
    assert_eq!(res.unwrap(), claim);
    // The first data-leaf word (after the accum and code leaves and their paths) of a query that
    // shares its top-layer subtree (position >> 17, of 16) with no other query, so no other
    // query's path holds a copy of the changed node and the encoder still reproduces the seal; to
    // another canonical value: the session runs and sets no fact.
    let (_, t) = trace_keccak(&REPLAYED.seal);
    let pos = positions(&t);
    let q = (0..17)
        .find(|&q| pos.iter().filter(|&&p| p >> 17 == pos[q] >> 17).count() == 1)
        .expect("a query alone in its top-layer subtree");
    let mut seal = REPLAYED.seal.clone();
    let at = FIXED_WORDS + q * QUERY_WORDS + (12 + 17 * 8) + (23 + 17 * 8);
    seal[at] = if seal[at] == 1 { 2 } else { 1 };
    let (res, _) = verify_seal(&seal, table, "bound", Opts::default());
    let err = res.unwrap_err();
    println!("verify_seal on a changed leaf: {err}");
    assert!(
        matches!(&err, SealError::Rejected(v) if v.site().starts_with("verifyQueries")),
        "{err:?}"
    );
    // A word >= P: the encoder refuses it.
    let mut seal = REPLAYED.seal.clone();
    seal[at] = risc0_core::field::baby_bear::P;
    let (res, _) = verify_seal(&seal, table, "bound", Opts::default());
    let err = res.unwrap_err();
    assert!(err.refusal().is_some(), "{err:?}");
    assert!(risc0_evm_model::is_refusal(err.refusal().unwrap()));
}

/// The claim the model's transcript of a fixed part reads (`Transcript::claim`, as `openSession`
/// emits it) is stated, not proven: after `openSession` the session states the claim and no
/// fact exists; the fact is set only once every query has verified.
#[test]
fn test_model_transcript_claim_is_stated_not_proven() {
    use risc0_evm_model::{
        codec::encode_session,
        facts::{transcript, Facts, Opts},
        trace::Trace,
    };

    let table = &*MODEL_TABLE;
    let claim: [u8; 32] = REPLAYED.claim.digest().as_bytes().try_into().unwrap();
    let sess = encode_session(&REPLAYED.seal, table, "unbound").unwrap();
    let t = transcript(&sess.fixed, &Opts::default(), &mut Trace::default()).unwrap();
    assert_eq!(t.claim, claim);
    // The odd words of out[0..16]: identity.zkr constrains them to zero.
    assert!((0..8).all(|i| t.outw[2 * i + 1] == 0));
    let mut facts = Facts::new(table);
    let sid = facts
        .open_session(&sess.fixed, &mut Trace::default())
        .unwrap();
    assert_eq!(facts.session(&sid).unwrap().stated_claim(), claim);
    assert_eq!(facts.verified_at(&claim), None);
    let (last, rest) = sess.chunks.split_last().unwrap();
    for (mask, data) in rest {
        facts
            .verify_queries(&sid, *mask, data, &mut Trace::default())
            .unwrap();
        assert_eq!(
            facts.verified_at(&claim),
            None,
            "before every query verified"
        );
    }
    facts
        .verify_queries(&sid, last.0, &last.1, &mut Trace::default())
        .unwrap();
    assert!(facts.verified_at(&claim).is_some());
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
    // A panic caught outside the ablation's scope does not leave the check ablated.
    let caught = std::panic::catch_unwind(|| {
        fault::with_pow_check_ablated("query", || -> () { panic!("inside the ablation") })
    });
    assert!(caught.is_err());
    assert_eq!(
        receipt.verify_integrity_with_context(&ctx),
        Err(VerificationError::InvalidProofOfWork { site: "query" })
    );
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
    const _: () = assert!(QUERY_NONCE_2 > QUERY_NONCE);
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
    let (res, t) = trace::with_trace(|| {
        receipt.verify_integrity_with_context(&VerifierContext::keccak_identity())
    });
    res.unwrap();
    let (_, t0) = trace_keccak(honest);
    let (p, p0) = (positions(&t), positions(&t0));
    println!("positions {p:?}\n  default {p0:?}");
    assert_ne!(p, p0);
    assert_eq!(t.get("z"), t0.get("z"));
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

/// Where the recorders below write their files (`RISC0_KECCAK_TESTDATA_OUT`, a directory; copy
/// the files into `testdata/` after checking them).
fn record_out(name: &str) -> std::path::PathBuf {
    let dir = std::env::var_os("RISC0_KECCAK_TESTDATA_OUT")
        .expect("set RISC0_KECCAK_TESTDATA_OUT to the directory to write into");
    std::path::Path::new(&dir).join(name)
}

/// The loop guest (`examples/loop.bin`, kernel `risc0_zkos_v1compat`) run for `count`
/// iterations at segment po2 16, proved under `opts` (succinct or composite). The guest writes
/// no journal, so the claim does not depend on `count`.
fn loop_guest_receipt(count: u32, opts: &crate::ProverOpts) -> crate::Receipt {
    const LOOP_ELF: &[u8] = include_bytes!("../../../examples/loop.bin");
    let elf =
        risc0_binfmt::ProgramBinary::new(LOOP_ELF, risc0_zkos_v1compat::V1COMPAT_ELF).encode();
    let env = crate::ExecutorEnv::builder()
        .write_slice(&[count])
        .segment_limit_po2(16)
        .build()
        .unwrap();
    let info = crate::get_prover_server(opts)
        .unwrap()
        .prove(env, &elf)
        .unwrap();
    println!(
        "loop guest, {count} iterations: {} segments, claim {}",
        info.stats.segments,
        info.receipt.claim().unwrap().digest()
    );
    info.receipt
}

/// Records [INNER] (`testdata/identity-keccak-inner.bin`): the loop guest, 16,384 iterations (2
/// segments of po2 16), proved on this build's prover to a Poseidon2 succinct receipt of the
/// default control root. The nonces and [SEAL_SHA256] are then recorded again from it
/// ([record_identity_keccak_nonces], [record_query_nonce_from_start]).
#[test]
#[ignore = "proves the loop guest; writes RISC0_KECCAK_TESTDATA_OUT/identity-keccak-inner.bin"]
fn record_identity_keccak_inner() {
    let inner = loop_guest_receipt(1 << 14, &crate::ProverOpts::succinct())
        .inner
        .succinct()
        .unwrap()
        .clone();
    inner.verify_integrity().unwrap();
    assert_eq!(inner.control_root().unwrap(), ALLOWED_CONTROL_ROOT);
    std::fs::write(
        record_out("identity-keccak-inner.bin"),
        bincode::serialize(&inner).unwrap(),
    )
    .unwrap();
    println!("INNER: claim {}", inner.claim.digest());
}

/// Records [OTHER_TREE_SEAL] and [OTHER_PROGRAM_SEAL] with real proofs of work (CPU grinder,
/// OS noise):
/// - `k1-identity-other-control-tree.seal`: the loop guest proved under a control tree of the
///   default IDs plus one more, then identity.zkr under k1 over that receipt (through the
///   identity prover directly: [identity_keccak] refuses an inner receipt of another root);
/// - `k1-test-recursion-circuit.seal`: test_recursion_circuit.zkr under k1 at po2 17 over
///   ([ALLOWED_CONTROL_ROOT], a digest).
#[test]
#[ignore = "grinds two 32-bit proofs of work on the CPU; writes RISC0_KECCAK_TESTDATA_OUT/k1-*.seal"]
fn record_k1_seal_vectors() {
    use risc0_circuit_recursion::prove::{zkr::get_zkr, DigestKind};

    let seal_bytes = |seal: &[u32]| {
        seal.iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let k1_opts = || {
        crate::ProverOpts::succinct()
            .with_hashfn("keccak-256".to_string())
            .with_control_ids(vec![KECCAK_IDENTITY_CONTROL_ID])
    };

    // identity.zkr over another control tree: the loop guest's one segment lifted under it.
    let mut ids = crate::ALLOWED_CONTROL_IDS.to_vec();
    ids.push(Digest::from([0x1111_1111u32; 8]));
    let composite = loop_guest_receipt(1000, &crate::ProverOpts::composite());
    let segments = &composite.inner.composite().unwrap().segments;
    assert_eq!(segments.len(), 1);
    let inner = super::lift_with_opts(
        &segments[0],
        crate::ProverOpts::succinct().with_control_ids(ids),
    )
    .unwrap();
    let root = inner.control_root().unwrap();
    assert_ne!(root, ALLOWED_CONTROL_ROOT);
    let receipt = super::Prover::new_identity(&inner, k1_opts())
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(statement_root(&receipt.seal), root);
    std::fs::write(
        record_out("k1-identity-other-control-tree.seal"),
        seal_bytes(&receipt.seal),
    )
    .unwrap();
    println!(
        "other control tree: root {root}, {} words",
        receipt.seal.len()
    );

    // test_recursion_circuit.zkr under k1.
    let program = get_zkr("test_recursion_circuit.zkr", KECCAK_IDENTITY_PO2).unwrap();
    let mut prover = risc0_circuit_recursion::prove::Prover::new(program.into(), "keccak-256");
    prover.add_input_digest(&ALLOWED_CONTROL_ROOT, DigestKind::Poseidon2);
    prover.add_input_digest(
        &Digest::from([8, 9, 10, 11, 12, 13, 14, 15]),
        DigestKind::Poseidon2,
    );
    let receipt = prover.run().unwrap();
    assert_eq!(statement_root(&receipt.seal), ALLOWED_CONTROL_ROOT);
    std::fs::write(
        record_out("k1-test-recursion-circuit.seal"),
        seal_bytes(&receipt.seal),
    )
    .unwrap();
    println!(
        "test_recursion_circuit under k1: {} words",
        receipt.seal.len()
    );
}
