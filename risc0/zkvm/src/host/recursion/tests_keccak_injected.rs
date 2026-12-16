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
    core::hash::keccak::{keccak256, pow_hash, pow_valid, TAG_BLOCK, TAG_MIX},
    fault::{self, Injection},
    prove::pow::{grind_cpu, PowGrinder},
    verify::{trace, VerificationError},
};

use super::{identity_keccak_with_grinder, identity_keccak_with_pow_start};
use crate::{sha::Digestible, ReceiptClaim, SuccinctReceipt, VerifierContext};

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
        query_nonce: 13_492_497_908,
        error: VerificationError::InvalidProof,
        site: "ali",
        solidity: "openSession: ConstraintCheck()",
    },
    Case {
        name: "I-DEEP",
        injection: Injection::Deep,
        query_nonce: 372_162_256,
        error: VerificationError::InvalidProof,
        site: "deep(0)",
        solidity: "verifyQueries chunk 0: FoldMismatch(0,0)",
    },
    Case {
        name: "I-FOLD-1",
        injection: Injection::Fold(1),
        query_nonce: 10_218_129_406,
        error: VerificationError::InvalidProof,
        site: "fold(1,0)",
        solidity: "verifyQueries chunk 0: FoldMismatch(0,1)",
    },
    Case {
        name: "I-FOLD-2",
        injection: Injection::Fold(2),
        query_nonce: 4_667_912_085,
        error: VerificationError::InvalidProof,
        site: "fold(2,0)",
        solidity: "verifyQueries chunk 0: FoldMismatch(0,2)",
    },
    Case {
        name: "I-FINAL",
        injection: Injection::Final,
        query_nonce: 9_324_571_046,
        error: VerificationError::InvalidProof,
        site: "final(0)",
        solidity: "verifyQueries chunk 0: BadQuery(its first query)",
    },
    Case {
        name: "I-POW-Z",
        injection: Injection::WeakPow("A"),
        query_nonce: 21_532_530_524,
        error: VerificationError::InvalidProofOfWork { site: "A" },
        site: "pow(A)",
        solidity: "openSession: PowError(0)",
    },
    Case {
        name: "I-POW-B",
        injection: Injection::WeakPow("B"),
        query_nonce: 22_992_457_662,
        error: VerificationError::InvalidProofOfWork { site: "B" },
        site: "pow(B)",
        solidity: "openSession: PowError(1)",
    },
    Case {
        name: "I-POW-R",
        injection: Injection::WeakPow("query"),
        query_nonce: 1_923_677_545,
        error: VerificationError::InvalidProofOfWork { site: "query" },
        site: "pow(query)",
        solidity: "openSession: PowError(2)",
    },
    Case {
        name: "I-POW-ORD-Z",
        injection: Injection::PowOrder("A"),
        query_nonce: 1_419_177_153,
        error: VerificationError::InvalidProofOfWork { site: "A" },
        site: "pow(A)",
        solidity: "openSession: PowError(0)",
    },
    Case {
        name: "I-POW-ORD-B",
        injection: Injection::PowOrder("B"),
        query_nonce: 26_449_582_333,
        error: VerificationError::InvalidProofOfWork { site: "B" },
        site: "pow(B)",
        solidity: "openSession: PowError(1)",
    },
    Case {
        name: "I-POW-ORD-R",
        injection: Injection::PowOrder("query"),
        query_nonce: 206_843_880,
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

// I-DUP (App. F.3): an honest seal whose 17 query positions contain a repeat. The positions
// depend only on the query site's transcript state and the query nonce, so the search grinds
// successive valid nonces from that one state (on a GPU, outside this crate) and derives each
// one's positions with [query_positions]; the replay proves the found nonce as the query PoW
// start, so the grinder returns it at once.

/// `tests_keccak`'s replayed query nonce (the smallest valid one, from start 0), and the first
/// valid one after it.
const QUERY_NONCE: u64 = 22_392_703_170;
const QUERY_NONCE_2: u64 = 22_741_127_927;

/// The query site's transcript state of the replayed stage (`print_dup_search_input`).
const DUP_SEARCH_STATE: &str = "ec331a121f1e5a977c239b5db83b211101337686be1ea24b18441aa5060a828e";

/// An I-DUP seal: a query nonce whose 17 positions repeat, found by a GPU search of successive
/// valid nonces from `QUERY_NONCE + 1`, proved as the query PoW start.
struct DupCase {
    name: &'static str,
    /// The query nonce, and its rank among the valid nonces from `QUERY_NONCE + 1`.
    nonce: u64,
    rank: u64,
    /// The queries whose positions are equal, and that position.
    queries: (usize, usize),
    position: u32,
}

/// `I-DUP-2`: the search's first repeat, within queries 0..15: a seal a miner publishes.
/// `I-DUP`, a repeat that involves query 16 (the case App. E.2's miner re-grinds: anyone could
/// copy the published opening of the earlier query into the withheld one, and the verifier
/// must still accept it), has no nonce for this stage yet. Its expected cost is about 2^17
/// valid query nonces (16 of the 136 query pairs, 2^21 positions), against about 2^14 for any
/// repeat, so `injected_dup` is ignored until the search records one.
const DUP_CASES: &[DupCase] = &[DupCase {
    name: "I-DUP-2",
    nonce: 155_160_508_428_960,
    rank: 16_988,
    queries: (0, 14),
    position: 1_348_702,
}];

/// Word offsets in a query's seal block (1,107 words): the data leaf's first word and the
/// block's last word (the last FRI tree's path).
const QUERY_DATA_LEAF: usize = 307;
const QUERY_LAST_WORD: usize = 1_106;

/// The 17 query positions for query nonce `nonce` at a query site whose transcript state is
/// `state`: the nonce's PoW hash mixed in (`keccak256(0x02 ‖ s ‖ h)`), then 17 draws of
/// `random_bits(21)` with no mix in between, 8 LE words per block `keccak256(0x03 ‖ s' ‖
/// BE64(ctr))`.
fn query_positions(state: &[u8; 32], nonce: u64) -> [u32; 17] {
    let mut m = [0u8; 65];
    m[0] = TAG_MIX;
    m[1..33].copy_from_slice(state);
    m[33..].copy_from_slice(&pow_hash(state, nonce));
    let s = keccak256(&m);
    core::array::from_fn(|i| {
        let mut b = [0u8; 41];
        b[0] = TAG_BLOCK;
        b[1..33].copy_from_slice(&s);
        b[33..].copy_from_slice(&((i / 8) as u64).to_be_bytes());
        let block = keccak256(&b);
        let w = u32::from_le_bytes(block[4 * (i % 8)..4 * (i % 8) + 4].try_into().unwrap());
        w & ((1 << 21) - 1)
    })
}

/// The 17 query positions of a verifier trace.
fn trace_positions(t: &trace::Trace) -> [u32; 17] {
    core::array::from_fn(|q| t.get(&format!("q.{q}.pos")).unwrap().parse().unwrap())
}

/// Returns a recorded nonce, checking the prover asks from `start` and the nonce is valid; keeps
/// the query site's transcript state.
struct ReplayFrom {
    nonce: u64,
    start: u64,
    state: Mutex<Option<[u8; 32]>>,
}

impl ReplayFrom {
    fn new(nonce: u64, start: u64) -> Self {
        Self {
            nonce,
            start,
            state: Mutex::new(None),
        }
    }
}

impl PowGrinder for ReplayFrom {
    fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64> {
        assert_eq!(start, self.start, "query PoW start");
        assert!(
            pow_valid(state, bits, self.nonce),
            "recorded nonce {} is not valid for {bits} bits",
            self.nonce
        );
        *self.state.lock().unwrap() = Some(*state);
        Some(self.nonce)
    }
}

/// The replayed stage proved with query nonce `nonce` from start `start`, and the query site's
/// transcript state.
fn prove_dup(nonce: u64, start: u64) -> (SuccinctReceipt<ReceiptClaim>, [u8; 32]) {
    let grinder = Arc::new(ReplayFrom::new(nonce, start));
    let receipt = with_noise_seed32(NOISE_SEED, || {
        identity_keccak_with_pow_start(&inner(), Some(grinder.clone()), start).unwrap()
    });
    let state = grinder.state.lock().unwrap().unwrap();
    (receipt, state)
}

/// Prints the I-DUP search's input: the query site's transcript state of the replayed stage,
/// checked to give the trace's positions for [QUERY_NONCE] and [QUERY_NONCE_2] through
/// [query_positions], and the CPU grinder's nonces from a few starts (for the GPU search's
/// known answers: its nonce order and start rules must be [grind_cpu]'s).
#[test]
#[ignore = "prints the I-DUP search input; grinds about 2^29 nonces on the CPU"]
fn print_dup_search_input() {
    let ctx = VerifierContext::keccak_identity();
    let mut state = None;
    for (nonce, start) in [(QUERY_NONCE, 0), (QUERY_NONCE_2, QUERY_NONCE + 1)] {
        let (receipt, s) = prove_dup(nonce, start);
        let (res, t) = trace::with_trace(|| receipt.verify_integrity_with_context(&ctx));
        res.unwrap();
        assert_eq!(t.get("pow.query.state"), Some(hex::encode(s).as_str()));
        let p = trace_positions(&t);
        assert_eq!(p, query_positions(&s, nonce));
        println!("DUP_INPUT nonce {nonce} positions {p:?}");
        assert_eq!(*state.get_or_insert(s), s);
    }
    let s = state.unwrap();
    println!("DUP_INPUT state {}", hex::encode(s));
    let p = risc0_core::field::baby_bear::P as u64;
    for (bits, start) in [
        (24, 0),
        (24, QUERY_NONCE + 1),
        (24, (5 << 32) | (p - 100_000)),
        (24, ((p - 1) << 32) | (p - 100_000)),
        (24, (7 << 32) | 0xffff_fff0),
        (24, ((p + 3) << 32) | 12_345),
        (28, QUERY_NONCE + 1),
    ] {
        println!(
            "DUP_KAT bits {bits} start {start} nonce {}",
            grind_cpu(&s, bits, start)
        );
    }
}

/// The seal of `c`: the replayed stage with its nonce as the query PoW start.
fn prove_dup_case(c: &DupCase) -> SuccinctReceipt<ReceiptClaim> {
    let (receipt, state) = prove_dup(c.nonce, c.nonce);
    assert_eq!(hex::encode(state), DUP_SEARCH_STATE);
    receipt
}

fn dup_case(name: &str) -> &'static DupCase {
    DUP_CASES
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("no {name} case is recorded"))
}

/// An honest seal whose query positions repeat is accepted, with both copies of the repeated
/// position verified, each at its own query index.
fn check_dup(c: &DupCase) {
    let receipt = prove_dup_case(c);
    let seal = &receipt.seal;
    assert_eq!(seal.len(), 3_827 + 17 * 1_107);
    assert_eq!(((seal[3_825] as u64) << 32) | seal[3_826] as u64, c.nonce);
    let state: [u8; 32] = hex::decode(DUP_SEARCH_STATE).unwrap().try_into().unwrap();
    let p = query_positions(&state, c.nonce);
    let pairs: Vec<(usize, usize)> = (0..17)
        .flat_map(|a| (a + 1..17).map(move |b| (a, b)))
        .filter(|&(a, b)| p[a] == p[b])
        .collect();
    assert_eq!(pairs, [c.queries], "{}", c.name);
    let (i, j) = c.queries;
    assert_eq!(p[i], c.position);
    // One position, one opening: the two query blocks are equal.
    let block = |q: usize| &seal[3_827 + q * 1_107..3_827 + (q + 1) * 1_107];
    assert_eq!(block(i), block(j));

    let ctx = VerifierContext::keccak_identity();
    let (res, t) = trace::with_trace(|| receipt.verify_integrity_with_context(&ctx));
    res.unwrap();
    assert_eq!(t.site, None);
    assert_eq!(trace_positions(&t), p);
    assert_eq!(t.get("pow.query.state"), Some(DUP_SEARCH_STATE));
    for q in [i, j] {
        let last = t.get(&format!("q.{q}.goal.2"));
        assert!(last.is_some());
        assert_eq!(last, t.get(&format!("q.{q}.final")));
    }
    for key in ["deep", "goal.0", "goal.1", "goal.2", "final"] {
        assert_eq!(
            t.get(&format!("q.{i}.{key}")),
            t.get(&format!("q.{j}.{key}"))
        );
    }
    println!(
        "{}: nonce {} (rank {}), queries {i} and {j} at position {}, accepted",
        c.name, c.nonce, c.rank, c.position
    );

    // Each copy is verified on its own: a word changed in either one fails at that query.
    for q in [i, j] {
        for (at, tree) in [(QUERY_DATA_LEAF, "data"), (QUERY_LAST_WORD, "fri2")] {
            let mut bad = receipt.clone();
            bad.seal[3_827 + q * 1_107 + at] ^= 1;
            let (res, t) = trace::with_trace(|| bad.verify_integrity_with_context(&ctx));
            assert_eq!(
                res,
                Err(VerificationError::InvalidProof),
                "query {q} {tree}"
            );
            assert_eq!(t.site, Some(format!("merkle({tree},{q})")));
        }
    }
}

/// `I-DUP` (App. F.3): query 16 opens the same position as an earlier query.
#[test]
#[ignore = "no nonce recorded for this stage: a repeat with query 16 takes about 2^17 valid query nonces"]
fn injected_dup() {
    check_dup(dup_case("I-DUP"));
}

/// `I-DUP-2`: queries 0 and 14 open the same position.
#[test]
fn injected_dup_2() {
    check_dup(dup_case("I-DUP-2"));
}

/// Writes each I-DUP case's seal (`<case>.seal`, LE words) and manifest entry (`<case>.json`)
/// to `RISC0_INJECTED_OUT`.
#[test]
#[ignore = "writes files; set RISC0_INJECTED_OUT"]
fn write_dup_seals() {
    use sha2::Digest as _;
    let out = std::path::PathBuf::from(std::env::var("RISC0_INJECTED_OUT").unwrap());
    std::fs::create_dir_all(&out).unwrap();
    let state: [u8; 32] = hex::decode(DUP_SEARCH_STATE).unwrap().try_into().unwrap();
    for c in DUP_CASES {
        let receipt = prove_dup_case(c);
        receipt
            .verify_integrity_with_context(&VerifierContext::keccak_identity())
            .unwrap();
        let bytes = receipt.get_seal_bytes();
        std::fs::write(out.join(format!("{}.seal", c.name)), &bytes).unwrap();
        let (i, j) = c.queries;
        let entry = serde_json::json!({
            "case": c.name,
            "kind": "prover",
            "injection": "none (honest; two query positions are equal)",
            "seal": format!("{}.seal", c.name),
            "seal_sha256": hex::encode(sha2::Sha256::digest(&bytes)),
            "noise_seed": String::from_utf8_lossy(&NOISE_SEED),
            "query_pow_state": DUP_SEARCH_STATE,
            "query_pow_start": c.nonce,
            "query_nonce": c.nonce,
            "query_nonce_hi_lo": [c.nonce >> 32, c.nonce & 0xffff_ffff],
            "search_start": QUERY_NONCE + 1,
            "search_rank": c.rank,
            "positions": query_positions(&state, c.nonce).to_vec(),
            "repeated_queries": [i, j],
            "repeated_position": c.position,
            "claim_digest": hex::encode(receipt.claim.digest().as_bytes()),
            "rust_verdict": "accept",
        });
        std::fs::write(
            out.join(format!("{}.json", c.name)),
            serde_json::to_string_pretty(&entry).unwrap(),
        )
        .unwrap();
        println!("{}: {entry}", c.name);
    }
}
