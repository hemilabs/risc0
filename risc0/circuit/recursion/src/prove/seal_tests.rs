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

//! Golden CPU seals: the recursion test program proved on the CPU HAL under a fixed ZK-noise
//! seed, for each hash suite the default proof system (`RISC0_STARK:v1__`) proves with. The
//! digests were recorded at the fork's 5ac79f1c9; a change to the default protocol, its
//! parameters or the CPU prover's output changes them.

use risc0_zkp::core::digest::Digest;
use sha2::Digest as _;

use super::{witgen::with_noise_seed, zkr::get_zkr_shared, DigestKind, Prover};

const NOISE_SEED: u64 = 0x5eed_0000_0000_0001;

fn seal_sha256(hashfn: &str, po2: usize) -> (usize, String) {
    let program = get_zkr_shared("test_recursion_circuit.zkr", po2).unwrap();
    let a = Digest::from([0, 1, 2, 3, 4, 5, 6, 7]);
    let b = Digest::from([8, 9, 10, 11, 12, 13, 14, 15]);
    let receipt = with_noise_seed(NOISE_SEED, || {
        let mut prover = Prover::new(program, hashfn);
        prover.add_input_digest(&a, DigestKind::Poseidon2);
        prover.add_input_digest(&b, DigestKind::Poseidon2);
        prover.run().unwrap()
    });
    let mut h = sha2::Sha256::new();
    for w in &receipt.seal {
        h.update(w.to_le_bytes());
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    (receipt.seal.len(), hex)
}

fn check(hashfn: &str, po2: usize, words: usize, sha256: &str) {
    let (got_words, got) = seal_sha256(hashfn, po2);
    println!("golden seal {hashfn} po2 {po2}: {got_words} words sha256 {got}");
    assert_eq!(
        (got_words, got.as_str()),
        (words, sha256),
        "{hashfn} po2 {po2}"
    );
}

#[test]
fn golden_seal_poseidon2() {
    check(
        "poseidon2",
        18,
        55667,
        "54c7596dc154fea4832e3950fe5188d0a48d38acc0570d995896373ffae8a0f2",
    );
}

#[test]
fn golden_seal_poseidon_254() {
    check(
        "poseidon_254",
        18,
        55667,
        "e274ecb852764342b9696e43a7db2ac26215008680ed163855f9d80c30d2f447",
    );
}

#[test]
fn golden_seal_sha256() {
    check(
        "sha-256",
        18,
        55667,
        "f1124ce3c21f1cc802e411d1bf243e91fccef3a5caafdef27310d16cc60acda6",
    );
}

#[test]
fn golden_seal_poseidon2_po2_16() {
    check(
        "poseidon2",
        16,
        46979,
        "6ceb0a8f173d871ccf4ea9feada4912af2ae8196aa05a8f6e93fd181aa761625",
    );
}

/// The k1 protocol (`RISC0_STARK:k1__`) end to end on the CPU HAL: the test program at po2 17
/// under `"keccak-256"`, verified under [StarkParams::K1], with the seal layout of the Keccak
/// identity stage (15,308 + 17 × 4,428 bytes). Grinds the 32-bit query proof of work on the CPU.
#[test]
#[ignore = "grinds a 32-bit proof of work on the CPU"]
fn keccak_k1_round_trip() {
    use risc0_zkp::{
        core::hash::keccak::KeccakHashSuite, params::StarkParams, verify::verify_with_params,
    };

    let program = get_zkr_shared("test_recursion_circuit.zkr", 17).unwrap();
    let a = Digest::from([0, 1, 2, 3, 4, 5, 6, 7]);
    let b = Digest::from([8, 9, 10, 11, 12, 13, 14, 15]);
    let t0 = std::time::Instant::now();
    let receipt = with_noise_seed(NOISE_SEED, || {
        let mut prover = Prover::new(program, "keccak-256");
        prover.add_input_digest(&a, DigestKind::Poseidon2);
        prover.add_input_digest(&b, DigestKind::Poseidon2);
        prover.run().unwrap()
    });
    println!(
        "k1 test program: {} words ({} B) in {:.1} s",
        receipt.seal.len(),
        receipt.seal.len() * 4,
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(receipt.seal.len() * 4, 15_308 + 17 * 4_428);
    let suite = KeccakHashSuite::new_suite();
    let check = |seal: &[u32]| {
        verify_with_params(&StarkParams::K1, &crate::CIRCUIT, &suite, seal, |_, _| {
            Ok(())
        })
    };
    check(&receipt.seal).unwrap();
    // The default protocol rejects it.
    risc0_zkp::verify::verify(&crate::CIRCUIT, &suite, &receipt.seal, |_, _| Ok(())).unwrap_err();
}
