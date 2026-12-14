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

//! The model against the real k1 seals and the injected ones (corpus outside the repository:
//! see `common`; run with `--ignored`).

mod common;

use std::collections::BTreeMap;

use common::*;
use risc0_evm_model::{
    codec::{decode_session, encode_session, WithheldPositionRepeats},
    facts::{Opts, Verdict},
    is_refusal,
    seal::words_of,
    verify_seal, verify_session, SealError,
};
use risc0_zkvm::sha::Digestible;

/// Every real seal is accepted under each chunk plan, for the claim its receipt carries, and
/// the watcher's decode gives back the exact Rust seal.
#[test]
#[ignore = "needs the k1 seal corpus"]
fn accepts_real_seals() {
    let table = table();
    let corpus = corpus();
    assert_eq!(corpus.len(), 30);
    for c in &corpus {
        let claim = c.receipt.claim.digest();
        for plan in ["unbound", "bound", "all"] {
            let (v, _) = verify_seal(&c.words, &table, plan, Opts::default());
            let want: [u8; 32] = claim.as_bytes().try_into().unwrap();
            assert_eq!(v.unwrap(), want, "{} {plan}", c.name);
            let s = encode_session(&c.words, &table, plan).unwrap();
            assert_eq!(
                decode_session(&s.fixed, &s.chunks, &table)
                    .unwrap()
                    .to_words(),
                c.words,
                "{} {plan}",
                c.name
            );
            // Chunks in any order give the same fact.
            let mut rev = s.clone();
            rev.chunks.reverse();
            assert!(matches!(
                verify_session(&rev, &table, Opts::default()).0,
                Verdict::Accept { .. }
            ));
        }
    }
    println!("{} seals accepted under 3 plans", corpus.len());
}

fn trace_map(values: &[(String, String)]) -> BTreeMap<String, String> {
    values.iter().cloned().collect()
}

/// The model's trace equals the Rust verifier's on every real seal: every transcript value
/// (roots, the 20 mixes, poly_mix, z, the three PoW states, nonces and hashes, hash_u, result
/// and check, the DEEP mix, combo_u, the FRI roots and fold mixes, hash_final, the final
/// coefficients, the 17 positions, and per query the DEEP value, the three fold goals and the
/// final value), key for key. `RISC0_TRACE_OUT` also writes both traces as files.
#[test]
#[ignore = "needs the k1 seal corpus"]
fn trace_matches_rust() {
    let table = table();
    let out = std::env::var("RISC0_TRACE_OUT").ok();
    let mut compared = 0;
    for c in corpus() {
        let (site, rt) = rust_verdict(&c.receipt, &c.words, false);
        assert_eq!(site, "accept", "{}", c.name);
        let (v, mt) = verify_seal(&c.words, &table, "unbound", Opts::default());
        v.unwrap();
        let (r, m) = (trace_map(&rt.values), trace_map(&mt.values));
        assert_eq!(
            r.keys().collect::<Vec<_>>(),
            m.keys().collect::<Vec<_>>(),
            "{}: key sets",
            c.name
        );
        for (k, v) in &r {
            assert_eq!(Some(v), m.get(k), "{}: {k}", c.name);
        }
        compared += r.len();
        if let Some(dir) = &out {
            let d = std::path::Path::new(dir);
            std::fs::create_dir_all(d.join("rust")).unwrap();
            std::fs::create_dir_all(d.join("model")).unwrap();
            std::fs::write(
                d.join("rust").join(format!("{}.trace", c.name)),
                rt.to_text(),
            )
            .unwrap();
            std::fs::write(
                d.join("model").join(format!("{}.trace", c.name)),
                mt.to_text(),
            )
            .unwrap();
        }
    }
    println!("{compared} trace values equal");
}

/// Every injected seal of the manifest (`RISC0_INJECTED_SEALS_DIR/manifest.json`): Rust rejects
/// its seal at the listed Rust site (the trace's), or the watcher's decode refuses its encoding;
/// the model rejects its encoding (and, for a prover-side case, the seal's own encoding) at the
/// listed transaction and error. A per-query case fails at every query: each query alone in its
/// own chunk fails with the same error.
#[test]
#[ignore = "needs the injected seals"]
fn rejects_injected_seals() {
    let table = table();
    let dir = injected_dir();
    let m: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let template: risc0_zkvm::SuccinctReceipt<risc0_zkvm::ReceiptClaim> =
        bincode::deserialize(&std::fs::read(seals_dir().join("k1-000.receipt.bincode")).unwrap())
            .unwrap();
    let mut n = 0;
    for c in m["cases"].as_array().unwrap() {
        let name = c["case"].as_str().unwrap();
        let rust_want = c["rust_site"].as_str().unwrap();
        let model_want = c["model_site"].as_str().unwrap();
        let sess = read_vec_dir(&dir.join(c["encoding"].as_str().unwrap()));
        let (v, _) = verify_session(&sess, &table, Opts::default());
        assert_eq!(v.site(), model_want, "{name}: model on its encoding");
        if let Some(f) = c["seal"].as_str() {
            let words = words_of(&std::fs::read(dir.join(f)).unwrap()).unwrap();
            let (rsite, _) = rust_verdict(&template, &words, false);
            assert_eq!(rsite, rust_want, "{name}: Rust");
            if c["kind"] == "prover" {
                // The unbound plan refuses a seal whose withheld query (16) repeats an earlier
                // query's position (I-DUP); the bound plan carries it.
                let withheld_repeats = c["repeated_queries"]
                    .as_array()
                    .is_some_and(|r| r.iter().any(|q| q == 16));
                let (v, _) = verify_seal(&words, &table, "unbound", Opts::default());
                let v = if withheld_repeats {
                    let e = v.unwrap_err();
                    let e = e.refusal().expect("an encoder refusal");
                    assert!(
                        e.downcast_ref::<WithheldPositionRepeats>().is_some() && is_refusal(&e),
                        "{name}: the unbound plan refuses it: {e}"
                    );
                    println!("{name}: unbound plan refused ({e})");
                    verify_seal(&words, &table, "bound", Opts::default()).0
                } else {
                    v
                };
                // Ok only on acceptance; a rejected session's verdict is the error.
                let site = match v {
                    Ok(_) => "accept".to_string(),
                    Err(SealError::Rejected(v)) => v.site(),
                    Err(SealError::Refused(e)) => panic!("{name}: refused: {e}"),
                };
                assert_eq!(site, model_want, "{name}: model on the seal");
                every_query(&table, &words, name, model_want);
            }
        } else {
            assert!(rust_want.starts_with("decode-refused"), "{name}");
            assert!(
                decode_session(&sess.fixed, &sess.chunks, &table).is_err(),
                "{name}: the watcher's decode refuses it"
            );
        }
        println!("{name}: Rust {rust_want}, model {model_want}");
        n += 1;
    }
    println!("{n} injected cases rejected at their sites");
}

/// A case failing in `verifyQueries` fails with the same error at each query alone.
fn every_query(table: &risc0_evm_model::table::CodeTable, words: &[u32], name: &str, want: &str) {
    use risc0_evm_model::{
        codec::encode_chunk,
        facts::{Facts, Revert},
        seal::Seal,
        trace::Trace,
    };
    if !want.starts_with("verifyQueries") {
        return;
    }
    let s = encode_session(words, table, "unbound").unwrap();
    let seal = Seal::parse(words).unwrap();
    let mut f = Facts::new(table);
    let sid = f.open_session(&s.fixed, &mut Trace::default()).unwrap();
    for q in 0..17usize {
        let data = encode_chunk(&seal, &s.positions, &[q], table).unwrap();
        let e = f
            .verify_queries(&sid, 1 << q, &data, &mut Trace::default())
            .unwrap_err();
        let ok = match e {
            Revert::FoldMismatch(0, r) => want.ends_with(&format!("FoldMismatch(0,{r})")),
            Revert::BadQuery(i) => i as usize == q && want.contains("BadQuery("),
            _ => false,
        };
        assert!(ok, "{name}: query {q} alone fails with {e}, not as {want}");
    }
}

fn read_vec_dir(d: &std::path::Path) -> risc0_evm_model::codec::Session {
    let fixed = std::fs::read(d.join("fixed.bin")).unwrap();
    let plan = std::fs::read(d.join("plan.bin")).unwrap();
    let n = u64::from_be_bytes(plan[24..32].try_into().unwrap()) as usize;
    let chunks = (0..n)
        .map(|k| {
            let m = u64::from_be_bytes(plan[32 * (k + 1) + 24..32 * (k + 2)].try_into().unwrap());
            (m, std::fs::read(d.join(format!("mp_{k}.bin"))).unwrap())
        })
        .collect();
    risc0_evm_model::codec::Session {
        fixed,
        chunks,
        positions: [0; 17],
    }
}
