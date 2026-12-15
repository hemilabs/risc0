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

//! App. F.2's mutation fuzzer: mutates real seals (the Rust seal's words, or their registry
//! encoding), runs the Rust verifier (trace site) and the model (failing transaction and
//! error), and requires every (Rust site, model site) pair to be listed in `data/site-map.txt`,
//! the checked-in list of expected divergences. A quarter of the cases run with every PoW
//! check ablated in both, so mutations reach the checks behind the PoW sites.
//!
//! `FUZZ_SECONDS` (default 30), `FUZZ_THREADS` (default 8), `FUZZ_SEED`; `FUZZ_REPORT` writes
//! the pair counts as JSON.

mod common;

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use common::*;
use risc0_evm_model::{
    codec::{decode_session, encode_session, Session},
    consts::*,
    facts::{run_session, Opts, Revert, Verdict},
    field::P,
    seal::query_tree_offset,
    table::CodeTable,
    trace::Trace,
    verify_seal,
};

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545f4914f6cdd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A mutation's outcome.
struct Case {
    class: String,
    rust: String,
    model: String,
    /// The single query whose opening the mutation changed, if exactly one.
    query: Option<usize>,
    /// The mask of the model's failing `verifyQueries`, if one failed.
    model_query: Option<usize>,
}

fn refusal_kind(msg: &str) -> &'static str {
    let k = [
        ("ALLOWED_CONTROL_ROOT", "root"),
        ("po2 is", "po2"),
        ("code top layer", "code-top"),
        ("not below P", "word>=P"),
        ("code path above", "code-path"),
        ("equal", "merged-leaf"),
        ("zero column", "zero-column"),
        ("seal length", "length"),
        ("does not replay", "replay"),
        ("does not reproduce", "path-copies"),
        ("withheld query's position", "withheld-position"),
    ];
    k.iter()
        .find(|(p, _)| msg.contains(p))
        .map(|(_, k)| *k)
        .unwrap_or("other")
}

fn decode_kind(msg: &str) -> &'static str {
    let k = [
        ("not below P", "word>=P"),
        ("not canonical", "limb>=P^k"),
        ("fixed part of", "length"),
        ("not consumed", "length"),
        ("short", "length"),
        ("packed length", "length"),
        ("twice", "repeated-query"),
        ("missing", "missing-query"),
        ("BadMask", "mask"),
        ("merged", "merged-leaf"),
        ("does not replay", "replay"),
    ];
    k.iter()
        .find(|(p, _)| msg.contains(p))
        .map(|(_, k)| *k)
        .unwrap_or("other")
}

/// Strips query and slot numbers; keeps trees, rounds and PoW sites.
fn norm_rust(s: &str) -> (String, Option<usize>) {
    let q = |x: &str| x.trim_end_matches(')').parse::<usize>().ok();
    if let Some(r) = s.strip_prefix("merkle(") {
        let (t, qq) = r.split_once(',').unwrap();
        return (format!("merkle({t},*)"), q(qq));
    }
    if let Some(r) = s.strip_prefix("deep(") {
        return ("deep(*)".into(), q(r));
    }
    if let Some(r) = s.strip_prefix("fold(") {
        let (rr, qq) = r.split_once(',').unwrap();
        return (format!("fold({rr},*)"), q(qq));
    }
    if let Some(r) = s.strip_prefix("final(") {
        return ("final(*)".into(), q(r));
    }
    (s.to_string(), None)
}

fn norm_model(v: &Verdict, chunks: &[(u64, Vec<u8>)]) -> (String, Option<usize>) {
    match v {
        Verdict::Accept { .. } => ("accept".into(), None),
        Verdict::NoFact { .. } => ("nofact".into(), None),
        Verdict::Reject { tx, revert, .. } => {
            let txn = if *tx == 0 {
                "openSession"
            } else {
                "verifyQueries"
            };
            let slot_query = |k: u32| -> Option<usize> {
                let mask = chunks.get(tx - 1)?.0;
                (0..QUERIES).filter(|q| mask >> q & 1 == 1).nth(k as usize)
            };
            let (e, mq) = match *revert {
                Revert::FoldMismatch(k, r) => (format!("FoldMismatch(*,{r})"), slot_query(k)),
                Revert::CodeTableMismatch(k) => ("CodeTableMismatch(*)".into(), slot_query(k)),
                Revert::BadQuery(i) => ("BadQuery(*)".into(), Some(i as usize)),
                r => (r.to_string(), None),
            };
            (format!("{txn}:{e}"), mq)
        }
    }
}

/// Runs `f`, turning a panic into the site `PANIC` (an implementation fault, never listed).
fn guarded(f: impl FnOnce() -> String) -> String {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| "PANIC".into())
}

/// The mask of the chunk whose `verifyQueries` failed (`-` otherwise).
fn failing_mask(v: &Verdict, chunks: &[(u64, Vec<u8>)]) -> String {
    match v {
        Verdict::Reject { tx, .. } if *tx > 0 => {
            chunks.get(tx - 1).map_or("-".into(), |c| c.0.to_string())
        }
        _ => "-".into(),
    }
}

fn split_query(s: &str) -> (String, Option<usize>) {
    match s.rsplit_once('#') {
        Some((m, q)) => (m.to_string(), q.parse().ok()),
        None => (s.to_string(), None),
    }
}

/// The words of a Rust seal region `(start, len)` chosen at random, and its query if any.
fn pick_region(rng: &mut Rng) -> (&'static str, usize, usize, Option<usize>) {
    let fixed: [(&str, usize, usize); 11] = [
        ("out", 0, 32),
        ("po2", 32, 1),
        ("code-top", 33, 128),
        ("data/accum/check-top", 161, 384),
        ("nonce-A", 545, 2),
        ("coeff_u", 547, 2636),
        ("nonce-B", 3183, 2),
        ("fri-tops", 3185, 384),
        ("final", 3569, 256),
        ("nonce-Q", 3825, 2),
        ("query", 0, 0),
    ];
    let (name, a, n) = fixed[rng.below(fixed.len())];
    if name != "query" {
        return (name, a, n, None);
    }
    let q = rng.below(QUERIES);
    let t = TREES[rng.below(7)];
    let o = query_tree_offset(q, t);
    if rng.below(2) == 0 {
        (t.name(), o, t.leaf_words(), Some(q))
    } else {
        (t.name(), o + t.leaf_words(), 8 * t.path_len(), Some(q))
    }
}

fn seal_case(rng: &mut Rng, c: &Corpus, table: &CodeTable, ablate: bool) -> Case {
    let mut w = c.words.clone();
    let mut query = None;
    let class = match rng.below(10) {
        0..=5 => {
            let (name, a, n, q) = pick_region(rng);
            let at = a + rng.below(n);
            w[at] ^= 1 << rng.below(32);
            query = q;
            format!("seal.flip.{name}{}", if q.is_some() { ".q" } else { "" })
        }
        6 | 7 => {
            let (name, a, n, q) = pick_region(rng);
            let at = a + rng.below(n);
            w[at] = P + rng.below(1000) as u32;
            query = q;
            format!("seal.word>=P.{name}")
        }
        8 => {
            if rng.below(2) == 0 {
                let k = 1 + rng.below(8);
                w.truncate(w.len() - k);
                "seal.truncate".into()
            } else {
                let k = 1 + rng.below(8);
                w.extend((0..k).map(|_| rng.next() as u32 % P));
                "seal.extend".into()
            }
        }
        _ => {
            let (a, b) = (rng.below(QUERIES), rng.below(QUERIES));
            let (oa, ob) = (
                SEAL_FIXED_WORDS + a * SEAL_QUERY_WORDS,
                SEAL_FIXED_WORDS + b * SEAL_QUERY_WORDS,
            );
            for i in 0..SEAL_QUERY_WORDS {
                w.swap(oa + i, ob + i);
            }
            "seal.swap-queries".into()
        }
    };
    let rust = guarded(|| rust_verdict(&c.receipt, &w, ablate).0);
    let opts = Opts {
        ablate_pow: [ablate; 3],
        ..Default::default()
    };
    let model = guarded(|| match encode_session(&w, table, "unbound") {
        Ok(s) => {
            let mut tr = Trace::default();
            let v = run_session(table, opts, &s.fixed, &s.chunks, &mut tr);
            let (m, _) = norm_model(&v, &s.chunks);
            format!("{m}#{}", failing_mask(&v, &s.chunks))
        }
        Err(e) => format!("refusal({})#-", refusal_kind(&e.to_string())),
    });
    let (model, mq) = split_query(&model);
    let _ = verify_seal;
    let (rust, _) = norm_rust(&rust);
    Case {
        class,
        rust,
        model,
        query,
        model_query: mq,
    }
}

/// A fixed-part region (offset, length) at random.
fn fixed_region(rng: &mut Rng) -> (&'static str, usize, usize) {
    let r: [(&str, usize, usize); 10] = [
        ("out", O_OUT, 96),
        ("data-top", O_DATA, 512),
        ("accum-top", O_ACCUM, 512),
        ("check-top", O_CHECK, 512),
        ("nonce-A", O_NA, 8),
        ("coeff_u", O_CU, CU_LEN),
        ("nonce-B", O_NB, 8),
        ("fri-tops", O_FRI, 1536),
        ("final", O_FIN, FIN_LEN),
        ("nonce-Q", O_NQ, 8),
    ];
    r[rng.below(r.len())]
}

fn enc_case(
    rng: &mut Rng,
    c: &Corpus,
    base: &Session,
    others: &[Session],
    table: &CodeTable,
    ablate: bool,
) -> Case {
    let mut s = base.clone();
    let mut query = None;
    let k = rng.below(s.chunks.len());
    let nq = s.chunks[k].0.count_ones() as usize;
    let class = match rng.below(17) {
        15 => {
            let c = s.chunks[k].clone();
            s.chunks.push(c);
            "enc.dup-chunk".into()
        }
        16 => {
            s.chunks.remove(k);
            "enc.drop-chunk".into()
        }
        14 => {
            // Another session's chunk (its mask and data) in place of this one's.
            let o = &others[rng.below(others.len())];
            let j = rng.below(o.chunks.len());
            s.chunks[k] = o.chunks[j].clone();
            "enc.other-session".into()
        }
        0..=3 => {
            let (name, o, n) = fixed_region(rng);
            let at = o + rng.below(n);
            s.fixed[at] ^= 1 << rng.below(8);
            format!("enc.flip-fixed.{name}")
        }
        4..=7 => {
            let data = &mut s.chunks[k].1;
            let (name, lo, hi) = match rng.below(3) {
                0 => ("leaves", 0, LEAF_REGION * nq),
                1 => ("code-sibs", LEAF_REGION * nq, MIN_CHUNK_PER_QUERY * nq),
                _ => ("streams", MIN_CHUNK_PER_QUERY * nq, data.len()),
            };
            if hi > lo {
                let at = lo + rng.below(hi - lo);
                data[at] ^= 1 << rng.below(8);
                if name != "streams" {
                    let slot = (at - lo)
                        / if name == "leaves" {
                            LEAF_REGION
                        } else {
                            CODE_SIBS_BYTES
                        };
                    query = (0..QUERIES)
                        .filter(|q| s.chunks[k].0 >> q & 1 == 1)
                        .nth(slot);
                }
            }
            format!("enc.flip-chunk.{name}")
        }
        8 => {
            // A full limb set to ≥ P^8 (fixed part or a leaf).
            if rng.below(2) == 0 {
                let (o, limbs) = if rng.below(2) == 0 {
                    (O_FIN, 32)
                } else {
                    (O_CU, 11)
                };
                let at = o + 31 * rng.below(limbs);
                s.fixed[at..at + 31].fill(0xff);
                "enc.limb>=P^8.fixed".into()
            } else {
                let slot = rng.below(nq);
                let at = slot * LEAF_REGION + Tree::Data.leaf_offset() + 31 * rng.below(16);
                s.chunks[k].1[at..at + 31].fill(0xff);
                query = (0..QUERIES)
                    .filter(|q| s.chunks[k].0 >> q & 1 == 1)
                    .nth(slot);
                "enc.limb>=P^8.leaf".into()
            }
        }
        9 => {
            // A word ≥ P: a nonce, an out word, or a remainder.
            let at = [
                O_NA,
                O_NA + 4,
                O_NB,
                O_NQ + 4,
                O_OUT,
                O_OUT + 32,
                O_CU + CU_LEN - 4,
            ][rng.below(7)];
            let v = u32::from_be_bytes(s.fixed[at..at + 4].try_into().unwrap());
            let nv = v.wrapping_add(P).max(P);
            s.fixed[at..at + 4].copy_from_slice(&nv.to_be_bytes());
            "enc.word>=P".into()
        }
        10 => {
            let d = &mut s.chunks[k].1;
            match rng.below(4) {
                0 => {
                    d.pop();
                }
                1 => d.push(0),
                2 => d.truncate(d.len() - 32),
                _ => d.extend([0u8; 32]),
            }
            "enc.chunk-length".into()
        }
        11 => {
            let m = &mut s.chunks[k].0;
            match rng.below(3) {
                0 => *m ^= 1 << rng.below(QUERIES),
                1 => *m = 0,
                _ => *m = 1 << QUERIES,
            }
            "enc.mask".into()
        }
        12 => {
            s.chunks.reverse();
            "enc.chunk-order".into()
        }
        _ => {
            if nq >= 2 {
                let (a, b) = (rng.below(nq), rng.below(nq));
                let d = &mut s.chunks[k].1;
                for i in 0..LEAF_REGION {
                    d.swap(a * LEAF_REGION + i, b * LEAF_REGION + i);
                }
            }
            "enc.swap-leaf-blocks".into()
        }
    };
    let opts = Opts {
        ablate_pow: [ablate; 3],
        ..Default::default()
    };
    let model = guarded(|| {
        let mut tr = Trace::default();
        let v = run_session(table, opts, &s.fixed, &s.chunks, &mut tr);
        let (m, _) = norm_model(&v, &s.chunks);
        format!("{m}#{}", failing_mask(&v, &s.chunks))
    });
    let (model, mq) = split_query(&model);
    let rust = guarded(|| match decode_session(&s.fixed, &s.chunks, table) {
        Ok(seal) => norm_rust(&rust_verdict(&c.receipt, &seal.to_words(), ablate).0).0,
        Err(e) => format!("decode-refused({})", decode_kind(&e.to_string())),
    });
    Case {
        class,
        rust,
        model,
        query,
        model_query: mq,
    }
}

/// The checked-in site map: `class-glob | rust-glob | model-glob` lines (`*` matches any run of
/// characters).
fn site_map() -> Vec<(String, String, String)> {
    include_str!("../data/site-map.txt")
        .lines()
        .map(|l| l.split('#').next().unwrap().trim())
        .filter(|l| !l.is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('|').map(str::trim).collect();
            assert_eq!(f.len(), 3, "site map line {l}");
            (f[0].into(), f[1].into(), f[2].into())
        })
        .collect()
}

fn glob(p: &str, s: &str) -> bool {
    let parts: Vec<&str> = p.split('*').collect();
    if parts.len() == 1 {
        return p == s;
    }
    let mut rest = s;
    for (i, part) in parts.iter().enumerate() {
        if i == 0 {
            match rest.strip_prefix(part) {
                Some(r) => rest = r,
                None => return false,
            }
        } else if i == parts.len() - 1 {
            return rest.ends_with(part);
        } else {
            match rest.find(part) {
                Some(j) => rest = &rest[j + part.len()..],
                None => return false,
            }
        }
    }
    true
}

#[test]
fn site_map_parses() {
    assert!(site_map().len() > 10);
    assert!(glob("merkle(*,*)", "merkle(data,*)"));
    assert!(glob("verifyQueries:*", "verifyQueries:BadQuery(*)"));
    assert!(!glob("pow(A)", "pow(B)"));
}

#[test]
#[ignore = "needs the k1 seal corpus; runs FUZZ_SECONDS"]
fn mutation_fuzzer() {
    let secs: u64 = std::env::var("FUZZ_SECONDS").map_or(30, |s| s.parse().unwrap());
    let threads: usize = std::env::var("FUZZ_THREADS").map_or(8, |s| s.parse().unwrap());
    let seed: u64 = std::env::var("FUZZ_SEED").map_or(0x5eed, |s| s.parse().unwrap());
    let table = Arc::new(table());
    let corpus = Arc::new(corpus());
    let sessions: Arc<Vec<Session>> = Arc::new(
        corpus
            .iter()
            .map(|c| encode_session(&c.words, &table, "unbound").unwrap())
            .collect(),
    );
    let map = Arc::new(site_map());
    type Counts = BTreeMap<(String, String, String, bool), (u64, bool)>;
    let counts: Arc<Mutex<Counts>> = Arc::default();
    let query_mismatch: Arc<Mutex<Vec<String>>> = Arc::default();
    let deadline = Instant::now() + Duration::from_secs(secs);
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let (table, corpus, sessions, map, counts, qm) = (
                table.clone(),
                corpus.clone(),
                sessions.clone(),
                map.clone(),
                counts.clone(),
                query_mismatch.clone(),
            );
            std::thread::spawn(move || {
                let mut rng = Rng(seed ^ (0x9e3779b97f4a7c15u64.wrapping_mul(t as u64 + 1)));
                let mut local: Counts = BTreeMap::new();
                while Instant::now() < deadline {
                    let i = rng.below(corpus.len());
                    let ablate = rng.below(4) == 0;
                    let c = if rng.below(2) == 0 {
                        seal_case(&mut rng, &corpus[i], &table, ablate)
                    } else {
                        enc_case(
                            &mut rng,
                            &corpus[i],
                            &sessions[i],
                            &sessions,
                            &table,
                            ablate,
                        )
                    };
                    let listed = map.iter().any(|(cl, r, m)| {
                        glob(cl, &c.class) && glob(r, &c.rust) && glob(m, &c.model)
                    });
                    let e = local
                        .entry((c.class.clone(), c.rust.clone(), c.model.clone(), ablate))
                        .or_insert((0, listed));
                    e.0 += 1;
                    // A single query's opening changed and the model failed in a chunk: the
                    // chunk holds that query (a multiproof stream is the chunk's own, so the
                    // first query it reports may be another one sharing the changed node).
                    if let (Some(q), Some(mask)) = (c.query, c.model_query) {
                        if mask >> q & 1 == 0 {
                            qm.lock().unwrap().push(format!(
                                "{} rust {} model {} q {q} mask {mask:#x}",
                                c.class, c.rust, c.model
                            ));
                        }
                    }
                }
                let mut g = counts.lock().unwrap();
                for (k, v) in local {
                    let e = g.entry(k).or_insert((0, v.1));
                    e.0 += v.0;
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let counts = counts.lock().unwrap();
    let total: u64 = counts.values().map(|v| v.0).sum();
    let mut pairs: BTreeMap<(String, String, bool), u64> = BTreeMap::new();
    let mut unlisted = Vec::new();
    for ((class, r, m, ablate), (n, listed)) in counts.iter() {
        *pairs.entry((r.clone(), m.clone(), *listed)).or_default() += n;
        if !listed {
            unlisted.push(format!("{class} | {r} | {m} (ablated {ablate}): {n}"));
        }
    }
    println!("{total} cases in {secs} s on {threads} threads; pairs (Rust | model | listed):");
    for ((r, m, l), n) in &pairs {
        println!("  {n:>9}  {r} | {m}{}", if *l { "" } else { "   UNLISTED" });
    }
    if let Ok(p) = std::env::var("FUZZ_REPORT") {
        let rows: Vec<_> = counts
            .iter()
            .map(|((class, r, m, ablate), (n, listed))| {
                serde_json::json!({"class": class, "rust": r, "model": m, "ablated": ablate, "count": n, "listed": listed})
            })
            .collect();
        std::fs::write(
            p,
            serde_json::to_string_pretty(&serde_json::json!({"total": total, "seconds": secs, "threads": threads, "rows": rows})).unwrap(),
        )
        .unwrap();
    }
    let qm = query_mismatch.lock().unwrap();
    for x in qm.iter().take(20) {
        println!("query mismatch: {x}");
    }
    for u in unlisted.iter().take(50) {
        println!("UNLISTED: {u}");
    }
    assert!(unlisted.is_empty(), "{} unlisted pairs", unlisted.len());
    assert!(qm.is_empty(), "{} query mismatches", qm.len());
}
