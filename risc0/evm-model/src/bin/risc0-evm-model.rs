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

//! The model's command line (also for Foundry's `vm.ffi`):
//!
//! ```text
//! risc0-evm-model encode <seal> [--plan unbound|bound|all] --out <dir>
//!     the fixed part and chunks as the V4 Foundry tests read them (fixed.bin, plan.bin,
//!     mp_<k>.bin)
//! risc0-evm-model ffi-encode <seal> [--plan P]
//!     0x-hex of abi.encode(bytes fixed, uint64[] masks, bytes[] chunks)
//! risc0-evm-model verify <seal> [--plan P]
//!     encodes and runs the session; JSON verdict (exit 0 accept, 1 reject, 2 refusal)
//! risc0-evm-model verify-dir <dir>
//!     runs fixed.bin and the plan's chunks of a vector directory; JSON verdict
//! risc0-evm-model ffi-verify <seal> [--plan P]
//!     0x-hex of abi.encode(bool accepted, uint256 tx, bytes revertData)
//! risc0-evm-model trace <seal> [--plan P]
//!     the model's trace (risc0_zkp::verify::trace keys)
//! risc0-evm-model force <seal> <case> --out <dir> [--no-regrind]
//!     an encoding-level negative of App. F.3 (I-NONCANON-*, I-PO2, I-HALF), PoW sites after the
//!     change re-ground so the case reaches its own check (a test hook: built with
//!     `--features test-hooks` only)
//! ```
//! Every command takes `--table <code-level16.bin>` (default: `RISC0_EVM_MODEL_CODE_TABLE` or
//! the corpus path).

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use risc0_evm_model::{
    codec::{self, Session},
    consts::*,
    facts::{run_session, Opts, Verdict},
    seal::words_of,
    table::CodeTable,
    trace::Trace,
};
#[cfg(feature = "test-hooks")]
use risc0_evm_model::{
    codec::{apply_noncanon, Force, Noncanon},
    field::mont_encode,
    seal::Seal,
};

struct Args {
    pos: Vec<String>,
    plan: String,
    out: Option<PathBuf>,
    table: Option<String>,
    regrind: bool,
}

fn parse(argv: &[String]) -> Result<Args> {
    let mut a = Args {
        pos: Vec::new(),
        plan: "unbound".into(),
        out: None,
        table: None,
        regrind: true,
    };
    let mut it = argv.iter();
    while let Some(x) = it.next() {
        match x.as_str() {
            "--plan" => a.plan = it.next().context("--plan")?.clone(),
            "--out" => a.out = Some(it.next().context("--out")?.into()),
            "--table" => a.table = Some(it.next().context("--table")?.clone()),
            "--no-regrind" => a.regrind = false,
            _ => a.pos.push(x.clone()),
        }
    }
    Ok(a)
}

fn read_seal(p: &str) -> Result<Vec<u32>> {
    words_of(&std::fs::read(p).with_context(|| p.to_string())?).context("seal length")
}

fn w32(x: u64) -> [u8; 32] {
    let mut w = [0u8; 32];
    w[24..].copy_from_slice(&x.to_be_bytes());
    w
}

fn abi_bytes(b: &[u8]) -> Vec<u8> {
    let mut out = w32(b.len() as u64).to_vec();
    out.extend(b);
    out.resize(32 + b.len().div_ceil(32) * 32, 0);
    out
}

/// abi.encode(bytes, uint64[], bytes[]).
fn abi_session(s: &Session) -> Vec<u8> {
    let fixed = abi_bytes(&s.fixed);
    let mut masks = w32(s.chunks.len() as u64).to_vec();
    for (m, _) in &s.chunks {
        masks.extend(w32(*m));
    }
    let tails: Vec<Vec<u8>> = s.chunks.iter().map(|(_, d)| abi_bytes(d)).collect();
    let mut chunks = w32(s.chunks.len() as u64).to_vec();
    let mut off = 32 * s.chunks.len();
    for t in &tails {
        chunks.extend(w32(off as u64));
        off += t.len();
    }
    for t in &tails {
        chunks.extend(t);
    }
    let mut out = Vec::new();
    out.extend(w32(96));
    out.extend(w32((96 + fixed.len()) as u64));
    out.extend(w32((96 + fixed.len() + masks.len()) as u64));
    out.extend(fixed);
    out.extend(masks);
    out.extend(chunks);
    out
}

fn verdict_json(v: &Verdict) -> serde_json::Value {
    match v {
        Verdict::Accept { claim } => serde_json::json!({
            "verdict": "accept", "claim": hex::encode(claim), "site": "accept"
        }),
        Verdict::Reject { tx, mask, revert } => serde_json::json!({
            "verdict": "reject",
            "site": v.site(),
            "tx": tx,
            "transaction": if *tx == 0 { "openSession".to_string() } else { format!("verifyQueries[{}]", tx - 1) },
            "mask": format!("{mask:#x}"),
            "error": revert.to_string(),
            "selector": format!("0x{}", hex::encode(revert.selector())),
            "revert_data": format!("0x{}", hex::encode(revert.abi())),
            "contract": format!("{:?}", revert.contract()),
        }),
        Verdict::NoFact { done } => serde_json::json!({
            "verdict": "nofact", "site": v.site(), "done": format!("{done:#x}")
        }),
    }
}

fn write_dir(dir: &Path, s: &Session) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("fixed.bin"), &s.fixed)?;
    let mut plan = w32(s.chunks.len() as u64).to_vec();
    for (m, _) in &s.chunks {
        plan.extend(w32(*m));
    }
    std::fs::write(dir.join("plan.bin"), plan)?;
    for (k, (_, d)) in s.chunks.iter().enumerate() {
        std::fs::write(dir.join(format!("mp_{k}.bin")), d)?;
    }
    Ok(())
}

fn read_dir(dir: &Path) -> Result<Session> {
    let fixed = std::fs::read(dir.join("fixed.bin"))?;
    let plan = std::fs::read(dir.join("plan.bin"))?;
    let n = u64::from_be_bytes(plan[24..32].try_into()?) as usize;
    let mut chunks = Vec::new();
    for k in 0..n {
        let m = u64::from_be_bytes(plan[32 * (k + 1) + 24..32 * (k + 2)].try_into()?);
        let p = dir.join(format!("mp_{k}.bin"));
        chunks.push((
            m,
            if p.exists() {
                std::fs::read(p)?
            } else {
                Vec::new()
            },
        ));
    }
    Ok(Session {
        fixed,
        chunks,
        positions: [0; QUERIES],
    })
}

/// What [force] gives: the session, the re-ground PoW sites (site, nonce), and the Rust seal of a
/// case that changes it.
#[cfg(feature = "test-hooks")]
type Forced = (Session, Vec<(usize, u64)>, Option<Vec<u32>>);

/// An encoding-level negative of App. F.3 for `seal`: the forced encoding and the PoW sites
/// re-ground after the change.
#[cfg(feature = "test-hooks")]
fn force(words: &[u32], case: &str, table: &CodeTable, regrind: bool) -> Result<Forced> {
    let mut s = Seal::parse(words).context("seal length")?;
    let mut f = Force::default();
    let mut opts = Opts::default();
    // Sites after the change, and whether the Rust seal changes (re-ground as Rust replays it).
    let (nc, sites): (Option<Noncanon>, Vec<usize>) = match case {
        "I-NONCANON-OUT" => (Some(Noncanon::Out(0)), vec![]),
        "I-NONCANON-HALF" => (Some(Noncanon::Out(8)), vec![]),
        "I-NONCANON-COEFF" => (Some(Noncanon::Coeff), vec![1, 2]),
        "I-NONCANON-FINAL" => (Some(Noncanon::Final), vec![2]),
        "I-NONCANON-REM-COEFF" => (Some(Noncanon::RemCoeff(0)), vec![1, 2]),
        "I-NONCANON-REM-ACCUM" => (Some(Noncanon::RemAccum), vec![]),
        "I-NONCANON-REM-CODE" => (Some(Noncanon::RemCode), vec![]),
        c if c.starts_with("I-NONCANON-LEAF-") => {
            let t = Tree::from_name(&c["I-NONCANON-LEAF-".len()..]).context("tree")?;
            (Some(Noncanon::Leaf(t)), vec![])
        }
        "I-PO2" => {
            // A seal whose po2 word is 16, A and B re-ground for its transcript (as Rust replays
            // it): encoded with 17 inserted.
            s.po2 = 16;
            f.any_po2 = true;
            opts.po2_canon = risc0_evm_model::field::mont_decode(16);
            (None, vec![0, 1])
        }
        "I-HALF" => {
            // out[16] (claim half-word 0) + 2^16: a canonical word Rust reads, Facts' half-word
            // check rejects; A, B and the query PoW re-ground for the changed transcript.
            let v = risc0_evm_model::field::mont_decode(s.out[16]) + (1 << 16);
            s.out[16] = mont_encode(v);
            (None, vec![0, 1, 2])
        }
        _ => bail!("unknown case {case}"),
    };
    let mut sess = codec::encode_seal(
        &Seal::parse(words).unwrap(),
        table,
        "unbound",
        &Force::default(),
    )?;
    if nc.is_none() {
        // The Rust-level change goes through the encoder (forced where it refuses).
        sess.fixed = codec::encode_fixed(&s, table, &f)?;
    }
    if let Some(nc) = nc {
        apply_noncanon(&mut sess, nc)?;
    }
    let mut ground = Vec::new();
    if regrind && !sites.is_empty() {
        let o = Opts {
            skip_statement: true,
            ..opts
        };
        ground = codec::regrind(&mut sess.fixed, &sites, o)?;
    }
    // The Rust seal of a case that changes it (I-PO2, I-HALF), with the re-ground nonces.
    let rust = nc.is_none().then(|| {
        for (site, n) in &ground {
            let w = [(*n >> 32) as u32, *n as u32];
            match site {
                0 => s.nonce_a = w,
                1 => s.nonce_b = w,
                _ => s.nonce_q = w,
            }
        }
        s.to_words()
    });
    Ok((sess, ground, rust))
}

fn main() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().context("command")?.clone();
    let a = parse(&argv[1..])?;
    let table = CodeTable::load(a.table.as_deref())?;
    match cmd.as_str() {
        "encode" | "ffi-encode" => {
            let s = codec::encode_session(&read_seal(&a.pos[0])?, &table, &a.plan)?;
            if cmd == "ffi-encode" {
                println!("0x{}", hex::encode(abi_session(&s)));
            } else {
                write_dir(a.out.as_deref().context("--out")?, &s)?;
                println!(
                    "{}",
                    serde_json::json!({
                        "fixed": s.fixed.len(),
                        "chunks": s.chunks.iter().map(|(m, d)| serde_json::json!({"mask": format!("{m:#x}"), "bytes": d.len()})).collect::<Vec<_>>(),
                        "positions": s.positions.to_vec(),
                    })
                );
            }
        }
        "verify" | "ffi-verify" | "trace" => {
            let (v, tr) = risc0_evm_model::verify_seal(
                &read_seal(&a.pos[0])?,
                &table,
                &a.plan,
                Opts::default(),
            );
            if cmd == "trace" {
                print!("{}", tr.to_text());
                return Ok(());
            }
            let v = match v {
                Ok(claim) => Verdict::Accept { claim },
                Err(risc0_evm_model::SealError::Rejected(v)) => v,
                Err(risc0_evm_model::SealError::Refused(e)) => {
                    if cmd == "ffi-verify" {
                        bail!("{e}");
                    }
                    println!(
                        "{}",
                        serde_json::json!({"verdict": "refused", "site": format!("{e}")})
                    );
                    std::process::exit(2);
                }
            };
            if cmd == "ffi-verify" {
                let (ok, tx, data) = match &v {
                    Verdict::Accept { .. } => (1u64, 0u64, Vec::new()),
                    Verdict::Reject { tx, revert, .. } => (0, *tx as u64, revert.abi()),
                    Verdict::NoFact { .. } => (0, u64::MAX, Vec::new()),
                };
                let mut out = Vec::new();
                out.extend(w32(ok));
                out.extend(w32(tx));
                out.extend(w32(96));
                out.extend(abi_bytes(&data));
                println!("0x{}", hex::encode(out));
            } else {
                println!("{}", verdict_json(&v));
                std::process::exit(if matches!(v, Verdict::Accept { .. }) {
                    0
                } else {
                    1
                });
            }
        }
        "verify-dir" => {
            let s = read_dir(Path::new(&a.pos[0]))?;
            let mut tr = Trace::default();
            let v = run_session(&table, Opts::default(), &s.fixed, &s.chunks, &mut tr);
            println!("{}", verdict_json(&v));
            std::process::exit(if matches!(v, Verdict::Accept { .. }) {
                0
            } else {
                1
            });
        }
        #[cfg(not(feature = "test-hooks"))]
        "force" => bail!("force is a test hook: build with --features test-hooks"),
        #[cfg(feature = "test-hooks")]
        "force" => {
            let (s, ground, rust) = force(&read_seal(&a.pos[0])?, &a.pos[1], &table, a.regrind)?;
            let dir = a.out.as_deref().context("--out")?;
            write_dir(dir, &s)?;
            if let Some(w) = rust {
                std::fs::write(dir.join("rust.seal"), risc0_evm_model::seal::bytes_of(&w))?;
            }
            let mut tr = Trace::default();
            let v = run_session(&table, Opts::default(), &s.fixed, &s.chunks, &mut tr);
            let mut j = verdict_json(&v);
            j["reground"] = serde_json::json!(ground
                .iter()
                .map(|(site, n)| {
                    let name = ["A", "B", "query"][*site];
                    serde_json::json!({"site": name, "nonce": n})
                })
                .collect::<Vec<_>>());
            println!("{j}");
        }
        _ => bail!("unknown command {cmd}"),
    }
    Ok(())
}
