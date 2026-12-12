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

//! Shared by the corpus tests: the seal corpus, the code table, and the Rust verifier's verdict
//! with its trace (`risc0_zkp::verify::trace`).

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use risc0_evm_model::{seal::words_of, table::CodeTable};
use risc0_zkp::{fault, verify::trace};
use risc0_zkvm::{ReceiptClaim, SuccinctReceipt, VerifierContext};

/// The k1 corpus: `RISC0_K1_SEALS_DIR` (k1-NNN.seal and .receipt.bincode, code-level16.bin;
/// default the V3 seals) and `RISC0_K1_LOCAL_SEALS` (seal_N.bin of the inner receipt of
/// k1-000; default the V4 prototype's).
pub fn seals_dir() -> PathBuf {
    std::env::var("RISC0_K1_SEALS_DIR")
        .unwrap_or_else(|_| "/home/user/build/pq-impl/seals".into())
        .into()
}

pub fn local_seals_dir() -> PathBuf {
    std::env::var("RISC0_K1_LOCAL_SEALS")
        .unwrap_or_else(|_| "/home/user/build/pq-impl/sol/seals-local".into())
        .into()
}

pub fn injected_dir() -> PathBuf {
    std::env::var("RISC0_INJECTED_SEALS_DIR")
        .unwrap_or_else(|_| "/home/user/build/pq-impl/seals/injected".into())
        .into()
}

pub fn table() -> CodeTable {
    CodeTable::load(Some(seals_dir().join("code-level16.bin").to_str().unwrap())).unwrap()
}

/// One corpus seal: name, words, and the receipt whose claim it proves.
pub struct Corpus {
    pub name: String,
    pub words: Vec<u32>,
    pub receipt: SuccinctReceipt<ReceiptClaim>,
}

fn receipt(p: &Path) -> SuccinctReceipt<ReceiptClaim> {
    bincode::deserialize(&std::fs::read(p).unwrap()).unwrap()
}

/// Every corpus seal: k1-NNN (own receipts) and seal_N (k1-000's claim).
pub fn corpus() -> Vec<Corpus> {
    let d = seals_dir();
    let mut out = Vec::new();
    let mut names: Vec<_> = std::fs::read_dir(&d)
        .unwrap()
        .filter_map(|e| {
            let n = e.unwrap().file_name().to_string_lossy().to_string();
            n.strip_suffix(".seal").map(String::from)
        })
        .filter(|n| n.starts_with("k1-"))
        .collect();
    names.sort();
    for n in names {
        let r = receipt(&d.join(format!("{n}.receipt.bincode")));
        let words = words_of(&std::fs::read(d.join(format!("{n}.seal"))).unwrap()).unwrap();
        assert_eq!(words, r.seal, "{n}");
        out.push(Corpus {
            name: n,
            words,
            receipt: r,
        });
    }
    let template = receipt(&d.join("k1-000.receipt.bincode"));
    for k in 0..6 {
        let p = local_seals_dir().join(format!("seal_{k}.bin"));
        let words = words_of(&std::fs::read(&p).unwrap()).unwrap();
        out.push(Corpus {
            name: format!("seal_{k}"),
            words,
            receipt: template.clone(),
        });
    }
    out
}

/// The Rust verifier on `words` in `template`'s place, under `keccak_identity()`, with every
/// PoW check ablated if `ablate`: its site (`accept` if it verifies) and trace.
pub fn rust_verdict(
    template: &SuccinctReceipt<ReceiptClaim>,
    words: &[u32],
    ablate: bool,
) -> (String, trace::Trace) {
    let mut r = template.clone();
    r.seal = words.to_vec();
    let run = || {
        trace::with_trace(|| r.verify_integrity_with_context(&VerifierContext::keccak_identity()))
    };
    let (res, t) = if ablate {
        fault::with_pow_checks_ablated(&["A", "B", "query"], run)
    } else {
        run()
    };
    let site = match res {
        Ok(()) => "accept".to_string(),
        Err(e) => t.site.clone().unwrap_or_else(|| format!("unnamed({e})")),
    };
    (site, t)
}
