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

//! Measurements of the Keccak identity stage on the CPU (build without GPU features).
//!
//! ```text
//! keccak-identity-bench stage <inner.bin> <n>   n consecutive identity_keccak proofs of a
//!                                               bincode Poseidon2 succinct receipt (OS noise),
//!                                               the query PoW on the CPU grinder, timed apart;
//!                                               each proof verified under keccak_identity()
//! keccak-identity-bench grind <bits> <trials>   CPU grinds of fresh transcript states
//! keccak-identity-bench rate <millions>         the CPU grinder's hash rate (no early stop)
//! ```
//!
//! Threads: RAYON_NUM_THREADS and the affinity mask (the recursion C++ kernels size their pool
//! from hardware_concurrency(), so only `taskset` bounds them).

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{bail, ensure, Context, Result};
use risc0_zkp::{
    core::hash::keccak::keccak256,
    prove::pow::{grind_cpu, hash_rate, PowGrinder},
};
use risc0_zkvm::{
    recursion::{identity_keccak_with_grinder, keccak_seal_bytes},
    sha::Digestible,
    ReceiptClaim, SuccinctReceipt, VerifierContext,
};

fn status_kib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}

fn mib(kib: u64) -> f64 {
    kib as f64 / 1024.0
}

/// The CPU grinder, timing each search.
#[derive(Default)]
struct TimedCpuGrinder {
    last: Mutex<Option<(u32, u64, f64)>>,
}

impl PowGrinder for TimedCpuGrinder {
    fn grind(&self, state: &[u8; 32], bits: u32, start: u64) -> Option<u64> {
        let t = Instant::now();
        let n = grind_cpu(state, bits, start);
        *self.last.lock().unwrap() = Some((bits, n, t.elapsed().as_secs_f64()));
        Some(n)
    }
}

/// Mean, max and empirical p99 (the ⌈0.99·n⌉-th smallest).
fn stats(v: &[f64]) -> (f64, f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    let mean = s.iter().sum::<f64>() / n as f64;
    let p99 = s[((0.99 * n as f64).ceil() as usize).max(1) - 1];
    (mean, s[n - 1], p99)
}

fn stage(path: &str, n: usize) -> Result<()> {
    let inner: SuccinctReceipt<ReceiptClaim> =
        bincode::deserialize(&std::fs::read(path).context("read inner receipt")?)?;
    inner.verify_integrity().context("inner receipt")?;
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_default();
    println!(
        "# stage n={n} threads={threads} inner seal {} B; hwm at start {:.0} MiB",
        inner.seal.len() * 4,
        mib(status_kib("VmHWM:"))
    );
    let ctx = VerifierContext::keccak_identity();
    let grinder = Arc::new(TimedCpuGrinder::default());
    let (mut stage_s, mut grind_s, mut total_s) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let t = Instant::now();
        let receipt = identity_keccak_with_grinder(&inner, Some(grinder.clone()))?;
        let total = t.elapsed().as_secs_f64();
        let (bits, nonce, grind) = grinder.last.lock().unwrap().take().context("no grind")?;
        ensure!(bits == 32);
        let tv = Instant::now();
        receipt
            .verify_integrity_with_context(&ctx)
            .context("keccak identity receipt failed to verify")?;
        let verify = tv.elapsed().as_secs_f64();
        ensure!(
            receipt.claim.digest() == inner.claim.digest(),
            "claim changed"
        );
        let seal = keccak_seal_bytes(&receipt)?;
        if i == 0 && receipt.verify_integrity().is_ok() {
            bail!("the default context accepted a Keccak identity receipt");
        }
        let stage = total - grind;
        println!(
            "proof i={i} stage_s={stage:.3} grind_s={grind:.3} total_s={total:.3} \
             nonce={nonce} seal_bytes={} verify_s={verify:.3} hwm_mib={:.0} rss_mib={:.0}",
            seal.len(),
            mib(status_kib("VmHWM:")),
            mib(status_kib("VmRSS:"))
        );
        stage_s.push(stage);
        grind_s.push(grind);
        total_s.push(total);
    }
    let warm = &stage_s[1.min(n - 1)..];
    let (sm, sx, sp) = stats(&stage_s);
    let (wm, wx, wp) = stats(warm);
    let (gm, gx, gp) = stats(&grind_s);
    let (tm, tx, tp) = stats(&total_s);
    println!(
        "summary n={n} threads={threads} stage_mean={sm:.3} stage_max={sx:.3} stage_p99={sp:.3} \
         cold={:.3} warm_mean={wm:.3} warm_max={wx:.3} warm_p99={wp:.3} \
         grind_mean={gm:.3} grind_max={gx:.3} grind_p99={gp:.3} \
         total_mean={tm:.3} total_max={tx:.3} total_p99={tp:.3} hwm_mib={:.0}",
        stage_s[0],
        mib(status_kib("VmHWM:"))
    );
    Ok(())
}

fn grind(bits: u32, trials: usize) -> Result<()> {
    let mut v = Vec::new();
    for k in 0..trials {
        let s = keccak256(format!("keccak-identity-bench grind {k}").as_bytes());
        let t = Instant::now();
        let n = grind_cpu(&s, bits, 0);
        let dt = t.elapsed().as_secs_f64();
        // Hashes tried: the valid nonces below n (lo < P in each hi) plus the hit.
        let hashes = (n >> 32) * risc0_zkp::field::baby_bear::P as u64 + (n & 0xffff_ffff) + 1;
        println!(
            "grind bits={bits} k={k} nonce={n} hashes={hashes} secs={dt:.3} rate_mhs={:.1}",
            hashes as f64 / dt / 1e6
        );
        v.push(dt);
    }
    let (m, x, _) = stats(&v);
    println!("grind_summary bits={bits} trials={trials} mean={m:.3} max={x:.3}");
    Ok(())
}

fn rate(millions: u64) -> Result<()> {
    let s = keccak256(b"keccak-identity-bench rate");
    let (hashes, secs, hits) = hash_rate(&s, millions * 1_000_000, 24);
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_default();
    println!(
        "rate threads={threads} hashes={hashes} secs={secs:.3} rate_mhs={:.1} hits24={hits} \
         expected_hits24={:.1}",
        hashes as f64 / secs / 1e6,
        hashes as f64 / (1u64 << 24) as f64
    );
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize| a.get(i).map(String::as_str);
    match arg(1) {
        Some("stage") => stage(
            arg(2).context("inner receipt path")?,
            arg(3).map(str::parse).transpose()?.unwrap_or(3),
        ),
        Some("grind") => grind(
            arg(2).map(str::parse).transpose()?.unwrap_or(32),
            arg(3).map(str::parse).transpose()?.unwrap_or(4),
        ),
        Some("rate") => rate(arg(2).map(str::parse).transpose()?.unwrap_or(2048)),
        _ => bail!("usage: keccak-identity-bench stage <inner.bin> <n> | grind <bits> <trials> | rate <millions>"),
    }
}
