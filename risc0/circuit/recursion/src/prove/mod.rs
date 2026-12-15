// Copyright 2025 RISC Zero, Inc.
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

//! Prover implementation for the recursion VM.
//!
//! This module contains the recursion [Prover].

mod ctrl_persist;
mod hal;
mod p2fast;
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod pinned;
/// Metal: the trace staged in a shared buffer (C14, `hal/metal/staging.rs`). Only without CUDA and
/// ROCm, whose `pinned.rs` defines the same module.
#[cfg(all(feature = "metal", not(any(feature = "cuda", feature = "rocm"))))]
mod pinned {
    pub(crate) use super::hal::metal::staging::MetalStaged as PinnedTrace;
}
#[cfg(test)]
mod params_tests;
mod preflight;
mod program;
#[cfg(test)]
mod seal_tests;
mod witgen;
pub mod zkr;

use std::{
    cell::RefCell,
    collections::HashMap,
    collections::VecDeque,
    fmt::Debug,
    sync::{Arc, LazyLock},
};

use anyhow::Result;
use cfg_if::cfg_if;
use risc0_core::scope;

static VERBOSE: LazyLock<bool> = LazyLock::new(|| std::env::var("RISC0_VERBOSE").is_ok());
use risc0_zkp::{
    adapter::CircuitInfo,
    core::digest::Digest,
    field::{
        baby_bear::{BabyBear, BabyBearElem, BabyBearExtElem},
        Elem as _,
    },
    hal::{Buffer, CircuitHal, Hal},
    params::StarkParams,
    prove::{poly_group::PolyGroup, pow::PowGrinder},
};
use serde::{Deserialize, Serialize};

use self::{
    hal::{CircuitAccumulator, CircuitWitnessGenerator},
    witgen::WitnessGenerator,
};
use crate::{
    taps::TAPSET, CircuitImpl, REGISTER_GROUP_ACCUM, REGISTER_GROUP_CTRL, REGISTER_GROUP_DATA,
};

pub use self::ctrl_persist::{prewarm_p254_ctrl, P254Prewarm};

/// Run `f` with deterministic ZK noise, keyed by the 256-bit `seed`, for the recursion proofs it
/// makes on this thread, so a recorded proof can be replayed bit for bit (tests and fault
/// injection). A receipt proved under it is zero knowledge only if `seed` is secret and
/// uniformly random: never for a production proof.
#[cfg(feature = "fault-injection")]
pub fn with_noise_seed32<R>(seed: [u8; 32], f: impl FnOnce() -> R) -> R {
    witgen::with_noise_seed32(seed, f)
}
pub use self::preflight::{InputStream, Preflight};
pub use self::program::Program;

// TODO: Automatically generate this constant from the circuit somehow without
// messing up bootstrap dependencies.
/// Size of the code group in the taps of the recursion circuit.
const RECURSION_CODE_SIZE: usize = 23;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RecursionReceipt {
    pub seal: Vec<u32>,
    pub output: Vec<u32>,
}

impl RecursionReceipt {
    /// Total number of bytes used by the seal of this receipt.
    pub fn seal_size(&self) -> usize {
        core::mem::size_of_val(self.seal.as_slice())
    }

    /// Allocates a [VecDeque] and copies the output stream into it for decoding.
    pub fn out_stream(&self) -> VecDeque<u32> {
        let mut vec: VecDeque<u32> = VecDeque::new();
        vec.extend(self.output.iter());
        vec
    }
}

pub trait RecursionProver {
    fn prove(
        &self,
        program: &Program,
        input: VecDeque<u32>,
        preflight: Option<Preflight>,
    ) -> Result<RecursionReceipt>;

    /// Build and cache this program's ctrl buffer and committed ctrl group (no proof).
    fn prewarm(&self, _program: &Arc<Program>) -> Result<()> {
        Ok(())
    }

    /// Like `prove`, for a shared program: lets the prover recognize a program it has seen
    /// (same `Arc`) without comparing its code again.
    fn prove_shared(
        &self,
        program: &Arc<Program>,
        input: VecDeque<u32>,
        preflight: Option<Preflight>,
    ) -> Result<RecursionReceipt> {
        self.prove(program, input, preflight)
    }
}

/// Load the recursion CUDA kernels (no launches), so the first lift does not pay the lazy
/// module load on the GPU thread. Run it on a background thread.
#[cfg(feature = "cuda")]
pub fn cuda_warmup() {
    use risc0_circuit_recursion_sys::{
        risc0_circuit_recursion_cuda_warmup, risc0_circuit_recursion_cuda_warmup_eval_check,
    };
    let _ = risc0_sys::ffi_wrap(|| unsafe { risc0_circuit_recursion_cuda_warmup() });
    let _ = risc0_sys::ffi_wrap(|| unsafe { risc0_circuit_recursion_cuda_warmup_eval_check() });
}

/// Build the recursion Metal pipeline states (base kernels and the eval_check variant selected by
/// `RISC0_METAL_REC_KERNELS`) and the zkp ones, so the first lift does not pay for them (tens of
/// seconds cold, PLAN 9.1). Blocking: run it on a background thread ([start_metal_warmup]). Best
/// effort: a failure is logged, and `recursion_prover` reports it again. Safe to run while another
/// thread proves: the recursion PSOs are built without the GPU lock.
#[cfg(feature = "metal")]
pub fn metal_warmup() {
    if !risc0_zkp::hal::metal::enabled("recursion") {
        return;
    }
    if let Err(e) = self::hal::metal::warmup() {
        tracing::warn!("recursion Metal warmup failed: {e:#}");
    }
}

/// Run [metal_warmup] on a detached background thread, once per process. Never join it from a
/// thread holding `risc0_zkp::hal::metal::exclusive()` (the warmup takes that lock briefly).
#[cfg(feature = "metal")]
pub fn start_metal_warmup() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if !risc0_zkp::hal::metal::enabled("recursion") {
            return;
        }
        if let Err(e) = std::thread::Builder::new()
            .name("recursion-metal-warmup".into())
            .spawn(metal_warmup)
        {
            tracing::warn!("recursion Metal warmup thread not started: {e}");
        }
    });
}

/// Whether this build's recursion prover runs host-executed witgen chains (the cfg alias for the
/// CUDA/ROCm/Metal host-chain paths): CUDA and ROCm always, Metal unless the Metal recursion
/// prover is disabled at run time (`RISC0_METAL=0` / `RISC0_METAL_SKIP=recursion`), in which case
/// the CPU prover runs and would ignore them.
pub(crate) fn host_chains_backend() -> bool {
    cfg_if! {
        if #[cfg(any(feature = "cuda", feature = "rocm"))] {
            true
        } else if #[cfg(feature = "metal")] {
            static ON: LazyLock<bool> =
                LazyLock::new(|| risc0_zkp::hal::metal::enabled("recursion"));
            *ON
        } else {
            false
        }
    }
}

/// Drop this thread's cached recursion provers, and with them the device buffers they keep
/// between proofs (each program's committed ctrl group). The next proof rebuilds them.
pub fn release_cached_provers() {
    PROVER_CACHE.with(|cache| cache.borrow_mut().clear());
    // Metal (W7-C1): the pooled prepare() staging buffers (~80 MB) go too, so they do not sit
    // beside the Groth16 wrap.
    #[cfg(all(feature = "metal", not(any(feature = "cuda", feature = "rocm"))))]
    hal::metal::staging::drain_pool();
}

/// Test hook: while on, each recursion witness generated with host-executed chains is
/// regenerated on the device without them and compared (an error if they differ). Returns how
/// many witnesses were compared so far.
#[doc(hidden)]
pub fn set_host_chains_check(on: bool) -> usize {
    witgen::HOST_CHAINS_CHECK.store(on, std::sync::atomic::Ordering::Relaxed);
    witgen::HOST_CHAINS_CHECKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The recursion host-side preparation optimizations: host chains split across the preflight,
/// page-locked staging of the witgen inputs (CUDA, ROCm) and the fast host Poseidon2
/// permutation of the preflight (p2fast, bit-identical). On unless `RISC0_CUDA_REC_PREP=0`.
/// Despite the name the switch is read on every build, not only with CUDA: p2fast serves the CPU
/// and other GPU backends' recursion preflight too, and the switch turns it off there as well.
pub(crate) fn host_prep_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("RISC0_CUDA_REC_PREP").as_deref() != Ok("0"));
    *ON
}

/// Metal (C14): stage a prepared preflight's witgen inputs (trace and host chains) in a shared
/// Metal buffer, off the GPU thread (`hal/metal/staging.rs`; on by default since W7-C1,
/// `RISC0_METAL_REC_STAGE=0` = off).
#[cfg(all(feature = "metal", not(any(feature = "cuda", feature = "rocm"))))]
pub(crate) fn stage_metal(preflight: &Preflight) {
    if !host_chains_backend() || !hal::metal::staging::stage_enabled() {
        return;
    }
    let t0 = std::time::Instant::now();
    let staged = {
        let chains = preflight.host_chains.lock().unwrap();
        let t = &preflight.trace;
        pinned::PinnedTrace::new(&t.wom, &t.cycles, &t.iops, chains.as_ref())
    };
    tracing::debug!(
        "recursion Metal staging: staged={} {:.1}ms",
        staged.is_some(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    *preflight.pinned.lock().unwrap() = staged;
}

fn preflight_is_streaming(p: &Preflight) -> bool {
    p.is_streaming()
}

pub fn recursion_prover(hashfn: &str) -> Result<Box<dyn RecursionProver>> {
    cfg_if! {
        if #[cfg(feature = "cuda")] {
            self::hal::cuda::recursion_prover(hashfn)
        } else if #[cfg(feature = "rocm")] {
            self::hal::hip::recursion_prover(hashfn)
        } else if #[cfg(feature = "intel")] {
            self::hal::intel::recursion_prover(hashfn)
        } else if #[cfg(feature = "metal")] {
            // With Metal recursion switched off at run time (`RISC0_METAL=0`, or
            // `RISC0_METAL_SKIP=recursion`), a Metal build proves on the CPU, the Keccak identity
            // stage's `"keccak-256"` suite included: the same CPU prover as a CPU-only build,
            // whose k1 tests this route has not run (Metal builds run neither the CPU k1 tests
            // nor the GPU refusal tests). `Prover::run` holds the Metal lock for the whole proof
            // even then. Callers verify the result (under `keccak_identity()` for the stage).
            if risc0_zkp::hal::metal::enabled("recursion") {
                self::hal::metal::recursion_prover(hashfn)
            } else {
                self::hal::cpu::recursion_prover(hashfn)
            }
        } else {
            self::hal::cpu::recursion_prover(hashfn)
        }
    }
}

/// Prover for the recursion circuit.
pub struct Prover {
    program: Arc<Program>,
    hashfn: String,
    input: VecDeque<u32>,
    /// Pre-computed preflight result (set by `prepare()`).
    prepared_preflight: Option<Preflight>,
    /// Streaming: the rest of the input arrives here while `prepare()` runs.
    stream: Option<Arc<InputStream>>,
    /// The query proof-of-work search, for protocols with one ([Self::set_pow_grinder]).
    pow_grinder: Option<Arc<dyn PowGrinder>>,
    /// Where that search starts ([Self::set_query_pow_start]).
    query_pow_start: u64,
}

thread_local! {
    // Cache provers by hashfn to avoid recreating HAL + circuit_hal each call.
    static PROVER_CACHE: RefCell<HashMap<String, Box<dyn RecursionProver>>> =
        RefCell::new(HashMap::new());

    /// The grinder and query PoW start of the [Prover::run] in progress on this thread, for the
    /// cached prover's `prove` (whose signature the GPU provers share) to hand to the STARK
    /// prover.
    static POW_GRINDER: RefCell<(Option<Arc<dyn PowGrinder>>, u64)> =
        const { RefCell::new((None, 0)) };
}

/// The grinder and query PoW start [Prover::run] set for the proof running on this thread.
fn current_pow_grinder() -> (Option<Arc<dyn PowGrinder>>, u64) {
    POW_GRINDER.with(|g| g.borrow().clone())
}

/// Kinds of digests recognized by the recursion program language.
// NOTE: Default is additionally a recognized type in the recursion program language. It's not
// yet supported here because some of the code in this module assumes Poseidon2 is Default.
#[non_exhaustive]
pub enum DigestKind {
    Poseidon2,
    Sha256,
}

impl Prover {
    /// Creates a new prover with the given recursion program.
    pub fn new(program: Arc<Program>, hashfn: &str) -> Self {
        Self {
            program,
            hashfn: hashfn.to_string(),
            input: VecDeque::new(),
            prepared_preflight: None,
            stream: None,
            pow_grinder: None,
            query_pow_start: 0,
        }
    }

    /// Search the query proof of work of a protocol that has one (the `"keccak-256"` identity
    /// stage, [StarkParams::K1]) with `grinder`; the STARK prover re-checks its nonce and grinds
    /// on the CPU when it is missing or wrong. Without this the CPU grinder runs.
    pub fn set_pow_grinder(&mut self, grinder: Arc<dyn PowGrinder>) {
        self.pow_grinder = Some(grinder);
    }

    /// Start that query proof-of-work search at nonce `start` instead of 0 (in nonce order,
    /// wrapping mod P in the high word). It only steers the search (see
    /// `risc0_zkp::prove::Prover::set_query_pow_start`): with the CPU search, which reduces the
    /// start's high word mod P first, a reduced start past the previous nonce gives another
    /// valid nonce and other query positions (App. B.5's card blocks, App. E.2's re-grind, App.
    /// F.3's `I-DUP`), but any start that reduces to at most the first valid nonce gives that
    /// one, and a grinder's valid nonce before the start is taken as it is.
    pub fn set_query_pow_start(&mut self, start: u64) {
        self.query_pow_start = start;
    }

    /// Words added from now on via the returned stream (not `add_input`) reach a running
    /// `prepare()`, which blocks when it needs them. Close the stream when done.
    pub fn streaming(&mut self) -> Arc<InputStream> {
        let s = Arc::new(InputStream::default());
        self.stream = Some(s.clone());
        s
    }

    /// Build this program's host ctrl into the process-wide cache (host work only, for any
    /// thread), so its first proof's ctrl upload (or [Self::prewarm]) skips it.
    pub fn prewarm_host(&self) {
        let _ = witgen::host_ctrl_for(&self.program);
    }

    /// On this thread's cached prover, upload and commit this program's ctrl (the first
    /// proof of each program otherwise pays it on the GPU thread).
    pub fn prewarm(&self) -> Result<()> {
        #[cfg(feature = "cuda")]
        let _gpu = risc0_zkp::hal::cuda::exclusive();
        #[cfg(feature = "metal")]
        let _gpu = risc0_zkp::hal::metal::exclusive();
        let hashfn = self.hashfn.clone();
        PROVER_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if !cache.contains_key(&hashfn) {
                let p = recursion_prover(&hashfn)?;
                cache.insert(hashfn.clone(), p);
            }
            cache.get(&hashfn).unwrap().prewarm(&self.program)
        })
    }

    /// Pre-compute the CPU preflight. Can be called from any thread.
    /// If called before `run()`, `run()` uses the pre-computed result
    /// instead of computing the preflight on the GPU thread.
    pub fn prepare(&mut self) -> Result<()> {
        let input = std::mem::take(&mut self.input);
        let t_pf = std::time::Instant::now();
        let prefix = input.len();
        let mut preflight = match self.stream.take() {
            Some(s) => Preflight::new_streaming(input, s),
            None => Preflight::new(input),
        };
        let mut cross_ms = -1.0f64;
        // Execute the host chains of the trace prefix on a background thread while the
        // preflight continues (from the point where a streaming preflight has consumed its whole
        // prefix, else at 3/5 of the rows); the rest after.
        let split = host_chains_backend() && host_prep_enabled();
        let streaming = preflight_is_streaming(&preflight);
        let split_row = self.program.code_rows() * 3 / 5;
        type EarlyChains = std::thread::JoinHandle<Result<(Option<witgen::HostChains>, usize)>>;
        let mut early: Option<EarlyChains> = None;
        let mut early_at = 0.0f64;
        for (cycle, row) in self.program.code_by_row().enumerate() {
            preflight.step(cycle, row)?;
            if cross_ms < 0.0 && preflight.consumed > prefix {
                cross_ms = t_pf.elapsed().as_secs_f64() * 1e3;
            }
            if split && early.is_none() {
                let go = if streaming {
                    preflight.consumed >= prefix
                } else {
                    cycle + 1 == split_row
                };
                if go {
                    let wom = preflight.trace.wom.clone();
                    let cycles = preflight.trace.cycles.clone();
                    let iops = preflight.trace.iops.clone();
                    let program = self.program.clone();
                    early_at = t_pf.elapsed().as_secs_f64() * 1e3;
                    early = Some(std::thread::spawn(move || {
                        witgen::try_host_chains_range(&program, &wom, &cycles, &iops, 0, false)
                    }));
                }
            }
        }
        tracing::debug!(
            "recursion preflight: rows={} {:.1}ms prefix_words={} consumed={} past_prefix_at={:.1}ms \
             stream_wait={:.1}ms",
            self.program.code_rows(),
            t_pf.elapsed().as_secs_f64() * 1e3,
            prefix,
            preflight.consumed,
            cross_ms,
            preflight.stream_wait_ns as f64 / 1e6
        );
        #[cfg(feature = "intel")]
        // Default on; RISC0_RECURSION_PREWITGEN=0 keeps witgen on the GPU thread.
        if !matches!(
            std::env::var("RISC0_RECURSION_PREWITGEN").as_deref(),
            Ok("0")
        ) {
            let t0 = std::time::Instant::now();
            let w = self::witgen::host_witgen(&self.program, &preflight)?;
            *preflight.host_witness.lock().unwrap() = Some(w);
            if *VERBOSE {
                eprintln!(
                    "[recursion_prewitgen] host witgen on prepare thread: {:.1}ms",
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        if !host_chains_backend() {
            // The CPU/Intel provers run every chain themselves.
        } else if let Some(h) = early.take() {
            let t0 = std::time::Instant::now();
            // A panic on the early thread falls back like its error does.
            let first = h
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("host chains thread panicked")));
            let tw = t0.elapsed().as_secs_f64() * 1e3;
            let t = &preflight.trace;
            let chains = match first {
                Ok((a, boundary)) => {
                    match witgen::try_host_chains_range(
                        &self.program,
                        &t.wom,
                        &t.cycles,
                        &t.iops,
                        boundary,
                        true,
                    ) {
                        Ok((b, _)) => witgen::merge_host_chains(a, b),
                        Err(_) => witgen::host_chains(&self.program, &preflight),
                    }
                }
                Err(_) => witgen::host_chains(&self.program, &preflight),
            };
            tracing::debug!(
                "recursion host chains: split at {early_at:.1}ms: {} chains, {} rows; wait {tw:.1}ms, \
                 after preflight {:.1}ms",
                chains.as_ref().map_or(0, |c| c.heads.len()),
                chains.as_ref().map_or(0, |c| c.cycles.len()),
                t0.elapsed().as_secs_f64() * 1e3
            );
            *preflight.host_chains.lock().unwrap() = chains;
        } else {
            let t0 = std::time::Instant::now();
            let chains = self::witgen::host_chains(&self.program, &preflight);
            if *VERBOSE {
                eprintln!(
                    "[recursion_host_chains] {} chains, {} rows on prepare thread: {:.1}ms",
                    chains.as_ref().map_or(0, |c| c.heads.len()),
                    chains.as_ref().map_or(0, |c| c.cycles.len()),
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            *preflight.host_chains.lock().unwrap() = chains;
        }
        // Stage the trace and host chains in page-locked memory here, off the GPU thread, so
        // their H2D copies are truly asynchronous.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if host_prep_enabled() {
            let t0 = std::time::Instant::now();
            let staged = {
                let chains = preflight.host_chains.lock().unwrap();
                let t = &preflight.trace;
                pinned::PinnedTrace::new(&t.wom, &t.cycles, &t.iops, chains.as_ref())
            };
            tracing::debug!(
                "recursion pinned staging: staged={} {:.1}ms",
                staged.is_some(),
                t0.elapsed().as_secs_f64() * 1e3
            );
            *preflight.pinned.lock().unwrap() = staged;
            // ROCm: upload them now, on this thread, while the GPU proves the previous proof
            // (the witgen of this preflight then skips its uploads). The copies run on a stream
            // with its own hardware queue, so they overlap the running proof's kernels also with
            // a single shared queue (GPU_MAX_HW_QUEUES=1, the RDNA4 default).
            #[cfg(feature = "rocm")]
            if let Some(p) = preflight.pinned.lock().unwrap().as_mut() {
                let chains = preflight.host_chains.lock().unwrap();
                p.stage(
                    preflight.trace.wom.len() as u32,
                    self.program.code_rows() as u32,
                    preflight.trace.iops.len() as u32,
                    chains.as_ref(),
                );
            }
        }
        // Metal (C14): the same inputs in a shared Metal buffer the witgen binds in place.
        #[cfg(all(feature = "metal", not(any(feature = "cuda", feature = "rocm"))))]
        stage_metal(&preflight);
        self.prepared_preflight = Some(preflight);
        Ok(())
    }

    /// Add a set of u32s to the input for the recursion program.
    pub fn add_input(&mut self, input: &[u32]) {
        self.input.extend(input);
    }

    /// Add a digest to the input for the recursion program.
    pub fn add_input_digest(&mut self, digest: &Digest, kind: DigestKind) {
        match kind {
            // Poseidon2 digests consist of  BabyBear field elems and do not need to be split.
            DigestKind::Poseidon2 => self.add_input(digest.as_words()),
            // SHA-256 digests need to be split into 16-bit half words to avoid overflowing.
            DigestKind::Sha256 => self.add_input(bytemuck::cast_slice(
                &digest
                    .as_words()
                    .iter()
                    .copied()
                    .flat_map(|x| [x & 0xffff, x >> 16])
                    .map(BabyBearElem::new)
                    .collect::<Vec<_>>(),
            )),
        }
    }

    /// Run the prover, producing a receipt of execution for the recursion circuit over the loaded
    /// program and input.
    pub fn run(&mut self) -> Result<RecursionReceipt> {
        // Exclusive use of the GPU against other threads for this proof; the cached prover's HAL
        // doesn't hold it (see `risc0_zkp::hal::cuda::singleton` / `metal::singleton`).
        #[cfg(feature = "cuda")]
        let _gpu = risc0_zkp::hal::cuda::exclusive();
        #[cfg(feature = "metal")]
        let _gpu = risc0_zkp::hal::metal::exclusive();
        let hashfn = self.hashfn.clone();
        // Take input instead of cloning to avoid copying ~4-8MB of seal data per call.
        let input = std::mem::take(&mut self.input);
        let preflight = self.prepared_preflight.take();
        struct RestoreGrinder((Option<Arc<dyn PowGrinder>>, u64));
        impl Drop for RestoreGrinder {
            fn drop(&mut self) {
                POW_GRINDER.with(|g| *g.borrow_mut() = (self.0 .0.take(), self.0 .1));
            }
        }
        let _restore = RestoreGrinder(
            POW_GRINDER.with(|g| g.replace((self.pow_grinder.clone(), self.query_pow_start))),
        );
        PROVER_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            if !cache.contains_key(&hashfn) {
                let p = recursion_prover(&hashfn)?;
                cache.insert(hashfn.clone(), p);
            }
            // Pass &Program to avoid cloning ~24MB code vector per call.
            // Pass pre-computed preflight if available (from prepare()).
            cache
                .get(&hashfn)
                .unwrap()
                .prove_shared(&self.program, input, preflight)
        })
    }
}

pub(crate) struct RecursionProverImpl<H, C>
where
    H: Hal<Field = BabyBear, Elem = BabyBearElem, ExtElem = BabyBearExtElem>,
    C: CircuitHal<H> + CircuitWitnessGenerator<H>,
{
    hal: Arc<H>,
    circuit_hal: Arc<C>,
    /// The STARK protocol this prover proves with: [StarkParams::V1], or [StarkParams::K1] for
    /// the CPU `"keccak-256"` prover. Its info string seeds the transcript.
    params: StarkParams,
    // Cache ctrl PolyGroup by program to skip iNTT/expand/merkle on
    // repeated proofs with the same program (e.g. 43 lifts all use the same ZKR).
    cached_ctrl_group: RefCell<HashMap<CtrlKey, PolyGroup<H>>>,
    // Cache ctrl GPU buffer by program to skip re-uploading ~24MB per proof.
    cached_ctrl_buffer: RefCell<HashMap<CtrlKey, H::Buffer<H::Elem>>>,
    // The code of the program each key's entries above were built from. The key only
    // samples the code, so a hit is checked against this exactly (`claim_ctrl_caches`).
    cached_ctrl_code: RefCell<HashMap<CtrlKey, Arc<Vec<BabyBearElem>>>>,
    // The shared program whose code `cached_ctrl_code[key]` was last checked against. Holding
    // the `Arc` keeps the program (immutable behind the `Arc`) alive, so pointer equality means
    // identical code and the ~24 MB compare can be skipped.
    cached_ctrl_program: RefCell<HashMap<CtrlKey, Arc<Program>>>,
}

/// Where a proof's committed ctrl group came from ([RecursionProverImpl::commit_ctrl]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CtrlSource {
    /// This prover's device cache.
    Cached,
    /// Rebuilt from the host copy of an earlier prover (C13).
    Restored,
    /// Committed.
    Committed,
}

/// Programs whose ctrl the device caches keep at once; more clears them (each holds a
/// ~24 MB device buffer and its committed group).
const CTRL_DEVICE_CACHE_CAP: usize = 8;

/// Whether two programs' code is identical, compared in parallel (~24 MB for a lift).
fn same_code(a: &[BabyBearElem], b: &[BabyBearElem]) -> bool {
    use rayon::prelude::*;
    const CHUNK: usize = 1 << 16;
    a.len() == b.len()
        && a.par_chunks(CHUNK)
            .zip(b.par_chunks(CHUNK))
            .all(|(x, y)| x == y)
}

/// (code_rows, po2, sampled code fingerprint). All recursion programs share
/// RECURSION_PO2, so code_rows alone would be the only distinguishing field;
/// two programs of equal length would silently reuse the wrong ctrl group and
/// yield proofs that fail verification. The fingerprint samples the head,
/// tail and a stride of the code so distinct programs get distinct keys
/// without hashing the full ~24 MB on every proof.
type CtrlKey = (usize, usize, u64);

fn ctrl_cache_key(program: &Program) -> CtrlKey {
    use std::hash::{Hash, Hasher};

    const EDGE: usize = 1024;
    const SAMPLES: usize = 256;
    let code = &program.code;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    code.len().hash(&mut h);
    let mut feed = |e: &BabyBearElem| e.as_u32_montgomery().hash(&mut h);
    code.iter().take(EDGE).for_each(&mut feed);
    code.iter().rev().take(EDGE).for_each(&mut feed);
    let stride = (code.len() / SAMPLES).max(1);
    code.iter().step_by(stride).for_each(&mut feed);
    (program.code_rows(), program.po2, h.finish())
}

impl<H, C> RecursionProver for RecursionProverImpl<H, C>
where
    H: Hal<Field = BabyBear, Elem = BabyBearElem, ExtElem = BabyBearExtElem> + 'static,
    C: CircuitHal<H> + CircuitWitnessGenerator<H> + CircuitAccumulator<H>,
{
    fn prove(
        &self,
        program: &Program,
        input: VecDeque<u32>,
        preflight: Option<Preflight>,
    ) -> Result<RecursionReceipt> {
        self.prove_impl(program, None, input, preflight)
    }

    fn prove_shared(
        &self,
        program: &Arc<Program>,
        input: VecDeque<u32>,
        preflight: Option<Preflight>,
    ) -> Result<RecursionReceipt> {
        self.prove_impl(program, Some(program), input, preflight)
    }

    fn prewarm(&self, program: &Arc<Program>) -> Result<()> {
        let t0 = std::time::Instant::now();
        let ctrl_key = ctrl_cache_key(program);
        self.claim_ctrl_caches(ctrl_key, program, Some(program));
        let ctrl = match self.cached_ctrl_buffer.borrow().get(&ctrl_key).cloned() {
            Some(b) => b,
            None => {
                let ctrl_data = witgen::host_ctrl_for(program);
                self.hal.copy_from_elem("ctrl", &ctrl_data)
            }
        };
        self.cached_ctrl_buffer
            .borrow_mut()
            .entry(ctrl_key)
            .or_insert_with(|| ctrl.clone());
        if !self.cached_ctrl_group.borrow().contains_key(&ctrl_key) {
            let mut prover =
                risc0_zkp::prove::Prover::new_with_params(self.hal.as_ref(), TAPSET, self.params);
            prover.set_po2(program.po2);
            self.commit_ctrl(&mut prover, ctrl_key, &ctrl, Some(program));
        }
        tracing::debug!(
            "recursion prewarm: po2={} rows={} {:.1}ms",
            program.po2,
            program.code_rows(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }
}

impl<H, C> RecursionProverImpl<H, C>
where
    H: Hal<Field = BabyBear, Elem = BabyBearElem, ExtElem = BabyBearExtElem> + 'static,
    C: CircuitHal<H> + CircuitWitnessGenerator<H> + CircuitAccumulator<H>,
{
    fn prove_impl(
        &self,
        program: &Program,
        shared: Option<&Arc<Program>>,
        input: VecDeque<u32>,
        preflight: Option<Preflight>,
    ) -> Result<RecursionReceipt> {
        scope!("prove");
        let t_total = std::time::Instant::now();

        let t0 = std::time::Instant::now();
        let (preflight, preflight_was_cached) = if let Some(pf) = preflight {
            (pf, true)
        } else {
            (self.preflight(program, input)?, false)
        };
        let preflight_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = std::time::Instant::now();
        let ctrl_key = ctrl_cache_key(program);
        self.claim_ctrl_caches(ctrl_key, program, shared);
        let cached_ctrl = self.cached_ctrl_buffer.borrow().get(&ctrl_key).cloned();
        let witgen = WitnessGenerator::new(
            self.hal.as_ref(),
            self.circuit_hal.as_ref(),
            program,
            &preflight,
            cached_ctrl,
        )?;
        // Cache the ctrl GPU buffer for reuse by subsequent same-program proofs.
        if !self.cached_ctrl_buffer.borrow().contains_key(&ctrl_key) {
            self.cached_ctrl_buffer
                .borrow_mut()
                .insert(ctrl_key, witgen.ctrl.clone());
        }
        let witgen_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let global = &witgen.global;

        let seal = scope!("prove", {
            let mut prover =
                risc0_zkp::prove::Prover::new_with_params(self.hal.as_ref(), TAPSET, self.params);
            let (grinder, query_pow_start) = current_pow_grinder();
            if let Some(grinder) = grinder {
                prover.set_pow_grinder(grinder);
            }
            prover.set_query_pow_start(query_pow_start);
            let hashfn = &self.hal.get_hash_suite().hashfn;

            let mix = scope!("main", {
                // At the start of the protocol, seed the Fiat-Shamir transcript with context information
                // about the proof system and circuit.
                prover
                    .iop()
                    .commit(&hashfn.hash_elem_slice(&self.params.info.encode()));
                prover
                    .iop()
                    .commit(&hashfn.hash_elem_slice(&CircuitImpl::CIRCUIT_INFO.encode()));

                // Concat globals and po2 into a vector.
                let global_len = global.size();
                let mut header = vec![BabyBearElem::ZERO; global_len + 1];
                global.view_mut(|view| {
                    for (i, elem) in view.iter_mut().enumerate() {
                        *elem = elem.valid_or_zero();
                        header[i] = *elem;
                    }
                    header[global_len] = BabyBearElem::new_raw(program.po2 as u32);
                });

                let header_digest = hashfn.hash_elem_slice(&header);
                prover.iop().commit(&header_digest);
                prover.iop().write_field_elem_slice(header.as_slice());
                prover.set_po2(program.po2);

                // Cache ctrl PolyGroup to skip iNTT/expand/merkle on repeated proofs
                // with the same program (`ctrl_key`, whose entries `claim_ctrl_caches`
                // checked belong to exactly this program).
                // C13: or rebuilt from the host copy a previous prover of this process kept.
                let t0 = std::time::Instant::now();
                let ctrl_cached = self.commit_ctrl(&mut prover, ctrl_key, &witgen.ctrl, shared);
                let ctrl_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = std::time::Instant::now();
                prover.commit_group(REGISTER_GROUP_DATA, &witgen.data);
                let data_commit_ms = t0.elapsed().as_secs_f64() * 1000.0;

                // Make the mixing values
                let mix: [BabyBearElem; CircuitImpl::MIX_SIZE] =
                    std::array::from_fn(|_| prover.iop().random_elem());

                let t0 = std::time::Instant::now();
                let mix = witgen.accum(&self.hal, self.circuit_hal.as_ref(), &mix)?;
                let accum_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = std::time::Instant::now();
                prover.commit_group(REGISTER_GROUP_ACCUM, &witgen.accum);
                let accum_commit_ms = t0.elapsed().as_secs_f64() * 1000.0;

                if *VERBOSE {
                    eprintln!("[recursion_prove] preflight={preflight_ms:.1}ms(cached={preflight_was_cached}) witgen={witgen_ms:.1}ms ctrl={ctrl_ms:.1}ms({ctrl_cached:?}) data_commit={data_commit_ms:.1}ms accum={accum_ms:.1}ms accum_commit={accum_commit_ms:.1}ms");
                }

                mix
            });

            let t0 = std::time::Instant::now();
            let seal = prover.finalize(&[&mix, global], self.circuit_hal.as_ref());
            let fri_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if *VERBOSE {
                eprintln!(
                    "[recursion_prove] fri={fri_ms:.1}ms total={:.1}ms",
                    t_total.elapsed().as_secs_f64() * 1000.0
                );
            }
            seal
        });

        Ok(RecursionReceipt {
            seal,
            output: preflight.output,
        })
    }
}

impl<H, C> RecursionProverImpl<H, C>
where
    H: Hal<Field = BabyBear, Elem = BabyBearElem, ExtElem = BabyBearExtElem>,
    C: CircuitHal<H> + CircuitWitnessGenerator<H>,
{
    /// A prover of the default protocol ([StarkParams::V1]); the GPU provers' constructor.
    #[allow(dead_code)] // unused in CPU-only builds
    pub fn new(hal: Arc<H>, circuit_hal: Arc<C>) -> Self {
        Self::new_with_params(hal, circuit_hal, StarkParams::V1)
    }

    /// A prover of the protocol `params` (its parameters other than [StarkParams::V1]'s need the
    /// CPU HAL).
    ///
    /// # Panics
    ///
    /// When `params` fail [StarkParams::check_suite] with the HAL's hash suite.
    pub fn new_with_params(hal: Arc<H>, circuit_hal: Arc<C>, params: StarkParams) -> Self {
        let suite = hal.get_hash_suite();
        if let Err(e) = params.check_suite(suite) {
            panic!(
                "STARK parameters {} with the {} suite: {e}",
                params.info, suite.name
            );
        }
        Self {
            hal,
            circuit_hal,
            params,
            cached_ctrl_group: RefCell::new(HashMap::new()),
            cached_ctrl_buffer: RefCell::new(HashMap::new()),
            cached_ctrl_code: RefCell::new(HashMap::new()),
            cached_ctrl_program: RefCell::new(HashMap::new()),
        }
    }

    /// Make the device ctrl caches' entries under `key` belong to exactly `program`. The key
    /// samples the code, so another program of the same size can share it: if the entries
    /// were built from different code (or there are none), they are dropped, to be rebuilt
    /// from `program`'s own code, instead of committing another program's ctrl.
    fn claim_ctrl_caches(&self, key: CtrlKey, program: &Program, shared: Option<&Arc<Program>>) {
        let mut codes = self.cached_ctrl_code.borrow_mut();
        if codes.contains_key(&key) {
            if let (Some(arc), Some(seen)) = (shared, self.cached_ctrl_program.borrow().get(&key)) {
                if Arc::ptr_eq(arc, seen) {
                    return;
                }
            }
        }
        if codes
            .get(&key)
            .is_some_and(|code| same_code(code, &program.code))
        {
            if let Some(arc) = shared {
                self.cached_ctrl_program
                    .borrow_mut()
                    .insert(key, arc.clone());
            }
            return;
        }
        self.cached_ctrl_program.borrow_mut().remove(&key);
        self.cached_ctrl_buffer.borrow_mut().remove(&key);
        self.cached_ctrl_group.borrow_mut().remove(&key);
        if codes.len() >= CTRL_DEVICE_CACHE_CAP {
            codes.clear();
            self.cached_ctrl_buffer.borrow_mut().clear();
            self.cached_ctrl_group.borrow_mut().clear();
            self.cached_ctrl_program.borrow_mut().clear();
        }
        let code = ctrl_persist::code_for(key, program, shared)
            .unwrap_or_else(|| Arc::new(program.code.clone()));
        codes.insert(key, code);
        if let Some(arc) = shared {
            self.cached_ctrl_program
                .borrow_mut()
                .insert(key, arc.clone());
        }
    }

    /// Commit `key`'s ctrl group to `prover`: the device-cached group, else (C13) the group
    /// rebuilt from the host copy a previous prover of this process kept, else a fresh commit
    /// of `ctrl` (cached on the device, and kept on the host when [ctrl_persist] has room).
    /// Returns where the group came from. `claim_ctrl_caches(key, ..)` must have run.
    fn commit_ctrl(
        &self,
        prover: &mut risc0_zkp::prove::Prover<'_, H>,
        key: CtrlKey,
        ctrl: &H::Buffer<H::Elem>,
        shared: Option<&Arc<Program>>,
    ) -> CtrlSource {
        let mut cache = self.cached_ctrl_group.borrow_mut();
        if let Some(cached) = cache.get(&key) {
            prover.commit_cached_group(REGISTER_GROUP_CTRL, cached.clone());
            return CtrlSource::Cached;
        }
        let persist = ctrl_persist::enabled()
            && self.hal.has_unified_memory()
            && self.hal.gpu_total_memory() != usize::MAX;
        let code = self.cached_ctrl_code.borrow().get(&key).cloned();
        let hashfn = self.hal.get_hash_suite().name.clone();
        if let (true, Some(code)) = (persist, code.as_ref()) {
            if let Some(host) = ctrl_persist::lookup(&hashfn, key, code) {
                let t0 = std::time::Instant::now();
                let group = PolyGroup::from_host(self.hal.as_ref(), &host);
                // Wait for the rebuild's expand NTT (the time a commit would also have waited).
                let _ = group.evaluated.as_ref().map(|e| e.get_at(0));
                ctrl_persist::record_restore(&hashfn, key, t0.elapsed().as_secs_f64() * 1e3);
                prover.commit_cached_group(REGISTER_GROUP_CTRL, group.clone());
                cache.insert(key, group);
                return CtrlSource::Restored;
            }
        }
        let t0 = std::time::Instant::now();
        prover.commit_group(REGISTER_GROUP_CTRL, ctrl);
        let commit_ms = t0.elapsed().as_secs_f64() * 1e3;
        if let Some(group) = prover.get_group(REGISTER_GROUP_CTRL).cloned() {
            if let (true, Some(code)) = (persist && ctrl_persist::wants(&hashfn), code) {
                let cap = ctrl_persist::cap_bytes(self.hal.gpu_total_memory());
                let bytes = group.host_bytes() + code.len() * std::mem::size_of::<BabyBearElem>();
                if ctrl_persist::would_keep(&hashfn, key, bytes, cap) {
                    ctrl_persist::store(&hashfn, key, code, shared, &group, commit_ms, cap);
                }
            }
            cache.insert(key, group);
        }
        CtrlSource::Committed
    }

    fn preflight(&self, program: &Program, input: VecDeque<u32>) -> Result<Preflight> {
        scope!("preflight");

        let mut preflight = Preflight::new(input);
        for (cycle, row) in program.code_by_row().enumerate() {
            preflight.step(cycle, row)?
        }

        Ok(preflight)
    }
}
