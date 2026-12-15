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

use std::sync::{Arc, LazyLock};

use risc0_core::{
    field::{Elem, ExtElem, RootsOfUnity},
    scope, scope_with,
};

use crate::{
    core::{log2_ceil, poly::poly_interpolate},
    hal::{Buffer, CircuitHal, Hal},
    params::StarkParams,
    prove::{
        fri::{fri_prove, TreeOpenings},
        merkle::MerkleTreeProver,
        poly_group::PolyGroup,
        pow::PowGrinder,
        write_iop::WriteIOP,
    },
    taps::TapSet,
    INV_RATE, QUOTIENT_SPLIT,
};

static VERBOSE: LazyLock<bool> = LazyLock::new(|| std::env::var("RISC0_VERBOSE").is_ok());

/// W7-R2: `RISC0_METAL_DROP_COEFFS_AFTER_MIX`: `0` keeps the groups' coefficients and the FRI
/// mixing buffer until the end of the proof, `1` drops them after the mix, default when free
/// memory is short (see `DeferredFinalize::complete`).
static DROP_COEFFS_AFTER_MIX: LazyLock<u8> = LazyLock::new(|| {
    match std::env::var("RISC0_METAL_DROP_COEFFS_AFTER_MIX")
        .as_deref()
        .map(str::trim)
    {
        Ok("0") => 0,
        Ok("1") => 1,
        _ => 2,
    }
});

/// Object to generate a zero-knowledge proof of the execution of some circuit.
pub struct Prover<'a, H: Hal> {
    hal: &'a H,
    taps: &'a TapSet<'a>,
    iop: WriteIOP<H::Field>,
    groups: Vec<Option<PolyGroup<H>>>,
    cycles: usize,
    po2: usize,
    params: StarkParams,
    grinder: Option<Arc<dyn PowGrinder>>,
    query_pow_start: u64,
}

/// Holds the state needed to complete a deferred finalize (after eval_check
/// has been launched asynchronously on a separate GPU stream).
pub struct DeferredFinalize<H: Hal> {
    taps: &'static TapSet<'static>,
    iop: WriteIOP<H::Field>,
    groups: Vec<Option<PolyGroup<H>>>,
    cycles: usize,
    po2: usize,
    params: StarkParams,
    grinder: Option<Arc<dyn PowGrinder>>,
    query_pow_start: u64,
    check_poly: H::Buffer<H::Elem>,
    ft0: std::time::Instant,
    /// GPU buffers that must stay alive until eval_check completes (e.g., globals
    /// passed to eval_check that are read asynchronously on a separate stream).
    keep_alive: Vec<H::Buffer<H::Elem>>,
}

/// A GPU HAL whose buffers live in host-shared memory (Apple Metal): host spills of device buffers
/// save nothing there. The CPU HAL also reports unified memory but no GPU memory size.
fn unified_memory_gpu<H: Hal>(hal: &H) -> bool {
    hal.has_unified_memory() && hal.gpu_total_memory() != usize::MAX
}

fn make_coeffs<H: Hal>(hal: &H, witness: &H::Buffer<H::Elem>, count: usize) -> H::Buffer<H::Elem> {
    scope!("make_coeffs");
    let t0 = std::time::Instant::now();
    let coeffs = hal.alloc_elem("coeffs", witness.size());
    // Do interpolate + zk_shift (f(x) -> f(3x), multiplying coefficients c_i by 3^i)
    #[cfg(not(feature = "circuit_debug"))]
    hal.batch_interpolate_ntt_zk_shift_from(&coeffs, witness, count);
    #[cfg(feature = "circuit_debug")]
    {
        hal.eltwise_copy_elem(&coeffs, witness);
        hal.batch_interpolate_ntt(&coeffs, count);
    }
    if std::env::var_os("RISC0_VERBOSE").is_some() {
        eprintln!(
            "[make_coeffs] name={} count={count} size={} intt_zk={:.1}ms",
            witness.name(),
            witness.size() / count,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
    }
    coeffs
}

/// Every `stride`-th row of each of the `count` columns of `src` (column-major), in a new
/// buffer: the rows of a rate-1/(4·stride) LDE on the 4n-row quotient domain, which
/// `eval_check` evaluates (`3·ω_{Rn}^{(R/4)j} = 3·ω_{4n}^j` for the natural-order LDE).
fn gather_rows<H: Hal>(
    hal: &H,
    src: &H::Buffer<H::Elem>,
    count: usize,
    stride: usize,
) -> H::Buffer<H::Elem> {
    use rayon::prelude::*;
    let rows = src.size() / count / stride;
    assert_eq!(src.size(), rows * stride * count);
    let dst = hal.alloc_elem("eval_check_rows", rows * count);
    src.view(|s| {
        dst.view_mut(|d| {
            d.par_chunks_mut(rows)
                .zip(s.par_chunks(rows * stride))
                .for_each(|(d, s)| {
                    for (j, x) in d.iter_mut().enumerate() {
                        *x = s[j * stride];
                    }
                });
        })
    });
    dst
}

impl<'a, H: Hal> Prover<'a, H> {
    /// Creates a new prover of the default protocol ([StarkParams::V1]).
    pub fn new(hal: &'a H, taps: &'a TapSet) -> Self {
        Self::new_with_params(hal, taps, StarkParams::V1)
    }

    /// Creates a new prover of the protocol `params`. The caller seeds the transcript with
    /// `params.info`. Parameters other than [StarkParams::V1]'s are implemented on the CPU HAL
    /// only (GPU HALs fold by 16 and evaluate at rate 1/4).
    ///
    /// # Panics
    ///
    /// When `params` fail [StarkParams::check_suite] with the HAL's hash suite.
    pub fn new_with_params(hal: &'a H, taps: &'a TapSet, params: StarkParams) -> Self {
        let suite = hal.get_hash_suite();
        if let Err(e) = params.check_suite(suite) {
            panic!(
                "STARK parameters {} with the {} suite: {e}",
                params.info, suite.name
            );
        }
        Self {
            hal,
            taps,
            iop: WriteIOP::new(hal.get_hash_suite().rng.as_ref()),
            groups: std::iter::repeat_with(|| None)
                .take(taps.num_groups())
                .collect(),
            cycles: 0,
            po2: usize::MAX,
            params,
            grinder: None,
            query_pow_start: 0,
        }
    }

    /// The protocol parameters this prover proves with.
    pub fn params(&self) -> &StarkParams {
        &self.params
    }

    /// Search the query proof of work with `grinder` (re-checked, CPU fallback) instead of the
    /// default CPU grinder. Sites A and B always grind on the CPU.
    pub fn set_pow_grinder(&mut self, grinder: Arc<dyn PowGrinder>) {
        self.grinder = Some(grinder);
    }

    /// Start the query proof-of-work search at nonce `start` (in nonce order, wrapping mod P in
    /// the high word) instead of 0, the default. The start only steers the search: the grinder
    /// receives `start` as given (unreduced), and the prover takes any valid nonce it returns,
    /// even one before the start. The CPU search (the default, and the fallback) first reduces
    /// the start's high word mod P, then returns the first valid nonce at or after the reduced
    /// start: a start whose high word is P or more searches from a lower nonce (`P << 32` from
    /// 0). For the CPU search, every start that reduces to at most the first valid nonce gives
    /// that nonce, so a reduced start past the previous nonce gives another valid nonce (and
    /// other query positions); a grinder may return any valid nonce. Sites A and B always
    /// search from 0.
    pub fn set_query_pow_start(&mut self, start: u64) {
        self.query_pow_start = start;
    }

    /// Accesses the prover's IOP to commit or read random data.
    pub fn iop(&mut self) -> &mut WriteIOP<H::Field> {
        &mut self.iop
    }

    /// Sets the number of cycles to 2^po2.  This must be called
    /// once after new() before any commit_group() calls.
    pub fn set_po2(&mut self, po2: usize) {
        assert_eq!(self.po2, usize::MAX);
        assert_eq!(self.cycles, 0);
        // The verifier's bound ([StarkParams::max_po2]): the LDE domain needs a root of unity.
        let max_po2 = self.params.max_po2(<H::Elem as RootsOfUnity>::MAX_ROU_PO2);
        assert!(
            po2 <= max_po2,
            "po2 {po2} is above {max_po2} under these parameters"
        );
        self.po2 = po2;
        self.cycles = 1 << po2;
    }

    /// Commits a given buffer to the IOP; the values must not subsequently
    /// change. W7-R2: a buffer its owner gave up with [Hal::donate_to_commit] is committed in
    /// place ([Self::commit_group_in_place]); any other buffer is left unchanged.
    pub fn commit_group(&mut self, tap_group_index: usize, witness: &H::Buffer<H::Elem>) {
        // The fused and in-place commits evaluate at rate 1/4 only.
        let default_rate = self.params.lde_inv_rate == INV_RATE;
        if default_rate && self.hal.take_commit_donation(witness) {
            return self.commit_group_in_place(tap_group_index, witness);
        }
        scope_with!("commit_group({})", witness.name());
        let group_size = self.taps.group_size(tap_group_index);
        assert_eq!(witness.size() % group_size, 0);
        assert_eq!(witness.size() / group_size, self.cycles);
        assert!(
            self.groups[tap_group_index].is_none(),
            "Attempted to commit group {} more than once",
            self.taps.group_name(tap_group_index)
        );
        let fused = !cfg!(feature = "circuit_debug")
            && default_rate
            && self.hal.has_commit_coeffs_lde(log2_ceil(self.cycles));
        let group = if fused {
            let coeffs = self.hal.alloc_elem("coeffs", witness.size());
            let evaluated = self
                .hal
                .alloc_elem("evaluated", group_size * self.cycles * INV_RATE);
            // Z14: leave the coefficients bit-reversed when the Merkle row hash can reverse them.
            if self.hal.fuses_bit_reverse_into_hash(
                self.cycles * INV_RATE,
                group_size,
                log2_ceil(self.cycles),
            ) {
                self.hal
                    .commit_coeffs_lde_bit_reversed(&coeffs, &evaluated, witness, group_size);
                PolyGroup::new_with_evaluated_bit_reversed(
                    self.hal,
                    coeffs,
                    evaluated,
                    group_size,
                    self.cycles,
                    witness.name(),
                )
            } else {
                self.hal
                    .commit_coeffs_lde(&coeffs, &evaluated, witness, group_size);
                PolyGroup::new_with_evaluated(
                    self.hal,
                    coeffs,
                    evaluated,
                    group_size,
                    self.cycles,
                    witness.name(),
                )
            }
        } else {
            let coeffs = make_coeffs(self.hal, witness, group_size);
            PolyGroup::new_with_params(
                self.hal,
                coeffs,
                group_size,
                self.cycles,
                witness.name(),
                self.params.lde_inv_rate,
                self.params.queries,
            )
        };
        self.insert_committed_group(tap_group_index, group);
    }

    /// [Self::commit_group] that turns `witness` into the group's coefficient buffer instead of
    /// allocating one (W7-R2, for budgets where the witness and its coefficients do not fit
    /// together): `witness` holds the coefficients afterwards, so the caller must not read it as
    /// the witness again. Same group (coefficients, LDE, Merkle tree) as [Self::commit_group].
    pub fn commit_group_in_place(&mut self, tap_group_index: usize, witness: &H::Buffer<H::Elem>) {
        scope_with!("commit_group_in_place({})", witness.name());
        assert_eq!(
            self.params.lde_inv_rate, INV_RATE,
            "in-place commit is rate 1/4 only"
        );
        let group_size = self.taps.group_size(tap_group_index);
        assert_eq!(witness.size() % group_size, 0);
        assert_eq!(witness.size() / group_size, self.cycles);
        assert!(
            self.groups[tap_group_index].is_none(),
            "Attempted to commit group {} more than once",
            self.taps.group_name(tap_group_index)
        );
        let coeffs = witness.clone();
        let group = if cfg!(feature = "circuit_debug") {
            self.hal.batch_interpolate_ntt(&coeffs, group_size);
            PolyGroup::new(self.hal, coeffs, group_size, self.cycles, witness.name())
        } else {
            let evaluated = self
                .hal
                .alloc_elem("evaluated", group_size * self.cycles * INV_RATE);
            let bit_reversed = self.hal.fuses_bit_reverse_into_hash(
                self.cycles * INV_RATE,
                group_size,
                log2_ceil(self.cycles),
            );
            self.hal
                .commit_coeffs_lde_in_place(&coeffs, &evaluated, group_size, bit_reversed);
            if bit_reversed {
                PolyGroup::new_with_evaluated_bit_reversed(
                    self.hal,
                    coeffs,
                    evaluated,
                    group_size,
                    self.cycles,
                    witness.name(),
                )
            } else {
                PolyGroup::new_with_evaluated(
                    self.hal,
                    coeffs,
                    evaluated,
                    group_size,
                    self.cycles,
                    witness.name(),
                )
            }
        };
        self.insert_committed_group(tap_group_index, group);
    }

    fn insert_committed_group(&mut self, tap_group_index: usize, group: PolyGroup<H>) {
        let group_ref = self.groups[tap_group_index].insert(group);

        group_ref.merkle.commit(&mut self.iop);

        // At po2>=22, spill this group's `evaluated` to host after commit.
        // It's not needed again until eval_check; freeing the device buffer
        // (3.4-13 GB depending on group) makes room for the next group's
        // allocations. `DeferredFinalize::complete` restores them before
        // circuit_hal.eval_check runs.
        // On a unified-memory GPU HAL (Metal) the "host" copy would live in the same physical
        // memory as the device buffer, so the spill only costs a copy and transiently doubles the
        // footprint: skip it there (plan 2.6, item Z1). CPU HALs (`gpu_total_memory() ==
        // usize::MAX`) and discrete GPUs (`has_unified_memory() == false`) are unchanged.
        if self.po2 >= 22 && !unified_memory_gpu(self.hal) {
            let evaluated_bytes = group_ref
                .evaluated
                .as_ref()
                .map(|e| e.size() * std::mem::size_of::<H::Elem>())
                .unwrap_or(0);
            if evaluated_bytes >= (1 << 30) {
                // >= 1 GB
                group_ref.release_evaluated_to_host(self.hal);
            }
        }

        tracing::debug!(
            "{} group root: {}",
            self.taps.group_name(tap_group_index),
            group_ref.merkle.root()
        );
    }

    /// Returns a reference to the PolyGroup for the given tap group, if committed.
    pub fn get_group(&self, tap_group_index: usize) -> Option<&PolyGroup<H>> {
        self.groups[tap_group_index].as_ref()
    }

    /// Injects a pre-built PolyGroup (e.g., cached from a previous segment) and
    /// commits its merkle root to the IOP. Skips iNTT/expand/hash recomputation.
    pub fn commit_cached_group(&mut self, tap_group_index: usize, group: PolyGroup<H>) {
        assert!(
            self.groups[tap_group_index].is_none(),
            "Attempted to commit group {} more than once",
            self.taps.group_name(tap_group_index)
        );
        assert_eq!(
            group.inv_rate, self.params.lde_inv_rate,
            "cached group of another LDE rate"
        );

        let group_ref = self.groups[tap_group_index].insert(group);
        group_ref.merkle.commit(&mut self.iop);
    }

    /// Generates the proof and returns the seal.
    pub fn finalize<C>(self, globals: &[&H::Buffer<H::Elem>], circuit_hal: &C) -> Vec<u32>
    where
        C: CircuitHal<H>,
        H: 'static,
    {
        self.finalize_with_hook(globals, circuit_hal, || {})
    }

    /// Generates the proof and returns the seal, calling `post_eval_check` after
    /// launching eval_check but before needing its results. This allows CPU work
    /// (e.g., freeing buffers) to overlap with GPU eval_check computation.
    pub fn finalize_with_hook<C, F>(
        self,
        globals: &[&H::Buffer<H::Elem>],
        circuit_hal: &C,
        post_eval_check: F,
    ) -> Vec<u32>
    where
        C: CircuitHal<H>,
        F: FnOnce(),
        H: 'static,
    {
        let hal = self.hal;
        let deferred = self.start_finalize_with_hook(globals, circuit_hal, post_eval_check);
        deferred.complete(hal, circuit_hal)
    }

    /// Launch eval_check asynchronously and return a DeferredFinalize to complete. Work the
    /// caller queues before `complete` can overlap eval_check, which runs on a separate stream;
    /// `complete` waits for it (on the host) before it frees what eval_check reads.
    ///
    /// NOTE: `taps` must be 'static for DeferredFinalize to be stored across calls.
    pub fn start_finalize_with_hook<C, F>(
        mut self,
        globals: &[&H::Buffer<H::Elem>],
        circuit_hal: &C,
        post_eval_check: F,
    ) -> DeferredFinalize<H>
    where
        C: CircuitHal<H>,
        F: FnOnce(),
        H: 'static,
    {
        let ft0 = std::time::Instant::now();

        // Set the poly mix value, which is used for constraint compression in the
        // DEEP-ALI protocol.
        let poly_mix = self.iop.random_ext_elem();
        // The check polynomial lives on the quotient domain (4n rows), whatever the LDE rate.
        let domain = self.cycles * QUOTIENT_SPLIT;
        let ext_size = H::ExtElem::EXT_SIZE;

        // Restore any host-spilled `evaluated` buffers before eval_check.
        // At po2>=22, commit_group moved these off-device to free VRAM for
        // subsequent groups' allocations; we bring them back for the kernel
        // to read.
        for pg in self.groups.iter_mut() {
            if let Some(pg) = pg.as_mut() {
                if pg.evaluated.is_none() && pg.evaluated_host.is_some() {
                    pg.restore_evaluated_from_host(self.hal);
                }
            }
        }

        // Now generate the check polynomial.
        let _ft_alloc = std::time::Instant::now();
        let check_poly = self.hal.alloc_elem("check_poly", ext_size * domain);
        let _t_alloc = _ft_alloc.elapsed();

        let groups: Vec<&_> = self
            .groups
            .iter()
            .map(|pg| pg.as_ref().unwrap().evaluated.as_ref().unwrap())
            .collect();
        // At an LDE rate above 1/4, hand eval_check every (rate/4)-th row of each group's LDE
        // (a CPU HAL path: eval_check is synchronous there, so the copies go right after it).
        let gathered: Vec<H::Buffer<H::Elem>> = if self.params.lde_inv_rate != QUOTIENT_SPLIT {
            let stride = self.params.lde_inv_rate / QUOTIENT_SPLIT;
            self.groups
                .iter()
                .zip(groups.iter())
                .map(|(pg, ev)| gather_rows(self.hal, ev, pg.as_ref().unwrap().count, stride))
                .collect()
        } else {
            Vec::new()
        };
        let groups: Vec<&_> = if gathered.is_empty() {
            groups
        } else {
            gathered.iter().collect()
        };
        let _ft1 = std::time::Instant::now();
        circuit_hal.eval_check(
            &check_poly,
            groups.as_slice(),
            globals,
            poly_mix,
            self.po2,
            self.cycles,
        );
        let _t_eval_check = _ft1.elapsed();
        drop(groups);
        drop(gathered);
        // eval_check is async on GPU — run CPU work while GPU computes
        let _ft_drop = std::time::Instant::now();
        post_eval_check();
        let _t_drop = _ft_drop.elapsed();
        if std::env::var_os("RISC0_VERBOSE").is_some() {
            eprintln!(
                "[start_finalize] alloc={:.1}ms eval_check_launch={:.1}ms post_eval_check={:.1}ms total={:.1}ms",
                _t_alloc.as_secs_f64() * 1000.0,
                _t_eval_check.as_secs_f64() * 1000.0,
                _t_drop.as_secs_f64() * 1000.0,
                ft0.elapsed().as_secs_f64() * 1000.0,
            );
        }

        // SAFETY: taps is always &'static TAPSET in practice.
        let taps: &'static TapSet<'static> =
            unsafe { std::mem::transmute::<&'_ TapSet<'_>, &'static TapSet<'static>>(self.taps) };

        DeferredFinalize {
            taps,
            iop: self.iop,
            groups: self.groups,
            cycles: self.cycles,
            po2: self.po2,
            params: self.params,
            grinder: self.grinder,
            query_pow_start: self.query_pow_start,
            check_poly,
            ft0,
            keep_alive: Vec::new(),
        }
    }
}

impl<H: Hal> DeferredFinalize<H> {
    /// Add a GPU buffer that must stay alive until eval_check completes.
    /// Used to prevent freeing buffers that eval_check reads asynchronously.
    pub fn keep_alive_buf(&mut self, buf: H::Buffer<H::Elem>) {
        self.keep_alive.push(buf);
    }

    /// Complete the deferred finalize: wait for eval_check, do iNTT, and
    /// produce the final proof seal.
    pub fn complete<C: CircuitHal<H>>(mut self, hal: &H, circuit_hal: &C) -> Vec<u32> {
        scope!("finalize_complete");
        let _ft0 = self.ft0;
        let ext_size = H::ExtElem::EXT_SIZE;
        let ft = std::time::Instant::now();

        // Insert GPU dependency: make persistent stream wait for eval_check stream.
        circuit_hal.eval_check_dep();
        let t_eval_check_dep = ft.elapsed();

        // On tight-VRAM GPUs, release evaluated buffers (both PolyGroup.evaluated
        // AND merkle.matrix) to free memory for check PolyGroup + FRI allocations.
        // Evaluated will be reconstructed from coefficients before FRI batch_prove.
        // po2>=22 is always low_mem regardless of VRAM (peak > 32 GB even on 24 GB cards);
        // po2==21 is low_mem only on <20 GB cards.
        let low_mem =
            self.po2 >= 22 || (hal.gpu_total_memory() < 20 * 1024 * 1024 * 1024 && self.po2 >= 21);
        if low_mem {
            for pg in self.groups.iter_mut() {
                if let Some(pg) = pg.as_mut() {
                    pg.release_evaluated();
                }
            }
        }

        // Restore coeffs to device for all groups. Any group that had its
        // coeffs spilled to host (via release_coeffs) at commit time to save
        // VRAM during merkle/eval_check is reloaded here before the eval_u
        // and mix_poly_coeffs phases below.
        for pg in self.groups.iter_mut() {
            if let Some(pg) = pg.as_mut() {
                pg.restore_coeffs(hal);
            }
        }

        // Convert to coefficients.
        hal.batch_interpolate_ntt(&self.check_poly, ext_size);
        // I-ALI: a random polynomial of degree < n added to the check polynomial's first column
        // (column-major, `CHECK_SIZE` columns of n coefficients).
        // Only when that injection is armed: a GPU buffer's view is a round trip to the host.
        #[cfg(feature = "fault-injection")]
        if crate::fault::injection() == Some(crate::fault::Injection::Ali) {
            self.check_poly.view_mut(|v| {
                crate::fault::perturb(crate::fault::Injection::Ali, &mut v[..self.cycles]);
            });
        }
        let t_check_intt = ft.elapsed();

        // The next step is to convert the degree 4*n check polynomial into 4 degree n
        // polynomials so that f(x) = g0(x^4) + g1(x^4) x + g2(x^4) x^2 + g3(x^4)
        // x^3.  To do this, we normally would grab all the coefficients of f(x) =
        // sum_i c_i x^i where i % 4 == 0 and put them into a new polynomial g0(x) =
        // sum_i d0_i*x^i, where d0_i = c_(i*4).
        //
        // Amazingly, since the coefficients are bit reversed, the coefficients of g0
        // are all already next to each other and in bit-reversed for g0, as are
        // the coefficients of g1, etc. So really, we can just reinterpret 4 polys of
        // invRate*size to 16 polys of size, without actually doing anything.

        // Make the PolyGroup + add it to the IOP;
        let mut check_group = PolyGroup::new_with_params(
            hal,
            self.check_poly,
            H::CHECK_SIZE,
            self.cycles,
            "check",
            self.params.lde_inv_rate,
            self.params.queries,
        );
        check_group.merkle.commit(&mut self.iop);
        tracing::debug!("checkGroup: {}", check_group.merkle.root());
        // Proof-of-work site A: after the check root, before z.
        self.iop.pow(self.params.site_a_pow_bits, "A", None, 0);
        let t_check_commit = ft.elapsed();

        // Now pick a value for Z, which is used as the DEEP-ALI query point.
        cfg_if::cfg_if! {
            if #[cfg(feature = "circuit_debug")] {
                let z = if let Some(bad_z) = bad_z {
                    self.iop.write_field_elem_slice(bad_z.subelems());
                    bad_z
                } else {
                    self.iop.random_ext_elem()
                };
            } else {
                let z = self.iop.random_ext_elem();
            }
        }
        tracing::debug!("Z = {z:?}");

        // Get rev rou for size
        let back_one = H::ExtElem::from_subfield(&H::Elem::ROU_REV[self.po2]);
        let mut all_xs = Vec::new();

        // Now, we evaluate each group at the appropriate points (relative to Z).
        // From here on out, we always process groups in accum, code, data order,
        // since this is the order used by the codegen system (alphabetical).
        // Sometimes it's a requirement for matching generated code, but even when
        // it's not we keep the order for consistency.

        // The check group's evaluation at z^EXT_SIZE does not depend on the interpolation below:
        // queue it first (async on GPU HALs), so it runs while the host interpolates (ROCm builds;
        // RISC0_EVAL_U_EARLY=0 keeps the old order).
        let z_pow = z.pow(QUOTIENT_SPLIT);
        let check_eval = |hal: &H| {
            let which = Vec::from_iter(0u32..H::CHECK_SIZE as u32);
            let xs = vec![z_pow; H::CHECK_SIZE];
            let out = hal.alloc_extelem("out", H::CHECK_SIZE);
            let which = hal.copy_from_u32("which", which.as_slice());
            let xs = hal.copy_from_extelem("xs", xs.as_slice());
            hal.batch_evaluate_any(
                check_group
                    .coeffs
                    .as_ref()
                    .expect("coeffs must be restored"),
                H::CHECK_SIZE,
                &which,
                &xs,
                &out,
            );
            out
        };
        static EVAL_U_EARLY: LazyLock<bool> = LazyLock::new(|| {
            cfg!(feature = "rocm")
                && !matches!(std::env::var("RISC0_EVAL_U_EARLY").as_deref(), Ok(v) if v.starts_with('0'))
        });
        // Z15 (LEADS #23): on Metal, queue the check group's evaluation before the host reads
        // eval_u, so both come back with one wait instead of two (`RISC0_METAL_SYNC_TRIM=0`: the
        // old order). Same values.
        static EVAL_U_ONE_SYNC: LazyLock<bool> = LazyLock::new(|| {
            cfg!(feature = "metal")
                && !matches!(std::env::var("RISC0_METAL_SYNC_TRIM").as_deref(), Ok(v) if v.trim() == "0")
        });
        let mut early_check = None;
        let _eu_verbose = std::env::var_os("RISC0_VERBOSE").is_some();
        let _eu_t0 = std::time::Instant::now();
        let mut eval_u: Vec<H::ExtElem> = Vec::new();
        scope!("eval_u", {
            // Calculate total taps to allocate a single combined output buffer.
            let total_taps: usize = self
                .groups
                .iter()
                .enumerate()
                .map(|(id, _)| self.taps.group_taps(id).count())
                .sum();
            let combined_out = hal.alloc_extelem("eval_u_combined", total_taps);

            // Pre-compute all which/xs values and upload as single combined buffers.
            let mut all_which_flat = Vec::with_capacity(total_taps);
            let mut all_xs_flat = Vec::with_capacity(total_taps);
            for (id, _) in self.groups.iter().enumerate() {
                for tap in self.taps.group_taps(id) {
                    all_which_flat.push(tap.offset() as u32);
                    let x = back_one.pow(tap.back()) * z;
                    all_xs_flat.push(x);
                    all_xs.push(x);
                }
            }
            let which_buf = hal.copy_from_u32("which", &all_which_flat);
            let xs_buf = hal.copy_from_extelem("xs", &all_xs_flat);

            let mut offset = 0;
            for (id, pg) in self.groups.iter().enumerate() {
                let pg = pg.as_ref().unwrap();
                let group_size = self.taps.group_taps(id).count();
                hal.batch_evaluate_any(
                    pg.coeffs.as_ref().expect("coeffs must be restored"),
                    pg.count,
                    &which_buf.slice(offset, group_size),
                    &xs_buf.slice(offset, group_size),
                    &combined_out.slice(offset, group_size),
                );
                offset += group_size;
            }

            if *EVAL_U_ONE_SYNC {
                early_check = Some(check_eval(hal));
            }

            // Single D2H transfer instead of one per group.
            combined_out.view(|view| {
                eval_u.extend_from_slice(view);
            });
        });
        let _eu_t_be = _eu_t0.elapsed();

        let early_check = early_check.or_else(|| EVAL_U_EARLY.then(|| check_eval(hal)));
        // The FRI mixing buffer's zero fill does not depend on the mix either: queue it now too.
        let combo_count = self.taps.combos_size();
        let early_combos = EVAL_U_EARLY
            .then(|| hal.alloc_extelem_zeroed("combos", self.cycles * (combo_count + 1)));

        // Now, convert the values to coefficients via interpolation
        let mut coeff_u = vec![H::ExtElem::ZERO; eval_u.len()];
        let _eu_t_interp_start = std::time::Instant::now();
        scope!("poly_interpolate", {
            let mut pos = 0;
            for reg in self.taps.regs() {
                poly_interpolate(
                    &mut coeff_u[pos..],
                    &all_xs[pos..],
                    &eval_u[pos..],
                    reg.size(),
                );
                pos += reg.size();
            }
        });
        let _eu_t_interp = _eu_t_interp_start.elapsed();

        // Add in the coeffs of the check polynomials.
        let _eu_t_misc_start = std::time::Instant::now();
        let mut _eu_t_be2 = std::time::Duration::ZERO;
        let mut _eu_t_hash = std::time::Duration::ZERO;
        let mut _eu_t_iop_w = std::time::Duration::ZERO;
        let mut _eu_t_iop_c = std::time::Duration::ZERO;
        scope!("misc", {
            let _bt = std::time::Instant::now();
            let out = match early_check {
                Some(out) => out,
                None => check_eval(hal),
            };
            out.view(|view| {
                coeff_u.extend(view);
            });
            _eu_t_be2 = _bt.elapsed();

            tracing::debug!("Size of U = {}", coeff_u.len());
            let _wt = std::time::Instant::now();
            self.iop.write_field_elem_slice(&coeff_u);
            _eu_t_iop_w = _wt.elapsed();
            let _ht = std::time::Instant::now();
            let hash_u = hal
                .get_hash_suite()
                .hashfn
                .hash_ext_elem_slice(coeff_u.as_slice());
            _eu_t_hash = _ht.elapsed();
            let _ct = std::time::Instant::now();
            self.iop.commit(&hash_u);
            // Proof-of-work site B: after the commit of the DEEP evaluations, before the DEEP
            // batching mix.
            self.iop.pow(self.params.site_b_pow_bits, "B", None, 0);
            _eu_t_iop_c = _ct.elapsed();
            // Set the mix value, which is used for FRI batching.
        });
        let _eu_t_misc = _eu_t_misc_start.elapsed();
        if _eu_verbose {
            eprintln!(
                "      [eval_u_decomp] eval_u_block={:.1}ms interp={:.1}ms misc(total)={:.1}ms (be2={:.1}ms iop_w={:.1}ms hash_u={:.1}ms iop_c={:.1}ms)",
                _eu_t_be.as_secs_f64() * 1000.0,
                _eu_t_interp.as_secs_f64() * 1000.0,
                _eu_t_misc.as_secs_f64() * 1000.0,
                _eu_t_be2.as_secs_f64() * 1000.0,
                _eu_t_iop_w.as_secs_f64() * 1000.0,
                _eu_t_hash.as_secs_f64() * 1000.0,
                _eu_t_iop_c.as_secs_f64() * 1000.0,
            );
        }

        let t_eval_u = ft.elapsed();

        let mix = self.iop.random_ext_elem();
        tracing::debug!("Mix = {mix:?}");

        // Do the coefficient mixing. Z15: a HAL with a fused mix writes every combo once
        // (no zero fill, no per-group read-modify-write); the result is the same.
        let combos = if hal.has_mix_poly_coeffs_fused() && early_combos.is_none() {
            let combos = hal.alloc_extelem("combos", self.cycles * (combo_count + 1));
            scope!("mix_poly_coeffs", {
                let mut ids: Vec<Vec<u32>> = self
                    .groups
                    .iter()
                    .enumerate()
                    .map(|(id, _)| {
                        self.taps
                            .group_regs(id)
                            .map(|reg| reg.combo_id() as u32)
                            .collect()
                    })
                    .collect();
                ids.push(vec![combo_count as u32; H::CHECK_SIZE]);
                #[allow(clippy::type_complexity)]
                let mut inputs: Vec<(&H::Buffer<H::Elem>, &[u32])> = self
                    .groups
                    .iter()
                    .zip(ids.iter())
                    .map(|(pg, ids)| {
                        (
                            pg.as_ref()
                                .unwrap()
                                .coeffs
                                .as_ref()
                                .expect("coeffs must be restored"),
                            ids.as_slice(),
                        )
                    })
                    .collect();
                inputs.push((
                    check_group
                        .coeffs
                        .as_ref()
                        .expect("coeffs must be restored"),
                    ids.last().unwrap().as_slice(),
                ));
                hal.mix_poly_coeffs_fused(&combos, &mix, &inputs, self.cycles);
            });
            combos
        } else {
            // Do the coefficient mixing
            // Begin by making a zeroed output buffer
            let combos = scope!(
                "alloc(combos)",
                match early_combos {
                    Some(combos) => combos,
                    None => hal.alloc_extelem_zeroed("combos", self.cycles * (combo_count + 1)),
                }
            );
            scope!("mix_poly_coeffs", {
                let mut cur_mix = H::ExtElem::ONE;

                // Pre-compute all which arrays (combo_ids) for groups + check, upload once.
                let total_group_regs: usize = self
                    .groups
                    .iter()
                    .enumerate()
                    .map(|(id, _)| self.taps.group_size(id))
                    .sum();
                let mut all_mix_which = Vec::with_capacity(total_group_regs + H::CHECK_SIZE);
                for (id, _) in self.groups.iter().enumerate() {
                    for reg in self.taps.group_regs(id) {
                        all_mix_which.push(reg.combo_id() as u32);
                    }
                }
                let check_which_offset = all_mix_which.len();
                for _ in 0..H::CHECK_SIZE {
                    all_mix_which.push(combo_count as u32);
                }
                let mix_which_buf = hal.copy_from_u32("which", &all_mix_which);

                let mut which_offset = 0;
                for (id, pg) in self.groups.iter().enumerate() {
                    let pg = pg.as_ref().unwrap();
                    let group_size = self.taps.group_size(id);
                    hal.mix_poly_coeffs(
                        &combos,
                        &cur_mix,
                        &mix,
                        pg.coeffs.as_ref().expect("coeffs must be restored"),
                        &mix_which_buf.slice(which_offset, group_size),
                        group_size,
                        self.cycles,
                    );
                    cur_mix *= mix.pow(group_size);
                    which_offset += group_size;
                }

                hal.mix_poly_coeffs(
                    &combos,
                    &cur_mix,
                    &mix,
                    check_group
                        .coeffs
                        .as_ref()
                        .expect("coeffs must be restored"),
                    &mix_which_buf.slice(check_which_offset, H::CHECK_SIZE),
                    H::CHECK_SIZE,
                    self.cycles,
                );
            });
            combos
        };

        scope!("load_combos", {
            let reg_sizes: Vec<_> = self.taps.regs().map(|x| x.size() as u32).collect();
            let reg_combo_ids: Vec<_> = self.taps.regs().map(|x| x.combo_id() as u32).collect();

            scope!("prepare", {
                hal.combos_prepare(
                    &combos,
                    &coeff_u,
                    combo_count,
                    self.cycles,
                    &reg_sizes,
                    &reg_combo_ids,
                    &mix,
                );
            });

            scope!("divide", {
                let mut chunks = vec![];

                // Divide each element by (x - Z * back1^back) for each back
                for i in 0..combo_count {
                    let mut pows = vec![];
                    for &back in self.taps.get_combo(i).slice() {
                        pows.push(z * back_one.pow(back.into()));
                    }
                    chunks.push((i, pows));
                }

                // Divide check polys by z^QUOTIENT_SPLIT
                chunks.push((combo_count, vec![z_pow]));

                hal.combos_divide(&combos, chunks, self.cycles);
            });
        });

        let t_combos = ft.elapsed();

        // W7-R2: nothing reads the groups' coefficients after the mix (the FRI queries read the
        // LDEs through the Merkle trees). On a unified-memory GPU HAL whose free working set is
        // smaller than those coefficients, drop them now, so the FRI allocations below do not
        // stack on them (with them, the FRI phase was a po2-20 segment's peak at an 8 GiB
        // budget). Not with room to spare: freed early, the pool's LRU cap evicts them first,
        // and the next segment's commits allocate afresh (+8 ms at po2 19 / 8 GiB). Not on the
        // low-memory path, which re-expands the LDEs from them.
        // `RISC0_METAL_DROP_COEFFS_AFTER_MIX`: `0` never, `1` always, default by free memory.
        let drop_coeffs = !low_mem
            && unified_memory_gpu(hal)
            && match *DROP_COEFFS_AFTER_MIX {
                0 => false,
                1 => true,
                _ => {
                    let coeffs: usize = self
                        .groups
                        .iter()
                        .flatten()
                        .chain(std::iter::once(&check_group))
                        .filter_map(|pg| pg.coeffs.as_ref())
                        .map(|c| c.size() * std::mem::size_of::<H::Elem>())
                        .sum();
                    hal.gpu_free_memory() < coeffs
                }
            };
        if drop_coeffs {
            for pg in self.groups.iter_mut().flatten() {
                pg.coeffs = None;
                pg.coeffs_host = None;
            }
            check_group.coeffs = None;
        }

        // Sum the combos up into one final polynomial + make it into 4 Fp polys.
        // Additionally, it needs to be bit reversed to make everyone happy
        let final_poly_coeffs = scope!("sum", {
            let final_poly_coeffs = hal.alloc_elem("final_poly_coeffs", self.cycles * ext_size);
            hal.eltwise_sum_extelem(&final_poly_coeffs, &combos);
            final_poly_coeffs
        });
        if drop_coeffs {
            drop(combos);
        }

        // Finally do the FRI protocol to prove the degree of the polynomial
        scope!(
            "bit_rev",
            hal.batch_bit_reverse(&final_poly_coeffs, ext_size)
        );
        tracing::debug!("FRI-proof, size = {}", final_poly_coeffs.size() / ext_size);
        let t_pre_fri = ft.elapsed();

        if low_mem {
            // Low-memory path: reconstruct evaluated on-demand for each group
            // during FRI batch_prove, then release immediately after.
            let groups_cell = core::cell::RefCell::new(std::mem::take(&mut self.groups));
            fri_prove(
                hal,
                &mut self.iop,
                &final_poly_coeffs,
                &self.params,
                self.grinder.as_deref(),
                self.query_pow_start,
                |indices: &[usize]| -> TreeOpenings<H::Elem> {
                    let mut groups = groups_cell.borrow_mut();
                    let mut trees: TreeOpenings<H::Elem> = Vec::new();
                    for pg in groups.iter_mut() {
                        let pg = pg.as_mut().unwrap();
                        pg.restore_evaluated(hal);
                        trees.push(pg.merkle.batch_prove(hal, indices));
                        pg.release_evaluated();
                    }
                    trees.push(check_group.merkle.batch_prove(hal, indices));
                    let n = indices.len();
                    let num_trees = trees.len();
                    let mut result: TreeOpenings<H::Elem> = Vec::with_capacity(n);
                    for q in 0..n {
                        let mut query_data = Vec::with_capacity(num_trees);
                        for tree in trees.iter_mut() {
                            query_data.push(std::mem::take(&mut tree[q]));
                        }
                        result.push(query_data);
                    }
                    result
                },
            );
        } else {
            // Normal path: evaluated buffers still in memory
            fri_prove(
                hal,
                &mut self.iop,
                &final_poly_coeffs,
                &self.params,
                self.grinder.as_deref(),
                self.query_pow_start,
                |indices: &[usize]| -> TreeOpenings<H::Elem> {
                    let mut jobs: Vec<(&MerkleTreeProver<H>, &[usize])> = self
                        .groups
                        .iter()
                        .map(|pg| (&pg.as_ref().unwrap().merkle, indices))
                        .collect();
                    jobs.push((&check_group.merkle, indices));
                    let mut trees: TreeOpenings<H::Elem> =
                        MerkleTreeProver::batch_prove_many(hal, &jobs);
                    let n = indices.len();
                    let num_trees = trees.len();
                    let mut result: TreeOpenings<H::Elem> = Vec::with_capacity(n);
                    for q in 0..n {
                        let mut query_data = Vec::with_capacity(num_trees);
                        for tree in trees.iter_mut() {
                            query_data.push(std::mem::take(&mut tree[q]));
                        }
                        result.push(query_data);
                    }
                    result
                },
            );
        }

        // The soundness model covers the default protocol's parameters only.
        if self.params == StarkParams::V1 {
            let proven_soundness_error =
                super::soundness::proven::<H>(self.taps, final_poly_coeffs.size());
            tracing::debug!("proven_soundness_error: {proven_soundness_error:?}");

            let conjectured_security =
                super::soundness::toy_model_security::<H>(self.taps, final_poly_coeffs.size());
            tracing::debug!("conjectured_security: {conjectured_security:?}");
        }

        let t_total = ft.elapsed();
        if *VERBOSE {
            eprintln!(
                "[finalize] eval_check_dep={:.1}ms check_intt={:.1}ms check_commit={:.1}ms eval_u={:.1}ms combos={:.1}ms fri={:.1}ms total={:.1}ms",
                t_eval_check_dep.as_secs_f64() * 1000.0,
                (t_check_intt - t_eval_check_dep).as_secs_f64() * 1000.0,
                (t_check_commit - t_check_intt).as_secs_f64() * 1000.0,
                (t_eval_u - t_check_commit).as_secs_f64() * 1000.0,
                (t_combos - t_eval_u).as_secs_f64() * 1000.0,
                (t_total - t_pre_fri).as_secs_f64() * 1000.0,
                t_total.as_secs_f64() * 1000.0,
            );
        }

        // Return final proof
        let proof = self.iop.proof;
        tracing::debug!("Proof size = {}", proof.len());
        proof
    }
}
