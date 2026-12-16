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

// Used by the CPU and Intel paths; the CUDA/ROCm/Metal paths below take an Arc.
#[cfg_attr(
    any(feature = "cuda", feature = "rocm", feature = "metal"),
    allow(unused_imports)
)]
use std::rc::Rc;

use risc0_binfmt::{MemoryImage, Program};
use risc0_circuit_rv32im_sys::RawPreflightCycle;
use risc0_zkp::field::Elem;
use test_log::test;

use crate::{
    execute::{
        platform::{major, CycleState},
        testutil::{self, NullSyscall, DEFAULT_SESSION_LIMIT},
        DEFAULT_SEGMENT_LIMIT_PO2,
    },
    prove::{hal::StepMode, segment_prover, witgen::WitnessGenerator, PreflightResults},
    zirgen::circuit::{ExtVal, LAYOUT_GLOBAL, REGCOUNT_DATA},
    MAX_INSN_CYCLES,
};

fn run_preflight(program: Program) {
    let image = MemoryImage::new_kernel(program);
    let result = testutil::execute(
        image,
        DEFAULT_SEGMENT_LIMIT_PO2,
        MAX_INSN_CYCLES,
        DEFAULT_SESSION_LIMIT,
        &NullSyscall,
        None,
    )
    .unwrap();
    let segments = result.segments;
    let segment = segments.first().unwrap();

    let mut rng = rand::rng();
    let rand_z = ExtVal::random(&mut rng);

    segment.preflight(rand_z).unwrap();
}

#[test]
fn basic() {
    run_preflight(testutil::kernel::basic());
}

#[test]
fn simple_loop() {
    run_preflight(testutil::kernel::simple_loop(500000));
}

fn fwd_rev_ab_test(program: Program) {
    let image = MemoryImage::new_kernel(program);

    let session = testutil::execute(
        image,
        DEFAULT_SEGMENT_LIMIT_PO2,
        MAX_INSN_CYCLES,
        testutil::DEFAULT_SESSION_LIMIT,
        &testutil::NullSyscall,
        None,
    )
    .unwrap();

    cfg_if::cfg_if! {
        if #[cfg(feature = "cuda")] {
            use risc0_zkp::hal::cuda::CudaHalPoseidon2;
            use crate::prove::hal::cuda::CudaCircuitHalPoseidon2;
            let hal = std::sync::Arc::new(CudaHalPoseidon2::new());
            let circuit_hal = CudaCircuitHalPoseidon2::new(hal.clone());
        } else if #[cfg(feature = "rocm")] {
            use risc0_zkp::hal::hip::HipHalPoseidon2;
            use crate::prove::hal::hip::HipCircuitHalPoseidon2;
            let hal = std::sync::Arc::new(HipHalPoseidon2::new());
            let circuit_hal = HipCircuitHalPoseidon2::new(hal.clone());
        } else if #[cfg(feature = "metal")] {
            use risc0_zkp::hal::metal::MetalHalPoseidon2;
            use crate::prove::hal::metal::MetalCircuitHalPoseidon2;
            let hal = std::sync::Arc::new(MetalHalPoseidon2::new());
            let circuit_hal = MetalCircuitHalPoseidon2::new(hal.clone()).unwrap();
        } else {
            let suite = risc0_zkp::core::hash::poseidon2::Poseidon2HashSuite::new_suite();
            let hal = Rc::new(risc0_zkp::hal::cpu::CpuHal::new(suite));
            let circuit_hal = crate::prove::hal::cpu::CpuCircuitHal;
        }
    }

    let mut rng = rand::rng();
    let rand_z = ExtVal::random(&mut rng);

    let segments = session.segments;
    for segment in segments {
        tracing::debug!("fwd");

        let preflight_results = PreflightResults::new(&segment, rand_z).unwrap();

        let fwd_witgen = WitnessGenerator::new(
            hal.as_ref(),
            &circuit_hal,
            preflight_results.clone(),
            StepMode::SeqForward,
        )
        .unwrap();
        tracing::debug!("rev");
        let rev_witgen = WitnessGenerator::new(
            hal.as_ref(),
            &circuit_hal,
            preflight_results.clone(),
            StepMode::SeqReverse,
        )
        .unwrap();
        let cycles = 1 << segment.po2;
        let fwd_vec = fwd_witgen.data.as_ref().unwrap().to_vec();
        let rev_vec = rev_witgen.data.as_ref().unwrap().to_vec();
        for row in 0..cycles {
            let fwd_row = &fwd_vec[row * REGCOUNT_DATA..row * REGCOUNT_DATA + REGCOUNT_DATA];
            let rev_row = &rev_vec[row * REGCOUNT_DATA..row * REGCOUNT_DATA + REGCOUNT_DATA];
            assert_eq!(fwd_row, rev_row, "cycle: {row}");
        }
    }
}

#[test]
fn fwd_rev_ab_basic() {
    fwd_rev_ab_test(testutil::kernel::basic());
}

#[test]
fn fwd_rev_ab_split() {
    fwd_rev_ab_test(testutil::kernel::simple_loop(2000));
}

/// The `totalCycles` global must equal the number of rows in the trace: the circuit requires the
/// row preceding each first-cycle row (circularly) to have cycle number `totalCycles - 1`. A
/// prover that claims a different trace length (e.g. half of it, as if the trace held two
/// executions) must fail witness generation.
///
/// The tampered cases use the sequential step modes: the parallel mode does not unwind cleanly
/// on a constraint failure (worker threads keep running while the error propagates).
#[test]
fn total_cycles_mismatch_fails() {
    let image = MemoryImage::new_kernel(testutil::kernel::basic());
    let result = testutil::execute(
        image,
        DEFAULT_SEGMENT_LIMIT_PO2,
        MAX_INSN_CYCLES,
        DEFAULT_SESSION_LIMIT,
        &NullSyscall,
        None,
    )
    .unwrap();
    let segment = result.segments.first().unwrap();
    let prover = segment_prover().unwrap();
    let offset = LAYOUT_GLOBAL.total_cycles._super.offset;
    let total_cycles = 1u32 << segment.po2;

    // Sanity check: the honest value proves and verifies.
    let results = prover.preflight(segment).unwrap();
    assert_eq!(results.global[offset], total_cycles.into());
    let seal = prover.prove_core(results).unwrap();
    crate::verify(&seal).unwrap();

    let suite = risc0_zkp::core::hash::poseidon2::Poseidon2HashSuite::new_suite();
    let hal = risc0_zkp::hal::cpu::CpuHal::new(suite);
    let circuit_hal = crate::prove::hal::cpu::CpuCircuitHal;
    let mut rng = rand::rng();
    let rand_z = ExtVal::random(&mut rng);

    // Claiming a shorter trace (two executions of half the length) or a longer one must fail.
    for (claimed, mode) in [
        (total_cycles / 2, StepMode::SeqForward),
        (total_cycles / 2, StepMode::SeqReverse),
        (total_cycles * 2, StepMode::SeqForward),
    ] {
        let mut results = PreflightResults::new(segment, rand_z).unwrap();
        results.global[offset] = claimed.into();
        match WitnessGenerator::new(&hal, &circuit_hal, results, mode) {
            Ok(_) => panic!("witgen accepted totalCycles = {claimed} ({mode:?})"),
            Err(err) => tracing::debug!("expected failure ({claimed}, {mode:?}): {err:#}"),
        }
    }
}

/// Intel parallel witgen must match canonical CPU sequential witgen bit-for-bit,
/// and be deterministic across repeated runs. Knobs:
///   RISC0_WITGEN_AB_ITERS (simple_loop count, default 300_000)
///   RISC0_WITGEN_AB_PO2   (segment limit po2, default 20)
///   RISC0_WITGEN_AB_REPS  (Intel repetitions per segment, default 5)
#[cfg(feature = "intel")]
#[test]
#[ignore = "requires an Intel GPU; run explicitly"]
fn intel_parallel_matches_cpu_seq() {
    let iters = std::env::var("RISC0_WITGEN_AB_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300_000);
    intel_ab(testutil::kernel::simple_loop(iters));
}

/// Under the RISC Zero 3.0 guest ABI, sys_poseidon2 passes word addresses while
/// the circuit reads byte addresses, so any call with a non-null pointer cannot
/// be proven on any backend (fixed upstream only in v5, risc0#3431). Execution
/// refuses the call (as the preflight would the segment), so that a guest making
/// it fails before a proof is attempted.
#[test]
fn poseidon2_ecall_refused_at_execution() {
    let image = MemoryImage::new_kernel(testutil::kernel::poseidon2(2));
    let err = testutil::execute(
        image,
        DEFAULT_SEGMENT_LIMIT_PO2,
        MAX_INSN_CYCLES,
        testutil::DEFAULT_SESSION_LIMIT,
        &testutil::NullSyscall,
        None,
    )
    .err()
    .expect("execution must refuse a sys_poseidon2 call");
    assert!(
        format!("{err:#}").contains("sys_poseidon2 cannot be proven"),
        "unexpected error: {err:#}"
    );
}

#[cfg(feature = "intel")]
fn intel_ab(program: Program) {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use risc0_zkp::hal::intel::IntelHalPoseidon2;

    use crate::prove::hal::intel::IntelCircuitHalPoseidon2;

    fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }
    let po2: usize = env_or("RISC0_WITGEN_AB_PO2", DEFAULT_SEGMENT_LIMIT_PO2);
    let reps: usize = env_or("RISC0_WITGEN_AB_REPS", 5);

    let image = MemoryImage::new_kernel(program);
    let session = testutil::execute(
        image,
        po2,
        MAX_INSN_CYCLES,
        testutil::DEFAULT_SESSION_LIMIT,
        &testutil::NullSyscall,
        None,
    )
    .unwrap();

    let intel_hal = Arc::new(IntelHalPoseidon2::new());
    let intel_circuit = IntelCircuitHalPoseidon2::new(intel_hal.clone());
    let suite = risc0_zkp::core::hash::poseidon2::Poseidon2HashSuite::new_suite();
    let cpu_hal = Rc::new(risc0_zkp::hal::cpu::CpuHal::new(suite));
    let cpu_circuit = crate::prove::hal::cpu::CpuCircuitHal;

    let mut rng = rand::rng();
    let rand_z = ExtVal::random(&mut rng);
    let mut total_bad = 0usize;

    eprintln!(
        "[witgen-ab] {} segment(s), po2 limit={po2}",
        session.segments.len()
    );
    for segment in session.segments {
        let pf = PreflightResults::new(&segment, rand_z).unwrap();
        let cycles = 1usize << segment.po2;
        let cpu = WitnessGenerator::new(
            cpu_hal.as_ref(),
            &cpu_circuit,
            pf.clone(),
            StepMode::SeqForward,
        )
        .unwrap()
        .data
        .as_ref()
        .unwrap()
        .to_vec();

        let mut first_intel: Option<Vec<_>> = None;
        for rep in 0..reps {
            let intel = WitnessGenerator::new(
                intel_hal.as_ref(),
                &intel_circuit,
                pf.clone(),
                StepMode::Parallel,
            )
            .unwrap()
            .data
            .as_ref()
            .unwrap()
            .to_vec();

            let mut by_col: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
            let mut bad = 0usize;
            for row in 0..cycles {
                for col in 0..REGCOUNT_DATA {
                    let i = row * REGCOUNT_DATA + col;
                    if intel[i] != cpu[i] {
                        bad += 1;
                        by_col.entry(col).or_insert((0, row)).0 += 1;
                    }
                }
            }
            let run_to_run = first_intel
                .as_ref()
                .map(|f| f.iter().zip(&intel).filter(|(a, b)| a != b).count());
            eprintln!(
                "[witgen-ab] seg={} po2={} rep={rep}: {bad} cells differ from CPU across {} cols; \
                 vs Intel rep0: {:?}",
                segment.index,
                segment.po2,
                by_col.len(),
                run_to_run
            );
            for (col, (n, first_row)) in by_col.iter().take(16) {
                eprintln!("    col {col:4}: {n:8} rows differ (first row {first_row})");
            }
            total_bad += bad;
            if first_intel.is_none() {
                first_intel = Some(intel);
            }
        }
    }
    assert_eq!(
        total_bad, 0,
        "Intel parallel witgen diverged from CPU sequential witgen"
    );
}

/// HIP witness generation must match the CPU's bit for bit (the fwd/rev tests compare the GPU
/// with itself). The accumulator is left to the prove tests: the CPU's fails on Windows.
#[cfg(feature = "rocm")]
#[test]
fn hip_matches_cpu() {
    use std::sync::Arc;

    use risc0_zkp::hal::hip::HipHalPoseidon2;

    use crate::{prove::hal::hip::HipCircuitHalPoseidon2, zirgen::circuit::Val};

    fn first_diff(label: &str, cpu: &[Val], gpu: &[Val], width: usize) -> usize {
        let bad: Vec<usize> = (0..cpu.len()).filter(|&i| cpu[i] != gpu[i]).collect();
        if let Some(&i) = bad.first() {
            eprintln!(
                "[hip-ab] {label}: {} of {} differ; first row {} col {}: cpu={:?} gpu={:?}",
                bad.len(),
                cpu.len(),
                i / width,
                i % width,
                cpu[i],
                gpu[i]
            );
        }
        bad.len()
    }

    let image = MemoryImage::new_kernel(testutil::kernel::simple_loop(2000));
    let session = testutil::execute(
        image,
        DEFAULT_SEGMENT_LIMIT_PO2,
        MAX_INSN_CYCLES,
        testutil::DEFAULT_SESSION_LIMIT,
        &testutil::NullSyscall,
        None,
    )
    .unwrap();

    let gpu_hal = Arc::new(HipHalPoseidon2::new());
    let gpu_circuit = HipCircuitHalPoseidon2::new(gpu_hal.clone());
    let suite = risc0_zkp::core::hash::poseidon2::Poseidon2HashSuite::new_suite();
    let cpu_hal = Rc::new(risc0_zkp::hal::cpu::CpuHal::new(suite));
    let cpu_circuit = crate::prove::hal::cpu::CpuCircuitHal;

    let mut rng = rand::rng();
    let rand_z = ExtVal::random(&mut rng);
    let mut bad = 0;
    for segment in session.segments {
        let pf = PreflightResults::new(&segment, rand_z).unwrap();
        let cpu = WitnessGenerator::new(
            cpu_hal.as_ref(),
            &cpu_circuit,
            pf.clone(),
            StepMode::SeqForward,
        )
        .unwrap();
        let gpu =
            WitnessGenerator::new(gpu_hal.as_ref(), &gpu_circuit, pf, StepMode::Parallel).unwrap();
        bad += first_diff(
            "data",
            &cpu.data.as_ref().unwrap().to_vec(),
            &gpu.data.as_ref().unwrap().to_vec(),
            REGCOUNT_DATA,
        );
    }
    assert_eq!(bad, 0);
}

/// Each paging mode accepts only its own range of indexes into the merkle tree of memory: nodes
/// are `[1, 2^22)`, pages (the leaves) are `[2^22, 2^23)`, and the two "done" cycles are pinned to
/// `2^23` (load) and `0` (store). An index outside the range for its mode aliases memory which
/// belongs to another index, letting a word be paged out twice, which breaks the memory argument.
///
/// Every tampered index below still satisfies the ordering check against the previous index
/// (increasing on load, decreasing on store), so the range check is what must reject it, and it
/// must do so on the paging cycle itself rather than on a later cycle.
#[test]
fn paging_idx_out_of_range_fails() {
    const NODES: u32 = 1 << 22;
    const PAGING_MINOR: u8 = (CycleState::PoseidonPaging as u32 % 8) as u8;

    let image = MemoryImage::new_kernel(testutil::kernel::basic());
    let result = testutil::execute(
        image,
        DEFAULT_SEGMENT_LIMIT_PO2,
        MAX_INSN_CYCLES,
        DEFAULT_SESSION_LIMIT,
        &NullSyscall,
        None,
    )
    .unwrap();
    let segment = result.segments.first().unwrap();

    let suite = risc0_zkp::core::hash::poseidon2::Poseidon2HashSuite::new_suite();
    let hal = risc0_zkp::hal::cpu::CpuHal::new(suite);
    let circuit_hal = crate::prove::hal::cpu::CpuCircuitHal;
    let mut rng = rand::rng();
    let rand_z = ExtVal::random(&mut rng);

    // Sanity check: the honest indexes are accepted, and are within the range for their mode.
    let honest = PreflightResults::new(segment, rand_z).unwrap();
    WitnessGenerator::new(&hal, &circuit_hal, honest.clone(), StepMode::SeqForward).unwrap();
    let is_paging =
        |cycle: &RawPreflightCycle| cycle.major == major::POSEIDON0 && cycle.minor == PAGING_MINOR;
    for cycle in honest.trace.cycles.iter().filter(|c| is_paging(c)) {
        let range = match cycle.machine_mode {
            0 | 4 => 1..NODES,
            1 | 3 => NODES..2 * NODES,
            2 => 2 * NODES..2 * NODES + 1,
            5 => 0..1,
            mode => panic!("unexpected paging mode {mode}"),
        };
        assert!(range.contains(&cycle.paging_idx), "{cycle:?}");
    }

    // (mode, tampered index) for the first paging cycle of each mode.
    for (mode, bad_idx) in [
        (0, NODES),         // LoadNode with the index of a page
        (1, 2 * NODES),     // LoadPage past the last page
        (2, 2 * NODES + 1), // LoadDone not at the end
        (3, NODES - 1),     // StorePage with the index of a node
        (4, 0),             // StoreNode below the root
    ] {
        let mut results = honest.clone();
        let (row, cycle) = results
            .trace
            .cycles
            .iter_mut()
            .enumerate()
            .find(|(_, cycle)| is_paging(cycle) && cycle.machine_mode == mode)
            .unwrap_or_else(|| panic!("no paging cycle with mode {mode}"));
        tracing::debug!("mode {mode}: row {row}, {} -> {bad_idx}", cycle.paging_idx);
        cycle.paging_idx = bad_idx;

        match WitnessGenerator::new(&hal, &circuit_hal, results, StepMode::SeqForward) {
            Ok(_) => panic!("witgen accepted paging index {bad_idx} in mode {mode}"),
            Err(err) => {
                // The range check is a lookup, so its failure is a table error. Without the
                // range check, the failure would instead be a memory mismatch on the next cycle.
                let msg = format!("{err:#}");
                assert!(msg.contains("u8/16 table error"), "mode {mode}: {msg}");
            }
        }
    }
}
