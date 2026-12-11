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

use std::sync::Arc;

use anyhow::{bail, Result};
use risc0_circuit_recursion_sys::{
    risc0_circuit_recursion_cpu_accum, risc0_circuit_recursion_cpu_eval_check,
    risc0_circuit_recursion_cpu_witgen, RawAccumBuffers, RawExecBuffers, RawPreflightTrace,
    StepMode,
};
use risc0_sys::ffi_wrap;
use risc0_zkp::{
    core::{
        hash::{
            keccak::KeccakHashSuite, poseidon2::Poseidon2HashSuite,
            poseidon_254::Poseidon254HashSuite, sha::Sha256HashSuite,
        },
        log2_ceil,
    },
    field::{
        baby_bear::{BabyBear, BabyBearElem, BabyBearExtElem},
        map_pow, RootsOfUnity as _,
    },
    hal::{cpu::CpuBuffer, AccumPreflight, CircuitHal},
    params::StarkParams,
    QUOTIENT_SPLIT,
};

use crate::{
    prove::{RecursionProver, RecursionProverImpl},
    GLOBAL_MIX, GLOBAL_OUT, REGISTER_GROUP_ACCUM, REGISTER_GROUP_CTRL, REGISTER_GROUP_DATA,
};

use super::{CircuitAccumulator, CircuitWitnessGenerator};

type CpuHal = risc0_zkp::hal::cpu::CpuHal<BabyBear>;

#[derive(Default)]
pub(crate) struct CpuCircuitHal;

impl CircuitWitnessGenerator<CpuHal> for CpuCircuitHal {
    fn generate_witness(
        &self,
        mode: StepMode,
        total_cycles: u32,
        preflight: &RawPreflightTrace,
        ctrl: &CpuBuffer<BabyBearElem>,
        data: &CpuBuffer<BabyBearElem>,
        global: &CpuBuffer<BabyBearElem>,
    ) -> Result<()> {
        let ctrl = ctrl.as_slice();
        let data = data.as_slice();
        let global = global.as_slice();
        let buffers = RawExecBuffers {
            ctrl: ctrl.as_ptr(),
            data: data.as_ptr(),
            global: global.as_ptr(),
        };
        // W10-GATE: upstream release-3.1 runs the witgen on the caller's trace; Metal builds,
        // whose CPU fallback and seal checks re-run it, use a copy.
        if !crate::prove::witgen::METAL_BUILD {
            return ffi_wrap(|| unsafe {
                risc0_circuit_recursion_cpu_witgen(mode, &buffers, preflight, total_cycles)
            });
        }
        // The witgen advances `cycles[c].iopIdx` in place (kernels/cxx/extern.cpp), so run it on
        // a copy: the caller's trace stays pristine and a second witgen over it (the host-chain
        // and prewitgen checks) sees the same input. 8 bytes per cycle.
        // SAFETY: the trace's cycles pointer covers `num_cycles` entries (RawPreflightTrace).
        let mut cycles =
            unsafe { std::slice::from_raw_parts(preflight.cycles, preflight.num_cycles as usize) }
                .to_vec();
        let trace = RawPreflightTrace {
            cycles: cycles.as_mut_ptr(),
            ..*preflight
        };
        ffi_wrap(|| unsafe {
            risc0_circuit_recursion_cpu_witgen(mode, &buffers, &trace, total_cycles)
        })
    }
}

impl CircuitAccumulator<CpuHal> for CpuCircuitHal {
    fn accumulate(
        &self,
        work_cycles: u32,
        total_cycles: u32,
        ctrl: &CpuBuffer<BabyBearElem>,
        global: &CpuBuffer<BabyBearElem>,
        data: &CpuBuffer<BabyBearElem>,
        mix: &CpuBuffer<BabyBearElem>,
        accum: &CpuBuffer<BabyBearElem>,
    ) -> Result<()> {
        let ctrl = ctrl.as_slice();
        let global = global.as_slice();
        let data = data.as_slice();
        let mix = mix.as_slice();
        let accum = accum.as_slice();
        let buffers = RawAccumBuffers {
            ctrl: ctrl.as_ptr(),
            global: global.as_ptr(),
            data: data.as_ptr(),
            mix: mix.as_ptr(),
            accum: accum.as_ptr(),
        };
        ffi_wrap(|| unsafe {
            risc0_circuit_recursion_cpu_accum(&buffers, work_cycles, total_cycles)
        })
    }
}

impl CircuitHal<CpuHal> for CpuCircuitHal {
    fn eval_check(
        &self,
        check: &CpuBuffer<BabyBearElem>,
        groups: &[&CpuBuffer<BabyBearElem>],
        globals: &[&CpuBuffer<BabyBearElem>],
        poly_mix: BabyBearExtElem,
        po2: usize,
        steps: usize,
    ) {
        // The quotient domain (4n rows), whatever the LDE rate: the prover hands a higher-rate
        // LDE's rows on it (the C++ kernel bakes this factor as kInvRate).
        const EXP_PO2: usize = log2_ceil(QUOTIENT_SPLIT);
        let domain = steps * QUOTIENT_SPLIT;

        let ctrl = groups[REGISTER_GROUP_CTRL].as_slice();
        let data = groups[REGISTER_GROUP_DATA].as_slice();
        let accum = groups[REGISTER_GROUP_ACCUM].as_slice();
        let mix = globals[GLOBAL_MIX].as_slice();
        let global = globals[GLOBAL_OUT].as_slice();
        let check = check.as_slice();

        let poly_mix_pows = map_pow(poly_mix, crate::info::POLY_MIX_POWERS);
        let poly_mix_pows = poly_mix_pows.as_slice();

        let rou = BabyBearElem::ROU_FWD[po2 + EXP_PO2];

        let buffers = RawAccumBuffers {
            ctrl: ctrl.as_ptr(),
            global: global.as_ptr(),
            data: data.as_ptr(),
            mix: mix.as_ptr(),
            accum: accum.as_ptr(),
        };

        ffi_wrap(|| unsafe {
            risc0_circuit_recursion_cpu_eval_check(
                &buffers,
                poly_mix_pows.as_ptr(),
                check.as_ptr(),
                rou,
                po2 as u32,
                domain as u32,
            )
        })
        .unwrap();
    }

    #[allow(unused)]
    fn accumulate(
        &self,
        _preflight: &AccumPreflight,
        ctrl: &CpuBuffer<BabyBearElem>,
        io: &CpuBuffer<BabyBearElem>,
        data: &CpuBuffer<BabyBearElem>,
        mix: &CpuBuffer<BabyBearElem>,
        accum: &CpuBuffer<BabyBearElem>,
        steps: usize,
    ) {
        unimplemented!()
    }
}

#[allow(dead_code)]
pub(crate) fn recursion_prover(hashfn: &str) -> Result<Box<dyn RecursionProver>> {
    let (suite, params) = match hashfn {
        "poseidon2" => (Poseidon2HashSuite::new_suite(), StarkParams::V1),
        "poseidon_254" => (Poseidon254HashSuite::new_suite(), StarkParams::V1),
        "sha-256" => (Sha256HashSuite::new_suite(), StarkParams::V1),
        // The Keccak identity stage proves only here, on the CPU, under its own protocol
        // (`RISC0_STARK:k1__`); the GPU provers reject the suite.
        "keccak-256" => (KeccakHashSuite::new_suite(), StarkParams::K1),
        _ => bail!("Unsupported hashfn: {hashfn}"),
    };

    let hal = Arc::new(CpuHal::new(suite));
    let circuit_hal = Arc::new(CpuCircuitHal);
    Ok(Box::new(RecursionProverImpl::new_with_params(
        hal,
        circuit_hal,
        params,
    )))
}
