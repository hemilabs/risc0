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

use anyhow::Result;

use risc0_zkp::{
    core::{
        digest::Digest,
        hash::{keccak::KECCAK_SUITE_NAME, HashSuite},
    },
    field::baby_bear::{BabyBear, BabyBearElem},
    hal::{self, Hal},
    params::StarkParams,
    prove::poly_group::PolyGroup,
    ZK_CYCLES,
};

use super::RECURSION_CODE_SIZE;

/// A Program for the recursion circuit (e.g. lift_20 or join).
///
/// The recursion circuit is an application specific virtual machine with a limited instruction
/// set, no control flow operations, and a write-once memory tape. Although it is not general
/// purpose, it can load and execute a program, similar to the rv32im zkVM.
///
/// Programs for the recursion circuit are loaded into the control columns, which is a set of
/// public columns in the witness. Programs are therefore identified by their control ID, which is
/// similar but not the same as the image ID used to identify rv32im programs.
#[derive(Clone)]
pub struct Program {
    /// The code of the program, encoded as Baby Bear field elements.
    pub code: Vec<BabyBearElem>,

    /// The number of code columns.
    pub code_size: usize,

    /// 1 << po2 is the number of cycles executed.
    pub po2: usize,
}

impl Program {
    /// Create a [Program] from a stream of data encoded by Zirgen.
    pub fn from_encoded(encoded: &[u32], po2: usize) -> Self {
        let prog = Self {
            code: encoded.iter().copied().map(BabyBearElem::from).collect(),
            code_size: RECURSION_CODE_SIZE,
            po2,
        };
        assert_eq!(prog.code.len() % RECURSION_CODE_SIZE, 0);
        assert!(prog.code.len() <= (RECURSION_CODE_SIZE * ((1 << po2) - ZK_CYCLES)));
        prog
    }

    /// Total number of rows in the code group for this program.
    pub fn code_rows(&self) -> usize {
        self.code.len() / self.code_size
    }

    /// An iterator over the rows of the code group.
    pub fn code_by_row(&self) -> impl Iterator<Item = &[BabyBearElem]> {
        self.code.as_slice().chunks(self.code_size)
    }

    /// Given a [Program] for the recursion circuit, compute the control ID as the FRI Merkle root
    /// of the code group. This uniquely identifies the program running on the recursion circuit
    /// (e.g. lift_20 or join)
    ///
    /// The protocol is the one `hash_suite` pairs with: [StarkParams::K1] for the `"keccak-256"`
    /// suite (the Keccak identity stage's rate, on the CPU), [StarkParams::V1] for every other.
    pub fn compute_control_id(&self, hash_suite: HashSuite<BabyBear>) -> Result<Digest> {
        if hash_suite.name == KECCAK_SUITE_NAME {
            return self.compute_control_id_with_params(hash_suite, &StarkParams::K1);
        }
        self.compute_control_id_v1(hash_suite)
    }

    /// [Self::compute_control_id] under [StarkParams::V1], on the build's GPU if it has one.
    fn compute_control_id_v1(&self, hash_suite: HashSuite<BabyBear>) -> Result<Digest> {
        #[cfg(feature = "cuda")]
        let digest = self.compute_control_id_inner(
            &hal::cuda::CudaHal::new_from_hash_suite(hash_suite)?,
            &StarkParams::V1,
        );

        #[cfg(feature = "rocm")]
        let digest = self.compute_control_id_inner(
            &hal::hip::HipHal::new_from_hash_suite(hash_suite)?,
            &StarkParams::V1,
        );

        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        let digest =
            self.compute_control_id_inner(&hal::cpu::CpuHal::new(hash_suite), &StarkParams::V1);

        Ok(digest)
    }

    /// [Self::compute_control_id] under the protocol `params`: the code group's Merkle root at
    /// that protocol's LDE rate. Other protocols than [StarkParams::V1] prove on the CPU only,
    /// so their control IDs are computed on the CPU HAL in every build. Fails for parameters
    /// that do not pair with the suite ([StarkParams::check_suite]): no seal commits to such a
    /// root.
    pub fn compute_control_id_with_params(
        &self,
        hash_suite: HashSuite<BabyBear>,
        params: &StarkParams,
    ) -> Result<Digest> {
        params.check_suite(&hash_suite).map_err(|e| {
            anyhow::anyhow!(
                "control ID under {} with the {} suite: {e}",
                params.info,
                hash_suite.name
            )
        })?;
        if *params == StarkParams::V1 {
            return self.compute_control_id_v1(hash_suite);
        }
        Ok(self.compute_control_id_inner(&hal::cpu::CpuHal::new(hash_suite), params))
    }

    fn compute_control_id_inner(
        &self,
        hal: &impl Hal<Elem = BabyBearElem>,
        params: &StarkParams,
    ) -> Digest {
        let cycles = 1 << self.po2;

        let mut code = vec![BabyBearElem::default(); cycles * self.code_size];

        for (cycle, row) in self.code_by_row().enumerate() {
            for (i, elem) in row.iter().enumerate() {
                code[cycles * i + cycle] = *elem;
            }
        }
        let coeffs = hal.copy_from_elem("coeffs", &code);
        // Do interpolate & shift
        hal.batch_interpolate_ntt(&coeffs, self.code_size);
        hal.zk_shift(&coeffs, self.code_size);
        // Make the poly-group & extract the root
        let code_group = PolyGroup::new_with_params(
            hal,
            coeffs,
            self.code_size,
            cycles,
            "code",
            params.lde_inv_rate,
            params.queries,
        );
        let root = *code_group.merkle.root();
        tracing::trace!("Computed recursion code: {root:?}");
        root
    }
}
