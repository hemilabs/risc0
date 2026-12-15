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

//! The code table (`RecursionCodeTable0..127`, §4.1, App. C.1): identity.zkr's code tree at
//! level 16 (65,536 digests), hashed up to level 4 (the code top layer) and the root, which must
//! be `CONTROL_ID` (Facts' constructor check).

use anyhow::{ensure, Result};

use crate::{
    consts::{CODE_LEVEL, CONTROL_ID},
    hash::{hash_pair, Digest},
};

pub struct CodeTable {
    /// Levels 16 (index 0) down to 4 (index 12).
    levels: Vec<Vec<Digest>>,
}

/// Where the level-16 table is read from unless a caller or `RISC0_EVM_MODEL_CODE_TABLE` says otherwise
/// (relative to the working directory).
pub const DEFAULT_PATH: &str = "code-level16.bin";

impl CodeTable {
    /// From 65,536 × 32 bytes (level 16 in index order); fails unless it hashes to
    /// `CONTROL_ID`.
    pub fn from_level16(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == 32 << CODE_LEVEL,
            "code table of {} B",
            bytes.len()
        );
        let mut levels = vec![bytes
            .chunks_exact(32)
            .map(|c| c.try_into().unwrap())
            .collect::<Vec<Digest>>()];
        while levels.last().unwrap().len() > 16 {
            let up = levels.last().unwrap();
            let next = up
                .chunks_exact(2)
                .map(|c| hash_pair(&c[0], &c[1]))
                .collect();
            levels.push(next);
        }
        let t = Self { levels };
        ensure!(
            t.root() == CONTROL_ID,
            "code table does not hash to CONTROL_ID"
        );
        Ok(t)
    }

    /// From `path`, or `RISC0_EVM_MODEL_CODE_TABLE`, or [DEFAULT_PATH].
    pub fn load(path: Option<&str>) -> Result<Self> {
        let env = std::env::var("RISC0_EVM_MODEL_CODE_TABLE").ok();
        let p = path.or(env.as_deref()).unwrap_or(DEFAULT_PATH);
        Self::from_level16(&std::fs::read(p)?)
    }

    fn level(&self, l: u32) -> &[Digest] {
        &self.levels[(CODE_LEVEL - l) as usize]
    }

    /// Level-16 entry `i` (`pos >> 5`).
    pub fn entry(&self, i: u32) -> Digest {
        self.level(16)[i as usize]
    }

    /// Level 4: the code top layer of every seal.
    pub fn top(&self) -> &[Digest] {
        self.level(4)
    }

    pub fn root(&self) -> Digest {
        let mut nodes = self.top().to_vec();
        while nodes.len() > 1 {
            nodes = nodes
                .chunks_exact(2)
                .map(|c| hash_pair(&c[0], &c[1]))
                .collect();
        }
        nodes[0]
    }

    /// A code path's siblings at levels 16..5 (Rust path entries 5..16) for position `pos`.
    pub fn upper_siblings(&self, pos: u32) -> Vec<Digest> {
        (5..=16u32)
            .rev()
            .map(|l| self.level(l)[((pos >> (21 - l)) ^ 1) as usize])
            .collect()
    }
}
