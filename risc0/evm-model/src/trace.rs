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

//! The model's trace: the transcript values it draws or computes, under the keys and in the value
//! formats of `risc0_zkp::verify::trace` (canonical decimals, `,`-joined sub-elements,
//! `;`-joined lists, lowercase hex digests, `hi,lo` nonces), so the two compare key by key. The
//! order differs where the Solidity structure does (all 17 positions and final values at
//! `openSession`, the per-query values in `verifyQueries`).

use crate::{
    field::{Ext, Fp},
    hash::Digest,
};

pub const TEXT_HEADER: &str = "# risc0-evm-model trace v1";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    pub values: Vec<(String, String)>,
    /// The failing transaction and error, `openSession:PowError(0)` or
    /// `verifyQueries[1]:FoldMismatch(0,2)` (chunk index in the plan), if the session failed.
    pub site: Option<String>,
}

impl Trace {
    pub fn put(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.values.push((key.into(), value.into()));
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.values
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn to_text(&self) -> String {
        let mut s = format!("{TEXT_HEADER}\n");
        for (k, v) in &self.values {
            s.push_str(&format!("{k} {v}\n"));
        }
        match &self.site {
            Some(site) => s.push_str(&format!("site {site}\n")),
            None => s.push_str("verdict accept\n"),
        }
        s
    }
}

pub fn fp(x: Fp) -> String {
    x.0.to_string()
}

pub fn fps(xs: &[Fp]) -> String {
    xs.iter().map(|x| fp(*x)).collect::<Vec<_>>().join(",")
}

pub fn ext(x: &Ext) -> String {
    fps(&x.0)
}

pub fn exts(xs: &[Ext]) -> String {
    xs.iter().map(ext).collect::<Vec<_>>().join(";")
}

pub fn digest(d: &Digest) -> String {
    hex::encode(d)
}
