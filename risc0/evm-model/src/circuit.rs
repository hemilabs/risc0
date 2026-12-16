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

//! The recursion circuit's tap set and constraint polynomial as the Solidity checker uses them:
//! the DEF (12,366 PolyExt steps of `F/risc0/circuit/recursion/src/poly_ext.rs`, extracted to
//! `data/def.json` by the V4 prototype's `model/extract.py`) with code column 7's tap folded to
//! zero (App. C.2), and the tap layout (`data/taps.json`).

use std::sync::LazyLock;

use serde_json::Value;

use crate::field::{Ext, Fp};

/// The tap index of code column 7, which `identity.zkr` never selects (App. C.2).
pub const ZERO_TAP: usize = 23;

pub struct Reg {
    pub offset: usize,
    pub group: usize,
    pub combo: usize,
    pub size: usize,
    pub backs: Vec<u32>,
}

pub struct Taps {
    pub regs: Vec<Reg>,
    pub combo_taps: Vec<u32>,
    pub combo_begin: Vec<usize>,
}

enum Op {
    Const(u32),
    ConstExt([u32; 4]),
    Get(usize),
    GetGlobal(usize, usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    True,
    AndEqz(usize, usize),
    AndCond(usize, usize, usize),
}

pub struct Def {
    steps: Vec<Op>,
    ret: usize,
}

fn u(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}

pub static TAPS: LazyLock<Taps> = LazyLock::new(|| {
    let v: Value = serde_json::from_str(include_str!("../data/taps.json")).unwrap();
    let regs = v["regs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| Reg {
            offset: u(&r["offset"]),
            group: u(&r["group"]),
            combo: u(&r["combo"]),
            size: u(&r["size"]),
            backs: r["backs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| u(b) as u32)
                .collect(),
        })
        .collect();
    Taps {
        regs,
        combo_taps: v["combo_taps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| u(b) as u32)
            .collect(),
        combo_begin: v["combo_begin"].as_array().unwrap().iter().map(u).collect(),
    }
});

pub static DEF: LazyLock<Def> = LazyLock::new(|| {
    let v: Value = serde_json::from_str(include_str!("../data/def.json")).unwrap();
    let steps = v["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let op = s[0].as_str().unwrap();
            let a: Vec<u64> = s[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            let i = |k: usize| a[k] as usize;
            match op {
                "Const" => Op::Const(a[0] as u32),
                "ConstExt" => Op::ConstExt([a[0] as u32, a[1] as u32, a[2] as u32, a[3] as u32]),
                "Get" => Op::Get(i(0)),
                "GetGlobal" => Op::GetGlobal(i(0), i(1)),
                "Add" => Op::Add(i(0), i(1)),
                "Sub" => Op::Sub(i(0), i(1)),
                "Mul" => Op::Mul(i(0), i(1)),
                "True" => Op::True,
                "AndEqz" => Op::AndEqz(i(0), i(1)),
                "AndCond" => Op::AndCond(i(0), i(1), i(2)),
                _ => panic!("DEF op {op}"),
            }
        })
        .collect();
    Def {
        steps,
        ret: u(&v["ret"]),
    }
});

/// Number of taps (eval_u's length).
pub fn ntaps() -> usize {
    TAPS.regs.iter().map(|r| r.size).sum()
}

impl Def {
    /// The constraint polynomial's value (`PolyExtExecutor::run`'s `tot`) at `eval_u` with the
    /// globals `out` (32) and `mix` (20), code column 7's tap read as zero.
    pub fn eval(&self, poly_mix: Ext, eval_u: &[Ext], out: &[u32], mix: &[Fp]) -> Ext {
        let mut fp: Vec<Ext> = Vec::with_capacity(self.steps.len());
        let mut mv: Vec<(Ext, Ext)> = Vec::new();
        for op in &self.steps {
            match *op {
                Op::Const(c) => fp.push(Ext::from_fp(Fp::new(c as u64))),
                Op::ConstExt(c) => fp.push(Ext(c.map(|x| Fp::new(x as u64)))),
                Op::Get(t) => fp.push(if t == ZERO_TAP { Ext::ZERO } else { eval_u[t] }),
                Op::GetGlobal(arg, k) => fp.push(Ext::from_fp(match arg {
                    0 => Fp(out[k]),
                    1 => mix[k],
                    _ => panic!("global {arg}"),
                })),
                Op::Add(a, b) => fp.push(fp[a] + fp[b]),
                Op::Sub(a, b) => fp.push(fp[a] - fp[b]),
                Op::Mul(a, b) => fp.push(fp[a] * fp[b]),
                Op::True => mv.push((Ext::ZERO, Ext::ONE)),
                Op::AndEqz(x, v) => {
                    let (ct, cm) = mv[x];
                    mv.push((ct + cm * fp[v], cm * poly_mix));
                }
                Op::AndCond(x, c, y) => {
                    let (ct, cm) = mv[x];
                    let (it, im) = mv[y];
                    mv.push((ct + fp[c] * it * cm, cm * im));
                }
            }
        }
        mv[self.ret].0
    }
}
