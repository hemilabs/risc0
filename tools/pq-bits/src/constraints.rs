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

//! A reader for the generated constraint files (`poly_ext.rs`, `pub const DEF: PolyExtStepDef`)
//! and the two counts the calculator takes from them, propagated symbolically through the
//! steps as `risc0_zkp::adapter`'s executor runs them:
//!
//! * the degree of the validity polynomial in `poly_mix`: the constraints are mixed by powers
//!   of the one challenge `poly_mix` (`AndEqz`: `tot += mul * inner`, `mul *= poly_mix`;
//!   `AndCond`: `tot += cond * inner.tot * mul`, `mul *= inner.mul`), so the ALI term's
//!   Schwartz-Zippel factor is that degree, not the number of trace columns;
//! * the largest constraint degree in the trace values (`Get` taps degree 1, constants and
//!   globals 0, a product the sum, a sum the maximum; an `AndCond` adds its condition's
//!   degree), which the check polynomial's `QUOTIENT_SPLIT` parts must hold.
//!
//! The files are read from the checkout (the keccak circuit's is 23 MB): like the tap files,
//! all three the same way, and the tests require the result to equal what the recursion and
//! rv32im crates' own `poly_ext` evaluate to.

use std::{path::Path, sync::OnceLock};

/// Error reading a constraint file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError(pub String);

impl core::fmt::Display for ParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "constraint file: {}", self.0)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, ParseError> {
    Err(ParseError(msg.into()))
}

/// What the calculator reads from a constraint file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Constraints {
    /// Steps of the definition.
    pub steps: usize,
    /// `AndEqz` steps: constraints, each with its own power of `poly_mix`.
    pub constraints: usize,
    /// Powers of `poly_mix` the result's `mul` carries.
    pub mix_powers: usize,
    /// Degree of the result's `tot` (the validity polynomial) in `poly_mix`.
    pub mix_degree: usize,
    /// Largest degree of a constraint in the trace values (with its conditions).
    pub max_degree: usize,
}

/// A mix state's symbolic summary: `mul`'s power of `poly_mix`, `tot`'s degree in `poly_mix`
/// and in the trace values (`None`: `tot` is zero).
#[derive(Clone, Copy)]
struct Mix {
    mul: usize,
    tot_mix: Option<usize>,
    tot_trace: Option<usize>,
}

fn args(s: &str, n: usize, what: &str) -> Result<Vec<usize>, ParseError> {
    let open = s
        .find('(')
        .ok_or_else(|| ParseError(format!("{what}: no arguments")))?;
    let close = s[open..]
        .find(')')
        .ok_or_else(|| ParseError(format!("{what}: arguments not closed")))?;
    let v: Vec<usize> = s[open + 1..open + close]
        .split(',')
        .map(|a| {
            a.trim()
                .parse()
                .map_err(|_| ParseError(format!("{what}: bad argument `{a}`")))
        })
        .collect::<Result<_, _>>()?;
    if v.len() != n {
        return err(format!("{what}: {} arguments, expected {n}", v.len()));
    }
    Ok(v)
}

/// The counts of a constraint file's source.
pub fn analyze(src: &str) -> Result<Constraints, ParseError> {
    let mut fp: Vec<usize> = Vec::new();
    let mut mix: Vec<Mix> = Vec::new();
    let mut steps = 0;
    let mut constraints = 0;
    let mut ret = None;
    let mut started = false;
    for line in src.lines() {
        let code = line.split_once("//").map_or(line, |(c, _)| c);
        if let Some(rest) = code.trim().strip_prefix("ret:") {
            let r = rest.trim().trim_end_matches(',');
            ret = Some(
                r.parse::<usize>()
                    .map_err(|_| ParseError(format!("bad ret `{r}`")))?,
            );
            continue;
        }
        let Some(at) = code.find("PolyExtStep::") else {
            continue;
        };
        if !started {
            // `use risc0_zkp::adapter::{.., PolyExtStep, ..}` has no `::`; the block opens with
            // `block: &[PolyExtStep::..`.
            if !code.contains("block:") {
                continue;
            }
            started = true;
        }
        let op = &code[at + "PolyExtStep::".len()..];
        let name: String = op.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
        let fp_ref = |i: usize, fp: &[usize]| {
            fp.get(i)
                .copied()
                .ok_or_else(|| ParseError(format!("step {steps}: fp {i} not yet defined")))
        };
        let mix_ref = |i: usize, mix: &[Mix]| {
            mix.get(i)
                .copied()
                .ok_or_else(|| ParseError(format!("step {steps}: mix {i} not yet defined")))
        };
        match name.as_str() {
            "Const" => {
                args(op, 1, "Const")?;
                fp.push(0);
            }
            "ConstExt" => {
                args(op, 4, "ConstExt")?;
                fp.push(0);
            }
            "Get" => {
                args(op, 1, "Get")?;
                fp.push(1);
            }
            "GetGlobal" => {
                args(op, 2, "GetGlobal")?;
                fp.push(0);
            }
            "Add" | "Sub" => {
                let a = args(op, 2, &name)?;
                let d = fp_ref(a[0], &fp)?.max(fp_ref(a[1], &fp)?);
                fp.push(d);
            }
            "Mul" => {
                let a = args(op, 2, "Mul")?;
                let d = fp_ref(a[0], &fp)? + fp_ref(a[1], &fp)?;
                fp.push(d);
            }
            "True" => mix.push(Mix {
                mul: 0,
                tot_mix: None,
                tot_trace: None,
            }),
            "AndEqz" => {
                let a = args(op, 2, "AndEqz")?;
                let chain = mix_ref(a[0], &mix)?;
                let inner = fp_ref(a[1], &fp)?;
                constraints += 1;
                mix.push(Mix {
                    mul: chain.mul + 1,
                    tot_mix: chain.tot_mix.max(Some(chain.mul)),
                    tot_trace: chain.tot_trace.max(Some(inner)),
                });
            }
            "AndCond" => {
                let a = args(op, 3, "AndCond")?;
                let chain = mix_ref(a[0], &mix)?;
                let cond = fp_ref(a[1], &fp)?;
                let inner = mix_ref(a[2], &mix)?;
                mix.push(Mix {
                    mul: chain.mul + inner.mul,
                    tot_mix: chain.tot_mix.max(inner.tot_mix.map(|d| chain.mul + d)),
                    tot_trace: chain.tot_trace.max(inner.tot_trace.map(|d| cond + d)),
                });
            }
            other => return err(format!("step {steps}: unknown step `{other}`")),
        }
        steps += 1;
    }
    let ret = ret.ok_or_else(|| ParseError("no `ret`".into()))?;
    if ret + 1 != mix.len() {
        return err(format!(
            "ret {ret} is not the last of {} mix states",
            mix.len()
        ));
    }
    let out = mix[ret];
    Ok(Constraints {
        steps,
        constraints,
        mix_powers: out.mul,
        mix_degree: out
            .tot_mix
            .ok_or_else(|| ParseError("no constraint".into()))?,
        max_degree: out
            .tot_trace
            .ok_or_else(|| ParseError("no constraint".into()))?,
    })
}

/// The counts of the constraint file at `rel` (relative to the repository root), read once per
/// process.
pub fn load(
    rel: &str,
    cell: &'static OnceLock<Result<Constraints, ParseError>>,
) -> Result<Constraints, ParseError> {
    cell.get_or_init(|| {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel);
        let src = std::fs::read_to_string(&path)
            .map_err(|e| ParseError(format!("cannot read {}: {e}", path.display())))?;
        analyze(&src)
    })
    .clone()
}
