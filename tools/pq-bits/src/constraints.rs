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
//!   degree), which the check polynomial's `QUOTIENT_SPLIT` parts must hold;
//! * the constraints that read the accumulator mix (the `mix` globals, `GetGlobal(1, _)`, each
//!   degree 1): how many, the validity polynomial's degree in them, and their degrees summed
//!   over every constraint (every branch counted). The calculator's accumulator term does not
//!   take these: it has the vendor's heuristic degree, `(w_accum / 4)·(MAX_DEGREE − 2)` per row
//!   (`model`'s `plonk_plookup_error`). `pq-bits check` pins them, so a change to the
//!   accumulator constraints fails it until the heuristic is re-examined.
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
    /// Constraints of the validity polynomial that read the accumulator mix (with their
    /// conditions), each counted as often as the polynomial holds it (a shared constraint chain
    /// under several conditions counts once per condition).
    pub accum_constraints: usize,
    /// Degree of the validity polynomial in the accumulator mix (with conditions).
    pub accum_degree: usize,
    /// Those constraints' degrees in the accumulator mix, summed (every branch counted, as if
    /// all were active in one row).
    pub accum_degree_sum: usize,
}

/// A mix state's symbolic summary: `mul`'s power of `poly_mix`, `tot`'s degree in `poly_mix`,
/// in the trace values and in the accumulator mix (`None`: `tot` is zero), and `tot`'s
/// constraints: how many, how many read the accumulator mix, and their degrees in it summed.
#[derive(Clone, Copy)]
struct Mix {
    mul: usize,
    tot_mix: Option<usize>,
    tot_trace: Option<usize>,
    tot_accum: Option<usize>,
    count: usize,
    accum_count: usize,
    accum_sum: usize,
}

/// A value's degree in the trace values and in the accumulator mix.
#[derive(Clone, Copy)]
struct Fp {
    trace: usize,
    accum: usize,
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
    let mut fp: Vec<Fp> = Vec::new();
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
        let fp_ref = |i: usize, fp: &[Fp]| {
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
                fp.push(Fp { trace: 0, accum: 0 });
            }
            "ConstExt" => {
                args(op, 4, "ConstExt")?;
                fp.push(Fp { trace: 0, accum: 0 });
            }
            "Get" => {
                args(op, 1, "Get")?;
                fp.push(Fp { trace: 1, accum: 0 });
            }
            "GetGlobal" => {
                // Globals 0 are the outputs, 1 the accumulator mix.
                let a = args(op, 2, "GetGlobal")?;
                fp.push(Fp {
                    trace: 0,
                    accum: usize::from(a[0] == 1),
                });
            }
            "Add" | "Sub" => {
                let a = args(op, 2, &name)?;
                let (x, y) = (fp_ref(a[0], &fp)?, fp_ref(a[1], &fp)?);
                fp.push(Fp {
                    trace: x.trace.max(y.trace),
                    accum: x.accum.max(y.accum),
                });
            }
            "Mul" => {
                let a = args(op, 2, "Mul")?;
                let (x, y) = (fp_ref(a[0], &fp)?, fp_ref(a[1], &fp)?);
                fp.push(Fp {
                    trace: x.trace + y.trace,
                    accum: x.accum + y.accum,
                });
            }
            "True" => mix.push(Mix {
                mul: 0,
                tot_mix: None,
                tot_trace: None,
                tot_accum: None,
                count: 0,
                accum_count: 0,
                accum_sum: 0,
            }),
            "AndEqz" => {
                let a = args(op, 2, "AndEqz")?;
                let chain = mix_ref(a[0], &mix)?;
                let inner = fp_ref(a[1], &fp)?;
                constraints += 1;
                mix.push(Mix {
                    mul: chain.mul + 1,
                    tot_mix: chain.tot_mix.max(Some(chain.mul)),
                    tot_trace: chain.tot_trace.max(Some(inner.trace)),
                    tot_accum: chain.tot_accum.max(Some(inner.accum)),
                    count: chain.count + 1,
                    accum_count: chain.accum_count + usize::from(inner.accum > 0),
                    accum_sum: chain.accum_sum + inner.accum,
                });
            }
            "AndCond" => {
                let a = args(op, 3, "AndCond")?;
                let chain = mix_ref(a[0], &mix)?;
                let cond = fp_ref(a[1], &fp)?;
                let inner = mix_ref(a[2], &mix)?;
                // The condition multiplies each of the inner constraints.
                let (inner_count, inner_sum) = if cond.accum > 0 {
                    (inner.count, inner.accum_sum + cond.accum * inner.count)
                } else {
                    (inner.accum_count, inner.accum_sum)
                };
                mix.push(Mix {
                    mul: chain.mul + inner.mul,
                    tot_mix: chain.tot_mix.max(inner.tot_mix.map(|d| chain.mul + d)),
                    tot_trace: chain.tot_trace.max(inner.tot_trace.map(|d| cond.trace + d)),
                    tot_accum: chain.tot_accum.max(inner.tot_accum.map(|d| cond.accum + d)),
                    count: chain.count + inner.count,
                    accum_count: chain.accum_count + inner_count,
                    accum_sum: chain.accum_sum + inner_sum,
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
        accum_constraints: out.accum_count,
        accum_degree: out.tot_accum.unwrap_or(0),
        accum_degree_sum: out.accum_sum,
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
