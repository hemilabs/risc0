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

//! A reader for the generated tap files (`taps.rs`, `pub const TAPSET: &TapSet = ...`).
//!
//! The keccak circuit's tap set is crate-private behind its `prove` feature, so the circuits'
//! tap sets are read from their source files, all three the same way; the tests require the
//! result to equal the rv32im and recursion crates' own `TAPSET`s field by field.

use risc0_zkp::{
    adapter::{REGISTER_GROUP_ACCUM, REGISTER_GROUP_CODE, REGISTER_GROUP_DATA},
    taps::{TapData, TapSet},
};

use crate::{constraints::Constraints, model::Circuit};

/// Error reading a tap file.
#[derive(Debug, PartialEq, Eq)]
pub struct ParseError(pub String);

impl core::fmt::Display for ParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "tap file: {}", self.0)
    }
}

fn err<T>(msg: impl Into<String>) -> Result<T, ParseError> {
    Err(ParseError(msg.into()))
}

/// The source without `//` comments.
fn strip_comments(src: &str) -> String {
    src.lines()
        .map(|l| l.split_once("//").map_or(l, |(code, _)| code))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The text after the field `key:` (a whole word, not a path such as `taps::`).
fn after_key<'a>(src: &'a str, key: &str) -> Result<&'a str, ParseError> {
    let pat = format!("{key}:");
    let mut from = 0;
    while let Some(i) = src[from..].find(&pat) {
        let at = from + i;
        let end = at + pat.len();
        let word_start = src[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        if word_start && !src[end..].starts_with(':') {
            return Ok(&src[end..]);
        }
        from = end;
    }
    err(format!("no `{key}`"))
}

/// The text between the `[` after `key:` and its matching `]`.
fn array_body<'a>(src: &'a str, key: &str) -> Result<&'a str, ParseError> {
    let rest = after_key(src, key)?;
    let open = rest
        .find('[')
        .ok_or_else(|| ParseError(format!("`{key}` is not an array")))?;
    let mut depth = 0usize;
    for (i, ch) in rest[open..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(&rest[open + 1..open + i]);
                }
            }
            _ => {}
        }
    }
    err(format!("`{key}` is not closed"))
}

fn numbers<T: core::str::FromStr>(body: &str, key: &str) -> Result<Vec<T>, ParseError> {
    body.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<T>()
                .map_err(|_| ParseError(format!("`{key}`: bad number `{s}`")))
        })
        .collect()
}

fn scalar(src: &str, key: &str) -> Result<usize, ParseError> {
    let rest = after_key(src, key)?;
    let end = rest
        .find(',')
        .ok_or_else(|| ParseError(format!("`{key}` has no end")))?;
    rest[..end]
        .trim()
        .parse()
        .map_err(|_| ParseError(format!("`{key}`: bad number")))
}

fn field(block: &str, name: &str) -> Result<usize, ParseError> {
    scalar(block, name)
}

/// A tap set read from a generated tap file; its slices are leaked (one per file and process).
pub fn parse(src: &str) -> Result<TapSet<'static>, ParseError> {
    let src = strip_comments(src);
    let taps_body = array_body(&src, "taps")?;
    let mut taps = Vec::new();
    for block in taps_body.split("TapData").skip(1) {
        let end = block
            .find('}')
            .ok_or_else(|| ParseError("TapData is not closed".into()))?;
        let block = &block[..end + 1];
        let block = block.replace('}', ",");
        let offset = field(&block, "offset")?;
        let back = field(&block, "back")?;
        let group = field(&block, "group")?;
        let combo = field(&block, "combo")?;
        let skip = field(&block, "skip")?;
        taps.push(TapData {
            offset: u16::try_from(offset).map_err(|_| ParseError("offset".into()))?,
            back: u16::try_from(back).map_err(|_| ParseError("back".into()))?,
            group,
            combo: u8::try_from(combo).map_err(|_| ParseError("combo".into()))?,
            skip: u8::try_from(skip).map_err(|_| ParseError("skip".into()))?,
        });
    }
    let combo_taps: Vec<u16> = numbers(array_body(&src, "combo_taps")?, "combo_taps")?;
    let combo_begin: Vec<u16> = numbers(array_body(&src, "combo_begin")?, "combo_begin")?;
    let group_begin: Vec<usize> = numbers(array_body(&src, "group_begin")?, "group_begin")?;
    let combos_count = scalar(&src, "combos_count")?;
    let reg_count = scalar(&src, "reg_count")?;
    let tot_combo_backs = scalar(&src, "tot_combo_backs")?;
    let group_names: Vec<&'static str> = array_body(&src, "group_names")?
        .split(',')
        .map(|s| s.trim().trim_matches('"'))
        .filter(|s| !s.is_empty())
        .map(|s| &*Box::leak(s.to_string().into_boxed_str()))
        .collect();

    // The structure the calculator and the verifier rely on.
    if group_names != ["accum", "code", "data"] {
        return err(format!("groups {group_names:?}"));
    }
    if group_begin.len() != group_names.len() + 1
        || group_begin[0] != 0
        || *group_begin.last().unwrap() != taps.len()
        || group_begin.windows(2).any(|w| w[0] >= w[1])
    {
        return err(format!(
            "group_begin {group_begin:?} for {} taps",
            taps.len()
        ));
    }
    for (g, w) in group_begin.windows(2).enumerate() {
        if taps[w[0]..w[1]].iter().any(|t| t.group != g) {
            return err(format!("a tap of group {g} is out of place"));
        }
    }
    if combo_begin.len() != combos_count + 1
        || *combo_begin.last().unwrap() as usize != combo_taps.len()
        || combo_taps.len() != tot_combo_backs
        || combo_begin.windows(2).any(|w| w[0] > w[1])
    {
        return err("combo arrays disagree");
    }

    Ok(TapSet {
        taps: Box::leak(taps.into_boxed_slice()),
        combo_taps: Box::leak(combo_taps.into_boxed_slice()),
        combo_begin: Box::leak(combo_begin.into_boxed_slice()),
        group_begin: Box::leak(group_begin.into_boxed_slice()),
        combos_count,
        reg_count,
        tot_combo_backs,
        group_names: Box::leak(group_names.into_boxed_slice()),
    })
}

/// What the calculator reads from `taps` (`soundness::parameters`) and from the circuit's
/// `constraints`, and the check that the registers number accum + code + data.
pub fn circuit(
    name: &'static str,
    taps: &TapSet,
    constraints: &Constraints,
) -> Result<Circuit, ParseError> {
    let c = Circuit {
        name,
        w_accum: taps.group_size(REGISTER_GROUP_ACCUM),
        w_code: taps.group_size(REGISTER_GROUP_CODE),
        w_data: taps.group_size(REGISTER_GROUP_DATA),
        biggest_combo: taps
            .combos()
            .map(|c| c.size())
            .max()
            .ok_or_else(|| ParseError("no combos".into()))?,
        mix_degree: constraints.mix_degree,
        max_degree: constraints.max_degree,
    };
    if c.n_trace_polys() != taps.reg_count {
        return err(format!(
            "{name}: groups sum to {} registers, reg_count {}",
            c.n_trace_polys(),
            taps.reg_count
        ));
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI: &str = r#"
// header
use risc0_zkp::taps::{TapData, TapSet};

#[allow(missing_docs)]
pub const TAPSET: &TapSet = &TapSet::<'static> {
    taps: &[
        TapData { offset: 0, back: 0, group: 0, combo: 0, skip: 1, },
        TapData { offset: 0, back: 0, group: 1, combo: 1, skip: 2, },
        TapData { offset: 0, back: 1, group: 1, combo: 1, skip: 2, },
        TapData { offset: 1, back: 0, group: 2, combo: 0, skip: 1, },
    ],
    combo_taps: &[0, 0, 1],
    combo_begin: &[0, 1, 3],
    group_begin: &[0, 1, 3, 4],
    combos_count: 2,
    reg_count: 4,
    tot_combo_backs: 3,
    // TODO: Generate these instead of hardcoding:
    group_names: &["accum", "code", "data"],
};
"#;

    const MINI_CONSTRAINTS: Constraints = Constraints {
        steps: 4,
        constraints: 1,
        mix_powers: 1,
        mix_degree: 0,
        max_degree: 1,
        accum_constraints: 0,
        accum_degree: 0,
        accum_degree_sum: 0,
    };

    #[test]
    fn parses_a_small_tap_file() {
        let t = parse(MINI).unwrap();
        assert_eq!(t.taps.len(), 4);
        assert_eq!(
            (t.taps[2].offset, t.taps[2].back, t.taps[2].skip),
            (0, 1, 2)
        );
        let c = circuit("mini", &t, &MINI_CONSTRAINTS).unwrap();
        assert_eq!(
            (c.w_accum, c.w_code, c.w_data, c.biggest_combo),
            (1, 1, 2, 2)
        );
    }

    #[test]
    fn rejects_inconsistent_files() {
        assert!(
            parse(&MINI.replace("group_begin: &[0, 1, 3, 4]", "group_begin: &[0, 1, 4, 3]"))
                .is_err()
        );
        assert!(parse(&MINI.replace("tot_combo_backs: 3", "tot_combo_backs: 4")).is_err());
        assert!(parse(&MINI.replace("\"data\"", "\"other\"")).is_err());
        let t = parse(&MINI.replace("reg_count: 4", "reg_count: 5")).unwrap();
        assert!(circuit("mini", &t, &MINI_CONSTRAINTS).is_err());
    }
}
