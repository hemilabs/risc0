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

//! The verifier's trace (feature `trace`, a test hook off in every release build): every
//! transcript value the verifier reads, draws or computes, in order, and the site of the first
//! check that failed, so another verifier (a model, the Solidity one) can be compared with this
//! one value by value, not only by verdict.
//!
//! [with_trace] records the verifications its closure runs on this thread. The text form
//! ([Trace::to_text]) is one `key value` line per value, then `site <site>` for a rejection or
//! `verdict accept`:
//!
//! - field elements as canonical decimals, a list of them joined by `,`; extension elements as
//!   their 4 sub-elements joined by `,`, a list of them joined by `;`;
//! - digests and transcript states as the lowercase hex of their 32 bytes;
//! - nonces as `hi,lo`.
//!
//! Keys, in transcript order: `out`, `po2`, `root.code`, `root.data`, `mix`, `root.accum`,
//! `poly_mix`, `root.check`, `pow.A.{state,nonce,hash}`, `z`, `hash_u`, `pow.B.*`, `result`,
//! `check`, `deep_mix`, `combo_u`, `fri.R.root` and `fri.R.mix` per FRI round, `hash_final`,
//! `final`, `pow.query.*`, then per query `q.Q.pos`, `q.Q.deep` (the DEEP value), `q.Q.goal.R`
//! (the goal after round R's fold) and `q.Q.final` (the final polynomial at the query's point);
//! the zkVM's statement adds `claim_digest`.
//!
//! Sites: `params` (the verifier's parameters: not their info string's, or, in the zkVM's
//! receipt check, missing or not the receipt's), `suite` (a hash suite the parameters do not
//! pair with, or one the context lacks), `format` (an empty, short or long seal, a field word
//! ≥ P, a nonce word ≥ P, po2 too large), `merkle(tree,q)` (tree `accum`, `code`, `data`,
//! `check`, `fri0`, `fri1`, `fri2`), `control_id`, `ali` (`check != result`), `pow(A)`, `pow(B)`,
//! `pow(query)`, `deep(q)` (the DEEP value against the round-0 leaf), `fold(r,q)` (round r − 1's
//! fold against round r's leaf), `final(q)` (the last fold against the final polynomial) and, in
//! the zkVM's receipt check, `statement(root)`, `statement(half)` and `statement(claim)`. The
//! first failing check is the site; checks are named where they fail, so a read error inside an
//! opening is `format`. The zkVM's receipt-level sites go through
//! [super::trace_fail_site], so this crate's `trace` feature alone names them, whatever the
//! zkVM's own features.

use alloc::{
    format,
    string::{String, ToString},
    vec::Vec,
};
use core::cell::RefCell;

use risc0_core::field::{Elem, ExtElem};

use crate::core::digest::Digest;

extern crate std;

/// One recorded verification (or several, if the closure ran several).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    /// `(key, value)` in the order the verifier produced them.
    pub values: Vec<(String, String)>,
    /// The site of the first check that failed, if one did.
    pub site: Option<String>,
}

/// The first line of [Trace::to_text].
pub const TEXT_HEADER: &str = "# risc0-zkp verify trace v1";

impl Trace {
    /// The first value recorded under `key`.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.values
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// The text form (module docs).
    pub fn to_text(&self) -> String {
        let mut s = String::from(TEXT_HEADER);
        s.push('\n');
        for (k, v) in &self.values {
            s.push_str(k);
            s.push(' ');
            s.push_str(v);
            s.push('\n');
        }
        match &self.site {
            Some(site) => {
                s.push_str("site ");
                s.push_str(site);
            }
            None => s.push_str("verdict accept"),
        }
        s.push('\n');
        s
    }

    /// Parses [Self::to_text]'s form.
    pub fn from_text(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        if lines.next()? != TEXT_HEADER {
            return None;
        }
        let mut t = Trace::default();
        for line in lines {
            let (k, v) = line.split_once(' ')?;
            match k {
                "site" => t.site = Some(v.to_string()),
                "verdict" if v == "accept" => {}
                _ => t.values.push((k.to_string(), v.to_string())),
            }
        }
        Some(t)
    }
}

struct State {
    trace: Trace,
    query: Option<usize>,
}

std::thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// Run `f` recording every verification it runs on this thread; returns its result and the
/// trace. Nested calls record into the innermost. The previous state comes back when `f`
/// returns or unwinds (a caught panic leaves no trace recording).
pub fn with_trace<R>(f: impl FnOnce() -> R) -> (R, Trace) {
    /// Puts the previous state back on drop, unless taken first.
    struct Restore(Option<Option<State>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(prev) = self.0.take() {
                STATE.with(|s| s.replace(prev));
            }
        }
    }
    let mut restore = Restore(Some(STATE.with(|s| {
        s.replace(Some(State {
            trace: Trace::default(),
            query: None,
        }))
    })));
    let out = f();
    let prev = restore.0.take().unwrap();
    let state = STATE.with(|s| s.replace(prev)).unwrap();
    (out, state.trace)
}

/// Whether a trace is being recorded on this thread.
pub fn active() -> bool {
    STATE.with(|s| s.borrow().is_some())
}

/// Record `value` under `key` (when a trace is being recorded).
pub fn value(key: impl Into<String>, value: impl Into<String>) {
    STATE.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            st.trace.values.push((key.into(), value.into()));
        }
    })
}

/// Name the failing check: the first call in a verification wins (when a trace is being
/// recorded).
pub fn fail(site: impl FnOnce() -> String) {
    let open = STATE.with(|s| matches!(s.borrow().as_ref(), Some(st) if st.trace.site.is_none()));
    if open {
        // The site may read the state ([query]): name it before borrowing it mutably.
        let site = site();
        STATE.with(|s| s.borrow_mut().as_mut().unwrap().trace.site = Some(site));
    }
}

/// The query whose openings are being checked, for the sites that name one.
pub fn set_query(q: Option<usize>) {
    STATE.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            st.query = q;
        }
    })
}

/// The query [set_query] set (`?` outside the query phase).
pub fn query() -> String {
    STATE.with(|s| match s.borrow().as_ref().and_then(|st| st.query) {
        Some(q) => q.to_string(),
        None => "?".to_string(),
    })
}

/// 2⁻³² mod P: BabyBear elements hold `x·2³²` (Montgomery form).
const MONT_INV: u64 = 943_718_400;
const P: u64 = risc0_core::field::baby_bear::P as u64;

/// A BabyBear element as its canonical value (decimal). Every field this verifier runs on is
/// BabyBear, whose elements are one Montgomery word.
pub fn elem<E: Elem>(e: &E) -> String {
    let words = e.to_u32_words();
    debug_assert_eq!(words.len(), 1);
    (words[0] as u64 * MONT_INV % P).to_string()
}

/// Elements joined by `,`.
pub fn elems<E: Elem>(es: &[E]) -> String {
    es.iter().map(elem).collect::<Vec<_>>().join(",")
}

/// An extension element as its sub-elements joined by `,`.
pub fn ext<X: ExtElem>(x: &X) -> String {
    elems(x.subelems())
}

/// Extension elements joined by `;`.
pub fn exts<X: ExtElem>(xs: &[X]) -> String {
    xs.iter().map(ext).collect::<Vec<_>>().join(";")
}

/// A digest as the hex of its bytes.
pub fn digest(d: &Digest) -> String {
    hex::encode(d.as_bytes())
}

/// 32 bytes as hex.
pub fn bytes32(b: &[u8; 32]) -> String {
    hex::encode(b)
}

/// A nonce as `hi,lo`.
pub fn nonce(hi: u32, lo: u32) -> String {
    format!("{hi},{lo}")
}

#[cfg(test)]
mod tests {
    use risc0_core::field::baby_bear::{BabyBearElem, BabyBearExtElem};

    use super::*;

    #[test]
    fn canonical_values_and_text_round_trip() {
        assert_eq!(MONT_INV * (1u64 << 32) % P, 1);
        let e = BabyBearElem::new(1_234_567);
        assert_eq!(elem(&e), "1234567");
        let x = BabyBearExtElem::new(
            BabyBearElem::new(1),
            BabyBearElem::new(2),
            BabyBearElem::new(3),
            BabyBearElem::new(P as u32 - 1),
        );
        assert_eq!(ext(&x), "1,2,3,2013265920");
        let (_, t) = with_trace(|| {
            value("z", ext(&x));
            set_query(Some(3));
            fail(|| alloc::format!("deep({})", query()));
            fail(|| "pow(A)".to_string());
        });
        assert_eq!(t.site.as_deref(), Some("deep(3)"));
        assert_eq!(Trace::from_text(&t.to_text()), Some(t.clone()));
        assert!(!active());
        value("ignored", "x");
    }

    /// A panic caught outside [with_trace] leaves no recording on, and one caught inside a
    /// nested scope returns to the outer recording.
    #[test]
    fn with_trace_restores_on_unwind() {
        assert!(!active());
        let caught = std::panic::catch_unwind(|| with_trace(|| -> () { panic!("inside") }));
        assert!(caught.is_err());
        assert!(!active(), "a trace recording outlived its scope");
        let (_, outer) = with_trace(|| {
            value("outer", "1");
            let inner = std::panic::catch_unwind(|| {
                with_trace(|| -> () {
                    value("inner", "2");
                    panic!("inner")
                })
            });
            assert!(inner.is_err());
            value("after", "3");
        });
        assert_eq!(
            outer.values,
            [("outer", "1"), ("after", "3")]
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .to_vec()
        );
        assert!(!active());
    }
}
