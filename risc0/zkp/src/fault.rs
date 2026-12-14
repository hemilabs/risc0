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

//! Fault-injection hooks for tests (feature `fault-injection`, off in every release build):
//! the injected seals of App. F.3 ([with_injection]: one committed object replaced by another
//! low-degree one before its commitment, or a proof-of-work nonce that is valid only for one bit
//! less or only before the site's preceding absorb, everything else honest), seals with a
//! deliberately invalid proof of work, and a verifier with PoW checks ablated. All are
//! thread-local and scoped to a closure: each scope restores the previous state when the closure
//! returns or unwinds, so a caught panic leaves no hook on.

use std::{cell::Cell, thread::LocalKey, vec::Vec};

use risc0_core::field::{baby_bear::P, Elem};

use crate::{
    core::hash::keccak::{keccak256, pow_valid},
    prove::pow::{grind_cpu, PowGrinder},
};

/// An injected fault of App. F.3, for [with_injection].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Injection {
    /// `I-ALI`: a random polynomial of degree below the trace length added to the check
    /// polynomial's first column before the check group is committed. Openings, DEEP and FRI
    /// stay consistent with it; only `check == result` fails.
    Ali,
    /// `I-DEEP`: a random nonzero polynomial of degree below the FRI polynomial's added to FRI
    /// round 0's polynomial before its commitment (later rounds fold it honestly), so the DEEP
    /// value fails against the round-0 leaf at every query.
    Deep,
    /// `I-FOLD-1`, `I-FOLD-2`: round `r`'s polynomial (r ≥ 1; under k1 round 2 is the arity-8
    /// round) perturbed the same way before its commitment, so round `r − 1`'s fold fails
    /// against round `r`'s leaf at every query.
    Fold(usize),
    /// `I-FINAL`: the final polynomial's coefficients perturbed before their commitment, so the
    /// last fold fails against the final polynomial at every query.
    Final,
    /// `I-POW-Z`, `I-POW-B`, `I-POW-R`: at site `"A"`, `"B"` or `"query"`, the first nonce from
    /// the site's start that is valid for one bit less than the site requires but not for its
    /// bits (the query search goes to the prover's grinder, asked for one bit less).
    WeakPow(&'static str),
    /// `I-POW-ORD-Z`, `I-POW-ORD-B`, `I-POW-ORD-R`: at the site, the first nonce valid for the
    /// transcript state before the site's preceding absorb (the check root, `hash_u`, the final
    /// coefficients' digest) and not for the state after it; the hash for the state after it is
    /// mixed in, as the verifier does.
    PowOrder(&'static str),
}

thread_local! {
    static ACCEPT_INVALID_NONCES: Cell<bool> = const { Cell::new(false) };
    static ABLATED_POW_SITES: Cell<[bool; 3]> = const { Cell::new([false; 3]) };
    static INJECTION: Cell<Option<(Injection, [u8; 32])>> = const { Cell::new(None) };
}

/// Sets a thread-local hook for the life of the guard and restores its previous value on drop,
/// also when the closure it guards unwinds.
struct Scoped<T: Copy + 'static> {
    key: &'static LocalKey<Cell<T>>,
    prev: T,
}

impl<T: Copy + 'static> Scoped<T> {
    fn set(key: &'static LocalKey<Cell<T>>, value: T) -> Self {
        Self {
            key,
            prev: key.with(|c| c.replace(value)),
        }
    }
}

impl<T: Copy + 'static> Drop for Scoped<T> {
    fn drop(&mut self) {
        self.key.with(|c| c.set(self.prev));
    }
}

/// Run `f` with this thread's prover injecting `injection`; `seed` fixes its random polynomial
/// (checked in beside the noise seed and the query nonce, App. F.1).
pub fn with_injection<R>(injection: Injection, seed: [u8; 32], f: impl FnOnce() -> R) -> R {
    let _scope = Scoped::set(&INJECTION, Some((injection, seed)));
    f()
}

/// The injection in force on this thread, if any.
pub fn injection() -> Option<Injection> {
    INJECTION.with(|c| c.get()).map(|(i, _)| i)
}

/// Run `f` with this thread's prover writing a grinder's nonce even when its proof of work
/// fails the check (both words must still be below P), so the seal carries an invalid nonce and
/// a transcript consistent with it (the `I-POW-*` injected seals).
pub fn with_invalid_nonces_accepted<R>(f: impl FnOnce() -> R) -> R {
    let _scope = Scoped::set(&ACCEPT_INVALID_NONCES, true);
    f()
}

/// Run `f` with this thread's verifier skipping the bit check of the proof of work at `site`
/// (`"A"`, `"B"` or `"query"`); it still reads the nonce and mixes its hash (an ablated
/// verifier).
pub fn with_pow_check_ablated<R>(site: &'static str, f: impl FnOnce() -> R) -> R {
    with_pow_checks_ablated(&[site], f)
}

/// [with_pow_check_ablated] for several sites at once.
pub fn with_pow_checks_ablated<R>(sites: &[&'static str], f: impl FnOnce() -> R) -> R {
    let mut set = [false; 3];
    for site in sites {
        set[site_index(site)] = true;
    }
    let _scope = Scoped::set(&ABLATED_POW_SITES, set);
    f()
}

fn site_index(site: &str) -> usize {
    match site {
        "A" => 0,
        "B" => 1,
        "query" => 2,
        _ => panic!("unknown proof-of-work site {site}"),
    }
}

pub(crate) fn invalid_nonces_accepted() -> bool {
    ACCEPT_INVALID_NONCES.with(|c| c.get())
}

pub(crate) fn pow_check_ablated(site: &str) -> bool {
    ABLATED_POW_SITES.with(|c| c.get()[site_index(site)])
}

/// The random polynomial of an injection: `n` field elements from the seed, never all zero.
fn noise<E: Elem>(seed: &[u8; 32], label: &str, n: usize) -> Vec<E> {
    let mut out = Vec::with_capacity(n);
    let mut nonzero = false;
    for i in 0..n as u64 {
        let mut m = Vec::with_capacity(32 + label.len() + 8);
        m.extend_from_slice(seed);
        m.extend_from_slice(label.as_bytes());
        m.extend_from_slice(&i.to_be_bytes());
        let h = keccak256(&m);
        let v = u64::from_be_bytes(h[..8].try_into().unwrap()) % P as u64;
        nonzero |= v != 0;
        out.push(E::from_u64(v));
    }
    if !nonzero {
        out[0] = E::from_u64(1);
    }
    out
}

/// Add the injection's random values to `values` (column-major coefficients, so every column
/// stays below its degree) when `which` is the injection in force; returns whether it did.
pub(crate) fn perturb<E: Elem>(which: Injection, values: &mut [E]) -> bool {
    let Some((injection, seed)) = INJECTION.with(|c| c.get()) else {
        return false;
    };
    if injection != which {
        return false;
    }
    let label = std::format!("{which:?}");
    let noise = noise::<E>(&seed, &label, values.len());
    for (v, d) in values.iter_mut().zip(noise) {
        *v += d;
    }
    tracing::warn!("fault injection {label}: {} values perturbed", values.len());
    true
}

/// The nonce an injection puts at PoW site `site` (state `state`; `before` the state before
/// the site's preceding absorb), if one is in force there.
pub(crate) fn injected_nonce(
    site: &'static str,
    state: &[u8; 32],
    before: Option<[u8; 32]>,
    bits: u32,
    grinder: Option<&dyn PowGrinder>,
    start: u64,
) -> Option<u64> {
    let (injection, _) = INJECTION.with(|c| c.get())?;
    // The grinder's nonce (re-checked), else the CPU grinder's; a later search that returns the
    // same nonce again (a replaying grinder) goes to the CPU grinder.
    let search = |s: &[u8; 32], b: u32, from: u64, last: Option<u64>| match grinder
        .and_then(|g| g.grind(s, b, from))
    {
        Some(n) if pow_valid(s, b, n) && Some(n) != last => n,
        _ => grind_cpu(s, b, from),
    };
    // The first nonce valid for `b` bits at `s` but not for `bits` at the site's state.
    let first = |s: &[u8; 32], b: u32| {
        let mut n = search(s, b, start, None);
        while pow_valid(state, bits, n) {
            n = search(s, b, n + 1, Some(n));
        }
        n
    };
    let nonce = match injection {
        Injection::WeakPow(at) if at == site => {
            assert!(bits > 0, "no proof of work at site {site}");
            first(state, bits - 1)
        }
        Injection::PowOrder(at) if at == site => {
            first(&before.expect("no absorb before the proof of work"), bits)
        }
        _ => return None,
    };
    tracing::warn!("fault injection {injection:?}: nonce {nonce} at site {site}");
    Some(nonce)
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use super::*;

    /// Each scope restores the previous state when its closure unwinds: a panic caught outside
    /// the scope leaves no hook on (and nested scopes unwind to the outer one's state).
    #[test]
    fn scopes_restore_on_unwind() {
        let off = || {
            !pow_check_ablated("A")
                && !pow_check_ablated("B")
                && !pow_check_ablated("query")
                && !invalid_nonces_accepted()
                && injection().is_none()
        };
        assert!(off());
        let caught = catch_unwind(AssertUnwindSafe(|| {
            with_pow_checks_ablated(&["A", "B", "query"], || {
                with_invalid_nonces_accepted(|| {
                    with_injection(Injection::Ali, [7; 32], || {
                        assert!(pow_check_ablated("query"));
                        assert!(invalid_nonces_accepted());
                        assert_eq!(injection(), Some(Injection::Ali));
                        panic!("inside every scope");
                    })
                })
            })
        }));
        assert!(caught.is_err());
        assert!(off(), "a hook outlived its scope's unwinding");

        with_pow_check_ablated("A", || {
            let inner =
                catch_unwind(|| with_pow_check_ablated("query", || -> () { panic!("inner") }));
            assert!(inner.is_err());
            assert!(pow_check_ablated("A") && !pow_check_ablated("query"));
        });
        assert!(off());
    }
}
