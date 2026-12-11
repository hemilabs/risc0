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
//! seals with a deliberately invalid proof of work, and a verifier with one PoW check ablated.
//! Both are thread-local and scoped to a closure.

use std::cell::Cell;

thread_local! {
    static ACCEPT_INVALID_NONCES: Cell<bool> = const { Cell::new(false) };
    static ABLATED_POW_SITE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Run `f` with this thread's prover writing a grinder's nonce even when its proof of work
/// fails the check (both words must still be below P), so the seal carries an invalid nonce and
/// a transcript consistent with it (the `I-POW-*` injected seals).
pub fn with_invalid_nonces_accepted<R>(f: impl FnOnce() -> R) -> R {
    let prev = ACCEPT_INVALID_NONCES.with(|c| c.replace(true));
    let out = f();
    ACCEPT_INVALID_NONCES.with(|c| c.set(prev));
    out
}

/// Run `f` with this thread's verifier skipping the bit check of the proof of work at `site`
/// (`"A"`, `"B"` or `"query"`); it still reads the nonce and mixes its hash (an ablated
/// verifier).
pub fn with_pow_check_ablated<R>(site: &'static str, f: impl FnOnce() -> R) -> R {
    let prev = ABLATED_POW_SITE.with(|c| c.replace(Some(site)));
    let out = f();
    ABLATED_POW_SITE.with(|c| c.set(prev));
    out
}

pub(crate) fn invalid_nonces_accepted() -> bool {
    ACCEPT_INVALID_NONCES.with(|c| c.get())
}

pub(crate) fn pow_check_ablated(site: &str) -> bool {
    ABLATED_POW_SITE.with(|c| c.get() == Some(site))
}
