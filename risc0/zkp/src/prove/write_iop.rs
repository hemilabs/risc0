// Copyright 2024 RISC Zero, Inc.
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

use alloc::vec::Vec;

use risc0_core::field::{Elem, Field};

use crate::{
    core::{
        digest::Digest,
        hash::{keccak, Rng, RngFactory},
    },
    prove::pow::{grind_cpu, PowGrinder},
};

pub struct WriteIOP<F: Field> {
    pub proof: Vec<u32>,
    // `+ Send` so WriteIOP is Send — required for the finalize-overlap path
    // that moves DeferredFinalize<H> into a worker thread.
    pub rng: Box<dyn Rng<F> + Send>,
    /// The transcript state before the last commit (the `I-POW-ORD-*` injections).
    #[cfg(feature = "fault-injection")]
    before_commit: Option<[u8; 32]>,
}

impl<F: Field> WriteIOP<F> {
    /// Create a new empty proof
    pub fn new(rng: &dyn RngFactory<F>) -> Self {
        Self {
            proof: Vec::new(),
            rng: rng.new_rng(),
            #[cfg(feature = "fault-injection")]
            before_commit: None,
        }
    }

    /// Called by the prover to write some data.
    ///
    /// This data is not cryptographically verifiable on its own,
    /// but is typically committed by a later hash which includes it.
    pub fn write_u32_slice(&mut self, slice: &[u32]) {
        self.proof.extend_from_slice(slice);
    }

    /// Write some field elements to this IOP.
    pub fn write_field_elem_slice<T: Elem>(&mut self, slice: &[T]) {
        self.proof.extend(Elem::as_u32_slice(slice))
    }

    /// Write some plain old data to this IOP.
    pub fn write_pod_slice<T: bytemuck::Pod>(&mut self, slice: &[T]) {
        self.proof.extend(bytemuck::cast_slice(slice))
    }

    /// Called by the prover to commit to some hash (usually data written
    /// earlier or a Merkle root).
    pub fn commit(&mut self, message: &Digest) {
        #[cfg(feature = "fault-injection")]
        {
            self.before_commit = self.rng.pow_state();
        }
        self.rng.mix(message);
    }

    /// A proof of work of `bits` bits (none if 0) at site `site` (`"A"`, `"B"` or `"query"`):
    /// search a nonce for the transcript state from `start` with `grinder` (re-checked; the CPU
    /// grinder [grind_cpu], from the same start, when it is `None`, returns nothing or returns
    /// an invalid nonce), write it as the words `[hi, lo]` and mix its hash in. Needs a suite
    /// with a PoW state (`"keccak-256"`). Returns the nonce.
    pub fn pow(
        &mut self,
        bits: u32,
        site: &'static str,
        grinder: Option<&dyn PowGrinder>,
        start: u64,
    ) -> u64 {
        if bits == 0 {
            return 0;
        }
        let state = self
            .rng
            .pow_state()
            .expect("a proof of work needs a hash suite with a PoW state (keccak-256)");
        #[cfg(feature = "fault-injection")]
        if let Some(nonce) =
            crate::fault::injected_nonce(site, &state, self.before_commit, bits, grinder, start)
        {
            self.write_u32_slice(&keccak::nonce_words(nonce).unwrap());
            self.rng.mix(&Digest::from(keccak::pow_hash(&state, nonce)));
            return nonce;
        }
        #[cfg(not(feature = "fault-injection"))]
        let _ = site;
        #[cfg(feature = "fault-injection")]
        let accept_invalid = crate::fault::invalid_nonces_accepted();
        #[cfg(not(feature = "fault-injection"))]
        let accept_invalid = false;
        let nonce = match grinder.map(|g| g.grind(&state, bits, start)) {
            Some(Some(n)) if keccak::pow_valid(&state, bits, n) => n,
            Some(Some(n)) if accept_invalid && keccak::nonce_words(n).is_some() => n,
            Some(Some(n)) => {
                tracing::warn!("PoW grinder returned an invalid nonce {n}; grinding on the CPU");
                grind_cpu(&state, bits, start)
            }
            Some(None) | None => grind_cpu(&state, bits, start),
        };
        self.write_u32_slice(&keccak::nonce_words(nonce).unwrap());
        self.rng.mix(&Digest::from(keccak::pow_hash(&state, nonce)));
        nonce
    }

    /// Get a cryptographically uniform u32
    pub fn random_bits(&mut self, bits: usize) -> u32 {
        self.rng.random_bits(bits)
    }

    /// Get a cryptographically uniform field element
    pub fn random_elem(&mut self) -> F::Elem {
        self.rng.random_elem()
    }

    /// Get a cryptographically uniform extension field element
    pub fn random_ext_elem(&mut self) -> F::ExtElem {
        self.rng.random_ext_elem()
    }
}
