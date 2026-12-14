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

//! Cryptographic algorithms for verifying a ZK proof of compute

// Trace hooks (feature `trace`, [trace]): without the feature they expand to nothing.
#[cfg(feature = "trace")]
macro_rules! trace_value {
    ($key:expr, $val:expr) => {
        if $crate::verify::trace::active() {
            $crate::verify::trace::value($key, $val)
        }
    };
}
#[cfg(not(feature = "trace"))]
macro_rules! trace_value {
    ($key:expr, $val:expr) => {
        ()
    };
}
#[cfg(feature = "trace")]
macro_rules! trace_fail {
    ($site:expr) => {
        $crate::verify::trace::fail(|| $site)
    };
}
#[cfg(not(feature = "trace"))]
macro_rules! trace_fail {
    ($site:expr) => {
        ()
    };
}

/// Names `site` as the failing check in the verifier's trace ([trace], feature `trace` of this
/// crate) when one is being recorded; a no-op without the feature. For checks above this crate
/// (the zkVM's receipt checks: `params`, `suite`, `statement(...)`), so they are named whenever
/// this crate's `trace` is on, whatever the caller's own features.
pub fn trace_fail_site(site: &'static str) {
    let _ = site;
    trace_fail!(site.into());
}

/// Records the value `value()` under `key` in the verifier's trace when one is being recorded
/// ([trace_fail_site]'s companion; `value` runs only then).
pub fn trace_value_with(key: &'static str, value: impl FnOnce() -> alloc::string::String) {
    let _ = (key, &value);
    trace_value!(key, value());
}

mod fri;
mod merkle;
mod read_iop;
#[cfg(feature = "trace")]
pub mod trace;

use alloc::{vec, vec::Vec};
use core::{
    cell::{RefCell, RefMut},
    fmt,
    iter::zip,
    ops::DerefMut,
};

pub(crate) use merkle::MerkleTreeVerifier;
pub use read_iop::ReadIOP;
use risc0_core::field::{Elem, ExtElem, Field, RootsOfUnity};

use crate::{
    adapter::{
        CircuitCoreDef, ProtocolInfo, REGISTER_GROUP_ACCUM, REGISTER_GROUP_CODE,
        REGISTER_GROUP_DATA,
    },
    core::{digest::Digest, hash::HashSuite, log2_ceil},
    params::{ParamsError, StarkParams},
    taps::TapSet,
    QUOTIENT_SPLIT,
};

// If true, enable tracing of verifier internals.
const VERIFY_TRACE_ENABLED: bool = false;

macro_rules! trace_if_enabled {
    ($($args:tt)*) => {
        if VERIFY_TRACE_ENABLED {
            #[cfg(not(target_os = "zkvm"))]
            tracing::debug!($($args)*);
        }
    }
}

#[derive(PartialEq)]
#[non_exhaustive]
pub enum VerificationError {
    ReceiptFormatError,
    ControlVerificationError {
        control_id: Digest,
    },
    ImageVerificationError,
    MerkleQueryOutOfRange {
        idx: usize,
        rows: usize,
    },
    InvalidProof,
    JournalDigestMismatch,
    ClaimDigestMismatch {
        expected: Digest,
        received: Digest,
    },
    UnexpectedExitCode,
    InvalidHashSuite,
    VerifierParametersMissing,
    VerifierParametersMismatch {
        expected: Digest,
        received: Digest,
    },
    ProofSystemInfoMismatch {
        expected: ProtocolInfo,
        received: ProtocolInfo,
    },
    CircuitInfoMismatch {
        expected: ProtocolInfo,
        received: ProtocolInfo,
    },
    UnresolvedAssumption {
        digest: Digest,
    },
    /// A proof-of-work nonce whose hash lacks the required leading zero bits (site `"A"`, `"B"`
    /// or `"query"`).
    InvalidProofOfWork {
        site: &'static str,
    },
}

impl fmt::Debug for VerificationError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Display::fmt(&self, f)
    }
}

impl fmt::Display for VerificationError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            VerificationError::ReceiptFormatError => write!(f, "invalid receipt format"),
            VerificationError::ControlVerificationError { control_id } => {
                write!(f, "control_id mismatch: {control_id}")
            }
            VerificationError::ImageVerificationError => write!(f, "image_id mismatch"),
            VerificationError::MerkleQueryOutOfRange { idx, rows } => write!(
                f,
                "requested Merkle validation on row {idx}, but only {rows} rows exist",
            ),
            VerificationError::InvalidProof => write!(f, "verification indicates proof is invalid"),
            VerificationError::JournalDigestMismatch => {
                write!(f, "journal digest mismatch detected")
            }
            VerificationError::ClaimDigestMismatch { expected, received } => {
                write!(f, "claim digest does not match the expected digest {received}; expected {expected}")
            }
            VerificationError::UnexpectedExitCode => write!(f, "unexpected exit_code"),
            VerificationError::InvalidHashSuite => write!(f, "invalid hash suite"),
            VerificationError::VerifierParametersMissing => {
                write!(f, "verifier parameters were not found in verifier context for the given receipt type")
            }
            VerificationError::VerifierParametersMismatch { expected, received } => {
                write!(f, "receipt was produced for a version of the verifier with parameters digest {received}; expected {expected}")
            }
            VerificationError::ProofSystemInfoMismatch { expected, received } => {
                write!(f, "receipt was produced for a version of the verifier with proof system info {received}; expected {expected}")
            }
            VerificationError::CircuitInfoMismatch { expected, received } => {
                write!(f, "receipt was produced for a version of the verifier with circuit info {received}; expected {expected}")
            }
            VerificationError::UnresolvedAssumption { digest } => {
                write!(f, "receipt contains an unresolved assumption: {digest}")
            }
            VerificationError::InvalidProofOfWork { site } => {
                write!(f, "proof of work at site {site} is invalid")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for VerificationError {}

trait VerifyParams<F: Field> {
    const CHECK_SIZE: usize = QUOTIENT_SPLIT * F::ExtElem::EXT_SIZE;
}

#[stability::unstable]
pub struct Verifier<'a, F>
where
    F: Field,
{
    taps: &'a TapSet<'a>,
    suite: &'a HashSuite<F>,
    params: StarkParams,
    iop: RefCell<ReadIOP<'a, F>>,
    po2: usize,
    tot_cycles: usize,
    // Merkle tree verifiers, indexed by register group id
    merkle_verifiers: Vec<Option<MerkleTreeVerifier<'a>>>,
}

impl<F: Field> VerifyParams<F> for Verifier<'_, F> {}

impl<'a, F: Field> Verifier<'a, F> {
    /// Start a new verification session of the default protocol ([StarkParams::V1]).
    #[stability::unstable]
    pub fn new(taps: &'a TapSet<'a>, suite: &'a HashSuite<F>, seal: &'a [u32]) -> Self {
        Self::new_with_params(taps, suite, seal, StarkParams::V1)
    }

    /// Start a new verification session of the protocol `params`, which the caller takes from
    /// its trusted context (never from the seal).
    ///
    /// # Panics
    ///
    /// When `params` fail [StarkParams::check_suite] with `suite` (other values than their info
    /// string's, or a suite they do not pair with); [verify_with_params] returns an error
    /// instead.
    #[stability::unstable]
    pub fn new_with_params(
        taps: &'a TapSet<'a>,
        suite: &'a HashSuite<F>,
        seal: &'a [u32],
        params: StarkParams,
    ) -> Self {
        trace_if_enabled!("Starting verify");
        if let Err(e) = params.check_suite(suite) {
            panic!(
                "STARK parameters {} with the {} suite: {e}",
                params.info, suite.name
            );
        }
        Self {
            taps,
            suite,
            params,
            po2: 0,
            tot_cycles: 0,
            iop: RefCell::new(ReadIOP::new(seal, suite.rng.as_ref())),
            merkle_verifiers: core::iter::repeat_with(|| None)
                .take(taps.num_groups())
                .collect(),
        }
    }

    #[stability::unstable]
    pub fn iop(&self) -> RefMut<'_, ReadIOP<'a, F>> {
        self.iop.borrow_mut()
    }

    #[stability::unstable]
    pub fn commit_circuit_info(&mut self, circuit_info: &ProtocolInfo) {
        trace_if_enabled!(
            "Verifying protocol={} circuit {circuit_info}",
            self.params.info
        );
        // At the start of the protocol, seed the Fiat-Shamir transcript with context information
        // about the proof system and circuit.
        let hashfn = self.suite.hashfn.as_ref();
        self.iop()
            .commit(&hashfn.hash_elem_slice(&self.params.info.encode()));
        self.iop()
            .commit(&hashfn.hash_elem_slice(&circuit_info.encode()));
    }

    /// Read in the next merkle group in the seal.  `reg_group_id` should be the group ID
    /// as specified in the taps.
    #[stability::unstable]
    pub fn verify_group(&mut self, reg_group_id: usize) -> Result<&Digest, VerificationError> {
        // NOTE: reg_group_id is from a set of constants associated with a circuit and protocol.
        // It is not controlled by the prover.
        if self.merkle_verifiers[reg_group_id].is_some() {
            tracing::debug!(
                "Reg group id {reg_group_id} ({}) may only occur once",
                self.taps.group_name(reg_group_id)
            );
            return Err(VerificationError::ReceiptFormatError);
        }
        let group_size = self.taps.group_size(reg_group_id);
        let domain = self.params.lde_inv_rate * self.tot_cycles;
        let hashfn = self.suite.hashfn.as_ref();

        let merkle = MerkleTreeVerifier::new(
            self.iop().deref_mut(),
            hashfn,
            domain,
            group_size,
            self.params.queries,
            group_tree_name(reg_group_id),
        )?;
        self.merkle_verifiers[reg_group_id] = Some(merkle);
        let root = self.merkle_verifiers[reg_group_id].as_ref().unwrap().root();
        trace_if_enabled!(
            "{} (group id={reg_group_id}) root: {root:?}",
            self.taps.group_name(reg_group_id)
        );
        Ok(root)
    }

    /// Reads `elems` field elements of randomness from the IOP
    #[stability::unstable]
    pub fn read_rng(&mut self, elems: usize) -> Vec<F::Elem> {
        let mix: Vec<F::Elem> = (0..elems).map(|_| self.iop().random_elem()).collect();
        trace_if_enabled!("Got mix values from IOP: {mix:?}");
        trace_value!("mix", trace::elems(&mix));
        mix
    }

    #[allow(clippy::too_many_arguments)]
    // Compute the FRI verify taps sum.
    fn fri_eval_taps(
        &self,
        combo_u: &[F::ExtElem],
        check_row: &[F::Elem],
        back_one: F::Elem,
        x: F::Elem,
        z: F::ExtElem,
        rows: &[&[F::Elem]],
        tap_mix_pows: &[F::ExtElem],
        check_mix_pows: &[F::ExtElem],
    ) -> F::ExtElem {
        let mut tot = vec![F::ExtElem::ZERO; self.taps.combos_size() + 1];
        let combo_count = self.taps.combos_size();
        let x = F::ExtElem::from_subfield(&x);

        for (reg, cur) in zip(self.taps.regs(), tap_mix_pows.iter()) {
            tot[reg.combo_id()] += *cur * rows[reg.group()][reg.offset()];
        }
        for (i, cur) in zip(0..Self::CHECK_SIZE, check_mix_pows.iter()) {
            tot[combo_count] += *cur * check_row[i];
        }
        let mut ret = F::ExtElem::ZERO;
        for i in 0..combo_count {
            let num = tot[i]
                - self.poly_eval(
                    &combo_u
                        [self.taps.combo_begin[i] as usize..self.taps.combo_begin[i + 1] as usize],
                    x,
                );
            let mut divisor = F::ExtElem::ONE;
            for back in self.taps.get_combo(i).slice() {
                divisor *= x - z * back_one.pow(*back as usize);
            }
            ret += num * divisor.inv();
        }
        let check_num = tot[combo_count] - combo_u[self.taps.tot_combo_backs];
        let check_div = x - z.pow(QUOTIENT_SPLIT);
        ret += check_num * check_div.inv();
        ret
    }

    /// Execute the IOP protocol to verify the validity polynomial
    /// such that all the constraints are satisfied.  This is
    /// currently only supported when called exactly once at the end
    /// of the verification.
    #[stability::unstable]
    pub fn verify_validity(
        &mut self,
        validity_fn: impl Fn(&F::ExtElem, &[F::ExtElem]) -> F::ExtElem,
    ) -> Result<(), VerificationError> {
        // Ensure that we were given verifiers for all tap groups
        for (reg_group_id, verifier) in self.merkle_verifiers.iter().enumerate() {
            if !verifier.is_some() {
                panic!(
                    "Missing merkle verifier for reg group {reg_group_id} ({})",
                    self.taps.group_name(reg_group_id)
                );
            }
        }

        // Get a pseudorandom value with which to mix the constraint polynomials.
        // See DEEP-ALI protocol from DEEP-FRI paper for details on constraint mixing.
        let poly_mix = self.iop().random_ext_elem();
        trace_if_enabled!("Poly mix: {poly_mix:?}");
        trace_value!("poly_mix", trace::ext(&poly_mix));

        let hashfn = self.suite.hashfn.as_ref();
        let domain = self.params.lde_inv_rate * self.tot_cycles;
        let check_merkle = MerkleTreeVerifier::new(
            self.iop().deref_mut(),
            hashfn,
            domain,
            Self::CHECK_SIZE,
            self.params.queries,
            "check",
        )?;
        trace_if_enabled!("Check merkle root: {}", check_merkle.root());

        // Proof-of-work site A: after the check root, before z (it divides only the DEEP term).
        self.iop().verify_pow(self.params.site_a_pow_bits, "A")?;

        // Get a pseudorandom DEEP query point
        // See DEEP-ALI protocol from DEEP-FRI paper for details on DEEP query.
        cfg_if::cfg_if! {
            if #[cfg(feature = "circuit_debug")] {
                let z_slice = self.iop().read_field_elem_slice(F::ExtElem::EXT_SIZE);
                let z = F::ExtElem::from_subelems(z_slice.iter().cloned());
            } else {
                let z = self.iop().random_ext_elem();
            }
        }

        // NOTE: There is one ROU for each po2. If not, this will panic.
        trace_if_enabled!("Z = {z:?}");
        trace_value!("z", trace::ext(&z));
        let back_one = F::Elem::ROU_REV[self.po2];

        // Read the U coeffs (the interpolations of the taps) + commit their hash.
        let num_taps = self.taps.tap_size();
        let coeff_u = self
            .iop()
            .read_field_elem_slice(num_taps + Self::CHECK_SIZE)?;
        let hash_u = hashfn.hash_ext_elem_slice(coeff_u);
        trace_value!("hash_u", trace::digest(&hash_u));
        self.iop().commit(&hash_u);

        // Proof-of-work site B: after the commit of the DEEP evaluations, before the DEEP
        // batching mix (it divides only the batching term).
        self.iop().verify_pow(self.params.site_b_pow_bits, "B")?;

        // Now, convert U polynomials from coefficient form to evaluation form
        let mut cur_pos = 0;
        let mut eval_u = Vec::with_capacity(num_taps);
        for reg in self.taps.regs() {
            for i in 0..reg.size() {
                let x = z * back_one.pow(reg.back(i));
                let fx = self.poly_eval(&coeff_u[cur_pos..(cur_pos + reg.size())], x);
                eval_u.push(fx);
            }
            cur_pos += reg.size();
        }
        assert_eq!(eval_u.len(), num_taps, "Miscalculated capacity for eval_us");

        // Compute the core constraint polynomial.
        // I.e. the set of all constraints mixed by poly_mix
        #[cfg(not(target_os = "zkvm"))]
        tracing::debug!("> compute_polynomial");

        let result = validity_fn(&poly_mix, &eval_u);
        trace_if_enabled!("Computed polynomial: {result:?}");

        // Now generate the check polynomial
        // TODO: This currently treats the extension degree as hardcoded at 4, with
        // the structure of the code and the value of `remap` (and how it is
        // accessed) only working in the extension degree = 4 case.
        // However, for generic fields the extension degree may be different
        // TODO: Therefore just using the to/from baby bear shims for now
        let mut check = F::ExtElem::default();
        let remap = [0, 2, 1, 3];
        let fp0 = F::Elem::ZERO;
        let fp1 = F::Elem::ONE;
        for (i, rmi) in remap.iter().enumerate() {
            check += coeff_u[num_taps + rmi]
                * z.pow(i)
                * F::ExtElem::from_subelems([fp1, fp0, fp0, fp0]);
            check += coeff_u[num_taps + rmi + 4]
                * z.pow(i)
                * F::ExtElem::from_subelems([fp0, fp1, fp0, fp0]);
            check += coeff_u[num_taps + rmi + 8]
                * z.pow(i)
                * F::ExtElem::from_subelems([fp0, fp0, fp1, fp0]);
            check += coeff_u[num_taps + rmi + 12]
                * z.pow(i)
                * F::ExtElem::from_subelems([fp0, fp0, fp0, fp1]);
        }
        let three = F::Elem::from_u64(3);
        check *= (F::ExtElem::from_subfield(&three) * z).pow(self.tot_cycles) - F::ExtElem::ONE;
        trace_if_enabled!("Check = {check:?}");
        trace_value!("result", trace::ext(&result));
        trace_value!("check", trace::ext(&check));
        if check != result {
            trace_fail!("ali".into());
            #[cfg(feature = "std")]
            {
                extern crate std;
                std::eprintln!("[VERIFY DIAG] check != result");
                std::eprintln!("[VERIFY DIAG] check  = {check:?}");
                std::eprintln!("[VERIFY DIAG] result = {result:?}");
            }
            return Err(VerificationError::InvalidProof);
        }

        // Set the mix value, pseudorandom value used for FRI batching
        let mix = self.iop().random_ext_elem();
        trace_if_enabled!("FRI mix = {mix:?}");
        trace_value!("deep_mix", trace::ext(&mix));

        // Fill in

        // Make the mixed U polynomials.
        // combo_u has one element for each column with the same set of taps.
        // These columns share a denominator in the DEEP-ALI equation.
        // We group these terms together to reduce the number of inverses we
        // need to compute.
        let mut combo_u: Vec<F::ExtElem> = vec![F::ExtElem::ZERO; self.taps.tot_combo_backs + 1];
        let mut cur_mix = F::ExtElem::ONE;
        cur_pos = 0;
        let mut tap_mix_pows = Vec::with_capacity(self.taps.reg_count());
        for reg in self.taps.regs() {
            for i in 0..reg.size() {
                combo_u[self.taps.combo_begin[reg.combo_id()] as usize + i] +=
                    cur_mix * coeff_u[cur_pos + i];
            }
            tap_mix_pows.push(cur_mix);
            cur_mix *= mix;
            cur_pos += reg.size();
        }
        assert_eq!(
            tap_mix_pows.len(),
            self.taps.reg_count(),
            "Miscalculated capacity for tap_mix_pows"
        );
        trace_if_enabled!("cur_mix: {cur_mix:?}, cur_pos: {cur_pos}");
        // Handle check group
        let mut check_mix_pows = Vec::with_capacity(Self::CHECK_SIZE);
        for _ in 0..Self::CHECK_SIZE {
            combo_u[self.taps.tot_combo_backs] += cur_mix * coeff_u[cur_pos];
            cur_pos += 1;
            check_mix_pows.push(cur_mix);
            cur_mix *= mix;
        }
        assert_eq!(
            check_mix_pows.len(),
            Self::CHECK_SIZE,
            "Miscalculated capacity for check_mix_pows"
        );
        trace_value!("combo_u", trace::exts(&combo_u));
        let gen = <F::Elem as RootsOfUnity>::ROU_FWD[log2_ceil(domain)];
        let hashfn = self.suite.hashfn.as_ref();
        self.fri_verify(|idx| {
            let x = gen.pow(idx);
            let rows= self
                .merkle_verifiers
                .iter()
                .map(|merkle: &Option<MerkleTreeVerifier>| -> Result<&'a [F::Elem], VerificationError> {
                    merkle.as_ref()
                        .unwrap()
                        .verify(self.iop().deref_mut(), hashfn, idx)
                })
                .collect::<Result<Vec<_>,_>>()?;
            let check_row = check_merkle.verify(self.iop().deref_mut(), hashfn, idx)?;
            let ret = self.fri_eval_taps(&combo_u, check_row, back_one, x, z, &rows, &tap_mix_pows, &check_mix_pows);
            trace_value!(alloc::format!("q.{}.deep", trace::query()), trace::ext(&ret));
            Ok(ret)
        })?;
        Ok(())
    }

    /// Reads a slice of `size` field elements from the IOP along with
    /// the po2 of the number of cycles the circuit ran for, and
    /// commits to them.  This is typically used at the beginning of
    /// the seal to encode the globals of the circuit.
    #[stability::unstable]
    pub fn read_slice_with_po2(
        &mut self,
        size: usize,
    ) -> Result<(&'a [F::Elem], usize), VerificationError> {
        let slice: &[F::Elem] = self.iop().read_field_elem_slice(size + 1)?;
        trace_value!("out", trace::elems(&slice[..size]));
        trace_value!("po2", alloc::format!("{}", slice[size].to_u32_words()[0]));
        self.iop().commit(&self.suite.hashfn.hash_elem_slice(slice));

        // Extract the out buffer and po2 from slice while checking sizes.
        let (out, &[po2_elem]) = slice.split_at(size) else {
            unreachable!("slice returned by read_field_elem_slice is wrong size");
        };
        let (&[po2], &[]) = po2_elem.to_u32_words().split_at(1) else {
            unreachable!("po2 elem is larger than u32");
        };
        // Bounded by MAX_CYCLES_PO2 and by the field's roots of unity: the LDE domain
        // (2^po2 * lde_inv_rate) needs its generator (k1 over BabyBear: po2 23 at most).
        let max_po2 = self.params.max_po2(<F::Elem as RootsOfUnity>::MAX_ROU_PO2);
        if po2 as usize > max_po2 {
            tracing::error!("po2 in seal is larger than the max po2: {po2} > {max_po2}");
            trace_fail!("format".into());
            return Err(VerificationError::ReceiptFormatError);
        }
        self.po2 = po2 as usize;
        self.tot_cycles = 1usize.checked_shl(po2).unwrap();
        Ok((out, self.po2))
    }

    /// Evaluate a polynomial whose coefficients are in the extension field at a
    /// point.
    fn poly_eval(&self, coeffs: &[F::ExtElem], x: F::ExtElem) -> F::ExtElem {
        let mut mul_x = F::ExtElem::ONE;
        let mut tot = F::ExtElem::ZERO;
        for coeff in coeffs {
            tot += *coeff * mul_x;
            mul_x *= x;
        }
        tot
    }
}

/// Verify a seal is valid for the given circuit, and code checking function.
///
/// This version of `verify` has a fixed IOP protocol that's used by
/// multiple circuits, with the default parameters ([StarkParams::V1]) only: it refuses the
/// `"keccak-256"` suite, whose seals are verified under [StarkParams::K1] with
/// [verify_with_params].
// Circuits that don't share this protocol may use [Verifier] directly once it's stabilized.
pub fn verify<F, C, CheckCode>(
    circuit: &C,
    suite: &HashSuite<F>,
    seal: &[u32],
    check_code: CheckCode,
) -> Result<(), VerificationError>
where
    F: Field,
    C: CircuitCoreDef<F>,
    CheckCode: Fn(u32, &Digest) -> Result<(), VerificationError>,
{
    verify_with_params(&StarkParams::V1, circuit, suite, seal, check_code)
}

/// [verify] under the protocol parameters `params`, which the caller takes from its trusted
/// context (never from the seal). The transcript is seeded with `params.info`, so `params`
/// must be exactly that info string's ([StarkParams::check_suite]): other values are a format
/// error, and a suite they do not pair with (by name or by its RNG) an invalid hash suite.
///
/// `check_code(po2, code_root)` is the caller's check of the seal's po2 and code root; the
/// verifier bounds the po2 only by [StarkParams::max_po2]. Under [StarkParams::K1] it must pin
/// the Keccak identity stage's control ID, its po2 (17) and the control inclusion proof's shape
/// and root, as risc0-zkvm's `check_keccak_identity_code` does; a check of the control ID alone
/// lets a seal of the stage's code root at another po2 through to the query proof of work. The
/// statement (the seal's output) is the caller's to check after this returns: a k1 seal that
/// passes here can still state another inner control root. To verify a Keccak identity stage
/// seal on its own, use risc0-zkvm's `verify_keccak_identity_seal`, which checks the code and
/// the statement and returns the proven claim digest.
pub fn verify_with_params<F, C, CheckCode>(
    params: &StarkParams,
    circuit: &C,
    suite: &HashSuite<F>,
    seal: &[u32],
    check_code: CheckCode,
) -> Result<(), VerificationError>
where
    F: Field,
    C: CircuitCoreDef<F>,
    CheckCode: Fn(u32, &Digest) -> Result<(), VerificationError>,
{
    if let Err(e) = params.check_suite(suite) {
        tracing::error!(
            "STARK parameters {} with the {} suite: {e}",
            params.info,
            suite.name
        );
        return Err(match e {
            ParamsError::SuiteMismatch => {
                trace_fail!("suite".into());
                VerificationError::InvalidHashSuite
            }
            _ => {
                trace_fail!("params".into());
                VerificationError::ReceiptFormatError
            }
        });
    }
    if seal.is_empty() {
        trace_fail!("format".into());
        return Err(VerificationError::ReceiptFormatError);
    }

    let mut verifier = Verifier::<F>::new_with_params(circuit.get_taps(), suite, seal, *params);
    verifier.commit_circuit_info(&C::CIRCUIT_INFO);

    // Read the globals (i.e. outputs) from the IOP, and mix them into the Fiat-Shamir state.
    //
    // NOTE: The globals are the only values known to the verifier, and constitute the public
    // statement of the prover. In many scenarios, they are the first values sent to the
    // verifier by the prover, and therefore should be committed at the start of verification.
    let (out, po2) = verifier.read_slice_with_po2(C::OUTPUT_SIZE)?;

    // Get merkle root for the code merkle tree.
    // The code merkle tree contains the control instructions for the zkVM.
    let code_root = verifier.verify_group(REGISTER_GROUP_CODE)?;

    // Invoke the user-supplied verification function to ensure that
    // the code root of the merkle tree is as expected.
    check_code(po2 as u32, code_root).inspect_err(|_| trace_fail!("control_id".into()))?;

    // Get merkle root for the data merkle tree.
    // The data merkle tree contains the execution trace of the program being run,
    // including memory accesses as well as the permutation of those memory
    // accesses sorted by location used by PLONK.
    verifier.verify_group(REGISTER_GROUP_DATA)?;

    // Fill in accum mix
    let mix = verifier.read_rng(C::MIX_SIZE);

    // Get merkle root for the accum merkle tree.
    // The accum merkle tree contains the accumulations for two permutation check
    // arguments: Each permutation check consists of a pre-permutation
    // accumulation and a post-permutation accumulation.
    // The first permutation check uses memory-based values (see PLONK paper for
    // details). This permutation is used to re-order memory accesses for
    // quicker verification. The second permutation check uses bytes-based
    // values (see PLOOKUP paper for details). This permutation is used to
    // implement a look-up table.
    verifier.verify_group(REGISTER_GROUP_ACCUM)?;

    // Verify the evaluation of the validity polynomial to make sure
    // the constraints were not violated.
    verifier
        .verify_validity(|poly_mix, eval_u| circuit.poly_ext(poly_mix, eval_u, &[out, &mix]).tot)?;

    // There should be nothing else in the IOP, so verify that's the case.
    verifier.iop().verify_complete()?;
    Ok(())
}

/// The trace's name of a register group's tree.
fn group_tree_name(reg_group_id: usize) -> &'static str {
    match reg_group_id {
        REGISTER_GROUP_ACCUM => "accum",
        REGISTER_GROUP_CODE => "code",
        REGISTER_GROUP_DATA => "data",
        _ => "group",
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use risc0_core::field::baby_bear::BabyBear;

    use super::Verifier;
    use crate::{
        core::hash::{keccak::KeccakHashSuite, poseidon2::Poseidon2HashSuite, HashSuite},
        params::StarkParams,
        taps::{TapData, TapSet},
    };

    /// A tap set of the three register groups (the constructor reads only their number).
    const TAPS: TapSet<'static> = TapSet {
        taps: &[
            TapData {
                offset: 0,
                back: 0,
                group: 0,
                combo: 0,
                skip: 1,
            },
            TapData {
                offset: 0,
                back: 0,
                group: 1,
                combo: 0,
                skip: 1,
            },
            TapData {
                offset: 0,
                back: 0,
                group: 2,
                combo: 0,
                skip: 1,
            },
        ],
        combo_taps: &[0],
        combo_begin: &[0, 1],
        group_begin: &[0, 1, 2, 3],
        combos_count: 1,
        reg_count: 3,
        tot_combo_backs: 1,
        group_names: &["accum", "code", "data"],
    };

    /// The constructor takes only parameters that pass [StarkParams::check] with the suite
    /// (`verify_with_params` returns an error for the others): k1's label with other values, a
    /// PoW width the verifier cannot check, and each generation with the other's suite panic.
    #[test]
    fn new_with_params_checks_the_params() {
        let seal = [0u32; 8];
        let new = |p: StarkParams, suite: HashSuite<BabyBear>| {
            catch_unwind(AssertUnwindSafe(|| {
                Verifier::new_with_params(&TAPS, &suite, &seal, p);
            }))
            .is_ok()
        };
        let keccak = KeccakHashSuite::new_suite;
        let poseidon2 = Poseidon2HashSuite::new_suite;
        assert!(new(StarkParams::K1, keccak()));
        assert!(new(StarkParams::V1, poseidon2()));
        let mut weak = StarkParams::K1;
        weak.queries = 1;
        weak.query_pow_bits = 0;
        assert!(!new(weak, keccak()));
        let mut pow65 = StarkParams::K1;
        pow65.query_pow_bits = 65;
        assert!(!new(pow65, keccak()));
        assert!(!new(StarkParams::V1, keccak()));
        assert!(!new(StarkParams::K1, poseidon2()));
        // A suite pairs by its RNG as well as by its name.
        let mut keccak_as_poseidon2 = keccak();
        keccak_as_poseidon2.name = "poseidon2".into();
        assert!(!new(StarkParams::V1, keccak_as_poseidon2));
        let mut poseidon2_as_keccak = poseidon2();
        poseidon2_as_keccak.name = "keccak-256".into();
        assert!(!new(StarkParams::K1, poseidon2_as_keccak));
        // The default protocol's constructor too.
        let suite = keccak();
        assert!(catch_unwind(AssertUnwindSafe(|| {
            Verifier::new(&TAPS, &suite, &seal);
        }))
        .is_err());
    }

    /// A proof-of-work width above 64 bits, which only a caller can choose, is a format error
    /// at the `params` site, not a panic.
    #[test]
    fn verify_pow_refuses_widths_above_64_bits() {
        use crate::verify::{ReadIOP, VerificationError};

        let suite = KeccakHashSuite::new_suite();
        let seal = [0u32; 4];
        for bits in [65, 96, u32::MAX] {
            let res = catch_unwind(AssertUnwindSafe(|| {
                #[cfg(feature = "trace")]
                let (res, t) = crate::verify::trace::with_trace(|| {
                    ReadIOP::<BabyBear>::new(&seal, suite.rng.as_ref()).verify_pow(bits, "A")
                });
                #[cfg(not(feature = "trace"))]
                let res = ReadIOP::<BabyBear>::new(&seal, suite.rng.as_ref()).verify_pow(bits, "A");
                #[cfg(feature = "trace")]
                assert_eq!(t.site.as_deref(), Some("params"));
                res
            }))
            .expect("no panic");
            assert_eq!(res, Err(VerificationError::ReceiptFormatError), "{bits}");
        }
        // 64 bits reads the nonce and checks it.
        let res = ReadIOP::<BabyBear>::new(&seal, suite.rng.as_ref()).verify_pow(64, "A");
        assert_eq!(
            res,
            Err(VerificationError::InvalidProofOfWork { site: "A" })
        );
    }
}
