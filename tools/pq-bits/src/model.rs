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

//! The soundness model: `risc0_zkp::prove::soundness`, term for term, with per-site grinding,
//! the protocol's rate, queries and FRI arities, a free Johnson parameter and the small-field
//! toy figure.
//!
//! Terms (each an upper bound on a success probability; a figure is `-log2` of their sum):
//!
//! | term | vendor name | divided by |
//! |---|---|---|
//! | `plonk` | `plonk_plookup_error` (× L+ outside the toy regime) | |
//! | `constraints` (toy only) | `1 / ext_field_size` | |
//! | `batch` | first term of `e_fri_constant`, less the folds' share | site B's 2^bits |
//! | `fold` | the folds' share of that term, and the second term of `e_fri_constant` (FRI_FOLD × rounds → the sum of the arities) | |
//! | `query` | `e_fri_queries` (toy: `RHO^QUERIES`) | the query site's 2^bits |
//! | `deep` | `e_deep` | site A's 2^bits |
//! | `ali` | `e_ali` | |
//!
//! The figures take the counts the verifier makes ([Counts::Verifier]), where the vendor's
//! calculator uses the number of trace columns ([Counts::Vendor]): the ALI term's factor is the
//! validity polynomial's degree in `poly_mix` (the constraints are mixed by powers of the one
//! challenge, [Circuit::mix_degree]), and the DEEP batching mixes one power of its challenge per
//! register and per check column ([Circuit::batched_polys] = registers + `QUOTIENT_SPLIT` ·
//! `EXT_SIZE`), which is Conjecture 8.4's `l` and, less one, the batching curve's degree. The
//! vendor's own calculator has the same undercount; [vendor_f32] keeps its counts and its
//! formulas, bit for bit.
//!
//! With the verifier's counts the model also corrects three of the vendor's formulas (the
//! vendor's port keeps them):
//!
//! - The accumulators' term (`plonk`) takes the list size L+ outside the toy regime, as the ALI
//!   and DEEP terms do: above the unique-decoding radius the data commitment fixes only a list of
//!   up to L+ codewords, and the prover picks the one it opens after it has seen the accumulator
//!   mix, which no proof of work precedes. Haböck (ePrint 2022/1216, §5.2, after Thm. 8): the
//!   L+ blow-up "holds in general for every (public coin) polynomial IOP when replacing
//!   polynomial oracles by domain-evaluation oracles".
//! - The batching factor `L - 1/2` of the batched-FRI commit error (Haböck, Thm. 2, eq. (7);
//!   BCIKS20 Lemma 8.2) is `L - 1` for the batching challenge, the curve of degree `L - 1` that
//!   site B grinds, plus the FRI folds' share, whose challenges no proof of work precedes. In
//!   the proof of BCIKS20 Lemma 8.2 that share is `Σ_i (l_i - 1)·ε/(l_0⋯l_i)^2` over the fold
//!   arities `l_i` (at most `ε/2`), so the proven regime takes it exactly
//!   ([Protocol::fold_share]); the conjectured regime keeps the `1/2` allotment. Neither is
//!   divided by site B.
//! - The proven list size: Guruswami-Sudan with multiplicity m lists at most
//!   `(m + 1/2)/sqrt(rho)` codewords at agreement `alpha >= sqrt(rho)·(1 + 1/(2m))` (Haböck,
//!   App. A.2: agreement `a > sqrt((1 + 1/m)·d·n)` gives `L < sqrt(m(m+1)/rho)`; since
//!   `(1 + 1/(2m))^2 > 1 + 1/m` and `sqrt(m(m+1)) < m + 1/2`, the threshold of BCIKS20 Thm. 1.5,
//!   `sqrt(rho)·(1 + 1/(2m))`, meets it), so the
//!   smallest multiplicity for the FRI agreement `alpha` on the DEEP code of rate `rho+` is
//!   `m+ = ceil(1/(2·(alpha/sqrt(rho+) - 1)))`, and `L+ = (m+ + 1/2)/sqrt(rho+)` (Haböck,
//!   Thm. 8). The vendor's calculator puts `biggest_combo` where the relation has 2; the number
//!   of DEEP points enters only through `rho+ = (n_trace + biggest_combo)/|D|` (Haböck's
//!   `k+ = k + 2` for two points).
//!
//! Site A sits after the check root's commit and before the DEEP point `z`, so it divides only
//! the term of `z`; site B after the commit of the DEEP evaluations and before the batching
//! challenge, so only the batching term; the query site after the final coefficients' commit and
//! before the positions, so only the query term (`risc0_zkp::verify`, the PoW calls).

use core::ops::{Add, Div, Mul, Sub};

use risc0_zkp::{field::baby_bear, params::StarkParams, QUOTIENT_SPLIT};

/// Extension degree of the BabyBear extension field the protocol samples from.
pub const EXT_SIZE: usize = 4;

/// The constraint degree bound the vendor's calculator uses (`max_degree = 5.0`, hard-coded
/// there with "FIXME: get from circuit"). It is the bound the check polynomial's
/// [risc0_zkp::QUOTIENT_SPLIT] = 4 parts allow: degree (d - 1)·n < 4n. Every circuit's own
/// largest constraint degree ([Circuit::max_degree], from its constraint file) must be at most
/// this (`pq-bits check`).
pub const MAX_DEGREE: usize = QUOTIENT_SPLIT + 1;

/// The vendor's Johnson parameter (`soundness::M`).
pub const VENDOR_M: u32 = 16;

/// The smallest Johnson parameter the proven bound (BCIKS20 Thm 1.5) admits; the best-m search
/// runs over `JOHNSON_M_MIN..=JOHNSON_M_MAX`.
pub const JOHNSON_M_MIN: u32 = 3;
/// Upper end of the best-m search (as `risc0-full-numbers.py` N6).
pub const JOHNSON_M_MAX: u32 = 399;

/// The float type the model runs in: `f32` is the vendor's calculator, `f64` gives the figures.
/// Literals enter through [Real::from_f64] only when exactly representable (0.5, 1, 2, 3, 5,
/// 16, powers of two); η enters as a typed literal ([Real::ETA]).
pub trait Real:
    Copy
    + PartialOrd
    + core::fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    /// η of Conjecture 8.4 of the Proximity Gaps paper (`soundness::ETA` = 0.05).
    const ETA: Self;
    /// `n as Self`.
    fn from_usize(n: usize) -> Self;
    /// `x as Self`; only for values exact in both types.
    fn from_f64(x: f64) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// Integer power (the `powi` intrinsic, as the vendor calls it).
    fn powi(self, n: i32) -> Self;
    /// Real power.
    fn powf(self, e: Self) -> Self;
    /// Base-2 logarithm.
    fn log2(self) -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Ceiling.
    fn ceil(self) -> Self;
    /// The value as `f64`.
    fn to_f64(self) -> f64;
}

macro_rules! impl_real {
    ($t:ident) => {
        impl Real for $t {
            const ETA: Self = 0.05;
            fn from_usize(n: usize) -> Self {
                n as $t
            }
            fn from_f64(x: f64) -> Self {
                x as $t
            }
            fn sqrt(self) -> Self {
                $t::sqrt(self)
            }
            fn powi(self, n: i32) -> Self {
                $t::powi(self, n)
            }
            fn powf(self, e: Self) -> Self {
                $t::powf(self, e)
            }
            fn log2(self) -> Self {
                $t::log2(self)
            }
            fn abs(self) -> Self {
                $t::abs(self)
            }
            fn ceil(self) -> Self {
                $t::ceil(self)
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    };
}

impl_real!(f32);
impl_real!(f64);

/// What the calculator reads from a circuit's tap set and constraint file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Circuit {
    /// Circuit name.
    pub name: &'static str,
    /// Columns of the accum group (`group_size(REGISTER_GROUP_ACCUM)`).
    pub w_accum: usize,
    /// Columns of the code group.
    pub w_code: usize,
    /// Columns of the data group.
    pub w_data: usize,
    /// Most taps of one column (`combos().map(size).max()`).
    pub biggest_combo: usize,
    /// Degree of the validity polynomial in `poly_mix` (the constraint file's, [crate::constraints]).
    pub mix_degree: usize,
    /// Largest degree of a constraint in the trace values (the constraint file's).
    pub max_degree: usize,
}

impl Circuit {
    /// Trace polynomials: accum + code + data columns.
    pub fn n_trace_polys(&self) -> usize {
        self.w_accum + self.w_code + self.w_data
    }

    /// Functions the DEEP batching mixes, one power of its challenge each: every register and
    /// every column of the check polynomial (`QUOTIENT_SPLIT` parts over the extension field).
    pub fn batched_polys(&self) -> usize {
        self.n_trace_polys() + QUOTIENT_SPLIT * EXT_SIZE
    }
}

/// Which counts the ALI and DEEP-batching terms take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counts {
    /// The vendor calculator's: the trace columns as the ALI factor and Conjecture 8.4's `l`,
    /// and `columns + (MAX_DEGREE - 1) - 1/2` as the batching factor.
    Vendor,
    /// The verifier's: [Circuit::mix_degree] as the ALI factor, [Circuit::batched_polys] (N)
    /// as Conjecture 8.4's `l`, and N − 1 as the batching factor (the degree of the batching
    /// curve, which site B grinds); the FRI folds' share of the proximity-gap error goes to the
    /// fold term, which no proof of work divides ([Protocol::fold_share] in the proven regime,
    /// 1/2 under Conjecture 8.4).
    Verifier,
}

/// The protocol parameters the model reads ([StarkParams] is non-exhaustive, so alternative
/// points for comparison are built here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Protocol {
    /// Inverse LDE rate.
    pub inv_rate: usize,
    /// FRI queries.
    pub queries: usize,
    /// Proof-of-work bits before the query positions.
    pub query_pow_bits: u32,
    /// Proof-of-work bits at site A (before the DEEP point).
    pub site_a_pow_bits: u32,
    /// Proof-of-work bits at site B (before the DEEP batching challenge).
    pub site_b_pow_bits: u32,
    /// FRI arities by round; later rounds repeat the last entry.
    pub fri_arities: &'static [usize],
    /// FRI folds while the degree is above this.
    pub fri_stop_degree: usize,
}

impl From<&StarkParams> for Protocol {
    fn from(p: &StarkParams) -> Self {
        Self {
            inv_rate: p.lde_inv_rate,
            queries: p.queries,
            query_pow_bits: p.query_pow_bits,
            site_a_pow_bits: p.site_a_pow_bits,
            site_b_pow_bits: p.site_b_pow_bits,
            fri_arities: p.fri_arities,
            fri_stop_degree: p.fri_stop_degree,
        }
    }
}

impl Protocol {
    /// The arity of every FRI round for a polynomial of `degree` coefficients, as
    /// [StarkParams::fri_round_arities].
    pub fn fri_round_arities(&self, mut degree: usize) -> Vec<usize> {
        let mut out = Vec::new();
        while degree > self.fri_stop_degree {
            let arity = self.fri_arities[out.len().min(self.fri_arities.len() - 1)];
            assert!(degree.is_multiple_of(arity), "arity {arity} vs {degree}");
            out.push(arity);
            degree /= arity;
        }
        out
    }

    /// The FRI folds' share of the batched-FRI proximity-gap error for a polynomial of `degree`
    /// coefficients, in units of that error: `Σ_i (l_i - 1)/(l_0⋯l_i)^2` over the round arities
    /// `l_i` (BCIKS20, proof of Lemma 8.2: round i's correlated-agreement error is the first
    /// one's scaled by the square of its domain's size, `|D_(i+1)|^2/|D_0|^2`). At most 1/2.
    pub fn fold_share(&self, degree: usize) -> f64 {
        let mut prod = 1.0f64;
        self.fri_round_arities(degree)
            .into_iter()
            .map(|a| {
                prod *= a as f64;
                (a as f64 - 1.0) / (prod * prod)
            })
            .sum()
    }

    /// The same protocol with the query proof of work not checked (the ablation of App. F.4).
    pub fn without_query_pow(self) -> Self {
        Self {
            query_pow_bits: 0,
            ..self
        }
    }

    /// The same protocol with site A's proof of work not checked.
    pub fn without_site_a_pow(self) -> Self {
        Self {
            site_a_pow_bits: 0,
            ..self
        }
    }

    /// The same protocol with site B's proof of work not checked.
    pub fn without_site_b_pow(self) -> Self {
        Self {
            site_b_pow_bits: 0,
            ..self
        }
    }
}

/// Which bound the terms follow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Regime<R> {
    /// ethSTARK's toy problem conjecture (`toy_model_security`).
    Toy,
    /// Conjecture 8.4 of BCIKS20 with η = 0.05 and DEEP-FRI Conjecture 2.3
    /// (`conjectured_strict`); the fold term takes Johnson parameter `m` (the vendor's 16).
    Conjectured {
        /// Johnson parameter of the fold term.
        m: R,
    },
    /// Proven list decoding up to the Johnson bound with parameter `m` (`proven`).
    Proven {
        /// Johnson parameter.
        m: R,
    },
}

/// The error terms of one regime (unused terms are zero).
#[derive(Clone, Copy, Debug)]
pub struct Terms<R> {
    /// Whether these are the toy regime's terms.
    pub toy: bool,
    /// Permutation and lookup accumulators.
    pub plonk: R,
    /// Toy only: one constraint-combination challenge.
    pub constraints: R,
    /// Batching (proximity gap) term, after site B.
    pub batch: R,
    /// FRI folding term.
    pub fold: R,
    /// Query term, after the query site.
    pub query: R,
    /// DEEP term, after site A.
    pub deep: R,
    /// ALI term.
    pub ali: R,
}

impl<R: Real> Terms<R> {
    /// The sum in the vendor's order: toy `plonk + constraints + fri`; otherwise
    /// `plonk + ((batch + fold) + query) + (deep + ali)` (`soundness_error`).
    pub fn sum(&self) -> R {
        if self.toy {
            self.plonk + self.constraints + self.query
        } else {
            self.plonk + ((self.batch + self.fold) + self.query) + (self.deep + self.ali)
        }
    }

    /// Bits of security: `sum.log2().abs()`, as the vendor.
    pub fn bits(&self) -> R {
        self.sum().log2().abs()
    }

    /// The terms with their names, in the order of the module table.
    pub fn named(&self) -> [(&'static str, R); 7] {
        [
            ("plonk", self.plonk),
            ("constraints", self.constraints),
            ("batch", self.batch),
            ("fold", self.fold),
            ("query", self.query),
            ("deep", self.deep),
            ("ali", self.ali),
        ]
    }

    /// The largest term (the one that binds the figure) and its bits.
    pub fn binding(&self) -> (&'static str, f64) {
        let (name, v) = self
            .named()
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        (name, -v.to_f64().log2())
    }
}

/// The vendor's `Params` plus the protocol and the counts.
struct Setup<R> {
    w_accum: R,
    /// The ALI factor.
    ali_count: R,
    /// The batching factor (site B divides it).
    batch_factor: R,
    /// The FRI folds' share of the proximity-gap error in the proven regime (no proof of work
    /// divides it); 0 for the vendor's form, which keeps it in the batching factor.
    fold_share_proven: R,
    /// The same in the conjectured regime.
    fold_share_conj: R,
    /// Whether the accumulators' term takes the list size outside the toy regime.
    plonk_list: bool,
    /// The factor of the Johnson multiplicity relation `m+ = 1/(factor·(alpha/sqrt(rho+) - 1))`:
    /// 2 (Guruswami-Sudan); the vendor's calculator has `biggest_combo`.
    johnson_factor: R,
    /// Conjecture 8.4's `l`.
    conj_l: R,
    max_degree: R,
    num_segment_polynomials: R,
    biggest_combo: R,
    ext_field_size: R,
    trace_domain_size: R,
    lde_domain_size: R,
    fold_sum: usize,
    rho: R,
    queries: i32,
    query_grind: R,
    site_a_grind: R,
    site_b_grind: R,
}

fn grind<R: Real>(bits: u32) -> R {
    R::from_f64(2f64.powi(-(bits as i32)))
}

fn setup<R: Real>(c: &Circuit, p: &Protocol, po2: usize, counts: Counts) -> Setup<R> {
    // `parameters()`, in its order.
    let w_accum = R::from_usize(c.w_accum);
    let n_trace_polys = {
        let w_code = R::from_usize(c.w_code);
        let w_data = R::from_usize(c.w_data);
        w_accum + w_code + w_data
    };
    let max_degree = R::from_usize(MAX_DEGREE);
    let num_segment_polynomials = max_degree - R::from_f64(1.0);
    let biggest_combo = R::from_usize(c.biggest_combo);
    let half = R::from_f64(0.5);
    let zero = R::from_f64(0.0);
    let (ali_count, batch_factor, conj_l, fold_share_proven, fold_share_conj) = match counts {
        // The vendor's operations in its order (`list_terms`, `e_proximity_gap`).
        Counts::Vendor => (
            n_trace_polys,
            n_trace_polys + num_segment_polynomials - half,
            n_trace_polys,
            zero,
            zero,
        ),
        Counts::Verifier => {
            let n = R::from_usize(c.batched_polys());
            let one = R::from_f64(1.0);
            (
                R::from_usize(c.mix_degree),
                n - one,
                n,
                R::from_f64(p.fold_share(1 << po2)),
                half,
            )
        }
    };
    let (plonk_list, johnson_factor) = match counts {
        Counts::Vendor => (false, biggest_combo),
        Counts::Verifier => (true, R::from_f64(2.0)),
    };
    let field_size = R::from_usize(baby_bear::P as usize);
    let ext_field_size = field_size.powf(R::from_usize(EXT_SIZE));
    let coeffs_size = (1usize << po2) * EXT_SIZE;
    let trace_domain_size = R::from_usize(coeffs_size / EXT_SIZE);
    let lde_domain_size = trace_domain_size * R::from_usize(p.inv_rate);
    // `RHO = 1.0 / INV_RATE as f32` (exact for 4, 8, 16).
    let rho = R::from_f64(1.0) / R::from_usize(p.inv_rate);
    Setup {
        w_accum,
        ali_count,
        batch_factor,
        fold_share_proven,
        fold_share_conj,
        plonk_list,
        johnson_factor,
        conj_l,
        max_degree,
        num_segment_polynomials,
        biggest_combo,
        ext_field_size,
        trace_domain_size,
        lde_domain_size,
        fold_sum: p.fri_round_arities(1 << po2).iter().sum(),
        rho,
        queries: p.queries as i32,
        query_grind: grind(p.query_pow_bits),
        site_a_grind: grind(p.site_a_pow_bits),
        site_b_grind: grind(p.site_b_pow_bits),
    }
}

impl<R: Real> Setup<R> {
    /// The accumulator (PLONK/plookup) term: the vendor calculator's heuristic degree in the
    /// accumulator challenge, `(w_accum / EXT_SIZE)·(MAX_DEGREE − 2)` per row, over `n` rows
    /// and the extension field. It is not derived from the constraints; `pq-bits check` pins
    /// what the constraint files say about them (`crate::constraints`: how many constraints read
    /// the accumulator mix, the validity polynomial's degree in it, the degrees summed over
    /// every branch), so a change to the accumulator constraints fails the check until this
    /// heuristic is re-examined.
    fn plonk_plookup_error(&self) -> R {
        self.w_accum / R::from_usize(EXT_SIZE)
            * (self.max_degree - R::from_f64(2.0))
            * self.trace_domain_size
            / self.ext_field_size
    }

    fn fold_term(&self, m: R) -> R {
        let numerator = (R::from_f64(2.0) * m + R::from_f64(1.0))
            * (self.lde_domain_size + R::from_f64(1.0))
            * R::from_usize(self.fold_sum);
        let denominator = self.rho.sqrt() * self.ext_field_size;
        numerator / denominator
    }

    /// `soundness_error` with the grinding factors, as [Terms]; `fold_share` is the folds' share
    /// of the proximity-gap error, which no proof of work divides.
    fn list_terms(&self, theta: R, e_proximity_gap: R, l_plus: R, m: R, fold_share: R) -> Terms<R> {
        let batch = self.batch_factor * e_proximity_gap * self.site_b_grind;
        let query = (R::from_f64(1.0) - theta).powi(self.queries) * self.query_grind;
        let h_plus = self.trace_domain_size + self.biggest_combo;
        let numerator = self.num_segment_polynomials * (h_plus - R::from_f64(1.0))
            + (self.trace_domain_size - R::from_f64(1.0));
        let denominator = self.ext_field_size - self.trace_domain_size - self.lde_domain_size;
        let deep = l_plus * numerator / denominator * self.site_a_grind;
        let ali = l_plus * self.ali_count / self.ext_field_size;
        let plonk = if self.plonk_list {
            l_plus * self.plonk_plookup_error()
        } else {
            self.plonk_plookup_error()
        };
        let fold = if fold_share == R::from_f64(0.0) {
            self.fold_term(m)
        } else {
            fold_share * e_proximity_gap + self.fold_term(m)
        };
        Terms {
            toy: false,
            plonk,
            constraints: R::from_f64(0.0),
            batch,
            fold,
            query,
            deep,
            ali,
        }
    }
}

/// The terms of `circuit` at `po2` under `protocol` in `regime`, with the verifier's counts.
pub fn terms<R: Real>(
    circuit: &Circuit,
    protocol: &Protocol,
    po2: usize,
    regime: Regime<R>,
) -> Terms<R> {
    terms_counted(circuit, protocol, po2, regime, Counts::Verifier)
}

/// [terms] with `counts`.
pub fn terms_counted<R: Real>(
    circuit: &Circuit,
    protocol: &Protocol,
    po2: usize,
    regime: Regime<R>,
    counts: Counts,
) -> Terms<R> {
    let s = setup::<R>(circuit, protocol, po2, counts);
    let one = R::from_f64(1.0);
    match regime {
        Regime::Toy => Terms {
            toy: true,
            plonk: s.plonk_plookup_error(),
            constraints: one / s.ext_field_size,
            batch: R::from_f64(0.0),
            fold: R::from_f64(0.0),
            query: s.rho.powi(s.queries) * s.query_grind,
            deep: R::from_f64(0.0),
            ali: R::from_f64(0.0),
        },
        Regime::Conjectured { m } => {
            // `conjectured_strict`.
            let theta = one - s.rho - R::ETA;
            let e_proximity_gap = {
                let first_term = one / (R::ETA * s.rho).powi(1);
                let second_term = (s.conj_l * s.lde_domain_size).powi(1) / s.ext_field_size;
                first_term * second_term
            };
            let l_plus = {
                let rho_plus = (s.trace_domain_size + s.biggest_combo) / s.lde_domain_size;
                let epsilon_plus = one - rho_plus - theta;
                (s.lde_domain_size / epsilon_plus).powi(1)
            };
            s.list_terms(theta, e_proximity_gap, l_plus, m, s.fold_share_conj)
        }
        Regime::Proven { m } => {
            // `proven` and `e_proximity_gap_proven`.
            let e_proximity_gap = (m + R::from_f64(0.5)).powi(7)
                / (R::from_f64(3.0) * s.rho.sqrt().powi(3))
                * (s.lde_domain_size.powi(2) / s.ext_field_size);
            let alpha = (one + one / (R::from_f64(2.0) * m)) * s.rho.sqrt();
            let theta = one - alpha;
            let l_plus = {
                // The DEEP code's rate (k+ = k + the number of DEEP points), the smallest
                // Guruswami-Sudan multiplicity whose agreement bound the FRI agreement alpha meets,
                // `alpha >= sqrt(rho+)·(1 + 1/(2·m+))`, and its list size `(m+ + 1/2)/sqrt(rho+)`
                // (see the module docs; the vendor's form has biggest_combo for the 2).
                let rho_plus = (s.trace_domain_size + s.biggest_combo) / s.lde_domain_size;
                let m_plus = one / (s.johnson_factor * (alpha / rho_plus.sqrt() - one));
                let m_plus = m_plus.ceil();
                (m_plus + R::from_f64(0.5)) / rho_plus.sqrt()
            };
            s.list_terms(theta, e_proximity_gap, l_plus, m, s.fold_share_proven)
        }
    }
}

/// Binary entropy.
fn h2(x: f64) -> f64 {
    -x * x.log2() - (1.0 - x) * (1.0 - x).log2()
}

/// The small-field correction of the toy problem conjecture (the plan's T-Conj): over an
/// alphabet S, a query rejects a word at relative distance below α* with α* the fixed point of
/// α = ρ + h2(α)/log2|S|, so a query is worth -log2(α*) bits instead of -log2(ρ). Iterated as
/// `risc0-full-numbers.py` (200 steps from ρ + 0.01).
pub fn small_field_alpha(rho: f64, log2_alphabet: f64) -> f64 {
    let mut a = rho + 0.01;
    for _ in 0..200 {
        a = rho + h2(1.0 - a) / log2_alphabet;
    }
    a
}

/// log2 of the base field's size, the alphabet of the pessimistic small-field figure.
pub fn log2_p() -> f64 {
    (baby_bear::P as f64).log2()
}

/// The toy figure with the small-field query term: the toy terms with ρ^q replaced by α*^q
/// over an alphabet of 2^`log2_alphabet` symbols.
pub fn small_field_toy(
    circuit: &Circuit,
    protocol: &Protocol,
    po2: usize,
    log2_alphabet: f64,
) -> f64 {
    let mut t = terms_counted::<f64>(circuit, protocol, po2, Regime::Toy, Counts::Verifier);
    let a = small_field_alpha(1.0 / protocol.inv_rate as f64, log2_alphabet);
    t.query = a.powi(protocol.queries as i32) * grind::<f64>(protocol.query_pow_bits);
    t.bits()
}

/// The figures of one STARK instance, in bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Figures {
    /// Toy problem conjecture.
    pub toy: f64,
    /// Toy, small-field correction over the base field (the pessimistic alphabet).
    pub toy_small_field: f64,
    /// Toy, small-field correction over the extension field (alphabet p^4).
    pub toy_small_field_ext: f64,
    /// Conjecture 8.4 (η = 0.05).
    pub conj: f64,
    /// Proven list decoding at the vendor's m = 16.
    pub proven: f64,
    /// Proven list decoding at the best integer m in `JOHNSON_M_MIN..=JOHNSON_M_MAX`.
    pub proven_best: f64,
    /// That m.
    pub best_m: u32,
}

/// The proven figure maximised over the Johnson parameter: (bits, m), the smallest m on a tie.
pub fn best_m(circuit: &Circuit, protocol: &Protocol, po2: usize) -> (f64, u32) {
    best_m_counted(circuit, protocol, po2, Counts::Verifier)
}

fn best_m_counted(
    circuit: &Circuit,
    protocol: &Protocol,
    po2: usize,
    counts: Counts,
) -> (f64, u32) {
    let mut best = (f64::MIN, 0);
    for m in JOHNSON_M_MIN..=JOHNSON_M_MAX {
        let regime = Regime::Proven { m: m as f64 };
        let b = terms_counted::<f64>(circuit, protocol, po2, regime, counts).bits();
        if b > best.0 {
            best = (b, m);
        }
    }
    best
}

/// Every figure of `circuit` at `po2` under `protocol`, with the verifier's counts.
pub fn figures(circuit: &Circuit, protocol: &Protocol, po2: usize) -> Figures {
    figures_counted(circuit, protocol, po2, Counts::Verifier)
}

/// [figures] with `counts`.
pub fn figures_counted(
    circuit: &Circuit,
    protocol: &Protocol,
    po2: usize,
    counts: Counts,
) -> Figures {
    let m = VENDOR_M as f64;
    let (proven_best, best_m) = best_m_counted(circuit, protocol, po2, counts);
    let bits = |regime| terms_counted::<f64>(circuit, protocol, po2, regime, counts).bits();
    Figures {
        toy: bits(Regime::Toy),
        toy_small_field: small_field_toy(circuit, protocol, po2, log2_p()),
        toy_small_field_ext: small_field_toy(circuit, protocol, po2, EXT_SIZE as f64 * log2_p()),
        conj: bits(Regime::Conjectured { m }),
        proven: bits(Regime::Proven { m }),
        proven_best,
        best_m,
    }
}

/// The vendor's calculator for `circuit` at `po2` (`coeffs_size = 2^po2 · 4`) under
/// `StarkParams::V1`, in `f32`, with its counts ([Counts::Vendor]): (`proven`,
/// `conjectured_strict`, `toy_model_security`).
pub fn vendor_f32(circuit: &Circuit, po2: usize) -> (f32, f32, f32) {
    let v1 = Protocol::from(&StarkParams::V1);
    let m = VENDOR_M as f32;
    let bits = |regime| terms_counted::<f32>(circuit, &v1, po2, regime, Counts::Vendor).bits();
    (
        bits(Regime::Proven { m }),
        bits(Regime::Conjectured { m }),
        bits(Regime::Toy),
    )
}

/// A figure printed to 0.1 bit, nearest.
pub fn tenth(x: f64) -> String {
    format!("{x:.1}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recursion circuit as `risc0-full-numbers.py` N6 models it (accum 12, 163 trace
    /// polynomials, biggest combo 6); the tap file gives the code/data split.
    const REC: Circuit = Circuit {
        name: "recursion",
        w_accum: 12,
        w_code: 23,
        w_data: 128,
        biggest_combo: 6,
        mix_degree: 1779,
        max_degree: 5,
    };
    const RV: Circuit = Circuit {
        name: "rv32im",
        w_accum: 103,
        w_code: 1,
        w_data: 211,
        biggest_combo: 6,
        mix_degree: 8009,
        max_degree: 5,
    };
    const KEC: Circuit = Circuit {
        name: "keccak",
        w_accum: 1,
        w_code: 1,
        w_data: 1096,
        biggest_combo: 4,
        mix_degree: 15941,
        max_degree: 5,
    };
    const AR: &[usize] = &[16, 16, 8];
    const F16: &[usize] = &[16];

    fn proto(r: usize, q: usize, pw: u32, ab: u32, ar: &'static [usize], stop: usize) -> Protocol {
        Protocol {
            inv_rate: r,
            queries: q,
            query_pow_bits: pw,
            site_a_pow_bits: ab,
            site_b_pow_bits: ab,
            fri_arities: ar,
            fri_stop_degree: stop,
        }
    }

    fn three(f: &Figures) -> String {
        format!("{:.1} / {:.1} / {:.1}", f.toy, f.conj, f.proven)
    }

    /// N6's figures (risc0-full-numbers.py), printed to 0.1 bit, reproduced by the port at
    /// the same points with the vendor's counts, as N6 takes them: the committed `plan.md`
    /// stage C0, C3, this plan's stage F and its ablation, lift/join/resolve, rv32im po2 22, the
    /// keccak accelerator, and §13's rungs.
    #[test]
    fn reproduces_n6() {
        let figures = |c: &Circuit, p: &Protocol, po2| figures_counted(c, p, po2, Counts::Vendor);
        let terms = |c: &Circuit, p: &Protocol, po2, r| terms_counted(c, p, po2, r, Counts::Vendor);
        let c0 = figures(&REC, &proto(4, 38, 24, 0, F16, 256), 17);
        assert_eq!(three(&c0), "99.9 / 80.8 / 48.5");
        assert_eq!((tenth(c0.proven_best), c0.best_m), ("56.8".into(), 6));
        let c3 = figures(&REC, &proto(16, 17, 32, 8, F16, 256), 17);
        assert_eq!(three(&c3), "99.9 / 84.8 / 49.5");
        assert_eq!((tenth(c3.proven_best), c3.best_m), ("62.0".into(), 3));
        let k1 = Protocol::from(&StarkParams::K1);
        let f = figures(&REC, &k1, 17);
        assert_eq!(
            format!("{:.2} / {:.2} / {:.2}", f.toy, f.conj, f.proven),
            "99.87 / 84.82 / 49.52"
        );
        assert_eq!(
            (format!("{:.2}", f.proven_best), f.best_m),
            ("62.05".into(), 3)
        );
        // F - C3: only the fold term moves (sum of arities 48 -> 40): +0.007 bit Conj. 8.4.
        assert_eq!(format!("{:+.3}", f.conj - c3.conj), "+0.007");
        assert_eq!(format!("{:+.3}", f.proven - c3.proven), "+0.000");
        let ab = figures(&REC, &k1.without_query_pow(), 17);
        assert_eq!(three(&ab), "68.0 / 53.6 / 33.2");
        // Sites A and B each guard one term: without A the DEEP term binds Conj. 8.4, without B
        // the batching term loses its 8 bits (N6's model with gA = 0 or gB = 0).
        assert_eq!(
            three(&figures(&REC, &k1.without_site_a_pow(), 17)),
            "99.9 / 79.0 / 49.5"
        );
        let no_b = figures(&REC, &k1.without_site_b_pow(), 17);
        assert_eq!(three(&no_b), "99.9 / 79.5 / 41.5");
        assert_eq!(tenth(no_b.proven_best), "57.1");
        let tp = terms(&REC, &k1, 17, Regime::Proven { m: 16.0 });
        let tc = terms(&REC, &k1, 17, Regime::Conjectured { m: 16.0 });
        assert_eq!(tp.binding().0, "batch");
        assert_eq!(format!("{:.1}", tp.binding().1), "49.5");
        assert_eq!(
            (tc.binding().0, format!("{:.1}", tc.binding().1)),
            ("query", "85.6".into())
        );

        let v1 = Protocol::from(&StarkParams::V1);
        assert_eq!(three(&figures(&REC, &v1, 18)), "99.8 / 78.9 / 46.0");
        assert_eq!(three(&figures(&RV, &v1, 22)), "95.3 / 71.0 / 37.6");
        assert_eq!(three(&figures(&KEC, &v1, 14)), "100.0 / 81.0 / 47.7");
        assert_eq!(three(&figures(&KEC, &v1, 18)), "100.0 / 76.8 / 43.7");
        let rv = figures(&RV, &v1, 22);
        assert_eq!(
            format!("{:.2} / {:.2} / {:.2}", rv.toy, rv.conj, rv.proven),
            "95.30 / 70.96 / 37.59"
        );

        // Section 13's rungs (sites A and B at 8 bits, arities 16, 16, 8 at po2 17).
        assert_eq!(
            three(&figures(&REC, &proto(8, 26, 24, 8, AR, 64), 17)),
            "101.6 / 87.1 / 53.0"
        );
        let r4 = figures(&REC, &proto(4, 36, 32, 8, AR, 64), 17);
        assert_eq!(three(&r4), "102.7 / 88.6 / 56.5");
        assert_eq!(tenth(r4.proven_best), "63.5");
        // k2 contingency at po2 18: rate 1/8, (24, 32), arities 16, 16, 16 to degree 64.
        let k2 = figures(&REC, &proto(8, 24, 32, 8, &[16, 16, 16], 64), 18);
        assert_eq!(three(&k2), "102.0 / 85.7 / 51.0");
        assert_eq!(tenth(k2.proven_best), "63.0");
    }

    /// The figures with the verifier's counts and corrected formulas against the vendor's: under
    /// Conj. 8.4 the accumulators' term takes the list size and binds the k1 stage (78.1; it was
    /// the query term's 84.6) and every v1 instance; the proven list size L+ is 70, not 26, and
    /// the folds' share of the batching factor is not ground by site B (proven m = 16: 49.3).
    #[test]
    fn verifier_counts() {
        let k1 = Protocol::from(&StarkParams::K1);
        let f3 = |f: &Figures| {
            format!(
                "{:.3} / {:.3} / {:.3} / {:.3} (m={})",
                f.toy, f.conj, f.proven, f.proven_best, f.best_m
            )
        };
        assert_eq!(
            f3(&figures(&REC, &k1, 17)),
            "99.874 / 78.118 / 49.309 / 62.019 (m=3)"
        );
        assert_eq!(
            f3(&figures_counted(&REC, &k1, 17, Counts::Vendor)),
            "99.874 / 84.824 / 49.522 / 62.045 (m=3)"
        );
        let bits = |t: f64| format!("{:.2}", -t.log2());
        let conj = Regime::Conjectured { m: 16.0 };
        let proven = Regime::Proven { m: 16.0 };
        let (cv, cw) = (
            terms::<f64>(&REC, &k1, 17, conj),
            terms_counted::<f64>(&REC, &k1, 17, conj, Counts::Vendor),
        );
        let (pv, pw) = (
            terms::<f64>(&REC, &k1, 17, proven),
            terms_counted::<f64>(&REC, &k1, 17, proven, Counts::Vendor),
        );
        assert_eq!(
            (bits(cw.ali), bits(cv.ali)),
            ("90.96".into(), "87.51".into())
        );
        assert_eq!(
            (bits(pw.ali), bits(pv.ali)),
            ("111.58".into(), "106.70".into())
        );
        assert_eq!(
            (bits(pw.deep), bits(pv.deep)),
            ("107.61".into(), "106.18".into())
        );
        assert_eq!(
            (bits(pw.batch), bits(pv.batch)),
            ("49.52".into(), "49.43".into())
        );
        // The folds' share, unground: 0.0588 of the proximity-gap error under the proven bound,
        // 1/2 under Conj. 8.4.
        assert_eq!(
            (bits(pv.fold), bits(cv.fold)),
            ("52.99".into(), "87.58".into())
        );
        assert_eq!(cv.binding().0, "plonk");
        assert_eq!(pv.binding().0, "batch");
        // The accumulators' term: 103.46 bits with no list size (the toy regime and the vendor's
        // form), 78.14 with Conj. 8.4's, 97.33 with the proven one's.
        let toy = terms::<f64>(&REC, &k1, 17, Regime::Toy);
        assert_eq!(bits(toy.plonk), "103.46");
        assert_eq!(
            (bits(cw.plonk), bits(pw.plonk)),
            ("103.46".into(), "103.46".into())
        );
        assert_eq!(
            (bits(cv.plonk), bits(pv.plonk)),
            ("78.14".into(), "97.33".into())
        );
        // Unchanged: site A's DEEP term, the ALI term and the query term under Conj. 8.4.
        assert_eq!(bits(cv.deep), "86.98");
        assert_eq!(bits(cv.ali), "87.51");
        assert_eq!(bits(cv.query), "85.58");

        let v1 = Protocol::from(&StarkParams::V1);
        assert_eq!(
            f3(&figures(&RV, &v1, 22)),
            "95.300 / 66.942 / 37.534 / 44.241 (m=7)"
        );
        assert_eq!(
            f3(&figures(&REC, &v1, 18)),
            "99.759 / 77.446 / 45.949 / 46.767 (m=12)"
        );
    }

    /// The proven list size: the smallest Guruswami-Sudan multiplicity m+ whose agreement bound
    /// `sqrt(rho+)·(1 + 1/(2m+))` the FRI agreement meets, and `L+ = (m+ + 1/2)/sqrt(rho+)`:
    /// 70 at m = 16 and 18 at m = 3 for the k1 stage (the vendor's form gives 26 and 10).
    #[test]
    fn proven_list_size() {
        let k1 = Protocol::from(&StarkParams::K1);
        let ext = (baby_bear::P as f64).powi(EXT_SIZE as i32);
        let l_plus = |m: f64, counts| {
            let t = terms_counted::<f64>(&REC, &k1, 17, Regime::Proven { m }, counts);
            let ali_count = match counts {
                Counts::Verifier => REC.mix_degree,
                Counts::Vendor => REC.n_trace_polys(),
            };
            t.ali * ext / ali_count as f64
        };
        let rho_plus = ((1u64 << 17) + 6) as f64 / (16u64 << 17) as f64;
        for (m, want, vendor) in [(16.0, 70.0, 26.0), (3.0, 18.0, 10.0)] {
            let alpha = (1.0 + 1.0 / (2.0 * m)) * (1.0f64 / 16.0).sqrt();
            let m_plus = (1.0 / (2.0 * (alpha / rho_plus.sqrt() - 1.0))).ceil();
            // The agreement bound of m+ is met, and m+ - 1's is not.
            assert!(rho_plus.sqrt() * (1.0 + 1.0 / (2.0 * m_plus)) <= alpha);
            assert!(rho_plus.sqrt() * (1.0 + 1.0 / (2.0 * (m_plus - 1.0))) > alpha);
            assert!(((m_plus + 0.5) / rho_plus.sqrt() - want).abs() < 0.5);
            assert!((l_plus(m, Counts::Verifier) - want).abs() < 0.5, "m = {m}");
            assert!((l_plus(m, Counts::Vendor) - vendor).abs() < 0.5, "m = {m}");
        }
    }

    /// The folds' share of the batched-FRI error, `Σ_i (l_i - 1)/(l_0⋯l_i)^2`: 0.0588 for the
    /// k1 stage's arities 16, 16, 8, at most 1/2 for any arities.
    #[test]
    fn fold_share() {
        let k1 = Protocol::from(&StarkParams::K1);
        let share = k1.fold_share(1 << 17);
        assert!((share - (15.0 / 256.0 + 15.0 / 65_536.0 + 7.0 / 4_194_304.0)).abs() < 1e-15);
        assert_eq!(format!("{share:.6}"), "0.058824");
        let v1 = Protocol::from(&StarkParams::V1);
        for po2 in 13..=24 {
            assert!(v1.fold_share(1 << po2) <= 0.5);
            assert!(k1.fold_share(1 << po2) <= 0.5);
        }
        let halving = Protocol {
            fri_arities: &[2],
            fri_stop_degree: 1,
            ..k1
        };
        assert!(halving.fold_share(1 << 20) <= 0.5);
        assert!(halving.fold_share(1 << 20) > 0.33);
    }

    /// N6 prints the stage's small-field toy as `17 · -log2(α*(1/16, 31)) + 32` = 95.6: the
    /// query term alone with log2|S| rounded to 31. pq-bits keeps the other toy terms and uses
    /// log2 p = 30.907, which gives 95.547 (95.5); this test pins both readings.
    #[test]
    fn small_field_definitions() {
        let n6 =
            |q: usize, pw: u32, r: f64| q as f64 * -small_field_alpha(r, 31.0).log2() + pw as f64;
        assert_eq!(tenth(n6(17, 32, 1.0 / 16.0)), "95.6");
        assert_eq!(tenth(n6(38, 24, 0.25)), "94.3");
        let k1 = Protocol::from(&StarkParams::K1);
        let sf = small_field_toy(&REC, &k1, 17, log2_p());
        assert_eq!(format!("{sf:.3}"), "95.547");
        // rv32im po2 22: 92.3 over p, 95.2 over p^4 (the plan's T-Conj range ≈92.3–95.2).
        let v1 = Protocol::from(&StarkParams::V1);
        assert_eq!(tenth(small_field_toy(&RV, &v1, 22, log2_p())), "92.3");
        assert_eq!(tenth(small_field_toy(&RV, &v1, 22, 4.0 * log2_p())), "95.2");
    }

    /// The figures do not depend on the float type: f32 and f64 agree to 0.01 bit at every
    /// point the end-to-end minimum ranges over (the vendor's own calculator runs in f32).
    #[test]
    fn f32_agrees_with_f64() {
        let v1 = Protocol::from(&StarkParams::V1);
        let k1 = Protocol::from(&StarkParams::K1);
        let mut points = vec![(REC, k1, 17), (REC, v1, 18)];
        points.extend((14..=22).map(|p| (RV, v1, p)));
        points.extend((14..=18).map(|p| (KEC, v1, p)));
        for (c, p, po2) in points {
            for (r32, r64) in [
                (Regime::Toy, Regime::Toy),
                (
                    Regime::Conjectured { m: 16.0 },
                    Regime::Conjectured { m: 16.0 },
                ),
                (Regime::Proven { m: 16.0 }, Regime::Proven { m: 16.0 }),
                (Regime::Proven { m: 3.0 }, Regime::Proven { m: 3.0 }),
            ] {
                let a = terms::<f32>(&c, &p, po2, r32).bits() as f64;
                let b = terms::<f64>(&c, &p, po2, r64).bits();
                assert!(
                    (a - b).abs() < 0.01,
                    "{} po2 {po2} {r64:?}: {a} vs {b}",
                    c.name
                );
            }
        }
    }

    #[test]
    fn eta_literal_is_the_vendors() {
        assert_eq!(<f32 as Real>::ETA.to_bits(), 0.05f32.to_bits());
        assert_eq!(<f32 as Real>::from_f64(0.05).to_bits(), 0.05f32.to_bits());
    }

    #[test]
    fn protocol_arities_match_stark_params() {
        for p in [StarkParams::V1, StarkParams::K1] {
            for po2 in 13..=24 {
                assert_eq!(
                    Protocol::from(&p).fri_round_arities(1 << po2),
                    p.fri_round_arities(1 << po2)
                );
            }
        }
        // As the vendor counts rounds (`num_folding_rounds`): fold 16 while degree > 256.
        let v1 = Protocol::from(&StarkParams::V1);
        assert_eq!(v1.fri_round_arities(1 << 22).iter().sum::<usize>(), 64);
        assert_eq!(v1.fri_round_arities(1 << 16).iter().sum::<usize>(), 32);
        assert_eq!(v1.fri_round_arities(1 << 17).iter().sum::<usize>(), 48);
        assert_eq!(
            Protocol::from(&StarkParams::K1).fri_round_arities(1 << 17),
            [16, 16, 8]
        );
    }
}
