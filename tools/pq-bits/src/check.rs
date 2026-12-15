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

//! The figures' summary, the label, and the CI check.
//!
//! `pq-bits check` fails when:
//! * a label number exceeds the floor of its exact figure (the label would overclaim), or the
//!   floor rose above it (the label must be re-issued);
//! * a pinned constant changed (protocol parameters, tap-derived circuit parameters, the
//!   constraint files' counts, po2s, control roots and ID counts, the vendor calculator's
//!   constants), or a circuit's constraint degree exceeds what the check polynomial holds;
//! * a figure changed at 0.1 bit, a term of the k1 stage or of the end-to-end instance at
//!   0.01 bit (each regime's terms, so a change to one term in one regime fails even when no
//!   figure moves), or the k1 stage binds an end-to-end figure;
//! * the port no longer reproduces the vendor's own test values bit for bit;
//! * the risc0 revision or a source defining the roots changed, or the guest library names an
//!   unconfirmed root, until the assumption-root list is re-confirmed and [CONFIRMED] updated;
//! * a source of the verifier the figures model changed ([inputs::VERIFIER_SOURCES]), until the
//!   model is re-checked against it and [CONFIRMED] updated.
//!
//! `pq-bits pins` prints the current values in the form of the tables below.

use risc0_circuit_keccak::{KECCAK_CONTROL_IDS, KECCAK_CONTROL_ROOT, KECCAK_PO2_RANGE};
use risc0_circuit_recursion::{
    control_id::{ALLOWED_CONTROL_IDS, ALLOWED_CONTROL_ROOT, MIN_LIFT_PO2},
    control_id_keccak256::KECCAK_IDENTITY_PO2,
};
use risc0_zkp::params::StarkParams;

use crate::{
    inputs::{self, CircuitId, InputError, ProtocolId, Row},
    model::{self, tenth, Figures},
};

/// The risc0 revision whose assumption-root list was last confirmed (CRY): the release and
/// circuit versions, the digest of [inputs::ROOT_SOURCES] and the roots the guest library names.
/// Update only after re-confirming that list for the new revision.
pub struct Confirmed {
    /// `[workspace.metadata.release-version] version`.
    pub risc0: &'static str,
    /// The circuit crates' pinned version.
    pub circuits: &'static str,
    /// [inputs::root_sources_sha256].
    pub root_sources_sha256: &'static str,
    /// [inputs::verifier_sources_sha256]: the verifier the figures' protocol model was last
    /// checked against.
    pub verifier_sources_sha256: &'static str,
    /// The `*_CONTROL_ROOT` constants the guest library names.
    pub assumption_roots: &'static [&'static str],
}

/// See [Confirmed].
pub const CONFIRMED: Confirmed = Confirmed {
    risc0: "3.1.0",
    circuits: "4.1.0",
    root_sources_sha256: "20ffe9ac45a3976594986c480c455b16d5066cdd1699c2a64a154a05d620ad0c",
    verifier_sources_sha256: "0f2662dae9c588722d2136aaeda55b0432e9358cab6377bb20b3f412244aec22",
    assumption_roots: &["ALLOWED_CONTROL_ROOT", "KECCAK_CONTROL_ROOT"],
};

/// The vendor's soundness test values (`risc0/zkvm/src/host/server/prove/tests.rs`, module
/// `soundness`): rv32im at `DEFAULT_SEGMENT_LIMIT_PO2` = 20 under `StarkParams::V1`, in f32:
/// (proven, conjectured_strict, toy_model).
pub const VENDOR_TEST_PO2: usize = 20;
/// See [VENDOR_TEST_PO2].
pub const VENDOR_TEST_VALUES: (f32, f32, f32) = (41.56704, 74.87678, 97.14198);

/// The label's numbers: each end-to-end figure floored to the whole bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelNumbers {
    /// Toy.
    pub toy: u32,
    /// Toy after the small-field correction over the base field (lower end).
    pub small_field: u32,
    /// Toy after the small-field correction over the extension field (upper end).
    pub small_field_ext: u32,
    /// Conjecture 8.4.
    pub conj: u32,
    /// Proven (m = 16).
    pub proven: u32,
}

/// The issued label numbers (`risc0-full-plan.md` §8).
pub const LABEL: LabelNumbers = LabelNumbers {
    toy: 95,
    small_field: 92,
    small_field_ext: 95,
    conj: 66,
    proven: 37,
};

/// The label text (§8) with `n`.
pub fn label_text(n: &LabelNumbers) -> String {
    format!(
        "hash-based (Poseidon2-BabyBear and Keccak-256, modelled as random oracles): no \
         elliptic-curve or pairing assumption on the verification path; classical ≈{} toy \
         (upper estimate; ≈{}–{} after small-field corrections) / ≈{} conj. / ≈{} proven bits \
         per stage (composition not proven); roughly half against a quantum adversary",
        n.toy, n.small_field, n.small_field_ext, n.conj, n.proven
    )
}

/// The pinned constants (`pq-bits pins` prints the current ones).
pub const PINNED_CONSTANTS: &[(&str, &str)] = &[
    ("v1.info", "RISC0_STARK:v1__"),
    ("v1.lde_inv_rate", "4"),
    ("v1.queries", "50"),
    ("v1.pow_bits (query, A, B)", "0, 0, 0"),
    ("v1.fri_arities", "[16]"),
    ("v1.fri_stop_degree", "256"),
    ("k1.info", "RISC0_STARK:k1__"),
    ("k1.lde_inv_rate", "16"),
    ("k1.queries", "17"),
    ("k1.pow_bits (query, A, B)", "32, 8, 8"),
    ("k1.fri_arities", "[16, 16, 8]"),
    ("k1.fri_stop_degree", "64"),
    ("k1.fri_round_arities(2^KECCAK_IDENTITY_PO2)", "[16, 16, 8]"),
    (
        "circuit recursion (accum, code, data, biggest combo)",
        "12, 23, 128, 6",
    ),
    (
        "circuit rv32im (accum, code, data, biggest combo)",
        "103, 1, 211, 6",
    ),
    (
        "circuit keccak (accum, code, data, biggest combo)",
        "1, 1, 1096, 4",
    ),
    (
        "circuit recursion (poly_mix degree, batched polynomials, constraint degree)",
        "1779, 179, 5",
    ),
    (
        "circuit rv32im (poly_mix degree, batched polynomials, constraint degree)",
        "8009, 331, 5",
    ),
    (
        "circuit keccak (poly_mix degree, batched polynomials, constraint degree)",
        "15941, 1114, 5",
    ),
    (
        "circuit recursion (constraints reading the accumulator mix, degree in it, degree sum)",
        "80, 3, 188",
    ),
    (
        "circuit rv32im (constraints reading the accumulator mix, degree in it, degree sum)",
        "151, 31, 524",
    ),
    (
        "circuit keccak (constraints reading the accumulator mix, degree in it, degree sum)",
        "0, 0, 0",
    ),
    ("KECCAK_IDENTITY_PO2", "17"),
    ("RECURSION_PO2 (risc0-zkvm)", "18"),
    ("RECURSION_PO2 (risc0-circuit-keccak)", "18"),
    ("MIN_LIFT_PO2", "14"),
    (
        "ALLOWED_CONTROL_ROOT",
        "e6feef13db7aed4a731c7b0852de1f5c89b137726073f625d05333184d3a551d",
    ),
    ("ALLOWED_CONTROL_IDS", "27"),
    (
        "KECCAK_CONTROL_ROOT",
        "abd93866a6878528f29ffc6ea6d9e428cc9ad020a540dd11f1d45e5e9bb6db71",
    ),
    ("KECCAK_CONTROL_IDS", "5"),
    ("KECCAK_PO2_RANGE", "14..=18"),
    ("calculator (max_degree, vendor m, eta)", "5, 16, 0.05"),
    ("Johnson m search", "3..=399"),
];

/// The pinned figures at 0.1 bit (`pq-bits pins` prints the current ones).
pub const PINNED_FIGURES: &[(&str, &str)] = &[
    ("recursion po2 17 k1", "99.9 | 95.5 (98.9) | 78.1 | 49.3 | 62.0 (m=3)"),
    ("recursion po2 18 v1", "99.8 | 92.5 (98.0) | 77.4 | 45.9 | 46.8 (m=12)"),
    ("rv32im po2 14 v1", "99.9 | 92.5 (98.1) | 82.5 | 47.8 | 48.1 (m=21)"),
    ("rv32im po2 15 v1", "99.7 | 92.5 (98.0) | 80.7 | 47.7 | 47.8 (m=18)"),
    ("rv32im po2 16 v1", "99.5 | 92.5 (98.0) | 78.8 | 47.4 | 47.4 (m=16)"),
    ("rv32im po2 17 v1", "99.2 | 92.4 (97.8) | 76.9 | 46.7 | 47.0 (m=13)"),
    ("rv32im po2 18 v1", "98.6 | 92.4 (97.6) | 74.9 | 45.3 | 46.6 (m=12)"),
    ("rv32im po2 19 v1", "98.0 | 92.4 (97.2) | 72.9 | 43.5 | 46.1 (m=10)"),
    ("rv32im po2 20 v1", "97.1 | 92.4 (96.7) | 70.9 | 41.5 | 45.5 (m=9)"),
    ("rv32im po2 21 v1", "96.2 | 92.4 (96.0) | 68.9 | 39.5 | 44.9 (m=8)"),
    ("rv32im po2 22 v1", "95.3 | 92.3 (95.2) | 66.9 | 37.5 | 44.2 (m=7)"),
    ("keccak po2 14 v1", "100.0 | 92.5 (98.1) | 81.0 | 47.7 | 47.8 (m=18)"),
    ("keccak po2 15 v1", "100.0 | 92.5 (98.1) | 80.0 | 47.5 | 47.5 (m=16)"),
    ("keccak po2 16 v1", "100.0 | 92.5 (98.1) | 78.9 | 46.8 | 47.1 (m=14)"),
    ("keccak po2 17 v1", "100.0 | 92.5 (98.1) | 77.9 | 45.5 | 46.6 (m=12)"),
    ("keccak po2 18 v1", "100.0 | 92.5 (98.1) | 76.7 | 43.7 | 46.1 (m=10)"),
    ("recursion po2 17 k1, query PoW not checked", "68.0 | 63.6 (66.9) | 53.6 | 33.2 | 33.7 (m=45)"),
    ("recursion po2 17 k1, site A PoW not checked", "99.9 | 95.5 (98.9) | 77.5 | 49.3 | 62.0 (m=3)"),
    ("recursion po2 17 k1, site B PoW not checked", "99.9 | 95.5 (98.9) | 77.6 | 41.4 | 57.0 (m=3)"),
    ("recursion po2 17 k1 terms, Conj. 8.4", "plonk 78.14 | batch 87.35 | fold 87.58 | query 85.58 | deep 86.98 | ali 87.51"),
    ("recursion po2 17 k1 terms, proven (m=16)", "plonk 97.33 | batch 49.43 | fold 52.99 | query 65.25 | deep 106.18 | ali 106.70"),
    ("recursion po2 17 k1 terms, proven (best m)", "plonk 99.29 | batch 65.09 | fold 68.65 | query 62.22 | deep 108.14 | ali 108.66"),
    ("rv32im po2 22 v1 terms, Conj. 8.4", "plonk 67.03 | batch 76.57 | fold 85.54 | query 86.85 | deep 70.98 | ali 82.34"),
    ("rv32im po2 22 v1 terms, proven (m=16)", "plonk 90.23 | batch 37.54 | fold 49.99 | query 47.78 | deep 94.18 | ali 105.53"),
    ("rv32im po2 22 v1 terms, proven (best m)", "plonk 91.27 | batch 45.50 | fold 57.95 | query 45.02 | deep 95.22 | ali 106.57"),
    ("end to end", "toy 95.3 (rv32im po2 22 v1); small-field toy (p) 92.3 (rv32im po2 22 v1); small-field toy (p^4) 95.2 (rv32im po2 22 v1); Conj. 8.4 66.9 (rv32im po2 22 v1); proven (m=16) 37.5 (rv32im po2 22 v1); proven (best m) 44.2 (rv32im po2 22 v1)"),
];

/// One figure line: toy | small-field over p (over p^4) | Conj. 8.4 | proven m=16 | best m.
pub fn figure_line(f: &Figures) -> String {
    format!(
        "{} | {} ({}) | {} | {} | {} (m={})",
        tenth(f.toy),
        tenth(f.toy_small_field),
        tenth(f.toy_small_field_ext),
        tenth(f.conj),
        tenth(f.proven),
        tenth(f.proven_best),
        f.best_m
    )
}

/// The terms of `row` at 0.01 bit in each list-decoding regime (Conjecture 8.4 and proven at
/// m = 16 and at the best m): one pinned line per regime.
pub fn term_lines(row: &Row) -> Vec<(String, String)> {
    let c = row.instance.circuit.circuit().unwrap();
    let p = row.instance.protocol.protocol();
    let m = model::VENDOR_M as f64;
    [
        ("Conj. 8.4", model::Regime::Conjectured { m }),
        ("proven (m=16)", model::Regime::Proven { m }),
        (
            "proven (best m)",
            model::Regime::Proven {
                m: row.figures.best_m as f64,
            },
        ),
    ]
    .into_iter()
    .map(|(name, regime)| {
        let t = model::terms::<f64>(&c, &p, row.instance.po2, regime);
        let terms: Vec<String> = t
            .named()
            .iter()
            .filter(|(_, v)| *v > 0.0)
            .map(|(n, v)| format!("{n} {:.2}", -v.log2()))
            .collect();
        (
            format!("{} terms, {name}", row.instance.key()),
            terms.join(" | "),
        )
    })
    .collect()
}

/// Which figure of [Figures].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    /// Toy.
    Toy,
    /// Small-field toy over p.
    SmallField,
    /// Small-field toy over p^4.
    SmallFieldExt,
    /// Conjecture 8.4.
    Conj,
    /// Proven, m = 16.
    Proven,
    /// Proven, best m.
    ProvenBest,
}

impl Which {
    /// Every figure.
    pub const ALL: [Which; 6] = [
        Self::Toy,
        Self::SmallField,
        Self::SmallFieldExt,
        Self::Conj,
        Self::Proven,
        Self::ProvenBest,
    ];

    /// Name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Toy => "toy",
            Self::SmallField => "small-field toy (p)",
            Self::SmallFieldExt => "small-field toy (p^4)",
            Self::Conj => "Conj. 8.4",
            Self::Proven => "proven (m=16)",
            Self::ProvenBest => "proven (best m)",
        }
    }

    /// The value in `f`.
    pub fn of(self, f: &Figures) -> f64 {
        match self {
            Self::Toy => f.toy,
            Self::SmallField => f.toy_small_field,
            Self::SmallFieldExt => f.toy_small_field_ext,
            Self::Conj => f.conj,
            Self::Proven => f.proven,
            Self::ProvenBest => f.proven_best,
        }
    }
}

/// Every figure of every instance, the k1 stage's ablations and the end-to-end minima.
pub struct Summary {
    /// One row per instance (the k1 stage first).
    pub rows: Vec<Row>,
    /// The k1 stage with one proof-of-work check left out: (which, figures).
    pub k1_ablations: Vec<(&'static str, Figures)>,
    /// Per figure: the minimum over the rows and the instance that attains it.
    pub end_to_end: Vec<(Which, f64, String)>,
}

impl Summary {
    /// Computes everything from the inputs.
    pub fn new() -> Result<Self, InputError> {
        let rows = inputs::rows()?;
        let k1 = &rows[0];
        let c = k1.instance.circuit.circuit()?;
        let k1p = ProtocolId::K1.protocol();
        let k1_ablations = [
            ("query PoW not checked", k1p.without_query_pow()),
            ("site A PoW not checked", k1p.without_site_a_pow()),
            ("site B PoW not checked", k1p.without_site_b_pow()),
        ]
        .into_iter()
        .map(|(n, p)| (n, model::figures(&c, &p, k1.instance.po2)))
        .collect();
        let end_to_end = Which::ALL
            .iter()
            .map(|&w| {
                let r = rows
                    .iter()
                    .min_by(|a, b| w.of(&a.figures).partial_cmp(&w.of(&b.figures)).unwrap())
                    .unwrap();
                (w, w.of(&r.figures), r.instance.key())
            })
            .collect();
        Ok(Self {
            rows,
            k1_ablations,
            end_to_end,
        })
    }

    /// The end-to-end value of `w`.
    pub fn e2e(&self, w: Which) -> f64 {
        self.end_to_end.iter().find(|e| e.0 == w).unwrap().1
    }

    /// The label numbers the figures give.
    pub fn label_numbers(&self) -> LabelNumbers {
        let fl = |w| self.e2e(w).floor() as u32;
        LabelNumbers {
            toy: fl(Which::Toy),
            small_field: fl(Which::SmallField),
            small_field_ext: fl(Which::SmallFieldExt),
            conj: fl(Which::Conj),
            proven: fl(Which::Proven),
        }
    }

    /// The figure lines as pinned in [PINNED_FIGURES].
    pub fn figure_pins(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = self
            .rows
            .iter()
            .map(|r| (r.instance.key(), figure_line(&r.figures)))
            .collect();
        for (n, f) in &self.k1_ablations {
            out.push((format!("recursion po2 17 k1, {n}"), figure_line(f)));
        }
        for key in ["recursion po2 17 k1", "rv32im po2 22 v1"] {
            let r = self.rows.iter().find(|r| r.instance.key() == key).unwrap();
            out.extend(term_lines(r));
        }
        let e2e = self
            .end_to_end
            .iter()
            .map(|(w, v, at)| format!("{} {} ({at})", w.name(), tenth(*v)))
            .collect::<Vec<_>>()
            .join("; ");
        out.push(("end to end".into(), e2e));
        out
    }
}

/// The current values of the pinned constants.
pub fn constants() -> Result<Vec<(String, String)>, InputError> {
    let mut out = Vec::new();
    let mut put = |k: String, v: String| out.push((k, v));
    for p in [ProtocolId::V1, ProtocolId::K1] {
        let s = p.params();
        let n = match p {
            ProtocolId::V1 => "v1",
            ProtocolId::K1 => "k1",
        };
        put(format!("{n}.info"), p.info());
        put(format!("{n}.lde_inv_rate"), s.lde_inv_rate.to_string());
        put(format!("{n}.queries"), s.queries.to_string());
        put(
            format!("{n}.pow_bits (query, A, B)"),
            format!(
                "{}, {}, {}",
                s.query_pow_bits, s.site_a_pow_bits, s.site_b_pow_bits
            ),
        );
        put(format!("{n}.fri_arities"), format!("{:?}", s.fri_arities));
        put(
            format!("{n}.fri_stop_degree"),
            s.fri_stop_degree.to_string(),
        );
    }
    put(
        "k1.fri_round_arities(2^KECCAK_IDENTITY_PO2)".into(),
        format!(
            "{:?}",
            StarkParams::K1.fri_round_arities(1 << KECCAK_IDENTITY_PO2)
        ),
    );
    for c in CircuitId::ALL {
        let x = c.circuit()?;
        put(
            format!("circuit {} (accum, code, data, biggest combo)", c.name()),
            format!(
                "{}, {}, {}, {}",
                x.w_accum, x.w_code, x.w_data, x.biggest_combo
            ),
        );
    }
    for c in CircuitId::ALL {
        let x = c.circuit()?;
        put(
            format!(
                "circuit {} (poly_mix degree, batched polynomials, constraint degree)",
                c.name()
            ),
            format!("{}, {}, {}", x.mix_degree, x.batched_polys(), x.max_degree),
        );
    }
    for c in CircuitId::ALL {
        let k = c.constraints()?;
        put(
            format!(
                "circuit {} (constraints reading the accumulator mix, degree in it, degree sum)",
                c.name()
            ),
            format!(
                "{}, {}, {}",
                k.accum_constraints, k.accum_degree, k.accum_degree_sum
            ),
        );
    }
    put(
        "KECCAK_IDENTITY_PO2".into(),
        KECCAK_IDENTITY_PO2.to_string(),
    );
    put(
        "RECURSION_PO2 (risc0-zkvm)".into(),
        inputs::zkvm_recursion_po2()?.to_string(),
    );
    put(
        "RECURSION_PO2 (risc0-circuit-keccak)".into(),
        risc0_circuit_keccak::RECURSION_PO2.to_string(),
    );
    put("MIN_LIFT_PO2".into(), MIN_LIFT_PO2.to_string());
    put(
        "ALLOWED_CONTROL_ROOT".into(),
        ALLOWED_CONTROL_ROOT.to_string(),
    );
    put(
        "ALLOWED_CONTROL_IDS".into(),
        ALLOWED_CONTROL_IDS.len().to_string(),
    );
    put(
        "KECCAK_CONTROL_ROOT".into(),
        KECCAK_CONTROL_ROOT.to_string(),
    );
    put(
        "KECCAK_CONTROL_IDS".into(),
        KECCAK_CONTROL_IDS.len().to_string(),
    );
    put(
        "KECCAK_PO2_RANGE".into(),
        format!("{}..={}", KECCAK_PO2_RANGE.start(), KECCAK_PO2_RANGE.end()),
    );
    put(
        "calculator (max_degree, vendor m, eta)".into(),
        format!("{}, {}, 0.05", model::MAX_DEGREE, model::VENDOR_M),
    );
    put(
        "Johnson m search".into(),
        format!("{}..={}", model::JOHNSON_M_MIN, model::JOHNSON_M_MAX),
    );
    Ok(out)
}

fn compare(
    kind: &str,
    pinned: &[(&str, &str)],
    live: &[(String, String)],
    fails: &mut Vec<String>,
) {
    for (k, v) in live {
        match pinned.iter().find(|(pk, _)| pk == k) {
            Some((_, pv)) if pv == v => {}
            Some((_, pv)) => fails.push(format!("{kind} changed: {k}: pinned `{pv}`, now `{v}`")),
            None => fails.push(format!("{kind} not pinned: {k} = `{v}`")),
        }
    }
    for (pk, _) in pinned {
        if !live.iter().any(|(k, _)| k == pk) {
            fails.push(format!("{kind} pinned but gone: {pk}"));
        }
    }
}

/// A label number never exceeds the floor of its exact figure, and is re-issued when the floor
/// rises.
pub fn label_failures(issued: &LabelNumbers, summary: &Summary) -> Vec<String> {
    let floors = summary.label_numbers();
    let mut fails = Vec::new();
    for (name, issued, floor, w) in [
        ("toy", issued.toy, floors.toy, Which::Toy),
        (
            "small-field (p)",
            issued.small_field,
            floors.small_field,
            Which::SmallField,
        ),
        (
            "small-field (p^4)",
            issued.small_field_ext,
            floors.small_field_ext,
            Which::SmallFieldExt,
        ),
        ("Conj. 8.4", issued.conj, floors.conj, Which::Conj),
        ("proven", issued.proven, floors.proven, Which::Proven),
    ] {
        let exact = summary.e2e(w);
        if issued > floor {
            fails.push(format!(
                "label number above its floor: {name} label {issued}, exact figure {exact:.2}"
            ));
        } else if issued < floor {
            fails.push(format!(
                "label changed: {name} floor is now {floor} (exact {exact:.2}), label says {issued}"
            ));
        }
    }
    fails
}

/// The current revision, as [Confirmed] records it.
pub struct Revision {
    /// (release version, circuit version).
    pub versions: (String, String),
    /// [inputs::root_sources_sha256].
    pub root_sources_sha256: String,
    /// [inputs::verifier_sources_sha256].
    pub verifier_sources_sha256: String,
    /// The roots [inputs::assumption_roots] lists.
    pub listed: Vec<String>,
    /// The roots the guest library names.
    pub guest_named: Vec<String>,
}

/// The revision gate: fails until `confirmed` records `current`.
pub fn revision_failures(confirmed: &Confirmed, current: &Revision) -> Vec<String> {
    let mut fails = Vec::new();
    let (risc0, circuits) = &current.versions;
    if risc0 != confirmed.risc0 || circuits != confirmed.circuits {
        fails.push(format!(
            "risc0 revision changed ({risc0}, circuits {circuits}; confirmed {}, {}): re-confirm \
             the assumption-root list, then update CONFIRMED",
            confirmed.risc0, confirmed.circuits
        ));
    }
    if current.root_sources_sha256 != confirmed.root_sources_sha256 {
        fails.push(format!(
            "a source defining the roots changed (sha256 {}): re-confirm the assumption-root \
             list, then update CONFIRMED",
            current.root_sources_sha256
        ));
    }
    if current.verifier_sources_sha256 != confirmed.verifier_sources_sha256 {
        fails.push(format!(
            "a source of the verifier the figures model changed (sha256 {}): re-check the \
             protocol model against it (the proof-of-work sites and bits, the queries, the FRI \
             arities and folds, the DEEP and batching draws), then update CONFIRMED",
            current.verifier_sources_sha256
        ));
    }
    if current.listed != confirmed.assumption_roots {
        fails.push(format!(
            "assumption roots {:?} differ from the confirmed list",
            current.listed
        ));
    }
    if current.guest_named != confirmed.assumption_roots {
        fails.push(format!(
            "the guest library names {:?}, confirmed {:?}: classify the new root",
            current.guest_named, confirmed.assumption_roots
        ));
    }
    fails
}

/// Every check; the failures, empty when all pass.
pub fn run() -> Vec<String> {
    let mut fails = Vec::new();
    let summary = match Summary::new() {
        Ok(s) => s,
        Err(e) => return vec![format!("inputs: {e}")],
    };

    fails.extend(label_failures(&LABEL, &summary));

    match constants() {
        Ok(c) => compare("constant", PINNED_CONSTANTS, &c, &mut fails),
        Err(e) => fails.push(format!("constants: {e}")),
    }
    // The model's degree bound holds every circuit's constraints.
    for c in CircuitId::ALL {
        match c.circuit() {
            Ok(x) if x.max_degree > model::MAX_DEGREE => fails.push(format!(
                "circuit {} has constraints of degree {}, above MAX_DEGREE {}",
                c.name(),
                x.max_degree,
                model::MAX_DEGREE
            )),
            Ok(_) => {}
            Err(e) => fails.push(format!("circuit {}: {e}", c.name())),
        }
    }
    compare("figure", PINNED_FIGURES, &summary.figure_pins(), &mut fails);
    for (w, _, at) in &summary.end_to_end {
        if at.ends_with(" k1") {
            fails.push(format!(
                "the k1 stage binds the end-to-end {} figure: its parameters must be raised",
                w.name()
            ));
        }
    }

    // The port is the vendor's calculator.
    match CircuitId::Rv32im.circuit() {
        Ok(rv) => {
            let got = model::vendor_f32(&rv, VENDOR_TEST_PO2);
            if got != VENDOR_TEST_VALUES {
                fails.push(format!(
                    "vendor test values not reproduced: {got:?} vs {VENDOR_TEST_VALUES:?}"
                ));
            }
        }
        Err(e) => fails.push(format!("rv32im taps: {e}")),
    }

    // The risc0 revision and the assumption-root list.
    match (
        inputs::release_versions(),
        inputs::guest_named_roots(&inputs::guest_dir()),
    ) {
        (Ok(versions), Ok(named)) => {
            let current = Revision {
                versions,
                root_sources_sha256: inputs::root_sources_sha256(),
                verifier_sources_sha256: inputs::verifier_sources_sha256(),
                listed: inputs::assumption_roots()
                    .iter()
                    .map(|r| r.name.to_string())
                    .collect(),
                guest_named: named.into_iter().collect(),
            };
            fails.extend(revision_failures(&CONFIRMED, &current));
        }
        (Err(e), _) => fails.push(format!("release versions: {e}")),
        (_, Err(e)) => fails.push(format!("guest library: {e}")),
    }
    fails
}

/// The pin tables and the confirmed digest as Rust source, for review and update.
pub fn pins() -> Result<String, InputError> {
    let summary = Summary::new()?;
    let mut s = String::new();
    s += "pub const PINNED_CONSTANTS: &[(&str, &str)] = &[\n";
    for (k, v) in constants()? {
        s += &format!("    ({k:?}, {v:?}),\n");
    }
    s += "];\n\npub const PINNED_FIGURES: &[(&str, &str)] = &[\n";
    for (k, v) in summary.figure_pins() {
        s += &format!("    ({k:?}, {v:?}),\n");
    }
    s += "];\n\n";
    let (risc0, circuits) = inputs::release_versions()?;
    s += &format!(
        "risc0 {risc0}, circuits {circuits}, root sources sha256 {}, verifier sources sha256 {}\n",
        inputs::root_sources_sha256(),
        inputs::verifier_sources_sha256()
    );
    let n = summary.label_numbers();
    s += &format!("label numbers (floors): {n:?}\n");
    Ok(s)
}

/// Every term of every instance in bits (`-log2`), per regime: the structure behind each figure.
pub fn terms_table() -> Result<String, InputError> {
    let summary = Summary::new()?;
    let m = model::VENDOR_M as f64;
    let mut s = String::from(
        "bits per term (-log2); toy: plonk, constraints, query; Conj. 8.4 and proven (m=16): plonk, \
         batch, fold, query, deep, ali\n",
    );
    for r in &summary.rows {
        let c = r.instance.circuit.circuit()?;
        let p = r.instance.protocol.protocol();
        s += &format!("{}\n", r.instance.key());
        for (name, regime) in [
            ("toy", model::Regime::Toy),
            ("Conj. 8.4", model::Regime::Conjectured { m }),
            ("proven", model::Regime::Proven { m }),
        ] {
            let t = model::terms::<f64>(&c, &p, r.instance.po2, regime);
            let parts: Vec<String> = t
                .named()
                .iter()
                .filter(|(_, v)| *v > 0.0)
                .map(|(n, v)| format!("{n} {:.1}", -v.log2()))
                .collect();
            s += &format!("  {name:<10} {:.1} = {}\n", t.bits(), parts.join(", "));
        }
    }
    Ok(s)
}

/// The human-readable report.
pub fn report() -> Result<String, InputError> {
    let summary = Summary::new()?;
    let mut s = String::new();
    let (risc0, circuits) = inputs::release_versions()?;
    s += &format!("pq-bits: risc0 {risc0} (circuits {circuits})\n\n");
    s += "Inputs\n";
    for p in [ProtocolId::K1, ProtocolId::V1] {
        let x = p.params();
        s += &format!(
            "  {}: rate 1/{}, {} queries, PoW query {} / A {} / B {} bits, FRI arities {:?} \
             (repeating the last) down to degree {}\n",
            p.info(),
            x.lde_inv_rate,
            x.queries,
            x.query_pow_bits,
            x.site_a_pow_bits,
            x.site_b_pow_bits,
            x.fri_arities,
            x.fri_stop_degree
        );
    }
    for c in CircuitId::ALL {
        let x = c.circuit()?;
        s += &format!(
            "  {} ({}): accum {}, code {}, data {} columns; biggest combo {}\n",
            c.name(),
            c.tap_file(),
            x.w_accum,
            x.w_code,
            x.w_data,
            x.biggest_combo
        );
        s += &format!(
            "  {} ({}): degree {} in poly_mix, {} batched polynomials, constraint degree {}\n",
            c.name(),
            c.constraint_file(),
            x.mix_degree,
            x.batched_polys(),
            x.max_degree
        );
    }
    s += &format!(
        "  inner root ALLOWED_CONTROL_ROOT {} ({} programs, root recomputed)\n",
        ALLOWED_CONTROL_ROOT,
        ALLOWED_CONTROL_IDS.len()
    );
    for r in inputs::assumption_roots() {
        s += &format!("  assumption root {} {} ({})\n", r.name, r.root, r.named_in);
    }
    s += "\nFigures in bits: toy | small-field toy over p (over p^4) | Conj. 8.4 | proven m=16 | \
          proven best m\n";
    for r in &summary.rows {
        s += &format!("  {:<22} {}\n", r.instance.key(), figure_line(&r.figures));
    }
    for (n, f) in &summary.k1_ablations {
        s += &format!(
            "  {:<22} {}   ({n})\n",
            "recursion po2 17 k1",
            figure_line(f)
        );
    }
    let k1 = &summary.rows[0];
    let c = k1.instance.circuit.circuit()?;
    let p = ProtocolId::K1.protocol();
    let m = model::VENDOR_M as f64;
    for (name, regime) in [
        ("Conj. 8.4", model::Regime::Conjectured { m }),
        ("proven", model::Regime::Proven { m }),
    ] {
        let t = model::terms::<f64>(&c, &p, k1.instance.po2, regime);
        let (term, bits) = t.binding();
        s += &format!("  k1 stage {name}: bound by the {term} term ({bits:.1} bits)\n");
    }
    s += "\nEnd to end (minimum over the instances above; per stage, composition not proven)\n";
    for (w, v, at) in &summary.end_to_end {
        let row = summary
            .rows
            .iter()
            .find(|r| &r.instance.key() == at)
            .unwrap();
        let c = row.instance.circuit.circuit()?;
        let p = row.instance.protocol.protocol();
        let regime = match w {
            Which::Toy => Some(model::Regime::Toy),
            Which::Conj => Some(model::Regime::Conjectured { m }),
            Which::Proven => Some(model::Regime::Proven { m }),
            _ => None,
        };
        let bound = regime.map_or(String::new(), |r| {
            let (term, bits) = model::terms::<f64>(&c, &p, row.instance.po2, r).binding();
            format!(", bound by the {term} term ({bits:.1})")
        });
        s += &format!("  {:<22} {} at {at}{bound}\n", w.name(), tenth(*v));
    }
    let h = |w| (summary.e2e(w) / 2.0).round();
    s += &format!(
        "  against a quantum adversary, roughly half (heuristic): ≈{} toy / ≈{} conj. / ≈{} proven\n",
        h(Which::Toy),
        h(Which::Conj),
        h(Which::Proven)
    );
    s += &format!("\nLabel\n  {}\n", label_text(&summary.label_numbers()));
    if let Ok(rv) = CircuitId::Rv32im.circuit() {
        let (pr, cj, ty) = model::vendor_f32(&rv, VENDOR_TEST_PO2);
        s += &format!(
            "\nVendor calculator (f32): rv32im po2 {VENDOR_TEST_PO2}: proven {pr}, conjectured \
             {cj}, toy {ty} (the vendor's soundness tests: {:?})\n",
            VENDOR_TEST_VALUES
        );
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CI gate passes on this checkout.
    #[test]
    fn check_passes() {
        let fails = run();
        assert!(fails.is_empty(), "{}", fails.join("\n"));
    }

    #[test]
    fn label_matches_the_plan() {
        assert_eq!(
            label_text(&LABEL),
            "hash-based (Poseidon2-BabyBear and Keccak-256, modelled as random oracles): no \
             elliptic-curve or pairing assumption on the verification path; classical ≈95 toy \
             (upper estimate; ≈92–95 after small-field corrections) / ≈66 conj. / ≈37 proven \
             bits per stage (composition not proven); roughly half against a quantum adversary"
        );
    }

    /// A changed, unpinned or vanished pin is reported.
    #[test]
    fn changed_pins_fail() {
        let mut fails = Vec::new();
        compare(
            "figure",
            &[("a", "1.0")],
            &[("a".into(), "1.1".into())],
            &mut fails,
        );
        compare("figure", &[], &[("b".into(), "2.0".into())], &mut fails);
        compare("figure", &[("c", "3.0")], &[], &mut fails);
        assert_eq!(fails.len(), 3);
        let mut ok = Vec::new();
        compare("constant", PINNED_CONSTANTS, &constants().unwrap(), &mut ok);
        assert!(ok.is_empty(), "{ok:?}");
    }

    /// A label number one bit above its floor fails as an overclaim, one below as stale.
    #[test]
    fn label_numbers_are_floors() {
        let s = Summary::new().unwrap();
        assert!(label_failures(&LABEL, &s).is_empty());
        let over = LabelNumbers {
            proven: LABEL.proven + 1,
            ..LABEL
        };
        let f = label_failures(&over, &s);
        assert_eq!(f.len(), 1);
        assert!(
            f[0].starts_with("label number above its floor: proven label 38"),
            "{f:?}"
        );
        let under = LabelNumbers {
            toy: LABEL.toy - 1,
            ..LABEL
        };
        assert!(label_failures(&under, &s)[0].starts_with("label changed: toy"));
    }

    /// A new risc0 version, an edited root or verifier source or a new guest root holds the
    /// gate shut.
    #[test]
    fn revision_gate() {
        let roots = || {
            CONFIRMED
                .assumption_roots
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        };
        let current = || Revision {
            versions: (CONFIRMED.risc0.into(), CONFIRMED.circuits.into()),
            root_sources_sha256: CONFIRMED.root_sources_sha256.into(),
            verifier_sources_sha256: CONFIRMED.verifier_sources_sha256.into(),
            listed: roots(),
            guest_named: roots(),
        };
        assert!(revision_failures(&CONFIRMED, &current()).is_empty());
        let bumped = Revision {
            versions: ("3.2.0".into(), CONFIRMED.circuits.into()),
            ..current()
        };
        assert!(revision_failures(&CONFIRMED, &bumped)[0].starts_with("risc0 revision changed"));
        let edited = Revision {
            root_sources_sha256: "00".into(),
            ..current()
        };
        assert!(revision_failures(&CONFIRMED, &edited)[0].starts_with("a source defining"));
        let verifier = Revision {
            verifier_sources_sha256: "00".into(),
            ..current()
        };
        assert!(revision_failures(&CONFIRMED, &verifier)[0]
            .starts_with("a source of the verifier the figures model changed"));
        let mut named = roots();
        named.push("SHA_CONTROL_ROOT".into());
        let new_root = Revision {
            guest_named: named,
            ..current()
        };
        assert!(revision_failures(&CONFIRMED, &new_root)[0].starts_with("the guest library names"));
    }

    /// The k1 stage binds no end-to-end figure.
    #[test]
    fn k1_stage_is_not_the_weakest_link() {
        let s = Summary::new().unwrap();
        assert!(s
            .end_to_end
            .iter()
            .all(|(_, _, at)| at == "rv32im po2 22 v1"));
        let k1 = &s.rows[0].figures;
        for w in Which::ALL {
            assert!(w.of(k1) > s.e2e(w));
        }
    }
}
