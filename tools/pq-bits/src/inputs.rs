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

//! The pinned inputs: the circuits (from their tap files), the protocols, the STARK instances
//! the inner root and the guest library's assumption roots admit, and the risc0 revision.
//!
//! * The k1 stage: `identity.zkr` on the recursion circuit at `KECCAK_IDENTITY_PO2` under
//!   `StarkParams::K1`.
//! * `ALLOWED_CONTROL_ROOT` (the inner root `keccak_identity()` requires): every program in
//!   `ALLOWED_CONTROL_IDS` is a recursion-circuit program at the recursion po2
//!   (`risc0_zkvm::host::recursion::prove::zkr::get_zkr` loads every Poseidon2 program at
//!   `RECURSION_PO2`), and `lift_rv32im_v2_{N}` / `lift_rv32im_v2_povw_{N}` each verify an
//!   rv32im segment STARK at po2 N, so the root admits the rv32im circuit at every such N.
//! * The guest library names two assumption roots: `ALLOWED_CONTROL_ROOT` (through a zero root,
//!   `env::verify`, and the batcher's union of several keccak proofs) and `KECCAK_CONTROL_ROOT`
//!   (the batcher, `guest/env/batcher.rs`). `KECCAK_CONTROL_IDS` are the `keccak_lift`
//!   programs, recursion-circuit programs at the keccak crate's `RECURSION_PO2`, each verifying
//!   a keccak-circuit STARK at one po2 of `KECCAK_PO2_RANGE`.
//!
//! Both roots are recomputed here from their ID lists (Poseidon2, depth 8, zero leaves, as
//! `MerkleGroup::calc_root`), and every program name is classified, failing closed.

use std::{collections::BTreeSet, fmt, path::Path};

use risc0_circuit_keccak::{KECCAK_CONTROL_IDS, KECCAK_CONTROL_ROOT, KECCAK_PO2_RANGE};
use risc0_circuit_recursion::{
    control_id::{ALLOWED_CONTROL_IDS, ALLOWED_CONTROL_ROOT, MIN_LIFT_PO2, POSEIDON2_CONTROL_IDS},
    control_id_keccak256::KECCAK_IDENTITY_PO2,
};
use risc0_zkp::{
    core::{digest::Digest, hash::poseidon2::Poseidon2HashSuite},
    params::StarkParams,
};
use sha2::{Digest as _, Sha256};

use crate::{
    constraints::{self, Constraints},
    model::{self, Circuit, Figures, Protocol},
    taps,
};

/// A circuit the chain uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CircuitId {
    /// The recursion circuit (every `.zkr` program).
    Recursion,
    /// The rv32im circuit (segments).
    Rv32im,
    /// The keccak accelerator circuit.
    Keccak,
}

impl CircuitId {
    /// Name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Recursion => "recursion",
            Self::Rv32im => "rv32im",
            Self::Keccak => "keccak",
        }
    }

    /// The tap file, relative to the repository root.
    pub fn tap_file(self) -> &'static str {
        match self {
            Self::Recursion => "risc0/circuit/recursion/src/taps.rs",
            Self::Rv32im => "risc0/circuit/rv32im/src/zirgen/taps.rs",
            Self::Keccak => "risc0/circuit/keccak/src/zirgen/taps.rs",
        }
    }

    fn tap_source(self) -> &'static str {
        match self {
            Self::Recursion => include_str!("../../../risc0/circuit/recursion/src/taps.rs"),
            Self::Rv32im => include_str!("../../../risc0/circuit/rv32im/src/zirgen/taps.rs"),
            Self::Keccak => include_str!("../../../risc0/circuit/keccak/src/zirgen/taps.rs"),
        }
    }

    /// The circuit's tap set, read from its tap file.
    pub fn tap_set(self) -> Result<risc0_zkp::taps::TapSet<'static>, taps::ParseError> {
        taps::parse(self.tap_source())
    }

    /// The constraint file (`PolyExtStepDef`), relative to the repository root.
    pub fn constraint_file(self) -> &'static str {
        match self {
            Self::Recursion => "risc0/circuit/recursion/src/poly_ext.rs",
            Self::Rv32im => "risc0/circuit/rv32im/src/zirgen/poly_ext.rs",
            Self::Keccak => "risc0/circuit/keccak/src/zirgen/poly_ext.rs",
        }
    }

    /// What the calculator reads from the constraint file (read once per process).
    pub fn constraints(self) -> Result<Constraints, constraints::ParseError> {
        static CACHE: [std::sync::OnceLock<Result<Constraints, constraints::ParseError>>; 3] =
            [const { std::sync::OnceLock::new() }; 3];
        constraints::load(self.constraint_file(), &CACHE[self as usize])
    }

    /// What the calculator reads from the tap file and the constraint file.
    pub fn circuit(self) -> Result<Circuit, InputError> {
        Ok(taps::circuit(
            self.name(),
            &self.tap_set()?,
            &self.constraints()?,
        )?)
    }

    /// All three.
    pub const ALL: [CircuitId; 3] = [Self::Recursion, Self::Rv32im, Self::Keccak];
}

/// A proof-system generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProtocolId {
    /// `RISC0_STARK:v1__`, every stage but the Keccak identity stage.
    V1,
    /// `RISC0_STARK:k1__`, the Keccak identity stage.
    K1,
}

impl ProtocolId {
    /// The pinned parameters.
    pub fn params(self) -> &'static StarkParams {
        match self {
            Self::V1 => &StarkParams::V1,
            Self::K1 => &StarkParams::K1,
        }
    }

    /// As the model reads them.
    pub fn protocol(self) -> Protocol {
        Protocol::from(self.params())
    }

    /// The info string.
    pub fn info(self) -> String {
        self.params().info.to_string()
    }
}

/// One STARK the chain may contain: a circuit at a po2 under a protocol, and why it is admitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    /// Circuit.
    pub circuit: CircuitId,
    /// po2 of the trace.
    pub po2: usize,
    /// Protocol.
    pub protocol: ProtocolId,
    /// The programs (and their roots) that admit it.
    pub admitted_by: Vec<String>,
}

impl Instance {
    /// `circuit po2 N (protocol)`.
    pub fn key(&self) -> String {
        format!(
            "{} po2 {} {}",
            self.circuit.name(),
            self.po2,
            match self.protocol {
                ProtocolId::V1 => "v1",
                ProtocolId::K1 => "k1",
            }
        )
    }
}

/// Error in the inputs.
#[derive(Debug, PartialEq, Eq)]
pub struct InputError(pub String);

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<taps::ParseError> for InputError {
    fn from(e: taps::ParseError) -> Self {
        Self(e.to_string())
    }
}

impl From<constraints::ParseError> for InputError {
    fn from(e: constraints::ParseError) -> Self {
        Self(e.to_string())
    }
}

/// The recursion po2 of the Poseidon2 programs, read from `risc0/zkvm/src/receipt/succinct.rs`
/// (`pub const RECURSION_PO2: usize = 18;`, which the verifier requires of every default-protocol
/// seal; the prover re-exports it): risc0-zkvm itself is not a dependency (it would bring the
/// prover).
pub fn zkvm_recursion_po2() -> Result<usize, InputError> {
    const SRC: &str = include_str!("../../../risc0/zkvm/src/receipt/succinct.rs");
    let pat = "pub const RECURSION_PO2: usize = ";
    let start = SRC
        .find(pat)
        .ok_or_else(|| InputError("RECURSION_PO2 not found in risc0-zkvm".into()))?;
    let rest = &SRC[start + pat.len()..];
    rest[..rest.find(';').unwrap_or(0)]
        .trim()
        .parse()
        .map_err(|_| InputError("RECURSION_PO2 is not a number".into()))
}

/// The Merkle root `MerkleGroup::calc_root` gives for `leaves` (Poseidon2, depth 8, zero
/// padding; `risc0/zkvm/src/receipt/merkle.rs`).
pub fn control_root(leaves: &[Digest]) -> Digest {
    const DEPTH: u32 = 8;
    assert!(leaves.len() < 1 << DEPTH);
    let hashfn = Poseidon2HashSuite::new_suite().hashfn;
    let mut level: Vec<Digest> = (0..1usize << DEPTH)
        .map(|i| leaves.get(i).copied().unwrap_or(Digest::ZERO))
        .collect();
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|p| *hashfn.hash_pair(&p[0], &p[1]))
            .collect();
    }
    level[0]
}

/// The name of each program under `ALLOWED_CONTROL_ROOT`, in `ALLOWED_CONTROL_IDS` order.
pub fn inner_root_programs() -> Result<Vec<(&'static str, Digest)>, InputError> {
    ALLOWED_CONTROL_IDS
        .iter()
        .map(|id| {
            POSEIDON2_CONTROL_IDS
                .iter()
                .find(|(_, d)| d == id)
                .map(|(n, d)| (*n, *d))
                .ok_or_else(|| InputError(format!("allowed control ID {id} has no name")))
        })
        .collect()
}

/// The rv32im po2 a lift program verifies, `None` for the other known programs, an error for a
/// name this tool does not know (a new program must be classified before the figures count).
pub fn classify(name: &str) -> Result<Option<usize>, InputError> {
    const OTHERS: [&str; 9] = [
        "identity.zkr",
        "join.zkr",
        "join_povw.zkr",
        "join_unwrap_povw.zkr",
        "resolve.zkr",
        "resolve_povw.zkr",
        "resolve_unwrap_povw.zkr",
        "union.zkr",
        "unwrap_povw.zkr",
    ];
    if OTHERS.contains(&name) {
        return Ok(None);
    }
    let po2 = name
        .strip_prefix("lift_rv32im_v2_povw_")
        .or_else(|| name.strip_prefix("lift_rv32im_v2_"))
        .and_then(|s| s.strip_suffix(".zkr"))
        .and_then(|s| s.parse::<usize>().ok());
    match po2 {
        Some(p) if (MIN_LIFT_PO2..=risc0_zkp::MAX_CYCLES_PO2).contains(&p) => Ok(Some(p)),
        _ => Err(InputError(format!("unclassified recursion program {name}"))),
    }
}

/// An assumption root the guest library names, with what it admits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssumptionRoot {
    /// The constant's name.
    pub name: &'static str,
    /// Its value.
    pub root: Digest,
    /// Where the guest library names it.
    pub named_in: &'static str,
}

/// The assumption roots the guest library names (`risc0/zkvm/src/guest/`), confirmed against
/// [crate::check::CONFIRMED].
pub fn assumption_roots() -> Vec<AssumptionRoot> {
    vec![
        AssumptionRoot {
            name: "ALLOWED_CONTROL_ROOT",
            root: ALLOWED_CONTROL_ROOT,
            named_in: "env::verify (zero root: the conditional receipt's own), batcher finalize",
        },
        AssumptionRoot {
            name: "KECCAK_CONTROL_ROOT",
            root: KECCAK_CONTROL_ROOT,
            named_in: "guest/env/batcher.rs (sys_prove_keccak, keccak assumptions)",
        },
    ]
}

/// The `*_CONTROL_ROOT` constants named anywhere in the guest library under `guest_dir`
/// (`risc0/zkvm/src/guest`).
pub fn guest_named_roots(guest_dir: &Path) -> Result<BTreeSet<String>, InputError> {
    let mut out = BTreeSet::new();
    let mut stack = vec![guest_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| InputError(format!("cannot read {}: {e}", dir.display())))?;
        for entry in entries {
            let path = entry.map_err(|e| InputError(e.to_string()))?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let src = std::fs::read_to_string(&path)
                    .map_err(|e| InputError(format!("cannot read {}: {e}", path.display())))?;
                for word in src.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                    if word.ends_with("_CONTROL_ROOT")
                        && word
                            .chars()
                            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                    {
                        out.insert(word.to_string());
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The guest library directory of this checkout.
pub fn guest_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../risc0/zkvm/src/guest")
}

/// Every STARK instance the chain admits, in a fixed order (k1 stage first), with the programs
/// that admit each.
pub fn instances() -> Result<Vec<Instance>, InputError> {
    let rec_po2 = zkvm_recursion_po2()?;
    let mut out = vec![Instance {
        circuit: CircuitId::Recursion,
        po2: KECCAK_IDENTITY_PO2,
        protocol: ProtocolId::K1,
        admitted_by: vec!["KECCAK_IDENTITY_CONTROL_ID: identity.zkr (the k1 stage)".into()],
    }];
    let mut add = |circuit, po2, by: String| match out
        .iter_mut()
        .find(|i| i.circuit == circuit && i.po2 == po2 && i.protocol == ProtocolId::V1)
    {
        Some(i) => i.admitted_by.push(by),
        None => out.push(Instance {
            circuit,
            po2,
            protocol: ProtocolId::V1,
            admitted_by: vec![by],
        }),
    };

    if control_root(ALLOWED_CONTROL_IDS) != ALLOWED_CONTROL_ROOT {
        return Err(InputError(
            "ALLOWED_CONTROL_ROOT is not the root of ALLOWED_CONTROL_IDS".into(),
        ));
    }
    for (name, _) in inner_root_programs()? {
        let by = format!("ALLOWED_CONTROL_ROOT: {name}");
        add(CircuitId::Recursion, rec_po2, by.clone());
        if let Some(p) = classify(name)? {
            add(CircuitId::Rv32im, p, by);
        }
    }

    if control_root(KECCAK_CONTROL_IDS) != KECCAK_CONTROL_ROOT {
        return Err(InputError(
            "KECCAK_CONTROL_ROOT is not the root of KECCAK_CONTROL_IDS".into(),
        ));
    }
    if KECCAK_CONTROL_IDS.len() != KECCAK_PO2_RANGE.clone().count() {
        return Err(InputError(
            "KECCAK_CONTROL_IDS do not cover KECCAK_PO2_RANGE one to one".into(),
        ));
    }
    for po2 in KECCAK_PO2_RANGE {
        let by = format!("KECCAK_CONTROL_ROOT: keccak_lift po2={po2}");
        add(
            CircuitId::Recursion,
            risc0_circuit_keccak::RECURSION_PO2,
            by.clone(),
        );
        add(CircuitId::Keccak, po2, by);
    }
    Ok(out)
}

/// An instance with its figures.
#[derive(Clone, Debug)]
pub struct Row {
    /// The instance.
    pub instance: Instance,
    /// Its figures.
    pub figures: Figures,
}

/// The figures of every instance.
pub fn rows() -> Result<Vec<Row>, InputError> {
    instances()?
        .into_iter()
        .map(|i| {
            let c = i.circuit.circuit()?;
            let figures = model::figures(&c, &i.protocol.protocol(), i.po2);
            Ok(Row {
                instance: i,
                figures,
            })
        })
        .collect()
}

/// The release version of this risc0 checkout and the circuit crates' pinned version, from the
/// workspace manifest's `[workspace.metadata.release-version]`.
pub fn release_versions() -> Result<(String, String), InputError> {
    const MANIFEST: &str = include_str!("../../../Cargo.toml");
    let section = |name: &str| -> Option<&str> {
        let start = MANIFEST.find(&format!("\n[{name}]\n"))? + name.len() + 4;
        let rest = &MANIFEST[start..];
        Some(&rest[..rest.find("\n[").unwrap_or(rest.len())])
    };
    let value = |body: &str, key: &str| -> Option<String> {
        body.lines()
            .find_map(|l| l.trim().strip_prefix(&format!("{key} = ")))
            .map(|v| v.trim().trim_matches('"').to_string())
    };
    let risc0 = section("workspace.metadata.release-version")
        .and_then(|b| value(b, "version"))
        .ok_or_else(|| InputError("no workspace release version".into()))?;
    let circuits = section("workspace.metadata.release-version.pin")
        .and_then(|b| value(b, "risc0-circuit-recursion"))
        .ok_or_else(|| InputError("no pinned circuit version".into()))?;
    Ok((risc0, circuits))
}

/// The sources that define the inner root's programs, the assumption roots, the k1 stage's
/// verifier parameters (its inner root, `SuccinctReceiptVerifierParameters::keccak_identity`,
/// and the control group the roots are built as) and the guest library's use of them, relative
/// to the repository root.
pub const ROOT_SOURCES: [(&str, &[u8]); 9] = [
    (
        "risc0/circuit/recursion/src/control_id.rs",
        include_bytes!("../../../risc0/circuit/recursion/src/control_id.rs"),
    ),
    (
        "risc0/circuit/recursion/src/control_id_keccak256.rs",
        include_bytes!("../../../risc0/circuit/recursion/src/control_id_keccak256.rs"),
    ),
    (
        "risc0/circuit/keccak/src/control_id.rs",
        include_bytes!("../../../risc0/circuit/keccak/src/control_id.rs"),
    ),
    (
        "risc0/circuit/keccak/src/lib.rs",
        include_bytes!("../../../risc0/circuit/keccak/src/lib.rs"),
    ),
    (
        "risc0/zkvm/src/host/recursion/prove/zkr.rs",
        include_bytes!("../../../risc0/zkvm/src/host/recursion/prove/zkr.rs"),
    ),
    (
        "risc0/zkvm/src/receipt/succinct.rs",
        include_bytes!("../../../risc0/zkvm/src/receipt/succinct.rs"),
    ),
    (
        "risc0/zkvm/src/receipt/merkle.rs",
        include_bytes!("../../../risc0/zkvm/src/receipt/merkle.rs"),
    ),
    (
        "risc0/zkvm/src/guest/env/verify.rs",
        include_bytes!("../../../risc0/zkvm/src/guest/env/verify.rs"),
    ),
    (
        "risc0/zkvm/src/guest/env/batcher.rs",
        include_bytes!("../../../risc0/zkvm/src/guest/env/batcher.rs"),
    ),
];

/// The verifier sources the figures model, relative to the repository root: risc0-zkp's STARK
/// verifier (the transcript, the proofs of work at their sites, the FRI folds and queries, the
/// Merkle checks), the protocol parameters and their pairing with suites, and the Keccak suite
/// (its transcript and PoW hash). A change to any of them may change what the figures describe.
pub const VERIFIER_SOURCES: [(&str, &[u8]); 6] = [
    (
        "risc0/zkp/src/verify/mod.rs",
        include_bytes!("../../../risc0/zkp/src/verify/mod.rs"),
    ),
    (
        "risc0/zkp/src/verify/fri.rs",
        include_bytes!("../../../risc0/zkp/src/verify/fri.rs"),
    ),
    (
        "risc0/zkp/src/verify/read_iop.rs",
        include_bytes!("../../../risc0/zkp/src/verify/read_iop.rs"),
    ),
    (
        "risc0/zkp/src/verify/merkle.rs",
        include_bytes!("../../../risc0/zkp/src/verify/merkle.rs"),
    ),
    (
        "risc0/zkp/src/params.rs",
        include_bytes!("../../../risc0/zkp/src/params.rs"),
    ),
    (
        "risc0/zkp/src/core/hash/keccak.rs",
        include_bytes!("../../../risc0/zkp/src/core/hash/keccak.rs"),
    ),
];

/// SHA-256 over [ROOT_SOURCES]: for each file, its path, a zero byte, its length (LE u64) and
/// its bytes. Hex.
pub fn root_sources_sha256() -> String {
    sources_sha256(&ROOT_SOURCES)
}

/// [root_sources_sha256] over [VERIFIER_SOURCES].
pub fn verifier_sources_sha256() -> String {
    sources_sha256(&VERIFIER_SOURCES)
}

fn sources_sha256(sources: &[(&str, &[u8])]) -> String {
    let mut h = Sha256::new();
    for (path, bytes) in sources {
        h.update(path.as_bytes());
        h.update([0u8]);
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_recompute() {
        assert_eq!(control_root(ALLOWED_CONTROL_IDS), ALLOWED_CONTROL_ROOT);
        assert_eq!(control_root(KECCAK_CONTROL_IDS), KECCAK_CONTROL_ROOT);
        assert_ne!(
            control_root(&ALLOWED_CONTROL_IDS[1..]),
            ALLOWED_CONTROL_ROOT
        );
    }

    #[test]
    fn classification() {
        assert_eq!(classify("lift_rv32im_v2_22.zkr"), Ok(Some(22)));
        assert_eq!(classify("lift_rv32im_v2_povw_14.zkr"), Ok(Some(14)));
        assert_eq!(classify("join.zkr"), Ok(None));
        assert!(classify("lift_rv32im_v2_9.zkr").is_err());
        assert!(classify("lift_keccak.zkr").is_err());
        assert!(classify("new_program.zkr").is_err());
    }

    #[test]
    fn admitted_instances() {
        let keys: Vec<String> = instances().unwrap().iter().map(Instance::key).collect();
        let mut want = vec![
            "recursion po2 17 k1".to_string(),
            "recursion po2 18 v1".into(),
        ];
        want.extend((14..=22).map(|p| format!("rv32im po2 {p} v1")));
        want.extend((14..=18).map(|p| format!("keccak po2 {p} v1")));
        assert_eq!(keys, want);
        // lift_rv32im_v2_23/24 exist (POSEIDON2_CONTROL_IDS) but are not under the inner root.
        assert!(POSEIDON2_CONTROL_IDS
            .iter()
            .any(|(n, _)| *n == "lift_rv32im_v2_23.zkr"));
        let rec = &instances().unwrap()[1];
        assert_eq!(
            rec.admitted_by.len(),
            ALLOWED_CONTROL_IDS.len() + KECCAK_CONTROL_IDS.len()
        );
    }

    #[test]
    fn guest_library_names_only_the_confirmed_roots() {
        let names = guest_named_roots(&guest_dir()).unwrap();
        let want: BTreeSet<String> = assumption_roots()
            .iter()
            .map(|r| r.name.to_string())
            .collect();
        assert_eq!(names, want);
    }

    #[test]
    fn recursion_po2s_agree() {
        assert_eq!(zkvm_recursion_po2(), Ok(18));
        assert_eq!(risc0_circuit_keccak::RECURSION_PO2, 18);
    }

    /// The constraint files: the validity polynomial's degree in `poly_mix` (one power per
    /// constraint, the last unused), the functions the DEEP batching mixes, and the largest
    /// constraint degree, which the check polynomial's parts must hold.
    #[test]
    fn constraint_files_give_the_verifier_counts() {
        let c: Vec<_> = CircuitId::ALL
            .iter()
            .map(|c| c.circuit().unwrap())
            .collect();
        let summary: Vec<_> = c
            .iter()
            .map(|c| (c.mix_degree, c.batched_polys(), c.max_degree))
            .collect();
        assert_eq!(summary, [(1761, 179, 5), (8018, 331, 5), (15941, 1114, 5)]);
        for id in CircuitId::ALL {
            let k = id.constraints().unwrap();
            println!("{}: {k:?}", id.name());
            // The last step mixes in the highest power (`tests/constraints.rs` checks the
            // degree against the circuits' own `poly_ext`).
            assert_eq!(k.mix_degree + 1, k.mix_powers, "{}", id.name());
            assert!(k.max_degree <= model::MAX_DEGREE);
        }
    }

    #[test]
    fn tap_files_give_the_n6_circuits() {
        let c: Vec<_> = CircuitId::ALL
            .iter()
            .map(|c| c.circuit().unwrap())
            .collect();
        let summary: Vec<_> = c
            .iter()
            .map(|c| (c.w_accum, c.w_code, c.w_data, c.biggest_combo))
            .collect();
        assert_eq!(
            summary,
            [(12, 23, 128, 6), (103, 1, 211, 6), (1, 1, 1096, 4)]
        );
    }
}
