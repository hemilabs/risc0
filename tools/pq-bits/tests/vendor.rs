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

//! The port against RISC Zero's own calculator and tap sets.

use pq_bits::{check, inputs::CircuitId, model, taps};
use risc0_zkp::{
    adapter::TapsProvider,
    field::baby_bear::BabyBear,
    hal::cpu::CpuHal,
    prove::soundness,
    taps::{TapData, TapSet},
    MAX_CYCLES_PO2, MIN_CYCLES_PO2,
};

type Hal = CpuHal<BabyBear>;

/// The vendor's soundness tests (`risc0/zkvm/src/host/server/prove/tests.rs`, module
/// `soundness`): rv32im at po2 20, bit for bit.
#[test]
fn vendor_test_values() {
    let rv = CircuitId::Rv32im.circuit().unwrap();
    let (proven, conj, toy) = model::vendor_f32(&rv, 20);
    assert_eq!(proven, 41.56704);
    assert_eq!(conj, 74.87678);
    assert_eq!(toy, 97.14198);
    assert_eq!((proven, conj, toy), check::VENDOR_TEST_VALUES);
    // The same values from the vendor's functions on the crate's own tap set.
    let taps = risc0_circuit_rv32im::CircuitImpl.get_taps();
    let coeffs = (1 << 20) * 4;
    assert_eq!(soundness::proven::<Hal>(taps, coeffs), 41.56704);
    assert_eq!(soundness::conjectured_strict::<Hal>(taps, coeffs), 74.87678);
    assert_eq!(soundness::toy_model_security::<Hal>(taps, coeffs), 97.14198);
}

/// For every circuit and every po2 the protocol allows, the f32 port under `StarkParams::V1`
/// equals `risc0_zkp::prove::soundness` bit for bit, on the parsed tap sets.
#[test]
fn port_is_the_vendor_calculator() {
    for c in CircuitId::ALL {
        let taps = c.tap_set().unwrap();
        let circuit = taps::circuit(c.name(), &taps, &c.constraints().unwrap()).unwrap();
        for po2 in MIN_CYCLES_PO2..=MAX_CYCLES_PO2 {
            let coeffs = (1 << po2) * 4;
            let vendor = (
                soundness::proven::<Hal>(&taps, coeffs),
                soundness::conjectured_strict::<Hal>(&taps, coeffs),
                soundness::toy_model_security::<Hal>(&taps, coeffs),
            );
            let port = model::vendor_f32(&circuit, po2);
            assert_eq!(
                (port.0.to_bits(), port.1.to_bits(), port.2.to_bits()),
                (vendor.0.to_bits(), vendor.1.to_bits(), vendor.2.to_bits()),
                "{} po2 {po2}: port {port:?}, vendor {vendor:?}",
                c.name()
            );
        }
    }
}

fn same_taps(a: &TapSet, b: &TapSet) -> bool {
    a.taps.len() == b.taps.len()
        && a.taps.iter().zip(b.taps).all(|(x, y)| {
            (x.offset, x.back, x.group, x.combo, x.skip)
                == (y.offset, y.back, y.group, y.combo, y.skip)
        })
        && a.combo_taps == b.combo_taps
        && a.combo_begin == b.combo_begin
        && a.group_begin == b.group_begin
        && a.combos_count == b.combos_count
        && a.reg_count == b.reg_count
        && a.tot_combo_backs == b.tot_combo_backs
        && a.group_names == b.group_names
}

/// The keccak circuit's tap set as its crate defines it (private there: its generated file).
mod keccak_taps {
    include!("../../../risc0/circuit/keccak/src/zirgen/taps.rs");
}

/// The tap-file reader gives the crates' own tap sets; the keccak circuit's is its generated
/// `TAPSET` (3,631 taps), which differs from the recursion circuit's.
#[test]
fn parsed_tap_sets_equal_the_crates() {
    assert!(same_taps(
        &CircuitId::Rv32im.tap_set().unwrap(),
        risc0_circuit_rv32im::CircuitImpl.get_taps()
    ));
    assert!(same_taps(
        &CircuitId::Recursion.tap_set().unwrap(),
        risc0_circuit_recursion::CircuitImpl.get_taps()
    ));
    let keccak = CircuitId::Keccak.tap_set().unwrap();
    assert!(same_taps(&keccak, keccak_taps::TAPSET));
    assert_eq!(keccak.taps.len(), 3_631);
    assert!(!same_taps(
        &keccak,
        risc0_circuit_recursion::CircuitImpl.get_taps()
    ));
}

/// `base` with other taps.
fn with_taps<'a>(base: &TapSet<'a>, taps: &'a [TapData]) -> TapSet<'a> {
    TapSet {
        taps,
        combo_taps: base.combo_taps,
        combo_begin: base.combo_begin,
        group_begin: base.group_begin,
        combos_count: base.combos_count,
        reg_count: base.reg_count,
        tot_combo_backs: base.tot_combo_backs,
        group_names: base.group_names,
    }
}

/// The comparison sees a keccak tap set one tap short, and one with a tap's back changed.
#[test]
fn tap_set_comparison_sees_a_changed_tap() {
    let keccak = CircuitId::Keccak.tap_set().unwrap();
    let short = with_taps(&keccak, &keccak.taps[..keccak.taps.len() - 1]);
    assert!(!same_taps(&short, keccak_taps::TAPSET));
    let taps: Vec<TapData> = keccak
        .taps
        .iter()
        .enumerate()
        .map(|(i, t)| TapData {
            offset: t.offset,
            back: t.back + u16::from(i == 100),
            group: t.group,
            combo: t.combo,
            skip: t.skip,
        })
        .collect();
    assert!(!same_taps(&with_taps(&keccak, &taps), keccak_taps::TAPSET));
}
