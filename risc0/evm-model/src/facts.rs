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

//! `RiscZeroStarkFacts` and its helpers as the Solidity verifier structures them (§4.3, §5,
//! App. C.3, C.6; the V4 prototype `sol/src/`): `openSession` replays the transcript over the
//! 14,384-byte fixed part (statement, the three PoW sites, positions), calls the DEEP-ALI
//! checker (`coeff_u` decode, `eval_u`, the constraint polynomial, the check value, `combo_u`),
//! requires `check == result`, has the final-polynomial helper evaluate the 17 positions and
//! writes the 1,060-byte session blob; `verifyQueries` calls the Merkle helper (code paths to
//! the level-16 table, per-tree multiproofs, exact stream consumption), then the DEEP/FRI helper
//! (leaf decode with range checks, the DEEP value, folds 16, 16, 8 and the final goal), then
//! compares each query's digest with the blob's. Checks run in the Solidity order and fail
//! with the Solidity errors.

use std::collections::HashMap;

use crate::{
    circuit::{DEF, TAPS},
    consts::*,
    field::{interpolate, poly_eval, Ext, Fp, P, ROU_FWD, ROU_REV},
    hash::{hash_packed, hash_pair, keccak256, pow_hash, pow_ok, Digest, Limb, Rng, TAG_QUERY},
    table::CodeTable,
    trace::{self, Trace},
};

/// The errors Facts and its helpers raise (§4.3's declared errors, as the V4 prototype names
/// them). The model raises only these.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Revert {
    Format,
    HalfWord,
    PowError(u32),
    ConstraintCheck,
    UnknownSession,
    BadMask,
    BadQuery(u32),
    NonCanonical,
    CodeTableMismatch(u32),
    MergedLeafMismatch(u32),
    FoldMismatch(u32, u32),
}

/// The contract that raises an error (the helper split).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contract {
    Facts,
    Checker,
    FinalPoly,
    Merkle,
    DeepFri,
}

impl Revert {
    pub fn signature(&self) -> &'static str {
        match self {
            Revert::Format => "Format()",
            Revert::HalfWord => "HalfWord()",
            Revert::PowError(_) => "PowError(uint256)",
            Revert::ConstraintCheck => "ConstraintCheck()",
            Revert::UnknownSession => "UnknownSession()",
            Revert::BadMask => "BadMask()",
            Revert::BadQuery(_) => "BadQuery(uint256)",
            Revert::NonCanonical => "NonCanonical()",
            Revert::CodeTableMismatch(_) => "CodeTableMismatch(uint256)",
            Revert::MergedLeafMismatch(_) => "MergedLeafMismatch(uint256)",
            Revert::FoldMismatch(..) => "FoldMismatch(uint256,uint256)",
        }
    }

    pub fn selector(&self) -> [u8; 4] {
        keccak256(self.signature().as_bytes())[..4]
            .try_into()
            .unwrap()
    }

    /// The revert data: selector ‖ ABI-encoded arguments.
    pub fn abi(&self) -> Vec<u8> {
        let mut out = self.selector().to_vec();
        let mut word = |v: u32| {
            let mut w = [0u8; 32];
            w[28..].copy_from_slice(&v.to_be_bytes());
            out.extend(w);
        };
        match *self {
            Revert::PowError(a)
            | Revert::BadQuery(a)
            | Revert::CodeTableMismatch(a)
            | Revert::MergedLeafMismatch(a) => word(a),
            Revert::FoldMismatch(a, b) => {
                word(a);
                word(b)
            }
            _ => {}
        }
        out
    }

    pub fn contract(&self) -> Contract {
        match self {
            Revert::CodeTableMismatch(_) | Revert::MergedLeafMismatch(_) => Contract::Merkle,
            Revert::FoldMismatch(..) => Contract::DeepFri,
            _ => Contract::Facts,
        }
    }
}

impl core::fmt::Display for Revert {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        let name = self.signature().split('(').next().unwrap();
        match *self {
            Revert::PowError(a)
            | Revert::BadQuery(a)
            | Revert::CodeTableMismatch(a)
            | Revert::MergedLeafMismatch(a) => write!(f, "{name}({a})"),
            Revert::FoldMismatch(a, b) => write!(f, "{name}({a},{b})"),
            _ => write!(f, "{name}()"),
        }
    }
}

/// Test options: ablated PoW checks (the fuzzer's counterpart of
/// `risc0_zkp::fault::with_pow_checks_ablated`), the replay's po2 value and statement checks
/// (for re-grinding a forced encoding as Rust's transcript sees it). Outside this crate only
/// [Opts::default] (Facts' checks) can be built, unless the `test-hooks` feature (a test hook,
/// which only this crate's tests enable) makes the fields public; the encoder replays
/// transcripts with its own.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// The PoW checks at sites A, B and the query site not made.
    #[cfg(feature = "test-hooks")]
    pub ablate_pow: [bool; 3],
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) ablate_pow: [bool; 3],
    /// The statement's half-word checks not made.
    #[cfg(feature = "test-hooks")]
    pub skip_statement: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) skip_statement: bool,
    /// The po2 the transcript absorbs (canonical form).
    #[cfg(feature = "test-hooks")]
    pub po2_canon: u32,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) po2_canon: u32,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            ablate_pow: [false; 3],
            skip_statement: false,
            po2_canon: PO2_CANON,
        }
    }
}

/// What `openSession`'s transcript replay drew (plus the PoW states, for re-grinding).
///
/// It is a replay of the fixed part, not a verdict: its proofs of work are checked (unless
/// ablated), but nothing in it is proven until the session's 17 queries verify.
#[derive(Clone, Debug)]
pub struct Transcript {
    /// The statement words: `out[0, 2, .., 14]` the inserted inner control root, the odd words
    /// of `out[0..16]` as the fixed part sends them (checked below P only; identity.zkr
    /// constrains them to zero, so an honest seal has zeros there), `out[16..32]` the claim's
    /// half-words.
    pub outw: [u32; 32],
    /// The claim digest the fixed part states: unproven, as `SessionOpened`'s and
    /// [Session::stated_claim]'s. A fact ([Facts::verified_at]) is the only proof signal.
    pub claim: Digest,
    pub roots: [Digest; 4],
    pub mix: Vec<Fp>,
    pub poly_mix: Ext,
    pub z: Ext,
    pub deep_mix: Ext,
    pub fri_roots: [Digest; 3],
    pub fold_mix: [Ext; 3],
    pub positions: [u32; QUERIES],
    /// The transcript state at each PoW site and whether its nonce passed.
    pub pow_states: [Digest; 3],
    pub pow_ok: [bool; 3],
}

fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}

/// The root of 16 top-layer digests at `fp[o..o + 512]`.
fn top_root(b: &[u8], o: usize) -> Digest {
    let mut nodes: Vec<Digest> = (0..16)
        .map(|i| b[o + 32 * i..o + 32 * i + 32].try_into().unwrap())
        .collect();
    while nodes.len() > 1 {
        nodes = nodes
            .chunks_exact(2)
            .map(|c| hash_pair(&c[0], &c[1]))
            .collect();
    }
    nodes[0]
}

/// The 8 words of `INNER_CONTROL_ROOT` (LE u32s), inserted as `out[0], out[2], …, out[14]`.
pub fn root_words() -> [u32; 8] {
    core::array::from_fn(|i| {
        u32::from_le_bytes(INNER_CONTROL_ROOT[4 * i..4 * i + 4].try_into().unwrap())
    })
}

/// `RiscZeroStarkFacts._transcript`: the statement and the transcript over the fixed part (its
/// length already checked). Every failing check reverts in this order. Its [Transcript::claim]
/// is the claim the fixed part states, not one it proves.
pub fn transcript(fp: &[u8], o: &Opts, tr: &mut Trace) -> Result<Transcript, Revert> {
    // Statement: even out[0..16] inserted, odd ones sent (< P), out[16..32] half-words.
    let mut outw = [0u32; 32];
    let rw = root_words();
    for i in 0..8 {
        outw[2 * i] = rw[i];
        let v = be32(fp, O_OUT + 4 * i);
        if v >= P {
            return Err(Revert::Format);
        }
        outw[2 * i + 1] = v;
    }
    let mut claim = [0u8; 32];
    for i in 0..16 {
        let v = be32(fp, O_OUT + 32 + 4 * i);
        if v > 0xffff && !o.skip_statement {
            return Err(Revert::HalfWord);
        }
        outw[16 + i] = v;
        claim[2 * i] = v as u8;
        claim[2 * i + 1] = (v >> 8) as u8;
    }
    tr.put("out", outw.map(|x| x.to_string()).join(","));
    tr.put("po2", PO2.to_string());
    // H(out ‖ po2): four 31-byte limbs of out (values as read) and po2's canonical value.
    let mut pre = Vec::with_capacity(128);
    for l in 0..4 {
        pre.extend(Limb::from_digits(&outw[8 * l..8 * l + 8]).to_be(31));
    }
    pre.extend(o.po2_canon.to_be_bytes());
    let mut rng = Rng::new();
    rng.s = STATE0;
    rng.mix(&hash_packed(&pre));
    rng.mix(&CONTROL_ID);
    tr.put("root.code", trace::digest(&CONTROL_ID));
    let data = top_root(fp, O_DATA);
    tr.put("root.data", trace::digest(&data));
    rng.mix(&data);
    let mix: Vec<Fp> = (0..MIX_SIZE).map(|_| rng.random_elem()).collect();
    tr.put("mix", trace::fps(&mix));
    let accum = top_root(fp, O_ACCUM);
    tr.put("root.accum", trace::digest(&accum));
    rng.mix(&accum);
    let poly_mix = rng.random_ext();
    tr.put("poly_mix", trace::ext(&poly_mix));
    let check = top_root(fp, O_CHECK);
    tr.put("root.check", trace::digest(&check));
    rng.mix(&check);
    let mut pow_states = [[0u8; 32]; 3];
    let mut pow_oks = [true; 3];
    let mut pow = |rng: &mut Rng, at: usize, site: usize, tr: &mut Trace| -> Result<(), Revert> {
        let (hi, lo) = (be32(fp, at), be32(fp, at + 4));
        if hi >= P || lo >= P {
            return Err(Revert::Format);
        }
        let h = pow_hash(&rng.s, hi, lo);
        let name = ["A", "B", "query"][site];
        tr.put(format!("pow.{name}.state"), trace::digest(&rng.s));
        tr.put(format!("pow.{name}.nonce"), format!("{hi},{lo}"));
        tr.put(format!("pow.{name}.hash"), trace::digest(&h));
        pow_states[site] = rng.s;
        pow_oks[site] = pow_ok(&h, POW_BITS[site]);
        if !pow_oks[site] && !o.ablate_pow[site] {
            return Err(Revert::PowError(site as u32));
        }
        rng.mix(&h);
        Ok(())
    };
    pow(&mut rng, O_NA, 0, tr)?;
    let z = rng.random_ext();
    tr.put("z", trace::ext(&z));
    // H(coeff_u): limb 11 zero-extended from 16 to 31 bytes, the rest as sent.
    let cu = &fp[O_CU..O_NB];
    let short_at = CU_SHORT_LIMB * 31;
    let mut pre = Vec::with_capacity(10_215);
    pre.extend(&cu[..short_at]);
    pre.extend([0u8; 31 - CU_SHORT_BYTES]);
    pre.extend(&cu[short_at..]);
    let hash_u = hash_packed(&pre);
    tr.put("hash_u", trace::digest(&hash_u));
    rng.mix(&hash_u);
    pow(&mut rng, O_NB, 1, tr)?;
    let deep_mix = rng.random_ext();
    tr.put("deep_mix", trace::ext(&deep_mix));
    let mut fri_roots = [[0u8; 32]; 3];
    let mut fold_mix = [Ext::ZERO; 3];
    for r in 0..3 {
        fri_roots[r] = top_root(fp, O_FRI + 512 * r);
        tr.put(format!("root.fri{r}"), trace::digest(&fri_roots[r]));
        rng.mix(&fri_roots[r]);
        fold_mix[r] = rng.random_ext();
        tr.put(format!("fri.{r}.mix"), trace::ext(&fold_mix[r]));
    }
    let hash_final = hash_packed(&fp[O_FIN..O_NQ]);
    tr.put("hash_final", trace::digest(&hash_final));
    rng.mix(&hash_final);
    pow(&mut rng, O_NQ, 2, tr)?;
    let positions: [u32; QUERIES] = core::array::from_fn(|_| rng.next_u32() & ((1 << LDE_PO2) - 1));
    for (q, p) in positions.iter().enumerate() {
        tr.put(format!("q.{q}.pos"), p.to_string());
    }
    tr.put("claim_digest", trace::digest(&claim));
    Ok(Transcript {
        outw,
        claim,
        roots: [CONTROL_ID, data, accum, check],
        mix,
        poly_mix,
        z,
        deep_mix,
        fri_roots,
        fold_mix,
        positions,
        pow_states,
        pow_ok: pow_oks,
    })
}

/// A 31-byte limb (< P⁸) at `b[o..]` as 8 canonical values, or NonCanonical.
fn dec8(b: &[u8], o: usize) -> Result<[u32; 8], Revert> {
    dec_n(&b[o..o + 31], 8)
}

/// A shortened limb of `bytes` (< P^digits) as 8 values (the top ones zero).
fn dec_n(bytes: &[u8], digits: usize) -> Result<[u32; 8], Revert> {
    let x = Limb::from_be(bytes);
    if !x.lt(&Limb::p_pow(digits)) {
        return Err(Revert::NonCanonical);
    }
    let d = x.digits(digits);
    Ok(core::array::from_fn(|j| {
        d.get(j).copied().unwrap_or(0) as u32
    }))
}

/// A big-endian remainder word (< P) at `b[o..]`, or NonCanonical.
fn dec1(b: &[u8], o: usize) -> Result<u32, Revert> {
    let v = be32(b, o);
    if v >= P {
        return Err(Revert::NonCanonical);
    }
    Ok(v)
}

/// `RiscZeroDeepAliChecker.check`: decode `coeff_u` (range checks), `eval_u` at z·ω^back, the
/// constraint polynomial (`result`), the check polynomial's value, `combo_u` (21).
pub fn checker(cu: &[u8], t: &Transcript, tr: &mut Trace) -> Result<(Ext, Ext, Vec<Ext>), Revert> {
    if cu.len() != CU_LEN {
        return Err(Revert::NonCanonical);
    }
    let mut vals: Vec<u32> = Vec::with_capacity(4 * NCOEFF_U);
    let mut o = 0;
    for l in 0..(4 * NCOEFF_U) / 8 {
        if l == CU_SHORT_LIMB {
            vals.extend(dec_n(&cu[o..o + CU_SHORT_BYTES], 4)?);
            o += CU_SHORT_BYTES;
        } else {
            vals.extend(dec8(cu, o)?);
            o += 31;
        }
    }
    let mut rem = [0u32; 4];
    for (i, r) in rem.iter_mut().enumerate() {
        *r = be32(cu, o + 4 * i);
    }
    if rem.iter().any(|r| *r >= P) {
        return Err(Revert::NonCanonical);
    }
    vals.extend(rem);
    let coeff_u: Vec<Ext> = vals
        .chunks_exact(4)
        .map(|c| Ext::from_u32s(c.try_into().unwrap()))
        .collect();
    let z = t.z;
    let back_one = Fp(ROU_REV[PO2 as usize]);
    // eval_u (verify/mod.rs:323-339)
    let mut eval_u = Vec::with_capacity(NTAPS);
    let mut cur = 0;
    for reg in &TAPS.regs {
        for i in 0..reg.size {
            let x = z.scale(back_one.pow(reg.backs[i] as u64));
            eval_u.push(poly_eval(&coeff_u[cur..cur + reg.size], x));
        }
        cur += reg.size;
    }
    // The constraint polynomial over [eval_u | out | mix] (the 8 parts, in one interpreter).
    let result = DEF.eval(t.poly_mix, &eval_u, &t.outw, &t.mix);
    // The check polynomial's value (verify/mod.rs:350-381).
    let mut check = Ext::ZERO;
    for (i, rmi) in [0usize, 2, 1, 3].iter().enumerate() {
        let zi = z.pow(i as u64);
        for k in 0..4 {
            check = check + coeff_u[NTAPS + rmi + 4 * k] * zi * Ext::unit(k);
        }
    }
    check = check * ((z.scale(Fp(3))).pow(1 << PO2) - Ext::ONE);
    tr.put("result", trace::ext(&result));
    tr.put("check", trace::ext(&check));
    // combo_u (verify/mod.rs:398-436).
    let tot_backs = TAPS.combo_taps.len();
    let mut combo_u = vec![Ext::ZERO; tot_backs + 1];
    let mut cur_mix = Ext::ONE;
    let mut cur = 0;
    for reg in &TAPS.regs {
        for i in 0..reg.size {
            let k = TAPS.combo_begin[reg.combo] + i;
            combo_u[k] = combo_u[k] + cur_mix * coeff_u[cur + i];
        }
        cur_mix = cur_mix * t.deep_mix;
        cur += reg.size;
    }
    for _ in 0..CHECK_SIZE {
        combo_u[tot_backs] = combo_u[tot_backs] + cur_mix * coeff_u[cur];
        cur += 1;
        cur_mix = cur_mix * t.deep_mix;
    }
    tr.put("combo_u", trace::exts(&combo_u));
    Ok((result, check, combo_u))
}

/// `RiscZeroFinalPoly.evalAt`: the 64 final coefficients (every limb range-checked) at
/// ω₁₀^(pos mod 2¹⁰) for each position.
pub fn final_poly(fin: &[u8], positions: &[u32], tr: &mut Trace) -> Result<Vec<Ext>, Revert> {
    if fin.len() != FIN_LEN {
        return Err(Revert::NonCanonical);
    }
    let mut v = Vec::with_capacity(4 * FINAL_DEG);
    for l in 0..32 {
        v.extend(dec8(fin, 31 * l)?);
    }
    let coeffs: Vec<Ext> = (0..FINAL_DEG)
        .map(|i| Ext::from_u32s(core::array::from_fn(|j| v[j * FINAL_DEG + i])))
        .collect();
    tr.put("final", trace::exts(&coeffs));
    let w10 = Fp(ROU_FWD[10]);
    let g: Vec<Ext> = positions
        .iter()
        .map(|p| poly_eval(&coeffs, Ext::from_fp(w10.pow((p & 0x3ff) as u64))))
        .collect();
    for (q, x) in g.iter().enumerate() {
        tr.put(format!("q.{q}.final"), trace::ext(x));
    }
    Ok(g)
}

/// The tree index, Merkle levels below the top layer, leaf offset and length of the Merkle
/// helper's non-code tree `t` (0..5: accum, data, check, fri0, fri1, fri2).
fn tree_params(t: usize) -> (u32, u32, usize, usize) {
    let tree = STREAM_TREES[t];
    (
        (1 << tree.depth()) - 1,
        tree.depth() - 4,
        tree.leaf_offset(),
        tree.leaf_bytes(),
    )
}

/// A 32-byte calldata word at `o` (zeros past the end, as `calldataload` past `data` reads its
/// zero padding).
fn word_at(b: &[u8], o: usize) -> Digest {
    let mut w = [0u8; 32];
    if o < b.len() {
        let n = (b.len() - o).min(32);
        w[..n].copy_from_slice(&b[o..o + n]);
    }
    w
}

fn leaf_hash(bytes: &[u8]) -> Digest {
    hash_packed(bytes)
}

/// `RiscZeroQueryMerkle.verify`: code paths (5 levels) to the level-16 table, then each non-code
/// tree's multiproof, then exact stream consumption. Returns each query's 6 top-layer nodes.
// The loops follow the contract's index loops.
#[allow(clippy::needless_range_loop)]
pub fn merkle(pos: &[u32], table: &CodeTable, data: &[u8]) -> Result<Vec<[Digest; 6]>, Revert> {
    let n = pos.len();
    if data.len() < n * MIN_CHUNK_PER_QUERY {
        return Err(Revert::Format);
    }
    let code_s = n * LEAF_REGION;
    let mut sp = code_s + n * CODE_SIBS_BYTES;
    for (k, &p) in pos.iter().enumerate() {
        // The code leaf: limb 0 zero-extended from 28 to 31 bytes.
        let mut leaf = vec![0u8; 3];
        let lo = k * LEAF_REGION + Tree::Code.leaf_offset();
        leaf.extend(&data[lo..lo + Tree::Code.leaf_bytes()]);
        let mut cur = leaf_hash(&leaf);
        let mut idx = p;
        for s in 0..CODE_SENT {
            let sib = word_at(data, code_s + CODE_SIBS_BYTES * k + 32 * s);
            cur = if idx & 1 == 1 {
                hash_pair(&sib, &cur)
            } else {
                hash_pair(&cur, &sib)
            };
            idx >>= 1;
        }
        if table.entry(p >> 5) != cur {
            return Err(Revert::CodeTableMismatch(k as u32));
        }
    }
    let mut tops = vec![[[0u8; 32]; 6]; n];
    for t in 0..6 {
        let (imask, levels, off, len) = tree_params(t);
        // The masked queries' (index, leaf hash), sorted by index; equal indices must carry
        // equal leaves.
        let mut set: Vec<(u32, Digest)> = Vec::with_capacity(n);
        for (k, &p) in pos.iter().enumerate() {
            let i = p & imask;
            let lo = k * LEAF_REGION + off;
            let h = leaf_hash(&data[lo..lo + len]);
            match set.binary_search_by_key(&i, |e| e.0) {
                Ok(j) => {
                    if set[j].1 != h {
                        return Err(Revert::MergedLeafMismatch(t as u32));
                    }
                }
                Err(j) => set.insert(j, (i, h)),
            }
        }
        // Level by level: a sibling in the set pairs, else it comes from the stream.
        for _ in 0..levels {
            let mut next = Vec::with_capacity(set.len());
            let mut r = 0;
            while r < set.len() {
                let (i, h) = set[r];
                let sib = if i & 1 == 0 && r + 1 < set.len() && set[r + 1].0 == i + 1 {
                    r += 2;
                    set[r - 1].1
                } else {
                    let w = word_at(data, sp);
                    sp += 32;
                    r += 1;
                    w
                };
                let parent = if i & 1 == 1 {
                    hash_pair(&sib, &h)
                } else {
                    hash_pair(&h, &sib)
                };
                next.push((i >> 1, parent));
            }
            set = next;
        }
        for (k, &p) in pos.iter().enumerate() {
            let top = (p & imask) >> levels;
            let j = set.binary_search_by_key(&top, |e| e.0).expect("top node");
            tops[k][t] = set[j].1;
        }
    }
    if sp != data.len() {
        return Err(Revert::Format);
    }
    Ok(tops)
}

/// The session values the DEEP/FRI helper reads from the blob.
pub struct Sess {
    pub z: Ext,
    pub deep_mix: Ext,
    pub fold_mix: [Ext; 3],
    pub combo_u: Vec<Ext>,
}

/// `RiscZeroQueryDeepFri.run`: per masked query (slot order) decode its leaves (range checks),
/// the DEEP value, then each FRI round's leaf, check and fold; returns the final goals.
/// `queries` are the masked queries' indices (for the trace).
// The loops follow the contract's index loops.
#[allow(clippy::needless_range_loop)]
pub fn deep_fri(
    sess: &Sess,
    pos: &[u32],
    queries: &[usize],
    leaves: &[u8],
    tr: &mut Trace,
) -> Result<Vec<Ext>, Revert> {
    let n = pos.len();
    if leaves.len() != n * LEAF_REGION {
        return Err(Revert::NonCanonical);
    }
    let taps = &*TAPS;
    let back_one = Fp(ROU_REV[PO2 as usize]);
    let ncombo = taps.combo_begin.len() - 1;
    let tot_backs = taps.combo_taps.len();
    // Mix powers: one per register, then 16 for the check columns.
    let mut pows = Vec::with_capacity(taps.regs.len() + CHECK_SIZE);
    let mut cm = Ext::ONE;
    for _ in 0..taps.regs.len() + CHECK_SIZE {
        pows.push(cm);
        cm = cm * sess.deep_mix;
    }
    let mut goals = Vec::with_capacity(n);
    for (k, &p) in pos.iter().enumerate() {
        let l = k * LEAF_REGION;
        // Rows: accum 12, code 23 (limb 0 of 28 B), data 128, check 16.
        let mut accum = dec8(leaves, l)?.to_vec();
        for i in 0..4 {
            accum.push(dec1(leaves, l + 31 + 4 * i)?);
        }
        let mut code = dec_n(&leaves[l + 47..l + 75], 7)?.to_vec();
        code.extend(dec8(leaves, l + 75)?);
        for i in 0..7 {
            code.push(dec1(leaves, l + 106 + 4 * i)?);
        }
        let mut data = Vec::with_capacity(128);
        for i in 0..16 {
            data.extend(dec8(leaves, l + 134 + 31 * i)?);
        }
        let mut check = dec8(leaves, l + 630)?.to_vec();
        check.extend(dec8(leaves, l + 661)?);
        let rows = [accum, code, data];
        // The DEEP value (verify/mod.rs:234-273, fri_eval_taps).
        let x = Fp(ROU_FWD[LDE_PO2 as usize]).pow(p as u64);
        let xe = Ext::from_fp(x);
        let mut tot = vec![Ext::ZERO; ncombo + 1];
        for (reg, cur) in taps.regs.iter().zip(&pows) {
            tot[reg.combo] = tot[reg.combo] + cur.scale(Fp(rows[reg.group][reg.offset]));
        }
        for i in 0..CHECK_SIZE {
            tot[ncombo] = tot[ncombo] + pows[taps.regs.len() + i].scale(Fp(check[i]));
        }
        let mut goal = Ext::ZERO;
        for i in 0..ncombo {
            let (b, e) = (taps.combo_begin[i], taps.combo_begin[i + 1]);
            let num = tot[i] - poly_eval(&sess.combo_u[b..e], xe);
            let mut div = Ext::ONE;
            for back in &taps.combo_taps[b..e] {
                div = div * (xe - sess.z.scale(back_one.pow(*back as u64)));
            }
            goal = goal + num * div.inv();
        }
        let cnum = tot[ncombo] - sess.combo_u[tot_backs];
        let cdiv = xe - sess.z.pow(4);
        goal = goal + cnum * cdiv.inv();
        let q = queries[k];
        tr.put(format!("q.{q}.deep"), trace::ext(&goal));
        // FRI rounds: leaf at L + 692 / 940 / 1188, arity 16, 16, 8.
        let rounds: [(usize, usize, u32, usize); 3] =
            [(692, 16, 17, 21), (940, 16, 13, 17), (1_188, 8, 10, 13)];
        for (r, (off, arity, sh, root_po2)) in rounds.into_iter().enumerate() {
            let mut v = Vec::with_capacity(4 * arity);
            for i in 0..(4 * arity) / 8 {
                v.extend(dec8(leaves, l + off + 31 * i)?);
            }
            let data_ext: Vec<Ext> = (0..arity)
                .map(|i| Ext::from_u32s(core::array::from_fn(|j| v[j * arity + i])))
                .collect();
            let quot = ((p >> sh) as usize) & (arity - 1);
            if data_ext[quot] != goal {
                return Err(Revert::FoldMismatch(k as u32, r as u32));
            }
            let group = p & ((1 << sh) - 1);
            let inv_wk = Fp(ROU_REV[root_po2]).pow(group as u64);
            goal = poly_eval(&interpolate(&data_ext), sess.fold_mix[r].scale(inv_wk));
            tr.put(format!("q.{q}.goal.{r}"), trace::ext(&goal));
        }
        goals.push(goal);
    }
    Ok(goals)
}

/// q_i = keccak256(0x05 ‖ A ‖ D ‖ C ‖ F1 ‖ F2 ‖ F3 ‖ g_i) (App. C.6).
pub fn query_digest(tops: &[Digest; 6], g: &Ext) -> Digest {
    let mut m = Vec::with_capacity(225);
    m.push(TAG_QUERY);
    for t in tops {
        m.extend(t);
    }
    m.extend(g.packed());
    keccak256(&m)
}

/// The fixed part's top-layer nodes a position reaches (accum, data, check, fri0..2).
fn fixed_tops(fp: &[u8], p: u32) -> [Digest; 6] {
    let at = |o: usize, i: u32| -> Digest {
        fp[o + 32 * i as usize..o + 32 * i as usize + 32]
            .try_into()
            .unwrap()
    };
    [
        at(O_ACCUM, p >> 17),
        at(O_DATA, p >> 17),
        at(O_CHECK, p >> 17),
        at(O_FRI, (p & 0x1ffff) >> 13),
        at(O_FRI + 512, (p & 0x1fff) >> 9),
        at(O_FRI + 1024, (p & 0x3ff) >> 6),
    ]
}

/// An open session: its blob and the queries verified so far. Read-only outside this crate.
pub struct Session {
    pub(crate) blob: Vec<u8>,
    pub(crate) done: u64,
}

impl Session {
    /// The blob `openSession` stored: q[17] ‖ pos[17] ‖ z ‖ DEEP mix ‖ fold mixes ‖ combo_u ‖
    /// claim.
    pub fn blob(&self) -> &[u8] {
        &self.blob
    }

    /// The mask of the queries verified so far.
    pub fn done(&self) -> u64 {
        self.done
    }

    /// The claim digest the fixed part states: unproven until [Self::done] is every query (a
    /// fact is the only proof signal, [Facts::verified_at]).
    pub fn stated_claim(&self) -> Digest {
        self.blob[B_CLAIM..B_CLAIM + 32].try_into().unwrap()
    }
}

/// The fact registry. Its state is read-only outside this crate: a session opens only through
/// [Facts::open_session], and a fact is set only by [Facts::verify_queries].
pub struct Facts<'t> {
    pub(crate) table: &'t CodeTable,
    pub(crate) opts: Opts,
    pub(crate) sessions: HashMap<Digest, Session>,
    pub(crate) verified_at: HashMap<Digest, u64>,
    pub(crate) block: u64,
}

impl<'t> Facts<'t> {
    pub fn new(table: &'t CodeTable) -> Self {
        Self::with_opts(table, Opts::default())
    }

    /// A registry that checks with `opts` (outside this crate, only [Opts::default] can be
    /// built unless the `test-hooks` feature is on).
    pub fn with_opts(table: &'t CodeTable, opts: Opts) -> Self {
        Facts {
            table,
            opts,
            sessions: HashMap::new(),
            verified_at: HashMap::new(),
            block: 1,
        }
    }

    /// The code table the registry checks code openings against.
    pub fn table(&self) -> &'t CodeTable {
        self.table
    }

    /// The options it checks with.
    pub fn opts(&self) -> &Opts {
        &self.opts
    }

    /// The open session `sid`.
    pub fn session(&self, sid: &Digest) -> Option<&Session> {
        self.sessions.get(sid)
    }

    /// The block at which `claim`'s fact was set (`verifiedAt[claim]`), if it was.
    pub fn verified_at(&self, claim: &Digest) -> Option<u64> {
        self.verified_at.get(claim).copied()
    }

    /// Every fact: (claim digest, block).
    pub fn facts(&self) -> impl Iterator<Item = (&Digest, u64)> {
        self.verified_at.iter().map(|(c, b)| (c, *b))
    }

    /// The current block (one per call).
    pub fn block(&self) -> u64 {
        self.block
    }

    /// `openSession(fixedPart)`: the session id, or the first failing check's error.
    pub fn open_session(&mut self, fp: &[u8], tr: &mut Trace) -> Result<Digest, Revert> {
        self.block += 1;
        if fp.len() != FIXED_LEN {
            return Err(Revert::Format);
        }
        let sid = keccak256(fp);
        if self.sessions.contains_key(&sid) {
            return Ok(sid);
        }
        let t = transcript(fp, &self.opts, tr)?;
        let (result, check, combo_u) = checker(&fp[O_CU..O_NB], &t, tr)?;
        if result != check {
            return Err(Revert::ConstraintCheck);
        }
        let g = final_poly(&fp[O_FIN..O_NQ], &t.positions, tr)?;
        // The blob: q[17] ‖ pos[17] ‖ z ‖ DEEP mix ‖ fold mixes ‖ combo_u ‖ claim.
        let mut blob = Vec::with_capacity(BLOB_LEN);
        for (i, p) in t.positions.iter().enumerate() {
            blob.extend(query_digest(&fixed_tops(fp, *p), &g[i]));
        }
        for p in &t.positions {
            blob.extend(p.to_be_bytes());
        }
        for e in [t.z, t.deep_mix, t.fold_mix[0], t.fold_mix[1], t.fold_mix[2]] {
            blob.extend(e.ext16());
        }
        for e in &combo_u {
            blob.extend(e.ext16());
        }
        blob.extend(t.claim);
        assert_eq!(blob.len(), BLOB_LEN);
        self.sessions.insert(sid, Session { blob, done: 0 });
        Ok(sid)
    }

    /// `verifyQueries(sessionId, queryMask, data)`.
    pub fn verify_queries(
        &mut self,
        sid: &Digest,
        mask: u64,
        data: &[u8],
        tr: &mut Trace,
    ) -> Result<(), Revert> {
        self.block += 1;
        let Some(s) = self.sessions.get(sid) else {
            return Err(Revert::UnknownSession);
        };
        if mask == 0 || mask > ALL_QUERIES {
            return Err(Revert::BadMask);
        }
        let queries: Vec<usize> = (0..QUERIES).filter(|i| mask >> i & 1 == 1).collect();
        let n = queries.len();
        if data.len() < MIN_CHUNK_PER_QUERY * n {
            return Err(Revert::Format);
        }
        let blob = &s.blob;
        let pos: Vec<u32> = queries.iter().map(|&i| be32(blob, B_POS + 4 * i)).collect();
        let e = |j: usize| Ext::from_ext16(&blob[B_SESS + 16 * j..]);
        let sess = Sess {
            z: e(0),
            deep_mix: e(1),
            fold_mix: [e(2), e(3), e(4)],
            combo_u: (5..26).map(e).collect(),
        };
        let tops = merkle(&pos, self.table, data)?;
        let goals = deep_fri(&sess, &pos, &queries, &data[..LEAF_REGION * n], tr)?;
        for (k, &i) in queries.iter().enumerate() {
            if query_digest(&tops[k], &goals[k]).as_slice() != &blob[32 * i..32 * i + 32] {
                return Err(Revert::BadQuery(i as u32));
            }
        }
        let s = self.sessions.get_mut(sid).unwrap();
        s.done |= mask;
        if s.done == ALL_QUERIES {
            let claim: Digest = s.blob[B_CLAIM..B_CLAIM + 32].try_into().unwrap();
            self.verified_at.entry(claim).or_insert(self.block);
        }
        Ok(())
    }
}

/// A session's outcome: the claim digest whose fact it set, or the failing transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Accept {
        claim: Digest,
    },
    /// `tx` 0 is `openSession`, `tx` k ≥ 1 the k-th `verifyQueries` (mask `mask`).
    Reject {
        tx: usize,
        mask: u64,
        revert: Revert,
    },
    /// Every call succeeded but the chunks left queries unverified: no fact.
    NoFact {
        done: u64,
    },
}

impl Verdict {
    /// `openSession:Error(args)` or `verifyQueries[k]:Error(args)` (k from 0), or `accept`.
    pub fn site(&self) -> String {
        match self {
            Verdict::Accept { .. } => "accept".into(),
            Verdict::Reject { tx: 0, revert, .. } => format!("openSession:{revert}"),
            Verdict::Reject { tx, revert, .. } => format!("verifyQueries[{}]:{revert}", tx - 1),
            Verdict::NoFact { done } => format!("nofact(done={done:#x})"),
        }
    }
}

/// Runs a whole session (fresh registry): `openSession(fixed)`, then each chunk; accepted when
/// the claim's fact is set after the last.
pub fn run_session(
    table: &CodeTable,
    opts: Opts,
    fixed: &[u8],
    chunks: &[(u64, Vec<u8>)],
    tr: &mut Trace,
) -> Verdict {
    let mut f = Facts::with_opts(table, opts);
    let v = (|| {
        let sid = f.open_session(fixed, tr).map_err(|r| (0, 0, r))?;
        for (k, (mask, data)) in chunks.iter().enumerate() {
            f.verify_queries(&sid, *mask, data, tr)
                .map_err(|r| (k + 1, *mask, r))?;
        }
        Ok(sid)
    })();
    let verdict = match v {
        Err((tx, mask, revert)) => Verdict::Reject { tx, mask, revert },
        Ok(sid) => {
            let s = &f.sessions[&sid];
            let claim: Digest = s.blob[B_CLAIM..B_CLAIM + 32].try_into().unwrap();
            if f.verified_at.contains_key(&claim) {
                Verdict::Accept { claim }
            } else {
                Verdict::NoFact { done: s.done }
            }
        }
    };
    if !matches!(verdict, Verdict::Accept { .. }) {
        tr.site = Some(verdict.site());
    }
    verdict
}

/// The model's own check of the constants Facts embeds.
pub fn state0() -> Digest {
    let mut rng = Rng::new();
    rng.mix(&crate::hash::hash_elems(&K1_INFO.map(|b| b as u32)));
    rng.mix(&crate::hash::hash_elems(&CIRCUIT_INFO.map(|b| b as u32)));
    rng.s
}
