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

//! The registry encoding CST-R (§4.1, App. C.1, C.2, C.6) as the codec
//! (the CST-R reference codec, `cstr.py`) defines it: the 14,384-byte fixed part, and
//! per chunk the leaf region (1,312 B per masked query, slot order), the code siblings to level
//! 16 (160 B per query) and the six non-code trees' multiproof streams (level by level, the
//! missing siblings of the set of distinct indices in ascending order). [encode_session]
//! refuses a seal whose pinned fields differ; [decode_session] re-inserts them, so
//! `decode(encode(s)) == s`. [Force] writes the encoding-level negatives of App. F.3 that the
//! encoder otherwise refuses.

use anyhow::{bail, ensure, Result};

use crate::{
    consts::*,
    facts::{root_words, transcript, Opts},
    field::{mont_decode, mont_encode, P},
    hash::{hash_packed, hash_pair, pack, Digest, Limb},
    seal::{Opening, Seal},
    table::CodeTable,
    trace::Trace,
};

/// An encoder refusal (the seal cannot be registry-encoded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal(pub String);

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        write!(f, "encoder refusal: {}", self.0)
    }
}

impl std::error::Error for Refusal {}

/// The unbound plan's refusal: the withheld query's (query 16's) position repeats an earlier
/// query's, so the openings at that position are published before the final chunk (App. E.2,
/// *Final chunk*) and anyone could complete the session. The prover re-grinds the query proof
/// of work past it; the bound plans carry the seal. An encoder refusal ([crate::is_refusal]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WithheldPositionRepeats {
    /// The earlier query at the same position.
    pub query: usize,
    /// The position.
    pub position: u32,
}

impl core::fmt::Display for WithheldPositionRepeats {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        write!(
            f,
            "encoder refusal: the withheld query's position {} repeats query {}'s",
            self.position, self.query
        )
    }
}

impl std::error::Error for WithheldPositionRepeats {}

/// The earlier query whose position the withheld query (16) repeats, if any: an unbound plan
/// of these positions is refused ([WithheldPositionRepeats]).
pub fn withheld_repeat(positions: &[u32; QUERIES]) -> Option<WithheldPositionRepeats> {
    let position = positions[QUERIES - 1];
    positions[..QUERIES - 1]
        .iter()
        .position(|p| *p == position)
        .map(|query| WithheldPositionRepeats { query, position })
}

macro_rules! refuse {
    ($($a:tt)*) => { return Err(Refusal(format!($($a)*))) };
}

fn canon(words: &[u32], what: &str) -> Result<Vec<u32>, Refusal> {
    words
        .iter()
        .map(|w| {
            if *w >= P {
                Err(Refusal(format!("{what}: word {w} not below P")))
            } else {
                Ok(mont_decode(*w))
            }
        })
        .collect()
}

/// Pack canonical values with limb `short.0` sent as its low `short.1` bytes, bound P^`short.2`
/// (as [unpack] reads it): the limb's values past its first `short.2` must be zero (App. C.2:
/// `coeff_u[23]`, the code leaf's column 7), so the limb is below P^4 (16 B) or P^7 (28 B).
fn pack_short(vals: &[u32], short: Option<(usize, usize, usize)>) -> Result<Vec<u8>, Refusal> {
    let b = pack(vals);
    let Some((limb, keep, digits)) = short else {
        return Ok(b);
    };
    let dropped = &vals[8 * limb + digits..8 * limb + 8];
    if dropped.iter().any(|v| *v != 0) {
        refuse!(
            "limb {limb}: values {}..{} not zero (zero column not zero)",
            8 * limb + digits,
            8 * limb + 8
        );
    }
    // Below P^digits, the limb fits its bytes.
    let s = 31 * limb;
    assert!(b[s..s + 31 - keep].iter().all(|x| *x == 0));
    Ok([&b[..s], &b[s + 31 - keep..]].concat())
}

/// The fixed part. Refuses a seal whose pinned fields differ (even `out[0..16]`, po2, the code
/// top layer), any field word ≥ P, or a nonzero `coeff_u[23]`.
pub fn encode_fixed(s: &Seal, table: &CodeTable, force: &Force) -> Result<Vec<u8>, Refusal> {
    let rw = root_words();
    if !force.any_root {
        for (i, w) in rw.iter().enumerate() {
            if s.out[2 * i] != mont_encode(*w) {
                refuse!("out[{}] is not ALLOWED_CONTROL_ROOT's word", 2 * i);
            }
        }
    }
    if s.po2 != PO2 && !force.any_po2 {
        refuse!("po2 is {}, not 17", s.po2);
    }
    if s.code_top != table.top() {
        refuse!("code top layer is not the code table's");
    }
    let out = canon(&s.out, "out")?;
    let mut b = Vec::with_capacity(FIXED_LEN);
    for i in (1..16).step_by(2).chain(16..32) {
        b.extend(out[i].to_be_bytes());
    }
    for t in [&s.data_top, &s.accum_top, &s.check_top] {
        for d in t.iter() {
            b.extend(d);
        }
    }
    canon(&s.nonce_a, "nonce A")?;
    for w in s.nonce_a {
        b.extend(w.to_be_bytes());
    }
    b.extend(pack_short(
        &canon(&s.coeff_u, "coeff_u")?,
        Some((CU_SHORT_LIMB, CU_SHORT_BYTES, CU_SHORT_DIGITS)),
    )?);
    canon(&s.nonce_b, "nonce B")?;
    for w in s.nonce_b {
        b.extend(w.to_be_bytes());
    }
    for t in &s.fri_tops {
        for d in t.iter() {
            b.extend(d);
        }
    }
    b.extend(pack(&canon(&s.final_coeffs, "final coefficients")?));
    canon(&s.nonce_q, "query nonce")?;
    for w in s.nonce_q {
        b.extend(w.to_be_bytes());
    }
    assert_eq!(b.len(), FIXED_LEN);
    Ok(b)
}

/// A leaf in pack form (code limb 0 as 28 bytes).
pub fn encode_leaf(t: Tree, leaf: &[u32]) -> Result<Vec<u8>, Refusal> {
    let vals = canon(leaf, &format!("{} leaf", t.name()))?;
    pack_short(&vals, (t == Tree::Code).then_some(CODE_SHORT))
}

/// One chunk's data for the masked queries `qs` (any order; slot order is ascending).
pub fn encode_chunk(
    s: &Seal,
    positions: &[u32; QUERIES],
    qs: &[usize],
    table: &CodeTable,
) -> Result<Vec<u8>, Refusal> {
    let mut qs = qs.to_vec();
    qs.sort();
    qs.dedup();
    let mut b = Vec::new();
    for &q in &qs {
        for t in TREES {
            b.extend(encode_leaf(t, &s.opening(q, t).leaf)?);
        }
    }
    for &q in &qs {
        let path = &s.opening(q, Tree::Code).path;
        if path[CODE_SENT..] != table.upper_siblings(positions[q])[..] {
            refuse!("query {q}: code path above level 16 is not the code table's");
        }
        for d in &path[..CODE_SENT] {
            b.extend(d);
        }
    }
    for t in STREAM_TREES {
        let idx: Vec<(usize, u32)> = qs.iter().map(|&q| (q, t.index(positions[q]))).collect();
        // Equal indices carry equal leaves (the verifier requires it).
        for (a, ia) in &idx {
            for (c, ic) in &idx {
                if ia == ic && s.opening(*a, t).leaf != s.opening(*c, t).leaf {
                    refuse!("equal {} indices with different leaves", t.name());
                }
            }
        }
        for k in 0..t.path_len() {
            let mut set: Vec<u32> = idx.iter().map(|(_, i)| i >> k).collect();
            set.sort();
            set.dedup();
            for &i in &set {
                if set.binary_search(&(i ^ 1)).is_err() {
                    let q = idx.iter().find(|(_, x)| x >> k == i).unwrap().0;
                    b.extend(s.opening(q, t).path[k]);
                }
            }
        }
    }
    Ok(b)
}

/// The codec's chunk plans (App. E.2): unbound, queries 0..15 sorted by (position, index) into
/// 8 + 8 and query 16 alone (withheld until last); bound, all 17 into 9 + 8; `all`, one
/// 17-query chunk. The unbound plan refuses positions where query 16's repeats an earlier
/// query's ([WithheldPositionRepeats]): its openings would be public before the final chunk.
pub fn chunk_plan(positions: &[u32; QUERIES], plan: &str) -> Result<Vec<Vec<usize>>> {
    if plan == "unbound" {
        if let Some(r) = withheld_repeat(positions) {
            return Err(r.into());
        }
    }
    let (n, sizes, tail): (usize, &[usize], bool) = match plan {
        "unbound" => (QUERIES - 1, &[8, 8], true),
        "bound" => (QUERIES, &[9, 8], false),
        "all" => (QUERIES, &[17], false),
        _ => bail!("unknown plan {plan}"),
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&q| (positions[q], q));
    let mut out = Vec::new();
    let mut k = 0;
    for &size in sizes {
        let mut c = order[k..k + size].to_vec();
        c.sort();
        out.push(c);
        k += size;
    }
    if tail {
        out.push(vec![QUERIES - 1]);
    }
    Ok(out)
}

pub fn mask_of(qs: &[usize]) -> u64 {
    qs.iter().fold(0, |m, q| m | 1 << q)
}

/// The positions a fixed part's transcript draws (PoW checks ablated and the statement
/// unchecked: the encoder replays, it does not verify, so the positions of a fixed part Facts
/// would refuse come back too).
pub fn positions_of(fixed: &[u8], opts: Opts) -> Result<[u32; QUERIES]> {
    let o = Opts {
        ablate_pow: [true; 3],
        skip_statement: true,
        ..opts
    };
    match transcript(fixed, &o, &mut Trace::default()) {
        Ok(t) => Ok(t.positions),
        Err(e) => bail!("fixed part does not replay: {e}"),
    }
}

/// An encoded session: the fixed part, then `(mask, data)` per chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Session {
    pub fixed: Vec<u8>,
    pub chunks: Vec<(u64, Vec<u8>)>,
    pub positions: [u32; QUERIES],
}

/// Encodes `seal` (LE words) with `plan`.
pub fn encode_session(words: &[u32], table: &CodeTable, plan: &str) -> Result<Session> {
    let s = Seal::parse(words).ok_or_else(|| Refusal("seal length".into()))?;
    encode_seal(&s, table, plan, &Force::default())
}

pub fn encode_seal(s: &Seal, table: &CodeTable, plan: &str, force: &Force) -> Result<Session> {
    let fixed = encode_fixed(s, table, force)?;
    let positions = positions_of(&fixed, Opts::default())?;
    let chunks = chunk_plan(&positions, plan)?
        .into_iter()
        .map(|qs| Ok((mask_of(&qs), encode_chunk(s, &positions, &qs, table)?)))
        .collect::<Result<Vec<_>, Refusal>>()?;
    // A multiproof sends one copy of each sibling that several queries' paths share, and none
    // of a sibling another masked query's subtree gives: a seal whose copies differ is not what
    // its encoding decodes to, so it is refused (decode(encode(s)) == s for every encoded s).
    if !force.any_po2 && !force.any_root {
        match decode_session(&fixed, &chunks, table) {
            Ok(back) if back == *s => {}
            _ => {
                return Err(Refusal(
                    "encoding does not reproduce the seal (path copies differ)".into(),
                )
                .into())
            }
        }
    }
    Ok(Session {
        fixed,
        chunks,
        positions,
    })
}

// ------------------------------------------------------------------------------- decoding

fn rd32(b: &[u8], o: usize) -> Result<u32> {
    ensure!(o + 4 <= b.len(), "short");
    let v = u32::from_be_bytes(b[o..o + 4].try_into().unwrap());
    ensure!(v < P, "word not below P");
    Ok(v)
}

/// Unpack `n` canonical values (limb `short.0` of `short.1` bytes, bound P^digits) into
/// Montgomery words; every limb and word must be canonical.
fn unpack(b: &[u8], n: usize, short: Option<(usize, usize, usize)>) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(n);
    let mut o = 0;
    for g in 0..n / 8 {
        let (len, digits) = match short {
            Some((l, bytes, d)) if l == g => (bytes, d),
            _ => (31, 8),
        };
        ensure!(o + len <= b.len(), "short");
        let x = Limb::from_be(&b[o..o + len]);
        ensure!(x.lt(&Limb::p_pow(digits)), "limb not canonical");
        let d = x.digits(8);
        out.extend(d.iter().map(|v| mont_encode(*v as u32)));
        o += len;
    }
    for _ in 0..n % 8 {
        out.push(mont_encode(rd32(b, o)?));
        o += 4;
    }
    ensure!(o == b.len(), "packed length");
    Ok(out)
}

fn digests_at(b: &[u8], o: usize, n: usize) -> Vec<Digest> {
    (0..n)
        .map(|i| b[o + 32 * i..o + 32 * i + 32].try_into().unwrap())
        .collect()
}

/// The watcher's decode: fixed part and chunks back to the Rust seal (constants re-inserted,
/// omitted siblings re-hashed).
///
/// `chunks` must be the `(queryMask, data)` of the session's *successful* `verifyQueries` calls
/// (any order, repeats allowed): every query at least once; an equal repeat is merged, and a
/// query given twice with different openings is refused, so one reverted call with a wrong
/// opening, mixed in, makes the decode refuse a session the chain completed. Filter to
/// successful calls first.
///
/// It is a pure inverse of the encoding, not a verdict: it checks that every value is canonical
/// and every length exact, and replays the transcript only for the positions (with the
/// proof-of-work checks ablated and the statement unchecked). It checks neither the proofs of
/// work nor the statement nor any opening; verify the decoded seal with the Rust verifier:
/// `risc0_zkvm::verify_keccak_identity_seal(&seal.to_words())`, which checks the code and the
/// statement and returns the claim digest the seal proves (compare it with the session's).
pub fn decode_session(fixed: &[u8], chunks: &[(u64, Vec<u8>)], table: &CodeTable) -> Result<Seal> {
    ensure!(fixed.len() == FIXED_LEN, "fixed part of {} B", fixed.len());
    let mut out = [0u32; 32];
    let rw = root_words();
    for i in 0..8 {
        out[2 * i] = mont_encode(rw[i]);
    }
    for (k, i) in (1..16).step_by(2).chain(16..32).enumerate() {
        out[i] = mont_encode(rd32(fixed, 4 * k)?);
    }
    let positions = positions_of(fixed, Opts::default())?;
    let fri_tops = [0, 1, 2].map(|r| digests_at(fixed, O_FRI + 512 * r, 16));
    let mut s = Seal {
        out,
        po2: PO2,
        code_top: table.top().to_vec(),
        data_top: digests_at(fixed, O_DATA, 16),
        accum_top: digests_at(fixed, O_ACCUM, 16),
        check_top: digests_at(fixed, O_CHECK, 16),
        nonce_a: [rd32(fixed, O_NA)?, rd32(fixed, O_NA + 4)?],
        coeff_u: unpack(
            &fixed[O_CU..O_NB],
            4 * NCOEFF_U,
            Some((CU_SHORT_LIMB, CU_SHORT_BYTES, CU_SHORT_DIGITS)),
        )?,
        nonce_b: [rd32(fixed, O_NB)?, rd32(fixed, O_NB + 4)?],
        fri_tops,
        final_coeffs: unpack(&fixed[O_FIN..O_NQ], 4 * FINAL_DEG, None)?,
        nonce_q: [rd32(fixed, O_NQ)?, rd32(fixed, O_NQ + 4)?],
        queries: Vec::new(),
    };
    let mut got: Vec<Option<Vec<Opening>>> = vec![None; QUERIES];
    for (mask, data) in chunks {
        ensure!(*mask != 0 && *mask <= ALL_QUERIES, "BadMask");
        let qs: Vec<usize> = (0..QUERIES).filter(|q| mask >> q & 1 == 1).collect();
        let mut o = 0;
        let mut res: Vec<Vec<Opening>> = Vec::new();
        for _ in &qs {
            let mut opens = Vec::new();
            for t in TREES {
                let nb = t.leaf_bytes();
                ensure!(o + nb <= data.len(), "short leaf region");
                let short = (t == Tree::Code).then_some(CODE_SHORT);
                opens.push(Opening {
                    leaf: unpack(&data[o..o + nb], t.leaf_words(), short)?,
                    path: Vec::new(),
                });
                o += nb;
            }
            res.push(opens);
        }
        for (k, &q) in qs.iter().enumerate() {
            ensure!(o + CODE_SIBS_BYTES <= data.len(), "short code siblings");
            let mut path = digests_at(data, o, CODE_SENT);
            path.extend(table.upper_siblings(positions[q]));
            res[k][1].path = path;
            o += CODE_SIBS_BYTES;
        }
        for t in STREAM_TREES {
            let ti = TREES.iter().position(|x| *x == t).unwrap();
            let idx: Vec<u32> = qs.iter().map(|&q| t.index(positions[q])).collect();
            let mut set: Vec<(u32, Digest)> = Vec::new();
            for (k, i) in idx.iter().enumerate() {
                let h = hash_packed(&encode_leaf(t, &res[k][ti].leaf).unwrap());
                match set.binary_search_by_key(i, |e| e.0) {
                    Ok(j) => ensure!(
                        set[j].1 == h,
                        "merged {} index with different leaves",
                        t.name()
                    ),
                    Err(j) => set.insert(j, (*i, h)),
                }
            }
            let mut full_by_k: Vec<Vec<(u32, Digest)>> = Vec::new();
            for _ in 0..t.path_len() {
                let mut full = set.clone();
                for (i, _) in &set {
                    if set.binary_search_by_key(&(i ^ 1), |e| e.0).is_err() {
                        ensure!(o + 32 <= data.len(), "stream {} short", t.name());
                        full.push((i ^ 1, data[o..o + 32].try_into().unwrap()));
                        o += 32;
                    }
                }
                full.sort_by_key(|e| e.0);
                let mut up: Vec<(u32, Digest)> = Vec::new();
                for (i, _) in &set {
                    let p = i >> 1;
                    if up.last().map(|e| e.0) != Some(p) {
                        let l = full[full.binary_search_by_key(&(p << 1), |e| e.0).unwrap()].1;
                        let r =
                            full[full.binary_search_by_key(&((p << 1) | 1), |e| e.0).unwrap()].1;
                        up.push((p, hash_pair(&l, &r)));
                    }
                }
                full_by_k.push(full);
                set = up;
            }
            for (k, i) in idx.iter().enumerate() {
                res[k][ti].path = (0..t.path_len())
                    .map(|lv| {
                        let f = &full_by_k[lv];
                        f[f.binary_search_by_key(&((i >> lv) ^ 1), |e| e.0).unwrap()].1
                    })
                    .collect();
            }
        }
        ensure!(
            o == data.len(),
            "data not consumed exactly ({o} of {} B)",
            data.len()
        );
        // A re-sent query is a no-op on chain (§5) and can only verify again with the same
        // opening, so an equal repeat is merged; a different one cannot come from one session.
        for (k, &q) in qs.iter().enumerate() {
            match &got[q] {
                Some(prev) => ensure!(*prev == res[k], "query {q} twice with different openings"),
                None => got[q] = Some(res[k].clone()),
            }
        }
    }
    for (q, g) in got.into_iter().enumerate() {
        s.queries
            .push(g.ok_or_else(|| anyhow::anyhow!("query {q} missing"))?);
    }
    Ok(s)
}

// ------------------------------------------------------------------- forced encodings (F.3)

/// Options that write what the encoder refuses (App. F.3's encoding-level negatives, the
/// statement negatives' forced encodings). Outside this crate only [Force::default] (refuse)
/// can be built, unless the `test-hooks` feature (a test hook, which only this crate's tests
/// enable) makes the fields public.
#[derive(Clone, Debug, Default)]
pub struct Force {
    /// Encode a seal whose po2 word is not 17 (`I-PO2`: 17 is inserted, so its transcript
    /// replays with 17).
    #[cfg(feature = "test-hooks")]
    pub any_po2: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) any_po2: bool,
    /// Encode a seal whose even `out[0..16]` words are not the inner root (`N-ROOT`).
    #[cfg(feature = "test-hooks")]
    pub any_root: bool,
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) any_root: bool,
}

/// The first full limb (from `from`, `limbs` of them, at `b[o..]`) whose top digit w keeps
/// w + P in 31 bytes; returns its offset after rewriting it.
#[cfg(feature = "test-hooks")]
fn noncanon_limb(b: &mut [u8], o: usize, limbs: usize, skip: Option<usize>) -> Option<usize> {
    let mut at = o;
    for l in 0..limbs {
        let len = if Some(l) == skip { CU_SHORT_BYTES } else { 31 };
        if Some(l) != skip {
            let x = Limb::from_be(&b[at..at + 31]);
            let mut d: Vec<u32> = x.digits(8).iter().map(|v| *v as u32).collect();
            d[7] += P;
            let y = Limb::from_digits(&d);
            let bytes = y.to_be(32);
            if bytes[0] == 0 {
                b[at..at + 31].copy_from_slice(&bytes[1..]);
                return Some(at);
            }
        }
        at += len;
    }
    None
}

/// App. F.3's encoding-level negatives, applied to an honest encoding: what each rewrites (a
/// test hook: only with the `test-hooks` feature).
#[cfg(feature = "test-hooks")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noncanon {
    /// `I-NONCANON-OUT`: sent `out` word k (0..8 odd words, 8..24 half-words) as w + P.
    Out(usize),
    /// `I-NONCANON-COEFF`: w + P in the top digit of the first full `coeff_u` limb where it fits.
    Coeff,
    /// `I-NONCANON-FINAL`: the same in the final coefficients.
    Final,
    /// `I-NONCANON-LEAF-t`: the same in tree t's leaf of every masked query where it fits.
    Leaf(Tree),
    /// `I-NONCANON-REM`: remainder word r of `coeff_u` as w + P.
    RemCoeff(usize),
    /// `I-NONCANON-REM`: the accum leaf's first remainder word as w + P (every masked query).
    RemAccum,
    /// `I-NONCANON-REM`: the code leaf's first remainder word as w + P (every masked query).
    RemCode,
}

#[cfg(feature = "test-hooks")]
fn add_p_word(b: &mut [u8], o: usize) {
    let v = u32::from_be_bytes(b[o..o + 4].try_into().unwrap());
    b[o..o + 4].copy_from_slice(&(v + P).to_be_bytes());
}

/// Rewrites `sess` (an honest encoding) for `nc` (a test hook: only with the `test-hooks`
/// feature).
#[cfg(feature = "test-hooks")]
pub fn apply_noncanon(sess: &mut Session, nc: Noncanon) -> Result<()> {
    match nc {
        Noncanon::Out(k) => add_p_word(&mut sess.fixed, O_OUT + 4 * k),
        Noncanon::Coeff => {
            noncanon_limb(&mut sess.fixed, O_CU, 329, Some(CU_SHORT_LIMB))
                .ok_or_else(|| anyhow::anyhow!("no coeff_u limb fits"))?;
        }
        Noncanon::Final => {
            noncanon_limb(&mut sess.fixed, O_FIN, 32, None)
                .ok_or_else(|| anyhow::anyhow!("no final limb fits"))?;
        }
        Noncanon::RemCoeff(r) => add_p_word(&mut sess.fixed, O_CU + CU_LEN - 16 + 4 * r),
        Noncanon::Leaf(t) => {
            // Full limbs of the leaf: code's limb 1 (after the 28-byte limb 0), else from 0.
            let (skip, limbs) = match t {
                Tree::Code => (28, 1),
                _ => (0, t.leaf_words() / 8),
            };
            let mut any = false;
            for (mask, data) in sess.chunks.iter_mut() {
                for k in 0..mask.count_ones() as usize {
                    let o = k * LEAF_REGION + t.leaf_offset() + skip;
                    any |= noncanon_limb(data, o, limbs, None).is_some();
                }
            }
            ensure!(any, "no {} leaf limb fits", t.name());
        }
        Noncanon::RemAccum | Noncanon::RemCode => {
            let (t, at) = if nc == Noncanon::RemAccum {
                (Tree::Accum, 31)
            } else {
                (Tree::Code, 28 + 31)
            };
            for (mask, data) in sess.chunks.iter_mut() {
                for k in 0..mask.count_ones() as usize {
                    add_p_word(data, k * LEAF_REGION + t.leaf_offset() + at);
                }
            }
        }
    }
    Ok(())
}

/// Re-grind the proof-of-work sites `sites` (0 = A, 1 = B, 2 = query) of a fixed part in order,
/// as the model's transcript (`opts`) sees them: each nonce that fails is replaced by the
/// smallest valid one from 0. Returns the new nonces. A test hook (it replays the transcript
/// with every proof-of-work check ablated): only with the `test-hooks` feature.
#[cfg(feature = "test-hooks")]
pub fn regrind(fixed: &mut [u8], sites: &[usize], opts: Opts) -> Result<Vec<(usize, u64)>> {
    let at = [O_NA, O_NB, O_NQ];
    let mut out = Vec::new();
    for &site in sites {
        let o = Opts {
            ablate_pow: [true; 3],
            skip_statement: true,
            ..opts
        };
        let t = transcript(fixed, &o, &mut Trace::default())
            .map_err(|e| anyhow::anyhow!("replay: {e}"))?;
        if t.pow_ok[site] {
            continue;
        }
        let n = risc0_zkp::prove::pow::grind_cpu(&t.pow_states[site], POW_BITS[site], 0);
        let (hi, lo) = ((n >> 32) as u32, n as u32);
        fixed[at[site]..at[site] + 4].copy_from_slice(&hi.to_be_bytes());
        fixed[at[site] + 4..at[site] + 8].copy_from_slice(&lo.to_be_bytes());
        out.push((site, n));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The unbound plan refuses positions whose withheld query (16) repeats an earlier query's,
    /// with the typed refusal; the bound plans, and repeats within queries 0..15, are planned.
    #[test]
    fn unbound_plan_refuses_a_repeated_withheld_position() {
        let mut positions: [u32; QUERIES] = core::array::from_fn(|q| 1000 + 7 * q as u32);
        assert_eq!(withheld_repeat(&positions), None);
        assert_eq!(chunk_plan(&positions, "unbound").unwrap().len(), 3);
        // Within 0..15 (I-DUP-2's shape): still planned.
        positions[15] = positions[12];
        assert_eq!(withheld_repeat(&positions), None);
        chunk_plan(&positions, "unbound").unwrap();
        // Query 16 at query 5's position (I-DUP's shape).
        positions[16] = positions[5];
        let want = WithheldPositionRepeats {
            query: 5,
            position: positions[5],
        };
        assert_eq!(withheld_repeat(&positions), Some(want));
        let e = chunk_plan(&positions, "unbound").unwrap_err();
        assert_eq!(e.downcast_ref::<WithheldPositionRepeats>(), Some(&want));
        assert!(crate::is_refusal(&e));
        for plan in ["bound", "all"] {
            let qs: Vec<usize> = chunk_plan(&positions, plan).unwrap().concat();
            assert_eq!(qs.len(), QUERIES, "{plan}");
        }
    }

    /// A short limb goes out only when its dropped values are zero, the bound the watcher's
    /// decode reads it with: a limb that fits the bytes but is not below P^4 (P^7) is refused.
    #[test]
    fn short_limbs_need_their_dropped_values_zero() {
        let cu = Some((CU_SHORT_LIMB, CU_SHORT_BYTES, CU_SHORT_DIGITS));
        let mut vals = vec![0u32; 4 * NCOEFF_U];
        vals[8 * CU_SHORT_LIMB] = P - 1;
        vals[8 * CU_SHORT_LIMB + 3] = P - 1;
        let b = pack_short(&vals, cu).unwrap();
        assert_eq!(
            b.len(),
            31 * (vals.len() / 8) - (31 - CU_SHORT_BYTES) + 4 * (vals.len() % 8)
        );
        // P^4 < 2^128: 16 bytes hold it, but it is not below P^4.
        vals[8 * CU_SHORT_LIMB + 4] = 1;
        assert!(Limb::p_pow(4).to_be(31)[..31 - CU_SHORT_BYTES]
            .iter()
            .all(|x| *x == 0));
        let e = pack_short(&vals, cu).unwrap_err();
        assert!(e.0.contains("zero column not zero"), "{e}");
        vals[8 * CU_SHORT_LIMB + 4] = 0;
        vals[8 * CU_SHORT_LIMB + 7] = 1;
        assert!(pack_short(&vals, cu).is_err());

        let mut leaf = vec![0u32; Tree::Code.leaf_words()];
        leaf[6] = P - 1;
        assert_eq!(
            pack_short(&leaf, Some(CODE_SHORT)).unwrap().len(),
            Tree::Code.leaf_bytes()
        );
        // P^7 < 2^224: 28 bytes hold it.
        leaf[7] = 1;
        assert!(Limb::p_pow(7).to_be(31)[..3].iter().all(|x| *x == 0));
        let e = pack_short(&leaf, Some(CODE_SHORT)).unwrap_err();
        assert!(e.0.contains("zero column not zero"), "{e}");
    }
}
