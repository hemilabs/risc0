#!/usr/bin/env python3
# Copyright 2026 RISC Zero, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent model of the "keccak-256" hash suite (risc0-zkp `core::hash::keccak`).

Written from the suite's definition, not from the Rust code, and used to generate
`keccak256-suite-vectors.txt`, which the Rust test `keccak256_suite_vectors` recomputes.
Needs pycryptodome (`Crypto.Hash.keccak`, original Keccak padding).

    python3 keccak256-suite-model.py > keccak256-suite-vectors.txt
"""

from Crypto.Hash import keccak

P = 15 * 2**27 + 1
R = 2**32  # Montgomery radix of BabyBear


def k256(b: bytes) -> bytes:
    return keccak.new(digest_bits=256, data=b).digest()


def pack(vals):
    out = b""
    full = len(vals) // 8 * 8
    for g in range(0, full, 8):
        acc = sum(vals[g + j] * P**j for j in range(8))
        assert acc < 2**248
        out += acc.to_bytes(31, "big")
    for v in vals[full:]:
        assert v < P
        out += v.to_bytes(4, "big")
    return out


def hash_elems(vals) -> bytes:
    return k256(b"\x00" + pack(vals))


def hash_pair(a: bytes, b: bytes) -> bytes:
    return k256(b"\x01" + a + b)


def words_le(d: bytes):
    return [int.from_bytes(d[4 * i : 4 * i + 4], "little") for i in range(8)]


class Rng:
    def __init__(self):
        self.s = k256(b"RISC0-KECCAK-RNG-V1")
        self.ctr = 0
        self.buf = []

    def mix(self, d: bytes):
        self.s = k256(b"\x02" + self.s + d)
        self.ctr = 0
        self.buf = []

    def next_u32(self):
        if not self.buf:
            blk = k256(b"\x03" + self.s + self.ctr.to_bytes(8, "big"))
            self.ctr += 1
            self.buf = words_le(blk)
        return self.buf.pop(0)

    def random_bits(self, bits):
        w = self.next_u32()
        return w if bits >= 32 else w & ((1 << bits) - 1)

    def random_elem(self):
        # BabyBearElem::random: six words, val = (val << 32 | w) mod P each time
        val = 0
        for _ in range(6):
            val = ((val << 32) + self.next_u32()) % P
        return val

    def random_ext_elem(self):
        return [self.random_elem() for _ in range(4)]


def pow_hash(s: bytes, n: int) -> bytes:
    return k256(b"\x04" + s + n.to_bytes(8, "big"))


def pow_ok(h: bytes, bits: int) -> bool:
    return int.from_bytes(h, "big") >> (256 - bits) == 0


def smallest_nonce(s: bytes, bits: int, start: int = 0) -> int:
    """The smallest n >= start with both words (n >> 32, n mod 2^32) below P and a valid PoW."""
    n = start
    while True:
        hi, lo = n >> 32, n & 0xFFFFFFFF
        if lo >= P:
            n = (hi + 1) << 32
            continue
        assert hi < P
        if pow_ok(pow_hash(s, n), bits):
            return n
        n += 1


def raw_to_canonical(raw: int) -> int:
    # BabyBearElem::new_raw(x).as_u32() = x · R⁻¹ mod P
    return raw * pow(R, -1, P) % P


def hx(b: bytes) -> str:
    return b.hex()


def dec(vals) -> str:
    return ",".join(str(v) for v in vals)


def main():
    v = []
    v.append(("keccak256/empty", hx(k256(b""))))
    v.append(("keccak256/abc", hx(k256(b"abc"))))
    v.append(("keccak256/a*200", hx(k256(b"a" * 200))))
    v.append(("keccak256/a*135", hx(k256(b"a" * 135))))
    v.append(("keccak256/a*136", hx(k256(b"a" * 136))))

    v.append(("elems/empty", hx(hash_elems([]))))
    v.append(("elems/1..=7", hx(hash_elems(list(range(1, 8))))))
    v.append(("elems/1..=8", hx(hash_elems(list(range(1, 9))))))
    v.append(("elems/0..20", hx(hash_elems(list(range(20))))))
    v.append(("elems/max*8", hx(hash_elems([P - 1] * 8))))
    v.append(("elems/max*9", hx(hash_elems([P - 1] * 9))))
    # The recursion header H(out ‖ po2): 32 outputs, then po2 17 as a raw (Montgomery) word.
    po2_canonical = raw_to_canonical(17)
    v.append(("elems/po2-17-raw-canonical", str(po2_canonical)))
    out = [(i * 1000003 + 7) % P for i in range(32)]
    v.append(("elems/header-out32-po2-17", hx(hash_elems(out + [po2_canonical]))))
    ext = [[((4 * i + j) * 7919 + 1) % P for j in range(4)] for i in range(3)]
    v.append(("ext/3", hx(hash_elems([x for e in ext for x in e]))))

    left, right = k256(b"left"), k256(b"right")
    v.append(("pair/left-right", hx(hash_pair(left, right))))
    v.append(("pair/zero-zero", hx(hash_pair(bytes(32), bytes(32)))))

    r = Rng()
    v.append(("rng/init", hx(r.s)))
    r.mix(k256(b"d1"))
    v.append(("rng/mix-d1", hx(r.s)))
    v.append(("rng/u32x10", dec([r.next_u32() for _ in range(10)])))
    r.mix(k256(b"d2"))
    v.append(("rng/bits21x4", dec([r.random_bits(21) for _ in range(4)])))
    v.append(("rng/bits32", dec([r.random_bits(32)])))
    r.mix(k256(b"d3"))
    v.append(("rng/elem", dec([r.random_elem()])))
    v.append(("rng/ext", dec(r.random_ext_elem())))
    v.append(("rng/mix-d3-state", hx(r.s)))

    s = k256(b"pow-state")
    v.append(("pow/hash-n0", hx(pow_hash(s, 0))))
    v.append(("pow/hash-n-hi1-lo2", hx(pow_hash(s, (1 << 32) | 2))))
    v.append(("pow/smallest-8", str(smallest_nonce(s, 8))))
    v.append(("pow/smallest-16", str(smallest_nonce(s, 16))))
    # A start in the last valid low word of hi = 5: the search wraps to hi = 6, lo = 0.
    v.append(("pow/smallest-8-from-hi5-lo-pm1", str(smallest_nonce(s, 8, (5 << 32) | (P - 1)))))

    print("# keccak-256 suite vectors (risc0-zkp core::hash::keccak); generated by")
    print("# keccak256-suite-model.py from the suite's definition. name value")
    for name, val in v:
        print(f"{name} {val}")


if __name__ == "__main__":
    main()
