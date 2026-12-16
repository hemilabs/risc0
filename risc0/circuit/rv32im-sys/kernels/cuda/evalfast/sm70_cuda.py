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

"""sm70_cuda.py: the CUDA kernel's lazy reductions on Volta (sm_70), as compare-and-subtract.

Volta has no IMNMX, so every lazy reduction written as min(h, h - P) / min(t, t + P) compiles to an
ISETP + SEL pair. Below sm_75 the folds of the kernel's preamble (lincomb.py's rkw/rkw1, the lazy
poly_mix accumulator, close.py's ef_fold64) use an inline setp + predicated sub/add instead: the same
result for every 32-bit input. Every other architecture compiles the lines unchanged (sm_75+ SASS is
byte-identical). ef_fp.h does the same for Fp add/sub/mul.

This was a hand edit of eval_check_ef.cu; regen.py now applies it to the CUDA kernel only (the ROCm
and Metal kernels never define __CUDA_ARCH__). Each rewrite must apply exactly once.

usage: sm70_cuda.py in.cu out.cu (or convert(text) from regen.py)
"""
import sys

IF = '#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750'
# The line the definitions of EF_MINSUBP / EF_MINADDP follow, and the definitions.
ANCHOR = '// evalfast (Intel pipeline output) converted to CUDA by to_cuda.py'
DEFS = '#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750\n__device__ __forceinline__ uint32_t ef_csub70(uint32_t h) { uint32_t o; asm("{\\n\\t.reg .pred p;\\n\\tsetp.ge.u32 p, %1, 0x78000001;\\n\\tmov.b32 %0, %1;\\n\\t@p sub.u32 %0, %1, 0x78000001;\\n\\t}" : "=r"(o) : "r"(h)); return o; }\n__device__ __forceinline__ uint32_t ef_cadd70(uint32_t t) { uint32_t o; asm("{\\n\\t.reg .pred p;\\n\\tsetp.ge.u32 p, %1, 0x87ffffff;\\n\\tmov.b32 %0, %1;\\n\\t@p add.u32 %0, %1, 0x78000001;\\n\\t}" : "=r"(o) : "r"(t)); return o; }\n#define EF_MINSUBP(h) ef_csub70(h)\n#define EF_MINADDP(t) ef_cadd70(t)\n#endif'
# (line of the generated preamble, its sm_70 form)
PAIRS = [
    ('__device__ __forceinline__ static uint32_t rkw_fold(uint32_t h) { uint32_t f = h - Fp::P; return h < f ? h : f; }',
     '__device__ __forceinline__ static uint32_t rkw_fold(uint32_t h) { return EF_MINSUBP(h); }'),
    ('  for (int j = 0; j < 4; j++) { uint32_t t = w.hi[j] - rkw_mulhi(w.lo[j] * Fp::M, Fp::P); uint32_t u = t + Fp::P; r[j] = t < u ? t : u; }',
     '  for (int j = 0; j < 4; j++) { uint32_t t = w.hi[j] - rkw_mulhi(w.lo[j] * Fp::M, Fp::P); r[j] = EF_MINADDP(t); }'),
    ('__device__ __forceinline__ static uint32_t rkw1_fold(uint32_t h) { uint32_t f = h - Fp::P; return h < f ? h : f; }',
     '__device__ __forceinline__ static uint32_t rkw1_fold(uint32_t h) { return EF_MINSUBP(h); }'),
    ('  uint32_t t = h - rkw1_mulhi(w.lo * Fp::M, Fp::P); uint32_t u = t + Fp::P; return Fp::fromRaw(t < u ? t : u);',
     '  uint32_t t = h - rkw1_mulhi(w.lo * Fp::M, Fp::P); return Fp::fromRaw(EF_MINADDP(t));'),
    ('    s.lo[j] = uint32_t(t); s.hi[j] = rk_umin(h, h - Fp::P);',
     '    s.lo[j] = uint32_t(t); s.hi[j] = EF_MINSUBP(h);'),
    ('    s.lo[j] = n; s.hi[j] = rk_umin(h, h - Fp::P);',
     '    s.lo[j] = n; s.hi[j] = EF_MINSUBP(h);'),
    ('  for (int j = 0; j < 4; j++) { uint32_t h0 = rk_umin(s.hi[j], s.hi[j] - Fp::P); uint32_t h = h0 + p.elems[j].asRaw(); s.hi[j] = rk_umin(h, h - Fp::P); }',
     '  for (int j = 0; j < 4; j++) { uint32_t h0 = EF_MINSUBP(s.hi[j]); uint32_t h = h0 + p.elems[j].asRaw(); s.hi[j] = EF_MINSUBP(h); }'),
    ('    r[j] = rk_umin(t, t + Fp::P);',
     '    r[j] = EF_MINADDP(t);'),
    ('  uint32_t h = uint32_t(t >> 32), f = h - Fp::P; h = h < f ? h : f;',
     '  uint32_t h = EF_MINSUBP(uint32_t(t >> 32));'),
]


def convert(s, stats=None):
    def sub(old, new):
        nonlocal s
        n = s.count(old)
        if n != 1:
            sys.exit('sm70_cuda: expected 1 of %r, found %d' % (old[:80], n))
        s = s.replace(old, new)

    sub(ANCHOR + '\n', ANCHOR + '\n' + DEFS + '\n')
    for old, new in PAIRS:
        sub('\n' + old + '\n', '\n%s\n%s\n#else\n%s\n#endif\n' % (IF, new, old))
    if stats is not None:
        stats.append('sm70_cuda: %d folds with a Volta form' % len(PAIRS))
    return s


if __name__ == '__main__':
    with open(sys.argv[1], newline='') as f:
        text = f.read()
    st = []
    text = convert(text, stats=st)
    with open(sys.argv[2], 'w', newline='') as f:
        f.write(text)
    print(st[0], file=sys.stderr)
