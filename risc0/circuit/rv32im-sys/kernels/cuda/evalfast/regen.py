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

"""Regenerate kernels/cuda/eval_check_ef.cu (CUDA) and eval_check_ef_hip.cu (ROCm)
from the generated circuit.

usage: regen.py [--check]
       regen.py --metal DIR [--check]

The CUDA eval_check kernel is the Intel evalfast pipeline output converted by
to_cuda.py. The chain, the same one build.rs runs for the Intel mono kernel
(with RISC0_INTEL_EVAL_XMX=0, as XMX is Intel-only):

  1. kernels/intel/poly_fp_cse.py kernels/cxx --top 16 --min-share 10
  2. the amalgamation build.rs writes as intel_eval_check_amalg.cpp
  3. kernels/intel/evalfast/pipeline.py
  4. kernels/cuda/evalfast/to_cuda.py

followed by the CUDA post-passes in this directory (PASSES below):

  5. remat.py: slab values that are small Fp trees over input loads are
     recomputed at their reads; the slab is re-coloured
  6. lazyfp.py: lazy [0, 2P) Fp add/sub/mul where every consumer allows it
  7. close.py: closures B + u * PM_k accumulated lazily in 64 bits with an
     NBETA-folded constant table (+ inline PTX mad.wide, CUDA only)
  8. linkext.py: rk_link with an FpExt term accumulated the same way
  9. accfirst_cuda.py: the LogUp/accum block sliced out of the main chain
 10. mksplit2.py: main / LogUp block-type phase split (ef_eval_split, even
     blocks main and odd blocks LogUp, plus ef_combine)
 11. remat_lu.py: LogUp slab FpExt values recomputed at their reads
 12. mksm2.py: per-phase 64 hottest slab words in shared memory
 13. mksub.py: every chain function split in two at its narrowest point
     between 45% and 55% of its body (the tail is a __noinline__ template)
 14. sm70_cuda.py: the preamble's lazy reductions as compare-and-subtract
     below sm_75 (Volta has no IMNMX); CUDA only

Each pass prints what it did; EXPECT pins those lines, so a change in the
circuit or a pass that changes the shape of the kernel fails here first: re-run
the bit-exactness battery on the new kernel before updating the pins.

The ROCm kernel, eval_check_ef_hip.cu, is the chain's output after
HIP_LAST (remat_lu.py) in to_hip.py's HIP forms: mksm2.py's shared-memory
words cap the occupancy on RDNA, and mksub.py's splits only add calls there.
wmma_hip.py then moves the poly_mix chains onto the matrix units for gfx12
(RDNA4) devices only; other targets keep the scalar statements. hoist_hip.py
issues the trace loads one window of statements ahead of their uses, and
args_hip.py narrows the chain-function calls (32-bit cycle/steps, the kernel
pointers read from a device table instead of passed in VGPRs); inline_hip.py
then inlines the chain functions into the kernel (no callee-saved register
saves at every call) and smem_hip.py moves each phase's hottest slab words to
LDS on gfx11.
wmma_hip.py through smem_hip.py run twice: the default (24 WMMA staging slots
per wave, 32 LDS words per phase) and, for gfx12, 12 slots and 16 LDS words
(smem_hip.py's LDS words on gfx12 too); pmlag_hip.py then lags the scalar
links' constant loads (and the FpExt-term links' and chained closures' constant
rows) in both: in the default (gfx11) every scalar link, in the gfx12 variant the
plain links outside the WMMA chains. archsel_hip.py merges the outputs,
the runs of lines that differ under #if defined(__GFX12__), and checks that
each side selects back its input.

Metal (regen.py --metal DIR, run by rv32im-sys/build.rs for the `metal` feature): the chain's
output after HIP_LAST (as the ROCm kernel: no mksm2.py, no mksub.py) converted by to_metal.py into
DIR/eval_check_ef.metal and DIR/ef_tables.rs (the host half of the poly_mix table: rk_hoist and
the product indices as Rust). Only the passes up to HIP_LAST run. The files are rewritten only when
their text changes, and are not committed (generated .metal lives in OUT_DIR, PLAN 2.0); with
--check they are compared instead. The plain mode runs to_metal.py too, so its EXPECT pin is
checked by CI.

The CUDA / ROCm results are committed, so those GPU builds need no Python. Re-run this after
changing the generated circuit (kernels/cxx/rust_poly_fp_*.cpp) or any of the
passes; --check (run in CI) fails if a committed file is out of date.
"""

import difflib
import os
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import archsel_hip  # noqa: E402
import args_hip  # noqa: E402
import hoist_hip  # noqa: E402
import inline_hip  # noqa: E402
import opq_hip  # noqa: E402
import pmlag_hip  # noqa: E402
import sm70_cuda  # noqa: E402
import smem_hip  # noqa: E402
import to_hip  # noqa: E402
import to_metal  # noqa: E402
import wmma_hip  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = os.path.normpath(os.path.join(HERE, '..', '..', '..'))  # rv32im-sys
OUT = os.path.join(SYS, 'kernels', 'cuda', 'eval_check_ef.cu')
OUT_HIP = os.path.join(SYS, 'kernels', 'cuda', 'eval_check_ef_hip.cu')
HIP_LAST = 'remat_lu.py'
# wmma_hip.py (after to_hip.py): the poly_mix chains on the gfx12 matrix units.
WMMA_EXPECT = ('wmma_hip: 132 of 261 chains, 4726 of 5013 Fp links on the matrix units (wmin 6, 1 x 24 '
               'slots, group 48), 0 chains without a free region')
# hoist_hip.py (after wmma_hip.py): the trace loads issued one window of statements ahead of their uses.
HOIST_EXPECT = 'hoist_hip: 22 functions, 3855 trace loads issued one window ahead (window 8)'
# args_hip.py (last): 32-bit cycle/steps; the kernel pointers from ef_ptrs instead of call arguments.
ARGS_EXPECT = 'args_hip: 32-bit cycle/steps, 101 signatures and 20 calls without 95 pointer arguments'
# inline_hip.py (last): the chain functions inlined into ef_eval_split, one opaque row index each.
INLINE_EXPECT = 'inline_hip: 21 chain functions inlined, 22 opaque row indices'
# smem_hip.py (last): on gfx11 each phase's 32 most accessed slab words in LDS.
SMEM_EXPECT = ('smem_hip: 22 functions; gfx11 LDS words: main 32 of 84 (541 of 765 accesses), LogUp 32 of 80 '
               '(96 of 220)')
# pmlag_hip.py (last): the scalar links' constants loaded <= 4 links ahead, the FpExt-term links' and
# chained closures' constant rows not before the accumulator they depend on; in the gfx12 variant the
# plain links (outside the WMMA chains) only.
PMLAG_EXPECT = ('pmlag_hip: 22 functions, 5109 links and 159 closures with lagged constants (W 4)')
PMLAG_GFX12_EXPECT = ('pmlag_hip: 22 functions, 382 plain links and 159 closures with lagged constants (W 4)')
# opq_hip.py (both variants; the barriers are empty outside gfx11)
OPQ_EXPECT = 'opq_hip: EF_OPQ64 at 5 multiply-accumulate sites (gfx11)'
# to_metal.py (on the HIP_LAST output, regen.py --metal): the Metal kernel and its host tables.
TO_METAL_EXPECT = ('to_metal: 106 signatures and 20 calls take EfCtx instead of 117 pointer arguments, 5 pointer '
                   'locals, 5435 table-helper calls, 49 hoisted terms and 109 products on the host')
# Files regen.py --metal DIR writes (the Metal build's OUT_DIR; never committed, PLAN 2.0).
METAL_OUT = 'eval_check_ef.metal'
METAL_RS_OUT = 'ef_tables.rs'
# The gfx12 variant (archsel_hip.py): 12 WMMA staging slots per wave (7.5 KB of LDS per block) and
# smem_hip.py's LDS words on gfx12 too, 16 per phase (8 KB).
WMMA_GFX12_SLOTS = 12
SMEM_GFX12_WORDS = 16
# ... and 31 LogUp words: the 15 past ef_sm's 16 rows in the WMMA staging array (unused by LogUp blocks).
SMEM_GFX12_LU_WORDS = 31
WMMA_GFX12_EXPECT = ('wmma_hip: 132 of 261 chains, 4726 of 5013 Fp links on the matrix units (wmin 6, 1 x 12 slots, group 60), 0 chains without a free region')
HOIST_GFX12_EXPECT = HOIST_EXPECT
SMEM_GFX12_EXPECT = ('smem_hip: 22 functions; gfx11 LDS words: main 16 of 84 (340 of 765 accesses), LogUp 31 of 80 (93 of 220)')
# sm70_cuda.py (on the CUDA kernel only): the Volta forms of the preamble's folds.
SM70_EXPECT = 'sm70_cuda: 9 folds with a Volta form'
ARCHSEL_EXPECT = ('archsel_hip: 3540 runs of 9657 lines selected by __GFX12__')
NS = 'namespace risc0::circuit::rv32im_v2 {'

# mksub.py cut points: function, body lines, cut line, live values passed to the tail (+ input
# loads re-issued there instead).
MKSUB = [
    'rv32im_v2_0: 1360 lines, cut at 699 (0.51), live 28 (+89 reloaded)',
    'rv32im_v2_1: 1248 lines, cut at 584 (0.47), live 32 (+74 reloaded)',
    'rv32im_v2_2: 1134 lines, cut at 534 (0.47), live 36 (+55 reloaded)',
    'rv32im_v2_3: 906 lines, cut at 407 (0.45), live 6 (+22 reloaded)',
    'rv32im_v2_4: 1342 lines, cut at 603 (0.45), live 90 (+2 reloaded)',
    'rv32im_v2_5: 1288 lines, cut at 703 (0.55), live 13 (+0 reloaded)',
    'rv32im_v2_6: 1131 lines, cut at 508 (0.45), live 88 (+45 reloaded)',
    'rv32im_v2_7: 1344 lines, cut at 688 (0.51), live 29 (+10 reloaded)',
    'rv32im_v2_8: 1032 lines, cut at 491 (0.48), live 35 (+1 reloaded)',
    'rv32im_v2_9: 1087 lines, cut at 504 (0.46), live 35 (+7 reloaded)',
    'rv32im_v2_10: 1410 lines, cut at 634 (0.45), live 12 (+34 reloaded)',
    'rv32im_v2_11: 1125 lines, cut at 506 (0.45), live 96 (+44 reloaded)',
    'rv32im_v2_12: 1245 lines, cut at 666 (0.53), live 65 (+25 reloaded)',
    'rv32im_v2_13: 1225 lines, cut at 551 (0.45), live 13 (+60 reloaded)',
    'rv32im_v2_14: 1248 lines, cut at 632 (0.51), live 41 (+82 reloaded)',
    'rv32im_v2_15: 1293 lines, cut at 584 (0.45), live 67 (+55 reloaded)',
    'rv32im_v2_16: 1009 lines, cut at 512 (0.51), live 17 (+26 reloaded)',
    'rv32im_v2_17: 1204 lines, cut at 541 (0.45), live 44 (+19 reloaded)',
    'rv32im_v2_18: 1057 lines, cut at 499 (0.47), live 21 (+13 reloaded)',
    'rv32im_v2_19: 1023 lines, cut at 460 (0.45), live 110 (+25 reloaded)',
]

# (pass, extra arguments, lines its output must contain)
PASSES = [
    ('remat.py', ['--maxops', '4', '--maxloads', '4'],
     ['remat: 681 values, 1455 loads rematerialized, 681 stores dropped, slab words 312']),
    ('lazyfp.py', [], ["lazyfp: {'cand': 6006, 'add': 90, 'sub': 498, 'mul': 264}"]),
    ('close.py', ['--chain'], ['close: 234 closures, 159 chained']),
    ('linkext.py', [], ['linkext: 5193 call sites']),
    ('accfirst_cuda.py', [], ['accfirst_cuda: 240 tail lines, 41 pulled-in defs, accumulator x995 (link 458u)']),
    ('mksplit2.py', [], []),
    ('remat_lu.py', ['--maxg', '4', '--maxops', '8'],
     ["loads 132 {'keep': 35, 'remat': 97} stores 113 dropped 93"]),
    ('mksm2.py', ['64', '64'], ['main words 84 acc 765 hot 699 | lu words 80 acc 220 hot 188']),
    ('mksub.py', ['--fns', ','.join('rv32im_v2_%d' % i for i in range(20)), '--lo', '0.45', '--hi', '0.55'],
     MKSUB),
]

POST_HEADER = '''//
// CUDA post-passes (kernels/cuda/evalfast, chained by regen.py): slab values
// rematerialised from the inputs (remat.py), lazy [0, 2P) Fp results
// (lazyfp.py), lazy 64-bit closure and FpExt link accumulation with inline PTX
// mad.wide (close.py, linkext.py), the LogUp block sliced out of the main chain
// (accfirst_cuda.py), a main / LogUp block-type phase split (ef_eval_split +
// ef_combine, mksplit2.py), LogUp slab values rematerialised at their reads
// (remat_lu.py), the per-phase 64 hottest slab words in shared memory
// (mksm2.py) and every chain function split in two at its narrowest point
// (mksub.py). The rematerialisation relies on data, accum and mix being
// read-only for the whole kernel.
'''
HIP_POST_HEADER = '''//
// ROCm build (kernels/cuda/evalfast/regen.py): the CUDA post-passes through
// remat_lu.py (remat, lazyfp, close and linkext with the C++ 64-bit
// multiply-adds, accfirst_cuda, the mksplit2 phase split, remat_lu), without
// mksm2.py's shared-memory slab words, which cap the occupancy on RDNA, or
// mksub.py's splits, in to_hip.py's HIP forms, with ef_fpext.h's lazy FpExt
// multiply. On gfx12 (RDNA4) the poly_mix chains run on the matrix units
// (wmma_hip.py: int8 WMMAs over LDS-staged constraint values, bit-exact; other
// targets compile the scalar chains), then the trace loads issued one window of
// statements ahead (hoist_hip.py), narrower chain-function calls (args_hip.py),
// every chain function inlined into the kernel (inline_hip.py), with the trace
// loads through per-32-column buffer resources (to_hip.py) and, on gfx11, the
// hottest slab words in LDS (smem_hip.py). gfx12 compiles its own variant of
// the lines that differ (archsel_hip.py): 12 WMMA staging slots per wave and
// 16 LDS slab words per phase (~134 instead of ~137 ms on an RX 9070 XT), 15
// more LogUp words in the WMMA staging area, which LogUp blocks do not use
// (smem_hip.py), the WMMA A operands through an opaque SGPR base (wmma_hip.py)
// and the poly_mix constants of the plain chain links, the FpExt-term links and
// the closures loaded no earlier than pmlag_hip.py allows (~130.8 ms); other
// targets, and the host pass, read the default: 24 slots, 32 words on gfx11,
// where each scalar chain link's poly_mix constant is loaded at most 4 links
// ahead (pmlag_hip.py: ~123.5 instead of ~136 ms on an RX 7900 XTX, no
// v_readlane-restored SGPR spills; FpExt-term links and closures too, ~2 ms
// less), the lazy 64-bit accumulators are not reassociated (opq_hip.py, ~5 ms
// less) and the kernel runs 3 blocks per SIMD (build.rs: EF_MINB_GFX11, ~115.7
// ms before pmlag_hip.py's closures and opq_hip.py). At po2 20 with 64-wide waves and EF_MINB
// 4 (build.rs): ~139 ms on an RX 7900 XTX (gfx1100) and ~137 ms on an RX 9070 XT
// (gfx1201), against ~156 and 141 ms inlined with global loads and the scratch
// slab, 160 and 169 ms with the chain functions called (callee-saved register
// saves around every call), 217 and 236 ms
// before the uniform addressing, hoist_hip, args_hip and the shift-add / v_min
// reductions, and 326 and 454 ms for the first ROCm kernel (the generator's output
// before its CUDA post-passes). The rematerialisation relies on data, accum and
// mix being read-only for the whole kernel.
'''
HEADER_END = '// kernel happens to tolerate them.\n'


def run(env, *args):
    r = subprocess.run([sys.executable, *args], env=env, cwd=SYS, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit('regen: %s failed (%d):\n%s%s' % (os.path.basename(args[0]), r.returncode,
                                                   r.stdout[-2000:], r.stderr[-2000:]))
    return r.stdout + r.stderr


def rust_lines(s):
    # str::lines(): split on '\n', strip one trailing '\r', no final empty line.
    lines = s.split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    return [l[:-1] if l.endswith('\r') else l for l in lines]


def amalgamate(poly_fp_dir):
    # Must match build.rs (build_intel_kernels, "intel_eval_check_amalg.cpp")
    # without RISC0_LSC_HINTS.
    out = ['// Auto-generated amalgamation for SYCL device code\n',
           '#include "fp.h"\n', '#include "fpext.h"\n', '#include <cstdint>\n',
           NS + '\n', 'constexpr size_t kInvRate = 4;\n']
    for i in range(4):
        with open(os.path.join(poly_fp_dir, 'rust_poly_fp_%d.cpp' % i), newline='') as f:
            src = f.read()
        start = src.index(NS) + len(NS)
        for line in rust_lines(src[start:src.rindex('}')]):
            if line.startswith('FpExt rv32im_v2_') and '{' in line:
                out.append('__attribute__((noinline)) ')
            out.append(line + '\n')
    out.append('} // namespace risc0::circuit::rv32im_v2\n')
    with open(os.path.join(SYS, 'kernels', 'intel', 'eval_check.cpp'), newline='') as f:
        out.append(f.read())
    return ''.join(out)


def metal_convert(hip):
    mstats = []
    metal, rust = to_metal.convert(hip, stats=mstats)
    if mstats != [TO_METAL_EXPECT]:
        sys.exit('regen: EXPECT failed: to_metal.py printed\n  %s\nnot\n  %s' % (mstats, TO_METAL_EXPECT))
    return metal, rust


def main():
    argv = sys.argv[1:]
    check = '--check' in argv
    metal_dir = None
    if '--metal' in argv:
        i = argv.index('--metal')
        if i + 1 >= len(argv):
            sys.exit('usage: regen.py --metal DIR [--check]')
        metal_dir = argv[i + 1]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('RISC0_', 'SINK_LEAD', 'PYTHON'))}
    env.update(PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', RISC0_INTEL_EVAL_XMX='0')
    with tempfile.TemporaryDirectory() as tmp:
        cse = os.path.join(tmp, 'cse')
        os.makedirs(cse)
        run(env, 'kernels/intel/poly_fp_cse.py', 'kernels/cxx', cse,
            '--top', '16', '--min-share', '10')
        amalg = os.path.join(tmp, 'amalg.cpp')
        with open(amalg, 'w', newline='') as f:
            f.write(amalgamate(cse))
        fast = os.path.join(tmp, 'fast.cpp')
        run(env, 'kernels/intel/evalfast/pipeline.py', amalg, fast, os.path.join(tmp, 'work'))
        gen = os.path.join(tmp, 'base.cu')
        run(env, os.path.join(HERE, 'to_cuda.py'), fast, gen)
        for n, (tool, extra, expect) in enumerate(PASSES):
            nxt = os.path.join(tmp, 'p%d.cu' % n)
            log = run(env, os.path.join(HERE, tool), gen, nxt, *extra)
            for line in expect:
                if line not in log:
                    sys.exit('regen: EXPECT failed: %s did not print\n  %s\nit printed:\n%s'
                             % (tool, line, log))
            gen = nxt
            if tool == HIP_LAST:
                with open(gen, newline='') as f:
                    hip = f.read()
                if metal_dir is not None:
                    break
        if metal_dir is not None:
            return metal_main(hip, metal_dir, check)
        with open(gen, newline='') as f:
            new = f.read()
    vstats = []
    new = sm70_cuda.convert(new, stats=vstats)
    if vstats != [SM70_EXPECT]:
        sys.exit('regen: EXPECT failed: sm70_cuda.py printed\n  %s\nnot\n  %s' % (vstats, SM70_EXPECT))
    outputs = []

    def chain(hip, slots, wmma_expect, nhot, nlu, hoist_expect, smem_expect, plain, lag_expect):
        wstats = []
        hip = wmma_hip.convert(hip, slots=slots, stats=wstats)
        if wstats != [wmma_expect]:
            sys.exit('regen: EXPECT failed: wmma_hip.py printed\n  %s\nnot\n  %s' % (wstats, wmma_expect))
        hstats = []
        hip = hoist_hip.convert(hip, stats=hstats)
        if hstats != [hoist_expect]:
            sys.exit('regen: EXPECT failed: hoist_hip.py printed\n  %s\nnot\n  %s' % (hstats, hoist_expect))
        astats = []
        hip = args_hip.convert(hip, stats=astats)
        if astats != [ARGS_EXPECT]:
            sys.exit('regen: EXPECT failed: args_hip.py printed\n  %s\nnot\n  %s' % (astats, ARGS_EXPECT))
        istats = []
        hip = inline_hip.convert(hip, stats=istats)
        if istats != [INLINE_EXPECT]:
            sys.exit('regen: EXPECT failed: inline_hip.py printed\n  %s\nnot\n  %s' % (istats, INLINE_EXPECT))
        sstats = []
        hip = smem_hip.convert(hip, nmain=nhot, nlu=nlu, gfx12=True, lu_alias=nlu > nhot, stats=sstats)
        if sstats != [smem_expect]:
            sys.exit('regen: EXPECT failed: smem_hip.py printed\n  %s\nnot\n  %s' % (sstats, smem_expect))
        pstats = []
        hip = pmlag_hip.convert(hip, plain=plain, stats=pstats)
        if pstats != [lag_expect]:
            sys.exit('regen: EXPECT failed: pmlag_hip.py printed\n  %s\nnot\n  %s' % (pstats, lag_expect))
        ostats = []
        hip = opq_hip.convert(hip, stats=ostats)
        if ostats != [OPQ_EXPECT]:
            sys.exit('regen: EXPECT failed: opq_hip.py printed\n  %s\nnot\n  %s' % (ostats, OPQ_EXPECT))
        return hip
    metal_convert(hip)  # the Metal pins, checked in every mode
    cuda_only = os.environ.get('REGEN_CUDA_ONLY')
    if not cuda_only:
        hip = to_hip.convert(hip)
        # gfx12 (RDNA4) devices compile the variant, every other target the default (archsel_hip.py).
        default = chain(hip, 24, WMMA_EXPECT, 32, 32, HOIST_EXPECT, SMEM_EXPECT, False, PMLAG_EXPECT)
        variant = chain(hip, WMMA_GFX12_SLOTS, WMMA_GFX12_EXPECT, SMEM_GFX12_WORDS, SMEM_GFX12_LU_WORDS,
                        HOIST_GFX12_EXPECT, SMEM_GFX12_EXPECT, True, PMLAG_GFX12_EXPECT)
        mstats = []
        hip = archsel_hip.merge(default, variant, '__GFX12__', stats=mstats)
        if mstats != [ARCHSEL_EXPECT]:
            sys.exit('regen: EXPECT failed: archsel_hip.py printed\n  %s\nnot\n  %s' % (mstats, ARCHSEL_EXPECT))
    _pairs = ((OUT, new, POST_HEADER),) if cuda_only else ((OUT, new, POST_HEADER), (OUT_HIP, hip, HIP_POST_HEADER))
    for path, text, post in _pairs:
        assert text.count(HEADER_END) == 1
        text = text.replace(HEADER_END, HEADER_END + post)
        bad = [i + 1 for i, l in enumerate(text.split('\n')) if l != l.rstrip()]
        if bad:
            sys.exit('regen: trailing whitespace on %d generated lines of %s (first: %d)'
                     % (len(bad), os.path.basename(path), bad[0]))
        outputs.append((path, text))
    stale = []
    for path, text in outputs:
        name = 'kernels/cuda/' + os.path.basename(path)
        try:
            with open(path, newline='') as f:
                old = f.read()
        except FileNotFoundError:
            old = ''
        if check:
            if old != text:
                diff = difflib.unified_diff(old.splitlines(True), text.splitlines(True),
                                            'committed/' + name, 'regenerated/' + name)
                sys.stdout.writelines(list(diff)[:200])
                stale.append(name)
            else:
                print('regen: %s is up to date' % name)
        else:
            with open(path, 'w', newline='') as f:
                f.write(text)
            print('regen: wrote %s' % path)
    if stale:
        sys.exit('regen: %s out of date; run kernels/cuda/evalfast/regen.py and commit the result'
                 % ' and '.join(stale))


def metal_main(hip, out_dir, check):
    metal, rust = metal_convert(hip)
    stale = []
    for name, text in ((METAL_OUT, metal), (METAL_RS_OUT, rust)):
        path = os.path.join(out_dir, name)
        try:
            with open(path, newline='') as f:
                old = f.read()
        except FileNotFoundError:
            old = None
        if check:
            if old != text:
                stale.append(path)
            else:
                print('regen: %s is up to date' % path)
        elif old != text:
            os.makedirs(out_dir, exist_ok=True)
            with open(path, 'w', newline='') as f:
                f.write(text)
            print('regen: wrote %s' % path)
        else:
            print('regen: %s unchanged' % path)
    if stale:
        sys.exit('regen: %s out of date (regen.py --metal %s)' % (' and '.join(stale), out_dir))


if __name__ == '__main__':
    main()
