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

"""Metal-only regrouping of the recursion eval_check split (Metal port item C15, LEADS #17).

usage: ec_regroup_metal.py [--check] [--leaves]

eval_check_split.py splits poly_fp into 6 parts along its gated-sum tree, tuned for sm_120. On
the Apple GPU two of those parts (0 and 5, 28 of 45 ms per po2 18 call) compile to large
per-thread stacks (2.6 and 3.1 KB, tools/metal_audit/agx_size.py) and run 2-4x slower per op
than the others; R21 found that eval time on this GPU follows the stack size. This module runs
eval_check_split.py's own generator (the same tree, the same emitted part text, the same
ec_lazyredc.py pass) with two Metal-only changes:

- FORCE_SPLIT: tree nodes split into their terms even below TARGET_OPS: the first and the last
  top-level term of poly_fp's gated sum (x1092 * poly_mix[0] in part 0 and x12364 *
  poly_mix[159] in part 5 on 3.2; x1101 / x12369 on 3.1, x1101 / x12357 on 3.0), each one leaf
  whose subtree alone
  spilled to a ~2 KB stack. They are found from the tree structure (force_split_nodes), not by
  name, because zirgen renumbers the variables whenever the circuit changes;
- GROUPS: an explicit packing of the leaves into parts (14 instead of 6).

Every part still re-applies the gate/mix factors of the tree nodes it touches and adds the
previous parts' sum, so only the grouping of field sums changes and the result is bit-identical
(the argument eval_check_split.py relies on; the Metal tests compare every variant with the CPU).
The CUDA/HIP sources are untouched: the output is never written to the source tree, it is the
input of `cuda2metal_eval.py --split-rg` (eval_check_split_rg.metal, kernels ec_rg_part_0..13).

The generator is eval_check_split.py itself, executed from its source with a few pinned text
hooks (PATCHES, each must apply exactly once), so a change to the split algorithm reaches this
module too. `--check` (and cuda2metal_eval.py --check --split-rg) also runs the hooked generator
with no override and requires eval_check_split.cu byte for byte, and pins the regrouped shape
(EXPECT, PART_OPS). If eval_check.cu changes shape, re-derive GROUPS: `--leaves` lists the
leaves (index, tree depth, base, factors, ops); per-part stack sizes come from agx_size.py on
the built metallib and the times from an interleaved per-part harness (notes/C15.md).

Known limit of ec_lazyredc.py (not a problem for GROUPS): its materialized-variable set is
global to the file, so a grouping in which two parts both read the materialized (`xN_m`) form of
the same lazy chain emits the materialization only in the first part and the second fails to
compile (an undeclared `xN_m`). That is a compile error, never wrong code; pick another
grouping.
"""

import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_PY = os.path.join(HERE, 'eval_check_split.py')
SPLIT_CU = os.path.join(HERE, 'eval_check_split.cu')

# Leaves split into their terms although their cost is below TARGET_OPS: the first and the last
# top-level term of poly_fp (force_split_nodes). The names are derived, not pinned (P31-08: 3.1
# renumbered x12357 -> x12369 and a hard-coded name made GROUPS miss 12 leaves); the shape pins
# (EXPECT, PART_OPS) still catch any change of what they cover.
FORCE_SPLIT_POS = (0, -1)


def force_split_nodes(top_terms, defs):
    """The FpExt bases of poly_fp's top-level terms at FORCE_SPLIT_POS. (A base that is not a
    gated sum of several terms would not split; the GROUPS coverage check then fails.)"""
    names = []
    for pos in FORCE_SPLIT_POS:
        if not top_terms:
            raise RegroupError('FORCE_SPLIT: poly_fp has no top-level terms')
        factors, base = top_terms[pos]
        if defs[base][0] != 'FpExt':
            raise RegroupError('FORCE_SPLIT: top-level term %d of poly_fp (%s * %s) has an Fp base, '
                               'not a gated FpExt sum: re-derive FORCE_SPLIT_POS and GROUPS'
                               % (pos, base, ' * '.join(factors)))
        names.append(base)
    return tuple(names)


def _r(a, b):
    return list(range(a, b + 1))


# The leaves (indices in tree order with FORCE_SPLIT applied; `--leaves`) of each Metal part.
# Original part 0 = leaves 0-47 (0-41 are the first top-level term's), 1 = 48-67, 2 = 68-69,
# 3 = 70-71, 4 = 72-94, 5 = 95-117 (105-117 are the last top-level term's). Variable names are
# 3.2's. 3.2 adds three small terms to the first top-level term (leaves 1, 15 and 29: 3, 4 and 4
# ops) and moves every later leaf up by 3; the groups are 3.1's (P31-08) on the moved indices,
# with the first term's 42 leaves halved by ops (777 / 764). Measured per-part GPU ms at po2 18
# (C15 harness, 3.0 circuit, quiet window) in the comments; the 6-part split was 10.85, 5.80,
# 4.41, 3.24, 6.03, 14.69 = 45.0 ms. Not re-measured on 3.2 (no Metal device).
GROUPS = [
    _r(0, 20),             # first top-level term, first half             2.07
    _r(21, 41),            # first top-level term, second half            2.22
    _r(42, 47),            # x284 x1101 x1380 x1624 x1847 x2302             2.06
    _r(48, 66),            # x3866 and the Fp mix leaves of part 1          4.05
    [67],                  # x4812                                          0.54
    [68],                  # x5227                                          0.79
    [69],                  # x6155                                          1.68
    _r(70, 71),            # x7911 (a serial chain), x8072                  3.24
    [72],                  # x9407                                          1.98
    _r(73, 94),            # the small gated leaves of part 4               2.84
    [95, 96, 97, 100],     # x11029 (x3), x11739                            2.36
    [98, 99] + _r(101, 104),  # x11749 x11853 x11866 x12003                 0.86
    _r(105, 112),          # last top-level term: the short chains, x12216 x12219  0.93
    _r(113, 117),          # last top-level term: x12342 (x4), x12363       2.46
]
NUM_PARTS = len(GROUPS)

# Pins: the hooked generator's statistics with FORCE_SPLIT + GROUPS (generator; lazy REDC) and
# each part's op count (eval_check_split.py's cost()).
# 3.1 (P31-08): +12 ops, all in leaf 41 (x1389 = the macro-op constraint sum gated by x320,
# 302 -> 316 ops, BIT_AND_ELEM's two new top_a/top_b constraints; part 2 1282 -> 1294) and +2
# lazy REDC chain terms / +1 fold for the two new poly_mix terms. 3.0: 12075 ops, 1074/406,
# part 2 1282.
# 3.2: -5 ops (12082), three more leaves (118) in the first top-level term, parts 0-1 452/389 ->
# 436/388; lazy REDC 1065 chain terms, 390 folds (the recursion fix's regenerated poly_fp).
EXPECT = ('total ops 12082 leaves 118 groups 14 max leaf 2049; '
          'lazy REDC: chain terms 1065, folds 390, from 16, materialized 115')
PART_OPS = [436, 388, 1294, 2851, 146, 468, 1030, 2017, 1499, 416, 2097, 527, 301, 411]

# Text hooks into eval_check_split.py (old, new); each `old` must occur exactly once.
PATCHES = [
    ('if len(sub) > 1 and cost([b]) > target:',
     'if len(sub) > 1 and (cost([b]) > target or b in C15_FORCE_SPLIT):'),
    ("root = {'f': [], 'kids': [build(sf, sb, 0) for sf, sb in terms_of(ret)]}\n",
     "C15_FORCE_SPLIT = C15_FORCE(terms_of(ret), defs)\n"
     "root = {'f': [], 'kids': [build(sf, sb, 0) for sf, sb in terms_of(ret)]}\n"),
    ('if cur: groups.append(cur)\n',
     'if cur: groups.append(cur)\ngroups = C15_REGROUP(leaves, groups)\n'),
    ('if STATS != EXPECT:', 'if C15_PINS and STATS != EXPECT:'),
    ('if counts != ec_lazyredc.EXPECT:', 'if C15_PINS and counts != ec_lazyredc.EXPECT:'),
    ('if vcounts != EC_VARIANTS_EXPECT:', 'if C15_PINS and vcounts != EC_VARIANTS_EXPECT:'),
]
# The generator's source is executed up to (not including) its file write / --check compare.
STOP = "\ntry:\n    cur = open(OUT, newline='').read()\n"


class RegroupError(Exception):
    pass


def _run(force, groups, pins):
    """Execute eval_check_split.py's generator with the hooks; returns its namespace. `force`:
    apply FORCE_SPLIT (the derived names are in ns['C15_FORCE_SPLIT'])."""
    src = open(SPLIT_PY, newline='').read()
    for old, new in PATCHES:
        n = src.count(old)
        if n != 1:
            raise RegroupError('eval_check_split.py hook %r found %d times (expected 1): '
                               're-derive ec_regroup_metal.PATCHES' % (old, n))
        src = src.replace(old, new)
    if src.count(STOP) != 1:
        raise RegroupError('eval_check_split.py: file-write block not found')
    src = src[:src.index(STOP) + 1]

    def regroup(leaves, default):
        if groups is None:
            return default
        flat = sorted(i for g in groups for i in g)
        if flat != list(range(len(leaves))):
            raise RegroupError('GROUPS must cover leaves 0..%d exactly once (it covers %d '
                               'indices up to %d): the leaf tree changed, re-derive GROUPS with '
                               '--leaves' % (len(leaves) - 1, len(flat), flat[-1] if flat else -1))
        return [[leaves[i] for i in g] for g in groups]

    def force_set(top_terms, defs):
        return frozenset(force_split_nodes(top_terms, defs)) if force else frozenset()

    ns = {'__name__': 'ec_regroup_metal_split', '__file__': SPLIT_PY,
          'C15_FORCE': force_set, 'C15_REGROUP': regroup, 'C15_PINS': pins}
    argv, path = sys.argv, list(sys.path)
    sys.argv = [SPLIT_PY]  # never --check: the hooked source stops before the compare/write
    try:
        exec(compile(src, SPLIT_PY, 'exec'), ns)
    except SystemExit as e:
        raise RegroupError('eval_check_split.py (hooked): %s' % e)
    finally:
        sys.argv = argv
        sys.path[:] = path
    return ns


def _part_ops(ns):
    cost, leafvars = ns['cost'], ns['leafvars']
    return [cost([v for _, n in g for v in leafvars(n)]) for g in ns['groups']]


def regrouped(check=True):
    """(CUDA-form split source with the Metal grouping, statistics string). With `check`, the
    hooked generator must reproduce eval_check_split.cu without the override, and the regrouped
    shape must match EXPECT / PART_OPS."""
    if check:
        base = _run(False, None, True)['new']
        cur = open(SPLIT_CU, newline='').read()
        if base != cur:
            raise RegroupError('the hooked eval_check_split.py does not reproduce '
                               'eval_check_split.cu (run eval_check_split.py --check first)')
    ns = _run(True, GROUPS, False)
    stats = ns['STATS'].split('; HIP variants')[0]
    ops = _part_ops(ns)
    if check and (stats != EXPECT or ops != PART_OPS):
        raise RegroupError('the regrouped split changed shape (%s, part ops %s; expected %s, %s): '
                           're-derive GROUPS (see the module doc), re-verify bit-exactness and '
                           'timing, then update the pins' % (stats, ops, EXPECT, PART_OPS))
    return ns['new'], stats


def leaves_table():
    ns = _run(True, None, False)
    cost, leafvars = ns['cost'], ns['leafvars']
    return ['%d\t%d\t%s\t%s\t%d' % (i, len(p), n['b'], ' '.join(n['f']), cost(leafvars(n)))
            for i, (p, n) in enumerate(ns['leaves'])]


def main():
    if '--leaves' in sys.argv[1:]:
        print('\n'.join(leaves_table()))
        return 0
    _, stats = regrouped(check=True)
    force = _run(True, None, False)['C15_FORCE_SPLIT']
    print('ec_regroup_metal: %d parts, FORCE_SPLIT %s, %s, part ops %s'
          % (NUM_PARTS, ' '.join(sorted(force, key=lambda v: int(v[1:]))), stats, PART_OPS))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except RegroupError as e:
        print('ec_regroup_metal.py: error: %s' % e, file=sys.stderr)
        sys.exit(1)
