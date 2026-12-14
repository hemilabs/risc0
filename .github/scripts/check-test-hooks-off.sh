#!/usr/bin/env bash
# Fails if a release target can resolve a test hook (risc0-full-plan R1.4, App. B.3): a feature
# that weakens or changes verification, or exists only for tests. Only tests (dev-dependencies)
# may enable one.
#
# Hooks: the features in HOOKS, and every feature of a workspace package whose name has a word
# of HOOK_WORDS (split at `-` and `_`), so a renamed or new hook is caught too. HOOKS today:
# risc0-zkp's `fault-injection` (fault injection, PoW-check ablation), `trace` and
# `circuit_debug` (the verifier reads the DEEP point from the seal), risc0-circuit-recursion's
# `fault-injection` (fixed ZK noise), risc0-zkvm's `trace` and `circuit_debug`, risc0-bigint2's
# `circuit_debug`, and risc0-evm-model's `test-hooks` (the model's ablated checks and forced
# encodings); the words add the `witgen_debug` forwarders (prover-side diagnostics).
#
# Two checks:
# 1. static, over `cargo metadata` (so for every feature combination and every target): no
#    normal or build dependency of a workspace member names a hook; a feature that enables a
#    hook (on a dependency, or through another feature) is itself a hook (a forwarder), so no
#    default feature does.
# 2. resolved, `cargo tree --target all` (every platform's dependencies, no dev-dependencies,
#    features unified as for one build) for each release selection: the workspace with its
#    default features; risc0-zkvm, r0vm and cargo-risczero under their release feature sets; and
#    zk-miner's (a scratch crate that links the risc0 crates as zk-miner's manifests do, under
#    its cpu, cuda, rocm, intel and metal builds).
#
#   check-test-hooks-off.sh                 both checks on the release selections
#   check-test-hooks-off.sh --static        the static check only
#   check-test-hooks-off.sh <tree args...>  the resolved check of one `cargo tree` selection
# CARGO_TREE_FLAGS adds flags to every cargo call (e.g. --offline; not --target).
set -euo pipefail

# Package, hook features (an ERE alternation, as `cargo tree -e features -i <package>` prints
# them).
HOOKS=(
  'risc0-zkp:fault-injection|trace|circuit_debug'
  'risc0-circuit-recursion:fault-injection'
  'risc0-zkvm:trace|circuit_debug'
  'risc0-bigint2:circuit_debug'
  'risc0-evm-model:test-hooks'
)
# Words that make a workspace package's feature a hook.
HOOK_WORDS='fault|inject|injection|ablate|ablation|ablated|trace|debug|hook|hooks|insecure|unsound|bypass|unchecked'

metadata() {
  cargo metadata ${CARGO_TREE_FLAGS:-} --format-version 1 --no-deps
}

# Reads `cargo metadata` on stdin. `list`: every hooked package with its hook features
# (`package:a|b`), from HOOKS and the words; `static`: the static check's failures.
analyze() {
  python3 -I -c '
import json, re, sys
mode, hooks_arg, words_arg = sys.argv[1:4]
hooks = {}
for spec in hooks_arg.split(";"):
    pkg, feats = spec.split(":", 1)
    hooks.setdefault(pkg, set()).update(feats.split("|"))
words = set(words_arg.split("|"))
m = json.load(sys.stdin)
members = [p for p in m["packages"] if p["id"] in set(m["workspace_members"])]
names = {p["name"] for p in members}

def by_word(f):
    return any(t in words for t in re.split(r"[-_]", f))

def is_hook(pkg, f):
    return f in hooks.get(pkg, ()) or (pkg in names and by_word(f))

if mode == "list":
    out = {k: set(v) for k, v in hooks.items()}
    for p in members:
        for f in p["features"]:
            if by_word(f):
                out.setdefault(p["name"], set()).add(f)
    for pkg in sorted(out):
        print(pkg + ":" + "|".join(sorted(out[pkg])))
    sys.exit(0)

fails = []
for p in members:
    local = {}
    for d in p["dependencies"]:
        local[d.get("rename") or d["name"]] = d["name"]
        if d["kind"] == "dev":
            continue
        for f in d["features"]:
            if is_hook(d["name"], f):
                at = " (" + d["target"] + ")" if d.get("target") else ""
                fails.append("%s: %s dependency on %s%s enables hook feature \"%s\""
                             % (p["name"], d["kind"] or "normal", d["name"], at, f))
    feats = p["features"]

    def enabled_hook(f, seen):
        for v in feats.get(f, []):
            if v.startswith("dep:"):
                continue
            if "/" in v:
                dep, df = v.split("/", 1)
                dn = local.get(dep.rstrip("?"))
                if dn is not None and is_hook(dn, df):
                    return dn + "/" + df
            elif v in feats and v not in seen:
                if is_hook(p["name"], v):
                    return v
                r = enabled_hook(v, seen | {v})
                if r:
                    return r
        return None

    for f in sorted(feats):
        if is_hook(p["name"], f):
            continue
        r = enabled_hook(f, {f})
        if r:
            fails.append("%s: feature \"%s\" enables hook %s but is not itself a hook"
                         % (p["name"], f, r))
for f in fails:
    print(f)
' "$1" "$(IFS=';'; echo "${HOOKS[*]}")" "$HOOK_WORDS"
}

static_check() {
  local out
  out=$(metadata | analyze static)
  if [[ -n "$out" ]]; then
    echo "test hook reachable from a release build (static check):" >&2
    echo "$out" >&2
    return 1
  fi
  echo "ok: static check"
}

check() {
  local found=0 hooked
  hooked=$(metadata | analyze list)
  while IFS= read -r hook; do
    local pkg=${hook%%:*} features=${hook#*:} out
    # Inverted on the hooked package: its features, each under what enables it.
    if ! out=$(cargo tree ${CARGO_TREE_FLAGS:-} --target all -e normal,build,features \
      --prefix none -i "$pkg" "$@" 2>&1); then
      # A selection without the hooked package cannot enable its hooks; any other failure
      # (an unknown selected package or feature) fails closed.
      grep -q "specification \`$pkg\` did not match any packages" <<<"$out" && continue
      echo "cargo tree -i $pkg $* failed:" >&2
      echo "$out" >&2
      return 2
    fi
    local hits
    hits=$(grep -E "^$pkg feature \"($features)\"" <<<"$out" | sort -u || true)
    if [[ -n "$hits" ]]; then
      echo "test hook enabled in a release target (cargo tree --target all $*):" >&2
      echo "$hits" >&2
      found=1
    fi
  done <<<"$hooked"
  [[ $found == 0 ]] || return 1
  echo "ok: cargo tree --target all $*"
}

if [[ $# -gt 0 ]]; then
  if [[ $1 == --static ]]; then
    static_check
  else
    check "$@"
  fi
  exit
fi

static_check
check --workspace
for features in "" prove cuda rocm intel metal; do
  check -p risc0-zkvm ${features:+--features $features}
done
check -p risc0-r0vm
check -p cargo-risczero
for features in cuda rocm metal dual; do
  check -p risc0-r0vm --features "$features"
done
# zk-miner: a scratch crate that depends on the risc0 crates zk-miner links, as its manifests
# declare them (zkminer-prove-risc0, zkminer-cli, zkminer-prover), with its release builds as
# features; the repository's lockfile, so it resolves as the repository does.
repo=$(cd "$(dirname "$0")/../.." && pwd)
zkminer=$(mktemp -d)
trap 'rm -rf "$zkminer"' EXIT
mkdir -p "$zkminer/src"
cp "$repo/Cargo.lock" "$zkminer/"
echo 'fn main() {}' >"$zkminer/src/main.rs"
cat >"$zkminer/Cargo.toml" <<EOF
[package]
name = "zkminer-release"
version = "0.1.0"
edition = "2021"

[features]
cpu = []
cuda = ["risc0-zkvm/cuda", "risc0-groth16/cuda"]
rocm = ["risc0-zkvm/rocm", "risc0-groth16/rocm"]
intel = ["risc0-zkvm/intel", "risc0-groth16/intel"]
metal = [
  "risc0-zkvm/metal",
  "risc0-groth16/metal",
  "risc0-circuit-keccak/metal",
  "risc0-zkp/metal",
  "dep:risc0-circuit-rv32im",
  "risc0-circuit-rv32im/metal",
  "dep:risc0-circuit-recursion",
  "risc0-circuit-recursion/metal",
  "dep:risc0-groth16-sys",
  "risc0-groth16-sys/metal",
]

[dependencies]
risc0-binfmt = { path = "$repo/risc0/binfmt" }
risc0-build = { path = "$repo/risc0/build" }
risc0-circuit-keccak = { path = "$repo/risc0/circuit/keccak", features = ["prove"] }
risc0-circuit-recursion = { path = "$repo/risc0/circuit/recursion", optional = true }
risc0-circuit-rv32im = { path = "$repo/risc0/circuit/rv32im", optional = true }
risc0-evm-model = { path = "$repo/risc0/evm-model" }
risc0-groth16 = { path = "$repo/risc0/groth16" }
risc0-groth16-sys = { path = "$repo/risc0/groth16-sys", optional = true }
risc0-zkp = { path = "$repo/risc0/zkp", features = ["prove"] }
risc0-zkvm = { path = "$repo/risc0/zkvm", default-features = false, features = ["std", "prove"] }

[workspace]
EOF
cd "$zkminer"
static_check
for build in cpu cuda rocm intel metal; do
  check --workspace --features "$build"
done
