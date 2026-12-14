#!/usr/bin/env bash
# Fails if a release target can resolve a test hook (risc0-full-plan R1.4, App. B.3): a feature
# that weakens or changes verification, or exists only for tests. Only tests (dev-dependencies)
# may enable one.
#
# Hooks: the features in HOOKS, and every feature of a workspace package (or of a path package
# outside the workspace) whose name has a word of HOOK_WORDS (split at `-` and `_`), so a renamed
# or new hook is caught too. HOOKS today:
# risc0-zkp's `fault-injection` (fault injection, PoW-check ablation), `trace` and
# `circuit_debug` (the verifier reads the DEEP point from the seal), risc0-circuit-recursion's
# `fault-injection` (fixed ZK noise), risc0-zkvm's `trace` and `circuit_debug`, risc0-bigint2's
# `circuit_debug`, and risc0-evm-model's `test-hooks` (the model's ablated checks and forced
# encodings); the words add the `witgen_debug` forwarders (prover-side diagnostics).
#
# Two checks:
# 1. static, over `cargo metadata` of the whole resolve graph (so for every feature combination
#    and every target, and for every package a build can link, not only the workspace's): no
#    normal or build dependency names a hook or a forwarder; a feature that enables a hook (on a
#    dependency, or through another feature, across packages) is itself a hook (a forwarder), so
#    no default feature does; no path package outside the workspace depends on a hooked package
#    (it would sit outside the resolved selections below); no build script of a hooked package
#    sets a `feature` cfg (`cargo::rustc-cfg=feature=...` turns a hook on without the feature);
#    and no `.cargo/config*` of the workspace passes `--cfg feature=...` in its rustflags.
# 2. resolved, `cargo tree --target all` (every platform's dependencies, no dev-dependencies,
#    features unified as for one build) for each release selection: the workspace with its
#    default features; risc0-zkvm, r0vm and cargo-risczero under their release feature sets; and
#    zk-miner's (a scratch crate that links the risc0 crates as zk-miner's manifests do, under
#    its cpu, cuda, rocm, intel and metal builds).
#
# A cfg set outside cargo (RUSTFLAGS `--cfg` in a consumer's environment) is beyond both; the
# `TEST_HOOKS` constants of risc0-zkp, risc0-circuit-recursion, risc0-zkvm (all three) and
# risc0-evm-model are the runtime backstop a release binary asserts false.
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

# The whole resolve graph: every member feature on, so every optional dependency a feature
# can add is in it.
metadata() {
  cargo metadata ${CARGO_TREE_FLAGS:-} --format-version 1 --all-features
}

# The manifests of this repository's workspace members: path packages a scratch selection (the
# zk-miner mirror below) may link although they are not members of its own workspace.
REPO_MEMBERS=${REPO_MEMBERS:-}

# Reads `cargo metadata` on stdin. `list`: every hooked package with its hook features
# (`package:a|b`), from HOOKS and the words; `static`: the static check's failures.
analyze() {
  python3 -I -c '
import json, os, re, sys
mode, hooks_arg, words_arg, repo_members = sys.argv[1:5]
hooks = {}
for spec in hooks_arg.split(";"):
    pkg, feats = spec.split(":", 1)
    hooks.setdefault(pkg, set()).update(feats.split("|"))
words = set(words_arg.split("|"))
m = json.load(sys.stdin)
member_ids = set(m["workspace_members"])
allowed = set(filter(None, repo_members.split("\n")))
packages = m["packages"]
members = [p for p in packages if p["id"] in member_ids]
# Path packages (no registry or git source) outside the workspace: a crate in `exclude`, or
# one outside the repository.
outside = [p for p in packages if p["source"] is None and p["id"] not in member_ids
           and p["manifest_path"] not in allowed]
local_pkgs = members + outside
named = {p["name"] for p in local_pkgs}

def by_word(f):
    return any(t in words for t in re.split(r"[-_]", f))

def is_hook(pkg, f):
    return f in hooks.get(pkg, ()) or (pkg in named and by_word(f))

if mode == "list":
    out = {k: set(v) for k, v in hooks.items()}
    for p in local_pkgs:
        for f in p["features"]:
            if by_word(f):
                out.setdefault(p["name"], set()).add(f)
    for pkg in sorted(out):
        print(pkg + ":" + "|".join(sorted(out[pkg])))
    sys.exit(0)

def local_names(p):
    return {d.get("rename") or d["name"]: d["name"] for d in p["dependencies"]}

# Forwarders over the whole graph: (package, feature) pairs that turn a hook on, through
# features of the same package and of its dependencies, iterated to a fixed point.
forwards = {}
changed = True
while changed:
    changed = False
    for p in packages:
        local = local_names(p)
        for f, vals in p["features"].items():
            if (p["name"], f) in forwards or is_hook(p["name"], f):
                continue
            for v in vals:
                if v.startswith("dep:"):
                    continue
                if "/" in v:
                    dep, df = v.split("/", 1)
                    dn = local.get(dep.rstrip("?"))
                    target = (dn, df) if dn is not None else None
                else:
                    target = (p["name"], v)
                if target and (is_hook(*target) or target in forwards):
                    hook = target if is_hook(*target) else forwards[target][1]
                    forwards[(p["name"], f)] = (target, hook)
                    changed = True
                    break

def reaches(pkg, f):
    return is_hook(pkg, f) or (pkg, f) in forwards

hooked = {k for k in hooks} | {p["name"] for p in local_pkgs if any(map(by_word, p["features"]))}
fails = []
for p in packages:
    for d in p["dependencies"]:
        if d["kind"] == "dev":
            continue
        for f in d["features"]:
            if reaches(d["name"], f):
                at = " (" + d["target"] + ")" if d.get("target") else ""
                fails.append("%s: %s dependency on %s%s enables hook feature \"%s\""
                             % (p["name"], d["kind"] or "normal", d["name"], at, f))
def name(pkg, ref):
    return ref[1] if ref[0] == pkg else "%s/%s" % ref

for (pkg, f), (target, hook) in sorted(forwards.items()):
    via = "" if target == hook else " (through %s)" % name(pkg, target)
    fails.append("%s: feature \"%s\" enables hook %s%s but is not itself a hook"
                 % (pkg, f, name(pkg, hook), via))
for p in outside:
    for d in p["dependencies"]:
        if d["kind"] != "dev" and d["name"] in hooked:
            fails.append("%s: path package outside the workspace (%s) depends on hooked package %s"
                         % (p["name"], p["manifest_path"], d["name"]))
for p in packages:
    if p["name"] not in hooked:
        continue
    for t in p["targets"]:
        if "custom-build" not in t["kind"]:
            continue
        try:
            src = open(t["src_path"], encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for line in src.splitlines():
            if re.search(r"rustc-cfg", line) and "feature" in line:
                fails.append("%s: build script %s sets a feature cfg: %s"
                             % (p["name"], t["src_path"], line.strip()))
root = m["workspace_root"]
for d in [os.path.join(root, ".cargo")]:
    for name in ("config", "config.toml"):
        path = os.path.join(d, name)
        if not os.path.isfile(path):
            continue
        for line in open(path, encoding="utf-8", errors="replace"):
            if re.search(r"--cfg", line) and "feature" in line:
                fails.append("%s passes a feature cfg in its rustflags: %s" % (path, line.strip()))
for f in fails:
    print(f)
' "$1" "$(IFS=';'; echo "${HOOKS[*]}")" "$HOOK_WORDS" "$REPO_MEMBERS"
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
REPO_MEMBERS=$(cargo metadata ${CARGO_TREE_FLAGS:-} --format-version 1 --no-deps |
  python3 -I -c 'import json, sys
m = json.load(sys.stdin)
ids = set(m["workspace_members"])
print("\n".join(p["manifest_path"] for p in m["packages"] if p["id"] in ids))')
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
