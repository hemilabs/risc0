#!/usr/bin/env bash
# Fails if a release target can resolve a test hook (risc0-full-plan R1.4, App. B.3): a feature
# that weakens or changes verification, or exists only for tests. Only tests (dev-dependencies)
# may enable one.
#
# Hooks: the features in HOOKS, and every feature of a workspace package (or of a path package
# outside the workspace) with a word of HOOK_WORDS in its name (case-folded, split at every
# character that is not a letter or a digit), so a renamed or new hook is caught too. HOOKS
# today: risc0-zkp's `fault-injection` (fault injection, PoW-check ablation), `trace` and
# `circuit_debug` (the verifier reads the DEEP point from the seal), risc0-circuit-recursion's
# `fault-injection` (fixed ZK noise), risc0-zkvm's `trace` and `circuit_debug`, risc0-bigint2's
# `circuit_debug`, and risc0-evm-model's `test-hooks` (the model's ablated checks and forced
# encodings); the words add the `witgen_debug` forwarders (prover-side diagnostics). Every other
# feature of a verifier crate must be listed in check-test-hooks-off.py's VERIFIER_FEATURES, so a
# new verification switch fails until reviewed, whatever its name.
#
# Three checks:
# 1. static, over `cargo metadata` of the whole resolve graph (so for every feature combination
#    and every target, and for every package a build can link, not only the workspace's): no
#    normal or build dependency names a hook or a forwarder; a feature that enables a hook (on a
#    dependency, or through another feature, across packages) is itself a hook (a forwarder), so
#    no default feature does; no path package outside the workspace depends on a hooked package
#    (it would sit outside the resolved selections below); the verifier crates' features are
#    hooks or listed; no build script of a hooked package prints a `rustc-cfg`; every cargo
#    config a build here reads (the workspace root's, its ancestors', CARGO_HOME's), parsed as
#    TOML, passes no `--cfg` in any rustflags, sets no rustc wrapper or `rustc`, overrides no
#    build script, includes no file and sets no such variable in `[env]`, and no cargo config
#    exists below the workspace root; and this process's environment (the CI job's) passes no
#    `--cfg` in RUSTFLAGS and its kin and sets no rustc wrapper.
# 2. resolved, `cargo tree --target all` (every platform's dependencies, no dev-dependencies,
#    features unified as for one build) for each release selection: the workspace with its
#    default features; risc0-zkvm, r0vm and cargo-risczero under their release feature sets; and
#    zk-miner's (a scratch crate that links the risc0 crates as zk-miner's manifests do, under
#    its cpu, cuda, rocm, intel and metal builds).
# 3. built, the outcome: `cargo check` of that scratch crate's cpu build, placed in the workspace
#    so its cargo configs apply, whose main.rs asserts at compile time that the `TEST_HOOKS`
#    constants of risc0-zkp, risc0-zkvm (which includes risc0-circuit-recursion's) and
#    risc0-evm-model are false (each is true when a hook cfg is set, however it was set); and
#    the cfgs every build script of that build printed, as cargo reports them: none may be a
#    `feature` cfg, and a hooked package's build script may print none.
#
# A cfg set outside the repository (a consumer's RUSTFLAGS or cargo config) is beyond these
# checks; the `TEST_HOOKS` constants are the runtime backstop a release binary asserts false.
#
#   check-test-hooks-off.sh                 all three checks on the release selections
#   check-test-hooks-off.sh --static        the static check only
#   check-test-hooks-off.sh --built <args>  the built check of `cargo check <args>` here
#   check-test-hooks-off.sh <tree args...>  the resolved check of one `cargo tree` selection
# CARGO_TREE_FLAGS adds flags to every cargo call (e.g. --offline; not --target).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

# Package, hook features (an ERE alternation, as `cargo tree -e features -i <package>` prints
# them).
HOOKS=(
  'risc0-zkp:fault-injection|trace|circuit_debug'
  'risc0-circuit-recursion:fault-injection'
  'risc0-zkvm:trace|circuit_debug'
  'risc0-bigint2:circuit_debug'
  'risc0-evm-model:test-hooks'
)
# Words that make a workspace package's feature a hook (compared case-folded).
HOOK_WORDS='fault|inject|injection|ablate|ablation|ablated|trace|debug|hook|hooks|insecure|unsound|bypass|unchecked'

# The whole resolve graph: every member feature on, so every optional dependency a feature
# can add is in it.
metadata() {
  cargo metadata ${CARGO_TREE_FLAGS:-} --format-version 1 --all-features
}

# The manifests of this repository's workspace members: path packages a scratch selection (the
# zk-miner mirror below) may link although they are not members of its own workspace.
REPO_MEMBERS=${REPO_MEMBERS:-}

# analyze <list|static|built>: check-test-hooks-off.py on stdin (cargo metadata, or cargo's
# JSON messages for `built`).
analyze() {
  python3 -I "$here/check-test-hooks-off.py" "$1" "$(IFS=';'; echo "${HOOKS[*]}")" \
    "$HOOK_WORDS" "$REPO_MEMBERS"
}

static_check() {
  local out meta err
  # The configs and the environment first, without cargo: a rustc wrapper or a broken config
  # stops cargo itself.
  out=$(python3 -I "$here/check-test-hooks-off.py" configs "$PWD")
  err=$(mktemp)
  if meta=$(metadata 2>"$err"); then
    out+=$'\n'$(analyze static <<<"$meta")
  else
    out+=$'\n'"cargo metadata failed: $(tail -n 3 "$err")"
  fi
  rm -f "$err"
  out=$(sed '/^$/d' <<<"$out")
  if [[ -n "$out" ]]; then
    echo "test hook reachable from a release build (static check):" >&2
    echo "$out" >&2
    return 1
  fi
  echo "ok: static check"
}

# built_check <cargo check args>: builds (checks) the selection here, then reads every build
# script's printed cfgs and every compiler error from cargo's JSON messages. Kernels are not
# built (nothing is linked).
built_check() {
  local json out rc=0
  json=$(mktemp)
  RISC0_SKIP_BUILD_KERNELS=1 cargo check ${CARGO_TREE_FLAGS:-} --message-format=json "$@" \
    >"$json" 2>"$json.err" || rc=$?
  out=$(analyze built <"$json")
  if [[ $rc != 0 && -z "$out" ]]; then
    out="cargo check $* failed (exit $rc): $(tail -n 5 "$json.err")"
  fi
  rm -f "$json" "$json.err"
  if [[ -n "$out" ]]; then
    echo "test hook set in a release build (cargo check $*):" >&2
    echo "$out" >&2
    return 1
  fi
  echo "ok: cargo check $* (no build script cfg, no TEST_HOOKS assertion failed)"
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
  case $1 in
    --static) static_check ;;
    --built)
      shift
      built_check "$@"
      ;;
    *) check "$@" ;;
  esac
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
# features; the repository's lockfile, so it resolves as the repository does. It sits in the
# workspace's directory (as its own workspace), so the cargo configs a build in the repository
# reads apply to its built check.
repo=$(cd "$here/../.." && pwd)
REPO_MEMBERS=$(cargo metadata ${CARGO_TREE_FLAGS:-} --format-version 1 --no-deps |
  python3 -I -c 'import json, sys
m = json.load(sys.stdin)
ids = set(m["workspace_members"])
print("\n".join(p["manifest_path"] for p in m["packages"] if p["id"] in ids))')
zkminer=$(mktemp -d "$repo/.zkminer-release-mirror.XXXXXX")
trap 'rm -rf "$zkminer"' EXIT
mkdir -p "$zkminer/src"
cp "$repo/Cargo.lock" "$zkminer/"
cat >"$zkminer/src/main.rs" <<'EOF'
// Each TEST_HOOKS constant is true when its crate's hook cfg is set, by a feature or otherwise;
// risc0-zkvm's includes risc0-zkp's and risc0-circuit-recursion's.
const _: () = assert!(!risc0_zkp::TEST_HOOKS, "risc0_zkp::TEST_HOOKS is true");
const _: () = assert!(!risc0_zkvm::TEST_HOOKS, "risc0_zkvm::TEST_HOOKS is true");
const _: () = assert!(!risc0_evm_model::TEST_HOOKS, "risc0_evm_model::TEST_HOOKS is true");
fn main() {}
EOF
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
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$repo/target} built_check --features cpu
