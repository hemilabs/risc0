#!/usr/bin/env bash
# Tests check-test-hooks-off.sh: the release targets pass; each selection that enables a test
# hook (through a feature of the selected package or of a dependency, for any target) fails,
# naming it; and a scratch workspace with a hook behind a target-specific dependency, a
# non-default feature that forwards a hook, and a default feature with a hook's word in its name
# fails both checks.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
check="$here/check-test-hooks-off.sh"
repo=$(cd "$here/../.." && pwd)
fail=0

if ! "$check" >/dev/null; then
  echo "FAIL: the release targets do not pass" >&2
  fail=1
fi

# expect <text> <args...>: the check exits 1 and its output has <text>.
expect() {
  local want=$1
  shift
  local out rc
  out=$("$check" "$@" 2>&1)
  rc=$?
  if [[ $rc != 1 ]] || ! grep -qF -- "$want" <<<"$out"; then
    echo "FAIL: check $* (exit $rc) did not report $want:" >&2
    echo "$out" >&2
    fail=1
  else
    echo "ok: $* -> $want reported"
  fi
}

expect_hook() {
  local hook=$1
  shift
  expect "feature \"$hook\"" "$@"
}

expect_hook trace -p risc0-zkvm --features trace
expect_hook trace -p risc0-zkvm --features risc0-zkp/trace
expect_hook fault-injection -p risc0-zkvm --features risc0-zkp/fault-injection
expect_hook fault-injection -p risc0-zkvm --features risc0-circuit-recursion/fault-injection
expect_hook fault-injection -p keccak-identity-bench --features risc0-zkp/fault-injection
expect_hook trace -p risc0-r0vm --features risc0-zkvm/trace
expect_hook circuit_debug -p risc0-zkp --features circuit_debug
expect_hook circuit_debug -p risc0-zkvm --features circuit_debug
expect_hook circuit_debug -p risc0-bigint2 --features circuit_debug
expect_hook test-hooks -p risc0-evm-model --features test-hooks
# Not in the list: caught by its name.
expect_hook witgen_debug -p risc0-zkvm --features witgen_debug
# zk-miner's metal build with a hook on one of the crates it links.
expect_hook trace -p risc0-zkvm -p risc0-zkp --features risc0-zkvm/metal,risc0-zkp/trace

# A scratch workspace (the repository's lockfile, so it resolves as the repository does).
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/rel/src"
cp "$repo/Cargo.lock" "$tmp/"
echo 'fn main() {}' >"$tmp/rel/src/main.rs"
cat >"$tmp/Cargo.toml" <<EOF
[workspace]
resolver = "2"
members = ["rel"]
EOF
cat >"$tmp/rel/Cargo.toml" <<EOF
[package]
name = "rel"
version = "0.1.0"
edition = "2021"

[features]
default = ["pow-ablation"]
# A hook by its name.
pow-ablation = []
# A non-default feature that turns a hook on.
diag = ["risc0-zkp/fault-injection"]

[dependencies]
risc0-zkp = { path = "$repo/risc0/zkp", default-features = false, features = ["std"] }

# A hook only for a target other than the host's.
[target.'cfg(target_os = "macos")'.dependencies]
risc0-zkp = { path = "$repo/risc0/zkp", features = ["trace"] }
EOF
(
  cd "$tmp" || exit 2
  expect 'dependency on risc0-zkp (cfg(target_os = "macos")) enables hook feature "trace"' --static
  expect 'feature "diag" enables hook risc0-zkp/fault-injection' --static
  expect 'feature "default" enables hook pow-ablation' --static
  expect_hook trace --workspace
  expect_hook pow-ablation --workspace
  exit $fail
) || fail=1

exit $fail
