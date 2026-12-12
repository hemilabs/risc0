#!/usr/bin/env bash
# Tests check-test-hooks-off.sh: the release targets pass, and each selection that enables a
# test hook (through a feature of the selected package or of a dependency) fails, naming it.
set -uo pipefail
here=$(dirname "$0")
check="$here/check-test-hooks-off.sh"
fail=0

if ! "$check" >/dev/null; then
  echo "FAIL: the release targets do not pass" >&2
  fail=1
fi

expect_hook() {
  local hook=$1
  shift
  local out rc
  out=$("$check" "$@" 2>&1)
  rc=$?
  if [[ $rc != 1 ]] || ! grep -q "feature \"$hook\"" <<<"$out"; then
    echo "FAIL: cargo tree $* (exit $rc) did not report $hook:" >&2
    echo "$out" >&2
    fail=1
  else
    echo "ok: $* -> $hook reported"
  fi
}

expect_hook trace -p risc0-zkvm --features trace
expect_hook trace -p risc0-zkvm --features risc0-zkp/trace
expect_hook fault-injection -p risc0-zkvm --features risc0-zkp/fault-injection
expect_hook fault-injection -p risc0-zkvm --features risc0-circuit-recursion/fault-injection
expect_hook fault-injection -p keccak-identity-bench --features risc0-zkp/fault-injection
expect_hook trace -p risc0-r0vm --features risc0-zkvm/trace

exit $fail
