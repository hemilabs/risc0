#!/usr/bin/env bash
# Runs `cargo test` and fails unless each named test binary ran at least its expected number of
# passing tests. libtest exits 0 when a name filter selects nothing ("0 passed"), so a renamed
# module, or a test module that a feature or cfg compiles out, would otherwise leave a gate green
# without running it.
#
#   cargo-test-expect.sh <binary>=<min> [<binary>=<min> ...] -- <cargo test arguments>
#
# <binary> is the source path cargo names in its `Running` line for that test binary
# (`src/lib.rs` for a library's unit tests, `tests/<name>.rs` for an integration test). Each must
# run exactly once and report at least <min> passed tests. A failing build or test fails first,
# with cargo's exit status.
set -uo pipefail

specs=()
while [[ $# -gt 0 && $1 != -- ]]; do
  specs+=("$1")
  shift
done
if [[ $# == 0 || ${#specs[@]} == 0 ]]; then
  echo "usage: $0 <binary>=<min> [<binary>=<min> ...] -- <cargo test arguments>" >&2
  exit 2
fi
shift

out=$(mktemp)
trap 'rm -f "$out"' EXIT
cargo test "$@" 2>&1 | tee "$out"
rc=${PIPESTATUS[0]}
if [[ $rc != 0 ]]; then
  echo "cargo test failed (exit $rc)" >&2
  exit "$rc"
fi

# Each `Running [unittests ]<path> (<binary>)` line, then that binary's `test result:` line. CI
# sets CARGO_TERM_COLOR=always, so strip ANSI escapes before matching.
results=$(sed -E $'s/\x1b\\[[0-9;]*[A-Za-z]//g' "$out" | awk '
  /^ *Running / {
    sub(/^ *Running (unittests )?/, "")
    sub(/ \(.*$/, "")
    cur = $0
    next
  }
  /^test result: / {
    for (i = 1; i <= NF; i++) if ($(i + 1) ~ /^passed/) passed = $i
    print cur "\t" passed
    cur = ""
  }
')

fail=0
for spec in "${specs[@]}"; do
  bin=${spec%=*}
  min=${spec##*=}
  if ! [[ $min =~ ^[0-9]+$ && $bin != "$spec" ]]; then
    echo "bad expectation \`$spec\` (want <binary>=<min>)" >&2
    exit 2
  fi
  got=$(awk -F '\t' -v b="$bin" '$1 == b { print $2 }' <<<"$results")
  n=$(grep -c . <<<"$got" || true)
  if [[ $n != 1 ]]; then
    echo "FAIL: test binary $bin ran $n times (expected once)" >&2
    fail=1
  elif ((got < min)); then
    echo "FAIL: test binary $bin passed $got tests, expected at least $min" >&2
    fail=1
  else
    echo "ok: $bin passed $got tests (at least $min)"
  fi
done
exit $fail
