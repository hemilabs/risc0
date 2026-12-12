#!/usr/bin/env bash
# Fails if a release target resolves a test hook (risc0-full-plan R1.4, App. B.3): risc0-zkp's
# `fault-injection` or `trace`, risc0-circuit-recursion's `fault-injection`, risc0-zkvm's
# `trace`. Only tests (dev-dependencies) may enable them.
#
# Release targets: the whole workspace with its default features, then risc0-zkvm, r0vm and
# cargo-risczero under each release feature set, all as `cargo tree` resolves them for a build
# (normal and build edges, no dev-dependencies, features unified as for one build).
#
#   check-test-hooks-off.sh                 check the release targets
#   check-test-hooks-off.sh <tree args...>  check one `cargo tree` package/feature selection
set -euo pipefail

# Package, hook features (as `cargo tree -e features -i <package>` prints them).
HOOKS=(
  'risc0-zkp:fault-injection|trace'
  'risc0-circuit-recursion:fault-injection'
  'risc0-zkvm:trace'
)

check() {
  local found=0
  for hook in "${HOOKS[@]}"; do
    local pkg=${hook%%:*} features=${hook#*:} out
    # Inverted on the hooked package: its features, each under what enables it.
    if ! out=$(cargo tree ${CARGO_TREE_FLAGS:-} -e normal,build,features --prefix none \
      -i "$pkg" "$@" 2>&1); then
      # A selection without the package cannot enable its hooks.
      grep -q "did not match any packages" <<<"$out" && continue
      echo "cargo tree -i $pkg $* failed:" >&2
      echo "$out" >&2
      return 2
    fi
    local hits
    hits=$(grep -E "^$pkg feature \"($features)\"" <<<"$out" | sort -u || true)
    if [[ -n "$hits" ]]; then
      echo "test hook enabled in a release target (cargo tree $*):" >&2
      echo "$hits" >&2
      found=1
    fi
  done
  [[ $found == 0 ]] || return 1
  echo "ok: cargo tree $*"
}

if [[ $# -gt 0 ]]; then
  check "$@"
  exit
fi

check --workspace
for features in "" prove cuda rocm intel; do
  check -p risc0-zkvm ${features:+--features $features}
done
check -p risc0-r0vm
check -p cargo-risczero
for features in cuda rocm metal dual; do
  check -p risc0-r0vm --features "$features"
done
