#!/usr/bin/env bash
# Tests check-test-hooks-off.sh: the release targets pass; each selection that enables a test
# hook (through a feature of the selected package or of a dependency, for any target) fails,
# naming it; a scratch workspace with a hook behind a target-specific dependency, a non-default
# feature that forwards a hook, and a default feature with a hook's word in its name fails both
# checks; and a second one with a hook forwarded through a path crate outside the workspace, a
# hooked package's build script that sets its hook's cfg, and a cargo config that passes a
# feature cfg fails the static check, and its selection fails the resolved check.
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

# A scratch workspace whose member reaches a hook through a path crate outside it (in
# `exclude`, as in round 2's bypass): the crate's own non-hook feature forwards
# risc0-zkp/fault-injection, and the member's release-looking feature forwards that one. Also a
# hooked member whose build script sets its hook's cfg, and a cargo config that passes one.
tmp2=$(mktemp -d)
trap 'rm -rf "$tmp" "$tmp2"' EXIT
mkdir -p "$tmp2/rel/src" "$tmp2/shim/src" "$tmp2/hooked/src" "$tmp2/.cargo"
cp "$repo/Cargo.lock" "$tmp2/"
echo 'fn main() {}' >"$tmp2/rel/src/main.rs"
: >"$tmp2/shim/src/lib.rs"
: >"$tmp2/hooked/src/lib.rs"
cat >"$tmp2/Cargo.toml" <<EOF
[workspace]
resolver = "2"
members = ["rel", "hooked"]
exclude = ["shim"]
EOF
cat >"$tmp2/rel/Cargo.toml" <<EOF
[package]
name = "rel"
version = "0.1.0"
edition = "2021"

[features]
# Not a hook by its name; it turns one on through the path crate.
fast-verify = ["dep:shim", "shim/accel"]

[dependencies]
shim = { path = "../shim", optional = true }
EOF
cat >"$tmp2/shim/Cargo.toml" <<EOF
[package]
name = "shim"
version = "0.1.0"
edition = "2021"

[features]
# Not a hook by its name; forwards one.
accel = ["risc0-zkp/fault-injection"]

[dependencies]
risc0-zkp = { path = "$repo/risc0/zkp", default-features = false, features = ["std"] }
EOF
cat >"$tmp2/hooked/Cargo.toml" <<EOF
[package]
name = "hooked"
version = "0.1.0"
edition = "2021"

[features]
# A hook by its name, which only tests may enable.
pow-ablation = []
EOF
cat >"$tmp2/hooked/build.rs" <<'EOF'
fn main() {
    println!("cargo::rustc-cfg=feature=\"pow-ablation\"");
}
EOF
cat >"$tmp2/.cargo/config.toml" <<'EOF'
[build]
rustflags = ["--cfg", "feature=\"fault-injection\""]
EOF
(
  cd "$tmp2" || exit 2
  expect 'shim: feature "accel" enables hook risc0-zkp/fault-injection' --static
  expect 'rel: feature "fast-verify" enables hook risc0-zkp/fault-injection (through shim/accel)' \
    --static
  expect 'shim: path package outside the workspace' --static
  expect 'depends on hooked package risc0-zkp' --static
  expect 'hooked: build script' --static
  expect 'sets a feature cfg' --static
  expect 'passes a feature cfg in its rustflags' --static
  expect_hook fault-injection -p rel --features fast-verify
  exit $fail
) || fail=1

exit $fail
