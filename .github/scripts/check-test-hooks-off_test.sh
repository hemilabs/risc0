#!/usr/bin/env bash
# Tests check-test-hooks-off.sh: the release targets pass; each selection that enables a test
# hook (through a feature of the selected package or of a dependency, for any target) fails,
# naming it; a scratch workspace with a hook behind a target-specific dependency, a non-default
# feature that forwards a hook, and a default feature with a hook's word in its name fails both
# checks; a second one with a hook forwarded through a path crate outside the workspace, a
# hooked package's build script that sets its hook's cfg, and a cargo config that passes a
# feature cfg fails the static check, and its selection fails the resolved check; and scratch
# workspaces with each way past the earlier line-by-line checks (a multi-line or escaped
# rustflags array, rustc wrappers, a cargo config below the root, a build script that prints the
# cfg from a variable or under a name built at run time, hook names in other case or
# punctuation, verifier-crate features with no hook word, RUSTFLAGS) fail the check meant to
# catch each, and a compile-time TEST_HOOKS assertion fails the built check under a cfg that the
# workspace's cargo config sets.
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
  expect 'prints a rustc-cfg' --static
  expect 'passes --cfg in build.rustflags' --static
  expect_hook fault-injection -p rel --features fast-verify
  exit $fail
) || fail=1


# new_ws <dir> <members...>: a scratch workspace with the repository's lockfile.
new_ws() {
  local d=$1
  shift
  mkdir -p "$d/.cargo"
  cp "$repo/Cargo.lock" "$d/"
  printf '[workspace]\nresolver = "2"\nmembers = [%s]\n' \
    "$(printf '"%s", ' "$@" | sed 's/, $//')" >"$d/Cargo.toml"
}

# plain_member <workspace> <name> [features]: a member with no dependency.
plain_member() {
  mkdir -p "$1/$2/src"
  : >"$1/$2/src/lib.rs"
  printf '[package]\nname = "%s"\nversion = "0.1.0"\nedition = "2021"\n\n[features]\n%s\n' \
    "$2" "${3:-}" >"$1/$2/Cargo.toml"
}

# Round 3's ways past the line-by-line checks of earlier versions. Cargo configs, each alone in
# a scratch workspace: one rustflags element per line, a TOML escape of `--cfg`, `--cfg=` in a
# target's rustflags string, rustc wrappers (as a table key and as a dotted key), a build-script
# override, RUSTFLAGS in `[env]`, a config below the workspace root, a config that is not TOML.
tmp3=$(mktemp -d)
trap 'rm -rf "$tmp" "$tmp2" "$tmp3"' EXIT
q="'"
cfg_case() { # cfg_case <name> <expected text> <config path in the workspace> <config>
  local d=$tmp3/$1
  new_ws "$d" rel
  plain_member "$d" rel
  mkdir -p "$(dirname "$d/$3")"
  printf '%s\n' "$4" >"$d/$3"
  (cd "$d" && expect "$2" --static) || fail=1
}
cfg_case multiline 'passes --cfg in build.rustflags' .cargo/config.toml "[build]
rustflags = [
  \"-Dwarnings\",
  \"--cfg\",
  ${q}feature=\"trace\"${q},
]"
cfg_case escape 'passes --cfg in build.rustflags' .cargo/config.toml "[build]
rustflags = [\"-Dwarnings\", \"--\\u0063fg\", ${q}feature=\"trace\"${q}]"
cfg_case cfg-equals 'passes --cfg in target.x86_64-unknown-linux-gnu.rustflags' \
  .cargo/config.toml "[target.x86_64-unknown-linux-gnu]
rustflags = ${q}-Dwarnings --cfg=feature=\"trace\"${q}"
cfg_case wrapper 'sets build.rustc-wrapper' .cargo/config.toml '[build]
rustc-wrapper = "/bin/true"'
cfg_case dotted-wrapper 'sets build.rustc-workspace-wrapper' .cargo/config.toml \
  'build.rustc-workspace-wrapper = "/bin/true"'
cfg_case override 'overrides the build script of `links = "z"`' .cargo/config.toml \
  "[target.x86_64-unknown-linux-gnu.z]
rustc-cfg = [${q}feature=\"trace\"${q}]"
cfg_case env 'sets RUSTFLAGS in [env]' .cargo/config.toml '[env]
RUSTFLAGS = "--cfg feature=\"trace\""'
cfg_case subdir 'a cargo config below the workspace root' rel/.cargo/config.toml "[build]
rustflags = [\"--cfg\", ${q}feature=\"trace\"${q}]"
cfg_case unparsable 'not readable as TOML' .cargo/config.toml '[build
rustflags = ["--cfg"]'
# The environment the checks run in (the CI job's).
(
  d=$tmp3/environment
  new_ws "$d" rel
  plain_member "$d" rel
  cd "$d" || exit 2
  RUSTFLAGS='-Dwarnings --cfg feature="trace"' expect 'environment: RUSTFLAGS passes --cfg' \
    --static
  RUSTC_WRAPPER=/bin/true expect 'environment: RUSTC_WRAPPER is set' --static
  exit $fail
) || fail=1

# Hook names in other case or punctuation (the words), and features with no hook word in a
# verifier crate (VERIFIER_FEATURES): a scratch package named as one.
(
  d=$tmp3/names
  new_ws "$d" risc0-evm-model
  plain_member "$d" risc0-evm-model \
    'default = ["skip-pow", "Fault-Injection", "nopow", "fault.injection"]
skip-pow = []
Fault-Injection = []
nopow = []
"fault.injection" = []
diag = ["fault.injection"]
test-hooks = []'
  cd "$d" || exit 2
  expect 'feature "default" enables hook Fault-Injection' --static
  expect 'feature "diag" enables hook fault.injection' --static
  expect 'risc0-evm-model: feature "skip-pow" of a verifier crate' --static
  expect 'risc0-evm-model: feature "nopow" of a verifier crate' --static
  exit $fail
) || fail=1

# Build scripts of hooked packages: one prints the cfg from a variable (the static check finds
# `rustc-cfg` anywhere in it); one builds the directive's name at run time, which only the built
# check sees, in cargo's report of what the build script printed.
(
  d=$tmp3/buildrs
  new_ws "$d" hooked spelled
  plain_member "$d" hooked 'pow-ablation = []'
  printf '%s\n' 'fn main() {' '    let hook = "feature=\"pow-ablation\"";' \
    '    println!("cargo::rustc-cfg={hook}");' '}' >"$d/hooked/build.rs"
  plain_member "$d" spelled 'unchecked-pow = []'
  printf '%s\n' 'fn main() {' '    let directive = ["rustc", "cfg"].join("-");' \
    '    println!("cargo::{directive}=feature=\"unchecked-pow\"");' '}' >"$d/spelled/build.rs"
  cd "$d" || exit 2
  # Its own target directory, and the configs' rustflags as on CI (RUSTFLAGS would replace them).
  unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS
  export CARGO_TARGET_DIR=$d/target
  expect 'hooked: build script' --static
  expect 'prints a rustc-cfg' --static
  expect 'spelled: its build script printed cfg feature="unchecked-pow"' --built -p spelled
  exit $fail
) || fail=1

# The outcome: a crate that asserts risc0_zkp::TEST_HOOKS false at compile time fails the built
# check under a cargo config (one rustflags element per line) that turns risc0-zkp's trace on.
(
  d=$tmp3/outcome
  new_ws "$d" rel
  mkdir -p "$d/rel/src"
  printf '[package]\nname = "rel"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n%s\n' \
    "risc0-zkp = { path = \"$repo/risc0/zkp\", default-features = false, features = [\"std\"] }" \
    >"$d/rel/Cargo.toml"
  echo 'const _: () = assert!(!risc0_zkp::TEST_HOOKS, "risc0_zkp::TEST_HOOKS is true");' \
    >"$d/rel/src/lib.rs"
  printf '%s\n' '[build]' 'rustflags = [' '  "--cfg",' "  ${q}feature=\"trace\"${q}," ']' \
    >"$d/.cargo/config.toml"
  cd "$d" || exit 2
  unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS
  export CARGO_TARGET_DIR=$d/target
  expect 'risc0_zkp::TEST_HOOKS is true' --built -p rel
  exit $fail
) || fail=1

exit $fail
