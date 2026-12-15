#!/usr/bin/env python3
"""The analysis half of check-test-hooks-off.sh (read that script's header first).

    check-test-hooks-off.py list    <hooks> <words> <repo members>  < cargo metadata JSON
    check-test-hooks-off.py static  <hooks> <words> <repo members>  < cargo metadata JSON
    check-test-hooks-off.py configs <directory>
    check-test-hooks-off.py built   <hooks> <words>                 < cargo check JSON messages

`list` prints every hooked package with its hook features (`package:a|b`); `static`, `configs`
and `built` print one failure per line (nothing when the check passes). <hooks> is
`package:a|b;...`, <words> `a|b|...`, <repo members> the repository's member manifests, one per
line. `configs` reads the cargo configs a build from <directory> or below can read, and this
process's environment; it needs no cargo call (a rustc wrapper or a broken config stops cargo
itself).

Every cargo config is parsed as TOML (Python's tomllib), never matched line by line, so a
multi-line array, a string escape or a key spelled out in a table reads as cargo reads it.
"""

import json
import os
import re
import shlex
import sys

try:
    import tomllib
except ImportError:  # Python < 3.11: fail closed.
    tomllib = None

# The features each verifier crate may have besides its hooks (HOOKS and the words). A feature
# of one of these crates outside the list fails the static check until it is reviewed and added
# here, or to HOOKS: a new verification switch is caught whatever its name (`skip-pow`, `nopow`).
VERIFIER_FEATURES = {
    "risc0-binfmt": "default rand std",
    "risc0-circuit-keccak": "cuda default intel metal prove rocm std",
    "risc0-circuit-recursion": "cuda default intel metal prove risc0-circuit-recursion-control-zkrs "
    "risc0-circuit-recursion-sys risc0-circuit-recursion-zkrs rocm std test",
    "risc0-circuit-rv32im": "cuda default execute intel metal prove rocm std",
    "risc0-core": "perf std",
    "risc0-evm-model": "",
    "risc0-groth16": "cuda default intel metal prove rocm std unstable",
    "risc0-zkp": "cuda default intel metal metal_prefix_products prove rocm std unstable",
    "risc0-zkvm": "bonsai client cuda default disable-dev-mode docker dual getrandom "
    "heap-embedded-alloc intel metal prove r0vm-ver-compat redis rocm std unstable",
}

# Environment variables that pass flags to rustc or put a program in front of it.
FLAG_VARS = ("RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")
FLAG_VAR_RE = re.compile(r"^CARGO_(TARGET|HOST)_[A-Z0-9_]*RUSTFLAGS$")
WRAPPER_VARS = (
    "RUSTC",
    "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER",
    "CARGO_BUILD_RUSTC",
    "CARGO_BUILD_RUSTC_WRAPPER",
    "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
)


def parse_hooks(spec):
    hooks = {}
    for item in filter(None, spec.split(";")):
        pkg, feats = item.split(":", 1)
        hooks.setdefault(pkg, set()).update(feats.split("|"))
    return hooks


def tokens(feature):
    """A feature name's words: case-folded, split at every non-alphanumeric character."""
    return [t for t in re.split(r"[^0-9a-z]+", feature.lower()) if t]


def has_cfg(flags):
    """Whether a rustflags value (a string, split as cargo splits it, or a list) passes a cfg:
    `--cfg <spec>`, `--cfg=<spec>` (or any argument that starts with `--cfg`)."""
    if isinstance(flags, str):
        flags = flags.split()
    if not isinstance(flags, list):
        return True  # Not a form cargo takes: fail closed.
    return any(isinstance(f, str) and f.strip().startswith("--cfg") for f in flags)


def config_failures(path, cfg, where):
    """The ways one parsed cargo config can change what rustc compiles."""
    fails = []

    def fail(msg):
        fails.append("%s (%s): %s" % (path, where, msg))

    build = cfg.get("build", {})
    if not isinstance(build, dict):
        fail("`build` is not a table")
        build = {}
    for key in ("rustc", "rustc-wrapper", "rustc-workspace-wrapper"):
        if key in build:
            fail("sets build.%s (a program in front of rustc can add any flag)" % key)
    if "rustflags" in build and has_cfg(build["rustflags"]):
        fail("passes --cfg in build.rustflags")
    host = cfg.get("host", {})
    if not isinstance(host, dict):
        fail("`host` is not a table")
        host = {}
    if "rustflags" in host and has_cfg(host["rustflags"]):
        fail("passes --cfg in host.rustflags")
    targets = cfg.get("target", {})
    if not isinstance(targets, dict):
        fail("`target` is not a table")
        targets = {}
    for section, tables in (("host", host), ("target", targets)):
        for name, t in tables.items():
            if not isinstance(t, dict):
                continue
            label = "%s.%s" % (section, name)
            if "rustflags" in t and has_cfg(t["rustflags"]):
                fail("passes --cfg in %s.rustflags" % label)
            for key, v in t.items():
                # A table under a target is a build-script override (`links`), which replaces
                # a build script's output, cfgs included.
                if isinstance(v, dict):
                    fail("overrides the build script of `links = \"%s\"` in %s" % (key, label))
    for name, prof in (cfg.get("profile") or {}).items():
        if isinstance(prof, dict) and "rustflags" in prof:
            fail("sets profile.%s.rustflags" % name)
    if "include" in cfg:
        fail("includes other config files")
    for key, v in (cfg.get("env") or {}).items():
        if key in FLAG_VARS or FLAG_VAR_RE.match(key) or key in WRAPPER_VARS:
            fail("sets %s in [env]" % key)
    for name, v in (cfg.get("alias") or {}).items():
        words = v if isinstance(v, list) else shlex.split(v) if isinstance(v, str) else [""]
        if any(isinstance(w, str) and (w.startswith("--config") or w == "--cfg" or
                                       "RUSTFLAGS" in w) for w in words):
            fail("alias `%s` passes --config or a cfg" % name)
    return fails


def cargo_configs(root):
    """(path, where) of every cargo config a build from `root`, or from a directory below it,
    can read: the ones in the tree (only the root's is allowed), the root's ancestors' and
    CARGO_HOME's."""
    found = []
    for d, dirs, files in os.walk(root):
        # Not the repository's git directory, nor the root's build output.
        dirs[:] = [x for x in dirs if x != ".git" and not (d == root and x == "target")]
        if os.path.basename(d) == ".cargo":
            for name in ("config", "config.toml"):
                if name in files:
                    p = os.path.join(d, name)
                    top = os.path.dirname(d) == root
                    found.append((p, "the workspace's" if top else "below the workspace root"))
        dirs.sort()
    parent = os.path.dirname(root)
    while True:
        for name in ("config", "config.toml"):
            p = os.path.join(parent, ".cargo", name)
            if os.path.isfile(p):
                found.append((p, "an ancestor of the workspace root"))
        if os.path.dirname(parent) == parent:
            break
        parent = os.path.dirname(parent)
    home = os.environ.get("CARGO_HOME") or os.path.join(os.path.expanduser("~"), ".cargo")
    for name in ("config", "config.toml"):
        p = os.path.join(home, name)
        if os.path.isfile(p) and all(p != f for f, _ in found):
            found.append((p, "CARGO_HOME"))
    return found


def env_failures():
    fails = []
    for key, v in sorted(os.environ.items()):
        if key in FLAG_VARS or FLAG_VAR_RE.match(key):
            flags = v.split("\x1f") if key == "CARGO_ENCODED_RUSTFLAGS" else v.split()
            if has_cfg(flags):
                fails.append("environment: %s passes --cfg" % key)
        elif key in WRAPPER_VARS and v:
            fails.append("environment: %s is set (a program in front of rustc can add any flag)"
                         % key)
    return fails


def static(m, hooks, words, repo_members):
    member_ids = set(m["workspace_members"])
    allowed = set(filter(None, repo_members.split("\n")))
    packages = m["packages"]
    members = [p for p in packages if p["id"] in member_ids]
    # Path packages (no registry or git source) outside the workspace: a crate in `exclude`,
    # or one outside the repository.
    outside = [p for p in packages if p["source"] is None and p["id"] not in member_ids
               and p["manifest_path"] not in allowed]
    local_pkgs = members + outside
    named = {p["name"] for p in local_pkgs}

    def by_word(f):
        return any(t in words for t in tokens(f))

    def is_hook(pkg, f):
        return f in hooks.get(pkg, ()) or (pkg in named and by_word(f))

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

    hooked = set(hooks) | {p["name"] for p in local_pkgs if any(map(by_word, p["features"]))}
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
                fails.append("%s: path package outside the workspace (%s) depends on hooked "
                             "package %s" % (p["name"], p["manifest_path"], d["name"]))
    # The verifier crates' features: hooks, or reviewed and listed.
    for p in local_pkgs:
        listed = VERIFIER_FEATURES.get(p["name"])
        if listed is None:
            continue
        for f in sorted(p["features"]):
            if f not in listed.split() and not is_hook(p["name"], f):
                fails.append("%s: feature \"%s\" of a verifier crate is neither a hook nor in "
                             "VERIFIER_FEATURES (check-test-hooks-off.py): review it, then list "
                             "it there or in HOOKS" % (p["name"], f))
    # Build scripts of hooked packages set no cfg (`cargo::rustc-cfg=feature=...` turns a hook
    # on without the feature; the built check reads what they actually print).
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
            if re.search(r"rustc-cfg", src, re.IGNORECASE):
                fails.append("%s: build script %s prints a rustc-cfg" % (p["name"], t["src_path"]))
    return fails


def configs(root):
    """Every cargo config a build here reads, parsed (only the root's may exist in the tree),
    and this process's environment."""
    fails = []
    for path, where in cargo_configs(root):
        if where == "below the workspace root":
            fails.append("%s: a cargo config below the workspace root (it applies to builds run "
                         "from there); keep cargo configuration in the root's" % path)
        if tomllib is None:
            fails.append("%s: cannot parse cargo configs (Python 3.11+ for tomllib)" % path)
            continue
        try:
            with open(path, "rb") as fh:
                cfg = tomllib.load(fh)
        except (OSError, ValueError) as e:
            fails.append("%s (%s): not readable as TOML: %s" % (path, where, e))
            continue
        fails.extend(config_failures(path, cfg, where))
    fails.extend(env_failures())
    return fails


def package_name(pid):
    """The name in a cargo package ID: `<source>#<name>@<version>`, `<source>#<version>` (the
    name is the source's last path segment) or the older `<name> <version> (<source>)`."""
    if not pid.startswith(("path+", "registry+", "sparse+", "git+")):
        return pid.split(" ")[0]
    url, _, frag = pid.partition("#")
    if "@" in frag:
        return frag.split("@")[0]
    return url.split("?")[0].rstrip("/").rsplit("/", 1)[-1]


def built(lines, hooks, words):
    """Failures in `cargo check --message-format=json` output: a build script that printed a
    feature cfg (any package) or any cfg (a hooked package), or a compiler error (such as the
    mirror's `TEST_HOOKS` assertions)."""
    fails = []
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        reason = msg.get("reason")
        pkg = package_name(msg.get("package_id", ""))
        if reason == "build-script-executed":
            for c in msg.get("cfgs", []):
                if c.replace(" ", "").startswith("feature=") or pkg in hooks or any(
                        t in words for t in tokens(pkg)):
                    fails.append("%s: its build script printed cfg %s" % (pkg, c))
        elif reason == "compiler-message":
            m = msg.get("message", {})
            if m.get("level") == "error":
                text = m.get("rendered") or m.get("message", "")
                text = " ".join(t.strip() for t in text.splitlines() if t.strip())
                fails.append("%s: %s" % (pkg, text[:400]))
    return fails


def main():
    mode = sys.argv[1]
    if mode == "configs":
        for line in configs(os.path.abspath(sys.argv[2])):
            print(line)
        return
    hooks = parse_hooks(sys.argv[2])
    words = set(sys.argv[3].split("|"))
    if mode == "built":
        out = built(sys.stdin, hooks, words)
    else:
        m = json.load(sys.stdin)
        repo_members = sys.argv[4] if len(sys.argv) > 4 else ""
        if mode == "list":
            member_ids = set(m["workspace_members"])
            allowed = set(filter(None, repo_members.split("\n")))
            local_pkgs = [p for p in m["packages"] if p["id"] in member_ids or (
                p["source"] is None and p["manifest_path"] not in allowed)]
            res = {k: set(v) for k, v in hooks.items()}
            for p in local_pkgs:
                for f in p["features"]:
                    if any(t in words for t in tokens(f)):
                        res.setdefault(p["name"], set()).add(f)
            out = [pkg + ":" + "|".join(sorted(res[pkg])) for pkg in sorted(res)]
        elif mode == "static":
            out = static(m, hooks, words, repo_members)
        else:
            sys.exit("unknown mode %s" % mode)
    for line in out:
        print(line)


if __name__ == "__main__":
    main()
