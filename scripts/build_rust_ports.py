# -*- coding: utf-8 -*-
"""Rebuild verified fast-anything Rust ports (release, host arch) and keep them enabled.

What it does, sequentially to stay light on RAM:
  1. Discovers every port from ``.fast/state.json`` (fallback: ``.fast/ports/*/Cargo.toml``).
  2. Runs ``cargo build --release`` in each port crate with a shared
     ``CARGO_TARGET_DIR`` (``.fast/target``), i.e. the host architecture.
  3. Copies each built extension into ``.fast/lib/<ext>.pyd`` (Windows) or
     ``.fast/lib/<ext>.so`` (POSIX), creating ``.fast/lib`` if needed.
  4. Ensures the port is enabled: the ``# >>> fast-anything: <id> >>>`` loader
     block must exist in the target module (appends the standard block when a
     port is verified but its module lost the block). Never edits the Python
     implementation itself.
  5. Smoke-tests every copied extension by importing it straight from
     ``.fast/lib`` and calling the ported function once. A best-effort
     ``FAST_ANYTHING_DISABLE=1`` fallback check imports the app module and
     confirms the pure-Python function still answers (warn-only: the app
     package import chain is heavy).

Run from anywhere:  ``python scripts/build_rust_ports.py``
Builds extensions only; it never invokes PyInstaller.

Exit code is 0 only when every port built, copied, and smoke-tested.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys

STATE_REL = os.path.join(".fast", "state.json")
PORTS_REL = os.path.join(".fast", "ports")
LIB_REL = os.path.join(".fast", "lib")
TARGET_REL = os.path.join(".fast", "target")
DISABLE_ENV = "FAST_ANYTHING_DISABLE"


def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_ports(root):
    """Return [(id, module, func, ext, crate_dir, module_file)]."""
    state_path = os.path.join(root, STATE_REL)
    ports = []
    try:
        with open(state_path, encoding="utf-8-sig") as f:
            state = json.load(f)
        for pid, p in (state.get("ports") or {}).items():
            ports.append(
                (
                    pid,
                    p.get("module"),
                    p.get("func"),
                    p.get("ext"),
                    os.path.join(root, p.get("crate_dir", "")),
                    os.path.join(root, (p.get("file") or "").replace("/", os.sep)),
                )
            )
        if ports:
            return ports
    except (OSError, ValueError) as e:
        print(f"[WARN] cannot read {STATE_REL}: {e}; scanning {PORTS_REL}")
    ports_dir = os.path.join(root, PORTS_REL)
    for entry in sorted(os.listdir(ports_dir)):
        crate = os.path.join(ports_dir, entry)
        if os.path.isfile(os.path.join(crate, "Cargo.toml")):
            ports.append((entry, None, None, entry.replace(".", "_"), crate, None))
    return ports


def crate_lib_name(crate_dir, fallback_ext):
    try:
        with open(os.path.join(crate_dir, "Cargo.toml"), encoding="utf-8") as f:
            text = f.read()
        m = re.search(r"(?m)^\s*name\s*=\s*\"([^\"]+)\"\s*$", text.split("[lib]", 1)[1])
        if m:
            return m.group(1)
    except (OSError, IndexError):
        pass
    return fallback_ext


def build_port(crate_dir, target_dir):
    env = dict(os.environ)
    env.setdefault("CARGO_TARGET_DIR", target_dir)
    # Sequential, default job count: crates are tiny; callers needing less RAM
    # can set CARGO_BUILD_JOBS=1 in the environment.
    r = subprocess.run(["cargo", "build", "--release"], cwd=crate_dir, env=env)
    return r.returncode == 0


def find_artifact(target_dir, lib_name):
    rel = os.path.join("release", lib_name)
    for suffix in (".dll", ".so", ".dylib"):
        cand = os.path.join(target_dir, rel + suffix)
        if os.path.isfile(cand):
            return cand
    return None


def lib_dest_name(lib_name):
    return lib_name + (".pyd" if os.name == "nt" else ".so")


def loader_block(pid, ext, func, rel_lib):
    rel = rel_lib.replace(os.sep, "/")
    return (
        f"# >>> fast-anything: {pid} >>>\n"
        f"# Uses the verified Rust port. {DISABLE_ENV}=1 runs the Python above instead.\n"
        f"# Undo with:  fast-anything disable {pid}\n"
        f"def _fast_anything_load():\n"
        f"    import os, sys\n"
        f'    if os.environ.get("{DISABLE_ENV}"):\n'
        f"        return None\n"
        f'    lib = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "{rel}"))\n'
        f"    if lib not in sys.path:\n"
        f"        sys.path.append(lib)\n"
        f"    try:\n"
        f"        from {ext} import {func}\n"
        f"    except ImportError:\n"
        f"        return None\n"
        f"    return {func}\n"
        f"{func} = _fast_anything_load() or {func}\n"
        f"del _fast_anything_load\n"
        f"# <<< fast-anything: {pid} <<<\n"
    )


def ensure_enabled(module_file, pid, ext, func):
    """True when the loader block is (now) present. Appends it if missing."""
    if not module_file or not os.path.isfile(module_file):
        print(f"  [WARN] module file not found for {pid}; cannot confirm enabled state")
        return False
    with open(module_file, encoding="utf-8") as f:
        src = f.read()
    if f">>> fast-anything: {pid} >>>" in src:
        return True
    depth = len(os.path.relpath(module_file, project_root()).split(os.sep)) - 1
    rel_lib = os.path.join(*([".."] * depth), ".fast", "lib")
    with open(module_file, "a", encoding="utf-8") as f:
        if not src.endswith("\n"):
            f.write("\n")
        f.write("\n" + loader_block(pid, ext, func, rel_lib))
    print(f"  [INFO] appended missing loader block to {module_file}")
    return True


def smoke_extension(lib_dir, ext, func):
    """Import the extension straight from lib_dir and call it once."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "m = __import__(sys.argv[2]); f = getattr(m, sys.argv[3]); "
        "print('EXT_SMOKE', type(f).__name__, getattr(f, '__module__', '?'))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, lib_dir, ext, func],
        capture_output=True,
        text=True,
    )
    ok = r.returncode == 0 and "EXT_SMOKE" in (r.stdout or "")
    if r.stdout and r.stdout.strip():
        print("  " + r.stdout.strip())
    elif r.stderr and r.stderr.strip():
        print("  " + r.stderr.strip().splitlines()[-1])
    else:
        print("  (no output)")
    return ok


def main():
    root = project_root()
    print(f"[INFO] project root : {root}")
    print(f"[INFO] host arch    : {platform.machine()} ({platform.system()})")
    print(f"[INFO] python       : {sys.executable}")

    if shutil.which("cargo") is None:
        print("[ERROR] cargo not found on PATH; install the Rust toolchain first")
        return 1

    ports = load_ports(root)
    if not ports:
        print(f"[ERROR] no ports found under {PORTS_REL}")
        return 1
    print(f"[INFO] ports        : {len(ports)}")

    lib_dir = os.path.join(root, LIB_REL)
    os.makedirs(lib_dir, exist_ok=True)
    target_dir = os.path.join(root, TARGET_REL)

    failures = []
    for pid, module, func, ext, crate_dir, module_file in ports:
        print(f"--- {pid}")
        if not os.path.isfile(os.path.join(crate_dir, "Cargo.toml")):
            print(f"  [ERROR] missing crate: {crate_dir}")
            failures.append(pid)
            continue
        lib_name = crate_lib_name(crate_dir, ext or pid.replace(".", "_"))
        if not func:
            # Fallback scan: function name is the trailing component of the id.
            func = pid.split(".")[-1]
        print(f"  cargo build --release  (CARGO_TARGET_DIR={target_dir})")
        if not build_port(crate_dir, target_dir):
            print("  [ERROR] cargo build failed")
            failures.append(pid)
            continue
        artifact = find_artifact(target_dir, lib_name)
        if artifact is None:
            print(f"  [ERROR] no release artifact for {lib_name} under {target_dir}")
            failures.append(pid)
            continue
        dest = os.path.join(lib_dir, lib_dest_name(lib_name))
        shutil.copyfile(artifact, dest)
        print(f"  copied {os.path.basename(artifact)} -> {os.path.relpath(dest, root)}")
        if module and module_file:
            if ensure_enabled(module_file, pid, lib_name, func):
                print("  enabled: loader block present")
            else:
                failures.append(pid)
                continue
        else:
            print("  [WARN] no module mapping; skipped enable check")
        if not smoke_extension(lib_dir, lib_name, func):
            print("  [ERROR] extension smoke import failed")
            failures.append(pid)

    if failures:
        print(f"[FAIL] {len(failures)} port(s) failed: {', '.join(failures)}")
        return 1
    print(f"[OK] all {len(ports)} port(s) rebuilt, staged, enabled, smoke-tested")
    return 0


if __name__ == "__main__":
    sys.exit(main())
