#!/usr/bin/env python3
"""Check the archived AA call and fingerprint an installed provider without importing it."""

import argparse
from hashlib import file_digest
from importlib.metadata import distribution
from importlib.util import find_spec
import json
from pathlib import Path
import re
import subprocess
import sys


AA = Path(__file__).resolve().parent.parent / "AA"
VERSION = "1.1.1+dtk2610.torch2130.2611211621.g70d2b2"
PYTHON_FILE = "buffer.py"
NATIVE_FILE = "deep_ep_cpp.cpython-312-x86_64-linux-gnu.so"
PYTHON_SHA = "7aba0a04d7fe4960b6a952c5a8db880cbbb369ad9d6297e571bffe856fa57124"
NATIVE_SHA = "693f08640ee9c09c4e80bebe7849f753ea1ac0f4fa41638388d14b2acef7608a"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fingerprint(package):
    files = {name: digest(package / name) for name in (PYTHON_FILE, NATIVE_FILE)}
    for name, expected in ((PYTHON_FILE, PYTHON_SHA), (NATIVE_FILE, NATIVE_SHA)):
        if files[name] != expected:
            raise ValueError(f"{name} SHA-256 {files[name]} != archived {expected}")
    return files


def installed_package():
    """Resolve the actual import path and pin the two files to the archived wheel."""
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        raise ValueError("archived native extension requires CPython 3.12")
    wheel = distribution("deep_ep")
    if wheel.version != VERSION:
        raise ValueError(f"DeepEP version {wheel.version} != archived {VERSION}")
    package = Path(wheel.locate_file("deep_ep")).resolve(strict=True)
    spec = find_spec("deep_ep")
    if spec is None or not spec.origin or Path(spec.origin).resolve() != package / "__init__.py":
        raise ValueError("the DeepEP import path differs from the installed wheel")
    files = fingerprint(package)
    return package, files


def archived_replay():
    # Keep the frozen fixture in a child with bytecode writes disabled.
    text = subprocess.check_output([sys.executable, "-B", str(AA / "check_g70d2b2.py")], text=True)
    replay = json.loads(text)
    if (replay["target_version"], replay["archived_native_sha256"]) != (VERSION, NATIVE_SHA):
        raise ValueError("the frozen AA replay identifies a different target")
    return replay


def check_loaded_provider(package, deep_ep):
    """Check import provenance and the binding before constructing a native Buffer."""
    wrapper = deep_ep.Buffer
    for filename, expected in (
        (wrapper.combine.__code__.co_filename, PYTHON_FILE),
        (wrapper.combine_gather.__code__.co_filename, PYTHON_FILE),
        (wrapper.dispatch.__code__.co_filename, PYTHON_FILE),
        (deep_ep.deep_ep_cpp.__file__, NATIVE_FILE),
    ):
        if Path(filename).resolve() != (package / expected).resolve():
            raise ValueError(f"loaded provider path differs for {expected}")
    signature = deep_ep.deep_ep_cpp.Buffer.intranode_combine.__doc__ or ""
    if (re.findall(r"arg(\d+):", signature) != [str(i) for i in range(17)]
            or any(f"arg{i}: torch.Tensor | None" not in signature for i in range(12, 17))):
        raise ValueError("loaded intranode_combine lacks the archived five-option ABI")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", action="store_true", help="replay frozen Python with a stub")
    mode.add_argument("--installed", action="store_true", help="fingerprint the resolved wheel")
    args = parser.parse_args()
    report = {"target_version": VERSION, "native_execution": False, "ep8_parity": False}
    try:
        if args.archive:
            report["archive_replay"] = archived_replay()
        else:
            package, files = installed_package()
            report.update(package=str(package), target_files=files)
    except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as error:
        report["error"] = str(error)
    print(json.dumps(report, indent=2))
    return int("error" in report)


if __name__ == "__main__":
    sys.exit(main())
