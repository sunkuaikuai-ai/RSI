#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Validate and run the no-weight L1.5 Dense/MLA/MoE/Quant/Mamba matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from typing import Any, Mapping

try:
    from tools.l15_runtime import audit_source, check_outcomes, preflight, test_env, write_json
except ModuleNotFoundError:
    from l15_runtime import audit_source, check_outcomes, preflight, test_env, write_json

SCHEMA_VERSION = 1
FAMILIES = {"dense", "mla", "moe", "quantization", "mamba"}
KINDS = {"upstream-pytest", "adapter-pytest", "adapter-script"}


class MatrixError(ValueError):
    pass


def _safe_path(value: object, prefix: str, where: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise MatrixError(f"{where}: non-empty POSIX path required")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not value.startswith(prefix):
        raise MatrixError(f"{where}: unsafe path {value!r}")
    return value


def validate(document: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    try:
        if document.get("schema_version") != SCHEMA_VERSION:
            raise MatrixError(f"schema_version must be {SCHEMA_VERSION}")
        if document.get("layer") != "L1.5-family-matrix":
            raise MatrixError("layer must be 'L1.5-family-matrix'")
        if not isinstance(document.get("manifest_id"), str) or not document["manifest_id"]:
            raise MatrixError("manifest_id: non-empty string required")
        _safe_path(document.get("upstream_manifest"), "tests/manifests/", "upstream_manifest")
        defaults = document.get("defaults")
        if (
            not isinstance(defaults, dict)
            or type(defaults.get("device_count")) is not int
            or defaults["device_count"] != 1
        ):
            raise MatrixError("defaults.device_count must be exactly 1")
        timeout = defaults.get("timeout")
        if type(timeout) is not int or timeout <= 0:
            raise MatrixError("defaults.timeout: positive integer required")
        for key in ("needs_server", "needs_model_weights", "external_network"):
            if defaults.get(key) is not False:
                raise MatrixError(f"defaults.{key} must be false")
        families = document.get("families")
        if not isinstance(families, list):
            raise MatrixError("families: list required")
        for fi, family in enumerate(families):
            if not isinstance(family, dict):
                raise MatrixError(f"families[{fi}]: object required")
            if not isinstance(family.get("id"), str):
                raise MatrixError(f"families[{fi}].id: string required")
        if len(families) != len(FAMILIES) or {f["id"] for f in families} != FAMILIES:
            raise MatrixError("families must contain exactly dense, mla, moe, quantization, mamba")
        case_ids: set[str] = set()
        selections: list[tuple[str, str]] = []
        for fi, family in enumerate(families):
            where = f"families[{fi}]"
            cases = family.get("cases")
            if not isinstance(family.get("intent"), str) or not family["intent"]:
                raise MatrixError(f"{where}.intent: non-empty string required")
            if not isinstance(cases, list) or not cases:
                raise MatrixError(f"{where}.cases: non-empty list required")
            for ci, case in enumerate(cases):
                cwhere = f"{where}.cases[{ci}]"
                if not isinstance(case, dict):
                    raise MatrixError(f"{cwhere}: object required")
                case_id = case.get("id")
                if not isinstance(case_id, str) or not case_id or case_id in case_ids:
                    raise MatrixError(f"{cwhere}.id: unique non-empty string required")
                case_ids.add(case_id)
                if case.get("coverage", "gpu-contract") not in {"gpu-contract", "cpu-contract"}:
                    raise MatrixError(f"{cwhere}.coverage: unsupported evidence kind")
                kind = case.get("kind")
                if kind not in KINDS:
                    raise MatrixError(f"{cwhere}.kind: unsupported {kind!r}")
                if kind == "upstream-pytest":
                    nodeid = _safe_path(case.get("nodeid", ""), "test/", f"{cwhere}.nodeid")
                    if "::" not in nodeid:
                        raise MatrixError(f"{cwhere}.nodeid: exact nodeid required")
                elif kind == "adapter-pytest":
                    nodeid = _safe_path(case.get("nodeid", ""), "tests/", f"{cwhere}.nodeid")
                    if "::" not in nodeid:
                        raise MatrixError(f"{cwhere}.nodeid: exact nodeid required")
                else:
                    _safe_path(case.get("path", ""), "tests/", f"{cwhere}.path")
                if kind in {"upstream-pytest", "adapter-pytest"}:
                    for previous_kind, previous in selections:
                        if previous_kind == kind and (
                            nodeid == previous or nodeid.startswith(previous + "[")
                            or previous.startswith(nodeid + "[")
                        ):
                            raise MatrixError(f"{cwhere}.nodeid: overlapping selection {nodeid!r}")
                    selections.append((kind, nodeid))
    except MatrixError as exc:
        errors.append(str(exc))
    return errors


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise MatrixError("manifest root must be an object")
    errors = validate(value)
    if errors:
        raise MatrixError("; ".join(errors))
    return value


def _contained(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise MatrixError(f"path escapes root: {relative}") from exc
    if not target.is_file():
        raise MatrixError(f"missing test path: {relative}")
    return target


def _env(up_tree: Path, adapter_root: Path) -> dict[str, str]:
    return test_env(up_tree, adapter_root)


def _binding_manifest(adapter_root: Path, relative: Any) -> Path:
    """Resolve the upstream binding manifest inside the adapter checkout.

    Each SGLang release tree has its own binding manifest under
    tests/manifests/ (the same directory validate() confines the matrix's
    upstream_manifest to); a path outside it is refused so a run can never be
    bound by a file the repository does not carry.
    """
    binding = _contained(adapter_root, relative)
    try:
        binding.relative_to((adapter_root / "tests" / "manifests").resolve())
    except ValueError as exc:
        raise MatrixError(f"upstream_manifest: binding manifests live under tests/manifests/: {relative}") from exc
    return binding


def run(document: Mapping[str, Any], up_tree: Path, adapter_root: Path, selected: set[str], out: Path,
        binding_manifest: Any = None) -> bool:
    if not selected or selected - FAMILIES:
        raise MatrixError("select at least one valid family")
    # The matrix's own upstream_manifest binds its default tree; another release
    # tree selects its binding explicitly instead of editing the shared cases.
    binding = _binding_manifest(
        adapter_root, document["upstream_manifest"] if binding_manifest is None else binding_manifest)
    runtime = preflight(up_tree, adapter_root, binding)
    env = _env(up_tree, adapter_root)
    timeout = int(document["defaults"]["timeout"])
    results: list[dict[str, Any]] = []
    all_passed = True
    for family in document["families"]:
        if family["id"] not in selected:
            continue
        for case in family["cases"]:
            kind = case["kind"]
            report_path = out.parent / (out.stem + "-cases") / (case["id"] + ".json")
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.unlink(missing_ok=True)
            if kind == "upstream-pytest":
                nodeid = case["nodeid"]
                _contained(up_tree, nodeid.split("::", 1)[0])
                argv = [sys.executable, "-m", "tools.l15_pytest_entry", "-q", "--tb=line", nodeid]
                cwd = up_tree
            elif kind == "adapter-pytest":
                nodeid = case["nodeid"]
                _contained(adapter_root, nodeid.split("::", 1)[0])
                argv = [sys.executable, "-m", "tools.l15_pytest_entry", "-q", "--tb=line", nodeid]
                cwd = adapter_root
            else:
                raise MatrixError("strict matrix requires pytest outcomes; convert adapter-script cases")
            argv.extend(["-p", "tools.l15_pytest_report"])
            case_env = dict(env, L15_PYTEST_REPORT=str(report_path))
            try:
                completed = subprocess.run(argv, cwd=cwd, env=case_env, capture_output=True, text=True, timeout=timeout, check=False)
                returncode, timed_out = completed.returncode, False
                stdout, stderr = completed.stdout, completed.stderr
            except subprocess.TimeoutExpired as exc:
                returncode, timed_out = 124, True
                stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            try:
                outcomes = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                outcomes = {}
            passed = returncode == 0 and not timed_out and check_outcomes(outcomes, nodeid)
            all_passed = all_passed and passed
            results.append({"family": family["id"], "case_id": case["id"], "kind": kind, "argv": argv, "returncode": returncode, "timed_out": timed_out, "passed": passed, "stdout": stdout, "stderr": stderr, "outcomes": outcomes, "coverage": case.get("coverage", "gpu-contract")})
            print(f"L1.5 matrix: {family['id']}/{case['id']} {'PASS' if passed else 'FAIL'}")
    integrity = audit_source(up_tree, runtime["upstream"]["commit"])
    all_passed = all_passed and integrity["passed"]
    artifact = {"schema_version": 1, "artifact": "l15-family-matrix-run", "manifest_id": document["manifest_id"],
                "upstream_manifest": binding.relative_to(adapter_root.resolve()).as_posix(),
                "runtime": runtime, "families": sorted(selected), "passed": all_passed, "results": results, "source_integrity_after": integrity}
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(artifact, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, out)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return all_passed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("validate", "run"))
    parser.add_argument("--manifest", type=Path, default=Path("tests/manifests/l15_family_matrix_v1.json"))
    parser.add_argument("--up-tree", type=Path)
    parser.add_argument("--upstream-manifest", type=Path,
                        help="binding manifest for --up-tree when it is not the matrix's default SGLang release")
    parser.add_argument("--adapter-root", type=Path, default=Path.cwd())
    parser.add_argument("--families", default=",".join(sorted(FAMILIES)))
    parser.add_argument("--out", type=Path, default=Path("results/l15-family-matrix/run.json"))
    args = parser.parse_args()
    try:
        document = load(args.manifest.resolve())
        if args.command == "validate":
            count = sum(len(f["cases"]) for f in document["families"])
            print(f"L1.5 family matrix OK: {len(document['families'])} families, {count} cases")
            return 0
        if args.up_tree is None:
            raise MatrixError("run requires --up-tree")
        selected = {item for item in args.families.split(",") if item}
        unknown = selected - FAMILIES
        if unknown:
            raise MatrixError(f"unknown families: {sorted(unknown)}")
        return 0 if run(document, args.up_tree.resolve(), args.adapter_root.resolve(), selected, args.out.resolve(),
                         args.upstream_manifest) else 1
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        if args.command == "run":
            write_json(args.out.resolve(), {
                "schema_version": 1, "artifact": "l15-family-matrix-run",
                "passed": False, "error": str(exc), "results": [],
                "source_integrity": getattr(exc, "report", None),
            })
        print(f"L1.5 family matrix ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
