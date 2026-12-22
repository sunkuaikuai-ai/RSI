# SPDX-License-Identifier: Apache-2.0
"""Which ``tests/kernels`` and ``tests/adapter`` files a change can reach.

The PR GPU lane (``.github/workflows/pr-hcu-test.yml``) used to run the whole kernels segment for
every labelled MR: ~14 of its ~20-30 minutes, most of it on files the MR never touched. This tool
narrows that segment to the test files a change can reach. The nightly keeps the full inventory.

    python -m tools.l1_affected select --base origin/main [--head HEAD] [--out FILE] [--explain]

``select`` prints one verdict line. ``L1 affected: FULL -- <why>`` leaves ``--out`` alone, so
``ci/l1_gpu_gate.sh`` runs its default inventory. ``L1 affected: N test files -- <why>`` writes one
test path per line, which the gate reads through ``L1_AFFECTED_FILE``.

Reachability is static and over-selects on purpose:

* a changed test file runs;
* a changed python module under ``hcu_adapter/``, ``sgl_kernel/`` or next to the tests (a helper)
  runs every test whose imports reach it, directly or through other package modules -- import
  statements plus every ``hcu_adapter.*``/``sgl_kernel.*`` literal (``mock.patch`` targets,
  ``import_module`` strings);
* everything else outside documentation is FULL: ``sitecustomize.py`` and the modules it imports at
  interpreter start, package ``__init__`` files, native and JIT sources, build/packaging files,
  ``ci/`` and ``tools/`` (the gate itself), ``conftest.py``, manifests. Those change what every
  test executes and the import graph cannot see it -- the 2026-12-01 nightly red was a logging
  filter installed at interpreter start, caught only by the file that happened to log.

An empty selection is FULL as well: a lane that collects nothing must not report green.
"""
import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("hcu_adapter", "sgl_kernel")
LANES = ("tests/kernels", "tests/adapter")
# Other segments of the same gate run these whatever the kernels segment selects:
# tests/test_ops_cpu.py is the cpu segment, tests/vendor the vendor segment.
OTHER_SEGMENTS = ("tests/test_ops_cpu.py", "tests/vendor/", "tests/tools/")
# Changed here, every test executes differently; none of it is visible in the import graph.
FULL_PREFIXES = ("ci/", "tools/", "packaging/", ".github/", "csrc/", "include/", "docker/",
                 "tests/manifests/")
FULL_FILES = ("sitecustomize.py", "setup.py", "setup_hip.py", "pyproject.toml", "MANIFEST.in")
# Nothing under tests/ reads these.
IDLE_PREFIXES = ("docs/", "examples/", "skills/", "licenses/")
IDLE_SUFFIXES = (".md", ".rst")
DOTTED = re.compile(r"\b(?:hcu_adapter|sgl_kernel)(?:\.\w+)+")
TEST_FILE = re.compile(r"(^|/)test_\w+\.py$")


def _under(path, prefixes):
    return any(path == p or path.startswith(p) for p in prefixes)


def python_sources(root):
    """Every python file the graph reads: both packages, the lane directories and sitecustomize."""
    sources = {}
    bases = [root / p for p in PACKAGES + LANES] + [root / "sitecustomize.py"]
    for base in bases:
        files = [base] if base.is_file() else sorted(base.rglob("*.py"))
        for path in files:
            if "__pycache__" in path.parts:
                continue
            try:
                sources[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
    return sources


def _module_imports(body):
    """Import statements that run when the module is imported: module scope, including the bodies
    of top-level ``if``/``try``/``with``/``class`` blocks, excluding everything inside a function."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        else:
            nested = list(getattr(node, "body", [])) + list(getattr(node, "orelse", [])) \
                + list(getattr(node, "finalbody", []))
            nested += [stmt for handler in getattr(node, "handlers", []) for stmt in handler.body]
            yield from _module_imports(nested)


def imported_names(source, path, top_level=False):
    """Dotted names a file may load: import statements (absolute and relative) and every
    hcu_adapter.*/sgl_kernel.* literal in it. ``top_level`` keeps the module-scope imports
    only -- the ones that run when the file is imported, not inside a function body."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    names = set() if top_level else {m.group(0) for m in DOTTED.finditer(source)}
    directory = path.rsplit("/", 1)[0] if "/" in path else ""
    for node in (_module_imports(tree.body) if top_level else ast.walk(tree)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if not node.level:
                if node.module:
                    names.add(node.module)
                names.update(f"{node.module}.{alias.name}" for alias in node.names)
                continue
            base = directory
            for _ in range(node.level - 1):
                base = base.rsplit("/", 1)[0] if "/" in base else ""
            module = ".".join(part for part in (base.replace("/", "."), node.module) if part)
            if module:
                names.add(module)
            names.update(".".join(part for part in (module, alias.name) if part) for alias in node.names)
    return sorted(names)


def _resolve(name, roots, nodes):
    """Files a dotted name can denote: every prefix of it, as a module or a package, under each root."""
    parts = name.split(".")
    hits = set()
    for base in roots:
        for depth in range(1, len(parts) + 1):
            stem = "/".join(([base] if base else []) + parts[:depth])
            hits.update(c for c in (stem + ".py", stem + "/__init__.py") if c in nodes)
    return hits


def import_graph(sources, top_level=False):
    """path -> set of paths it imports, restricted to the graph's own files."""
    nodes = set(sources)
    graph = {}
    for path, source in sources.items():
        directory = path.rsplit("/", 1)[0] if "/" in path else ""
        edges = set()
        for name in imported_names(source, path, top_level):
            # Names resolve from the repository root (the gate puts it on sys.path) and from the
            # importing file's directory, where a test finds its sibling helpers.
            for hit in _resolve(name, ("", directory), nodes):
                if hit != path:
                    edges.add(hit)
        graph[path] = edges
    return graph


def reachable(graph, start, expand=lambda path: True):
    """Files ``start`` imports, directly or through other files; ``expand`` says which of them
    to look through."""
    seen, stack = set(), [start]
    while stack:
        for nxt in graph.get(stack.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                if expand(nxt):
                    stack.append(nxt)
    return seen


def startup_modules(graph):
    """Modules ``sitecustomize.py`` imports at interpreter start: every test process runs them
    whatever the test imports, so a change there is a change to every test."""
    return reachable(graph, "sitecustomize.py") | {"sitecustomize.py"}


def classify(path, startup):
    """'full', 'idle', 'module', 'test' or 'other' -- how a changed path acts on the kernels segment."""
    if _under(path, IDLE_PREFIXES) or path.endswith(IDLE_SUFFIXES):
        return "idle"
    if path in startup or path in FULL_FILES or _under(path, FULL_PREFIXES):
        return "full"
    if _under(path, PACKAGES):
        return "module" if path.endswith(".py") and not path.endswith("/__init__.py") else "full"
    if _under(path, ("tests/",)):
        if not _under(path, LANES):
            return "other" if _under(path, OTHER_SEGMENTS) else "full"
        if path.endswith("/conftest.py"):
            return "full"
        return "test" if TEST_FILE.search(path) else "module"
    return "full"


def select(sources, changed, exists):
    """(verdict, why, test files): verdict is 'full' or 'affected'; test files is sorted."""
    graph = import_graph(sources)
    startup = startup_modules(import_graph(sources, top_level=True))
    why, tests, modules = [], set(), set()
    for path in sorted(changed):
        kind = classify(path, startup)
        if kind == "full":
            why.append(path)
        elif kind == "test":
            if path in exists:
                tests.add(path)
        elif kind == "module" and path in sources:
            modules.add(path)
    if why:
        return "full", "changed: " + ", ".join(why[:5]) + (" ..." if len(why) > 5 else ""), []
    # A package __init__ imports most of the package: looked through, every module would reach
    # every test. Its own change is 'full' above; here it is only a stop sign.
    for path in graph:
        if _under(path, LANES) and TEST_FILE.search(path) and path in exists \
                and modules & reachable(graph, path, expand=lambda p: not p.endswith("/__init__.py")):
            tests.add(path)
    if not tests:
        return "full", "no test file reaches the change", []
    return "affected", f"{len(modules)} changed module(s) reached by {len(tests)} test file(s)", sorted(tests)


def changed_paths(root, base, head):
    """Files that differ between head and its merge base with base."""
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              encoding="utf-8", check=True).stdout
    merge_base = git("merge-base", base, head).strip()
    return merge_base, [p for p in git("diff", "--name-only", "--no-renames", merge_base, head).splitlines() if p]


def head_paths(root, head):
    out = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "--name-only", head, "--", *LANES],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return set(out.splitlines())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("select",))
    ap.add_argument("--base", required=True, help="branch or revision the change is measured against")
    ap.add_argument("--head", default="HEAD", help="revision carrying the change (default HEAD)")
    ap.add_argument("--out", help="write the test paths here (one per line) when the run is narrowed")
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this checkout)")
    ap.add_argument("--explain", action="store_true", help="print every changed path with its class")
    args = ap.parse_args(argv)
    merge_base, changed = changed_paths(args.root, args.base, args.head)
    sources = python_sources(args.root)
    verdict, why, tests = select(sources, changed, head_paths(args.root, args.head))
    if args.explain:
        startup = startup_modules(import_graph(sources, top_level=True))
        for path in changed:
            print(f"  {classify(path, startup):7} {path}")
    if verdict == "full":
        print(f"L1 affected: FULL -- {why} (base {merge_base[:12]})")
        if args.out:
            Path(args.out).unlink(missing_ok=True)
        return 0
    print(f"L1 affected: {len(tests)} test file(s) -- {why} (base {merge_base[:12]})")
    if args.out:
        Path(args.out).write_text("\n".join(tests) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
