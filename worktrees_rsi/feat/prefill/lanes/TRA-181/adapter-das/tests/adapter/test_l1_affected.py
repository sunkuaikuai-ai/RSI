# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""tools/l1_affected.py: how the PR GPU lane narrows its kernels segment."""

import pytest

from tools import l1_affected

TREE = {
    "sitecustomize.py": "from hcu_adapter.infra import bootstrap\n",
    "hcu_adapter/__init__.py": "",
    "hcu_adapter/infra/__init__.py": "",
    "hcu_adapter/infra/bootstrap.py": "import logging\n",
    "hcu_adapter/infra/hcu_env.py": "import os\n",
    "hcu_adapter/kernels/__init__.py": "from . import foo\n",
    "hcu_adapter/kernels/foo.py": "from hcu_adapter.infra import hcu_env\n\n\ndef f(): pass\n",
    # bar reaches foo lazily (inside a function) and through a relative import
    "hcu_adapter/kernels/bar.py": "def g():\n    from .foo import f\n    return f\n",
    "hcu_adapter/kernels/native.cuh": "__global__ void k() {}\n",
    "sgl_kernel/x.py": "from hcu_adapter.kernels import bar\n",
    "csrc/gemm/x.cu": "int main() {}\n",
    "tests/kernels/__init__.py": "",
    "tests/kernels/test_foo.py": "import hcu_adapter.kernels.foo\n",
    "tests/kernels/test_bar.py": "import sgl_kernel.x\n",
    "tests/kernels/test_patch.py": "from unittest import mock\n\n\ndef test_p():\n    with mock.patch('hcu_adapter.kernels.foo.f'):\n        pass\n",
    "tests/kernels/test_env.py": "from hcu_adapter.infra import hcu_env\n",
    "tests/kernels/helper.py": "import hcu_adapter.kernels.foo\n",
    "tests/kernels/test_helper.py": "import helper\n",
    "tests/kernels/test_plain.py": "def test_plain(): pass\n",
    "tests/adapter/conftest.py": "",
    "tests/adapter/test_adapter.py": "import hcu_adapter.kernels.bar\n",
}


@pytest.fixture
def tree(tmp_path):
    for path, source in TREE.items():
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(source, encoding="utf-8")
    return tmp_path


def _select(tree, changed):
    sources = l1_affected.python_sources(tree)
    return l1_affected.select(sources, changed, set(sources))


def test_a_changed_module_runs_the_tests_that_reach_it(tree):
    verdict, _, tests = _select(tree, ["hcu_adapter/kernels/foo.py"])
    assert verdict == "affected"
    # test_foo imports it; test_patch patches into it; test_bar reaches it through
    # sgl_kernel.x -> bar -> (lazy, relative) foo; test_adapter through bar; test_helper
    # through its sibling helper.
    assert tests == ["tests/adapter/test_adapter.py", "tests/kernels/test_bar.py",
                     "tests/kernels/test_foo.py", "tests/kernels/test_helper.py",
                     "tests/kernels/test_patch.py"]


def test_a_changed_helper_runs_its_importers_only(tree):
    verdict, _, tests = _select(tree, ["tests/kernels/helper.py"])
    assert (verdict, tests) == ("affected", ["tests/kernels/test_helper.py"])


def test_a_changed_test_file_runs_even_without_imports(tree):
    verdict, _, tests = _select(tree, ["tests/kernels/test_plain.py"])
    assert (verdict, tests) == ("affected", ["tests/kernels/test_plain.py"])


@pytest.mark.parametrize("path", [
    "sitecustomize.py",
    "hcu_adapter/__init__.py",
    "hcu_adapter/infra/bootstrap.py",   # imported at interpreter start
    "hcu_adapter/kernels/__init__.py",
    "hcu_adapter/kernels/native.cuh",   # JIT source: not an import graph node
    "csrc/gemm/x.cu",
    "ci/l1_gpu_gate.sh",
    "tools/gen_tier_matrix.py",
    "packaging/hcu-adapter/pyproject.toml",
    ".github/workflows/pr-hcu-test.yml",
    "tests/adapter/conftest.py",
    "tests/manifests/l15_v0522.json",
    "hcu_adapter.example.yaml",         # unknown top-level file
])
def test_everything_the_graph_cannot_see_is_full(tree, path):
    verdict, why, tests = _select(tree, [path])
    assert (verdict, tests) == ("full", [])
    assert path in why


def test_a_full_path_wins_over_a_narrow_one(tree):
    verdict, _, tests = _select(tree, ["tests/kernels/test_plain.py", "csrc/gemm/x.cu"])
    assert (verdict, tests) == ("full", [])


def test_documentation_selects_nothing_and_nothing_is_full(tree):
    verdict, why, tests = _select(tree, ["docs/ci.md", "README.md"])
    assert (verdict, tests) == ("full", [])
    assert why == "no test file reaches the change"


def test_other_segments_do_not_count(tree):
    # tests/test_ops_cpu.py is the cpu segment, tests/vendor the vendor segment: both run
    # whatever the kernels segment selects.
    verdict, _, _ = _select(tree, ["tests/test_ops_cpu.py", "tests/vendor/test_flash_attn.py"])
    assert verdict == "full"


def test_a_deleted_test_is_not_selected(tree):
    verdict, _, tests = _select(tree, ["tests/kernels/test_plain.py", "tests/kernels/test_gone.py"])
    assert tests == ["tests/kernels/test_plain.py"]


def test_startup_modules_are_the_module_scope_imports_only(tree):
    graph = l1_affected.import_graph(l1_affected.python_sources(tree), top_level=True)
    assert l1_affected.startup_modules(graph) == {
        "sitecustomize.py", "hcu_adapter/__init__.py", "hcu_adapter/infra/__init__.py",
        "hcu_adapter/infra/bootstrap.py"}


def test_relative_and_lazy_imports_resolve(tree):
    names = l1_affected.imported_names(TREE["hcu_adapter/kernels/bar.py"], "hcu_adapter/kernels/bar.py")
    assert "hcu_adapter.kernels.foo" in names and "hcu_adapter.kernels.foo.f" in names
    assert l1_affected.imported_names(TREE["hcu_adapter/kernels/bar.py"], "hcu_adapter/kernels/bar.py",
                                      top_level=True) == []


def test_the_pr_lane_passes_its_selection_to_the_gate():
    workflow = (l1_affected.ROOT / ".github" / "workflows" / "pr-hcu-test.yml").read_text(encoding="utf-8")
    gate = (l1_affected.ROOT / "ci" / "l1_gpu_gate.sh").read_text(encoding="utf-8")
    assert "python3 -m tools.l1_affected select" in workflow
    assert "L1_AFFECTED_FILE: ${{ runner.temp }}/l1_affected.txt" in workflow
    assert 'KERNELS_TARGETS=(tests/kernels tests/adapter)' in gate
    assert '"${L1_AFFECTED_FILE:-}"' in gate
