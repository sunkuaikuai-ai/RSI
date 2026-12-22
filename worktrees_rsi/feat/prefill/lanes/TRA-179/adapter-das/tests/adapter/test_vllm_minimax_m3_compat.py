from types import SimpleNamespace as NS
import inspect
import pytest
from hcu_adapter.bridges import vllm_minimax_sparse as owner

class Kernel:
    def __init__(self):
        self.calls=[]
    def __getitem__(self,grid):
        def run(*args,**kwargs):
            self.calls.append((grid,args,kwargs))
            return 'result'
        return run

def test_one_stage_launch_retains_grid_operands_and_other_options(monkeypatch):
    monkeypatch.setattr(owner,'op_disabled',lambda _:False)
    raw=Kernel()
    proxy=owner.OneStageKernel(raw)
    assert proxy[(2,3)]('q','cache',num_warps=4)=='result'
    assert raw.calls==[((2,3),('q','cache'),dict(num_warps=4,num_stages=1))]

def test_unsupported_explicit_stage_never_launches(monkeypatch):
    monkeypatch.setattr(owner,'op_disabled',lambda _:False)
    raw=Kernel()
    with pytest.raises(ValueError):
        owner.OneStageKernel(raw)[(1,)](num_stages=3)
    assert not raw.calls

def test_kill_switch_refuses_launch(monkeypatch):
    monkeypatch.setattr(owner,'op_disabled',lambda _:True)
    raw=Kernel()
    with pytest.raises(RuntimeError,match='disabled'):
        owner.OneStageKernel(raw)[(1,)]()
    assert not raw.calls

def test_non_target_imports_are_untouched():
    assert owner.Finder().find_spec('unrelated.module') is None

def test_core_decode_body_is_bound_without_replacing_function():
    from vllm.models.minimax_m3.common.ops import sparse_attn as native
    original=native.minimax_m3_sparse_attn_decode
    owner.bind(native)
    assert native.minimax_m3_sparse_attn_decode is original
    assert isinstance(native._gqa_sparse_decode_kernel,owner.OneStageKernel)
    owner.bind(native)

def test_source_drift_is_rejected(monkeypatch):
    monkeypatch.setattr(owner.inspect,'getsource',lambda _: 'def changed(): pass')
    with pytest.raises(RuntimeError,match='source drift'):
        owner.bind(NS(_gqa_sparse_decode_kernel=Kernel(),minimax_m3_sparse_attn_decode=lambda:None))

def test_cache_export_delegates_exact_call_without_rewriting_vendor(monkeypatch):
    import sys
    from hcu_adapter import aiter as shim
    calls=[]
    writer=lambda *a,**kw: calls.append((a,kw)) or 'native'
    monkeypatch.setitem(sys.modules,'aiter.ops.cache',NS(reshape_and_cache=writer))
    export=shim._extra('aiter')['reshape_and_cache']
    assert export('k','v',slots='mapping')=='native'
    assert calls==[(('k','v'),{'slots':'mapping'})]


def test_source_fingerprint_python_schema_and_dump_independence(monkeypatch):
    import ast
    import copy
    from hcu_adapter.bridges import vllm_minimax_sparse as bridge
    node = ast.parse("def f(x):\n    return x + 1\n").body[0]
    baseline = bridge.source_fingerprint(node)
    old = copy.deepcopy(node)
    old._fields = tuple(f for f in old._fields if f != "type_params")
    new = copy.deepcopy(node)
    new._fields = (*old._fields, "type_params")
    new.type_params = []
    assert bridge.source_fingerprint(old) == baseline
    assert bridge.source_fingerprint(new) == baseline
    monkeypatch.setattr(ast, "dump", lambda *a, **k: "different Python dump")
    assert bridge.source_fingerprint(new) == baseline
    changed = ast.parse("def f(x):\n    return x + 2\n").body[0]
    assert bridge.source_fingerprint(changed) != baseline
    new.type_params = [ast.Name(id="T", ctx=ast.Load())]
    assert bridge.source_fingerprint(new) != baseline
