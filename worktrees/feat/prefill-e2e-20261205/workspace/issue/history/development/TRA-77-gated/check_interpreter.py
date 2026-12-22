"""Run the unchanged P Triton gather from the gated source in CPU interpreter mode."""
import ast
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'P'))
import verify_p


def kernel_source(path):
    source = path.read_text()
    node, = (entry for entry in ast.parse(source).body
             if getattr(entry, 'name', '') == verify_p.KERNEL)
    return '\n'.join(source.splitlines()[node.decorator_list[0].lineno - 1:node.end_lineno])


historical = verify_p.SOURCE
verify_p.SOURCE = HERE / f'{verify_p.NAME}.candidate.py'
assert kernel_source(verify_p.SOURCE) == kernel_source(historical)
workspace_name = 'hcu_vllm_das.fp4_workspace'
spec = importlib.util.spec_from_file_location(workspace_name, historical.with_name('fp4_workspace.py'))
workspace = importlib.util.module_from_spec(spec)
sys.modules[workspace_name] = workspace
spec.loader.exec_module(workspace)
original_inputs = verify_p.inputs


def inputs(lengths, *args, **kwargs):
    cache, flat, chunk = original_inputs(lengths, *args, **kwargs)
    chunk.max_seqlen_k = max(lengths)
    return cache, flat, chunk


verify_p.inputs = inputs
verify_p.torch.set_num_threads(1)
verify_p.interpreter()
