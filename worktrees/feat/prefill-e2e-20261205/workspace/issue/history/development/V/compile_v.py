"""Compile the exact RSI kernel to gfx938 HSACO with GPUs hidden."""
import ast
import hashlib
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
WORKSPACE = 'hcu_vllm_das.dsv41.prefill_workspace'
KERNEL = '_combine_topk_swa_full_width'

for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'):
    os.environ[key] = ''
os.environ['TRITON_INTERPRET'] = '0'
os.environ.setdefault('TRITON_CACHE_DIR', str(HERE / 'triton-cache'))
sys.dont_write_bytecode = True

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

source = json.loads((HERE / 'rsi-plan.json').read_text())['modules'][WORKSPACE]['source']
node = next(n for n in ast.parse(source).body if getattr(n, 'name', None) == KERNEL)
kernel_source = '\n'.join(source.splitlines()[node.decorator_list[0].lineno - 1:node.end_lineno])
with TemporaryDirectory(prefix='compile-v-', dir=HERE) as tmp:
    file = Path(tmp) / 'kernel_v.py'
    file.write_text('import triton\nimport triton.language as tl\n\n' + kernel_source + '\n')
    spec = importlib.util.spec_from_file_location('kernel_v', file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    kernel = getattr(mod, KERNEL)
    signature = dict.fromkeys(kernel.arg_names[:6], '*i32')
    signature.update(num_tokens='i32', M='i32', N='i32', COMPRESS_RATIO='constexpr')
    target = GPUTarget('hip', 'gfx938', 64)
    builds = []
    for ratio, alignment in product((1, 2), product((False, True), repeat=3)):
        # The input row pitch is 512 int32 values and both outputs are fresh allocations.
        # Only starts, seq and gather pointer alignment can vary with chunk slicing.
        aligned = [0, 4, 5, *(i for i, flag in enumerate(alignment, start=1) if flag)]
        attrs = {(i,): [['tt.divisibility', 16]] for i in aligned}
        ast_source = ASTSource(kernel, signature=signature, constexprs={'COMPRESS_RATIO': ratio}, attrs=attrs)
        compiled = triton.compile(ast_source, target=target)
        hsaco = compiled.asm['hsaco']
        assert hsaco[:4] == b'\x7fELF'
        builds.append({'compress_ratio': ratio, 'aligned_metadata': alignment,
                       'hsaco_sha256': hashlib.sha256(hsaco).hexdigest(), 'bytes': len(hsaco),
                       'num_warps': compiled.metadata.num_warps, 'shared_bytes': compiled.metadata.shared})
print(json.dumps({'arch': target.arch, 'triton': triton.__version__,
                  'selector_source_sha256': hashlib.sha256(kernel_source.encode()).hexdigest(),
                  'module_source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                  'metadata_alignment_order': ['starts', 'seq', 'gather'], 'builds': builds}, indent=2))
