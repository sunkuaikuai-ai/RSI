"""Read installed Core and provider source without importing framework packages."""
import ast
import base64
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import sysconfig

sites = list({sysconfig.get_path('purelib'), sysconfig.get_path('platlib')})
dists = {dist.metadata['Name'].lower().replace('_', '-'): dist for dist in md.distributions(path=sites)}
files = {
    'vllm': ['vllm/models/deepseek_v41/amd/rocm.py',
             'vllm/models/deepseek_v41/attention.py',
             'vllm/models/deepseek_v41/amd/model.py',
             'vllm/models/deepseek_v41/common/ops/cache_utils.py',
             'vllm/v1/attention/ops/rocm_aiter_mla_sparse.py',
             'vllm/v1/attention/backends/mla/sparse_swa.py',
             'vllm/v1/worker/gpu/attn_utils.py'],
    'flash-mla': ['flash_mla/flash_mla_interface.py'],
    'torch': ['torch/include/ATen/native/cuda/CUDALoops.cuh'],
}
evidence = {'packages': {}, 'model': {}}
for name, paths in files.items():
    dist = dists.get(name)
    if dist is None:
        dist = next((dist for dist in dists.values() if any(
            entry.as_posix() == paths[0] for entry in dist.files or ())), None)
    info = {}
    if dist is not None:
        info = {'name': dist.metadata['Name'], 'version': dist.version, 'files': {}}
        record = {entry.as_posix(): entry for entry in dist.files or ()}
        for name_in_wheel in paths:
            path = dist.locate_file(name_in_wheel)
            data = path.read_bytes()
            entry = record.get(name_in_wheel)
            info['files'][name_in_wheel] = {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(),
                                           'record_hash': entry.hash.value if entry and entry.hash else None,
                                           'record_matches': bool(entry and entry.hash and entry.hash.value ==
                                               base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('='))}
            if name_in_wheel.endswith(('flash_mla_interface.py', 'CUDALoops.cuh')):
                info['files'][name_in_wheel]['source'] = data.decode()
            if name_in_wheel.endswith('rocm_aiter_mla_sparse.py'):
                source = data.decode()
                tree = ast.parse(source)
                node = next(n for n in tree.body if getattr(n, 'name', None) == 'rocm_sparse_attn_prefill')
                info['files'][name_in_wheel]['fallback_first_line'] = node.lineno
                info['files'][name_in_wheel]['fallback_source'] = ast.get_source_segment(source, node)
    evidence['packages'][name] = info
config = json.loads((Path('/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head') / 'config.json').read_text())
config = config.get('text_config', config)
for key in ('num_hidden_layers', 'num_attention_heads', 'head_dim', 'sliding_window', 'index_topk',
            'compress_ratios', 'kv_source_layer_ids', 'index_source_layer_ids'):
    evidence['model'][key] = config.get(key)
print(json.dumps(evidence, indent=2))
