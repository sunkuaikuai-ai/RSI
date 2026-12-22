"""Prepare the pinned HCU hipBLASLt binding in a separate build directory."""
import argparse
import ast
import hashlib
import json
from pathlib import Path


SOURCE_SHA256 = "d1d26a0670cacc9c2639d276d538fc664259596c99a40a850a1f93ee42c147b5"


def extract_source(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Expected Delivery 0f5b844b bf16_fp32_gemm.py at {path}")
    factory = next(fn for fn in ast.parse(source).body
                   if isinstance(fn, ast.FunctionDef) and fn.name == '_jit_hipblaslt_bf16_fp32')
    binding = next(node.value for node in factory.body if isinstance(node, ast.Assign)
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'source')
    return ast.literal_eval(binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Delivery vllm_hcu/utils/bf16_fp32_gemm.py')
    parser.add_argument('--build-dir', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    code = extract_source(args.source)
    print('HCU binding source', SOURCE_SHA256, 'HIP bytes', len(code))
    if args.check_only:
        return
    if not args.build_dir:
        parser.error('supply --build-dir for the HIP build')
    import torch
    from torch.utils.cpp_extension import load_inline
    if not torch.version.hip:
        raise RuntimeError('Build in the target HIP PyTorch environment')
    directory = args.build_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    extension = load_inline(name='hcu_tra173_bf16_fp32_lt', cpp_sources='', cuda_sources=code,
                            extra_cflags=['-O3'], extra_cuda_cflags=['-O3'],
                            extra_ldflags=['-lhipblaslt'], build_directory=str(directory))
    binary = Path(extension.__file__).resolve()
    if not callable(extension.linear_bf16_fp32):
        raise RuntimeError('Missing hipBLASLt projection entry')
    print(json.dumps({'path': str(binary), 'sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
                      'torch': torch.__version__, 'hip': torch.version.hip}))


if __name__ == '__main__':
    main()
