"""Check F's live closure swap and real adapter host admission without a GPU."""

from dataclasses import dataclass, replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
PROJECT = HERE.parents[7]
VLLM_BASE = '8334fd0ca66dcc6946d31086bc07717a169bbba5'
ADAPTER_BASE = '6a1648f1389a5aeb3ca8bf8886215ccccdb494ba'
ADAPTER = 'hcu_adapter.kernels.dsv41_prefill_kv_gather_triton'
SPEC = json.loads((HERE / 'candidate.json').read_text())
MODULE, SOURCES = next(iter(SPEC['modules'].items()))
WITNESS, = SPEC['witness']


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stub(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True)


@dataclass(frozen=True)
class TensorMetadata:
    shape: tuple
    strides: tuple
    dtype: str
    device: object
    is_cuda: bool = True
    rows: tuple = ()

    @property
    def ndim(self):
        return len(self.shape)

    def stride(self, axis):
        return self.strides[axis]

    def storage_offset(self):
        return 0

    def is_contiguous(self):
        stride = 1
        for length, actual in reversed(tuple(zip(self.shape, self.strides))):
            if length > 1 and actual != stride:
                return False
            stride *= length
        return True

    def numel(self):
        count = 1
        for length in self.shape:
            count *= length
        return count


def main():
    sys.path.insert(0, str(PROJECT / 'data/frameworks/rsibox/core/livelab'))
    from kernel import locate, swap
    from kernel.journal import Journal
    from kernel.witness import HIT, Witness, stub as inert_hook

    tree = HERE / 'vllm-hcu'
    source_path = 'adapter_extension/src/hcu_vllm_das/dsv41/kv_gather.py'
    assert git(tree, 'rev-parse', 'HEAD').strip() == VLLM_BASE
    assert git(tree, 'diff', '--name-only', 'HEAD').splitlines() == [source_path]
    assert git(tree, 'diff', '--check', 'HEAD') == ''
    assert git(tree, 'apply', '--cached', '--check', str(HERE / 'F.patch')) == ''
    assert git(tree, 'apply', '--reverse', '--check', str(HERE / 'F.patch')) == ''
    base_path = Path(SOURCES['base'])
    base = base_path.read_text()
    candidate = Path(SOURCES['candidate']).read_text()
    assert base == git(tree, 'show', f'HEAD:{source_path}')
    assert candidate == (tree / source_path).read_text()
    assert (HERE / 'F.patch').read_text() == git(tree, 'diff', 'HEAD', '--', source_path)
    compile(candidate, source_path, 'exec')

    launches, stock_calls = [], []

    class KernelLaunch:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                out, cache, lengths, table, *strides, offset, bound, page_size, tile = args
                assert kwargs == {'num_warps': 4}
                assert strides == [out.stride(0), out.stride(1), cache.stride(0), table.stride(0)]
                assert grid == ((bound + tile - 1) // tile, len(lengths.rows))
                assert max(lengths.rows) <= bound <= min(out.shape[1] - offset,
                                                         table.shape[1] * page_size)
                launches.append((grid, page_size, bound))
            return launch

    # Execute the pinned host helper and intercept only the Triton launch.
    gpu = SimpleNamespace(index=0)
    supported = True
    kernel = KernelLaunch()
    stub('torch', uint8='u8', bfloat16='bf16', int32='i32')
    stub('triton', jit=lambda **kw: lambda fn: kernel, cdiv=lambda n, d: (n + d - 1) // d)
    stub('triton.language', constexpr=object)
    stub('hcu_adapter.kernels.indexer_topk_post_triton', _supported_device=lambda _: supported)
    adapter = stub(ADAPTER)
    adapter_path = 'hcu_adapter/kernels/dsv41_prefill_kv_gather_triton.py'
    helper_source = git(WORKSPACE.parent / 'adapter-das', 'show', f'{ADAPTER_BASE}:{adapter_path}')
    exec(compile(helper_source, adapter_path, 'exec'), vars(adapter))
    pages = None

    def stock(*args):
        stock_calls.append(args)

    stub('vllm.models.deepseek_v41.amd', rocm=SimpleNamespace(dequantize_and_gather_k_cache=stock))
    from vllm.models.deepseek_v41.amd import rocm
    stub('hcu_vllm_das.adapter_api', optional_adapter_module=lambda name: sys.modules.get(name))
    stub('hcu_vllm_das.dsa_prefill_pages', active_prefill_pages=lambda: pages)
    plugin = load(MODULE, base_path)
    plugin.install_compressed_prefill_gather()
    base_symbols = set(vars(plugin))
    gather = rocm.dequantize_and_gather_k_cache
    old_code = gather.__code__
    old_cells = gather.__closure__

    def args(rows, page_size, **overrides):
        bound = max(rows, default=0)
        width = bound + 959
        cols = (bound + page_size - 1) // page_size
        pitch = ((page_size * 584 + 511) // 512) * 512
        count = len(rows)
        values = dict(
            out=TensorMetadata((count, width, 512), (width * 512, 512, 1), 'bf16', gpu),
            k_cache=TensorMetadata((4000, page_size, 584), (pitch, 584, 1), 'u8', gpu),
            seq_lens=TensorMetadata((count,), (1,), 'i32', gpu, rows=rows),
            gather_lens=None,
            block_table=TensorMetadata((count, cols), (cols, 1), 'i32', gpu),
            block_size=page_size, offset=0, use_fnuz=False, max_gather_len=bound,
        )
        values.update(overrides)
        return tuple(values.values())

    cold = args((4096, 1537, 0), 64)
    continued = args((65536, 63103), 64)
    half_length = args((32768, 31489), 32)
    partial_tile = args((579, 513), 32)
    gather(*cold)
    gather(*continued)
    assert stock_calls == [cold, continued] and launches == []

    journal, witness = Journal(), Witness()
    mark = journal.mark('candidate-F')
    install = swap.stage_and_apply(MODULE, candidate, journal, witness,
                                   base_hash=locate.text_hash(base))
    assert install['ok'] and not install['findings'], install['findings']
    targets = [name for name, _ in install['stage']['targets']]
    assert set(targets) == {'install_compressed_prefill_gather',
                            'install_compressed_prefill_gather.<locals>.gather'}, targets
    assert gather is rocm.dequantize_and_gather_k_cache and gather.__wrapped__ is stock
    assert gather.__closure__ is old_cells and gather.__code__.co_freevars == old_code.co_freevars
    witness_key, = (key for key in witness.counts if key.startswith(WITNESS + ':'))

    def check(label, call, *, tiled=False, new_path=False):
        before = (len(stock_calls), len(launches), witness.counts[witness_key])
        gather(*call)
        after = (len(stock_calls), len(launches), witness.counts[witness_key])
        assert tuple(a - b for a, b in zip(after, before)) == (not tiled, tiled, new_path), label
        if not tiled:
            assert stock_calls[-1] == call
        print(f'{label}: {launches[-1] if tiled else "stock"}, new witness={int(new_path)}')

    pages = SimpleNamespace(has_cached_prefix=False, transport_only=False)
    check('4K cold', cold, tiled=True, new_path=True)
    pages = SimpleNamespace(has_cached_prefix=False, transport_only=True)
    check('64K continued', continued, tiled=True, new_path=True)
    check('64K continued at ratio 2', half_length, tiled=True, new_path=True)
    pages = None
    check('no page plan; partial final tile', partial_tile, tiled=True, new_path=True)
    table = cold[4]
    padded = replace(table, strides=(table.stride(0) + 4, 1))
    check('padded table on the stock path', args(cold[2].rows, 64, block_table=padded))
    pages = SimpleNamespace(has_cached_prefix=True)
    check('legacy cached prefix with padded table and offset',
          args(cold[2].rows, 64, offset=3, block_table=padded), tiled=True)
    pages = None

    out, cache, lengths, _, _, _, _, _, _ = cold
    for label, overrides in (
        ('no upper bound', dict(max_gather_len=None)),
        ('nonzero stock offset', dict(offset=1)),
        ('SWA', dict(gather_lens=lengths)),
        ('FNUZ', dict(use_fnuz=True)),
        ('MXFP8', dict(k_cache=replace(cache, shape=(4000, 64, 528)))),
        ('NVFP4', dict(k_cache=replace(cache, shape=(4000, 64, 288)))),
        ('cache on CPU', dict(k_cache=replace(cache, is_cuda=False))),
        ('length dtype', dict(seq_lens=replace(lengths, dtype='i64'))),
        ('strided lengths', dict(seq_lens=replace(lengths, strides=(2,)))),
        ('short output', dict(out=replace(out, shape=(3, 4095, 512)))),
        ('short table', dict(block_table=replace(table, shape=(3, 63), strides=(63, 1)))),
        ('missing table rows', dict(block_table=replace(table, shape=(2, 64)))),
        ('wrong output device', dict(out=replace(out, device=object()))),
    ):
        check(label, args(lengths.rows, 64, **overrides))
    check('below existing minimum', args((511,), 32))
    check('empty batch', args((), 32))
    supported = False
    check('unsupported device', cold)
    assert adapter._gather_fp8_rows is kernel
    assert witness.counts[witness_key] == 4
    assert journal.undo_to(mark)['ok']
    assert gather.__code__ is old_code and gather.__closure__ is old_cells
    assert set(vars(plugin)) == base_symbols | {HIT} and getattr(plugin, HIT) is inert_hook
    assert witness_key not in witness.counts
    gather(*cold)
    assert stock_calls[-1] == cold
    print(f'RSI auto targets: {targets}')
    print(f'Success-only witness: {witness_key}')
    print(f'RSI findings: {len(install["findings"])}; exact closure undo: passed')


if __name__ == '__main__':
    main()
