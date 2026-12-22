"""Run the frozen TRA-78 checks with a mocked PyTorch large-pool allocator."""

import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check_candidate as test


class AllocatorFixture(test.Fixture):
    def __init__(self, name):
        super().__init__(name)
        self.idle = 0
        self.torch.cuda.memory_stats = lambda _device: {
            'reserved_bytes.large_pool.current': (2048 + self.idle) * test.MIB,
            'active_bytes.large_pool.current': 2048 * test.MIB,
        }


def main():
    test.Fixture = AllocatorFixture
    test.HERE = HERE
    test.MANIFEST = json.loads((HERE / 'candidate.json').read_text())
    (test.MODULE, test.EDIT), = test.MANIFEST['modules'].items()
    test.main()

    fixture = AllocatorFixture('allocator-idle')
    fixture.free = 0
    fixture.idle = 8 * 1024
    expected = fixture.live.combine_hidden_states(fixture.x())
    with fixture.install():
        assert fixture.live.combine_hidden_states(fixture.x()) == expected
        assert fixture.calls['packed_gemm'] == 1 and fixture.proof_hits() == 1

    fixture = AllocatorFixture('allocator-fragmented')
    fixture.free = 0
    fixture.idle = 8 * 1024
    fixture.pack_oom = True
    expected = fixture.live.combine_hidden_states(fixture.x())
    with fixture.install():
        assert fixture.live.combine_hidden_states(fixture.x()) == expected
        assert fixture.live.combine_hidden_states(fixture.x()) == expected
        assert fixture.slot() is False and fixture.proof_hits() == 0
    print('Driver free at zero with idle large pool: packed hit. Simulated fragmentation: one attempt, stock, no retry.')


if __name__ == '__main__':
    main()
