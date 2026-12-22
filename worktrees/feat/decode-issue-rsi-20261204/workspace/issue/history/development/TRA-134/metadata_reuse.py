"""Replay an FP4 scorer after changing the request-grid switch since planning."""
import os
import torch
from bench import capture, index_layer, op
from l1 import oracle, same

class SavedPlan:
    def __init__(self, api, plan):
        self.paged_mqa_logits_fp4 = api.paged_mqa_logits_fp4
        self.plan = plan

    def get_paged_mqa_logits_fp4_metadata(self, *args):
        return self.plan

torch.manual_seed(134)
base = oracle('lightop')
for bs in (2, 3, 4, 5, 8):
    run, lengths = index_layer(bs, 8193, 64)
    lengths.copy_(torch.arange(len(lengths), device='cuda').mul(521).remainder(8194))
    for old, new in [('1', '0'), ('0', '1')]:
        os.environ['LIGHTOP_FP4_REQUEST_GRID'] = old
        plan = op.get_paged_mqa_logits_fp4_metadata(lengths, 64, 64, 6)
        expected_scores, expected_ids = run(base)
        expected_scores = expected_scores.clone()
        os.environ['LIGHTOP_FP4_REQUEST_GRID'] = new
        graph, stream, (scores, ids) = capture(lambda: run(SavedPlan(op, plan)))
        scores.fill_(-9876.)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        mask = torch.arange(scores.size(1), device='cuda')[None, :] < lengths[:, None]
        assert same(scores[mask], expected_scores[mask]) == 0
        assert torch.equal(ids, expected_ids)
        print(f'bs={bs} saved plan grid={old} replay grid={new} exact', flush=True)
