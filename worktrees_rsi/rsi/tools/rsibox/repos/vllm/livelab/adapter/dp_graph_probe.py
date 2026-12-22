"""Opt-in FULL graph smoke witness for the target model, with a private GPU counter."""
from pathlib import Path

from kernel.locate import text_hash

FLAG = "RSIPOD_DP_GRAPH_SMOKE"
MODULE = __name__
BUCKET = 6


def marker(counter):
    return None


TARGET = ["marker", marker.__code__.co_firstlineno]


def plan():
    source = Path(__file__).read_text()
    old = "def marker(counter):\n    return None\n"
    if source.count(old) != 1:
        raise RuntimeError("unexpected graph probe source")
    hot = source.replace(old, "def marker(counter):\n    counter.add_(1)\n")
    return {"id": "d-full-graph-smoke", "modules": {MODULE: {
        "on": ["worker"], "base_hash": text_hash(source), "source": hot,
        "targets": [TARGET],
    }}, "rebuild": ["recapture"], "recapture": {"modes": ["FULL"], "sizes": [BUCKET]}}


class Probe:
    def __init__(self, worker):
        import torch

        runner = worker.model_runner
        manager = runner.cudagraph_manager
        if any(mode.name != "FULL" for mode in manager._capture_descs):
            raise RuntimeError("graph smoke requires target FULL-only capture")
        matching = [desc for desc in manager.graphs if desc.num_tokens == BUCKET]
        if len(matching) != 1:
            raise RuntimeError(f"graph smoke requires exactly one FULL/{BUCKET} descriptor")
        self.manager, self.descriptor = manager, matching[0]
        self.base_graph = manager.graphs[self.descriptor]
        self.base_graph_id = id(self.base_graph)
        self.replays = self.python_capture_calls = 0
        with torch.cuda.device(runner.device):
            self.counter = torch.zeros((), dtype=torch.int32, device=runner.device)

        def on_forward(_model, _args):
            if torch.cuda.is_current_stream_capturing():
                self.python_capture_calls += 1
                marker(self.counter)

        replay = manager.run_fullgraph

        def count_replay(desc, *args, **kwargs):
            result = replay(desc, *args, **kwargs)
            if desc == self.descriptor:
                self.replays += 1
            return result

        self.hook = runner.model.register_forward_pre_hook(on_forward)
        manager.run_fullgraph = count_replay

    def observe(self):
        graph = self.manager.graphs.get(self.descriptor)
        return {"graph_id": id(graph) if graph is not None else None,
                "base_graph_id": self.base_graph_id, "descriptor": repr(self.descriptor),
                "replays": self.replays, "python_capture_calls": self.python_capture_calls,
                "gpu_marker": int(self.counter.item())}
