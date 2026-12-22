"""The paired GLM4 recipe must evaluate the service it starts."""
from pathlib import Path
import shlex


def test_reproduction_recipe_shares_one_serving_and_evaluation_port():
    source = Path(__file__).resolve().parents[2] / "docs/frameworks/vllm033-glm4-nn.md"
    text = source.read_text()
    serve = shlex.split(next(line.strip() for line in text.splitlines()
                             if line.strip().startswith("vllm serve ")))
    evaluate = shlex.split(next(line.strip() for line in text.splitlines()
                                if line.strip().startswith("evalscope eval ")))
    assert serve[serve.index("--port") + 1] == "${GLM4_PORT}"
    assert evaluate[evaluate.index("--api-url") + 1] == "http://127.0.0.1:${GLM4_PORT}/v1"
    assert text.count('export GLM4_PORT="${GLM4_PORT:-8202}"') == 2
