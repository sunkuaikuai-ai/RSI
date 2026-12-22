# SPDX-License-Identifier: Apache-2.0
"""CPU-only production configuration and DSA dispatch contracts; no native qualification."""
import runpy
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from hcu_adapter.features.dsa import glm_flashmla
config = runpy.run_path(str(Path(__file__).with_name("test_vllm_glm_flashmla.py")))["config"]

@pytest.mark.parametrize("arch", ["gfx936", "gfx938"])
def test_ep_mtp_uses_private_core_configs(monkeypatch, arch):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    cfg.parallel_config.enable_expert_parallel = True
    original = cfg.model_config.hf_config
    draft = NS(architectures=["DeepseekV32MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, arch)
    assert original.architectures == ["GlmMoeDsaForCausalLM"]
    assert draft.architectures == ["DeepseekV32MTPModel"]
    selected = cfg.speculative_config.draft_model_config
    assert selected.hf_config is selected.hf_text_config
    assert selected.hf_config is not draft
    assert selected.hf_config.architectures == ["DeepSeekMTPModel"]


def test_mtp_decode_calls_real_adapter_closure_with_shuffle():
    import ast
    from pathlib import Path
    from hcu_adapter.features.dsa import glm_sparse_indexer
    source = Path(glm_sparse_indexer.__file__).read_text()
    fn = next(n for n in ast.walk(ast.parse(source))
              if isinstance(n, ast.FunctionDef) and n.name == "decode_logits")
    calls = []
    namespace = {"core": NS(rocm_fp8_paged_mqa_logits_triton=
        lambda *args, **kwargs: calls.append((args, kwargs)) or "mtp"),
        "paged_logits": lambda *args: calls.append(args) or "single"}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<production-decode>", "exec"), namespace)
    decode = namespace["decode_logits"]
    q = NS(shape=(2, 4, 32, 128))
    lengths = object()
    assert decode(q, "cache", "weights", lengths, "tables", None, 32768) == "mtp"
    assert calls[0][0] == (q, "cache", "weights", lengths, "tables", 32768)
    assert calls[0][1] == {"cache_layout": "SHUFFLE"}
    with pytest.raises(RuntimeError, match="compress_ratio"):
        decode(q, None, None, None, None, None, 32768, compress_ratio=2)

def test_selected_draft_matches_real_core_mrv1_tuple_contract(monkeypatch):
    import ast
    import os
    if not os.environ.get("VLLM_TARGET_ROOT"):
        pytest.skip("requires explicit Core checkout for real MRV1 contract")
    core = Path(os.environ["VLLM_TARGET_ROOT"])
    path = core / "vllm/v1/spec_decode/llm_base_proposer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "model_returns_tuple")
    fn.decorator_list = []
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    draft = NS(architectures=["DeepseekV32MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, "gfx936")
    proposer = NS(method="mtp",
        draft_model_config=cfg.speculative_config.draft_model_config)
    assert namespace["model_returns_tuple"](proposer) is True
    assert proposer.draft_model_config.hf_config is not draft
    assert draft.architectures == ["DeepseekV32MTPModel"]


def test_foreign_draft_rejected_before_mutation(monkeypatch):
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: pytest.fail("unexpected probe"))
    cfg = config()
    original = cfg.model_config.hf_config
    draft = NS(architectures=["ForeignDraft"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    with pytest.raises(ValueError, match="supported Core DeepSeek draft"):
        glm_flashmla.configure(cfg, "gfx936")
    assert cfg.model_config.hf_config is original
    assert draft.architectures == ["ForeignDraft"]


def test_selected_draft_registry_source_avoids_platform_v32_owner(monkeypatch):
    """Audit real Core registry/source, without claiming native/model execution."""
    import ast
    import os
    if not os.environ.get("VLLM_TARGET_ROOT"):
        pytest.skip("requires explicit Core checkout")
    core = Path(os.environ["VLLM_TARGET_ROOT"])
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    cfg = config()
    draft = NS(architectures=["DeepseekV32MTPModel"])
    cfg.speculative_config = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=draft, hf_text_config=draft))
    glm_flashmla.configure(cfg, "gfx936")
    selected = cfg.speculative_config.draft_model_config.hf_config.architectures[0]
    registry = ast.parse((core / "vllm/model_executor/models/registry.py").read_text(encoding="utf-8"))
    entries = {key.value: ast.literal_eval(value)
        for node in ast.walk(registry) if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value in (selected, "DeepseekV32MTPModel")}
    assert entries[selected] == ("deepseek_mtp", "DeepSeekMTP")
    assert entries["DeepseekV32MTPModel"][0] == "vllm.models.deepseek_v32"
    source = (core / "vllm/model_executor/models/deepseek_mtp.py").read_text(encoding="utf-8")
    assert "DeepseekV2DecoderLayer(" in source
    assert "ROCMAiterMLASparseBackend" not in source
    # A packed row must remain 656 bytes; an accidental 576-byte view may
    # either fail (100 pages) or silently change the record count (99 pages).
    for pages in (99, 100):
        rows = pages * 64
        packed_bytes = rows * (512 + 4 * 4 + 64 * 2)
        assert packed_bytes == rows * 656
        assert packed_bytes % 576 != 0 or packed_bytes // 576 != rows


@pytest.mark.parametrize("explicit", [False, True])
def test_mrv1_draft_keeps_packed_flashmla_backend(monkeypatch, explicit):
    import ast
    import os
    from dataclasses import make_dataclass, replace
    if not os.environ.get("VLLM_TARGET_ROOT"):
        pytest.skip("requires explicit Core checkout")
    cfg = config()
    hf = NS(architectures=["DeepseekV32MTPModel"])
    spec = NS(method="mtp", num_speculative_tokens=3,
        draft_model_config=NS(hf_config=hf, hf_text_config=hf),
        attention_backend="FLASHMLA_SPARSE" if explicit else None,
        moe_backend=None, kv_cache_dtype=None)
    cfg.speculative_config = spec
    monkeypatch.setattr(glm_flashmla, "_require_provider", lambda: None)
    glm_flashmla.configure(cfg, "gfx936")
    path = Path(os.environ["VLLM_TARGET_ROOT"]) / "vllm/v1/spec_decode/llm_base_proposer.py"
    fn = next(n for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "_create_draft_vllm_config")
    fn.returns = None
    namespace = {"replace": replace}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    Attention = make_dataclass("Attention", ["backend"])
    Config = make_dataclass("Config", ["attention_config"])
    original = Config(Attention("FLASHMLA_SPARSE"))
    result = namespace[fn.name](NS(speculative_config=spec, vllm_config=original))
    assert result.attention_config.backend == "FLASHMLA_SPARSE"
    assert result.attention_config is not original.attention_config
    assert original.attention_config.backend == "FLASHMLA_SPARSE"
