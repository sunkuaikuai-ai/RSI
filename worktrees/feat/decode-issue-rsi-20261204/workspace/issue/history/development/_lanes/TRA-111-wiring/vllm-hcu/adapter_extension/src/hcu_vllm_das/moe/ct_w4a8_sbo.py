# SPDX-License-Identifier: Apache-2.0
"""TRA-111 overlap for the single-node DSV4.1 W4A8 target."""

import inspect
import logging
import os

import torch

from ..dspark_ll import validate_legacy_ipc


ENV_FLAG = "VLLM_HCU_DEEPEP_COMBINE_OVERLAP"
_SIGNAL_ROWS = 64
_COMBINE_SEND_CTAS = 3
# The persistent BM16 HIPC kernel signals each completed 64-row band.
_W2_CONFIG = {"MODE": 1017}
_logger = logging.getLogger("vllm." + __name__)


def _accepts_keywords(function, names):
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    return all(
        name in parameters and parameters[name].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        for name in names
    )


def make_overlap_manager(moe, config, get_manager, get_gemm, *, shared_ipc):
    if os.environ.get(ENV_FLAG) != "1":
        return None
    if (moe.moe_parallel_config.ep_size, moe.num_experts, moe.num_local_experts,
            moe.experts_per_token, moe.hidden_dim,
            moe.intermediate_size_per_partition) != (8, 384, 48, 6, 5120, 2304):
        return None
    if shared_ipc:
        raise ValueError(
            f"{ENV_FLAG}=1 requires an exclusive DeepEP LL Buffer for the target. "
            "Native DSpark draft LL shares the buffer and rocSHMEM backend. "
            'For an AG/RS draft comparison, set '
            '--additional-config \'{"hcu_dsv41_dspark_draft_backend":"allgather_reducescatter"}\'.'
        )
    if config.parallel_config.use_ubatching:
        _logger.warning("W4A8 LL-SBO disabled with ubatching")
        return None

    from deep_ep import Buffer

    if not (
        _accepts_keywords(Buffer, ("enable_combine_overlap",))
        and _accepts_keywords(
            getattr(Buffer, "low_latency_combine", None),
            ("packed_recv_count", "comp_signal", "block_m", "threshold", "num_sms"),
        )
        and _accepts_keywords(get_gemm(), ("config", "enable_overlap", "signal"))
    ):
        _logger.warning("W4A8 LL-SBO disabled because the provider lacks the overlap ABI")
        return None

    native = get_manager()
    if (native.internode or native.world_size != 8 or native.dp_world_size != 8
            or native.support_fault_tolerance):
        return None
    try:
        validate_legacy_ipc(Buffer, native.world_size)
    except ValueError as exc:
        _logger.warning("W4A8 LL-SBO disabled: %s", exc)
        return None

    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "").split(":", 1)[0]
    if arch not in ("gfx936", "gfx938") or props.multi_processor_count <= _COMBINE_SEND_CTAS:
        _logger.warning("W4A8 LL-SBO disabled for device %s", arch)
        return None
    return OverlapManager(native, Buffer, device)


class OverlapManager:
    """Keep one native cache entry for the target's overlap wire format."""

    def __init__(self, native, buffer_cls, device):
        self.native = native
        self.world_size = native.world_size
        self.buffer_cls = buffer_cls
        self.device = device

    def get_handle(self, kwargs):
        options = self.native._make_all2all_kwargs(**kwargs)
        options["enable_combine_overlap"] = True

        def create_buffer(**options):
            experts = kwargs["num_local_experts"]
            capacity = kwargs["max_num_tokens_per_dp_rank"] * self.world_size
            overlap = CombineOverlap(self.device, experts, capacity)
            buffer = self.buffer_cls(**options)
            buffer._hcu_w4a8_combine_overlap = overlap
            _logger.info(
                "W4A8 LL-SBO enabled for %d local experts, %d rows/expert, %d combine send CTAs",
                experts, capacity, _COMBINE_SEND_CTAS,
            )
            return buffer

        return self.native.handle_cache.get_or_create(options, create_buffer)


class CombineOverlap:
    def __init__(self, device, experts, capacity):
        self.stream = torch.cuda.Stream(device=device)
        self.ready = torch.cuda.Event()
        self.done = torch.cuda.Event()
        self.signal = torch.empty(
            experts * ((capacity + _SIGNAL_ROWS - 1) // _SIGNAL_ROWS),
            device=device, dtype=torch.int32,
        )
        main = torch.cuda.current_stream(device)
        # torch.cuda.Event creates its device handle lazily on first record.
        self.ready.record(main)
        self.done.record(main)
        self._layout = None

    def launch_w2(self, gemm, inputs, weights, output, counts, hint):
        self._layout = None
        self.signal.zero_()
        # Fork after quantization and zeroing so combine can run during W2.
        self.ready.record(torch.cuda.current_stream(output.device))
        block_m, threshold = gemm(
            inputs, weights, output, counts, hint, config=_W2_CONFIG,
            enable_overlap=True, signal=self.signal,
        )
        if (type(block_m) is not int or block_m != _SIGNAL_ROWS
                or type(threshold) is not int or threshold <= 0):
            raise RuntimeError("DeepGEMM W4A8 LL-SBO returned an incompatible signal layout")
        self._layout = (output, counts, block_m, threshold)

    def combine(self, buffer, route, expert_output, output):
        layout, self._layout = self._layout, None
        ids, weights, handle, counts = route
        if layout is None or layout[0] is not expert_output or layout[1] is not counts:
            raise RuntimeError("W4A8 LL-SBO combine requires the matching W2 and dispatch")
        _, _, block_m, threshold = layout
        main = torch.cuda.current_stream(output.device)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.ready)
            try:
                _, _, recv = buffer.low_latency_combine(
                    expert_output, ids, weights, handle,
                    packed_recv_count=counts, comp_signal=self.signal,
                    block_m=block_m, threshold=threshold, num_sms=_COMBINE_SEND_CTAS,
                    zero_copy=False, async_finish=False, return_recv_hook=True,
                    out=output,
                )
                recv()
            finally:
                self.done.record(self.stream)
                main.wait_event(self.done)
