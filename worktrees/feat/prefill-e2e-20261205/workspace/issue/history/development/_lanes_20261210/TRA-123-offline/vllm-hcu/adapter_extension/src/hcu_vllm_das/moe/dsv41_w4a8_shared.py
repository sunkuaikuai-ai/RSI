# SPDX-License-Identifier: Apache-2.0
"""Same-forward CT gate-up operand and optional shared MLP stream."""
from contextlib import nullcontext

import torch
from hcu_adapter.rms_int8_scope import attention_norm_scope, publish
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

from ..quantization.dsv41_int8_linear import HcuDSV41Int8LinearMethod
from .dsv41_megamoe import MegaKernel


def _same_rows(x, other):
    return (x.device == other.device and x.dtype == other.dtype
            and x.shape == other.shape and x.stride() == other.stride()
            and not x.is_neg() and not other.is_neg()
            and x.data_ptr() == other.data_ptr())


class W4A8SharedKernel(MegaKernel):
    def __init__(self, prepare, experts, reuse, aux):
        super().__init__(prepare, experts)
        self.reuse = reuse
        self.aux = aux

    @property
    def can_overlap_shared_experts(self):
        # Core consults this before early aux launch and before NO_OVERLAP.
        return True

    def run(self, output, x, ids, weights, shared, shared_input):
        order = SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        if shared is None or shared._determine_shared_experts_order(shared_input) != order:
            return self.fused_experts.run(output, x, ids, weights)

        layer = shared._layer
        local_mlp = (type(layer) is DeepseekV4MLP and not shared.enable_dbo
                     and not layer.down_proj.reduce_results
                     and layer.gate_up_proj.tp_size == layer.down_proj.tp_size == 1
                     and not getattr(layer, "shard_sequence_parallel", False))
        ct_pair = None
        if self.reuse and local_mlp and x.numel() and _same_rows(x, shared_input):
            gate = layer.gate_up_proj
            method = gate.quant_method
            if (type(method) is HcuDSV41Int8LinearMethod and layer._gateup_scale is None
                    and ids.is_contiguous() and weights.is_contiguous()
                    and method._paired_input_supported(gate, x, gate.bias)):
                # Replaces the same [M,H] and [M,1] allocations made inside CT.
                # Keep them independent of IPC lifetime and the LightOp floor.
                ct_pair = (torch.empty_like(x, dtype=torch.int8),
                           x.new_empty((x.shape[0], 1), dtype=torch.float32))

        aux = shared._stream if self.aux and local_mlp else None
        main = torch.cuda.current_stream(x.device) if aux is not None else None
        done = None
        slot = shared._output_idx
        if shared._output[slot] is not None:
            raise RuntimeError("W4A8 shared expert output slot is occupied")

        def launch_shared():
            nonlocal done
            if aux is not None:
                aux.wait_event(main.record_event())
                shared_input.record_stream(aux)
                if ct_pair is not None:
                    for operand in ct_pair:
                        operand.record_stream(aux)
            with torch.cuda.stream(aux) if aux is not None else nullcontext():
                try:
                    with attention_norm_scope() if ct_pair is not None else nullcontext():
                        if ct_pair is not None:
                            publish(shared_input, *ct_pair)
                        shared(shared_input, order)
                    if aux is not None:
                        shared._output[slot].record_stream(main)
                finally:
                    if aux is not None:
                        done = aux.record_event()

        try:
            if ct_pair is None:
                launch_shared()
                self.fused_experts.run(output, x, ids, weights)
            else:
                self.fused_experts.run_shared(output, x, ids, weights, ct_pair, launch_shared)
        except BaseException:
            shared._output[slot] = None
            raise
        finally:
            if done is not None:
                main.wait_event(done)
