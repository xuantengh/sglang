from contextlib import contextmanager

import torch

from sglang.srt.debug_utils.graph_capture.tracer import DispatchTracer
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers.moe import mega_moe
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_context import get_attn_backend


def attention_region(*tensors, **attrs):
    """Graph target standing for one RadixAttention call, KV cache write included."""
    raise NotImplementedError("replayed through the node's ReplayCall")


@contextmanager
def attention_boundary(tracer: DispatchTracer):
    """Record each RadixAttention.forward as a single region node while active."""
    original_forward = RadixAttention.forward

    def forward(self, q, k, v, forward_batch, *args, **kwargs):
        if not tracer.is_recording:
            return original_forward(self, q, k, v, forward_batch, *args, **kwargs)

        named_inputs = {"q": q, "k": k, "v": v, **kwargs}
        tensor_inputs = {
            name: value
            for name, value in named_inputs.items()
            if isinstance(value, torch.Tensor)
        }
        attrs = dict(
            layer_id=self.layer_id,
            input_names=list(tensor_inputs),
            backend=type(get_attn_backend()).__name__,
            forward_mode=forward_batch.forward_mode.name,
            num_q_heads=self.tp_q_head_num,
            num_kv_heads=self.tp_k_head_num,
            qk_head_dim=self.qk_head_dim,
            v_head_dim=self.v_head_dim,
            sliding_window_size=self.sliding_window_size,
        )

        with tracer.region(
            target=attention_region,
            args=tuple(tensor_inputs.values()),
            kwargs=attrs,
            call=(original_forward, (self, q, k, v, forward_batch, *args), kwargs),
        ) as outputs:
            output = original_forward(self, q, k, v, forward_batch, *args, **kwargs)
            outputs.append(output)

        return output

    RadixAttention.forward = forward
    try:
        yield
    finally:
        RadixAttention.forward = original_forward


# torch.distributed and NCCL write their buffers without going through the
# dispatcher, so each collective has to be recorded as a region.
_COLLECTIVES = (
    "all_reduce",
    "quant_all_reduce",
    "fused_allreduce_rmsnorm",
    "fused_allreduce_rmsnorm_quant_per_group",
    "reduce_scatter_along_dim",
    "reduce_scatter_tensor",
    "reduce_scatter",
    "reduce_scatterv",
    "all_to_all_single",
    "all_gather_into_tensor",
    "all_gather",
    "all_gatherv",
    "gather",
    "broadcast",
)


# A collective's `output` is written whatever the data.
_OUTPUT_NAMES = ("output",)


def _as_region(tracer: DispatchTracer, method):
    def wrapper(self, *args, **kwargs):
        if not tracer.is_recording:
            return method(self, *args, **kwargs)

        with tracer.region(
            target=method, args=(self, *args), kwargs=kwargs, writes=_OUTPUT_NAMES
        ) as outputs:
            output = method(self, *args, **kwargs)
            outputs.append(output)

        return output

    return wrapper


@contextmanager
def collective_boundary(tracer: DispatchTracer):
    """Record each GroupCoordinator collective as a single region node while active."""
    originals = {name: vars(GroupCoordinator)[name] for name in _COLLECTIVES}

    for name, method in originals.items():
        setattr(GroupCoordinator, name, _as_region(tracer, method))
    try:
        yield
    finally:
        for name, method in originals.items():
            setattr(GroupCoordinator, name, method)


@contextmanager
def mega_moe_boundary(tracer: DispatchTracer):
    """Record each MegaMoE call, dispatch and combine included, as one region node.

    DeepGEMM runs it on views of a shared symmetric buffer that the dispatcher
    never sees, so its internals cannot be traced any finer than this.
    """
    original = mega_moe.run_mega_routed_experts

    def run_mega_routed_experts(*args, **kwargs):
        if not tracer.is_recording:
            return original(*args, **kwargs)

        with tracer.region(target=original, args=args, kwargs=kwargs) as outputs:
            output = original(*args, **kwargs)
            outputs.append(output)

        return output

    # Model code imports the function at call time, so the module attribute is enough.
    mega_moe.run_mega_routed_experts = run_mega_routed_experts
    try:
        yield
    finally:
        mega_moe.run_mega_routed_experts = original
