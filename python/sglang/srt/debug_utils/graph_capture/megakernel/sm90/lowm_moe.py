"""Low-row block-FP8 routed experts on SM90 (lowm_moe.cu), with the Triton path as fallback."""

import functools
import os
from pathlib import Path

import torch

# Rows past this run the Triton path; picked so the per-(token, expert) weight stream stays the cheaper plan.
MAX_ROWS = 2
_HIDDEN = 4096
_INTER = 128


@functools.cache
def _module():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("lowm_moe.cu")
    build = os.environ.get("SGL_GRAPH_EXEC_BUILD_DIR")
    if build is not None:
        Path(build).mkdir(parents=True, exist_ok=True)
    return load(
        name="sgl_sm90_lowm_moe",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        build_directory=build,
        verbose=False,
    )


def admits(*, w13: torch.Tensor, w2: torch.Tensor, block_shape) -> bool:
    return (
        list(block_shape) == [128, 128]
        and tuple(w13.shape[1:]) == (2 * _INTER, _HIDDEN)
        and tuple(w2.shape[1:]) == (_HIDDEN, _INTER)
        and w13.element_size() == 1
    )


def build() -> bool:
    _module()
    return True


# lowm_moe.cu: 2 * kMaxPairs * 2 * kInter FP32 partial sums, then kMaxPairs + 1 counters.
_WORKSPACE_WORDS = 2 * 128 * 2 * _INTER + 128 + 1


@functools.cache
def _workspace(device: torch.device) -> torch.Tensor:
    # Zeroed once; the kernel leaves its counters zeroed for the next launch.
    return torch.zeros(_WORKSPACE_WORDS, dtype=torch.int32, device=device)


def lowm_moe_fused(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> torch.Tensor:
    return _module().lowm_moe_fused(
        hidden_states,
        topk_ids,
        topk_weights,
        w13,
        w13_scale,
        w2,
        w2_scale,
        _workspace(hidden_states.device),
    )


def lowm_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> torch.Tensor:
    return _module().lowm_moe(
        hidden_states, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale
    )


# At most lowm_moe.cu:kLinearMaxTokens; past two rows DeepGEMM is faster (logs/tmp/check_lowm_linear.py).
LINEAR_MAX_ROWS = 2
# The weight row counts a launch covers per K.
_LINEAR_ROWS_PER_CTA = {4096: 8, 2048: 16, 1024: 32, 512: 64, 128: 256}


def linear_admits(*, weight: torch.Tensor, weight_scale: torch.Tensor) -> bool:
    n, k = weight.shape
    return (
        weight.element_size() == 1
        and weight.is_contiguous()
        and k in _LINEAR_ROWS_PER_CTA
        and n % _LINEAR_ROWS_PER_CTA[k] == 0
        and weight_scale.dtype == torch.float32
        and weight_scale.is_contiguous()
        and tuple(weight_scale.shape) == ((n + 127) // 128, k // 128)
    )


def lowm_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    return _module().lowm_linear(x, weight, weight_scale)


@functools.cache
def _module_se():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("lowm_moe_se.cu")
    build = os.environ.get("SGL_GRAPH_EXEC_BUILD_DIR")
    if build is not None:
        build = os.path.join(build, "se")
        Path(build).mkdir(parents=True, exist_ok=True)
    return load(
        name="sgl_sm90_lowm_moe_se",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        build_directory=build,
        verbose=False,
    )


def build_se() -> bool:
    _module_se()
    return True


def lowm_moe_se(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_w13: torch.Tensor,
    shared_w13_scale: torch.Tensor,
    shared_w2: torch.Tensor,
    shared_w2_scale: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Routed experts, shared expert and its sigmoid gate of one MoE block, at most MAX_ROWS tokens."""
    # One token runs as one persistent launch (the MoE block megakernel) when this research switch is on.
    persistent = hidden_states.shape[0] == 1 and os.environ.get(PERSISTENT_ENV) == "1"
    return _module_se().lowm_moe_se(
        hidden_states,
        topk_ids,
        topk_weights,
        w13,
        w13_scale,
        w2,
        w2_scale,
        shared_w13,
        shared_w13_scale,
        shared_w2,
        shared_w2_scale,
        gate,
        counters=_counters(hidden_states.device) if persistent else None,
    )


PERSISTENT_ENV = "SGL_GRAPH_EXEC_LOWM_MOE_PERSISTENT"


@functools.cache
def _counters(device: torch.device) -> torch.Tensor:
    # lowm_moe_se.cu:kCounterWords; zeroed once, the kernel leaves them zeroed for the next launch.
    return torch.zeros(32, dtype=torch.int32, device=device)
