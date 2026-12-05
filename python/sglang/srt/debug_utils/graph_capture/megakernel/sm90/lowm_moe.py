"""Low-row block-FP8 routed experts on SM90 (lowm_moe.cu), with the Triton path as fallback."""

import functools
import os
from pathlib import Path

import torch

# Rows past this run the Triton path; picked so the per-(token, expert) weight stream stays the cheaper plan.
MAX_ROWS = 2
# The shared-expert fold's bound (four MTP verify requests): at 32 rows the cluster kernel beat the Triton
# block alone but served c8 4% slower than Triton with the shared expert on its side stream
# (logs/research/qwen35_mtp/*_ab).
SE_MAX_ROWS = 16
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


# Two MTP verify requests; at 16 rows DeepGEMM measured faster (logs/tmp/check_lowm_wgmma.py).
LINEAR_MAX_ROWS = 8
# lowm_wgmma.cu:kTileN and kMaxKb * 8 splits.
_LINEAR_TILE_N = 64
_LINEAR_MAX_K = 16 * 8 * 128


@functools.cache
def _module_wgmma():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("lowm_wgmma.cu")
    build = os.environ.get("SGL_GRAPH_EXEC_BUILD_DIR")
    if build is not None:
        build = os.path.join(build, "wgmma")
        Path(build).mkdir(parents=True, exist_ok=True)
    return load(
        name="sgl_sm90_lowm_wgmma",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        build_directory=build,
        verbose=False,
    )


def build_linear() -> bool:
    _module_wgmma()
    return True


def linear_admits(*, weight: torch.Tensor, weight_scale: torch.Tensor) -> bool:
    n, k = weight.shape
    return (
        weight.element_size() == 1
        and weight.is_contiguous()
        and n % _LINEAR_TILE_N == 0
        and k % 128 == 0
        and k <= _LINEAR_MAX_K
        and (k // 128) & (k // 128 - 1) == 0
        and weight_scale.dtype == torch.float32
        and weight_scale.is_contiguous()
        and tuple(weight_scale.shape) == ((n + 127) // 128, k // 128)
    )


def lowm_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    (out,) = _module_wgmma().lowm_wgmma(x, weight, weight_scale)
    return out


def lowm_linear_aux(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    aux_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-FP8 `x . weight^T` and BF16 `x . aux_weight^T` of the same rows in one launch."""
    out, aux = _module_wgmma().lowm_wgmma(
        x, weight, weight_scale, aux_weight=aux_weight
    )
    return out, aux


# layernorm_gated.py activations -> lowm_wgmma.cu:Gate::activation.
GATE_ACTIVATIONS = {"swish": 1, "silu": 1, "sigmoid": 2}


def lowm_linear_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    activation: str,
) -> torch.Tensor:
    """Gated RMSNorm over 128-wide heads of x (layernorm_gated.RMSNorm), then the block-FP8 linear, in one launch."""
    (out,) = _module_wgmma().lowm_wgmma(
        x,
        weight,
        weight_scale,
        gate_z=z,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        activation=GATE_ACTIVATIONS[activation],
    )
    return out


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


def build_se(device: torch.device) -> bool:
    _module_se()
    _cluster_counters(device)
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
    """Routed experts, shared expert and its sigmoid gate of one MoE block in one launch, at most SE_MAX_ROWS tokens."""
    return _module_se().lowm_moe_se_cluster(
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
        counters=_cluster_counters(hidden_states.device),
    )


@functools.cache
def _module_hop():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("lowm_hop.cu")
    build = os.environ.get("SGL_GRAPH_EXEC_BUILD_DIR")
    if build is not None:
        build = os.path.join(build, "hop")
        Path(build).mkdir(parents=True, exist_ok=True)
    return load(
        name="sgl_sm90_lowm_hop",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        build_directory=build,
        verbose=False,
    )


def build_hop() -> bool:
    _module_hop()
    return True


# lowm_hop.cu reads FlashInfer's one-shot Lamport buffers at 8 ranks; past 33 tokens FlashInfer
# changes its launch geometry, and with it the RMSNorm reduction order lowm_hop.cu mirrors.
HOP_RANKS = 8
HOP_MAX_ROWS = 32


def lowm_moe_se_hop(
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
    *,
    workspace: torch.Tensor,
    rank: int,
) -> None:
    """lowm_moe_se whose rows go into every rank's FlashInfer Lamport buffer instead of an output."""
    _module_se().lowm_moe_se_cluster(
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
        counters=_cluster_counters(hidden_states.device),
        hop_workspace=workspace,
        hop_rank=rank,
    )


def lowm_hop_reduce(
    *,
    workspace: torch.Tensor,
    rank: int,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rest of the one-shot all-reduce + residual + RMSNorm after a hop: (norm_out, residual_out)."""
    norm_out, residual_out = _module_hop().lowm_hop_reduce(
        workspace, rank, HOP_RANKS, residual, weight, eps
    )
    return norm_out, residual_out


@functools.cache
def _cluster_counters(device: torch.device) -> torch.Tensor:
    # Created under a CUDA graph capture, the zeroing would replay only with that graph and the
    # memory would belong to its pool; build_se creates them before any capture.
    assert not torch.cuda.is_current_stream_capturing(), (
        "lowm_moe: build_se before capturing"
    )
    # lowm_moe_se.cu:kClusterMaxRanks per token, for up to 64 tokens; the kernel re-zeroes them.
    return torch.zeros(64 * 16, dtype=torch.int32, device=device)
