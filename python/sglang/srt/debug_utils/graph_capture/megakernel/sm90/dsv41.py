"""DeepSeek-V4.1 layer-boundary kernels for SM90 at TP8.

Stock SGLang fuses the boundary's all-reduce with the mHC post only on Blackwell
at TP2/TP4. On H100 TP8 a verify step runs, per boundary, the all-reduce, the mHC
post, the next sublayer's combine + RMSNorm and three launches for the next mHC
coefficients. These are the plugin's hop and fused-coefficient ideas built from
SGLang's own SM90-capable kernels.
"""

import functools

import torch

from sglang.kernels.ops.communication import all_reduce_fusion, all_reduce_mhc
from sglang.srt.runtime_context import get_parallel

HIDDEN = 5120
HC = 4
WORLD_SIZE = 8
# Verify steps of up to 16 requests at 6 rows; one push slot holds every row.
HOP_MAX_ROWS = 96

_comm = None


def build_hop() -> bool:
    """Register a push-only plane on the TP group for the fused all-reduce kernel.

    Runs on every rank at once (each rank rewrites the same forward), outside any
    CUDA graph capture, so the collective setup and the JIT load happen here.
    """
    global _comm
    if _comm is not None:
        return True

    from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    group = get_parallel().tp_group
    if group.world_size != WORLD_SIZE:
        return False
    comm = CustomAllReduceV2(
        group.cpu_group,
        group.device,
        max_pull_size=0,
        max_pull_blocks=0,
        max_push_size=HOP_MAX_ROWS * HIDDEN * 2,
        max_push_blocks=HOP_MAX_ROWS + 1,
    )
    if comm.disabled:
        return False
    register_comm_cleanup(comm)
    all_reduce_fusion.register_comm(comm.obj)
    _comm = comm

    # The identity routing drives the finalize kernel as a plain all-reduce.
    all_reduce_mhc._jit_mhc_module(
        WORLD_SIZE, 1, all_reduce_fusion.default_cluster_size(HIDDEN), torch.float32
    )
    return True


def prepare_hop(rows: int, device: torch.device) -> None:
    # Cached per row count; allocated here so no CUDA graph capture owns it.
    all_reduce_mhc._identity_routing(rows, device)


def hop(
    partial: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """all_reduce(partial) -> R' = post * y + comb^T R -> RMSNorm(sum_k pre[k] R'[k])."""
    rows = partial.shape[0]
    _, updated, normalized = all_reduce_mhc.all_reduce_mhc_post_combine_norm(
        partial,
        residual.view(rows, HC, HIDDEN),
        post,
        comb,
        pre,
        norm_weight,
        eps,
        world_size=WORLD_SIZE,
    )
    return updated.view(residual.shape), normalized


@functools.cache
def _stats_stream() -> torch.cuda.Stream:
    return torch.cuda.Stream()


def fork_mix_stats(
    residual: torch.Tensor, *, layer: torch.nn.Module, attention: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SGLang's own mHC coefficients for the next boundary, on a side stream.

    They read only the residual streams, so they run beside the sublayer; SGLang
    forks them this way everywhere except SM90 verify steps.
    """
    from sglang.srt.models.deepseek_v4_mhc import _mix_stats_impl

    hc = layer.attn_hc if attention else layer.ffn_hc
    main, side = torch.cuda.current_stream(), _stats_stream()
    side.wait_stream(main)
    with torch.cuda.stream(side):
        coefficients = _mix_stats_impl(hc, residual)
    residual.record_stream(side)
    for coefficient in coefficients:
        coefficient.record_stream(main)
    return coefficients


def join_mix_stats(
    coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.cuda.current_stream().wait_stream(_stats_stream())
    return coefficients
