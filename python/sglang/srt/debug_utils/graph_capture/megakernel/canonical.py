import enum
import re
from typing import Optional

import msgspec

from sglang.srt.debug_utils.graph_capture.ir import GraphRecord, NodeRecord


class OpKind(enum.Enum):
    """Model-independent role of one launch-level node of a captured graph."""

    NORM = "norm"
    ADD_NORM = "add_norm"
    RESIDUAL_ADD = "residual_add"
    LINEAR_QKV = "linear_qkv"
    LINEAR_ATTN_OUT = "linear_attn_out"
    LINEAR_GATE_UP = "linear_gate_up"
    LINEAR_DOWN = "linear_down"
    LINEAR = "linear"
    QK_NORM = "qk_norm"
    ROPE = "rope"
    QKV_PREP = "qkv_prep"
    ATTENTION = "attention"
    ACTIVATION = "activation"
    GATE = "gate"
    GDN_CONV = "gdn_conv"
    GDN_RECURRENT = "gdn_recurrent"
    ROUTER_GEMM = "router_gemm"
    TOPK = "topk"
    MOE_EXPERTS = "moe_experts"
    ALL_REDUCE = "all_reduce"
    ALL_GATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    REDUCE_SCATTER_RESIDUAL = "reduce_scatter_residual"
    ALL_REDUCE_ADD_NORM = "all_reduce_add_norm"
    COLLECTIVE = "collective"
    DP_COPY = "dp_copy"
    COPY = "copy"
    # DeepSeek-V4 manifold hyper-connections: the next mix coefficients, the
    # post that rebuilds the residual streams, and the collapse + RMSNorm.
    MHC_STATS = "mhc_stats"
    MHC_POST = "mhc_post"
    MHC_COMBINE_NORM = "mhc_combine_norm"
    # A megakernel the catalog knows only as an opaque replacement.
    MEGAKERNEL = "megakernel"
    OTHER = "other"


class CanonicalOp(msgspec.Struct, frozen=True, kw_only=True):
    node: str
    kind: OpKind
    target: str
    layer: Optional[int]
    rows: Optional[int]
    source: Optional[str] = None


# Nodes that launch nothing or only reshape, allocate or initialise a buffer.
_PLUMBING_TARGETS = (
    "tracer.mutated_arg",
    "tracer.view_after_mutation",
    "tracer.wait_stream",
    "built-in function getitem",
    "aten.view.",
    "aten.reshape.",
    "aten.split_with_sizes.",
    "aten.slice.",
    "aten.select.",
    "aten.alias.",
    "aten.t.",
    "aten.empty.",
    "aten.new_empty.",
    "aten.zeros.",
    "aten.zeros_like.",
    "aten.fill_.",
    "aten._to_copy.",
    "aten.unsqueeze.",
    "aten.squeeze.",
    "aten.expand.",
    "aten.contiguous.",
    "aten.detach.",
    "aten.empty_like.",
    "aten.transpose.",
)

_BY_TARGET = (
    ("boundary.attention_region", OpKind.ATTENTION),
    ("_mimo_rope_scale_qkv", OpKind.QKV_PREP),
    ("fused_inplace_qknorm", OpKind.QK_NORM),
    ("fused_marlin_moe", OpKind.MOE_EXPERTS),
    ("place_fused_experts", OpKind.MOE_EXPERTS),
    ("fused_qk_rmsnorm_rope_gate", OpKind.QKV_PREP),
    ("causal_conv1d", OpKind.GDN_CONV),
    ("gated_delta_rule", OpKind.GDN_RECURRENT),
    ("sigmoid_mul", OpKind.GATE),
    ("allreduce_residual_rmsnorm", OpKind.ALL_REDUCE_ADD_NORM),
    ("run_mega_routed_experts", OpKind.MOE_EXPERTS),
    ("tiny_gemm", OpKind.ROUTER_GEMM),
    ("_hc_mix_stats_partial_kernel", OpKind.MHC_STATS),
    ("_hc_mix_stats_bf16x3_kernel", OpKind.MHC_STATS),
    ("_hc_mix_stats_reduce_kernel", OpKind.MHC_STATS),
    ("_hc_mix_reduce_sinkhorn_kernel", OpKind.MHC_STATS),
    ("hc_split_sinkhorn", OpKind.MHC_STATS),
    ("_mhc_post_split_h_kernel", OpKind.MHC_POST),
    ("_hc_combine_norm", OpKind.MHC_COMBINE_NORM),
    ("_reduce_scatter_res_op", OpKind.REDUCE_SCATTER_RESIDUAL),
    ("GroupCoordinator.all_reduce", OpKind.ALL_REDUCE),
    ("GroupCoordinator.all_gather_into_tensor", OpKind.ALL_GATHER),
    ("GroupCoordinator.reduce_scatter_tensor", OpKind.REDUCE_SCATTER),
    ("GroupCoordinator.", OpKind.COLLECTIVE),
    ("memcpy_triton_kernel", OpKind.DP_COPY),
    ("aten.copy_.", OpKind.COPY),
    ("aten.add_.", OpKind.RESIDUAL_ADD),
    ("aten.add.", OpKind.RESIDUAL_ADD),
)

_LINEAR_BY_MODULE = {
    "qkv_proj": OpKind.LINEAR_QKV,
    "o_proj": OpKind.LINEAR_ATTN_OUT,
    "out_proj": OpKind.LINEAR_ATTN_OUT,
    "gate": OpKind.ROUTER_GEMM,
    "gate_up_proj": OpKind.LINEAR_GATE_UP,
    "down_proj": OpKind.LINEAR_DOWN,
}

_FUSED_OP_BY_MODULE_TYPE = {
    "RotaryEmbedding": OpKind.ROPE,
    "SiluAndMul": OpKind.ACTIVATION,
    "TopK": OpKind.TOPK,
}

_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _last_component(dotted: Optional[str]) -> str:
    return (dotted or "").rsplit(".", 1)[-1]


def _kind(node: NodeRecord) -> Optional[OpKind]:
    if node.op != "call_function":
        return None
    if any(marker in node.target for marker in _PLUMBING_TARGETS):
        return None

    for marker, kind in _BY_TARGET:
        if marker in node.target:
            return kind

    module_type = _last_component(node.module_type)
    if node.target.endswith("BaseFusedOp.forward"):
        if module_type == "GemmaRMSNorm":
            return OpKind.NORM
        if module_type == "RMSNorm":
            # The fused residual kernel takes the branch output and the residual.
            return OpKind.ADD_NORM if len(node.inputs) >= 2 else OpKind.NORM
        return _FUSED_OP_BY_MODULE_TYPE.get(module_type, OpKind.OTHER)

    if node.target.endswith("LinearMethod.apply"):
        return _LINEAR_BY_MODULE.get(_last_component(node.module_path), OpKind.LINEAR)

    if "aten.mm." in node.target and _last_component(node.module_path) == "gate":
        return OpKind.ROUTER_GEMM

    return OpKind.OTHER


def _rows(node: NodeRecord, by_name: dict[str, NodeRecord]) -> Optional[int]:
    # Multi-output regions carry no shape of their own; their first shaped input does.
    for candidate in (node, *(by_name[name] for name in node.inputs)):
        if candidate.shape:
            return int(candidate.shape[0])

    return None


def canonical_ops(graph: GraphRecord) -> list[CanonicalOp]:
    """The graph's launch-level nodes in execution order, plumbing dropped."""
    by_name = {node.name: node for node in graph.nodes}
    ops = []

    for node in graph.nodes:
        kind = _kind(node)
        if kind is None:
            continue

        layer = _LAYER_INDEX.search(node.module_path or "")
        ops.append(
            CanonicalOp(
                node=node.name,
                kind=kind,
                target=node.target,
                layer=int(layer.group(1)) if layer else None,
                rows=_rows(node, by_name),
                source=node.source,
            )
        )

    return ops
