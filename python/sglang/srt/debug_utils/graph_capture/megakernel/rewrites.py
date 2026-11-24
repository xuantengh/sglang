"""Graph rewrites that put a megakernel unit in place of the operators it absorbs.

The mapping pass decides where a unit is eligible; a rewriter here turns one such
match into nodes of the captured fx.Graph that a replay can run.
"""

import functools
import logging
import operator
import os
from typing import Callable, Optional

import msgspec
import torch
from torch import fx

from sglang.kernels.ops.attention.mimo_rope_scale_qkv import mimo_rope_scale_qkv
from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm, tiny_gemm_bf16
from sglang.srt.debug_utils.graph_capture.boundary import attention_region
from sglang.srt.debug_utils.graph_capture.ir import (
    KIND_REGION,
    META_DTYPE,
    META_KIND,
    META_MODULE_PATH,
    META_MODULE_TYPE,
    META_REPLAY,
    META_SHAPE,
    META_SOURCE,
    graph_record,
)
from sglang.srt.debug_utils.graph_capture.megakernel.mapping import (
    Match,
    Status,
    map_graph,
)
from sglang.srt.debug_utils.graph_capture.megakernel.sm90 import lowm_moe
from sglang.srt.debug_utils.graph_capture.megakernel.unit import Context
from sglang.srt.debug_utils.graph_capture.tracer import (
    Capture,
    ReplayCall,
    mutated_arg,
    view_after_mutation,
)
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.models.mimo_v2 import MiMoV2Attention, MoEGate
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# (graph, the matched nodes in pattern order, the traced decoder) -> whether the
# match was rewritten.
Rewriter = Callable[[fx.Graph, list[fx.Node], torch.nn.Module], bool]

_COPIED_META = (META_MODULE_PATH, META_MODULE_TYPE, META_SHAPE, META_DTYPE)


def _substitute(template, old: fx.Node, new: fx.Node):
    if template is old:
        return new
    if isinstance(template, (tuple, list)):
        return type(template)(_substitute(item, old, new) for item in template)
    if isinstance(template, dict):
        return {key: _substitute(item, old, new) for key, item in template.items()}

    return template


def _replace(*, graph: fx.Graph, old: fx.Node, new: fx.Node) -> None:
    """Point every reader of `old` at `new`, in the graph and in the replay calls."""
    old.replace_all_uses_with(new)

    for node in graph.nodes:
        replay = node.meta.get(META_REPLAY)
        if replay is not None:
            node.meta[META_REPLAY] = msgspec.structs.replace(
                replay,
                args=_substitute(replay.args, old, new),
                kwargs=_substitute(replay.kwargs, old, new),
            )

    graph.erase_node(old)


def _insert_kernel(
    *, graph: fx.Graph, before: fx.Node, function: Callable, args: tuple, kwargs: dict
) -> fx.Node:
    with graph.inserting_before(before):
        node = graph.call_function(function, args, kwargs)

    # The replacement allocates where the operator it stands for allocated.
    replaced = before.meta.get(META_REPLAY)
    node.meta[META_REPLAY] = ReplayCall(
        function=function,
        args=args,
        kwargs=kwargs,
        symmetric_memory_group=(
            replaced.symmetric_memory_group if replaced is not None else None
        ),
        stream=replaced.stream if replaced is not None else None,
    )
    node.meta[META_KIND] = KIND_REGION
    node.meta[META_SOURCE] = f"rewritten from {before.name}"
    for key in _COPIED_META:
        if key in before.meta:
            node.meta[key] = before.meta[key]

    return node


def _tiny_router(
    graph: fx.Graph, nodes: list[fx.Node], decoder: torch.nn.Module
) -> bool:
    """`mm(x, weight.t(), out_dtype=float32)` -> `tiny_gemm_bf16(x, weight)`."""
    (router,) = nodes
    hidden_states, transposed, *positional = router.args
    out_dtype = positional[0] if positional else router.kwargs["out_dtype"]
    if transposed.target is not torch.ops.aten.t.default:
        return False

    (weight,) = transposed.args
    # The kernel reads BF16 activations; the weight shape is the unit's admission.
    if hidden_states.meta[META_DTYPE] != "torch.bfloat16":
        return False

    kernel = _insert_kernel(
        graph=graph,
        before=router,
        function=tiny_gemm_bf16,
        args=(hidden_states, weight),
        kwargs={"out_dtype": out_dtype},
    )
    _replace(graph=graph, old=router, new=kernel)
    if not transposed.users:
        graph.erase_node(transposed)

    return True


def _linear_router(
    graph: fx.Graph, nodes: list[fx.Node], decoder: torch.nn.Module
) -> bool:
    """`LinearMethod.apply(gate, x, None)` -> `tiny_gemm_bf16(x, gate.weight)`."""
    (router,) = nodes
    replay = router.meta[META_REPLAY]
    gates = [arg for arg in replay.args if isinstance(arg, torch.nn.Module)]
    inputs = [arg for arg in replay.args if isinstance(arg, fx.Node)]
    if len(gates) != 1 or len(inputs) != 1 or replay.kwargs:
        return False

    (gate,), (hidden_states,) = gates, inputs
    weight = gate.weight
    if gate.bias is not None or weight.dtype != torch.bfloat16:
        return False
    if hidden_states.meta[META_DTYPE] != "torch.bfloat16":
        return False
    if not can_use_tiny_gemm(*weight.shape):
        return False

    kernel = _insert_kernel(
        graph=graph,
        before=router,
        function=tiny_gemm_bf16,
        args=(hidden_states, weight),
        kwargs={},
    )
    _replace(graph=graph, old=router, new=kernel)

    return True


# outplace_fused_experts' positional arguments after (x, w13, w2, topk_weights, topk_ids)
# that the low-row kernel implements, with the values it implements them for.
_LOWM_MOE_POSITIONAL = {
    5: None,  # b1
    6: None,  # b2
    7: "silu",
    8: True,  # is_gated
    9: False,  # apply_router_weight_on_input
    10: True,  # use_fp8_w8a8
    11: False,
    12: False,
    13: False,
    14: False,  # per_channel_quant
    17: None,  # w1_zp
    18: None,  # w2_zp
    19: None,  # a1_scale
    20: None,  # a2_scale
    21: [128, 128],  # block_shape
}
_LOWM_MOE_KWARGS = {
    "no_combine": False,
    "routed_scaling_factor": None,
    "gemm1_alpha": None,
    "gemm1_limit": None,
    "swiglu_limit": None,
    "a1_q": None,
    "fuse_swiglu_interleaved": False,
    "no_combine_keep_router_weight": False,
}


def _lowm_routed_experts(*args, **kwargs) -> torch.Tensor:
    hidden_states, w13, w2, topk_weights, topk_ids = args[:5]
    if (
        hidden_states.shape[0] <= lowm_moe.MAX_ROWS
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and lowm_moe.admits(w13=w13, w2=w2, block_shape=args[21])
    ):
        return lowm_moe.lowm_moe(
            hidden_states,
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            w13,
            args[15],
            w2,
            args[16],
        )

    return torch.ops.sglang.outplace_fused_experts(*args, **kwargs)


def _lowm_moe(graph: fx.Graph, nodes: list[fx.Node], decoder: torch.nn.Module) -> bool:
    """Triton `outplace_fused_experts` (block FP8, SiLU) -> sm90/lowm_moe.cu at few rows."""
    (experts,) = nodes
    if "outplace_fused_experts" not in str(experts.target):
        return False

    replay = experts.meta[META_REPLAY]
    args, kwargs = replay.args, replay.kwargs
    if len(args) != 22:
        return False
    if any(args[index] != value for index, value in _LOWM_MOE_POSITIONAL.items()):
        return False
    if any(kwargs.get(key, value) != value for key, value in _LOWM_MOE_KWARGS.items()):
        return False

    if os.environ.get(_LOWM_MOE_SHARED_ENV) == "1":
        if _fold_shared_expert(graph=graph, experts=experts):
            return True
        logger.warning("lowm_moe: shared expert of %s not folded", experts.name)

    kernel = _insert_kernel(
        graph=graph,
        before=experts,
        function=_lowm_routed_experts,
        args=args,
        kwargs=kwargs,
    )
    _replace(graph=graph, old=experts, new=kernel)

    return True


# Research switch: also fold the block's shared expert and its gate into the low-row launches.
_LOWM_MOE_SHARED_ENV = "SGL_GRAPH_EXEC_LOWM_MOE_SHARED"


def _lowm_block(
    x, topk_weights, topk_ids, w13, w2, w13_scale, w2_scale, gate_up, down, gate
):
    return lowm_moe.lowm_moe_se(
        x,
        topk_ids.contiguous(),
        topk_weights.contiguous(),
        w13,
        w13_scale,
        w2,
        w2_scale,
        gate_up.weight,
        gate_up.weight_scale_inv,
        down.weight,
        down.weight_scale_inv,
        gate,
    )


def _single_user(node: fx.Node) -> Optional[fx.Node]:
    users = list(node.users)
    return users[0] if len(users) == 1 else None


def _block_fp8_layer(node: fx.Node) -> Optional[tuple[torch.nn.Module, fx.Node]]:
    """(layer, input) of a block-FP8 `LinearMethod.apply(layer, x, None)` node."""
    replay = node.meta.get(META_REPLAY)
    if (
        replay is None
        or len(replay.args) not in (2, 3)
        or set(replay.kwargs) - {"bias"}
    ):
        return None
    # The bias comes positionally from MergedColumnParallelLinear, by keyword from RowParallelLinear.
    layer, x = replay.args[:2]
    bias = replay.args[2] if len(replay.args) == 3 else replay.kwargs.get("bias")
    if not isinstance(layer, torch.nn.Module) or bias is not None:
        return None
    method = layer.quant_method
    if not isinstance(method, Fp8LinearMethod) or not method.block_quant:
        return None
    return layer, x


def _move_before(*, node: fx.Node, anchor: fx.Node) -> None:
    """Move `node` and its inputs that come after `anchor` to just before it, in order."""
    order = {n: i for i, n in enumerate(anchor.graph.nodes)}
    if order[node] < order[anchor]:
        return
    for producer in node.all_input_nodes:
        _move_before(node=producer, anchor=anchor)
    anchor.prepend(node)


def _fold_shared_expert(*, graph: fx.Graph, experts: fx.Node) -> bool:
    """experts -> alias -> gate-add(x, gate, shared, routed) -> mutated_arg, shared = down(act(gate_up(x)))."""

    def decline(reason: str) -> bool:
        logger.warning("lowm_moe: %s not folded: %s", experts.name, reason)
        return False

    alias = _single_user(experts)
    if alias is None:
        return decline(f"experts users {[u.name for u in experts.users]}")
    gate_add = _single_user(alias)
    if gate_add is None or "_fused_gate_sigmoid_mul_add" not in str(gate_add.target):
        return decline(f"alias users {[(u.name, str(u.target)) for u in alias.users]}")
    # A Triton launch replays as (JITFunction, *kernel args) with the constexprs as kwargs.
    gate_replay = gate_add.meta[META_REPLAY]
    gate_args = gate_replay.args[1:]
    if len(gate_args) != 4 or gate_args[3] is not alias:
        return decline(f"gate-add replay args {gate_replay.args}")
    if not gate_replay.kwargs.get("DO_ADD") or gate_replay.kwargs.get("GATE_ONLY"):
        return decline(f"gate-add constexprs {gate_replay.kwargs}")
    written = _single_user(gate_add)
    if written is None or "mutated_arg" not in str(written.target):
        return decline(
            f"gate-add users {[(u.name, str(u.target)) for u in gate_add.users]}"
        )

    _, gate, shared_out, _ = gate_args
    down = _block_fp8_layer(shared_out)
    if down is None:
        return decline(
            f"shared output {shared_out.name} replay {shared_out.meta.get(META_REPLAY)}"
        )
    down_layer, activation = down
    activation_replay = activation.meta.get(META_REPLAY)
    if activation_replay is None or len(activation_replay.args) != 2:
        return decline(f"activation {activation.name} replay {activation_replay}")
    gate_up = _block_fp8_layer(activation_replay.args[1])
    if gate_up is None:
        return decline(f"gate_up {activation_replay.args[1]}")
    gate_up_layer, shared_in = gate_up
    if tuple(gate_up_layer.weight.shape) != (256, 4096) or tuple(
        down_layer.weight.shape
    ) != (4096, 128):
        return decline(
            f"shapes {tuple(gate_up_layer.weight.shape)} {tuple(down_layer.weight.shape)}"
        )

    # The gate weight is read after the routed experts; move it and the nodes it comes from ahead of them.
    _move_before(node=gate, anchor=experts)

    args = experts.meta[META_REPLAY].args
    kernel = _insert_kernel(
        graph=graph,
        before=experts,
        function=_lowm_block,
        args=(
            args[0],
            args[3],
            args[4],
            args[1],
            args[2],
            args[15],
            args[16],
            gate_up_layer,
            down_layer,
            gate,
        ),
        kwargs={},
    )
    _replace(graph=graph, old=written, new=kernel)

    # The block's old tail is dead now: the gate-add, the routed experts and the shared expert's chain.
    dead = [gate_add, alias, experts, shared_out, activation, activation_replay.args[1]]
    # The shared expert reads a clone of the block input, which nothing else reads.
    if "clone" in str(shared_in.target):
        dead.append(shared_in)
    for node in dead:
        if not node.users:
            graph.erase_node(node)

    return True


def _lowm_linear_or(
    layer: torch.nn.Module, x: torch.Tensor, bias, *, original: Callable
):
    if (
        bias is None
        and x.dim() == 2
        and x.shape[0] <= lowm_moe.LINEAR_MAX_ROWS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    ):
        return lowm_moe.lowm_linear(x, layer.weight, layer.weight_scale_inv)

    return original(layer, x, bias)


def _lowm_linear(
    graph: fx.Graph, nodes: list[fx.Node], decoder: torch.nn.Module
) -> bool:
    """Block-FP8 `LinearMethod.apply(layer, x, None)` -> sm90 lowm_linear at few rows."""
    (linear,) = nodes
    replay = linear.meta[META_REPLAY]
    layers = [arg for arg in replay.args if isinstance(arg, torch.nn.Module)]
    if len(layers) != 1 or len(replay.args) != 3 or replay.kwargs:
        return False

    (layer,) = layers
    if replay.args[0] is not layer or replay.args[2] is not None:
        return False
    method = layer.quant_method
    if not isinstance(method, Fp8LinearMethod) or not method.block_quant:
        return False
    if not lowm_moe.linear_admits(
        weight=layer.weight, weight_scale=layer.weight_scale_inv
    ):
        return False

    kernel = _insert_kernel(
        graph=graph,
        before=linear,
        # fx names a node after its target's __name__, which a bare partial lacks.
        function=functools.update_wrapper(
            functools.partial(_lowm_linear_or, original=replay.function),
            _lowm_linear_or,
        ),
        args=replay.args,
        kwargs={},
    )
    _replace(graph=graph, old=linear, new=kernel)

    return True


# The helper `layer_boundary.ops.attn_tp_reduce_scatter` reduces through.
_BOUNDARY_REDUCE_SCATTER = "in attn_tp_reduce_scatter_tensor"


def _sp_reduce_scatter(tensor: torch.Tensor) -> torch.Tensor:
    output = get_parallel().attn_tp_group.sm90_sp_comm.try_reduce_scatter(tensor)
    assert output is not None, "the SP workspace refused a shape the rewrite admitted"
    return output


def _build_sp_collectives() -> bool:
    """Collective: every rank of the attention TP group has to call it together."""
    group = get_parallel().attn_tp_group
    group.init_sm90_sp_comm()
    return group.sm90_sp_comm is not None


def _sp_admits(tensor: fx.Node) -> bool:
    # SM90SequenceParallel._blocks: BF16 [rows, 4096], rows a multiple of 4 below 4096.
    rows, width = (int(dim) for dim in tensor.meta[META_SHAPE])
    return (
        tensor.meta[META_DTYPE] == "torch.bfloat16"
        and width == 4096
        and 4 <= rows < 4096
        and rows % 4 == 0
    )


def _sp_collectives(
    graph: fx.Graph, nodes: list[fx.Node], decoder: torch.nn.Module
) -> bool:
    """NCCL reduce-scatter into this rank's shard -> the SP workspace's kernel.

    The all-gather needs no rewrite: `GroupCoordinator.all_gather_into_tensor`
    takes the SP workspace by itself once it is built.
    """
    (collective,) = nodes
    group, shard, hidden_states = collective.meta[META_REPLAY].args
    # Only the layer boundary's reduce-scatter takes the workspace in the model;
    # the DP gather keeps NCCL, whose sum order the workspace does not reproduce.
    if _BOUNDARY_REDUCE_SCATTER not in collective.meta[META_SOURCE]:
        return False
    if group is not get_parallel().attn_tp_group or not _sp_admits(hidden_states):
        return False

    # The shard is a view of the input, so the capture saw both of them written.
    written = [user for user in collective.users if user.target is mutated_arg]
    rereads = [
        user
        for write in written
        for user in write.users
        if user.target is view_after_mutation
    ]
    shard_shape = shard.meta[META_SHAPE]
    direct_readers = [
        user
        for write in written
        if write.meta[META_SHAPE] != shard_shape
        for user in write.users
        if user not in rereads
    ]
    # Only the shard may be read after the write; the kernel leaves the input alone.
    # Without a recorded write there is nothing to hand the kernel's output to.
    if (
        not written
        or direct_readers
        or any(reread.meta[META_SHAPE] != shard_shape for reread in rereads)
    ):
        return False

    kernel = _insert_kernel(
        graph=graph,
        before=collective,
        function=_sp_reduce_scatter,
        args=(hidden_states,),
        kwargs={},
    )
    kernel.meta[META_SHAPE] = shard_shape
    for reread in dict.fromkeys(rereads):
        _replace(graph=graph, old=reread, new=kernel)
    for write in written:
        _replace(graph=graph, old=write, new=kernel)
    graph.erase_node(collective)

    return True


def _referenced(node: fx.Node) -> list[fx.Node]:
    """Every node `node` reads, through its graph arguments or its replay call."""
    replay = node.meta.get(META_REPLAY)
    through_replay = _nodes_in((replay.args, replay.kwargs)) if replay else []
    return list(dict.fromkeys([*node.all_input_nodes, *through_replay]))


def _nodes_in(template) -> list[fx.Node]:
    if isinstance(template, fx.Node):
        return [template]
    if isinstance(template, (tuple, list)):
        return [node for item in template for node in _nodes_in(item)]
    if isinstance(template, dict):
        return [node for item in template.values() for node in _nodes_in(item)]

    return []


def _producers_until(*, outputs: list[fx.Node], stop: fx.Node) -> list[fx.Node]:
    """The calls that turn `stop` into `outputs`, in graph order."""
    found: dict[fx.Node, None] = {}
    pending = list(outputs)
    while pending:
        node = pending.pop()
        if node is stop or node in found or node.op != "call_function":
            continue
        found[node] = None
        pending.extend(_referenced(node))

    order = {node: index for index, node in enumerate(stop.graph.nodes)}
    return sorted(found, key=order.__getitem__)


def _mimo_qkv_fusable(attention: MiMoV2Attention) -> bool:
    # The shape the kernel is written for; see `MiMoV2Attention.use_fused_qkv`.
    rotary = attention.rotary_emb
    return (
        type(rotary) is RotaryEmbedding
        and attention.head_dim == 192
        and attention.v_head_dim == 128
        and rotary.rotary_dim == 64
        and rotary.is_neox_style
        and not rotary._force_native
    )


def _fused_qkv(attention: MiMoV2Attention, qkv: torch.Tensor, positions: torch.Tensor):
    attention.rotary_emb._match_cos_sin_cache_dtype(qkv)
    folded = attention.v_scale is None or attention.v_scale_folded
    return mimo_rope_scale_qkv(
        qkv,
        positions,
        attention.rotary_emb.cos_sin_cache,
        attention.num_heads,
        attention.num_kv_heads,
        1.0 if folded else attention.v_scale,
    )


def _rope_scale_qkv(
    graph: fx.Graph, nodes: list[fx.Node], decoder: torch.nn.Module
) -> bool:
    """QKV split + RoPE + V scale -> one `mimo_rope_scale_qkv` launch.

    Everything between the packed QKV projection and the attention call is
    replaced, so the rewrite is anchored on that call's own q, k and v.
    """
    (rope,) = nodes
    ordered = list(graph.nodes)
    position = ordered.index(rope)
    attention_call = next(
        (node for node in ordered[position:] if node.target is attention_region), None
    )
    projection = next(
        (
            node
            for node in reversed(ordered[:position])
            if node.meta.get(META_MODULE_PATH, "").endswith(".qkv_proj")
            and node.meta.get(META_KIND) == KIND_REGION
        ),
        None,
    )
    if attention_call is None or projection is None:
        return False

    attention = decoder.get_submodule(
        attention_call.meta[META_MODULE_PATH].rsplit(".", 1)[0]
    )
    replay = attention_call.meta[META_REPLAY]
    old_qkv = list(replay.args[1:4])
    positions = [
        node for node in _referenced(rope) if node.meta.get(META_DTYPE) == "torch.int64"
    ]
    if (
        not isinstance(attention, MiMoV2Attention)
        or not _mimo_qkv_fusable(attention)
        or not all(isinstance(node, fx.Node) for node in old_qkv)
        or len(positions) != 1
        or projection.meta[META_DTYPE] != "torch.bfloat16"
    ):
        return False

    replaced = _producers_until(outputs=old_qkv, stop=projection)
    inside = set(replaced) | {attention_call}
    # The old calls write Q and K in place; one that something else still reads
    # cannot be removed, and leaving it would rotate the projection twice.
    if any(
        reader not in inside
        for reader in graph.nodes
        if any(node in replaced for node in _referenced(reader))
    ):
        return False

    kernel = _insert_kernel(
        graph=graph,
        before=attention_call,
        function=_fused_qkv,
        args=(attention, projection, positions[0]),
        kwargs={},
    )
    kernel.meta.pop(META_SHAPE, None)
    with graph.inserting_before(attention_call):
        fused = [
            graph.call_function(operator.getitem, (kernel, index)) for index in range(3)
        ]
    attention_call.meta[META_REPLAY] = msgspec.structs.replace(
        replay, args=(replay.args[0], *fused, *replay.args[4:])
    )
    attention_call.args = tuple(
        fused[old_qkv.index(arg)] if arg in old_qkv else arg
        for arg in attention_call.args
    )
    for node in reversed(replaced):
        graph.erase_node(node)

    return True


def _use_fused_qkv_eagerly(decoder: torch.nn.Module) -> None:
    for module in decoder.modules():
        if isinstance(module, MiMoV2Attention):
            module.use_fused_qkv = _mimo_qkv_fusable(module)


REWRITERS: dict[str, Rewriter] = {
    "mimo.rope_scale_qkv": _rope_scale_qkv,
    "mimo.tiny_router": _tiny_router,
    "mimo.sp_collectives": _sp_collectives,
    "qwen3_5.tiny_router": _linear_router,
    "qwen3_5.lowm_moe": _lowm_moe,
    "qwen3_5.lowm_in": _lowm_linear,
    "qwen3_5.lowm_out": _lowm_linear,
    "qwen3_5.lowm_se": _lowm_linear,
}

# Unit -> prepares what its kernels need; False leaves the unit out.
BUILDERS: dict[str, Callable[[], bool]] = {
    "mimo.sp_collectives": _build_sp_collectives,
    "qwen3_5.lowm_moe": lowm_moe.build,
    "qwen3_5.lowm_in": lowm_moe.build,
    "qwen3_5.lowm_out": lowm_moe.build,
    "qwen3_5.lowm_se": lowm_moe.build,
}


def _use_tiny_router_eagerly(decoder: torch.nn.Module) -> None:
    for module in decoder.modules():
        if isinstance(module, MoEGate):
            module._use_tiny_router = True


# Unit -> switches the model's own forward to the unit's hand-wired path, so that
# a verification compares the rewritten graph with the same kernels.
EAGER_SWITCHES: dict[str, Callable[[torch.nn.Module], None]] = {
    "mimo.rope_scale_qkv": _use_fused_qkv_eagerly,
    "mimo.tiny_router": _use_tiny_router_eagerly,
}


def apply_units(
    *,
    capture: Capture,
    context: Context,
    decoder: torch.nn.Module,
    allowed: Optional[frozenset[str]] = None,
) -> tuple[Capture, list[Match]]:
    """Rewrite every eligible match that has a rewriter; returns the matches taken.

    `allowed` restricts the rewrite to the named units, for bisecting.
    """
    record = graph_record(graph=capture.graph, phase=capture.phase, index=0, guards=[])
    mapping = map_graph(capture="in-process", graph=record, context=context)
    by_name = {node.name: node for node in capture.graph.nodes}
    taken = []

    built: dict[str, bool] = {}
    for match in mapping.matches:
        rewriter = REWRITERS.get(match.unit)
        if rewriter is None or match.status is not Status.ELIGIBLE:
            continue
        if allowed is not None and match.unit not in allowed:
            continue
        if match.unit not in built:
            built[match.unit] = BUILDERS.get(match.unit, lambda: True)()
        if not built[match.unit]:
            continue
        if rewriter(capture.graph, [by_name[name] for name in match.nodes], decoder):
            taken.append(match)

    capture.graph.lint()
    return capture, taken
