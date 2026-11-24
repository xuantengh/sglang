import inspect
import operator
from collections import Counter
from typing import Optional

import msgspec
from torch import fx

# Keys a tracer sets on fx.Node.meta; the record below is built only from these.
META_KIND = "capture_kind"
META_MODULE_PATH = "capture_module_path"
META_MODULE_TYPE = "capture_module_type"
META_SOURCE = "capture_source"
META_SHAPE = "capture_shape"
META_DTYPE = "capture_dtype"
# In-process only: how a replay re-runs the node (tracer.ReplayCall).
META_REPLAY = "capture_replay"
# In-process only: sum of the value when the node was recorded, to localise a
# replay that diverges.
META_CHECKSUM = "capture_checksum"

KIND_INPUT = "input"
KIND_ORPHAN = "orphan"
KIND_REGION = "region"

_MAX_ATTR_REPR = 200


class NodeRecord(msgspec.Struct, frozen=True, omit_defaults=True):
    name: str
    op: str
    target: str
    inputs: list[str] = []
    attrs: dict[str, str] = {}
    kind: Optional[str] = None
    module_path: Optional[str] = None
    module_type: Optional[str] = None
    source: Optional[str] = None
    shape: Optional[list[str]] = None
    dtype: Optional[str] = None


class GraphRecord(msgspec.Struct, frozen=True, kw_only=True):
    phase: str
    index: int
    num_nodes: int
    # Tensors that reached an operator without a recorded producer; each one
    # marks a kernel call the tracer could not see.
    num_orphans: int
    # Tensor results nothing reads. A kernel's output going unread usually means
    # its consumer was an in-place write the tracer could not see.
    unused_results: list[str] = []
    target_histogram: dict[str, int]
    guards: list[str]
    nodes: list[NodeRecord]


class CaptureRecord(msgspec.Struct, frozen=True):
    model_path: str
    torch_version: str
    mode: str
    graphs: list[GraphRecord]
    # Dynamo's reason text -> number of occurrences; empty for dispatch tracing.
    graph_breaks: dict[str, int]


def target_name(target) -> str:
    if isinstance(target, str):
        return target

    function = target.__func__ if inspect.ismethod(target) else target
    if inspect.isfunction(function):
        return f"{function.__module__}.{function.__qualname__}"

    return str(target)


def _node_record(node: fx.Node) -> NodeRecord:
    attrs = {
        key: repr(value)[:_MAX_ATTR_REPR]
        for key, value in node.kwargs.items()
        if not isinstance(value, fx.Node)
    }

    return NodeRecord(
        name=node.name,
        op=node.op,
        target=target_name(node.target),
        inputs=[arg.name for arg in node.all_input_nodes],
        attrs=attrs,
        kind=node.meta.get(META_KIND),
        module_path=node.meta.get(META_MODULE_PATH),
        module_type=node.meta.get(META_MODULE_TYPE),
        source=node.meta.get(META_SOURCE),
        shape=node.meta.get(META_SHAPE),
        dtype=node.meta.get(META_DTYPE),
    )


def graph_record(
    *, graph: fx.Graph, phase: str, index: int, guards: list[str]
) -> GraphRecord:
    nodes = [_node_record(node) for node in graph.nodes]
    histogram = Counter(
        node.target
        for node in nodes
        if node.op not in ("placeholder", "output", "get_attr")
    )

    unused_results = [
        node.name
        for node in graph.nodes
        if node.op == "call_function"
        and node.target is not operator.getitem
        and not node.users
        and META_SHAPE in node.meta
    ]

    return GraphRecord(
        phase=phase,
        index=index,
        num_nodes=len(nodes),
        num_orphans=sum(node.kind == KIND_ORPHAN for node in nodes),
        unused_results=unused_results,
        target_histogram=dict(histogram.most_common()),
        guards=guards,
        nodes=nodes,
    )


def write_capture(*, record: CaptureRecord, path: str) -> None:
    with open(path, "wb") as f:
        f.write(msgspec.json.format(msgspec.json.encode(record), indent=1))
