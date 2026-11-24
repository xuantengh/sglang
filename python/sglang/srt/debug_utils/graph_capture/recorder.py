import os
from typing import Callable

import torch
from torch import fx
from torch._dynamo.utils import counters
from torch._guards import TracingContext

from sglang.srt.debug_utils.graph_capture.ir import (
    META_DTYPE,
    META_MODULE_PATH,
    META_MODULE_TYPE,
    META_SHAPE,
    META_SOURCE,
    CaptureRecord,
    GraphRecord,
    graph_record,
    write_capture,
)


def _current_guards() -> list[str]:
    context = TracingContext.try_get()
    if context is None:
        return []

    return sorted(
        f"{guard.name} [{guard.create_fn_name()}]"
        for guard in context.guards_context.dynamo_guards
    )


def _annotate(node: fx.Node) -> None:
    stack = node.meta.get("nn_module_stack")
    if stack:
        path, module_type = list(stack.values())[-1]
        node.meta[META_MODULE_PATH] = path
        node.meta[META_MODULE_TYPE] = (
            f"{module_type.__module__}.{module_type.__qualname__}"
        )

    if node.stack_trace:
        frames = [
            line.strip()
            for line in node.stack_trace.splitlines()
            if line.strip().startswith("File ")
        ]
        if frames:
            node.meta[META_SOURCE] = frames[-1]

    value = node.meta.get("example_value")
    if isinstance(value, torch.Tensor):
        # str() keeps symbolic dims such as "s0" readable.
        node.meta[META_SHAPE] = [str(dim) for dim in value.shape]
        node.meta[META_DTYPE] = str(value.dtype)


class DynamoRecorder:
    """A torch.compile backend that records each captured graph and runs it as is."""

    mode = "dynamo"

    def __init__(self, *, output_dir: str):
        self.output_dir = output_dir
        self.phase = "unset"
        self._records: list[GraphRecord] = []

    def install(self, decoder: torch.nn.Module) -> None:
        decoder.forward = torch.compile(decoder.forward, backend=self, fullgraph=False)

    def __call__(self, gm: fx.GraphModule, example_inputs: list) -> Callable:
        index = len(self._records)
        for node in gm.graph.nodes:
            _annotate(node)
        self._records.append(
            graph_record(
                graph=gm.graph, phase=self.phase, index=index, guards=_current_guards()
            )
        )

        graph_path = os.path.join(self.output_dir, f"graph_{index:03d}_{self.phase}.py")
        with open(graph_path, "w") as f:
            f.write(gm.print_readable(print_output=False))

        return gm.forward

    def save(self, *, model_path: str) -> CaptureRecord:
        record = CaptureRecord(
            model_path=model_path,
            torch_version=str(torch.__version__),
            mode=self.mode,
            graphs=self._records,
            graph_breaks=dict(counters["graph_break"]),
        )
        write_capture(
            record=record, path=os.path.join(self.output_dir, "graph_meta.json")
        )

        return record
