import enum
import operator
import time
from typing import Any, Callable, Optional

import msgspec
import torch
from torch import fx

from sglang.srt.debug_utils.graph_capture.ir import (
    META_CHECKSUM,
    META_REPLAY,
    META_SOURCE,
    target_name,
)
from sglang.srt.debug_utils.graph_capture.orphan_paths import (
    OrphanPath,
    find_paths,
    follow,
)
from sglang.srt.debug_utils.graph_capture.tracer import (
    Capture,
    DispatchTracer,
    ForwardBatchSlot,
    checksum,
    forward_inputs,
    is_uninitialised_allocation,
    same_tensor,
    view_after_mutation,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_global_dp_buffer_len,
    get_local_dp_buffer_len,
    is_dp_max_padding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# What one captured graph is valid for: the forward mode, the shape of every tensor
# input, and the host-side values the forward reads.
Signature = tuple

_HOST_SCALARS = (bool, int, float, str, enum.Enum, type(None))


def _host_value(value: Any) -> Any:
    """`value` in hashable form if it is a host scalar or a flat list of them."""
    if isinstance(value, _HOST_SCALARS):
        return value
    if isinstance(value, (list, tuple)) and all(
        isinstance(item, _HOST_SCALARS) for item in value
    ):
        return tuple(value)

    return _NOT_HOST_VALUE


_NOT_HOST_VALUE = object()

# Forward mode name -> capture phase, named as `StepMode` values.
_PHASES = {"DECODE": "decode", "TARGET_VERIFY": "target_verify"}


def signature(*, args: tuple, kwargs: dict) -> Signature:
    forward_batch = _forward_batch(args=args, kwargs=kwargs)
    shapes = tuple(
        (name, tuple(tensor.shape))
        for name, tensor in forward_inputs(args=args, kwargs=kwargs).items()
    )
    # Host values decide buffer sizes and branches inside the forward, so two
    # batches with equal tensor shapes can still run different graphs: the DP
    # buffers, for one, are sized from the other DP ranks' token counts.
    host_fields = tuple(
        (name, frozen)
        for name, value in vars(forward_batch).items()
        if (frozen := _host_value(value)) is not _NOT_HOST_VALUE
    )
    dp_buffers = (
        get_global_dp_buffer_len(),
        get_local_dp_buffer_len(),
        is_dp_max_padding(),
        _host_value(get_dp_global_num_tokens()),
    )

    return forward_batch.forward_mode.name, shapes, host_fields, dp_buffers


def _orphan_roots(*, args: tuple, kwargs: dict) -> dict[str, Any]:
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return {
        "attn_backend": get_attn_backend(),
        "forward_batch": _forward_batch(args=args, kwargs=kwargs),
    }


def _forward_batch(*, args: tuple, kwargs: dict) -> ForwardBatch:
    return next(
        value for value in (*args, *kwargs.values()) if isinstance(value, ForwardBatch)
    )


def _resolve(template: Any, values: dict[fx.Node, Any], forward_batch: ForwardBatch):
    if isinstance(template, fx.Node):
        return values[template]
    if template is ForwardBatchSlot:
        return forward_batch
    if isinstance(template, (tuple, list)):
        return type(template)(
            _resolve(item, values, forward_batch) for item in template
        )
    if isinstance(template, dict):
        return {
            key: _resolve(item, values, forward_batch) for key, item in template.items()
        }

    return template


def _nodes_in(template: Any) -> list[fx.Node]:
    if isinstance(template, fx.Node):
        return [template]
    if isinstance(template, (tuple, list)):
        return [node for item in template for node in _nodes_in(item)]
    if isinstance(template, dict):
        return [node for item in template.values() for node in _nodes_in(item)]

    return []


class _SymmetricMemory:
    """Keeps the allocator on the pool of the group the current step ran under."""

    def __init__(self):
        self._group: Optional[GroupCoordinator] = None
        self._context = None

    def switch(self, group: Optional[GroupCoordinator]) -> None:
        if group is self._group:
            return

        if self._context is not None:
            self._context.__exit__(None, None, None)
        self._group = group
        self._context = use_symmetric_memory(group) if group is not None else None
        if self._context is not None:
            self._context.__enter__()


class _Stream:
    """Keeps the current CUDA stream on the one the current step ran on."""

    def __init__(self):
        self._stream: Optional[torch.cuda.Stream] = None
        self._context = None

    def switch(self, stream: Optional[torch.cuda.Stream]) -> None:
        if stream is self._stream:
            return

        if self._context is not None:
            self._context.__exit__(None, None, None)
        self._stream = stream
        self._context = torch.cuda.stream(stream) if stream is not None else None
        if self._context is not None:
            self._context.__enter__()


class _Step(msgspec.Struct, frozen=True, kw_only=True):
    node: fx.Node
    function: Callable
    args: tuple
    kwargs: dict
    # `args` as (tag, item) pairs when no item is nested; see `_flat`.
    flat_args: Optional[list[tuple[int, Any]]]
    symmetric_memory_group: Optional[GroupCoordinator]
    stream: Optional[torch.cuda.Stream]
    # Values no later step reads, dropped so that memory peaks as in eager mode.
    dead_after: tuple[fx.Node, ...]


class ReplayProgram:
    """A captured graph compiled into a flat list of calls on real tensors."""

    def __init__(self, *, capture: Capture, decoder: torch.nn.Module):
        self._orphans = capture.orphans
        # Orphan name -> where the forward's per-step objects hold it; see bind_orphans.
        self._orphan_paths: dict[str, OrphanPath] = {}
        self._inputs: list[fx.Node] = []
        self._attrs: dict[fx.Node, torch.Tensor] = {}
        self._output: Any = None
        calls = []

        for node in capture.graph.nodes:
            if node.op == "placeholder":
                self._inputs.append(node)
            elif node.op == "get_attr":
                self._attrs[node] = operator.attrgetter(node.target)(decoder)
            elif node.op == "output":
                self._output = node.args[0]
            else:
                calls.append(self._call(node))

        self.num_recorded_calls = len(calls)
        calls = _without_dead(calls=calls, output=self._output)
        self._steps = _with_liveness(calls=calls, output=self._output)

    @staticmethod
    def _call(node: fx.Node) -> tuple:
        replay = node.meta.get(META_REPLAY)
        if replay is None:
            return node, node.target, node.args, node.kwargs, None, None

        return (
            node,
            replay.function,
            replay.args,
            replay.kwargs,
            replay.symmetric_memory_group,
            replay.stream,
        )

    @property
    def num_calls(self) -> int:
        return len(self._steps)

    def run(self, *args, **kwargs) -> Any:
        forward_batch = _forward_batch(args=args, kwargs=kwargs)
        values = self._initial_values(args=args, kwargs=kwargs)

        allocating_for = _SymmetricMemory()
        running_on = _Stream()
        for step in self._steps:
            allocating_for.switch(step.symmetric_memory_group)
            running_on.switch(step.stream)
            if step.flat_args is not None:
                call_args = [
                    values[item]
                    if tag == _VALUE
                    else item
                    if tag == _CONSTANT
                    else forward_batch
                    for tag, item in step.flat_args
                ]
            else:
                call_args = _resolve(step.args, values, forward_batch)
            if step.kwargs:
                values[step.node] = step.function(
                    *call_args, **_resolve(step.kwargs, values, forward_batch)
                )
            else:
                values[step.node] = step.function(*call_args)
            for dead in step.dead_after:
                del values[dead]
        allocating_for.switch(None)
        running_on.switch(None)

        return _resolve(self._output, values, forward_batch)

    def bind_orphans(self, *, args: tuple, kwargs: dict) -> int:
        """Re-read orphans from where the traced forward found them, not by identity;
        returns how many have such a path."""
        self._orphan_paths = find_paths(
            orphans=self._orphans, roots=_orphan_roots(args=args, kwargs=kwargs)
        )
        return len(self._orphan_paths)

    def _orphan(self, *, name: str, roots: Optional[dict[str, Any]]) -> torch.Tensor:
        traced = self._orphans[name]
        if roots is None or name not in self._orphan_paths:
            return traced
        live = follow(roots=roots, path=self._orphan_paths[name])
        if live is None or live.shape != traced.shape or live.dtype != traced.dtype:
            return traced
        return live

    def _initial_values(self, *, args: tuple, kwargs: dict) -> dict[fx.Node, Any]:
        inputs = forward_inputs(args=args, kwargs=kwargs)
        roots = _orphan_roots(args=args, kwargs=kwargs) if self._orphan_paths else None
        values: dict[fx.Node, Any] = dict(self._attrs)
        for node in self._inputs:
            values[node] = (
                self._orphan(name=node.target, roots=roots)
                if node.target in self._orphans
                else inputs[node.target]
            )

        return values

    def run_against(
        self, *, reference: Optional[Capture], args: tuple, kwargs: dict
    ) -> tuple[Any, list[str]]:
        """Replay; with a traced eager run of the same forward as `reference`,
        also name the first nodes whose values differ from it."""
        expected = _checksums(reference) if reference is not None else {}
        diverged: list[str] = []
        forward_batch = _forward_batch(args=args, kwargs=kwargs)
        values = self._initial_values(args=args, kwargs=kwargs)

        allocating_for = _SymmetricMemory()
        running_on = _Stream()
        for step in self._steps:
            allocating_for.switch(step.symmetric_memory_group)
            running_on.switch(step.stream)
            values[step.node] = step.function(
                *_resolve(step.args, values, forward_batch),
                **_resolve(step.kwargs, values, forward_batch),
            )
            if reference is not None and is_uninitialised_allocation(step.function):
                values[step.node].zero_()
            if len(diverged) < _MAX_DIVERGED and step.node.name in expected:
                value = values[step.node]
                if (
                    isinstance(value, torch.Tensor)
                    and checksum(value) != expected[step.node.name]
                ):
                    diverged.append(
                        f"{step.node.name} = {step.node.target} "
                        f"at {step.node.meta.get(META_SOURCE)}"
                    )
            for dead in step.dead_after:
                del values[dead]
        allocating_for.switch(None)
        running_on.switch(None)

        return _resolve(self._output, values, forward_batch), diverged


_MAX_DIVERGED = 6


def _checksums(capture: Capture) -> dict[str, float]:
    return {
        node.name: node.meta[META_CHECKSUM]
        for node in capture.graph.nodes
        if META_CHECKSUM in node.meta
    }


def baked_arguments(capture: Capture) -> dict[str, int]:
    """What each region call holds besides graph values: objects by reference and
    host numbers. Anything here that follows the batch makes a replay stale."""
    counts: dict[str, int] = {}

    def visit(target: str, value: Any) -> None:
        if isinstance(value, fx.Node) or value is ForwardBatchSlot or value is None:
            return
        if isinstance(value, (tuple, list)):
            for item in value:
                visit(target, item)
            return
        if isinstance(value, dict):
            for item in value.values():
                visit(target, item)
            return

        shown = (
            repr(value)
            if isinstance(value, (int, float, str))
            else type(value).__name__
        )
        key = f"{target}: {shown[:60]}"
        counts[key] = counts.get(key, 0) + 1

    for node in capture.graph.nodes:
        replay = node.meta.get(META_REPLAY)
        if replay is None or "aten." in str(node.target):
            continue
        visit(target_name(replay.function), (replay.args, replay.kwargs))

    return counts


_VALUE, _CONSTANT, _FORWARD_BATCH = 0, 1, 2
_PURE_FUNCTIONS = (operator.getitem, same_tensor, view_after_mutation)


def _flat(template: tuple) -> Optional[list[tuple[int, Any]]]:
    """Positional arguments tagged for a loop-free lookup, if none is a container."""
    flat = []
    for item in template:
        if isinstance(item, (tuple, list, dict)):
            return None
        if isinstance(item, fx.Node):
            flat.append((_VALUE, item))
        elif item is ForwardBatchSlot:
            flat.append((_FORWARD_BATCH, item))
        else:
            flat.append((_CONSTANT, item))

    return flat


def _is_pure(function: Callable) -> bool:
    if isinstance(function, torch._ops.OpOverload):
        return not function._schema.is_mutable

    return function in _PURE_FUNCTIONS


def _without_dead(*, calls: list[tuple], output: Any) -> list[tuple]:
    """Drop calls nothing reads and that write nothing: mostly views the eager
    code took and then did not use."""
    needed = set(_nodes_in(output))
    kept = []

    for call in reversed(calls):
        node, function, args, kwargs, _, _ = call
        if node not in needed and _is_pure(function):
            continue
        needed.update(_nodes_in((args, kwargs)))
        kept.append(call)

    return kept[::-1]


def _with_liveness(*, calls: list[tuple], output: Any) -> list[_Step]:
    last_reader: dict[fx.Node, int] = {}
    for index, (_, _, args, kwargs, _, _) in enumerate(calls):
        for read in _nodes_in((args, kwargs)):
            last_reader[read] = index

    kept = set(_nodes_in(output))
    produced = {node for node, _, _, _, _, _ in calls}
    dead_at: dict[int, list[fx.Node]] = {}
    for index, (node, _, _, _, _, _) in enumerate(calls):
        if node not in kept and node not in last_reader:
            dead_at.setdefault(index, []).append(node)
    for read, index in last_reader.items():
        if read in produced and read not in kept:
            dead_at.setdefault(index, []).append(read)

    return [
        _Step(
            node=node,
            function=function,
            args=args,
            kwargs=kwargs,
            flat_args=_flat(args),
            symmetric_memory_group=group,
            stream=stream,
            dead_after=tuple(dead_at.get(index, ())),
        )
        for index, (node, function, args, kwargs, group, stream) in enumerate(calls)
    ]


def _tensors(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return [tensor for item in value for tensor in _tensors(item)]

    return []


def _max_abs_difference(ours: list[torch.Tensor], theirs: list[torch.Tensor]) -> float:
    return max(
        (
            (a.float() - b.float()).abs().max().item()
            for a, b in zip(ours, theirs, strict=True)
            if a.numel() > 0
        ),
        default=0.0,
    )


def _valid_rows(forward_batch: ForwardBatch) -> Optional[int]:
    # Rows past the local token count are padding that holds uninitialised memory.
    if forward_batch.num_token_non_padded is None:
        return None

    return int(forward_batch.num_token_non_padded)


class Comparison(msgspec.Struct, frozen=True, kw_only=True):
    phase: str
    # Compared rows; padding rows are left out.
    rows: int
    bitwise_equal: bool
    max_abs_difference: float
    # The same measure between two eager runs; above zero the forward itself is
    # not repeatable and bitwise equality cannot be expected of a replay.
    eager_rerun_difference: float
    # Forward inputs the eager run wrote in place, restored before the replay.
    inputs_written: list[str]
    # The first replayed nodes whose value differs from the eager run's.
    diverged: list[str]


class ReplayingForward:
    """Decoder forward that captures a graph per signature and replays it on a hit.

    With `verify`, a hit runs the eager forward first and the replay second on
    the same inputs, records how they differ, and returns the eager result.
    """

    def __init__(
        self,
        *,
        tracer: DispatchTracer,
        decoder: torch.nn.Module,
        verify: bool,
        transform: Optional[Callable[[Capture], Capture]] = None,
        modes: Optional[frozenset[str]] = None,
        timed: bool = True,
    ):
        self._tracer = tracer
        self._decoder = decoder
        self._verify = verify
        self._transform = transform
        # Forward modes to replay; the others always run the decoder's own forward.
        self._modes = modes
        # Timing synchronises the device, which a CUDA graph capture forbids.
        self._timed = timed
        # Path taken -> number of forwards, for a serving run's summary.
        self.path_counts: dict[str, int] = {}
        self._programs: dict[Signature, ReplayProgram] = {}
        # Signatures seen once: the first forward does one-off lazy setup, such as
        # casting the RoPE table, that must not be baked into the graph.
        self._warmed_up: set[Signature] = set()
        # While off, every forward is the decoder's own; for an eager baseline.
        self.enabled = True
        # Phase -> `baked_arguments` of the graph captured for it.
        self.baked: dict[str, dict[str, int]] = {}
        # Phase -> (calls recorded, calls left after dropping the dead ones).
        self.program_sizes: dict[str, tuple[int, int]] = {}
        # (phase, path taken, seconds) of every forward, GPU work included.
        self.timings: list[tuple[str, str, float]] = []
        self.comparisons: list[Comparison] = []
        # (eager, replay) output tensors of every verified forward, on the CPU.
        self.outputs: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []

    def __call__(self, *args, **kwargs) -> Any:
        if not self._timed:
            path, output = self._forward(args=args, kwargs=kwargs)
            self.path_counts[path] = self.path_counts.get(path, 0) + 1
            return output

        torch.cuda.synchronize()
        start = time.perf_counter()
        path, output = self._forward(args=args, kwargs=kwargs)
        torch.cuda.synchronize()
        self.timings.append((self._tracer.phase, path, time.perf_counter() - start))

        return output

    def _forward(self, *, args: tuple, kwargs: dict) -> tuple[str, Any]:
        mode = _forward_batch(args=args, kwargs=kwargs).forward_mode.name
        if not self.enabled or (self._modes is not None and mode not in self._modes):
            return "eager", self._tracer.eager(*args, **kwargs)

        key = signature(args=args, kwargs=kwargs)
        program = self._programs.get(key)

        # Recording compares bytes on the host, which a capture cannot contain.
        if program is None and torch.cuda.is_current_stream_capturing():
            return "eager", self._tracer.eager(*args, **kwargs)

        if program is None and key not in self._warmed_up:
            self._warmed_up.add(key)
            return "warmup", self._tracer.eager(*args, **kwargs)

        if program is None:
            self._tracer.phase = _PHASES.get(mode, "prefill")
            output = self._tracer.trace(*args, **kwargs)
            capture = self._tracer.captures[-1]
            if self._transform is not None:
                capture = self._transform(capture)
            program = ReplayProgram(capture=capture, decoder=self._decoder)
            program.bind_orphans(args=args, kwargs=kwargs)
            self._programs[key] = program
            self.baked[capture.phase] = baked_arguments(capture)
            self.program_sizes[capture.phase] = (
                program.num_recorded_calls,
                program.num_calls,
            )
            return "capture", output

        if not self._verify:
            return "replay", program.run(*args, **kwargs)

        return "verify", self._run_both(program=program, args=args, kwargs=kwargs)

    def _run_both(self, *, program: ReplayProgram, args: tuple, kwargs: dict) -> Any:
        inputs = forward_inputs(args=args, kwargs=kwargs)
        before = {name: tensor.clone() for name, tensor in inputs.items()}
        eager, reference = self._tracer.trace_unrecorded(
            args=args, kwargs=kwargs, checksums=True
        )
        valid_rows = _valid_rows(_forward_batch(args=args, kwargs=kwargs))
        expected = [tensor[:valid_rows].clone() for tensor in _tensors(eager)]
        inputs_written = [
            name
            for name, tensor in inputs.items()
            if not torch.equal(before[name], tensor)
        ]
        # The replay has to start from what the eager run was given.
        for name in inputs_written:
            inputs[name].copy_(before[name])

        replayed, diverged = program.run_against(
            reference=reference, args=args, kwargs=kwargs
        )
        actual = [tensor[:valid_rows].clone() for tensor in _tensors(replayed)]

        # Control: how far a second eager run of the same forward is from the first.
        for name in inputs_written:
            inputs[name].copy_(before[name])
        repeated = [
            tensor[:valid_rows]
            for tensor in _tensors(self._tracer.eager(*args, **kwargs))
        ]
        self.outputs.append(
            ([tensor.cpu() for tensor in expected], [tensor.cpu() for tensor in actual])
        )
        self.comparisons.append(
            Comparison(
                phase=self._tracer.phase,
                rows=expected[0].shape[0],
                bitwise_equal=all(
                    torch.equal(ours, theirs)
                    for ours, theirs in zip(actual, expected, strict=True)
                ),
                max_abs_difference=_max_abs_difference(actual, expected),
                eager_rerun_difference=_max_abs_difference(repeated, expected),
                inputs_written=inputs_written,
                diverged=diverged,
            )
        )

        return eager
