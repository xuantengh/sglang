import inspect
import operator
import os
import sys
import weakref
from contextlib import contextmanager
from typing import Any, Callable, Optional

import msgspec
import torch
from torch import fx
from torch.nn.modules.module import (
    register_module_forward_hook,
    register_module_forward_pre_hook,
)
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.weak import WeakTensorKeyDictionary

import sglang
from sglang.srt.debug_utils.graph_capture.ir import (
    KIND_INPUT,
    KIND_ORPHAN,
    KIND_REGION,
    META_CHECKSUM,
    META_DTYPE,
    META_KIND,
    META_MODULE_PATH,
    META_MODULE_TYPE,
    META_REPLAY,
    META_SHAPE,
    META_SOURCE,
    CaptureRecord,
    GraphRecord,
    graph_record,
    write_capture,
)
from sglang.srt.distributed.device_communicators import pynccl_allocator
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

Scope = Optional[tuple[str, str]]

_FX_CONSTANT_TYPES = (
    int,
    float,
    bool,
    str,
    type(None),
    type(Ellipsis),
    slice,
    torch.dtype,
    torch.device,
    torch.layout,
    torch.memory_format,
)
_PACKAGE_DIR = os.path.dirname(os.path.abspath(sglang.__file__)) + os.sep
_OWN_DIR = os.path.dirname(os.path.abspath(__file__))
# Frames that only forward a call and would hide the model code behind it.
_SKIPPED_SOURCES = (
    _OWN_DIR,
    os.path.join(_PACKAGE_DIR, "kernels", "kernel_api_logging.py"),
)


class ForwardBatchSlot:
    """Stands in a replay call for the ForwardBatch of the forward being replayed."""


class ReplayCall(msgspec.Struct, frozen=True, kw_only=True):
    """How to re-run one node: tensors are fx.Nodes, everything else is the object
    the capture saw, held by reference."""

    function: Callable
    args: tuple
    kwargs: dict
    # The group whose symmetric-memory pool was allocating when the node ran;
    # collectives read what it allocated from their peers, so a replay must too.
    symmetric_memory_group: Optional[GroupCoordinator] = None
    # The side stream the node ran on; None is the stream the forward was entered on.
    stream: Optional[torch.cuda.Stream] = None


def _symmetric_memory_group() -> Optional[GroupCoordinator]:
    context = pynccl_allocator._active_symmetric_memory_context
    return context.group_coordinator if context is not None else None


def mutated_arg(operator_node, arg: str):
    """Graph target: the value of argument `arg` after `operator_node` wrote it."""
    raise NotImplementedError("replayed through the node's ReplayCall")


def view_after_mutation(view, *mutations):
    """Graph target: `view` re-read after `mutations` wrote memory it overlaps."""
    return view


def wait_stream(
    waiter: Optional[torch.cuda.Stream], waited: Optional[torch.cuda.Stream]
):
    """Graph target: `waiter` waits for the work queued on `waited` so far.

    None is the stream the forward was entered on, which a replay runs this node on.
    """
    current = torch.cuda.current_stream()
    (current if waiter is None else waiter).wait_stream(
        current if waited is None else waited
    )


def same_tensor(tensor):
    # A replay writes in place as the capture did, so the written tensor is the value.
    return tensor


def _user_source() -> Optional[str]:
    frame = sys._getframe(1)
    while frame is not None:
        filename = frame.f_code.co_filename
        if filename.startswith(_PACKAGE_DIR) and not filename.startswith(
            _SKIPPED_SOURCES
        ):
            relative = filename[len(_PACKAGE_DIR) :]
            return f"{relative}:{frame.f_lineno} in {frame.f_code.co_name}"
        frame = frame.f_back

    return None


def is_uninitialised_allocation(function: Callable) -> bool:
    return isinstance(function, torch._ops.OpOverload) and function._schema.name in (
        "aten::empty",
        "aten::new_empty",
        "aten::empty_like",
    )


# Elements summed per float64 chunk, so a pool-sized tensor needs no full copy.
_CHECKSUM_CHUNK = 1 << 26


def checksum(tensor: torch.Tensor) -> float:
    flat = tensor.reshape(-1)
    return sum(
        flat[start : start + _CHECKSUM_CHUNK].double().sum().item()
        for start in range(0, flat.numel(), _CHECKSUM_CHUNK)
    )


def _raw_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().reshape(-1).view(torch.uint8)


# Above this a byte copy of an argument is replaced by a checksum; a decode kernel
# takes whole KV or state pools, which do not fit twice. Arbitrary threshold.
_SNAPSHOT_COPY_LIMIT_BYTES = 256 << 20


def _snapshot(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Bytes of a small tensor, a wrapping sum of a large one, None if neither is cheap."""
    if tensor.nbytes <= _SNAPSHOT_COPY_LIMIT_BYTES:
        return _raw_bytes(tensor).clone()
    if not tensor.is_contiguous():
        return None

    # Summed as int64 words: a narrower integer view is widened into a temporary
    # several times the size of the tensor.
    flat = tensor.reshape(-1).view(torch.uint8)
    words = flat.numel() // 8 * 8

    return flat[:words].view(torch.int64).sum() + flat[words:].sum()


def _byte_range(tensor: torch.Tensor, *, first_dim: int = 0) -> tuple[int, int]:
    # Assumes non-negative strides, which is all torch produces.
    span = sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape[first_dim:], tensor.stride()[first_dim:])
    )
    start = tensor.data_ptr()

    return start, start + (span + 1) * tensor.element_size()


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False

    a_start, a_end = _byte_range(a)
    b_start, b_end = _byte_range(b)
    if a_start >= b_end or b_start >= a_end:
        return False

    # Column slices of one row-major buffer interleave without sharing bytes.
    # With a common row pitch that both rows fit in, comparing one row decides.
    if a.dim() > 1 and b.dim() > 1 and a.stride(0) == b.stride(0):
        pitch = a.stride(0) * a.element_size()
        a_start, a_end = _byte_range(a, first_dim=1)
        b_start, b_end = _byte_range(b, first_dim=1)
        if max(a_end, b_end) - min(a_start, b_start) <= pitch:
            return a_start < b_end and b_start < a_end

    return True


def _named_tensors(
    target: Callable, args: tuple, kwargs: dict
) -> dict[str, torch.Tensor]:
    try:
        bound = inspect.signature(target).bind(*args, **kwargs).arguments
    except (TypeError, ValueError):
        bound = {f"arg{index}": value for index, value in enumerate(args)} | kwargs

    named = {}
    for name, value in bound.items():
        items = value if isinstance(value, (tuple, list)) else [value]
        for index, item in enumerate(items):
            if isinstance(item, torch.Tensor):
                named[name if item is value else f"{name}_{index}"] = item

    return named


def _schema_mutated(func, args: tuple, kwargs: dict) -> dict[str, torch.Tensor]:
    mutated = {}
    for index, argument in enumerate(func._schema.arguments):
        if argument.alias_info is None or not argument.alias_info.is_write:
            continue

        value = args[index] if index < len(args) else kwargs.get(argument.name)
        if isinstance(value, torch.Tensor):
            mutated[argument.name] = value

    return mutated


class _GraphBuilder:
    """Builds one fx.Graph from the operators of a single decoder forward."""

    def __init__(self, *, attr_names: dict[int, str], checksums: bool):
        self.graph = fx.Graph()
        self.checksums = checksums
        # id(parameter or buffer) -> qualified name under the traced module.
        self.attr_names = attr_names
        self._values = WeakTensorKeyDictionary()
        # Storage address -> tensors seen on it, to find views a write makes stale.
        self._storage_users: dict[int, list[weakref.ref]] = {}
        # Tensor -> writes that hit its memory since its node was created.
        self._stale = WeakTensorKeyDictionary()
        self._first_operator: Optional[fx.Node] = None
        # Placeholder name -> the tensor no recorded operator produced.
        self.orphans: dict[str, torch.Tensor] = {}

    def add_input(self, *, name: str, tensor: torch.Tensor) -> None:
        if tensor in self._values:
            return

        node = self.graph.placeholder(name)
        self._describe(node=node, tensor=tensor, kind=KIND_INPUT, scope=None)
        self._bind(tensor, node)

    def add_operator(
        self,
        *,
        target: Callable,
        args: tuple,
        kwargs: dict,
        output: Any,
        mutated: dict[str, torch.Tensor],
        scope: Scope,
        kind: Optional[str] = None,
        call: Optional[tuple[Callable, tuple, dict]] = None,
        symmetric_memory_group: Optional[GroupCoordinator] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        node = self.graph.call_function(
            target, self._to_fx(args, scope), self._to_fx(kwargs, scope)
        )
        if self._first_operator is None:
            self._first_operator = node

        function, call_args, call_kwargs = call or (target, args, kwargs)
        # Tensors only the real call takes still need a node before they are read.
        self._to_fx((call_args, call_kwargs), scope)
        node.meta[META_REPLAY] = ReplayCall(
            function=function,
            args=self._to_replay(call_args),
            kwargs=self._to_replay(call_kwargs),
            symmetric_memory_group=symmetric_memory_group,
            stream=stream,
        )
        before_write = {name: self._values[tensor] for name, tensor in mutated.items()}
        self._bind_output(node=node, output=output, kind=kind, scope=scope)

        returned = output if isinstance(output, (tuple, list)) else [output]
        for name, tensor in mutated.items():
            # A written tensor that is also returned already has its new node.
            if any(tensor is item for item in returned):
                written = self._values[tensor]
            else:
                written = self.graph.call_function(mutated_arg, (node,), {"arg": name})
                written.meta[META_REPLAY] = ReplayCall(
                    function=same_tensor, args=(before_write[name],), kwargs={}
                )
                self._describe(node=written, tensor=tensor, kind=None, scope=scope)
                self._bind(tensor, written)
            self._mark_overlapping_views_stale(tensor=tensor, written=written)

    def lookup(self, tensor: torch.Tensor, scope: Scope) -> fx.Node:
        node = self._values.get(tensor)
        if node is not None:
            return self._refreshed(tensor=tensor, node=node, scope=scope)

        attr_name = self.attr_names.get(id(tensor))
        if attr_name is not None:
            node = self.graph.get_attr(attr_name)
            self._describe(node=node, tensor=tensor, kind=None, scope=scope)
        else:
            node = self._add_orphan(tensor, scope)

        self._bind(tensor, node)
        return node

    def finish(self, output: Any) -> None:
        self.graph.output(self._to_fx(output, None))

    def _bind(self, tensor: torch.Tensor, node: fx.Node) -> None:
        if tensor not in self._values:
            users = self._storage_users.setdefault(tensor.untyped_storage()._cdata, [])
            users.append(weakref.ref(tensor))
        self._values[tensor] = node
        # A fresh node already reflects every earlier write.
        self._stale.pop(tensor, None)

    def _mark_overlapping_views_stale(
        self, *, tensor: torch.Tensor, written: fx.Node
    ) -> None:
        users = self._storage_users.get(tensor.untyped_storage()._cdata, [])
        alive = [user for user in users if user() is not None]
        users[:] = alive

        for user in alive:
            view = user()
            if view is not tensor and _overlaps(view, tensor):
                self._stale[view] = self._stale.get(view, []) + [written]

    def _refreshed(
        self, *, tensor: torch.Tensor, node: fx.Node, scope: Scope
    ) -> fx.Node:
        writes = self._stale.pop(tensor, None)
        if not writes:
            return node

        refreshed = self.graph.call_function(view_after_mutation, (node, *writes))
        self._describe(node=refreshed, tensor=tensor, kind=None, scope=scope)
        self._values[tensor] = refreshed
        return refreshed

    def _add_orphan(self, tensor: torch.Tensor, scope: Scope) -> fx.Node:
        name = f"orphan_{len(self.orphans)}"
        self.orphans[name] = tensor

        # Placeholders have to precede the operators that read them.
        if self._first_operator is None:
            node = self.graph.placeholder(name)
        else:
            with self.graph.inserting_before(self._first_operator):
                node = self.graph.placeholder(name)

        self._describe(node=node, tensor=tensor, kind=KIND_ORPHAN, scope=scope)
        return node

    def _bind_output(
        self, *, node: fx.Node, output: Any, kind: Optional[str], scope: Scope
    ) -> None:
        if isinstance(output, torch.Tensor):
            self._describe(node=node, tensor=output, kind=kind, scope=scope)
            self._bind(output, node)
            return

        self._describe(node=node, tensor=None, kind=kind, scope=scope)
        if isinstance(output, (tuple, list)):
            for index, item in enumerate(output):
                if isinstance(item, torch.Tensor):
                    item_node = self.graph.call_function(
                        operator.getitem, (node, index)
                    )
                    self._describe(node=item_node, tensor=item, kind=None, scope=scope)
                    self._bind(item, item_node)

    def _describe(
        self,
        *,
        node: fx.Node,
        tensor: Optional[torch.Tensor],
        kind: Optional[str],
        scope: Scope,
    ) -> None:
        if kind is not None:
            node.meta[META_KIND] = kind
        if scope is not None:
            node.meta[META_MODULE_PATH], node.meta[META_MODULE_TYPE] = scope
        if tensor is not None:
            node.meta[META_SHAPE] = [str(dim) for dim in tensor.shape]
            node.meta[META_DTYPE] = str(tensor.dtype)
            if self.checksums:
                node.meta[META_CHECKSUM] = checksum(tensor)
        node.meta[META_SOURCE] = _user_source()

    def _to_fx(self, value: Any, scope: Scope) -> Any:
        if isinstance(value, torch.Tensor):
            return self.lookup(value, scope)
        if isinstance(value, (tuple, list)):
            return type(value)(self._to_fx(item, scope) for item in value)
        if isinstance(value, dict):
            return {key: self._to_fx(item, scope) for key, item in value.items()}
        if isinstance(value, _FX_CONSTANT_TYPES):
            return value

        return repr(value)

    def _to_replay(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return self._values[value]
        if isinstance(value, ForwardBatch):
            return ForwardBatchSlot
        if isinstance(value, (tuple, list)):
            return type(value)(self._to_replay(item) for item in value)
        if isinstance(value, dict):
            return {key: self._to_replay(item) for key, item in value.items()}

        return value


class Capture(msgspec.Struct, frozen=True, kw_only=True):
    """One traced forward, kept in process so that it can be replayed."""

    phase: str
    graph: fx.Graph
    orphans: dict[str, torch.Tensor]


class _RecordingMode(TorchDispatchMode):
    def __init__(self, tracer: "DispatchTracer"):
        super().__init__()
        self._tracer = tracer

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return self._tracer.run_operator(func=func, args=args, kwargs=kwargs or {})


class DispatchTracer:
    """Records the operators a decoder forward really executes as one fx.Graph.

    Operators are seen at the ATen level, after Python control flow has run, so
    one graph describes one concrete batch. Kernels that bypass the dispatcher
    are invisible; wrap them in `region` so they appear as a single node.
    """

    mode = "dispatch"

    def __init__(self, *, output_dir: str):
        self.output_dir = output_dir
        self.phase = "unset"
        self.captures: list[Capture] = []
        self._records: list[GraphRecord] = []
        self._decoder: Optional[torch.nn.Module] = None
        self._original_forward: Optional[Callable] = None
        self._attr_names: dict[int, str] = {}
        self._attr_tensors: list[torch.Tensor] = []
        self._builder: Optional[_GraphBuilder] = None
        self._module_names: dict[int, str] = {}
        self._scopes: list[tuple[str, str]] = []
        # Above zero while inside an operator or region that is one node already.
        self._opaque_depth = 0
        self._entry_stream: Optional[torch.cuda.Stream] = None
        # Stream handle -> one object per side stream, so that a replay compares by identity.
        self._side_streams: dict[int, torch.cuda.Stream] = {}

    def install(self, decoder: torch.nn.Module) -> None:
        self._module_names = {
            id(module): name for name, module in decoder.named_modules()
        }
        self._attr_names = {
            id(tensor): name for name, tensor in decoder.named_parameters()
        }
        self._attr_names.update(
            {id(tensor): name for name, tensor in decoder.named_buffers()}
        )
        # The names are keyed by id: a module that later replaces a buffer (the
        # RoPE table is recast on first use) would free the old tensor, and a
        # temporary landing on its id would be recorded as that buffer.
        self._attr_tensors = [
            *decoder.parameters(),
            *decoder.buffers(),
        ]
        self._decoder = decoder
        self._original_forward = decoder.forward

        decoder.forward = self.trace
        register_module_forward_pre_hook(self._enter_module)
        register_module_forward_hook(self._exit_module, always_call=True)

    @property
    def is_recording(self) -> bool:
        """Whether a region entered now would become a node; boundaries skip
        their bookkeeping otherwise, which is every call of a replay."""
        return self._builder is not None and self._opaque_depth == 0

    def run_operator(self, *, func: Callable, args: tuple, kwargs: dict) -> Any:
        if self._builder is None or self._opaque_depth > 0:
            return func(*args, **kwargs)

        scope = self._scope()
        symmetric_memory_group = _symmetric_memory_group()
        stream = self._side_stream()
        # A custom operator's implementation may call gated kernels itself.
        self._opaque_depth += 1
        try:
            output = func(*args, **kwargs)
        finally:
            self._opaque_depth -= 1
        # A checked run compares values, so padding rows must not be whatever
        # the allocator handed out.
        if self._builder.checksums and is_uninitialised_allocation(func):
            output.zero_()

        self._builder.add_operator(
            target=func,
            args=args,
            kwargs=kwargs,
            output=output,
            mutated=_schema_mutated(func, args, kwargs),
            scope=scope,
            symmetric_memory_group=symmetric_memory_group,
            stream=stream,
        )
        return output

    @contextmanager
    def region(
        self,
        *,
        target: Callable,
        args: tuple,
        kwargs: dict,
        call: Optional[tuple[Callable, tuple, dict]] = None,
        writes: tuple[str, ...] = (),
    ):
        """Collapse everything run inside the block into one node.

        The block appends the region's output to the yielded list. Arguments the
        region wrote are found by comparing their bytes before and after, which
        misses a write that leaves the bytes as they were (a server's warm-up
        batches are degenerate enough for that); `writes` names parameters that
        are written whatever the data. `call` is the invocation a replay makes
        when it is not `target(*args, **kwargs)`.
        """
        outputs: list[Any] = []
        if self._builder is None or self._opaque_depth > 0:
            yield outputs
            return

        scope = self._scope()
        symmetric_memory_group = _symmetric_memory_group()
        stream = self._side_stream()
        self._opaque_depth += 1
        try:
            tensors = {
                name: tensor
                for name, tensor in _named_tensors(target, args, kwargs).items()
                if id(tensor) not in self._builder.attr_names
            }
            before = {name: _snapshot(tensor) for name, tensor in tensors.items()}

            yield outputs

            mutated = {
                name: tensor
                for name, tensor in tensors.items()
                if name in writes
                or before[name] is None
                or not torch.equal(before[name], _snapshot(tensor))
            }
        finally:
            self._opaque_depth -= 1

        self._builder.add_operator(
            target=target,
            args=args,
            kwargs=kwargs,
            output=outputs[0],
            mutated=mutated,
            scope=scope,
            kind=KIND_REGION,
            call=call,
            symmetric_memory_group=symmetric_memory_group,
            stream=stream,
        )

    def save(self, *, model_path: str) -> CaptureRecord:
        record = CaptureRecord(
            model_path=model_path,
            torch_version=str(torch.__version__),
            mode=self.mode,
            graphs=self._records,
            graph_breaks={},
        )
        write_capture(
            record=record, path=os.path.join(self.output_dir, "graph_meta.json")
        )

        return record

    def eager(self, *args, **kwargs) -> Any:
        """The decoder's own forward, untraced."""
        return self._original_forward(*args, **kwargs)

    def trace(self, *args, **kwargs) -> Any:
        """Run the decoder's own forward and record it as the next capture."""
        output, capture = self.trace_unrecorded(args=args, kwargs=kwargs)
        self._record(capture)

        return output

    def trace_unrecorded(
        self, *, args: tuple, kwargs: dict, checksums: bool = False
    ) -> tuple[Any, Capture]:
        builder = _GraphBuilder(attr_names=self._attr_names, checksums=checksums)
        for name, tensor in forward_inputs(args=args, kwargs=kwargs).items():
            builder.add_input(name=name, tensor=tensor)

        self._builder = builder
        self._entry_stream = (
            torch.cuda.current_stream() if torch.cuda.is_available() else None
        )
        try:
            with _RecordingMode(self), self._recording_stream_waits():
                output = self._original_forward(*args, **kwargs)
        finally:
            self._builder = None
        builder.finish(output)

        return output, Capture(
            phase=self.phase, graph=builder.graph, orphans=builder.orphans
        )

    def _side_stream(
        self, stream: Optional[torch.cuda.Stream] = None
    ) -> Optional[torch.cuda.Stream]:
        """`stream`, or the current one, unless it is the stream the forward entered on."""
        if self._entry_stream is None:
            return None
        if stream is None:
            stream = torch.cuda.current_stream()
        if stream == self._entry_stream:
            return None

        return self._side_streams.setdefault(stream.cuda_stream, stream)

    @contextmanager
    def _recording_stream_waits(self):
        """Make stream waits nodes: which work overlaps is decided by where the model
        put its waits, not by the order of the operators.

        `Stream.wait_stream` is recorded as itself. An event wait becomes a wait on
        the stream the event was recorded on, at the wait; a replay enqueues in graph
        order, so that waits for at least the work the event covered.
        """
        original_wait_stream = torch.cuda.Stream.wait_stream
        original_record = torch.cuda.Event.record
        original_wait = torch.cuda.Event.wait
        # id(event) -> stream it was last recorded on, during this forward.
        recorded_on: dict[int, torch.cuda.Stream] = {}
        inside_wait_stream = [False]

        def add_wait(waiter: torch.cuda.Stream, waited: torch.cuda.Stream) -> None:
            sides = (self._side_stream(waiter), self._side_stream(waited))
            self._builder.add_operator(
                target=wait_stream,
                args=tuple(
                    "entry" if side is None else f"side_{side.cuda_stream:#x}"
                    for side in sides
                ),
                kwargs={},
                output=None,
                mutated={},
                scope=self._scope(),
                call=(wait_stream, sides, {}),
            )

        def recorded_wait_stream(
            waiter: torch.cuda.Stream, waited: torch.cuda.Stream
        ) -> None:
            inside_wait_stream[0] = True
            try:
                original_wait_stream(waiter, waited)
            finally:
                inside_wait_stream[0] = False
            if self.is_recording:
                add_wait(waiter, waited)

        def recorded_record(event: torch.cuda.Event, stream=None) -> None:
            original_record(event, stream)
            recorded_on[id(event)] = (
                torch.cuda.current_stream() if stream is None else stream
            )

        def recorded_wait(event: torch.cuda.Event, stream=None) -> None:
            original_wait(event, stream)
            waited = recorded_on.get(id(event))
            if self.is_recording and not inside_wait_stream[0] and waited is not None:
                add_wait(
                    torch.cuda.current_stream() if stream is None else stream, waited
                )

        torch.cuda.Stream.wait_stream = recorded_wait_stream
        torch.cuda.Event.record = recorded_record
        torch.cuda.Event.wait = recorded_wait
        try:
            yield
        finally:
            torch.cuda.Stream.wait_stream = original_wait_stream
            torch.cuda.Event.record = original_record
            torch.cuda.Event.wait = original_wait

    def _record(self, capture: Capture) -> None:
        index = len(self._records)
        self.captures.append(capture)
        self._records.append(
            graph_record(graph=capture.graph, phase=self.phase, index=index, guards=[])
        )
        graph_module = fx.GraphModule(self._decoder, capture.graph)
        graph_path = os.path.join(self.output_dir, f"graph_{index:03d}_{self.phase}.py")
        with open(graph_path, "w") as f:
            f.write(graph_module.print_readable(print_output=False))

    def _scope(self) -> Scope:
        return self._scopes[-1] if self._scopes else None

    def _enter_module(self, module: torch.nn.Module, args: tuple) -> None:
        if self._builder is None:
            return

        module_type = type(module)
        self._scopes.append(
            (
                self._module_names.get(id(module), module_type.__name__),
                f"{module_type.__module__}.{module_type.__qualname__}",
            )
        )

    def _exit_module(self, module: torch.nn.Module, args: tuple, output: Any) -> None:
        if self._builder is not None and self._scopes:
            self._scopes.pop()


def forward_inputs(*, args: tuple, kwargs: dict) -> dict[str, torch.Tensor]:
    """The tensors a decoder forward receives, under the names placeholders get."""
    named_args = {f"arg{index}": value for index, value in enumerate(args)}
    named_args.update(kwargs)
    inputs = {}

    for name, value in named_args.items():
        if isinstance(value, torch.Tensor):
            inputs[name] = value
        elif isinstance(value, ForwardBatch):
            for field, field_value in vars(value).items():
                if isinstance(field_value, torch.Tensor):
                    inputs[f"forward_batch_{field}"] = field_value

    return inputs
