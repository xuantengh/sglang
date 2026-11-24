import functools
import gc
import logging
import types
from typing import Callable

from triton.runtime.jit import JITFunction

from sglang.kernels import kernel_api_logging
from sglang.srt.debug_utils.graph_capture.tracer import DispatchTracer

# `debug_kernel_api` only wraps kernels when this is non-zero at import time.
KERNEL_API_LOGLEVEL_ENV = "SGLANG_KERNEL_API_LOGLEVEL"

# Name of the wrapped kernel in the closure of `debug_kernel_api`'s wrapper.
_KERNEL_FREEVAR = "f"


def silence_kernel_api_log() -> None:
    """Drop the per-call log lines the wrappers were enabled for."""
    kernel_api_logging._logger.setLevel(logging.CRITICAL + 1)


# Kernel APIs name their destination buffers this way; those are always written.
_OUTPUT_NAMES = ("out", "output")


def _gated(kernel: Callable, tracer: DispatchTracer) -> Callable:
    @functools.wraps(kernel)
    def gated(*args, **kwargs):
        if not tracer.is_recording:
            return kernel(*args, **kwargs)

        with tracer.region(
            target=kernel, args=args, kwargs=kwargs, writes=_OUTPUT_NAMES
        ) as outputs:
            output = kernel(*args, **kwargs)
            outputs.append(output)

        return output

    return gated


def install_kernel_gates(tracer: DispatchTracer) -> int:
    """Make every `@debug_kernel_api` kernel show up as one region node.

    Callers hold the logging wrapper itself, often under an alias, so the kernel
    is swapped inside the wrapper's closure rather than at each import site.
    Returns the number of kernels gated.
    """
    assert kernel_api_logging._KERNEL_API_LOG_LEVEL > 0, (
        f"set {KERNEL_API_LOGLEVEL_ENV}=1 before sglang is imported"
    )

    # The logging wrapper inspects the kernel's signature on every call, which
    # costs more than a small kernel; its compiling branch calls straight through.
    kernel_api_logging._is_compiling = lambda: True

    num_gated = 0
    for candidate in gc.get_objects():
        if not isinstance(candidate, types.FunctionType):
            continue
        if "_debug_kernel_wrapped" not in candidate.__dict__:
            continue
        if _KERNEL_FREEVAR not in candidate.__code__.co_freevars:
            continue

        cell = candidate.__closure__[
            candidate.__code__.co_freevars.index(_KERNEL_FREEVAR)
        ]
        cell.cell_contents = _gated(cell.cell_contents, tracer)
        num_gated += 1

    return num_gated


def install_triton_gates(tracer: DispatchTracer) -> None:
    """Make every Triton kernel launch show up as one region node.

    Triton launches bypass the dispatcher and most are not `@debug_kernel_api`
    kernels, so their in-place writes would otherwise leave no trace at all.
    """
    original_run = JITFunction.run

    def run(self, *args, grid, warmup, **kwargs):
        if warmup or not tracer.is_recording:
            return original_run(self, *args, grid=grid, warmup=warmup, **kwargs)

        launch = (
            original_run,
            (self, *args),
            {"grid": grid, "warmup": warmup, **kwargs},
        )
        with tracer.region(
            target=self.fn, args=args, kwargs={}, call=launch
        ) as outputs:
            output = original_run(self, *args, grid=grid, warmup=warmup, **kwargs)
            outputs.append(output)

        return output

    JITFunction.run = run
