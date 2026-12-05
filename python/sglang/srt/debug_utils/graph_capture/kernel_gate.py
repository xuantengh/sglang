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


def _gated_ffi(*, function: Callable, name: str, tracer: DispatchTracer) -> Callable:
    def gated(*args):
        if not tracer.is_recording:
            return function(*args)

        # FFI kernels take their destinations as plain arguments; byte diffs miss
        # a write that leaves them unchanged, so every argument counts as written.
        written = tuple(f"args_{index}" for index in range(len(args)))
        with tracer.region(
            target=gated, args=args, kwargs={}, writes=written
        ) as outputs:
            output = function(*args)
            outputs.append(output)

        return output

    gated.__name__ = gated.__qualname__ = f"jit_{name}"
    gated.__module__ = "sglang_jit"
    gated._graph_gated = True
    return gated


def install_jit_gates(tracer: DispatchTracer) -> int:
    """Make every tvm-ffi JIT kernel call show up as one region node.

    `load_jit` modules bypass the dispatcher and are not `@debug_kernel_api`
    kernels. A module caches each function it resolves as an attribute, so the
    resolver is patched for later lookups and the cached ones are swapped here.
    Returns the number of cached functions gated.
    """
    import tvm_ffi
    from tvm_ffi import core

    resolve = tvm_ffi.Module.__getattr__

    def gated_getattr(self, name: str):
        function = resolve(self, name)
        if isinstance(function, core.Function):
            function = _gated_ffi(function=function, name=name, tracer=tracer)
            setattr(self, name, function)
        return function

    tvm_ffi.Module.__getattr__ = gated_getattr

    num_gated = 0
    for candidate in gc.get_objects():
        if not isinstance(candidate, tvm_ffi.Module):
            continue
        for name, function in list(vars(candidate).items()):
            if isinstance(function, core.Function):
                setattr(
                    candidate,
                    name,
                    _gated_ffi(function=function, name=name, tracer=tracer),
                )
                num_gated += 1

    return num_gated


def install_tilelang_gates(tracer: DispatchTracer) -> None:
    """Make every TileLang kernel launch show up as one region node.

    A TileLang kernel object calls its compiled adapter directly, outside the
    dispatcher, like a Triton launch.
    """
    from tilelang.jit.kernel import JITKernel

    original_call = JITKernel.__call__

    def call(self, *args, **kwargs):
        if not tracer.is_recording:
            return original_call(self, *args, **kwargs)

        def launch(*args, **kwargs):
            return original_call(self, *args, **kwargs)

        launch.__name__ = launch.__qualname__ = (
            f"tilelang_{self.prim_func.attrs['global_symbol']}"
        )
        launch.__module__ = "sglang_tilelang"
        written = tuple(f"args_{index}" for index in range(len(args)))
        with tracer.region(
            target=launch, args=args, kwargs=kwargs, writes=written
        ) as outputs:
            output = original_call(self, *args, **kwargs)
            outputs.append(output)

        return output

    JITKernel.__call__ = call
