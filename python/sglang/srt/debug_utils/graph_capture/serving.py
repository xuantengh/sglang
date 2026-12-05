"""Run a model's decode through captured and rewritten graphs inside a server.

A plugin calls `install` on every rank once the model is loaded and before the
CUDA graphs are captured. The graph runners warm each batch size up twice before
capturing it: the first forward is this module's warm-up, the second records and
rewrites the graph, and the capture then records the replay.
"""

import os
from contextlib import ExitStack
from typing import Callable, Optional

import torch

from sglang.srt.debug_utils.graph_capture.boundary import (
    attention_boundary,
    collective_boundary,
    mega_moe_boundary,
)
from sglang.srt.debug_utils.graph_capture.kernel_gate import (
    install_jit_gates,
    install_kernel_gates,
    install_tilelang_gates,
    install_triton_gates,
    silence_kernel_api_log,
)
from sglang.srt.debug_utils.graph_capture.megakernel.rewrites import (
    EAGER_SWITCHES,
    apply_units,
)
from sglang.srt.debug_utils.graph_capture.megakernel.unit import (
    Context,
    Speculative,
    StepMode,
)
from sglang.srt.debug_utils.graph_capture.replay import ReplayingForward
from sglang.srt.debug_utils.graph_capture.tracer import Capture, DispatchTracer
from sglang.srt.runtime_context import get_parallel

# Boundaries stay patched for the life of a serving process.
_SERVING_BOUNDARIES = ExitStack()


def decoder_stack(model: torch.nn.Module) -> torch.nn.Module:
    # Multimodal wrappers hold the text model as `language_model`; a causal LM
    # holds the decoder stack, without the logits head, as `model`.
    language_model = dict(model.named_children()).get("language_model", model)
    return dict(language_model.named_children()).get("model", language_model)


def install_boundaries(*, tracer: DispatchTracer, boundaries: ExitStack) -> int:
    """Make opaque kernels, attention, collectives and MegaMoE show up as nodes.

    Kernels are imported lazily, so this has to run after a model exists.
    Returns the number of kernel entry points gated.
    """
    num_gated = install_kernel_gates(tracer)
    install_triton_gates(tracer)
    num_gated += install_jit_gates(tracer)
    install_tilelang_gates(tracer)
    boundaries.enter_context(attention_boundary(tracer))
    boundaries.enter_context(collective_boundary(tracer))
    boundaries.enter_context(mega_moe_boundary(tracer))

    return num_gated


def unit_transform(
    *,
    family: Optional[str],
    units: Optional[frozenset[str]],
    tp_rank: int,
    decoder: torch.nn.Module,
    eager_follows: bool,
    speculative: Speculative = Speculative.NONE,
) -> Optional[Callable[[Capture], Capture]]:
    """Rewrite each captured graph with the megakernel units eligible for it.

    With `eager_follows`, that decoder's own forward is switched to each rewritten
    unit's hand-wired path, which is what a verification has to compare against.
    """
    if family is None:
        return None

    major, minor = torch.cuda.get_device_capability()
    parallel = get_parallel()

    def transform(capture: Capture) -> Capture:
        context = Context(
            model_family=family,
            isa=f"sm_{major}{minor}",
            mode=StepMode(capture.phase),
            tp_size=parallel.tp_size,
            attn_tp_size=parallel.attn_tp_size,
            ep_size=parallel.moe_ep_size,
            speculative=speculative,
        )
        capture, taken = apply_units(
            capture=capture, context=context, decoder=decoder, allowed=units
        )
        rewritten = sorted({match.unit for match in taken})
        if eager_follows:
            for unit in rewritten:
                EAGER_SWITCHES.get(unit, lambda decoder: None)(decoder)
        print(
            f"rank {tp_rank} [{capture.phase}] rewrote {len(taken)} matches: {rewritten}"
        )

        return capture

    return transform


def install(
    *,
    model: torch.nn.Module,
    family: str,
    units: Optional[frozenset[str]],
    output_dir: str,
    tp_rank: int,
    modes: frozenset[str] = frozenset({"DECODE"}),
    speculative: Speculative = Speculative.NONE,
) -> ReplayingForward:
    """Serve `model`'s forwards in `modes` from captured graphs rewritten for `family`.

    `units` restricts the rewrite as in `apply_units`; empty replays unrewritten.
    """
    os.makedirs(output_dir, exist_ok=True)
    silence_kernel_api_log()
    decoder = decoder_stack(model)
    tracer = DispatchTracer(output_dir=output_dir)
    tracer.install(decoder)
    install_boundaries(tracer=tracer, boundaries=_SERVING_BOUNDARIES)

    forward = ReplayingForward(
        tracer=tracer,
        decoder=decoder,
        verify=False,
        transform=unit_transform(
            family=family,
            units=units,
            tp_rank=tp_rank,
            decoder=decoder,
            # Prefill is not served from a graph; it takes what the graph chose.
            eager_follows=True,
            speculative=speculative,
        ),
        modes=modes,
        timed=False,
    )
    decoder.forward = forward

    return forward
