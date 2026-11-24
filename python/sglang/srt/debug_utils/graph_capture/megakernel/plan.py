"""Decide from a captured baseline graph which launch-time units a server needs.

Units such as MegaMoE repack and re-shard weights while the model loads, so a
graph rewrite cannot add them to a running process. This turns the mapping's
verdict on the baseline graph into the server arguments to launch with.

python -m sglang.srt.debug_utils.graph_capture.megakernel.plan \
    --capture logs/research/graph_capture/<timestamp>/<model>/graph_meta.json \
    --family mimo --isa sm_90 --tp 8 --attn-tp 4 --ep 8
"""

import argparse

import msgspec

from sglang.srt.debug_utils.graph_capture.ir import CaptureRecord
from sglang.srt.debug_utils.graph_capture.megakernel.catalog import CATALOG
from sglang.srt.debug_utils.graph_capture.megakernel.mapping import Status, map_graph
from sglang.srt.debug_utils.graph_capture.megakernel.unit import (
    Context,
    Speculative,
    StepMode,
)


def launch_args(*, capture: str, context: Context) -> list[str]:
    """Server arguments of every launch-time unit eligible on some graph of `capture`."""
    with open(capture, "rb") as f:
        record = msgspec.json.decode(f.read(), type=CaptureRecord)

    eligible = set()
    for graph in record.graphs:
        mode = StepMode.DECODE if graph.phase == "decode" else StepMode.PREFILL
        mapping = map_graph(
            capture=capture,
            graph=graph,
            context=msgspec.structs.replace(context, mode=mode),
        )
        eligible.update(
            match.unit for match in mapping.matches if match.status is Status.ELIGIBLE
        )

    return [
        argument
        for unit in CATALOG
        if unit.name in eligible
        for argument in unit.launch_args
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=str, required=True)
    parser.add_argument("--family", type=str, required=True)
    parser.add_argument("--isa", type=str, required=True)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--attn-tp", type=int, required=True)
    parser.add_argument("--ep", type=int, required=True)
    args = parser.parse_args()

    context = Context(
        model_family=args.family,
        isa=args.isa,
        mode=StepMode.DECODE,
        tp_size=args.tp,
        attn_tp_size=args.attn_tp,
        ep_size=args.ep,
        speculative=Speculative.NONE,
    )
    print(" ".join(launch_args(capture=args.capture, context=context)))


if __name__ == "__main__":
    main()
