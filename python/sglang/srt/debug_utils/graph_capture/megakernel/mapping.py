"""Map a captured graph onto the megakernel units that could replace parts of it.

python -m sglang.srt.debug_utils.graph_capture.megakernel.mapping \
    --capture logs/research/graph_capture/<timestamp>/<model>/graph_meta.json \
    --phase prefill --family mimo --isa sm_90 --tp 8 --attn-tp 4 --ep 8
"""

import argparse
import enum
from collections import Counter
from typing import Optional

import msgspec

from sglang.srt.debug_utils.graph_capture.ir import CaptureRecord, GraphRecord
from sglang.srt.debug_utils.graph_capture.megakernel.canonical import (
    CanonicalOp,
    OpKind,
    canonical_ops,
)
from sglang.srt.debug_utils.graph_capture.megakernel.catalog import CATALOG
from sglang.srt.debug_utils.graph_capture.megakernel.unit import (
    Context,
    KernelUnit,
    Speculative,
    StepMode,
)


class Status(enum.Enum):
    APPLIED = "applied"  # the fused implementation is already in the graph
    ELIGIBLE = "eligible"  # the reference pattern is there and the unit admits it
    DECLINED = "declined"  # the pattern is there, the unit does not admit it


class Match(msgspec.Struct, frozen=True, kw_only=True):
    unit: str
    status: Status
    layer: Optional[int]
    rows: Optional[int]
    nodes: list[str]
    reasons: list[str] = []


class MappingRecord(msgspec.Struct, frozen=True, kw_only=True):
    capture: str
    phase: str
    context: Context
    num_ops: int
    # Launch-level operators left after every eligible unit is applied.
    num_ops_rewritten: int
    matches: list[Match]
    # (layer, kind) of the rewritten stream, for comparison with another capture.
    rewritten: list[tuple[Optional[int], str]]


def _spans(ops: list[CanonicalOp], pattern: tuple[OpKind, ...]) -> list[int]:
    kinds = [op.kind for op in ops]
    width = len(pattern)

    return [
        start
        for start in range(len(kinds) - width + 1)
        if tuple(kinds[start : start + width]) == pattern
    ]


def _unit_matches(
    *, unit: KernelUnit, ops: list[CanonicalOp], context: Context
) -> list[tuple[int, int, Match]]:
    """(start, width, match) for every place the unit ran or could run."""
    found = []
    is_own_model = (
        not unit.model_families or context.model_family in unit.model_families
    )

    if unit.marker and is_own_model:
        for index, op in enumerate(ops):
            if unit.marker in op.target and op.kind in unit.emits:
                match = Match(
                    unit=unit.name,
                    status=Status.APPLIED,
                    layer=op.layer,
                    rows=op.rows,
                    nodes=[op.node],
                )
                found.append((index, 1, match))

    for start in _spans(ops, unit.pattern):
        span = ops[start : start + len(unit.pattern)]
        if unit.marker and any(unit.marker in op.target for op in span):
            continue

        rows = span[0].rows
        reasons = unit.decline_reasons(context=context, rows=rows)
        match = Match(
            unit=unit.name,
            status=Status.DECLINED if reasons else Status.ELIGIBLE,
            layer=span[0].layer,
            rows=rows,
            nodes=[op.node for op in span],
            reasons=reasons,
        )
        found.append((start, len(span), match))

    return found


def _compose(
    *, units: tuple[KernelUnit, ...], ops: list[CanonicalOp], context: Context
) -> tuple[list[Match], dict[int, tuple[int, KernelUnit]]]:
    """Pick units in preference order; returns the matches and the taken rewrites.

    A unit whose required token no taken unit provides is passed over and the
    selection runs again without it, as the GLM unit registry composes a width.
    """
    passed_over: dict[str, str] = {}

    while True:
        matches, rewrites, provided = [], {}, set()
        claimed: set[int] = set()

        for unit in units:
            for start, width, match in _unit_matches(
                unit=unit, ops=ops, context=context
            ):
                span = range(start, start + width)
                if unit.name in passed_over and match.status is Status.ELIGIBLE:
                    match = msgspec.structs.replace(
                        match,
                        status=Status.DECLINED,
                        reasons=[passed_over[unit.name]],
                    )
                if match.status is not Status.DECLINED:
                    if claimed.intersection(span):
                        continue
                    claimed.update(span)
                    provided.update(unit.provides)
                    if match.status is Status.ELIGIBLE:
                        rewrites[start] = (width, unit)

                matches.append(match)

        taken = {match.unit for match in matches if match.status is Status.ELIGIBLE}
        missing = {
            unit.name: f"requires {token}, which no taken unit provides"
            for unit in units
            if unit.name in taken
            for token in unit.requires
            if token not in provided
        }
        if not missing:
            return matches, rewrites

        passed_over.update(missing)


def _rewrite(
    *, ops: list[CanonicalOp], rewrites: dict[int, tuple[int, KernelUnit]]
) -> list[tuple[Optional[int], str]]:
    rewritten = []
    index = 0

    while index < len(ops):
        if index in rewrites:
            width, unit = rewrites[index]
            rewritten.extend((ops[index].layer, kind.value) for kind in unit.emits)
            index += width
            continue

        rewritten.append((ops[index].layer, ops[index].kind.value))
        index += 1

    return rewritten


def map_graph(*, capture: str, graph: GraphRecord, context: Context) -> MappingRecord:
    ops = canonical_ops(graph)
    matches, rewrites = _compose(units=CATALOG, ops=ops, context=context)
    rewritten = _rewrite(ops=ops, rewrites=rewrites)

    return MappingRecord(
        capture=capture,
        phase=graph.phase,
        context=context,
        num_ops=len(ops),
        num_ops_rewritten=len(rewritten),
        matches=matches,
        rewritten=rewritten,
    )


def _load_graph(*, path: str, phase: str) -> GraphRecord:
    with open(path, "rb") as f:
        record = msgspec.json.decode(f.read(), type=CaptureRecord)

    return next(graph for graph in record.graphs if graph.phase == phase)


def _layers(rows: list[Match]) -> str:
    layers = sorted({match.layer for match in rows if match.layer is not None})
    if not layers:
        return "-"

    return f"{layers[0]}..{layers[-1]}" if len(layers) > 1 else str(layers[0])


def _print_report(record: MappingRecord) -> None:
    print(
        f"{record.capture} [{record.phase}]: {record.num_ops} launch-level ops, "
        f"{record.num_ops_rewritten} after the eligible units"
    )

    grouped: dict[tuple, list[Match]] = {}
    for match in record.matches:
        key = (match.unit, match.status.value, "; ".join(match.reasons))
        grouped.setdefault(key, []).append(match)

    for (unit, status, reasons), rows in grouped.items():
        row_counts = sorted({match.rows for match in rows if match.rows is not None})
        print(
            f"  {unit:34} {status:9} x{len(rows):<3} layers {_layers(rows):7} "
            f"rows {row_counts} {reasons}"
        )


def _print_difference(
    *, predicted: list[tuple[Optional[int], str]], actual: list[CanonicalOp]
) -> None:
    """Compare the rewritten stream with the stream of a capture that ran the units."""
    expected = [(op.layer, op.kind.value) for op in actual]
    layers = sorted({layer for layer, _ in predicted + expected if layer is not None})
    differing = []

    for layer in layers:
        ours = [kind for op_layer, kind in predicted if op_layer == layer]
        theirs = [kind for op_layer, kind in expected if op_layer == layer]
        if ours != theirs:
            differing.append((layer, ours, theirs))

    print(
        f"layers identical to the expected capture: {len(layers) - len(differing)}/{len(layers)}"
    )
    for layer, ours, theirs in differing:
        extra = Counter(ours) - Counter(theirs)
        lacking = Counter(theirs) - Counter(ours)
        print(
            f"  layer {layer}: predicted extra {dict(extra)}, missing {dict(lacking)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=str, required=True)
    parser.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--family", type=str, required=True)
    parser.add_argument("--isa", type=str, required=True)
    parser.add_argument("--mode", type=str, default=None)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--attn-tp", type=int, default=None)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--speculative", type=str, default=Speculative.NONE.value)
    parser.add_argument("--expect", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    context = Context(
        model_family=args.family,
        isa=args.isa,
        mode=StepMode(args.mode or args.phase),
        tp_size=args.tp,
        attn_tp_size=args.attn_tp or args.tp,
        ep_size=args.ep,
        speculative=Speculative(args.speculative),
    )
    graph = _load_graph(path=args.capture, phase=args.phase)
    record = map_graph(capture=args.capture, graph=graph, context=context)
    _print_report(record)

    if args.expect is not None:
        expected = _load_graph(path=args.expect, phase=args.phase)
        _print_difference(predicted=record.rewritten, actual=canonical_ops(expected))

    if args.output is not None:
        with open(args.output, "wb") as f:
            f.write(msgspec.json.format(msgspec.json.encode(record), indent=1))


if __name__ == "__main__":
    main()
