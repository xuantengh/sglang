"""Capture the FX graphs of a model's eager forward without starting a server.

SGLANG_KERNEL_API_LOGLEVEL=1 python -m sglang.srt.debug_utils.graph_capture.driver \
    --model-path Qwen/Qwen3-0.6B \
    --cuda-graph-config '{"decode":{"backend":"disabled"},"prefill":{"backend":"disabled"}}' \
    --capture-dir logs/research/graph_capture/<timestamp>/qwen3
"""

import argparse
import faulthandler
import logging
import multiprocessing
import os
import statistics
import time
from contextlib import ExitStack
from typing import Callable, Optional

import numpy as np
import torch

from sglang.benchmark.one_batch import (
    _init_process_global_configs,
    load_model,
    prepare_synthetic_inputs_for_latency_test,
)
from sglang.srt.debug_utils.graph_capture.kernel_gate import silence_kernel_api_log
from sglang.srt.debug_utils.graph_capture.recorder import DynamoRecorder
from sglang.srt.debug_utils.graph_capture.replay import ReplayingForward
from sglang.srt.debug_utils.graph_capture.serving import (
    decoder_stack,
    install_boundaries,
    unit_transform,
)
from sglang.srt.debug_utils.graph_capture.tracer import Capture, DispatchTracer
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import (
    configure_logger,
    kill_process_tree,
    maybe_reindex_device_id,
)

# Arbitrary; longer than any forward seen, first-call compilation included.
_STALL_DUMP_SECONDS = 600
# Arbitrary; enough forwards for a stable median.
_BENCH_BATCHES = 8
_BENCH_DECODE_STEPS = 16


def _capture(
    server_args: ServerArgs,
    port_args: PortArgs,
    capture_dir: str,
    batch_size: int,
    input_len: int,
    mode: str,
    family: Optional[str],
    units: Optional[frozenset[str]],
    gpu_id: int,
    tp_rank: int,
) -> None:
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=0),
            gpu_id=gpu_id,
        ),
    )
    _init_process_global_configs()
    silence_kernel_api_log()
    configure_logger(server_args, prefix=f" capture TP{tp_rank}")
    bench_runner, _ = load_model(server_args, port_args, gpu_id, tp_rank)
    # A rank that stops making progress says where, instead of only timing out.
    # One file per rank: eight ranks writing one stream interleave beyond reading.
    os.makedirs(capture_dir, exist_ok=True)
    stall_log = open(os.path.join(capture_dir, f"stall_rank{tp_rank}.txt"), "w")
    faulthandler.dump_traceback_later(_STALL_DUMP_SECONDS, repeat=True, file=stall_log)
    # Every rank has to feed the same tokens.
    np.random.seed(0)
    reqs = _requests(batch_size=batch_size, input_len=input_len, tag="a")
    decoder = decoder_stack(bench_runner.torch_runner.model)

    if mode == "eager":
        _bench_eager(
            bench_runner=bench_runner,
            decoder=decoder,
            batches=[
                _requests(batch_size=batch_size, input_len=input_len, tag=f"e{index}")
                for index in range(_BENCH_BATCHES)
            ],
            tp_rank=tp_rank,
        )
        return

    if mode in ("replay", "bench"):
        num_batches = 3 if mode == "replay" else _BENCH_BATCHES
        _run_replay(
            verify=mode == "replay",
            bench_runner=bench_runner,
            decoder=decoder,
            batches=[reqs]
            + [
                _requests(batch_size=batch_size, input_len=input_len, tag=f"b{index}")
                for index in range(num_batches - 1)
            ],
            capture_dir=os.path.join(capture_dir, f"rank{tp_rank}"),
            tp_rank=tp_rank,
            transform=unit_transform(
                family=family,
                units=units,
                tp_rank=tp_rank,
                decoder=decoder,
                eager_follows=mode == "replay",
            ),
        )
        return

    # Every rank runs the same forwards so that collectives complete; rank 0 records.
    if tp_rank != 0:
        next_token_ids, _, batch = bench_runner.extend(reqs)
        bench_runner.decode(next_token_ids, batch)
        return

    os.makedirs(capture_dir, exist_ok=True)
    if mode == "dynamo":
        recorder = DynamoRecorder(output_dir=capture_dir)
    else:
        recorder = DispatchTracer(output_dir=capture_dir)
    recorder.install(decoder)

    with ExitStack() as boundaries:
        # A Dynamo capture keeps the kernels visible so that they show up as breaks.
        if mode == "dispatch":
            print(
                f"gated {install_boundaries(tracer=recorder, boundaries=boundaries)} kernel entry points"
            )

        recorder.phase = "prefill"
        next_token_ids, _, batch = bench_runner.extend(reqs)

        recorder.phase = "decode"
        bench_runner.decode(next_token_ids, batch)

    record = recorder.save(model_path=server_args.model_path)
    for graph in record.graphs:
        print(
            f"graph {graph.index} [{graph.phase}]: {graph.num_nodes} nodes, "
            f"{graph.num_orphans} orphans, {len(graph.unused_results)} unused results"
        )
    for reason, count in record.graph_breaks.items():
        print(f"graph break x{count}: {reason}")


def _requests(*, batch_size: int, input_len: int, tag: str) -> list:
    reqs = prepare_synthetic_inputs_for_latency_test(batch_size, input_len)
    # The DP-attention batch sync reads rids as strings; the helper sets ints.
    for req in reqs:
        req.rid = f"{tag}{req.rid}"

    return reqs


def _bench_eager(
    *, bench_runner, decoder: torch.nn.Module, batches: list[list], tp_rank: int
) -> None:
    """Time the decoder's own forward with no tracer, gate or hook installed."""
    original_forward = decoder.forward
    timings: list[tuple[str, str, float]] = []
    phase = "prefill"

    def timed_forward(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = original_forward(*args, **kwargs)
        torch.cuda.synchronize()
        timings.append((phase, "eager", time.perf_counter() - start))

        return output

    decoder.forward = timed_forward
    for reqs in batches:
        phase = "prefill"
        next_token_ids, _, batch = bench_runner.extend(reqs)
        phase = "decode"
        for _ in range(_BENCH_DECODE_STEPS):
            next_token_ids, _ = bench_runner.decode(next_token_ids, batch)

    if tp_rank == 0:
        _print_timings(timings)


def _print_timings(timings: list[tuple[str, str, float]]) -> None:
    grouped: dict[tuple[str, str], list[float]] = {}
    for phase, path, seconds in timings:
        grouped.setdefault((phase, path), []).append(seconds * 1e3)

    for (phase, path), values in grouped.items():
        print(
            f"timing [{phase}] {path}: median {statistics.median(values):.2f} ms, "
            f"min {min(values):.2f} ms over {len(values)} forwards"
        )


def _run_replay(
    *,
    verify: bool,
    bench_runner,
    decoder: torch.nn.Module,
    batches: list[list],
    capture_dir: str,
    tp_rank: int,
    transform: Optional[Callable[[Capture], Capture]],
) -> None:
    """Warm up on one batch, capture on the next, then replay the later ones.

    With `verify` each replay is compared with the eager forward; without it the
    first batch runs eagerly as the latency baseline and the rest only replay.

    Every rank captures and replays its own graph, so the collectives of a
    replayed forward still meet their peers.
    """
    os.makedirs(capture_dir, exist_ok=True)
    tracer = DispatchTracer(output_dir=capture_dir)
    tracer.install(decoder)
    forward = ReplayingForward(
        tracer=tracer, decoder=decoder, verify=verify, transform=transform
    )
    decoder.forward = forward

    with ExitStack() as boundaries:
        print(
            f"gated {install_boundaries(tracer=tracer, boundaries=boundaries)} kernel entry points"
        )

        states = []
        for index, reqs in enumerate(batches):
            # A bench run times its first batch on the decoder's own forward.
            forward.enabled = verify or index > 0
            tracer.phase = "prefill"
            next_token_ids, _, batch = bench_runner.extend(reqs)
            states.append([next_token_ids, batch])

            # A verify run captures decode first, so that its graph predates
            # whatever a unit's build changes in the eager path.
            decode_steps = _BENCH_DECODE_STEPS if not verify else 4 if index == 0 else 0
            tracer.phase = "decode"
            for _ in range(decode_steps):
                states[-1][0], _ = bench_runner.decode(*states[-1])

        if verify:
            tracer.phase = "decode"
            for _ in range(2):
                for state in states:
                    state[0], _ = bench_runner.decode(state[0], state[1])

    if tp_rank == 0:
        _print_timings(forward.timings)
        for phase, (recorded, kept) in forward.program_sizes.items():
            print(f"program [{phase}]: {kept} calls replayed of {recorded} recorded")
        for phase, baked in forward.baked.items():
            for argument, count in sorted(baked.items()):
                print(f"baked [{phase}] x{count} {argument}")
    for comparison in forward.comparisons:
        print(f"rank {tp_rank} replay {comparison}")
    torch.save(forward.outputs, os.path.join(capture_dir, "verified_outputs.pt"))


def main() -> None:
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parser.add_argument("--capture-dir", type=str, required=True)
    parser.add_argument("--capture-batch-size", type=int, default=2)
    parser.add_argument("--capture-input-len", type=int, default=64)
    parser.add_argument(
        "--capture-mode",
        choices=["dispatch", "dynamo", "replay", "bench", "eager"],
        default="dispatch",
    )
    parser.add_argument(
        "--capture-family",
        type=str,
        default=None,
        help="Model family of the megakernel catalog; set to rewrite replayed graphs.",
    )
    parser.add_argument(
        "--capture-units",
        type=str,
        default=None,
        help="Comma-separated catalog units to rewrite with; all eligible ones if unset.",
    )
    args = parser.parse_args()

    server_args = ServerArgs.from_cli_args(args)
    logging.basicConfig(level=server_args.log_level.upper(), format="%(message)s")

    server_args.resolve_once()
    _set_envs_and_config(server_args)
    port_args = PortArgs.init_new(server_args)
    capture_args = (
        server_args,
        port_args,
        args.capture_dir,
        args.capture_batch_size,
        args.capture_input_len,
        args.capture_mode,
        args.capture_family,
        frozenset(args.capture_units.split(",")) if args.capture_units else None,
    )

    if server_args.tp_size == 1:
        _capture(*capture_args, 0, 0)
        return

    workers = []
    try:
        for tp_rank in range(server_args.tp_size):
            with maybe_reindex_device_id(tp_rank) as gpu_id:
                worker = multiprocessing.Process(
                    target=_capture, args=(*capture_args, gpu_id, tp_rank)
                )
                worker.start()
                workers.append(worker)

        for worker in workers:
            worker.join()
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
