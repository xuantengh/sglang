import enum
from typing import Optional

import msgspec

from sglang.srt.debug_utils.graph_capture.megakernel.canonical import OpKind


class Scope(enum.Enum):
    """How much of a decoder step one launch (or one dependent chain) absorbs."""

    OP = "op"  # one operator, specialised for a shape
    SUBLAYER = "sublayer"  # several operators inside attention or the MLP
    BOUNDARY = "boundary"  # the hop between sublayers: collective + residual + norm
    LAYER = "layer"
    STEP = "step"  # crosses layers, or runs beside the layer loop


class LayerType(enum.Enum):
    ATTENTION = "attention"
    MLA = "mla"
    GDN = "gdn"
    MOE = "moe"
    DENSE_MLP = "dense_mlp"
    BOUNDARY = "boundary"


class StepMode(enum.Enum):
    PREFILL = "prefill"
    DECODE = "decode"
    TARGET_VERIFY = "target_verify"
    DRAFT = "draft"


class Speculative(enum.Enum):
    NONE = "none"
    MTP = "mtp"
    EAGLE = "eagle"
    NEXTN = "nextn"
    DSPARK = "dspark"


class Transport(enum.Enum):
    """How the unit hands rows to another GPU, if it does."""

    NONE = "none"
    NCCL = "nccl"
    SYMMETRIC_MEMORY = "symmetric_memory"
    LAMPORT_MAILBOX = "lamport_mailbox"


class Numerics(enum.Enum):
    BITWISE = "bitwise"
    TOLERANCE = "tolerance"


class Context(msgspec.Struct, frozen=True, kw_only=True):
    """The deployment a graph was captured under; a graph alone does not carry it."""

    model_family: str
    isa: str
    mode: StepMode
    tp_size: int
    attn_tp_size: int
    ep_size: int
    speculative: Speculative


class KernelUnit(msgspec.Struct, frozen=True, kw_only=True):
    """One megakernel optimisation: what it replaces and where it is admitted.

    An empty admission set accepts any value, as in the megakernel `Requirements`.
    """

    name: str
    origin: str  # repo-relative file that implements or plans it
    summary: str

    scope: Scope
    layer_types: frozenset[LayerType]

    # The reference operator sequence it absorbs, and what stands in its place.
    pattern: tuple[OpKind, ...]
    emits: tuple[OpKind, ...]
    # Substring of the graph target that shows the unit already ran.
    marker: str = ""

    model_families: frozenset[str] = frozenset()
    isas: frozenset[str] = frozenset()
    modes: frozenset[StepMode] = frozenset()
    speculative: frozenset[Speculative] = frozenset()
    tp_sizes: frozenset[int] = frozenset()
    attn_tp_sizes: frozenset[int] = frozenset()
    needs_expert_parallel: bool = False
    min_rows: int = 1
    max_rows: Optional[int] = None

    numerics: Numerics = Numerics.BITWISE
    transport: Transport = Transport.NONE
    # The environment variable or megakernel slot that turns it on.
    switch: str = ""
    # Server arguments a unit needs at launch because its weights or buffers are
    # laid out when the model loads; such a unit cannot be rewritten in later.
    launch_args: tuple[str, ...] = ()
    # Contract tokens, as in the GLM unit registry: a unit is taken only if another
    # taken unit provides each token it requires.
    provides: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()

    def decline_reasons(self, *, context: Context, rows: Optional[int]) -> list[str]:
        reasons = []

        if self.model_families and context.model_family not in self.model_families:
            reasons.append(f"built for {'/'.join(sorted(self.model_families))}")
        if self.isas and context.isa not in self.isas:
            reasons.append(f"needs {'/'.join(sorted(self.isas))}")
        if self.modes and context.mode not in self.modes:
            modes = "/".join(sorted(mode.value for mode in self.modes))
            reasons.append(f"covers {modes} steps only")
        if self.speculative and context.speculative not in self.speculative:
            algorithms = "/".join(sorted(algo.value for algo in self.speculative))
            reasons.append(f"speculative decoding must be {algorithms}")
        if self.tp_sizes and context.tp_size not in self.tp_sizes:
            reasons.append(f"TP must be in {sorted(self.tp_sizes)}")
        if self.attn_tp_sizes and context.attn_tp_size not in self.attn_tp_sizes:
            reasons.append(f"attention TP must be in {sorted(self.attn_tp_sizes)}")
        if self.needs_expert_parallel and context.ep_size == 1:
            reasons.append("needs expert parallelism")

        if rows is not None:
            if rows < self.min_rows:
                reasons.append(f"{rows} rows < {self.min_rows}")
            if self.max_rows is not None and rows > self.max_rows:
                reasons.append(f"{rows} rows > {self.max_rows}")

        return reasons
