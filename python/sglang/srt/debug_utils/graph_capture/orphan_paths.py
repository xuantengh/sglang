"""Where a captured graph's orphan tensors live on per-forward Python objects.

An orphan is a tensor the forward read that is neither an input nor a parameter,
bound by identity at trace time. Attention backends rebuild some of these every
forward (DeepSeek-V4's in-graph metadata materialises fresh tensors before each
forward, the capturing one included), so a replay bound to the traced objects
reads a stale copy. A path from the forward's roots re-reads the live one.
"""

from collections import deque
from typing import Any, Optional

import msgspec
import torch

# (root name, ((kind, key), ...)) with kind "attr" or "item".
OrphanPath = tuple[str, tuple[tuple[str, Any], ...]]

# Arbitrary bounds: a backend's metadata sits a few levels below it, and the
# search must not wander into the whole serving state.
_MAX_DEPTH = 6
_MAX_OBJECTS = 50_000

_LEAVES = (str, bytes, int, float, bool, type(None), torch.nn.Module, torch.cuda.Stream)


def _children(obj: Any):
    if isinstance(obj, (tuple, list)):
        for index, item in enumerate(obj):
            yield ("item", index), item
        return
    if isinstance(obj, dict):
        for key, item in obj.items():
            if isinstance(key, (str, int)):
                yield ("item", key), item
        return
    if isinstance(obj, msgspec.Struct):
        for name in obj.__struct_fields__:
            yield ("attr", name), getattr(obj, name)
        return
    try:
        attributes = vars(obj)
    except TypeError:
        return
    for name, item in list(attributes.items()):
        yield ("attr", name), item


def find_paths(
    *, orphans: dict[str, torch.Tensor], roots: dict[str, Any]
) -> dict[str, OrphanPath]:
    """Shortest attribute/item path from a root to each orphan, where one exists."""
    wanted = {id(tensor): name for name, tensor in orphans.items()}
    found: dict[str, OrphanPath] = {}
    seen: set[int] = set()
    queue = deque((root, obj, ()) for root, obj in roots.items())

    while queue and len(seen) < _MAX_OBJECTS and len(found) < len(wanted):
        root, obj, path = queue.popleft()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            name = wanted.get(id(obj))
            if name is not None and name not in found:
                found[name] = (root, path)
            continue
        if isinstance(obj, _LEAVES) or len(path) >= _MAX_DEPTH:
            continue
        for step, child in _children(obj):
            queue.append((root, child, (*path, step)))

    return found


def follow(*, roots: dict[str, Any], path: OrphanPath) -> Optional[torch.Tensor]:
    root, steps = path
    obj = roots[root]
    try:
        for kind, key in steps:
            obj = getattr(obj, key) if kind == "attr" else obj[key]
    except (AttributeError, KeyError, IndexError, TypeError):
        return None
    return obj if isinstance(obj, torch.Tensor) else None
