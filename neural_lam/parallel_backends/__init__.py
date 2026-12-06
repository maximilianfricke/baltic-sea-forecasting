"""A local edge index and its corresponding sender-feature exchange."""

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class LocalRelation:
    edge_index: torch.Tensor
    edge_ids: torch.Tensor
    exchange: Callable[[torch.Tensor], torch.Tensor]


def relation_builder(backend):
    if backend == "physicsnemo":
        from .physicsnemo import build_relation
    elif backend == "p2p":
        from .p2p import build_relation
    else:
        raise ValueError(f"Unknown halo backend: {backend}")
    return build_relation
