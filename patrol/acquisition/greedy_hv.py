"""Greedy hypervolume acquisition.

At each selection step picks the candidate that maximally increases the
hypervolume of the already-selected set. Backed by pygmo (MPL-2.0).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from patrol.acquisition.utils import (
    build_objective_matrix,
    greedy_hv_select,
    nadir_ref,
    objective_scale,
)
from patrol.data_types import SequenceRecord

logger = logging.getLogger(__name__)


@dataclass
class GreedyHVConfig:
    batch_size: int = 40
    ucb_beta: float = 1.96
    use_ucb: bool = True
    seed: Optional[int] = None
    objective_clip_quantile: Optional[dict[str, float]] = None


def select_batch_greedy_hv(
    records: list[SequenceRecord],
    variant_names: list[str],
    dev_keys: list[str],
    dev_signs: dict[str, float],
    config: GreedyHVConfig,
) -> list[int]:
    import torch

    N = len(records)
    batch_size = min(config.batch_size, N)
    rng = np.random.default_rng(config.seed)

    K = len(variant_names)
    M = len(dev_keys)
    if K + M == 0:
        return list(rng.choice(N, size=batch_size, replace=False))

    F, _ = build_objective_matrix(
        records, variant_names, dev_keys, dev_signs,
        use_ucb=config.use_ucb, ucb_beta=config.ucb_beta,
        objective_clip_quantile=config.objective_clip_quantile,
    )

    ref = nadir_ref(F)
    scale = objective_scale(F, ref)
    F_norm = F / scale[np.newaxis, :]
    ref_norm = ref / scale
    F_tensor = torch.tensor(F_norm, dtype=torch.float64)
    ref_tensor = torch.tensor(ref_norm, dtype=torch.float64)

    return greedy_hv_select(F_tensor, ref_tensor, batch_size, rng)
