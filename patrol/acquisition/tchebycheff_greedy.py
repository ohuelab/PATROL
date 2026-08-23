"""Tchebycheff-greedy acquisition.

Greedy batch selection by augmented-Tchebycheff scalarization over surrogate
predictions. At each step we draw a fresh Dirichlet weight vector and pick the
remaining candidate with the highest scalarized score.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from patrol.acquisition.utils import (
    aug_tche_min,
    build_objective_matrix,
    nadir_ref,
    objective_scale,
)
from patrol.data_types import SequenceRecord

logger = logging.getLogger(__name__)


@dataclass
class TchebycheffGreedyConfig:
    batch_size: int = 40
    binding_alpha: float = 1.0
    dev_alpha: float = 1.0
    rho: float = 0.05
    ucb_beta: float = 1.96
    use_ucb: bool = True
    seed: Optional[int] = None
    inverse_min_weight: bool = False
    objective_clip_quantile: Optional[dict[str, float]] = None


def select_batch_tchebycheff_greedy(
    records: list[SequenceRecord],
    variant_names: list[str],
    dev_keys: list[str],
    dev_signs: dict[str, float],
    config: TchebycheffGreedyConfig,
) -> list[int]:
    N = len(records)
    if N == 0:
        return []
    batch_size = min(config.batch_size, N)
    rng = np.random.default_rng(config.seed)

    K = len(variant_names)
    M = len(dev_keys)
    if K + M == 0:
        return list(rng.choice(N, size=batch_size, replace=False))

    alpha = np.array([config.binding_alpha] * K + [config.dev_alpha] * M, dtype=float)

    F, _ = build_objective_matrix(
        records, variant_names, dev_keys, dev_signs,
        use_ucb=config.use_ucb, ucb_beta=config.ucb_beta,
        objective_clip_quantile=config.objective_clip_quantile,
    )
    ref = nadir_ref(F)
    scale = objective_scale(F, ref)

    selected: list[int] = []
    remaining = list(range(N))
    for _ in range(batch_size):
        if not remaining:
            break
        w = rng.dirichlet(alpha)
        scores = aug_tche_min(
            F[remaining], w, ref, scale, config.rho,
            inverse_min_weight=config.inverse_min_weight,
        )
        best_local = int(np.argmax(scores))
        selected.append(remaining.pop(best_local))

    logger.info("tchebycheff_greedy: selected %d candidates", len(selected))
    return selected
