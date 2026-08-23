"""Weighted-sum top-K acquisition."""
from __future__ import annotations

from typing import Optional

import numpy as np

from patrol.acquisition.utils import build_objective_matrix
from patrol.data_types import SequenceRecord


def select_batch_weighted_sum(
    candidates: list[SequenceRecord],
    variant_names: list[str],
    dev_keys: list[str],
    dev_signs: dict[str, float],
    weight_vector: Optional[list[float]],
    batch_size: int,
) -> list[int]:
    """Return the indices of the top-``batch_size`` candidates by F·w.

    ``weight_vector`` length must be K binding + M dev. None means uniform.
    """
    if not candidates:
        return []

    F, _ = build_objective_matrix(
        candidates,
        variant_names=variant_names,
        dev_keys=dev_keys,
        dev_signs=dev_signs,
        use_ucb=True,
    )

    d = F.shape[1]
    if weight_vector is None:
        w = np.ones(d, dtype=float) / d
    else:
        w = np.array(weight_vector, dtype=float)
        if len(w) != d:
            raise ValueError(
                f"weight_vector length {len(w)} != objective dim {d} "
                f"(K={len(variant_names)} binding + M={len(dev_keys)} dev)"
            )

    scores = F @ w
    top_k = int(min(batch_size, len(candidates)))
    return list(np.argsort(scores)[::-1][:top_k])
