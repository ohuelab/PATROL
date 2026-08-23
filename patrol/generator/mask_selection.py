"""Stochastic selection of which mask positions to actually resample.

Each sample masks ``max_mutations`` positions chosen with probability
proportional to ``exp(-logprob_i / temperature)``: low-likelihood positions
(model thinks they should change) get higher probability of being picked.
Whether a position actually changes is then up to the model — sampling the
wild-type residue at a masked position is a valid no-op outcome.

Mask-position selection is intentionally outside the residue policy: gradients
do not flow through it.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def select_mask_positions(
    mask_indices: list[int],
    max_mutations: Optional[int],
    per_position_logprob: Optional[np.ndarray],
    temperature: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> list[int]:
    if rng is None:
        rng = np.random.default_rng()

    M = len(mask_indices)
    if not mask_indices:
        return []

    if max_mutations is None or max_mutations >= M:
        return list(mask_indices)

    k = max(1, min(max_mutations, M))
    if k >= M:
        return list(mask_indices)

    if per_position_logprob is not None and len(per_position_logprob) == M:
        neg_lp = -np.asarray(per_position_logprob, dtype=np.float64)
        neg_lp = neg_lp - neg_lp.max()
        if temperature > 0:
            neg_lp = neg_lp / temperature
        weights = np.exp(neg_lp)
        total = weights.sum()
        mask_prob = weights / total if total > 0 else np.ones(M) / M
    else:
        mask_prob = np.ones(M, dtype=np.float64) / M

    chosen_local = rng.choice(M, size=k, replace=False, p=mask_prob)
    return sorted(mask_indices[i] for i in chosen_local)


def sample_ar_order(
    selected: list[int],
    per_position_logprob: Optional[np.ndarray],
    temperature: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> list[int]:
    """Order the selected positions by Gumbel-top-k over per-position log-probs.

    High-confidence (high WT log-prob) positions decode first to act as context
    for the rest. ``temperature`` is clamped to ≥0.3 to keep ordering stochastic.
    """
    if rng is None:
        rng = np.random.default_rng()

    M = len(selected)
    if M <= 1 or per_position_logprob is None or len(per_position_logprob) != M:
        order = list(selected)
        rng.shuffle(order)
        return order

    tau = max(float(temperature), 0.3)
    lp = np.asarray(per_position_logprob, dtype=np.float64)
    gumbel = rng.gumbel(size=M)
    scores = lp / tau + gumbel
    order_local = np.argsort(-scores)
    return [selected[i] for i in order_local]
