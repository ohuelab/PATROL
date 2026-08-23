"""Deduplication and Hamming-diversity filtering for oversampled candidates.

Pipeline:
  1. Drop exact duplicates against the replay buffer and within the new batch.
  2. Sort by generator log-prob (highest first; None → -inf).
  3. If ``min_hamming > 0``, greedily keep candidates that satisfy the
     Hamming-distance constraint against both buffer and intra-batch picks.
  4. Stage-relax: drop the Hamming constraint to fill remaining slots; finally
     allow duplicates if the unique pool is exhausted (with a warning).
"""
from __future__ import annotations

import logging

import numpy as np

from patrol.data_types import SequenceRecord

logger = logging.getLogger(__name__)


def _hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        return max(len(a), len(b))
    return sum(x != y for x, y in zip(a, b))


def _hamming_to_set(seq: str, seqs: list[str]) -> int:
    if not seqs:
        return len(seq)
    return min(_hamming(seq, s) for s in seqs)


def select_diverse_candidates(
    candidates: list[SequenceRecord],
    n_select: int,
    existing_seqs: set[str],
    min_hamming: int = 0,
) -> list[SequenceRecord]:
    seen: set[str] = set(existing_seqs)
    unique: list[SequenceRecord] = []
    for rec in candidates:
        if rec.cdrh3_seq not in seen:
            unique.append(rec)
            seen.add(rec.cdrh3_seq)

    if not unique:
        return []

    unique.sort(
        key=lambda r: r.generator_logprob if r.generator_logprob is not None else -np.inf,
        reverse=True,
    )

    if min_hamming <= 0:
        return unique[:n_select]

    buffer_list = list(existing_seqs)
    selected: list[SequenceRecord] = []
    for rec in unique:
        if _hamming_to_set(rec.cdrh3_seq, buffer_list) < min_hamming:
            continue
        if selected and _hamming_to_set(
            rec.cdrh3_seq, [s.cdrh3_seq for s in selected]
        ) < min_hamming:
            continue
        selected.append(rec)
        if len(selected) >= n_select:
            return selected

    if len(selected) < n_select:
        selected_set = {r.cdrh3_seq for r in selected}
        for rec in unique:
            if rec.cdrh3_seq in selected_set:
                continue
            selected.append(rec)
            selected_set.add(rec.cdrh3_seq)
            if len(selected) >= n_select:
                break

    if len(selected) < n_select:
        logger.warning(
            "select_diverse_candidates: unique pool exhausted; "
            "filling with duplicates to reach %d", n_select,
        )
        for rec in candidates:
            if len(selected) >= n_select:
                break
            if rec not in selected:
                selected.append(rec)

    return selected
