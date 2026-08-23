"""Uniform-random CDR mutation generator.

Selects ``max_mutations`` (or all) positions from ``mask_indices`` and resamples
each independently from the 20 standard amino acids. No language model.
"""
from __future__ import annotations

import logging
import random
import uuid
from typing import Optional

import numpy as np

from patrol.data_types import SequenceRecord
from patrol.generator.base import AbstractGenerator
from patrol.generator.mask_selection import select_mask_positions

logger = logging.getLogger(__name__)

_STD_AA = list("ACDEFGHIKLMNPQRSTVWY")


def _mutate_sequence(
    seq: str,
    mask_indices: list[int],
    rng: random.Random,
    candidates: list[str] = _STD_AA,
) -> tuple[str, list[str]]:
    seq_list = list(seq)
    mutations = []
    for idx in mask_indices:
        wt_aa = seq_list[idx]
        new_aa = rng.choice(candidates)
        seq_list[idx] = new_aa
        mutations.append(f"{wt_aa}{idx + 1}{new_aa}")
    return "".join(seq_list), mutations


class NaiveGenerator(AbstractGenerator):
    """Random sampling at masked positions."""

    def __init__(
        self,
        seed: int = 42,
        max_mutations: Optional[int] = None,
        mask_temperature: float = 1.0,
    ):
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)
        self.max_mutations = max_mutations
        self.mask_temperature = mask_temperature

    def generate(
        self,
        n: int,
        wt_record: SequenceRecord,
        mask_indices: list[int],
        cycle: int = 0,
        temperature: float = 1.0,
    ) -> list[SequenceRecord]:
        records = []
        for _ in range(n):
            selected = select_mask_positions(
                mask_indices,
                self.max_mutations,
                per_position_logprob=None,
                temperature=self.mask_temperature,
                rng=self._np_rng,
            )
            new_heavy, muts = _mutate_sequence(
                wt_record.full_heavy_seq, selected, self._rng
            )
            if mask_indices:
                lo, hi = min(mask_indices), max(mask_indices)
                new_cdrh3 = new_heavy[lo: hi + 1]
            else:
                new_cdrh3 = wt_record.cdrh3_seq

            rec = SequenceRecord(
                seq_id=str(uuid.uuid4())[:8],
                cdrh3_seq=new_cdrh3,
                full_heavy_seq=new_heavy,
                light_seq=wt_record.light_seq,
                mutations=muts,
                cycle_generated=cycle,
                masked_positions=selected,
                generator_logprob=len(selected) * np.log(1.0 / 20),
                sampling_temperature=float(temperature),
            )
            records.append(rec)
        return records
