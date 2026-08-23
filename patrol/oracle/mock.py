"""In-process mock oracle for tests and smoke runs."""
from __future__ import annotations

import numpy as np

from patrol.data_types import SequenceRecord
from patrol.oracle.base import AbstractOracle


class MockOracle(AbstractOracle):
    """Returns ΔΔG ~ N(0, 3) for each sequence and variant.

    The mock is deterministic given ``seed``: identical record orderings produce
    identical results. The wildtype (zero mutations) is always assigned 0.0.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def evaluate(
        self,
        records: list[SequenceRecord],
        variant_names: list[str],
    ) -> dict[str, list[float]]:
        n = len(records)
        result: dict[str, list[float]] = {}
        for var in variant_names:
            samples = self.rng.normal(loc=0.0, scale=3.0, size=n).tolist()
            for i, rec in enumerate(records):
                if not rec.mutations:
                    samples[i] = 0.0
            result[var] = samples
        return result
