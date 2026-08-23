"""Mock developability: random per-key scores for tests and smoke runs."""
from __future__ import annotations

import numpy as np

from patrol.data_types import SequenceRecord
from patrol.developability.base import AbstractDevelopability

_MOCK_RANGES: dict[str, tuple[float, float]] = {
    "ablang2_ppl_full":  (2.0, 8.0),
    "ablang2_ppl_cdr":   (5.0, 20.0),
    "ip_seq":            (0.0, 0.5),
    "instability_index": (20.0, 60.0),
    "hydrophobicity":    (-1.0, 1.0),
    "antifold_nll":      (0.5, 3.0),
}


class MockDevelopability(AbstractDevelopability):
    def __init__(self, seed: int = 123):
        self.rng = np.random.default_rng(seed)

    def compute(
        self,
        records: list[SequenceRecord],
        enabled_keys: list[str],
        n_workers: int = 0,
    ) -> None:
        n = len(records)
        for key in enabled_keys:
            lo, hi = _MOCK_RANGES.get(key, (0.0, 1.0))
            values = self.rng.uniform(lo, hi, size=n)
            for rec, val in zip(records, values):
                rec.dev_scores[key] = float(val)
