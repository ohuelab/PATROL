"""Abstract developability interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

from patrol.data_types import SequenceRecord


class AbstractDevelopability(ABC):
    """Compute developability scores for a batch of sequences."""

    @abstractmethod
    def compute(
        self,
        records: list[SequenceRecord],
        enabled_keys: list[str],
        n_workers: int = 0,
    ) -> None:
        """Fill ``rec.dev_scores[key]`` in-place for each record and key."""
