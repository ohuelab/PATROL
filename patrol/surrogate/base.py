"""Abstract surrogate-model interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from patrol.data_types import SequenceRecord


class AbstractSurrogate(ABC):
    """Predicts binding ΔΔG (μ, σ) for a batch of SequenceRecords."""

    @abstractmethod
    def fit(
        self,
        oracle_records: list[SequenceRecord],
        variant_names: list[str],
    ) -> None:
        """Train or update the surrogate from oracle-evaluated records."""

    @abstractmethod
    def predict(
        self,
        records: list[SequenceRecord],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (mu, sigma), each shape (N, K) for K variants."""
