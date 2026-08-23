"""Abstract oracle interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

from patrol.data_types import SequenceRecord


class AbstractOracle(ABC):
    """Evaluates binding ΔΔG for the sequences selected by the AL loop."""

    @abstractmethod
    def evaluate(
        self,
        records: list[SequenceRecord],
        variant_names: list[str],
    ) -> dict[str, list[float]]:
        """Return {variant_name: [ddg, ...]} aligned to the order of ``records``.

        Implementations are free to block (synchronous Rosetta call), poll an
        external CSV result file (CSVFileOracle), or wait on a job queue —
        PATROL only requires that ``evaluate`` eventually returns a complete
        result.
        """
