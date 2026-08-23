"""Abstract generator interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

from patrol.data_types import SequenceRecord


class AbstractGenerator(ABC):
    """Generates antibody CDR sequence variants."""

    @abstractmethod
    def generate(
        self,
        n: int,
        wt_record: SequenceRecord,
        mask_indices: list[int],
        cycle: int,
        temperature: float = 1.0,
    ) -> list[SequenceRecord]:
        """Generate ``n`` candidates by mutating positions in ``mask_indices``."""

    def update(
        self,
        records: list[SequenceRecord],
        variant_names: list[str],
        dev_keys: list[str],
        dev_signs: dict[str, float],
        **kwargs,
    ):
        """Optional gradient update (default: no-op for stateless generators)."""

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        """Persist trainable state. Default: no-op."""

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """Restore trainable state. Default: no-op."""
