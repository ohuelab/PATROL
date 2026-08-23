"""Composite developability that delegates to sub-implementations by key."""
from __future__ import annotations

import logging

from patrol.data_types import SequenceRecord
from patrol.developability.base import AbstractDevelopability

logger = logging.getLogger(__name__)


class CompositeDevelopability(AbstractDevelopability):
    """Routes ``enabled_keys`` to each sub-model. Sub-models silently ignore
    keys they don't handle."""

    def __init__(self, sub_models: list[AbstractDevelopability]) -> None:
        self._sub_models = sub_models

    def compute(
        self,
        records: list[SequenceRecord],
        enabled_keys: list[str],
        n_workers: int = 0,
    ) -> None:
        for sub in self._sub_models:
            sub.compute(records, enabled_keys, n_workers=n_workers)
