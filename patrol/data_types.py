"""Core data types for PATROL."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


@dataclass
class SequenceRecord:
    """Single CDR candidate with developability, surrogate, and oracle state."""

    cdrh3_seq: str
    full_heavy_seq: str
    light_seq: str
    mutations: list[str]
    cycle_generated: int

    masked_positions: list[int] = field(default_factory=list)
    generator_logprob: Optional[float] = None
    sampling_order: Optional[list[int]] = None
    sampling_temperature: float = 1.0

    seq_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    dev_scores: dict[str, float] = field(default_factory=dict)
    binding_mu: dict[str, float] = field(default_factory=dict)
    binding_sigma: dict[str, float] = field(default_factory=dict)

    oracle_ddg: dict[str, float] = field(default_factory=dict)
    oracle_cycle: Optional[int] = None

    @property
    def has_oracle(self) -> bool:
        return len(self.oracle_ddg) > 0


@dataclass
class ReplayBuffer:
    """Accumulates SequenceRecords across AL cycles."""

    records: list[SequenceRecord] = field(default_factory=list)
    _oracle_indices: set[int] = field(default_factory=set, repr=False)
    _cycle_starts: dict[int, int] = field(default_factory=dict, repr=False)

    def add_cycle(self, cycle_id: int, seqs: list[SequenceRecord]) -> None:
        self._cycle_starts[cycle_id] = len(self.records)
        self.records.extend(seqs)

    def mark_oracle(self, global_indices: list[int]) -> None:
        self._oracle_indices.update(global_indices)

    def get_oracle_records(self) -> list[SequenceRecord]:
        return [self.records[i] for i in sorted(self._oracle_indices)]

    def relabel_binding(self, predict_fn, variant_names: list[str]) -> None:
        if not self.records:
            return
        mus, sigmas = predict_fn(self.records)
        for i, rec in enumerate(self.records):
            for j, var in enumerate(variant_names):
                rec.binding_mu[var] = float(mus[i, j])
                rec.binding_sigma[var] = float(sigmas[i, j])

    def get_policy_update_data(
        self, max_records: Optional[int] = None,
    ) -> list[SequenceRecord]:
        recs = self.records
        if max_records and len(recs) > max_records:
            recs = recs[-max_records:]
        return recs

    @property
    def total_size(self) -> int:
        return len(self.records)

    @property
    def oracle_size(self) -> int:
        return len(self._oracle_indices)
