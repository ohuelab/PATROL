"""Sequence-only developability metrics from BioPython ProtParam.

  ip_seq            V-shaped isoelectric-point penalty (peak at pI=8.0).
  instability_index Guruprasad instability index.
  hydrophobicity    Kyte–Doolittle GRAVY score.

All three run on CPU in microseconds per sequence; no model loading.
"""
from __future__ import annotations

import logging

from patrol.data_types import SequenceRecord
from patrol.developability.base import AbstractDevelopability

logger = logging.getLogger(__name__)

_HANDLED_KEYS = frozenset({"ip_seq", "instability_index", "hydrophobicity"})


def _ip_seq_penalty(
    x: float,
    peak: float = 8.0,
    x_lower: float = 6.7,
    x_upper: float = 9.05,
) -> float:
    if x <= peak:
        return 0.5 - (0.5 / (peak - x_lower)) * (x - x_lower)
    return (0.5 / (x_upper - peak)) * (x - peak)


class ProtParamDevelopability(AbstractDevelopability):
    _HANDLED_KEYS = _HANDLED_KEYS

    def compute(
        self,
        records: list[SequenceRecord],
        enabled_keys: list[str],
        n_workers: int = 0,
    ) -> None:
        active = _HANDLED_KEYS & set(enabled_keys)
        if not active:
            return

        from Bio.SeqUtils.ProtParam import ProteinAnalysis

        for rec in records:
            seq = rec.full_heavy_seq.upper()
            try:
                pa = ProteinAnalysis(seq)
            except Exception:
                for k in active:
                    rec.dev_scores[k] = float("nan")
                continue

            if "ip_seq" in active:
                try:
                    rec.dev_scores["ip_seq"] = _ip_seq_penalty(pa.isoelectric_point())
                except Exception:
                    rec.dev_scores["ip_seq"] = float("nan")

            if "instability_index" in active:
                try:
                    rec.dev_scores["instability_index"] = pa.instability_index()
                except Exception:
                    rec.dev_scores["instability_index"] = float("nan")

            if "hydrophobicity" in active:
                try:
                    rec.dev_scores["hydrophobicity"] = pa.gravy()
                except Exception:
                    rec.dev_scores["hydrophobicity"] = float("nan")
