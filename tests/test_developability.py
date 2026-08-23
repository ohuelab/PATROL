"""Developability metrics that don't load any model."""
from __future__ import annotations

import math

from patrol.data_types import SequenceRecord
from patrol.developability.mock import MockDevelopability
from patrol.developability.protparam_dev import ProtParamDevelopability


def _rec(seq: str = "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIH") -> SequenceRecord:
    return SequenceRecord(
        cdrh3_seq=seq[-10:],
        full_heavy_seq=seq,
        light_seq="DIQ",
        mutations=[],
        cycle_generated=0,
    )


def test_protparam_fills_all_keys():
    recs = [_rec(), _rec("EVQLVES")]
    keys = ["ip_seq", "instability_index", "hydrophobicity"]
    ProtParamDevelopability().compute(recs, keys)
    for rec in recs:
        for k in keys:
            assert k in rec.dev_scores
            assert math.isfinite(rec.dev_scores[k]) or math.isnan(rec.dev_scores[k])


def test_mock_dev_seeded():
    recs = [_rec(), _rec()]
    d = MockDevelopability(seed=7)
    d.compute(recs, ["ip_seq", "hydrophobicity"])
    assert "ip_seq" in recs[0].dev_scores
    assert "hydrophobicity" in recs[0].dev_scores
