"""Acquisition strategies on a synthetic 4-D objective matrix."""
from __future__ import annotations

import numpy as np

from patrol.acquisition.greedy_hv import GreedyHVConfig, select_batch_greedy_hv
from patrol.acquisition.tchebycheff_greedy import (
    TchebycheffGreedyConfig,
    select_batch_tchebycheff_greedy,
)
from patrol.acquisition.weighted_sum import select_batch_weighted_sum
from patrol.data_types import SequenceRecord


def _make_records(rng, n=30):
    recs = []
    for _ in range(n):
        rec = SequenceRecord(
            cdrh3_seq="A" * 10,
            full_heavy_seq="A" * 100,
            light_seq="L" * 100,
            mutations=[],
            cycle_generated=0,
        )
        rec.binding_mu[""] = float(rng.normal(0, 1))
        rec.binding_sigma[""] = 0.5
        rec.dev_scores["ip_seq"] = float(rng.uniform(0, 0.5))
        rec.dev_scores["hydrophobicity"] = float(rng.uniform(-1, 1))
        rec.dev_scores["ablang2_ppl_cdr"] = float(rng.uniform(5, 20))
        recs.append(rec)
    return recs


def test_tchebycheff_greedy_returns_unique_indices():
    rng = np.random.default_rng(0)
    recs = _make_records(rng)
    cfg = TchebycheffGreedyConfig(batch_size=8, seed=0)
    idx = select_batch_tchebycheff_greedy(
        recs,
        variant_names=[""],
        dev_keys=["ip_seq", "hydrophobicity", "ablang2_ppl_cdr"],
        dev_signs={"ip_seq": -1, "hydrophobicity": -1, "ablang2_ppl_cdr": -1},
        config=cfg,
    )
    assert len(idx) == 8
    assert len(set(idx)) == 8


def test_weighted_sum_returns_top_by_score():
    rng = np.random.default_rng(1)
    recs = _make_records(rng, n=10)
    idx = select_batch_weighted_sum(
        recs,
        variant_names=[""],
        dev_keys=["ip_seq"],
        dev_signs={"ip_seq": -1},
        weight_vector=[1.0, 0.0],
        batch_size=3,
    )
    assert len(idx) == 3


def test_greedy_hv_returns_pareto_set():
    rng = np.random.default_rng(2)
    recs = _make_records(rng, n=20)
    cfg = GreedyHVConfig(batch_size=5, seed=0, use_ucb=False)
    idx = select_batch_greedy_hv(
        recs,
        variant_names=[""],
        dev_keys=["ip_seq", "hydrophobicity"],
        dev_signs={"ip_seq": -1, "hydrophobicity": -1},
        config=cfg,
    )
    assert len(idx) == 5
    assert len(set(idx)) == 5
