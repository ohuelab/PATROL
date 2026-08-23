"""Sanity checks for the no-dependency embeddings."""
from __future__ import annotations

import numpy as np

from patrol.embeddings import blosum_embeddings, onehot_embeddings


def test_blosum_shape_and_determinism():
    seqs = ["ACDEFG", "GFEDCA"]
    embs = blosum_embeddings(seqs)
    assert embs.shape == (2, 6 * 20)
    embs2 = blosum_embeddings(seqs)
    np.testing.assert_allclose(embs, embs2)


def test_onehot_shape():
    embs = onehot_embeddings(["AAAA", "CCCC"])
    assert embs.shape == (2, 4 * 20)
    # Each row has exactly 4 ones
    assert int(embs.sum(axis=1)[0]) == 4
