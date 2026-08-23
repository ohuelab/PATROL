"""Sequence embedding utilities used by surrogate models."""
from __future__ import annotations

import logging

import numpy as np
from Bio.Align import substitution_matrices

logger = logging.getLogger(__name__)

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def _blosum62_transform() -> np.ndarray:
    mat = substitution_matrices.load("BLOSUM62")
    arr = np.array(mat)[:20, :20]
    eigenvalues, eigenvectors = np.linalg.eigh(arr)
    return eigenvectors @ np.diag(np.sqrt(np.abs(eigenvalues)))


_BLOSUM_TRANSFORM: np.ndarray | None = None


def blosum_embedding(sequence: str) -> np.ndarray:
    """Encode a sequence via the BLOSUM62 eigendecomposition. Shape: (L*20,)."""
    global _BLOSUM_TRANSFORM
    if _BLOSUM_TRANSFORM is None:
        _BLOSUM_TRANSFORM = _blosum62_transform()

    encoded = []
    for ch in sequence.upper():
        idx = AA_TO_IDX.get(ch, -1)
        if idx == -1:
            encoded.append(np.zeros(20))
        else:
            encoded.append(_BLOSUM_TRANSFORM[idx])
    return np.concatenate(encoded).astype(np.float32)


def blosum_embeddings(sequences: list[str]) -> np.ndarray:
    return np.stack([blosum_embedding(s) for s in sequences])


def onehot_embedding(sequence: str) -> np.ndarray:
    L = len(sequence)
    arr = np.zeros((L, 20), dtype=np.float32)
    for i, ch in enumerate(sequence.upper()):
        idx = AA_TO_IDX.get(ch, -1)
        if idx >= 0:
            arr[i, idx] = 1.0
    return arr.flatten()


def onehot_embeddings(sequences: list[str]) -> np.ndarray:
    return np.stack([onehot_embedding(s) for s in sequences])


def ablang2_embeddings(
    paired_sequences: list[tuple[str, str]],
    device: str = "cpu",
) -> np.ndarray:
    """AbLang2 paired-mode seqcoding embeddings. Shape: (N, 480)."""
    import ablang2  # type: ignore
    logger.info("Loading AbLang2 for embedding (%d sequences)...", len(paired_sequences))
    model = ablang2.pretrained(model_to_use="ablang2-paired", random_init=False, device=device)
    embs = model(paired_sequences, mode="seqcoding")
    if hasattr(embs, "numpy"):
        return embs.numpy()
    import torch
    if isinstance(embs, torch.Tensor):
        return embs.detach().cpu().numpy()
    return np.array(embs)
