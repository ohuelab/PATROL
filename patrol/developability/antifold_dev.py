"""AntiFold structure-conditioned NLL as a developability metric.

AntiFold is non-autoregressive (position-independent log-probs given the
backbone). We run it once on the WT PDB to cache a per-position log-prob
matrix, then ``compute()`` is just a lookup and average over the heavy chain.

Optional: requires the ``antifold`` package. Disabled unless
``DevelopabilityConfig.antifold_nll = True``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from patrol.data_types import SequenceRecord
from patrol.developability.base import AbstractDevelopability

logger = logging.getLogger(__name__)

_AMINO_LIST = list("ACDEFGHIKLMNPQRSTVWY")


class AntiFoldDevelopability(AbstractDevelopability):
    """``antifold_nll`` against a fixed WT PDB."""

    _HANDLED_KEYS = frozenset({"antifold_nll"})

    def __init__(self, pdb_file: str, device: str = "cpu") -> None:
        self._pdb_file = Path(pdb_file)
        self._device = device
        self._model: Optional[object] = None
        self._logprobs: Optional[np.ndarray] = None  # (L_H, 20)

    def compute(
        self,
        records: list[SequenceRecord],
        enabled_keys: list[str],
        n_workers: int = 0,
    ) -> None:
        if "antifold_nll" not in enabled_keys:
            return
        try:
            self._ensure_logprobs()
        except Exception as e:
            logger.warning("AntiFold NLL failed: %s — setting NaN for all", e)
            for rec in records:
                rec.dev_scores["antifold_nll"] = float("nan")
            return

        logprob_mat = self._logprobs
        aa_to_idx = {a: i for i, a in enumerate(_AMINO_LIST)}
        L_H = len(logprob_mat)

        for rec in records:
            nll = 0.0
            count = 0
            for pos in range(min(len(rec.full_heavy_seq), L_H)):
                aa_idx = aa_to_idx.get(rec.full_heavy_seq[pos], -1)
                if aa_idx >= 0:
                    nll -= float(logprob_mat[pos, aa_idx])
                    count += 1
            rec.dev_scores["antifold_nll"] = nll / max(count, 1)

    def _ensure_logprobs(self) -> None:
        if self._logprobs is not None:
            return
        import pandas as pd
        import torch
        import torch.nn.functional as F
        from antifold.main import (  # type: ignore
            df_logits_to_logprobs as _df_logits_to_logprobs,  # noqa: F401
            get_pdbs_logits,
            load_model,
        )

        if self._model is None:
            self._model = load_model()
            self._model.eval()

        pdbs_csv = pd.DataFrame([{
            "pdb": self._pdb_file.stem,
            "Hchain": "H",
            "Lchain": "L",
        }])

        df_logits_list = get_pdbs_logits(
            self._model,
            pdbs_csv,
            str(self._pdb_file.parent),
            out_dir=False,
            batch_size=1,
            extract_embeddings=False,
            save_flag=False,
        )
        if not df_logits_list:
            raise RuntimeError(f"AntiFold returned empty logits for {self._pdb_file}")

        df_logits = df_logits_list[0]
        df_h = df_logits[df_logits["pdb_chain"] == "H"].reset_index(drop=True)
        logit_mat = torch.tensor(df_h[_AMINO_LIST].values, dtype=torch.float32)
        self._logprobs = F.log_softmax(logit_mat, dim=-1).numpy()
