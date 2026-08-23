"""AbLang2 pseudo-perplexity (PPL) as a developability metric.

Two metrics:
  ablang2_ppl_full : score every heavy-chain position
  ablang2_ppl_cdr  : score only positions in ``mask_indices`` (typically CDR-H3)

Both use the same per-position masked-LM forward pass; when both are requested
each unique position is computed once and aggregated into both buckets.

Implementation notes:
  - Paired input is a single string ``f"{heavy}|{light}"``.
  - Tokenizer is invoked with ``w_extra_tkns=False`` so token-tensor column
    index == character index.
  - Logits come from ``model.AbLang(tokens)`` (full-vocab head). ``model.AbRep``
    returns embeddings, not logits, and would silently produce nonsense PPL.
  - Special tokens are masked to ``-inf`` before softmax.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

from patrol.data_types import SequenceRecord
from patrol.developability.base import AbstractDevelopability

logger = logging.getLogger(__name__)


class AbLang2Developability(AbstractDevelopability):
    """Compute AbLang2 PPL over full VH and/or the CDR positions."""

    _HANDLED_KEYS = frozenset({"ablang2_ppl_full", "ablang2_ppl_cdr"})

    def __init__(
        self,
        wt_heavy: str,
        wt_light: str,
        mask_indices: list[int],
        device: str = "cpu",
        cache_dir=None,
    ) -> None:
        self._wt_heavy = wt_heavy
        self._wt_light = wt_light
        self._mask_indices = list(mask_indices)
        self._device = device
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._model = None

    def compute(
        self,
        records: list[SequenceRecord],
        enabled_keys: list[str],
        n_workers: int = 0,
    ) -> None:
        want_full = "ablang2_ppl_full" in enabled_keys
        want_cdr = "ablang2_ppl_cdr" in enabled_keys
        if not (want_full or want_cdr):
            return

        score_keys = []
        if want_full: score_keys.append("ablang2_ppl_full")
        if want_cdr:  score_keys.append("ablang2_ppl_cdr")

        cache = None
        if self._cache_dir is not None:
            from patrol.developability.cache import DevCache
            cache = DevCache(self._cache_dir / "ablang2_ppl.tsv", score_keys=score_keys)

        uncached: list[SequenceRecord] = []
        for rec in records:
            hit = cache.get(rec.full_heavy_seq) if cache is not None else None
            if hit is not None and all(k in hit for k in score_keys):
                rec.dev_scores.update({k: hit[k] for k in score_keys})
                continue
            uncached.append(rec)

        if not uncached:
            return

        try:
            self._compute_ppl(uncached, want_full, want_cdr, cache)
        except Exception as e:
            logger.warning("AbLang2 PPL failed: %s — setting NaN for all", e)
            for rec in uncached:
                if want_full: rec.dev_scores["ablang2_ppl_full"] = float("nan")
                if want_cdr:  rec.dev_scores["ablang2_ppl_cdr"]  = float("nan")

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import ablang2  # type: ignore
        self._model = ablang2.pretrained(
            model_to_use="ablang2-paired",
            random_init=False,
            device=self._device,
        )

    _BATCH_SIZE: int = 512

    def _compute_ppl(
        self,
        records: list[SequenceRecord],
        want_full: bool,
        want_cdr: bool,
        cache,
    ) -> None:
        import torch
        import torch.nn.functional as F

        self._load_model()

        tokenizer = self._model.tokenizer
        aa_to_token = tokenizer.aa_to_token
        special = torch.tensor(
            list(tokenizer.all_special_tokens),
            dtype=torch.long,
            device=self._device,
        )

        positions: set[int] = set()
        if want_full:
            positions.update(range(len(self._wt_heavy)))
        if want_cdr:
            positions.update(self._mask_indices)
        pos_list = sorted(positions)

        cdr_set = set(self._mask_indices)
        special_set = set(special.tolist())
        n = len(records)
        nll_full = [0.0] * n
        cnt_full = [0] * n
        nll_cdr  = [0.0] * n
        cnt_cdr  = [0] * n

        light = self._wt_light
        bs = self._BATCH_SIZE
        for pos in pos_list:
            in_cdr = pos in cdr_set
            for chunk_start in range(0, n, bs):
                chunk = records[chunk_start:chunk_start + bs]
                masked_seqs = []
                for rec in chunk:
                    heavy = list(rec.full_heavy_seq)
                    heavy[pos] = "*"
                    masked_seqs.append(f"{''.join(heavy)}|{light}")

                tokens = tokenizer(
                    masked_seqs, pad=True, w_extra_tkns=False, device=self._device,
                )

                with torch.no_grad():
                    logits = self._model.AbLang(tokens)
                logits[:, :, special] = -float("inf")

                pos_log_probs = F.log_softmax(logits[:, pos, :], dim=-1)

                for b_i, rec in enumerate(chunk):
                    rec_i = chunk_start + b_i
                    aa = rec.full_heavy_seq[pos].upper()
                    tok_id = aa_to_token.get(aa)
                    if tok_id is None or tok_id in special_set:
                        continue
                    nll = -pos_log_probs[b_i, tok_id].item()
                    if want_full:
                        nll_full[rec_i] += nll
                        cnt_full[rec_i] += 1
                    if want_cdr and in_cdr:
                        nll_cdr[rec_i] += nll
                        cnt_cdr[rec_i] += 1

        for rec_i, rec in enumerate(records):
            written: dict[str, float] = {}
            if want_full:
                val = math.exp(nll_full[rec_i] / cnt_full[rec_i]) if cnt_full[rec_i] else float("nan")
                rec.dev_scores["ablang2_ppl_full"] = val
                written["ablang2_ppl_full"] = val
            if want_cdr:
                val = math.exp(nll_cdr[rec_i] / cnt_cdr[rec_i]) if cnt_cdr[rec_i] else float("nan")
                rec.dev_scores["ablang2_ppl_cdr"] = val
                written["ablang2_ppl_cdr"] = val
            if cache is not None:
                cache.append(rec.full_heavy_seq, written)
