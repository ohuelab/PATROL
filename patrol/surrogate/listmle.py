"""End-to-end ListMLE surrogate.

Antibody-LM backbone fine-tuned with LoRA + per-variant scoring heads, trained
with the Plackett–Luce ranking loss. Supports AbLang2 and AntiFold backbones.

Uncertainty estimation:
  - n_ensemble == 1 → sigma is the constant 1.0 (use_ucb should be False)
  - n_ensemble > 1  → sigma is the std across the ensemble heads (UCB-friendly)
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from patrol.data_types import SequenceRecord
from patrol.surrogate.base import AbstractSurrogate

logger = logging.getLogger(__name__)


def listmle_loss(scores: torch.Tensor, relevance: torch.Tensor) -> torch.Tensor:
    """Plackett-Luce ranking loss."""
    if len(scores) < 2:
        return torch.tensor(0.0, device=scores.device, requires_grad=True)
    perm = relevance.argsort(descending=True)
    s = scores[perm]
    cumsums = torch.logcumsumexp(s.flip(0), dim=0).flip(0)
    return -(s - cumsums).mean()


class _ScoreHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.body = nn.Sequential(*layers)
        self.score_head = nn.Linear(prev, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.score_head(self.body(x)).squeeze(-1)


class E2EListMLESurrogate(AbstractSurrogate):
    """Trainable backbone + LoRA + ensemble of ranking heads.

    backbone: 'ablang2' or 'antifold'
    """

    def __init__(
        self,
        backbone: str = "ablang2",
        hidden_dims: Optional[list[int]] = None,
        lora_r: int = 4,
        lora_alpha: int = 8,
        n_ensemble: int = 1,
        lr: float = 5e-5,
        n_epochs: int = 50,
        seed: int = 42,
        device: str = "cpu",
        pdb_file: str = "",
        embed_batch_size: int = 64,
    ):
        self.backbone_name = backbone
        self.hidden_dims = hidden_dims or [256, 128]
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.n_ensemble = max(1, n_ensemble)
        self.lr = lr
        self.n_epochs = n_epochs
        self.seed = seed
        self.device = device
        self.pdb_file = pdb_file
        self.embed_batch_size = embed_batch_size

        self._backbone = None
        self._ablang2_full = None
        self._heads: dict[str, list[_ScoreHead]] = {}
        self._variant_names: list[str] = []
        self._is_fitted = False
        self._embed_dim: int = 0

        # AntiFold structural feature cache
        self._cached_coords = None
        self._cached_confidence = None
        self._cached_padding_mask = None
        self._cached_tokens_wt = None
        self._alphabet = None
        self._heavy_chain_len: int = 0

    # --- backbone loading ----------------------------------------------------

    def _load_backbone(self) -> None:
        if self._backbone is not None:
            return
        from peft import LoraConfig, get_peft_model

        if self.backbone_name == "ablang2":
            import ablang2  # type: ignore
            model = ablang2.pretrained(
                model_to_use="ablang2-paired", random_init=False, device=self.device,
            )
            lora_cfg = LoraConfig(
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
                lora_dropout=0.05,
                inference_mode=False,
            )
            model.AbRep = get_peft_model(model.AbRep, lora_cfg)
            self._backbone = model.AbRep
            self._ablang2_full = model
            self._embed_dim = 480
            return

        if self.backbone_name == "antifold":
            from antifold.main import load_model as _af_load_model  # type: ignore
            base_model = _af_load_model()
            lora_cfg = LoraConfig(
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
                lora_dropout=0.05,
                inference_mode=False,
            )
            self._backbone = get_peft_model(base_model, lora_cfg)
            self._backbone.to(self.device)
            self._embed_dim = 512
            return

        raise ValueError(f"Unknown backbone: {self.backbone_name!r}. Supported: ablang2, antifold")

    def _cache_antifold_features(self) -> None:
        import pandas as pd
        from pathlib import Path
        import antifold.esm.data  # type: ignore
        from antifold.esm_util_custom import CoordBatchConverter_mask_gpu  # type: ignore
        from antifold.if1_dataset import InverseData  # type: ignore

        pdb_path = Path(str(self.pdb_file))
        pdb_name = pdb_path.stem
        pdb_dir = str(pdb_path.parent)

        pdbs_csv = pd.DataFrame([{"pdb": pdb_name, "Hchain": "H", "Lchain": "L"}])
        alphabet = antifold.esm.data.Alphabet.from_architecture("invariant_gvp")
        self._alphabet = alphabet

        dataset = InverseData(gaussian_noise_flag=False, custom_chain_mode=False)
        dataset.populate(pdbs_csv, pdb_dir)
        collate_fn = CoordBatchConverter_mask_gpu(alphabet)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0,
        )

        batch = next(iter(dataloader))
        (coords, confidence, _strs, tokens, padding_mask,
         _loss_masks, _res_pos, posinschain_list, _targets) = batch

        self._cached_coords = coords.to(self.device)
        self._cached_confidence = confidence.to(self.device)
        self._cached_padding_mask = padding_mask.to(self.device)
        self._cached_tokens_wt = tokens.to(self.device)

        posinschain = posinschain_list[0]
        self._heavy_chain_len = sum(1 for p in posinschain if str(p).endswith("H"))

    def _extract_embedding(self, records: list[SequenceRecord]) -> torch.Tensor:
        if self.backbone_name == "ablang2":
            pairs = [(r.full_heavy_seq, r.light_seq) for r in records]
            tokens = self._ablang2_full.tokenizer(
                pairs, pad=True, w_extra_tkns=True, device=self.device,
            )
            hidden = self._backbone(tokens).last_hidden_states
            aa_mask = ((tokens >= 1) & (tokens <= 20)).float()
            pooled = (hidden * aa_mask.unsqueeze(-1)).sum(dim=1) / aa_mask.sum(dim=1, keepdim=True).clamp(min=1)
            return pooled

        if self.backbone_name == "antifold":
            if self._cached_coords is None:
                self._cache_antifold_features()
            B = len(records)
            tokens = self._cached_tokens_wt.expand(B, -1).clone()
            for b, r in enumerate(records):
                for i, aa in enumerate(r.full_heavy_seq):
                    if i >= self._heavy_chain_len:
                        break
                    tokens[b, 1 + i] = self._alphabet.get_idx(aa)
            coords = self._cached_coords.expand(B, -1, -1, -1)
            confidence = self._cached_confidence.expand(B, -1)
            padding_mask = self._cached_padding_mask.expand(B, -1)
            prev_output_tokens = tokens[:, :-1]

            features, _ = self._backbone.forward(
                coords, padding_mask, confidence, prev_output_tokens, features_only=True,
            )
            features = features.transpose(1, 2)
            L_H = self._heavy_chain_len
            return features[:, :L_H, :].mean(dim=1)

        raise ValueError(f"Unknown backbone: {self.backbone_name}")

    def _init_heads(self, variant_names: list[str]) -> None:
        torch.manual_seed(self.seed)
        for var in variant_names:
            if var not in self._heads:
                self._heads[var] = [
                    _ScoreHead(self._embed_dim, self.hidden_dims).to(self.device)
                    for _ in range(self.n_ensemble)
                ]

    # --- AbstractSurrogate ---------------------------------------------------

    def fit(self, oracle_records: list[SequenceRecord], variant_names: list[str]) -> None:
        self._variant_names = variant_names
        if not oracle_records:
            return

        self._load_backbone()
        self._init_heads(variant_names)
        torch.manual_seed(self.seed)

        valid = np.ones(len(oracle_records), dtype=bool)
        for var in variant_names:
            y_np = np.array([r.oracle_ddg.get(var, np.nan) for r in oracle_records])
            valid &= ~np.isnan(y_np)
        valid_records = [r for r, v in zip(oracle_records, valid) if v]
        if not valid_records:
            return

        ys: dict[str, torch.Tensor] = {}
        for var in variant_names:
            y_np = np.array([r.oracle_ddg[var] for r in valid_records])
            ys[var] = torch.tensor(-y_np, dtype=torch.float32, device=self.device)

        head_params = [
            p
            for var in variant_names
            for head in self._heads[var]
            for p in head.parameters()
        ]
        params = list(self._backbone.parameters()) + head_params
        opt = torch.optim.Adam(params, lr=self.lr)

        self._backbone.train()
        for var in variant_names:
            for head in self._heads[var]:
                head.train()

        N = len(valid_records)
        bs = self.embed_batch_size
        for _ in range(self.n_epochs):
            opt.zero_grad()
            for s in range(0, N, bs):
                e = min(s + bs, N)
                X_chunk = self._extract_embedding(valid_records[s:e])
                chunk_loss = torch.tensor(0.0, device=self.device)
                for var in variant_names:
                    rel = ys[var][s:e]
                    for head in self._heads[var]:
                        scores = head(X_chunk)
                        chunk_loss = chunk_loss + listmle_loss(scores, rel)
                n_heads_total = len(variant_names) * self.n_ensemble
                chunk_loss = chunk_loss * (e - s) / (N * n_heads_total)
                chunk_loss.backward()
            opt.step()

        self._is_fitted = True

    def predict(self, records: list[SequenceRecord]) -> tuple[np.ndarray, np.ndarray]:
        n = len(records)
        n_var = max(len(self._variant_names), 1)
        if not self._is_fitted or not records:
            return np.zeros((n, n_var)), np.ones((n, n_var))

        self._backbone.eval()
        with torch.no_grad():
            bs = self.embed_batch_size
            chunks = [
                self._extract_embedding(records[s:s + bs])
                for s in range(0, n, bs)
            ]
            X = torch.cat(chunks, dim=0)

        mus = np.zeros((n, n_var))
        sigmas = np.ones((n, n_var))

        for j, var in enumerate(self._variant_names):
            heads = self._heads[var]
            all_scores = []
            for head in heads:
                head.eval()
                with torch.no_grad():
                    all_scores.append(head(X).cpu().numpy())
            scores_arr = np.stack(all_scores, axis=0)
            mus[:, j] = scores_arr.mean(axis=0)
            if self.n_ensemble > 1:
                sigmas[:, j] = np.maximum(scores_arr.std(axis=0), 1e-6)

        return mus, sigmas
