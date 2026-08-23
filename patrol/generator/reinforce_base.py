"""Shared REINFORCE training logic for sequence generators.

Subclasses (AbLang2, AntiFold, ...) implement the model-specific
log-probability computation and single-sample generation. This module provides
the group-normalized REINFORCE update with reverse-KL regularization.
"""
from __future__ import annotations

import logging
from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from patrol.data_types import SequenceRecord
from patrol.generator.base import AbstractGenerator
from patrol.generator.mask_selection import select_mask_positions

logger = logging.getLogger(__name__)


@dataclass
class ARReinforceConfig:
    """Common REINFORCE hyperparameters for autoregressive generators."""
    group_size: int = 16
    kl_coeff: float = 0.01
    lr: float = 5e-5
    n_epochs: int = 1
    seed: int = 42
    train_mini_batch: int = 16


def policy_log_probs(
    logits: torch.Tensor,
    temperature: float | torch.Tensor,
    additive_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return categorical log probabilities under a sampling transformation."""
    temperatures = torch.as_tensor(
        temperature, dtype=logits.dtype, device=logits.device,
    )
    if temperatures.ndim == 1 and logits.ndim > 1:
        temperatures = temperatures.reshape(
            (temperatures.shape[0],) + (1,) * (logits.ndim - 1)
        )
    if not torch.isfinite(temperatures).all() or (temperatures <= 0).any():
        raise ValueError("sampling temperature must be finite and positive")

    transformed = logits / temperatures
    if additive_bias is not None:
        transformed = transformed + additive_bias
    log_probs = torch.log_softmax(transformed, dim=-1)
    if not torch.isfinite(log_probs).all():
        raise FloatingPointError("policy log probabilities are not finite")
    return log_probs


def importance_weighted_reinforce_loss(
    current_log_probs: torch.Tensor,
    behavior_log_probs: torch.Tensor,
    reference_log_probs: Optional[torch.Tensor],
    advantages: torch.Tensor,
    kl_coeff: float,
    normalizer: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate E_mu[(pi/mu) * (-advantage + beta * log(pi/reference))]."""
    if normalizer <= 0:
        raise ValueError("normalizer must be positive")
    if not (
        current_log_probs.shape == behavior_log_probs.shape == advantages.shape
    ):
        raise ValueError("current, behavior, and advantage tensors must have equal shape")
    if not torch.isfinite(current_log_probs).all():
        raise FloatingPointError("current-policy log probabilities are not finite")
    if not torch.isfinite(behavior_log_probs).all():
        raise FloatingPointError("behavior-policy log probabilities are not finite")
    if not torch.isfinite(advantages).all():
        raise FloatingPointError("advantages are not finite")

    calculation_dtype = (
        torch.float64 if current_log_probs.dtype in (torch.float16, torch.float32)
        else current_log_probs.dtype
    )
    current = current_log_probs.to(calculation_dtype)
    behavior = behavior_log_probs.detach().to(calculation_dtype)
    advantage = advantages.detach().to(calculation_dtype)
    importance = torch.exp(current - behavior)
    if not torch.isfinite(importance).all():
        raise FloatingPointError("importance weights are not finite")

    pg_loss = -(importance * advantage).sum() / normalizer
    if kl_coeff > 0:
        if reference_log_probs is None:
            raise ValueError("reference-policy log probabilities are required")
        if reference_log_probs.shape != current_log_probs.shape:
            raise ValueError("reference and current log probabilities must have equal shape")
        if not torch.isfinite(reference_log_probs).all():
            raise FloatingPointError("reference-policy log probabilities are not finite")
        reference = reference_log_probs.detach().to(calculation_dtype)
        reverse_kl = (importance * (current - reference)).sum() / normalizer
    else:
        reverse_kl = current.new_zeros(())

    loss = pg_loss + kl_coeff * reverse_kl
    return loss, pg_loss, reverse_kl, importance


class AutoregressiveReinforceBase(AbstractGenerator):
    """Base class for autoregressive REINFORCE trainers.

    Subclasses implement:
      load_model()                 — load + LoRA-wrap policy + reference, set _opt
      _compute_log_probs()         — log π(y | structure) for a batch
      _compute_position_likelihood() — per-position WT log-prob (for mask selection)
      _generate_single()           — one rollout from the current policy

    ``uses_sampling_order = False`` for order-invariant factorisations (AntiFold).
    """

    uses_sampling_order: bool = True

    def __init__(
        self,
        config: Optional[ARReinforceConfig] = None,
        pdb_file: str = "",
        lora_r: int = 4,
        lora_alpha: int = 8,
        device: str = "cpu",
        max_mutations: Optional[int] = None,
        mask_temperature: float = 1.0,
        use_lora: bool = True,
    ) -> None:
        self.config = config or ARReinforceConfig()
        self.pdb_file = Path(pdb_file)
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.device = device
        self.max_mutations = max_mutations
        self.mask_temperature = mask_temperature
        self.use_lora = use_lora

        self._model: Optional[nn.Module] = None
        self._ref_model: Optional[nn.Module] = None
        self._opt: Optional[torch.optim.Optimizer] = None
        self._np_rng = np.random.default_rng(self.config.seed)

        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

    @abstractmethod
    def load_model(self) -> None: ...

    @abstractmethod
    def _compute_log_probs(
        self,
        model: nn.Module,
        heavy_seqs: list[str],
        mask_indices_per_seq: list[list[int]],
        temperatures_per_seq: list[float],
        sampling_orders_per_seq: Optional[list[Optional[list[int]]]] = None,
    ) -> torch.Tensor: ...

    @abstractmethod
    def _compute_position_likelihood(
        self,
        heavy_seq: str,
        mask_indices: list[int],
    ) -> np.ndarray: ...

    @abstractmethod
    def _generate_single(
        self,
        wt_record: SequenceRecord,
        mask_indices: list[int],
        temperature: float = 1.0,
    ) -> SequenceRecord: ...

    # AbstractGenerator -----------------------------------------------------

    def generate(
        self,
        n: int,
        wt_record: SequenceRecord,
        mask_indices: list[int],
        cycle: int = 0,
        temperature: float = 1.0,
    ) -> list[SequenceRecord]:
        if self._model is None:
            self.load_model()

        self._model.eval()

        with torch.no_grad():
            if self.max_mutations is not None and self.max_mutations < len(mask_indices):
                position_logprobs = self._compute_position_likelihood(
                    wt_record.full_heavy_seq, mask_indices
                )
            else:
                position_logprobs = None

        records: list[SequenceRecord] = []
        G = self.config.group_size
        n_groups = -(-n // G)

        with torch.no_grad():
            for g in range(n_groups):
                # Same masked positions across the group → group-relative advantage
                # measures residue choice rather than mask difficulty.
                selected = select_mask_positions(
                    mask_indices,
                    self.max_mutations,
                    per_position_logprob=position_logprobs,
                    temperature=self.mask_temperature,
                    rng=self._np_rng,
                )
                n_in_group = min(G, n - g * G)
                for _ in range(n_in_group):
                    rec = self._generate_single(wt_record, selected, temperature)
                    rec.cycle_generated = cycle
                    rec.masked_positions = selected
                    if mask_indices:
                        lo_full = min(mask_indices)
                        hi_full = max(mask_indices)
                        rec.cdrh3_seq = rec.full_heavy_seq[lo_full: hi_full + 1]
                    records.append(rec)
        return records

    def update(
        self,
        records: list[SequenceRecord],
        variant_names: list[str],
        dev_keys: list[str],
        dev_signs: dict[str, float],
        mask_indices: Optional[list[int]] = None,
        **kwargs,
    ) -> dict:
        reward_ctx = kwargs.get("reward_ctx")
        if reward_ctx is None or mask_indices is None:
            return {}
        return self.train_step(records, reward_ctx, mask_indices)

    # Policy update ---------------------------------------------------------

    def train_step(
        self,
        records: list[SequenceRecord],
        reward_ctx,
        mask_indices: list[int],
    ) -> dict[str, float]:
        from patrol.acquisition.utils import (
            _build_advantage_groups,
            compute_scalar_reward,
            sample_dirichlet_weights,
        )

        if self._model is None:
            self.load_model()

        N = len(records)
        if N == 0:
            return {"loss": 0.0, "pg_loss": 0.0, "kl_loss": 0.0, "mean_reward": 0.0}

        all_subgroups = _build_advantage_groups(
            records, mask_indices, self.config.group_size, self._np_rng,
        )
        advantages = np.zeros(N)
        all_rewards = np.zeros(N)
        for group_idx in all_subgroups:
            w = sample_dirichlet_weights(
                reward_ctx.variant_names, reward_ctx.dev_keys,
                binding_alpha=reward_ctx.binding_alpha,
                dev_alpha=reward_ctx.dev_alpha,
                rng=self._np_rng,
                fixed_weights=reward_ctx.fixed_weight_vector,
            )
            r_group = np.array([
                compute_scalar_reward(
                    records[i], reward_ctx.variant_names, reward_ctx.dev_keys,
                    reward_ctx.dev_signs, w,
                    ref=reward_ctx.ref, scale=reward_ctx.scale,
                    aggregator=reward_ctx.aggregator,
                    inverse_min_weight=reward_ctx.inverse_min_weight,
                    rho=reward_ctx.rho,
                )
                for i in group_idx
            ])
            all_rewards[group_idx] = r_group
            mu, std = r_group.mean(), r_group.std() + 1e-8
            advantages[group_idx] = np.clip((r_group - mu) / std, -5.0, 5.0)

        heavy_seqs = [r.full_heavy_seq for r in records]
        mask_indices_per_seq = [
            r.masked_positions if r.masked_positions else mask_indices
            for r in records
        ]

        sampling_orders_per_seq: Optional[list[list[int]]]
        if self.uses_sampling_order:
            missing = [i for i, r in enumerate(records) if r.sampling_order is None]
            if missing:
                raise ValueError(
                    f"{self.__class__.__name__}: {len(missing)} of {N} records "
                    "lack sampling_order"
                )
            sampling_orders_per_seq = [list(r.sampling_order) for r in records]
        else:
            sampling_orders_per_seq = None

        missing_behavior = [i for i, r in enumerate(records) if r.generator_logprob is None]
        if missing_behavior:
            raise ValueError(
                f"{self.__class__.__name__}: {len(missing_behavior)} of {N} records "
                "lack generator_logprob"
            )
        behavior_log_probs = torch.tensor(
            [float(r.generator_logprob) for r in records],
            dtype=torch.float32,
            device=self.device,
        )
        temperatures_per_seq = [float(r.sampling_temperature) for r in records]

        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        mb = self.config.train_mini_batch
        if mb <= 0 or mb >= N:
            mb = N

        total_loss = total_pg = total_kl = 0.0
        total_mean_importance = total_max_importance = 0.0
        if self.config.n_epochs <= 0:
            raise ValueError("n_epochs must be positive")
        for _ in range(self.config.n_epochs):
            self._model.eval()
            self._opt.zero_grad()

            epoch_loss = epoch_pg = epoch_kl = 0.0
            epoch_importance_sum = 0.0
            epoch_max_importance = 0.0
            for s in range(0, N, mb):
                e = min(s + mb, N)
                orders_slice = (
                    sampling_orders_per_seq[s:e]
                    if sampling_orders_per_seq is not None else None
                )
                mb_lp = self._compute_log_probs(
                    self._model, heavy_seqs[s:e], mask_indices_per_seq[s:e],
                    temperatures_per_seq[s:e],
                    sampling_orders_per_seq=orders_slice,
                )
                if self.config.kl_coeff > 0 and self._ref_model is not None:
                    with torch.no_grad():
                        mb_ref = self._compute_log_probs(
                            self._ref_model, heavy_seqs[s:e], mask_indices_per_seq[s:e],
                            temperatures_per_seq[s:e],
                            sampling_orders_per_seq=orders_slice,
                        )
                else:
                    mb_ref = None

                mb_loss, mb_pg, mb_kl, mb_importance = (
                    importance_weighted_reinforce_loss(
                        current_log_probs=mb_lp,
                        behavior_log_probs=behavior_log_probs[s:e],
                        reference_log_probs=mb_ref,
                        advantages=adv_t[s:e],
                        kl_coeff=self.config.kl_coeff,
                        normalizer=N,
                    )
                )
                mb_loss.backward()

                epoch_loss += mb_loss.item()
                epoch_pg += mb_pg.item()
                epoch_kl += mb_kl.item()
                epoch_importance_sum += mb_importance.detach().sum().item()
                epoch_max_importance = max(
                    epoch_max_importance, mb_importance.detach().max().item(),
                )

            torch.nn.utils.clip_grad_norm_(
                [p for p in self._model.parameters() if p.requires_grad], 1.0,
            )
            self._opt.step()

            total_loss += epoch_loss
            total_pg += epoch_pg
            total_kl += epoch_kl
            total_mean_importance += epoch_importance_sum / N
            total_max_importance += epoch_max_importance

        n_ep = self.config.n_epochs
        return {
            "loss": total_loss / n_ep,
            "pg_loss": total_pg / n_ep,
            "kl_loss": total_kl / n_ep,
            "mean_reward": float(all_rewards.mean()),
            "mean_importance_weight": total_mean_importance / n_ep,
            "max_importance_weight": total_max_importance / n_ep,
        }

    # Checkpointing ---------------------------------------------------------

    def save_checkpoint(self, path) -> None:
        if self._model is None:
            return
        ckpt = {
            "model_state_dict": self._model.state_dict(),
            "optimizer_state_dict": self._opt.state_dict() if self._opt is not None else None,
            "np_rng_state": self._np_rng.__getstate__(),
        }
        torch.save(ckpt, path)

    def load_checkpoint(self, path) -> None:
        if self._model is None:
            self.load_model()
        ckpt = torch.load(path, map_location=self.device)
        self._model.load_state_dict(ckpt["model_state_dict"])
        if self._opt is not None and ckpt.get("optimizer_state_dict") is not None:
            self._opt.load_state_dict(ckpt["optimizer_state_dict"])
        if "np_rng_state" in ckpt:
            self._np_rng.__setstate__(ckpt["np_rng_state"])
