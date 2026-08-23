"""REINFORCE trainer for the AbLang2 masked LM.

Generation is autoregressive: at each step we mask one CDR position, condition
on the residues already chosen, and sample the next AA. The sampling order is
either uniformly random (default) or Gumbel-top-k weighted by frozen-reference
WT confidence (``order_strategy="confidence"``). Training uses the same AR
factorisation as generation.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from patrol.data_types import SequenceRecord
from patrol.generator.base import AbstractGenerator
from patrol.generator.mask_selection import sample_ar_order, select_mask_positions
from patrol.generator.reinforce_base import (
    importance_weighted_reinforce_loss,
    policy_log_probs,
)

logger = logging.getLogger(__name__)


# AbLang2 paired-tokenizer (w_extra_tkns=False) constants.
# Standard 20 AAs in AbLang2 vocabulary order; aligns with `tokenizer.aa_to_token`.
_ABLANG2_STD_AA_INDICES: list[int] = [
    4, 3, 6, 7, 13, 8, 9, 11, 10, 12,
    14, 2, 15, 5, 1, 16, 17, 20, 18, 19,
]
_ABLANG2_STD_AA_INDEX_MAP: dict[int, int] = {tok: i for i, tok in enumerate(_ABLANG2_STD_AA_INDICES)}


@dataclass
class ReinforceConfig:
    group_size: int = 16
    kl_coeff: float = 0.01
    lr: float = 5e-5
    n_epochs: int = 1
    seed: int = 42
    train_mini_batch: int = 16
    logprob_batch_size: int = 16
    generate_batch_size: int = 16


class ReinforceTrainer(AbstractGenerator):
    """LoRA-tuned AbLang2 with group-normalized REINFORCE."""

    def __init__(
        self,
        config: Optional[ReinforceConfig] = None,
        device: str = "cpu",
        lora_r: int = 4,
        lora_alpha: int = 8,
        max_mutations: Optional[int] = None,
        mask_temperature: float = 1.0,
        order_strategy: str = "random",
        order_temperature: float = 1.0,
        wt_logit_bias: float = 0.0,
        wildtype_heavy: str = "",
    ):
        self.config = config or ReinforceConfig()
        self.device = device
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.max_mutations = max_mutations
        self.mask_temperature = mask_temperature
        self.order_strategy = order_strategy
        self.order_temperature = order_temperature
        self.wt_logit_bias = wt_logit_bias
        self.wildtype_heavy = wildtype_heavy

        self._model = None
        self._ref_model = None
        self._ab_head = None
        self._opt = None
        self._ablang2_full = None
        self._np_rng = np.random.default_rng(self.config.seed)

        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

    def load_model(self) -> None:
        if self._model is not None:
            return
        import ablang2  # type: ignore
        from peft import LoraConfig, get_peft_model

        base = ablang2.pretrained(
            model_to_use="ablang2-paired", random_init=False, device=self.device,
        )
        self._ablang2_full = base

        import copy
        self._ref_model = copy.deepcopy(base.AbRep)
        self._ref_model.to(self.device)
        self._ref_model.eval()
        for p in self._ref_model.parameters():
            p.requires_grad_(False)

        lora_cfg = LoraConfig(
            r=self.lora_r, lora_alpha=self.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            lora_dropout=0.05, inference_mode=False,
        )
        self._model = get_peft_model(base.AbRep, lora_cfg)
        self._model.to(self.device)

        self._ab_head = base.AbLang.AbHead
        self._ab_head.to(self.device)
        self._ab_head.eval()
        for p in self._ab_head.parameters():
            p.requires_grad_(False)

        self._opt = torch.optim.Adam(
            [p for p in self._model.parameters() if p.requires_grad],
            lr=self.config.lr,
        )

    # --- forward helpers ---------------------------------------------------

    def _forward_logits(self, abrep, tokens) -> torch.Tensor:
        hidden = abrep(tokens).last_hidden_states
        return self._ab_head(hidden)

    def _compute_log_probs_with_model(
        self,
        abrep,
        heavy_seqs: list[str],
        light_seqs: list[str],
        mask_indices_per_seq: list[list[int]],
        temperatures_per_seq: list[float],
        sampling_orders_per_seq: Optional[list[Optional[list[int]]]] = None,
        logprob_batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        del mask_indices_per_seq
        if logprob_batch_size is None:
            logprob_batch_size = self.config.logprob_batch_size
        if sampling_orders_per_seq is None or any(
            order is None for order in sampling_orders_per_seq
        ):
            raise ValueError("sampling_order is required for AbLang2 policy evaluation")
        if len(temperatures_per_seq) != len(heavy_seqs):
            raise ValueError("one sampling temperature is required per sequence")
        return self._compute_log_probs_ar(
            abrep,
            heavy_seqs,
            light_seqs,
            sampling_orders_per_seq,
            temperatures_per_seq,
            logprob_batch_size,
        )

    def _compute_log_probs_ar(
        self,
        abrep,
        heavy_seqs,
        light_seqs,
        sampling_orders_per_seq,
        temperatures_per_seq,
        logprob_batch_size,
    ) -> torch.Tensor:
        B = len(heavy_seqs)
        stoi = self._ablang2_full.tokenizer.aa_to_token
        log_probs = torch.zeros(B, device=self.device)
        if B == 0:
            return log_probs
        max_M = max(len(o) for o in sampling_orders_per_seq)

        for step in range(max_M):
            active: list[int] = []
            masked_pairs: list[str] = []
            target_positions: list[int] = []
            for b in range(B):
                order_b = sampling_orders_per_seq[b]
                if step >= len(order_b):
                    continue
                h_list = list(heavy_seqs[b])
                for idx in order_b[step:]:
                    h_list[idx] = "*"
                light = light_seqs[b] if b < len(light_seqs) else light_seqs[0]
                masked_pairs.append(f"{''.join(h_list)}|{light}")
                target_positions.append(order_b[step])
                active.append(b)

            if not active:
                continue

            for batch_start in range(0, len(active), logprob_batch_size):
                batch_end = min(batch_start + logprob_batch_size, len(active))
                tokens = self._ablang2_full.tokenizer(
                    masked_pairs[batch_start:batch_end],
                    pad=True, w_extra_tkns=False, device=self.device,
                )
                logits = self._forward_logits(abrep, tokens)
                pos_t = torch.tensor(
                    target_positions[batch_start:batch_end],
                    device=self.device,
                    dtype=torch.long,
                )
                row_idx = torch.arange(batch_end - batch_start, device=self.device)
                aa_logits = logits[row_idx, pos_t, :][:, _ABLANG2_STD_AA_INDICES]
                bias = None
                if self.wt_logit_bias != 0:
                    if not self.wildtype_heavy:
                        raise ValueError("wildtype_heavy is required when wt_logit_bias is set")
                    bias = torch.zeros_like(aa_logits)
                    for local_b, pos in enumerate(target_positions[batch_start:batch_end]):
                        wt_tok = stoi.get(self.wildtype_heavy[pos])
                        if wt_tok in _ABLANG2_STD_AA_INDEX_MAP:
                            bias[local_b, _ABLANG2_STD_AA_INDEX_MAP[wt_tok]] = (
                                self.wt_logit_bias
                            )
                batch_temperatures = torch.tensor(
                    [
                        temperatures_per_seq[active[batch_start + local_b]]
                        for local_b in range(batch_end - batch_start)
                    ],
                    dtype=aa_logits.dtype,
                    device=self.device,
                )
                aa_log_probs = policy_log_probs(
                    aa_logits, batch_temperatures, additive_bias=bias,
                )
                for local_b in range(batch_end - batch_start):
                    global_b = active[batch_start + local_b]
                    pos = target_positions[batch_start + local_b]
                    label_tok = stoi.get(heavy_seqs[global_b][pos], -1)
                    label_local = _ABLANG2_STD_AA_INDEX_MAP.get(label_tok)
                    if label_local is None:
                        raise ValueError(
                            f"non-standard amino acid at heavy-chain position {pos}"
                        )
                    log_probs[global_b] = (
                        log_probs[global_b] + aa_log_probs[local_b, label_local]
                    )

        return log_probs

    def _compute_per_position_logprobs(
        self, heavy_seq: str, light_seq: str, mask_indices: list[int],
    ) -> np.ndarray:
        M = len(mask_indices)
        stoi = self._ablang2_full.tokenizer.aa_to_token
        logprobs = np.zeros(M, dtype=np.float64)
        with torch.no_grad():
            for j, mask_pos in enumerate(mask_indices):
                h_list = list(heavy_seq)
                h_list[mask_pos] = "*"
                tokens = self._ablang2_full.tokenizer(
                    [f"{''.join(h_list)}|{light_seq}"],
                    pad=True, w_extra_tkns=False, device=self.device,
                )
                logits = self._forward_logits(self._ref_model, tokens)
                aa_logits = logits[0, mask_pos, _ABLANG2_STD_AA_INDICES]
                lp = policy_log_probs(aa_logits, 1.0)
                label_tok = stoi.get(heavy_seq[mask_pos], -1)
                label_local = _ABLANG2_STD_AA_INDEX_MAP.get(label_tok)
                if label_local is not None:
                    logprobs[j] = lp[label_local].item()
        return logprobs

    # --- AbstractGenerator -------------------------------------------------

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
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("sampling temperature must be finite and positive")
        if not self.wildtype_heavy:
            self.wildtype_heavy = wt_record.full_heavy_seq
        elif self.wt_logit_bias != 0 and self.wildtype_heavy != wt_record.full_heavy_seq:
            raise ValueError("wildtype_heavy does not match the generation record")

        itos = self._ablang2_full.tokenizer.token_to_aa
        stoi = self._ablang2_full.tokenizer.aa_to_token

        with torch.no_grad():
            need_pos_lp = (
                (self.max_mutations is not None and self.max_mutations < len(mask_indices))
                or self.order_strategy == "confidence"
            )
            if need_pos_lp:
                position_logprobs = self._compute_per_position_logprobs(
                    wt_record.full_heavy_seq, wt_record.light_seq, mask_indices,
                )
            else:
                position_logprobs = None

        _mask_idx_to_local = (
            {pos: j for j, pos in enumerate(mask_indices)}
            if self.order_strategy == "confidence" and position_logprobs is not None
            else None
        )

        records: list[SequenceRecord] = []
        G = self.config.group_size
        n_groups = -(-n // G)
        gen_bs = max(1, self.config.generate_batch_size)
        n_aa = len(_ABLANG2_STD_AA_INDICES)

        with torch.no_grad():
            for g in range(n_groups):
                selected = select_mask_positions(
                    mask_indices, self.max_mutations,
                    per_position_logprob=position_logprobs,
                    temperature=self.mask_temperature, rng=self._np_rng,
                )
                n_in_group = min(G, n - g * G)
                sub_seeds = self._np_rng.integers(0, 2**31 - 1, size=n_in_group)
                sub_rngs = [np.random.default_rng(int(s)) for s in sub_seeds]

                if _mask_idx_to_local is not None:
                    sel_local = np.array([_mask_idx_to_local[pos] for pos in selected])
                    _lp_for_selected = position_logprobs[sel_local]
                else:
                    _lp_for_selected = None

                seq_lists: list[list[str]] = []
                orders: list[list[int]] = []
                mutations_acc: list[list[str]] = [[] for _ in range(n_in_group)]
                total_lps: list[float] = [0.0] * n_in_group
                for b in range(n_in_group):
                    seq_list = list(wt_record.full_heavy_seq)
                    for idx in selected:
                        seq_list[idx] = "*"
                    seq_lists.append(seq_list)
                    if self.order_strategy == "confidence" and _lp_for_selected is not None:
                        order_b = sample_ar_order(
                            selected, _lp_for_selected, self.order_temperature, sub_rngs[b],
                        )
                    else:
                        order_b = list(selected)
                        sub_rngs[b].shuffle(order_b)
                    orders.append(order_b)

                max_M = len(selected)
                for step in range(max_M):
                    masked_pairs: list[str] = []
                    target_positions: list[int] = []
                    active: list[int] = []
                    for b in range(n_in_group):
                        if step >= len(orders[b]):
                            continue
                        h_list = list(seq_lists[b])
                        for idx in orders[b][step:]:
                            h_list[idx] = "*"
                        masked_pairs.append(f"{''.join(h_list)}|{wt_record.light_seq}")
                        target_positions.append(orders[b][step])
                        active.append(b)

                    if not active:
                        continue

                    for chunk_start in range(0, len(active), gen_bs):
                        chunk_end = min(chunk_start + gen_bs, len(active))
                        tokens = self._ablang2_full.tokenizer(
                            masked_pairs[chunk_start:chunk_end],
                            pad=True, w_extra_tkns=False, device=self.device,
                        )
                        logits = self._forward_logits(self._model, tokens)
                        pos_t = torch.tensor(
                            target_positions[chunk_start:chunk_end],
                            device=self.device, dtype=torch.long,
                        )
                        row_idx = torch.arange(chunk_end - chunk_start, device=self.device)
                        aa_logits = logits[row_idx, pos_t, :][:, _ABLANG2_STD_AA_INDICES]
                        bias = None
                        if self.wt_logit_bias != 0:
                            bias = torch.zeros_like(aa_logits)
                            for i in range(chunk_end - chunk_start):
                                idx = target_positions[chunk_start + i]
                                wt_aa_ch = wt_record.full_heavy_seq[idx]
                                wt_tok = stoi.get(wt_aa_ch)
                                if wt_tok in _ABLANG2_STD_AA_INDEX_MAP:
                                    bias[i, _ABLANG2_STD_AA_INDEX_MAP[wt_tok]] = (
                                        self.wt_logit_bias
                                    )
                        aa_log_probs = policy_log_probs(
                            aa_logits, temperature, additive_bias=bias,
                        )
                        probs = aa_log_probs.exp().cpu().numpy()

                        for i in range(chunk_end - chunk_start):
                            b = active[chunk_start + i]
                            idx = target_positions[chunk_start + i]
                            p = probs[i].astype(np.float64)
                            p /= p.sum()
                            chosen_local = sub_rngs[b].choice(n_aa, p=p)
                            total_lps[b] += float(aa_log_probs[i, chosen_local].item())
                            new_tok = _ABLANG2_STD_AA_INDICES[chosen_local]
                            new_aa = itos[new_tok]
                            wt_aa = wt_record.full_heavy_seq[idx]
                            seq_lists[b][idx] = new_aa
                            mutations_acc[b].append(f"{wt_aa}{idx + 1}{new_aa}")

                lo, hi = min(mask_indices), max(mask_indices)
                for b in range(n_in_group):
                    new_heavy = "".join(seq_lists[b])
                    new_cdrh3 = new_heavy[lo: hi + 1]
                    records.append(SequenceRecord(
                        seq_id=str(uuid.uuid4())[:8],
                        cdrh3_seq=new_cdrh3,
                        full_heavy_seq=new_heavy,
                        light_seq=wt_record.light_seq,
                        mutations=mutations_acc[b],
                        cycle_generated=cycle,
                        masked_positions=selected,
                        generator_logprob=total_lps[b],
                        sampling_order=list(orders[b]),
                        sampling_temperature=float(temperature),
                    ))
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
                    rho=reward_ctx.rho,
                    aggregator=reward_ctx.aggregator,
                    inverse_min_weight=reward_ctx.inverse_min_weight,
                )
                for i in group_idx
            ])
            all_rewards[group_idx] = r_group
            mu, std = r_group.mean(), r_group.std() + 1e-8
            advantages[group_idx] = np.clip((r_group - mu) / std, -5.0, 5.0)

        heavy_seqs = [r.full_heavy_seq for r in records]
        light_seqs = [r.light_seq for r in records]
        mask_indices_per_seq = [
            r.masked_positions if r.masked_positions else mask_indices
            for r in records
        ]

        missing = [i for i, r in enumerate(records) if r.sampling_order is None]
        if missing:
            raise ValueError(
                f"ReinforceTrainer: {len(missing)} of {N} records lack sampling_order"
            )
        sampling_orders_per_seq = [list(r.sampling_order) for r in records]

        missing_behavior = [i for i, r in enumerate(records) if r.generator_logprob is None]
        if missing_behavior:
            raise ValueError(
                f"ReinforceTrainer: {len(missing_behavior)} of {N} records "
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
                mb_lp = self._compute_log_probs_with_model(
                    self._model, heavy_seqs[s:e], light_seqs[s:e],
                    mask_indices_per_seq[s:e],
                    temperatures_per_seq[s:e],
                    sampling_orders_per_seq=orders_slice,
                )
                if self.config.kl_coeff > 0:
                    with torch.no_grad():
                        mb_ref = self._compute_log_probs_with_model(
                            self._ref_model, heavy_seqs[s:e], light_seqs[s:e],
                            mask_indices_per_seq[s:e],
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
