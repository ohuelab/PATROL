"""Tests for policy probabilities and KL-regularized REINFORCE."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from patrol.config import PipelineConfig
from patrol.data_types import SequenceRecord
from patrol.generator.reinforce_ablang2 import (
    _ABLANG2_STD_AA_INDICES,
    ReinforceConfig,
    ReinforceTrainer,
)
from patrol.generator.reinforce_antifold import ReinforceAntiFoldTrainer
from patrol.generator.reinforce_base import (
    ARReinforceConfig,
    importance_weighted_reinforce_loss,
    policy_log_probs,
)
from patrol.pipeline import _build_generator


def test_importance_loss_gradient_matches_reverse_kl_objective():
    theta = torch.tensor([0.2, -0.4, 0.7, 0.1], dtype=torch.float64, requires_grad=True)
    reference_logits = torch.tensor([-0.3, 0.8, 0.2, -0.1], dtype=torch.float64)
    advantages = torch.tensor([1.1, -0.5, 0.3, 1.7], dtype=torch.float64)
    beta = 0.23

    current_log_probs = theta.log_softmax(dim=0)
    reference_log_probs = reference_logits.log_softmax(dim=0)
    behavior_log_probs = torch.full_like(
        current_log_probs, -math.log(current_log_probs.numel())
    )
    sampled_loss, _, _, _ = importance_weighted_reinforce_loss(
        current_log_probs=current_log_probs,
        behavior_log_probs=behavior_log_probs,
        reference_log_probs=reference_log_probs,
        advantages=advantages,
        kl_coeff=beta,
        normalizer=current_log_probs.numel(),
    )
    sampled_gradient, = torch.autograd.grad(sampled_loss, theta, retain_graph=True)

    probabilities = current_log_probs.exp()
    exact_loss = -(probabilities * advantages).sum() + beta * (
        probabilities * (current_log_probs - reference_log_probs)
    ).sum()
    exact_gradient, = torch.autograd.grad(exact_loss, theta)

    torch.testing.assert_close(sampled_loss, exact_loss)
    torch.testing.assert_close(sampled_gradient, exact_gradient)


def test_reverse_kl_gradient_depends_on_reference_policy():
    def gradient(reference_logits: torch.Tensor) -> torch.Tensor:
        theta = torch.tensor([0.4, -0.2, 0.1], dtype=torch.float64, requires_grad=True)
        current = theta.log_softmax(dim=0)
        behavior = torch.full_like(current, -math.log(current.numel()))
        loss, _, _, _ = importance_weighted_reinforce_loss(
            current_log_probs=current,
            behavior_log_probs=behavior,
            reference_log_probs=reference_logits.log_softmax(dim=0),
            advantages=torch.zeros_like(current),
            kl_coeff=0.5,
            normalizer=current.numel(),
        )
        result, = torch.autograd.grad(loss, theta)
        return result

    first = gradient(torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64))
    second = gradient(torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64))
    assert not torch.allclose(first, second)


def test_policy_log_probs_apply_temperature_and_bias():
    logits = torch.tensor([[0.2, 0.8, -0.1], [1.0, -0.5, 0.3]])
    temperatures = torch.tensor([0.5, 2.0])
    bias = torch.tensor([[0.0, 0.4, 0.0], [-0.2, 0.0, 0.0]])

    actual = policy_log_probs(logits, temperatures, additive_bias=bias)
    expected = torch.log_softmax(logits / temperatures[:, None] + bias, dim=-1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.exp().sum(dim=-1), torch.ones(2))


def test_policy_log_probs_reject_nonpositive_temperature():
    with pytest.raises(ValueError, match="temperature"):
        policy_log_probs(torch.tensor([0.0, 1.0]), 0.0)


def test_pipeline_config_uses_reinforce_schema():
    config = PipelineConfig.from_yaml("examples/1N8Z/config_tchebycheff.yaml")
    assert config.generator.type == "reinforce_ablang2"
    assert config.reinforce.enabled
    assert config.reinforce.epochs_per_cycle == 2

    with pytest.raises(ValidationError):
        config.generator.__class__(type="reinforce_ablang2", temperature=0.0)

    config.generator.oversample_ratio = 2.0
    with pytest.raises(ValueError, match="oversample_ratio"):
        _build_generator(config)


class _AbLangTokenizer:
    def __init__(self):
        amino_acids = list("ACDEFGHIKLMNPQRSTVWY")
        self.aa_to_token = dict(zip(amino_acids, _ABLANG2_STD_AA_INDICES))
        self.token_to_aa = {
            token: amino_acids[i] for i, token in enumerate(_ABLANG2_STD_AA_INDICES)
        }

    def __call__(self, pairs, **kwargs):
        del kwargs
        length = max(len(pair.split("|", maxsplit=1)[0]) for pair in pairs)
        return torch.zeros((len(pairs), length), dtype=torch.long)


class _PositionLogits(torch.nn.Module):
    def __init__(self, length: int, vocab_size: int):
        super().__init__()
        values = torch.linspace(-0.7, 0.9, steps=length * vocab_size)
        self.logits = torch.nn.Parameter(values.reshape(length, vocab_size))


def test_ablang2_generation_and_training_use_same_policy_probability():
    trainer = ReinforceTrainer(
        config=ReinforceConfig(group_size=1, generate_batch_size=1),
        wt_logit_bias=0.35,
        wildtype_heavy="ACD",
    )
    trainer._model = _PositionLogits(length=3, vocab_size=21)
    trainer._ref_model = _PositionLogits(length=3, vocab_size=21)
    trainer._ablang2_full = SimpleNamespace(tokenizer=_AbLangTokenizer())
    trainer._forward_logits = lambda model, tokens: model.logits.unsqueeze(0).expand(
        tokens.shape[0], -1, -1
    )
    trainer._np_rng = np.random.default_rng(3)
    wt_record = SequenceRecord(
        cdrh3_seq="ACD",
        full_heavy_seq="ACD",
        light_seq="AC",
        mutations=[],
        cycle_generated=0,
    )

    record = trainer.generate(
        n=1, wt_record=wt_record, mask_indices=[0, 1, 2], temperature=0.7,
    )[0]
    recomputed = trainer._compute_log_probs_with_model(
        trainer._model,
        [record.full_heavy_seq],
        [record.light_seq],
        [record.masked_positions],
        [record.sampling_temperature],
        [record.sampling_order],
    )

    torch.testing.assert_close(
        recomputed.detach(),
        torch.tensor([record.generator_logprob]),
        rtol=1e-6,
        atol=1e-6,
    )


class _Alphabet:
    def __init__(self):
        self.indices = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}

    def get_idx(self, amino_acid: str) -> int:
        return self.indices[amino_acid]


class _AntiFoldLogits(torch.nn.Module):
    def __init__(self, length: int):
        super().__init__()
        values = torch.linspace(-1.0, 1.0, steps=20 * length)
        self.logits = torch.nn.Parameter(values.reshape(20, length))

    def forward(self, coords, padding_mask, confidence, prev_output_tokens, **kwargs):
        del padding_mask, confidence, prev_output_tokens, kwargs
        return self.logits.unsqueeze(0).expand(coords.shape[0], -1, -1), None


def test_antifold_generation_and_training_use_same_policy_probability():
    trainer = ReinforceAntiFoldTrainer(config=ARReinforceConfig(group_size=1))
    trainer._model = _AntiFoldLogits(length=3)
    trainer._ref_model = _AntiFoldLogits(length=3)
    trainer._alphabet = _Alphabet()
    trainer._cached_coords = torch.zeros((1, 3, 1, 3))
    trainer._cached_confidence = torch.ones((1, 3))
    trainer._cached_padding_mask = torch.zeros((1, 3), dtype=torch.bool)
    trainer._cached_tokens_wt = torch.zeros((1, 4), dtype=torch.long)
    trainer._heavy_chain_len = 3
    trainer._h_chain_offset = 0
    trainer._np_rng = np.random.default_rng(4)
    wt_record = SequenceRecord(
        cdrh3_seq="ACD",
        full_heavy_seq="ACD",
        light_seq="AC",
        mutations=[],
        cycle_generated=0,
    )

    record = trainer.generate(
        n=1, wt_record=wt_record, mask_indices=[0, 2], temperature=1.4,
    )[0]
    recomputed = trainer._compute_log_probs(
        trainer._model,
        [record.full_heavy_seq],
        [record.masked_positions],
        [record.sampling_temperature],
    )

    torch.testing.assert_close(
        recomputed.detach(),
        torch.tensor([record.generator_logprob]),
        rtol=1e-6,
        atol=1e-6,
    )
