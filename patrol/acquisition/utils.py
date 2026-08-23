"""Shared utilities for acquisition strategies and reward scalarization."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import numpy as np

from patrol.data_types import SequenceRecord


@dataclass
class RewardContext:
    """Per-cycle context passed from pipeline to generator.update().

    Each REINFORCE group inside the trainer can independently sample a Dirichlet
    weight vector (or use the pre-fixed one) and compute its scalar reward; the
    nadir reference and per-objective scale are shared across the population.
    """
    variant_names: list
    dev_keys: list
    dev_signs: dict
    ref: np.ndarray
    scale: np.ndarray
    binding_alpha: float
    dev_alpha: float
    fixed_weight_vector: Optional[np.ndarray] = None
    aggregator: str = "min_fixed"   # "min_fixed" or "weighted_sum"
    inverse_min_weight: bool = False
    rho: float = 0.05


def build_objective_matrix(
    records: list[SequenceRecord],
    variant_names: list[str],
    dev_keys: list[str],
    dev_signs: dict[str, float],
    use_ucb: bool = True,
    ucb_beta: float = 1.96,
    objective_clip_quantile: Optional[dict[str, float]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (F, sigma_bind) where F is N×d with higher-is-better orientation.

    Objective axis order: [binding × K variants, dev × M metrics].
    """
    N = len(records)
    K = len(variant_names)
    M = len(dev_keys)
    d = K + M

    F = np.zeros((N, d))
    sigma_bind = np.zeros((N, K))

    for i, rec in enumerate(records):
        for j, var in enumerate(variant_names):
            mu = rec.binding_mu.get(var, 0.0)
            sigma = rec.binding_sigma.get(var, 1.0)
            sigma_bind[i, j] = sigma
            val = -mu  # lower ΔΔG = better
            if use_ucb:
                val += ucb_beta * sigma
            F[i, j] = val

        for m, key in enumerate(dev_keys):
            raw = rec.dev_scores.get(key, 0.0)
            sign = dev_signs.get(key, 1.0)
            F[i, K + m] = sign * raw

    if objective_clip_quantile:
        for key, q in objective_clip_quantile.items():
            if key in dev_keys:
                col = K + dev_keys.index(key)
                cap = np.percentile(F[:, col], q * 100)
                F[:, col] = np.minimum(F[:, col], cap)

    return F, sigma_bind


def nadir_ref(F: np.ndarray, slack: float = 0.1) -> np.ndarray:
    return F.min(axis=0) - slack * (F.max(axis=0) - F.min(axis=0) + 1e-8)


def objective_scale(F: np.ndarray, ref: np.ndarray, quantile: float = 0.95) -> np.ndarray:
    """Inter-quantile range as a per-objective normalization scale.

    Decoupling from the nadir reference avoids letting outliers on either tail
    dominate the scale; values outside the quantile band end up with
    |normalized| > 1 by design.
    """
    q_lo = np.percentile(F, (1.0 - quantile) * 100, axis=0)
    q_hi = np.percentile(F, quantile * 100, axis=0)
    return np.maximum(q_hi - q_lo, 1e-8)


def aug_tche_min(
    F: np.ndarray,
    w: np.ndarray,
    ref: np.ndarray,
    scale: np.ndarray,
    rho: float = 0.05,
    inverse_min_weight: bool = False,
) -> np.ndarray:
    """Augmented Tchebycheff scalarization (maximization).

    score = min(w·δ) + ρ·sum(w·δ) where δ = (F − ref) / scale.
    inverse_min_weight=True swaps to min(δ/w) + ρ·sum(w·δ), which makes "larger
    weight ⇒ stricter bottleneck" the operative reading.
    """
    gap = F - ref[np.newaxis, :]
    if inverse_min_weight:
        w_safe = np.maximum(w, 1e-12)
        delta_min = gap / (w_safe[np.newaxis, :] * scale[np.newaxis, :])
        delta_sum = gap * w[np.newaxis, :] / scale[np.newaxis, :]
        return delta_min.min(axis=1) + rho * delta_sum.sum(axis=1)
    delta = gap * w[np.newaxis, :] / scale[np.newaxis, :]
    return delta.min(axis=1) + rho * delta.sum(axis=1)


def compute_scalar_reward(
    record: SequenceRecord,
    variant_names: list[str],
    dev_keys: list[str],
    dev_signs: dict[str, float],
    w: np.ndarray,
    ref: Optional[np.ndarray] = None,
    scale: Optional[np.ndarray] = None,
    rho: float = 0.05,
    aggregator: str = "min_fixed",
    inverse_min_weight: bool = False,
) -> float:
    """Scalarize a single record into a policy-gradient reward."""
    K = len(variant_names)
    M = len(dev_keys)
    f = np.zeros(K + M)

    for j, var in enumerate(variant_names):
        f[j] = -record.binding_mu.get(var, 0.0)

    for m, key in enumerate(dev_keys):
        f[K + m] = dev_signs.get(key, 1.0) * record.dev_scores.get(key, 0.0)

    if ref is None:
        ref = np.zeros_like(f)
    gap = f - ref

    if aggregator == "weighted_sum":
        delta = gap * w
        if scale is not None:
            delta = delta / scale
        return float(delta.sum())

    if inverse_min_weight:
        w_safe = np.maximum(w, 1e-12)
        s = scale if scale is not None else np.ones_like(f)
        delta_min = gap / (w_safe * s)
        delta_sum = gap * w / s
        return float(delta_min.min() + rho * delta_sum.sum())

    delta = gap * w
    if scale is not None:
        delta = delta / scale
    return float(delta.min() + rho * delta.sum())


def greedy_hv_select(
    F_tensor,
    ref_tensor,
    batch_size: int,
    rng: "np.random.Generator",
) -> list[int]:
    """Greedy hypervolume batch selection (pygmo-backed).

    pygmo expects minimization, PATROL is higher-is-better, so inputs are negated.
    """
    from pygmo import hypervolume

    F = F_tensor.detach().cpu().numpy() if hasattr(F_tensor, "detach") else np.asarray(F_tensor)
    ref = ref_tensor.detach().cpu().numpy() if hasattr(ref_tensor, "detach") else np.asarray(ref_tensor)
    F_neg = (-F).tolist()
    ref_neg = (-ref).tolist()

    N = len(F_neg)
    selected: list[int] = []
    remaining = list(range(N))
    sel_pts: list = []

    for _ in range(min(batch_size, N)):
        if not remaining:
            break
        cur_hv = hypervolume(sel_pts).compute(ref_neg) if sel_pts else 0.0
        best_gain, best_local = -float("inf"), 0
        for li, gi in enumerate(remaining):
            gain = hypervolume(sel_pts + [F_neg[gi]]).compute(ref_neg) - cur_hv
            if gain > best_gain:
                best_gain, best_local = gain, li
        best_global = remaining[best_local]
        selected.append(best_global)
        remaining.pop(best_local)
        sel_pts.append(F_neg[best_global])

    return selected


def _build_advantage_groups(
    records: list[SequenceRecord],
    mask_indices: list[int],
    group_size: int,
    rng: "np.random.Generator",
) -> list[list[int]]:
    """Bucket records by masked_positions then split each bucket into <=G groups.

    Sequences sharing a mask form one rollout group. The group-relative
    advantage measures residue choice, not mask difficulty. Buckets larger than
    group_size are shuffled and chunked.
    """
    pos_groups: dict[tuple, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        key = tuple(rec.masked_positions) if rec.masked_positions else tuple(mask_indices)
        pos_groups[key].append(i)

    all_subgroups: list[list[int]] = []
    for indices in pos_groups.values():
        idx_arr = np.array(indices)
        rng.shuffle(idx_arr)
        for start in range(0, len(idx_arr), group_size):
            all_subgroups.append(idx_arr[start: start + group_size].tolist())
    return all_subgroups


def sample_dirichlet_weights(
    variant_names: list[str],
    dev_keys: list[str],
    binding_alpha: float = 1.0,
    dev_alpha: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    fixed_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample a weight vector over [binding × K, dev × M].

    A non-None ``fixed_weights`` short-circuits the Dirichlet draw.
    """
    if fixed_weights is not None:
        return fixed_weights
    if rng is None:
        rng = np.random.default_rng()
    K = len(variant_names)
    M = len(dev_keys)
    alpha = np.array([binding_alpha] * K + [dev_alpha] * M, dtype=float)
    return rng.dirichlet(alpha)
