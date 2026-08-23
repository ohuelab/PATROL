"""ActiveLearningPipeline: 9-step PATROL cycle.

  1. Generator → N candidates
  2. Developability for all N
  3. Surrogate predict → (mu, sigma)
  4. Acquisition → batch_size oracle candidates
  5. Oracle (mock or CSV-watcher) → ΔΔG
  6. Surrogate re-fit on cumulative oracle data
  7. Re-label binding for the entire replay buffer + current candidates
  8. Compute scalar rewards → REINFORCE update
  9. Persist new records to the replay buffer
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from patrol.acquisition.utils import (
    RewardContext,
    build_objective_matrix,
    nadir_ref,
    objective_scale,
)
from patrol.config import PipelineConfig
from patrol.data_types import ReplayBuffer, SequenceRecord
from patrol.generator.base import AbstractGenerator
from patrol.surrogate.base import AbstractSurrogate

logger = logging.getLogger(__name__)


# Sign per dev key: +1 means higher = better; −1 means lower = better.
_DEV_SIGNS: dict[str, float] = {
    "ablang2_ppl_full":  -1.0,
    "ablang2_ppl_cdr":   -1.0,
    "ip_seq":            -1.0,
    "instability_index": -1.0,
    "hydrophobicity":    -1.0,
    "antifold_nll":      -1.0,
}


def _build_surrogate(cfg: PipelineConfig) -> AbstractSurrogate:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if cfg.surrogate.type == "gpr":
        from patrol.surrogate.gpr import GPRSurrogate
        return GPRSurrogate(
            embedding=cfg.surrogate.embedding,
            kernel=cfg.surrogate.kernel,
            seed=cfg.seed,
            device=device,
        )
    if cfg.surrogate.type == "e2e_listmle":
        from patrol.surrogate.listmle import E2EListMLESurrogate
        return E2EListMLESurrogate(
            backbone=cfg.surrogate.embedding,
            hidden_dims=cfg.surrogate.hidden_dims,
            lora_r=cfg.surrogate.lora_r,
            lora_alpha=cfg.surrogate.lora_alpha,
            n_ensemble=cfg.surrogate.n_ensemble,
            seed=cfg.seed,
            pdb_file=cfg.target.pdb_file,
            device=device,
        )
    raise ValueError(f"Unknown surrogate type: {cfg.surrogate.type}")


def _build_generator(cfg: PipelineConfig) -> AbstractGenerator:
    if cfg.reinforce.enabled and cfg.generator.oversample_ratio != 1.0:
        raise ValueError(
            "REINFORCE updates require generator.oversample_ratio=1.0"
        )
    if cfg.generator.max_mutations is not None:
        n_mask = len(cfg.target.mask_indices)
        if not (1 <= cfg.generator.max_mutations <= n_mask):
            raise ValueError(
                f"max_mutations={cfg.generator.max_mutations} must be in [1, {n_mask}]"
            )

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if cfg.generator.type == "naive":
        from patrol.generator.naive import NaiveGenerator
        return NaiveGenerator(
            seed=cfg.seed,
            max_mutations=cfg.generator.max_mutations,
            mask_temperature=cfg.generator.mask_temperature,
        )

    if cfg.generator.type == "reinforce_ablang2":
        from patrol.generator.reinforce_ablang2 import ReinforceConfig, ReinforceTrainer
        reinforce_cfg = ReinforceConfig(
            group_size=cfg.reinforce.group_size,
            kl_coeff=cfg.reinforce.kl_coeff,
            lr=cfg.reinforce.lr,
            n_epochs=cfg.reinforce.epochs_per_cycle,
            seed=cfg.seed,
            train_mini_batch=cfg.reinforce.train_mini_batch,
            logprob_batch_size=cfg.reinforce.logprob_batch_size,
            generate_batch_size=cfg.reinforce.generate_batch_size,
        )
        return ReinforceTrainer(
            config=reinforce_cfg,
            device=device,
            lora_r=cfg.generator.lora_r,
            lora_alpha=cfg.generator.lora_alpha,
            max_mutations=cfg.generator.max_mutations,
            mask_temperature=cfg.generator.mask_temperature,
            order_strategy=cfg.generator.order_strategy,
            order_temperature=cfg.generator.order_temperature,
            wt_logit_bias=cfg.generator.wt_logit_bias,
            wildtype_heavy=cfg.target.wildtype_heavy,
        )

    if cfg.generator.type == "reinforce_antifold":
        from patrol.generator.reinforce_antifold import ReinforceAntiFoldTrainer
        from patrol.generator.reinforce_base import ARReinforceConfig
        ar_cfg = ARReinforceConfig(
            group_size=cfg.reinforce.group_size,
            kl_coeff=cfg.reinforce.kl_coeff,
            lr=cfg.reinforce.lr,
            n_epochs=cfg.reinforce.epochs_per_cycle,
            seed=cfg.seed,
            train_mini_batch=cfg.reinforce.train_mini_batch,
        )
        return ReinforceAntiFoldTrainer(
            config=ar_cfg,
            pdb_file=cfg.target.pdb_file,
            device=device,
            lora_r=cfg.generator.lora_r,
            lora_alpha=cfg.generator.lora_alpha,
            max_mutations=cfg.generator.max_mutations,
            mask_temperature=cfg.generator.mask_temperature,
            use_lora=cfg.generator.use_lora,
        )

    raise ValueError(f"Unknown generator type: {cfg.generator.type}")


def _build_oracle(cfg: PipelineConfig):
    if cfg.oracle.type == "mock":
        from patrol.oracle.mock import MockOracle
        return MockOracle(seed=cfg.seed)
    if cfg.oracle.type == "csv":
        if not cfg.oracle.queue_dir:
            raise ValueError("OracleConfig.type='csv' requires queue_dir")
        from patrol.oracle.csv_oracle import CSVFileOracle
        return CSVFileOracle(
            queue_dir=cfg.oracle.queue_dir,
            poll_interval_sec=cfg.oracle.poll_interval_sec,
            timeout_sec=cfg.oracle.timeout_sec,
            cleanup_on_success=cfg.oracle.cleanup_on_success,
        )
    raise ValueError(f"Unknown oracle type: {cfg.oracle.type}")


def _build_developability(cfg: PipelineConfig, cache_dir: Path | None = None):
    if cfg.developability.mock:
        from patrol.developability.mock import MockDevelopability
        return MockDevelopability(seed=cfg.seed)

    from patrol.developability.composite import CompositeDevelopability
    sub_models = []

    dev = cfg.developability
    if dev.ablang2_ppl_full or dev.ablang2_ppl_cdr:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        from patrol.developability.ablang2_dev import AbLang2Developability
        sub_models.append(AbLang2Developability(
            wt_heavy=cfg.target.wildtype_heavy,
            wt_light=cfg.target.wildtype_light,
            mask_indices=cfg.target.mask_indices,
            device=device,
            cache_dir=cache_dir,
        ))

    if dev.ip_seq or dev.instability_index or dev.hydrophobicity:
        from patrol.developability.protparam_dev import ProtParamDevelopability
        sub_models.append(ProtParamDevelopability())

    if dev.antifold_nll:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        from patrol.developability.antifold_dev import AntiFoldDevelopability
        sub_models.append(AntiFoldDevelopability(
            pdb_file=cfg.target.pdb_file, device=device,
        ))

    return CompositeDevelopability(sub_models)


class ActiveLearningPipeline:
    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.buffer = ReplayBuffer()

        self._out_dir = Path(config.output_dir)
        self._out_dir.mkdir(parents=True, exist_ok=True)

        cycle_files = sorted(self._out_dir.glob("cycle_*.tsv"))
        if cycle_files:
            logger.info(
                "PATROL: resuming from %d existing cycles in %s",
                len(cycle_files), self._out_dir,
            )
        else:
            logger.info("PATROL: starting fresh run at %s", self._out_dir)

        self.surrogate: AbstractSurrogate = _build_surrogate(config)

        cache_dir = self._out_dir / ".dev_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.dev_model = _build_developability(config, cache_dir=cache_dir)
        self.generator: AbstractGenerator = _build_generator(config)
        self.oracle = _build_oracle(config)

        self.rng = np.random.default_rng(config.seed)
        self._cycle = 0
        self._history: list[dict] = []

        self.surrogate.fit([], config.target.variant_names)

        self._wt_record = SequenceRecord(
            cdrh3_seq=config.target.cdrh3_wt,
            full_heavy_seq=config.target.wildtype_heavy,
            light_seq=config.target.wildtype_light,
            mutations=[],
            cycle_generated=-1,
            seq_id="wildtype",
        )

    @property
    def variant_names(self) -> list[str]:
        return self.cfg.target.variant_names

    @property
    def dev_keys(self) -> list[str]:
        return self.cfg.developability.enabled_keys

    @property
    def dev_signs(self) -> dict[str, float]:
        return {k: _DEV_SIGNS.get(k, 1.0) for k in self.dev_keys}

    def _resume_from_output_dir(self) -> int:
        cycle_files = sorted(self._out_dir.glob("cycle_*.tsv"))
        if not cycle_files:
            return 0

        for tsv_path in cycle_files:
            cycle = int(tsv_path.stem.split("_")[1])
            df = pd.read_csv(tsv_path, sep="\t")
            records = []
            for _, row in df.iterrows():
                heavy = list(self.cfg.target.wildtype_heavy)
                cdrh3 = str(row["cdrh3_seq"])
                for i, idx in enumerate(self.cfg.target.mask_indices):
                    if i < len(cdrh3):
                        heavy[idx] = cdrh3[i]

                raw_mutations = row.get("mutations", "")
                mutations = (
                    str(raw_mutations).split(";")
                    if pd.notna(raw_mutations) and str(raw_mutations).strip()
                    else []
                )
                raw_masked = row.get("masked_positions", "")
                masked_positions = (
                    [int(x) for x in str(raw_masked).split(";") if x.strip()]
                    if pd.notna(raw_masked) and str(raw_masked).strip()
                    else []
                )
                raw_logprob = row.get("generator_logprob", None)
                generator_logprob = (
                    float(raw_logprob) if pd.notna(raw_logprob) else None
                )
                raw_temperature = row.get("sampling_temperature", 1.0)
                sampling_temperature = (
                    float(raw_temperature) if pd.notna(raw_temperature) else 1.0
                )
                raw_sampling_order = row.get("sampling_order", None)
                sampling_order = (
                    [int(x) for x in str(raw_sampling_order).split(";") if x.strip()]
                    if raw_sampling_order is not None
                    and pd.notna(raw_sampling_order)
                    and str(raw_sampling_order).strip()
                    else None
                )

                rec = SequenceRecord(
                    cdrh3_seq=cdrh3,
                    full_heavy_seq="".join(heavy),
                    light_seq=self.cfg.target.wildtype_light,
                    mutations=mutations,
                    cycle_generated=int(row["cycle"]),
                    masked_positions=masked_positions,
                    generator_logprob=generator_logprob,
                    sampling_order=sampling_order,
                    sampling_temperature=sampling_temperature,
                    seq_id=str(row["seq_id"]),
                )
                for key in self.dev_keys:
                    col = f"dev_{key}"
                    if col in df.columns and pd.notna(row[col]):
                        rec.dev_scores[key] = float(row[col])

                if row.get("is_oracle", False):
                    for var in self.variant_names:
                        col = f"oracle_ddg_{var}"
                        if col in df.columns and pd.notna(row[col]):
                            rec.oracle_ddg[var] = float(row[col])
                    rec.oracle_cycle = cycle

                records.append(rec)

            oracle_start = len(self.buffer.records)
            self.buffer.add_cycle(cycle, records)
            oracle_indices = [
                oracle_start + i for i, rec in enumerate(records) if rec.has_oracle
            ]
            self.buffer.mark_oracle(oracle_indices)

        n_resumed = len(cycle_files)
        self._cycle = n_resumed

        oracle_records = self.buffer.get_oracle_records()
        if oracle_records:
            self.surrogate.fit(oracle_records, self.variant_names)

        ckpt_dir = self._out_dir / "checkpoints"
        if ckpt_dir.exists():
            ckpts = sorted(ckpt_dir.glob("generator_cycle_*.pt"))
            if ckpts:
                self.generator.load_checkpoint(ckpts[-1])

        # Drop oracle queue files for cycles that never wrote a cycle TSV: the
        # candidates whose seq_ids those files reference are gone, and a fresh
        # cycle will produce different seq_ids.
        from patrol.oracle.csv_oracle import CSVFileOracle
        if isinstance(self.oracle, CSVFileOracle):
            for pattern in ("request_*.tsv", "result_*.tsv"):
                for p in self.oracle.queue_dir.glob(pattern):
                    try:
                        idx = int(p.stem.split("_", 1)[1])
                    except ValueError:
                        continue
                    if idx >= n_resumed:
                        p.unlink(missing_ok=True)
            self.oracle._cycle_counter = n_resumed

        for _ in range(n_resumed):
            self.rng.integers(0, 2**31)

        return n_resumed

    def _save_generator_checkpoint(self, cycle: int) -> None:
        ckpt_dir = self._out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        new_ckpt = ckpt_dir / f"generator_cycle_{cycle:03d}.pt"
        self.generator.save_checkpoint(new_ckpt)
        for old in ckpt_dir.glob("generator_cycle_*.pt"):
            if old != new_ckpt:
                old.unlink(missing_ok=True)

    def run_cycle(self) -> dict:
        t0 = time.time()
        c = self._cycle
        logger.info("=== Cycle %d/%d ===", c, self.cfg.max_cycles)

        # 1 — generate
        n_gen = self.cfg.generator.n_generate
        oversample_ratio = self.cfg.generator.oversample_ratio
        n_oversample = max(n_gen, int(n_gen * oversample_ratio))
        candidates = self.generator.generate(
            n=n_oversample,
            wt_record=self._wt_record,
            mask_indices=self.cfg.target.mask_indices,
            cycle=c,
            temperature=self.cfg.generator.temperature,
        )

        # 1a — dedup / diversity filter
        if oversample_ratio > 1.0:
            from patrol.generator.diversity import select_diverse_candidates
            existing = {rec.cdrh3_seq for rec in self.buffer.records}
            candidates = select_diverse_candidates(
                candidates,
                n_select=n_gen,
                existing_seqs=existing,
                min_hamming=self.cfg.generator.min_hamming,
            )

        # 2 — developability
        if self.dev_keys:
            self.dev_model.compute(candidates, self.dev_keys)

        # 3 — surrogate predict
        mus, sigmas = self.surrogate.predict(candidates)
        for i, rec in enumerate(candidates):
            for j, var in enumerate(self.variant_names):
                rec.binding_mu[var] = float(mus[i, j])
                rec.binding_sigma[var] = float(sigmas[i, j])

        # 4 — acquisition
        acq_type = self.cfg.acquisition.type
        if acq_type == "tchebycheff_greedy":
            from patrol.acquisition.tchebycheff_greedy import (
                TchebycheffGreedyConfig,
                select_batch_tchebycheff_greedy,
            )
            acq_cfg = TchebycheffGreedyConfig(
                batch_size=self.cfg.acquisition.batch_size,
                binding_alpha=self.cfg.weights.binding_alpha,
                dev_alpha=self.cfg.weights.dev_alpha,
                rho=self.cfg.weights.rho,
                seed=int(self.rng.integers(0, 2**31)),
                ucb_beta=self.cfg.acquisition.ucb_beta,
                use_ucb=self.cfg.acquisition.use_ucb,
                inverse_min_weight=self.cfg.weights.inverse_min_weight,
                objective_clip_quantile=self.cfg.weights.objective_clip_quantile or None,
            )
            selected_idx = select_batch_tchebycheff_greedy(
                candidates, self.variant_names, self.dev_keys, self.dev_signs, acq_cfg,
            )
        elif acq_type == "greedy_hv":
            from patrol.acquisition.greedy_hv import GreedyHVConfig, select_batch_greedy_hv
            acq_cfg = GreedyHVConfig(
                batch_size=self.cfg.acquisition.batch_size,
                seed=int(self.rng.integers(0, 2**31)),
                ucb_beta=self.cfg.acquisition.ucb_beta,
                use_ucb=self.cfg.acquisition.use_ucb,
                objective_clip_quantile=self.cfg.weights.objective_clip_quantile or None,
            )
            selected_idx = select_batch_greedy_hv(
                candidates, self.variant_names, self.dev_keys, self.dev_signs, acq_cfg,
            )
        elif acq_type == "weighted_sum":
            from patrol.acquisition.weighted_sum import select_batch_weighted_sum
            selected_idx = select_batch_weighted_sum(
                candidates, self.variant_names, self.dev_keys, self.dev_signs,
                weight_vector=self.cfg.acquisition.weight_vector,
                batch_size=self.cfg.acquisition.batch_size,
            )
        else:
            raise ValueError(f"Unknown acquisition type: {acq_type}")

        selected = [candidates[i] for i in selected_idx]
        logger.info("  acquisition (%s): selected %d/%d", acq_type, len(selected), len(candidates))

        # 5 — oracle
        oracle_results = self.oracle.evaluate(selected, self.variant_names)
        for rec in selected:
            for var in self.variant_names:
                rec.oracle_ddg[var] = oracle_results[var][selected.index(rec)]
            rec.oracle_cycle = c

        # 6 — surrogate refit
        oracle_records = self.buffer.get_oracle_records() + selected
        self.surrogate.fit(oracle_records, self.variant_names)

        # 7 — relabel binding for the entire population (buffer + new candidates)
        all_for_relabel = self.buffer.records + candidates
        if all_for_relabel:
            mus_all, sigmas_all = self.surrogate.predict(all_for_relabel)
            for i, rec in enumerate(all_for_relabel):
                for j, var in enumerate(self.variant_names):
                    rec.binding_mu[var] = float(mus_all[i, j])
                    rec.binding_sigma[var] = float(sigmas_all[i, j])

        # 8 — REINFORCE update
        update_metrics: dict = {}
        if self.cfg.reinforce.enabled:
            if self.cfg.reinforce.use_replay:
                update_records = (
                    self.buffer.get_policy_update_data(self.cfg.reinforce.max_replay)
                    + candidates
                )
            else:
                update_records = candidates

            update_objectives, _ = build_objective_matrix(
                update_records, self.variant_names, self.dev_keys, self.dev_signs,
                use_ucb=False,
                objective_clip_quantile=self.cfg.weights.objective_clip_quantile or None,
            )
            reward_ref = nadir_ref(update_objectives)
            reward_scale = objective_scale(update_objectives, reward_ref)

            fixed_w = (
                np.array(self.cfg.weights.fixed_weight_vector, dtype=float)
                if self.cfg.weights.fixed and self.cfg.weights.fixed_weight_vector
                else None
            )

            reward_ctx = RewardContext(
                variant_names=self.variant_names,
                dev_keys=self.dev_keys,
                dev_signs=self.dev_signs,
                ref=reward_ref,
                scale=reward_scale,
                binding_alpha=self.cfg.weights.binding_alpha,
                dev_alpha=self.cfg.weights.dev_alpha,
                fixed_weight_vector=fixed_w,
                aggregator="min_fixed",
                inverse_min_weight=self.cfg.weights.inverse_min_weight,
                rho=self.cfg.weights.rho,
            )
            update_metrics = self.generator.update(
                records=update_records,
                reward_ctx=reward_ctx,
                mask_indices=self.cfg.target.mask_indices,
                variant_names=self.variant_names,
                dev_keys=self.dev_keys,
                dev_signs=self.dev_signs,
            ) or {}
            logger.info("  REINFORCE: %s", update_metrics)

        # 9 — buffer
        global_oracle_idx = [
            len(self.buffer.records) + i
            for i, rec in enumerate(candidates)
            if rec.has_oracle
        ]
        self.buffer.add_cycle(c, candidates)
        self.buffer.mark_oracle(global_oracle_idx)

        elapsed = time.time() - t0
        metrics = {
            "cycle": c,
            "n_generated": len(candidates),
            "n_oracle": len(selected),
            "buffer_size": self.buffer.total_size,
            "oracle_size": self.buffer.oracle_size,
            "surrogate_mu_mean": float(mus.mean()),
            "surrogate_sigma_mean": float(sigmas.mean()),
            "elapsed_sec": elapsed,
            **{
                f"oracle_ddg_{var}_mean": float(
                    np.mean([rec.oracle_ddg.get(var, np.nan) for rec in selected])
                )
                for var in self.variant_names
            },
            **update_metrics,
        }
        self._history.append(metrics)
        self._cycle += 1

        self._save_cycle_results(c, candidates, selected)
        self._save_generator_checkpoint(c)
        logger.info("  cycle %d done in %.1fs", c, elapsed)
        return metrics

    def run(self) -> pd.DataFrame:
        n_resumed = self._resume_from_output_dir()
        remaining = self.cfg.max_cycles - self._cycle
        logger.info(
            "PATROL: cycle %d/%d (resumed=%d)",
            self._cycle, self.cfg.max_cycles, n_resumed,
        )
        if remaining <= 0:
            return pd.DataFrame(self._history)
        for _ in range(remaining):
            self.run_cycle()
        return pd.DataFrame(self._history)

    def _save_cycle_results(
        self,
        cycle: int,
        candidates: list[SequenceRecord],
        selected: list[SequenceRecord],
    ) -> None:
        rows = []
        selected_ids = {r.seq_id for r in selected}
        for rec in candidates:
            row = {
                "seq_id": rec.seq_id,
                "cycle": cycle,
                "cdrh3_seq": rec.cdrh3_seq,
                "mutations": ";".join(rec.mutations),
                "masked_positions": ";".join(str(p) for p in rec.masked_positions),
                "sampling_order": (
                    ";".join(str(p) for p in rec.sampling_order)
                    if rec.sampling_order is not None else ""
                ),
                "generator_logprob": rec.generator_logprob,
                "sampling_temperature": rec.sampling_temperature,
                "is_oracle": rec.seq_id in selected_ids,
            }
            for var in self.variant_names:
                row[f"binding_mu_{var}"] = rec.binding_mu.get(var, np.nan)
                row[f"binding_sigma_{var}"] = rec.binding_sigma.get(var, np.nan)
                row[f"oracle_ddg_{var}"] = rec.oracle_ddg.get(var, np.nan)
            for key in self.dev_keys:
                row[f"dev_{key}"] = rec.dev_scores.get(key, np.nan)
            rows.append(row)

        df = pd.DataFrame(rows)
        out_path = self._out_dir / f"cycle_{cycle:03d}.tsv"
        df.to_csv(out_path, sep="\t", index=False)


def run_from_config(config_path: str, overrides: dict | None = None) -> pd.DataFrame:
    """Convenience entry point. Loads YAML, applies optional nested overrides, runs."""
    import copy

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    with open(config_path) as f:
        import yaml
        data = yaml.safe_load(f)

    if overrides:
        def _merge(base: dict, ov: dict) -> dict:
            result = copy.deepcopy(base)
            for k, v in ov.items():
                if isinstance(v, dict) and isinstance(result.get(k), dict):
                    result[k] = _merge(result[k], v)
                else:
                    result[k] = copy.deepcopy(v)
            return result
        data = _merge(data, overrides)

    cfg = PipelineConfig(**data)
    pipeline = ActiveLearningPipeline(cfg)
    return pipeline.run()
