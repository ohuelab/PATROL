"""Pydantic configuration schema for PATROL pipelines."""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class TargetConfig(BaseModel):
    poi: str
    pdb_file: str
    mutable_chain: str = "H"
    wildtype_heavy: str
    wildtype_light: str
    mask_indices: list[int]
    variant_pdb_files: dict[str, str] = Field(default_factory=dict)

    @property
    def variant_names(self) -> list[str]:
        return list(self.variant_pdb_files.keys()) if self.variant_pdb_files else [""]

    @property
    def cdrh3_wt(self) -> str:
        return "".join(self.wildtype_heavy[i] for i in self.mask_indices)


class GeneratorConfig(BaseModel):
    type: Literal["naive", "reinforce_ablang2", "reinforce_antifold"] = "naive"
    n_generate: int = 200
    temperature: float = Field(default=1.0, gt=0)

    max_mutations: Optional[int] = None
    mask_temperature: float = 1.0

    oversample_ratio: float = 1.0
    min_hamming: int = 0

    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "out_proj"]
    )

    order_strategy: Literal["random", "confidence"] = "random"
    order_temperature: float = 1.0
    wt_logit_bias: float = 0.0


class ReinforceConfig(BaseModel):
    enabled: bool = False
    group_size: int = 16
    kl_coeff: float = Field(default=0.1, ge=0)
    lr: float = 1e-4
    epochs_per_cycle: int = Field(default=3, ge=1)
    max_replay: Optional[int] = None
    train_mini_batch: int = 16
    use_replay: bool = True
    logprob_batch_size: int = 16
    generate_batch_size: int = 16


class SurrogateConfig(BaseModel):
    type: Literal["gpr", "e2e_listmle"] = "gpr"
    embedding: Literal["blosum", "ablang2"] = "blosum"
    kernel: Literal["rbf", "matern"] = "rbf"
    hidden_dims: list[int] = Field(default_factory=lambda: [256, 128])
    lora_r: int = 4
    lora_alpha: int = 8
    n_ensemble: int = 1


class AcquisitionConfig(BaseModel):
    type: Literal[
        "tchebycheff_greedy", "greedy_hv", "weighted_sum"
    ] = "tchebycheff_greedy"
    batch_size: int = 40
    weight_vector: Optional[list[float]] = None
    ucb_beta: float = 1.96
    use_ucb: bool = True


class DevelopabilityConfig(BaseModel):
    """Which developability metrics to compute and treat as objectives."""
    ablang2_ppl_full: bool = False
    ablang2_ppl_cdr: bool = False
    ip_seq: bool = False
    instability_index: bool = False
    hydrophobicity: bool = False
    antifold_nll: bool = False

    mock: bool = False

    @property
    def enabled_keys(self) -> list[str]:
        keys = []
        if self.ablang2_ppl_full:  keys.append("ablang2_ppl_full")
        if self.ablang2_ppl_cdr:   keys.append("ablang2_ppl_cdr")
        if self.ip_seq:            keys.append("ip_seq")
        if self.instability_index: keys.append("instability_index")
        if self.hydrophobicity:    keys.append("hydrophobicity")
        if self.antifold_nll:      keys.append("antifold_nll")
        return keys


class OracleConfig(BaseModel):
    """Affinity oracle. Either an in-process mock or a CSV file-watcher."""
    type: Literal["mock", "csv"] = "mock"
    queue_dir: Optional[str] = None
    poll_interval_sec: float = 30.0
    timeout_sec: Optional[float] = None
    cleanup_on_success: bool = False


class ObjectiveWeightsConfig(BaseModel):
    """Dirichlet concentration parameters for scalarized rewards / acquisition.

    For greedy_hv this is unused (HV is weight-free). For tchebycheff_greedy and
    REINFORCE updates use these to draw Dirichlet weight vectors over the
    [binding × K, dev × M] objective axes.
    """
    binding_alpha: float = 1.0
    dev_alpha: float = 1.0

    fixed: bool = False
    fixed_weight_vector: Optional[list[float]] = None

    inverse_min_weight: bool = False
    objective_clip_quantile: dict[str, float] = Field(default_factory=dict)
    rho: float = 0.05


class PipelineConfig(BaseModel):
    target: TargetConfig
    generator: GeneratorConfig = Field(default_factory=GeneratorConfig)
    reinforce: ReinforceConfig = Field(default_factory=ReinforceConfig)
    surrogate: SurrogateConfig = Field(default_factory=SurrogateConfig)
    acquisition: AcquisitionConfig = Field(default_factory=AcquisitionConfig)
    developability: DevelopabilityConfig = Field(default_factory=DevelopabilityConfig)
    weights: ObjectiveWeightsConfig = Field(default_factory=ObjectiveWeightsConfig)
    oracle: OracleConfig = Field(default_factory=OracleConfig)

    max_cycles: int = 10
    seed: int = 42
    output_dir: str = "results"

    def objective_alphas(self) -> list[float]:
        k = len(self.target.variant_names)
        m = len(self.developability.enabled_keys)
        return [self.weights.binding_alpha] * k + [self.weights.dev_alpha] * m

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, allow_unicode=True, sort_keys=False)
