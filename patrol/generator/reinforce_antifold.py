"""REINFORCE trainer for AntiFold (antibody-specific inverse folding).

Order-invariant factorisation: a single forward over all positions yields the
per-position log-prob distribution. Generation samples each masked position
independently from that distribution; training reuses the same forward to
compute log π(y | structure) for the policy and the frozen reference.

Optional dependency: requires ``antifold``. Only loaded when
``GeneratorConfig.type == 'reinforce_antifold'``.
"""
from __future__ import annotations

import copy
import logging
import uuid
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from patrol.data_types import SequenceRecord
from patrol.generator.reinforce_base import (
    ARReinforceConfig,
    AutoregressiveReinforceBase,
    policy_log_probs,
)
from patrol.generator.mask_selection import select_mask_positions

logger = logging.getLogger(__name__)

_AMINO_LIST = list("ACDEFGHIKLMNPQRSTVWY")
_AA_TO_IDX = {a: i for i, a in enumerate(_AMINO_LIST)}


class ReinforceAntiFoldTrainer(AutoregressiveReinforceBase):
    """AntiFold with group-normalized REINFORCE and a frozen reference."""

    uses_sampling_order: bool = False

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
        super().__init__(
            config=config, pdb_file=pdb_file, lora_r=lora_r, lora_alpha=lora_alpha,
            device=device, max_mutations=max_mutations, mask_temperature=mask_temperature,
            use_lora=use_lora,
        )
        self._cached_coords: Optional[torch.Tensor] = None
        self._cached_confidence: Optional[torch.Tensor] = None
        self._cached_padding_mask: Optional[torch.Tensor] = None
        self._cached_tokens_wt: Optional[torch.Tensor] = None
        self._alphabet = None
        self._heavy_chain_len: Optional[int] = None
        self._h_chain_offset: int = 0

    def load_model(self) -> None:
        if self._model is not None:
            return
        from antifold.main import load_model as af_load_model  # type: ignore

        base = af_load_model()
        base.to(self.device)

        self._ref_model = copy.deepcopy(base)
        self._ref_model.to(self.device)
        self._ref_model.eval()
        for p in self._ref_model.parameters():
            p.requires_grad_(False)

        if self.use_lora:
            from peft import LoraConfig, get_peft_model
            lora_cfg = LoraConfig(
                r=self.lora_r, lora_alpha=self.lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
                lora_dropout=0.05, inference_mode=False,
            )
            self._model = get_peft_model(base, lora_cfg)
        else:
            self._model = base
        self._model.to(self.device)

        self._opt = torch.optim.Adam(
            [p for p in self._model.parameters() if p.requires_grad],
            lr=self.config.lr,
        )

        self._cache_structural_features()

    def _cache_structural_features(self) -> None:
        """Strip non-standard residues and cache backbone tensors.

        Non-standard residues (e.g. ACE caps) at the H-chain N-terminus produce
        phantom NaN coords that corrupt all AntiFold logits via attention.
        ``_h_chain_offset`` records the gap between ``wildtype_heavy`` indices
        and AntiFold's H-chain index space.
        """
        import os
        import tempfile
        from pathlib import Path

        import pandas as pd
        from Bio.PDB import PDBIO, PDBParser, Select  # type: ignore
        import antifold.esm.data  # type: ignore
        from antifold.esm_util_custom import CoordBatchConverter_mask_gpu  # type: ignore
        from antifold.if1_dataset import InverseData  # type: ignore

        _STD_AA = {
            "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        }

        pdb_path = Path(str(self.pdb_file))

        parser = PDBParser(QUIET=True)
        struct = parser.get_structure("pdb", str(pdb_path))
        model_obj = struct[0]
        h_chain_offset = 0
        if "H" in model_obj:
            h_std = [r for r in model_obj["H"] if r.get_resname() in _STD_AA]
            if h_std:
                h_chain_offset = max(0, h_std[0].id[1] - 1)
        self._h_chain_offset = h_chain_offset

        class _StdSelect(Select):
            def accept_residue(self, r):
                return r.get_resname() in _STD_AA

        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".pdb", dir=str(pdb_path.parent))
        os.close(tmp_fd)
        try:
            io = PDBIO()
            io.set_structure(struct)
            io.save(tmp_path, _StdSelect())

            tmp_name = Path(tmp_path).stem
            tmp_dir = str(pdb_path.parent)
            pdbs_csv = pd.DataFrame([{"pdb": tmp_name, "Hchain": "H", "Lchain": "L"}])

            alphabet = antifold.esm.data.Alphabet.from_architecture("invariant_gvp")
            self._alphabet = alphabet

            dataset = InverseData(gaussian_noise_flag=False, custom_chain_mode=False)
            dataset.populate(pdbs_csv, tmp_dir)
            collate_fn = CoordBatchConverter_mask_gpu(alphabet)
            dataloader = torch.utils.data.DataLoader(
                dataset, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0,
            )

            batch = next(iter(dataloader))
            (coords, confidence, _strs, tokens, padding_mask,
             _loss_masks, _res_pos, posinschain_list, _targets) = batch
        finally:
            os.unlink(tmp_path)

        self._cached_coords = coords.to(self.device)
        self._cached_confidence = confidence.to(self.device)
        self._cached_padding_mask = padding_mask.to(self.device)
        self._cached_tokens_wt = tokens.to(self.device)
        posinschain = posinschain_list[0]
        self._heavy_chain_len = sum(1 for p in posinschain if str(p).endswith("H"))

    def _compute_log_probs(
        self,
        model,
        heavy_seqs: list[str],
        mask_indices_per_seq: list[list[int]],
        temperatures_per_seq: list[float],
        sampling_orders_per_seq: Optional[list[Optional[list[int]]]] = None,
    ) -> torch.Tensor:
        del sampling_orders_per_seq  # AntiFold is order-invariant
        B = len(heavy_seqs)
        alphabet = self._alphabet
        off = self._h_chain_offset
        if len(temperatures_per_seq) != B:
            raise ValueError("one sampling temperature is required per sequence")

        coords = self._cached_coords.expand(B, -1, -1, -1)
        confidence = self._cached_confidence.expand(B, -1)
        padding_mask = self._cached_padding_mask.expand(B, -1)
        prev_output_tokens = self._cached_tokens_wt.expand(B, -1)[:, :-1]

        logits, _ = model.forward(
            coords, padding_mask, confidence, prev_output_tokens, features_only=False,
        )
        aa_indices = [alphabet.get_idx(aa) for aa in _AMINO_LIST]
        aa_logits = logits[:, aa_indices, :].transpose(1, 2)
        temperatures = torch.tensor(
            temperatures_per_seq, dtype=aa_logits.dtype, device=self.device,
        )
        aa_log_probs = policy_log_probs(aa_logits, temperatures)

        result = torch.zeros(B, device=self.device)
        for b in range(B):
            for idx in mask_indices_per_seq[b]:
                pdb_idx = idx - off
                if pdb_idx < 0 or pdb_idx >= logits.shape[2] or idx >= len(heavy_seqs[b]):
                    continue
                aa_idx = _AA_TO_IDX.get(heavy_seqs[b][idx])
                if aa_idx is None:
                    raise ValueError(
                        f"non-standard amino acid at heavy-chain position {idx}"
                    )
                result[b] = result[b] + aa_log_probs[b, pdb_idx, aa_idx]
        return result

    def _get_antifold_logprob_mat(self, model) -> Optional[torch.Tensor]:
        if self._cached_coords is None:
            self._cache_structural_features()
        try:
            alphabet = self._alphabet
            prev_output_tokens = self._cached_tokens_wt[:, :-1]
            with torch.no_grad():
                logits, _ = model.forward(
                    self._cached_coords, self._cached_padding_mask, self._cached_confidence,
                    prev_output_tokens, features_only=False,
                )
            L_H = self._heavy_chain_len
            h_logits = logits[0, :, :L_H]
            aa_indices = [alphabet.get_idx(aa) for aa in _AMINO_LIST]
            aa_logits = h_logits[aa_indices, :].T
            return F.log_softmax(aa_logits, dim=-1)
        except Exception as e:
            logger.debug("AntiFold logprob_mat failed: %s", e)
            return None

    def _compute_position_likelihood(
        self, heavy_seq: str, mask_indices: list[int],
    ) -> np.ndarray:
        M = len(mask_indices)
        logprobs = np.zeros(M, dtype=np.float64)
        if self._model is None:
            self.load_model()
        logprob_mat = self._get_antifold_logprob_mat(self._ref_model)
        if logprob_mat is None:
            return logprobs
        off = self._h_chain_offset
        for j, idx in enumerate(mask_indices):
            pdb_idx = idx - off
            if pdb_idx < 0 or pdb_idx >= len(logprob_mat) or idx >= len(heavy_seq):
                continue
            aa_idx = _AA_TO_IDX.get(heavy_seq[idx], -1)
            if aa_idx >= 0:
                logprobs[j] = logprob_mat[pdb_idx, aa_idx].item()
        return logprobs

    def _generate_single(
        self,
        wt_record: SequenceRecord,
        mask_indices: list[int],
        temperature: float = 1.0,
        logprob_mat: Optional[torch.Tensor] = None,
    ) -> SequenceRecord:
        if self._cached_coords is None:
            self._cache_structural_features()

        seq_list = list(wt_record.full_heavy_seq)
        mutations: list[str] = []
        total_lp = 0.0

        if logprob_mat is None:
            logprob_mat = self._get_antifold_logprob_mat(self._model)
        if logprob_mat is None:
            raise RuntimeError("AntiFold policy logits are unavailable")
        off = self._h_chain_offset
        for idx in mask_indices:
            pdb_idx = idx - off
            if pdb_idx < 0 or pdb_idx >= len(logprob_mat) or idx >= len(seq_list):
                continue
            log_probs = policy_log_probs(logprob_mat[pdb_idx], temperature)
            probs = log_probs.exp().cpu().numpy().astype(np.float64)
            probs /= probs.sum()
            chosen = int(self._np_rng.choice(20, p=probs))
            total_lp += float(log_probs[chosen].item())
            new_aa = _AMINO_LIST[chosen]
            wt_aa = seq_list[idx]
            seq_list[idx] = new_aa
            if new_aa != wt_aa:
                mutations.append(f"{wt_aa}{idx + 1}{new_aa}")

        new_heavy = "".join(seq_list)
        lo, hi = min(mask_indices), max(mask_indices)
        return SequenceRecord(
            seq_id=str(uuid.uuid4())[:8],
            cdrh3_seq=new_heavy[lo: hi + 1],
            full_heavy_seq=new_heavy,
            light_seq=wt_record.light_seq,
            mutations=mutations,
            cycle_generated=0,
            generator_logprob=total_lp,
            sampling_temperature=float(temperature),
        )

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

        with torch.no_grad():
            if self.max_mutations is not None and self.max_mutations < len(mask_indices):
                position_logprobs = self._compute_position_likelihood(
                    wt_record.full_heavy_seq, mask_indices,
                )
            else:
                position_logprobs = None
            logprob_mat = self._get_antifold_logprob_mat(self._model)

        records: list[SequenceRecord] = []
        G = self.config.group_size
        n_groups = -(-n // G)

        with torch.no_grad():
            for g in range(n_groups):
                selected = select_mask_positions(
                    mask_indices, self.max_mutations,
                    per_position_logprob=position_logprobs,
                    temperature=self.mask_temperature, rng=self._np_rng,
                )
                n_in_group = min(G, n - g * G)
                for _ in range(n_in_group):
                    rec = self._generate_single(
                        wt_record, selected, temperature, logprob_mat=logprob_mat,
                    )
                    rec.cycle_generated = cycle
                    rec.masked_positions = selected
                    lo_full = min(mask_indices)
                    hi_full = max(mask_indices)
                    rec.cdrh3_seq = rec.full_heavy_seq[lo_full: hi_full + 1]
                    records.append(rec)
        return records
