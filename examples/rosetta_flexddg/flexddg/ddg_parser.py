"""ddG.db3 → ΔΔG with the Zemu GAM correction (Barlow et al.)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

TRAJECTORY_STRIDE = 5

ZEMU_GAM_PARAMS: dict[str, tuple[float, float]] = {
    "fa_sol":      (6.940, -6.722),
    "hbond_sc":    (1.902, -1.999),
    "hbond_bb_sc": (0.063,  0.452),
    "fa_rep":      (1.659, -0.836),
    "fa_elec":     (0.697, -0.122),
    "hbond_lr_bb": (2.738, -1.179),
    "fa_atr":      (2.313, -1.649),
}

_VALID_STATES = frozenset({"bound_wt", "unbound_wt", "bound_mut", "unbound_mut"})


def _gam_function(x: float, score_term: str) -> float:
    a, b = ZEMU_GAM_PARAMS[score_term]
    return -1.0 * np.exp(a) + 2.0 * np.exp(a) / (1.0 + np.exp(-1.0 * x * np.exp(b)))


def apply_zemu_gam(scores: pd.DataFrame) -> pd.DataFrame:
    scores = scores.copy()
    scores.drop("total_score", axis=1, inplace=True)
    for term in ZEMU_GAM_PARAMS:
        if term in scores.columns:
            scores[term] = scores[term].apply(_gam_function, score_term=term)
    gam_cols = [c for c in ZEMU_GAM_PARAMS if c in scores.columns]
    scores["total_score"] = scores[gam_cols].sum(axis=1)
    if "score_function_name" in scores.columns:
        scores["score_function_name"] = scores["score_function_name"] + "-gam"
    return scores


def parse_db3(db3_path: Path, struct_num: int, case_name: str) -> pd.DataFrame:
    with sqlite3.connect(str(db3_path)) as conn:
        num_batches = conn.execute("SELECT max(batch_id) FROM batches").fetchone()[0]
        scores = pd.read_sql_query(
            """
            SELECT
                batches.name,
                structure_scores.struct_id,
                score_types.score_type_name,
                structure_scores.score_value,
                score_function_method_options.score_function_name
            FROM structure_scores
            INNER JOIN batches ON batches.batch_id = structure_scores.batch_id
            INNER JOIN score_function_method_options
                ON score_function_method_options.batch_id = batches.batch_id
            INNER JOIN score_types
                ON score_types.batch_id = structure_scores.batch_id
               AND score_types.score_type_id = structure_scores.score_type_id
            """,
            conn,
        )

    scores["struct_id"] = scores["struct_id"].apply(
        lambda x: TRAJECTORY_STRIDE * (1 + (int(x - 1) // num_batches))
    )
    scores["name"] = scores["name"].apply(
        lambda x: x[:-9] if x.endswith("_dbreport") else x
    )
    scores = (
        scores.pivot_table(
            index=["name", "struct_id", "score_function_name"],
            columns="score_type_name",
            values="score_value",
        )
        .reset_index()
        .rename(columns={"name": "state", "struct_id": "backrub_steps"})
    )
    scores["struct_num"] = struct_num
    scores["case_name"] = case_name
    return scores


def compute_ddg_from_scores(all_scores: pd.DataFrame) -> float:
    """ΔΔG = (bound_mut + unbound_wt) - (bound_wt + unbound_mut), then GAM, then min."""
    try:
        all_scores = all_scores[all_scores["state"].isin(_VALID_STATES)].copy()
        neg_mask = (all_scores["state"] == "unbound_mut") | (all_scores["state"] == "bound_wt")
        ddg = all_scores.copy()
        score_cols = [
            c for c in ddg.columns
            if c not in ("state", "case_name", "backrub_steps", "struct_num", "score_function_name")
        ]
        ddg.loc[neg_mask, score_cols] *= -1.0

        ddg = (
            ddg.groupby(["case_name", "backrub_steps", "struct_num", "score_function_name"])[score_cols]
            .sum()
            .reset_index()
        )
        ddg = (
            ddg.drop(["struct_num"], axis=1, errors="ignore")
            .groupby(["case_name", "backrub_steps", "score_function_name"])[score_cols]
            .mean()
            .round(5)
            .reset_index()
        )
        return float(apply_zemu_gam(ddg)["total_score"].min())
    except Exception:
        return float("nan")


def parse_case_ddg(output_dir: Path, case_name: str, nstruct: int) -> float:
    """Parse all ``output_dir/{01..nstruct}/ddG.db3`` and return final GAM-corrected ΔΔG."""
    all_scores = []
    for i in range(1, nstruct + 1):
        struct_dir = output_dir / f"{i:02d}"
        db3 = struct_dir / "ddG.db3"
        if not db3.is_file():
            continue
        try:
            df = parse_db3(db3, struct_num=i, case_name=case_name)
            all_scores.append(df)
        except Exception:
            continue
    if not all_scores:
        return float("nan")
    return compute_ddg_from_scores(pd.concat(all_scores, ignore_index=True))
