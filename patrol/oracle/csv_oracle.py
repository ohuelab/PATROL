"""File-based oracle that hands work off to an external worker via CSV.

The pipeline writes a request TSV listing the sequences it wants scored, then
polls for a result TSV produced by an external worker process. This decouples
the affinity computation (which can be slow, GPU-bound, or even wet-lab driven)
from the optimization loop, while keeping the pipeline trivially restartable.

Wire format
-----------

Request file (written by PATROL):
    {queue_dir}/request_{cycle:03d}.tsv

    columns: seq_id, cdrh3_seq, full_heavy_seq, light_seq, mutations, variants

    `mutations` is a ';'-separated list of mutation strings (e.g. "W99A;G100D"),
    or an empty cell for the wildtype. `variants` is a ';'-separated list of
    variant identifiers the worker is expected to score for this row (PATROL
    populates this from `variant_names`).

Result file (written by the worker, then atomically renamed from .tmp):
    {queue_dir}/result_{cycle:03d}.tsv

    columns: seq_id, ddg_<variant1>, ddg_<variant2>, ...

The worker MUST write a row for every seq_id in the request file. Missing rows
will trigger a ValueError on parse.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from patrol.data_types import SequenceRecord
from patrol.oracle.base import AbstractOracle

logger = logging.getLogger(__name__)


class CSVFileOracle(AbstractOracle):
    def __init__(
        self,
        queue_dir: str | Path,
        poll_interval_sec: float = 30.0,
        timeout_sec: Optional[float] = None,
        cleanup_on_success: bool = False,
    ):
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.poll_interval_sec = poll_interval_sec
        self.timeout_sec = timeout_sec
        self.cleanup_on_success = cleanup_on_success
        # Survive process restarts: pick up where the queue_dir left off.
        self._cycle_counter = max(
            (int(p.stem.split("_", 1)[1]) for p in self.queue_dir.glob("request_*.tsv")),
            default=-1,
        ) + 1

    def evaluate(
        self,
        records: list[SequenceRecord],
        variant_names: list[str],
    ) -> dict[str, list[float]]:
        cycle = self._cycle_counter
        self._cycle_counter += 1

        request_path = self.queue_dir / f"request_{cycle:03d}.tsv"
        result_path = self.queue_dir / f"result_{cycle:03d}.tsv"

        if result_path.exists():
            logger.info(
                "CSVFileOracle: result_%03d.tsv already present — reusing cached result",
                cycle,
            )
            return self._parse_result(result_path, records, variant_names)

        self._write_request(request_path, records, variant_names)
        logger.info(
            "CSVFileOracle: wrote %s (%d rows). Waiting for %s...",
            request_path.name, len(records), result_path.name,
        )

        start = time.time()
        while not result_path.exists():
            if self.timeout_sec is not None and (time.time() - start) > self.timeout_sec:
                raise TimeoutError(
                    f"CSVFileOracle: timed out after {self.timeout_sec}s waiting for {result_path}"
                )
            time.sleep(self.poll_interval_sec)

        result = self._parse_result(result_path, records, variant_names)
        if self.cleanup_on_success:
            request_path.unlink(missing_ok=True)
            result_path.unlink(missing_ok=True)
        return result

    @staticmethod
    def _write_request(
        path: Path,
        records: list[SequenceRecord],
        variant_names: list[str],
    ) -> None:
        rows = [
            {
                "seq_id": rec.seq_id,
                "cdrh3_seq": rec.cdrh3_seq,
                "full_heavy_seq": rec.full_heavy_seq,
                "light_seq": rec.light_seq,
                "mutations": ";".join(rec.mutations),
                "variants": ";".join(variant_names),
            }
            for rec in records
        ]
        df = pd.DataFrame(rows)
        tmp = path.with_suffix(path.suffix + ".tmp")
        df.to_csv(tmp, sep="\t", index=False)
        tmp.replace(path)

    @staticmethod
    def _parse_result(
        path: Path,
        records: list[SequenceRecord],
        variant_names: list[str],
    ) -> dict[str, list[float]]:
        df = pd.read_csv(path, sep="\t")
        if "seq_id" not in df.columns:
            raise ValueError(f"{path}: missing 'seq_id' column")
        for var in variant_names:
            col = f"ddg_{var}" if var else "ddg_wt"
            if col not in df.columns:
                raise ValueError(f"{path}: missing column '{col}'")

        df_indexed = df.set_index("seq_id")
        result: dict[str, list[float]] = {var: [] for var in variant_names}
        for rec in records:
            if rec.seq_id not in df_indexed.index:
                raise ValueError(f"{path}: missing row for seq_id={rec.seq_id}")
            row = df_indexed.loc[rec.seq_id]
            for var in variant_names:
                col = f"ddg_{var}" if var else "ddg_wt"
                result[var].append(float(row[col]))
        return result
