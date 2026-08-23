"""Round-trip test for CSVFileOracle."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pandas as pd

from patrol.data_types import SequenceRecord
from patrol.oracle.csv_oracle import CSVFileOracle


def _make_records(n=3):
    return [
        SequenceRecord(
            cdrh3_seq="A" * 10,
            full_heavy_seq="A" * 100,
            light_seq="L" * 100,
            mutations=[f"A{i}V"],
            cycle_generated=0,
        )
        for i in range(1, n + 1)
    ]


def test_csv_oracle_round_trip(tmp_path: Path):
    queue = tmp_path / "queue"
    oracle = CSVFileOracle(queue_dir=queue, poll_interval_sec=0.05)
    records = _make_records(4)

    # Worker thread: wait briefly, then write the result file atomically.
    def worker():
        request = queue / "request_000.tsv"
        for _ in range(40):
            if request.exists():
                break
            time.sleep(0.05)
        df = pd.read_csv(request, sep="\t")
        df["ddg_wt"] = [-1.0, -2.0, -3.0, -4.0]
        result = queue / "result_000.tsv"
        tmp = result.with_suffix(".tsv.tmp")
        df[["seq_id", "ddg_wt"]].to_csv(tmp, sep="\t", index=False)
        tmp.replace(result)

    t = threading.Thread(target=worker)
    t.start()
    out = oracle.evaluate(records, [""])
    t.join()

    assert "" in out
    assert out[""] == [-1.0, -2.0, -3.0, -4.0]
