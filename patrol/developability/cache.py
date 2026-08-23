"""TSV-backed cache for developability scores keyed by full heavy sequence."""
from __future__ import annotations

import logging
import math
from pathlib import Path

logger = logging.getLogger(__name__)


class DevCache:
    """Append-only TSV cache; the heavy sequence is the cache key.

    On reload, only entries where every score column in ``score_keys`` is
    populated count as hits. Partial entries are treated as cache misses.
    """

    def __init__(self, path: Path, score_keys: list[str]) -> None:
        self._path = Path(path)
        self._score_keys = list(score_keys)
        self._data: dict[str, dict[str, float]] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            with open(self._path) as f:
                header = f.readline().rstrip("\n").split("\t")
                if not header or header[0] != "heavy_seq":
                    return
                col_idx = {col: i for i, col in enumerate(header)}
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if not parts:
                        continue
                    key = parts[0]
                    scores: dict[str, float] = {}
                    for k in self._score_keys:
                        idx = col_idx.get(k)
                        if idx is not None and idx < len(parts):
                            try:
                                v = float(parts[idx])
                                if not math.isnan(v):
                                    scores[k] = v
                            except ValueError:
                                pass
                    self._data[key] = scores
        except Exception as e:
            logger.warning("DevCache: failed to load %s (%s) — starting fresh", self._path, e)
            self._data = {}

    def __len__(self) -> int:
        return len(self._data)

    def get(self, heavy_seq: str) -> dict[str, float] | None:
        entry = self._data.get(heavy_seq)
        if entry is not None and all(k in entry for k in self._score_keys):
            return entry
        return None

    def append(self, heavy_seq: str, scores: dict[str, float]) -> None:
        self._data[heavy_seq] = scores
        write_header = not self._path.exists()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "a") as f:
            if write_header:
                f.write("heavy_seq\t" + "\t".join(self._score_keys) + "\n")
            vals = "\t".join(str(scores.get(k, float("nan"))) for k in self._score_keys)
            f.write(f"{heavy_seq}\t{vals}\n")
