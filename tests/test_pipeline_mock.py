"""End-to-end smoke test of the pipeline with mock oracle and mock developability."""
from __future__ import annotations

from pathlib import Path

import yaml

from patrol.config import PipelineConfig
from patrol.pipeline import ActiveLearningPipeline


def _config(tmp_path: Path) -> PipelineConfig:
    data = {
        "target": {
            "poi": "test",
            "pdb_file": "unused.pdb",
            "wildtype_heavy": "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCLRWTPDYITAMDFWGQGTLVTVSS",
            "wildtype_light": "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQYFRMPPGFGQGTKVEIK",
            "mask_indices": [96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108],
        },
        "generator": {"type": "naive", "n_generate": 20},
        "surrogate": {"type": "gpr", "embedding": "blosum"},
        "acquisition": {"type": "tchebycheff_greedy", "batch_size": 5},
        "developability": {
            "ip_seq": True,
            "hydrophobicity": True,
            "mock": True,
        },
        "oracle": {"type": "mock"},
        "max_cycles": 2,
        "seed": 0,
        "output_dir": str(tmp_path / "results"),
    }
    return PipelineConfig(**data)


def test_two_cycle_mock(tmp_path: Path):
    cfg = _config(tmp_path)
    pipe = ActiveLearningPipeline(cfg)
    history = pipe.run()

    assert len(history) == 2
    assert (Path(cfg.output_dir) / "cycle_000.tsv").exists()
    assert (Path(cfg.output_dir) / "cycle_001.tsv").exists()
    # Buffer accumulated both cycles.
    assert pipe.buffer.total_size == 2 * cfg.generator.n_generate
    # Selected batch_size oracle calls per cycle.
    assert pipe.buffer.oracle_size == 2 * cfg.acquisition.batch_size
