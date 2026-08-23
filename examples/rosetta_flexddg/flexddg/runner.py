"""Subprocess wrapper around ``rosetta_scripts`` for the FlexddG mutation step.

Backrub structures must be precomputed (see ``prepare_backrub.py``). The
runner only handles the mutation-step protocol against existing backrub
trajectories.

Layout expected at ``backrub_dir``:

    backrub_dir/
      01/
        wt_minimized_3.pdb       — minimized WT
        *_0001_last.pdb          — last backrub frame
      02/
        ...
"""
from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class RosettaFlexddgRunner:
    rosetta_bin: str
    mutation_xml: Path = Path("xml/flex_ddG-mutation_step.xml")
    backrub_dir: Path = Path("backrub")
    nstruct: int = 10
    neighbor_distance: float = 12.0
    min_tolerance: float = 1e-6
    min_max_iter: int = 5000
    min_abs_score_convergence_threshold: float = 1.0
    tmpdir: str = field(default_factory=tempfile.gettempdir)

    def _make_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.tmpdir:
            env["TMPDIR"] = self.tmpdir
        return env

    def _find_backrub_pdb(self, struct_dir: Path) -> Path:
        candidates = list(struct_dir.glob("*_0001_last.pdb"))
        if not candidates:
            raise FileNotFoundError(f"No *_0001_last.pdb in {struct_dir}")
        return candidates[0]

    def run_mutation_step(
        self,
        pdb_id: str,
        resfile_path: Path,
        chain: str,
        output_dir: Path,
        struct_num: int,
    ) -> bool:
        struct_dir = Path(self.backrub_dir) / f"{struct_num:02d}"
        minimized_pdb = struct_dir / "wt_minimized_3.pdb"
        if not minimized_pdb.is_file():
            logger.error("wt_minimized_3.pdb not found: %s", minimized_pdb)
            return False
        try:
            backrub_pdb = self._find_backrub_pdb(struct_dir)
        except FileNotFoundError as e:
            logger.error("%s", e)
            return False

        run_dir = Path(output_dir) / f"{struct_num:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        ddg_db3 = run_dir / "ddG.db3"
        if ddg_db3.is_file():
            return True

        xml_path = Path(self.mutation_xml).resolve()
        cmd = [
            self.rosetta_bin,
            "-parser:protocol", str(xml_path),
            "-s", str(minimized_pdb.resolve()),
            "-native", str(minimized_pdb.resolve()),
            "-in:file:fullatom",
            "-parser:script_vars",
            f"chainstomove={chain}",
            f"mutate_resfile_relpath={resfile_path.resolve()}",
            f"min_tolerance={self.min_tolerance}",
            f"min_max_iter={self.min_max_iter}",
            f"neighbor_distance={self.neighbor_distance}",
            f"min_abs_score_convergence_threshold={self.min_abs_score_convergence_threshold}",
            f"backrub_pdb_path={backrub_pdb.resolve()}",
            "-restore_talaris_behavior",
            "-ignore_unrecognized_res",
            "-ignore_zero_occupancy", "false",
            "-ex1",
            "-ex2",
        ]

        log_path = run_dir / "mutation.log"
        try:
            with open(log_path, "w") as log_f:
                result = subprocess.run(
                    cmd,
                    cwd=str(run_dir),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    env=self._make_env(),
                    timeout=1800,
                )
            if result.returncode != 0:
                logger.warning(
                    "Rosetta exited %d for %s struct %02d (log: %s)",
                    result.returncode, pdb_id, struct_num, log_path,
                )
                return False
            if not ddg_db3.is_file():
                logger.warning("ddG.db3 not produced: %s", ddg_db3)
                return False
            return True
        except subprocess.TimeoutExpired:
            logger.error("Rosetta timed out: %s struct %02d", pdb_id, struct_num)
            return False
        except Exception as e:
            logger.error("Rosetta error: %s", e)
            return False
