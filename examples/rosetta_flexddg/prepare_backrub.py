#!/usr/bin/env python
"""Generate the backrub ensemble required by FlexddG.

Runs ``rosetta_scripts`` with ``xml/flex_ddG-backrub_step.xml`` ``nstruct``
times against the input PDB. Each replicate lands in
``backrub_dir/{01..nstruct}/`` and produces:

    wt_minimized_3.pdb       — minimized WT (used as -native)
    *_0001_last.pdb          — last backrub frame (used as alt structure)

These are then consumed by ``run_flexddg_csv_client.py``.

Usage:
    export ROSETTA_BIN=/path/to/rosetta_scripts.linuxgccrelease
    python prepare_backrub.py \
        --pdb examples/1N8Z/data/1N8Z.pdb \
        --out examples/1N8Z/data/backrub_1N8Z \
        --rosetta-bin "$ROSETTA_BIN" \
        --nstruct 10
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

logger = logging.getLogger(__name__)


def _run_backrub_one(
    rosetta_bin: str,
    backrub_xml: str,
    pdb_file: str,
    chain: str,
    nstruct_total: int,
    out_dir: str,
    struct_num: int,
    tmpdir: str,
) -> tuple[int, bool]:
    run_dir = Path(out_dir) / f"{struct_num:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    sentinel = list(run_dir.glob("*_0001_last.pdb"))
    if sentinel and (run_dir / "wt_minimized_3.pdb").is_file():
        return struct_num, True

    cmd = [
        rosetta_bin,
        "-parser:protocol", str(Path(backrub_xml).resolve()),
        "-s", str(Path(pdb_file).resolve()),
        "-parser:script_vars",
        f"chainstomove={chain}",
        f"backrub_trajectory_stride=2500",
        f"backrub_ntrials=20000",
        "-restore_talaris_behavior",
        "-ignore_unrecognized_res",
        "-ignore_zero_occupancy", "false",
        "-ex1",
        "-ex2",
        "-out:suffix", f"_struct{struct_num:02d}",
    ]

    env = dict(os.environ)
    if tmpdir:
        env["TMPDIR"] = tmpdir

    log_path = run_dir / "backrub.log"
    try:
        with open(log_path, "w") as log_f:
            result = subprocess.run(
                cmd,
                cwd=str(run_dir),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=7200,
            )
        if result.returncode != 0:
            logger.warning("backrub struct %02d exited %d (log: %s)",
                           struct_num, result.returncode, log_path)
            return struct_num, False
        return struct_num, True
    except subprocess.TimeoutExpired:
        logger.error("backrub struct %02d timed out", struct_num)
        return struct_num, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path,
                        help="Output backrub directory")
    parser.add_argument("--rosetta-bin", required=True)
    parser.add_argument("--backrub-xml",
                        default="examples/rosetta_flexddg/xml/flex_ddG-backrub_step.xml",
                        type=Path)
    parser.add_argument("--chain", default="H")
    parser.add_argument("--nstruct", type=int, default=10)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--tmpdir", default=tempfile.gettempdir())
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args.out.mkdir(parents=True, exist_ok=True)

    import multiprocessing
    with ProcessPoolExecutor(
        max_workers=args.max_workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futs = [
            executor.submit(
                _run_backrub_one,
                args.rosetta_bin,
                str(args.backrub_xml),
                str(args.pdb),
                args.chain,
                args.nstruct,
                str(args.out),
                s,
                args.tmpdir,
            )
            for s in range(1, args.nstruct + 1)
        ]
        for fut in as_completed(futs):
            s, ok = fut.result()
            logger.info("struct %02d: %s", s, "ok" if ok else "FAILED")


if __name__ == "__main__":
    main()
